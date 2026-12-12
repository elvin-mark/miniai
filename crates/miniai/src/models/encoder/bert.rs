use crate::arch::{ArchInfo, Architecture, Embedder, QaModel, arch_info};
use crate::arena::Arena;
use crate::error::{Error, Result};
use crate::format::ArchId;
use crate::kernels::{attention, gelu, gemm, layernorm};
use crate::model_file::ModelFile;
use crate::models::common::{embedding_lookup, vec_add_inplace};
use crate::processing::tokenizer::TextTokenizer;
use crate::processing::tokenizer::wordpiece::WordPieceTokenizer;
use crate::tensor::Weight;
use crate::threadpool::ThreadPool;
use std::sync::Arc;

pub struct BertModel {
    file: ModelFile,
    pool: Arc<ThreadPool>,
    tok: Option<Arc<WordPieceTokenizer>>,
    arena: Arena,
    hidden_dim: usize,
    num_layers: usize,
    num_heads: usize,
    head_dim: usize,
    intermediate_dim: usize,
    max_seq_len: usize,
    vocab_size: usize,
    eps: f32,
}

fn resolve_bert_weight<'a>(file: &'a ModelFile, name: &str, layer: Option<usize>) -> Option<Weight<'a>> {
    if let Some(w) = file.tensor(name) {
        return Some(w);
    }
    let alt = format!("bert.{name}");
    if let Some(w) = file.tensor(&alt) {
        return Some(w);
    }
    if let Some(l) = layer {
        let mapped = if name.contains("attention.self.query.weight") {
            Some(format!("distilbert.transformer.layer.{l}.attention.q_lin.weight"))
        } else if name.contains("attention.self.query.bias") {
            Some(format!("distilbert.transformer.layer.{l}.attention.q_lin.bias"))
        } else if name.contains("attention.self.key.weight") {
            Some(format!("distilbert.transformer.layer.{l}.attention.k_lin.weight"))
        } else if name.contains("attention.self.key.bias") {
            Some(format!("distilbert.transformer.layer.{l}.attention.k_lin.bias"))
        } else if name.contains("attention.self.value.weight") {
            Some(format!("distilbert.transformer.layer.{l}.attention.v_lin.weight"))
        } else if name.contains("attention.self.value.bias") {
            Some(format!("distilbert.transformer.layer.{l}.attention.v_lin.bias"))
        } else if name.contains("attention.output.dense.weight") {
            Some(format!("distilbert.transformer.layer.{l}.attention.out_lin.weight"))
        } else if name.contains("attention.output.dense.bias") {
            Some(format!("distilbert.transformer.layer.{l}.attention.out_lin.bias"))
        } else if name.contains("attention.output.LayerNorm.weight") {
            Some(format!("distilbert.transformer.layer.{l}.sa_layer_norm.weight"))
        } else if name.contains("attention.output.LayerNorm.bias") {
            Some(format!("distilbert.transformer.layer.{l}.sa_layer_norm.bias"))
        } else if name.contains("intermediate.dense.weight") {
            Some(format!("distilbert.transformer.layer.{l}.ffn.lin1.weight"))
        } else if name.contains("intermediate.dense.bias") {
            Some(format!("distilbert.transformer.layer.{l}.ffn.lin1.bias"))
        } else if name.contains("output.dense.weight") {
            Some(format!("distilbert.transformer.layer.{l}.ffn.lin2.weight"))
        } else if name.contains("output.dense.bias") {
            Some(format!("distilbert.transformer.layer.{l}.ffn.lin2.bias"))
        } else if name.contains("output.LayerNorm.weight") {
            Some(format!("distilbert.transformer.layer.{l}.output_layer_norm.weight"))
        } else if name.contains("output.LayerNorm.bias") {
            Some(format!("distilbert.transformer.layer.{l}.output_layer_norm.bias"))
        } else {
            None
        };
        if let Some(m) = mapped
            && let Some(w) = file.tensor(&m)
        {
            return Some(w);
        }
    } else {
        let distil = format!("distilbert.{name}");
        if let Some(w) = file.tensor(&distil) {
            return Some(w);
        }
    }
    None
}

fn resolve_bert_f32<'a>(file: &'a ModelFile, name: &str, layer: Option<usize>) -> Result<Option<&'a [f32]>> {
    match resolve_bert_weight(file, name, layer) {
        Some(w) => Ok(Some(w.as_f32()?)),
        None => Ok(None),
    }
}

impl BertModel {
    pub fn load(file: ModelFile, pool: Arc<ThreadPool>) -> Result<Self> {
        let hdr = file.header();
        let hidden_dim = hdr.hidden_dim.max(1) as usize;
        let num_layers = hdr.num_layers.max(1) as usize;
        let num_heads = hdr.num_heads.max(1) as usize;
        let head_dim = hidden_dim / num_heads;
        let intermediate_dim = if hdr.intermediate_dim > 0 {
            hdr.intermediate_dim as usize
        } else {
            4 * hidden_dim
        };
        let max_seq_len = if hdr.max_seq_len > 0 {
            hdr.max_seq_len as usize
        } else {
            512
        };
        let vocab_size = hdr.vocab_size.max(1) as usize;
        let eps = if hdr.layer_norm_eps > 0.0 {
            hdr.layer_norm_eps
        } else {
            1e-12
        };

        let tok = file
            .vocab_bytes()
            .map(|v| Arc::new(WordPieceTokenizer::from_vocab_bytes(v)));

        let needed = (12 * max_seq_len * hidden_dim
            + num_heads * max_seq_len * max_seq_len
            + max_seq_len * intermediate_dim)
            * 4;
        let arena = Arena::new((needed + 8 * 1024 * 1024).max(16 * 1024 * 1024))?;

        Ok(Self {
            file,
            pool,
            tok,
            arena,
            hidden_dim,
            num_layers,
            num_heads,
            head_dim,
            intermediate_dim,
            max_seq_len,
            vocab_size,
            eps,
        })
    }

    pub fn forward(
        &mut self,
        tokens: &[u32],
        segment_b_start: Option<usize>,
        out_seq: Option<&mut [f32]>,
        out_pooled: Option<&mut [f32]>,
    ) -> Result<()> {
        let seq_len = tokens.len();
        if seq_len == 0 || seq_len > self.max_seq_len {
            return Err(Error::InvalidInput("BERT seq_len out of range".into()));
        }
        for &t in tokens {
            if (t as usize) >= self.vocab_size {
                return Err(Error::InvalidInput("Token ID out of range".into()));
            }
        }

        self.arena.reset();
        let h = self.hidden_dim;
        let inter = self.intermediate_dim;
        let attn_scale = 1.0 / (self.head_dim as f32).sqrt();

        let total_floats = seq_len * h * 11
            + self.num_heads * seq_len * seq_len
            + seq_len * inter
            + h * 2;
        let buf = self.arena.alloc_f32(total_floats)?;
        let (h_cur, rest) = buf.split_at_mut(seq_len * h);
        let (h_next, rest) = rest.split_at_mut(seq_len * h);
        let (q, rest) = rest.split_at_mut(seq_len * h);
        let (k, rest) = rest.split_at_mut(seq_len * h);
        let (v, rest) = rest.split_at_mut(seq_len * h);
        let (attn_out, rest) = rest.split_at_mut(seq_len * h);
        let (q_trans, rest) = rest.split_at_mut(seq_len * h);
        let (k_trans, rest) = rest.split_at_mut(seq_len * h);
        let (v_trans, rest) = rest.split_at_mut(seq_len * h);
        let (attn_out_trans, rest) = rest.split_at_mut(seq_len * h);
        let (pos_embed, rest) = rest.split_at_mut(seq_len * h);
        let (scores, rest) = rest.split_at_mut(self.num_heads * seq_len * seq_len);
        let (mlp_act, rest) = rest.split_at_mut(seq_len * inter);
        let (seg0_emb, seg1_emb) = rest.split_at_mut(h);

        let wte = resolve_bert_weight(&self.file, "embeddings.word_embeddings.weight", None)
            .ok_or_else(|| Error::Format("Missing word_embeddings.weight".into()))?;
        embedding_lookup(h_cur, tokens, wte, h);

        if let Some(wpe) = resolve_bert_weight(&self.file, "embeddings.position_embeddings.weight", None) {
            let pos_ids: Vec<u32> = (0..seq_len as u32).collect();
            embedding_lookup(pos_embed, &pos_ids, wpe, h);
            vec_add_inplace(h_cur, pos_embed);
        }

        if let Some(tte) = resolve_bert_weight(&self.file, "embeddings.token_type_embeddings.weight", None) {
            embedding_lookup(seg0_emb, &[0], tte, h);
            if segment_b_start.is_some_and(|s| s < seq_len) {
                embedding_lookup(seg1_emb, &[1], tte, h);
            }
            for s in 0..seq_len {
                let seg = if segment_b_start.is_some_and(|b| s >= b) {
                    &*seg1_emb
                } else {
                    &*seg0_emb
                };
                vec_add_inplace(&mut h_cur[s * h..(s + 1) * h], seg);
            }
        }

        if let Some(emb_ln_w) = resolve_bert_f32(&self.file, "embeddings.LayerNorm.weight", None)? {
            let emb_ln_b = resolve_bert_f32(&self.file, "embeddings.LayerNorm.bias", None)?;
            pos_embed.copy_from_slice(h_cur);
            layernorm(h_cur, pos_embed, Some(emb_ln_w), emb_ln_b, seq_len, h, self.eps);
        }

        let pool = Some(self.pool.as_ref());

        for l in 0..self.num_layers {
            let qw = resolve_bert_weight(&self.file, &format!("encoder.layer.{l}.attention.self.query.weight"), Some(l))
                .ok_or_else(|| Error::Format(format!("Missing layer {l} query.weight")))?;
            let qb = resolve_bert_f32(&self.file, &format!("encoder.layer.{l}.attention.self.query.bias"), Some(l))?;
            gemm(q, h_cur, qw, qb, seq_len, h, h, pool);

            let kw = resolve_bert_weight(&self.file, &format!("encoder.layer.{l}.attention.self.key.weight"), Some(l))
                .ok_or_else(|| Error::Format(format!("Missing layer {l} key.weight")))?;
            let kb = resolve_bert_f32(&self.file, &format!("encoder.layer.{l}.attention.self.key.bias"), Some(l))?;
            gemm(k, h_cur, kw, kb, seq_len, h, h, pool);

            let vw = resolve_bert_weight(&self.file, &format!("encoder.layer.{l}.attention.self.value.weight"), Some(l))
                .ok_or_else(|| Error::Format(format!("Missing layer {l} value.weight")))?;
            let vb = resolve_bert_f32(&self.file, &format!("encoder.layer.{l}.attention.self.value.bias"), Some(l))?;
            gemm(v, h_cur, vw, vb, seq_len, h, h, pool);

            for s in 0..seq_len {
                for nh in 0..self.num_heads {
                    let src_off = (s * self.num_heads + nh) * self.head_dim;
                    let dst_off = (nh * seq_len + s) * self.head_dim;
                    q_trans[dst_off..dst_off + self.head_dim]
                        .copy_from_slice(&q[src_off..src_off + self.head_dim]);
                    k_trans[dst_off..dst_off + self.head_dim]
                        .copy_from_slice(&k[src_off..src_off + self.head_dim]);
                    v_trans[dst_off..dst_off + self.head_dim]
                        .copy_from_slice(&v[src_off..src_off + self.head_dim]);
                }
            }

            attention(
                attn_out_trans,
                Some(scores),
                q_trans,
                k_trans,
                v_trans,
                1,
                self.num_heads,
                seq_len,
                seq_len,
                self.head_dim,
                attn_scale,
                false,
                None,
                pool,
            );

            for nh in 0..self.num_heads {
                for s in 0..seq_len {
                    let src_off = (nh * seq_len + s) * self.head_dim;
                    let dst_off = (s * self.num_heads + nh) * self.head_dim;
                    attn_out[dst_off..dst_off + self.head_dim]
                        .copy_from_slice(&attn_out_trans[src_off..src_off + self.head_dim]);
                }
            }

            let ow = resolve_bert_weight(&self.file, &format!("encoder.layer.{l}.attention.output.dense.weight"), Some(l))
                .ok_or_else(|| Error::Format(format!("Missing layer {l} attention.output.dense.weight")))?;
            let ob = resolve_bert_f32(&self.file, &format!("encoder.layer.{l}.attention.output.dense.bias"), Some(l))?;
            gemm(h_next, attn_out, ow, ob, seq_len, h, h, pool);
            vec_add_inplace(h_next, h_cur);

            let ln1_w = resolve_bert_f32(&self.file, &format!("encoder.layer.{l}.attention.output.LayerNorm.weight"), Some(l))?;
            let ln1_b = resolve_bert_f32(&self.file, &format!("encoder.layer.{l}.attention.output.LayerNorm.bias"), Some(l))?;
            layernorm(h_cur, h_next, ln1_w, ln1_b, seq_len, h, self.eps);

            let ff1_w = resolve_bert_weight(&self.file, &format!("encoder.layer.{l}.intermediate.dense.weight"), Some(l))
                .ok_or_else(|| Error::Format(format!("Missing layer {l} intermediate.dense.weight")))?;
            let ff1_b = resolve_bert_f32(&self.file, &format!("encoder.layer.{l}.intermediate.dense.bias"), Some(l))?;
            gemm(mlp_act, h_cur, ff1_w, ff1_b, seq_len, inter, h, pool);
            gelu(mlp_act);

            let ff2_w = resolve_bert_weight(&self.file, &format!("encoder.layer.{l}.output.dense.weight"), Some(l))
                .ok_or_else(|| Error::Format(format!("Missing layer {l} output.dense.weight")))?;
            let ff2_b = resolve_bert_f32(&self.file, &format!("encoder.layer.{l}.output.dense.bias"), Some(l))?;
            gemm(h_next, mlp_act, ff2_w, ff2_b, seq_len, h, inter, pool);
            vec_add_inplace(h_next, h_cur);

            let ln2_w = resolve_bert_f32(&self.file, &format!("encoder.layer.{l}.output.LayerNorm.weight"), Some(l))?;
            let ln2_b = resolve_bert_f32(&self.file, &format!("encoder.layer.{l}.output.LayerNorm.bias"), Some(l))?;
            layernorm(h_cur, h_next, ln2_w, ln2_b, seq_len, h, self.eps);
        }

        if let Some(seq_out) = out_seq {
            seq_out[..seq_len * h].copy_from_slice(h_cur);
        }

        if let Some(pooled) = out_pooled {
            for d in 0..h {
                let mut sum = 0.0f64;
                for s in 0..seq_len {
                    sum += h_cur[s * h + d] as f64;
                }
                pooled[d] = (sum / seq_len as f64) as f32;
            }
            let l2: f64 = pooled[..h].iter().map(|&v| (v as f64) * (v as f64)).sum();
            let inv = if l2 > 0.0 { (1.0 / l2.sqrt()) as f32 } else { 1.0 };
            for v in &mut pooled[..h] {
                *v *= inv;
            }
        }
        Ok(())
    }
}

impl Architecture for BertModel {
    fn info(&self) -> &'static ArchInfo {
        arch_info(ArchId::Bert)
    }

    fn file(&self) -> &ModelFile {
        &self.file
    }

    fn tokenizer(&self) -> Option<Arc<dyn TextTokenizer>> {
        self.tok.clone().map(|t| t as Arc<dyn TextTokenizer>)
    }

    fn embedder(&mut self) -> Option<&mut dyn Embedder> {
        Some(self)
    }

    fn qa(&mut self) -> Option<&mut dyn QaModel> {
        Some(self)
    }
}

impl Embedder for BertModel {
    fn embedding_dim(&self) -> usize {
        self.hidden_dim
    }

    fn embed_text(&mut self, text: &str, out: &mut [f32]) -> Result<()> {
        if out.len() < self.hidden_dim {
            return Err(Error::InvalidInput("Output embedding buffer too small".into()));
        }
        let tok = self
            .tok
            .as_ref()
            .ok_or_else(|| Error::Format("Missing WordPiece tokenizer".into()))?
            .clone();
        let max_tok = self.max_seq_len.min(512);
        let mut ids = Vec::new();
        tok.encode_into(text, &mut ids, max_tok, true);
        if ids.is_empty() {
            return Err(Error::InvalidInput("Empty tokenization".into()));
        }
        self.forward(&ids, None, None, Some(&mut out[..self.hidden_dim]))
    }
}

impl QaModel for BertModel {
    fn answer(&mut self, context: &str, question: &str) -> Result<String> {
        let tok = self
            .tok
            .as_ref()
            .ok_or_else(|| Error::Format("Missing WordPiece tokenizer".into()))?
            .clone();
        let mut q_ids = Vec::new();
        tok.encode_into(question, &mut q_ids, 128, false);
        let mut c_ids = Vec::new();
        tok.encode_into(context, &mut c_ids, 384, false);

        let max_seq = self.max_seq_len.min(512);
        let mut all_ids = Vec::with_capacity(max_seq);
        all_ids.push(tok.cls_id);
        for &id in &q_ids {
            if all_ids.len() + 2 >= max_seq {
                break;
            }
            all_ids.push(id);
        }
        all_ids.push(tok.sep_id);
        let context_start = all_ids.len();
        for &id in &c_ids {
            if all_ids.len() + 1 >= max_seq {
                break;
            }
            all_ids.push(id);
        }
        all_ids.push(tok.sep_id);
        let seq_len = all_ids.len();
        if context_start >= seq_len - 1 {
            return Ok(String::new());
        }

        let mut seq_feats = vec![0.0f32; seq_len * self.hidden_dim];
        self.forward(&all_ids, Some(context_start), Some(&mut seq_feats), None)?;

        let qa_w = self
            .file
            .tensor("qa_outputs.weight")
            .ok_or_else(|| Error::Format("Missing qa_outputs.weight".into()))?;
        let qa_b = self
            .file
            .tensor("qa_outputs.bias")
            .map(|w| w.as_f32())
            .transpose()?;

        let mut qa_logits = vec![0.0f32; seq_len * 2];
        gemm(
            &mut qa_logits,
            &seq_feats,
            qa_w,
            qa_b,
            seq_len,
            2,
            self.hidden_dim,
            Some(self.pool.as_ref()),
        );

        let mut best_start = context_start;
        let mut best_end = context_start;
        let mut max_score = f32::NEG_INFINITY;
        for s in context_start..seq_len - 1 {
            let s_logit = qa_logits[s * 2];
            for e in s..(seq_len - 1).min(s + 30) {
                let score = s_logit + qa_logits[e * 2 + 1];
                if score > max_score {
                    max_score = score;
                    best_start = s;
                    best_end = e;
                }
            }
        }
        Ok(tok.decode(&all_ids[best_start..=best_end]))
    }
}
