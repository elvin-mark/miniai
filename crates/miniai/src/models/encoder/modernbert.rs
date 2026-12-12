use crate::arch::{ArchInfo, Architecture, Embedder, arch_info};
use crate::arena::Arena;
use crate::error::{Error, Result};
use crate::format::ArchId;
use crate::kernels::{GemmProj, attention, gelu, gemm, gemm_multi, layernorm};
use crate::model_file::ModelFile;
use crate::models::common::{embedding_lookup, rope, vec_add_inplace};
use crate::processing::tokenizer::TextTokenizer;
use crate::processing::tokenizer::bpe::BpeTokenizer;
use crate::tensor::Weight;
use crate::threadpool::ThreadPool;
use std::sync::Arc;

pub struct ModernBertModel {
    file: ModelFile,
    pool: Arc<ThreadPool>,
    tok: Option<Arc<BpeTokenizer>>,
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

pub fn resolve_mb_weight<'a>(file: &'a ModelFile, name: &str) -> Option<Weight<'a>> {
    if let Some(w) = file.tensor(name) {
        return Some(w);
    }
    for prefix in ["model.", "encoder."] {
        let alt = format!("{prefix}{name}");
        if let Some(w) = file.tensor(&alt) {
            return Some(w);
        }
    }
    None
}

pub fn resolve_mb_f32<'a>(file: &'a ModelFile, name: &str) -> Result<Option<&'a [f32]>> {
    match resolve_mb_weight(file, name) {
        Some(w) => Ok(Some(w.as_f32()?)),
        None => Ok(None),
    }
}

impl ModernBertModel {
    pub fn load(file: ModelFile, pool: Arc<ThreadPool>) -> Result<Self> {
        let hdr = file.header();
        let hidden_dim = hdr.hidden_dim.max(1) as usize;
        let num_layers = hdr.num_layers.max(1) as usize;
        let num_heads = hdr.num_heads.max(1) as usize;
        let head_dim = hidden_dim / num_heads;
        let intermediate_dim = if hdr.intermediate_dim > 0 {
            hdr.intermediate_dim as usize
        } else {
            1152
        };
        let max_seq_len = if hdr.max_seq_len > 0 {
            (hdr.max_seq_len as usize).min(2048)
        } else {
            2048
        };
        let vocab_size = hdr.vocab_size.max(1) as usize;
        let eps = if hdr.layer_norm_eps > 0.0 {
            hdr.layer_norm_eps
        } else {
            1e-5
        };

        let tok = file
            .split_bpe_vocab_and_merges()
            .map(|(v, m)| Arc::new(BpeTokenizer::from_buffers(v, m)));

        let needed = (14 * max_seq_len * hidden_dim
            + (num_heads + 1) * max_seq_len * max_seq_len
            + max_seq_len * 3 * intermediate_dim)
            * 4;
        let arena = Arena::new((needed + 32 * 1024 * 1024).max(128 * 1024 * 1024))?;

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
        out_seq: Option<&mut [f32]>,
        out_pooled: Option<&mut [f32]>,
    ) -> Result<()> {
        let seq_len = tokens.len();
        if seq_len == 0 || seq_len > self.max_seq_len {
            return Err(Error::InvalidInput("ModernBERT seq_len out of range".into()));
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
            + seq_len * 3 * h
            + (self.num_heads + 1) * seq_len * seq_len
            + seq_len * 3 * inter;
        let buf = self.arena.alloc_f32(total_floats)?;
        let (h_cur, rest) = buf.split_at_mut(seq_len * h);
        let (h_next, rest) = rest.split_at_mut(seq_len * h);
        let (norm_x, rest) = rest.split_at_mut(seq_len * h);
        let (q, rest) = rest.split_at_mut(seq_len * h);
        let (k, rest) = rest.split_at_mut(seq_len * h);
        let (v, rest) = rest.split_at_mut(seq_len * h);
        let (q_trans, rest) = rest.split_at_mut(seq_len * h);
        let (k_trans, rest) = rest.split_at_mut(seq_len * h);
        let (v_trans, rest) = rest.split_at_mut(seq_len * h);
        let (attn_out, rest) = rest.split_at_mut(seq_len * h);
        let (attn_out_trans, rest) = rest.split_at_mut(seq_len * h);
        let (fused_qkv, rest) = rest.split_at_mut(seq_len * 3 * h);
        let (scores, rest) = rest.split_at_mut(self.num_heads * seq_len * seq_len);
        let (sliding_mask, rest) = rest.split_at_mut(seq_len * seq_len);
        let (wi_act, mlp_act) = rest.split_at_mut(seq_len * 2 * inter);

        let half_window = 64isize;
        for i in 0..seq_len {
            for j in 0..seq_len {
                let diff = i as isize - j as isize;
                sliding_mask[i * seq_len + j] = if diff < -half_window || diff > half_window {
                    -1e9
                } else {
                    0.0
                };
            }
        }

        let wte = resolve_mb_weight(&self.file, "embeddings.tok_embeddings.weight")
            .ok_or_else(|| Error::Format("Missing embeddings.tok_embeddings.weight".into()))?;
        embedding_lookup(h_cur, tokens, wte, h);

        if let Some(emb_norm) = resolve_mb_f32(&self.file, "embeddings.norm.weight")? {
            norm_x.copy_from_slice(h_cur);
            layernorm(h_cur, norm_x, Some(emb_norm), None, seq_len, h, self.eps);
        }

        let pool = Some(self.pool.as_ref());

        for l in 0..self.num_layers {
            let is_global = l == self.num_layers - 1 || l.is_multiple_of(3);
            let rope_theta = if is_global { 160000.0 } else { 10000.0 };
            let cur_mask = if is_global { None } else { Some(&*sliding_mask) };

            if let Some(attn_norm_w) = resolve_mb_f32(&self.file, &format!("layers.{l}.attn_norm.weight"))? {
                layernorm(norm_x, h_cur, Some(attn_norm_w), None, seq_len, h, self.eps);
            } else {
                norm_x.copy_from_slice(h_cur);
            }

            let qw = resolve_mb_weight(&self.file, &format!("layers.{l}.attn.q_proj.weight"));
            let kw = resolve_mb_weight(&self.file, &format!("layers.{l}.attn.k_proj.weight"));
            let vw = resolve_mb_weight(&self.file, &format!("layers.{l}.attn.v_proj.weight"));

            if let (Some(qw), Some(kw), Some(vw)) = (qw, kw, vw) {
                let mut projs = [
                    GemmProj { out: q, w: qw, bias: None, n: h },
                    GemmProj { out: k, w: kw, bias: None, n: h },
                    GemmProj { out: v, w: vw, bias: None, n: h },
                ];
                gemm_multi(norm_x, seq_len, h, &mut projs, pool);
            } else {
                let wqkv = resolve_mb_weight(&self.file, &format!("layers.{l}.attn.Wqkv.weight"))
                    .ok_or_else(|| Error::Format(format!("Missing layer {l} attn.Wqkv.weight")))?;
                gemm(fused_qkv, norm_x, wqkv, None, seq_len, 3 * h, h, pool);
                for s in 0..seq_len {
                    let row = &fused_qkv[s * 3 * h..(s + 1) * 3 * h];
                    q[s * h..(s + 1) * h].copy_from_slice(&row[..h]);
                    k[s * h..(s + 1) * h].copy_from_slice(&row[h..2 * h]);
                    v[s * h..(s + 1) * h].copy_from_slice(&row[2 * h..3 * h]);
                }
            }

            for s in 0..seq_len {
                rope(&mut q[s * h..(s + 1) * h], self.num_heads, self.head_dim, s, rope_theta);
                rope(&mut k[s * h..(s + 1) * h], self.num_heads, self.head_dim, s, rope_theta);
            }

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
                cur_mask,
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

            let wo = resolve_mb_weight(&self.file, &format!("layers.{l}.attn.Wo.weight"))
                .or_else(|| resolve_mb_weight(&self.file, &format!("layers.{l}.attn.o_proj.weight")))
                .ok_or_else(|| Error::Format(format!("Missing layer {l} attn.Wo.weight")))?;
            gemm(h_next, attn_out, wo, None, seq_len, h, h, pool);
            vec_add_inplace(h_cur, h_next);

            let mlp_norm_w = resolve_mb_f32(&self.file, &format!("layers.{l}.mlp_norm.weight"))?;
            layernorm(norm_x, h_cur, mlp_norm_w, None, seq_len, h, self.eps);

            let wi = resolve_mb_weight(&self.file, &format!("layers.{l}.mlp.Wi.weight"))
                .or_else(|| resolve_mb_weight(&self.file, &format!("layers.{l}.mlp.gate_up_proj.weight")))
                .ok_or_else(|| Error::Format(format!("Missing layer {l} mlp.Wi.weight")))?;
            gemm(wi_act, norm_x, wi, None, seq_len, 2 * inter, h, pool);

            for s in 0..seq_len {
                let row = &mut wi_act[s * 2 * inter..(s + 1) * 2 * inter];
                let (in_row, gate_row) = row.split_at_mut(inter);
                gelu(in_row);
                let out_row = &mut mlp_act[s * inter..(s + 1) * inter];
                for i in 0..inter {
                    out_row[i] = in_row[i] * gate_row[i];
                }
            }

            let mlp_wo = resolve_mb_weight(&self.file, &format!("layers.{l}.mlp.Wo.weight"))
                .or_else(|| resolve_mb_weight(&self.file, &format!("layers.{l}.mlp.down_proj.weight")))
                .ok_or_else(|| Error::Format(format!("Missing layer {l} mlp.Wo.weight")))?;
            gemm(h_next, mlp_act, mlp_wo, None, seq_len, h, inter, pool);
            vec_add_inplace(h_cur, h_next);
        }

        if let Some(final_norm_w) = resolve_mb_f32(&self.file, "final_norm.weight")? {
            norm_x.copy_from_slice(h_cur);
            layernorm(h_cur, norm_x, Some(final_norm_w), None, seq_len, h, self.eps);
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

impl Architecture for ModernBertModel {
    fn info(&self) -> &'static ArchInfo {
        arch_info(ArchId::ModernBert)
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
}

impl Embedder for ModernBertModel {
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
            .ok_or_else(|| Error::Format("Missing BPE tokenizer".into()))?
            .clone();
        let cls_id = tok.token_to_id("[CLS]").unwrap_or(50281);
        let sep_id = tok.token_to_id("[SEP]").unwrap_or(50282);

        let mut ids = Vec::with_capacity(self.max_seq_len);
        ids.push(cls_id);
        let raw = tok.encode(text, false);
        for id in raw.into_iter().take(self.max_seq_len.saturating_sub(2)) {
            ids.push(id);
        }
        ids.push(sep_id);

        self.forward(&ids, None, Some(&mut out[..self.hidden_dim]))
    }
}
