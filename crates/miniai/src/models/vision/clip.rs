use crate::arch::{
    ArchInfo, Architecture, Classification, Embedder, ZeroShotClassifier, arch_info,
};
use crate::arena::Arena;
use crate::error::{Error, Result};
use crate::format::ArchId;
use crate::kernels::{attention, gelu, gemm, layernorm, softmax};
use crate::model_file::ModelFile;
use crate::models::common::{embedding_lookup, vec_add_inplace};
use crate::processing::image::{decode_image, extract_patches, resize_normalize_planar};
use crate::processing::tokenizer::TextTokenizer;
use crate::processing::tokenizer::bpe::BpeTokenizer;
use crate::threadpool::ThreadPool;
use std::sync::Arc;

const CLIP_EMBED_DIM: usize = 512;
const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_1];

pub struct ClipModel {
    file: ModelFile,
    pool: Arc<ThreadPool>,
    tok: Option<Arc<BpeTokenizer>>,
    arena: Arena,
    hidden_dim: usize,
    num_layers: usize,
    num_heads: usize,
    num_dec_layers: usize,
    num_dec_heads: usize,
    intermediate_dim: usize,
    eps: f32,
}

impl ClipModel {
    pub fn load(file: ModelFile, pool: Arc<ThreadPool>) -> Result<Self> {
        let hdr = file.header();
        let hidden_dim = hdr.hidden_dim.max(1) as usize;
        let num_layers = hdr.num_layers.max(1) as usize;
        let num_heads = hdr.num_heads.max(1) as usize;
        let num_dec_layers = if hdr.num_decoder_layers > 0 {
            hdr.num_decoder_layers as usize
        } else {
            3
        };
        let num_dec_heads = if hdr.num_decoder_heads > 0 {
            hdr.num_decoder_heads as usize
        } else {
            4
        };
        let intermediate_dim = if hdr.intermediate_dim > 0 {
            hdr.intermediate_dim as usize
        } else {
            4 * hidden_dim
        };
        let eps = if hdr.layer_norm_eps > 0.0 {
            hdr.layer_norm_eps
        } else {
            1e-5
        };

        let tok = file
            .split_bpe_vocab_and_merges()
            .map(|(v, m)| Arc::new(BpeTokenizer::from_buffers(v, m)));

        let arena = Arena::new(64 * 1024 * 1024)?;

        Ok(Self {
            file,
            pool,
            tok,
            arena,
            hidden_dim,
            num_layers,
            num_heads,
            num_dec_layers,
            num_dec_heads,
            intermediate_dim,
            eps,
        })
    }

    fn encode_image_bytes(&mut self, image_bytes: &[u8], out: &mut [f32]) -> Result<()> {
        let img = decode_image(image_bytes)?;
        let img_size = 224usize;
        let patch_size = 16usize;
        let num_patches = (img_size / patch_size) * (img_size / patch_size);
        let seq_len = num_patches + 1;
        let patch_dim = 3 * patch_size * patch_size;
        let h = self.hidden_dim;
        let inter = self.intermediate_dim;
        let head_dim = h / self.num_heads;
        let attn_scale = 1.0 / (head_dim as f32).sqrt();

        self.arena.reset();
        let total_floats = 3 * img_size * img_size
            + num_patches * patch_dim
            + num_patches * h
            + seq_len * h * 11
            + self.num_heads * seq_len * seq_len
            + seq_len * inter
            + h;
        let buf = self.arena.alloc_f32(total_floats)?;

        let (planar, rest) = buf.split_at_mut(3 * img_size * img_size);
        let (patch_matrix, rest) = rest.split_at_mut(num_patches * patch_dim);
        let (patch_embeds, rest) = rest.split_at_mut(num_patches * h);
        let (h_cur, rest) = rest.split_at_mut(seq_len * h);
        let (h_norm, rest) = rest.split_at_mut(seq_len * h);
        let (q, rest) = rest.split_at_mut(seq_len * h);
        let (k, rest) = rest.split_at_mut(seq_len * h);
        let (v, rest) = rest.split_at_mut(seq_len * h);
        let (q_trans, rest) = rest.split_at_mut(seq_len * h);
        let (k_trans, rest) = rest.split_at_mut(seq_len * h);
        let (v_trans, rest) = rest.split_at_mut(seq_len * h);
        let (attn_out_trans, rest) = rest.split_at_mut(seq_len * h);
        let (attn_out, rest) = rest.split_at_mut(seq_len * h);
        let (attn_proj, rest) = rest.split_at_mut(seq_len * h);
        let (scores, rest) = rest.split_at_mut(self.num_heads * seq_len * seq_len);
        let (mlp_int, cls_vec) = rest.split_at_mut(seq_len * inter);

        resize_normalize_planar(&img, planar, img_size, img_size, CLIP_MEAN, CLIP_STD);
        extract_patches(planar, patch_matrix, img_size, img_size, patch_size);

        let pool = Some(self.pool.as_ref());
        let proj_w = self.file.require_tensor("vision_model.embeddings.patch_embedding.weight")?;
        gemm(patch_embeds, patch_matrix, proj_w, None, num_patches, h, patch_dim, pool);

        let cls_tok = self.file.require_tensor("vision_model.embeddings.class_embedding")?.as_f32()?;
        h_cur[..h].copy_from_slice(&cls_tok[..h]);
        h_cur[h..seq_len * h].copy_from_slice(patch_embeds);

        let pos_emb = self.file.require_tensor("vision_model.embeddings.position_embedding.weight")?.as_f32()?;
        vec_add_inplace(h_cur, &pos_emb[..seq_len * h]);

        if let Some(pre_w) = self.file.tensor("vision_model.pre_layrnorm.weight").map(|w| w.as_f32()).transpose()? {
            let pre_b = self.file.tensor("vision_model.pre_layrnorm.bias").map(|w| w.as_f32()).transpose()?;
            h_norm.copy_from_slice(h_cur);
            layernorm(h_cur, h_norm, Some(pre_w), pre_b, seq_len, h, self.eps);
        }

        for l in 0..self.num_layers {
            let ln1_w = self.file.tensor(&format!("vision_model.encoder.layers.{l}.layer_norm1.weight")).map(|w| w.as_f32()).transpose()?;
            let ln1_b = self.file.tensor(&format!("vision_model.encoder.layers.{l}.layer_norm1.bias")).map(|w| w.as_f32()).transpose()?;
            layernorm(h_norm, h_cur, ln1_w, ln1_b, seq_len, h, self.eps);

            let qw = self.file.require_tensor(&format!("vision_model.encoder.layers.{l}.self_attn.q_proj.weight"))?;
            let qb = self.file.tensor(&format!("vision_model.encoder.layers.{l}.self_attn.q_proj.bias")).map(|w| w.as_f32()).transpose()?;
            gemm(q, h_norm, qw, qb, seq_len, h, h, pool);

            let kw = self.file.require_tensor(&format!("vision_model.encoder.layers.{l}.self_attn.k_proj.weight"))?;
            let kb = self.file.tensor(&format!("vision_model.encoder.layers.{l}.self_attn.k_proj.bias")).map(|w| w.as_f32()).transpose()?;
            gemm(k, h_norm, kw, kb, seq_len, h, h, pool);

            let vw = self.file.require_tensor(&format!("vision_model.encoder.layers.{l}.self_attn.v_proj.weight"))?;
            let vb = self.file.tensor(&format!("vision_model.encoder.layers.{l}.self_attn.v_proj.bias")).map(|w| w.as_f32()).transpose()?;
            gemm(v, h_norm, vw, vb, seq_len, h, h, pool);

            for s in 0..seq_len {
                for nh in 0..self.num_heads {
                    let src = (s * self.num_heads + nh) * head_dim;
                    let dst = (nh * seq_len + s) * head_dim;
                    q_trans[dst..dst + head_dim].copy_from_slice(&q[src..src + head_dim]);
                    k_trans[dst..dst + head_dim].copy_from_slice(&k[src..src + head_dim]);
                    v_trans[dst..dst + head_dim].copy_from_slice(&v[src..src + head_dim]);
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
                head_dim,
                attn_scale,
                false,
                None,
                pool,
            );

            for nh in 0..self.num_heads {
                for s in 0..seq_len {
                    let src = (nh * seq_len + s) * head_dim;
                    let dst = (s * self.num_heads + nh) * head_dim;
                    attn_out[dst..dst + head_dim]
                        .copy_from_slice(&attn_out_trans[src..src + head_dim]);
                }
            }

            let ow = self.file.require_tensor(&format!("vision_model.encoder.layers.{l}.self_attn.out_proj.weight"))?;
            let ob = self.file.tensor(&format!("vision_model.encoder.layers.{l}.self_attn.out_proj.bias")).map(|w| w.as_f32()).transpose()?;
            gemm(attn_proj, attn_out, ow, ob, seq_len, h, h, pool);
            vec_add_inplace(h_cur, attn_proj);

            let ln2_w = self.file.tensor(&format!("vision_model.encoder.layers.{l}.layer_norm2.weight")).map(|w| w.as_f32()).transpose()?;
            let ln2_b = self.file.tensor(&format!("vision_model.encoder.layers.{l}.layer_norm2.bias")).map(|w| w.as_f32()).transpose()?;
            layernorm(h_norm, h_cur, ln2_w, ln2_b, seq_len, h, self.eps);

            let fc1_w = self.file.require_tensor(&format!("vision_model.encoder.layers.{l}.mlp.fc1.weight"))?;
            let fc1_b = self.file.tensor(&format!("vision_model.encoder.layers.{l}.mlp.fc1.bias")).map(|w| w.as_f32()).transpose()?;
            gemm(mlp_int, h_norm, fc1_w, fc1_b, seq_len, inter, h, pool);
            gelu(mlp_int);

            let fc2_w = self.file.require_tensor(&format!("vision_model.encoder.layers.{l}.mlp.fc2.weight"))?;
            let fc2_b = self.file.tensor(&format!("vision_model.encoder.layers.{l}.mlp.fc2.bias")).map(|w| w.as_f32()).transpose()?;
            gemm(attn_proj, mlp_int, fc2_w, fc2_b, seq_len, h, inter, pool);
            vec_add_inplace(h_cur, attn_proj);
        }

        if let Some(post_w) = self.file.tensor("vision_model.post_layernorm.weight").map(|w| w.as_f32()).transpose()? {
            let post_b = self.file.tensor("vision_model.post_layernorm.bias").map(|w| w.as_f32()).transpose()?;
            layernorm(cls_vec, &h_cur[..h], Some(post_w), post_b, 1, h, self.eps);
        } else {
            cls_vec.copy_from_slice(&h_cur[..h]);
        }

        let vproj = self.file.require_tensor("visual_projection.weight")?;
        gemm(out, cls_vec, vproj, None, 1, CLIP_EMBED_DIM, h, pool);
        l2_normalize(&mut out[..CLIP_EMBED_DIM]);
        Ok(())
    }

    fn encode_text_str(&mut self, text: &str, out: &mut [f32]) -> Result<()> {
        let tok = self
            .tok
            .as_ref()
            .ok_or_else(|| Error::Format("Missing CLIP BPE tokenizer".into()))?
            .clone();
        let tokens = tok.encode_clip(text, 77);
        if tokens.is_empty() {
            return Err(Error::InvalidInput("Empty CLIP tokenization".into()));
        }
        let num_tokens = tokens.len();
        let h = self.hidden_dim;
        let inter = self.intermediate_dim;
        let head_dim = h / self.num_dec_heads;
        let attn_scale = 1.0 / (head_dim as f32).sqrt();

        self.arena.reset();
        let total_floats = num_tokens * h * 12
            + self.num_dec_heads * num_tokens * num_tokens
            + num_tokens * inter
            + h;
        let buf = self.arena.alloc_f32(total_floats)?;

        let (th_cur, rest) = buf.split_at_mut(num_tokens * h);
        let (pos_emb, rest) = rest.split_at_mut(num_tokens * h);
        let (th_norm, rest) = rest.split_at_mut(num_tokens * h);
        let (q, rest) = rest.split_at_mut(num_tokens * h);
        let (k, rest) = rest.split_at_mut(num_tokens * h);
        let (v, rest) = rest.split_at_mut(num_tokens * h);
        let (q_trans, rest) = rest.split_at_mut(num_tokens * h);
        let (k_trans, rest) = rest.split_at_mut(num_tokens * h);
        let (v_trans, rest) = rest.split_at_mut(num_tokens * h);
        let (attn_out_trans, rest) = rest.split_at_mut(num_tokens * h);
        let (attn_out, rest) = rest.split_at_mut(num_tokens * h);
        let (attn_proj, rest) = rest.split_at_mut(num_tokens * h);
        let (scores, rest) = rest.split_at_mut(self.num_dec_heads * num_tokens * num_tokens);
        let (mlp_int, eos_vec) = rest.split_at_mut(num_tokens * inter);

        let wte = self.file.require_tensor("text_model.embeddings.token_embedding.weight")?;
        let wpe = self.file.require_tensor("text_model.embeddings.position_embedding.weight")?;
        embedding_lookup(th_cur, &tokens, wte, h);
        let pos_ids: Vec<u32> = (0..num_tokens as u32).collect();
        embedding_lookup(pos_emb, &pos_ids, wpe, h);
        vec_add_inplace(th_cur, pos_emb);

        let pool = Some(self.pool.as_ref());

        for l in 0..self.num_dec_layers {
            let ln1_w = self.file.tensor(&format!("text_model.encoder.layers.{l}.layer_norm1.weight")).map(|w| w.as_f32()).transpose()?;
            let ln1_b = self.file.tensor(&format!("text_model.encoder.layers.{l}.layer_norm1.bias")).map(|w| w.as_f32()).transpose()?;
            layernorm(th_norm, th_cur, ln1_w, ln1_b, num_tokens, h, self.eps);

            let qw = self.file.require_tensor(&format!("text_model.encoder.layers.{l}.self_attn.q_proj.weight"))?;
            let qb = self.file.tensor(&format!("text_model.encoder.layers.{l}.self_attn.q_proj.bias")).map(|w| w.as_f32()).transpose()?;
            gemm(q, th_norm, qw, qb, num_tokens, h, h, pool);

            let kw = self.file.require_tensor(&format!("text_model.encoder.layers.{l}.self_attn.k_proj.weight"))?;
            let kb = self.file.tensor(&format!("text_model.encoder.layers.{l}.self_attn.k_proj.bias")).map(|w| w.as_f32()).transpose()?;
            gemm(k, th_norm, kw, kb, num_tokens, h, h, pool);

            let vw = self.file.require_tensor(&format!("text_model.encoder.layers.{l}.self_attn.v_proj.weight"))?;
            let vb = self.file.tensor(&format!("text_model.encoder.layers.{l}.self_attn.v_proj.bias")).map(|w| w.as_f32()).transpose()?;
            gemm(v, th_norm, vw, vb, num_tokens, h, h, pool);

            for s in 0..num_tokens {
                for nh in 0..self.num_dec_heads {
                    let src = (s * self.num_dec_heads + nh) * head_dim;
                    let dst = (nh * num_tokens + s) * head_dim;
                    q_trans[dst..dst + head_dim].copy_from_slice(&q[src..src + head_dim]);
                    k_trans[dst..dst + head_dim].copy_from_slice(&k[src..src + head_dim]);
                    v_trans[dst..dst + head_dim].copy_from_slice(&v[src..src + head_dim]);
                }
            }

            attention(
                attn_out_trans,
                Some(scores),
                q_trans,
                k_trans,
                v_trans,
                1,
                self.num_dec_heads,
                num_tokens,
                num_tokens,
                head_dim,
                attn_scale,
                true,
                None,
                pool,
            );

            for nh in 0..self.num_dec_heads {
                for s in 0..num_tokens {
                    let src = (nh * num_tokens + s) * head_dim;
                    let dst = (s * self.num_dec_heads + nh) * head_dim;
                    attn_out[dst..dst + head_dim]
                        .copy_from_slice(&attn_out_trans[src..src + head_dim]);
                }
            }

            let ow = self.file.require_tensor(&format!("text_model.encoder.layers.{l}.self_attn.out_proj.weight"))?;
            let ob = self.file.tensor(&format!("text_model.encoder.layers.{l}.self_attn.out_proj.bias")).map(|w| w.as_f32()).transpose()?;
            gemm(attn_proj, attn_out, ow, ob, num_tokens, h, h, pool);
            vec_add_inplace(th_cur, attn_proj);

            let ln2_w = self.file.tensor(&format!("text_model.encoder.layers.{l}.layer_norm2.weight")).map(|w| w.as_f32()).transpose()?;
            let ln2_b = self.file.tensor(&format!("text_model.encoder.layers.{l}.layer_norm2.bias")).map(|w| w.as_f32()).transpose()?;
            layernorm(th_norm, th_cur, ln2_w, ln2_b, num_tokens, h, self.eps);

            let fc1_w = self.file.require_tensor(&format!("text_model.encoder.layers.{l}.mlp.fc1.weight"))?;
            let fc1_b = self.file.tensor(&format!("text_model.encoder.layers.{l}.mlp.fc1.bias")).map(|w| w.as_f32()).transpose()?;
            gemm(mlp_int, th_norm, fc1_w, fc1_b, num_tokens, inter, h, pool);
            gelu(mlp_int);

            let fc2_w = self.file.require_tensor(&format!("text_model.encoder.layers.{l}.mlp.fc2.weight"))?;
            let fc2_b = self.file.tensor(&format!("text_model.encoder.layers.{l}.mlp.fc2.bias")).map(|w| w.as_f32()).transpose()?;
            gemm(attn_proj, mlp_int, fc2_w, fc2_b, num_tokens, h, inter, pool);
            vec_add_inplace(th_cur, attn_proj);
        }

        if let Some(fln_w) = self.file.tensor("text_model.final_layer_norm.weight").map(|w| w.as_f32()).transpose()? {
            let fln_b = self.file.tensor("text_model.final_layer_norm.bias").map(|w| w.as_f32()).transpose()?;
            th_norm.copy_from_slice(th_cur);
            layernorm(th_cur, th_norm, Some(fln_w), fln_b, num_tokens, h, self.eps);
        }

        let eos_idx = tokens
            .iter()
            .position(|&t| t == 49407)
            .unwrap_or(num_tokens - 1);
        eos_vec.copy_from_slice(&th_cur[eos_idx * h..(eos_idx + 1) * h]);

        let tproj = self.file.require_tensor("text_projection.weight")?;
        gemm(out, eos_vec, tproj, None, 1, CLIP_EMBED_DIM, h, pool);
        l2_normalize(&mut out[..CLIP_EMBED_DIM]);
        Ok(())
    }
}

fn l2_normalize(v: &mut [f32]) {
    let norm: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let norm = norm.sqrt();
    if norm > 1e-12 {
        let inv = (1.0 / norm) as f32;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

impl Architecture for ClipModel {
    fn info(&self) -> &'static ArchInfo {
        arch_info(ArchId::Clip)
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

    fn zero_shot(&mut self) -> Option<&mut dyn ZeroShotClassifier> {
        Some(self)
    }
}

impl Embedder for ClipModel {
    fn embedding_dim(&self) -> usize {
        CLIP_EMBED_DIM
    }

    fn embed_text(&mut self, text: &str, out: &mut [f32]) -> Result<()> {
        if out.len() < CLIP_EMBED_DIM {
            return Err(Error::InvalidInput("Output embedding buffer too small".into()));
        }
        self.encode_text_str(text, &mut out[..CLIP_EMBED_DIM])
    }

    fn embed_image(&mut self, image_bytes: &[u8], out: &mut [f32]) -> Result<()> {
        if out.len() < CLIP_EMBED_DIM {
            return Err(Error::InvalidInput("Output embedding buffer too small".into()));
        }
        self.encode_image_bytes(image_bytes, &mut out[..CLIP_EMBED_DIM])
    }
}

impl ZeroShotClassifier for ClipModel {
    fn zero_shot(&mut self, image_bytes: &[u8], labels: &[&str]) -> Result<Vec<Classification>> {
        if labels.is_empty() {
            return Ok(Vec::new());
        }
        let mut img_emb = [0.0f32; CLIP_EMBED_DIM];
        self.encode_image_bytes(image_bytes, &mut img_emb)?;

        let logit_scale = self
            .file
            .tensor("logit_scale")
            .and_then(|w| w.as_f32().ok())
            .and_then(|s| s.first().copied())
            .map(|v| v.exp().min(100.0))
            .unwrap_or(100.0);

        let mut logits = vec![0.0f32; labels.len()];
        let mut txt_emb = [0.0f32; CLIP_EMBED_DIM];
        for (i, lbl) in labels.iter().enumerate() {
            let prompt = format!("a photo of a {lbl}");
            self.encode_text_str(&prompt, &mut txt_emb)?;
            let dot: f32 = img_emb.iter().zip(txt_emb.iter()).map(|(a, b)| a * b).sum();
            logits[i] = dot * logit_scale;
        }
        softmax(&mut logits, 1, labels.len());

        let mut results: Vec<Classification> = labels
            .iter()
            .enumerate()
            .map(|(i, lbl)| Classification {
                class_id: i,
                score: logits[i],
                label: (*lbl).to_owned(),
            })
            .collect();
        results.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        Ok(results)
    }
}
