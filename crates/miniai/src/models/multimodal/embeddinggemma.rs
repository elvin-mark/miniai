use crate::arch::{ArchInfo, Architecture, Embedder, arch_info};
use crate::arena::Arena;
use crate::error::{Error, Result};
use crate::format::ArchId;
use crate::kernels::{attention, gelu, gemm, layernorm, rmsnorm, silu, softmax};
use crate::model_file::ModelFile;
use crate::models::common::{embedding_lookup, rope, vec_add_inplace};
use crate::processing::audio::{
    MelFilterbank, compute_log_mel_spectrogram, fft_radix2, load_wav_bytes,
};
use crate::processing::image::{decode_image, resize_normalize_planar};
use crate::processing::tokenizer::TextTokenizer;
use crate::processing::tokenizer::bpe::BpeTokenizer;
use crate::tensor::Weight;
use crate::threadpool::ThreadPool;
use std::sync::Arc;

const DEFAULT_OUT_DIM: usize = 768;

pub struct EmbeddingGemmaModel {
    file: ModelFile,
    pool: Arc<ThreadPool>,
    tok: Option<Arc<dyn TextTokenizer>>,
    arena: Arena,
    hidden_dim: usize,
    num_layers: usize,
    intermediate_dim: usize,
    eps: f32,
}

fn eg_tensor<'a>(file: &'a ModelFile, name: &str) -> Option<Weight<'a>> {
    if let Some(w) = file.tensor(name) {
        return Some(w);
    }
    for prefix in [
        "language_model.",
        "model.",
        "language_model.model.",
        "text_model.",
        "encoder.",
    ] {
        let full = format!("{prefix}{name}");
        if let Some(w) = file.tensor(&full) {
            return Some(w);
        }
        if full.len() > 63
            && let Some(w) = file.tensor(&full[..63])
        {
            return Some(w);
        }
    }
    None
}

fn eg_f32<'a>(file: &'a ModelFile, name: &str) -> Option<&'a [f32]> {
    eg_tensor(file, name).and_then(|w| w.as_f32().ok())
}

impl EmbeddingGemmaModel {
    pub fn load(file: ModelFile, pool: Arc<ThreadPool>) -> Result<Self> {
        let hdr = file.header();
        let mut hidden_dim = hdr.hidden_dim.max(1) as usize;
        if let Some(w) = eg_tensor(&file, "embed_tokens.weight")
            && w.ndim >= 2
            && w.shape[1] > 0
        {
            hidden_dim = w.shape[1] as usize;
        }
        let mut num_layers = hdr.num_layers.max(1) as usize;
        for l in 0..128 {
            if eg_tensor(&file, &format!("layers.{l}.input_layernorm.weight")).is_none() {
                if l > 0 {
                    num_layers = l;
                }
                break;
            }
        }
        let mut intermediate_dim = if hdr.intermediate_dim > 0 {
            hdr.intermediate_dim as usize
        } else {
            4 * hidden_dim
        };
        if let Some(w) = eg_tensor(&file, "layers.0.mlp.gate_proj.weight")
            && w.ndim >= 2
            && w.shape[0] > 0
        {
            intermediate_dim = w.shape[0] as usize;
        }
        let eps = if hdr.layer_norm_eps > 0.0 {
            hdr.layer_norm_eps
        } else {
            1e-6
        };
        let tok = file.split_bpe_vocab_and_merges().map(|(v, m)| {
            Arc::new(BpeTokenizer::from_buffers(v, m)) as Arc<dyn TextTokenizer>
        });

        Ok(Self {
            file,
            pool,
            tok,
            arena: Arena::new(256 * 1024 * 1024)?,
            hidden_dim,
            num_layers,
            intermediate_dim,
            eps,
        })
    }

    pub fn embed_tokens(&mut self, tokens: &[u32], out_dim: usize) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(Error::InvalidInput("Empty token sequence".into()));
        }
        let seq_len = tokens.len();
        let h = self.hidden_dim;
        let wte = eg_tensor(&self.file, "embed_tokens.weight")
            .ok_or_else(|| Error::Format("Missing embed_tokens.weight".into()))?;
        let mut init_x = vec![0.0f32; seq_len * h];
        embedding_lookup(&mut init_x, tokens, wte, h);
        let embed_scale = (h as f32).sqrt();
        for v in &mut init_x {
            *v *= embed_scale;
        }
        self.forward_lm_embeddings(&init_x, seq_len, out_dim)
    }

    fn forward_lm_embeddings(
        &mut self,
        init_x: &[f32],
        seq_len: usize,
        out_dim: usize,
    ) -> Result<Vec<f32>> {
        if seq_len == 0 {
            return Err(Error::InvalidInput("Empty sequence".into()));
        }
        let h = self.hidden_dim;
        let pool = Some(self.pool.as_ref());

        let mut max_q_dim = h;
        let mut max_kv_dim = h;
        let mut max_num_heads = (self.file.header().num_heads as usize).max(1);
        for l in 0..self.num_layers {
            let l_q = eg_tensor(&self.file, &format!("layers.{l}.self_attn.q_proj.weight"))
                .filter(|w| w.ndim >= 2)
                .map_or(h, |w| w.shape[0] as usize);
            let l_kv = eg_tensor(&self.file, &format!("layers.{l}.self_attn.k_proj.weight"))
                .filter(|w| w.ndim >= 2)
                .map_or(h, |w| w.shape[0] as usize);
            let l_hd = eg_tensor(&self.file, &format!("layers.{l}.self_attn.q_norm.weight"))
                .filter(|w| w.ndim >= 1 && w.shape[0] > 0)
                .map_or(256, |w| w.shape[0] as usize);
            max_q_dim = max_q_dim.max(l_q);
            max_kv_dim = max_kv_dim.max(l_kv);
            max_num_heads = max_num_heads.max((l_q / l_hd.max(1)).max(1));
        }

        let ple_proj = eg_tensor(&self.file, "ple.per_layer_model_projection.weight");
        let ple_norm = eg_f32(&self.file, "ple.per_layer_projection_norm.weight");
        let ple_dim = ple_norm.map_or(h, |w| w.len().max(1));
        let has_ple = ple_proj.is_some() && ple_norm.is_some();

        let ple_floats = if has_ple {
            seq_len * self.num_layers * ple_dim + seq_len * ple_dim + seq_len * h
        } else {
            0
        };
        let total_floats = seq_len * h * 4
            + seq_len * max_q_dim * 4
            + seq_len * max_kv_dim * 4
            + max_num_heads * seq_len * seq_len
            + seq_len * self.intermediate_dim * 2
            + ple_floats;

        self.arena.reset();
        let buf = self.arena.alloc_f32(total_floats)?;
        let (x, rest) = buf.split_at_mut(seq_len * h);
        x.copy_from_slice(&init_x[..seq_len * h]);

        let (norm_x, rest) = rest.split_at_mut(seq_len * h);
        let (proj_out, rest) = rest.split_at_mut(seq_len * h);
        let (mlp_down, rest) = rest.split_at_mut(seq_len * h);
        let (q, rest) = rest.split_at_mut(seq_len * max_q_dim);
        let (attn_out, rest) = rest.split_at_mut(seq_len * max_q_dim);
        let (q_trans, rest) = rest.split_at_mut(seq_len * max_q_dim);
        let (attn_trans, rest) = rest.split_at_mut(seq_len * max_q_dim);
        let (k, rest) = rest.split_at_mut(seq_len * max_kv_dim);
        let (v, rest) = rest.split_at_mut(seq_len * max_kv_dim);
        let (k_trans, rest) = rest.split_at_mut(seq_len * max_kv_dim);
        let (v_trans, rest) = rest.split_at_mut(seq_len * max_kv_dim);
        let (scores, rest) = rest.split_at_mut(max_num_heads * seq_len * seq_len);
        let (gate, rest) = rest.split_at_mut(seq_len * self.intermediate_dim);
        let (up, ple_slice) = rest.split_at_mut(seq_len * self.intermediate_dim);

        let (ple_all, mut ple_gate, mut ple_out) = if has_ple {
            let (pa, r1) = ple_slice.split_at_mut(seq_len * self.num_layers * ple_dim);
            let (pg, po) = r1.split_at_mut(seq_len * ple_dim);
            gemm(
                pa,
                x,
                ple_proj.unwrap(),
                None,
                seq_len,
                self.num_layers * ple_dim,
                h,
                pool,
            );
            let ple_scale = 1.0 / (h as f32).sqrt();
            for val in pa.iter_mut() {
                *val *= ple_scale;
            }
            let nw = ple_norm.unwrap();
            for s in 0..seq_len {
                for l in 0..self.num_layers {
                    let off = (s * self.num_layers + l) * ple_dim;
                    rmsnorm_inplace(&mut pa[off..off + ple_dim], nw, 1, ple_dim, self.eps);
                }
            }
            (Some(pa), Some(pg), Some(po))
        } else {
            (None, None, None)
        };

        for l in 0..self.num_layers {
            let l_q_dim = eg_tensor(&self.file, &format!("layers.{l}.self_attn.q_proj.weight"))
                .filter(|w| w.ndim >= 2)
                .map_or(h, |w| w.shape[0] as usize);
            let l_kv_dim = eg_tensor(&self.file, &format!("layers.{l}.self_attn.k_proj.weight"))
                .filter(|w| w.ndim >= 2)
                .map_or(h, |w| w.shape[0] as usize);
            let l_hd = eg_tensor(&self.file, &format!("layers.{l}.self_attn.q_norm.weight"))
                .filter(|w| w.ndim >= 1)
                .map_or(256, |w| w.shape[0] as usize)
                .clamp(1, l_q_dim.max(1));
            let l_heads = (l_q_dim / l_hd).max(1);
            let l_kv_heads = (l_kv_dim / l_hd).max(1);
            let theta = if l_hd == 512 { 1_000_000.0 } else { 10_000.0 };

            if let Some(nw) = eg_f32(&self.file, &format!("layers.{l}.input_layernorm.weight")) {
                rmsnorm(norm_x, x, Some(nw), seq_len, h, self.eps);
            } else {
                norm_x.copy_from_slice(x);
            }

            if let Some(qw) = eg_tensor(&self.file, &format!("layers.{l}.self_attn.q_proj.weight")) {
                gemm(&mut q[..seq_len * l_q_dim], norm_x, qw, None, seq_len, l_q_dim, h, pool);
            }
            if let Some(kw) = eg_tensor(&self.file, &format!("layers.{l}.self_attn.k_proj.weight")) {
                gemm(&mut k[..seq_len * l_kv_dim], norm_x, kw, None, seq_len, l_kv_dim, h, pool);
            }
            if let Some(vw) = eg_tensor(&self.file, &format!("layers.{l}.self_attn.v_proj.weight")) {
                gemm(&mut v[..seq_len * l_kv_dim], norm_x, vw, None, seq_len, l_kv_dim, h, pool);
            }

            if let Some(qn) = eg_f32(&self.file, &format!("layers.{l}.self_attn.q_norm.weight")) {
                for s in 0..seq_len {
                    rmsnorm_inplace(
                        &mut q[s * l_q_dim..(s + 1) * l_q_dim],
                        qn,
                        l_heads,
                        l_hd,
                        self.eps,
                    );
                }
            }
            if let Some(kn) = eg_f32(&self.file, &format!("layers.{l}.self_attn.k_norm.weight")) {
                for s in 0..seq_len {
                    rmsnorm_inplace(
                        &mut k[s * l_kv_dim..(s + 1) * l_kv_dim],
                        kn,
                        l_kv_heads,
                        l_hd,
                        self.eps,
                    );
                }
            }

            // V unit RMSNorm (with_scale=False)
            for s in 0..seq_len {
                for hd in 0..l_kv_heads {
                    let vh = &mut v[s * l_kv_dim + hd * l_hd..s * l_kv_dim + (hd + 1) * l_hd];
                    let sum_sq: f64 = vh.iter().map(|&val| f64::from(val) * f64::from(val)).sum();
                    let inv_rms = 1.0 / ((sum_sq / l_hd as f64) as f32 + self.eps).sqrt();
                    for val in vh.iter_mut() {
                        *val *= inv_rms;
                    }
                }
            }

            for s in 0..seq_len {
                rope(&mut q[s * l_q_dim..(s + 1) * l_q_dim], l_heads, l_hd, s, theta);
                rope(&mut k[s * l_kv_dim..(s + 1) * l_kv_dim], l_kv_heads, l_hd, s, theta);
            }

            for s in 0..seq_len {
                for hd in 0..l_heads {
                    let src = s * l_q_dim + hd * l_hd;
                    let dst = (hd * seq_len + s) * l_hd;
                    q_trans[dst..dst + l_hd].copy_from_slice(&q[src..src + l_hd]);
                }
                for hd in 0..l_kv_heads {
                    let src = s * l_kv_dim + hd * l_hd;
                    let dst = (hd * seq_len + s) * l_hd;
                    k_trans[dst..dst + l_hd].copy_from_slice(&k[src..src + l_hd]);
                    v_trans[dst..dst + l_hd].copy_from_slice(&v[src..src + l_hd]);
                }
            }

            let kv_group = (l_heads / l_kv_heads).max(1);
            for hd in 0..l_heads {
                let kv_h = (hd / kv_group) % l_kv_heads;
                let q_head = &q_trans[hd * seq_len * l_hd..(hd + 1) * seq_len * l_hd];
                let k_head = &k_trans[kv_h * seq_len * l_hd..(kv_h + 1) * seq_len * l_hd];
                let v_head = &v_trans[kv_h * seq_len * l_hd..(kv_h + 1) * seq_len * l_hd];
                let s_head = &mut scores[hd * seq_len * seq_len..(hd + 1) * seq_len * seq_len];
                let out_head = &mut attn_trans[hd * seq_len * l_hd..(hd + 1) * seq_len * l_hd];
                attention(
                    out_head,
                    Some(s_head),
                    q_head,
                    k_head,
                    v_head,
                    1,
                    1,
                    seq_len,
                    seq_len,
                    l_hd,
                    1.0,
                    false,
                    None,
                    pool,
                );
            }

            for hd in 0..l_heads {
                for s in 0..seq_len {
                    let src = (hd * seq_len + s) * l_hd;
                    let dst = s * l_q_dim + hd * l_hd;
                    attn_out[dst..dst + l_hd].copy_from_slice(&attn_trans[src..src + l_hd]);
                }
            }

            if let Some(ow) = eg_tensor(&self.file, &format!("layers.{l}.self_attn.o_proj.weight")) {
                gemm(proj_out, &attn_out[..seq_len * l_q_dim], ow, None, seq_len, h, l_q_dim, pool);
            } else {
                proj_out.copy_from_slice(&attn_out[..seq_len * h]);
            }
            if let Some(pan) = eg_f32(&self.file, &format!("layers.{l}.post_attention_layernorm.weight")) {
                rmsnorm_inplace(proj_out, pan, seq_len, h, self.eps);
            }
            vec_add_inplace(x, proj_out);

            if let Some(pfn) = eg_f32(&self.file, &format!("layers.{l}.pre_feedforward_layernorm.weight")) {
                rmsnorm(norm_x, x, Some(pfn), seq_len, h, self.eps);
            } else {
                norm_x.copy_from_slice(x);
            }

            if let (Some(gw), Some(uw), Some(dw)) = (
                eg_tensor(&self.file, &format!("layers.{l}.mlp.gate_proj.weight")),
                eg_tensor(&self.file, &format!("layers.{l}.mlp.up_proj.weight")),
                eg_tensor(&self.file, &format!("layers.{l}.mlp.down_proj.weight")),
            ) {
                gemm(gate, norm_x, gw, None, seq_len, self.intermediate_dim, h, pool);
                gemm(up, norm_x, uw, None, seq_len, self.intermediate_dim, h, pool);
                gelu(gate);
                for (g, &u) in gate.iter_mut().zip(up.iter()) {
                    *g *= u;
                }
                gemm(mlp_down, gate, dw, None, seq_len, h, self.intermediate_dim, pool);
                if let Some(pffn) =
                    eg_f32(&self.file, &format!("layers.{l}.post_feedforward_layernorm.weight"))
                {
                    rmsnorm_inplace(mlp_down, pffn, seq_len, h, self.eps);
                }
                vec_add_inplace(x, mlp_down);
            }

            if let (Some(pgw), Some(ppw), Some(pnw), Some(pa), Some(pg), Some(po)) = (
                eg_tensor(&self.file, &format!("layers.{l}.ple_block.per_layer_input_gate.weight")),
                eg_tensor(&self.file, &format!("layers.{l}.ple_block.per_layer_projection.weight")),
                eg_f32(&self.file, &format!("layers.{l}.ple_block.post_per_layer_input_norm.weight"))
                    .or_else(|| eg_f32(&self.file, &format!("layers.{l}.ple_block.post_per_layer_input_norm.wei")))
                    .or_else(|| eg_f32(&self.file, &format!("layers.{l}.ple_block.post_per_layer_input_norm.we"))),
                ple_all.as_deref(),
                ple_gate.as_deref_mut(),
                ple_out.as_deref_mut(),
            ) {
                gemm(pg, x, pgw, None, seq_len, ple_dim, h, pool);
                gelu(pg);
                for s in 0..seq_len {
                    let l_ple = &pa[(s * self.num_layers + l) * ple_dim..];
                    for d in 0..ple_dim {
                        pg[s * ple_dim + d] *= l_ple[d];
                    }
                }
                gemm(po, pg, ppw, None, seq_len, h, ple_dim, pool);
                rmsnorm_inplace(po, pnw, seq_len, h, self.eps);
                vec_add_inplace(x, po);
            }

            if let Some(ls) = eg_f32(&self.file, &format!("layers.{l}.layer_scalar"))
                && !ls.is_empty()
            {
                let sc = ls[0];
                for v in x.iter_mut() {
                    *v *= sc;
                }
            }
        }

        if let Some(fnw) = eg_f32(&self.file, "norm.weight") {
            rmsnorm_inplace(x, fnw, seq_len, h, self.eps);
        }

        let mut pooled = vec![0.0f32; h];
        let inv_seq = 1.0 / seq_len as f32;
        for d in 0..h {
            let mut acc = 0.0f64;
            for s in 0..seq_len {
                acc += f64::from(x[s * h + d]);
            }
            pooled[d] = (acc as f32) * inv_seq;
        }

        let _ = (seq_len, h);

        let proj_e = eg_tensor(&self.file, "text_projection.weight")
            .or_else(|| eg_tensor(&self.file, "text_projection"))
            .or_else(|| eg_tensor(&self.file, "embedding_projection.weight"));

        let final_vec = if let Some(pw) = proj_e
            && pw.ndim >= 2
            && pw.shape[1] as usize == h
        {
            let p_out_dim = pw.shape[0] as usize;
            let mut projected = vec![0.0f32; p_out_dim];
            gemm(&mut projected, &pooled, pw, None, 1, p_out_dim, h, pool);
            projected
        } else {
            pooled
        };

        let target = if out_dim > 0 { out_dim } else { DEFAULT_OUT_DIM };
        let dim = target.min(final_vec.len());
        let sum_sq: f64 = final_vec[..dim]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum();
        let mut out = vec![0.0f32; target];
        if sum_sq > 0.0 {
            let inv = 1.0 / (sum_sq.sqrt() as f32);
            for i in 0..dim {
                out[i] = final_vec[i] * inv;
            }
        }
        Ok(out)
    }

    pub fn embed_image_bytes(&mut self, image_bytes: &[u8], out_dim: usize) -> Result<Vec<f32>> {
        let has_full_vit = eg_tensor(
            &self.file,
            "vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight",
        )
        .is_some()
            || eg_tensor(&self.file, "encoder.layers.0.self_attn.q_proj.linear.weight").is_some();

        if has_full_vit {
            let (lm_seq, n_total) = self.encode_image_tokens(image_bytes)?;
            return self.forward_lm_embeddings(&lm_seq, n_total, out_dim);
        }

        let img = decode_image(image_bytes)?;
        let pool = Some(self.pool.as_ref());
        let img_size = 224usize;
        let patch_size = 16usize;
        let patch_grid = img_size / patch_size;
        let num_patches = patch_grid * patch_grid;
        let patch_dim = 3 * patch_size * patch_size;

        let patch_proj_w = eg_tensor(&self.file, "vision_tower.patch_embedder.input_proj.weight")
            .or_else(|| eg_tensor(&self.file, "patch_embedder.input_proj.weight"))
            .or_else(|| eg_tensor(&self.file, "vision_model.embeddings.patch_embedding.weight"))
            .or_else(|| eg_tensor(&self.file, "vision_tower.patch_embedding.weight"))
            .or_else(|| eg_tensor(&self.file, "vision_projection.weight"));
        let v_hidden = patch_proj_w
            .filter(|w| w.ndim >= 2)
            .map_or_else(|| self.hidden_dim.max(1), |w| w.shape[0] as usize);

        let mut planar = vec![0.0f32; 3 * img_size * img_size];
        resize_normalize_planar(
            &img,
            &mut planar,
            img_size,
            img_size,
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
        );

        let mut patch_flat = vec![0.0f32; num_patches * patch_dim];
        for py in 0..patch_grid {
            for px in 0..patch_grid {
                let p_idx = py * patch_grid + px;
                let dst = &mut patch_flat[p_idx * patch_dim..(p_idx + 1) * patch_dim];
                let mut idx = 0;
                for c in 0..3 {
                    let plane = &planar[c * img_size * img_size..];
                    for y in 0..patch_size {
                        let src_off = (py * patch_size + y) * img_size + px * patch_size;
                        dst[idx..idx + patch_size].copy_from_slice(&plane[src_off..src_off + patch_size]);
                        idx += patch_size;
                    }
                }
            }
        }

        let mut h = vec![0.0f32; num_patches * v_hidden];
        if let Some(pw) = patch_proj_w {
            gemm(&mut h, &patch_flat, pw, None, num_patches, v_hidden, patch_dim, pool);
        } else {
            for p in 0..num_patches {
                for d in 0..v_hidden {
                    h[p * v_hidden + d] = patch_flat[p * patch_dim + (d % patch_dim)];
                }
            }
        }

        if let Some(pos_w) = eg_tensor(&self.file, "vision_tower.patch_embedder.position_embedding_table")
            .or_else(|| eg_tensor(&self.file, "patch_embedder.position_embedding_table"))
            && pos_w.ndim >= 3
            && pos_w.shape[0] == 2
            && let Ok(tbl) = pos_w.as_f32()
        {
            let max_pos = pos_w.shape[1] as usize;
            let table_x = &tbl[..max_pos * v_hidden];
            let table_y = &tbl[max_pos * v_hidden..];
            for py in 0..patch_grid {
                let py_emb = &table_y[(py % max_pos) * v_hidden..];
                for px in 0..patch_grid {
                    let p = py * patch_grid + px;
                    let px_emb = &table_x[(px % max_pos) * v_hidden..];
                    let hp = &mut h[p * v_hidden..(p + 1) * v_hidden];
                    for d in 0..v_hidden {
                        hp[d] += px_emb[d] + py_emb[d];
                    }
                }
            }
        } else if let Some(pos_w) = eg_f32(&self.file, "vision_model.embeddings.position_embedding.weight")
            && pos_w.len() >= num_patches * v_hidden
        {
            vec_add_inplace(&mut h, &pos_w[..num_patches * v_hidden]);
        }

        let mut pooled = vec![0.0f32; v_hidden];
        let inv_p = 1.0 / num_patches as f32;
        for d in 0..v_hidden {
            let mut acc = 0.0f64;
            for p in 0..num_patches {
                acc += f64::from(h[p * v_hidden + d]);
            }
            pooled[d] = (acc as f32) * inv_p;
        }

        let p1 = eg_tensor(&self.file, "embed_vision.embedding_projection.weight")
            .or_else(|| eg_tensor(&self.file, "embed_vision.embedding_projection"));
        let final_vec = if let Some(p1_w) = p1
            && p1_w.ndim >= 2
        {
            let out1 = p1_w.shape[0] as usize;
            let in1 = p1_w.shape[1] as usize;
            let mut mid = vec![0.0f32; out1];
            gemm(&mut mid, &pooled, p1_w, None, 1, out1, in1, pool);
            if let Some(p2_w) = eg_tensor(&self.file, "embedding_projection.weight")
                && p2_w.ndim >= 2
            {
                let out2 = p2_w.shape[0] as usize;
                let in2 = p2_w.shape[1] as usize;
                let mut out_v = vec![0.0f32; out2];
                gemm(&mut out_v, &mid, p2_w, None, 1, out2, in2, pool);
                out_v
            } else {
                mid
            }
        } else if let Some(vp_w) = eg_tensor(&self.file, "vision_projection.weight")
            && vp_w.ndim >= 2
        {
            let out_v_dim = vp_w.shape[0] as usize;
            let in_v_dim = vp_w.shape[1] as usize;
            let mut out_v = vec![0.0f32; out_v_dim];
            gemm(&mut out_v, &pooled, vp_w, None, 1, out_v_dim, in_v_dim, pool);
            out_v
        } else {
            pooled
        };

        let target = if out_dim > 0 { out_dim } else { DEFAULT_OUT_DIM };
        let dim = target.min(final_vec.len());
        let sum_sq: f64 = final_vec[..dim]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum();
        let mut out = vec![0.0f32; target];
        if sum_sq > 0.0 {
            let inv = 1.0 / (sum_sq.sqrt() as f32);
            for i in 0..dim {
                out[i] = final_vec[i] * inv;
            }
        }
        Ok(out)
    }

    fn encode_image_tokens(&mut self, image_bytes: &[u8]) -> Result<(Vec<f32>, usize)> {
        encode_gemma4_image_tokens(
            &self.file,
            &mut self.arena,
            &self.pool,
            self.hidden_dim,
            self.eps,
            image_bytes,
        )
    }

    pub fn embed_audio_bytes(&mut self, wav_bytes: &[u8], out_dim: usize) -> Result<Vec<f32>> {
        let pcm = load_wav_bytes(wav_bytes)?;
        if pcm.samples.is_empty() {
            return Err(Error::InvalidInput("Empty audio payload".into()));
        }
        let has_conformer = eg_tensor(
            &self.file,
            "audio_tower.subsample_conv_projection.layer0.conv.weight",
        )
        .is_some();
        if has_conformer {
            let (lm_seq, n_total) = self.encode_audio_tokens(&pcm.samples)?;
            return self.forward_lm_embeddings(&lm_seq, n_total, out_dim);
        }

        let fb = MelFilterbank::whisper_default();
        let mel = compute_log_mel_spectrogram(&pcm, &fb);
        let n_mels = fb.n_mels;
        let n_frames = mel.len() / n_mels.max(1);
        if n_frames == 0 {
            return Err(Error::InvalidInput("Audio too short for mel spectrogram".into()));
        }
        let mut pooled_mel = vec![0.0f32; n_mels];
        let inv_f = 1.0 / n_frames as f32;
        for m in 0..n_mels {
            let mut acc = 0.0f64;
            for t in 0..n_frames {
                acc += f64::from(mel[m * n_frames + t]);
            }
            pooled_mel[m] = (acc as f32) * inv_f;
        }
        let pool = Some(self.pool.as_ref());
        let final_vec = if let Some(a1) = eg_tensor(&self.file, "embed_audio.embedding_projection.weight")
            && a1.ndim >= 2
        {
            let out1 = a1.shape[0] as usize;
            let in1 = a1.shape[1] as usize;
            let feat_in: Vec<f32> = (0..in1).map(|i| pooled_mel[i % n_mels]).collect();
            let mut mid = vec![0.0f32; out1];
            gemm(&mut mid, &feat_in, a1, None, 1, out1, in1, pool);
            if let Some(p2) = eg_tensor(&self.file, "embedding_projection.weight")
                && p2.ndim >= 2
            {
                let out2 = p2.shape[0] as usize;
                let in2 = p2.shape[1] as usize;
                let mut out_v = vec![0.0f32; out2];
                gemm(&mut out_v, &mid, p2, None, 1, out2, in2, pool);
                out_v
            } else {
                mid
            }
        } else if let Some(ap) = eg_tensor(&self.file, "audio_projection.weight")
            && ap.ndim >= 2
        {
            let out_a = ap.shape[0] as usize;
            let in_a = ap.shape[1] as usize;
            let feat_in: Vec<f32> = (0..in_a).map(|i| pooled_mel[i % n_mels]).collect();
            let mut out_v = vec![0.0f32; out_a];
            gemm(&mut out_v, &feat_in, ap, None, 1, out_a, in_a, pool);
            out_v
        } else {
            (0..DEFAULT_OUT_DIM).map(|i| pooled_mel[i % n_mels]).collect()
        };

        let target = if out_dim > 0 { out_dim } else { DEFAULT_OUT_DIM };
        let dim = target.min(final_vec.len());
        let sum_sq: f64 = final_vec[..dim]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum();
        let mut out = vec![0.0f32; target];
        if sum_sq > 0.0 {
            let inv = 1.0 / (sum_sq.sqrt() as f32);
            for i in 0..dim {
                out[i] = final_vec[i] * inv;
            }
        }
        Ok(out)
    }

    fn encode_audio_tokens(&mut self, pcm: &[f32]) -> Result<(Vec<f32>, usize)> {
        encode_gemma4_audio_tokens(
            &self.file,
            &self.pool,
            self.hidden_dim,
            pcm,
        )
    }
}

pub(crate) fn encode_gemma4_image_tokens(
    file: &ModelFile,
    arena: &mut Arena,
    pool: &ThreadPool,
    hidden_dim: usize,
    eps: f32,
    image_bytes: &[u8],
) -> Result<(Vec<f32>, usize)> {
    let img = decode_image(image_bytes)?;
    let pool = Some(pool);
    let factor = (645_120.0f32 / (img.width * img.height).max(1) as f32).sqrt();
    let tw = (((factor * img.width as f32 / 48.0).floor() as usize) * 48).max(48);
    let th = (((factor * img.height as f32 / 48.0).floor() as usize) * 48).max(48);
    let nx = tw / 16;
    let ny = th / 16;
    let num_patches = nx * ny;
    let v_hidden = 768usize;
    let v_heads = 12usize;
    let v_head_dim = 64usize;
    let v_inter = 3072usize;

    let mut v_layers = 0usize;
    for l in 0..128 {
        if eg_tensor(file, &format!("vision_tower.encoder.layers.{l}.input_layernorm.weight")).is_some()
            || eg_tensor(file, &format!("encoder.layers.{l}.input_layernorm.weight")).is_some()
        {
            v_layers = l + 1;
        } else {
            break;
        }
    }

    let mut planar = vec![0.0f32; 3 * tw * th];
    resize_normalize_planar(&img, &mut planar, tw, th, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);

    let mut patch_flat = vec![0.0f32; num_patches * 768];
    for py in 0..ny {
        for px in 0..nx {
            let pvec = &mut patch_flat[(py * nx + px) * 768..];
            let mut p_pixel = 0;
            for y in 0..16 {
                let img_y = py * 16 + y;
                for x in 0..16 {
                    let img_x = px * 16 + x;
                    let idx = img_y * tw + img_x;
                    pvec[p_pixel * 3] = planar[idx];
                    pvec[p_pixel * 3 + 1] = planar[tw * th + idx];
                    pvec[p_pixel * 3 + 2] = planar[2 * tw * th + idx];
                    p_pixel += 1;
                }
            }
        }
    }

    let total_floats = num_patches * v_hidden * 10
        + num_patches * num_patches
        + num_patches * v_inter * 2;
    arena.reset();
    let buf = arena.alloc_f32(total_floats)?;
    let (h, rest) = buf.split_at_mut(num_patches * v_hidden);
    let (norm_h, rest) = rest.split_at_mut(num_patches * v_hidden);
    let (q, rest) = rest.split_at_mut(num_patches * v_hidden);
    let (k, rest) = rest.split_at_mut(num_patches * v_hidden);
    let (v, rest) = rest.split_at_mut(num_patches * v_hidden);
    let (q_trans, rest) = rest.split_at_mut(num_patches * v_hidden);
    let (k_trans, rest) = rest.split_at_mut(num_patches * v_hidden);
    let (v_trans, rest) = rest.split_at_mut(num_patches * v_hidden);
    let (attn_trans, rest) = rest.split_at_mut(num_patches * v_hidden);
    let (attn_out, rest) = rest.split_at_mut(num_patches * v_hidden);
    let (scores, rest) = rest.split_at_mut(num_patches * num_patches);
    let (gate, up) = rest.split_at_mut(num_patches * v_inter);

    if let Some(pw) = eg_tensor(file, "vision_tower.patch_embedder.input_proj.weight")
        .or_else(|| eg_tensor(file, "patch_embedder.input_proj.weight"))
    {
        gemm(h, &patch_flat, pw, None, num_patches, v_hidden, 768, pool);
    } else {
        h.copy_from_slice(&patch_flat);
    }

    if let Some(pos_w) = eg_tensor(file, "vision_tower.patch_embedder.position_embedding_table")
        .or_else(|| eg_tensor(file, "patch_embedder.position_embedding_table"))
        && pos_w.ndim >= 3
        && pos_w.shape[0] == 2
        && let Ok(tbl) = pos_w.as_f32()
    {
        let max_pos = pos_w.shape[1] as usize;
        let table_x = &tbl[..max_pos * v_hidden];
        let table_y = &tbl[max_pos * v_hidden..];
        for py in 0..ny {
            let emb_y = &table_y[(py % max_pos) * v_hidden..];
            for px in 0..nx {
                let p = py * nx + px;
                let emb_x = &table_x[(px % max_pos) * v_hidden..];
                let hp = &mut h[p * v_hidden..(p + 1) * v_hidden];
                for d in 0..v_hidden {
                    hp[d] += emb_x[d] + emb_y[d];
                }
            }
        }
    }

    let mut inv_freq = [0.0f32; 16];
    for (i, slot) in inv_freq.iter_mut().enumerate() {
        *slot = 1.0 / 100.0f32.powf((2.0 * i as f32) / 32.0);
    }

    for l in 0..v_layers {
        if let Some(n1) = eg_f32(file, &format!("vision_tower.encoder.layers.{l}.input_layernorm.weight"))
            .or_else(|| eg_f32(file, &format!("encoder.layers.{l}.input_layernorm.weight")))
        {
            rmsnorm(norm_h, h, Some(n1), num_patches, v_hidden, eps);
        } else {
            norm_h.copy_from_slice(h);
        }

        if let Some(qw) = eg_tensor(file, &format!("vision_tower.encoder.layers.{l}.self_attn.q_proj.linear.weight"))
            .or_else(|| eg_tensor(file, &format!("encoder.layers.{l}.self_attn.q_proj.linear.weight")))
        {
            gemm(q, norm_h, qw, None, num_patches, v_hidden, v_hidden, pool);
        }
        if let Some(kw) = eg_tensor(file, &format!("vision_tower.encoder.layers.{l}.self_attn.k_proj.linear.weight"))
            .or_else(|| eg_tensor(file, &format!("encoder.layers.{l}.self_attn.k_proj.linear.weight")))
        {
            gemm(k, norm_h, kw, None, num_patches, v_hidden, v_hidden, pool);
        }
        if let Some(vw) = eg_tensor(file, &format!("vision_tower.encoder.layers.{l}.self_attn.v_proj.linear.weight"))
            .or_else(|| eg_tensor(file, &format!("encoder.layers.{l}.self_attn.v_proj.linear.weight")))
        {
            gemm(v, norm_h, vw, None, num_patches, v_hidden, v_hidden, pool);
        }

        if let Some(qn) = eg_f32(file, &format!("vision_tower.encoder.layers.{l}.self_attn.q_norm.weight"))
            .or_else(|| eg_f32(file, &format!("encoder.layers.{l}.self_attn.q_norm.weight")))
        {
            rmsnorm_inplace(q, qn, num_patches * v_heads, v_head_dim, eps);
        }
        if let Some(kn) = eg_f32(file, &format!("vision_tower.encoder.layers.{l}.self_attn.k_norm.weight"))
            .or_else(|| eg_f32(file, &format!("encoder.layers.{l}.self_attn.k_norm.weight")))
        {
            rmsnorm_inplace(k, kn, num_patches * v_heads, v_head_dim, eps);
        }
        for head_slice in v.chunks_exact_mut(v_head_dim) {
            let sum_sq: f64 = head_slice.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            let inv_rms = 1.0 / ((sum_sq / v_head_dim as f64) as f32 + eps).sqrt();
            for val in head_slice.iter_mut() {
                *val *= inv_rms;
            }
        }

        for p in 0..num_patches {
            let px = (p % nx) as f32;
            let py = (p / nx) as f32;
            let mut cos_x = [0.0f32; 16];
            let mut sin_x = [0.0f32; 16];
            let mut cos_y = [0.0f32; 16];
            let mut sin_y = [0.0f32; 16];
            for i in 0..16 {
                (sin_x[i], cos_x[i]) = (px * inv_freq[i]).sin_cos();
                (sin_y[i], cos_y[i]) = (py * inv_freq[i]).sin_cos();
            }
            for head in 0..v_heads {
                let qh = &mut q[p * v_hidden + head * v_head_dim..][..v_head_dim];
                let kh = &mut k[p * v_hidden + head * v_head_dim..][..v_head_dim];
                for i in 0..16 {
                    let (q0, q16) = (qh[i], qh[i + 16]);
                    qh[i] = q0 * cos_x[i] - q16 * sin_x[i];
                    qh[i + 16] = q16 * cos_x[i] + q0 * sin_x[i];
                    let (k0, k16) = (kh[i], kh[i + 16]);
                    kh[i] = k0 * cos_x[i] - k16 * sin_x[i];
                    kh[i + 16] = k16 * cos_x[i] + k0 * sin_x[i];

                    let (q32, q48) = (qh[32 + i], qh[48 + i]);
                    qh[32 + i] = q32 * cos_y[i] - q48 * sin_y[i];
                    qh[48 + i] = q48 * cos_y[i] + q32 * sin_y[i];
                    let (k32, k48) = (kh[32 + i], kh[48 + i]);
                    kh[32 + i] = k32 * cos_y[i] - k48 * sin_y[i];
                    kh[48 + i] = k48 * cos_y[i] + k32 * sin_y[i];
                }
            }
        }

        for p in 0..num_patches {
            for head in 0..v_heads {
                let dst_off = (head * num_patches + p) * v_head_dim;
                let src_off = p * v_hidden + head * v_head_dim;
                q_trans[dst_off..dst_off + v_head_dim].copy_from_slice(&q[src_off..src_off + v_head_dim]);
                k_trans[dst_off..dst_off + v_head_dim].copy_from_slice(&k[src_off..src_off + v_head_dim]);
                v_trans[dst_off..dst_off + v_head_dim].copy_from_slice(&v[src_off..src_off + v_head_dim]);
            }
        }
        for head in 0..v_heads {
            let off = head * num_patches * v_head_dim;
            attention(
                &mut attn_trans[off..off + num_patches * v_head_dim],
                Some(scores),
                &q_trans[off..off + num_patches * v_head_dim],
                &k_trans[off..off + num_patches * v_head_dim],
                &v_trans[off..off + num_patches * v_head_dim],
                1,
                1,
                num_patches,
                num_patches,
                v_head_dim,
                1.0,
                false,
                None,
                pool,
            );
        }
        for head in 0..v_heads {
            for p in 0..num_patches {
                let src_off = (head * num_patches + p) * v_head_dim;
                let dst_off = p * v_hidden + head * v_head_dim;
                attn_out[dst_off..dst_off + v_head_dim].copy_from_slice(&attn_trans[src_off..src_off + v_head_dim]);
            }
        }

        if let Some(ow) = eg_tensor(file, &format!("vision_tower.encoder.layers.{l}.self_attn.o_proj.linear.weight"))
            .or_else(|| eg_tensor(file, &format!("encoder.layers.{l}.self_attn.o_proj.linear.weight")))
        {
            gemm(norm_h, attn_out, ow, None, num_patches, v_hidden, v_hidden, pool);
        } else {
            norm_h.copy_from_slice(attn_out);
        }
        if let Some(pan) = eg_f32(file, &format!("vision_tower.encoder.layers.{l}.post_attention_layernorm.weight"))
            .or_else(|| eg_f32(file, &format!("encoder.layers.{l}.post_attention_layernorm.weight")))
        {
            rmsnorm_inplace(norm_h, pan, num_patches, v_hidden, eps);
        }
        vec_add_inplace(h, norm_h);

        if let Some(pfn) = eg_f32(file, &format!("vision_tower.encoder.layers.{l}.pre_feedforward_layernorm.weight"))
            .or_else(|| eg_f32(file, &format!("encoder.layers.{l}.pre_feedforward_layernorm.weight")))
        {
            rmsnorm(norm_h, h, Some(pfn), num_patches, v_hidden, eps);
        } else {
            norm_h.copy_from_slice(h);
        }

        if let (Some(gw), Some(uw), Some(dw)) = (
            eg_tensor(file, &format!("vision_tower.encoder.layers.{l}.mlp.gate_proj.linear.weight"))
                .or_else(|| eg_tensor(file, &format!("encoder.layers.{l}.mlp.gate_proj.linear.weight"))),
            eg_tensor(file, &format!("vision_tower.encoder.layers.{l}.mlp.up_proj.linear.weight"))
                .or_else(|| eg_tensor(file, &format!("encoder.layers.{l}.mlp.up_proj.linear.weight"))),
            eg_tensor(file, &format!("vision_tower.encoder.layers.{l}.mlp.down_proj.linear.weight"))
                .or_else(|| eg_tensor(file, &format!("encoder.layers.{l}.mlp.down_proj.linear.weight"))),
        ) {
            gemm(gate, norm_h, gw, None, num_patches, v_inter, v_hidden, pool);
            gemm(up, norm_h, uw, None, num_patches, v_inter, v_hidden, pool);
            gelu(gate);
            for (gv, &uv) in gate.iter_mut().zip(up.iter()) {
                *gv *= uv;
            }
            gemm(norm_h, gate, dw, None, num_patches, v_hidden, v_inter, pool);
            if let Some(pffn) = eg_f32(file, &format!("vision_tower.encoder.layers.{l}.post_feedforward_layernorm.weight"))
                .or_else(|| eg_f32(file, &format!("encoder.layers.{l}.post_feedforward_layernorm.weight")))
                .or_else(|| eg_f32(file, &format!("vision_tower.encoder.layers.{l}.post_feedforward_layernorm.weigh")))
                .or_else(|| eg_f32(file, &format!("encoder.layers.{l}.post_feedforward_layernorm.weigh")))
            {
                rmsnorm_inplace(norm_h, pffn, num_patches, v_hidden, eps);
            }
            vec_add_inplace(h, norm_h);
        }
    }

    let pooled_w = nx / 3;
    let pooled_h = ny / 3;
    let n_soft = pooled_w * pooled_h;
    let n_total = 1 + n_soft + 1;
    let mut pooled_tokens = vec![0.0f32; n_soft * v_hidden];
    let scale_pool = (v_hidden as f32).sqrt() / 9.0;
    for sy in 0..pooled_h {
        for sx in 0..pooled_w {
            let dst = &mut pooled_tokens[(sy * pooled_w + sx) * v_hidden..][..v_hidden];
            for dy in 0..3 {
                let py = sy * 3 + dy;
                for dx in 0..3 {
                    let px = sx * 3 + dx;
                    let src = &h[(py * nx + px) * v_hidden..][..v_hidden];
                    for d in 0..v_hidden {
                        dst[d] += src[d];
                    }
                }
            }
            for val in dst.iter_mut() {
                *val *= scale_pool;
            }
        }
    }
    for tok in pooled_tokens.chunks_exact_mut(v_hidden) {
        let sum_sq: f64 = tok.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        let inv_rms = 1.0 / ((sum_sq / v_hidden as f64) as f32 + eps).sqrt();
        for val in tok.iter_mut() {
            *val *= inv_rms;
        }
    }

    let lm_hidden = eg_tensor(file, "embed_tokens.weight")
        .filter(|w| w.ndim >= 2)
        .map_or(hidden_dim, |w| w.shape[1] as usize);
    let mut lm_seq = vec![0.0f32; n_total * lm_hidden];
    if let Some(p_w) = eg_tensor(file, "embed_vision.embedding_projection.weight")
        .or_else(|| eg_tensor(file, "embed_vision.embedding_projection"))
    {
        gemm(&mut lm_seq[lm_hidden..], &pooled_tokens, p_w, None, n_soft, lm_hidden, v_hidden, pool);
    } else {
        let copy_dim = v_hidden.min(lm_hidden);
        for i in 0..n_soft {
            lm_seq[(1 + i) * lm_hidden..(1 + i) * lm_hidden + copy_dim]
                .copy_from_slice(&pooled_tokens[i * v_hidden..i * v_hidden + copy_dim]);
        }
    }

    if let Some(wte) = eg_tensor(file, "embed_tokens.weight") {
        let vocab = file.header().vocab_size.max(1) as u32;
        let boi_id = if vocab > 255_999 { 255_999 } else { 0 };
        let eoi_id = if vocab > 258_882 { 258_882 } else { 0 };
        embedding_lookup(&mut lm_seq[..lm_hidden], &[boi_id], wte, lm_hidden);
        embedding_lookup(&mut lm_seq[(1 + n_soft) * lm_hidden..], &[eoi_id], wte, lm_hidden);
        let lm_scale = (lm_hidden as f32).sqrt();
        for v in &mut lm_seq[..lm_hidden] {
            *v *= lm_scale;
        }
        for v in &mut lm_seq[(1 + n_soft) * lm_hidden..] {
            *v *= lm_scale;
        }
    }

    Ok((lm_seq, n_total))
}

pub(crate) fn encode_gemma4_audio_tokens(
    file: &ModelFile,
    pool: &ThreadPool,
    hidden_dim: usize,
    pcm: &[f32],
) -> Result<(Vec<f32>, usize)> {
    let pool = Some(pool);
    let frame_len = 320usize;
    let hop_len = 160usize;
    let fft_size = 512usize;
    let n_bins = fft_size / 2 + 1;
    let n_mels = 128usize;
    let num_samples = pcm.len();
    if num_samples + hop_len < frame_len + 1 {
        return Err(Error::InvalidInput("Audio too short".into()));
    }
    let t_mel = (num_samples + hop_len - (frame_len + 1)) / hop_len + 1;

    let mut win = vec![0.0f32; frame_len];
    for (n, w) in win.iter_mut().enumerate() {
        *w = 0.5 - 0.5 * ((2.0 * std::f32::consts::PI * n as f32) / frame_len as f32).cos();
    }
    let mel_min = 2595.0f32 * (1.0f32).log10();
    let mel_max = 2595.0f32 * (1.0f32 + 8000.0f32 / 700.0f32).log10();
    let mut hz_pts = [0.0f32; 130];
    for (i, pt) in hz_pts.iter_mut().enumerate() {
        let m = mel_min + (i as f32) * (mel_max - mel_min) / 129.0;
        *pt = 700.0 * (10.0f32.powf(m / 2595.0) - 1.0);
    }
    let mut fb = vec![0.0f32; n_bins * n_mels];
    for m in 0..n_mels {
        let (fl, fc, fr) = (hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]);
        for k in 0..n_bins {
            let f = (k as f32) * 8000.0 / 256.0;
            if f > fl && f <= fc {
                fb[k * n_mels + m] = (f - fl) / (fc - fl);
            } else if f > fc && f < fr {
                fb[k * n_mels + m] = (fr - f) / (fr - fc);
            }
        }
    }

    let mut mel_spec = vec![0.0f32; t_mel * n_mels];
    let mut real = [0.0f32; 512];
    let mut imag = [0.0f32; 512];
    let mut mag = [0.0f32; 257];
    for t in 0..t_mel {
        real.fill(0.0);
        imag.fill(0.0);
        for n in 0..frame_len {
            let idx = (t * hop_len + n) as isize - hop_len as isize;
            let smp = if idx >= 0 && (idx as usize) < num_samples {
                pcm[idx as usize]
            } else {
                0.0
            };
            real[n] = smp * win[n];
        }
        fft_radix2(&mut real, &mut imag, false);
        for k in 0..n_bins {
            mag[k] = (real[k] * real[k] + imag[k] * imag[k]).sqrt();
        }
        let row = &mut mel_spec[t * n_mels..(t + 1) * n_mels];
        for m in 0..n_mels {
            let mut dot = 0.0f64;
            for k in 0..n_bins {
                dot += f64::from(mag[k]) * f64::from(fb[k * n_mels + m]);
            }
            row[m] = ((dot as f32) + 0.001).ln();
        }
    }

    let h0 = t_mel.div_ceil(2);
    let w0 = 64usize;
    let w0_conv = eg_tensor(file, "audio_tower.subsample_conv_projection.layer0.conv.weight")
        .ok_or_else(|| Error::Format("Missing audio_tower layer0 conv".into()))?;
    let norm0_w = eg_f32(file, "audio_tower.subsample_conv_projection.layer0.norm.weight")
        .ok_or_else(|| Error::Format("Missing audio_tower layer0 norm".into()))?;
    let mut col0 = vec![0.0f32; h0 * w0 * 9];
    for h in 0..h0 {
        for w in 0..w0 {
            let dst = &mut col0[(h * w0 + w) * 9..][..9];
            for kh in 0..3isize {
                let ih = (h as isize) * 2 - 1 + kh;
                if ih < 0 || ih >= t_mel as isize {
                    continue;
                }
                for kw in 0..3isize {
                    let iw = (w as isize) * 2 - 1 + kw;
                    if !(0..128).contains(&iw) {
                        continue;
                    }
                    dst[(kh as usize) * 3 + (kw as usize)] =
                        mel_spec[(ih as usize) * 128 + (iw as usize)];
                }
            }
        }
    }
    let mut c0 = vec![0.0f32; h0 * w0 * 128];
    gemm(&mut c0, &col0, w0_conv, None, h0 * w0, 128, 9, pool);
    let mut c0_norm = vec![0.0f32; c0.len()];
    layernorm(&mut c0_norm, &c0, Some(norm0_w), None, h0 * w0, 128, 1e-6);
    for v in &mut c0_norm {
        if *v < 0.0 {
            *v = 0.0;
        }
    }

    let h1 = h0.div_ceil(2);
    let w1 = 32usize;
    let seq_len = h1;
    let w1_conv = eg_tensor(file, "audio_tower.subsample_conv_projection.layer1.conv.weight")
        .ok_or_else(|| Error::Format("Missing audio_tower layer1 conv".into()))?;
    let norm1_w = eg_f32(file, "audio_tower.subsample_conv_projection.layer1.norm.weight")
        .ok_or_else(|| Error::Format("Missing audio_tower layer1 norm".into()))?;
    let in_proj_w = eg_tensor(
        file,
        "audio_tower.subsample_conv_projection.input_proj_linear.weight",
    )
    .ok_or_else(|| Error::Format("Missing audio_tower input_proj_linear".into()))?;

    let mut col1 = vec![0.0f32; h1 * w1 * (128 * 9)];
    for h in 0..h1 {
        for w in 0..w1 {
            let dst = &mut col1[(h * w1 + w) * (128 * 9)..][..128 * 9];
            for kh in 0..3isize {
                let ih = (h as isize) * 2 - 1 + kh;
                if ih < 0 || ih >= h0 as isize {
                    continue;
                }
                for kw in 0..3isize {
                    let iw = (w as isize) * 2 - 1 + kw;
                    if iw < 0 || iw >= w0 as isize {
                        continue;
                    }
                    let in_px = &c0_norm[((ih as usize) * w0 + (iw as usize)) * 128..][..128];
                    let k_off = (kh as usize) * 3 + (kw as usize);
                    for (ic, &val) in in_px.iter().enumerate() {
                        dst[ic * 9 + k_off] = val;
                    }
                }
            }
        }
    }
    let mut c1 = vec![0.0f32; h1 * w1 * 32];
    gemm(&mut c1, &col1, w1_conv, None, h1 * w1, 32, 128 * 9, pool);
    let mut c1_norm = vec![0.0f32; c1.len()];
    layernorm(&mut c1_norm, &c1, Some(norm1_w), None, h1 * w1, 32, 1e-6);
    for v in &mut c1_norm {
        if *v < 0.0 {
            *v = 0.0;
        }
    }

    let mut h = vec![0.0f32; seq_len * 1024];
    gemm(&mut h, &c1_norm, in_proj_w, None, seq_len, 1024, 1024, pool);

    let mut pos_table = vec![0.0f32; 13 * 1024];
    let log_ts = 10000.0f32.ln() / 511.0;
    for p in 0..13 {
        let p_id = (12 - p) as f32;
        for i in 0..512 {
            let (s, c) = (p_id * (-(i as f32) * log_ts).exp()).sin_cos();
            pos_table[p * 1024 + i] = s;
            pos_table[p * 1024 + 512 + i] = c;
        }
    }

    let mut norm_buf = vec![0.0f32; seq_len * 1024];
    let mut ffw_mid = vec![0.0f32; seq_len * 4096];
    let mut ffw_out = vec![0.0f32; seq_len * 1024];
    let mut q = vec![0.0f32; seq_len * 1024];
    let mut k = vec![0.0f32; seq_len * 1024];
    let mut v = vec![0.0f32; seq_len * 1024];
    let mut attn_out = vec![0.0f32; seq_len * 1024];
    let mut rel_k = vec![0.0f32; 13 * 1024];
    let mut lconv_mid = vec![0.0f32; seq_len * 2048];
    let mut lconv_dw = vec![0.0f32; seq_len * 1024];
    let mut lconv_out = vec![0.0f32; seq_len * 1024];
    let mut clamp_tmp = vec![0.0f32; seq_len * 4096];

    let q_scale = (1.0f32 / 128.0f32.sqrt()) / 2.0f32.ln();
    let k_scale = (1.0f32 + 1.0f32.exp()).ln() / 2.0f32.ln();
    let softcap = 50.0f32;
    let num_blocks = seq_len.div_ceil(12);

    let clip_gemm = |out: &mut [f32],
                     inp: &[f32],
                     tmp: &mut [f32],
                     w: Weight<'_>,
                     m: usize,
                     n: usize,
                     k_dim: usize,
                     in_min: Option<&[f32]>,
                     in_max: Option<&[f32]>,
                     out_min: Option<&[f32]>,
                     out_max: Option<&[f32]>| {
        let actual_in: &[f32] = if let (Some(lo_s), Some(hi_s)) = (in_min, in_max) {
            let (lo, hi) = (lo_s[0], hi_s[0]);
            for (dst, &src) in tmp[..m * k_dim].iter_mut().zip(inp[..m * k_dim].iter()) {
                *dst = src.clamp(lo, hi);
            }
            &tmp[..m * k_dim]
        } else {
            inp
        };
        gemm(out, actual_in, w, None, m, n, k_dim, pool);
        if let (Some(lo_s), Some(hi_s)) = (out_min, out_max) {
            let (lo, hi) = (lo_s[0], hi_s[0]);
            for val in &mut out[..m * n] {
                *val = val.clamp(lo, hi);
            }
        }
    };

    for l in 0..12 {
        // FeedForward 1
        if let (Some(pre_n), Some(l1), Some(l2), Some(post_n)) = (
            eg_f32(file, &format!("audio_tower.layers.{l}.feed_forward1.pre_layer_norm.weight")),
            eg_tensor(file, &format!("audio_tower.layers.{l}.feed_forward1.ffw_layer_1.linear.weight")),
            eg_tensor(file, &format!("audio_tower.layers.{l}.feed_forward1.ffw_layer_2.linear.weight")),
            eg_f32(file, &format!("audio_tower.layers.{l}.feed_forward1.post_layer_norm.weight")),
        ) {
            rmsnorm(&mut norm_buf, &h, Some(pre_n), seq_len, 1024, 1e-6);
            clip_gemm(
                &mut ffw_mid,
                &norm_buf,
                &mut clamp_tmp,
                l1,
                seq_len,
                4096,
                1024,
                eg_f32(file, &format!("audio_tower.layers.{l}.feed_forward1.ffw_layer_1.input_min")),
                eg_f32(file, &format!("audio_tower.layers.{l}.feed_forward1.ffw_layer_1.input_max")),
                eg_f32(file, &format!("audio_tower.layers.{l}.feed_forward1.ffw_layer_1.output_min")),
                eg_f32(file, &format!("audio_tower.layers.{l}.feed_forward1.ffw_layer_1.output_max")),
            );
            silu(&mut ffw_mid);
            clip_gemm(
                &mut ffw_out,
                &ffw_mid,
                &mut clamp_tmp,
                l2,
                seq_len,
                1024,
                4096,
                eg_f32(file, &format!("audio_tower.layers.{l}.feed_forward1.ffw_layer_2.input_min")),
                eg_f32(file, &format!("audio_tower.layers.{l}.feed_forward1.ffw_layer_2.input_max")),
                eg_f32(file, &format!("audio_tower.layers.{l}.feed_forward1.ffw_layer_2.output_min")),
                eg_f32(file, &format!("audio_tower.layers.{l}.feed_forward1.ffw_layer_2.output_max")),
            );
            rmsnorm_inplace(&mut ffw_out, post_n, seq_len, 1024, 1e-6);
            for (hv, &fv) in h.iter_mut().zip(ffw_out.iter()) {
                *hv += fv * 0.5;
            }
        }

        // Self Attention
        if let (Some(n_pre), Some(qw), Some(kw), Some(vw), Some(rel_w), Some(pds), Some(post_w), Some(n_post)) = (
            eg_f32(file, &format!("audio_tower.layers.{l}.norm_pre_attn.weight")),
            eg_tensor(file, &format!("audio_tower.layers.{l}.self_attn.q_proj.linear.weight")),
            eg_tensor(file, &format!("audio_tower.layers.{l}.self_attn.k_proj.linear.weight")),
            eg_tensor(file, &format!("audio_tower.layers.{l}.self_attn.v_proj.linear.weight")),
            eg_tensor(file, &format!("audio_tower.layers.{l}.self_attn.relative_k_proj.weight")),
            eg_f32(file, &format!("audio_tower.layers.{l}.self_attn.per_dim_scale")),
            eg_tensor(file, &format!("audio_tower.layers.{l}.self_attn.post.linear.weight")),
            eg_f32(file, &format!("audio_tower.layers.{l}.norm_post_attn.weight")),
        ) {
            rmsnorm(&mut norm_buf, &h, Some(n_pre), seq_len, 1024, 1e-6);
            clip_gemm(
                &mut q, &norm_buf, &mut clamp_tmp, qw, seq_len, 1024, 1024,
                eg_f32(file, &format!("audio_tower.layers.{l}.self_attn.q_proj.input_min")),
                eg_f32(file, &format!("audio_tower.layers.{l}.self_attn.q_proj.input_max")),
                eg_f32(file, &format!("audio_tower.layers.{l}.self_attn.q_proj.output_min")),
                eg_f32(file, &format!("audio_tower.layers.{l}.self_attn.q_proj.output_max")),
            );
            clip_gemm(
                &mut k, &norm_buf, &mut clamp_tmp, kw, seq_len, 1024, 1024,
                eg_f32(file, &format!("audio_tower.layers.{l}.self_attn.k_proj.input_min")),
                eg_f32(file, &format!("audio_tower.layers.{l}.self_attn.k_proj.input_max")),
                eg_f32(file, &format!("audio_tower.layers.{l}.self_attn.k_proj.output_min")),
                eg_f32(file, &format!("audio_tower.layers.{l}.self_attn.k_proj.output_max")),
            );
            clip_gemm(
                &mut v, &norm_buf, &mut clamp_tmp, vw, seq_len, 1024, 1024,
                eg_f32(file, &format!("audio_tower.layers.{l}.self_attn.v_proj.input_min")),
                eg_f32(file, &format!("audio_tower.layers.{l}.self_attn.v_proj.input_max")),
                eg_f32(file, &format!("audio_tower.layers.{l}.self_attn.v_proj.output_min")),
                eg_f32(file, &format!("audio_tower.layers.{l}.self_attn.v_proj.output_max")),
            );
            gemm(&mut rel_k, &pos_table, rel_w, None, 13, 1024, 1024, pool);

            let sp_table: Vec<f32> = pds.iter().take(128).map(|&x| q_scale * x.exp().ln_1p()).collect();
            for q_head in q.as_chunks_mut::<128>().0 {
                for (qv, &sp) in q_head.iter_mut().zip(sp_table.iter()) {
                    *qv *= sp;
                }
            }
            for kv in &mut k {
                *kv *= k_scale;
            }

            attn_out.fill(0.0);
            let mut scores = [0.0f32; 24];
            for b in 0..num_blocks {
                for t in 0..12 {
                    let t_q = b * 12 + t;
                    if t_q >= seq_len {
                        break;
                    }
                    for head in 0..8 {
                        let qh = &q[(t_q * 8 + head) * 128..][..128];
                        for (c, sc) in scores.iter_mut().enumerate() {
                            let t_k = (b * 12) as isize - 12 + c as isize;
                            if t_k < 0 || (t_k as usize) >= seq_len || c <= t || c > t + 12 {
                                *sc = -1e9;
                            } else {
                                let p = c - t;
                                let kh = &k[((t_k as usize) * 8 + head) * 128..][..128];
                                let rh = &rel_k[(p * 8 + head) * 128..][..128];
                                let mut d = 0.0f64;
                                for i in 0..128 {
                                    d += f64::from(qh[i]) * (f64::from(kh[i]) + f64::from(rh[i]));
                                }
                                *sc = softcap * ((d as f32) / softcap).tanh();
                            }
                        }
                        softmax(&mut scores, 1, 24);
                        let out_h = &mut attn_out[(t_q * 8 + head) * 128..][..128];
                        for (c, &wc) in scores.iter().enumerate() {
                            let t_k = (b * 12) as isize - 12 + c as isize;
                            if t_k >= 0 && (t_k as usize) < seq_len {
                                let vh = &v[((t_k as usize) * 8 + head) * 128..][..128];
                                for i in 0..128 {
                                    out_h[i] += wc * vh[i];
                                }
                            }
                        }
                    }
                }
            }

            clip_gemm(
                &mut norm_buf, &attn_out, &mut clamp_tmp, post_w, seq_len, 1024, 1024,
                eg_f32(file, &format!("audio_tower.layers.{l}.self_attn.post.input_min")),
                eg_f32(file, &format!("audio_tower.layers.{l}.self_attn.post.input_max")),
                eg_f32(file, &format!("audio_tower.layers.{l}.self_attn.post.output_min")),
                eg_f32(file, &format!("audio_tower.layers.{l}.self_attn.post.output_max")),
            );
            rmsnorm_inplace(&mut norm_buf, n_post, seq_len, 1024, 1e-6);
            vec_add_inplace(&mut h, &norm_buf);
        }

        // LightConv1d
        if let (Some(lc_pre), Some(lc_start), Some(lc_dw_w), Some(lc_cn), Some(lc_end)) = (
            eg_f32(file, &format!("audio_tower.layers.{l}.lconv1d.pre_layer_norm.weight")),
            eg_tensor(file, &format!("audio_tower.layers.{l}.lconv1d.linear_start.linear.weight")),
            eg_f32(file, &format!("audio_tower.layers.{l}.lconv1d.depthwise_conv1d.weight")),
            eg_f32(file, &format!("audio_tower.layers.{l}.lconv1d.conv_norm.weight")),
            eg_tensor(file, &format!("audio_tower.layers.{l}.lconv1d.linear_end.linear.weight")),
        ) {
            rmsnorm(&mut norm_buf, &h, Some(lc_pre), seq_len, 1024, 1e-6);
            clip_gemm(
                &mut lconv_mid, &norm_buf, &mut clamp_tmp, lc_start, seq_len, 2048, 1024,
                eg_f32(file, &format!("audio_tower.layers.{l}.lconv1d.linear_start.input_min")),
                eg_f32(file, &format!("audio_tower.layers.{l}.lconv1d.linear_start.input_max")),
                eg_f32(file, &format!("audio_tower.layers.{l}.lconv1d.linear_start.output_min")),
                eg_f32(file, &format!("audio_tower.layers.{l}.lconv1d.linear_start.output_max")),
            );
            for s in 0..seq_len {
                let row = &mut lconv_mid[s * 2048..(s + 1) * 2048];
                for d in 0..1024 {
                    row[d] *= 1.0 / (1.0 + (-row[d + 1024]).exp());
                }
            }
            for s in 0..seq_len {
                let out_dw = &mut lconv_dw[s * 1024..(s + 1) * 1024];
                for c in 0..1024 {
                    let mut sum = 0.0f32;
                    for k_idx in 0..5isize {
                        let src_s = s as isize - 4 + k_idx;
                        if src_s >= 0 {
                            sum += lconv_mid[(src_s as usize) * 2048 + c]
                                * lc_dw_w[c * 5 + (k_idx as usize)];
                        }
                    }
                    out_dw[c] = sum;
                }
            }
            rmsnorm_inplace(&mut lconv_dw, lc_cn, seq_len, 1024, 1e-6);
            silu(&mut lconv_dw);
            clip_gemm(
                &mut lconv_out, &lconv_dw, &mut clamp_tmp, lc_end, seq_len, 1024, 1024,
                eg_f32(file, &format!("audio_tower.layers.{l}.lconv1d.linear_end.input_min")),
                eg_f32(file, &format!("audio_tower.layers.{l}.lconv1d.linear_end.input_max")),
                eg_f32(file, &format!("audio_tower.layers.{l}.lconv1d.linear_end.output_min")),
                eg_f32(file, &format!("audio_tower.layers.{l}.lconv1d.linear_end.output_max")),
            );
            vec_add_inplace(&mut h, &lconv_out);
        }

        // FeedForward 2
        if let (Some(pre_n), Some(l1), Some(l2), Some(post_n)) = (
            eg_f32(file, &format!("audio_tower.layers.{l}.feed_forward2.pre_layer_norm.weight")),
            eg_tensor(file, &format!("audio_tower.layers.{l}.feed_forward2.ffw_layer_1.linear.weight")),
            eg_tensor(file, &format!("audio_tower.layers.{l}.feed_forward2.ffw_layer_2.linear.weight")),
            eg_f32(file, &format!("audio_tower.layers.{l}.feed_forward2.post_layer_norm.weight")),
        ) {
            rmsnorm(&mut norm_buf, &h, Some(pre_n), seq_len, 1024, 1e-6);
            clip_gemm(
                &mut ffw_mid, &norm_buf, &mut clamp_tmp, l1, seq_len, 4096, 1024,
                eg_f32(file, &format!("audio_tower.layers.{l}.feed_forward2.ffw_layer_1.input_min")),
                eg_f32(file, &format!("audio_tower.layers.{l}.feed_forward2.ffw_layer_1.input_max")),
                eg_f32(file, &format!("audio_tower.layers.{l}.feed_forward2.ffw_layer_1.output_min")),
                eg_f32(file, &format!("audio_tower.layers.{l}.feed_forward2.ffw_layer_1.output_max")),
            );
            silu(&mut ffw_mid);
            clip_gemm(
                &mut ffw_out, &ffw_mid, &mut clamp_tmp, l2, seq_len, 1024, 4096,
                eg_f32(file, &format!("audio_tower.layers.{l}.feed_forward2.ffw_layer_2.input_min")),
                eg_f32(file, &format!("audio_tower.layers.{l}.feed_forward2.ffw_layer_2.input_max")),
                eg_f32(file, &format!("audio_tower.layers.{l}.feed_forward2.ffw_layer_2.output_min")),
                eg_f32(file, &format!("audio_tower.layers.{l}.feed_forward2.ffw_layer_2.output_max")),
            );
            rmsnorm_inplace(&mut ffw_out, post_n, seq_len, 1024, 1e-6);
            for (hv, &fv) in h.iter_mut().zip(ffw_out.iter()) {
                *hv += fv * 0.5;
            }
        }

        if let Some(norm_out_w) = eg_f32(file, &format!("audio_tower.layers.{l}.norm_out.weight")) {
            rmsnorm_inplace(&mut h, norm_out_w, seq_len, 1024, 1e-6);
        }
    }

    let op_w = eg_tensor(file, "audio_tower.output_proj.weight")
        .ok_or_else(|| Error::Format("Missing audio_tower.output_proj.weight".into()))?;
    let op_b = eg_f32(file, "audio_tower.output_proj.bias");
    let mut out_proj_buf = vec![0.0f32; seq_len * 1536];
    gemm(&mut out_proj_buf, &h, op_w, op_b, seq_len, 1536, 1024, pool);

    for row in out_proj_buf.as_chunks_mut::<1536>().0 {
        let sum_sq: f64 = row.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        let inv_rms = 1.0 / ((sum_sq / 1536.0) as f32 + 1e-6).sqrt();
        for val in row.iter_mut() {
            *val *= inv_rms;
        }
    }

    let ea_w = eg_tensor(file, "embed_audio.embedding_projection.weight")
        .or_else(|| eg_tensor(file, "embed_audio.embedding_projection"))
        .ok_or_else(|| Error::Format("Missing embed_audio.embedding_projection".into()))?;
    let lm_hidden = eg_tensor(file, "embed_tokens.weight")
        .filter(|w| w.ndim >= 2)
        .map_or(hidden_dim, |w| w.shape[1] as usize);
    let n_total = 1 + seq_len + 1;
    let mut lm_seq = vec![0.0f32; n_total * lm_hidden];
    gemm(&mut lm_seq[lm_hidden..], &out_proj_buf, ea_w, None, seq_len, lm_hidden, 1536, pool);

    if let Some(wte) = eg_tensor(file, "embed_tokens.weight") {
        let vocab = file.header().vocab_size.max(1) as u32;
        let boa_id = if vocab > 256_000 { 256_000 } else { 0 };
        let eoa_id = if vocab > 258_883 { 258_883 } else { 0 };
        embedding_lookup(&mut lm_seq[..lm_hidden], &[boa_id], wte, lm_hidden);
        embedding_lookup(&mut lm_seq[(1 + seq_len) * lm_hidden..], &[eoa_id], wte, lm_hidden);
        let lm_scale = (lm_hidden as f32).sqrt();
        for v in &mut lm_seq[..lm_hidden] {
            *v *= lm_scale;
        }
        for v in &mut lm_seq[(1 + seq_len) * lm_hidden..] {
            *v *= lm_scale;
        }
    }

    Ok((lm_seq, n_total))
}

fn rmsnorm_inplace(
    x: &mut [f32],
    w: &[f32],
    rows: usize,
    dim: usize,
    eps: f32,
) {
    let mut tmp = [0.0f32; 256];
    let mut heap = Vec::new();
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let buf: &mut [f32] = if dim <= 256 {
            &mut tmp[..dim]
        } else {
            heap.resize(dim, 0.0);
            &mut heap
        };
        buf.copy_from_slice(row);
        rmsnorm(row, buf, Some(w), 1, dim, eps);
    }
}

impl Embedder for EmbeddingGemmaModel {
    fn embedding_dim(&self) -> usize {
        DEFAULT_OUT_DIM
    }

    fn embed_text(&mut self, text: &str, out: &mut [f32]) -> Result<()> {
        let mut tokens = if let Some(tok) = &self.tok {
            tok.encode(text, true)
        } else {
            let mut t = Vec::with_capacity(text.len() + 2);
            t.push(2);
            t.extend(text.bytes().map(u32::from));
            t.push(1);
            t
        };
        if tokens.is_empty() {
            tokens = vec![2, 1];
        }
        let target = if out.is_empty() { DEFAULT_OUT_DIM } else { out.len() };
        let vec = self.embed_tokens(&tokens, target)?;
        let n = out.len().min(vec.len());
        out[..n].copy_from_slice(&vec[..n]);
        Ok(())
    }

    fn embed_image(&mut self, image_bytes: &[u8], out: &mut [f32]) -> Result<()> {
        let target = if out.is_empty() { DEFAULT_OUT_DIM } else { out.len() };
        let vec = self.embed_image_bytes(image_bytes, target)?;
        let n = out.len().min(vec.len());
        out[..n].copy_from_slice(&vec[..n]);
        Ok(())
    }

    fn embed_audio(&mut self, wav_bytes: &[u8], out: &mut [f32]) -> Result<()> {
        let target = if out.is_empty() { DEFAULT_OUT_DIM } else { out.len() };
        let vec = self.embed_audio_bytes(wav_bytes, target)?;
        let n = out.len().min(vec.len());
        out[..n].copy_from_slice(&vec[..n]);
        Ok(())
    }
}

impl Architecture for EmbeddingGemmaModel {
    fn info(&self) -> &'static ArchInfo {
        arch_info(ArchId::EmbeddingGemma)
    }

    fn file(&self) -> &ModelFile {
        &self.file
    }

    fn tokenizer(&self) -> Option<Arc<dyn TextTokenizer>> {
        self.tok.clone()
    }

    fn embedder(&mut self) -> Option<&mut dyn Embedder> {
        Some(self)
    }
}
