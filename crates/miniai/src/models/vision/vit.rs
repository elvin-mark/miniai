use crate::arch::{ArchInfo, Architecture, Classification, VisionClassifier, arch_info};
use crate::arena::Arena;
use crate::error::Result;
use crate::format::ArchId;
use crate::kernels::{gelu, gemm, layernorm, softmax};
use crate::model_file::ModelFile;
use crate::models::common::{vec_add, vec_add_inplace};
use crate::processing::image::{decode_image, extract_patches, resize_normalize_planar};
use crate::threadpool::ThreadPool;
use std::sync::Arc;

pub struct VitModel {
    file: ModelFile,
    pool: Arc<ThreadPool>,
    arena: Arena,
    labels: Vec<String>,
    img_size: usize,
    patch_size: usize,
    hidden_dim: usize,
    num_layers: usize,
    num_heads: usize,
    head_dim: usize,
    intermediate_dim: usize,
    vocab_size: usize,
    eps: f32,
}

impl VitModel {
    pub fn load(file: ModelFile, pool: Arc<ThreadPool>) -> Result<Self> {
        let hdr = file.header();
        let img_size = if hdr.num_decoder_layers > 0 {
            hdr.num_decoder_layers as usize
        } else {
            224
        };
        let patch_size = if hdr.num_decoder_heads > 0 {
            hdr.num_decoder_heads as usize
        } else {
            16
        };
        let hidden_dim = hdr.hidden_dim.max(1) as usize;
        let num_layers = hdr.num_layers.max(1) as usize;
        let num_heads = hdr.num_heads.max(1) as usize;
        let head_dim = hidden_dim / num_heads;
        let intermediate_dim = if hdr.intermediate_dim > 0 {
            hdr.intermediate_dim as usize
        } else {
            4 * hidden_dim
        };
        let vocab_size = hdr.vocab_size.max(1) as usize;
        let eps = if hdr.layer_norm_eps > 0.0 {
            hdr.layer_norm_eps
        } else {
            1e-12
        };

        let labels = crate::models::common::load_labels(&file);

        let arena = Arena::new(64 * 1024 * 1024)?;

        Ok(Self {
            file,
            pool,
            arena,
            labels,
            img_size,
            patch_size,
            hidden_dim,
            num_layers,
            num_heads,
            head_dim,
            intermediate_dim,
            vocab_size,
            eps,
        })
    }
}

impl Architecture for VitModel {
    fn info(&self) -> &'static ArchInfo {
        arch_info(ArchId::Vit)
    }

    fn file(&self) -> &ModelFile {
        &self.file
    }

    fn classifier(&mut self) -> Option<&mut dyn VisionClassifier> {
        Some(self)
    }
}

impl VisionClassifier for VitModel {
    fn classify(&mut self, image_bytes: &[u8], top_k: usize) -> Result<Vec<Classification>> {
        let img = decode_image(image_bytes)?;
        let top_k = top_k.max(1).min(self.vocab_size);

        let patch_w = self.img_size / self.patch_size;
        let patch_h = self.img_size / self.patch_size;
        let num_patches = patch_w * patch_h;
        let seq_len = num_patches + 1;
        let patch_dim = 3 * self.patch_size * self.patch_size;
        let h = self.hidden_dim;
        let inter = self.intermediate_dim;
        let attn_scale = 1.0 / (self.head_dim as f32).sqrt();

        self.arena.reset();
        let total_floats = 3 * self.img_size * self.img_size
            + num_patches * patch_dim
            + num_patches * h
            + seq_len * h * 11
            + self.num_heads * seq_len * seq_len
            + seq_len * inter
            + self.vocab_size;
        let buf = self.arena.alloc_f32(total_floats)?;

        let (planar, rest) = buf.split_at_mut(3 * self.img_size * self.img_size);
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
        let (mlp_int, logits) = rest.split_at_mut(seq_len * inter);

        resize_normalize_planar(&img, planar, self.img_size, self.img_size, [0.5; 3], [0.5; 3]);
        extract_patches(planar, patch_matrix, self.img_size, self.img_size, self.patch_size);

        let pool = Some(self.pool.as_ref());
        let proj_w = self.file.require_tensor("vit.embeddings.patch_embeddings.projection.weight")?;
        let proj_b = crate::models::common::opt_f32(&self.file, "vit.embeddings.patch_embeddings.projection.bias")?;
        gemm(patch_embeds, patch_matrix, proj_w, proj_b, num_patches, h, patch_dim, pool);

        let cls_tok = self.file.require_tensor("vit.embeddings.cls_token")?.as_f32()?;
        let pos_emb = self
            .file
            .require_tensor("vit.embeddings.position_embeddings")?
            .as_f32()?;
        vec_add(&mut h_cur[..h], &cls_tok[..h], &pos_emb[..h]);
        vec_add(
            &mut h_cur[h..seq_len * h],
            patch_embeds,
            &pos_emb[h..seq_len * h],
        );

        let _ = scores;
        for l in 0..self.num_layers {
            let ln_b_w = crate::models::common::opt_f32(&self.file, &format!("vit.encoder.layer.{l}.layernorm_before.weight"))?;
            let ln_b_b = crate::models::common::opt_f32(&self.file, &format!("vit.encoder.layer.{l}.layernorm_before.bias"))?;
            layernorm(h_norm, h_cur, ln_b_w, ln_b_b, seq_len, h, self.eps);

            let qw = self.file.require_tensor(&format!("vit.encoder.layer.{l}.attention.attention.query.weight"))?;
            let qb = crate::models::common::opt_f32(&self.file, &format!("vit.encoder.layer.{l}.attention.attention.query.bias"))?;
            gemm(q, h_norm, qw, qb, seq_len, h, h, pool);

            let kw = self.file.require_tensor(&format!("vit.encoder.layer.{l}.attention.attention.key.weight"))?;
            let kb = crate::models::common::opt_f32(&self.file, &format!("vit.encoder.layer.{l}.attention.attention.key.bias"))?;
            gemm(k, h_norm, kw, kb, seq_len, h, h, pool);

            let vw = self.file.require_tensor(&format!("vit.encoder.layer.{l}.attention.attention.value.weight"))?;
            let vb = crate::models::common::opt_f32(&self.file, &format!("vit.encoder.layer.{l}.attention.attention.value.bias"))?;
            gemm(v, h_norm, vw, vb, seq_len, h, h, pool);

            crate::models::common::mha_attention(
                attn_out,
                q,
                k,
                v,
                q_trans,
                k_trans,
                v_trans,
                attn_out_trans,
                seq_len,
                self.num_heads,
                self.head_dim,
                attn_scale,
                false,
                None,
                pool,
            );

            let ow = self.file.require_tensor(&format!("vit.encoder.layer.{l}.attention.output.dense.weight"))?;
            let ob = crate::models::common::opt_f32(&self.file, &format!("vit.encoder.layer.{l}.attention.output.dense.bias"))?;
            gemm(attn_proj, attn_out, ow, ob, seq_len, h, h, pool);
            vec_add_inplace(h_cur, attn_proj);

            let ln_a_w = crate::models::common::opt_f32(&self.file, &format!("vit.encoder.layer.{l}.layernorm_after.weight"))?;
            let ln_a_b = crate::models::common::opt_f32(&self.file, &format!("vit.encoder.layer.{l}.layernorm_after.bias"))?;
            layernorm(h_norm, h_cur, ln_a_w, ln_a_b, seq_len, h, self.eps);

            let iw = self.file.require_tensor(&format!("vit.encoder.layer.{l}.intermediate.dense.weight"))?;
            let ib = crate::models::common::opt_f32(&self.file, &format!("vit.encoder.layer.{l}.intermediate.dense.bias"))?;
            gemm(mlp_int, h_norm, iw, ib, seq_len, inter, h, pool);
            gelu(mlp_int);

            let out_w = self.file.require_tensor(&format!("vit.encoder.layer.{l}.output.dense.weight"))?;
            let out_b = crate::models::common::opt_f32(&self.file, &format!("vit.encoder.layer.{l}.output.dense.bias"))?;
            gemm(attn_proj, mlp_int, out_w, out_b, seq_len, h, inter, pool);
            vec_add_inplace(h_cur, attn_proj);
        }

        let fln_w = crate::models::common::opt_f32(&self.file, "vit.layernorm.weight")?;
        let fln_b = crate::models::common::opt_f32(&self.file, "vit.layernorm.bias")?;
        h_norm.copy_from_slice(h_cur);
        layernorm(h_cur, h_norm, fln_w, fln_b, seq_len, h, self.eps);

        let cls_w = self.file.require_tensor("classifier.weight")?;
        let cls_b = crate::models::common::opt_f32(&self.file, "classifier.bias")?;
        gemm(logits, &h_cur[..h], cls_w, cls_b, 1, self.vocab_size, h, pool);
        softmax(&mut logits[..self.vocab_size], 1, self.vocab_size);

        let mut indexed: Vec<(usize, f32)> = logits[..self.vocab_size].iter().copied().enumerate().collect();
        indexed.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        indexed.truncate(top_k);

        Ok(indexed
            .into_iter()
            .map(|(cid, score)| Classification {
                class_id: cid,
                score,
                label: self
                    .labels
                    .get(cid)
                    .cloned()
                    .unwrap_or_else(|| format!("class_{cid}")),
            })
            .collect())
    }
}
