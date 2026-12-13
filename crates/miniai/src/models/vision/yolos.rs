use crate::arch::{ArchInfo, Architecture, Detection, ObjectDetector, arch_info};
use crate::arena::Arena;
use crate::error::Result;
use crate::format::ArchId;
use crate::kernels::{gelu, gemm, layernorm, softmax};
use crate::model_file::ModelFile;
use crate::models::common::{vec_add, vec_add_inplace};
use crate::processing::image::{decode_image, extract_patches, resize_normalize_planar};
use crate::threadpool::ThreadPool;
use std::sync::Arc;

pub struct YolosModel {
    file: ModelFile,
    pool: Arc<ThreadPool>,
    arena: Arena,
    labels: Vec<String>,
    hidden_dim: usize,
    num_layers: usize,
    num_heads: usize,
    head_dim: usize,
    intermediate_dim: usize,
    eps: f32,
}

fn compute_yolos_size(orig_w: usize, orig_h: usize) -> (usize, usize) {
    let mut size = 512usize;
    let max_size = 1333usize;
    let mod_size = 16usize;
    let min_orig = orig_w.min(orig_h) as f32;
    let max_orig = orig_w.max(orig_h) as f32;
    let mut raw_size = None;
    if (max_orig / min_orig) * (size as f32) > max_size as f32 {
        let r = (max_size as f32) * min_orig / max_orig;
        size = r.round() as usize;
        raw_size = Some(r);
    }
    let (mut ow, mut oh) = if orig_w < orig_h {
        let oh = ((raw_size.unwrap_or(size as f32)) * (orig_h as f32) / (orig_w as f32)) as usize;
        (size, oh)
    } else if orig_h <= orig_w && orig_h == size {
        (orig_w, orig_h)
    } else {
        let ow = ((raw_size.unwrap_or(size as f32)) * (orig_w as f32) / (orig_h as f32)) as usize;
        (ow, size)
    };
    ow = (ow - (ow % mod_size)).max(mod_size);
    oh = (oh - (oh % mod_size)).max(mod_size);
    (ow, oh)
}

fn cubic_coeff(t: f32) -> f32 {
    let a = -0.75f32;
    let at = t.abs();
    if at <= 1.0 {
        (a + 2.0) * at * at * at - (a + 3.0) * at * at + 1.0
    } else if at < 2.0 {
        a * at * at * at - 5.0 * a * at * at + 8.0 * a * at - 4.0 * a
    } else {
        0.0
    }
}

fn interpolate_pos_2d(
    base: &[f32],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    hidden_dim: usize,
    out: &mut [f32],
) {
    let scale_y = in_h as f32 / out_h as f32;
    let scale_x = in_w as f32 / out_w as f32;
    let mut sy = vec![[0usize; 4]; out_h];
    let mut wy = vec![[0.0f32; 4]; out_h];
    for oy in 0..out_h {
        let cy = (oy as f32 + 0.5) * scale_y - 0.5;
        let iy = cy.floor() as isize;
        let dy = cy - (iy as f32);
        let mut sum = 0.0f32;
        for k in 0..4 {
            sy[oy][k] = (iy + k as isize - 1).clamp(0, in_h as isize - 1) as usize;
            let w = cubic_coeff(dy - (k as f32 - 1.0));
            wy[oy][k] = w;
            sum += w;
        }
        if sum != 0.0 {
            for k in 0..4 {
                wy[oy][k] /= sum;
            }
        }
    }

    let mut sx = vec![[0usize; 4]; out_w];
    let mut wx = vec![[0.0f32; 4]; out_w];
    for ox in 0..out_w {
        let cx = (ox as f32 + 0.5) * scale_x - 0.5;
        let ix = cx.floor() as isize;
        let dx = cx - (ix as f32);
        let mut sum = 0.0f32;
        for k in 0..4 {
            sx[ox][k] = (ix + k as isize - 1).clamp(0, in_w as isize - 1) as usize;
            let w = cubic_coeff(dx - (k as f32 - 1.0));
            wx[ox][k] = w;
            sum += w;
        }
        if sum != 0.0 {
            for k in 0..4 {
                wx[ox][k] /= sum;
            }
        }
    }

    for oy in 0..out_h {
        for ox in 0..out_w {
            let dst = &mut out[(oy * out_w + ox) * hidden_dim..(oy * out_w + ox + 1) * hidden_dim];
            dst.fill(0.0);
            for ky in 0..4 {
                let wy_k = wy[oy][ky];
                let row_y = sy[oy][ky];
                for kx in 0..4 {
                    let w = wy_k * wx[ox][kx];
                    let src = &base[(row_y * in_w + sx[ox][kx]) * hidden_dim..][..hidden_dim];
                    for d in 0..hidden_dim {
                        dst[d] += w * src[d];
                    }
                }
            }
        }
    }
}

impl YolosModel {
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
        let eps = if hdr.layer_norm_eps > 0.0 {
            hdr.layer_norm_eps
        } else {
            1e-12
        };

        let labels = crate::models::common::load_labels(&file);

        let arena = Arena::new(128 * 1024 * 1024)?;

        Ok(Self {
            file,
            pool,
            arena,
            labels,
            hidden_dim,
            num_layers,
            num_heads,
            head_dim,
            intermediate_dim,
            eps,
        })
    }
}

impl Architecture for YolosModel {
    fn info(&self) -> &'static ArchInfo {
        arch_info(ArchId::Yolos)
    }

    fn file(&self) -> &ModelFile {
        &self.file
    }

    fn detector(&mut self) -> Option<&mut dyn ObjectDetector> {
        Some(self)
    }
}

impl ObjectDetector for YolosModel {
    fn detect(&mut self, image_bytes: &[u8], threshold: f32) -> Result<Vec<Detection>> {
        let img = decode_image(image_bytes)?;
        let (target_w, target_h) = compute_yolos_size(img.width, img.height);
        let patch_size = 16usize;
        let patch_w = target_w / patch_size;
        let patch_h = target_h / patch_size;
        let num_patches = patch_w * patch_h;
        let num_det = 100usize;
        let seq_len = 1 + num_patches + num_det;
        let patch_dim = 3 * patch_size * patch_size;
        let h = self.hidden_dim;
        let inter = self.intermediate_dim;
        let attn_scale = 1.0 / (self.head_dim as f32).sqrt();

        self.arena.reset();
        let total_floats = 3 * target_w * target_h
            + num_patches * patch_dim
            + num_patches * h
            + num_patches * h
            + seq_len * h * 11
            + self.num_heads * seq_len * seq_len
            + seq_len * inter
            + num_det * h * 4
            + num_det * 92
            + num_det * 4;
        let buf = self.arena.alloc_f32(total_floats)?;

        let (planar, rest) = buf.split_at_mut(3 * target_w * target_h);
        let (patch_matrix, rest) = rest.split_at_mut(num_patches * patch_dim);
        let (patch_embeds, rest) = rest.split_at_mut(num_patches * h);
        let (interp_pos, rest) = rest.split_at_mut(num_patches * h);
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
        let (mlp_int, rest) = rest.split_at_mut(seq_len * inter);
        let (cls_h1, rest) = rest.split_at_mut(num_det * h);
        let (cls_h2, rest) = rest.split_at_mut(num_det * h);
        let (box_h1, rest) = rest.split_at_mut(num_det * h);
        let (box_h2, rest) = rest.split_at_mut(num_det * h);
        let (cls_logits, box_raw) = rest.split_at_mut(num_det * 92);

        resize_normalize_planar(
            &img,
            planar,
            target_w,
            target_h,
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
        );
        extract_patches(planar, patch_matrix, target_w, target_h, patch_size);

        let pool = Some(self.pool.as_ref());
        let proj_w = self.file.require_tensor("vit.embeddings.patch_embeddings.projection.weight")?;
        let proj_b = crate::models::common::opt_f32(&self.file, "vit.embeddings.patch_embeddings.projection.bias")?;
        gemm(patch_embeds, patch_matrix, proj_w, proj_b, num_patches, h, patch_dim, pool);

        let cls_tok = self.file.require_tensor("vit.embeddings.cls_token")?.as_f32()?;
        let det_tok = self.file.require_tensor("vit.embeddings.detection_tokens")?.as_f32()?;
        let pos_entry = self.file.require_tensor("vit.embeddings.position_embeddings")?;
        let pos_all = pos_entry.as_f32()?;
        let base_total = pos_all.len() / h;
        let base_patches = base_total - 1 - num_det;
        let (in_h, in_w) = match base_patches {
            4150 => (50, 83),
            2688 => (32, 84),
            1600 => (32, 50),
            _ => {
                let sq = (base_patches as f32).sqrt() as usize;
                (sq, base_patches / sq.max(1))
            }
        };

        interpolate_pos_2d(
            &pos_all[h..],
            in_h,
            in_w,
            patch_h,
            patch_w,
            h,
            interp_pos,
        );

        vec_add(&mut h_cur[..h], &cls_tok[..h], &pos_all[..h]);
        vec_add(
            &mut h_cur[h..(1 + num_patches) * h],
            patch_embeds,
            interp_pos,
        );
        let det_pos_start = (1 + base_patches) * h;
        vec_add(
            &mut h_cur[(1 + num_patches) * h..seq_len * h],
            &det_tok[..num_det * h],
            &pos_all[det_pos_start..det_pos_start + num_det * h],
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

        let det_feats = &h_cur[(seq_len - num_det) * h..seq_len * h];

        let run_mlp3 = |prefix: &str,
                        out_dim: usize,
                        h1: &mut [f32],
                        h2: &mut [f32],
                        out: &mut [f32]|
         -> Result<()> {
            let w0 = self.file.require_tensor(&format!("{prefix}.layers.0.weight"))?;
            let b0 = crate::models::common::opt_f32(&self.file, &format!("{prefix}.layers.0.bias"))?;
            gemm(h1, det_feats, w0, b0, num_det, h, h, pool);
            crate::models::common::relu_inplace(h1);
            let w1 = self.file.require_tensor(&format!("{prefix}.layers.1.weight"))?;
            let b1 = crate::models::common::opt_f32(&self.file, &format!("{prefix}.layers.1.bias"))?;
            gemm(h2, h1, w1, b1, num_det, h, h, pool);
            crate::models::common::relu_inplace(h2);
            let w2 = self.file.require_tensor(&format!("{prefix}.layers.2.weight"))?;
            let b2 = crate::models::common::opt_f32(&self.file, &format!("{prefix}.layers.2.bias"))?;
            gemm(out, h2, w2, b2, num_det, out_dim, h, pool);
            Ok(())
        };

        run_mlp3("class_labels_classifier", 92, cls_h1, cls_h2, cls_logits)?;
        run_mlp3("bbox_predictor", 4, box_h1, box_h2, box_raw)?;
        crate::models::common::sigmoid_inplace(box_raw);

        let mut dets = Vec::new();
        for i in 0..num_det {
            let row = &mut cls_logits[i * 92..(i + 1) * 92];
            softmax(row, 1, 92);
            let mut best_s = 0.0f32;
            let mut best_c = None;
            for (c, &p) in row[..91].iter().enumerate() {
                if p > best_s {
                    best_s = p;
                    best_c = Some(c);
                }
            }
            if let Some(c) = best_c
                && best_s >= threshold
            {
                let cx = box_raw[i * 4];
                let cy = box_raw[i * 4 + 1];
                let bw = box_raw[i * 4 + 2];
                let bh = box_raw[i * 4 + 3];
                let x0 = ((cx - 0.5 * bw) * img.width as f32).clamp(0.0, img.width as f32);
                let y0 = ((cy - 0.5 * bh) * img.height as f32).clamp(0.0, img.height as f32);
                let x1 = ((cx + 0.5 * bw) * img.width as f32).clamp(0.0, img.width as f32);
                let y1 = ((cy + 0.5 * bh) * img.height as f32).clamp(0.0, img.height as f32);
                dets.push(Detection {
                    class_id: c,
                    score: best_s,
                    x: x0,
                    y: y0,
                    w: (x1 - x0).max(0.0),
                    h: (y1 - y0).max(0.0),
                    label: self
                        .labels
                        .get(c)
                        .cloned()
                        .unwrap_or_else(|| format!("class_{c}")),
                });
            }
        }
        dets.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        Ok(dets)
    }
}
