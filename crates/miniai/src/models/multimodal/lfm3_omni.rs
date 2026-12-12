use crate::arch::{ArchInfo, Architecture, Generator, TokenCallback, VlmGenerator, arch_info};
use crate::error::{Error, Result};
use crate::format::{ArchId, DType};
use crate::generation::GenParams;
use crate::kernels::sampling::sample_token_ex;
use crate::kernels::{gelu, gemm, layernorm, rmsnorm, silu, softmax};
use crate::model_file::ModelFile;
use crate::models::common::{embedding_lookup, resolve_f32, resolve_weight, rope_partial};
use crate::models::llm::lfm3::Lfm3Model;
use crate::processing::audio::{MelFilterbank, compute_log_mel_spectrogram, load_wav_bytes};
use crate::processing::image::{decode_image, resize_normalize_planar};
use crate::processing::tokenizer::TextTokenizer;
use crate::threadpool::ThreadPool;
use std::ops::ControlFlow;
use std::sync::Arc;

const LFM3_OMNI_PATCH_SIZE: usize = 16;
const LFM3_OMNI_MERGE_SIZE: usize = 2;
const LFM3_OMNI_PATCH_DIM: usize = 3 * 2 * 16 * 16; // 1536

pub struct Lfm3OmniModel {
    inner: Lfm3Model,
}

impl Lfm3OmniModel {
    pub fn load(file: ModelFile, pool: Arc<ThreadPool>) -> Result<Self> {
        Ok(Self {
            inner: Lfm3Model::load(file, pool)?,
        })
    }

    fn encode_image(&mut self, image_bytes: &[u8]) -> Result<(Vec<f32>, usize)> {
        let img = decode_image(image_bytes)?;
        let factor = LFM3_OMNI_PATCH_SIZE * LFM3_OMNI_MERGE_SIZE; // 32
        let target_w = ((img.width / factor) * factor).clamp(factor, 512);
        let target_h = ((img.height / factor) * factor).clamp(factor, 512);
        let grid_w = target_w / LFM3_OMNI_PATCH_SIZE;
        let grid_h = target_h / LFM3_OMNI_PATCH_SIZE;
        let num_patches = grid_w * grid_h;

        let mut planar = vec![0.0f32; 3 * target_w * target_h];
        resize_normalize_planar(&img, &mut planar, target_w, target_h, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);

        let mut patch_matrix = vec![0.0f32; num_patches * LFM3_OMNI_PATCH_DIM];
        let merge = LFM3_OMNI_MERGE_SIZE;
        let blocks_h = grid_h / merge;
        let blocks_w = grid_w / merge;
        let mut patch_idx = 0usize;
        for by in 0..blocks_h {
            for bx in 0..blocks_w {
                for my in 0..merge {
                    for mx in 0..merge {
                        let py = (by * merge + my) * LFM3_OMNI_PATCH_SIZE;
                        let px = (bx * merge + mx) * LFM3_OMNI_PATCH_SIZE;
                        let dst = &mut patch_matrix[patch_idx * LFM3_OMNI_PATCH_DIM..];
                        let mut off = 0usize;
                        for c in 0..3 {
                            let plane = &planar[c * target_w * target_h..];
                            for _t in 0..2 {
                                for y in 0..LFM3_OMNI_PATCH_SIZE {
                                    let row = &plane[(py + y) * target_w + px..(py + y) * target_w + px + LFM3_OMNI_PATCH_SIZE];
                                    dst[off..off + LFM3_OMNI_PATCH_SIZE].copy_from_slice(row);
                                    off += LFM3_OMNI_PATCH_SIZE;
                                }
                            }
                        }
                        patch_idx += 1;
                    }
                }
            }
        }

        let file = self.inner.file();
        let pool = Some(self.inner.pool());
        let text_hidden = self.inner.hidden_dim();
        let norm_eps = 1e-5f32;

        let patch_w = resolve_weight(file, "vision.patchifier.weight")
            .ok_or_else(|| Error::Format("Missing vision.patchifier.weight".into()))?;
        let v_hidden = patch_w.shape[0] as usize;
        let patch_dim = patch_w.shape[1] as usize;

        let mut num_vision_layers = 0usize;
        while resolve_weight(file, &format!("vision.layers.{num_vision_layers}.operator_norm.weight")).is_some() {
            num_vision_layers += 1;
        }
        if num_vision_layers == 0 {
            num_vision_layers = 14;
        }

        let mut q_entry = None;
        let mut k_entry = None;
        let mut q_norm_entry = None;
        for l in 0..num_vision_layers {
            if q_entry.is_none() {
                q_entry = resolve_weight(file, &format!("vision.layers.{l}.self_attn.q_proj.weight"));
            }
            if k_entry.is_none() {
                k_entry = resolve_weight(file, &format!("vision.layers.{l}.self_attn.k_proj.weight"));
            }
            if q_norm_entry.is_none() {
                q_norm_entry = resolve_weight(file, &format!("vision.layers.{l}.self_attn.q_norm.weight"));
            }
        }
        let head_dim = q_norm_entry.map_or(64, |w| w.shape[0] as usize).max(1);
        let num_heads = q_entry.map_or(v_hidden / head_dim, |w| w.shape[0] as usize / head_dim).max(1);
        let num_kv_heads = k_entry.map_or(num_heads / 2, |w| w.shape[0] as usize / head_dim).max(1);
        let inter_dim = resolve_weight(file, "vision.layers.0.mlp.w1.weight")
            .map_or(v_hidden * 5 / 2, |w| w.shape[0] as usize);

        let l1_w = resolve_weight(file, "projector.linear_1.weight")
            .ok_or_else(|| Error::Format("Missing projector.linear_1.weight".into()))?;
        let l2_w = resolve_weight(file, "projector.linear_2.weight")
            .ok_or_else(|| Error::Format("Missing projector.linear_2.weight".into()))?;
        let proj_hidden = l1_w.shape[0] as usize;
        let proj_in_dim = l1_w.shape[1] as usize;

        let mut h = vec![0.0f32; num_patches * v_hidden];
        gemm(&mut h, &patch_matrix, patch_w, None, num_patches, v_hidden, patch_dim, pool);
        if let Some(emb_norm_w) = resolve_f32(file, "vision.norm.weight")? {
            let mut tmp = vec![0.0f32; num_patches * v_hidden];
            tmp.copy_from_slice(&h);
            rmsnorm(&mut h, &tmp, Some(emb_norm_w), num_patches, v_hidden, norm_eps);
        }

        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let mut norm_x = vec![0.0f32; num_patches * v_hidden];
        let mut bcx = vec![0.0f32; num_patches * 3 * v_hidden];
        let mut conv_o = vec![0.0f32; num_patches * v_hidden];
        let mut q_raw = vec![0.0f32; num_patches * q_dim];
        let mut k_raw = vec![0.0f32; num_patches * kv_dim];
        let mut v_raw = vec![0.0f32; num_patches * kv_dim];
        let mut attn_o = vec![0.0f32; num_patches * q_dim];
        let mut scores = vec![0.0f32; num_patches];
        let mut w1_out = vec![0.0f32; num_patches * inter_dim];
        let mut w3_out = vec![0.0f32; num_patches * inter_dim];
        let mut mlp_o = vec![0.0f32; num_patches * v_hidden];

        for l in 0..num_vision_layers {
            let op_norm = resolve_f32(file, &format!("vision.layers.{l}.operator_norm.weight"))?;
            if let Some(nw) = op_norm {
                rmsnorm(&mut norm_x, &h, Some(nw), num_patches, v_hidden, norm_eps);
            } else {
                norm_x.copy_from_slice(&h);
            }

            if let (Some(qw), Some(kw), Some(vw), Some(ow)) = (
                resolve_weight(file, &format!("vision.layers.{l}.self_attn.q_proj.weight")),
                resolve_weight(file, &format!("vision.layers.{l}.self_attn.k_proj.weight")),
                resolve_weight(file, &format!("vision.layers.{l}.self_attn.v_proj.weight")),
                resolve_weight(file, &format!("vision.layers.{l}.self_attn.o_proj.weight")),
            ) {
                gemm(&mut q_raw, &norm_x, qw, None, num_patches, q_dim, v_hidden, pool);
                gemm(&mut k_raw, &norm_x, kw, None, num_patches, kv_dim, v_hidden, pool);
                gemm(&mut v_raw, &norm_x, vw, None, num_patches, kv_dim, v_hidden, pool);

                if let Some(qn) = resolve_f32(file, &format!("vision.layers.{l}.self_attn.q_norm.weight"))? {
                    let mut tmp = vec![0.0f32; q_raw.len()];
                    tmp.copy_from_slice(&q_raw);
                    rmsnorm(&mut q_raw, &tmp, Some(qn), num_patches * num_heads, head_dim, norm_eps);
                }
                if let Some(kn) = resolve_f32(file, &format!("vision.layers.{l}.self_attn.k_norm.weight"))? {
                    let mut tmp = vec![0.0f32; k_raw.len()];
                    tmp.copy_from_slice(&k_raw);
                    rmsnorm(&mut k_raw, &tmp, Some(kn), num_patches * num_kv_heads, head_dim, norm_eps);
                }

                apply_axial_rope_2d(&mut q_raw, &mut k_raw, num_patches, grid_w, num_heads, num_kv_heads, head_dim);

                let scale = 1.0 / (head_dim as f32).sqrt();
                let group_ratio = (num_heads / num_kv_heads).max(1);
                for qi in 0..num_patches {
                    for head in 0..num_heads {
                        let kv_head = (head / group_ratio) % num_kv_heads;
                        let q_vec = &q_raw[(qi * num_heads + head) * head_dim..(qi * num_heads + head + 1) * head_dim];
                        for (ki, sc) in scores.iter_mut().enumerate().take(num_patches) {
                            let k_vec = &k_raw[(ki * num_kv_heads + kv_head) * head_dim..(ki * num_kv_heads + kv_head + 1) * head_dim];
                            let dot: f32 = q_vec.iter().zip(k_vec.iter()).map(|(&a, &b)| a * b).sum();
                            *sc = dot * scale;
                        }
                        softmax(&mut scores, 1, num_patches);
                        let head_out = &mut attn_o[qi * q_dim + head * head_dim..qi * q_dim + (head + 1) * head_dim];
                        head_out.fill(0.0);
                        for (vi, &w_attn) in scores.iter().enumerate().take(num_patches) {
                            let v_vec = &v_raw[(vi * num_kv_heads + kv_head) * head_dim..(vi * num_kv_heads + kv_head + 1) * head_dim];
                            for (o, &vv) in head_out.iter_mut().zip(v_vec.iter()) {
                                *o += w_attn * vv;
                            }
                        }
                    }
                }
                gemm(&mut norm_x, &attn_o, ow, None, num_patches, v_hidden, q_dim, pool);
                for (a, &b) in h.iter_mut().zip(norm_x.iter()) {
                    *a += b;
                }
            } else if let (Some(in_w), Some(spatial_w), Some(out_w)) = (
                resolve_weight(file, &format!("vision.layers.{l}.conv.in_proj.weight")),
                resolve_f32(file, &format!("vision.layers.{l}.conv.spatial_conv.weight"))?,
                resolve_weight(file, &format!("vision.layers.{l}.conv.out_proj.weight")),
            ) {
                gemm(&mut bcx, &norm_x, in_w, None, num_patches, 3 * v_hidden, v_hidden, pool);
                for p in 0..num_patches {
                    let b_slice = &bcx[p * 3 * v_hidden..p * 3 * v_hidden + v_hidden];
                    let x_slice = &bcx[p * 3 * v_hidden + 2 * v_hidden..p * 3 * v_hidden + 3 * v_hidden];
                    let gated = &mut conv_o[p * v_hidden..(p + 1) * v_hidden];
                    for c in 0..v_hidden {
                        gated[c] = b_slice[c] * x_slice[c];
                    }
                }
                depthwise_conv2d_merge_blocks(&conv_o, spatial_w, grid_h, grid_w, v_hidden, &mut norm_x);
                for p in 0..num_patches {
                    let c_slice = &bcx[p * 3 * v_hidden + v_hidden..p * 3 * v_hidden + 2 * v_hidden];
                    let out_c = &mut norm_x[p * v_hidden..(p + 1) * v_hidden];
                    for c in 0..v_hidden {
                        out_c[c] *= c_slice[c];
                    }
                }
                gemm(&mut conv_o, &norm_x, out_w, None, num_patches, v_hidden, v_hidden, pool);
                for (a, &b) in h.iter_mut().zip(conv_o.iter()) {
                    *a += b;
                }
            }

            let ffn_norm = resolve_f32(file, &format!("vision.layers.{l}.ffn_norm.weight"))?;
            if let Some(nw) = ffn_norm {
                rmsnorm(&mut norm_x, &h, Some(nw), num_patches, v_hidden, norm_eps);
            } else {
                norm_x.copy_from_slice(&h);
            }

            if let (Some(w1), Some(w3), Some(w2)) = (
                resolve_weight(file, &format!("vision.layers.{l}.mlp.w1.weight")),
                resolve_weight(file, &format!("vision.layers.{l}.mlp.w3.weight")),
                resolve_weight(file, &format!("vision.layers.{l}.mlp.w2.weight")),
            ) {
                gemm(&mut w1_out, &norm_x, w1, None, num_patches, inter_dim, v_hidden, pool);
                gemm(&mut w3_out, &norm_x, w3, None, num_patches, inter_dim, v_hidden, pool);
                silu(&mut w1_out);
                for (a, &b) in w1_out.iter_mut().zip(w3_out.iter()) {
                    *a *= b;
                }
                gemm(&mut mlp_o, &w1_out, w2, None, num_patches, v_hidden, inter_dim, pool);
                for (a, &b) in h.iter_mut().zip(mlp_o.iter()) {
                    *a += b;
                }
            }
        }

        if let (Some(ln_w), Some(ln_b)) = (
            resolve_f32(file, "projector.layer_norm.weight")?,
            resolve_f32(file, "projector.layer_norm.bias")?,
        ) {
            let mut tmp = vec![0.0f32; h.len()];
            tmp.copy_from_slice(&h);
            layernorm(&mut h, &tmp, Some(ln_w), Some(ln_b), num_patches, v_hidden, 1e-6);
        }

        let num_tokens = num_patches / 4;
        let l1_b = resolve_f32(file, "projector.linear_1.bias")?;
        let l2_b = resolve_f32(file, "projector.linear_2.bias")?;
        let mut l1_out = vec![0.0f32; num_tokens * proj_hidden];
        gemm(&mut l1_out, &h, l1_w, l1_b, num_tokens, proj_hidden, proj_in_dim, pool);
        gelu(&mut l1_out);

        let mut out_features = vec![0.0f32; num_tokens * text_hidden];
        gemm(&mut out_features, &l1_out, l2_w, l2_b, num_tokens, text_hidden, proj_hidden, pool);
        Ok((out_features, num_tokens))
    }

    fn encode_audio(&mut self, wav_bytes: &[u8]) -> Result<(Vec<f32>, usize)> {
        let pcm = load_wav_bytes(wav_bytes)?;
        if pcm.samples.is_empty() {
            return Err(Error::InvalidInput("Empty audio payload".into()));
        }
        let fb = MelFilterbank::whisper_default();
        let mel = compute_log_mel_spectrogram(&pcm, &fb);
        let num_mel_bins = fb.n_mels;
        let num_frames = mel.len() / num_mel_bins.max(1);
        if num_frames == 0 {
            return Err(Error::InvalidInput("Audio too short".into()));
        }
        // Transpose [num_frames, num_mel_bins] -> [num_mel_bins, num_frames] for 2D conv
        let mut mel_planar = vec![0.0f32; num_mel_bins * num_frames];
        for t in 0..num_frames {
            for m in 0..num_mel_bins {
                mel_planar[m * num_frames + t] = mel[t * num_mel_bins + m];
            }
        }

        let file = self.inner.file();
        let pool = Some(self.inner.pool());
        let text_hidden = self.inner.hidden_dim();
        let norm_eps = 1e-5f32;

        let w_in = resolve_f32(file, "audio.downsample.conv_in.weight")?
            .ok_or_else(|| Error::Format("Missing audio.downsample.conv_in.weight".into()))?;
        let b_in = resolve_f32(file, "audio.downsample.conv_in.bias")?;
        let conv_channels = resolve_weight(file, "audio.downsample.conv_in.weight")
            .map_or(256, |w| w.shape[0] as usize);

        let h1 = num_mel_bins.div_ceil(2);
        let w1 = num_frames.div_ceil(2);
        let mut feat1 = vec![0.0f32; conv_channels * h1 * w1];
        conv2d_stride2_pad1(&mel_planar, w_in, b_in, 1, num_mel_bins, num_frames, conv_channels, h1, w1, false, true, &mut feat1);

        let h2 = h1.div_ceil(2);
        let w2 = w1.div_ceil(2);
        let mut feat2_dw = vec![0.0f32; conv_channels * h2 * w2];
        if let Some(w_mid) = resolve_f32(file, "audio.downsample.conv_mid.weight")? {
            let b_mid = resolve_f32(file, "audio.downsample.conv_mid.bias")?;
            conv2d_stride2_pad1(&feat1, w_mid, b_mid, conv_channels, h1, w1, conv_channels, h2, w2, true, false, &mut feat2_dw);
        } else {
            let n2 = feat2_dw.len();
            feat2_dw.copy_from_slice(&feat1[..n2]);
        }
        let mut feat2 = vec![0.0f32; conv_channels * h2 * w2];
        if let Some(w_lin_mid) = resolve_weight(file, "audio.downsample.lin_mid.weight") {
            let b_lin_mid = resolve_f32(file, "audio.downsample.lin_mid.bias")?;
            let hw2 = h2 * w2;
            let mut rearranged = vec![0.0f32; hw2 * conv_channels];
            let mut gemm_out = vec![0.0f32; hw2 * conv_channels];
            for c in 0..conv_channels {
                for hw in 0..hw2 {
                    rearranged[hw * conv_channels + c] = feat2_dw[c * hw2 + hw];
                }
            }
            gemm(&mut gemm_out, &rearranged, w_lin_mid, b_lin_mid, hw2, conv_channels, conv_channels, pool);
            silu(&mut gemm_out);
            for c in 0..conv_channels {
                for hw in 0..hw2 {
                    feat2[c * hw2 + hw] = gemm_out[hw * conv_channels + c];
                }
            }
        } else {
            feat2.copy_from_slice(&feat2_dw);
        }

        let h3 = h2.div_ceil(2);
        let w3 = w2.div_ceil(2);
        let mut feat3_dw = vec![0.0f32; conv_channels * h3 * w3];
        if let Some(w_end) = resolve_f32(file, "audio.downsample.conv_end.weight")? {
            let b_end = resolve_f32(file, "audio.downsample.conv_end.bias")?;
            conv2d_stride2_pad1(&feat2, w_end, b_end, conv_channels, h2, w2, conv_channels, h3, w3, true, false, &mut feat3_dw);
        } else {
            let n3 = feat3_dw.len();
            feat3_dw.copy_from_slice(&feat2[..n3]);
        }
        let mut feat3 = vec![0.0f32; conv_channels * h3 * w3];
        if let Some(w_lin_end) = resolve_weight(file, "audio.downsample.lin_end.weight") {
            let b_lin_end = resolve_f32(file, "audio.downsample.lin_end.bias")?;
            let hw3 = h3 * w3;
            let mut rearranged = vec![0.0f32; hw3 * conv_channels];
            let mut gemm_out = vec![0.0f32; hw3 * conv_channels];
            for c in 0..conv_channels {
                for hw in 0..hw3 {
                    rearranged[hw * conv_channels + c] = feat3_dw[c * hw3 + hw];
                }
            }
            gemm(&mut gemm_out, &rearranged, w_lin_end, b_lin_end, hw3, conv_channels, conv_channels, pool);
            silu(&mut gemm_out);
            for c in 0..conv_channels {
                for hw in 0..hw3 {
                    feat3[c * hw3 + hw] = gemm_out[hw * conv_channels + c];
                }
            }
        } else {
            feat3.copy_from_slice(&feat3_dw);
        }

        let in_feat_dim = conv_channels * h3;
        let w_lin_out = resolve_weight(file, "audio.downsample.lin_out.weight")
            .ok_or_else(|| Error::Format("Missing audio.downsample.lin_out.weight".into()))?;
        let b_lin_out = resolve_f32(file, "audio.downsample.lin_out.bias")?;
        let audio_hidden = w_lin_out.shape[0] as usize;
        let mut in_feats = vec![0.0f32; w3 * in_feat_dim];
        for t in 0..w3 {
            for c in 0..conv_channels {
                for h_i in 0..h3 {
                    in_feats[t * in_feat_dim + c * h3 + h_i] = feat3[(c * h3 + h_i) * w3 + t];
                }
            }
        }
        let mut audio_tokens = vec![0.0f32; w3 * audio_hidden];
        gemm(&mut audio_tokens, &in_feats, w_lin_out, b_lin_out, w3, audio_hidden, in_feat_dim, pool);

        let mut num_audio_layers = 0usize;
        while resolve_weight(file, &format!("audio.lfm.layers.{num_audio_layers}.operator_norm.weight")).is_some() {
            num_audio_layers += 1;
        }
        if num_audio_layers == 0 {
            num_audio_layers = 17;
        }
        let inter_dim = resolve_weight(file, "audio.lfm.layers.0.mlp.w1.weight")
            .map_or(audio_hidden * 7 / 3, |w| w.shape[0] as usize);

        let mut norm_x = vec![0.0f32; w3 * audio_hidden];
        let mut bcx = vec![0.0f32; w3 * 3 * audio_hidden];
        let mut conv_o = vec![0.0f32; w3 * audio_hidden];
        let mut w1_out = vec![0.0f32; w3 * inter_dim];
        let mut w3_out = vec![0.0f32; w3 * inter_dim];
        let mut mlp_o = vec![0.0f32; w3 * audio_hidden];
        let mut scores = vec![0.0f32; w3];

        for l in 0..num_audio_layers {
            if let Some(op_norm) = resolve_f32(file, &format!("audio.lfm.layers.{l}.operator_norm.weight"))? {
                rmsnorm(&mut norm_x, &audio_tokens, Some(op_norm), w3, audio_hidden, norm_eps);
            } else {
                norm_x.copy_from_slice(&audio_tokens);
            }

            if let (Some(qw), Some(kw), Some(vw), Some(ow)) = (
                resolve_weight(file, &format!("audio.lfm.layers.{l}.self_attn.q_proj.weight")),
                resolve_weight(file, &format!("audio.lfm.layers.{l}.self_attn.k_proj.weight")),
                resolve_weight(file, &format!("audio.lfm.layers.{l}.self_attn.v_proj.weight")),
                resolve_weight(file, &format!("audio.lfm.layers.{l}.self_attn.o_proj.weight")),
            ) {
                let qn = resolve_f32(file, &format!("audio.lfm.layers.{l}.self_attn.q_norm.weight"))?;
                let kn = resolve_f32(file, &format!("audio.lfm.layers.{l}.self_attn.k_norm.weight"))?;
                let head_dim = qn.map_or(64, |w| w.len()).max(1);
                let num_heads = (qw.shape[0] as usize / head_dim).max(1);
                let num_kv_heads = (kw.shape[0] as usize / head_dim).max(1);
                let q_dim = num_heads * head_dim;
                let kv_dim = num_kv_heads * head_dim;
                let mut q_raw = vec![0.0f32; w3 * q_dim];
                let mut k_raw = vec![0.0f32; w3 * kv_dim];
                let mut v_raw = vec![0.0f32; w3 * kv_dim];
                let mut attn_o = vec![0.0f32; w3 * q_dim];

                gemm(&mut q_raw, &norm_x, qw, None, w3, q_dim, audio_hidden, pool);
                gemm(&mut k_raw, &norm_x, kw, None, w3, kv_dim, audio_hidden, pool);
                gemm(&mut v_raw, &norm_x, vw, None, w3, kv_dim, audio_hidden, pool);
                if let Some(qnw) = qn {
                    let mut tmp = vec![0.0f32; q_raw.len()];
                    tmp.copy_from_slice(&q_raw);
                    rmsnorm(&mut q_raw, &tmp, Some(qnw), w3 * num_heads, head_dim, norm_eps);
                }
                if let Some(knw) = kn {
                    let mut tmp = vec![0.0f32; k_raw.len()];
                    tmp.copy_from_slice(&k_raw);
                    rmsnorm(&mut k_raw, &tmp, Some(knw), w3 * num_kv_heads, head_dim, norm_eps);
                }
                for t in 0..w3 {
                    rope_partial(&mut q_raw[t * q_dim..(t + 1) * q_dim], num_heads, head_dim, head_dim, t as f32, 1_000_000.0);
                    rope_partial(&mut k_raw[t * kv_dim..(t + 1) * kv_dim], num_kv_heads, head_dim, head_dim, t as f32, 1_000_000.0);
                }
                let scale = 1.0 / (head_dim as f32).sqrt();
                let group_ratio = (num_heads / num_kv_heads).max(1);
                let sliding_window = 32usize;
                for qi in 0..w3 {
                    let start_ki = (qi + 1).saturating_sub(sliding_window);
                    let win_len = qi - start_ki + 1;
                    for head in 0..num_heads {
                        let kv_head = (head / group_ratio) % num_kv_heads;
                        let q_vec = &q_raw[(qi * num_heads + head) * head_dim..(qi * num_heads + head + 1) * head_dim];
                        for (off, ki) in (start_ki..=qi).enumerate() {
                            let k_vec = &k_raw[(ki * num_kv_heads + kv_head) * head_dim..(ki * num_kv_heads + kv_head + 1) * head_dim];
                            let dot: f32 = q_vec.iter().zip(k_vec.iter()).map(|(&a, &b)| a * b).sum();
                            scores[off] = dot * scale;
                        }
                        softmax(&mut scores[..win_len], 1, win_len);
                        let head_out = &mut attn_o[qi * q_dim + head * head_dim..qi * q_dim + (head + 1) * head_dim];
                        head_out.fill(0.0);
                        for (off, ki) in (start_ki..=qi).enumerate() {
                            let w_attn = scores[off];
                            let v_vec = &v_raw[(ki * num_kv_heads + kv_head) * head_dim..(ki * num_kv_heads + kv_head + 1) * head_dim];
                            for (o, &vv) in head_out.iter_mut().zip(v_vec.iter()) {
                                *o += w_attn * vv;
                            }
                        }
                    }
                }
                gemm(&mut norm_x, &attn_o, ow, None, w3, audio_hidden, q_dim, pool);
                for (a, &b) in audio_tokens.iter_mut().zip(norm_x.iter()) {
                    *a += b;
                }
            } else if let (Some(in_w), Some(conv_w), Some(out_w)) = (
                resolve_weight(file, &format!("audio.lfm.layers.{l}.conv.in_proj.weight")),
                resolve_f32(file, &format!("audio.lfm.layers.{l}.conv.conv.weight"))?,
                resolve_weight(file, &format!("audio.lfm.layers.{l}.conv.out_proj.weight")),
            ) {
                gemm(&mut bcx, &norm_x, in_w, None, w3, 3 * audio_hidden, audio_hidden, pool);
                for t in 0..w3 {
                    let b_slice = &bcx[t * 3 * audio_hidden..t * 3 * audio_hidden + audio_hidden];
                    let x_slice = &bcx[t * 3 * audio_hidden + 2 * audio_hidden..t * 3 * audio_hidden + 3 * audio_hidden];
                    let dst = &mut conv_o[t * audio_hidden..(t + 1) * audio_hidden];
                    for c in 0..audio_hidden {
                        dst[c] = b_slice[c] * x_slice[c];
                    }
                }
                for t in 0..w3 {
                    let c_slice = &bcx[t * 3 * audio_hidden + audio_hidden..t * 3 * audio_hidden + 2 * audio_hidden];
                    let out_t = &mut norm_x[t * audio_hidden..(t + 1) * audio_hidden];
                    for c in 0..audio_hidden {
                        let kw = &conv_w[c * 3..c * 3 + 3];
                        let mut val = kw[2] * conv_o[t * audio_hidden + c];
                        if t >= 1 {
                            val += kw[1] * conv_o[(t - 1) * audio_hidden + c];
                        }
                        if t >= 2 {
                            val += kw[0] * conv_o[(t - 2) * audio_hidden + c];
                        }
                        out_t[c] = val * c_slice[c];
                    }
                }
                gemm(&mut conv_o, &norm_x, out_w, None, w3, audio_hidden, audio_hidden, pool);
                for (a, &b) in audio_tokens.iter_mut().zip(conv_o.iter()) {
                    *a += b;
                }
            }

            if let Some(ffn_norm) = resolve_f32(file, &format!("audio.lfm.layers.{l}.ffn_norm.weight"))? {
                rmsnorm(&mut norm_x, &audio_tokens, Some(ffn_norm), w3, audio_hidden, norm_eps);
            } else {
                norm_x.copy_from_slice(&audio_tokens);
            }
            if let (Some(w1), Some(w3_w), Some(w2)) = (
                resolve_weight(file, &format!("audio.lfm.layers.{l}.mlp.w1.weight")),
                resolve_weight(file, &format!("audio.lfm.layers.{l}.mlp.w3.weight")),
                resolve_weight(file, &format!("audio.lfm.layers.{l}.mlp.w2.weight")),
            ) {
                gemm(&mut w1_out, &norm_x, w1, None, w3, inter_dim, audio_hidden, pool);
                gemm(&mut w3_out, &norm_x, w3_w, None, w3, inter_dim, audio_hidden, pool);
                silu(&mut w1_out);
                for (a, &b) in w1_out.iter_mut().zip(w3_out.iter()) {
                    *a *= b;
                }
                gemm(&mut mlp_o, &w1_out, w2, None, w3, audio_hidden, inter_dim, pool);
                for (a, &b) in audio_tokens.iter_mut().zip(mlp_o.iter()) {
                    *a += b;
                }
            }
        }

        if let Some(emb_norm) = resolve_f32(file, "audio.norm.weight")? {
            let mut tmp = vec![0.0f32; audio_tokens.len()];
            tmp.copy_from_slice(&audio_tokens);
            rmsnorm(&mut audio_tokens, &tmp, Some(emb_norm), w3, audio_hidden, norm_eps);
        }
        if let (Some(ln_w), Some(ln_b)) = (
            resolve_f32(file, "audio_proj.layer_norm.weight")?,
            resolve_f32(file, "audio_proj.layer_norm.bias")?,
        ) {
            let mut tmp = vec![0.0f32; audio_tokens.len()];
            tmp.copy_from_slice(&audio_tokens);
            layernorm(&mut audio_tokens, &tmp, Some(ln_w), Some(ln_b), w3, audio_hidden, 1e-5);
        }

        let l1_w = resolve_weight(file, "audio_proj.linear_1.weight")
            .ok_or_else(|| Error::Format("Missing audio_proj.linear_1.weight".into()))?;
        let l1_b = resolve_f32(file, "audio_proj.linear_1.bias")?;
        let l2_w = resolve_weight(file, "audio_proj.linear_2.weight")
            .ok_or_else(|| Error::Format("Missing audio_proj.linear_2.weight".into()))?;
        let l2_b = resolve_f32(file, "audio_proj.linear_2.bias")?;
        let proj_hidden = l1_w.shape[0] as usize;

        let mut l1_out = vec![0.0f32; w3 * proj_hidden];
        gemm(&mut l1_out, &audio_tokens, l1_w, l1_b, w3, proj_hidden, audio_hidden, pool);
        gelu(&mut l1_out);

        let mut out_features = vec![0.0f32; w3 * text_hidden];
        gemm(&mut out_features, &l1_out, l2_w, l2_b, w3, text_hidden, proj_hidden, pool);
        Ok((out_features, w3))
    }
}

fn apply_axial_rope_2d(
    q: &mut [f32],
    k: &mut [f32],
    num_patches: usize,
    grid_w: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) {
    let base = 1_000_000.0f32;
    let spatial_dim = head_dim / 2;
    let num_freqs = spatial_dim / 2;
    if num_freqs == 0 || head_dim > 256 {
        return;
    }
    let mut inv_freq = [0.0f32; 64];
    for (i, slot) in inv_freq.iter_mut().enumerate().take(num_freqs) {
        *slot = 1.0 / base.powf((2 * i) as f32 / spatial_dim as f32);
    }
    let merge = LFM3_OMNI_MERGE_SIZE;
    let blocks_w = (grid_w / merge).max(1);
    let half_dim = head_dim / 2;
    let mut cos_table = [0.0f32; 256];
    let mut sin_table = [0.0f32; 256];

    for p in 0..num_patches {
        let block_idx = p / (merge * merge);
        let intra_idx = p % (merge * merge);
        let by = block_idx / blocks_w;
        let bx = block_idx % blocks_w;
        let my = intra_idx / merge;
        let mx = intra_idx % merge;
        let h_pos = (by * merge + my) as f32;
        let w_pos = (bx * merge + mx) as f32;

        for i in 0..num_freqs {
            let (s_h, c_h) = (h_pos * inv_freq[i]).sin_cos();
            let (s_w, c_w) = (w_pos * inv_freq[i]).sin_cos();
            cos_table[i] = c_h;
            sin_table[i] = s_h;
            cos_table[num_freqs + i] = c_w;
            sin_table[num_freqs + i] = s_w;
            cos_table[half_dim + i] = c_h;
            sin_table[half_dim + i] = s_h;
            cos_table[half_dim + num_freqs + i] = c_w;
            sin_table[half_dim + num_freqs + i] = s_w;
        }

        for head in 0..num_heads {
            let qh = &mut q[(p * num_heads + head) * head_dim..(p * num_heads + head + 1) * head_dim];
            for i in 0..half_dim {
                let (v1, v2) = (qh[i], qh[i + half_dim]);
                let (c, s) = (cos_table[i], sin_table[i]);
                qh[i] = v1 * c - v2 * s;
                qh[i + half_dim] = v2 * c + v1 * s;
            }
        }
        for kv_head in 0..num_kv_heads {
            let kh = &mut k[(p * num_kv_heads + kv_head) * head_dim..(p * num_kv_heads + kv_head + 1) * head_dim];
            for i in 0..half_dim {
                let (v1, v2) = (kh[i], kh[i + half_dim]);
                let (c, s) = (cos_table[i], sin_table[i]);
                kh[i] = v1 * c - v2 * s;
                kh[i + half_dim] = v2 * c + v1 * s;
            }
        }
    }
}

fn depthwise_conv2d_merge_blocks(
    input_gated: &[f32],
    conv_w: &[f32],
    grid_h: usize,
    grid_w: usize,
    hidden_dim: usize,
    output: &mut [f32],
) {
    let merge = LFM3_OMNI_MERGE_SIZE;
    let blocks_w = (grid_w / merge).max(1);
    let num_patches = grid_h * grid_w;
    for p in 0..num_patches {
        let block_idx = p / (merge * merge);
        let intra_idx = p % (merge * merge);
        let by = block_idx / blocks_w;
        let bx = block_idx % blocks_w;
        let my = intra_idx / merge;
        let mx = intra_idx % merge;
        let h_pos = (by * merge + my) as isize;
        let w_pos = (bx * merge + mx) as isize;
        let out_p = &mut output[p * hidden_dim..(p + 1) * hidden_dim];
        out_p.fill(0.0);
        for dy in -1..=1 {
            let ny = h_pos + dy;
            if ny < 0 || ny >= grid_h as isize {
                continue;
            }
            for dx in -1..=1 {
                let nx = w_pos + dx;
                if nx < 0 || nx >= grid_w as isize {
                    continue;
                }
                let nby = (ny as usize) / merge;
                let nbx = (nx as usize) / merge;
                let nmy = (ny as usize) % merge;
                let nmx = (nx as usize) % merge;
                let np = (nby * blocks_w + nbx) * (merge * merge) + (nmy * merge + nmx);
                let in_p = &input_gated[np * hidden_dim..(np + 1) * hidden_dim];
                let k_idx = ((dy + 1) * 3 + (dx + 1)) as usize;
                for c in 0..hidden_dim {
                    out_p[c] += in_p[c] * conv_w[c * 9 + k_idx];
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn conv2d_stride2_pad1(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    in_c: usize,
    in_h: usize,
    in_w: usize,
    out_c: usize,
    out_h: usize,
    out_w: usize,
    depthwise: bool,
    silu_act: bool,
    output: &mut [f32],
) {
    for oc in 0..out_c {
        let b = bias.map_or(0.0, |bs| bs[oc]);
        let ic_start = if depthwise { oc } else { 0 };
        let ic_count = if depthwise { 1 } else { in_c };
        for oh in 0..out_h {
            for ow in 0..out_w {
                let mut sum = b;
                for ic_i in 0..ic_count {
                    let ic = ic_start + ic_i;
                    let w_off = if depthwise { oc * 9 } else { (oc * in_c + ic) * 9 };
                    let in_plane = &input[ic * in_h * in_w..];
                    for di in -1..=1 {
                        let ih = (2 * oh) as isize + di;
                        if ih < 0 || ih >= in_h as isize {
                            continue;
                        }
                        for dj in -1..=1 {
                            let iw = (2 * ow) as isize + dj;
                            if iw < 0 || iw >= in_w as isize {
                                continue;
                            }
                            let w_val = weight[w_off + ((di + 1) * 3 + (dj + 1)) as usize];
                            sum += in_plane[ih as usize * in_w + iw as usize] * w_val;
                        }
                    }
                }
                if silu_act {
                    sum /= 1.0 + (-sum).exp();
                }
                output[(oc * out_h + oh) * out_w + ow] = sum;
            }
        }
    }
}

impl VlmGenerator for Lfm3OmniModel {
    fn generate_vlm(
        &mut self,
        image_bytes: &[u8],
        prompt: &str,
        max_tokens: usize,
        params: &GenParams,
        cb: TokenCallback<'_>,
    ) -> Result<()> {
        self.generate_multimodal(Some(image_bytes), None, prompt, max_tokens, params, cb)
    }

    fn generate_multimodal(
        &mut self,
        image_bytes: Option<&[u8]>,
        audio_bytes: Option<&[u8]>,
        prompt: &str,
        max_tokens: usize,
        params: &GenParams,
        cb: TokenCallback<'_>,
    ) -> Result<()> {
        let tok = self
            .inner
            .tokenizer()
            .ok_or_else(|| Error::Format("Missing Lfm3Omni tokenizer".into()))?;
        let h = self.inner.hidden_dim();
        let max_seq = self.inner.max_seq_len();

        let vis = if let Some(img) = image_bytes {
            Some(self.encode_image(img)?)
        } else {
            None
        };
        let aud = if let Some(wav) = audio_bytes {
            Some(self.encode_audio(wav)?)
        } else {
            None
        };

        let formatted = if prompt.contains("<|im_start|>") {
            prompt.to_string()
        } else {
            format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
        };
        let text_tokens = tok.encode(&formatted, false);
        let wte = resolve_weight(self.inner.file(), "embed_tokens.weight")
            .ok_or_else(|| Error::Format("Missing embed_tokens.weight".into()))?;

        let n_vis = vis.as_ref().map_or(0, |v| v.1);
        let n_aud = aud.as_ref().map_or(0, |a| a.1);
        let total_len = (n_vis + n_aud + text_tokens.len()).min(max_seq);
        if total_len == 0 {
            return Err(Error::InvalidInput("Empty multimodal prompt".into()));
        }

        let mut combined = Vec::with_capacity(total_len * h);
        if let Some((ref v_emb, n)) = vis {
            let take = n.min(total_len);
            combined.extend_from_slice(&v_emb[..take * h]);
        }
        if let Some((ref a_emb, n)) = aud {
            let rem = total_len.saturating_sub(combined.len() / h);
            let take = n.min(rem);
            combined.extend_from_slice(&a_emb[..take * h]);
        }
        let rem = total_len.saturating_sub(combined.len() / h);
        if rem > 0 {
            let old = combined.len();
            combined.resize(old + rem * h, 0.0);
            embedding_lookup(&mut combined[old..], &text_tokens[..rem], wte, h);
        }

        self.inner.reset();
        let mut logits = vec![0.0f32; self.inner.vocab_size()];
        self.inner.prefill_embeddings(&combined, 0, &mut logits)?;

        let eos_im = tok.token_to_id("<|im_end|>").or(Some(124_900));
        let eos_eot = tok.token_to_id("<|eot_id|>").or(Some(125_014));

        for cur_pos in (total_len..).take(max_tokens) {
            if cur_pos >= max_seq {
                break;
            }
            let next_id = sample_token_ex(
                &mut logits,
                params.temperature,
                params.top_p,
                params.top_k,
                params.min_p,
            );
            if Some(next_id) == eos_im || Some(next_id) == eos_eot {
                break;
            }
            let piece = tok.decode_piece(next_id);
            if let ControlFlow::Break(()) = cb(&piece, next_id) {
                break;
            }
            self.inner.step(next_id, cur_pos, &mut logits)?;
        }
        Ok(())
    }
}

impl Architecture for Lfm3OmniModel {
    fn info(&self) -> &'static ArchInfo {
        arch_info(ArchId::Lfm3Omni)
    }

    fn file(&self) -> &ModelFile {
        self.inner.file()
    }

    fn tokenizer(&self) -> Option<Arc<dyn TextTokenizer>> {
        self.inner.tokenizer()
    }

    fn generator(&mut self) -> Option<&mut dyn Generator> {
        self.inner.generator()
    }

    fn vlm(&mut self) -> Option<&mut dyn VlmGenerator> {
        Some(self)
    }

    fn set_kv_dtype(&mut self, dtype: DType) {
        self.inner.set_kv_dtype(dtype);
    }

    fn kv_dtype(&self) -> DType {
        self.inner.kv_dtype()
    }
}
