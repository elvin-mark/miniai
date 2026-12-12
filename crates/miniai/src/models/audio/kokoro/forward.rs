use super::blocks::{adain_resblk1d, adain_resblock1, dft_tables};
use super::phonemizer::{KokoroPhonemizer, get_voice_style};
use crate::arch::{ArchInfo, Architecture, TextToSpeech, arch_info};
use crate::error::{Error, Result};
use crate::format::ArchId;
use crate::kernels::{
    attention, bilstm, conv1d, conv_transpose1d, gelu, gemm, layernorm, leaky_relu,
};
use crate::model_file::ModelFile;
use crate::models::common::{embedding_lookup, vec_add_inplace};
use crate::tensor::Weight;
use crate::threadpool::ThreadPool;
use std::sync::Arc;

pub struct KokoroModel {
    file: ModelFile,
    pool: Arc<ThreadPool>,
    phonemizer: KokoroPhonemizer,
    hidden_dim: usize,
    num_layers: usize,
    num_heads: usize,
    head_dim: usize,
    intermediate_dim: usize,
    eps: f32,
}

fn req_tensor<'a>(file: &'a ModelFile, name: &str) -> Result<Weight<'a>> {
    file.tensor(name)
        .ok_or_else(|| Error::Format(format!("Missing Kokoro tensor: {name}")))
}

fn req_f32<'a>(file: &'a ModelFile, name: &str) -> Result<&'a [f32]> {
    req_tensor(file, name)?.as_f32()
}

fn opt_f32<'a>(file: &'a ModelFile, name: &str) -> Result<Option<&'a [f32]>> {
    file.tensor(name).map(|w| w.as_f32()).transpose()
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

impl KokoroModel {
    pub fn load(file: ModelFile, pool: Arc<ThreadPool>) -> Result<Self> {
        let hdr = file.header();
        let hidden_dim = file
            .tensor("bert.encoder.embedding_hidden_mapping_in.weight")
            .map_or(768, |w| w.shape[0] as usize)
            .max(1);
        let num_layers = if hdr.num_layers > 0 {
            hdr.num_layers as usize
        } else {
            12
        };
        let num_heads = if hdr.num_heads > 0 {
            hdr.num_heads as usize
        } else {
            12
        };
        let head_dim = (hidden_dim / num_heads).max(1);
        let intermediate_dim = file
            .tensor("bert.encoder.layer.ffn.weight")
            .map_or_else(
                || {
                    if hdr.intermediate_dim > 0 {
                        hdr.intermediate_dim as usize
                    } else {
                        2048
                    }
                },
                |w| w.shape[0] as usize,
            );
        let eps = 1e-12;

        let phonemizer = KokoroPhonemizer::from_model_file(&file)?;

        Ok(Self {
            file,
            pool,
            phonemizer,
            hidden_dim,
            num_layers,
            num_heads,
            head_dim,
            intermediate_dim,
            eps,
        })
    }

    pub fn synthesize_pcm(&self, text: &str, voice: &str, speed: f32) -> Result<(Vec<f32>, u32)> {
        let phonemes = self.phonemizer.phonemize(text);
        let tokens = self.phonemizer.tokenize_phonemes(&phonemes);
        let seq_len = tokens.len();
        if seq_len == 0 {
            return Err(Error::InvalidInput("Empty phoneme sequence".into()));
        }

        let style = get_voice_style(&self.file, voice, seq_len)?;
        let s_decoder = &style[0..128];
        let s_prosody = &style[128..256];
        let pool = Some(self.pool.as_ref());

        // 1. ALBERT Encoder -> d_en [512, seq_len]
        let d_en = self.run_albert(&tokens, pool)?;

        // 2. Text Encoder -> t_en [512, seq_len]
        let t_en = self.run_text_encoder(&tokens, pool)?;

        // 3. Prosody Predictor -> (asr_aligned [512, T], f0 [2*T], n_amp [2*T], T)
        let (asr_aligned, f0, n_amp, total_frames) =
            self.run_predictor(&d_en, &t_en, s_prosody, seq_len, speed, pool)?;

        // 4. Decoder -> dec_out [512, 2*total_frames]
        let dec_out = self.run_decoder(
            &asr_aligned,
            &f0,
            &n_amp,
            s_decoder,
            total_frames,
            pool,
        )?;

        // 5. ISTFTNet Generator -> audio PCM at 24000 Hz
        let pcm = self.run_generator(&dec_out, &f0, s_decoder, total_frames * 2, pool)?;
        Ok((pcm, 24000))
    }

    fn run_albert(&self, tokens: &[u32], pool: Option<&ThreadPool>) -> Result<Vec<f32>> {
        let seq_len = tokens.len();
        let emb_w = req_tensor(&self.file, "bert.embeddings.word_embeddings.weight")?;
        let emb_dim = emb_w.shape[1] as usize;
        let pos_w = req_tensor(&self.file, "bert.embeddings.position_embeddings.weight")?;
        let tok_type_w = req_tensor(&self.file, "bert.embeddings.token_type_embeddings.weight")?;

        let mut emb = vec![0.0f32; seq_len * emb_dim];
        embedding_lookup(&mut emb, tokens, emb_w, emb_dim);
        let pos_ids: Vec<u32> = (0..seq_len as u32).collect();
        let mut pos_emb = vec![0.0f32; seq_len * emb_dim];
        embedding_lookup(&mut pos_emb, &pos_ids, pos_w, emb_dim);
        vec_add_inplace(&mut emb, &pos_emb);
        let mut type0 = vec![0.0f32; emb_dim];
        embedding_lookup(&mut type0, &[0u32], tok_type_w, emb_dim);
        for i in 0..seq_len {
            vec_add_inplace(&mut emb[i * emb_dim..(i + 1) * emb_dim], &type0);
        }

        let emb_ln_g = req_f32(&self.file, "bert.embeddings.LayerNorm.weight")?;
        let emb_ln_b = req_f32(&self.file, "bert.embeddings.LayerNorm.bias")?;
        let mut emb_norm = vec![0.0f32; seq_len * emb_dim];
        layernorm(
            &mut emb_norm,
            &emb,
            Some(emb_ln_g),
            Some(emb_ln_b),
            seq_len,
            emb_dim,
            self.eps,
        );

        let proj_w = req_tensor(&self.file, "bert.encoder.embedding_hidden_mapping_in.weight")?;
        let proj_b = opt_f32(&self.file, "bert.encoder.embedding_hidden_mapping_in.bias")?;
        let hdim = self.hidden_dim;
        let mut hidden = vec![0.0f32; seq_len * hdim];
        gemm(
            &mut hidden,
            &emb_norm,
            proj_w,
            proj_b,
            seq_len,
            hdim,
            emb_dim,
            pool,
        );

        let prefix = "bert.encoder.layer";
        let q_w = req_tensor(&self.file, &format!("{prefix}.attention.query.weight"))?;
        let q_b = opt_f32(&self.file, &format!("{prefix}.attention.query.bias"))?;
        let k_w = req_tensor(&self.file, &format!("{prefix}.attention.key.weight"))?;
        let k_b = opt_f32(&self.file, &format!("{prefix}.attention.key.bias"))?;
        let v_w = req_tensor(&self.file, &format!("{prefix}.attention.value.weight"))?;
        let v_b = opt_f32(&self.file, &format!("{prefix}.attention.value.bias"))?;
        let o_w = req_tensor(&self.file, &format!("{prefix}.attention.dense.weight"))?;
        let o_b = opt_f32(&self.file, &format!("{prefix}.attention.dense.bias"))?;
        let attn_ln_g = req_f32(&self.file, &format!("{prefix}.attention.LayerNorm.weight"))?;
        let attn_ln_b = req_f32(&self.file, &format!("{prefix}.attention.LayerNorm.bias"))?;
        let ffn_w = req_tensor(&self.file, &format!("{prefix}.ffn.weight"))?;
        let ffn_b = opt_f32(&self.file, &format!("{prefix}.ffn.bias"))?;
        let ffn_out_w = req_tensor(&self.file, &format!("{prefix}.ffn_output.weight"))?;
        let ffn_out_b = opt_f32(&self.file, &format!("{prefix}.ffn_output.bias"))?;
        let full_ln_g = req_f32(&self.file, &format!("{prefix}.full_layer_layer_norm.weight"))?;
        let full_ln_b = req_f32(&self.file, &format!("{prefix}.full_layer_layer_norm.bias"))?;

        let mut q = vec![0.0f32; seq_len * hdim];
        let mut k = vec![0.0f32; seq_len * hdim];
        let mut v = vec![0.0f32; seq_len * hdim];
        let mut q_trans = vec![0.0f32; seq_len * hdim];
        let mut k_trans = vec![0.0f32; seq_len * hdim];
        let mut v_trans = vec![0.0f32; seq_len * hdim];
        let mut attn_trans = vec![0.0f32; seq_len * hdim];
        let mut attn_out = vec![0.0f32; seq_len * hdim];
        let mut proj_out = vec![0.0f32; seq_len * hdim];
        let mut ffn_mid = vec![0.0f32; seq_len * self.intermediate_dim];
        let mut ffn_out = vec![0.0f32; seq_len * hdim];
        let mut scores = vec![0.0f32; self.num_heads * seq_len * seq_len];
        let scale = 1.0 / (self.head_dim as f32).sqrt();

        for _ in 0..self.num_layers {
            gemm(&mut q, &hidden, q_w, q_b, seq_len, hdim, hdim, pool);
            gemm(&mut k, &hidden, k_w, k_b, seq_len, hdim, hdim, pool);
            gemm(&mut v, &hidden, v_w, v_b, seq_len, hdim, hdim, pool);

            for s in 0..seq_len {
                for h in 0..self.num_heads {
                    let src = (s * self.num_heads + h) * self.head_dim;
                    let dst = (h * seq_len + s) * self.head_dim;
                    q_trans[dst..dst + self.head_dim].copy_from_slice(&q[src..src + self.head_dim]);
                    k_trans[dst..dst + self.head_dim].copy_from_slice(&k[src..src + self.head_dim]);
                    v_trans[dst..dst + self.head_dim].copy_from_slice(&v[src..src + self.head_dim]);
                }
            }

            attention(
                &mut attn_trans,
                Some(&mut scores),
                &q_trans,
                &k_trans,
                &v_trans,
                1,
                self.num_heads,
                seq_len,
                seq_len,
                self.head_dim,
                scale,
                false,
                None,
                pool,
            );

            for h in 0..self.num_heads {
                for s in 0..seq_len {
                    let src = (h * seq_len + s) * self.head_dim;
                    let dst = (s * self.num_heads + h) * self.head_dim;
                    attn_out[dst..dst + self.head_dim]
                        .copy_from_slice(&attn_trans[src..src + self.head_dim]);
                }
            }

            gemm(&mut proj_out, &attn_out, o_w, o_b, seq_len, hdim, hdim, pool);
            vec_add_inplace(&mut proj_out, &hidden);
            layernorm(
                &mut hidden,
                &proj_out,
                Some(attn_ln_g),
                Some(attn_ln_b),
                seq_len,
                hdim,
                self.eps,
            );

            gemm(
                &mut ffn_mid,
                &hidden,
                ffn_w,
                ffn_b,
                seq_len,
                self.intermediate_dim,
                hdim,
                pool,
            );
            gelu(&mut ffn_mid);
            gemm(
                &mut ffn_out,
                &ffn_mid,
                ffn_out_w,
                ffn_out_b,
                seq_len,
                hdim,
                self.intermediate_dim,
                pool,
            );
            vec_add_inplace(&mut ffn_out, &hidden);
            layernorm(
                &mut hidden,
                &ffn_out,
                Some(full_ln_g),
                Some(full_ln_b),
                seq_len,
                hdim,
                self.eps,
            );
        }

        let bert_enc_w = req_tensor(&self.file, "bert_encoder.weight")?;
        let bert_enc_b = opt_f32(&self.file, "bert_encoder.bias")?;
        let mut d_en_t = vec![0.0f32; seq_len * 512];
        gemm(
            &mut d_en_t,
            &hidden,
            bert_enc_w,
            bert_enc_b,
            seq_len,
            512,
            hdim,
            pool,
        );
        Ok(transpose_2d(&d_en_t, seq_len, 512))
    }

    fn run_text_encoder(&self, tokens: &[u32], pool: Option<&ThreadPool>) -> Result<Vec<f32>> {
        let seq_len = tokens.len();
        let emb_w = req_tensor(&self.file, "text_encoder.embedding.weight")?;
        let mut x_seq = vec![0.0f32; seq_len * 512];
        embedding_lookup(&mut x_seq, tokens, emb_w, 512);

        let mut cur = transpose_2d(&x_seq, seq_len, 512);
        let mut nxt = vec![0.0f32; 512 * seq_len];

        for l in 0..3 {
            let cw = req_f32(&self.file, &format!("text_encoder.cnn.{l}.0.weight"))?;
            let cb = opt_f32(&self.file, &format!("text_encoder.cnn.{l}.0.bias"))?;
            conv1d(&mut nxt, &cur, cw, cb, 512, 512, seq_len, 5, 1, 2, pool);

            let gamma = req_f32(&self.file, &format!("text_encoder.cnn.{l}.1.gamma"))?;
            let beta = req_f32(&self.file, &format!("text_encoder.cnn.{l}.1.beta"))?;
            // Channel-wise LayerNorm at each time step t
            for t in 0..seq_len {
                let mut mean = 0.0f32;
                for c in 0..512 {
                    mean += nxt[c * seq_len + t];
                }
                mean /= 512.0;
                let mut var = 0.0f32;
                for c in 0..512 {
                    let d = nxt[c * seq_len + t] - mean;
                    var += d * d;
                }
                let inv_std = 1.0 / (var / 512.0 + 1e-5).sqrt();
                for c in 0..512 {
                    let v = (nxt[c * seq_len + t] - mean) * inv_std * gamma[c] + beta[c];
                    nxt[c * seq_len + t] = v;
                }
            }
            leaky_relu(&mut nxt, 0.2);
            std::mem::swap(&mut cur, &mut nxt);
        }

        let lstm_in = transpose_2d(&cur, 512, seq_len);
        let mut lstm_out = vec![0.0f32; seq_len * 512];
        bilstm(
            &mut lstm_out,
            &lstm_in,
            req_f32(&self.file, "text_encoder.lstm.weight_ih_l0")?,
            req_f32(&self.file, "text_encoder.lstm.weight_hh_l0")?,
            opt_f32(&self.file, "text_encoder.lstm.bias_ih_l0")?,
            opt_f32(&self.file, "text_encoder.lstm.bias_hh_l0")?,
            req_f32(&self.file, "text_encoder.lstm.weight_ih_l0_reverse")?,
            req_f32(&self.file, "text_encoder.lstm.weight_hh_l0_reverse")?,
            opt_f32(&self.file, "text_encoder.lstm.bias_ih_l0_reverse")?,
            opt_f32(&self.file, "text_encoder.lstm.bias_hh_l0_reverse")?,
            seq_len,
            512,
            256,
            pool,
        );
        Ok(transpose_2d(&lstm_out, seq_len, 512))
    }

    fn run_ada_layer_norm(
        &self,
        x: &mut [f32],
        style: &[f32],
        prefix: &str,
        seq_len: usize,
        channels: usize,
        pool: Option<&ThreadPool>,
    ) -> Result<()> {
        let fc_w = req_tensor(&self.file, &format!("{prefix}.fc.weight"))?;
        let fc_b = opt_f32(&self.file, &format!("{prefix}.fc.bias"))?;
        let mut fc_out = vec![0.0f32; 2 * channels];
        gemm(
            &mut fc_out,
            style,
            fc_w,
            fc_b,
            1,
            2 * channels,
            style.len(),
            pool,
        );

        let mut normed = vec![0.0f32; seq_len * channels];
        layernorm(&mut normed, x, None, None, seq_len, channels, 1e-5);
        for t in 0..seq_len {
            for c in 0..channels {
                let gamma = 1.0 + fc_out[c];
                let beta = fc_out[channels + c];
                x[t * channels + c] = normed[t * channels + c] * gamma + beta;
            }
        }
        Ok(())
    }

    fn run_predictor(
        &self,
        d_en: &[f32],
        t_en: &[f32],
        s_prosody: &[f32],
        seq_len: usize,
        speed: f32,
        pool: Option<&ThreadPool>,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, usize)> {
        // Build [seq_len, 640] from d_en [512, seq_len] + s_prosody [128]
        let mut en_seq = vec![0.0f32; seq_len * 640];
        for t in 0..seq_len {
            for c in 0..512 {
                en_seq[t * 640 + c] = d_en[c * seq_len + t];
            }
            en_seq[t * 640 + 512..t * 640 + 640].copy_from_slice(s_prosody);
        }

        let mut d_seq = vec![0.0f32; seq_len * 512];
        for block in 0..3 {
            let lstm_idx = block * 2;
            let norm_idx = block * 2 + 1;
            let lp = format!("predictor.text_encoder.lstms.{lstm_idx}");
            bilstm(
                &mut d_seq,
                &en_seq,
                req_f32(&self.file, &format!("{lp}.weight_ih_l0"))?,
                req_f32(&self.file, &format!("{lp}.weight_hh_l0"))?,
                opt_f32(&self.file, &format!("{lp}.bias_ih_l0"))?,
                opt_f32(&self.file, &format!("{lp}.bias_hh_l0"))?,
                req_f32(&self.file, &format!("{lp}.weight_ih_l0_reverse"))?,
                req_f32(&self.file, &format!("{lp}.weight_hh_l0_reverse"))?,
                opt_f32(&self.file, &format!("{lp}.bias_ih_l0_reverse"))?,
                opt_f32(&self.file, &format!("{lp}.bias_hh_l0_reverse"))?,
                seq_len,
                640,
                256,
                pool,
            );
            let np = format!("predictor.text_encoder.lstms.{norm_idx}");
            self.run_ada_layer_norm(&mut d_seq, s_prosody, &np, seq_len, 512, pool)?;
            for t in 0..seq_len {
                en_seq[t * 640..t * 640 + 512].copy_from_slice(&d_seq[t * 512..(t + 1) * 512]);
                en_seq[t * 640 + 512..t * 640 + 640].copy_from_slice(s_prosody);
            }
        }

        // Predictor LSTM -> Duration Projection
        let mut dur_lstm_out = vec![0.0f32; seq_len * 512];
        bilstm(
            &mut dur_lstm_out,
            &en_seq,
            req_f32(&self.file, "predictor.lstm.weight_ih_l0")?,
            req_f32(&self.file, "predictor.lstm.weight_hh_l0")?,
            opt_f32(&self.file, "predictor.lstm.bias_ih_l0")?,
            opt_f32(&self.file, "predictor.lstm.bias_hh_l0")?,
            req_f32(&self.file, "predictor.lstm.weight_ih_l0_reverse")?,
            req_f32(&self.file, "predictor.lstm.weight_hh_l0_reverse")?,
            opt_f32(&self.file, "predictor.lstm.bias_ih_l0_reverse")?,
            opt_f32(&self.file, "predictor.lstm.bias_hh_l0_reverse")?,
            seq_len,
            640,
            256,
            pool,
        );

        let dur_w = req_tensor(&self.file, "predictor.duration_proj.linear_layer.weight")?;
        let dur_b = opt_f32(&self.file, "predictor.duration_proj.linear_layer.bias")?;
        let dur_bins = dur_w.shape[0] as usize;
        let mut dur_logits = vec![0.0f32; seq_len * dur_bins];
        gemm(
            &mut dur_logits,
            &dur_lstm_out,
            dur_w,
            dur_b,
            seq_len,
            dur_bins,
            512,
            pool,
        );

        let spd = speed.max(0.1);
        let mut durations = Vec::with_capacity(seq_len);
        let mut total_frames = 0usize;
        for t in 0..seq_len {
            let mut sum = 0.0f32;
            for b in 0..dur_bins {
                let v = dur_logits[t * dur_bins + b];
                sum += 1.0 / (1.0 + (-v).exp());
            }
            let d = (sum / spd).round().max(1.0) as usize;
            durations.push(d);
            total_frames += d;
        }

        // Repeat interleave en_seq [seq_len, 640] and t_en [512, seq_len]
        let mut en_aligned_seq = vec![0.0f32; total_frames * 640];
        let mut asr_aligned = vec![0.0f32; 512 * total_frames];
        let mut cur_f = 0usize;
        for (t, &d) in durations.iter().enumerate() {
            let src_en = &en_seq[t * 640..(t + 1) * 640];
            for _ in 0..d {
                en_aligned_seq[cur_f * 640..(cur_f + 1) * 640].copy_from_slice(src_en);
                for c in 0..512 {
                    asr_aligned[c * total_frames + cur_f] = t_en[c * seq_len + t];
                }
                cur_f += 1;
            }
        }

        // Shared BiLSTM -> F0 and N branches
        let mut shared_out = vec![0.0f32; total_frames * 512];
        bilstm(
            &mut shared_out,
            &en_aligned_seq,
            req_f32(&self.file, "predictor.shared.weight_ih_l0")?,
            req_f32(&self.file, "predictor.shared.weight_hh_l0")?,
            opt_f32(&self.file, "predictor.shared.bias_ih_l0")?,
            opt_f32(&self.file, "predictor.shared.bias_hh_l0")?,
            req_f32(&self.file, "predictor.shared.weight_ih_l0_reverse")?,
            req_f32(&self.file, "predictor.shared.weight_hh_l0_reverse")?,
            opt_f32(&self.file, "predictor.shared.bias_ih_l0_reverse")?,
            opt_f32(&self.file, "predictor.shared.bias_hh_l0_reverse")?,
            total_frames,
            640,
            256,
            pool,
        );
        let shared_ch = transpose_2d(&shared_out, total_frames, 512);
        let up_frames = total_frames * 2;

        // F0 branch: 512 -> 512 -> 256 (upsample) -> 256 -> 1
        let mut f0_0 = vec![0.0f32; 512 * total_frames];
        adain_resblk1d(
            &self.file,
            "predictor.F0.0",
            &mut f0_0,
            &shared_ch,
            s_prosody,
            512,
            512,
            total_frames,
            false,
            pool,
        )?;
        let mut f0_1 = vec![0.0f32; 256 * up_frames];
        adain_resblk1d(
            &self.file,
            "predictor.F0.1",
            &mut f0_1,
            &f0_0,
            s_prosody,
            512,
            256,
            total_frames,
            true,
            pool,
        )?;
        let mut f0_2 = vec![0.0f32; 256 * up_frames];
        adain_resblk1d(
            &self.file,
            "predictor.F0.2",
            &mut f0_2,
            &f0_1,
            s_prosody,
            256,
            256,
            up_frames,
            false,
            pool,
        )?;
        let mut f0 = vec![0.0f32; up_frames];
        conv1d(
            &mut f0,
            &f0_2,
            req_f32(&self.file, "predictor.F0_proj.weight")?,
            opt_f32(&self.file, "predictor.F0_proj.bias")?,
            256,
            1,
            up_frames,
            1,
            1,
            0,
            pool,
        );

        // N branch: 512 -> 512 -> 256 (upsample) -> 256 -> 1
        let mut n_0 = vec![0.0f32; 512 * total_frames];
        adain_resblk1d(
            &self.file,
            "predictor.N.0",
            &mut n_0,
            &shared_ch,
            s_prosody,
            512,
            512,
            total_frames,
            false,
            pool,
        )?;
        let mut n_1 = vec![0.0f32; 256 * up_frames];
        adain_resblk1d(
            &self.file,
            "predictor.N.1",
            &mut n_1,
            &n_0,
            s_prosody,
            512,
            256,
            total_frames,
            true,
            pool,
        )?;
        let mut n_2 = vec![0.0f32; 256 * up_frames];
        adain_resblk1d(
            &self.file,
            "predictor.N.2",
            &mut n_2,
            &n_1,
            s_prosody,
            256,
            256,
            up_frames,
            false,
            pool,
        )?;
        let mut n_amp = vec![0.0f32; up_frames];
        conv1d(
            &mut n_amp,
            &n_2,
            req_f32(&self.file, "predictor.N_proj.weight")?,
            opt_f32(&self.file, "predictor.N_proj.bias")?,
            256,
            1,
            up_frames,
            1,
            1,
            0,
            pool,
        );

        Ok((asr_aligned, f0, n_amp, total_frames))
    }

    fn run_decoder(
        &self,
        asr_aligned: &[f32],
        f0: &[f32],
        n_amp: &[f32],
        s_decoder: &[f32],
        total_frames: usize,
        pool: Option<&ThreadPool>,
    ) -> Result<Vec<f32>> {
        let up_frames = total_frames * 2;
        let mut f0_down = vec![0.0f32; total_frames];
        conv1d(
            &mut f0_down,
            f0,
            req_f32(&self.file, "decoder.F0_conv.weight")?,
            opt_f32(&self.file, "decoder.F0_conv.bias")?,
            1,
            1,
            up_frames,
            3,
            2,
            1,
            pool,
        );
        let mut n_down = vec![0.0f32; total_frames];
        conv1d(
            &mut n_down,
            n_amp,
            req_f32(&self.file, "decoder.N_conv.weight")?,
            opt_f32(&self.file, "decoder.N_conv.bias")?,
            1,
            1,
            up_frames,
            3,
            2,
            1,
            pool,
        );

        let mut enc_in = vec![0.0f32; 514 * total_frames];
        enc_in[..512 * total_frames].copy_from_slice(asr_aligned);
        enc_in[512 * total_frames..513 * total_frames].copy_from_slice(&f0_down);
        enc_in[513 * total_frames..514 * total_frames].copy_from_slice(&n_down);

        let mut x = vec![0.0f32; 1024 * total_frames];
        adain_resblk1d(
            &self.file,
            "decoder.encode",
            &mut x,
            &enc_in,
            s_decoder,
            514,
            1024,
            total_frames,
            false,
            pool,
        )?;

        let mut asr_res = vec![0.0f32; 64 * total_frames];
        conv1d(
            &mut asr_res,
            asr_aligned,
            req_f32(&self.file, "decoder.asr_res.0.weight")?,
            opt_f32(&self.file, "decoder.asr_res.0.bias")?,
            512,
            64,
            total_frames,
            1,
            1,
            0,
            pool,
        );

        for blk in 0..4 {
            let mut dec_in = vec![0.0f32; 1090 * total_frames];
            dec_in[..1024 * total_frames].copy_from_slice(&x);
            dec_in[1024 * total_frames..1088 * total_frames].copy_from_slice(&asr_res);
            dec_in[1088 * total_frames..1089 * total_frames].copy_from_slice(&f0_down);
            dec_in[1089 * total_frames..1090 * total_frames].copy_from_slice(&n_down);

            let upsample = blk == 3;
            let out_dim = if upsample { 512 } else { 1024 };
            let out_len = if upsample { up_frames } else { total_frames };
            let mut nxt = vec![0.0f32; out_dim * out_len];
            adain_resblk1d(
                &self.file,
                &format!("decoder.decode.{blk}"),
                &mut nxt,
                &dec_in,
                s_decoder,
                1090,
                out_dim,
                total_frames,
                upsample,
                pool,
            )?;
            x = nxt;
        }

        Ok(x)
    }

    fn run_generator(
        &self,
        dec_out: &[f32],
        f0: &[f32],
        s_decoder: &[f32],
        cur_len: usize,
        pool: Option<&ThreadPool>,
    ) -> Result<Vec<f32>> {
        let t_audio = cur_len * 300;
        let mut f0_up = vec![0.0f32; t_audio];
        for (i, &val) in f0.iter().take(cur_len).enumerate() {
            f0_up[i * 300..(i + 1) * 300].fill(val);
        }

        // SourceModuleHnNSF: 9 harmonics
        let mut har_sin = vec![0.0f32; t_audio * 9];
        for h in 1..=9 {
            let mut phase = 0.0f64;
            for t in 0..t_audio {
                let f = f0_up[t];
                let rad = (f as f64 / 24000.0) * (h as f64);
                phase = (phase + rad).fract();
                if phase < 0.0 {
                    phase += 1.0;
                }
                let s = if f > 10.0 {
                    (phase * 2.0 * std::f64::consts::PI).sin() as f32 * 0.1
                } else {
                    0.0
                };
                har_sin[t * 9 + (h - 1)] = s;
            }
        }

        let mut har_source = vec![0.0f32; t_audio];
        gemm(
            &mut har_source,
            &har_sin,
            req_tensor(&self.file, "decoder.generator.m_source.l_linear.weight")?,
            opt_f32(&self.file, "decoder.generator.m_source.l_linear.bias")?,
            t_audio,
            1,
            9,
            pool,
        );
        for v in har_source.iter_mut() {
            *v = v.tanh();
        }

        // 20-point STFT (hop=5, reflect pad 10 on each side)
        let pad_len = t_audio + 20;
        let mut padded = vec![0.0f32; pad_len];
        for i in 0..10 {
            let src_idx = (10 - i).min(t_audio.saturating_sub(1));
            padded[i] = har_source[src_idx];
        }
        padded[10..10 + t_audio].copy_from_slice(&har_source);
        for i in 0..10 {
            let src_idx = t_audio.saturating_sub(2 + i);
            padded[10 + t_audio + i] = har_source[src_idx];
        }

        let mut hann = [0.0f32; 20];
        for n in 0..20 {
            hann[n] = 0.5 * (1.0 - (2.0 * std::f32::consts::PI * n as f32 / 20.0).cos());
        }
        let (cos_t, sin_t) = dft_tables();
        let n_frames = t_audio / 5 + 1;
        let mut har = vec![0.0f32; 22 * n_frames];
        for k in 0..n_frames {
            let start = k * 5;
            let mut win_frame = [0.0f32; 20];
            for n in 0..20 {
                win_frame[n] = padded[start + n] * hann[n];
            }
            for b in 0..11 {
                let mut re = 0.0f32;
                let mut im = 0.0f32;
                for n in 0..20 {
                    re += win_frame[n] * cos_t[b][n];
                    im -= win_frame[n] * sin_t[b][n];
                }
                har[b * n_frames + k] = (re * re + im * im + 1e-18).sqrt();
                har[(11 + b) * n_frames + k] = im.atan2(re);
            }
        }

        // Stage 0: 512 -> 256, upsample 10x
        let mut x = dec_out.to_vec();
        leaky_relu(&mut x, 0.1);
        let up0_len = cur_len * 10;
        let mut up0 = vec![0.0f32; 256 * up0_len];
        conv_transpose1d(
            &mut up0,
            &x,
            req_f32(&self.file, "decoder.generator.ups.0.weight")?,
            opt_f32(&self.file, "decoder.generator.ups.0.bias")?,
            512,
            256,
            cur_len,
            20,
            10,
            5,
            1,
            pool,
        );

        let src0_len = (n_frames + 6 - 12) / 6 + 1;
        let mut src0 = vec![0.0f32; 256 * src0_len];
        conv1d(
            &mut src0,
            &har,
            req_f32(&self.file, "decoder.generator.noise_convs.0.weight")?,
            opt_f32(&self.file, "decoder.generator.noise_convs.0.bias")?,
            22,
            256,
            n_frames,
            12,
            6,
            3,
            pool,
        );
        let mut src0_res = vec![0.0f32; 256 * src0_len];
        adain_resblock1(
            &self.file,
            "decoder.generator.noise_res.0",
            &mut src0_res,
            &src0,
            s_decoder,
            256,
            src0_len,
            7,
            [1, 3, 5],
            pool,
        )?;
        let add0_len = up0_len.min(src0_len);
        for c in 0..256 {
            for t in 0..add0_len {
                up0[c * up0_len + t] += src0_res[c * src0_len + t];
            }
        }

        let rb_kernels = [3usize, 7, 11];
        let mut rb0_accum = vec![0.0f32; 256 * up0_len];
        let mut rb0_out = vec![0.0f32; 256 * up0_len];
        for (j, &kern) in rb_kernels.iter().enumerate() {
            adain_resblock1(
                &self.file,
                &format!("decoder.generator.resblocks.{j}"),
                &mut rb0_out,
                &up0,
                s_decoder,
                256,
                up0_len,
                kern,
                [1, 3, 5],
                pool,
            )?;
            vec_add_inplace(&mut rb0_accum, &rb0_out);
        }
        for v in rb0_accum.iter_mut() {
            *v /= 3.0;
        }

        // Stage 1: 256 -> 128, upsample 6x + ReflectionPad1d(1, 0)
        leaky_relu(&mut rb0_accum, 0.1);
        let up1_raw_len = up0_len * 6;
        let mut up1_raw = vec![0.0f32; 128 * up1_raw_len];
        conv_transpose1d(
            &mut up1_raw,
            &rb0_accum,
            req_f32(&self.file, "decoder.generator.ups.1.weight")?,
            opt_f32(&self.file, "decoder.generator.ups.1.bias")?,
            256,
            128,
            up0_len,
            12,
            6,
            3,
            1,
            pool,
        );

        let up1_len = up1_raw_len + 1;
        let mut up1 = vec![0.0f32; 128 * up1_len];
        for c in 0..128 {
            let src = &up1_raw[c * up1_raw_len..(c + 1) * up1_raw_len];
            let dst = &mut up1[c * up1_len..(c + 1) * up1_len];
            dst[0] = if up1_raw_len > 1 { src[1] } else { src[0] };
            dst[1..].copy_from_slice(src);
        }

        let mut src1 = vec![0.0f32; 128 * n_frames];
        conv1d(
            &mut src1,
            &har,
            req_f32(&self.file, "decoder.generator.noise_convs.1.weight")?,
            opt_f32(&self.file, "decoder.generator.noise_convs.1.bias")?,
            22,
            128,
            n_frames,
            1,
            1,
            0,
            pool,
        );
        let mut src1_res = vec![0.0f32; 128 * n_frames];
        adain_resblock1(
            &self.file,
            "decoder.generator.noise_res.1",
            &mut src1_res,
            &src1,
            s_decoder,
            128,
            n_frames,
            11,
            [1, 3, 5],
            pool,
        )?;
        let add1_len = up1_len.min(n_frames);
        for c in 0..128 {
            for t in 0..add1_len {
                up1[c * up1_len + t] += src1_res[c * n_frames + t];
            }
        }

        let mut rb1_accum = vec![0.0f32; 128 * up1_len];
        let mut rb1_out = vec![0.0f32; 128 * up1_len];
        for (j, &kern) in rb_kernels.iter().enumerate() {
            adain_resblock1(
                &self.file,
                &format!("decoder.generator.resblocks.{}", 3 + j),
                &mut rb1_out,
                &up1,
                s_decoder,
                128,
                up1_len,
                kern,
                [1, 3, 5],
                pool,
            )?;
            vec_add_inplace(&mut rb1_accum, &rb1_out);
        }
        for v in rb1_accum.iter_mut() {
            *v /= 3.0;
        }

        // Conv Post: 128 -> 22, k=7, p=3
        leaky_relu(&mut rb1_accum, 0.01);
        let mut post_out = vec![0.0f32; 22 * up1_len];
        conv1d(
            &mut post_out,
            &rb1_accum,
            req_f32(&self.file, "decoder.generator.conv_post.weight")?,
            opt_f32(&self.file, "decoder.generator.conv_post.bias")?,
            128,
            22,
            up1_len,
            7,
            1,
            3,
            pool,
        );

        // 20-point Inverse STFT
        let k_inv = up1_len;
        let (spec, phase) = post_out.split_at_mut(11 * k_inv);
        for v in spec.iter_mut() {
            *v = v.exp();
        }
        for v in phase.iter_mut() {
            *v = v.sin();
        }

        let mut ola = vec![0.0f32; k_inv * 5 + 25];
        let mut win_env = vec![0.0f32; k_inv * 5 + 25];
        for k in 0..k_inv {
            let mut w_re = [0.0f32; 11];
            let mut w_im = [0.0f32; 11];
            for b in 0..=10 {
                let w = if b == 0 || b == 10 { 1.0 } else { 2.0 };
                let mag = spec[b * k_inv + k];
                let ph = phase[b * k_inv + k];
                w_re[b] = w * mag * ph.cos();
                w_im[b] = w * mag * ph.sin();
            }
            for n in 0..20 {
                let mut val = 0.0f32;
                for b in 0..=10 {
                    val += w_re[b] * cos_t[b][n] - w_im[b] * sin_t[b][n];
                }
                ola[k * 5 + n] += (val * 0.05) * hann[n];
                win_env[k * 5 + n] += hann[n] * hann[n];
            }
        }

        let final_samples = (k_inv - 1) * 5;
        let mut audio = vec![0.0f32; final_samples];
        for i in 0..final_samples {
            let env = win_env[10 + i];
            audio[i] = if env > 1e-8 { ola[10 + i] / env } else { 0.0 };
        }
        Ok(audio)
    }
}

impl TextToSpeech for KokoroModel {
    fn synthesize(&mut self, text: &str, voice: &str, speed: f32) -> Result<(Vec<f32>, u32)> {
        self.synthesize_pcm(text, voice, speed)
    }
}

impl Architecture for KokoroModel {
    fn info(&self) -> &'static ArchInfo {
        arch_info(ArchId::Kokoro)
    }

    fn file(&self) -> &ModelFile {
        &self.file
    }

    fn tts(&mut self) -> Option<&mut dyn TextToSpeech> {
        Some(self)
    }
}
