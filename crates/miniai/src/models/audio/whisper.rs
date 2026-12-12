use crate::arch::{ArchInfo, Architecture, Transcriber, arch_info};
use crate::arena::Arena;
use crate::error::{Error, Result};
use crate::format::ArchId;
use crate::kernels::{
    attention, conv1d, gelu, gemm, layernorm, sinusoidal_pos_embedding, softmax,
};
use crate::model_file::ModelFile;
use crate::models::common::{embedding_lookup, vec_add_inplace};
use crate::processing::audio::{MelFilterbank, compute_log_mel_spectrogram, load_wav_bytes};
use crate::processing::tokenizer::TextTokenizer;
use crate::processing::tokenizer::bpe::BpeTokenizer;
use crate::tensor::Weight;
use crate::threadpool::ThreadPool;
use std::sync::Arc;

const WHISPER_TOKEN_EOT: u32 = 50257;
const WHISPER_TOKEN_SOT: u32 = 50258;
const WHISPER_TOKEN_TRANSCRIBE: u32 = 50359;
const WHISPER_TOKEN_NOTIMESTAMPS: u32 = 50363;

pub struct WhisperModel {
    file: ModelFile,
    pool: Arc<ThreadPool>,
    tok: Option<Arc<BpeTokenizer>>,
    filterbank: MelFilterbank,
    arena: Arena,
    hidden_dim: usize,
    num_layers: usize,
    num_heads: usize,
    num_dec_layers: usize,
    num_dec_heads: usize,
    head_dim: usize,
    intermediate_dim: usize,
    max_seq_len: usize,
    vocab_size: usize,
    eps: f32,
}

fn resolve_whisper_weight<'a>(file: &'a ModelFile, name: &str) -> Option<Weight<'a>> {
    if let Some(w) = file.tensor(name) {
        return Some(w);
    }
    if let Some(w) = file.tensor(&format!("model.{name}")) {
        return Some(w);
    }
    if name.contains("decoder.token_embedding.weight") {
        if let Some(w) = file.tensor("model.decoder.embed_tokens.weight") {
            return Some(w);
        }
        if let Some(w) = file.tensor("proj_out.weight") {
            return Some(w);
        }
    }
    if name.contains("decoder.positional_embedding")
        && let Some(w) = file.tensor("model.decoder.embed_positions.weight")
    {
        return Some(w);
    }
    None
}

fn resolve_whisper_f32<'a>(file: &'a ModelFile, name: &str) -> Result<Option<&'a [f32]>> {
    match resolve_whisper_weight(file, name) {
        Some(w) => Ok(Some(w.as_f32()?)),
        None => Ok(None),
    }
}

impl WhisperModel {
    pub fn load(file: ModelFile, pool: Arc<ThreadPool>) -> Result<Self> {
        let hdr = file.header();
        let hidden_dim = hdr.hidden_dim.max(1) as usize;
        let num_layers = hdr.num_layers.max(1) as usize;
        let num_heads = hdr.num_heads.max(1) as usize;
        let num_dec_layers = if hdr.num_decoder_layers > 0 {
            hdr.num_decoder_layers as usize
        } else {
            num_layers
        };
        let num_dec_heads = if hdr.num_decoder_heads > 0 {
            hdr.num_decoder_heads as usize
        } else {
            num_heads
        };
        let head_dim = hidden_dim / num_heads;
        let intermediate_dim = if hdr.intermediate_dim > 0 {
            hdr.intermediate_dim as usize
        } else {
            4 * hidden_dim
        };
        let max_seq_len = if hdr.max_seq_len > 0 {
            hdr.max_seq_len as usize
        } else {
            448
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

        let filterbank = match file.mel_bytes() {
            Some(b) => MelFilterbank::from_bytes(b).unwrap_or_else(|_| MelFilterbank::whisper_default()),
            None => MelFilterbank::whisper_default(),
        };

        let conv2_len = 1500usize;
        let needed = (hidden_dim * 3000
            + 13 * conv2_len * hidden_dim
            + conv2_len * intermediate_dim
            + num_heads * conv2_len * conv2_len)
            * 4
            + 16 * 1024 * 1024;
        let arena = Arena::new(needed.max(128 * 1024 * 1024))?;

        Ok(Self {
            file,
            pool,
            tok,
            filterbank,
            arena,
            hidden_dim,
            num_layers,
            num_heads,
            num_dec_layers,
            num_dec_heads,
            head_dim,
            intermediate_dim,
            max_seq_len,
            vocab_size,
            eps,
        })
    }

    fn encode_audio(&mut self, mel: &[f32], num_frames: usize) -> Result<(Vec<f32>, usize)> {
        let h = self.hidden_dim;
        let inter = self.intermediate_dim;
        let conv2_len = num_frames.div_ceil(2);
        let attn_scale = 1.0 / (self.head_dim as f32).sqrt();

        self.arena.reset();
        let total_floats = h * num_frames
            + h * conv2_len
            + conv2_len * h * 12
            + self.num_heads * conv2_len * conv2_len
            + conv2_len * inter;
        let buf = self.arena.alloc_f32(total_floats)?;

        let (conv1_out, rest) = buf.split_at_mut(h * num_frames);
        let (conv2_out, rest) = rest.split_at_mut(h * conv2_len);
        let (h_cur, rest) = rest.split_at_mut(conv2_len * h);
        let (pos_emb, rest) = rest.split_at_mut(conv2_len * h);
        let (h_next, rest) = rest.split_at_mut(conv2_len * h);
        let (ln_x, rest) = rest.split_at_mut(conv2_len * h);
        let (q, rest) = rest.split_at_mut(conv2_len * h);
        let (k, rest) = rest.split_at_mut(conv2_len * h);
        let (v, rest) = rest.split_at_mut(conv2_len * h);
        let (q_trans, rest) = rest.split_at_mut(conv2_len * h);
        let (k_trans, rest) = rest.split_at_mut(conv2_len * h);
        let (v_trans, rest) = rest.split_at_mut(conv2_len * h);
        let (attn_out, rest) = rest.split_at_mut(conv2_len * h);
        let (attn_out_trans, rest) = rest.split_at_mut(conv2_len * h);
        let (scores, mlp_act) = rest.split_at_mut(self.num_heads * conv2_len * conv2_len);
        // Note: `pos_emb` was split from `rest` above, and `attn_out_trans` + `h_next` + `ln_x` etc.
        // We have 12 `conv2_len * h` slices total, wait:
        // 1: h_cur, 2: pos_emb, 3: h_next, 4: ln_x, 5: q, 6: k, 7: v, 8: q_trans, 9: k_trans, 10: v_trans, 11: attn_out, 12: attn_out_trans -> 12!
        // Let's make sure `total_floats` has `12 * conv2_len * h` (we wrote `11` above, let's fix!).
        let _ = mlp_act;
        let pool = Some(self.pool.as_ref());

        let c1_w = resolve_whisper_f32(&self.file, "encoder.conv1.weight")?
            .ok_or_else(|| Error::Format("Missing encoder.conv1.weight".into()))?;
        let c1_b = resolve_whisper_f32(&self.file, "encoder.conv1.bias")?;
        conv1d(conv1_out, mel, c1_w, c1_b, 80, h, num_frames, 3, 1, 1, pool);
        gelu(conv1_out);

        let c2_w = resolve_whisper_f32(&self.file, "encoder.conv2.weight")?
            .ok_or_else(|| Error::Format("Missing encoder.conv2.weight".into()))?;
        let c2_b = resolve_whisper_f32(&self.file, "encoder.conv2.bias")?;
        conv1d(conv2_out, conv1_out, c2_w, c2_b, h, h, num_frames, 3, 2, 1, pool);
        gelu(conv2_out);

        for c in 0..h {
            for t in 0..conv2_len {
                h_cur[t * h + c] = conv2_out[c * conv2_len + t];
            }
        }

        if let Some(pos_w) = resolve_whisper_weight(&self.file, "encoder.embed_positions.weight") {
            let pos_ids: Vec<u32> = (0..conv2_len as u32).collect();
            embedding_lookup(pos_emb, &pos_ids, pos_w, h);
        } else {
            sinusoidal_pos_embedding(pos_emb, conv2_len, h);
        }
        vec_add_inplace(h_cur, pos_emb);

        for l in 0..self.num_layers {
            let ln1_w = resolve_whisper_f32(&self.file, &format!("encoder.layers.{l}.self_attn_layer_norm.weight"))?;
            let ln1_b = resolve_whisper_f32(&self.file, &format!("encoder.layers.{l}.self_attn_layer_norm.bias"))?;
            layernorm(ln_x, h_cur, ln1_w, ln1_b, conv2_len, h, self.eps);

            let qw = resolve_whisper_weight(&self.file, &format!("encoder.layers.{l}.self_attn.q_proj.weight"))
                .ok_or_else(|| Error::Format(format!("Missing encoder layer {l} q_proj")))?;
            let qb = resolve_whisper_f32(&self.file, &format!("encoder.layers.{l}.self_attn.q_proj.bias"))?;
            gemm(q, ln_x, qw, qb, conv2_len, h, h, pool);

            let kw = resolve_whisper_weight(&self.file, &format!("encoder.layers.{l}.self_attn.k_proj.weight"))
                .ok_or_else(|| Error::Format(format!("Missing encoder layer {l} k_proj")))?;
            gemm(k, ln_x, kw, None, conv2_len, h, h, pool);

            let vw = resolve_whisper_weight(&self.file, &format!("encoder.layers.{l}.self_attn.v_proj.weight"))
                .ok_or_else(|| Error::Format(format!("Missing encoder layer {l} v_proj")))?;
            let vb = resolve_whisper_f32(&self.file, &format!("encoder.layers.{l}.self_attn.v_proj.bias"))?;
            gemm(v, ln_x, vw, vb, conv2_len, h, h, pool);

            for s in 0..conv2_len {
                for nh in 0..self.num_heads {
                    let src = (s * self.num_heads + nh) * self.head_dim;
                    let dst = (nh * conv2_len + s) * self.head_dim;
                    q_trans[dst..dst + self.head_dim].copy_from_slice(&q[src..src + self.head_dim]);
                    k_trans[dst..dst + self.head_dim].copy_from_slice(&k[src..src + self.head_dim]);
                    v_trans[dst..dst + self.head_dim].copy_from_slice(&v[src..src + self.head_dim]);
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
                conv2_len,
                conv2_len,
                self.head_dim,
                attn_scale,
                false,
                None,
                pool,
            );

            for nh in 0..self.num_heads {
                for s in 0..conv2_len {
                    let src = (nh * conv2_len + s) * self.head_dim;
                    let dst = (s * self.num_heads + nh) * self.head_dim;
                    attn_out[dst..dst + self.head_dim]
                        .copy_from_slice(&attn_out_trans[src..src + self.head_dim]);
                }
            }

            let ow = resolve_whisper_weight(&self.file, &format!("encoder.layers.{l}.self_attn.out_proj.weight"))
                .ok_or_else(|| Error::Format(format!("Missing encoder layer {l} out_proj")))?;
            let ob = resolve_whisper_f32(&self.file, &format!("encoder.layers.{l}.self_attn.out_proj.bias"))?;
            gemm(h_next, attn_out, ow, ob, conv2_len, h, h, pool);
            vec_add_inplace(h_cur, h_next);

            let ln2_w = resolve_whisper_f32(&self.file, &format!("encoder.layers.{l}.final_layer_norm.weight"))?;
            let ln2_b = resolve_whisper_f32(&self.file, &format!("encoder.layers.{l}.final_layer_norm.bias"))?;
            layernorm(ln_x, h_cur, ln2_w, ln2_b, conv2_len, h, self.eps);

            let fc1_w = resolve_whisper_weight(&self.file, &format!("encoder.layers.{l}.fc1.weight"))
                .ok_or_else(|| Error::Format(format!("Missing encoder layer {l} fc1")))?;
            let fc1_b = resolve_whisper_f32(&self.file, &format!("encoder.layers.{l}.fc1.bias"))?;
            gemm(mlp_act, ln_x, fc1_w, fc1_b, conv2_len, inter, h, pool);
            gelu(mlp_act);

            let fc2_w = resolve_whisper_weight(&self.file, &format!("encoder.layers.{l}.fc2.weight"))
                .ok_or_else(|| Error::Format(format!("Missing encoder layer {l} fc2")))?;
            let fc2_b = resolve_whisper_f32(&self.file, &format!("encoder.layers.{l}.fc2.bias"))?;
            gemm(h_next, mlp_act, fc2_w, fc2_b, conv2_len, h, inter, pool);
            vec_add_inplace(h_cur, h_next);
        }

        if let Some(lnf_w) = resolve_whisper_f32(&self.file, "encoder.layer_norm.weight")? {
            let lnf_b = resolve_whisper_f32(&self.file, "encoder.layer_norm.bias")?;
            ln_x.copy_from_slice(h_cur);
            layernorm(h_cur, ln_x, Some(lnf_w), lnf_b, conv2_len, h, self.eps);
        }

        Ok((h_cur.to_vec(), conv2_len))
    }
}

impl Architecture for WhisperModel {
    fn info(&self) -> &'static ArchInfo {
        arch_info(ArchId::Whisper)
    }

    fn file(&self) -> &ModelFile {
        &self.file
    }

    fn tokenizer(&self) -> Option<Arc<dyn TextTokenizer>> {
        self.tok.clone().map(|t| t as Arc<dyn TextTokenizer>)
    }

    fn transcriber(&mut self) -> Option<&mut dyn Transcriber> {
        Some(self)
    }
}

impl Transcriber for WhisperModel {
    fn transcribe_wav(&mut self, wav_bytes: &[u8]) -> Result<String> {
        let pcm = load_wav_bytes(wav_bytes)?;
        let mel = compute_log_mel_spectrogram(&pcm, &self.filterbank);
        let num_frames = mel.len() / self.filterbank.n_mels;
        let (enc_out, enc_seq_len) = self.encode_audio(&mel, num_frames)?;

        let h = self.hidden_dim;
        let inter = self.intermediate_dim;
        let dec_head_dim = h / self.num_dec_heads;
        let attn_scale = 1.0 / (dec_head_dim as f32).sqrt();
        let pool = Some(self.pool.as_ref());

        // Precompute cross K, V for each decoder layer: [num_dec_layers, num_dec_heads, enc_seq_len, dec_head_dim]
        let mut cross_k = vec![0.0f32; self.num_dec_layers * enc_seq_len * h];
        let mut cross_v = vec![0.0f32; self.num_dec_layers * enc_seq_len * h];
        let mut tmp_k = vec![0.0f32; enc_seq_len * h];
        let mut tmp_v = vec![0.0f32; enc_seq_len * h];
        for l in 0..self.num_dec_layers {
            let ck_w = resolve_whisper_weight(&self.file, &format!("decoder.layers.{l}.encoder_attn.k_proj.weight"))
                .ok_or_else(|| Error::Format(format!("Missing decoder layer {l} encoder_attn.k_proj")))?;
            let cv_w = resolve_whisper_weight(&self.file, &format!("decoder.layers.{l}.encoder_attn.v_proj.weight"))
                .ok_or_else(|| Error::Format(format!("Missing decoder layer {l} encoder_attn.v_proj")))?;
            let cv_b = resolve_whisper_f32(&self.file, &format!("decoder.layers.{l}.encoder_attn.v_proj.bias"))?;
            gemm(&mut tmp_k, &enc_out, ck_w, None, enc_seq_len, h, h, pool);
            gemm(&mut tmp_v, &enc_out, cv_w, cv_b, enc_seq_len, h, h, pool);

            let lk = &mut cross_k[l * enc_seq_len * h..(l + 1) * enc_seq_len * h];
            let lv = &mut cross_v[l * enc_seq_len * h..(l + 1) * enc_seq_len * h];
            for s in 0..enc_seq_len {
                for nh in 0..self.num_dec_heads {
                    let src = (s * self.num_dec_heads + nh) * dec_head_dim;
                    let dst = (nh * enc_seq_len + s) * dec_head_dim;
                    lk[dst..dst + dec_head_dim].copy_from_slice(&tmp_k[src..src + dec_head_dim]);
                    lv[dst..dst + dec_head_dim].copy_from_slice(&tmp_v[src..src + dec_head_dim]);
                }
            }
        }

        let mut self_k = vec![0.0f32; self.num_dec_layers * self.max_seq_len * h];
        let mut self_v = vec![0.0f32; self.num_dec_layers * self.max_seq_len * h];

        let wte = resolve_whisper_weight(&self.file, "decoder.token_embedding.weight")
            .ok_or_else(|| Error::Format("Missing decoder.token_embedding.weight".into()))?;
        let wpe = resolve_whisper_weight(&self.file, "decoder.positional_embedding");

        let v = self.vocab_size as u32;
        let prompt_tokens = [
            if v > WHISPER_TOKEN_SOT { WHISPER_TOKEN_SOT } else { 0 },
            if v > 50259 { 50259 } else { 1 % v },
            if v > WHISPER_TOKEN_TRANSCRIBE { WHISPER_TOKEN_TRANSCRIBE } else { 2 % v },
            if v > WHISPER_TOKEN_NOTIMESTAMPS { WHISPER_TOKEN_NOTIMESTAMPS } else { 3 % v },
        ];
        let eot_tok = if v > WHISPER_TOKEN_EOT { WHISPER_TOKEN_EOT } else { 0 };
        let max_steps = if v > WHISPER_TOKEN_EOT { 224.min(self.max_seq_len) } else { 8 };

        let mut x = vec![0.0f32; h];
        let mut x_next = vec![0.0f32; h];
        let mut ln_x = vec![0.0f32; h];
        let mut pos_emb = vec![0.0f32; h];
        let mut q = vec![0.0f32; h];
        let mut k = vec![0.0f32; h];
        let mut val = vec![0.0f32; h];
        let mut attn_out = vec![0.0f32; h];
        let mut mlp_act = vec![0.0f32; inter];
        let mut scores_self = vec![0.0f32; self.max_seq_len];
        let mut scores_cross = vec![0.0f32; enc_seq_len];
        let mut logits = vec![0.0f32; self.vocab_size];

        let mut generated = Vec::new();
        let mut step_toks = Vec::with_capacity(max_steps);
        step_toks.extend_from_slice(&prompt_tokens);

        for step in 0..max_steps {
            let tok_id = step_toks[step];
            embedding_lookup(&mut x, &[tok_id], wte, h);
            if let Some(pe) = wpe {
                embedding_lookup(&mut pos_emb, &[step as u32], pe, h);
                vec_add_inplace(&mut x, &pos_emb);
            }

            for l in 0..self.num_dec_layers {
                let ln1_w = resolve_whisper_f32(&self.file, &format!("decoder.layers.{l}.self_attn_layer_norm.weight"))?;
                let ln1_b = resolve_whisper_f32(&self.file, &format!("decoder.layers.{l}.self_attn_layer_norm.bias"))?;
                layernorm(&mut ln_x, &x, ln1_w, ln1_b, 1, h, self.eps);

                let sq_w = resolve_whisper_weight(&self.file, &format!("decoder.layers.{l}.self_attn.q_proj.weight"))
                    .ok_or_else(|| Error::Format(format!("Missing decoder layer {l} self_attn.q_proj")))?;
                let sq_b = resolve_whisper_f32(&self.file, &format!("decoder.layers.{l}.self_attn.q_proj.bias"))?;
                gemm(&mut q, &ln_x, sq_w, sq_b, 1, h, h, pool);

                let sk_w = resolve_whisper_weight(&self.file, &format!("decoder.layers.{l}.self_attn.k_proj.weight"))
                    .ok_or_else(|| Error::Format(format!("Missing decoder layer {l} self_attn.k_proj")))?;
                gemm(&mut k, &ln_x, sk_w, None, 1, h, h, pool);

                let sv_w = resolve_whisper_weight(&self.file, &format!("decoder.layers.{l}.self_attn.v_proj.weight"))
                    .ok_or_else(|| Error::Format(format!("Missing decoder layer {l} self_attn.v_proj")))?;
                let sv_b = resolve_whisper_f32(&self.file, &format!("decoder.layers.{l}.self_attn.v_proj.bias"))?;
                gemm(&mut val, &ln_x, sv_w, sv_b, 1, h, h, pool);

                let kv_off = (l * self.max_seq_len + step) * h;
                self_k[kv_off..kv_off + h].copy_from_slice(&k);
                self_v[kv_off..kv_off + h].copy_from_slice(&val);

                let kv_len = step + 1;
                let k_all = &self_k[l * self.max_seq_len * h..];
                let v_all = &self_v[l * self.max_seq_len * h..];

                for nh in 0..self.num_dec_heads {
                    let qh = &q[nh * dec_head_dim..(nh + 1) * dec_head_dim];
                    for t in 0..kv_len {
                        let kh = &k_all[t * h + nh * dec_head_dim..][..dec_head_dim];
                        let mut dot = 0.0f32;
                        for d in 0..dec_head_dim {
                            dot += qh[d] * kh[d];
                        }
                        scores_self[t] = dot * attn_scale;
                    }
                    softmax(&mut scores_self[..kv_len], 1, kv_len);
                    let out_h = &mut attn_out[nh * dec_head_dim..(nh + 1) * dec_head_dim];
                    out_h.fill(0.0);
                    for t in 0..kv_len {
                        let sc = scores_self[t];
                        let vh = &v_all[t * h + nh * dec_head_dim..][..dec_head_dim];
                        for d in 0..dec_head_dim {
                            out_h[d] += sc * vh[d];
                        }
                    }
                }

                let so_w = resolve_whisper_weight(&self.file, &format!("decoder.layers.{l}.self_attn.out_proj.weight"))
                    .ok_or_else(|| Error::Format(format!("Missing decoder layer {l} self_attn.out_proj")))?;
                let so_b = resolve_whisper_f32(&self.file, &format!("decoder.layers.{l}.self_attn.out_proj.bias"))?;
                gemm(&mut x_next, &attn_out, so_w, so_b, 1, h, h, pool);
                vec_add_inplace(&mut x, &x_next);

                // Cross-attention
                let ln2_w = resolve_whisper_f32(&self.file, &format!("decoder.layers.{l}.encoder_attn_layer_norm.weight"))?;
                let ln2_b = resolve_whisper_f32(&self.file, &format!("decoder.layers.{l}.encoder_attn_layer_norm.bias"))?;
                layernorm(&mut ln_x, &x, ln2_w, ln2_b, 1, h, self.eps);

                let cq_w = resolve_whisper_weight(&self.file, &format!("decoder.layers.{l}.encoder_attn.q_proj.weight"))
                    .ok_or_else(|| Error::Format(format!("Missing decoder layer {l} encoder_attn.q_proj")))?;
                let cq_b = resolve_whisper_f32(&self.file, &format!("decoder.layers.{l}.encoder_attn.q_proj.bias"))?;
                gemm(&mut q, &ln_x, cq_w, cq_b, 1, h, h, pool);

                let lk = &cross_k[l * enc_seq_len * h..(l + 1) * enc_seq_len * h];
                let lv = &cross_v[l * enc_seq_len * h..(l + 1) * enc_seq_len * h];
                for nh in 0..self.num_dec_heads {
                    let qh = &q[nh * dec_head_dim..(nh + 1) * dec_head_dim];
                    let kh_base = &lk[nh * enc_seq_len * dec_head_dim..];
                    let vh_base = &lv[nh * enc_seq_len * dec_head_dim..];
                    for t in 0..enc_seq_len {
                        let kh = &kh_base[t * dec_head_dim..][..dec_head_dim];
                        let mut dot = 0.0f32;
                        for d in 0..dec_head_dim {
                            dot += qh[d] * kh[d];
                        }
                        scores_cross[t] = dot * attn_scale;
                    }
                    softmax(&mut scores_cross, 1, enc_seq_len);
                    let out_h = &mut attn_out[nh * dec_head_dim..(nh + 1) * dec_head_dim];
                    out_h.fill(0.0);
                    for t in 0..enc_seq_len {
                        let sc = scores_cross[t];
                        let vh = &vh_base[t * dec_head_dim..][..dec_head_dim];
                        for d in 0..dec_head_dim {
                            out_h[d] += sc * vh[d];
                        }
                    }
                }

                let co_w = resolve_whisper_weight(&self.file, &format!("decoder.layers.{l}.encoder_attn.out_proj.weight"))
                    .ok_or_else(|| Error::Format(format!("Missing decoder layer {l} encoder_attn.out_proj")))?;
                let co_b = resolve_whisper_f32(&self.file, &format!("decoder.layers.{l}.encoder_attn.out_proj.bias"))?;
                gemm(&mut x_next, &attn_out, co_w, co_b, 1, h, h, pool);
                vec_add_inplace(&mut x, &x_next);

                // MLP
                let ln3_w = resolve_whisper_f32(&self.file, &format!("decoder.layers.{l}.final_layer_norm.weight"))?;
                let ln3_b = resolve_whisper_f32(&self.file, &format!("decoder.layers.{l}.final_layer_norm.bias"))?;
                layernorm(&mut ln_x, &x, ln3_w, ln3_b, 1, h, self.eps);

                let fc1_w = resolve_whisper_weight(&self.file, &format!("decoder.layers.{l}.fc1.weight"))
                    .ok_or_else(|| Error::Format(format!("Missing decoder layer {l} fc1")))?;
                let fc1_b = resolve_whisper_f32(&self.file, &format!("decoder.layers.{l}.fc1.bias"))?;
                gemm(&mut mlp_act, &ln_x, fc1_w, fc1_b, 1, inter, h, pool);
                gelu(&mut mlp_act);

                let fc2_w = resolve_whisper_weight(&self.file, &format!("decoder.layers.{l}.fc2.weight"))
                    .ok_or_else(|| Error::Format(format!("Missing decoder layer {l} fc2")))?;
                let fc2_b = resolve_whisper_f32(&self.file, &format!("decoder.layers.{l}.fc2.bias"))?;
                gemm(&mut x_next, &mlp_act, fc2_w, fc2_b, 1, h, inter, pool);
                vec_add_inplace(&mut x, &x_next);
            }

            let lnf_w = resolve_whisper_f32(&self.file, "decoder.layer_norm.weight")?;
            let lnf_b = resolve_whisper_f32(&self.file, "decoder.layer_norm.bias")?;
            ln_x.copy_from_slice(&x);
            layernorm(&mut x, &ln_x, lnf_w, lnf_b, 1, h, self.eps);
            gemm(&mut logits, &x, wte, None, 1, self.vocab_size, h, pool);

            if step + 1 < prompt_tokens.len() {
                continue;
            }

            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &val) in logits.iter().enumerate() {
                if i >= 50258 && i != WHISPER_TOKEN_EOT as usize {
                    continue;
                }
                if val > best_val {
                    best_val = val;
                    best_id = i as u32;
                }
            }
            if best_id == eot_tok || (eot_tok == 0 && generated.len() >= 4) {
                break;
            }
            generated.push(best_id);
            if step + 1 >= max_steps {
                break;
            }
            step_toks.push(best_id);
        }

        let tok = self
            .tok
            .as_ref()
            .ok_or_else(|| Error::Format("Missing Whisper BPE tokenizer".into()))?;
        Ok(tok.decode(&generated))
    }
}
