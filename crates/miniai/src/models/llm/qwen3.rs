use crate::arch::{ArchInfo, Architecture, Generator, arch_info};
use crate::arena::Arena;
use crate::env::env_int;
use crate::error::{Error, Result};
use crate::format::{ArchId, DType};
use crate::kernels::{
    GemmProj, gemm, gemm_multi, gemm_swiglu, gqa_step, rmsnorm_1p,
};
use crate::model_file::ModelFile;
use crate::models::common::{
    KvCache, dump_logits_if_requested, embedding_lookup, resolve_f32, resolve_weight, rope,
    vec_add_inplace,
};
use crate::processing::tokenizer::TextTokenizer;
use crate::processing::tokenizer::bpe::BpeTokenizer;
use crate::threadpool::ThreadPool;
use std::sync::Arc;

const MAX_HEAD_DIM: usize = 256;

#[derive(Clone, Copy)]
struct Qwen3Dims {
    conv_dim: usize,
    val_dim: usize,
    num_v_heads: usize,
    num_k_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    key_dim: usize,
    state_floats: usize,
    q_dim: usize,
    kv_dim: usize,
    o_dim: usize,
    self_num_heads: usize,
    self_kv_heads: usize,
    self_head_dim: usize,
}

fn find_entry<'a>(file: &'a ModelFile, fmt: &str, layer: usize) -> Option<&'a crate::format::TensorEntry> {
    let name = fmt.replace("{l}", &layer.to_string());
    if let Some(e) = file.tensor_entry(&name) {
        return Some(e);
    }
    for prefix in [
        "model.",
        "text_model.",
        "language_model.model.",
        "language_model.",
        "transformer.",
    ] {
        let alt = format!("{prefix}{name}");
        if let Some(e) = file.tensor_entry(&alt) {
            return Some(e);
        }
    }
    None
}

fn detect_dims(file: &ModelFile) -> Qwen3Dims {
    let hdr = file.header();
    let num_layers = hdr.num_layers.max(1) as usize;
    let self_num_heads = hdr.num_heads.max(1) as usize;

    let mut e_conv = None;
    let mut e_z = None;
    let mut e_alog = None;
    let mut e_norm = None;
    for l in 0..num_layers {
        e_conv = e_conv.or_else(|| find_entry(file, "layers.{l}.linear_attn.conv1d.weight", l))
            .or_else(|| find_entry(file, "layers.{l}.linear_attn.in_proj_qkv.weight", l));
        e_z = e_z.or_else(|| find_entry(file, "layers.{l}.linear_attn.in_proj_z.weight", l));
        e_alog = e_alog.or_else(|| find_entry(file, "layers.{l}.linear_attn.A_log", l))
            .or_else(|| find_entry(file, "layers.{l}.linear_attn.in_proj_b.weight", l));
        e_norm = e_norm.or_else(|| find_entry(file, "layers.{l}.linear_attn.norm.weight", l));
        if e_conv.is_some() && e_z.is_some() && e_alog.is_some() && e_norm.is_some() {
            break;
        }
    }

    let conv_dim = e_conv.and_then(|e| usize::try_from(e.shape[0]).ok()).filter(|&v| v > 0).unwrap_or(6144);
    let val_dim = e_z.and_then(|e| usize::try_from(e.shape[0]).ok()).filter(|&v| v > 0).unwrap_or(2048);
    let num_v_heads = e_alog.and_then(|e| usize::try_from(e.shape[0]).ok()).filter(|&v| v > 0).unwrap_or(16);
    let head_v_dim = e_norm.and_then(|e| usize::try_from(e.shape[0]).ok()).filter(|&v| v > 0).unwrap_or(128);
    let head_k_dim = head_v_dim;
    let key_dim = conv_dim.saturating_sub(val_dim) / 2;
    let num_k_heads = key_dim
        .checked_div(head_k_dim)
        .map_or(0, |v| v.max(usize::from(key_dim > 0)));
    let state_floats = conv_dim * 3 + num_v_heads * head_v_dim * head_v_dim;

    let mut e_q = None;
    let mut e_k = None;
    let mut e_o = None;
    let mut e_qn = None;
    for l in 0..num_layers {
        e_q = e_q.or_else(|| find_entry(file, "layers.{l}.self_attn.q_proj.weight", l));
        e_k = e_k.or_else(|| find_entry(file, "layers.{l}.self_attn.k_proj.weight", l));
        e_o = e_o.or_else(|| find_entry(file, "layers.{l}.self_attn.o_proj.weight", l));
        e_qn = e_qn.or_else(|| find_entry(file, "layers.{l}.self_attn.q_norm.weight", l));
        if e_q.is_some() && e_k.is_some() && e_o.is_some() {
            break;
        }
    }

    let q_dim = e_q.and_then(|e| usize::try_from(e.shape[0]).ok()).filter(|&v| v > 0).unwrap_or(4096);
    let kv_dim = e_k.and_then(|e| usize::try_from(e.shape[0]).ok()).filter(|&v| v > 0).unwrap_or(512);
    let o_dim = e_o.and_then(|e| usize::try_from(e.shape[1]).ok()).filter(|&v| v > 0)
        .unwrap_or((hdr.hidden_dim.max(1) as usize).max(2048));
    let self_head_dim = e_qn.and_then(|e| usize::try_from(e.shape[0]).ok()).filter(|&v| v > 0)
        .unwrap_or_else(|| (o_dim / self_num_heads).max(256));
    let self_kv_heads = if hdr.num_decoder_heads > 0 {
        hdr.num_decoder_heads as usize
    } else {
        (kv_dim / self_head_dim).max(1)
    };

    Qwen3Dims {
        conv_dim,
        val_dim,
        num_v_heads,
        num_k_heads,
        head_k_dim,
        head_v_dim,
        key_dim,
        state_floats,
        q_dim,
        kv_dim,
        o_dim,
        self_num_heads,
        self_kv_heads,
        self_head_dim,
    }
}

pub struct Qwen3Model {
    file: ModelFile,
    pool: Arc<ThreadPool>,
    tok: Option<Arc<dyn TextTokenizer>>,
    dims: Qwen3Dims,
    kv: KvCache,
    linear_state: Vec<f32>,
    linear_ckpt: Vec<f32>,
    linear_ckpt_pos: Option<usize>,
    arena: Arena,
    hidden_dim: usize,
    num_layers: usize,
    intermediate_dim: usize,
    max_seq_len: usize,
    vocab_size: usize,
    eps: f32,
    rope_theta: f32,
}

impl Qwen3Model {
    pub fn load(file: ModelFile, pool: Arc<ThreadPool>) -> Result<Self> {
        let hdr = file.header();
        let dims = detect_dims(&file);
        if dims.head_k_dim == 0
            || dims.head_k_dim > MAX_HEAD_DIM
            || dims.head_v_dim == 0
            || dims.head_v_dim > MAX_HEAD_DIM
        {
            return Err(Error::Format("Invalid Qwen3 head dimensions".into()));
        }
        let hidden_dim = hdr.hidden_dim.max(1) as usize;
        let num_layers = hdr.num_layers.max(1) as usize;
        let intermediate_dim = if hdr.intermediate_dim > 0 {
            hdr.intermediate_dim as usize
        } else {
            4 * hidden_dim
        };
        let env_cap = env_int("MINIAI_MAX_SEQ_LEN", 8192, 64, 131072) as usize;
        let max_seq_len = if hdr.max_seq_len <= 0 || (hdr.max_seq_len as usize) > env_cap {
            env_cap
        } else {
            hdr.max_seq_len as usize
        };
        let vocab_size = hdr.vocab_size.max(1) as usize;
        let eps = if hdr.layer_norm_eps > 0.0 {
            hdr.layer_norm_eps
        } else {
            1e-6
        };
        let rope_theta = if hdr.num_decoder_layers > 0 {
            hdr.num_decoder_layers as f32
        } else {
            10000.0
        };

        let tok = file.split_bpe_vocab_and_merges().map(|(v, m)| {
            Arc::new(BpeTokenizer::from_buffers(v, m)) as Arc<dyn TextTokenizer>
        });

        let kv = KvCache::new(DType::F32, num_layers, max_seq_len, dims.kv_dim)?;
        let linear_state = vec![0.0f32; num_layers * dims.state_floats];
        let arena = Arena::new(128 * 1024 * 1024)?;

        Ok(Self {
            file,
            pool,
            tok,
            dims,
            kv,
            linear_state,
            linear_ckpt: Vec::new(),
            linear_ckpt_pos: None,
            arena,
            hidden_dim,
            num_layers,
            intermediate_dim,
            max_seq_len,
            vocab_size,
            eps,
            rope_theta,
        })
    }
}

impl Architecture for Qwen3Model {
    fn info(&self) -> &'static ArchInfo {
        arch_info(ArchId::Qwen3)
    }

    fn file(&self) -> &ModelFile {
        &self.file
    }

    fn tokenizer(&self) -> Option<Arc<dyn TextTokenizer>> {
        self.tok.clone()
    }

    fn generator(&mut self) -> Option<&mut dyn Generator> {
        Some(self)
    }

    fn set_kv_dtype(&mut self, dtype: DType) {
        if let Ok(kv) = KvCache::new(dtype, self.num_layers, self.max_seq_len, self.dims.kv_dim) {
            self.kv = kv;
        }
    }

    fn kv_dtype(&self) -> DType {
        self.kv.dtype
    }
}

impl Generator for Qwen3Model {
    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    fn has_kv_cache(&self) -> bool {
        true
    }

    fn kv_current_pos(&self) -> usize {
        self.kv.current_pos
    }

    fn has_linear_state(&self) -> bool {
        true
    }

    fn checkpoint_linear_state(&mut self, pos: usize) {
        if self.linear_ckpt.len() != self.linear_state.len() {
            self.linear_ckpt.resize(self.linear_state.len(), 0.0);
        }
        self.linear_ckpt.copy_from_slice(&self.linear_state);
        self.linear_ckpt_pos = Some(pos);
    }

    fn restore_linear_state(&mut self) -> Option<usize> {
        let pos = self.linear_ckpt_pos?;
        if self.linear_ckpt.len() == self.linear_state.len() {
            self.linear_state.copy_from_slice(&self.linear_ckpt);
            Some(pos)
        } else {
            None
        }
    }

    fn reset(&mut self) {
        self.kv.reset();
        self.linear_state.fill(0.0);
        self.linear_ckpt_pos = None;
    }

    fn prefill(&mut self, tokens: &[u32], start_pos: usize, logits: &mut [f32]) -> Result<()> {
        let prompt_len = tokens.len();
        if prompt_len == 0 || start_pos + prompt_len > self.max_seq_len {
            return Err(Error::InvalidInput("Prompt exceeds max_seq_len".into()));
        }
        for &t in tokens {
            if (t as usize) >= self.vocab_size {
                return Err(Error::InvalidInput("Token ID out of range".into()));
            }
        }

        self.arena.reset();
        let h = self.hidden_dim;
        let inter = self.intermediate_dim;
        let d = self.dims;
        let max_chunk = prompt_len.min(64);

        let total_floats = prompt_len * h * 3
            + prompt_len * inter * 2
            + h
            + max_chunk * d.conv_dim * 2
            + max_chunk * d.val_dim * 2
            + max_chunk * d.num_v_heads * 2
            + max_chunk * d.q_dim
            + max_chunk * d.kv_dim * 2
            + max_chunk * d.o_dim
            + d.o_dim * 2
            + d.self_num_heads * (start_pos + prompt_len);

        let buf = self.arena.alloc_f32(total_floats)?;
        let (x, rest) = buf.split_at_mut(prompt_len * h);
        let (x_next, rest) = rest.split_at_mut(prompt_len * h);
        let (norm_x, rest) = rest.split_at_mut(prompt_len * h);
        let (gate_mlp, rest) = rest.split_at_mut(prompt_len * inter);
        let (tmp_up, rest) = rest.split_at_mut(prompt_len * inter);
        let (norm_last, rest) = rest.split_at_mut(h);
        let (mixed_qkv, rest) = rest.split_at_mut(max_chunk * d.conv_dim);
        let (conv_qkv, rest) = rest.split_at_mut(max_chunk * d.conv_dim);
        let (z_buf, rest) = rest.split_at_mut(max_chunk * d.val_dim);
        let (delta_out, rest) = rest.split_at_mut(max_chunk * d.val_dim);
        let (b_buf, rest) = rest.split_at_mut(max_chunk * d.num_v_heads);
        let (a_buf, rest) = rest.split_at_mut(max_chunk * d.num_v_heads);
        let (q_raw, rest) = rest.split_at_mut(max_chunk * d.q_dim);
        let (k_raw, rest) = rest.split_at_mut(max_chunk * d.kv_dim);
        let (v_raw, rest) = rest.split_at_mut(max_chunk * d.kv_dim);
        let (attn_out, rest) = rest.split_at_mut(max_chunk * d.o_dim);
        let (q_states, rest) = rest.split_at_mut(d.o_dim);
        let (q_gate, scores) = rest.split_at_mut(d.o_dim);

        let wte = resolve_weight(&self.file, "embed_tokens.weight")
            .ok_or_else(|| Error::Format("Missing embed_tokens.weight".into()))?;
        embedding_lookup(x, tokens, wte, h);

        let pool = Some(self.pool.as_ref());

        for l in 0..self.num_layers {
            let norm1_w = resolve_f32(&self.file, &format!("layers.{l}.input_layernorm.weight"))?;
            rmsnorm_1p(norm_x, x, norm1_w, prompt_len, h, self.eps);

            if let Some(w_qkv) = resolve_weight(&self.file, &format!("layers.{l}.linear_attn.in_proj_qkv.weight")) {
                let w_z = resolve_weight(&self.file, &format!("layers.{l}.linear_attn.in_proj_z.weight"));
                let w_b = resolve_weight(&self.file, &format!("layers.{l}.linear_attn.in_proj_b.weight"));
                let w_a = resolve_weight(&self.file, &format!("layers.{l}.linear_attn.in_proj_a.weight"));
                let w_out = resolve_weight(&self.file, &format!("layers.{l}.linear_attn.out_proj.weight"));
                let conv_w = resolve_f32(&self.file, &format!("layers.{l}.linear_attn.conv1d.weight"))?;
                let a_log = resolve_f32(&self.file, &format!("layers.{l}.linear_attn.A_log"))?;
                let dt_bias = resolve_f32(&self.file, &format!("layers.{l}.linear_attn.dt_bias"))?;
                let norm_w = resolve_f32(&self.file, &format!("layers.{l}.linear_attn.norm.weight"))?;

                let layer_state = &mut self.linear_state[l * d.state_floats..(l + 1) * d.state_floats];
                let (conv_state, recurrent_state) = layer_state.split_at_mut(d.conv_dim * 3);

                for c0 in (0..prompt_len).step_by(max_chunk) {
                    let clen = (prompt_len - c0).min(max_chunk);
                    let nx = &norm_x[c0 * h..(c0 + clen) * h];
                    let xn = &mut x_next[c0 * h..(c0 + clen) * h];

                    gemm(mixed_qkv, nx, w_qkv, None, clen, d.conv_dim, h, pool);
                    if let Some(wz) = w_z {
                        gemm(z_buf, nx, wz, None, clen, d.val_dim, h, pool);
                    } else {
                        z_buf[..clen * d.val_dim].fill(0.0);
                    }
                    if let Some(wb) = w_b {
                        gemm(b_buf, nx, wb, None, clen, d.num_v_heads, h, pool);
                    } else {
                        b_buf[..clen * d.num_v_heads].fill(0.0);
                    }
                    if let Some(wa) = w_a {
                        gemm(a_buf, nx, wa, None, clen, d.num_v_heads, h, pool);
                    } else {
                        a_buf[..clen * d.num_v_heads].fill(0.0);
                    }

                    for t in 0..clen {
                        let mq = &mixed_qkv[t * d.conv_dim..(t + 1) * d.conv_dim];
                        let cq = &mut conv_qkv[t * d.conv_dim..(t + 1) * d.conv_dim];
                        for c in 0..d.conv_dim {
                            let in_val = mq[c];
                            let conv_val = if let Some(cw) = conv_w {
                                let w = &cw[c * 4..(c + 1) * 4];
                                let s0 = conv_state[c * 3];
                                let s1 = conv_state[c * 3 + 1];
                                let s2 = conv_state[c * 3 + 2];
                                let cv = s0 * w[0] + s1 * w[1] + s2 * w[2] + in_val * w[3];
                                conv_state[c * 3] = s1;
                                conv_state[c * 3 + 1] = s2;
                                conv_state[c * 3 + 2] = in_val;
                                cv
                            } else {
                                in_val
                            };
                            cq[c] = conv_val / (1.0 + (-conv_val).exp());
                        }
                    }

                    let head_ratio = (d.num_v_heads / d.num_k_heads.max(1)).max(1);
                    let inv_sqrt_hk = 1.0 / (d.head_k_dim as f32).sqrt();
                    let inv_hv = 1.0 / (d.head_v_dim as f32);

                    for hd in 0..d.num_v_heads {
                        let s_h = &mut recurrent_state[hd * d.head_k_dim * d.head_v_dim..(hd + 1) * d.head_k_dim * d.head_v_dim];
                        let neg_exp_a = -(a_log.map_or(0.0, |al| al[hd])).exp();
                        let dt_b = dt_bias.map_or(0.0, |db| db[hd]);
                        let k_head = if d.num_k_heads > 0 {
                            (hd / head_ratio).min(d.num_k_heads - 1)
                        } else {
                            0
                        };

                        for t in 0..clen {
                            let qkv_t = &conv_qkv[t * d.conv_dim..(t + 1) * d.conv_dim];
                            let z_t = &z_buf[t * d.val_dim..(t + 1) * d.val_dim];
                            let b_val = b_buf[t * d.num_v_heads + hd];
                            let a_val = a_buf[t * d.num_v_heads + hd];
                            let dout_t = &mut delta_out[t * d.val_dim..(t + 1) * d.val_dim];

                            let beta_h = 1.0 / (1.0 + (-b_val).exp());
                            let val_a = a_val + dt_b;
                            let sp = if val_a > 20.0 { val_a } else { val_a.exp().ln_1p() };
                            let decay_h = (neg_exp_a * sp).exp();

                            let qh = &qkv_t[k_head * d.head_k_dim..][..d.head_k_dim];
                            let kh = &qkv_t[d.key_dim + k_head * d.head_k_dim..][..d.head_k_dim];
                            let vh = &qkv_t[d.key_dim * 2 + hd * d.head_v_dim..][..d.head_v_dim];

                            let mut sum_q = 0.0f32;
                            let mut sum_k = 0.0f32;
                            for i in 0..d.head_k_dim {
                                sum_q += qh[i] * qh[i];
                                sum_k += kh[i] * kh[i];
                            }
                            let scale_q = (1.0 / (sum_q + 1e-6).sqrt()) * inv_sqrt_hk;
                            let scale_k = 1.0 / (sum_k + 1e-6).sqrt();

                            let mut q_n = [0.0f32; MAX_HEAD_DIM];
                            let mut k_n = [0.0f32; MAX_HEAD_DIM];
                            for i in 0..d.head_k_dim {
                                q_n[i] = qh[i] * scale_q;
                                k_n[i] = kh[i] * scale_k;
                            }

                            let mut kv_mem = [0.0f32; MAX_HEAD_DIM];
                            for i in 0..d.head_k_dim {
                                let ki = k_n[i];
                                let row = &mut s_h[i * d.head_v_dim..(i + 1) * d.head_v_dim];
                                for j in 0..d.head_v_dim {
                                    row[j] *= decay_h;
                                    kv_mem[j] += ki * row[j];
                                }
                            }

                            let mut delta = [0.0f32; MAX_HEAD_DIM];
                            for j in 0..d.head_v_dim {
                                delta[j] = (vh[j] - kv_mem[j]) * beta_h;
                            }

                            let mut core_out = [0.0f32; MAX_HEAD_DIM];
                            for i in 0..d.head_k_dim {
                                let ki = k_n[i];
                                let qi = q_n[i];
                                let row = &mut s_h[i * d.head_v_dim..(i + 1) * d.head_v_dim];
                                for j in 0..d.head_v_dim {
                                    row[j] += ki * delta[j];
                                    core_out[j] += qi * row[j];
                                }
                            }

                            let mut sum_sq = 0.0f32;
                            for j in 0..d.head_v_dim {
                                sum_sq += core_out[j] * core_out[j];
                            }
                            let inv_rms = 1.0 / (sum_sq * inv_hv + 1e-6).sqrt();
                            let zh = &z_t[hd * d.head_v_dim..(hd + 1) * d.head_v_dim];
                            let dh = &mut dout_t[hd * d.head_v_dim..(hd + 1) * d.head_v_dim];
                            for j in 0..d.head_v_dim {
                                let silu_z = zh[j] / (1.0 + (-zh[j]).exp());
                                let nw = norm_w.map_or(1.0, |w| w[j]);
                                dh[j] = nw * (core_out[j] * inv_rms) * silu_z;
                            }
                        }
                    }

                    if let Some(wo) = w_out {
                        gemm(xn, delta_out, wo, None, clen, h, d.val_dim, pool);
                    } else {
                        for t in 0..clen {
                            let cdim = h.min(d.val_dim);
                            xn[t * h..t * h + cdim]
                                .copy_from_slice(&delta_out[t * d.val_dim..t * d.val_dim + cdim]);
                        }
                    }
                }
            } else {
                let q_proj = resolve_weight(&self.file, &format!("layers.{l}.self_attn.q_proj.weight"));
                let k_proj = resolve_weight(&self.file, &format!("layers.{l}.self_attn.k_proj.weight"));
                let v_proj = resolve_weight(&self.file, &format!("layers.{l}.self_attn.v_proj.weight"));
                let o_proj = resolve_weight(&self.file, &format!("layers.{l}.self_attn.o_proj.weight"));
                let q_norm_w = resolve_f32(&self.file, &format!("layers.{l}.self_attn.q_norm.weight"))?;
                let k_norm_w = resolve_f32(&self.file, &format!("layers.{l}.self_attn.k_norm.weight"))?;

                for c0 in (0..prompt_len).step_by(max_chunk) {
                    let clen = (prompt_len - c0).min(max_chunk);
                    let nx = &norm_x[c0 * h..(c0 + clen) * h];
                    let xn = &mut x_next[c0 * h..(c0 + clen) * h];

                    let mut projs = Vec::with_capacity(3);
                    if let Some(qw) = q_proj {
                        projs.push(GemmProj { out: q_raw, w: qw, bias: None, n: d.q_dim });
                    } else {
                        q_raw[..clen * d.q_dim].fill(0.0);
                    }
                    if let Some(kw) = k_proj {
                        projs.push(GemmProj { out: k_raw, w: kw, bias: None, n: d.kv_dim });
                    } else {
                        k_raw[..clen * d.kv_dim].fill(0.0);
                    }
                    if let Some(vw) = v_proj {
                        projs.push(GemmProj { out: v_raw, w: vw, bias: None, n: d.kv_dim });
                    } else {
                        v_raw[..clen * d.kv_dim].fill(0.0);
                    }
                    if !projs.is_empty() {
                        gemm_multi(nx, clen, h, &mut projs, pool);
                    }

                    let has_q_gate = d.q_dim >= 2 * d.o_dim;
                    let rotary_dim = (d.self_head_dim / 4).max(1).min(d.self_head_dim);
                    let gqa_scale = 1.0 / (d.self_head_dim as f32).sqrt();

                    for t in 0..clen {
                        let pos = start_pos + c0 + t;
                        let qr_t = &q_raw[t * d.q_dim..(t + 1) * d.q_dim];
                        let kr_t = &mut k_raw[t * d.kv_dim..(t + 1) * d.kv_dim];
                        let vr_t = &v_raw[t * d.kv_dim..(t + 1) * d.kv_dim];
                        let ao_t = &mut attn_out[t * d.o_dim..(t + 1) * d.o_dim];

                        if has_q_gate {
                            for hd in 0..d.self_num_heads {
                                q_states[hd * d.self_head_dim..(hd + 1) * d.self_head_dim]
                                    .copy_from_slice(&qr_t[hd * d.self_head_dim * 2..][..d.self_head_dim]);
                                q_gate[hd * d.self_head_dim..(hd + 1) * d.self_head_dim]
                                    .copy_from_slice(&qr_t[hd * d.self_head_dim * 2 + d.self_head_dim..][..d.self_head_dim]);
                            }
                        } else {
                            let copy_q = d.q_dim.min(d.o_dim);
                            q_states[..copy_q].copy_from_slice(&qr_t[..copy_q]);
                            if d.o_dim > copy_q {
                                q_states[copy_q..d.o_dim].fill(0.0);
                            }
                        }

                        if let Some(qn) = q_norm_w {
                            let mut tmp = [0.0f32; MAX_HEAD_DIM];
                            for hd in 0..d.self_num_heads {
                                let s = &mut q_states[hd * d.self_head_dim..(hd + 1) * d.self_head_dim];
                                tmp[..d.self_head_dim].copy_from_slice(s);
                                rmsnorm_1p(s, &tmp[..d.self_head_dim], Some(qn), 1, d.self_head_dim, 1e-6);
                            }
                        }
                        if let Some(kn) = k_norm_w {
                            let mut tmp = [0.0f32; MAX_HEAD_DIM];
                            for hd in 0..d.self_kv_heads {
                                let s = &mut kr_t[hd * d.self_head_dim..(hd + 1) * d.self_head_dim];
                                tmp[..d.self_head_dim].copy_from_slice(s);
                                rmsnorm_1p(s, &tmp[..d.self_head_dim], Some(kn), 1, d.self_head_dim, 1e-6);
                            }
                        }

                        for hd in 0..d.self_num_heads {
                            rope(
                                &mut q_states[hd * d.self_head_dim..(hd + 1) * d.self_head_dim],
                                1,
                                rotary_dim,
                                pos,
                                self.rope_theta,
                            );
                        }
                        for hd in 0..d.self_kv_heads {
                            rope(
                                &mut kr_t[hd * d.self_head_dim..(hd + 1) * d.self_head_dim],
                                1,
                                rotary_dim,
                                pos,
                                self.rope_theta,
                            );
                        }

                        self.kv.write_step(l, pos, kr_t, vr_t);
                        let (k_layer, v_layer) = self.kv.layer_slices(l);
                        gqa_step(
                            ao_t,
                            scores,
                            q_states,
                            k_layer,
                            v_layer,
                            self.kv.dtype,
                            d.self_num_heads,
                            d.self_kv_heads,
                            d.self_head_dim,
                            pos + 1,
                            gqa_scale,
                            pool,
                        );

                        if has_q_gate {
                            for j in 0..d.o_dim {
                                let sig = 1.0 / (1.0 + (-q_gate[j]).exp());
                                ao_t[j] *= sig;
                            }
                        }
                    }

                    if let Some(ow) = o_proj {
                        gemm(xn, attn_out, ow, None, clen, h, d.o_dim, pool);
                    }
                }
            }

            vec_add_inplace(x, x_next);

            let norm2_w = resolve_f32(&self.file, &format!("layers.{l}.post_attention_layernorm.weight"))?;
            rmsnorm_1p(norm_x, x, norm2_w, prompt_len, h, self.eps);

            let gate_w = resolve_weight(&self.file, &format!("layers.{l}.mlp.gate_proj.weight"))
                .ok_or_else(|| Error::Format(format!("Missing layers.{l}.mlp.gate_proj.weight")))?;
            let up_w = resolve_weight(&self.file, &format!("layers.{l}.mlp.up_proj.weight"))
                .ok_or_else(|| Error::Format(format!("Missing layers.{l}.mlp.up_proj.weight")))?;
            gemm_swiglu(gate_mlp, norm_x, gate_w, up_w, tmp_up, prompt_len, inter, h, pool);

            let down_w = resolve_weight(&self.file, &format!("layers.{l}.mlp.down_proj.weight"))
                .ok_or_else(|| Error::Format(format!("Missing layers.{l}.mlp.down_proj.weight")))?;
            gemm(x_next, gate_mlp, down_w, None, prompt_len, h, inter, pool);
            vec_add_inplace(x, x_next);
        }

        self.kv.current_pos = start_pos + prompt_len;

        let final_norm_w = resolve_f32(&self.file, "norm.weight")?;
        let last_x = &x[(prompt_len - 1) * h..prompt_len * h];
        rmsnorm_1p(norm_last, last_x, final_norm_w, 1, h, self.eps);

        let lm_head = resolve_weight(&self.file, "lm_head.weight").unwrap_or(wte);
        gemm(logits, norm_last, lm_head, None, 1, self.vocab_size, h, pool);
        dump_logits_if_requested(logits);
        Ok(())
    }

    fn step(&mut self, token: u32, pos: usize, logits: &mut [f32]) -> Result<()> {
        self.prefill(&[token], pos, logits)
    }
}
