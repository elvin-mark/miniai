use crate::arch::{ArchInfo, Architecture, Generator, TokenCallback, VlmGenerator, arch_info};
use crate::arena::Arena;
use crate::env::env_int;
use crate::error::{Error, Result};
use crate::format::{ArchId, DType};
use crate::generation::GenParams;
use crate::kernels::sampling::sample_token_ex;
use crate::kernels::{GemmProj, gelu, gemm, gemm_multi, gqa_step, rmsnorm, tanh_softcap};
use crate::model_file::ModelFile;
use crate::models::common::{
    KvCache, dump_logits_if_requested, embedding_lookup, rope_partial, vec_add_inplace,
};
use crate::models::multimodal::embeddinggemma::{
    encode_gemma4_audio_tokens, encode_gemma4_image_tokens,
};
use crate::processing::audio::load_wav_bytes;
use crate::processing::tokenizer::TextTokenizer;
use crate::processing::tokenizer::bpe::BpeTokenizer;
use crate::tensor::Weight;
use crate::threadpool::ThreadPool;
use std::ops::ControlFlow;
use std::sync::Arc;

#[derive(Clone, Copy)]
struct Gemma4LayerWeights {
    input_layernorm: Option<usize>,
    q_proj: Option<usize>,
    k_proj: Option<usize>,
    v_proj: Option<usize>,
    q_norm: Option<usize>,
    k_norm: Option<usize>,
    o_proj: Option<usize>,
    post_attention_layernorm: Option<usize>,
    pre_feedforward_layernorm: Option<usize>,
    gate_proj: Option<usize>,
    up_proj: Option<usize>,
    down_proj: Option<usize>,
    post_feedforward_layernorm: Option<usize>,
    ple_gate: Option<usize>,
    ple_proj: Option<usize>,
    ple_norm: Option<usize>,
    layer_scalar: Option<usize>,
}

pub struct Gemma4Model {
    file: ModelFile,
    pool: Arc<ThreadPool>,
    tok: Option<Arc<dyn TextTokenizer>>,
    kv: KvCache,
    arena: Arena,
    hidden_dim: usize,
    num_layers: usize,
    num_heads: usize,
    num_kv_heads: usize,
    max_head_dim: usize,
    max_q_dim: usize,
    max_kv_dim: usize,
    max_inter_dim: usize,
    ple_dim: usize,
    sliding_window: usize,
    final_softcap: f32,
    partial_rotary_factor: f32,
    sliding_rope_theta: f32,
    full_rope_theta: f32,
    max_seq_len: usize,
    vocab_size: usize,
    eps: f32,
    is_kv_shared: Vec<bool>,
    is_sliding: Vec<bool>,
    head_dim: Vec<usize>,
    inter_dim: Vec<usize>,
    ref_kv_layer: Vec<usize>,
    wte_idx: usize,
    lm_head_idx: usize,
    final_norm_idx: Option<usize>,
    ple_model_proj_idx: Option<usize>,
    ple_model_norm_idx: Option<usize>,
    ple_tok_embed_idx: Option<usize>,
    layers: Vec<Gemma4LayerWeights>,
}

fn g4_tensor_index(file: &ModelFile, name: &str) -> Option<usize> {
    if let Some(idx) = file.tensor_index(name) {
        return Some(idx);
    }
    for prefix in ["model.language_model.", "language_model.", "model."] {
        let full = format!("{prefix}{name}");
        if let Some(idx) = file.tensor_index(&full) {
            return Some(idx);
        }
        if full.len() > 63
            && let Some(idx) = file.tensor_index(&full[..63])
        {
            return Some(idx);
        }
    }
    None
}

fn g4_weight<'a>(file: &'a ModelFile, name: &str) -> Option<Weight<'a>> {
    g4_tensor_index(file, name).and_then(|idx| file.tensor_by_index(idx))
}

fn g4_idx_weight<'a>(file: &'a ModelFile, idx: Option<usize>) -> Option<Weight<'a>> {
    idx.and_then(|i| file.tensor_by_index(i))
}

fn g4_idx_f32(file: &ModelFile, idx: Option<usize>) -> Option<&[f32]> {
    g4_idx_weight(file, idx).and_then(|w| w.as_f32().ok())
}

fn g4_scalar_meta(file: &ModelFile, name: &str, default_val: f32) -> f32 {
    let Some(w) = file.tensor(name) else {
        return default_val;
    };
    match w.dtype {
        DType::F32 => w.as_f32().ok().and_then(|s| s.first().copied()).unwrap_or(default_val),
        DType::I32 => {
            if w.data.len() >= 4 {
                i32::from_le_bytes([w.data[0], w.data[1], w.data[2], w.data[3]]) as f32
            } else {
                default_val
            }
        }
        _ => default_val,
    }
}

impl Gemma4Model {
    pub fn load(file: ModelFile, pool: Arc<ThreadPool>) -> Result<Self> {
        let hdr = file.header();
        let hidden_dim = hdr.hidden_dim.max(1) as usize;
        let num_layers = hdr.num_layers.max(1) as usize;
        let num_heads = if hdr.num_heads > 0 { hdr.num_heads as usize } else { 8 };
        let num_kv_heads = if hdr.num_decoder_heads > 0 {
            hdr.num_decoder_heads as usize
        } else {
            num_heads
        };
        let vocab_size = if hdr.vocab_size > 0 { hdr.vocab_size as usize } else { 262144 };
        let eps = if hdr.layer_norm_eps > 0.0 { hdr.layer_norm_eps } else { 1e-6 };

        let max_kv_cap = env_int("MINIAI_MAX_SEQ_LEN", 4096, 64, 131072) as usize;
        let max_seq_len = if hdr.max_seq_len <= 0 || (hdr.max_seq_len as usize) > max_kv_cap {
            max_kv_cap
        } else {
            hdr.max_seq_len as usize
        };

        let sliding_window = g4_scalar_meta(&file, "gemma4.sliding_window", 512.0).max(1.0) as usize;
        let final_softcap = g4_scalar_meta(&file, "gemma4.final_logit_softcapping", 30.0);
        let partial_rotary_factor = g4_scalar_meta(&file, "gemma4.partial_rotary_factor", 0.25);
        let sliding_rope_theta = g4_scalar_meta(&file, "gemma4.sliding_rope_theta", 10000.0);
        let full_rope_theta = g4_scalar_meta(&file, "gemma4.full_rope_theta", 1_000_000.0);

        let ple_dim = g4_weight(&file, "per_layer_projection_norm.weight")
            .or_else(|| g4_weight(&file, "ple.per_layer_projection_norm.weight"))
            .map_or(0, |w| w.shape[0] as usize);

        let mut max_head_dim = 64usize;
        let mut max_q_dim = hidden_dim;
        let mut max_kv_dim = num_kv_heads * 64;
        let mut max_inter_dim = if hdr.intermediate_dim > 0 {
            hdr.intermediate_dim as usize
        } else {
            hidden_dim * 4
        };

        let num_kv_shared_meta = g4_scalar_meta(&file, "gemma4.num_kv_shared_layers", -1.0) as isize;
        let layer_types_w = file.tensor("gemma4.layer_types");
        let layer_types_f32 = layer_types_w
            .filter(|w| w.dtype == DType::F32)
            .and_then(|w| w.as_f32().ok());
        let layer_types_i32 = layer_types_w.filter(|w| w.dtype == DType::I32).map(|w| w.data);

        let mut is_kv_shared = Vec::with_capacity(num_layers);
        let mut is_sliding = Vec::with_capacity(num_layers);
        let mut head_dim = Vec::with_capacity(num_layers);
        let mut inter_dim = Vec::with_capacity(num_layers);
        let mut ref_kv_layer = vec![0usize; num_layers];

        for l in 0..num_layers {
            let qe = g4_weight(&file, &format!("layers.{l}.self_attn.q_proj.weight"));
            let ke = g4_weight(&file, &format!("layers.{l}.self_attn.k_proj.weight"));
            let qn = g4_weight(&file, &format!("layers.{l}.self_attn.q_norm.weight"));
            let ge = g4_weight(&file, &format!("layers.{l}.mlp.gate_proj.weight"));

            let hd = qn
                .filter(|w| w.shape[0] > 0)
                .map_or(hidden_dim / num_heads, |w| w.shape[0] as usize)
                .max(64);
            let qd = qe.filter(|w| w.ndim >= 2).map_or(num_heads * hd, |w| w.shape[0] as usize);
            let kvd = num_kv_heads * hd;
            let id = ge
                .filter(|w| w.ndim >= 2 && w.shape[0] > 0)
                .map_or(max_inter_dim, |w| w.shape[0] as usize);

            let shared = if num_kv_shared_meta >= 0 {
                (l as isize) >= (num_layers as isize - num_kv_shared_meta)
            } else {
                ke.is_none() || (hdr.intermediate_dim > 0 && id > hdr.intermediate_dim as usize)
            };

            is_kv_shared.push(shared);
            head_dim.push(hd);
            inter_dim.push(id);

            max_head_dim = max_head_dim.max(hd);
            max_q_dim = max_q_dim.max(qd);
            max_kv_dim = max_kv_dim.max(kvd);
            max_inter_dim = max_inter_dim.max(id);
        }

        let mut last_non_shared_kv: [Option<usize>; 2] = [None, None];
        let mut non_shared_count = 0usize;
        for l in 0..num_layers {
            let sliding = if let Some(lt) = layer_types_f32
                && l < lt.len()
            {
                lt[l] < 0.5
            } else if let Some(lt_bytes) = layer_types_i32
                && (l + 1) * 4 <= lt_bytes.len()
            {
                let v = i32::from_le_bytes([
                    lt_bytes[l * 4],
                    lt_bytes[l * 4 + 1],
                    lt_bytes[l * 4 + 2],
                    lt_bytes[l * 4 + 3],
                ]);
                v == 0
            } else if head_dim[l] < max_head_dim {
                true
            } else {
                l % 5 != 4
            };
            is_sliding.push(sliding);
            let type_idx = usize::from(!sliding);
            if !is_kv_shared[l] || last_non_shared_kv[type_idx].is_none() {
                is_kv_shared[l] = false;
                ref_kv_layer[l] = non_shared_count;
                last_non_shared_kv[type_idx] = Some(non_shared_count);
                non_shared_count += 1;
            } else {
                ref_kv_layer[l] = last_non_shared_kv[type_idx].unwrap();
            }
        }

        let wte_idx = g4_tensor_index(&file, "embed_tokens.weight")
            .ok_or_else(|| Error::Format("Missing embed_tokens.weight".into()))?;
        let lm_head_idx = g4_tensor_index(&file, "lm_head.weight").unwrap_or(wte_idx);
        let final_norm_idx = g4_tensor_index(&file, "norm.weight");
        let ple_model_proj_idx = g4_tensor_index(&file, "per_layer_model_projection.weight")
            .or_else(|| g4_tensor_index(&file, "ple.per_layer_model_projection.weight"));
        let ple_model_norm_idx = g4_tensor_index(&file, "per_layer_projection_norm.weight")
            .or_else(|| g4_tensor_index(&file, "ple.per_layer_projection_norm.weight"));
        let ple_tok_embed_idx = g4_tensor_index(&file, "embed_tokens_per_layer.weight");

        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            layers.push(Gemma4LayerWeights {
                input_layernorm: g4_tensor_index(&file, &format!("layers.{l}.input_layernorm.weight")),
                q_proj: g4_tensor_index(&file, &format!("layers.{l}.self_attn.q_proj.weight")),
                k_proj: g4_tensor_index(&file, &format!("layers.{l}.self_attn.k_proj.weight")),
                v_proj: g4_tensor_index(&file, &format!("layers.{l}.self_attn.v_proj.weight")),
                q_norm: g4_tensor_index(&file, &format!("layers.{l}.self_attn.q_norm.weight")),
                k_norm: g4_tensor_index(&file, &format!("layers.{l}.self_attn.k_norm.weight")),
                o_proj: g4_tensor_index(&file, &format!("layers.{l}.self_attn.o_proj.weight")),
                post_attention_layernorm: g4_tensor_index(&file, &format!("layers.{l}.post_attention_layernorm.weight")),
                pre_feedforward_layernorm: g4_tensor_index(&file, &format!("layers.{l}.pre_feedforward_layernorm.weight")),
                gate_proj: g4_tensor_index(&file, &format!("layers.{l}.mlp.gate_proj.weight")),
                up_proj: g4_tensor_index(&file, &format!("layers.{l}.mlp.up_proj.weight")),
                down_proj: g4_tensor_index(&file, &format!("layers.{l}.mlp.down_proj.weight")),
                post_feedforward_layernorm: g4_tensor_index(&file, &format!("layers.{l}.post_feedforward_layernorm.weight")),
                ple_gate: g4_tensor_index(&file, &format!("layers.{l}.per_layer_input_gate.weight"))
                    .or_else(|| g4_tensor_index(&file, &format!("layers.{l}.ple_block.per_layer_input_gate.weight"))),
                ple_proj: g4_tensor_index(&file, &format!("layers.{l}.per_layer_projection.weight"))
                    .or_else(|| g4_tensor_index(&file, &format!("layers.{l}.ple_block.per_layer_projection.weight"))),
                ple_norm: g4_tensor_index(&file, &format!("layers.{l}.post_per_layer_input_norm.weight"))
                    .or_else(|| g4_tensor_index(&file, &format!("layers.{l}.ple_block.post_per_layer_input_norm.weight"))),
                layer_scalar: g4_tensor_index(&file, &format!("layers.{l}.layer_scalar")),
            });
        }

        let kv = KvCache::new(DType::F32, non_shared_count.max(1), max_seq_len, max_kv_dim)?;
        let tok = file.split_bpe_vocab_and_merges().map(|(v, m)| {
            Arc::new(BpeTokenizer::from_buffers(v, m)) as Arc<dyn TextTokenizer>
        });
        let arena = Arena::new(256 * 1024 * 1024)?;

        Ok(Self {
            file,
            pool,
            tok,
            kv,
            arena,
            hidden_dim,
            num_layers,
            num_heads,
            num_kv_heads,
            max_head_dim,
            max_q_dim,
            max_kv_dim,
            max_inter_dim,
            ple_dim,
            sliding_window,
            final_softcap,
            partial_rotary_factor,
            sliding_rope_theta,
            full_rope_theta,
            max_seq_len,
            vocab_size,
            eps,
            is_kv_shared,
            is_sliding,
            head_dim,
            inter_dim,
            ref_kv_layer,
            wte_idx,
            lm_head_idx,
            final_norm_idx,
            ple_model_proj_idx,
            ple_model_norm_idx,
            ple_tok_embed_idx,
            layers,
        })
    }

    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        logits: &mut [f32],
    ) -> Result<()> {
        self.forward_chunk_internal(Some(tokens), None, tokens.len(), start_pos, logits)
    }

    fn forward_embeds(
        &mut self,
        input_embeds: &[f32],
        ple_tokens: Option<&[u32]>,
        seq_len: usize,
        start_pos: usize,
        logits: &mut [f32],
    ) -> Result<()> {
        if input_embeds.len() < seq_len * self.hidden_dim {
            return Err(Error::InvalidInput("input_embeds too short".into()));
        }
        self.forward_chunk_internal(ple_tokens, Some(input_embeds), seq_len, start_pos, logits)
    }

    fn forward_chunk_internal(
        &mut self,
        tokens: Option<&[u32]>,
        input_embeds: Option<&[f32]>,
        seq_len: usize,
        start_pos: usize,
        logits: &mut [f32],
    ) -> Result<()> {
        if seq_len == 0 || start_pos + seq_len > self.max_seq_len {
            return Err(Error::InvalidInput("Prompt exceeds max_seq_len".into()));
        }
        let h = self.hidden_dim;
        let pool = Some(self.pool.as_ref());

        let wte = self
            .file
            .tensor_by_index(self.wte_idx)
            .ok_or_else(|| Error::Format("Missing embed_tokens.weight".into()))?;

        self.arena.reset();
        let total_ple = self.num_layers * self.ple_dim;
        let scores_len = self.num_heads * (start_pos + seq_len);
        let norm_tmp_len = h.max(self.max_head_dim).max(self.ple_dim);
        let total_floats = seq_len * h * 4
            + seq_len * self.max_q_dim * 2
            + seq_len * self.max_kv_dim * 2
            + seq_len * self.max_inter_dim * 2
            + scores_len
            + if self.ple_dim > 0 {
                seq_len * total_ple * 2 + seq_len * self.ple_dim + seq_len * h
            } else {
                0
            }
            + h
            + norm_tmp_len;

        let buf = self.arena.alloc_f32(total_floats)?;
        let (x, rest) = buf.split_at_mut(seq_len * h);
        let (norm_x, rest) = rest.split_at_mut(seq_len * h);
        let (proj_out, rest) = rest.split_at_mut(seq_len * h);
        let (mlp_down, rest) = rest.split_at_mut(seq_len * h);
        let (q, rest) = rest.split_at_mut(seq_len * self.max_q_dim);
        let (attn_out, rest) = rest.split_at_mut(seq_len * self.max_q_dim);
        let (k, rest) = rest.split_at_mut(seq_len * self.max_kv_dim);
        let (v, rest) = rest.split_at_mut(seq_len * self.max_kv_dim);
        let (gate, rest) = rest.split_at_mut(seq_len * self.max_inter_dim);
        let (up, rest) = rest.split_at_mut(seq_len * self.max_inter_dim);
        let (scores, rest) = rest.split_at_mut(scores_len);
        let (ple_buf, rest) = rest.split_at_mut(if self.ple_dim > 0 {
            seq_len * total_ple * 2 + seq_len * self.ple_dim + seq_len * h
        } else {
            0
        });
        let (norm_last, norm_tmp) = rest.split_at_mut(h);

        if let Some(embeds) = input_embeds {
            x.copy_from_slice(&embeds[..seq_len * h]);
        } else if let Some(toks) = tokens {
            embedding_lookup(x, toks, wte, h);
            let emb_scale = (h as f32).sqrt();
            for val in x.iter_mut() {
                *val *= emb_scale;
            }
        }

        let (ple_all, mut ple_gate, mut ple_out) = if self.ple_dim > 0 {
            let (pa, r1) = ple_buf.split_at_mut(seq_len * total_ple);
            let (tp, r2) = r1.split_at_mut(seq_len * total_ple);
            let (pg, po) = r2.split_at_mut(seq_len * self.ple_dim);
            if let (Some(pw), Some(pnw)) = (
                g4_idx_weight(&self.file, self.ple_model_proj_idx),
                g4_idx_f32(&self.file, self.ple_model_norm_idx),
            ) {
                gemm(pa, x, pw, None, seq_len, total_ple, h, pool);
                let inv_sq = 1.0 / (h as f32).sqrt();
                for val in pa.iter_mut() {
                    *val *= inv_sq;
                }
                rmsnorm_inplace(pa, norm_tmp, Some(pnw), seq_len * self.num_layers, self.ple_dim, self.eps);
                if let Some(tpw) = g4_idx_weight(&self.file, self.ple_tok_embed_idx) {
                    if let Some(toks) = tokens {
                        embedding_lookup(tp, toks, tpw, total_ple);
                    } else {
                        for s in 0..seq_len {
                            embedding_lookup(
                                &mut tp[s * total_ple..(s + 1) * total_ple],
                                &[0u32],
                                tpw,
                                total_ple,
                            );
                        }
                    }
                    let tok_sc = (self.ple_dim as f32).sqrt();
                    let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
                    for (a, &b) in pa.iter_mut().zip(tp.iter()) {
                        *a = (*a + b * tok_sc) * inv_s2;
                    }
                }
            }
            (Some(pa), Some(pg), Some(po))
        } else {
            (None, None, None)
        };

        for l in 0..self.num_layers {
            let lw = self.layers[l];
            let hd = self.head_dim[l];
            let q_dim = self.num_heads * hd;
            let kv_dim = self.num_kv_heads * hd;
            let inter_dim = self.inter_dim[l];
            let rope_theta = if self.is_sliding[l] {
                self.sliding_rope_theta
            } else {
                self.full_rope_theta
            };
            let rotary_factor = if self.is_sliding[l] {
                1.0
            } else {
                self.partial_rotary_factor
            };
            let kv_layer = self.ref_kv_layer[l];

            let norm1_w = g4_idx_f32(&self.file, lw.input_layernorm);
            rmsnorm(norm_x, x, norm1_w, seq_len, h, self.eps);

            let qw = g4_idx_weight(&self.file, lw.q_proj);
            let kw = if !self.is_kv_shared[l] {
                g4_idx_weight(&self.file, lw.k_proj)
            } else {
                None
            };
            let vw = if !self.is_kv_shared[l] {
                g4_idx_weight(&self.file, lw.v_proj)
            } else {
                None
            };
            match (qw, kw, vw) {
                (Some(qw), Some(kw), Some(vw)) => {
                    let mut projs = [
                        GemmProj { out: &mut q[..seq_len * q_dim], w: qw, bias: None, n: q_dim },
                        GemmProj { out: &mut k[..seq_len * kv_dim], w: kw, bias: None, n: kv_dim },
                        GemmProj { out: &mut v[..seq_len * kv_dim], w: vw, bias: None, n: kv_dim },
                    ];
                    gemm_multi(norm_x, seq_len, h, &mut projs, pool);
                }
                (Some(qw), None, None) => {
                    gemm(&mut q[..seq_len * q_dim], norm_x, qw, None, seq_len, q_dim, h, pool);
                }
                _ => {
                    if let Some(w) = qw {
                        gemm(&mut q[..seq_len * q_dim], norm_x, w, None, seq_len, q_dim, h, pool);
                    }
                    if let Some(w) = kw {
                        gemm(&mut k[..seq_len * kv_dim], norm_x, w, None, seq_len, kv_dim, h, pool);
                    }
                    if let Some(w) = vw {
                        gemm(&mut v[..seq_len * kv_dim], norm_x, w, None, seq_len, kv_dim, h, pool);
                    }
                }
            }

            if let Some(qn) = g4_idx_f32(&self.file, lw.q_norm) {
                rmsnorm_inplace(&mut q[..seq_len * q_dim], norm_tmp, Some(qn), seq_len * self.num_heads, hd, self.eps);
            }
            for s in 0..seq_len {
                rope_partial(
                    &mut q[s * q_dim..(s + 1) * q_dim],
                    self.num_heads,
                    hd,
                    start_pos + s,
                    rope_theta,
                    rotary_factor,
                );
            }

            let layer_bytes = self.kv.layer_bytes;
            let layer_step_bytes = kv_dim * 4;
            if !self.is_kv_shared[l] {
                if let Some(kn) = g4_idx_f32(&self.file, lw.k_norm) {
                    rmsnorm_inplace(&mut k[..seq_len * kv_dim], norm_tmp, Some(kn), seq_len * self.num_kv_heads, hd, self.eps);
                }
                rmsnorm_inplace(&mut v[..seq_len * kv_dim], norm_tmp, None, seq_len * self.num_kv_heads, hd, self.eps);
                let k_base = &mut self.kv.k.as_mut_slice()[kv_layer * layer_bytes..(kv_layer + 1) * layer_bytes];
                let v_base = &mut self.kv.v.as_mut_slice()[kv_layer * layer_bytes..(kv_layer + 1) * layer_bytes];
                for s in 0..seq_len {
                    let ks = &mut k[s * kv_dim..(s + 1) * kv_dim];
                    let vs = &v[s * kv_dim..(s + 1) * kv_dim];
                    rope_partial(ks, self.num_kv_heads, hd, start_pos + s, rope_theta, rotary_factor);
                    let dst_off = (start_pos + s) * layer_step_bytes;
                    // SAFETY: `ks` and `vs` have `kv_dim` f32s = `layer_step_bytes` bytes; `k_base`/`v_base` is sized for `max_seq_len * max_kv_dim * 4`.
                    let ks_bytes = unsafe { std::slice::from_raw_parts(ks.as_ptr().cast::<u8>(), layer_step_bytes) };
                    let vs_bytes = unsafe { std::slice::from_raw_parts(vs.as_ptr().cast::<u8>(), layer_step_bytes) };
                    k_base[dst_off..dst_off + layer_step_bytes].copy_from_slice(ks_bytes);
                    v_base[dst_off..dst_off + layer_step_bytes].copy_from_slice(vs_bytes);
                }
            }

            let (k_base_ro, v_base_ro) = self.kv.layer_slices(kv_layer);
            for s in 0..seq_len {
                let cur_pos = start_pos + s;
                let win_start = if self.is_sliding[l] {
                    cur_pos.saturating_sub(self.sliding_window - 1)
                } else {
                    0
                };
                let attend_len = cur_pos - win_start + 1;
                gqa_step(
                    &mut attn_out[s * q_dim..(s + 1) * q_dim],
                    scores,
                    &q[s * q_dim..(s + 1) * q_dim],
                    &k_base_ro[win_start * layer_step_bytes..],
                    &v_base_ro[win_start * layer_step_bytes..],
                    DType::F32,
                    self.num_heads,
                    self.num_kv_heads,
                    hd,
                    attend_len,
                    1.0,
                    pool,
                );
            }

            if let Some(ow) = g4_idx_weight(&self.file, lw.o_proj) {
                gemm(proj_out, &attn_out[..seq_len * q_dim], ow, None, seq_len, h, q_dim, pool);
            } else {
                proj_out.fill(0.0);
            }
            if let Some(pan) = g4_idx_f32(&self.file, lw.post_attention_layernorm) {
                rmsnorm_inplace(proj_out, norm_tmp, Some(pan), seq_len, h, self.eps);
            }
            vec_add_inplace(x, proj_out);

            let pfn = g4_idx_f32(&self.file, lw.pre_feedforward_layernorm);
            rmsnorm(norm_x, x, pfn, seq_len, h, self.eps);

            if let (Some(gw), Some(uw), Some(dw)) = (
                g4_idx_weight(&self.file, lw.gate_proj),
                g4_idx_weight(&self.file, lw.up_proj),
                g4_idx_weight(&self.file, lw.down_proj),
            ) {
                let g_slice = &mut gate[..seq_len * inter_dim];
                let u_slice = &mut up[..seq_len * inter_dim];
                let mut mlp_projs = [
                    GemmProj { out: g_slice, w: gw, bias: None, n: inter_dim },
                    GemmProj { out: u_slice, w: uw, bias: None, n: inter_dim },
                ];
                gemm_multi(norm_x, seq_len, h, &mut mlp_projs, pool);
                gelu(g_slice);
                for (gv, &uv) in g_slice.iter_mut().zip(u_slice.iter()) {
                    *gv *= uv;
                }
                gemm(mlp_down, g_slice, dw, None, seq_len, h, inter_dim, pool);
                if let Some(pffn) = g4_idx_f32(&self.file, lw.post_feedforward_layernorm) {
                    rmsnorm_inplace(mlp_down, norm_tmp, Some(pffn), seq_len, h, self.eps);
                }
                vec_add_inplace(x, mlp_down);
            }

            if let (Some(pa), Some(pg), Some(po)) =
                (ple_all.as_deref(), ple_gate.as_deref_mut(), ple_out.as_deref_mut())
                && let (Some(pgw), Some(ppw), Some(pnw)) = (
                    g4_idx_weight(&self.file, lw.ple_gate),
                    g4_idx_weight(&self.file, lw.ple_proj),
                    g4_idx_f32(&self.file, lw.ple_norm),
                )
            {
                gemm(pg, x, pgw, None, seq_len, self.ple_dim, h, pool);
                gelu(pg);
                for s in 0..seq_len {
                    let l_ple = &pa[(s * self.num_layers + l) * self.ple_dim..];
                    for d in 0..self.ple_dim {
                        pg[s * self.ple_dim + d] *= l_ple[d];
                    }
                }
                gemm(po, pg, ppw, None, seq_len, h, self.ple_dim, pool);
                rmsnorm_inplace(po, norm_tmp, Some(pnw), seq_len, h, self.eps);
                vec_add_inplace(x, po);
            }

            if let Some(ls) = g4_idx_f32(&self.file, lw.layer_scalar)
                && !ls.is_empty()
            {
                let sc = ls[0];
                for val in x.iter_mut() {
                    *val *= sc;
                }
            }
        }

        self.kv.current_pos = start_pos + seq_len;

        let final_norm = g4_idx_f32(&self.file, self.final_norm_idx);
        let last_x = &x[(seq_len - 1) * h..seq_len * h];
        rmsnorm(norm_last, last_x, final_norm, 1, h, self.eps);

        let lm_head = self
            .file
            .tensor_by_index(self.lm_head_idx)
            .ok_or_else(|| Error::Format("Missing lm_head/embed_tokens weight".into()))?;
        gemm(logits, norm_last, lm_head, None, 1, self.vocab_size, h, pool);
        if self.final_softcap > 0.0 {
            tanh_softcap(logits, self.final_softcap);
        }
        dump_logits_if_requested(logits);
        Ok(())
    }
}

fn rmsnorm_inplace(x: &mut [f32], tmp: &mut [f32], w: Option<&[f32]>, rows: usize, dim: usize, eps: f32) {
    let buf = &mut tmp[..dim];
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        buf.copy_from_slice(row);
        rmsnorm(row, buf, w, 1, dim, eps);
    }
}

impl Generator for Gemma4Model {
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

    fn reset(&mut self) {
        self.kv.reset();
    }

    fn prefill(&mut self, tokens: &[u32], start_pos: usize, logits: &mut [f32]) -> Result<()> {
        self.forward_chunk(tokens, start_pos, logits)
    }

    fn step(&mut self, token: u32, pos: usize, logits: &mut [f32]) -> Result<()> {
        self.forward_chunk(&[token], pos, logits)
    }
}

impl VlmGenerator for Gemma4Model {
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
            .tok
            .clone()
            .ok_or_else(|| Error::Format("Missing Gemma4 tokenizer".into()))?;
        let h = self.hidden_dim;
        let max_seq = self.max_seq_len;

        let img_embeds = if let Some(img) = image_bytes {
            Some(encode_gemma4_image_tokens(
                &self.file,
                &mut self.arena,
                &self.pool,
                h,
                self.eps,
                img,
            )?)
        } else {
            None
        };

        let aud_embeds = if let Some(wav) = audio_bytes {
            let pcm = load_wav_bytes(wav)?;
            if pcm.samples.is_empty() {
                return Err(Error::InvalidInput("Empty audio payload".into()));
            }
            Some(encode_gemma4_audio_tokens(
                &self.file,
                &self.pool,
                h,
                &pcm.samples,
            )?)
        } else {
            None
        };

        let wte = self
            .file
            .tensor_by_index(self.wte_idx)
            .ok_or_else(|| Error::Format("Missing embed_tokens.weight".into()))?;
        let emb_scale = (h as f32).sqrt();

        let mut combined = Vec::new();
        let mut ple_toks = Vec::new();
        let mut total_len = 0usize;

        let push_tokens = |buf: &mut Vec<f32>, ptoks: &mut Vec<u32>, len: &mut usize, toks: &[u32]| {
            if toks.is_empty() || *len >= max_seq {
                return;
            }
            let take = toks.len().min(max_seq - *len);
            let old = buf.len();
            buf.resize(old + take * h, 0.0);
            embedding_lookup(&mut buf[old..], &toks[..take], wte, h);
            for v in &mut buf[old..] {
                *v *= emb_scale;
            }
            ptoks.extend_from_slice(&toks[..take]);
            *len += take;
        };

        let push_mm = |buf: &mut Vec<f32>, ptoks: &mut Vec<u32>, len: &mut usize, mm: &(Vec<f32>, usize)| {
            let n = mm.1;
            if n == 0 || *len >= max_seq {
                return;
            }
            let take = n.min(max_seq - *len);
            buf.extend_from_slice(&mm.0[..take * h]);
            ptoks.resize(ptoks.len() + take, 0);
            *len += take;
        };

        let formatted = if prompt.contains("<|turn>") || prompt.contains("<turn|>")
            || prompt.contains("<|image|>") || prompt.contains("<|audio|>")
        {
            if prompt.contains("<turn|>") && !prompt.contains("<|turn>user") {
                format!("<|turn>user\n{prompt}")
            } else {
                prompt.to_string()
            }
        } else {
            let mut s = String::from("<|turn>user\n");
            if img_embeds.is_some() {
                s.push_str("<|image|>");
            }
            if aud_embeds.is_some() {
                s.push_str("<|audio|>");
            }
            s.push_str(prompt);
            s.push_str("<turn|>\n<|turn>model\n");
            s
        };

        // Parse prompt segments splitting on <|image|> and <|audio|> tags.
        let mut rest = formatted.as_str();
        let mut used_img = false;
        let mut used_aud = false;
        while !rest.is_empty() {
            let img_pos = if !used_img && img_embeds.is_some() {
                rest.find("<|image|>")
            } else {
                None
            };
            let aud_pos = if !used_aud && aud_embeds.is_some() {
                rest.find("<|audio|>")
            } else {
                None
            };
            match (img_pos, aud_pos) {
                (Some(ip), Some(ap)) if ip <= ap => {
                    if ip > 0 {
                        let toks = tok.encode(&rest[..ip], false);
                        push_tokens(&mut combined, &mut ple_toks, &mut total_len, &toks);
                    }
                    if let Some(ref mm) = img_embeds {
                        push_mm(&mut combined, &mut ple_toks, &mut total_len, mm);
                    }
                    used_img = true;
                    rest = &rest[ip + "<|image|>".len()..];
                }
                (_, Some(ap)) => {
                    if ap > 0 {
                        let toks = tok.encode(&rest[..ap], false);
                        push_tokens(&mut combined, &mut ple_toks, &mut total_len, &toks);
                    }
                    if let Some(ref mm) = aud_embeds {
                        push_mm(&mut combined, &mut ple_toks, &mut total_len, mm);
                    }
                    used_aud = true;
                    rest = &rest[ap + "<|audio|>".len()..];
                }
                (Some(ip), None) => {
                    if ip > 0 {
                        let toks = tok.encode(&rest[..ip], false);
                        push_tokens(&mut combined, &mut ple_toks, &mut total_len, &toks);
                    }
                    if let Some(ref mm) = img_embeds {
                        push_mm(&mut combined, &mut ple_toks, &mut total_len, mm);
                    }
                    used_img = true;
                    rest = &rest[ip + "<|image|>".len()..];
                }
                (None, None) => {
                    let toks = tok.encode(rest, false);
                    push_tokens(&mut combined, &mut ple_toks, &mut total_len, &toks);
                    break;
                }
            }
        }
        if !used_img && let Some(ref mm) = img_embeds {
            // Prepend before text if tag wasn't present
            let mut prefixed = mm.0.clone();
            prefixed.extend_from_slice(&combined);
            combined = prefixed;
            let mut prefixed_toks = vec![0u32; mm.1];
            prefixed_toks.extend_from_slice(&ple_toks);
            ple_toks = prefixed_toks;
            total_len = (mm.1 + total_len).min(max_seq);
            combined.truncate(total_len * h);
            ple_toks.truncate(total_len);
        }
        if !used_aud && let Some(ref mm) = aud_embeds {
            let mut prefixed = mm.0.clone();
            prefixed.extend_from_slice(&combined);
            combined = prefixed;
            let mut prefixed_toks = vec![0u32; mm.1];
            prefixed_toks.extend_from_slice(&ple_toks);
            ple_toks = prefixed_toks;
            total_len = (mm.1 + total_len).min(max_seq);
            combined.truncate(total_len * h);
            ple_toks.truncate(total_len);
        }

        if total_len == 0 {
            return Err(Error::InvalidInput("Empty multimodal prompt".into()));
        }

        self.kv.reset();
        let mut logits = vec![0.0f32; self.vocab_size];
        self.forward_embeds(&combined, Some(&ple_toks), total_len, 0, &mut logits)?;

        let eos_turn = tok.token_to_id("<turn|>");
        let eos_eot = tok.token_to_id("<end_of_turn>");
        let eos_id = tok.token_to_id("<eos>");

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
            if Some(next_id) == eos_id
                || Some(next_id) == eos_turn
                || Some(next_id) == eos_eot
            {
                break;
            }
            let piece = tok.decode_piece(next_id);
            if let ControlFlow::Break(()) = cb(&piece, next_id) {
                break;
            }
            self.forward_chunk(&[next_id], cur_pos, &mut logits)?;
        }
        Ok(())
    }
}

impl Architecture for Gemma4Model {
    fn info(&self) -> &'static ArchInfo {
        arch_info(ArchId::Gemma4)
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

    fn vlm(&mut self) -> Option<&mut dyn VlmGenerator> {
        Some(self)
    }

    fn set_kv_dtype(&mut self, dtype: DType) {
        if let Ok(kv) = KvCache::new(dtype, self.kv.num_layers, self.max_seq_len, self.max_kv_dim) {
            self.kv = kv;
        }
    }

    fn kv_dtype(&self) -> DType {
        self.kv.dtype
    }
}
