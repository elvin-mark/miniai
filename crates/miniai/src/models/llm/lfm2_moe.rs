use crate::arch::{ArchInfo, Architecture, Generator, arch_info};
use crate::arena::Arena;
use crate::env::env_int;
use crate::error::{Error, Result};
use crate::format::{ArchId, DType};
use crate::kernels::{
    GemmProj, gemm, gemm_multi, gemm_swiglu, gqa_step, moe_route_topk, rmsnorm,
};
use crate::model_file::ModelFile;
use crate::models::common::{
    KvCache, dump_logits_if_requested, embedding_lookup, resolve_f32, resolve_weight, rope,
    vec_add_inplace,
};
use crate::processing::tokenizer::TextTokenizer;
use crate::processing::tokenizer::bpe::BpeTokenizer;
use crate::tensor::Weight;
use crate::threadpool::ThreadPool;
use std::sync::Arc;

const LFM2_CONV_KERNEL: usize = 3;
const LFM2_CONV_STATE_LEN: usize = LFM2_CONV_KERNEL - 1;
const LFM2_MAX_TOP_K: usize = 8;

#[derive(Copy, Clone, PartialEq, Eq)]
enum LayerKind {
    Conv,
    Attn,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum FfnKind {
    Dense,
    Moe,
}

pub struct Lfm2MoeModel {
    file: ModelFile,
    pool: Arc<ThreadPool>,
    tok: Option<Arc<dyn TextTokenizer>>,
    kv: KvCache,
    conv_state: Vec<f32>,
    arena: Arena,
    hidden_dim: usize,
    num_layers: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    kv_dim: usize,
    intermediate_dim: usize,
    moe_intermediate_dim: usize,
    num_experts: usize,
    top_k: usize,
    max_seq_len: usize,
    vocab_size: usize,
    eps: f32,
    rope_theta: f32,
    layer_kinds: Vec<LayerKind>,
    ffn_kinds: Vec<FfnKind>,
}

fn resolve_expert_weight<'a>(
    file: &'a ModelFile,
    layer: usize,
    expert: usize,
    proj: &str,
) -> Option<Weight<'a>> {
    let (p1, p2) = match proj {
        "gate" | "gate_proj" | "w1" => ("w1", "gate_proj"),
        "up" | "up_proj" | "w3" => ("w3", "up_proj"),
        "down" | "down_proj" | "w2" => ("w2", "down_proj"),
        other => (other, other),
    };
    let prefixes = [
        "layers",
        "model.layers",
    ];
    let containers = ["feed_forward", "mlp", "block_sparse_moe"];
    for pref in prefixes {
        for cont in containers {
            if let Some(w) = file.tensor(&format!("{pref}.{layer}.{cont}.experts.{expert}.{p1}.weight")) {
                return Some(w);
            }
            if p1 != p2
                && let Some(w) = file.tensor(&format!("{pref}.{layer}.{cont}.experts.{expert}.{p2}.weight"))
            {
                return Some(w);
            }
        }
    }
    None
}

impl Lfm2MoeModel {
    pub fn load(file: ModelFile, pool: Arc<ThreadPool>) -> Result<Self> {
        let hdr = file.header();
        let hidden_dim = if hdr.hidden_dim > 0 { hdr.hidden_dim as usize } else { 2048 };
        let num_layers = hdr.num_layers.max(1) as usize;
        let num_heads = if hdr.num_heads > 0 { hdr.num_heads as usize } else { 32 };
        let num_kv_heads = if hdr.num_decoder_heads > 0 {
            hdr.num_decoder_heads as usize
        } else {
            8
        };
        let head_dim = (hidden_dim / num_heads).max(1);
        let kv_dim = num_kv_heads * head_dim;
        let intermediate_dim = if hdr.intermediate_dim > 0 {
            hdr.intermediate_dim as usize
        } else {
            7168
        };
        let max_kv_cap = env_int("MINIAI_MAX_SEQ_LEN", 8192, 64, 131072) as usize;
        let max_seq_len = if hdr.max_seq_len <= 0 || (hdr.max_seq_len as usize) > max_kv_cap {
            max_kv_cap
        } else {
            hdr.max_seq_len as usize
        };
        let vocab_size = if hdr.vocab_size > 0 { hdr.vocab_size as usize } else { 128000 };
        let eps = if hdr.layer_norm_eps > 0.0 {
            hdr.layer_norm_eps
        } else {
            1e-5
        };
        let rope_theta = if hdr.num_decoder_layers > 0 {
            hdr.num_decoder_layers as f32
        } else {
            1000000.0
        };

        let mut num_experts = 32usize;
        for cand in [
            "layers.2.feed_forward.gate.weight",
            "layers.2.mlp.gate.weight",
            "layers.2.feed_forward.router.weight",
            "layers.2.mlp.router.weight",
            "layers.2.block_sparse_moe.gate.weight",
            "layers.0.feed_forward.gate.weight",
            "layers.0.mlp.gate.weight",
            "layers.0.feed_forward.router.weight",
            "layers.0.mlp.router.weight",
        ] {
            if let Some(w) = resolve_weight(&file, cand)
                && w.shape[0] > 0
            {
                num_experts = w.shape[0] as usize;
                break;
            }
        }
        let mut moe_intermediate_dim = 1792usize;
        for l in 0..num_layers {
            if let Some(w) = resolve_expert_weight(&file, l, 0, "gate")
                && w.shape[0] > 0
            {
                moe_intermediate_dim = w.shape[0] as usize;
                break;
            }
        }

        let mut layer_kinds = Vec::with_capacity(num_layers);
        let mut ffn_kinds = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let is_conv = resolve_weight(&file, &format!("layers.{l}.conv.in_proj.weight"))
                .is_some()
                || resolve_weight(&file, &format!("layers.{l}.conv.conv.weight")).is_some();
            layer_kinds.push(if is_conv {
                LayerKind::Conv
            } else {
                LayerKind::Attn
            });

            let is_moe = resolve_weight(&file, &format!("layers.{l}.feed_forward.gate.weight"))
                .is_some()
                || resolve_weight(&file, &format!("layers.{l}.mlp.gate.weight")).is_some()
                || resolve_weight(&file, &format!("layers.{l}.feed_forward.router.weight"))
                    .is_some()
                || resolve_weight(&file, &format!("layers.{l}.mlp.router.weight")).is_some()
                || resolve_weight(&file, &format!("layers.{l}.block_sparse_moe.gate.weight"))
                    .is_some();
            ffn_kinds.push(if is_moe { FfnKind::Moe } else { FfnKind::Dense });
        }

        let tok = file.split_bpe_vocab_and_merges().map(|(v, m)| {
            Arc::new(BpeTokenizer::from_buffers(v, m)) as Arc<dyn TextTokenizer>
        });

        let kv = KvCache::new(DType::F32, num_layers, max_seq_len, kv_dim)?;
        let conv_state = vec![0.0f32; num_layers * LFM2_CONV_STATE_LEN * hidden_dim];

        Ok(Self {
            file,
            pool,
            tok,
            kv,
            conv_state,
            arena: Arena::new(64 * 1024 * 1024)?,
            hidden_dim,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            kv_dim,
            intermediate_dim,
            moe_intermediate_dim,
            num_experts,
            top_k: 4.min(num_experts).min(LFM2_MAX_TOP_K),
            max_seq_len,
            vocab_size,
            eps,
            rope_theta,
            layer_kinds,
            ffn_kinds,
        })
    }

    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        logits_out: Option<&mut [f32]>,
    ) -> Result<()> {
        let clen = tokens.len();
        if clen == 0 {
            return Ok(());
        }
        if start_pos + clen > self.max_seq_len {
            return Err(Error::InvalidInput("Sequence exceeds max_seq_len".into()));
        }

        let h = self.hidden_dim;
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.kv_dim;
        let pool = Some(self.pool.as_ref());

        let emb_w = resolve_weight(&self.file, "embed_tokens.weight")
            .ok_or_else(|| Error::Format("Missing embed_tokens.weight".into()))?;

        self.arena.reset();
        let total_floats = clen * h * 4
            + clen * 3 * h
            + clen * q_dim * 2
            + clen * kv_dim * 2
            + self.num_heads * self.max_seq_len
            + clen * self.intermediate_dim * 2
            + self.moe_intermediate_dim * 2
            + h * 2;
        let buf = self.arena.alloc_f32(total_floats)?;
        let (x, rest) = buf.split_at_mut(clen * h);
        embedding_lookup(x, tokens, emb_w, h);

        let (norm_x, rest) = rest.split_at_mut(clen * h);
        let (x_next, rest) = rest.split_at_mut(clen * h);
        let (conv_out, rest) = rest.split_at_mut(clen * h);
        let (bcx, rest) = rest.split_at_mut(clen * 3 * h);
        let (q_raw, rest) = rest.split_at_mut(clen * q_dim);
        let (attn_out, rest) = rest.split_at_mut(clen * q_dim);
        let (k_raw, rest) = rest.split_at_mut(clen * kv_dim);
        let (v_raw, rest) = rest.split_at_mut(clen * kv_dim);
        let (scores, rest) = rest.split_at_mut(self.num_heads * self.max_seq_len);
        let (gate_ffn, rest) = rest.split_at_mut(clen * self.intermediate_dim);
        let (tmp_up, rest) = rest.split_at_mut(clen * self.intermediate_dim);
        let (expert_gate, rest) = rest.split_at_mut(self.moe_intermediate_dim);
        let (expert_up, rest) = rest.split_at_mut(self.moe_intermediate_dim);
        let (expert_out, norm_last) = rest.split_at_mut(h);

        let mut exp_indices = [0usize; LFM2_MAX_TOP_K];
        let mut exp_weights = [0.0f32; LFM2_MAX_TOP_K];

        for l in 0..self.num_layers {
            let op_norm = resolve_f32(&self.file, &format!("layers.{l}.operator_norm.weight"))?
                .or(resolve_f32(&self.file, &format!("layers.{l}.input_layernorm.weight"))?);
            rmsnorm(norm_x, x, op_norm, clen, h, self.eps);

            match self.layer_kinds[l] {
                LayerKind::Conv => {
                    let in_proj = resolve_weight(&self.file, &format!("layers.{l}.conv.in_proj.weight"));
                    let out_proj = resolve_weight(&self.file, &format!("layers.{l}.conv.out_proj.weight"));
                    let conv_w = resolve_f32(&self.file, &format!("layers.{l}.conv.conv.weight"))?;
                    if let (Some(ip), Some(op), Some(cw)) = (in_proj, out_proj, conv_w) {
                        let in_b = resolve_f32(&self.file, &format!("layers.{l}.conv.in_proj.bias"))?;
                        let out_b = resolve_f32(&self.file, &format!("layers.{l}.conv.out_proj.bias"))?;
                        let conv_b = resolve_f32(&self.file, &format!("layers.{l}.conv.conv.bias"))?;

                        gemm(bcx, norm_x, ip, in_b, clen, 3 * h, h, pool);

                        for t in 0..clen {
                            let row = &mut bcx[t * 3 * h..(t + 1) * 3 * h];
                            let (b_slice, rest) = row.split_at_mut(h);
                            let (_, x_feat) = rest.split_at_mut(h);
                            for c in 0..h {
                                x_feat[c] *= b_slice[c];
                            }
                        }

                        let layer_state = &mut self.conv_state
                            [l * LFM2_CONV_STATE_LEN * h..(l + 1) * LFM2_CONV_STATE_LEN * h];
                        for c in 0..h {
                            let sc = &mut layer_state[c * LFM2_CONV_STATE_LEN..(c + 1) * LFM2_CONV_STATE_LEN];
                            let wc = &cw[c * LFM2_CONV_KERNEL..(c + 1) * LFM2_CONV_KERNEL];
                            let b = conv_b.map_or(0.0, |bv| bv[c]);
                            for t in 0..clen {
                                let in_val = bcx[t * 3 * h + 2 * h + c];
                                let v = sc[0] * wc[0] + sc[1] * wc[1] + in_val * wc[2] + b;
                                sc[0] = sc[1];
                                sc[1] = in_val;
                                conv_out[t * h + c] = v;
                            }
                        }

                        for t in 0..clen {
                            let c_gate = &bcx[t * 3 * h + h..t * 3 * h + 2 * h];
                            let cout = &mut conv_out[t * h..(t + 1) * h];
                            for c in 0..h {
                                cout[c] *= c_gate[c];
                            }
                        }

                        gemm(x_next, conv_out, op, out_b, clen, h, h, pool);
                    } else {
                        x_next.fill(0.0);
                    }
                }
                LayerKind::Attn => {
                    let q_w = resolve_weight(&self.file, &format!("layers.{l}.self_attn.q_proj.weight"));
                    let k_w = resolve_weight(&self.file, &format!("layers.{l}.self_attn.k_proj.weight"));
                    let v_w = resolve_weight(&self.file, &format!("layers.{l}.self_attn.v_proj.weight"));
                    let o_w = resolve_weight(&self.file, &format!("layers.{l}.self_attn.out_proj.weight"))
                        .or_else(|| resolve_weight(&self.file, &format!("layers.{l}.self_attn.o_proj.weight")));
                    if let (Some(qw), Some(kw), Some(vw), Some(ow)) = (q_w, k_w, v_w, o_w) {
                        let mut projs = [
                            GemmProj { out: q_raw, w: qw, bias: None, n: q_dim },
                            GemmProj { out: k_raw, w: kw, bias: None, n: kv_dim },
                            GemmProj { out: v_raw, w: vw, bias: None, n: kv_dim },
                        ];
                        gemm_multi(norm_x, clen, h, &mut projs, pool);

                        let q_norm = resolve_f32(&self.file, &format!("layers.{l}.self_attn.q_layernorm.weight"))?
                            .or(resolve_f32(&self.file, &format!("layers.{l}.self_attn.q_norm.weight"))?);
                        let k_norm = resolve_f32(&self.file, &format!("layers.{l}.self_attn.k_layernorm.weight"))?
                            .or(resolve_f32(&self.file, &format!("layers.{l}.self_attn.k_norm.weight"))?);

                        for t in 0..clen {
                            let qt = &mut q_raw[t * q_dim..(t + 1) * q_dim];
                            let kt = &mut k_raw[t * kv_dim..(t + 1) * kv_dim];
                            let vt = &v_raw[t * kv_dim..(t + 1) * kv_dim];
                            if let Some(qn) = q_norm {
                                rmsnorm_inplace(qt, qn, self.num_heads, self.head_dim, self.eps);
                            }
                            if let Some(kn) = k_norm {
                                rmsnorm_inplace(kt, kn, self.num_kv_heads, self.head_dim, self.eps);
                            }
                            rope(qt, self.num_heads, self.head_dim, start_pos + t, self.rope_theta);
                            rope(kt, self.num_kv_heads, self.head_dim, start_pos + t, self.rope_theta);
                            self.kv.write_step(l, start_pos + t, kt, vt);
                        }

                        let scale = 1.0 / (self.head_dim as f32).sqrt();
                        let (k_layer, v_layer) = self.kv.layer_slices(l);
                        for t in 0..clen {
                            let kv_len = (start_pos + t + 1).min(self.max_seq_len);
                            gqa_step(
                                &mut attn_out[t * q_dim..(t + 1) * q_dim],
                                scores,
                                &q_raw[t * q_dim..(t + 1) * q_dim],
                                k_layer,
                                v_layer,
                                self.kv.dtype,
                                self.num_heads,
                                self.num_kv_heads,
                                self.head_dim,
                                kv_len,
                                scale,
                                pool,
                            );
                        }

                        gemm(x_next, attn_out, ow, None, clen, h, q_dim, pool);
                    } else {
                        x_next.fill(0.0);
                    }
                }
            }
            vec_add_inplace(x, x_next);

            let ffn_norm = resolve_f32(&self.file, &format!("layers.{l}.ffn_norm.weight"))?
                .or(resolve_f32(&self.file, &format!("layers.{l}.post_attention_layernorm.weight"))?);
            rmsnorm(norm_x, x, ffn_norm, clen, h, self.eps);

            x_next.fill(0.0);
            match self.ffn_kinds[l] {
                FfnKind::Dense => {
                    let gate_w = resolve_weight(&self.file, &format!("layers.{l}.feed_forward.w1.weight"))
                        .or_else(|| resolve_weight(&self.file, &format!("layers.{l}.mlp.w1.weight")))
                        .or_else(|| resolve_weight(&self.file, &format!("layers.{l}.feed_forward.gate_proj.weight")))
                        .or_else(|| resolve_weight(&self.file, &format!("layers.{l}.mlp.gate_proj.weight")));
                    let up_w = resolve_weight(&self.file, &format!("layers.{l}.feed_forward.w3.weight"))
                        .or_else(|| resolve_weight(&self.file, &format!("layers.{l}.mlp.w3.weight")))
                        .or_else(|| resolve_weight(&self.file, &format!("layers.{l}.feed_forward.up_proj.weight")))
                        .or_else(|| resolve_weight(&self.file, &format!("layers.{l}.mlp.up_proj.weight")));
                    let down_w = resolve_weight(&self.file, &format!("layers.{l}.feed_forward.w2.weight"))
                        .or_else(|| resolve_weight(&self.file, &format!("layers.{l}.mlp.w2.weight")))
                        .or_else(|| resolve_weight(&self.file, &format!("layers.{l}.feed_forward.down_proj.weight")))
                        .or_else(|| resolve_weight(&self.file, &format!("layers.{l}.mlp.down_proj.weight")));

                    if let (Some(gw), Some(uw), Some(dw)) = (gate_w, up_w, down_w) {
                        gemm_swiglu(gate_ffn, norm_x, gw, uw, tmp_up, clen, self.intermediate_dim, h, pool);
                        gemm(x_next, gate_ffn, dw, None, clen, h, self.intermediate_dim, pool);
                    }
                }
                FfnKind::Moe => {
                    let router_w = resolve_weight(&self.file, &format!("layers.{l}.feed_forward.gate.weight"))
                        .or_else(|| resolve_weight(&self.file, &format!("layers.{l}.mlp.gate.weight")))
                        .or_else(|| resolve_weight(&self.file, &format!("layers.{l}.feed_forward.router.weight")))
                        .or_else(|| resolve_weight(&self.file, &format!("layers.{l}.mlp.router.weight")))
                        .or_else(|| resolve_weight(&self.file, &format!("layers.{l}.block_sparse_moe.gate.weight")));
                    let router_b = resolve_f32(&self.file, &format!("layers.{l}.feed_forward.expert_bias"))?
                        .or(resolve_f32(&self.file, &format!("layers.{l}.mlp.expert_bias"))?)
                        .or(resolve_f32(&self.file, &format!("layers.{l}.feed_forward.router.bias"))?)
                        .or(resolve_f32(&self.file, &format!("layers.{l}.mlp.router.bias"))?);

                    if let Some(rw) = router_w {
                        for t in 0..clen {
                            let xt = &norm_x[t * h..(t + 1) * h];
                            let out_t = &mut x_next[t * h..(t + 1) * h];
                            moe_route_topk(
                                xt,
                                rw,
                                router_b,
                                self.num_experts,
                                h,
                                self.top_k,
                                true,
                                &mut exp_indices,
                                &mut exp_weights,
                            );
                            for k in 0..self.top_k {
                                let exp_id = exp_indices[k];
                                let w = exp_weights[k];
                                if w <= 0.0 {
                                    continue;
                                }
                                let eg = resolve_expert_weight(&self.file, l, exp_id, "gate_proj");
                                let eu = resolve_expert_weight(&self.file, l, exp_id, "up_proj");
                                let ed = resolve_expert_weight(&self.file, l, exp_id, "down_proj");
                                if let (Some(egw), Some(euw), Some(edw)) = (eg, eu, ed) {
                                    gemm_swiglu(
                                        expert_gate,
                                        xt,
                                        egw,
                                        euw,
                                        expert_up,
                                        1,
                                        self.moe_intermediate_dim,
                                        h,
                                        pool,
                                    );
                                    gemm(
                                        expert_out,
                                        expert_gate,
                                        edw,
                                        None,
                                        1,
                                        h,
                                        self.moe_intermediate_dim,
                                        pool,
                                    );
                                    for c in 0..h {
                                        out_t[c] += w * expert_out[c];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            vec_add_inplace(x, x_next);
        }

        self.kv.current_pos = start_pos + clen;

        if let Some(logits) = logits_out {
            let last_x = &x[(clen - 1) * h..clen * h];
            let norm_w = resolve_f32(&self.file, "norm.weight")?
                .or(resolve_f32(&self.file, "embedding_norm.weight")?);
            rmsnorm(norm_last, last_x, norm_w, 1, h, self.eps);
            let lm_head = resolve_weight(&self.file, "lm_head.weight")
                .or_else(|| resolve_weight(&self.file, "output.weight"))
                .unwrap_or(emb_w);
            gemm(logits, norm_last, lm_head, None, 1, self.vocab_size, h, pool);
            dump_logits_if_requested(logits);
        }

        Ok(())
    }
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

impl Generator for Lfm2MoeModel {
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
        self.conv_state.fill(0.0);
    }

    fn prefill(&mut self, tokens: &[u32], start_pos: usize, logits: &mut [f32]) -> Result<()> {
        self.forward_chunk(tokens, start_pos, Some(logits))
    }

    fn step(&mut self, token: u32, pos: usize, logits_out: &mut [f32]) -> Result<()> {
        self.forward_chunk(&[token], pos, Some(logits_out))
    }
}

impl Architecture for Lfm2MoeModel {
    fn info(&self) -> &'static ArchInfo {
        arch_info(ArchId::Lfm2Moe)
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
        if let Ok(kv) = KvCache::new(dtype, self.num_layers, self.max_seq_len, self.kv_dim) {
            self.kv = kv;
        }
    }

    fn kv_dtype(&self) -> DType {
        self.kv.dtype
    }
}
