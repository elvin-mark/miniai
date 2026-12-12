use crate::arch::{ArchInfo, Architecture, Generator, arch_info};
use crate::arena::Arena;
use crate::env::env_int;
use crate::error::{Error, Result};
use crate::format::{ArchId, DType};
use crate::kernels::{GemmProj, gemm, gemm_multi, gemm_swiglu, gqa_step, rmsnorm};
use crate::model_file::ModelFile;
use crate::models::common::{
    KvCache, dump_logits_if_requested, embedding_lookup, resolve_f32, resolve_weight,
    rope_partial, vec_add_inplace,
};
use crate::processing::tokenizer::TextTokenizer;
use crate::processing::tokenizer::bpe::BpeTokenizer;
use crate::threadpool::ThreadPool;
use std::sync::Arc;

const LFM3_CONV_KERNEL: usize = 7;
const LFM3_CONV_STATE_LEN: usize = LFM3_CONV_KERNEL - 1;

#[derive(Copy, Clone, PartialEq, Eq)]
enum Lfm3LayerKind {
    Conv,
    SlidingAttn,
    FullAttn,
}

pub struct Lfm3Model {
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
    sliding_window: usize,
    max_seq_len: usize,
    vocab_size: usize,
    eps: f32,
    layer_kinds: Vec<Lfm3LayerKind>,
}

impl Lfm3Model {
    pub fn load(file: ModelFile, pool: Arc<ThreadPool>) -> Result<Self> {
        let hdr = file.header();
        let hidden_dim = if hdr.hidden_dim > 0 { hdr.hidden_dim as usize } else { 2048 };
        let num_layers = hdr.num_layers.max(1) as usize;
        let num_heads = if hdr.num_heads > 0 { hdr.num_heads as usize } else { 16 };
        let num_kv_heads = if hdr.num_decoder_heads > 0 {
            hdr.num_decoder_heads as usize
        } else {
            4
        };
        let head_dim = (hidden_dim / num_heads).max(1);
        let kv_dim = num_kv_heads * head_dim;
        let intermediate_dim = if hdr.intermediate_dim > 0 {
            hdr.intermediate_dim as usize
        } else {
            7680
        };
        let sliding_window = if hdr.num_decoder_layers > 0 {
            hdr.num_decoder_layers as usize
        } else {
            256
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

        let mut layer_kinds = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            if resolve_weight(&file, &format!("layers.{l}.conv.in_proj.weight")).is_some()
                || resolve_weight(&file, &format!("layers.{l}.conv.conv.weight")).is_some()
            {
                layer_kinds.push(Lfm3LayerKind::Conv);
            } else if l % 4 == 2 {
                layer_kinds.push(Lfm3LayerKind::FullAttn);
            } else {
                layer_kinds.push(Lfm3LayerKind::SlidingAttn);
            }
        }

        let tok = file.split_bpe_vocab_and_merges().map(|(v, m)| {
            Arc::new(BpeTokenizer::from_buffers(v, m)) as Arc<dyn TextTokenizer>
        });

        let kv = KvCache::new(DType::F32, num_layers, max_seq_len, kv_dim)?;
        let conv_state = vec![0.0f32; num_layers * LFM3_CONV_STATE_LEN * hidden_dim];

        Ok(Self {
            file,
            pool,
            tok,
            kv,
            conv_state,
            arena: Arena::new(128 * 1024 * 1024)?,
            hidden_dim,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            kv_dim,
            intermediate_dim,
            sliding_window,
            max_seq_len,
            vocab_size,
            eps,
            layer_kinds,
        })
    }

    pub(crate) fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    pub(crate) fn pool(&self) -> &ThreadPool {
        &self.pool
    }

    pub(crate) fn prefill_embeddings(
        &mut self,
        embeds: &[f32],
        start_pos: usize,
        logits: &mut [f32],
    ) -> Result<()> {
        let clen = embeds.len() / self.hidden_dim.max(1);
        self.forward_chunk_internal(None, Some(embeds), clen, start_pos, Some(logits))
    }

    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        logits_out: Option<&mut [f32]>,
    ) -> Result<()> {
        self.forward_chunk_internal(Some(tokens), None, tokens.len(), start_pos, logits_out)
    }

    fn forward_chunk_internal(
        &mut self,
        tokens: Option<&[u32]>,
        input_embeds: Option<&[f32]>,
        clen: usize,
        start_pos: usize,
        logits_out: Option<&mut [f32]>,
    ) -> Result<()> {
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
            + clen * self.num_heads
            + self.num_heads * self.max_seq_len
            + clen * self.intermediate_dim * 2
            + h;
        let buf = self.arena.alloc_f32(total_floats)?;
        let (x, rest) = buf.split_at_mut(clen * h);
        if let Some(embeds) = input_embeds {
            x.copy_from_slice(&embeds[..clen * h]);
        } else if let Some(toks) = tokens {
            embedding_lookup(x, toks, emb_w, h);
        }

        let (norm_x, rest) = rest.split_at_mut(clen * h);
        let (x_next, rest) = rest.split_at_mut(clen * h);
        let (conv_out, rest) = rest.split_at_mut(clen * h);
        let (bcx, rest) = rest.split_at_mut(clen * 3 * h);
        let (q_raw, rest) = rest.split_at_mut(clen * q_dim);
        let (attn_out, rest) = rest.split_at_mut(clen * q_dim);
        let (k_raw, rest) = rest.split_at_mut(clen * kv_dim);
        let (v_raw, rest) = rest.split_at_mut(clen * kv_dim);
        let (gate_buf, rest) = rest.split_at_mut(clen * self.num_heads);
        let (scores, rest) = rest.split_at_mut(self.num_heads * self.max_seq_len);
        let (gate_ffn, rest) = rest.split_at_mut(clen * self.intermediate_dim);
        let (tmp_up, norm_last) = rest.split_at_mut(clen * self.intermediate_dim);

        for l in 0..self.num_layers {
            let op_norm = resolve_f32(&self.file, &format!("layers.{l}.operator_norm.weight"))?
                .or(resolve_f32(&self.file, &format!("layers.{l}.input_layernorm.weight"))?);
            rmsnorm(norm_x, x, op_norm, clen, h, self.eps);

            let lkind = self.layer_kinds[l];
            match lkind {
                Lfm3LayerKind::Conv => {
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
                            [l * LFM3_CONV_STATE_LEN * h..(l + 1) * LFM3_CONV_STATE_LEN * h];
                        for c in 0..h {
                            let sc = &mut layer_state[c * LFM3_CONV_STATE_LEN..(c + 1) * LFM3_CONV_STATE_LEN];
                            let wc = &cw[c * LFM3_CONV_KERNEL..(c + 1) * LFM3_CONV_KERNEL];
                            let b = conv_b.map_or(0.0, |bv| bv[c]);
                            for t in 0..clen {
                                let in_val = bcx[t * 3 * h + 2 * h + c];
                                let mut v = b + in_val * wc[LFM3_CONV_STATE_LEN];
                                for s in 0..LFM3_CONV_STATE_LEN {
                                    v += sc[s] * wc[s];
                                }
                                sc.copy_within(1..LFM3_CONV_STATE_LEN, 0);
                                sc[LFM3_CONV_STATE_LEN - 1] = in_val;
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
                Lfm3LayerKind::SlidingAttn | Lfm3LayerKind::FullAttn => {
                    let q_w = resolve_weight(&self.file, &format!("layers.{l}.self_attn.q_proj.weight"));
                    let k_w = resolve_weight(&self.file, &format!("layers.{l}.self_attn.k_proj.weight"));
                    let v_w = resolve_weight(&self.file, &format!("layers.{l}.self_attn.v_proj.weight"));
                    let g_w = resolve_weight(&self.file, &format!("layers.{l}.self_attn.gate_proj.weight"));
                    let o_w = resolve_weight(&self.file, &format!("layers.{l}.self_attn.o_proj.weight"))
                        .or_else(|| resolve_weight(&self.file, &format!("layers.{l}.self_attn.out_proj.weight")));

                    if let (Some(qw), Some(kw), Some(vw), Some(ow)) = (q_w, k_w, v_w, o_w) {
                        if let Some(gw) = g_w {
                            let mut projs = [
                                GemmProj { out: q_raw, w: qw, bias: None, n: q_dim },
                                GemmProj { out: k_raw, w: kw, bias: None, n: kv_dim },
                                GemmProj { out: v_raw, w: vw, bias: None, n: kv_dim },
                                GemmProj { out: gate_buf, w: gw, bias: None, n: self.num_heads },
                            ];
                            gemm_multi(norm_x, clen, h, &mut projs, pool);
                        } else {
                            let mut projs = [
                                GemmProj { out: q_raw, w: qw, bias: None, n: q_dim },
                                GemmProj { out: k_raw, w: kw, bias: None, n: kv_dim },
                                GemmProj { out: v_raw, w: vw, bias: None, n: kv_dim },
                            ];
                            gemm_multi(norm_x, clen, h, &mut projs, pool);
                            gate_buf.fill(10.0);
                        }

                        let q_norm = resolve_f32(&self.file, &format!("layers.{l}.self_attn.q_norm.weight"))?;
                        let k_norm = resolve_f32(&self.file, &format!("layers.{l}.self_attn.k_norm.weight"))?;
                        let theta = if lkind == Lfm3LayerKind::FullAttn {
                            1_000_000.0
                        } else {
                            10_000.0
                        };
                        let rotary_factor = if lkind == Lfm3LayerKind::FullAttn {
                            0.5
                        } else {
                            1.0
                        };
                        let scale = 1.0 / (self.head_dim as f32).sqrt();

                        for t in 0..clen {
                            let pos = start_pos + t;
                            let qt = &mut q_raw[t * q_dim..(t + 1) * q_dim];
                            let kt = &mut k_raw[t * kv_dim..(t + 1) * kv_dim];
                            let vt = &v_raw[t * kv_dim..(t + 1) * kv_dim];
                            if let Some(qn) = q_norm {
                                rmsnorm_inplace(qt, qn, self.num_heads, self.head_dim, self.eps);
                            }
                            if let Some(kn) = k_norm {
                                rmsnorm_inplace(kt, kn, self.num_kv_heads, self.head_dim, self.eps);
                            }
                            rope_partial(qt, self.num_heads, self.head_dim, pos, theta, rotary_factor);
                            rope_partial(kt, self.num_kv_heads, self.head_dim, pos, theta, rotary_factor);
                            self.kv.write_step(l, pos, kt, vt);
                        }

                        let step_bytes = self.kv.step_bytes;
                        let (k_layer, v_layer) = self.kv.layer_slices(l);
                        for t in 0..clen {
                            let pos = start_pos + t;
                            let kv_total = pos + 1;
                            let (win_start, win_len) = if lkind == Lfm3LayerKind::SlidingAttn
                                && self.sliding_window > 0
                                && kv_total > self.sliding_window
                            {
                                (kv_total - self.sliding_window, self.sliding_window)
                            } else {
                                (0, kv_total)
                            };
                            let k_slice = &k_layer[win_start * step_bytes..];
                            let v_slice = &v_layer[win_start * step_bytes..];
                            let at = &mut attn_out[t * q_dim..(t + 1) * q_dim];
                            gqa_step(
                                at,
                                scores,
                                &q_raw[t * q_dim..(t + 1) * q_dim],
                                k_slice,
                                v_slice,
                                self.kv.dtype,
                                self.num_heads,
                                self.num_kv_heads,
                                self.head_dim,
                                win_len,
                                scale,
                                pool,
                            );

                            let gt = &gate_buf[t * self.num_heads..(t + 1) * self.num_heads];
                            for (hd, &g_val) in gt.iter().enumerate() {
                                let sig = 1.0 / (1.0 + (-g_val).exp());
                                let head_out = &mut at[hd * self.head_dim..(hd + 1) * self.head_dim];
                                for v in head_out.iter_mut() {
                                    *v *= sig;
                                }
                            }
                        }

                        gemm(x_next, attn_out, ow, None, clen, h, q_dim, pool);
                    } else {
                        x_next.fill(0.0);
                    }
                }
            }
            if let Some(post_op) =
                resolve_f32(&self.file, &format!("layers.{l}.post_operator_norm.weight"))?
            {
                rmsnorm_inplace(x_next, post_op, clen, h, self.eps);
            }
            vec_add_inplace(x, x_next);

            let ffn_norm = resolve_f32(&self.file, &format!("layers.{l}.ffn_norm.weight"))?
                .or(resolve_f32(&self.file, &format!("layers.{l}.post_attention_layernorm.weight"))?);
            rmsnorm(norm_x, x, ffn_norm, clen, h, self.eps);

            let w1 = resolve_weight(&self.file, &format!("layers.{l}.mlp.w1.weight"))
                .or_else(|| resolve_weight(&self.file, &format!("layers.{l}.feed_forward.w1.weight")))
                .or_else(|| resolve_weight(&self.file, &format!("layers.{l}.mlp.gate_proj.weight")));
            let w3 = resolve_weight(&self.file, &format!("layers.{l}.mlp.w3.weight"))
                .or_else(|| resolve_weight(&self.file, &format!("layers.{l}.feed_forward.w3.weight")))
                .or_else(|| resolve_weight(&self.file, &format!("layers.{l}.mlp.up_proj.weight")));
            let w2 = resolve_weight(&self.file, &format!("layers.{l}.mlp.w2.weight"))
                .or_else(|| resolve_weight(&self.file, &format!("layers.{l}.feed_forward.w2.weight")))
                .or_else(|| resolve_weight(&self.file, &format!("layers.{l}.mlp.down_proj.weight")));

            if let (Some(w1w), Some(w3w), Some(w2w)) = (w1, w3, w2) {
                gemm_swiglu(gate_ffn, norm_x, w1w, w3w, tmp_up, clen, self.intermediate_dim, h, pool);
                gemm(x_next, gate_ffn, w2w, None, clen, h, self.intermediate_dim, pool);
                if let Some(post_ffn) =
                    resolve_f32(&self.file, &format!("layers.{l}.post_ffn_norm.weight"))?
                {
                    rmsnorm_inplace(x_next, post_ffn, clen, h, self.eps);
                }
                vec_add_inplace(x, x_next);
            }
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

impl Generator for Lfm3Model {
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

impl Architecture for Lfm3Model {
    fn info(&self) -> &'static ArchInfo {
        arch_info(ArchId::Lfm3)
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
