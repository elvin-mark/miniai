use crate::arch::{ArchInfo, Architecture, Generator, arch_info};
use crate::arena::Arena;
use crate::env::env_int;
use crate::error::{Error, Result};
use crate::format::{ArchId, DType};
use crate::kernels::{GemmProj, gemm, gemm_multi, gemm_swiglu, gqa_prefill, gqa_step, rmsnorm};
use crate::model_file::ModelFile;
use crate::models::common::{
    KvCache, dump_logits_if_requested, embedding_lookup, resolve_f32, resolve_weight, rope,
    vec_add_inplace,
};
use crate::processing::tokenizer::TextTokenizer;
use crate::processing::tokenizer::bpe::BpeTokenizer;
use crate::threadpool::ThreadPool;
use std::sync::Arc;

pub struct LlamaModel {
    file: ModelFile,
    pool: Arc<ThreadPool>,
    tok: Option<Arc<dyn TextTokenizer>>,
    kv: KvCache,
    arena: Arena,
    arch_id: ArchId,
    hidden_dim: usize,
    num_layers: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    kv_dim: usize,
    intermediate_dim: usize,
    max_seq_len: usize,
    vocab_size: usize,
    eps: f32,
    rope_theta: f32,
}

impl LlamaModel {
    pub fn load(file: ModelFile, pool: Arc<ThreadPool>) -> Result<Self> {
        let hdr = file.header();
        let arch_id = file.arch();
        let hidden_dim = hdr.hidden_dim.max(1) as usize;
        let num_layers = hdr.num_layers.max(1) as usize;
        let num_heads = hdr.num_heads.max(1) as usize;
        let num_kv_heads = if hdr.num_decoder_heads > 0 {
            hdr.num_decoder_heads as usize
        } else {
            num_heads
        };
        let head_dim = hidden_dim / num_heads;
        let kv_dim = num_kv_heads * head_dim;
        let intermediate_dim = if hdr.intermediate_dim > 0 {
            hdr.intermediate_dim as usize
        } else {
            4 * hidden_dim
        };
        let max_kv_cap = env_int("MINIAI_MAX_SEQ_LEN", 32768, 64, 131072) as usize;
        let max_seq_len = if hdr.max_seq_len <= 0 || (hdr.max_seq_len as usize) > max_kv_cap {
            max_kv_cap
        } else {
            hdr.max_seq_len as usize
        };
        let vocab_size = hdr.vocab_size.max(1) as usize;
        let eps = if hdr.layer_norm_eps > 0.0 {
            hdr.layer_norm_eps
        } else {
            1e-5
        };
        let rope_theta = if hdr.num_decoder_layers > 0 {
            hdr.num_decoder_layers as f32
        } else {
            10000.0
        };

        let tok = file.split_bpe_vocab_and_merges().map(|(v, m)| {
            Arc::new(BpeTokenizer::from_buffers(v, m)) as Arc<dyn TextTokenizer>
        });

        let kv = KvCache::new(DType::F32, num_layers, max_seq_len, kv_dim)?;

        let eff_s = max_seq_len.min(8192);
        let prefill_act = (4 * hidden_dim + 2 * kv_dim + 2 * intermediate_dim + num_heads) * eff_s * 4;
        let arena_bytes = (prefill_act + 64 * 1024 * 1024).max(128 * 1024 * 1024);
        let arena = Arena::new(arena_bytes)?;

        Ok(Self {
            file,
            pool,
            tok,
            kv,
            arena,
            arch_id,
            hidden_dim,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            kv_dim,
            intermediate_dim,
            max_seq_len,
            vocab_size,
            eps,
            rope_theta,
        })
    }
}

impl Architecture for LlamaModel {
    fn info(&self) -> &'static ArchInfo {
        arch_info(self.arch_id)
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

impl LlamaModel {
    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    pub fn prefill_embeddings(
        &mut self,
        embeds: &[f32],
        start_pos: usize,
        logits: &mut [f32],
    ) -> Result<()> {
        let h = self.hidden_dim;
        if h == 0 || embeds.is_empty() || !embeds.len().is_multiple_of(h) {
            return Err(Error::InvalidInput("Invalid embeddings buffer".into()));
        }
        let prompt_len = embeds.len() / h;
        if start_pos + prompt_len > self.max_seq_len {
            return Err(Error::InvalidInput("Prompt exceeds max_seq_len".into()));
        }
        self.run_prefill(None, Some(embeds), prompt_len, start_pos, logits)
    }

    fn run_prefill(
        &mut self,
        tokens: Option<&[u32]>,
        embeds: Option<&[f32]>,
        prompt_len: usize,
        start_pos: usize,
        logits: &mut [f32],
    ) -> Result<()> {
        self.arena.reset();
        let h = self.hidden_dim;
        let kvd = self.kv_dim;
        let inter = self.intermediate_dim;
        let attn_scale = 1.0 / (self.head_dim as f32).sqrt();
        let scores_len = if prompt_len == 1 {
            self.num_heads * (start_pos + 1)
        } else {
            0
        };

        let total_floats = prompt_len * h * 5
            + prompt_len * kvd * 2
            + prompt_len * inter * 2
            + scores_len
            + h;
        let buf = self.arena.alloc_f32(total_floats)?;
        let (x, rest) = buf.split_at_mut(prompt_len * h);
        let (x_next, rest) = rest.split_at_mut(prompt_len * h);
        let (norm_x, rest) = rest.split_at_mut(prompt_len * h);
        let (q, rest) = rest.split_at_mut(prompt_len * h);
        let (attn_out, rest) = rest.split_at_mut(prompt_len * h);
        let (k, rest) = rest.split_at_mut(prompt_len * kvd);
        let (v, rest) = rest.split_at_mut(prompt_len * kvd);
        let (gate, rest) = rest.split_at_mut(prompt_len * inter);
        let (tmp_up, rest) = rest.split_at_mut(prompt_len * inter);
        let (scores, norm_last) = rest.split_at_mut(scores_len);

        let wte = resolve_weight(&self.file, "embed_tokens.weight")
            .or_else(|| resolve_weight(&self.file, "wte.weight"))
            .ok_or_else(|| Error::Format("Missing embed_tokens.weight".into()))?;

        if let Some(toks) = tokens {
            embedding_lookup(x, toks, wte, h);
        } else if let Some(emb) = embeds {
            x.copy_from_slice(emb);
        }

        let pool = Some(self.pool.as_ref());

        for l in 0..self.num_layers {
            let norm1_w = resolve_f32(&self.file, &format!("layers.{l}.input_layernorm.weight"))?
                .or(resolve_f32(&self.file, &format!("h.{l}.ln_1.weight"))?);
            rmsnorm(norm_x, x, norm1_w, prompt_len, h, self.eps);

            let qw = resolve_weight(&self.file, &format!("layers.{l}.self_attn.q_proj.weight"))
                .ok_or_else(|| Error::Format(format!("Missing layers.{l}.self_attn.q_proj.weight")))?;
            let kw = resolve_weight(&self.file, &format!("layers.{l}.self_attn.k_proj.weight"))
                .ok_or_else(|| Error::Format(format!("Missing layers.{l}.self_attn.k_proj.weight")))?;
            let vw = resolve_weight(&self.file, &format!("layers.{l}.self_attn.v_proj.weight"))
                .ok_or_else(|| Error::Format(format!("Missing layers.{l}.self_attn.v_proj.weight")))?;
            let qb = resolve_f32(&self.file, &format!("layers.{l}.self_attn.q_proj.bias"))?;
            let kb = resolve_f32(&self.file, &format!("layers.{l}.self_attn.k_proj.bias"))?;
            let vb = resolve_f32(&self.file, &format!("layers.{l}.self_attn.v_proj.bias"))?;

            let mut projs = [
                GemmProj { out: q, w: qw, bias: qb, n: h },
                GemmProj { out: k, w: kw, bias: kb, n: kvd },
                GemmProj { out: v, w: vw, bias: vb, n: kvd },
            ];
            gemm_multi(norm_x, prompt_len, h, &mut projs, pool);

            let q_norm_w = resolve_f32(&self.file, &format!("layers.{l}.self_attn.q_norm.weight"))?
                .or(resolve_f32(&self.file, &format!("layers.{l}.self_attn.query_layernorm.weight"))?);
            let k_norm_w = resolve_f32(&self.file, &format!("layers.{l}.self_attn.k_norm.weight"))?
                .or(resolve_f32(&self.file, &format!("layers.{l}.self_attn.key_layernorm.weight"))?);

            for i in 0..prompt_len {
                let pos = start_pos + i;
                let qi = &mut q[i * h..(i + 1) * h];
                let ki = &mut k[i * kvd..(i + 1) * kvd];
                let vi = &v[i * kvd..(i + 1) * kvd];

                if q_norm_w.is_some() {
                    let mut tmp = vec![0.0f32; h];
                    tmp.copy_from_slice(qi);
                    rmsnorm(qi, &tmp, q_norm_w, self.num_heads, self.head_dim, self.eps);
                }
                if k_norm_w.is_some() {
                    let mut tmp = vec![0.0f32; kvd];
                    tmp.copy_from_slice(ki);
                    rmsnorm(ki, &tmp, k_norm_w, self.num_kv_heads, self.head_dim, self.eps);
                }

                rope(qi, self.num_heads, self.head_dim, pos, self.rope_theta);
                rope(ki, self.num_kv_heads, self.head_dim, pos, self.rope_theta);

                self.kv.write_step(l, pos, ki, vi);
            }

            let (k_layer, v_layer) = self.kv.layer_slices(l);
            if prompt_len > 1 {
                gqa_prefill(
                    attn_out,
                    q,
                    k_layer,
                    v_layer,
                    self.kv.dtype,
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    prompt_len,
                    start_pos,
                    attn_scale,
                    pool,
                );
            } else {
                gqa_step(
                    attn_out,
                    scores,
                    q,
                    k_layer,
                    v_layer,
                    self.kv.dtype,
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    start_pos + 1,
                    attn_scale,
                    pool,
                );
            }

            let ow = resolve_weight(&self.file, &format!("layers.{l}.self_attn.o_proj.weight"))
                .ok_or_else(|| Error::Format(format!("Missing layers.{l}.self_attn.o_proj.weight")))?;
            gemm(x_next, attn_out, ow, None, prompt_len, h, h, pool);
            vec_add_inplace(x, x_next);

            let norm2_w = resolve_f32(&self.file, &format!("layers.{l}.post_attention_layernorm.weight"))?
                .or(resolve_f32(&self.file, &format!("h.{l}.ln_2.weight"))?);
            rmsnorm(norm_x, x, norm2_w, prompt_len, h, self.eps);

            let gate_w = resolve_weight(&self.file, &format!("layers.{l}.mlp.gate_proj.weight"))
                .ok_or_else(|| Error::Format(format!("Missing layers.{l}.mlp.gate_proj.weight")))?;
            let up_w = resolve_weight(&self.file, &format!("layers.{l}.mlp.up_proj.weight"))
                .ok_or_else(|| Error::Format(format!("Missing layers.{l}.mlp.up_proj.weight")))?;
            gemm_swiglu(gate, norm_x, gate_w, up_w, tmp_up, prompt_len, inter, h, pool);

            let down_w = resolve_weight(&self.file, &format!("layers.{l}.mlp.down_proj.weight"))
                .ok_or_else(|| Error::Format(format!("Missing layers.{l}.mlp.down_proj.weight")))?;
            gemm(x_next, gate, down_w, None, prompt_len, h, inter, pool);
            vec_add_inplace(x, x_next);
        }

        self.kv.current_pos = start_pos + prompt_len;

        let final_norm_w = resolve_f32(&self.file, "norm.weight")?;
        let last_x = &x[(prompt_len - 1) * h..prompt_len * h];
        rmsnorm(norm_last, last_x, final_norm_w, 1, h, self.eps);

        let lm_head = resolve_weight(&self.file, "lm_head.weight").unwrap_or(wte);
        gemm(logits, norm_last, lm_head, None, 1, self.vocab_size, h, pool);
        dump_logits_if_requested(logits);
        Ok(())
    }
}

impl Generator for LlamaModel {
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
        let prompt_len = tokens.len();
        if prompt_len == 0 || start_pos + prompt_len > self.max_seq_len {
            return Err(Error::InvalidInput("Prompt exceeds max_seq_len".into()));
        }
        for &t in tokens {
            if (t as usize) >= self.vocab_size {
                return Err(Error::InvalidInput("Token ID out of range".into()));
            }
        }
        self.run_prefill(Some(tokens), None, prompt_len, start_pos, logits)
    }

    fn step(&mut self, token: u32, pos: usize, logits: &mut [f32]) -> Result<()> {
        self.prefill(&[token], pos, logits)
    }
}
