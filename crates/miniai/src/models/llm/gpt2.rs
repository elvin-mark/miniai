use crate::arch::{ArchInfo, Architecture, Generator, arch_info};
use crate::arena::Arena;
use crate::error::{Error, Result};
use crate::format::{ArchId, DType};
use crate::kernels::{gelu, gqa_step, gemm, layernorm};
use crate::model_file::ModelFile;
use crate::models::common::{
    KvCache, dump_logits_if_requested, embedding_lookup, resolve_f32, resolve_weight, vec_add_inplace,
};
use crate::processing::tokenizer::TextTokenizer;
use crate::processing::tokenizer::bpe::BpeTokenizer;
use crate::threadpool::ThreadPool;
use std::sync::Arc;

pub struct Gpt2Model {
    file: ModelFile,
    pool: Arc<ThreadPool>,
    tok: Option<Arc<dyn TextTokenizer>>,
    kv: KvCache,
    arena: Arena,
    hidden_dim: usize,
    num_layers: usize,
    num_heads: usize,
    head_dim: usize,
    intermediate_dim: usize,
    max_seq_len: usize,
    vocab_size: usize,
    eps: f32,
}

impl Gpt2Model {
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
        let max_seq_len = hdr.max_seq_len.max(64) as usize;
        let vocab_size = hdr.vocab_size.max(1) as usize;
        let eps = if hdr.layer_norm_eps > 0.0 {
            hdr.layer_norm_eps
        } else {
            1e-5
        };

        let tok = file.split_bpe_vocab_and_merges().map(|(v, m)| {
            Arc::new(BpeTokenizer::from_buffers(v, m)) as Arc<dyn TextTokenizer>
        });

        let kv = KvCache::new(DType::F32, num_layers, max_seq_len, hidden_dim)?;
        let arena_bytes = 64 * 1024 * 1024;
        let arena = Arena::new(arena_bytes)?;

        Ok(Self {
            file,
            pool,
            tok,
            kv,
            arena,
            hidden_dim,
            num_layers,
            num_heads,
            head_dim,
            intermediate_dim,
            max_seq_len,
            vocab_size,
            eps,
        })
    }
}

impl Architecture for Gpt2Model {
    fn info(&self) -> &'static ArchInfo {
        arch_info(ArchId::Gpt2)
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
        if let Ok(kv) = KvCache::new(dtype, self.num_layers, self.max_seq_len, self.hidden_dim) {
            self.kv = kv;
        }
    }

    fn kv_dtype(&self) -> DType {
        self.kv.dtype
    }
}

impl Generator for Gpt2Model {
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

        self.arena.reset();
        let h = self.hidden_dim;
        let inter = self.intermediate_dim;
        let attn_scale = 1.0 / (self.head_dim as f32).sqrt();

        // Allocate scratch slices from arena? Since Arena::alloc_f32 borrows &mut self,
        // we allocate a single flat f32 slice or use split_at_mut!
        let total_floats = prompt_len * h * 5
            + prompt_len * 3 * h
            + prompt_len * inter
            + self.num_heads * (start_pos + prompt_len)
            + h;
        let buf = self.arena.alloc_f32(total_floats)?;
        let (x, rest) = buf.split_at_mut(prompt_len * h);
        let (x_next, rest) = rest.split_at_mut(prompt_len * h);
        let (ln_x, rest) = rest.split_at_mut(prompt_len * h);
        let (pos_emb, rest) = rest.split_at_mut(prompt_len * h);
        let (attn_out, rest) = rest.split_at_mut(prompt_len * h);
        let (qkv, rest) = rest.split_at_mut(prompt_len * 3 * h);
        let (mlp_act, rest) = rest.split_at_mut(prompt_len * inter);
        let (scores, norm_last) = rest.split_at_mut(self.num_heads * (start_pos + prompt_len));

        let wte = resolve_weight(&self.file, "wte.weight")
            .ok_or_else(|| Error::Format("Missing wte.weight".into()))?;
        let wpe = resolve_weight(&self.file, "wpe.weight")
            .ok_or_else(|| Error::Format("Missing wpe.weight".into()))?;

        embedding_lookup(x, tokens, wte, h);
        let pos_ids: Vec<u32> = (start_pos..start_pos + prompt_len).map(|p| p as u32).collect();
        embedding_lookup(pos_emb, &pos_ids, wpe, h);
        vec_add_inplace(x, pos_emb);

        let pool = Some(self.pool.as_ref());

        for l in 0..self.num_layers {
            let ln1_w = resolve_f32(&self.file, &format!("h.{l}.ln_1.weight"))?;
            let ln1_b = resolve_f32(&self.file, &format!("h.{l}.ln_1.bias"))?;
            layernorm(ln_x, x, ln1_w, ln1_b, prompt_len, h, self.eps);

            let qkv_w = resolve_weight(&self.file, &format!("h.{l}.attn.c_attn.weight"))
                .ok_or_else(|| Error::Format(format!("Missing h.{l}.attn.c_attn.weight")))?;
            let qkv_b = resolve_f32(&self.file, &format!("h.{l}.attn.c_attn.bias"))?;
            gemm(qkv, ln_x, qkv_w, qkv_b, prompt_len, 3 * h, h, pool);

            for i in 0..prompt_len {
                let row = &qkv[i * 3 * h..(i + 1) * 3 * h];
                self.kv
                    .write_step(l, start_pos + i, &row[h..2 * h], &row[2 * h..3 * h]);
            }

            let (k_layer, v_layer) = self.kv.layer_slices(l);
            for i in 0..prompt_len {
                let kv_len = start_pos + i + 1;
                let q_i = &qkv[i * 3 * h..i * 3 * h + h];
                let out_i = &mut attn_out[i * h..(i + 1) * h];
                gqa_step(
                    out_i,
                    scores,
                    q_i,
                    k_layer,
                    v_layer,
                    self.kv.dtype,
                    self.num_heads,
                    self.num_heads,
                    self.head_dim,
                    kv_len,
                    attn_scale,
                    pool,
                );
            }

            let cproj_w = resolve_weight(&self.file, &format!("h.{l}.attn.c_proj.weight"))
                .ok_or_else(|| Error::Format(format!("Missing h.{l}.attn.c_proj.weight")))?;
            let cproj_b = resolve_f32(&self.file, &format!("h.{l}.attn.c_proj.bias"))?;
            gemm(x_next, attn_out, cproj_w, cproj_b, prompt_len, h, h, pool);
            vec_add_inplace(x, x_next);

            let ln2_w = resolve_f32(&self.file, &format!("h.{l}.ln_2.weight"))?;
            let ln2_b = resolve_f32(&self.file, &format!("h.{l}.ln_2.bias"))?;
            layernorm(ln_x, x, ln2_w, ln2_b, prompt_len, h, self.eps);

            let cfc_w = resolve_weight(&self.file, &format!("h.{l}.mlp.c_fc.weight"))
                .ok_or_else(|| Error::Format(format!("Missing h.{l}.mlp.c_fc.weight")))?;
            let cfc_b = resolve_f32(&self.file, &format!("h.{l}.mlp.c_fc.bias"))?;
            gemm(mlp_act, ln_x, cfc_w, cfc_b, prompt_len, inter, h, pool);
            gelu(mlp_act);

            let mlp_proj_w = resolve_weight(&self.file, &format!("h.{l}.mlp.c_proj.weight"))
                .ok_or_else(|| Error::Format(format!("Missing h.{l}.mlp.c_proj.weight")))?;
            let mlp_proj_b = resolve_f32(&self.file, &format!("h.{l}.mlp.c_proj.bias"))?;
            gemm(x_next, mlp_act, mlp_proj_w, mlp_proj_b, prompt_len, h, inter, pool);
            vec_add_inplace(x, x_next);
        }

        self.kv.current_pos = start_pos + prompt_len;

        let lnf_w = resolve_f32(&self.file, "ln_f.weight")?;
        let lnf_b = resolve_f32(&self.file, "ln_f.bias")?;
        let last_x = &x[(prompt_len - 1) * h..prompt_len * h];
        layernorm(norm_last, last_x, lnf_w, lnf_b, 1, h, self.eps);

        let lm_head = resolve_weight(&self.file, "lm_head.weight").unwrap_or(wte);
        gemm(logits, norm_last, lm_head, None, 1, self.vocab_size, h, pool);
        dump_logits_if_requested(logits);
        Ok(())
    }

    fn step(&mut self, token: u32, pos: usize, logits: &mut [f32]) -> Result<()> {
        self.prefill(&[token], pos, logits)
    }
}
