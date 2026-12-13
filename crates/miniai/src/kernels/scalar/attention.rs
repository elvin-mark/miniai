use crate::format::DType;
use crate::kernels::attention_common::{
    AttentionOps, attention_impl, gqa_prefill_impl, gqa_step_impl,
};
use crate::threadpool::ThreadPool;

struct ScalarAttentionOps;

impl AttentionOps for ScalarAttentionOps {
    #[inline]
    unsafe fn dot_f32(a: *const f32, b: *const f32, len: usize) -> f32 {
        // SAFETY: Caller guarantees valid pointers for `len` floats.
        unsafe {
            let mut dot = 0.0f32;
            for d in 0..len {
                dot += *a.add(d) * *b.add(d);
            }
            dot
        }
    }

    #[inline]
    unsafe fn fmadd_f32(out: *mut f32, src: *const f32, scale: f32, len: usize) {
        // SAFETY: Caller guarantees valid pointers for `len` floats.
        unsafe {
            for d in 0..len {
                *out.add(d) += scale * *src.add(d);
            }
        }
    }

    #[inline]
    unsafe fn scale_f32(out: *mut f32, scale: f32, len: usize) {
        // SAFETY: Caller guarantees valid pointer for `len` floats.
        unsafe {
            for d in 0..len {
                *out.add(d) *= scale;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn attention(
    out: &mut [f32],
    scratch_scores: Option<&mut [f32]>,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch_size: usize,
    num_heads: usize,
    q_len: usize,
    kv_len: usize,
    head_dim: usize,
    scale: f32,
    causal: bool,
    mask: Option<&[f32]>,
    pool: Option<&ThreadPool>,
) {
    // SAFETY: ScalarAttentionOps requires no target-specific CPU features.
    unsafe {
        attention_impl::<ScalarAttentionOps>(
            out,
            scratch_scores,
            q,
            k,
            v,
            batch_size,
            num_heads,
            q_len,
            kv_len,
            head_dim,
            scale,
            causal,
            mask,
            pool,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gqa_step(
    out: &mut [f32],
    scores: &mut [f32],
    q: &[f32],
    k_cache: &[u8],
    v_cache: &[u8],
    kv_dtype: DType,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    kv_len: usize,
    scale: f32,
    pool: Option<&ThreadPool>,
) {
    // SAFETY: ScalarAttentionOps requires no target-specific CPU features.
    unsafe {
        gqa_step_impl::<ScalarAttentionOps>(
            out,
            scores,
            q,
            k_cache,
            v_cache,
            kv_dtype,
            num_heads,
            num_kv_heads,
            head_dim,
            kv_len,
            scale,
            pool,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gqa_prefill(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[u8],
    v_cache: &[u8],
    kv_dtype: DType,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    q_len: usize,
    start_pos: usize,
    scale: f32,
    pool: Option<&ThreadPool>,
) {
    // SAFETY: ScalarAttentionOps requires no target-specific CPU features.
    unsafe {
        gqa_prefill_impl::<ScalarAttentionOps>(
            out,
            q,
            k_cache,
            v_cache,
            kv_dtype,
            num_heads,
            num_kv_heads,
            head_dim,
            q_len,
            start_pos,
            scale,
            pool,
        );
    }
}
