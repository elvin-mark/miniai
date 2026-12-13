#![cfg(target_arch = "x86_64")]

use crate::format::{DType, MINIAI_BLOCK_SIZE};
use crate::kernels::attention_common::{
    AttentionOps, attention_impl, gqa_prefill_impl, gqa_step_impl,
};
use crate::tensor::{BlockQ4_0, BlockQ8_0};
use crate::threadpool::ThreadPool;
use std::arch::x86_64::*;

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn dot_f32_avx512(a: *const f32, b: *const f32, len: usize) -> f32 {
    // SAFETY: Caller guarantees valid pointers for `len` floats and AVX-512F support.
    unsafe {
        let mut acc = _mm512_setzero_ps();
        let mut i = 0;
        while i + 16 <= len {
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(i)), _mm512_loadu_ps(b.add(i)), acc);
            i += 16;
        }
        let mut sum = _mm512_reduce_add_ps(acc);
        while i < len {
            sum += *a.add(i) * *b.add(i);
            i += 1;
        }
        sum
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn fmadd_f32_avx512(out: *mut f32, src: *const f32, scale: f32, len: usize) {
    // SAFETY: Caller guarantees valid pointers for `len` floats and AVX-512F support.
    unsafe {
        let sv = _mm512_set1_ps(scale);
        let mut i = 0;
        while i + 16 <= len {
            let ov = _mm512_loadu_ps(out.add(i));
            let xv = _mm512_loadu_ps(src.add(i));
            _mm512_storeu_ps(out.add(i), _mm512_fmadd_ps(xv, sv, ov));
            i += 16;
        }
        while i < len {
            *out.add(i) += scale * *src.add(i);
            i += 1;
        }
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn scale_f32_avx512(out: *mut f32, scale: f32, len: usize) {
    // SAFETY: Caller guarantees valid pointer for `len` floats and AVX-512F support.
    unsafe {
        let sv = _mm512_set1_ps(scale);
        let mut i = 0;
        while i + 16 <= len {
            let ov = _mm512_loadu_ps(out.add(i));
            _mm512_storeu_ps(out.add(i), _mm512_mul_ps(ov, sv));
            i += 16;
        }
        while i < len {
            *out.add(i) *= scale;
            i += 1;
        }
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn dot_q8_0_f32_avx512(q: *const f32, k_blocks: *const BlockQ8_0, nb: usize) -> f32 {
    // SAFETY: Caller guarantees `nb * 32` floats in `q` and `nb` blocks in `k_blocks`.
    unsafe {
        let mut total = 0.0f32;
        for b in 0..nb {
            let blk = &*k_blocks.add(b);
            let qp = q.add(b * MINIAI_BLOCK_SIZE);
            let mut acc = _mm512_setzero_ps();
            for c in 0..2 {
                let raw16 = _mm_loadu_si128(blk.qs.as_ptr().add(c * 16).cast::<__m128i>());
                let f32v = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(raw16));
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(qp.add(c * 16)), f32v, acc);
            }
            total += _mm512_reduce_add_ps(acc) * blk.d;
        }
        total
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn fmadd_q8_0_avx512(out: *mut f32, v_blocks: *const BlockQ8_0, sc: f32, nb: usize) {
    // SAFETY: Caller guarantees `nb * 32` floats in `out` and `nb` blocks in `v_blocks`.
    unsafe {
        for b in 0..nb {
            let blk = &*v_blocks.add(b);
            let eff = _mm512_set1_ps(sc * blk.d);
            let op = out.add(b * MINIAI_BLOCK_SIZE);
            for c in 0..2 {
                let raw16 = _mm_loadu_si128(blk.qs.as_ptr().add(c * 16).cast::<__m128i>());
                let f32v = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(raw16));
                let ov = _mm512_loadu_ps(op.add(c * 16));
                _mm512_storeu_ps(op.add(c * 16), _mm512_fmadd_ps(f32v, eff, ov));
            }
        }
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn dot_q4_0_f32_avx512(q: *const f32, k_blocks: *const BlockQ4_0, nb: usize) -> f32 {
    // SAFETY: Caller guarantees `nb * 32` floats in `q` and `nb` blocks in `k_blocks`.
    unsafe {
        let mask = _mm_set1_epi8(0x0F);
        let offset = _mm_set1_epi8(8);
        let mut total = 0.0f32;
        for b in 0..nb {
            let blk = &*k_blocks.add(b);
            let qp = q.add(b * MINIAI_BLOCK_SIZE);
            let raw = _mm_loadu_si128(blk.qs.as_ptr().cast::<__m128i>());
            let lo = _mm_sub_epi8(_mm_and_si128(raw, mask), offset);
            let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask), offset);
            let f_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo));
            let f_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi));
            let mut acc = _mm512_mul_ps(_mm512_loadu_ps(qp), f_lo);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(qp.add(16)), f_hi, acc);
            total += _mm512_reduce_add_ps(acc) * blk.d;
        }
        total
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn fmadd_q4_0_avx512(out: *mut f32, v_blocks: *const BlockQ4_0, sc: f32, nb: usize) {
    // SAFETY: Caller guarantees `nb * 32` floats in `out` and `nb` blocks in `v_blocks`.
    unsafe {
        let mask = _mm_set1_epi8(0x0F);
        let offset = _mm_set1_epi8(8);
        for b in 0..nb {
            let blk = &*v_blocks.add(b);
            let eff = _mm512_set1_ps(sc * blk.d);
            let op = out.add(b * MINIAI_BLOCK_SIZE);
            let raw = _mm_loadu_si128(blk.qs.as_ptr().cast::<__m128i>());
            let lo = _mm_sub_epi8(_mm_and_si128(raw, mask), offset);
            let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask), offset);
            let f_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo));
            let f_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi));
            _mm512_storeu_ps(op, _mm512_fmadd_ps(f_lo, eff, _mm512_loadu_ps(op)));
            _mm512_storeu_ps(
                op.add(16),
                _mm512_fmadd_ps(f_hi, eff, _mm512_loadu_ps(op.add(16))),
            );
        }
    }
}

struct Avx512AttentionOps;

impl AttentionOps for Avx512AttentionOps {
    #[inline]
    unsafe fn dot_f32(a: *const f32, b: *const f32, len: usize) -> f32 {
        // SAFETY: Caller guarantees AVX-512F support and valid pointers.
        unsafe { dot_f32_avx512(a, b, len) }
    }
    #[inline]
    unsafe fn fmadd_f32(out: *mut f32, src: *const f32, scale: f32, len: usize) {
        // SAFETY: Caller guarantees AVX-512F support and valid pointers.
        unsafe { fmadd_f32_avx512(out, src, scale, len) }
    }
    #[inline]
    unsafe fn scale_f32(out: *mut f32, scale: f32, len: usize) {
        // SAFETY: Caller guarantees AVX-512F support and valid pointer.
        unsafe { scale_f32_avx512(out, scale, len) }
    }
    #[inline]
    unsafe fn dot_q8_0_f32(q: *const f32, k_blocks: *const BlockQ8_0, nb: usize) -> f32 {
        // SAFETY: Caller guarantees AVX-512F support and valid pointers.
        unsafe { dot_q8_0_f32_avx512(q, k_blocks, nb) }
    }
    #[inline]
    unsafe fn fmadd_q8_0(out: *mut f32, v_blocks: *const BlockQ8_0, sc: f32, nb: usize) {
        // SAFETY: Caller guarantees AVX-512F support and valid pointers.
        unsafe { fmadd_q8_0_avx512(out, v_blocks, sc, nb) }
    }
    #[inline]
    unsafe fn dot_q4_0_f32(q: *const f32, k_blocks: *const BlockQ4_0, nb: usize) -> f32 {
        // SAFETY: Caller guarantees AVX-512F support and valid pointers.
        unsafe { dot_q4_0_f32_avx512(q, k_blocks, nb) }
    }
    #[inline]
    unsafe fn fmadd_q4_0(out: *mut f32, v_blocks: *const BlockQ4_0, sc: f32, nb: usize) {
        // SAFETY: Caller guarantees AVX-512F support and valid pointers.
        unsafe { fmadd_q4_0_avx512(out, v_blocks, sc, nb) }
    }
}

/// # Safety
/// Must only be called when AVX-512F is supported.
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn attention(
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
    // SAFETY: Caller guarantees AVX-512F support.
    unsafe {
        attention_impl::<Avx512AttentionOps>(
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

/// # Safety
/// Must only be called when AVX-512F is supported.
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gqa_step(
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
    // SAFETY: Caller guarantees AVX-512F support.
    unsafe {
        gqa_step_impl::<Avx512AttentionOps>(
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

/// # Safety
/// Must only be called when AVX-512F is supported.
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gqa_prefill(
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
    // SAFETY: Caller guarantees AVX-512F support.
    unsafe {
        gqa_prefill_impl::<Avx512AttentionOps>(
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
