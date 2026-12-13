#![cfg(target_arch = "x86_64")]

use super::norm_act::{exp256_ps, hsum256_ps};
use crate::format::{DType, MINIAI_BLOCK_SIZE};
use crate::kernels::attention_common::{
    AttentionOps, attention_impl, gqa_prefill_impl, gqa_step_impl,
};
use crate::tensor::{BlockQ4_0, BlockQ8_0};
use crate::threadpool::ThreadPool;
use std::arch::x86_64::*;

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_f32_avx2(a: *const f32, b: *const f32, len: usize) -> f32 {
    // SAFETY: Caller guarantees valid pointers for `len` floats and AVX2+FMA support.
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 16 <= len {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.add(i + 8)),
                _mm256_loadu_ps(b.add(i + 8)),
                acc1,
            );
            i += 16;
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        while i + 8 <= len {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
            i += 8;
        }
        let mut sum = hsum256_ps(acc0);
        while i < len {
            sum += *a.add(i) * *b.add(i);
            i += 1;
        }
        sum
    }
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fmadd_f32_avx2(out: *mut f32, src: *const f32, scale: f32, len: usize) {
    // SAFETY: Caller guarantees valid pointers for `len` floats and AVX2+FMA support.
    unsafe {
        let sv = _mm256_set1_ps(scale);
        let mut i = 0;
        while i + 8 <= len {
            let ov = _mm256_loadu_ps(out.add(i));
            let xv = _mm256_loadu_ps(src.add(i));
            _mm256_storeu_ps(out.add(i), _mm256_fmadd_ps(xv, sv, ov));
            i += 8;
        }
        while i < len {
            *out.add(i) += scale * *src.add(i);
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn scale_f32_avx2(out: *mut f32, scale: f32, len: usize) {
    // SAFETY: Caller guarantees valid pointer for `len` floats and AVX2+FMA support.
    unsafe {
        let sv = _mm256_set1_ps(scale);
        let mut i = 0;
        while i + 8 <= len {
            let ov = _mm256_loadu_ps(out.add(i));
            _mm256_storeu_ps(out.add(i), _mm256_mul_ps(ov, sv));
            i += 8;
        }
        while i < len {
            *out.add(i) *= scale;
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_q8_0_f32_avx2(q: *const f32, k_blocks: *const BlockQ8_0, nb: usize) -> f32 {
    // SAFETY: Caller guarantees `nb * 32` floats in `q` and `nb` blocks in `k_blocks`.
    unsafe {
        let mut total = 0.0f32;
        for b in 0..nb {
            let blk = &*k_blocks.add(b);
            let qp = q.add(b * MINIAI_BLOCK_SIZE);
            let bp = blk.qs.as_ptr();
            let mut acc = _mm256_setzero_ps();
            for c in 0..4 {
                let raw8 = _mm_loadl_epi64(bp.add(c * 8).cast::<__m128i>());
                let i32v = _mm256_cvtepi8_epi32(raw8);
                let f32v = _mm256_cvtepi32_ps(i32v);
                let qv = _mm256_loadu_ps(qp.add(c * 8));
                acc = _mm256_fmadd_ps(qv, f32v, acc);
            }
            total += hsum256_ps(acc) * blk.d;
        }
        total
    }
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fmadd_q8_0_avx2(out: *mut f32, v_blocks: *const BlockQ8_0, sc: f32, nb: usize) {
    // SAFETY: Caller guarantees `nb * 32` floats in `out` and `nb` blocks in `v_blocks`.
    unsafe {
        for b in 0..nb {
            let blk = &*v_blocks.add(b);
            let eff = _mm256_set1_ps(sc * blk.d);
            let op = out.add(b * MINIAI_BLOCK_SIZE);
            let bp = blk.qs.as_ptr();
            for c in 0..4 {
                let raw8 = _mm_loadl_epi64(bp.add(c * 8).cast::<__m128i>());
                let i32v = _mm256_cvtepi8_epi32(raw8);
                let f32v = _mm256_cvtepi32_ps(i32v);
                let ov = _mm256_loadu_ps(op.add(c * 8));
                _mm256_storeu_ps(op.add(c * 8), _mm256_fmadd_ps(f32v, eff, ov));
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn unpack_q4_0_i8(blk: &BlockQ4_0) -> __m256i {
    // SAFETY: Caller guarantees AVX2+FMA support and `blk.qs` has 16 bytes.
    unsafe {
        super::gemm::unpack_q4_0_block(blk, _mm256_set1_epi8(0x0F), _mm256_set1_epi8(8))
    }
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_q4_0_f32_avx2(q: *const f32, k_blocks: *const BlockQ4_0, nb: usize) -> f32 {
    // SAFETY: Caller guarantees `nb * 32` floats in `q` and `nb` blocks in `k_blocks`.
    unsafe {
        let mut total = 0.0f32;
        for b in 0..nb {
            let blk = &*k_blocks.add(b);
            let qp = q.add(b * MINIAI_BLOCK_SIZE);
            let v256 = unpack_q4_0_i8(blk);
            let lo128 = _mm256_castsi256_si128(v256);
            let hi128 = _mm256_extracti128_si256::<1>(v256);
            let mut acc = _mm256_setzero_ps();
            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(qp), f0, acc);
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo128)));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(8)), f1, acc);
            let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(16)), f2, acc);
            let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi128)));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(24)), f3, acc);
            total += hsum256_ps(acc) * blk.d;
        }
        total
    }
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fmadd_q4_0_avx2(out: *mut f32, v_blocks: *const BlockQ4_0, sc: f32, nb: usize) {
    // SAFETY: Caller guarantees `nb * 32` floats in `out` and `nb` blocks in `v_blocks`.
    unsafe {
        for b in 0..nb {
            let blk = &*v_blocks.add(b);
            let eff = _mm256_set1_ps(sc * blk.d);
            let op = out.add(b * MINIAI_BLOCK_SIZE);
            let v256 = unpack_q4_0_i8(blk);
            let lo128 = _mm256_castsi256_si128(v256);
            let hi128 = _mm256_extracti128_si256::<1>(v256);

            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128));
            _mm256_storeu_ps(op, _mm256_fmadd_ps(f0, eff, _mm256_loadu_ps(op)));
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo128)));
            _mm256_storeu_ps(
                op.add(8),
                _mm256_fmadd_ps(f1, eff, _mm256_loadu_ps(op.add(8))),
            );
            let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128));
            _mm256_storeu_ps(
                op.add(16),
                _mm256_fmadd_ps(f2, eff, _mm256_loadu_ps(op.add(16))),
            );
            let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi128)));
            _mm256_storeu_ps(
                op.add(24),
                _mm256_fmadd_ps(f3, eff, _mm256_loadu_ps(op.add(24))),
            );
        }
    }
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn softmax_scores_avx2(sh: &mut [f32], max_score: f32) {
    // SAFETY: Caller guarantees AVX2+FMA support.
    unsafe {
        let len = sh.len();
        let ptr = sh.as_mut_ptr();
        let max_v = _mm256_set1_ps(max_score);
        let mut sum_v = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= len {
            let v = _mm256_loadu_ps(ptr.add(i));
            let ev = exp256_ps(_mm256_sub_ps(v, max_v));
            _mm256_storeu_ps(ptr.add(i), ev);
            sum_v = _mm256_add_ps(sum_v, ev);
            i += 8;
        }
        let mut sum = hsum256_ps(sum_v) as f64;
        while i < len {
            let ev = (*ptr.add(i) - max_score).exp();
            *ptr.add(i) = ev;
            sum += ev as f64;
            i += 1;
        }
        let inv_sum = if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 };
        scale_f32_avx2(ptr, inv_sum, len);
    }
}

struct Avx2AttentionOps;

impl AttentionOps for Avx2AttentionOps {
    #[inline]
    unsafe fn dot_f32(a: *const f32, b: *const f32, len: usize) -> f32 {
        // SAFETY: Caller guarantees AVX2+FMA support and valid pointers.
        unsafe { dot_f32_avx2(a, b, len) }
    }
    #[inline]
    unsafe fn fmadd_f32(out: *mut f32, src: *const f32, scale: f32, len: usize) {
        // SAFETY: Caller guarantees AVX2+FMA support and valid pointers.
        unsafe { fmadd_f32_avx2(out, src, scale, len) }
    }
    #[inline]
    unsafe fn scale_f32(out: *mut f32, scale: f32, len: usize) {
        // SAFETY: Caller guarantees AVX2+FMA support and valid pointer.
        unsafe { scale_f32_avx2(out, scale, len) }
    }
    #[inline]
    unsafe fn dot_q8_0_f32(q: *const f32, k_blocks: *const BlockQ8_0, nb: usize) -> f32 {
        // SAFETY: Caller guarantees AVX2+FMA support and valid pointers.
        unsafe { dot_q8_0_f32_avx2(q, k_blocks, nb) }
    }
    #[inline]
    unsafe fn fmadd_q8_0(out: *mut f32, v_blocks: *const BlockQ8_0, sc: f32, nb: usize) {
        // SAFETY: Caller guarantees AVX2+FMA support and valid pointers.
        unsafe { fmadd_q8_0_avx2(out, v_blocks, sc, nb) }
    }
    #[inline]
    unsafe fn dot_q4_0_f32(q: *const f32, k_blocks: *const BlockQ4_0, nb: usize) -> f32 {
        // SAFETY: Caller guarantees AVX2+FMA support and valid pointers.
        unsafe { dot_q4_0_f32_avx2(q, k_blocks, nb) }
    }
    #[inline]
    unsafe fn fmadd_q4_0(out: *mut f32, v_blocks: *const BlockQ4_0, sc: f32, nb: usize) {
        // SAFETY: Caller guarantees AVX2+FMA support and valid pointers.
        unsafe { fmadd_q4_0_avx2(out, v_blocks, sc, nb) }
    }
    #[inline]
    unsafe fn softmax_scores(sh: &mut [f32], max_score: f32) {
        // SAFETY: Caller guarantees AVX2+FMA support.
        unsafe { softmax_scores_avx2(sh, max_score) }
    }
}

/// # Safety
/// Must only be called when AVX2+FMA is supported.
#[target_feature(enable = "avx2,fma")]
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
    // SAFETY: Caller guarantees AVX2+FMA support.
    unsafe {
        attention_impl::<Avx2AttentionOps>(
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
/// Must only be called when AVX2+FMA is supported.
#[target_feature(enable = "avx2,fma")]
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
    // SAFETY: Caller guarantees AVX2+FMA support.
    unsafe {
        gqa_step_impl::<Avx2AttentionOps>(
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
/// Must only be called when AVX2+FMA is supported.
#[target_feature(enable = "avx2,fma")]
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
    // SAFETY: Caller guarantees AVX2+FMA support.
    unsafe {
        gqa_prefill_impl::<Avx2AttentionOps>(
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
