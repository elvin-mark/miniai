#![cfg(target_arch = "x86_64")]

use crate::format::MINIAI_BLOCK_SIZE;
use crate::tensor::{BlockQ4_0, BlockQ8_0};
use std::arch::x86_64::*;
use std::ops::Range;

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn hsum512_ps(v: __m512) -> f32 {
    _mm512_reduce_add_ps(v)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
#[inline]
unsafe fn quantize_row_q8_0_avx512(src: *const f32, dst: *mut BlockQ8_0, k: usize) {
    // Delegate to scalar/avx2 block quantizer; K is small compared to N*K
    let nb = k / MINIAI_BLOCK_SIZE;
    // SAFETY: Caller guarantees `src` has `k` floats and `dst` has `nb` blocks.
    unsafe {
        crate::kernels::quant::quantize_row_q8_0(
            std::slice::from_raw_parts(src, k),
            std::slice::from_raw_parts_mut(dst, nb),
        );
    }
}

/// # Safety
/// Must only be called when AVX-512F is supported.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub unsafe fn gemm_f32_n_range(
    c: *mut f32,
    a: *const f32,
    b: *const f32,
    bias: *const f32,
    m: usize,
    n_stride: usize,
    n_range: Range<usize>,
    k: usize,
) {
    // SAFETY: Caller guarantees valid pointers and AVX-512 support.
    unsafe {
        for row in 0..m {
            let a_row = a.add(row * k);
            let c_row = c.add(row * n_stride);
            let mut n = n_range.start;

            while n + 4 <= n_range.end {
                let b0 = b.add(n * k);
                let b1 = b.add((n + 1) * k);
                let b2 = b.add((n + 2) * k);
                let b3 = b.add((n + 3) * k);

                let mut acc0 = _mm512_setzero_ps();
                let mut acc1 = _mm512_setzero_ps();
                let mut acc2 = _mm512_setzero_ps();
                let mut acc3 = _mm512_setzero_ps();

                let mut i = 0;
                while i + 16 <= k {
                    let av = _mm512_loadu_ps(a_row.add(i));
                    acc0 = _mm512_fmadd_ps(av, _mm512_loadu_ps(b0.add(i)), acc0);
                    acc1 = _mm512_fmadd_ps(av, _mm512_loadu_ps(b1.add(i)), acc1);
                    acc2 = _mm512_fmadd_ps(av, _mm512_loadu_ps(b2.add(i)), acc2);
                    acc3 = _mm512_fmadd_ps(av, _mm512_loadu_ps(b3.add(i)), acc3);
                    i += 16;
                }

                let mut s0 = hsum512_ps(acc0);
                let mut s1 = hsum512_ps(acc1);
                let mut s2 = hsum512_ps(acc2);
                let mut s3 = hsum512_ps(acc3);

                while i < k {
                    let av = *a_row.add(i);
                    s0 += av * *b0.add(i);
                    s1 += av * *b1.add(i);
                    s2 += av * *b2.add(i);
                    s3 += av * *b3.add(i);
                    i += 1;
                }

                let sums = [s0, s1, s2, s3];
                for (j, &s) in sums.iter().enumerate() {
                    let bv = if bias.is_null() { 0.0 } else { *bias.add(n + j) };
                    *c_row.add(n + j) = s + bv;
                }
                n += 4;
            }

            while n < n_range.end {
                let b0 = b.add(n * k);
                let mut acc0 = _mm512_setzero_ps();
                let mut i = 0;
                while i + 16 <= k {
                    let av = _mm512_loadu_ps(a_row.add(i));
                    acc0 = _mm512_fmadd_ps(av, _mm512_loadu_ps(b0.add(i)), acc0);
                    i += 16;
                }
                let mut s0 = hsum512_ps(acc0);
                while i < k {
                    s0 += *a_row.add(i) * *b0.add(i);
                    i += 1;
                }
                let bv = if bias.is_null() { 0.0 } else { *bias.add(n) };
                *c_row.add(n) = s0 + bv;
                n += 1;
            }
        }
    }
}

/// # Safety
/// Must only be called when AVX-512F/BW/DQ/VL is supported; `k % 32 == 0`.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub unsafe fn gemm_q8_0_n_range(
    c: *mut f32,
    a: *const f32,
    b: *const u8,
    bias: *const f32,
    m: usize,
    n_stride: usize,
    n_range: Range<usize>,
    k: usize,
) {
    let nb = k / MINIAI_BLOCK_SIZE;
    let b_blocks = b.cast::<BlockQ8_0>();
    let ones = _mm256_set1_epi16(1);

    let mut stack_qa = [BlockQ8_0 { d: 0.0, qs: [0; 32] }; 512];
    let mut heap_qa = Vec::new();
    let qa_ptr = if nb <= stack_qa.len() {
        stack_qa.as_mut_ptr()
    } else {
        heap_qa.resize(nb, BlockQ8_0 { d: 0.0, qs: [0; 32] });
        heap_qa.as_mut_ptr()
    };

    // SAFETY: Caller guarantees valid pointers and AVX-512 support.
    unsafe {
        for row in 0..m {
            quantize_row_q8_0_avx512(a.add(row * k), qa_ptr, k);
            let c_row = c.add(row * n_stride);
            for n in n_range.clone() {
                let b0 = b_blocks.add(n * nb);
                let mut acc = _mm256_setzero_ps();
                for blk in 0..nb {
                    let qa_b = &*qa_ptr.add(blk);
                    let qa = _mm256_loadu_si256(qa_b.qs.as_ptr().cast::<__m256i>());
                    let qb = &*b0.add(blk);
                    let vb = _mm256_loadu_si256(qb.qs.as_ptr().cast::<__m256i>());
                    let ab = _mm256_abs_epi8(vb);
                    let sa = _mm256_sign_epi8(qa, vb);
                    let d16 = _mm256_maddubs_epi16(ab, sa);
                    let d32 = _mm256_madd_epi16(ones, d16);
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), _mm256_set1_ps(qa_b.d * qb.d), acc);
                }
                let vlow = _mm256_castps256_ps128(acc);
                let vhigh = _mm256_extractf128_ps::<1>(acc);
                let mut sum = _mm_add_ps(vlow, vhigh);
                sum = _mm_add_ps(sum, _mm_movehdup_ps(sum));
                sum = _mm_add_ss(sum, _mm_movehl_ps(sum, sum));
                let bv = if bias.is_null() { 0.0 } else { *bias.add(n) };
                *c_row.add(n) = _mm_cvtss_f32(sum) + bv;
            }
        }
    }
}

/// # Safety
/// Must only be called when AVX-512F/BW/DQ/VL is supported; `k % 32 == 0`.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub unsafe fn gemm_q4_0_n_range(
    c: *mut f32,
    a: *const f32,
    b: *const u8,
    bias: *const f32,
    m: usize,
    n_stride: usize,
    n_range: Range<usize>,
    k: usize,
) {
    let nb = k / MINIAI_BLOCK_SIZE;
    let b_blocks = b.cast::<BlockQ4_0>();
    let ones = _mm256_set1_epi16(1);
    let mask256 = _mm256_set1_epi8(0x0F);
    let offset256 = _mm256_set1_epi8(8);

    let mut stack_qa = [BlockQ8_0 { d: 0.0, qs: [0; 32] }; 512];
    let mut heap_qa = Vec::new();
    let qa_ptr = if nb <= stack_qa.len() {
        stack_qa.as_mut_ptr()
    } else {
        heap_qa.resize(nb, BlockQ8_0 { d: 0.0, qs: [0; 32] });
        heap_qa.as_mut_ptr()
    };

    // SAFETY: Caller guarantees valid pointers and AVX-512 support.
    unsafe {
        for row in 0..m {
            quantize_row_q8_0_avx512(a.add(row * k), qa_ptr, k);
            let c_row = c.add(row * n_stride);
            for n in n_range.clone() {
                let b0 = b_blocks.add(n * nb);
                let mut acc = _mm256_setzero_ps();
                for blk in 0..nb {
                    let qa_b = &*qa_ptr.add(blk);
                    let qa = _mm256_loadu_si256(qa_b.qs.as_ptr().cast::<__m256i>());
                    let qb = &*b0.add(blk);
                    let raw = _mm_loadu_si128(qb.qs.as_ptr().cast::<__m128i>());
                    let r256 = _mm256_set_m128i(_mm_srli_epi16::<4>(raw), raw);
                    let vb = _mm256_sub_epi8(_mm256_and_si256(r256, mask256), offset256);
                    let ab = _mm256_abs_epi8(vb);
                    let sa = _mm256_sign_epi8(qa, vb);
                    let d16 = _mm256_maddubs_epi16(ab, sa);
                    let d32 = _mm256_madd_epi16(ones, d16);
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d32), _mm256_set1_ps(qa_b.d * qb.d), acc);
                }
                let vlow = _mm256_castps256_ps128(acc);
                let vhigh = _mm256_extractf128_ps::<1>(acc);
                let mut sum = _mm_add_ps(vlow, vhigh);
                sum = _mm_add_ps(sum, _mm_movehdup_ps(sum));
                sum = _mm_add_ss(sum, _mm_movehl_ps(sum, sum));
                let bv = if bias.is_null() { 0.0 } else { *bias.add(n) };
                *c_row.add(n) = _mm_cvtss_f32(sum) + bv;
            }
        }
    }
}
