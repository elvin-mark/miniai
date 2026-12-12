#![cfg(target_arch = "x86_64")]

use crate::format::MINIAI_BLOCK_SIZE;
use crate::tensor::{BlockQ4_0, BlockQ8_0};
use std::arch::x86_64::*;
use std::ops::Range;

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let vlow = _mm256_castps256_ps128(v);
    let vhigh = _mm256_extractf128_ps::<1>(v);
    let mut sum = _mm_add_ps(vlow, vhigh);
    let shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    let shuf2 = _mm_movehl_ps(sum, sum);
    sum = _mm_add_ss(sum, shuf2);
    _mm_cvtss_f32(sum)
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hmax256_ps(v: __m256) -> f32 {
    let vlow = _mm256_castps256_ps128(v);
    let vhigh = _mm256_extractf128_ps::<1>(v);
    let mut vmax = _mm_max_ps(vlow, vhigh);
    let shuf = _mm_movehl_ps(vmax, vmax);
    vmax = _mm_max_ps(vmax, shuf);
    let shuf2 = _mm_shuffle_ps::<1>(vmax, vmax);
    vmax = _mm_max_ss(vmax, shuf2);
    _mm_cvtss_f32(vmax)
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn quantize_row_q8_0_avx2(src: *const f32, dst: *mut BlockQ8_0, k: usize) {
    let nb = k / MINIAI_BLOCK_SIZE;
    let sign_mask = _mm256_set1_ps(-0.0);
    let perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    // SAFETY: Caller ensures `src` has `k` floats and `dst` has `nb` blocks.
    unsafe {
        for b in 0..nb {
            let x = src.add(b * MINIAI_BLOCK_SIZE);
            let x0 = _mm256_loadu_ps(x);
            let x1 = _mm256_loadu_ps(x.add(8));
            let x2 = _mm256_loadu_ps(x.add(16));
            let x3 = _mm256_loadu_ps(x.add(24));

            let v0 = _mm256_andnot_ps(sign_mask, x0);
            let v1 = _mm256_andnot_ps(sign_mask, x1);
            let v2 = _mm256_andnot_ps(sign_mask, x2);
            let v3 = _mm256_andnot_ps(sign_mask, x3);
            let m0 = _mm256_max_ps(v0, v1);
            let m1 = _mm256_max_ps(v2, v3);
            let amax = hmax256_ps(_mm256_max_ps(m0, m1));

            let d = if amax > 1e-30 { amax / 127.0 } else { 0.0 };
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let blk = &mut *dst.add(b);
            blk.d = d;

            let vid = _mm256_set1_ps(id);
            let q0 = _mm256_cvtps_epi32(_mm256_mul_ps(x0, vid));
            let q1 = _mm256_cvtps_epi32(_mm256_mul_ps(x1, vid));
            let q2 = _mm256_cvtps_epi32(_mm256_mul_ps(x2, vid));
            let q3 = _mm256_cvtps_epi32(_mm256_mul_ps(x3, vid));

            let s01 = _mm256_packs_epi32(q0, q1);
            let s23 = _mm256_packs_epi32(q2, q3);
            let mut b0 = _mm256_packs_epi16(s01, s23);
            b0 = _mm256_permutevar8x32_epi32(b0, perm_idx);
            _mm256_storeu_si256(blk.qs.as_mut_ptr().cast::<__m256i>(), b0);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_avx2_pair_vec(qb: __m256i, qa: __m256i, ones: __m256i) -> __m256i {
    let ab = _mm256_abs_epi8(qb);
    let sa = _mm256_sign_epi8(qa, qb);
    let dot16 = _mm256_maddubs_epi16(ab, sa);
    _mm256_madd_epi16(ones, dot16)
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_avx2_pair_vec_preabs(qb: __m256i, qa: __m256i, ax: __m256i, ones: __m256i) -> __m256i {
    let sq = _mm256_sign_epi8(qb, qa);
    let dot16 = _mm256_maddubs_epi16(ax, sq);
    _mm256_madd_epi16(ones, dot16)
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn unpack_q4_0_block(b: &BlockQ4_0, mask256: __m256i, offset256: __m256i) -> __m256i {
    // SAFETY: `b.qs` has 16 bytes.
    let raw = unsafe { _mm_loadu_si128(b.qs.as_ptr().cast::<__m128i>()) };
    let hi = _mm_srli_epi16::<4>(raw);
    let r256 = _mm256_set_m128i(hi, raw);
    _mm256_sub_epi8(_mm256_and_si256(r256, mask256), offset256)
}

/// # Safety
/// Must only be called when AVX2+FMA is supported; pointers must be valid for the given shapes.
#[target_feature(enable = "avx2,fma")]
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
    // SAFETY: Caller guarantees valid pointers and AVX2+FMA support.
    unsafe {
        for row in 0..m {
            let a_row = a.add(row * k);
            let c_row = c.add(row * n_stride);
            let mut n = n_range.start;

            while n + 8 <= n_range.end {
                let b0 = b.add(n * k);
                let b1 = b.add((n + 1) * k);
                let b2 = b.add((n + 2) * k);
                let b3 = b.add((n + 3) * k);
                let b4 = b.add((n + 4) * k);
                let b5 = b.add((n + 5) * k);
                let b6 = b.add((n + 6) * k);
                let b7 = b.add((n + 7) * k);

                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();
                let mut acc4 = _mm256_setzero_ps();
                let mut acc5 = _mm256_setzero_ps();
                let mut acc6 = _mm256_setzero_ps();
                let mut acc7 = _mm256_setzero_ps();

                let mut i = 0;
                while i + 8 <= k {
                    let av = _mm256_loadu_ps(a_row.add(i));
                    acc0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b0.add(i)), acc0);
                    acc1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b1.add(i)), acc1);
                    acc2 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b2.add(i)), acc2);
                    acc3 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b3.add(i)), acc3);
                    acc4 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b4.add(i)), acc4);
                    acc5 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b5.add(i)), acc5);
                    acc6 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b6.add(i)), acc6);
                    acc7 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b7.add(i)), acc7);
                    i += 8;
                }

                let mut s0 = hsum256_ps(acc0);
                let mut s1 = hsum256_ps(acc1);
                let mut s2 = hsum256_ps(acc2);
                let mut s3 = hsum256_ps(acc3);
                let mut s4 = hsum256_ps(acc4);
                let mut s5 = hsum256_ps(acc5);
                let mut s6 = hsum256_ps(acc6);
                let mut s7 = hsum256_ps(acc7);

                while i < k {
                    let av = *a_row.add(i);
                    s0 += av * *b0.add(i);
                    s1 += av * *b1.add(i);
                    s2 += av * *b2.add(i);
                    s3 += av * *b3.add(i);
                    s4 += av * *b4.add(i);
                    s5 += av * *b5.add(i);
                    s6 += av * *b6.add(i);
                    s7 += av * *b7.add(i);
                    i += 1;
                }

                let sums = [s0, s1, s2, s3, s4, s5, s6, s7];
                for (j, &s) in sums.iter().enumerate() {
                    let bv = if bias.is_null() { 0.0 } else { *bias.add(n + j) };
                    *c_row.add(n + j) = s + bv;
                }
                n += 8;
            }

            while n + 4 <= n_range.end {
                let b0 = b.add(n * k);
                let b1 = b.add((n + 1) * k);
                let b2 = b.add((n + 2) * k);
                let b3 = b.add((n + 3) * k);

                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();

                let mut i = 0;
                while i + 8 <= k {
                    let av = _mm256_loadu_ps(a_row.add(i));
                    acc0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b0.add(i)), acc0);
                    acc1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b1.add(i)), acc1);
                    acc2 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b2.add(i)), acc2);
                    acc3 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b3.add(i)), acc3);
                    i += 8;
                }

                let mut s0 = hsum256_ps(acc0);
                let mut s1 = hsum256_ps(acc1);
                let mut s2 = hsum256_ps(acc2);
                let mut s3 = hsum256_ps(acc3);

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
                let mut acc0 = _mm256_setzero_ps();
                let mut i = 0;
                while i + 8 <= k {
                    let av = _mm256_loadu_ps(a_row.add(i));
                    acc0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b0.add(i)), acc0);
                    i += 8;
                }
                let mut s0 = hsum256_ps(acc0);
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
/// Must only be called when AVX2+FMA is supported; `k % 32 == 0`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn quantize_row_q8_0(src: *const f32, dst: *mut BlockQ8_0, k: usize) {
    // SAFETY: Caller guarantees valid pointers and AVX2+FMA support.
    unsafe { quantize_row_q8_0_avx2(src, dst, k) };
}

/// # Safety
/// Must only be called when AVX2+FMA is supported; `qa` must have `m * (k/32)` blocks, `k % 32 == 0`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemm_q8_0_qa_n_range(
    c: *mut f32,
    qa: *const BlockQ8_0,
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

    // SAFETY: Caller guarantees valid pointers and AVX2+FMA support.
    unsafe {
        for row in 0..m {
            let qa_ptr = qa.add(row * nb);
            let c_row = c.add(row * n_stride);
            let mut n = n_range.start;

            while n + 8 <= n_range.end {
                let b0 = b_blocks.add(n * nb);
                let b1 = b_blocks.add((n + 1) * nb);
                let b2 = b_blocks.add((n + 2) * nb);
                let b3 = b_blocks.add((n + 3) * nb);
                let b4 = b_blocks.add((n + 4) * nb);
                let b5 = b_blocks.add((n + 5) * nb);
                let b6 = b_blocks.add((n + 6) * nb);
                let b7 = b_blocks.add((n + 7) * nb);

                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();
                let mut acc4 = _mm256_setzero_ps();
                let mut acc5 = _mm256_setzero_ps();
                let mut acc6 = _mm256_setzero_ps();
                let mut acc7 = _mm256_setzero_ps();

                for blk in 0..nb {
                    let qa_b = &*qa_ptr.add(blk);
                    let qa_v = _mm256_loadu_si256(qa_b.qs.as_ptr().cast::<__m256i>());
                    let da = qa_b.d;

                    macro_rules! step_row {
                        ($brow:expr, $acc:expr) => {{
                            let qb = &*$brow.add(blk);
                            let v = _mm256_loadu_si256(qb.qs.as_ptr().cast::<__m256i>());
                            let d = _mm256_cvtepi32_ps(dot_avx2_pair_vec(v, qa_v, ones));
                            $acc = _mm256_fmadd_ps(d, _mm256_set1_ps(da * qb.d), $acc);
                        }};
                    }

                    step_row!(b0, acc0);
                    step_row!(b1, acc1);
                    step_row!(b2, acc2);
                    step_row!(b3, acc3);
                    step_row!(b4, acc4);
                    step_row!(b5, acc5);
                    step_row!(b6, acc6);
                    step_row!(b7, acc7);
                }

                let sums = [
                    hsum256_ps(acc0),
                    hsum256_ps(acc1),
                    hsum256_ps(acc2),
                    hsum256_ps(acc3),
                    hsum256_ps(acc4),
                    hsum256_ps(acc5),
                    hsum256_ps(acc6),
                    hsum256_ps(acc7),
                ];
                for (j, &s) in sums.iter().enumerate() {
                    let bv = if bias.is_null() { 0.0 } else { *bias.add(n + j) };
                    *c_row.add(n + j) = s + bv;
                }
                n += 8;
            }

            while n + 4 <= n_range.end {
                let b0 = b_blocks.add(n * nb);
                let b1 = b_blocks.add((n + 1) * nb);
                let b2 = b_blocks.add((n + 2) * nb);
                let b3 = b_blocks.add((n + 3) * nb);

                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();

                for blk in 0..nb {
                    let qa_b = &*qa_ptr.add(blk);
                    let qa_v = _mm256_loadu_si256(qa_b.qs.as_ptr().cast::<__m256i>());
                    let da = qa_b.d;

                    let qb0 = &*b0.add(blk);
                    let qb1 = &*b1.add(blk);
                    let qb2 = &*b2.add(blk);
                    let qb3 = &*b3.add(blk);

                    let v0 = _mm256_loadu_si256(qb0.qs.as_ptr().cast::<__m256i>());
                    let v1 = _mm256_loadu_si256(qb1.qs.as_ptr().cast::<__m256i>());
                    let v2 = _mm256_loadu_si256(qb2.qs.as_ptr().cast::<__m256i>());
                    let v3 = _mm256_loadu_si256(qb3.qs.as_ptr().cast::<__m256i>());

                    let d0 = _mm256_cvtepi32_ps(dot_avx2_pair_vec(v0, qa_v, ones));
                    let d1 = _mm256_cvtepi32_ps(dot_avx2_pair_vec(v1, qa_v, ones));
                    let d2 = _mm256_cvtepi32_ps(dot_avx2_pair_vec(v2, qa_v, ones));
                    let d3 = _mm256_cvtepi32_ps(dot_avx2_pair_vec(v3, qa_v, ones));

                    acc0 = _mm256_fmadd_ps(d0, _mm256_set1_ps(da * qb0.d), acc0);
                    acc1 = _mm256_fmadd_ps(d1, _mm256_set1_ps(da * qb1.d), acc1);
                    acc2 = _mm256_fmadd_ps(d2, _mm256_set1_ps(da * qb2.d), acc2);
                    acc3 = _mm256_fmadd_ps(d3, _mm256_set1_ps(da * qb3.d), acc3);
                }

                let sums = [
                    hsum256_ps(acc0),
                    hsum256_ps(acc1),
                    hsum256_ps(acc2),
                    hsum256_ps(acc3),
                ];
                for (j, &s) in sums.iter().enumerate() {
                    let bv = if bias.is_null() { 0.0 } else { *bias.add(n + j) };
                    *c_row.add(n + j) = s + bv;
                }
                n += 4;
            }

            while n < n_range.end {
                let b0 = b_blocks.add(n * nb);
                let mut acc0 = _mm256_setzero_ps();
                for blk in 0..nb {
                    let qa_b = &*qa_ptr.add(blk);
                    let qa_v = _mm256_loadu_si256(qa_b.qs.as_ptr().cast::<__m256i>());
                    let qb0 = &*b0.add(blk);
                    let v0 = _mm256_loadu_si256(qb0.qs.as_ptr().cast::<__m256i>());
                    let d0 = _mm256_cvtepi32_ps(dot_avx2_pair_vec(v0, qa_v, ones));
                    acc0 = _mm256_fmadd_ps(d0, _mm256_set1_ps(qa_b.d * qb0.d), acc0);
                }
                let bv = if bias.is_null() { 0.0 } else { *bias.add(n) };
                *c_row.add(n) = hsum256_ps(acc0) + bv;
                n += 1;
            }
        }
    }
}

/// # Safety
/// Must only be called when AVX2+FMA is supported; `k % 32 == 0`.
#[target_feature(enable = "avx2,fma")]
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

    // Stack buffer for common K <= 16384 (nb <= 512), heap fallback for larger K
    let mut stack_qa = [BlockQ8_0 { d: 0.0, qs: [0; 32] }; 512];
    let mut heap_qa = Vec::new();
    let qa_ptr = if nb <= stack_qa.len() {
        stack_qa.as_mut_ptr()
    } else {
        heap_qa.resize(nb, BlockQ8_0 { d: 0.0, qs: [0; 32] });
        heap_qa.as_mut_ptr()
    };

    // SAFETY: Caller guarantees valid pointers and AVX2+FMA support.
    unsafe {
        for row in 0..m {
            quantize_row_q8_0_avx2(a.add(row * k), qa_ptr, k);
            let c_row = c.add(row * n_stride);
            let mut n = n_range.start;

            while n + 4 <= n_range.end {
                let b0 = b_blocks.add(n * nb);
                let b1 = b_blocks.add((n + 1) * nb);
                let b2 = b_blocks.add((n + 2) * nb);
                let b3 = b_blocks.add((n + 3) * nb);

                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();

                for blk in 0..nb {
                    let qa_b = &*qa_ptr.add(blk);
                    let qa = _mm256_loadu_si256(qa_b.qs.as_ptr().cast::<__m256i>());
                    let da = qa_b.d;

                    let qb0 = &*b0.add(blk);
                    let qb1 = &*b1.add(blk);
                    let qb2 = &*b2.add(blk);
                    let qb3 = &*b3.add(blk);

                    let v0 = _mm256_loadu_si256(qb0.qs.as_ptr().cast::<__m256i>());
                    let v1 = _mm256_loadu_si256(qb1.qs.as_ptr().cast::<__m256i>());
                    let v2 = _mm256_loadu_si256(qb2.qs.as_ptr().cast::<__m256i>());
                    let v3 = _mm256_loadu_si256(qb3.qs.as_ptr().cast::<__m256i>());

                    let d0 = _mm256_cvtepi32_ps(dot_avx2_pair_vec(v0, qa, ones));
                    let d1 = _mm256_cvtepi32_ps(dot_avx2_pair_vec(v1, qa, ones));
                    let d2 = _mm256_cvtepi32_ps(dot_avx2_pair_vec(v2, qa, ones));
                    let d3 = _mm256_cvtepi32_ps(dot_avx2_pair_vec(v3, qa, ones));

                    acc0 = _mm256_fmadd_ps(d0, _mm256_set1_ps(da * qb0.d), acc0);
                    acc1 = _mm256_fmadd_ps(d1, _mm256_set1_ps(da * qb1.d), acc1);
                    acc2 = _mm256_fmadd_ps(d2, _mm256_set1_ps(da * qb2.d), acc2);
                    acc3 = _mm256_fmadd_ps(d3, _mm256_set1_ps(da * qb3.d), acc3);
                }

                let sums = [
                    hsum256_ps(acc0),
                    hsum256_ps(acc1),
                    hsum256_ps(acc2),
                    hsum256_ps(acc3),
                ];
                for (j, &s) in sums.iter().enumerate() {
                    let bv = if bias.is_null() { 0.0 } else { *bias.add(n + j) };
                    *c_row.add(n + j) = s + bv;
                }
                n += 4;
            }

            while n < n_range.end {
                let b0 = b_blocks.add(n * nb);
                let mut acc0 = _mm256_setzero_ps();
                for blk in 0..nb {
                    let qa_b = &*qa_ptr.add(blk);
                    let qa = _mm256_loadu_si256(qa_b.qs.as_ptr().cast::<__m256i>());
                    let qb0 = &*b0.add(blk);
                    let v0 = _mm256_loadu_si256(qb0.qs.as_ptr().cast::<__m256i>());
                    let d0 = _mm256_cvtepi32_ps(dot_avx2_pair_vec(v0, qa, ones));
                    acc0 = _mm256_fmadd_ps(d0, _mm256_set1_ps(qa_b.d * qb0.d), acc0);
                }
                let bv = if bias.is_null() { 0.0 } else { *bias.add(n) };
                *c_row.add(n) = hsum256_ps(acc0) + bv;
                n += 1;
            }
        }
    }
}

/// # Safety
/// Must only be called when AVX2+FMA is supported; `qa` must have `m * (k/32)` blocks, `k % 32 == 0`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemm_q4_0_qa_n_range(
    c: *mut f32,
    qa: *const BlockQ8_0,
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

    // SAFETY: Caller guarantees valid pointers and AVX2+FMA support.
    unsafe {
        for row in 0..m {
            let qa_ptr = qa.add(row * nb);
            let c_row = c.add(row * n_stride);
            let mut n = n_range.start;

            while n + 8 <= n_range.end {
                let b0 = b_blocks.add(n * nb);
                let b1 = b_blocks.add((n + 1) * nb);
                let b2 = b_blocks.add((n + 2) * nb);
                let b3 = b_blocks.add((n + 3) * nb);
                let b4 = b_blocks.add((n + 4) * nb);
                let b5 = b_blocks.add((n + 5) * nb);
                let b6 = b_blocks.add((n + 6) * nb);
                let b7 = b_blocks.add((n + 7) * nb);

                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();
                let mut acc4 = _mm256_setzero_ps();
                let mut acc5 = _mm256_setzero_ps();
                let mut acc6 = _mm256_setzero_ps();
                let mut acc7 = _mm256_setzero_ps();

                for blk in 0..nb {
                    let qa_b = &*qa_ptr.add(blk);
                    let qa_v = _mm256_loadu_si256(qa_b.qs.as_ptr().cast::<__m256i>());
                    let ax = _mm256_abs_epi8(qa_v);
                    let da = qa_b.d;

                    let qb0 = &*b0.add(blk);
                    let qb1 = &*b1.add(blk);
                    let qb2 = &*b2.add(blk);
                    let qb3 = &*b3.add(blk);
                    let qb4 = &*b4.add(blk);
                    let qb5 = &*b5.add(blk);
                    let qb6 = &*b6.add(blk);
                    let qb7 = &*b7.add(blk);

                    let v0 = unpack_q4_0_block(qb0, mask256, offset256);
                    let v1 = unpack_q4_0_block(qb1, mask256, offset256);
                    let v2 = unpack_q4_0_block(qb2, mask256, offset256);
                    let v3 = unpack_q4_0_block(qb3, mask256, offset256);
                    let v4 = unpack_q4_0_block(qb4, mask256, offset256);
                    let v5 = unpack_q4_0_block(qb5, mask256, offset256);
                    let v6 = unpack_q4_0_block(qb6, mask256, offset256);
                    let v7 = unpack_q4_0_block(qb7, mask256, offset256);

                    let d0 = _mm256_cvtepi32_ps(dot_avx2_pair_vec_preabs(v0, qa_v, ax, ones));
                    let d1 = _mm256_cvtepi32_ps(dot_avx2_pair_vec_preabs(v1, qa_v, ax, ones));
                    let d2 = _mm256_cvtepi32_ps(dot_avx2_pair_vec_preabs(v2, qa_v, ax, ones));
                    let d3 = _mm256_cvtepi32_ps(dot_avx2_pair_vec_preabs(v3, qa_v, ax, ones));
                    let d4 = _mm256_cvtepi32_ps(dot_avx2_pair_vec_preabs(v4, qa_v, ax, ones));
                    let d5 = _mm256_cvtepi32_ps(dot_avx2_pair_vec_preabs(v5, qa_v, ax, ones));
                    let d6 = _mm256_cvtepi32_ps(dot_avx2_pair_vec_preabs(v6, qa_v, ax, ones));
                    let d7 = _mm256_cvtepi32_ps(dot_avx2_pair_vec_preabs(v7, qa_v, ax, ones));

                    acc0 = _mm256_fmadd_ps(d0, _mm256_set1_ps(da * qb0.d), acc0);
                    acc1 = _mm256_fmadd_ps(d1, _mm256_set1_ps(da * qb1.d), acc1);
                    acc2 = _mm256_fmadd_ps(d2, _mm256_set1_ps(da * qb2.d), acc2);
                    acc3 = _mm256_fmadd_ps(d3, _mm256_set1_ps(da * qb3.d), acc3);
                    acc4 = _mm256_fmadd_ps(d4, _mm256_set1_ps(da * qb4.d), acc4);
                    acc5 = _mm256_fmadd_ps(d5, _mm256_set1_ps(da * qb5.d), acc5);
                    acc6 = _mm256_fmadd_ps(d6, _mm256_set1_ps(da * qb6.d), acc6);
                    acc7 = _mm256_fmadd_ps(d7, _mm256_set1_ps(da * qb7.d), acc7);
                }

                let sums = [
                    hsum256_ps(acc0),
                    hsum256_ps(acc1),
                    hsum256_ps(acc2),
                    hsum256_ps(acc3),
                    hsum256_ps(acc4),
                    hsum256_ps(acc5),
                    hsum256_ps(acc6),
                    hsum256_ps(acc7),
                ];
                for (j, &s) in sums.iter().enumerate() {
                    let bv = if bias.is_null() { 0.0 } else { *bias.add(n + j) };
                    *c_row.add(n + j) = s + bv;
                }
                n += 8;
            }

            while n + 4 <= n_range.end {
                let b0 = b_blocks.add(n * nb);
                let b1 = b_blocks.add((n + 1) * nb);
                let b2 = b_blocks.add((n + 2) * nb);
                let b3 = b_blocks.add((n + 3) * nb);

                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();

                for blk in 0..nb {
                    let qa_b = &*qa_ptr.add(blk);
                    let qa_v = _mm256_loadu_si256(qa_b.qs.as_ptr().cast::<__m256i>());
                    let ax = _mm256_abs_epi8(qa_v);
                    let da = qa_b.d;

                    let qb0 = &*b0.add(blk);
                    let qb1 = &*b1.add(blk);
                    let qb2 = &*b2.add(blk);
                    let qb3 = &*b3.add(blk);

                    let v0 = unpack_q4_0_block(qb0, mask256, offset256);
                    let v1 = unpack_q4_0_block(qb1, mask256, offset256);
                    let v2 = unpack_q4_0_block(qb2, mask256, offset256);
                    let v3 = unpack_q4_0_block(qb3, mask256, offset256);

                    let d0 = _mm256_cvtepi32_ps(dot_avx2_pair_vec_preabs(v0, qa_v, ax, ones));
                    let d1 = _mm256_cvtepi32_ps(dot_avx2_pair_vec_preabs(v1, qa_v, ax, ones));
                    let d2 = _mm256_cvtepi32_ps(dot_avx2_pair_vec_preabs(v2, qa_v, ax, ones));
                    let d3 = _mm256_cvtepi32_ps(dot_avx2_pair_vec_preabs(v3, qa_v, ax, ones));

                    acc0 = _mm256_fmadd_ps(d0, _mm256_set1_ps(da * qb0.d), acc0);
                    acc1 = _mm256_fmadd_ps(d1, _mm256_set1_ps(da * qb1.d), acc1);
                    acc2 = _mm256_fmadd_ps(d2, _mm256_set1_ps(da * qb2.d), acc2);
                    acc3 = _mm256_fmadd_ps(d3, _mm256_set1_ps(da * qb3.d), acc3);
                }

                let sums = [
                    hsum256_ps(acc0),
                    hsum256_ps(acc1),
                    hsum256_ps(acc2),
                    hsum256_ps(acc3),
                ];
                for (j, &s) in sums.iter().enumerate() {
                    let bv = if bias.is_null() { 0.0 } else { *bias.add(n + j) };
                    *c_row.add(n + j) = s + bv;
                }
                n += 4;
            }

            while n < n_range.end {
                let b0 = b_blocks.add(n * nb);
                let mut acc0 = _mm256_setzero_ps();
                for blk in 0..nb {
                    let qa_b = &*qa_ptr.add(blk);
                    let qa_v = _mm256_loadu_si256(qa_b.qs.as_ptr().cast::<__m256i>());
                    let qb0 = &*b0.add(blk);
                    let v0 = unpack_q4_0_block(qb0, mask256, offset256);
                    let d0 = _mm256_cvtepi32_ps(dot_avx2_pair_vec(v0, qa_v, ones));
                    acc0 = _mm256_fmadd_ps(d0, _mm256_set1_ps(qa_b.d * qb0.d), acc0);
                }
                let bv = if bias.is_null() { 0.0 } else { *bias.add(n) };
                *c_row.add(n) = hsum256_ps(acc0) + bv;
                n += 1;
            }
        }
    }
}

/// # Safety
/// Must only be called when AVX2+FMA is supported; `k % 32 == 0`.
#[target_feature(enable = "avx2,fma")]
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

    // SAFETY: Caller guarantees valid pointers and AVX2+FMA support.
    unsafe {
        for row in 0..m {
            quantize_row_q8_0_avx2(a.add(row * k), qa_ptr, k);
            let c_row = c.add(row * n_stride);
            let mut n = n_range.start;

            while n + 4 <= n_range.end {
                let b0 = b_blocks.add(n * nb);
                let b1 = b_blocks.add((n + 1) * nb);
                let b2 = b_blocks.add((n + 2) * nb);
                let b3 = b_blocks.add((n + 3) * nb);

                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();

                for blk in 0..nb {
                    let qa_b = &*qa_ptr.add(blk);
                    let qa = _mm256_loadu_si256(qa_b.qs.as_ptr().cast::<__m256i>());
                    let da = qa_b.d;

                    let qb0 = &*b0.add(blk);
                    let qb1 = &*b1.add(blk);
                    let qb2 = &*b2.add(blk);
                    let qb3 = &*b3.add(blk);

                    let v0 = unpack_q4_0_block(qb0, mask256, offset256);
                    let v1 = unpack_q4_0_block(qb1, mask256, offset256);
                    let v2 = unpack_q4_0_block(qb2, mask256, offset256);
                    let v3 = unpack_q4_0_block(qb3, mask256, offset256);

                    let d0 = _mm256_cvtepi32_ps(dot_avx2_pair_vec(v0, qa, ones));
                    let d1 = _mm256_cvtepi32_ps(dot_avx2_pair_vec(v1, qa, ones));
                    let d2 = _mm256_cvtepi32_ps(dot_avx2_pair_vec(v2, qa, ones));
                    let d3 = _mm256_cvtepi32_ps(dot_avx2_pair_vec(v3, qa, ones));

                    acc0 = _mm256_fmadd_ps(d0, _mm256_set1_ps(da * qb0.d), acc0);
                    acc1 = _mm256_fmadd_ps(d1, _mm256_set1_ps(da * qb1.d), acc1);
                    acc2 = _mm256_fmadd_ps(d2, _mm256_set1_ps(da * qb2.d), acc2);
                    acc3 = _mm256_fmadd_ps(d3, _mm256_set1_ps(da * qb3.d), acc3);
                }

                let sums = [
                    hsum256_ps(acc0),
                    hsum256_ps(acc1),
                    hsum256_ps(acc2),
                    hsum256_ps(acc3),
                ];
                for (j, &s) in sums.iter().enumerate() {
                    let bv = if bias.is_null() { 0.0 } else { *bias.add(n + j) };
                    *c_row.add(n + j) = s + bv;
                }
                n += 4;
            }

            while n < n_range.end {
                let b0 = b_blocks.add(n * nb);
                let mut acc0 = _mm256_setzero_ps();
                for blk in 0..nb {
                    let qa_b = &*qa_ptr.add(blk);
                    let qa = _mm256_loadu_si256(qa_b.qs.as_ptr().cast::<__m256i>());
                    let qb0 = &*b0.add(blk);
                    let v0 = unpack_q4_0_block(qb0, mask256, offset256);
                    let d0 = _mm256_cvtepi32_ps(dot_avx2_pair_vec(v0, qa, ones));
                    acc0 = _mm256_fmadd_ps(d0, _mm256_set1_ps(qa_b.d * qb0.d), acc0);
                }
                let bv = if bias.is_null() { 0.0 } else { *bias.add(n) };
                *c_row.add(n) = hsum256_ps(acc0) + bv;
                n += 1;
            }
        }
    }
}
