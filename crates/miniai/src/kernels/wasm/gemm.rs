#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

use crate::format::MINIAI_BLOCK_SIZE;
use crate::tensor::{BlockQ4_0, BlockQ8_0};
use std::arch::wasm32::*;
use std::ops::Range;

#[inline]
pub(super) fn hsum_v128(v: v128) -> f32 {
    f32x4_extract_lane::<0>(v)
        + f32x4_extract_lane::<1>(v)
        + f32x4_extract_lane::<2>(v)
        + f32x4_extract_lane::<3>(v)
}

/// # Safety
/// Caller guarantees valid pointers for the given shapes.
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
    // SAFETY: WASM SIMD128 enabled at compile time; caller guarantees pointer validity.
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

                let mut acc0 = f32x4_splat(0.0);
                let mut acc1 = f32x4_splat(0.0);
                let mut acc2 = f32x4_splat(0.0);
                let mut acc3 = f32x4_splat(0.0);

                let mut i = 0;
                while i + 4 <= k {
                    let av = v128_load(a_row.add(i).cast::<v128>());
                    acc0 = f32x4_add(acc0, f32x4_mul(av, v128_load(b0.add(i).cast::<v128>())));
                    acc1 = f32x4_add(acc1, f32x4_mul(av, v128_load(b1.add(i).cast::<v128>())));
                    acc2 = f32x4_add(acc2, f32x4_mul(av, v128_load(b2.add(i).cast::<v128>())));
                    acc3 = f32x4_add(acc3, f32x4_mul(av, v128_load(b3.add(i).cast::<v128>())));
                    i += 4;
                }

                let mut s0 = hsum_v128(acc0);
                let mut s1 = hsum_v128(acc1);
                let mut s2 = hsum_v128(acc2);
                let mut s3 = hsum_v128(acc3);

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
                let mut acc0 = f32x4_splat(0.0);
                let mut i = 0;
                while i + 4 <= k {
                    let av = v128_load(a_row.add(i).cast::<v128>());
                    acc0 = f32x4_add(acc0, f32x4_mul(av, v128_load(b0.add(i).cast::<v128>())));
                    i += 4;
                }
                let mut s0 = hsum_v128(acc0);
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
/// Caller guarantees valid pointers; `k % 32 == 0`.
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
    // SAFETY: Caller guarantees valid pointers.
    unsafe {
        for row in 0..m {
            let a_row = a.add(row * k);
            let c_row = c.add(row * n_stride);
            for n in n_range.clone() {
                let b0 = b_blocks.add(n * nb);
                let mut acc = f32x4_splat(0.0);
                for blk in 0..nb {
                    let qb = &*b0.add(blk);
                    let a_blk = a_row.add(blk * MINIAI_BLOCK_SIZE);
                    let mut bacc = f32x4_splat(0.0);
                    for chunk in 0..2 {
                        let q16 = v128_load(qb.qs.as_ptr().add(chunk * 16).cast::<v128>());
                        let lo16 = i16x8_extend_low_i8x16(q16);
                        let hi16 = i16x8_extend_high_i8x16(q16);
                        let f0 = f32x4_convert_i32x4(i32x4_extend_low_i16x8(lo16));
                        let f1 = f32x4_convert_i32x4(i32x4_extend_high_i16x8(lo16));
                        let f2 = f32x4_convert_i32x4(i32x4_extend_low_i16x8(hi16));
                        let f3 = f32x4_convert_i32x4(i32x4_extend_high_i16x8(hi16));
                        let off = chunk * 16;
                        bacc = f32x4_add(bacc, f32x4_mul(f0, v128_load(a_blk.add(off).cast::<v128>())));
                        bacc = f32x4_add(bacc, f32x4_mul(f1, v128_load(a_blk.add(off + 4).cast::<v128>())));
                        bacc = f32x4_add(bacc, f32x4_mul(f2, v128_load(a_blk.add(off + 8).cast::<v128>())));
                        bacc = f32x4_add(bacc, f32x4_mul(f3, v128_load(a_blk.add(off + 12).cast::<v128>())));
                    }
                    acc = f32x4_add(acc, f32x4_mul(bacc, f32x4_splat(qb.d)));
                }
                let bv = if bias.is_null() { 0.0 } else { *bias.add(n) };
                *c_row.add(n) = hsum_v128(acc) + bv;
            }
        }
    }
}

/// # Safety
/// Caller guarantees valid pointers; `k % 32 == 0`.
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
    let mask = u8x16_splat(0x0F);
    let eight = i8x16_splat(8);
    // SAFETY: Caller guarantees valid pointers.
    unsafe {
        for row in 0..m {
            let a_row = a.add(row * k);
            let c_row = c.add(row * n_stride);
            for n in n_range.clone() {
                let b0 = b_blocks.add(n * nb);
                let mut acc = f32x4_splat(0.0);
                for blk in 0..nb {
                    let qb = &*b0.add(blk);
                    let a_blk = a_row.add(blk * MINIAI_BLOCK_SIZE);
                    let raw = v128_load(qb.qs.as_ptr().cast::<v128>());
                    let lo_s8 = i8x16_sub(v128_and(raw, mask), eight);
                    let hi_s8 = i8x16_sub(u8x16_shr(raw, 4), eight);
                    let mut bacc = f32x4_splat(0.0);
                    for (half_idx, s8v) in [lo_s8, hi_s8].into_iter().enumerate() {
                        let lo16 = i16x8_extend_low_i8x16(s8v);
                        let hi16 = i16x8_extend_high_i8x16(s8v);
                        let f0 = f32x4_convert_i32x4(i32x4_extend_low_i16x8(lo16));
                        let f1 = f32x4_convert_i32x4(i32x4_extend_high_i16x8(lo16));
                        let f2 = f32x4_convert_i32x4(i32x4_extend_low_i16x8(hi16));
                        let f3 = f32x4_convert_i32x4(i32x4_extend_high_i16x8(hi16));
                        let off = half_idx * 16;
                        bacc = f32x4_add(bacc, f32x4_mul(f0, v128_load(a_blk.add(off).cast::<v128>())));
                        bacc = f32x4_add(bacc, f32x4_mul(f1, v128_load(a_blk.add(off + 4).cast::<v128>())));
                        bacc = f32x4_add(bacc, f32x4_mul(f2, v128_load(a_blk.add(off + 8).cast::<v128>())));
                        bacc = f32x4_add(bacc, f32x4_mul(f3, v128_load(a_blk.add(off + 12).cast::<v128>())));
                    }
                    acc = f32x4_add(acc, f32x4_mul(bacc, f32x4_splat(qb.d)));
                }
                let bv = if bias.is_null() { 0.0 } else { *bias.add(n) };
                *c_row.add(n) = hsum_v128(acc) + bv;
            }
        }
    }
}
