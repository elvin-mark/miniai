#![cfg(target_arch = "aarch64")]

use crate::format::MINIAI_BLOCK_SIZE;
use crate::tensor::{BlockQ4_0, BlockQ8_0};
use std::arch::aarch64::*;
use std::ops::Range;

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
    // SAFETY: ARM64 always has NEON; caller guarantees pointer validity.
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

                let mut acc0 = vdupq_n_f32(0.0);
                let mut acc1 = vdupq_n_f32(0.0);
                let mut acc2 = vdupq_n_f32(0.0);
                let mut acc3 = vdupq_n_f32(0.0);

                let mut i = 0;
                while i + 4 <= k {
                    let av = vld1q_f32(a_row.add(i));
                    acc0 = vfmaq_f32(acc0, av, vld1q_f32(b0.add(i)));
                    acc1 = vfmaq_f32(acc1, av, vld1q_f32(b1.add(i)));
                    acc2 = vfmaq_f32(acc2, av, vld1q_f32(b2.add(i)));
                    acc3 = vfmaq_f32(acc3, av, vld1q_f32(b3.add(i)));
                    i += 4;
                }

                let mut s0 = vaddvq_f32(acc0);
                let mut s1 = vaddvq_f32(acc1);
                let mut s2 = vaddvq_f32(acc2);
                let mut s3 = vaddvq_f32(acc3);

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
                let mut acc0 = vdupq_n_f32(0.0);
                let mut i = 0;
                while i + 4 <= k {
                    let av = vld1q_f32(a_row.add(i));
                    acc0 = vfmaq_f32(acc0, av, vld1q_f32(b0.add(i)));
                    i += 4;
                }
                let mut s0 = vaddvq_f32(acc0);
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
    // SAFETY: NEON is always available on aarch64; caller guarantees valid pointers.
    unsafe {
        for row in 0..m {
            let a_row = a.add(row * k);
            let c_row = c.add(row * n_stride);
            for n in n_range.clone() {
                let b0 = b_blocks.add(n * nb);
                let mut acc = vdupq_n_f32(0.0);
                for blk in 0..nb {
                    let qb = &*b0.add(blk);
                    let a_blk = a_row.add(blk * MINIAI_BLOCK_SIZE);
                    let mut bacc = vdupq_n_f32(0.0);
                    for chunk in 0..2 {
                        let q16 = vld1q_s8(qb.qs.as_ptr().add(chunk * 16));
                        let lo8 = vget_low_s8(q16);
                        let hi8 = vget_high_s8(q16);
                        let lo16 = vmovl_s8(lo8);
                        let hi16 = vmovl_s8(hi8);
                        let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
                        let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
                        let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
                        let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
                        let off = chunk * 16;
                        bacc = vfmaq_f32(bacc, f0, vld1q_f32(a_blk.add(off)));
                        bacc = vfmaq_f32(bacc, f1, vld1q_f32(a_blk.add(off + 4)));
                        bacc = vfmaq_f32(bacc, f2, vld1q_f32(a_blk.add(off + 8)));
                        bacc = vfmaq_f32(bacc, f3, vld1q_f32(a_blk.add(off + 12)));
                    }
                    acc = vfmaq_f32(acc, bacc, vdupq_n_f32(qb.d));
                }
                let bv = if bias.is_null() { 0.0 } else { *bias.add(n) };
                *c_row.add(n) = vaddvq_f32(acc) + bv;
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
    let mask = vdupq_n_u8(0x0F);
    let eight = vdupq_n_s8(8);
    // SAFETY: NEON is always available on aarch64; caller guarantees valid pointers.
    unsafe {
        for row in 0..m {
            let a_row = a.add(row * k);
            let c_row = c.add(row * n_stride);
            for n in n_range.clone() {
                let b0 = b_blocks.add(n * nb);
                let mut acc = vdupq_n_f32(0.0);
                for blk in 0..nb {
                    let qb = &*b0.add(blk);
                    let a_blk = a_row.add(blk * MINIAI_BLOCK_SIZE);
                    let raw = vld1q_u8(qb.qs.as_ptr());
                    let lo_u8 = vandq_u8(raw, mask);
                    let hi_u8 = vshrq_n_u8::<4>(raw);
                    let lo_s8 = vsubq_s8(vreinterpretq_s8_u8(lo_u8), eight);
                    let hi_s8 = vsubq_s8(vreinterpretq_s8_u8(hi_u8), eight);

                    let mut bacc = vdupq_n_f32(0.0);
                    for (half_idx, s8v) in [lo_s8, hi_s8].into_iter().enumerate() {
                        let lo16 = vmovl_s8(vget_low_s8(s8v));
                        let hi16 = vmovl_s8(vget_high_s8(s8v));
                        let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
                        let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
                        let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
                        let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
                        let off = half_idx * 16;
                        bacc = vfmaq_f32(bacc, f0, vld1q_f32(a_blk.add(off)));
                        bacc = vfmaq_f32(bacc, f1, vld1q_f32(a_blk.add(off + 4)));
                        bacc = vfmaq_f32(bacc, f2, vld1q_f32(a_blk.add(off + 8)));
                        bacc = vfmaq_f32(bacc, f3, vld1q_f32(a_blk.add(off + 12)));
                    }
                    acc = vfmaq_f32(acc, bacc, vdupq_n_f32(qb.d));
                }
                let bv = if bias.is_null() { 0.0 } else { *bias.add(n) };
                *c_row.add(n) = vaddvq_f32(acc) + bv;
            }
        }
    }
}
