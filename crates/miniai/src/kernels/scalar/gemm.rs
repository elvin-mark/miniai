use crate::format::MINIAI_BLOCK_SIZE;
use crate::tensor::{BlockQ4_0, BlockQ8_0};
use std::ops::Range;

/// # Safety
/// `c` must point to `m * n_stride` floats, `a` to `m * k` floats, `b` to `n_range.end * k` floats,
/// `bias` (if non-null) to `n_range.end` floats.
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
    // SAFETY: Caller guarantees valid pointers and non-overlapping output C.
    unsafe {
        for row in 0..m {
            let a_row = std::slice::from_raw_parts(a.add(row * k), k);
            let c_row = std::slice::from_raw_parts_mut(c.add(row * n_stride), n_stride);
            for n in n_range.clone() {
                let b_row = std::slice::from_raw_parts(b.add(n * k), k);
                let mut sum = if bias.is_null() { 0.0 } else { *bias.add(n) };
                for i in 0..k {
                    sum += a_row[i] * b_row[i];
                }
                c_row[n] = sum;
            }
        }
    }
}

/// # Safety
/// `c` must point to `m * n_stride` floats, `a` to `m * k` floats, `b` to `n_range.end * (k/32)` BlockQ8_0s,
/// `bias` (if non-null) to `n_range.end` floats. `k` must be a multiple of 32.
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
    // SAFETY: Caller guarantees valid pointers and `k % 32 == 0`.
    unsafe {
        for row in 0..m {
            let a_row = std::slice::from_raw_parts(a.add(row * k), k);
            let c_row = std::slice::from_raw_parts_mut(c.add(row * n_stride), n_stride);
            for n in n_range.clone() {
                let b_row = std::slice::from_raw_parts(b_blocks.add(n * nb), nb);
                let mut sum = if bias.is_null() { 0.0 } else { *bias.add(n) };
                for (blk_idx, blk) in b_row.iter().enumerate() {
                    let a_blk = &a_row[blk_idx * MINIAI_BLOCK_SIZE..(blk_idx + 1) * MINIAI_BLOCK_SIZE];
                    let mut bsum = 0.0f32;
                    for i in 0..MINIAI_BLOCK_SIZE {
                        bsum += a_blk[i] * (blk.qs[i] as f32);
                    }
                    sum += bsum * blk.d;
                }
                c_row[n] = sum;
            }
        }
    }
}

/// # Safety
/// `c` must point to `m * n_stride` floats, `a` to `m * k` floats, `b` to `n_range.end * (k/32)` BlockQ4_0s,
/// `bias` (if non-null) to `n_range.end` floats. `k` must be a multiple of 32.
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
    const HALF: usize = MINIAI_BLOCK_SIZE / 2;
    let b_blocks = b.cast::<BlockQ4_0>();
    // SAFETY: Caller guarantees valid pointers and `k % 32 == 0`.
    unsafe {
        for row in 0..m {
            let a_row = std::slice::from_raw_parts(a.add(row * k), k);
            let c_row = std::slice::from_raw_parts_mut(c.add(row * n_stride), n_stride);
            for n in n_range.clone() {
                let b_row = std::slice::from_raw_parts(b_blocks.add(n * nb), nb);
                let mut sum = if bias.is_null() { 0.0 } else { *bias.add(n) };
                for (blk_idx, blk) in b_row.iter().enumerate() {
                    let a_blk = &a_row[blk_idx * MINIAI_BLOCK_SIZE..(blk_idx + 1) * MINIAI_BLOCK_SIZE];
                    let mut bsum = 0.0f32;
                    for i in 0..HALF {
                        let byte = blk.qs[i];
                        let q0 = ((byte & 0x0F) as i32 - 8) as f32;
                        let q1 = ((byte >> 4) as i32 - 8) as f32;
                        bsum += a_blk[i] * q0 + a_blk[i + HALF] * q1;
                    }
                    sum += bsum * blk.d;
                }
                c_row[n] = sum;
            }
        }
    }
}
