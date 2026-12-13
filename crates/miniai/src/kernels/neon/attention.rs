#![cfg(target_arch = "aarch64")]

use crate::format::{DType, MINIAI_BLOCK_SIZE};
use crate::kernels::attention_common::{
    AttentionOps, attention_impl, gqa_prefill_impl, gqa_step_impl,
};
use crate::tensor::{BlockQ4_0, BlockQ8_0};
use crate::threadpool::ThreadPool;
use std::arch::aarch64::*;

#[inline]
unsafe fn dot_f32_neon(a: *const f32, b: *const f32, len: usize) -> f32 {
    // SAFETY: NEON is always available on aarch64; caller ensures valid pointers for `len`.
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0;
        while i + 8 <= len {
            acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(a.add(i + 4)), vld1q_f32(b.add(i + 4)));
            i += 8;
        }
        acc0 = vaddq_f32(acc0, acc1);
        while i + 4 <= len {
            acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
            i += 4;
        }
        let mut sum = vaddvq_f32(acc0);
        while i < len {
            sum += *a.add(i) * *b.add(i);
            i += 1;
        }
        sum
    }
}

#[inline]
unsafe fn fmadd_f32_neon(out: *mut f32, src: *const f32, scale: f32, len: usize) {
    // SAFETY: NEON is always available on aarch64; caller ensures valid pointers for `len`.
    unsafe {
        let sv = vdupq_n_f32(scale);
        let mut i = 0;
        while i + 4 <= len {
            let ov = vld1q_f32(out.add(i));
            let xv = vld1q_f32(src.add(i));
            vst1q_f32(out.add(i), vfmaq_f32(ov, xv, sv));
            i += 4;
        }
        while i < len {
            *out.add(i) += scale * *src.add(i);
            i += 1;
        }
    }
}

#[inline]
unsafe fn scale_f32_neon(out: *mut f32, scale: f32, len: usize) {
    // SAFETY: NEON is always available on aarch64; caller ensures valid pointer for `len`.
    unsafe {
        let sv = vdupq_n_f32(scale);
        let mut i = 0;
        while i + 4 <= len {
            vst1q_f32(out.add(i), vmulq_f32(vld1q_f32(out.add(i)), sv));
            i += 4;
        }
        while i < len {
            *out.add(i) *= scale;
            i += 1;
        }
    }
}

#[inline]
unsafe fn dot_s8x16_f32(acc: float32x4_t, base: *const f32, raw16: int8x16_t) -> float32x4_t {
    // SAFETY: NEON is always available on aarch64; caller guarantees `base` has 16 floats.
    unsafe {
        let lo8 = vmovl_s8(vget_low_s8(raw16));
        let hi8 = vmovl_s8(vget_high_s8(raw16));
        let acc = vfmaq_f32(acc, vld1q_f32(base), vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo8))));
        let acc = vfmaq_f32(acc, vld1q_f32(base.add(4)), vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo8))));
        let acc = vfmaq_f32(acc, vld1q_f32(base.add(8)), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi8))));
        vfmaq_f32(acc, vld1q_f32(base.add(12)), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi8))))
    }
}

#[inline]
unsafe fn fmadd_s8x16_f32(base: *mut f32, raw16: int8x16_t, eff: float32x4_t) {
    // SAFETY: NEON is always available on aarch64; caller guarantees `base` has 16 floats.
    unsafe {
        let lo8 = vmovl_s8(vget_low_s8(raw16));
        let hi8 = vmovl_s8(vget_high_s8(raw16));
        vst1q_f32(base, vfmaq_f32(vld1q_f32(base), vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo8))), eff));
        vst1q_f32(base.add(4), vfmaq_f32(vld1q_f32(base.add(4)), vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo8))), eff));
        vst1q_f32(base.add(8), vfmaq_f32(vld1q_f32(base.add(8)), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi8))), eff));
        vst1q_f32(base.add(12), vfmaq_f32(vld1q_f32(base.add(12)), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi8))), eff));
    }
}

#[inline]
unsafe fn dot_q8_0_f32_neon(q: *const f32, k_blocks: *const BlockQ8_0, nb: usize) -> f32 {
    // SAFETY: Caller guarantees `nb * 32` floats in `q` and `nb` blocks in `k_blocks`.
    unsafe {
        let mut total = 0.0f32;
        for b in 0..nb {
            let blk = &*k_blocks.add(b);
            let qp = q.add(b * MINIAI_BLOCK_SIZE);
            let mut acc = vdupq_n_f32(0.0);
            for c in 0..2 {
                let raw16 = vld1q_s8(blk.qs.as_ptr().add(c * 16));
                acc = dot_s8x16_f32(acc, qp.add(c * 16), raw16);
            }
            total += vaddvq_f32(acc) * blk.d;
        }
        total
    }
}

#[inline]
unsafe fn fmadd_q8_0_neon(out: *mut f32, v_blocks: *const BlockQ8_0, sc: f32, nb: usize) {
    // SAFETY: Caller guarantees `nb * 32` floats in `out` and `nb` blocks in `v_blocks`.
    unsafe {
        for b in 0..nb {
            let blk = &*v_blocks.add(b);
            let eff = vdupq_n_f32(sc * blk.d);
            let op = out.add(b * MINIAI_BLOCK_SIZE);
            for c in 0..2 {
                let raw16 = vld1q_s8(blk.qs.as_ptr().add(c * 16));
                fmadd_s8x16_f32(op.add(c * 16), raw16, eff);
            }
        }
    }
}

#[inline]
unsafe fn dot_q4_0_f32_neon(q: *const f32, k_blocks: *const BlockQ4_0, nb: usize) -> f32 {
    // SAFETY: Caller guarantees `nb * 32` floats in `q` and `nb` blocks in `k_blocks`.
    unsafe {
        let mask = vdupq_n_u8(0x0F);
        let offset = vdupq_n_s8(8);
        let mut total = 0.0f32;
        for b in 0..nb {
            let blk = &*k_blocks.add(b);
            let qp = q.add(b * MINIAI_BLOCK_SIZE);
            let raw = vld1q_u8(blk.qs.as_ptr());
            let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), offset);
            let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), offset);
            let acc = dot_s8x16_f32(dot_s8x16_f32(vdupq_n_f32(0.0), qp, lo), qp.add(16), hi);
            total += vaddvq_f32(acc) * blk.d;
        }
        total
    }
}

#[inline]
unsafe fn fmadd_q4_0_neon(out: *mut f32, v_blocks: *const BlockQ4_0, sc: f32, nb: usize) {
    // SAFETY: Caller guarantees `nb * 32` floats in `out` and `nb` blocks in `v_blocks`.
    unsafe {
        let mask = vdupq_n_u8(0x0F);
        let offset = vdupq_n_s8(8);
        for b in 0..nb {
            let blk = &*v_blocks.add(b);
            let eff = vdupq_n_f32(sc * blk.d);
            let op = out.add(b * MINIAI_BLOCK_SIZE);
            let raw = vld1q_u8(blk.qs.as_ptr());
            let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), offset);
            let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), offset);
            fmadd_s8x16_f32(op, lo, eff);
            fmadd_s8x16_f32(op.add(16), hi, eff);
        }
    }
}

struct NeonAttentionOps;

impl AttentionOps for NeonAttentionOps {
    #[inline]
    unsafe fn dot_f32(a: *const f32, b: *const f32, len: usize) -> f32 {
        // SAFETY: NEON is always available on aarch64; caller ensures valid pointers.
        unsafe { dot_f32_neon(a, b, len) }
    }
    #[inline]
    unsafe fn fmadd_f32(out: *mut f32, src: *const f32, scale: f32, len: usize) {
        // SAFETY: NEON is always available on aarch64; caller ensures valid pointers.
        unsafe { fmadd_f32_neon(out, src, scale, len) }
    }
    #[inline]
    unsafe fn scale_f32(out: *mut f32, scale: f32, len: usize) {
        // SAFETY: NEON is always available on aarch64; caller ensures valid pointer.
        unsafe { scale_f32_neon(out, scale, len) }
    }
    #[inline]
    unsafe fn dot_q8_0_f32(q: *const f32, k_blocks: *const BlockQ8_0, nb: usize) -> f32 {
        // SAFETY: NEON is always available on aarch64; caller ensures valid pointers.
        unsafe { dot_q8_0_f32_neon(q, k_blocks, nb) }
    }
    #[inline]
    unsafe fn fmadd_q8_0(out: *mut f32, v_blocks: *const BlockQ8_0, sc: f32, nb: usize) {
        // SAFETY: NEON is always available on aarch64; caller ensures valid pointers.
        unsafe { fmadd_q8_0_neon(out, v_blocks, sc, nb) }
    }
    #[inline]
    unsafe fn dot_q4_0_f32(q: *const f32, k_blocks: *const BlockQ4_0, nb: usize) -> f32 {
        // SAFETY: NEON is always available on aarch64; caller ensures valid pointers.
        unsafe { dot_q4_0_f32_neon(q, k_blocks, nb) }
    }
    #[inline]
    unsafe fn fmadd_q4_0(out: *mut f32, v_blocks: *const BlockQ4_0, sc: f32, nb: usize) {
        // SAFETY: NEON is always available on aarch64; caller ensures valid pointers.
        unsafe { fmadd_q4_0_neon(out, v_blocks, sc, nb) }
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
    // SAFETY: NEON is always available on aarch64.
    unsafe {
        attention_impl::<NeonAttentionOps>(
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
    // SAFETY: NEON is always available on aarch64.
    unsafe {
        gqa_step_impl::<NeonAttentionOps>(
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
    // SAFETY: NEON is always available on aarch64.
    unsafe {
        gqa_prefill_impl::<NeonAttentionOps>(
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
