#![cfg(target_arch = "aarch64")]

use crate::format::{DType, MINIAI_BLOCK_SIZE};
use crate::kernels::quant::{dequantize_row_q4_0, dequantize_row_q8_0};
use crate::tensor::{BlockQ4_0, BlockQ8_0};
use crate::threadpool::ThreadPool;
use std::arch::aarch64::*;

const ATTN_TILE_BC: usize = 64;
const GQA_TILE_BQ: usize = 8;
const GQA_TILE_BKV: usize = 32;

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
                let lo8 = vmovl_s8(vget_low_s8(raw16));
                let hi8 = vmovl_s8(vget_high_s8(raw16));
                let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo8)));
                let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo8)));
                let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi8)));
                let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi8)));
                let base = qp.add(c * 16);
                acc = vfmaq_f32(acc, vld1q_f32(base), f0);
                acc = vfmaq_f32(acc, vld1q_f32(base.add(4)), f1);
                acc = vfmaq_f32(acc, vld1q_f32(base.add(8)), f2);
                acc = vfmaq_f32(acc, vld1q_f32(base.add(12)), f3);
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
                let lo8 = vmovl_s8(vget_low_s8(raw16));
                let hi8 = vmovl_s8(vget_high_s8(raw16));
                let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo8)));
                let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo8)));
                let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi8)));
                let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi8)));
                let base = op.add(c * 16);
                vst1q_f32(base, vfmaq_f32(vld1q_f32(base), f0, eff));
                vst1q_f32(base.add(4), vfmaq_f32(vld1q_f32(base.add(4)), f1, eff));
                vst1q_f32(base.add(8), vfmaq_f32(vld1q_f32(base.add(8)), f2, eff));
                vst1q_f32(base.add(12), vfmaq_f32(vld1q_f32(base.add(12)), f3, eff));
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
            let mut acc = vdupq_n_f32(0.0);
            for (half_idx, vec) in [lo, hi].into_iter().enumerate() {
                let l8 = vmovl_s8(vget_low_s8(vec));
                let h8 = vmovl_s8(vget_high_s8(vec));
                let base = qp.add(half_idx * 16);
                acc = vfmaq_f32(acc, vld1q_f32(base), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l8))));
                acc = vfmaq_f32(acc, vld1q_f32(base.add(4)), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l8))));
                acc = vfmaq_f32(acc, vld1q_f32(base.add(8)), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h8))));
                acc = vfmaq_f32(acc, vld1q_f32(base.add(12)), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h8))));
            }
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
            for (half_idx, vec) in [lo, hi].into_iter().enumerate() {
                let l8 = vmovl_s8(vget_low_s8(vec));
                let h8 = vmovl_s8(vget_high_s8(vec));
                let base = op.add(half_idx * 16);
                vst1q_f32(base, vfmaq_f32(vld1q_f32(base), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l8))), eff));
                vst1q_f32(base.add(4), vfmaq_f32(vld1q_f32(base.add(4)), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l8))), eff));
                vst1q_f32(base.add(8), vfmaq_f32(vld1q_f32(base.add(8)), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h8))), eff));
                vst1q_f32(base.add(12), vfmaq_f32(vld1q_f32(base.add(12)), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h8))), eff));
            }
        }
    }
}

pub fn attention(
    out: &mut [f32],
    _scratch_scores: Option<&mut [f32]>,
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
    let q_stride = num_heads * q_len * head_dim;
    let kv_stride = num_heads * kv_len * head_dim;
    let total_tasks = batch_size * num_heads * q_len;

    let run_range = |start: usize, end: usize| {
        let mut tile_s = [0.0f32; ATTN_TILE_BC];
        for task in start..end {
            let b = task / (num_heads * q_len);
            let rem = task % (num_heads * q_len);
            let h = rem / q_len;
            let i = rem % q_len;

            let q_row = &q[b * q_stride + h * q_len * head_dim + i * head_dim
                ..b * q_stride + h * q_len * head_dim + (i + 1) * head_dim];
            let k_head = &k[b * kv_stride + h * kv_len * head_dim
                ..b * kv_stride + (h + 1) * kv_len * head_dim];
            let v_head = &v[b * kv_stride + h * kv_len * head_dim
                ..b * kv_stride + (h + 1) * kv_len * head_dim];
            let out_row = unsafe {
                let ptr = out
                    .as_ptr()
                    .cast_mut()
                    .add(b * q_stride + h * q_len * head_dim + i * head_dim);
                std::slice::from_raw_parts_mut(ptr, head_dim)
            };

            out_row.fill(0.0);
            let mut m_prev = -1e30f32;
            let mut l_prev = 0.0f32;

            for j_start in (0..kv_len).step_by(ATTN_TILE_BC) {
                let bc = (kv_len - j_start).min(ATTN_TILE_BC);
                if causal && j_start > i {
                    break;
                }

                let mut m_tile = -1e30f32;
                for b_idx in 0..bc {
                    let j = j_start + b_idx;
                    if causal && j > i {
                        tile_s[b_idx] = -1e9;
                        continue;
                    }
                    let k_row = &k_head[j * head_dim..(j + 1) * head_dim];
                    let dot = unsafe { dot_f32_neon(q_row.as_ptr(), k_row.as_ptr(), head_dim) };
                    let mut val = dot * scale;
                    if let Some(m) = mask {
                        val += m[i * kv_len + j];
                    }
                    tile_s[b_idx] = val;
                    if val > m_tile {
                        m_tile = val;
                    }
                }

                let m_new = m_prev.max(m_tile);
                let alpha = (m_prev - m_new).exp();
                unsafe { scale_f32_neon(out_row.as_mut_ptr(), alpha, head_dim) };

                let mut l_tile = 0.0f32;
                for b_idx in 0..bc {
                    let j = j_start + b_idx;
                    if causal && j > i {
                        continue;
                    }
                    let p = (tile_s[b_idx] - m_new).exp();
                    l_tile += p;
                    let v_row = &v_head[j * head_dim..(j + 1) * head_dim];
                    unsafe { fmadd_f32_neon(out_row.as_mut_ptr(), v_row.as_ptr(), p, head_dim) };
                }

                l_prev = l_prev * alpha + l_tile;
                m_prev = m_new;
            }

            if l_prev > 0.0 {
                unsafe { scale_f32_neon(out_row.as_mut_ptr(), 1.0 / l_prev, head_dim) };
            }
        }
    };

    if let Some(p) = pool
        && p.num_threads() > 1
        && total_tasks >= 4
    {
        let chunk = total_tasks.div_ceil(p.num_threads()).max(1);
        p.parallel_for(0, total_tasks, chunk, &|s, e, _| run_range(s, e));
    } else {
        run_range(0, total_tasks);
    }
}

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
    let group_size = (num_heads / num_kv_heads.max(1)).max(1);
    let kv_dim = num_kv_heads * head_dim;

    let run_heads = |start_h: usize, end_h: usize| {
        for h in start_h..end_h {
            let kv_h = h / group_size;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let sh = unsafe {
                std::slice::from_raw_parts_mut(scores.as_ptr().cast_mut().add(h * kv_len), kv_len)
            };
            let outh = unsafe {
                std::slice::from_raw_parts_mut(out.as_ptr().cast_mut().add(h * head_dim), head_dim)
            };

            let mut max_score = -1e30f32;
            match kv_dtype {
                DType::Q8_0 if head_dim.is_multiple_of(MINIAI_BLOCK_SIZE) => {
                    let nb = head_dim / MINIAI_BLOCK_SIZE;
                    let blocks_per_step = kv_dim / MINIAI_BLOCK_SIZE;
                    let k_blocks = unsafe {
                        std::slice::from_raw_parts(
                            k_cache.as_ptr().cast::<BlockQ8_0>(),
                            k_cache.len() / std::mem::size_of::<BlockQ8_0>(),
                        )
                    };
                    for t in 0..kv_len {
                        let kt = &k_blocks[t * blocks_per_step + kv_h * nb..][..nb];
                        let val = unsafe { dot_q8_0_f32_neon(qh.as_ptr(), kt.as_ptr(), nb) } * scale;
                        sh[t] = val;
                        if val > max_score {
                            max_score = val;
                        }
                    }
                }
                DType::Q4_0 if head_dim.is_multiple_of(MINIAI_BLOCK_SIZE) => {
                    let nb = head_dim / MINIAI_BLOCK_SIZE;
                    let blocks_per_step = kv_dim / MINIAI_BLOCK_SIZE;
                    let k_blocks = unsafe {
                        std::slice::from_raw_parts(
                            k_cache.as_ptr().cast::<BlockQ4_0>(),
                            k_cache.len() / std::mem::size_of::<BlockQ4_0>(),
                        )
                    };
                    for t in 0..kv_len {
                        let kt = &k_blocks[t * blocks_per_step + kv_h * nb..][..nb];
                        let val = unsafe { dot_q4_0_f32_neon(qh.as_ptr(), kt.as_ptr(), nb) } * scale;
                        sh[t] = val;
                        if val > max_score {
                            max_score = val;
                        }
                    }
                }
                _ => {
                    let k_f32 = unsafe {
                        std::slice::from_raw_parts(
                            k_cache.as_ptr().cast::<f32>(),
                            k_cache.len() / 4,
                        )
                    };
                    for t in 0..kv_len {
                        let kt = &k_f32[t * kv_dim + kv_h * head_dim..][..head_dim];
                        let val = unsafe { dot_f32_neon(qh.as_ptr(), kt.as_ptr(), head_dim) } * scale;
                        sh[t] = val;
                        if val > max_score {
                            max_score = val;
                        }
                    }
                }
            }

            let mut sum = 0.0f64;
            for v in sh.iter_mut() {
                let ev = (*v - max_score).exp();
                *v = ev;
                sum += ev as f64;
            }
            let inv_sum = if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 };
            unsafe { scale_f32_neon(sh.as_mut_ptr(), inv_sum, sh.len()) };

            outh.fill(0.0);
            match kv_dtype {
                DType::Q8_0 if head_dim.is_multiple_of(MINIAI_BLOCK_SIZE) => {
                    let nb = head_dim / MINIAI_BLOCK_SIZE;
                    let blocks_per_step = kv_dim / MINIAI_BLOCK_SIZE;
                    let v_blocks = unsafe {
                        std::slice::from_raw_parts(
                            v_cache.as_ptr().cast::<BlockQ8_0>(),
                            v_cache.len() / std::mem::size_of::<BlockQ8_0>(),
                        )
                    };
                    for (t, &sc) in sh.iter().enumerate() {
                        if sc == 0.0 {
                            continue;
                        }
                        let vt = &v_blocks[t * blocks_per_step + kv_h * nb..][..nb];
                        unsafe { fmadd_q8_0_neon(outh.as_mut_ptr(), vt.as_ptr(), sc, nb) };
                    }
                }
                DType::Q4_0 if head_dim.is_multiple_of(MINIAI_BLOCK_SIZE) => {
                    let nb = head_dim / MINIAI_BLOCK_SIZE;
                    let blocks_per_step = kv_dim / MINIAI_BLOCK_SIZE;
                    let v_blocks = unsafe {
                        std::slice::from_raw_parts(
                            v_cache.as_ptr().cast::<BlockQ4_0>(),
                            v_cache.len() / std::mem::size_of::<BlockQ4_0>(),
                        )
                    };
                    for (t, &sc) in sh.iter().enumerate() {
                        if sc == 0.0 {
                            continue;
                        }
                        let vt = &v_blocks[t * blocks_per_step + kv_h * nb..][..nb];
                        unsafe { fmadd_q4_0_neon(outh.as_mut_ptr(), vt.as_ptr(), sc, nb) };
                    }
                }
                _ => {
                    let v_f32 = unsafe {
                        std::slice::from_raw_parts(
                            v_cache.as_ptr().cast::<f32>(),
                            v_cache.len() / 4,
                        )
                    };
                    for (t, &sc) in sh.iter().enumerate() {
                        if sc == 0.0 {
                            continue;
                        }
                        let vt = &v_f32[t * kv_dim + kv_h * head_dim..][..head_dim];
                        unsafe { fmadd_f32_neon(outh.as_mut_ptr(), vt.as_ptr(), sc, head_dim) };
                    }
                }
            }
        }
    };

    if let Some(p) = pool
        && p.num_threads() > 1
        && num_heads >= 2
    {
        let chunk = num_heads.div_ceil(p.num_threads()).max(1);
        p.parallel_for(0, num_heads, chunk, &|s, e, _| run_heads(s, e));
    } else {
        run_heads(0, num_heads);
    }
}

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
    let group_size = (num_heads / num_kv_heads.max(1)).max(1);
    let hidden_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let num_q_blocks = q_len.div_ceil(GQA_TILE_BQ);
    let total_tasks = num_heads * num_q_blocks;
    let is_q8 = kv_dtype == DType::Q8_0 && head_dim.is_multiple_of(MINIAI_BLOCK_SIZE);
    let is_q4 = kv_dtype == DType::Q4_0 && head_dim.is_multiple_of(MINIAI_BLOCK_SIZE);
    let nb = head_dim / MINIAI_BLOCK_SIZE;
    let blocks_per_step = kv_dim / MINIAI_BLOCK_SIZE;

    let run_tasks = |start_task: usize, end_task: usize| {
        let mut tile_s = [[0.0f32; GQA_TILE_BKV]; GQA_TILE_BQ];
        let mut m_prev = [-1e30f32; GQA_TILE_BQ];
        let mut l_prev = [0.0f32; GQA_TILE_BQ];
        let mut kv_tmp = vec![0.0f32; head_dim];

        for task in start_task..end_task {
            let h = task / num_q_blocks;
            let qb = task % num_q_blocks;
            let kv_h = h / group_size;
            let q_start = qb * GQA_TILE_BQ;
            let bq = (q_len - q_start).min(GQA_TILE_BQ);
            let max_kv_len = start_pos + q_start + bq;

            for r in 0..bq {
                let out_r = unsafe {
                    std::slice::from_raw_parts_mut(
                        out.as_ptr()
                            .cast_mut()
                            .add((q_start + r) * hidden_dim + h * head_dim),
                        head_dim,
                    )
                };
                out_r.fill(0.0);
                m_prev[r] = -1e30;
                l_prev[r] = 0.0;
            }

            for t_start in (0..max_kv_len).step_by(GQA_TILE_BKV) {
                let bkv = (max_kv_len - t_start).min(GQA_TILE_BKV);
                for b in 0..bkv {
                    let t = t_start + b;
                    let kt_f32: &[f32] = if is_q8 {
                        let k_blocks = unsafe {
                            std::slice::from_raw_parts(
                                k_cache.as_ptr().cast::<BlockQ8_0>(),
                                k_cache.len() / std::mem::size_of::<BlockQ8_0>(),
                            )
                        };
                        dequantize_row_q8_0(
                            &k_blocks[t * blocks_per_step + kv_h * nb..][..nb],
                            &mut kv_tmp,
                        );
                        &kv_tmp
                    } else if is_q4 {
                        let k_blocks = unsafe {
                            std::slice::from_raw_parts(
                                k_cache.as_ptr().cast::<BlockQ4_0>(),
                                k_cache.len() / std::mem::size_of::<BlockQ4_0>(),
                            )
                        };
                        dequantize_row_q4_0(
                            &k_blocks[t * blocks_per_step + kv_h * nb..][..nb],
                            &mut kv_tmp,
                        );
                        &kv_tmp
                    } else {
                        let k_f32 = unsafe {
                            std::slice::from_raw_parts(
                                k_cache.as_ptr().cast::<f32>(),
                                k_cache.len() / 4,
                            )
                        };
                        &k_f32[t * kv_dim + kv_h * head_dim..][..head_dim]
                    };

                    for r in 0..bq {
                        let q_pos = start_pos + q_start + r;
                        if t > q_pos {
                            tile_s[r][b] = -1e9;
                            continue;
                        }
                        let qr = &q[(q_start + r) * hidden_dim + h * head_dim..][..head_dim];
                        let dot = unsafe { dot_f32_neon(qr.as_ptr(), kt_f32.as_ptr(), head_dim) };
                        tile_s[r][b] = dot * scale;
                    }
                }

                for r in 0..bq {
                    let q_pos = start_pos + q_start + r;
                    let out_r = unsafe {
                        std::slice::from_raw_parts_mut(
                            out.as_ptr()
                                .cast_mut()
                                .add((q_start + r) * hidden_dim + h * head_dim),
                            head_dim,
                        )
                    };
                    let mut m_tile = -1e30f32;
                    for b in 0..bkv {
                        if t_start + b <= q_pos && tile_s[r][b] > m_tile {
                            m_tile = tile_s[r][b];
                        }
                    }
                    let m_new = m_prev[r].max(m_tile);
                    let alpha = (m_prev[r] - m_new).exp();
                    unsafe { scale_f32_neon(out_r.as_mut_ptr(), alpha, head_dim) };
                    m_prev[r] = m_new;
                    l_prev[r] *= alpha;
                }

                for b in 0..bkv {
                    let t = t_start + b;
                    let vt_f32: &[f32] = if is_q8 {
                        let v_blocks = unsafe {
                            std::slice::from_raw_parts(
                                v_cache.as_ptr().cast::<BlockQ8_0>(),
                                v_cache.len() / std::mem::size_of::<BlockQ8_0>(),
                            )
                        };
                        dequantize_row_q8_0(
                            &v_blocks[t * blocks_per_step + kv_h * nb..][..nb],
                            &mut kv_tmp,
                        );
                        &kv_tmp
                    } else if is_q4 {
                        let v_blocks = unsafe {
                            std::slice::from_raw_parts(
                                v_cache.as_ptr().cast::<BlockQ4_0>(),
                                v_cache.len() / std::mem::size_of::<BlockQ4_0>(),
                            )
                        };
                        dequantize_row_q4_0(
                            &v_blocks[t * blocks_per_step + kv_h * nb..][..nb],
                            &mut kv_tmp,
                        );
                        &kv_tmp
                    } else {
                        let v_f32 = unsafe {
                            std::slice::from_raw_parts(
                                v_cache.as_ptr().cast::<f32>(),
                                v_cache.len() / 4,
                            )
                        };
                        &v_f32[t * kv_dim + kv_h * head_dim..][..head_dim]
                    };

                    for r in 0..bq {
                        let q_pos = start_pos + q_start + r;
                        if t > q_pos {
                            continue;
                        }
                        let p = (tile_s[r][b] - m_prev[r]).exp();
                        l_prev[r] += p;
                        let out_r = unsafe {
                            std::slice::from_raw_parts_mut(
                                out.as_ptr()
                                    .cast_mut()
                                    .add((q_start + r) * hidden_dim + h * head_dim),
                                head_dim,
                            )
                        };
                        unsafe { fmadd_f32_neon(out_r.as_mut_ptr(), vt_f32.as_ptr(), p, head_dim) };
                    }
                }
            }

            for r in 0..bq {
                if l_prev[r] > 0.0 {
                    let out_r = unsafe {
                        std::slice::from_raw_parts_mut(
                            out.as_ptr()
                                .cast_mut()
                                .add((q_start + r) * hidden_dim + h * head_dim),
                            head_dim,
                        )
                    };
                    unsafe { scale_f32_neon(out_r.as_mut_ptr(), 1.0 / l_prev[r], head_dim) };
                }
            }
        }
    };

    if let Some(p) = pool
        && p.num_threads() > 1
        && total_tasks >= 4
    {
        let chunk = total_tasks.div_ceil(p.num_threads()).max(1);
        p.parallel_for(0, total_tasks, chunk, &|s, e, _| run_tasks(s, e));
    } else {
        run_tasks(0, total_tasks);
    }
}
