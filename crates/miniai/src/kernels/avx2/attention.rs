#![cfg(target_arch = "x86_64")]

use super::norm_act::{exp256_ps, hsum256_ps};
use crate::format::{DType, MINIAI_BLOCK_SIZE};
use crate::kernels::quant::{dequantize_row_q4_0, dequantize_row_q8_0};
use crate::tensor::{BlockQ4_0, BlockQ8_0};
use crate::threadpool::ThreadPool;
use std::arch::x86_64::*;

const ATTN_TILE_BC: usize = 64;
const GQA_TILE_BQ: usize = 8;
const GQA_TILE_BKV: usize = 32;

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
    // SAFETY: `blk.qs` has 16 bytes.
    unsafe {
        let mask256 = _mm256_set1_epi8(0x0F);
        let offset256 = _mm256_set1_epi8(8);
        let raw = _mm_loadu_si128(blk.qs.as_ptr().cast::<__m128i>());
        let hi = _mm_srli_epi16::<4>(raw);
        let r256 = _mm256_set_m128i(hi, raw);
        _mm256_sub_epi8(_mm256_and_si256(r256, mask256), offset256)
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

/// # Safety
/// Must only be called when AVX2+FMA is supported.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn attention(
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
            // SAFETY: Each task `(b, h, i)` writes to a disjoint `out_row`.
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
                    // SAFETY: `q_row` and `k_row` have `head_dim` elements and AVX2+FMA is active.
                    let dot = unsafe { dot_f32_avx2(q_row.as_ptr(), k_row.as_ptr(), head_dim) };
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
                // SAFETY: `out_row` has `head_dim` elements and AVX2+FMA is active.
                unsafe { scale_f32_avx2(out_row.as_mut_ptr(), alpha, head_dim) };

                let mut l_tile = 0.0f32;
                for b_idx in 0..bc {
                    let j = j_start + b_idx;
                    if causal && j > i {
                        continue;
                    }
                    let p = (tile_s[b_idx] - m_new).exp();
                    l_tile += p;
                    let v_row = &v_head[j * head_dim..(j + 1) * head_dim];
                    // SAFETY: `out_row` and `v_row` have `head_dim` elements.
                    unsafe { fmadd_f32_avx2(out_row.as_mut_ptr(), v_row.as_ptr(), p, head_dim) };
                }

                l_prev = l_prev * alpha + l_tile;
                m_prev = m_new;
            }

            if l_prev > 0.0 {
                // SAFETY: `out_row` has `head_dim` elements.
                unsafe { scale_f32_avx2(out_row.as_mut_ptr(), 1.0 / l_prev, head_dim) };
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

/// # Safety
/// Must only be called when AVX2+FMA is supported.
#[target_feature(enable = "avx2,fma")]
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
    let group_size = (num_heads / num_kv_heads.max(1)).max(1);
    let kv_dim = num_kv_heads * head_dim;

    let run_heads = |start_h: usize, end_h: usize| {
        for h in start_h..end_h {
            let kv_h = h / group_size;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            // SAFETY: Each head `h` owns disjoint `sh` and `outh` slices.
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
                        let dot = unsafe { dot_q8_0_f32_avx2(qh.as_ptr(), kt.as_ptr(), nb) };
                        let val = dot * scale;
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
                        let dot = unsafe { dot_q4_0_f32_avx2(qh.as_ptr(), kt.as_ptr(), nb) };
                        let val = dot * scale;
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
                        let dot = unsafe { dot_f32_avx2(qh.as_ptr(), kt.as_ptr(), head_dim) };
                        let val = dot * scale;
                        sh[t] = val;
                        if val > max_score {
                            max_score = val;
                        }
                    }
                }
            }

            // SAFETY: `sh` is valid and AVX2+FMA is supported.
            unsafe { softmax_scores_avx2(sh, max_score) };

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
                        unsafe { fmadd_q8_0_avx2(outh.as_mut_ptr(), vt.as_ptr(), sc, nb) };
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
                        unsafe { fmadd_q4_0_avx2(outh.as_mut_ptr(), vt.as_ptr(), sc, nb) };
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
                        unsafe { fmadd_f32_avx2(outh.as_mut_ptr(), vt.as_ptr(), sc, head_dim) };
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

/// # Safety
/// Must only be called when AVX2+FMA is supported.
#[target_feature(enable = "avx2,fma")]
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
                        let dot = unsafe { dot_f32_avx2(qr.as_ptr(), kt_f32.as_ptr(), head_dim) };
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
                    unsafe { scale_f32_avx2(out_r.as_mut_ptr(), alpha, head_dim) };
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
                        unsafe { fmadd_f32_avx2(out_r.as_mut_ptr(), vt_f32.as_ptr(), p, head_dim) };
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
                    unsafe { scale_f32_avx2(out_r.as_mut_ptr(), 1.0 / l_prev[r], head_dim) };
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
