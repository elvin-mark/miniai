use crate::format::{DType, MINIAI_BLOCK_SIZE};
use crate::kernels::quant::{dequantize_row_q4_0, dequantize_row_q8_0};
use crate::tensor::{BlockQ4_0, BlockQ8_0};
use crate::threadpool::ThreadPool;

const ATTN_TILE_BC: usize = 64;
const GQA_TILE_BQ: usize = 8;
const GQA_TILE_BKV: usize = 32;

/// Leaf vector operations for attention kernels, implemented per SIMD/scalar backend.
pub trait AttentionOps {
    /// # Safety
    /// Caller guarantees `a` and `b` are valid for `len` floats and backend CPU features are available.
    unsafe fn dot_f32(a: *const f32, b: *const f32, len: usize) -> f32;

    /// # Safety
    /// Caller guarantees `out` and `src` are valid for `len` floats and backend CPU features are available.
    unsafe fn fmadd_f32(out: *mut f32, src: *const f32, scale: f32, len: usize);

    /// # Safety
    /// Caller guarantees `out` is valid for `len` floats and backend CPU features are available.
    unsafe fn scale_f32(out: *mut f32, scale: f32, len: usize);

    /// # Safety
    /// Caller guarantees `q` has `nb * 32` floats and `k_blocks` has `nb` blocks.
    #[inline]
    unsafe fn dot_q8_0_f32(q: *const f32, k_blocks: *const BlockQ8_0, nb: usize) -> f32 {
        // SAFETY: Caller guarantees valid slices of length `nb * 32` and `nb`.
        unsafe {
            let qh = std::slice::from_raw_parts(q, nb * MINIAI_BLOCK_SIZE);
            let kt = std::slice::from_raw_parts(k_blocks, nb);
            let mut dot = 0.0f32;
            for (b, blk) in kt.iter().enumerate() {
                let q_blk = &qh[b * MINIAI_BLOCK_SIZE..(b + 1) * MINIAI_BLOCK_SIZE];
                let mut s = 0.0f32;
                for i in 0..MINIAI_BLOCK_SIZE {
                    s += q_blk[i] * (blk.qs[i] as f32);
                }
                dot += s * blk.d;
            }
            dot
        }
    }

    /// # Safety
    /// Caller guarantees `out` has `nb * 32` floats and `v_blocks` has `nb` blocks.
    #[inline]
    unsafe fn fmadd_q8_0(out: *mut f32, v_blocks: *const BlockQ8_0, sc: f32, nb: usize) {
        // SAFETY: Caller guarantees valid slices of length `nb * 32` and `nb`.
        unsafe {
            let outh = std::slice::from_raw_parts_mut(out, nb * MINIAI_BLOCK_SIZE);
            let vt = std::slice::from_raw_parts(v_blocks, nb);
            for (b, blk) in vt.iter().enumerate() {
                let eff = sc * blk.d;
                let o_blk = &mut outh[b * MINIAI_BLOCK_SIZE..(b + 1) * MINIAI_BLOCK_SIZE];
                for i in 0..MINIAI_BLOCK_SIZE {
                    o_blk[i] += eff * (blk.qs[i] as f32);
                }
            }
        }
    }

    /// # Safety
    /// Caller guarantees `q` has `nb * 32` floats and `k_blocks` has `nb` blocks.
    #[inline]
    unsafe fn dot_q4_0_f32(q: *const f32, k_blocks: *const BlockQ4_0, nb: usize) -> f32 {
        const HALF: usize = MINIAI_BLOCK_SIZE / 2;
        // SAFETY: Caller guarantees valid slices of length `nb * 32` and `nb`.
        unsafe {
            let qh = std::slice::from_raw_parts(q, nb * MINIAI_BLOCK_SIZE);
            let kt = std::slice::from_raw_parts(k_blocks, nb);
            let mut dot = 0.0f32;
            for (b, blk) in kt.iter().enumerate() {
                let q_blk = &qh[b * MINIAI_BLOCK_SIZE..(b + 1) * MINIAI_BLOCK_SIZE];
                let mut s = 0.0f32;
                for i in 0..HALF {
                    let byte = blk.qs[i];
                    let q0 = ((byte & 0x0F) as i32 - 8) as f32;
                    let q1 = ((byte >> 4) as i32 - 8) as f32;
                    s += q_blk[i] * q0 + q_blk[i + HALF] * q1;
                }
                dot += s * blk.d;
            }
            dot
        }
    }

    /// # Safety
    /// Caller guarantees `out` has `nb * 32` floats and `v_blocks` has `nb` blocks.
    #[inline]
    unsafe fn fmadd_q4_0(out: *mut f32, v_blocks: *const BlockQ4_0, sc: f32, nb: usize) {
        const HALF: usize = MINIAI_BLOCK_SIZE / 2;
        // SAFETY: Caller guarantees valid slices of length `nb * 32` and `nb`.
        unsafe {
            let outh = std::slice::from_raw_parts_mut(out, nb * MINIAI_BLOCK_SIZE);
            let vt = std::slice::from_raw_parts(v_blocks, nb);
            for (b, blk) in vt.iter().enumerate() {
                let eff = sc * blk.d;
                let o_blk = &mut outh[b * MINIAI_BLOCK_SIZE..(b + 1) * MINIAI_BLOCK_SIZE];
                for i in 0..HALF {
                    let byte = blk.qs[i];
                    let q0 = ((byte & 0x0F) as i32 - 8) as f32;
                    let q1 = ((byte >> 4) as i32 - 8) as f32;
                    o_blk[i] += eff * q0;
                    o_blk[i + HALF] += eff * q1;
                }
            }
        }
    }

    /// # Safety
    /// Caller guarantees backend CPU features are available.
    #[inline]
    unsafe fn softmax_scores(sh: &mut [f32], max_score: f32) {
        let mut sum = 0.0f64;
        for v in sh.iter_mut() {
            let ev = (*v - max_score).exp();
            *v = ev;
            sum += ev as f64;
        }
        let inv_sum = if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 };
        // SAFETY: `sh` is a valid mutable slice of `sh.len()` floats.
        unsafe { Self::scale_f32(sh.as_mut_ptr(), inv_sum, sh.len()) };
    }
}

#[inline]
fn load_kv_row_f32<'a>(
    cache: &'a [u8],
    is_q8: bool,
    is_q4: bool,
    t: usize,
    kv_h: usize,
    nb: usize,
    blocks_per_step: usize,
    kv_dim: usize,
    head_dim: usize,
    kv_tmp: &'a mut [f32],
) -> &'a [f32] {
    if is_q8 {
        // SAFETY: `cache` stores `BlockQ8_0` blocks when `is_q8` is true.
        let blocks = unsafe {
            std::slice::from_raw_parts(
                cache.as_ptr().cast::<BlockQ8_0>(),
                cache.len() / std::mem::size_of::<BlockQ8_0>(),
            )
        };
        dequantize_row_q8_0(&blocks[t * blocks_per_step + kv_h * nb..][..nb], kv_tmp);
        kv_tmp
    } else if is_q4 {
        // SAFETY: `cache` stores `BlockQ4_0` blocks when `is_q4` is true.
        let blocks = unsafe {
            std::slice::from_raw_parts(
                cache.as_ptr().cast::<BlockQ4_0>(),
                cache.len() / std::mem::size_of::<BlockQ4_0>(),
            )
        };
        dequantize_row_q4_0(&blocks[t * blocks_per_step + kv_h * nb..][..nb], kv_tmp);
        kv_tmp
    } else {
        // SAFETY: `cache` stores `f32` elements otherwise.
        let vals = unsafe {
            std::slice::from_raw_parts(cache.as_ptr().cast::<f32>(), cache.len() / 4)
        };
        &vals[t * kv_dim + kv_h * head_dim..][..head_dim]
    }
}

/// # Safety
/// Caller must ensure `Ops` CPU features are supported on the current machine.
#[allow(clippy::too_many_arguments)]
pub unsafe fn attention_impl<Ops: AttentionOps>(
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
                    // SAFETY: `q_row` and `k_row` have length `head_dim`.
                    let dot = unsafe { Ops::dot_f32(q_row.as_ptr(), k_row.as_ptr(), head_dim) };
                    let mut val = dot * scale;
                    if let Some(m) = mask {
                        val += m[i * kv_len + j];
                    }
                    tile_s[b_idx] = val;
                    if val > m_tile {
                        m_tile = val;
                    }
                }

                if m_tile <= -1e20 {
                    continue;
                }

                let mut l_tile = 0.0f32;
                for b_idx in 0..bc {
                    let j = j_start + b_idx;
                    if causal && j > i {
                        tile_s[b_idx] = 0.0;
                    } else {
                        let ev = (tile_s[b_idx] - m_tile).exp();
                        tile_s[b_idx] = ev;
                        l_tile += ev;
                    }
                }

                let m_new = m_prev.max(m_tile);
                let alpha = if l_prev > 0.0 {
                    (m_prev - m_new).exp()
                } else {
                    0.0
                };
                let beta = (m_tile - m_new).exp();
                let l_new = l_prev * alpha + l_tile * beta;

                if alpha != 1.0 {
                    // SAFETY: `out_row` has length `head_dim`.
                    unsafe { Ops::scale_f32(out_row.as_mut_ptr(), alpha, head_dim) };
                }
                for b_idx in 0..bc {
                    let w = tile_s[b_idx] * beta;
                    if w == 0.0 {
                        continue;
                    }
                    let v_row = &v_head[(j_start + b_idx) * head_dim..(j_start + b_idx + 1) * head_dim];
                    // SAFETY: `out_row` and `v_row` have length `head_dim`.
                    unsafe { Ops::fmadd_f32(out_row.as_mut_ptr(), v_row.as_ptr(), w, head_dim) };
                }
                m_prev = m_new;
                l_prev = l_new;
            }

            if l_prev > 0.0 {
                // SAFETY: `out_row` has length `head_dim`.
                unsafe { Ops::scale_f32(out_row.as_mut_ptr(), 1.0 / l_prev, head_dim) };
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
/// Caller must ensure `Ops` CPU features are supported on the current machine.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gqa_step_impl<Ops: AttentionOps>(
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
                    // SAFETY: `k_cache` stores `BlockQ8_0` blocks.
                    let k_blocks = unsafe {
                        std::slice::from_raw_parts(
                            k_cache.as_ptr().cast::<BlockQ8_0>(),
                            k_cache.len() / std::mem::size_of::<BlockQ8_0>(),
                        )
                    };
                    for t in 0..kv_len {
                        let kt = &k_blocks[t * blocks_per_step + kv_h * nb..][..nb];
                        // SAFETY: `qh` has `nb * 32` floats and `kt` has `nb` blocks.
                        let dot = unsafe { Ops::dot_q8_0_f32(qh.as_ptr(), kt.as_ptr(), nb) };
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
                    // SAFETY: `k_cache` stores `BlockQ4_0` blocks.
                    let k_blocks = unsafe {
                        std::slice::from_raw_parts(
                            k_cache.as_ptr().cast::<BlockQ4_0>(),
                            k_cache.len() / std::mem::size_of::<BlockQ4_0>(),
                        )
                    };
                    for t in 0..kv_len {
                        let kt = &k_blocks[t * blocks_per_step + kv_h * nb..][..nb];
                        // SAFETY: `qh` has `nb * 32` floats and `kt` has `nb` blocks.
                        let dot = unsafe { Ops::dot_q4_0_f32(qh.as_ptr(), kt.as_ptr(), nb) };
                        let val = dot * scale;
                        sh[t] = val;
                        if val > max_score {
                            max_score = val;
                        }
                    }
                }
                _ => {
                    // SAFETY: `k_cache` stores `f32` elements.
                    let k_f32 = unsafe {
                        std::slice::from_raw_parts(
                            k_cache.as_ptr().cast::<f32>(),
                            k_cache.len() / 4,
                        )
                    };
                    for t in 0..kv_len {
                        let kt = &k_f32[t * kv_dim + kv_h * head_dim..][..head_dim];
                        // SAFETY: `qh` and `kt` have length `head_dim`.
                        let dot = unsafe { Ops::dot_f32(qh.as_ptr(), kt.as_ptr(), head_dim) };
                        let val = dot * scale;
                        sh[t] = val;
                        if val > max_score {
                            max_score = val;
                        }
                    }
                }
            }

            // SAFETY: Backend CPU features are guaranteed by caller.
            unsafe { Ops::softmax_scores(sh, max_score) };

            outh.fill(0.0);
            match kv_dtype {
                DType::Q8_0 if head_dim.is_multiple_of(MINIAI_BLOCK_SIZE) => {
                    let nb = head_dim / MINIAI_BLOCK_SIZE;
                    let blocks_per_step = kv_dim / MINIAI_BLOCK_SIZE;
                    // SAFETY: `v_cache` stores `BlockQ8_0` blocks.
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
                        // SAFETY: `outh` has `nb * 32` floats and `vt` has `nb` blocks.
                        unsafe { Ops::fmadd_q8_0(outh.as_mut_ptr(), vt.as_ptr(), sc, nb) };
                    }
                }
                DType::Q4_0 if head_dim.is_multiple_of(MINIAI_BLOCK_SIZE) => {
                    let nb = head_dim / MINIAI_BLOCK_SIZE;
                    let blocks_per_step = kv_dim / MINIAI_BLOCK_SIZE;
                    // SAFETY: `v_cache` stores `BlockQ4_0` blocks.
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
                        // SAFETY: `outh` has `nb * 32` floats and `vt` has `nb` blocks.
                        unsafe { Ops::fmadd_q4_0(outh.as_mut_ptr(), vt.as_ptr(), sc, nb) };
                    }
                }
                _ => {
                    // SAFETY: `v_cache` stores `f32` elements.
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
                        // SAFETY: `outh` and `vt` have length `head_dim`.
                        unsafe { Ops::fmadd_f32(outh.as_mut_ptr(), vt.as_ptr(), sc, head_dim) };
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
/// Caller must ensure `Ops` CPU features are supported on the current machine.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gqa_prefill_impl<Ops: AttentionOps>(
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

            // Helper to access disjoint output row `(q_start + r, h)` owned by this task.
            let out_row_mut = |r: usize| -> &mut [f32] {
                // SAFETY: Each task `(h, qb)` owns a disjoint `(q_start..q_start+bq, h)` block in `out`.
                unsafe {
                    std::slice::from_raw_parts_mut(
                        out.as_ptr()
                            .cast_mut()
                            .add((q_start + r) * hidden_dim + h * head_dim),
                        head_dim,
                    )
                }
            };

            for r in 0..bq {
                out_row_mut(r).fill(0.0);
                m_prev[r] = -1e30;
                l_prev[r] = 0.0;
            }

            for t_start in (0..max_kv_len).step_by(GQA_TILE_BKV) {
                let bkv = (max_kv_len - t_start).min(GQA_TILE_BKV);
                for b in 0..bkv {
                    let t = t_start + b;
                    let kt_f32 = load_kv_row_f32(
                        k_cache,
                        is_q8,
                        is_q4,
                        t,
                        kv_h,
                        nb,
                        blocks_per_step,
                        kv_dim,
                        head_dim,
                        &mut kv_tmp,
                    );

                    for r in 0..bq {
                        let q_pos = start_pos + q_start + r;
                        if t > q_pos {
                            tile_s[r][b] = -1e30;
                            continue;
                        }
                        let qr = &q[(q_start + r) * hidden_dim + h * head_dim..][..head_dim];
                        // SAFETY: `qr` and `kt_f32` have length `head_dim`.
                        let dot = unsafe { Ops::dot_f32(qr.as_ptr(), kt_f32.as_ptr(), head_dim) };
                        tile_s[r][b] = dot * scale;
                    }
                }

                let mut beta = [0.0f32; GQA_TILE_BQ];
                for r in 0..bq {
                    let q_pos = start_pos + q_start + r;
                    let mut m_tile = -1e30f32;
                    for b in 0..bkv {
                        if t_start + b <= q_pos && tile_s[r][b] > m_tile {
                            m_tile = tile_s[r][b];
                        }
                    }
                    if m_tile <= -1e20 {
                        beta[r] = 0.0;
                        continue;
                    }
                    let mut l_tile = 0.0f32;
                    for b in 0..bkv {
                        if t_start + b > q_pos {
                            tile_s[r][b] = 0.0;
                        } else {
                            let ev = (tile_s[r][b] - m_tile).exp();
                            tile_s[r][b] = ev;
                            l_tile += ev;
                        }
                    }
                    let m_new = m_prev[r].max(m_tile);
                    let alpha = if l_prev[r] > 0.0 {
                        (m_prev[r] - m_new).exp()
                    } else {
                        0.0
                    };
                    beta[r] = (m_tile - m_new).exp();
                    l_prev[r] = l_prev[r] * alpha + l_tile * beta[r];
                    m_prev[r] = m_new;

                    if alpha != 1.0 {
                        let out_r = out_row_mut(r);
                        // SAFETY: `out_r` has length `head_dim`.
                        unsafe { Ops::scale_f32(out_r.as_mut_ptr(), alpha, head_dim) };
                    }
                }

                for b in 0..bkv {
                    let t = t_start + b;
                    let vt_f32 = load_kv_row_f32(
                        v_cache,
                        is_q8,
                        is_q4,
                        t,
                        kv_h,
                        nb,
                        blocks_per_step,
                        kv_dim,
                        head_dim,
                        &mut kv_tmp,
                    );

                    for r in 0..bq {
                        let w = tile_s[r][b] * beta[r];
                        if w == 0.0 {
                            continue;
                        }
                        let out_r = out_row_mut(r);
                        // SAFETY: `out_r` and `vt_f32` have length `head_dim`.
                        unsafe { Ops::fmadd_f32(out_r.as_mut_ptr(), vt_f32.as_ptr(), w, head_dim) };
                    }
                }
            }

            for r in 0..bq {
                if l_prev[r] > 0.0 {
                    let out_r = out_row_mut(r);
                    // SAFETY: `out_r` has length `head_dim`.
                    unsafe { Ops::scale_f32(out_r.as_mut_ptr(), 1.0 / l_prev[r], head_dim) };
                }
            }
        }
    };

    if let Some(p) = pool
        && p.num_threads() > 1
        && total_tasks >= 2
    {
        let chunk = total_tasks.div_ceil(p.num_threads()).max(1);
        p.parallel_for(0, total_tasks, chunk, &|s, e, _| run_tasks(s, e));
    } else {
        run_tasks(0, total_tasks);
    }
}
