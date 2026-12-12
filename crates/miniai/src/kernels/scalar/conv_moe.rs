use crate::kernels::gemm;
use crate::tensor::Weight;
use crate::threadpool::ThreadPool;

pub fn conv1d_dilated(
    out: &mut [f32],
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    in_channels: usize,
    out_channels: usize,
    in_len: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    pool: Option<&ThreadPool>,
) {
    let out_len = (in_len + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    let run_oc = |start_oc: usize, end_oc: usize| {
        for oc in start_oc..end_oc {
            let b_val = bias.map_or(0.0, |b| b[oc]);
            // SAFETY: Each `oc` writes to disjoint `out[oc * out_len .. (oc + 1) * out_len]`.
            let out_row = unsafe {
                std::slice::from_raw_parts_mut(out.as_ptr().cast_mut().add(oc * out_len), out_len)
            };
            out_row.fill(b_val);
            if stride == 1 {
                for ic in 0..in_channels {
                    let w_ic = &weight[(oc * in_channels + ic) * kernel_size..][..kernel_size];
                    let in_ic = &input[ic * in_len..(ic + 1) * in_len];
                    for (k, &w_val) in w_ic.iter().enumerate() {
                        if w_val == 0.0 {
                            continue;
                        }
                        let shift = (k * dilation) as isize - padding as isize;
                        let t_start = (-shift).max(0) as usize;
                        let t_end = ((in_len as isize - shift).min(out_len as isize)).max(0) as usize;
                        if t_start >= t_end {
                            continue;
                        }
                        let src_start = (t_start as isize + shift) as usize;
                        let len = t_end - t_start;
                        let dst = &mut out_row[t_start..t_end];
                        let src = &in_ic[src_start..src_start + len];
                        for (d, &s) in dst.iter_mut().zip(src.iter()) {
                            *d += s * w_val;
                        }
                    }
                }
            } else {
                for ic in 0..in_channels {
                    let w_row = &weight[(oc * in_channels + ic) * kernel_size..][..kernel_size];
                    let in_row = &input[ic * in_len..(ic + 1) * in_len];
                    for (ot, out_val) in out_row.iter_mut().enumerate() {
                        let base = ot * stride;
                        let mut sum = 0.0f32;
                        for (k, &w_val) in w_row.iter().enumerate() {
                            let pos = (base + k * dilation) as isize - padding as isize;
                            if pos >= 0 && (pos as usize) < in_len {
                                sum += in_row[pos as usize] * w_val;
                            }
                        }
                        *out_val += sum;
                    }
                }
            }
        }
    };

    if let Some(p) = pool
        && p.num_threads() > 1
        && out_channels >= 4
    {
        let chunk = out_channels.div_ceil(p.num_threads()).max(1);
        p.parallel_for(0, out_channels, chunk, &|s, e, _| run_oc(s, e));
    } else {
        run_oc(0, out_channels);
    }
}

pub fn conv1d(
    out: &mut [f32],
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    in_channels: usize,
    out_channels: usize,
    in_len: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    pool: Option<&ThreadPool>,
) {
    conv1d_dilated(
        out,
        input,
        weight,
        bias,
        in_channels,
        out_channels,
        in_len,
        kernel_size,
        stride,
        padding,
        1,
        pool,
    );
}

pub fn conv_transpose1d(
    out: &mut [f32],
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    in_channels: usize,
    out_channels: usize,
    in_len: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    groups: usize,
    pool: Option<&ThreadPool>,
) {
    let out_len = (in_len - 1) * stride + kernel_size - 2 * padding;
    let in_per_grp = in_channels / groups.max(1);
    let out_per_grp = out_channels / groups.max(1);

    let run_oc = |start_oc: usize, end_oc: usize| {
        for oc in start_oc..end_oc {
            let g = oc / out_per_grp;
            let oc_g = oc % out_per_grp;
            let b_val = bias.map_or(0.0, |b| b[oc]);
            // SAFETY: Each `oc` owns disjoint output slice.
            let out_row = unsafe {
                std::slice::from_raw_parts_mut(out.as_ptr().cast_mut().add(oc * out_len), out_len)
            };
            out_row.fill(b_val);

            for ic_g in 0..in_per_grp {
                let ic = g * in_per_grp + ic_g;
                let w_row = &weight[(ic * out_per_grp + oc_g) * kernel_size..][..kernel_size];
                let in_row = &input[ic * in_len..(ic + 1) * in_len];
                for it in 0..in_len {
                    let v = in_row[it];
                    let base = it * stride;
                    for k in 0..kernel_size {
                        let opos = (base + k) as isize - padding as isize;
                        if opos >= 0 && (opos as usize) < out_len {
                            out_row[opos as usize] += v * w_row[k];
                        }
                    }
                }
            }
        }
    };

    if let Some(p) = pool
        && p.num_threads() > 1
        && out_channels >= 4
    {
        let chunk = out_channels.div_ceil(p.num_threads()).max(1);
        p.parallel_for(0, out_channels, chunk, &|s, e, _| run_oc(s, e));
    } else {
        run_oc(0, out_channels);
    }
}

pub fn snake1d_range(
    x: &mut [f32],
    alpha: &[f32],
    start_c: usize,
    end_c: usize,
    len: usize,
) {
    for (c, &a) in alpha.iter().enumerate().take(end_c).skip(start_c) {
        let inv_a = if a.abs() > 1e-9 { 1.0 / a } else { 1.0 };
        let row = &mut x[c * len..(c + 1) * len];
        for v in row.iter_mut() {
            let s = (a * *v).sin();
            *v += inv_a * (s * s);
        }
    }
}

pub fn snake1d(x: &mut [f32], alpha: &[f32], channels: usize, len: usize) {
    snake1d_range(x, alpha, 0, channels, len);
}

pub fn instance_norm_1d(
    in_out: &mut [f32],
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    channels: usize,
    len: usize,
    eps: f32,
) {
    for c in 0..channels {
        let row = &mut in_out[c * len..(c + 1) * len];
        let mean = (row.iter().map(|&v| v as f64).sum::<f64>() / len as f64) as f32;
        let var = (row
            .iter()
            .map(|&v| {
                let d = (v - mean) as f64;
                d * d
            })
            .sum::<f64>()
            / len as f64) as f32;
        let inv_std = 1.0 / (var + eps).sqrt();
        let g = gamma.map_or(1.0, |gv| gv[c]);
        let b = beta.map_or(0.0, |bv| bv[c]);
        for v in row.iter_mut() {
            *v = (*v - mean) * inv_std * g + b;
        }
    }
}

pub fn sinusoidal_pos_embedding(out: &mut [f32], max_len: usize, dim: usize) {
    let half = dim / 2;
    let log_timescale = 10000.0f32.ln() / (half.saturating_sub(1).max(1) as f32);
    for pos in 0..max_len {
        for i in 0..half {
            let inv_t = (-(i as f32) * log_timescale).exp();
            let angle = pos as f32 * inv_t;
            out[pos * dim + i] = angle.sin();
            out[pos * dim + half + i] = angle.cos();
        }
    }
}

pub fn leaky_relu(x: &mut [f32], negative_slope: f32) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v *= negative_slope;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lstm_single_direction(
    out: &mut [f32],
    input: &[f32],
    w_ih: &[f32],
    w_hh: &[f32],
    b_ih: Option<&[f32]>,
    b_hh: Option<&[f32]>,
    seq_len: usize,
    in_dim: usize,
    hidden_dim: usize,
    reverse: bool,
) {
    let total_hid = 2 * hidden_dim;
    let gates_dim = 4 * hidden_dim;
    let mut h = vec![0.0f32; hidden_dim];
    let mut c = vec![0.0f32; hidden_dim];
    let mut gates = vec![0.0f32; gates_dim];

    for step in 0..seq_len {
        let t = if reverse { seq_len - 1 - step } else { step };
        let x_t = &input[t * in_dim..(t + 1) * in_dim];

        for g in 0..gates_dim {
            let mut val = b_ih.map_or(0.0, |b| b[g]) + b_hh.map_or(0.0, |b| b[g]);
            let w_ih_row = &w_ih[g * in_dim..(g + 1) * in_dim];
            for j in 0..in_dim {
                val += w_ih_row[j] * x_t[j];
            }
            let w_hh_row = &w_hh[g * hidden_dim..(g + 1) * hidden_dim];
            for j in 0..hidden_dim {
                val += w_hh_row[j] * h[j];
            }
            gates[g] = val;
        }

        let g_i = &gates[0..hidden_dim];
        let g_f = &gates[hidden_dim..2 * hidden_dim];
        let g_g = &gates[2 * hidden_dim..3 * hidden_dim];
        let g_o = &gates[3 * hidden_dim..4 * hidden_dim];
        let out_offset = if reverse { hidden_dim } else { 0 };
        let out_t = &mut out[t * total_hid + out_offset..t * total_hid + out_offset + hidden_dim];

        for d in 0..hidden_dim {
            let i_val = 1.0 / (1.0 + (-g_i[d]).exp());
            let f_val = 1.0 / (1.0 + (-g_f[d]).exp());
            let g_val = g_g[d].tanh();
            let o_val = 1.0 / (1.0 + (-g_o[d]).exp());
            c[d] = f_val * c[d] + i_val * g_val;
            h[d] = o_val * c[d].tanh();
            out_t[d] = h[d];
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn bilstm(
    out: &mut [f32],
    input: &[f32],
    w_ih_fwd: &[f32],
    w_hh_fwd: &[f32],
    b_ih_fwd: Option<&[f32]>,
    b_hh_fwd: Option<&[f32]>,
    w_ih_rev: &[f32],
    w_hh_rev: &[f32],
    b_ih_rev: Option<&[f32]>,
    b_hh_rev: Option<&[f32]>,
    seq_len: usize,
    in_dim: usize,
    hidden_dim: usize,
    pool: Option<&ThreadPool>,
) {
    if seq_len == 0 || in_dim == 0 || hidden_dim == 0 {
        return;
    }
    if let Some(p) = pool
        && p.num_threads() > 1
    {
        let out_ptr = out.as_mut_ptr() as usize;
        let out_len = out.len();
        p.parallel_for(0, 2, 1, &|start, end, _| {
            for dir in start..end {
                // SAFETY: forward writes `0..hidden_dim` and reverse writes `hidden_dim..2*hidden_dim`
                // of each `[2 * hidden_dim]` row in `out`, which are strictly disjoint.
                let out_slice =
                    unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f32, out_len) };
                if dir == 0 {
                    lstm_single_direction(
                        out_slice, input, w_ih_fwd, w_hh_fwd, b_ih_fwd, b_hh_fwd, seq_len, in_dim,
                        hidden_dim, false,
                    );
                } else {
                    lstm_single_direction(
                        out_slice, input, w_ih_rev, w_hh_rev, b_ih_rev, b_hh_rev, seq_len, in_dim,
                        hidden_dim, true,
                    );
                }
            }
        });
        return;
    }
    lstm_single_direction(
        out, input, w_ih_fwd, w_hh_fwd, b_ih_fwd, b_hh_fwd, seq_len, in_dim, hidden_dim, false,
    );
    lstm_single_direction(
        out, input, w_ih_rev, w_hh_rev, b_ih_rev, b_hh_rev, seq_len, in_dim, hidden_dim, true,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn moe_route_topk(
    hidden_state: &[f32],
    router_weight: Weight<'_>,
    expert_bias: Option<&[f32]>,
    num_experts: usize,
    hidden_dim: usize,
    top_k: usize,
    norm_topk_prob: bool,
    out_indices: &mut [usize],
    out_weights: &mut [f32],
) {
    if num_experts == 0 || top_k == 0 {
        return;
    }
    let k = top_k.min(num_experts).min(out_indices.len()).min(out_weights.len());

    let mut stack_probs = [0.0f32; 256];
    let mut stack_scores = [0.0f32; 256];
    let mut heap_probs = Vec::new();
    let mut heap_scores = Vec::new();
    let (probs, scores): (&mut [f32], &mut [f32]) = if num_experts <= 256 {
        (&mut stack_probs[..num_experts], &mut stack_scores[..num_experts])
    } else {
        heap_probs.resize(num_experts, 0.0);
        heap_scores.resize(num_experts, 0.0);
        (&mut heap_probs, &mut heap_scores)
    };

    gemm(
        probs,
        hidden_state,
        router_weight,
        None,
        1,
        num_experts,
        hidden_dim,
        None,
    );

    for e in 0..num_experts {
        let p = 1.0 / (1.0 + (-probs[e]).exp());
        probs[e] = p;
        scores[e] = p + expert_bias.map_or(0.0, |b| b[e]);
    }

    for slot in 0..k {
        let mut best_idx = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (e, &sc) in scores.iter().enumerate() {
            let already = out_indices[..slot].contains(&e);
            if !already && sc > best_score {
                best_score = sc;
                best_idx = e;
            }
        }
        out_indices[slot] = best_idx;
    }

    let mut sum_w = 0.0f32;
    for slot in 0..k {
        let w = probs[out_indices[slot]];
        out_weights[slot] = w;
        sum_w += w;
    }
    if norm_topk_prob && sum_w > 1e-9 {
        let inv_sum = 1.0 / sum_w;
        for slot in 0..k {
            out_weights[slot] *= inv_sum;
        }
    }
}
