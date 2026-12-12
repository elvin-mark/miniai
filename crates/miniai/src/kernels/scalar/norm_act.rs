pub fn layernorm_range(
    out: &mut [f32],
    x: &[f32],
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    start_row: usize,
    end_row: usize,
    dim: usize,
    eps: f32,
) {
    for row in start_row..end_row {
        let x_row = &x[row * dim..(row + 1) * dim];
        let out_row = &mut out[row * dim..(row + 1) * dim];

        let mut sum = 0.0f64;
        for &v in x_row {
            sum += v as f64;
        }
        let mean = (sum / dim as f64) as f32;

        let mut var_sum = 0.0f64;
        for &v in x_row {
            let d = (v - mean) as f64;
            var_sum += d * d;
        }
        let inv_std = 1.0 / ((var_sum / dim as f64) as f32 + eps).sqrt();

        match (gamma, beta) {
            (Some(g), Some(b)) => {
                for i in 0..dim {
                    out_row[i] = (x_row[i] - mean) * inv_std * g[i] + b[i];
                }
            }
            (Some(g), None) => {
                for i in 0..dim {
                    out_row[i] = (x_row[i] - mean) * inv_std * g[i];
                }
            }
            (None, Some(b)) => {
                for i in 0..dim {
                    out_row[i] = (x_row[i] - mean) * inv_std + b[i];
                }
            }
            (None, None) => {
                for i in 0..dim {
                    out_row[i] = (x_row[i] - mean) * inv_std;
                }
            }
        }
    }
}

pub fn rmsnorm_range(
    out: &mut [f32],
    x: &[f32],
    gamma: Option<&[f32]>,
    start_row: usize,
    end_row: usize,
    dim: usize,
    eps: f32,
) {
    for row in start_row..end_row {
        let x_row = &x[row * dim..(row + 1) * dim];
        let out_row = &mut out[row * dim..(row + 1) * dim];

        let mut sum_sq = 0.0f64;
        for &v in x_row {
            let vf = v as f64;
            sum_sq += vf * vf;
        }
        let inv_rms = 1.0 / ((sum_sq / dim as f64) as f32 + eps).sqrt();

        if let Some(g) = gamma {
            for i in 0..dim {
                out_row[i] = x_row[i] * inv_rms * g[i];
            }
        } else {
            for i in 0..dim {
                out_row[i] = x_row[i] * inv_rms;
            }
        }
    }
}

pub fn rmsnorm_1p(
    out: &mut [f32],
    x: &[f32],
    gamma: Option<&[f32]>,
    num_rows: usize,
    dim: usize,
    eps: f32,
) {
    for row in 0..num_rows {
        let x_row = &x[row * dim..(row + 1) * dim];
        let out_row = &mut out[row * dim..(row + 1) * dim];

        let mut sum_sq = 0.0f64;
        for &v in x_row {
            let vf = v as f64;
            sum_sq += vf * vf;
        }
        let inv_rms = 1.0 / ((sum_sq / dim as f64) as f32 + eps).sqrt();

        if let Some(g) = gamma {
            for i in 0..dim {
                out_row[i] = x_row[i] * inv_rms * (1.0 + g[i]);
            }
        } else {
            for i in 0..dim {
                out_row[i] = x_row[i] * inv_rms;
            }
        }
    }
}

pub fn gelu(x: &mut [f32]) {
    const K0: f32 = 0.7978845608028654;
    const K1: f32 = 0.044715;
    for v in x.iter_mut() {
        let xi = *v;
        let cdf = 0.5 * (1.0 + (K0 * (xi + K1 * xi * xi * xi)).tanh());
        *v = xi * cdf;
    }
}

pub fn quick_gelu(x: &mut [f32]) {
    for v in x.iter_mut() {
        let xi = *v;
        *v = xi / (1.0 + (-1.702 * xi).exp());
    }
}

pub fn silu(x: &mut [f32]) {
    for v in x.iter_mut() {
        let xi = *v;
        *v = xi / (1.0 + (-xi).exp());
    }
}

pub fn swiglu(gate: &mut [f32], up: &[f32]) {
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let x = *g;
        *g = (x / (1.0 + (-x).exp())) * u;
    }
}

pub fn softmax(x: &mut [f32], num_rows: usize, row_len: usize) {
    for row in 0..num_rows {
        let r = &mut x[row * row_len..(row + 1) * row_len];
        let mut max_v = f32::NEG_INFINITY;
        for &v in r.iter() {
            if v > max_v {
                max_v = v;
            }
        }
        let mut sum = 0.0f64;
        for v in r.iter_mut() {
            let e = (*v - max_v).exp();
            *v = e;
            sum += e as f64;
        }
        let inv = if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 };
        for v in r.iter_mut() {
            *v *= inv;
        }
    }
}

pub fn tanh_softcap(x: &mut [f32], cap: f32) {
    if cap <= 0.0 {
        return;
    }
    let inv_cap = 1.0 / cap;
    for v in x.iter_mut() {
        *v = (*v * inv_cap).tanh() * cap;
    }
}
