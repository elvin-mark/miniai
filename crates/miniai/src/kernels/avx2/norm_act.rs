#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;

#[target_feature(enable = "avx2,fma")]
#[inline]
pub(super) unsafe fn hsum256_ps(v: __m256) -> f32 {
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
pub(super) unsafe fn exp256_ps(mut x: __m256) -> __m256 {
    let min_x = _mm256_set1_ps(-87.336_55);
    let max_x = _mm256_set1_ps(87.336_55);
    x = _mm256_max_ps(x, min_x);
    x = _mm256_min_ps(x, max_x);

    let log2ef = _mm256_set1_ps(1.442_695_1);
    let c1 = _mm256_set1_ps(0.693_359_4);
    let c2 = _mm256_set1_ps(-2.121_944_4e-4);

    let fx = _mm256_round_ps::<0x08>(_mm256_mul_ps(x, log2ef)); // round-to-nearest
    x = _mm256_fnmadd_ps(fx, c1, x);
    x = _mm256_fnmadd_ps(fx, c2, x);

    let mut y = _mm256_set1_ps(1.987_569_1e-4);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.398_199_9e-3));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.333_452e-3));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.166_579_5e-2));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.666_666_6e-1));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.000_000_6e-1));
    let x2 = _mm256_mul_ps(x, x);
    y = _mm256_fmadd_ps(y, x2, x);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0));

    let emm0 = _mm256_cvtps_epi32(fx);
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
        emm0,
        _mm256_set1_epi32(0x7f),
    )));
    _mm256_mul_ps(y, pow2n)
}

/// # Safety
/// Must only be called when AVX2+FMA is supported and slice bounds are valid.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn rmsnorm_range(
    out: &mut [f32],
    x: &[f32],
    gamma: Option<&[f32]>,
    start_row: usize,
    end_row: usize,
    dim: usize,
    eps: f32,
) {
    // SAFETY: Caller ensures AVX2+FMA support and slice bounds.
    unsafe {
        for row in start_row..end_row {
            let x_row = x.as_ptr().add(row * dim);
            let out_row = out.as_mut_ptr().add(row * dim);

            let mut acc = _mm256_setzero_ps();
            let mut i = 0;
            while i + 8 <= dim {
                let xv = _mm256_loadu_ps(x_row.add(i));
                acc = _mm256_fmadd_ps(xv, xv, acc);
                i += 8;
            }
            let mut sum_sq = hsum256_ps(acc);
            while i < dim {
                let v = *x_row.add(i);
                sum_sq += v * v;
                i += 1;
            }
            let inv_rms = 1.0 / (sum_sq / dim as f32 + eps).sqrt();
            let vinv = _mm256_set1_ps(inv_rms);

            if let Some(g) = gamma {
                let gp = g.as_ptr();
                let mut i = 0;
                while i + 8 <= dim {
                    let xv = _mm256_loadu_ps(x_row.add(i));
                    let gv = _mm256_loadu_ps(gp.add(i));
                    _mm256_storeu_ps(out_row.add(i), _mm256_mul_ps(_mm256_mul_ps(xv, vinv), gv));
                    i += 8;
                }
                while i < dim {
                    *out_row.add(i) = *x_row.add(i) * inv_rms * *gp.add(i);
                    i += 1;
                }
            } else {
                let mut i = 0;
                while i + 8 <= dim {
                    let xv = _mm256_loadu_ps(x_row.add(i));
                    _mm256_storeu_ps(out_row.add(i), _mm256_mul_ps(xv, vinv));
                    i += 8;
                }
                while i < dim {
                    *out_row.add(i) = *x_row.add(i) * inv_rms;
                    i += 1;
                }
            }
        }
    }
}

/// # Safety
/// Must only be called when AVX2+FMA is supported and slice bounds are valid.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn layernorm_range(
    out: &mut [f32],
    x: &[f32],
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    start_row: usize,
    end_row: usize,
    dim: usize,
    eps: f32,
) {
    // SAFETY: Caller ensures AVX2+FMA support and slice bounds.
    unsafe {
        for row in start_row..end_row {
            let x_row = x.as_ptr().add(row * dim);
            let out_row = out.as_mut_ptr().add(row * dim);

            let mut acc = _mm256_setzero_ps();
            let mut i = 0;
            while i + 8 <= dim {
                acc = _mm256_add_ps(acc, _mm256_loadu_ps(x_row.add(i)));
                i += 8;
            }
            let mut sum = hsum256_ps(acc);
            while i < dim {
                sum += *x_row.add(i);
                i += 1;
            }
            let mean = sum / dim as f32;
            let vmean = _mm256_set1_ps(mean);

            let mut vacc = _mm256_setzero_ps();
            let mut i = 0;
            while i + 8 <= dim {
                let d = _mm256_sub_ps(_mm256_loadu_ps(x_row.add(i)), vmean);
                vacc = _mm256_fmadd_ps(d, d, vacc);
                i += 8;
            }
            let mut var_sum = hsum256_ps(vacc);
            while i < dim {
                let d = *x_row.add(i) - mean;
                var_sum += d * d;
                i += 1;
            }
            let inv_std = 1.0 / (var_sum / dim as f32 + eps).sqrt();
            let vinv = _mm256_set1_ps(inv_std);

            match (gamma, beta) {
                (Some(g), Some(b)) => {
                    let (gp, bp) = (g.as_ptr(), b.as_ptr());
                    let mut i = 0;
                    while i + 8 <= dim {
                        let n = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x_row.add(i)), vmean), vinv);
                        let res = _mm256_fmadd_ps(n, _mm256_loadu_ps(gp.add(i)), _mm256_loadu_ps(bp.add(i)));
                        _mm256_storeu_ps(out_row.add(i), res);
                        i += 8;
                    }
                    while i < dim {
                        *out_row.add(i) = (*x_row.add(i) - mean) * inv_std * *gp.add(i) + *bp.add(i);
                        i += 1;
                    }
                }
                _ => {
                    crate::kernels::scalar::norm_act::layernorm_range(
                        out,
                        x,
                        gamma,
                        beta,
                        row,
                        row + 1,
                        dim,
                        eps,
                    );
                }
            }
        }
    }
}

/// # Safety
/// Must only be called when AVX2+FMA is supported.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn silu(x: &mut [f32]) {
    let n = x.len();
    let ptr = x.as_mut_ptr();
    let ones = _mm256_set1_ps(1.0);
    let neg_zero = _mm256_set1_ps(-0.0);
    let mut i = 0;
    // SAFETY: Bounds checked.
    unsafe {
        while i + 8 <= n {
            let xv = _mm256_loadu_ps(ptr.add(i));
            let nx = _mm256_xor_ps(xv, neg_zero);
            let denom = _mm256_add_ps(ones, exp256_ps(nx));
            _mm256_storeu_ps(ptr.add(i), _mm256_div_ps(xv, denom));
            i += 8;
        }
        while i < n {
            let v = *ptr.add(i);
            *ptr.add(i) = v / (1.0 + (-v).exp());
            i += 1;
        }
    }
}

/// # Safety
/// Must only be called when AVX2+FMA is supported.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn swiglu(gate: &mut [f32], up: &[f32]) {
    let n = gate.len().min(up.len());
    let gp = gate.as_mut_ptr();
    let up_p = up.as_ptr();
    let ones = _mm256_set1_ps(1.0);
    let neg_zero = _mm256_set1_ps(-0.0);
    let mut i = 0;
    // SAFETY: Bounds checked.
    unsafe {
        while i + 8 <= n {
            let g = _mm256_loadu_ps(gp.add(i));
            let u = _mm256_loadu_ps(up_p.add(i));
            let ng = _mm256_xor_ps(g, neg_zero);
            let sig = _mm256_div_ps(g, _mm256_add_ps(ones, exp256_ps(ng)));
            _mm256_storeu_ps(gp.add(i), _mm256_mul_ps(sig, u));
            i += 8;
        }
        while i < n {
            let g = *gp.add(i);
            *gp.add(i) = (g / (1.0 + (-g).exp())) * *up_p.add(i);
            i += 1;
        }
    }
}

/// # Safety
/// Must only be called when AVX2+FMA is supported and `x.len() >= num_rows * row_len`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn softmax(x: &mut [f32], num_rows: usize, row_len: usize) {
    // SAFETY: Caller ensures `x.len() >= num_rows * row_len`.
    unsafe {
        for row in 0..num_rows {
            let r = x.as_mut_ptr().add(row * row_len);
            let mut max_v = f32::NEG_INFINITY;
            for i in 0..row_len {
                let v = *r.add(i);
                if v > max_v {
                    max_v = v;
                }
            }
            let vmax = _mm256_set1_ps(max_v);
            let mut vsum = _mm256_setzero_ps();
            let mut i = 0;
            while i + 8 <= row_len {
                let ev = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(r.add(i)), vmax));
                _mm256_storeu_ps(r.add(i), ev);
                vsum = _mm256_add_ps(vsum, ev);
                i += 8;
            }
            let mut sum = hsum256_ps(vsum) as f64;
            while i < row_len {
                let ev = (*r.add(i) - max_v).exp();
                *r.add(i) = ev;
                sum += ev as f64;
                i += 1;
            }
            let inv = if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 };
            let vinv = _mm256_set1_ps(inv);
            let mut i = 0;
            while i + 8 <= row_len {
                _mm256_storeu_ps(r.add(i), _mm256_mul_ps(_mm256_loadu_ps(r.add(i)), vinv));
                i += 8;
            }
            while i < row_len {
                *r.add(i) *= inv;
                i += 1;
            }
        }
    }
}

/// # Safety
/// Must only be called when AVX2+FMA is supported.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gelu(x: &mut [f32]) {
    let n = x.len();
    let ptr = x.as_mut_ptr();
    let k0 = _mm256_set1_ps(-1.595_769_1);
    let k1 = _mm256_set1_ps(0.044_715);
    let one = _mm256_set1_ps(1.0);
    let mut i = 0;
    // SAFETY: Bounds checked and AVX2+FMA is active.
    unsafe {
        while i + 8 <= n {
            let vx = _mm256_loadu_ps(ptr.add(i));
            let vx2 = _mm256_mul_ps(vx, vx);
            let vx3 = _mm256_mul_ps(vx2, vx);
            let inner = _mm256_fmadd_ps(k1, vx3, vx);
            let arg = _mm256_mul_ps(k0, inner);
            let vexp = exp256_ps(arg);
            let vdenom = _mm256_add_ps(one, vexp);
            _mm256_storeu_ps(ptr.add(i), _mm256_div_ps(vx, vdenom));
            i += 8;
        }
        const SK0: f32 = 0.797_884_56;
        const SK1: f32 = 0.044_715;
        while i < n {
            let xi = *ptr.add(i);
            let cdf = 0.5 * (1.0 + (SK0 * (xi + SK1 * xi * xi * xi)).tanh());
            *ptr.add(i) = xi * cdf;
            i += 1;
        }
    }
}

/// # Safety
/// Must only be called when AVX2+FMA is supported.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn quick_gelu(x: &mut [f32]) {
    let n = x.len();
    let ptr = x.as_mut_ptr();
    let k_coeff = _mm256_set1_ps(-1.702);
    let one = _mm256_set1_ps(1.0);
    let mut i = 0;
    // SAFETY: Bounds checked and AVX2+FMA is active.
    unsafe {
        while i + 8 <= n {
            let vx = _mm256_loadu_ps(ptr.add(i));
            let vexp = exp256_ps(_mm256_mul_ps(k_coeff, vx));
            let vdenom = _mm256_add_ps(one, vexp);
            _mm256_storeu_ps(ptr.add(i), _mm256_div_ps(vx, vdenom));
            i += 8;
        }
        while i < n {
            let xi = *ptr.add(i);
            *ptr.add(i) = xi / (1.0 + (-1.702 * xi).exp());
            i += 1;
        }
    }
}

/// # Safety
/// Must only be called when AVX2+FMA is supported.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn tanh_softcap(x: &mut [f32], cap: f32) {
    if cap <= 0.0 || x.is_empty() {
        return;
    }
    let n = x.len();
    let ptr = x.as_mut_ptr();
    let inv_cap = 1.0 / cap;
    let v_inv_cap = _mm256_set1_ps(inv_cap);
    let v_cap = _mm256_set1_ps(cap);
    let v_neg_two = _mm256_set1_ps(-2.0);
    let v_one = _mm256_set1_ps(1.0);
    let v_sign_mask = _mm256_set1_ps(-0.0);
    let mut i = 0;
    // SAFETY: Bounds checked and AVX2+FMA is active.
    unsafe {
        while i + 8 <= n {
            let vx = _mm256_loadu_ps(ptr.add(i));
            let vz = _mm256_mul_ps(vx, v_inv_cap);
            let v_sign = _mm256_and_ps(vz, v_sign_mask);
            let v_abs = _mm256_andnot_ps(v_sign_mask, vz);
            let ve = exp256_ps(_mm256_mul_ps(v_neg_two, v_abs));
            let vt = _mm256_div_ps(_mm256_sub_ps(v_one, ve), _mm256_add_ps(v_one, ve));
            let v_res = _mm256_mul_ps(v_cap, _mm256_or_ps(vt, v_sign));
            _mm256_storeu_ps(ptr.add(i), v_res);
            i += 8;
        }
        while i < n {
            *ptr.add(i) = (*ptr.add(i) * inv_cap).tanh() * cap;
            i += 1;
        }
    }
}

/// # Safety
/// Must only be called when AVX2+FMA is supported and slice bounds are valid.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn snake1d_range(
    x: &mut [f32],
    alpha: &[f32],
    start_c: usize,
    end_c: usize,
    len: usize,
) {
    // SAFETY: Caller ensures AVX2+FMA support and `x.len() >= end_c * len`, `alpha.len() >= end_c`.
    unsafe {
        let v_inv_pi = _mm256_set1_ps(0.318_309_87);
        let v_pi = _mm256_set1_ps(std::f32::consts::PI);
        let vc1 = _mm256_set1_ps(0.166_666_67);
        let vc2 = _mm256_set1_ps(0.008_333_334);
        let vc3 = _mm256_set1_ps(0.000_198_412_7);
        let vc4 = _mm256_set1_ps(2.755_732e-6);
        let vone = _mm256_set1_ps(1.0);

        for c in start_c..end_c {
            let a = *alpha.get_unchecked(c);
            let inv_a = if a.abs() > 1e-9 { 1.0 / a } else { 1.0 };
            let row = x.as_mut_ptr().add(c * len);
            let va = _mm256_set1_ps(a);
            let vinv_a = _mm256_set1_ps(inv_a);

            let mut t = 0usize;
            while t + 16 <= len {
                let mut vx0 = _mm256_loadu_ps(row.add(t));
                let mut vx1 = _mm256_loadu_ps(row.add(t + 8));

                let vy0 = _mm256_mul_ps(va, vx0);
                let vy1 = _mm256_mul_ps(va, vx1);

                let vk0 = _mm256_round_ps::<0x08>(_mm256_mul_ps(vy0, v_inv_pi));
                let vk1 = _mm256_round_ps::<0x08>(_mm256_mul_ps(vy1, v_inv_pi));

                let vr0 = _mm256_fnmadd_ps(vk0, v_pi, vy0);
                let vr1 = _mm256_fnmadd_ps(vk1, v_pi, vy1);

                let vr2_0 = _mm256_mul_ps(vr0, vr0);
                let vr2_1 = _mm256_mul_ps(vr1, vr1);

                let mut p0 = _mm256_fnmadd_ps(vr2_0, vc4, vc3);
                let mut p1 = _mm256_fnmadd_ps(vr2_1, vc4, vc3);
                p0 = _mm256_fnmadd_ps(vr2_0, p0, vc2);
                p1 = _mm256_fnmadd_ps(vr2_1, p1, vc2);
                p0 = _mm256_fnmadd_ps(vr2_0, p0, vc1);
                p1 = _mm256_fnmadd_ps(vr2_1, p1, vc1);
                p0 = _mm256_fnmadd_ps(vr2_0, p0, vone);
                p1 = _mm256_fnmadd_ps(vr2_1, p1, vone);

                let s0 = _mm256_mul_ps(vr0, p0);
                let s1 = _mm256_mul_ps(vr1, p1);
                let s2_0 = _mm256_mul_ps(s0, s0);
                let s2_1 = _mm256_mul_ps(s1, s1);

                vx0 = _mm256_fmadd_ps(vinv_a, s2_0, vx0);
                vx1 = _mm256_fmadd_ps(vinv_a, s2_1, vx1);

                _mm256_storeu_ps(row.add(t), vx0);
                _mm256_storeu_ps(row.add(t + 8), vx1);
                t += 16;
            }
            while t + 8 <= len {
                let mut vx = _mm256_loadu_ps(row.add(t));
                let vy = _mm256_mul_ps(va, vx);
                let vk = _mm256_round_ps::<0x08>(_mm256_mul_ps(vy, v_inv_pi));
                let vr = _mm256_fnmadd_ps(vk, v_pi, vy);
                let vr2 = _mm256_mul_ps(vr, vr);

                let mut p = _mm256_fnmadd_ps(vr2, vc4, vc3);
                p = _mm256_fnmadd_ps(vr2, p, vc2);
                p = _mm256_fnmadd_ps(vr2, p, vc1);
                p = _mm256_fnmadd_ps(vr2, p, vone);

                let s = _mm256_mul_ps(vr, p);
                let s2 = _mm256_mul_ps(s, s);
                vx = _mm256_fmadd_ps(vinv_a, s2, vx);
                _mm256_storeu_ps(row.add(t), vx);
                t += 8;
            }
            while t < len {
                let v = *row.add(t);
                let s = (a * v).sin();
                *row.add(t) = v + inv_a * (s * s);
                t += 1;
            }
        }
    }
}
