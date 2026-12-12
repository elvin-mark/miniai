#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;

/// # Safety
/// Must only be called when AVX-512F is supported and slice bounds are valid.
#[target_feature(enable = "avx512f")]
pub unsafe fn rmsnorm_range(
    out: &mut [f32],
    x: &[f32],
    gamma: Option<&[f32]>,
    start_row: usize,
    end_row: usize,
    dim: usize,
    eps: f32,
) {
    // SAFETY: Caller ensures AVX-512F support and slice bounds.
    unsafe {
        for row in start_row..end_row {
            let x_row = x.as_ptr().add(row * dim);
            let out_row = out.as_mut_ptr().add(row * dim);
            let mut acc = _mm512_setzero_ps();
            let mut i = 0;
            while i + 16 <= dim {
                let xv = _mm512_loadu_ps(x_row.add(i));
                acc = _mm512_fmadd_ps(xv, xv, acc);
                i += 16;
            }
            let mut sum_sq = _mm512_reduce_add_ps(acc);
            while i < dim {
                let v = *x_row.add(i);
                sum_sq += v * v;
                i += 1;
            }
            let inv_rms = 1.0 / (sum_sq / dim as f32 + eps).sqrt();
            let vinv = _mm512_set1_ps(inv_rms);
            if let Some(g) = gamma {
                let gp = g.as_ptr();
                let mut i = 0;
                while i + 16 <= dim {
                    let xv = _mm512_loadu_ps(x_row.add(i));
                    let gv = _mm512_loadu_ps(gp.add(i));
                    _mm512_storeu_ps(out_row.add(i), _mm512_mul_ps(_mm512_mul_ps(xv, vinv), gv));
                    i += 16;
                }
                while i < dim {
                    *out_row.add(i) = *x_row.add(i) * inv_rms * *gp.add(i);
                    i += 1;
                }
            } else {
                let mut i = 0;
                while i + 16 <= dim {
                    let xv = _mm512_loadu_ps(x_row.add(i));
                    _mm512_storeu_ps(out_row.add(i), _mm512_mul_ps(xv, vinv));
                    i += 16;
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
/// Must only be called when AVX-512F is supported and slice bounds are valid.
#[target_feature(enable = "avx512f")]
pub unsafe fn snake1d_range(
    x: &mut [f32],
    alpha: &[f32],
    start_c: usize,
    end_c: usize,
    len: usize,
) {
    // SAFETY: Caller ensures AVX-512F support and valid slice bounds.
    unsafe {
        let v_inv_pi = _mm512_set1_ps(0.318_309_87);
        let v_pi = _mm512_set1_ps(std::f32::consts::PI);
        let vc1 = _mm512_set1_ps(0.166_666_67);
        let vc2 = _mm512_set1_ps(0.008_333_334);
        let vc3 = _mm512_set1_ps(0.000_198_412_7);
        let vc4 = _mm512_set1_ps(2.755_732e-6);
        let vone = _mm512_set1_ps(1.0);

        for c in start_c..end_c {
            let a = *alpha.get_unchecked(c);
            let inv_a = if a.abs() > 1e-9 { 1.0 / a } else { 1.0 };
            let row = x.as_mut_ptr().add(c * len);
            let va = _mm512_set1_ps(a);
            let vinv_a = _mm512_set1_ps(inv_a);

            let mut t = 0usize;
            while t + 16 <= len {
                let mut vx = _mm512_loadu_ps(row.add(t));
                let vy = _mm512_mul_ps(va, vx);
                let vk = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(vy, v_inv_pi));
                let vr = _mm512_fnmadd_ps(vk, v_pi, vy);
                let vr2 = _mm512_mul_ps(vr, vr);

                let mut p = _mm512_fnmadd_ps(vr2, vc4, vc3);
                p = _mm512_fnmadd_ps(vr2, p, vc2);
                p = _mm512_fnmadd_ps(vr2, p, vc1);
                p = _mm512_fnmadd_ps(vr2, p, vone);

                let s = _mm512_mul_ps(vr, p);
                let s2 = _mm512_mul_ps(s, s);
                vx = _mm512_fmadd_ps(vinv_a, s2, vx);
                _mm512_storeu_ps(row.add(t), vx);
                t += 16;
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
