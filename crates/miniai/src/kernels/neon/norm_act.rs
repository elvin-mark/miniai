#![cfg(target_arch = "aarch64")]

use std::arch::aarch64::*;

pub fn rmsnorm_range(
    out: &mut [f32],
    x: &[f32],
    gamma: Option<&[f32]>,
    start_row: usize,
    end_row: usize,
    dim: usize,
    eps: f32,
) {
    // SAFETY: NEON is always available on aarch64; slice bounds checked by caller.
    unsafe {
        for row in start_row..end_row {
            let x_row = x.as_ptr().add(row * dim);
            let out_row = out.as_mut_ptr().add(row * dim);
            let mut acc = vdupq_n_f32(0.0);
            let mut i = 0;
            while i + 4 <= dim {
                let xv = vld1q_f32(x_row.add(i));
                acc = vfmaq_f32(acc, xv, xv);
                i += 4;
            }
            let mut sum_sq = vaddvq_f32(acc);
            while i < dim {
                let v = *x_row.add(i);
                sum_sq += v * v;
                i += 1;
            }
            let inv_rms = 1.0 / (sum_sq / dim as f32 + eps).sqrt();
            let vinv = vdupq_n_f32(inv_rms);
            if let Some(g) = gamma {
                let gp = g.as_ptr();
                let mut i = 0;
                while i + 4 <= dim {
                    let xv = vld1q_f32(x_row.add(i));
                    let gv = vld1q_f32(gp.add(i));
                    vst1q_f32(out_row.add(i), vmulq_f32(vmulq_f32(xv, vinv), gv));
                    i += 4;
                }
                while i < dim {
                    *out_row.add(i) = *x_row.add(i) * inv_rms * *gp.add(i);
                    i += 1;
                }
            } else {
                let mut i = 0;
                while i + 4 <= dim {
                    let xv = vld1q_f32(x_row.add(i));
                    vst1q_f32(out_row.add(i), vmulq_f32(xv, vinv));
                    i += 4;
                }
                while i < dim {
                    *out_row.add(i) = *x_row.add(i) * inv_rms;
                    i += 1;
                }
            }
        }
    }
}

pub fn snake1d_range(
    x: &mut [f32],
    alpha: &[f32],
    start_c: usize,
    end_c: usize,
    len: usize,
) {
    // SAFETY: NEON is always available on aarch64; slice bounds checked by caller.
    unsafe {
        let v_inv_pi = vdupq_n_f32(0.318_309_87);
        let v_pi = vdupq_n_f32(std::f32::consts::PI);
        let vc1 = vdupq_n_f32(0.166_666_67);
        let vc2 = vdupq_n_f32(0.008_333_334);
        let vc3 = vdupq_n_f32(0.000_198_412_7);
        let vc4 = vdupq_n_f32(2.755_732e-6);
        let vone = vdupq_n_f32(1.0);

        for c in start_c..end_c {
            let a = *alpha.get_unchecked(c);
            let inv_a = if a.abs() > 1e-9 { 1.0 / a } else { 1.0 };
            let row = x.as_mut_ptr().add(c * len);
            let va = vdupq_n_f32(a);
            let vinv_a = vdupq_n_f32(inv_a);

            let mut t = 0usize;
            while t + 4 <= len {
                let mut vx = vld1q_f32(row.add(t));
                let vy = vmulq_f32(va, vx);
                let vk = vrndnq_f32(vmulq_f32(vy, v_inv_pi));
                let vr = vfmsq_f32(vy, vk, v_pi);
                let vr2 = vmulq_f32(vr, vr);

                let mut p = vfmsq_f32(vc3, vr2, vc4);
                p = vfmsq_f32(vc2, vr2, p);
                p = vfmsq_f32(vc1, vr2, p);
                p = vfmsq_f32(vone, vr2, p);

                let s = vmulq_f32(vr, p);
                let s2 = vmulq_f32(s, s);
                vx = vfmaq_f32(vx, vinv_a, s2);
                vst1q_f32(row.add(t), vx);
                t += 4;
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
