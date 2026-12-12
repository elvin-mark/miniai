#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

use std::arch::wasm32::*;

pub fn rmsnorm_range(
    out: &mut [f32],
    x: &[f32],
    gamma: Option<&[f32]>,
    start_row: usize,
    end_row: usize,
    dim: usize,
    eps: f32,
) {
    // SAFETY: WASM SIMD128 enabled; slice bounds checked by caller.
    unsafe {
        for row in start_row..end_row {
            let x_row = x.as_ptr().add(row * dim);
            let out_row = out.as_mut_ptr().add(row * dim);
            let mut acc = f32x4_splat(0.0);
            let mut i = 0;
            while i + 4 <= dim {
                let xv = v128_load(x_row.add(i).cast::<v128>());
                acc = f32x4_add(acc, f32x4_mul(xv, xv));
                i += 4;
            }
            let mut sum_sq = f32x4_extract_lane::<0>(acc)
                + f32x4_extract_lane::<1>(acc)
                + f32x4_extract_lane::<2>(acc)
                + f32x4_extract_lane::<3>(acc);
            while i < dim {
                let v = *x_row.add(i);
                sum_sq += v * v;
                i += 1;
            }
            let inv_rms = 1.0 / (sum_sq / dim as f32 + eps).sqrt();
            let vinv = f32x4_splat(inv_rms);
            if let Some(g) = gamma {
                let gp = g.as_ptr();
                let mut i = 0;
                while i + 4 <= dim {
                    let xv = v128_load(x_row.add(i).cast::<v128>());
                    let gv = v128_load(gp.add(i).cast::<v128>());
                    v128_store(
                        out_row.add(i).cast::<v128>(),
                        f32x4_mul(f32x4_mul(xv, vinv), gv),
                    );
                    i += 4;
                }
                while i < dim {
                    *out_row.add(i) = *x_row.add(i) * inv_rms * *gp.add(i);
                    i += 1;
                }
            } else {
                let mut i = 0;
                while i + 4 <= dim {
                    let xv = v128_load(x_row.add(i).cast::<v128>());
                    v128_store(out_row.add(i).cast::<v128>(), f32x4_mul(xv, vinv));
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
    // SAFETY: WASM SIMD128 enabled; slice bounds checked by caller.
    unsafe {
        let v_inv_pi = f32x4_splat(0.318_309_87);
        let v_pi = f32x4_splat(std::f32::consts::PI);
        let vc1 = f32x4_splat(0.166_666_67);
        let vc2 = f32x4_splat(0.008_333_334);
        let vc3 = f32x4_splat(0.000_198_412_7);
        let vc4 = f32x4_splat(2.755_732e-6);
        let vone = f32x4_splat(1.0);

        for c in start_c..end_c {
            let a = *alpha.get_unchecked(c);
            let inv_a = if a.abs() > 1e-9 { 1.0 / a } else { 1.0 };
            let row = x.as_mut_ptr().add(c * len);
            let va = f32x4_splat(a);
            let vinv_a = f32x4_splat(inv_a);

            let mut t = 0usize;
            while t + 4 <= len {
                let vx = v128_load(row.add(t).cast::<v128>());
                let vy = f32x4_mul(va, vx);
                let vk = f32x4_nearest(f32x4_mul(vy, v_inv_pi));
                let vr = f32x4_sub(vy, f32x4_mul(vk, v_pi));
                let vr2 = f32x4_mul(vr, vr);

                let mut p = f32x4_sub(vc3, f32x4_mul(vr2, vc4));
                p = f32x4_sub(vc2, f32x4_mul(vr2, p));
                p = f32x4_sub(vc1, f32x4_mul(vr2, p));
                p = f32x4_sub(vone, f32x4_mul(vr2, p));

                let s = f32x4_mul(vr, p);
                let s2 = f32x4_mul(s, s);
                let res = f32x4_add(vx, f32x4_mul(vinv_a, s2));
                v128_store(row.add(t).cast::<v128>(), res);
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
