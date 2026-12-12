use crate::error::{Error, Result};
use crate::kernels::{
    conv1d, conv1d_dilated, conv_transpose1d, gemm, leaky_relu, snake1d_parallel,
};
use crate::model_file::ModelFile;
use crate::tensor::Weight;
use crate::threadpool::ThreadPool;
use std::sync::OnceLock;

pub fn dft_tables() -> (&'static [[f32; 20]; 11], &'static [[f32; 20]; 11]) {
    static TABLES: OnceLock<([[f32; 20]; 11], [[f32; 20]; 11])> = OnceLock::new();
    let (cos_t, sin_t) = TABLES.get_or_init(|| {
        let mut c = [[0.0f32; 20]; 11];
        let mut s = [[0.0f32; 20]; 11];
        for b in 0..11 {
            for n in 0..20 {
                let angle = 2.0 * std::f64::consts::PI * (b as f64) * (n as f64) / 20.0;
                c[b][n] = angle.cos() as f32;
                s[b][n] = angle.sin() as f32;
            }
        }
        (c, s)
    });
    (cos_t, sin_t)
}

pub fn adain1d(
    in_out: &mut [f32],
    style: &[f32],
    fc_weight: Weight<'_>,
    fc_bias: Option<&[f32]>,
    channels: usize,
    length: usize,
    pool: Option<&ThreadPool>,
) -> Result<()> {
    if channels == 0 || length == 0 {
        return Ok(());
    }
    let style_dim = style.len();
    let mut stack_fc = [0.0f32; 2048];
    let mut heap_fc = Vec::new();
    let fc_out: &mut [f32] = if 2 * channels <= stack_fc.len() {
        &mut stack_fc[..2 * channels]
    } else {
        heap_fc.resize(2 * channels, 0.0);
        &mut heap_fc
    };
    gemm(
        fc_out,
        style,
        fc_weight,
        fc_bias,
        1,
        2 * channels,
        style_dim,
        pool,
    );

    let run_range = |start_c: usize, end_c: usize, buf: &mut [f32]| {
        let inv_len = 1.0f64 / length as f64;
        for c in start_c..end_c {
            let row = &mut buf[c * length..(c + 1) * length];
            let mut sum = 0.0f64;
            let mut sum_sq = 0.0f64;
            for &v in row.iter() {
                let vf = f64::from(v);
                sum += vf;
                sum_sq += vf * vf;
            }
            let mean = (sum * inv_len) as f32;
            let var = ((sum_sq * inv_len) as f32 - mean * mean).max(0.0);
            let inv_std = 1.0 / (var + 1e-5).sqrt();
            let scale = (1.0 + fc_out[c]) * inv_std;
            let bias = fc_out[channels + c] - mean * scale;
            for v in row.iter_mut() {
                *v = *v * scale + bias;
            }
        }
    };

    if let Some(p) = pool
        && p.num_threads() > 1
        && channels > 1
    {
        let ptr = in_out.as_mut_ptr() as usize;
        let len_total = in_out.len();
        let chunk = channels.div_ceil(p.num_threads()).max(1);
        p.parallel_for(0, channels, chunk, &|start_c, end_c, _| {
            // SAFETY: Each worker operates on disjoint channel rows `start_c..end_c`.
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr as *mut f32, len_total) };
            run_range(start_c, end_c, slice);
        });
    } else {
        run_range(0, channels, in_out);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn adain_resblk1d(
    file: &ModelFile,
    prefix: &str,
    out: &mut [f32],
    x: &[f32],
    style: &[f32],
    in_dim: usize,
    out_dim: usize,
    length: usize,
    upsample: bool,
    pool: Option<&ThreadPool>,
) -> Result<usize> {
    let out_len = if upsample { length * 2 } else { length };

    // 1. Shortcut branch
    let conv1x1_w = file.tensor(&format!("{prefix}.conv1x1.weight"));
    if let Some(w1x1) = conv1x1_w {
        let w1x1_f32 = w1x1.as_f32()?;
        if upsample {
            let mut up = vec![0.0f32; in_dim * out_len];
            for c in 0..in_dim {
                let src = &x[c * length..(c + 1) * length];
                let dst = &mut up[c * out_len..(c + 1) * out_len];
                for t in 0..length {
                    dst[2 * t] = src[t];
                    dst[2 * t + 1] = src[t];
                }
            }
            conv1d(
                &mut out[..out_dim * out_len],
                &up,
                w1x1_f32,
                None,
                in_dim,
                out_dim,
                out_len,
                1,
                1,
                0,
                pool,
            );
        } else {
            conv1d(
                &mut out[..out_dim * out_len],
                &x[..in_dim * length],
                w1x1_f32,
                None,
                in_dim,
                out_dim,
                length,
                1,
                1,
                0,
                pool,
            );
        }
    } else if upsample {
        let copy_ch = in_dim.min(out_dim);
        for c in 0..copy_ch {
            let src = &x[c * length..(c + 1) * length];
            let dst = &mut out[c * out_len..(c + 1) * out_len];
            for t in 0..length {
                dst[2 * t] = src[t];
                dst[2 * t + 1] = src[t];
            }
        }
    } else {
        let n = (in_dim * length).min(out_dim * out_len);
        out[..n].copy_from_slice(&x[..n]);
    }

    // 2. Residual branch
    let mut res = x[..in_dim * length].to_vec();
    let n1_w = file
        .tensor(&format!("{prefix}.norm1.fc.weight"))
        .ok_or_else(|| Error::Format(format!("Missing {prefix}.norm1.fc.weight")))?;
    let n1_b = file
        .tensor(&format!("{prefix}.norm1.fc.bias"))
        .map(|w| w.as_f32())
        .transpose()?;
    adain1d(&mut res, style, n1_w, n1_b, in_dim, length, pool)?;
    leaky_relu(&mut res, 0.2);

    if upsample {
        let pool_w = file
            .tensor(&format!("{prefix}.pool.weight"))
            .ok_or_else(|| Error::Format(format!("Missing {prefix}.pool.weight")))?
            .as_f32()?;
        let pool_b = file
            .tensor(&format!("{prefix}.pool.bias"))
            .map(|w| w.as_f32())
            .transpose()?;
        let raw_len = 2 * length - 1;
        let mut raw_pooled = vec![0.0f32; in_dim * raw_len];
        conv_transpose1d(
            &mut raw_pooled,
            &res,
            pool_w,
            pool_b,
            in_dim,
            in_dim,
            length,
            3,
            2,
            1,
            in_dim,
            pool,
        );
        let mut pooled = vec![0.0f32; in_dim * out_len];
        for c in 0..in_dim {
            let src = &raw_pooled[c * raw_len..(c + 1) * raw_len];
            let dst = &mut pooled[c * out_len..(c + 1) * out_len];
            dst[..raw_len].copy_from_slice(src);
            dst[raw_len] = pool_b.map_or(0.0, |b| b[c]);
        }
        res = pooled;
    }

    let c1_w = file
        .tensor(&format!("{prefix}.conv1.weight"))
        .ok_or_else(|| Error::Format(format!("Missing {prefix}.conv1.weight")))?
        .as_f32()?;
    let c1_b = file
        .tensor(&format!("{prefix}.conv1.bias"))
        .map(|w| w.as_f32())
        .transpose()?;
    let mut r2 = vec![0.0f32; out_dim * out_len];
    conv1d(
        &mut r2, &res, c1_w, c1_b, in_dim, out_dim, out_len, 3, 1, 1, pool,
    );

    let n2_w = file
        .tensor(&format!("{prefix}.norm2.fc.weight"))
        .ok_or_else(|| Error::Format(format!("Missing {prefix}.norm2.fc.weight")))?;
    let n2_b = file
        .tensor(&format!("{prefix}.norm2.fc.bias"))
        .map(|w| w.as_f32())
        .transpose()?;
    adain1d(&mut r2, style, n2_w, n2_b, out_dim, out_len, pool)?;
    leaky_relu(&mut r2, 0.2);

    let c2_w = file
        .tensor(&format!("{prefix}.conv2.weight"))
        .ok_or_else(|| Error::Format(format!("Missing {prefix}.conv2.weight")))?
        .as_f32()?;
    let c2_b = file
        .tensor(&format!("{prefix}.conv2.bias"))
        .map(|w| w.as_f32())
        .transpose()?;
    let mut r3 = vec![0.0f32; out_dim * out_len];
    conv1d(
        &mut r3, &r2, c2_w, c2_b, out_dim, out_dim, out_len, 3, 1, 1, pool,
    );

    let scale = std::f32::consts::FRAC_1_SQRT_2;
    for (dst, &r) in out[..out_dim * out_len].iter_mut().zip(r3.iter()) {
        *dst = (r + *dst) * scale;
    }

    Ok(out_len)
}

#[allow(clippy::too_many_arguments)]
pub fn adain_resblock1(
    file: &ModelFile,
    prefix: &str,
    out: &mut [f32],
    x: &[f32],
    style: &[f32],
    channels: usize,
    length: usize,
    kernel_size: usize,
    dilations: [usize; 3],
    pool: Option<&ThreadPool>,
) -> Result<()> {
    let sz = channels * length;
    out[..sz].copy_from_slice(&x[..sz]);

    let mut xt = vec![0.0f32; sz];
    let mut xt2 = vec![0.0f32; sz];

    for (b, &d) in dilations.iter().enumerate() {
        let pad = (kernel_size * d - d) / 2;
        xt.copy_from_slice(&out[..sz]);

        let n1_w = file
            .tensor(&format!("{prefix}.adain1.{b}.fc.weight"))
            .ok_or_else(|| Error::Format(format!("Missing {prefix}.adain1.{b}.fc.weight")))?;
        let n1_b = file
            .tensor(&format!("{prefix}.adain1.{b}.fc.bias"))
            .map(|w| w.as_f32())
            .transpose()?;
        adain1d(&mut xt, style, n1_w, n1_b, channels, length, pool)?;

        if let Some(a1) = file.tensor(&format!("{prefix}.alpha1.{b}")) {
            snake1d_parallel(&mut xt, a1.as_f32()?, channels, length, pool);
        }

        let Some(c1_w) = file.tensor(&format!("{prefix}.convs1.{b}.weight")) else {
            break;
        };
        let c1_b = file
            .tensor(&format!("{prefix}.convs1.{b}.bias"))
            .map(|w| w.as_f32())
            .transpose()?;
        conv1d_dilated(
            &mut xt2,
            &xt,
            c1_w.as_f32()?,
            c1_b,
            channels,
            channels,
            length,
            kernel_size,
            1,
            pad,
            d,
            pool,
        );

        let n2_w = file
            .tensor(&format!("{prefix}.adain2.{b}.fc.weight"))
            .ok_or_else(|| Error::Format(format!("Missing {prefix}.adain2.{b}.fc.weight")))?;
        let n2_b = file
            .tensor(&format!("{prefix}.adain2.{b}.fc.bias"))
            .map(|w| w.as_f32())
            .transpose()?;
        adain1d(&mut xt2, style, n2_w, n2_b, channels, length, pool)?;

        if let Some(a2) = file.tensor(&format!("{prefix}.alpha2.{b}")) {
            snake1d_parallel(&mut xt2, a2.as_f32()?, channels, length, pool);
        }

        let Some(c2_w) = file.tensor(&format!("{prefix}.convs2.{b}.weight")) else {
            break;
        };
        let c2_b = file
            .tensor(&format!("{prefix}.convs2.{b}.bias"))
            .map(|w| w.as_f32())
            .transpose()?;
        let pad1 = (kernel_size - 1) / 2;
        conv1d_dilated(
            &mut xt,
            &xt2,
            c2_w.as_f32()?,
            c2_b,
            channels,
            channels,
            length,
            kernel_size,
            1,
            pad1,
            1,
            pool,
        );

        for (dst, &val) in out[..sz].iter_mut().zip(xt.iter()) {
            *dst += val;
        }
    }

    Ok(())
}
