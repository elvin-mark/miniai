use crate::format::MINIAI_BLOCK_SIZE;
use crate::tensor::{BlockQ4_0, BlockQ8_0};

pub fn quantize_row_q8_0(src: &[f32], dst: &mut [BlockQ8_0]) {
    let nb = src.len() / MINIAI_BLOCK_SIZE;
    debug_assert_eq!(src.len(), nb * MINIAI_BLOCK_SIZE);
    debug_assert!(dst.len() >= nb);

    for (b, block) in dst[..nb].iter_mut().enumerate() {
        let x = &src[b * MINIAI_BLOCK_SIZE..(b + 1) * MINIAI_BLOCK_SIZE];
        let mut amax = 0.0f32;
        for &v in x {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = if amax > 1e-30 { amax / 127.0 } else { 0.0 };
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        block.d = d;
        for i in 0..MINIAI_BLOCK_SIZE {
            let val = (x[i] * id).round() as i32;
            block.qs[i] = val.clamp(-128, 127) as i8;
        }
    }
}

pub fn dequantize_row_q8_0(src: &[BlockQ8_0], dst: &mut [f32]) {
    let nb = dst.len() / MINIAI_BLOCK_SIZE;
    debug_assert!(src.len() >= nb);

    for (b, block) in src[..nb].iter().enumerate() {
        let d = block.d;
        let y = &mut dst[b * MINIAI_BLOCK_SIZE..(b + 1) * MINIAI_BLOCK_SIZE];
        for i in 0..MINIAI_BLOCK_SIZE {
            y[i] = (block.qs[i] as f32) * d;
        }
    }
}

pub fn quantize_row_q4_0(src: &[f32], dst: &mut [BlockQ4_0]) {
    let nb = src.len() / MINIAI_BLOCK_SIZE;
    debug_assert_eq!(src.len(), nb * MINIAI_BLOCK_SIZE);
    debug_assert!(dst.len() >= nb);
    const HALF: usize = MINIAI_BLOCK_SIZE / 2;

    for (b, block) in dst[..nb].iter_mut().enumerate() {
        let x = &src[b * MINIAI_BLOCK_SIZE..(b + 1) * MINIAI_BLOCK_SIZE];
        let mut amax = 0.0f32;
        for &v in x {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = if amax > 1e-30 { amax / -8.0 } else { 0.0 };
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        block.d = d;
        for i in 0..HALF {
            let x0 = x[i] * id;
            let x1 = x[i + HALF] * id;
            let q0 = ((x0.round() as i32) + 8).clamp(0, 15) as u8;
            let q1 = ((x1.round() as i32) + 8).clamp(0, 15) as u8;
            block.qs[i] = q0 | (q1 << 4);
        }
    }
}

pub fn dequantize_row_q4_0(src: &[BlockQ4_0], dst: &mut [f32]) {
    let nb = dst.len() / MINIAI_BLOCK_SIZE;
    debug_assert!(src.len() >= nb);
    const HALF: usize = MINIAI_BLOCK_SIZE / 2;

    for (b, block) in src[..nb].iter().enumerate() {
        let d = block.d;
        let y = &mut dst[b * MINIAI_BLOCK_SIZE..(b + 1) * MINIAI_BLOCK_SIZE];
        for i in 0..HALF {
            let byte = block.qs[i];
            let q0 = ((byte & 0x0F) as i32) - 8;
            let q1 = ((byte >> 4) as i32) - 8;
            y[i] = (q0 as f32) * d;
            y[i + HALF] = (q1 as f32) * d;
        }
    }
}
