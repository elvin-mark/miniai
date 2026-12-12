use crate::error::{Error, Result};

pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>, // RGBRGB...
}

pub fn decode_image(bytes: &[u8]) -> Result<RgbImage> {
    if bytes.len() >= 2 && bytes[0] == b'B' && bytes[1] == b'M' {
        return decode_bmp(bytes);
    }

    #[cfg(feature = "image")]
    {
        if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
            let mut decoder = zune_jpeg::JpegDecoder::new(bytes);
            let pixels = decoder
                .decode()
                .map_err(|e| Error::Format(format!("JPEG decode error: {e:?}")))?;
            let info = decoder
                .info()
                .ok_or_else(|| Error::Format("Missing JPEG info".into()))?;
            let w = info.width as usize;
            let h = info.height as usize;
            let rgb = match pixels.len() / (w * h) {
                3 => pixels,
                1 => {
                    let mut out = Vec::with_capacity(w * h * 3);
                    for &g in &pixels {
                        out.extend_from_slice(&[g, g, g]);
                    }
                    out
                }
                4 => {
                    let mut out = Vec::with_capacity(w * h * 3);
                    for chunk in pixels.as_chunks::<4>().0 {
                        out.extend_from_slice(&chunk[..3]);
                    }
                    out
                }
                c => {
                    return Err(Error::Format(format!("Unsupported JPEG channel count: {c}")));
                }
            };
            return Ok(RgbImage {
                width: w,
                height: h,
                data: rgb,
            });
        }

        if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
            let mut decoder = zune_png::PngDecoder::new(bytes);
            let result = decoder
                .decode()
                .map_err(|e| Error::Format(format!("PNG decode error: {e:?}")))?;
            let (w, h) = decoder
                .get_dimensions()
                .ok_or_else(|| Error::Format("Missing PNG dimensions".into()))?;
            let raw = result
                .u8()
                .ok_or_else(|| Error::Format("Unsupported 16-bit PNG".into()))?;
            let chans = raw.len() / (w * h);
            let rgb = match chans {
                3 => raw,
                4 => {
                    let mut out = Vec::with_capacity(w * h * 3);
                    for chunk in raw.as_chunks::<4>().0 {
                        out.extend_from_slice(&chunk[..3]);
                    }
                    out
                }
                1 => {
                    let mut out = Vec::with_capacity(w * h * 3);
                    for &g in &raw {
                        out.extend_from_slice(&[g, g, g]);
                    }
                    out
                }
                2 => {
                    let mut out = Vec::with_capacity(w * h * 3);
                    for chunk in raw.as_chunks::<2>().0 {
                        out.extend_from_slice(&[chunk[0], chunk[0], chunk[0]]);
                    }
                    out
                }
                _ => return Err(Error::Format(format!("Unsupported PNG channels: {chans}"))),
            };
            return Ok(RgbImage {
                width: w,
                height: h,
                data: rgb,
            });
        }
    }

    Err(Error::Unsupported("Unsupported or unrecognized image format".into()))
}

fn decode_bmp(bytes: &[u8]) -> Result<RgbImage> {
    if bytes.len() < 54 {
        return Err(Error::Format("Truncated BMP header".into()));
    }
    let pixel_offset = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
    let width = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
    let height = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
    let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
    let comp = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);
    if width <= 0 || height == 0 || comp != 0 || (bpp != 24 && bpp != 32) {
        return Err(Error::Unsupported("Unsupported BMP format".into()));
    }
    let w = width as usize;
    let h = height.unsigned_abs() as usize;
    let top_down = height < 0;
    let row_bytes = (w * (bpp as usize / 8)).div_ceil(4) * 4;
    if pixel_offset + row_bytes * h > bytes.len() {
        return Err(Error::Format("Truncated BMP pixel data".into()));
    }
    let mut rgb = vec![0u8; w * h * 3];
    let step = (bpp / 8) as usize;
    for y in 0..h {
        let src_y = if top_down { y } else { h - 1 - y };
        let row = &bytes[pixel_offset + src_y * row_bytes..];
        for x in 0..w {
            let b = row[x * step];
            let g = row[x * step + 1];
            let r = row[x * step + 2];
            let dst = (y * w + x) * 3;
            rgb[dst] = r;
            rgb[dst + 1] = g;
            rgb[dst + 2] = b;
        }
    }
    Ok(RgbImage {
        width: w,
        height: h,
        data: rgb,
    })
}

pub fn resize_normalize_planar(
    img: &RgbImage,
    out_planar: &mut [f32],
    out_w: usize,
    out_h: usize,
    mean: [f32; 3],
    std: [f32; 3],
) {
    let s_inv = [
        if std[0] != 0.0 { 1.0 / std[0] } else { 2.0 },
        if std[1] != 0.0 { 1.0 / std[1] } else { 2.0 },
        if std[2] != 0.0 { 1.0 / std[2] } else { 2.0 },
    ];
    let scale_y = img.height as f32 / out_h as f32;
    let scale_x = img.width as f32 / out_w as f32;
    let hw = out_h * out_w;

    for oy in 0..out_h {
        let cy = (oy as f32 + 0.5) * scale_y - 0.5;
        let y0 = (cy.floor() as isize).clamp(0, img.height as isize - 1) as usize;
        let y1 = ((cy.floor() as isize) + 1).clamp(0, img.height as isize - 1) as usize;
        let dy = cy - cy.floor();

        for ox in 0..out_w {
            let cx = (ox as f32 + 0.5) * scale_x - 0.5;
            let x0 = (cx.floor() as isize).clamp(0, img.width as isize - 1) as usize;
            let x1 = ((cx.floor() as isize) + 1).clamp(0, img.width as isize - 1) as usize;
            let dx = cx - cx.floor();

            let w00 = (1.0 - dx) * (1.0 - dy);
            let w01 = dx * (1.0 - dy);
            let w10 = (1.0 - dx) * dy;
            let w11 = dx * dy;

            let i00 = (y0 * img.width + x0) * 3;
            let i01 = (y0 * img.width + x1) * 3;
            let i10 = (y1 * img.width + x0) * 3;
            let i11 = (y1 * img.width + x1) * 3;
            let d = &img.data;

            let r = w00 * d[i00] as f32
                + w01 * d[i01] as f32
                + w10 * d[i10] as f32
                + w11 * d[i11] as f32;
            let g = w00 * d[i00 + 1] as f32
                + w01 * d[i01 + 1] as f32
                + w10 * d[i10 + 1] as f32
                + w11 * d[i11 + 1] as f32;
            let b = w00 * d[i00 + 2] as f32
                + w01 * d[i01 + 2] as f32
                + w10 * d[i10 + 2] as f32
                + w11 * d[i11 + 2] as f32;

            let out_idx = oy * out_w + ox;
            out_planar[out_idx] = (r / 255.0 - mean[0]) * s_inv[0];
            out_planar[hw + out_idx] = (g / 255.0 - mean[1]) * s_inv[1];
            out_planar[2 * hw + out_idx] = (b / 255.0 - mean[2]) * s_inv[2];
        }
    }
}

pub fn extract_patches(
    planar: &[f32],
    out_patches: &mut [f32],
    img_w: usize,
    img_h: usize,
    patch_size: usize,
) {
    let patch_w = img_w / patch_size;
    let patch_h = img_h / patch_size;
    let patch_dim = 3 * patch_size * patch_size;
    let plane_stride = img_w * img_h;
    let mut row = 0usize;
    for py_idx in 0..patch_h {
        let py = py_idx * patch_size;
        for px_idx in 0..patch_w {
            let px = px_idx * patch_size;
            let dst = &mut out_patches[row * patch_dim..(row + 1) * patch_dim];
            let mut idx = 0usize;
            for c in 0..3 {
                let plane = &planar[c * plane_stride..];
                for y in 0..patch_size {
                    let src = &plane[(py + y) * img_w + px..][..patch_size];
                    dst[idx..idx + patch_size].copy_from_slice(src);
                    idx += patch_size;
                }
            }
            row += 1;
        }
    }
}
