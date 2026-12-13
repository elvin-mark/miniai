use crate::arena::{AlignedBuffer, AlignedF32};
use crate::error::{Error, Result};
use crate::format::{DType, MINIAI_ALIGNMENT, MINIAI_BLOCK_SIZE};
use crate::kernels;
use crate::kernels::quant::{
    dequantize_row_q4_0, dequantize_row_q8_0, quantize_row_q4_0, quantize_row_q8_0,
};
use crate::model_file::ModelFile;
use crate::tensor::{BlockQ4_0, BlockQ8_0, Weight};
use crate::threadpool::ThreadPool;

pub fn opt_f32<'a>(file: &'a ModelFile, name: &str) -> Result<Option<&'a [f32]>> {
    file.tensor(name).map(|w| w.as_f32()).transpose()
}

pub fn req_f32<'a>(file: &'a ModelFile, name: &str) -> Result<&'a [f32]> {
    file.require_tensor(name)?.as_f32()
}

pub fn resolve_weight_prefixes<'a>(
    file: &'a ModelFile,
    name: &str,
    prefixes: &[&str],
) -> Option<Weight<'a>> {
    if let Some(w) = file.tensor(name) {
        return Some(w);
    }
    for prefix in prefixes {
        let mut full = String::with_capacity(prefix.len() + name.len());
        full.push_str(prefix);
        full.push_str(name);
        if let Some(w) = file.tensor(&full) {
            return Some(w);
        }
    }
    None
}

pub fn resolve_f32_prefixes<'a>(
    file: &'a ModelFile,
    name: &str,
    prefixes: &[&str],
) -> Result<Option<&'a [f32]>> {
    match resolve_weight_prefixes(file, name, prefixes) {
        Some(w) => Ok(Some(w.as_f32()?)),
        None => Ok(None),
    }
}

pub fn resolve_weight<'a>(file: &'a ModelFile, name: &str) -> Option<Weight<'a>> {
    resolve_weight_prefixes(
        file,
        name,
        &[
            "model.",
            "text_model.",
            "language_model.model.",
            "language_model.",
            "transformer.",
        ],
    )
}

pub fn resolve_f32<'a>(file: &'a ModelFile, name: &str) -> Result<Option<&'a [f32]>> {
    match resolve_weight(file, name) {
        Some(w) => Ok(Some(w.as_f32()?)),
        None => Ok(None),
    }
}

pub fn load_labels(file: &ModelFile) -> Vec<String> {
    if let Some(vb) = file.vocab_bytes() {
        String::from_utf8_lossy(vb)
            .lines()
            .map(|l| l.trim_end_matches('\r').to_owned())
            .collect()
    } else {
        Vec::new()
    }
}

pub fn validate_prefill_tokens(
    tokens: &[u32],
    start_pos: usize,
    max_seq_len: usize,
    vocab_size: usize,
) -> Result<()> {
    let prompt_len = tokens.len();
    if prompt_len == 0 || start_pos + prompt_len > max_seq_len {
        return Err(Error::InvalidInput("Prompt exceeds max_seq_len".into()));
    }
    for &t in tokens {
        if (t as usize) >= vocab_size {
            return Err(Error::InvalidInput(format!("Token ID {t} out of range")));
        }
    }
    Ok(())
}

/// Add sequential rows `0..seq_len` from an embedding table directly into `out` without allocating.
pub fn add_sequential_embeddings(
    out: &mut [f32],
    table: Weight<'_>,
    seq_len: usize,
    hidden_dim: usize,
    scratch_row: &mut [f32],
) {
    for s in 0..seq_len {
        let dst = &mut out[s * hidden_dim..(s + 1) * hidden_dim];
        match table.dtype {
            DType::F32 => {
                if let Ok(src) = table.as_f32() {
                    vec_add_inplace(dst, &src[s * hidden_dim..(s + 1) * hidden_dim]);
                }
            }
            DType::Q8_0 => {
                if let Ok(src) = table.as_q8_0() {
                    let nb = hidden_dim / MINIAI_BLOCK_SIZE;
                    dequantize_row_q8_0(&src[s * nb..(s + 1) * nb], &mut scratch_row[..hidden_dim]);
                    vec_add_inplace(dst, &scratch_row[..hidden_dim]);
                }
            }
            DType::Q4_0 => {
                if let Ok(src) = table.as_q4_0() {
                    let nb = hidden_dim / MINIAI_BLOCK_SIZE;
                    dequantize_row_q4_0(&src[s * nb..(s + 1) * nb], &mut scratch_row[..hidden_dim]);
                    vec_add_inplace(dst, &scratch_row[..hidden_dim]);
                }
            }
            DType::I32 => {}
        }
    }
}

/// Transpose `[seq_len, num_heads, head_dim]` to `[num_heads, seq_len, head_dim]`,
/// run `kernels::attention`, and transpose back to `[seq_len, num_heads, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn mha_attention(
    out: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_trans: &mut [f32],
    k_trans: &mut [f32],
    v_trans: &mut [f32],
    out_trans: &mut [f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
    causal: bool,
    mask: Option<&[f32]>,
    pool: Option<&ThreadPool>,
) {
    let hidden_dim = num_heads * head_dim;
    for s in 0..seq_len {
        for h in 0..num_heads {
            let src = s * hidden_dim + h * head_dim;
            let dst = h * seq_len * head_dim + s * head_dim;
            q_trans[dst..dst + head_dim].copy_from_slice(&q[src..src + head_dim]);
            k_trans[dst..dst + head_dim].copy_from_slice(&k[src..src + head_dim]);
            v_trans[dst..dst + head_dim].copy_from_slice(&v[src..src + head_dim]);
        }
    }
    kernels::attention(
        out_trans,
        None,
        q_trans,
        k_trans,
        v_trans,
        1,
        num_heads,
        seq_len,
        seq_len,
        head_dim,
        scale,
        causal,
        mask,
        pool,
    );
    for s in 0..seq_len {
        for h in 0..num_heads {
            let src = h * seq_len * head_dim + s * head_dim;
            let dst = s * hidden_dim + h * head_dim;
            out[dst..dst + head_dim].copy_from_slice(&out_trans[src..src + head_dim]);
        }
    }
}

/// In-place RMSNorm using a caller-supplied scratch buffer (at least `rows * dim` floats).
pub fn rmsnorm_inplace(
    x: &mut [f32],
    gamma: Option<&[f32]>,
    tmp: &mut [f32],
    rows: usize,
    dim: usize,
    eps: f32,
) {
    let n = rows * dim;
    tmp[..n].copy_from_slice(&x[..n]);
    kernels::rmsnorm(&mut x[..n], &tmp[..n], gamma, rows, dim, eps);
}

/// Row-wise in-place RMSNorm using a 256-float stack buffer (zero heap allocation for `dim <= 256`).
pub fn rmsnorm_inplace_rows(
    x: &mut [f32],
    gamma: Option<&[f32]>,
    rows: usize,
    dim: usize,
    eps: f32,
) {
    let mut tmp = [0.0f32; 256];
    let mut heap = Vec::new();
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let buf: &mut [f32] = if dim <= 256 {
            &mut tmp[..dim]
        } else {
            heap.resize(dim, 0.0);
            &mut heap
        };
        buf.copy_from_slice(row);
        kernels::rmsnorm(row, buf, gamma, 1, dim, eps);
    }
}

#[inline]
pub fn relu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
}

#[inline]
pub fn sigmoid_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = 1.0 / (1.0 + (-*v).exp());
    }
}

pub fn l2_normalize(v: &mut [f32]) {
    let mut norm_sq = 0.0f64;
    for &x in v.iter() {
        norm_sq += (x as f64) * (x as f64);
    }
    let norm = norm_sq.sqrt();
    if norm > 1e-12 {
        let inv = (1.0 / norm) as f32;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

pub fn mean_pool_rows(hidden: &[f32], seq_len: usize, dim: usize, out: &mut [f32]) {
    let inv = 1.0 / seq_len as f64;
    for d in 0..dim {
        let mut sum = 0.0f64;
        for s in 0..seq_len {
            sum += hidden[s * dim + d] as f64;
        }
        out[d] = (sum * inv) as f32;
    }
}

pub fn mean_pool_and_normalize(hidden: &[f32], seq_len: usize, dim: usize, out: &mut [f32]) {
    mean_pool_rows(hidden, seq_len, dim, out);
    l2_normalize(&mut out[..dim]);
}

/// Extract non-overlapping `[grid * grid, 3 * patch_size * patch_size]` patches from CHW planar image.
pub fn extract_planar_patches(
    planar: &[f32],
    img_size: usize,
    patch_size: usize,
    out: &mut [f32],
) {
    let grid = img_size / patch_size;
    let patch_dim = 3 * patch_size * patch_size;
    let plane = img_size * img_size;
    let mut idx = 0usize;
    for py in 0..grid {
        for px in 0..grid {
            let dst = &mut out[idx * patch_dim..(idx + 1) * patch_dim];
            let mut k = 0usize;
            for c in 0..3 {
                for dy in 0..patch_size {
                    let row_off = c * plane + (py * patch_size + dy) * img_size + px * patch_size;
                    dst[k..k + patch_size].copy_from_slice(&planar[row_off..row_off + patch_size]);
                    k += patch_size;
                }
            }
            idx += 1;
        }
    }
}

pub fn embedding_lookup(out: &mut [f32], tokens: &[u32], table: Weight<'_>, hidden_dim: usize) {
    for (s, &id) in tokens.iter().enumerate() {
        let idx = id as usize;
        let dst = &mut out[s * hidden_dim..(s + 1) * hidden_dim];
        match table.dtype {
            DType::F32 => {
                if let Ok(src) = table.as_f32() {
                    dst.copy_from_slice(&src[idx * hidden_dim..(idx + 1) * hidden_dim]);
                }
            }
            DType::Q8_0 => {
                if let Ok(src) = table.as_q8_0() {
                    let nb = hidden_dim / MINIAI_BLOCK_SIZE;
                    dequantize_row_q8_0(&src[idx * nb..(idx + 1) * nb], dst);
                }
            }
            DType::Q4_0 => {
                if let Ok(src) = table.as_q4_0() {
                    let nb = hidden_dim / MINIAI_BLOCK_SIZE;
                    dequantize_row_q4_0(&src[idx * nb..(idx + 1) * nb], dst);
                }
            }
            DType::I32 => {}
        }
    }
}

#[inline]
pub fn vec_add(out: &mut [f32], a: &[f32], b: &[f32]) {
    for ((o, &av), &bv) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
        *o = av + bv;
    }
}

#[inline]
pub fn vec_add_inplace(a: &mut [f32], b: &[f32]) {
    for (av, &bv) in a.iter_mut().zip(b.iter()) {
        *av += bv;
    }
}

pub fn rope_partial(
    x: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    pos: usize,
    theta: f32,
    partial_rotary_factor: f32,
) {
    if head_dim == 0 || num_heads == 0 {
        return;
    }
    let half_dim = head_dim / 2;
    let rope_angles = if partial_rotary_factor >= 1.0 {
        half_dim
    } else {
        ((partial_rotary_factor * head_dim as f32) as usize / 2).min(half_dim)
    };
    if rope_angles == 0 {
        return;
    }

    let mut cos_buf = [0.0f32; 512];
    let mut sin_buf = [0.0f32; 512];
    let mut heap_cos = Vec::new();
    let mut heap_sin = Vec::new();
    let (cos_tab, sin_tab): (&mut [f32], &mut [f32]) = if rope_angles <= 512 {
        (&mut cos_buf[..rope_angles], &mut sin_buf[..rope_angles])
    } else {
        heap_cos.resize(rope_angles, 0.0);
        heap_sin.resize(rope_angles, 0.0);
        (&mut heap_cos, &mut heap_sin)
    };

    let pos_f = pos as f32;
    let hd_f = head_dim as f32;
    for i in 0..rope_angles {
        let freq = 1.0 / theta.powf((2 * i) as f32 / hd_f);
        let angle = pos_f * freq;
        cos_tab[i] = angle.cos();
        sin_tab[i] = angle.sin();
    }

    for h in 0..num_heads {
        let xh = &mut x[h * head_dim..(h + 1) * head_dim];
        for i in 0..rope_angles {
            let x0 = xh[i];
            let x1 = xh[i + half_dim];
            let c = cos_tab[i];
            let s = sin_tab[i];
            xh[i] = x0 * c - x1 * s;
            xh[i + half_dim] = x0 * s + x1 * c;
        }
    }
}

pub fn rope(x: &mut [f32], num_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    rope_partial(x, num_heads, head_dim, pos, theta, 1.0);
}

pub struct KvCache {
    pub dtype: DType,
    pub num_layers: usize,
    pub max_seq_len: usize,
    pub kv_dim: usize,
    pub layer_bytes: usize,
    pub step_bytes: usize,
    pub k: AlignedBuffer,
    pub v: AlignedBuffer,
    pub current_pos: usize,
}

impl KvCache {
    pub fn new(
        mut dtype: DType,
        num_layers: usize,
        max_seq_len: usize,
        kv_dim: usize,
    ) -> Result<Self> {
        if dtype != DType::F32 && !kv_dim.is_multiple_of(MINIAI_BLOCK_SIZE) {
            dtype = DType::F32;
        }
        let step_bytes = match dtype {
            DType::Q4_0 => (kv_dim / MINIAI_BLOCK_SIZE) * std::mem::size_of::<BlockQ4_0>(),
            DType::Q8_0 => (kv_dim / MINIAI_BLOCK_SIZE) * std::mem::size_of::<BlockQ8_0>(),
            _ => kv_dim * std::mem::size_of::<f32>(),
        };
        let layer_bytes = max_seq_len
            .checked_mul(step_bytes)
            .ok_or_else(|| Error::OutOfMemory("KV layer size overflow".into()))?;
        let total_bytes = num_layers
            .checked_mul(layer_bytes)
            .ok_or_else(|| Error::OutOfMemory("KV cache size overflow".into()))?
            .max(MINIAI_ALIGNMENT);

        let k = AlignedBuffer::new_zeroed(total_bytes, MINIAI_ALIGNMENT)?;
        let v = AlignedBuffer::new_zeroed(total_bytes, MINIAI_ALIGNMENT)?;
        Ok(Self {
            dtype,
            num_layers,
            max_seq_len,
            kv_dim,
            layer_bytes,
            step_bytes,
            k,
            v,
            current_pos: 0,
        })
    }

    pub fn reset(&mut self) {
        self.current_pos = 0;
    }

    pub fn layer_slices(&self, layer: usize) -> (&[u8], &[u8]) {
        let start = layer * self.layer_bytes;
        let end = start + self.layer_bytes;
        (
            &self.k.as_slice()[start..end],
            &self.v.as_slice()[start..end],
        )
    }

    pub fn write_step(&mut self, layer: usize, pos: usize, k_row: &[f32], v_row: &[f32]) {
        let base = layer * self.layer_bytes + pos * self.step_bytes;
        let k_dst = &mut self.k.as_mut_slice()[base..base + self.step_bytes];
        let v_dst = &mut self.v.as_mut_slice()[base..base + self.step_bytes];
        match self.dtype {
            DType::Q4_0 => {
                let nb = self.kv_dim / MINIAI_BLOCK_SIZE;
                // SAFETY: `k_dst`/`v_dst` are 64-byte aligned and sized for `nb` BlockQ4_0s.
                unsafe {
                    quantize_row_q4_0(
                        k_row,
                        std::slice::from_raw_parts_mut(k_dst.as_mut_ptr().cast::<BlockQ4_0>(), nb),
                    );
                    quantize_row_q4_0(
                        v_row,
                        std::slice::from_raw_parts_mut(v_dst.as_mut_ptr().cast::<BlockQ4_0>(), nb),
                    );
                }
            }
            DType::Q8_0 => {
                let nb = self.kv_dim / MINIAI_BLOCK_SIZE;
                unsafe {
                    quantize_row_q8_0(
                        k_row,
                        std::slice::from_raw_parts_mut(k_dst.as_mut_ptr().cast::<BlockQ8_0>(), nb),
                    );
                    quantize_row_q8_0(
                        v_row,
                        std::slice::from_raw_parts_mut(v_dst.as_mut_ptr().cast::<BlockQ8_0>(), nb),
                    );
                }
            }
            _ => {
                // SAFETY: `k_row`/`v_row` have `kv_dim` f32s; `k_dst`/`v_dst` have `kv_dim * 4` bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        k_row.as_ptr().cast::<u8>(),
                        k_dst.as_mut_ptr(),
                        self.kv_dim * 4,
                    );
                    std::ptr::copy_nonoverlapping(
                        v_row.as_ptr().cast::<u8>(),
                        v_dst.as_mut_ptr(),
                        self.kv_dim * 4,
                    );
                }
            }
        }
    }
}

pub fn dump_logits_if_requested(logits: &[f32]) {
    if let Ok(path) = std::env::var("MINIAI_DUMP_LOGITS")
        && !path.is_empty()
    {
        let mut bytes = Vec::with_capacity(logits.len() * 4);
        for &v in logits {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let _ = std::fs::write(path, bytes);
    }
}

pub fn alloc_f32(len: usize) -> Result<AlignedF32> {
    AlignedF32::new(len)
}
