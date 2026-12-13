#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

use super::gemm::hsum_v128;
use crate::format::DType;
use crate::kernels::attention_common::{
    AttentionOps, attention_impl, gqa_prefill_impl, gqa_step_impl,
};
use crate::threadpool::ThreadPool;
use std::arch::wasm32::*;

#[inline]
unsafe fn dot_f32_wasm(a: *const f32, b: *const f32, len: usize) -> f32 {
    // SAFETY: WASM SIMD128 enabled; caller ensures valid pointers for `len`.
    unsafe {
        let mut acc = f32x4_splat(0.0);
        let mut i = 0;
        while i + 4 <= len {
            let va = v128_load(a.add(i).cast::<v128>());
            let vb = v128_load(b.add(i).cast::<v128>());
            acc = f32x4_add(acc, f32x4_mul(va, vb));
            i += 4;
        }
        let mut sum = hsum_v128(acc);
        while i < len {
            sum += *a.add(i) * *b.add(i);
            i += 1;
        }
        sum
    }
}

#[inline]
unsafe fn fmadd_f32_wasm(out: *mut f32, src: *const f32, scale: f32, len: usize) {
    // SAFETY: WASM SIMD128 enabled; caller ensures valid pointers for `len`.
    unsafe {
        let sv = f32x4_splat(scale);
        let mut i = 0;
        while i + 4 <= len {
            let ov = v128_load(out.add(i).cast::<v128>());
            let xv = v128_load(src.add(i).cast::<v128>());
            v128_store(out.add(i).cast::<v128>(), f32x4_add(ov, f32x4_mul(xv, sv)));
            i += 4;
        }
        while i < len {
            *out.add(i) += scale * *src.add(i);
            i += 1;
        }
    }
}

#[inline]
unsafe fn scale_f32_wasm(out: *mut f32, scale: f32, len: usize) {
    // SAFETY: WASM SIMD128 enabled; caller ensures valid pointer for `len`.
    unsafe {
        let sv = f32x4_splat(scale);
        let mut i = 0;
        while i + 4 <= len {
            let ov = v128_load(out.add(i).cast::<v128>());
            v128_store(out.add(i).cast::<v128>(), f32x4_mul(ov, sv));
            i += 4;
        }
        while i < len {
            *out.add(i) *= scale;
            i += 1;
        }
    }
}

struct WasmAttentionOps;

impl AttentionOps for WasmAttentionOps {
    #[inline]
    unsafe fn dot_f32(a: *const f32, b: *const f32, len: usize) -> f32 {
        // SAFETY: WASM SIMD128 enabled; caller ensures valid pointers.
        unsafe { dot_f32_wasm(a, b, len) }
    }
    #[inline]
    unsafe fn fmadd_f32(out: *mut f32, src: *const f32, scale: f32, len: usize) {
        // SAFETY: WASM SIMD128 enabled; caller ensures valid pointers.
        unsafe { fmadd_f32_wasm(out, src, scale, len) }
    }
    #[inline]
    unsafe fn scale_f32(out: *mut f32, scale: f32, len: usize) {
        // SAFETY: WASM SIMD128 enabled; caller ensures valid pointer.
        unsafe { scale_f32_wasm(out, scale, len) }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn attention(
    out: &mut [f32],
    scratch_scores: Option<&mut [f32]>,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch_size: usize,
    num_heads: usize,
    q_len: usize,
    kv_len: usize,
    head_dim: usize,
    scale: f32,
    causal: bool,
    mask: Option<&[f32]>,
    pool: Option<&ThreadPool>,
) {
    // SAFETY: WASM SIMD128 is enabled via module `#![cfg]`.
    unsafe {
        attention_impl::<WasmAttentionOps>(
            out,
            scratch_scores,
            q,
            k,
            v,
            batch_size,
            num_heads,
            q_len,
            kv_len,
            head_dim,
            scale,
            causal,
            mask,
            pool,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gqa_step(
    out: &mut [f32],
    scores: &mut [f32],
    q: &[f32],
    k_cache: &[u8],
    v_cache: &[u8],
    kv_dtype: DType,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    kv_len: usize,
    scale: f32,
    pool: Option<&ThreadPool>,
) {
    // SAFETY: WASM SIMD128 is enabled via module `#![cfg]`.
    unsafe {
        gqa_step_impl::<WasmAttentionOps>(
            out,
            scores,
            q,
            k_cache,
            v_cache,
            kv_dtype,
            num_heads,
            num_kv_heads,
            head_dim,
            kv_len,
            scale,
            pool,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gqa_prefill(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[u8],
    v_cache: &[u8],
    kv_dtype: DType,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    q_len: usize,
    start_pos: usize,
    scale: f32,
    pool: Option<&ThreadPool>,
) {
    // SAFETY: WASM SIMD128 is enabled via module `#![cfg]`.
    unsafe {
        gqa_prefill_impl::<WasmAttentionOps>(
            out,
            q,
            k_cache,
            v_cache,
            kv_dtype,
            num_heads,
            num_kv_heads,
            head_dim,
            q_len,
            start_pos,
            scale,
            pool,
        );
    }
}
