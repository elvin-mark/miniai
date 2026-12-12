use crate::kernels::{Backend, Kernels, scalar};
use crate::log::LogLevel;

pub fn scalar_kernels() -> &'static Kernels {
    &SCALAR_KERNELS
}

static SCALAR_KERNELS: Kernels = Kernels {
    backend: Backend::Scalar,
    gemm_f32_n_range: scalar::gemm::gemm_f32_n_range,
    gemm_q8_0_n_range: scalar::gemm::gemm_q8_0_n_range,
    gemm_q4_0_n_range: scalar::gemm::gemm_q4_0_n_range,
    rmsnorm_range: scalar::norm_act::rmsnorm_range,
    layernorm_range: scalar::norm_act::layernorm_range,
    silu: scalar::norm_act::silu,
    gelu: scalar::norm_act::gelu,
    quick_gelu: scalar::norm_act::quick_gelu,
    swiglu: scalar::norm_act::swiglu,
    softmax: scalar::norm_act::softmax,
    tanh_softcap: scalar::norm_act::tanh_softcap,
    snake1d_range: scalar::conv_moe::snake1d_range,
    attention: scalar::attention::attention,
    gqa_step: scalar::attention::gqa_step,
    gqa_prefill: scalar::attention::gqa_prefill,
};

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use crate::kernels::{avx2, avx512};

    unsafe fn avx2_gemm_f32(
        c: *mut f32,
        a: *const f32,
        b: *const f32,
        bias: *const f32,
        m: usize,
        n_stride: usize,
        n_range: std::ops::Range<usize>,
        k: usize,
    ) {
        // SAFETY: Only installed after `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`.
        unsafe { avx2::gemm::gemm_f32_n_range(c, a, b, bias, m, n_stride, n_range, k) };
    }
    unsafe fn avx2_gemm_q8(
        c: *mut f32,
        a: *const f32,
        b: *const u8,
        bias: *const f32,
        m: usize,
        n_stride: usize,
        n_range: std::ops::Range<usize>,
        k: usize,
    ) {
        unsafe { avx2::gemm::gemm_q8_0_n_range(c, a, b, bias, m, n_stride, n_range, k) };
    }
    unsafe fn avx2_gemm_q4(
        c: *mut f32,
        a: *const f32,
        b: *const u8,
        bias: *const f32,
        m: usize,
        n_stride: usize,
        n_range: std::ops::Range<usize>,
        k: usize,
    ) {
        unsafe { avx2::gemm::gemm_q4_0_n_range(c, a, b, bias, m, n_stride, n_range, k) };
    }
    fn avx2_rmsnorm(
        out: &mut [f32],
        x: &[f32],
        gamma: Option<&[f32]>,
        s: usize,
        e: usize,
        dim: usize,
        eps: f32,
    ) {
        unsafe { avx2::norm_act::rmsnorm_range(out, x, gamma, s, e, dim, eps) };
    }
    fn avx2_layernorm(
        out: &mut [f32],
        x: &[f32],
        gamma: Option<&[f32]>,
        beta: Option<&[f32]>,
        s: usize,
        e: usize,
        dim: usize,
        eps: f32,
    ) {
        unsafe { avx2::norm_act::layernorm_range(out, x, gamma, beta, s, e, dim, eps) };
    }
    fn avx2_silu(x: &mut [f32]) {
        unsafe { avx2::norm_act::silu(x) };
    }
    fn avx2_swiglu(g: &mut [f32], u: &[f32]) {
        unsafe { avx2::norm_act::swiglu(g, u) };
    }
    fn avx2_gelu(x: &mut [f32]) {
        unsafe { avx2::norm_act::gelu(x) };
    }
    fn avx2_quick_gelu(x: &mut [f32]) {
        unsafe { avx2::norm_act::quick_gelu(x) };
    }
    fn avx2_tanh_softcap(x: &mut [f32], cap: f32) {
        unsafe { avx2::norm_act::tanh_softcap(x, cap) };
    }
    fn avx2_snake1d_range(
        x: &mut [f32],
        alpha: &[f32],
        start_c: usize,
        end_c: usize,
        len: usize,
    ) {
        unsafe { avx2::norm_act::snake1d_range(x, alpha, start_c, end_c, len) };
    }
    fn avx512_snake1d_range(
        x: &mut [f32],
        alpha: &[f32],
        start_c: usize,
        end_c: usize,
        len: usize,
    ) {
        unsafe { avx512::norm_act::snake1d_range(x, alpha, start_c, end_c, len) };
    }
    fn avx2_softmax(x: &mut [f32], rows: usize, len: usize) {
        unsafe { avx2::norm_act::softmax(x, rows, len) };
    }
    fn avx2_attention(
        out: &mut [f32],
        scratch_scores: Option<&mut [f32]>,
        q: &[f32],
        k_buf: &[f32],
        v_buf: &[f32],
        batch_size: usize,
        num_heads: usize,
        q_len: usize,
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        causal: bool,
        mask: Option<&[f32]>,
        pool: Option<&crate::threadpool::ThreadPool>,
    ) {
        unsafe {
            avx2::attention::attention(
                out,
                scratch_scores,
                q,
                k_buf,
                v_buf,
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
    fn avx2_gqa_step(
        out: &mut [f32],
        scores: &mut [f32],
        q: &[f32],
        k_cache: &[u8],
        v_cache: &[u8],
        kv_dtype: crate::format::DType,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        kv_len: usize,
        scale: f32,
        pool: Option<&crate::threadpool::ThreadPool>,
    ) {
        unsafe {
            avx2::attention::gqa_step(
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
    fn avx2_gqa_prefill(
        out: &mut [f32],
        q: &[f32],
        k_cache: &[u8],
        v_cache: &[u8],
        kv_dtype: crate::format::DType,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        q_len: usize,
        start_pos: usize,
        scale: f32,
        pool: Option<&crate::threadpool::ThreadPool>,
    ) {
        unsafe {
            avx2::attention::gqa_prefill(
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

    pub static AVX2_KERNELS: Kernels = Kernels {
        backend: Backend::Avx2,
        gemm_f32_n_range: avx2_gemm_f32,
        gemm_q8_0_n_range: avx2_gemm_q8,
        gemm_q4_0_n_range: avx2_gemm_q4,
        rmsnorm_range: avx2_rmsnorm,
        layernorm_range: avx2_layernorm,
        silu: avx2_silu,
        gelu: avx2_gelu,
        quick_gelu: avx2_quick_gelu,
        swiglu: avx2_swiglu,
        softmax: avx2_softmax,
        tanh_softcap: avx2_tanh_softcap,
        snake1d_range: avx2_snake1d_range,
        attention: avx2_attention,
        gqa_step: avx2_gqa_step,
        gqa_prefill: avx2_gqa_prefill,
    };

    unsafe fn avx512_gemm_f32(
        c: *mut f32,
        a: *const f32,
        b: *const f32,
        bias: *const f32,
        m: usize,
        n_stride: usize,
        n_range: std::ops::Range<usize>,
        k: usize,
    ) {
        unsafe { avx512::gemm::gemm_f32_n_range(c, a, b, bias, m, n_stride, n_range, k) };
    }
    unsafe fn avx512_gemm_q8(
        c: *mut f32,
        a: *const f32,
        b: *const u8,
        bias: *const f32,
        m: usize,
        n_stride: usize,
        n_range: std::ops::Range<usize>,
        k: usize,
    ) {
        unsafe { avx512::gemm::gemm_q8_0_n_range(c, a, b, bias, m, n_stride, n_range, k) };
    }
    unsafe fn avx512_gemm_q4(
        c: *mut f32,
        a: *const f32,
        b: *const u8,
        bias: *const f32,
        m: usize,
        n_stride: usize,
        n_range: std::ops::Range<usize>,
        k: usize,
    ) {
        unsafe { avx512::gemm::gemm_q4_0_n_range(c, a, b, bias, m, n_stride, n_range, k) };
    }
    fn avx512_rmsnorm(
        out: &mut [f32],
        x: &[f32],
        gamma: Option<&[f32]>,
        s: usize,
        e: usize,
        dim: usize,
        eps: f32,
    ) {
        unsafe { avx512::norm_act::rmsnorm_range(out, x, gamma, s, e, dim, eps) };
    }

    fn avx512_attention(
        out: &mut [f32],
        scratch_scores: Option<&mut [f32]>,
        q: &[f32],
        k_buf: &[f32],
        v_buf: &[f32],
        batch_size: usize,
        num_heads: usize,
        q_len: usize,
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        causal: bool,
        mask: Option<&[f32]>,
        pool: Option<&crate::threadpool::ThreadPool>,
    ) {
        unsafe {
            avx512::attention::attention(
                out,
                scratch_scores,
                q,
                k_buf,
                v_buf,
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
    fn avx512_gqa_step(
        out: &mut [f32],
        scores: &mut [f32],
        q: &[f32],
        k_cache: &[u8],
        v_cache: &[u8],
        kv_dtype: crate::format::DType,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        kv_len: usize,
        scale: f32,
        pool: Option<&crate::threadpool::ThreadPool>,
    ) {
        unsafe {
            avx512::attention::gqa_step(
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
    fn avx512_gqa_prefill(
        out: &mut [f32],
        q: &[f32],
        k_cache: &[u8],
        v_cache: &[u8],
        kv_dtype: crate::format::DType,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        q_len: usize,
        start_pos: usize,
        scale: f32,
        pool: Option<&crate::threadpool::ThreadPool>,
    ) {
        unsafe {
            avx512::attention::gqa_prefill(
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

    pub static AVX512_KERNELS: Kernels = Kernels {
        backend: Backend::Avx512,
        gemm_f32_n_range: avx512_gemm_f32,
        gemm_q8_0_n_range: avx512_gemm_q8,
        gemm_q4_0_n_range: avx512_gemm_q4,
        rmsnorm_range: avx512_rmsnorm,
        layernorm_range: avx2_layernorm,
        silu: avx2_silu,
        gelu: avx2_gelu,
        quick_gelu: avx2_quick_gelu,
        swiglu: avx2_swiglu,
        softmax: avx2_softmax,
        tanh_softcap: avx2_tanh_softcap,
        snake1d_range: avx512_snake1d_range,
        attention: avx512_attention,
        gqa_step: avx512_gqa_step,
        gqa_prefill: avx512_gqa_prefill,
    };
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::*;
    use crate::kernels::neon;

    pub static NEON_KERNELS: Kernels = Kernels {
        backend: Backend::Neon,
        gemm_f32_n_range: neon::gemm::gemm_f32_n_range,
        gemm_q8_0_n_range: neon::gemm::gemm_q8_0_n_range,
        gemm_q4_0_n_range: neon::gemm::gemm_q4_0_n_range,
        rmsnorm_range: neon::norm_act::rmsnorm_range,
        layernorm_range: scalar::norm_act::layernorm_range,
        silu: scalar::norm_act::silu,
        gelu: scalar::norm_act::gelu,
        quick_gelu: scalar::norm_act::quick_gelu,
        swiglu: scalar::norm_act::swiglu,
        softmax: scalar::norm_act::softmax,
        tanh_softcap: scalar::norm_act::tanh_softcap,
        snake1d_range: neon::norm_act::snake1d_range,
        attention: neon::attention::attention,
        gqa_step: neon::attention::gqa_step,
        gqa_prefill: neon::attention::gqa_prefill,
    };
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_simd {
    use super::*;
    use crate::kernels::wasm;

    pub static WASM_KERNELS: Kernels = Kernels {
        backend: Backend::Wasm,
        gemm_f32_n_range: wasm::gemm::gemm_f32_n_range,
        gemm_q8_0_n_range: wasm::gemm::gemm_q8_0_n_range,
        gemm_q4_0_n_range: wasm::gemm::gemm_q4_0_n_range,
        rmsnorm_range: wasm::norm_act::rmsnorm_range,
        layernorm_range: scalar::norm_act::layernorm_range,
        silu: scalar::norm_act::silu,
        gelu: scalar::norm_act::gelu,
        quick_gelu: scalar::norm_act::quick_gelu,
        swiglu: scalar::norm_act::swiglu,
        softmax: scalar::norm_act::softmax,
        tanh_softcap: scalar::norm_act::tanh_softcap,
        snake1d_range: wasm::norm_act::snake1d_range,
        attention: wasm::attention::attention,
        gqa_step: wasm::attention::gqa_step,
        gqa_prefill: wasm::attention::gqa_prefill,
    };
}

pub fn select_for(requested: Option<Backend>) -> &'static Kernels {
    if let Some(req) = requested {
        match req {
            Backend::Scalar => return &SCALAR_KERNELS,
            Backend::Avx2 => {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                    return &x86::AVX2_KERNELS;
                }
                crate::miniai_log!(
                    LogLevel::Warn,
                    "[miniai] Requested backend 'avx2' is not supported on this CPU, falling back\n"
                );
            }
            Backend::Avx512 => {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx512f")
                    && std::is_x86_feature_detected!("avx512bw")
                    && std::is_x86_feature_detected!("avx512dq")
                    && std::is_x86_feature_detected!("avx512vl")
                {
                    return &x86::AVX512_KERNELS;
                }
                crate::miniai_log!(
                    LogLevel::Warn,
                    "[miniai] Requested backend 'avx512' is not supported on this CPU, falling back\n"
                );
            }
            Backend::Neon => {
                #[cfg(target_arch = "aarch64")]
                return &arm::NEON_KERNELS;
                #[cfg(not(target_arch = "aarch64"))]
                crate::miniai_log!(
                    LogLevel::Warn,
                    "[miniai] Requested backend 'neon' is not supported on this CPU, falling back\n"
                );
            }
            Backend::Wasm => {
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                return &wasm_simd::WASM_KERNELS;
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                crate::miniai_log!(
                    LogLevel::Warn,
                    "[miniai] Requested backend 'wasm' is not supported on this target, falling back\n"
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512vl")
        {
            return &x86::AVX512_KERNELS;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return &x86::AVX2_KERNELS;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return &arm::NEON_KERNELS;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return &wasm_simd::WASM_KERNELS;
    }
    #[allow(unreachable_code)]
    &SCALAR_KERNELS
}

pub fn auto_select() -> &'static Kernels {
    let env_req = std::env::var("MINIAI_BACKEND").ok().and_then(|s| {
        match s.trim().to_ascii_lowercase().as_str() {
            "scalar" => Some(Backend::Scalar),
            "avx2" => Some(Backend::Avx2),
            "avx512" => Some(Backend::Avx512),
            "neon" => Some(Backend::Neon),
            "wasm" => Some(Backend::Wasm),
            _ => None,
        }
    });
    select_for(env_req)
}
