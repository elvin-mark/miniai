pub mod avx2;
pub mod avx512;
pub mod dispatch;
pub mod neon;
pub mod quant;
pub mod sampling;
pub mod scalar;
pub mod wasm;

use crate::error::{Error, Result};
use crate::format::{DType, MINIAI_BLOCK_SIZE};
use crate::tensor::{BlockQ8_0, Weight};
use crate::threadpool::ThreadPool;
use std::cell::RefCell;
use std::ops::Range;
use std::sync::atomic::{AtomicPtr, Ordering};

thread_local! {
    static QA_SCRATCH: RefCell<Vec<BlockQ8_0>> = const { RefCell::new(Vec::new()) };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Scalar,
    Avx2,
    Avx512,
    Neon,
    Wasm,
}

impl Backend {
    pub fn name(self) -> &'static str {
        match self {
            Backend::Scalar => "Scalar (Pure Rust)",
            Backend::Avx2 => "AVX2+FMA (256-bit SIMD)",
            Backend::Avx512 => "AVX-512 (512-bit SIMD)",
            Backend::Neon => "ARM NEON (128-bit SIMD)",
            Backend::Wasm => "WASM SIMD128 (128-bit SIMD)",
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Backend::Scalar => "scalar",
            Backend::Avx2 => "avx2",
            Backend::Avx512 => "avx512",
            Backend::Neon => "neon",
            Backend::Wasm => "wasm",
        }
    }
}

pub struct Kernels {
    pub backend: Backend,
    pub gemm_f32_n_range: unsafe fn(
        c: *mut f32,
        a: *const f32,
        b: *const f32,
        bias: *const f32,
        m: usize,
        n_stride: usize,
        n_range: Range<usize>,
        k: usize,
    ),
    pub gemm_q8_0_n_range: unsafe fn(
        c: *mut f32,
        a: *const f32,
        b: *const u8,
        bias: *const f32,
        m: usize,
        n_stride: usize,
        n_range: Range<usize>,
        k: usize,
    ),
    pub gemm_q4_0_n_range: unsafe fn(
        c: *mut f32,
        a: *const f32,
        b: *const u8,
        bias: *const f32,
        m: usize,
        n_stride: usize,
        n_range: Range<usize>,
        k: usize,
    ),
    pub rmsnorm_range: fn(
        out: &mut [f32],
        x: &[f32],
        gamma: Option<&[f32]>,
        start_row: usize,
        end_row: usize,
        dim: usize,
        eps: f32,
    ),
    pub layernorm_range: fn(
        out: &mut [f32],
        x: &[f32],
        gamma: Option<&[f32]>,
        beta: Option<&[f32]>,
        start_row: usize,
        end_row: usize,
        dim: usize,
        eps: f32,
    ),
    pub silu: fn(&mut [f32]),
    pub gelu: fn(&mut [f32]),
    pub quick_gelu: fn(&mut [f32]),
    pub swiglu: fn(&mut [f32], &[f32]),
    pub softmax: fn(&mut [f32], usize, usize),
    pub tanh_softcap: fn(&mut [f32], f32),
    pub snake1d_range: fn(
        x: &mut [f32],
        alpha: &[f32],
        start_c: usize,
        end_c: usize,
        len: usize,
    ),
    pub attention: fn(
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
        pool: Option<&ThreadPool>,
    ),
    pub gqa_step: fn(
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
    ),
    pub gqa_prefill: fn(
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
    ),
}

static ACTIVE_KERNELS: AtomicPtr<Kernels> = AtomicPtr::new(std::ptr::null_mut());

pub fn k() -> &'static Kernels {
    let ptr = ACTIVE_KERNELS.load(Ordering::Acquire);
    if !ptr.is_null() {
        // SAFETY: `ACTIVE_KERNELS` only ever stores `&'static Kernels`.
        return unsafe { &*ptr };
    }
    let selected = dispatch::auto_select();
    ACTIVE_KERNELS.store(
        (selected as *const Kernels).cast_mut(),
        Ordering::Release,
    );
    selected
}

pub fn set_backend(name: &str) -> Result<Backend> {
    let req = match name.trim().to_ascii_lowercase().as_str() {
        "scalar" => Backend::Scalar,
        "avx2" => Backend::Avx2,
        "avx512" => Backend::Avx512,
        "neon" => Backend::Neon,
        "wasm" => Backend::Wasm,
        _ => return Err(Error::InvalidInput(format!("Unknown backend: {name}"))),
    };
    let selected = dispatch::select_for(Some(req));
    ACTIVE_KERNELS.store(
        (selected as *const Kernels).cast_mut(),
        Ordering::Release,
    );
    Ok(selected.backend)
}

pub fn active_backend() -> Backend {
    k().backend
}

#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
// SAFETY: Used only when each worker thread operates on disjoint indices.
unsafe impl<T> Send for SendPtr<T> {}
// SAFETY: Used only when each worker thread operates on disjoint indices.
unsafe impl<T> Sync for SendPtr<T> {}

#[derive(Clone, Copy)]
struct SendConstPtr<T>(*const T);
// SAFETY: Read-only pointer shared across worker threads for the duration of `parallel_for`.
unsafe impl<T> Send for SendConstPtr<T> {}
// SAFETY: Read-only pointer shared across worker threads for the duration of `parallel_for`.
unsafe impl<T> Sync for SendConstPtr<T> {}

pub fn gemm(
    c: &mut [f32],
    a: &[f32],
    w: Weight<'_>,
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k_dim: usize,
    pool: Option<&ThreadPool>,
) {
    debug_assert!(a.len() >= m * k_dim);
    debug_assert!(c.len() >= m * n);
    let kernels = k();

    #[cfg(target_arch = "x86_64")]
    if kernels.backend == Backend::Avx2
        && matches!(w.dtype, DType::Q8_0 | DType::Q4_0)
        && k_dim.is_multiple_of(MINIAI_BLOCK_SIZE)
    {
        let nb = k_dim / MINIAI_BLOCK_SIZE;
        QA_SCRATCH.with(|cell| {
            let mut qa = cell.borrow_mut();
            let need = m * nb;
            if qa.len() < need {
                qa.resize(need, BlockQ8_0 { d: 0.0, qs: [0; 32] });
            }
            for row in 0..m {
                // SAFETY: Avx2 backend is only active when AVX2+FMA is supported.
                unsafe {
                    avx2::gemm::quantize_row_q8_0(
                        a.as_ptr().add(row * k_dim),
                        qa.as_mut_ptr().add(row * nb),
                        k_dim,
                    );
                }
            }
            let c_ptr = SendPtr(c.as_mut_ptr());
            let qa_ptr = SendConstPtr(qa.as_ptr());
            let b_ptr = SendConstPtr(w.as_ptr());
            let bias_p = SendConstPtr(bias.map_or(std::ptr::null(), |b| b.as_ptr()));
            let dtype = w.dtype;
            let run_n = |start_n: usize, end_n: usize| {
                let cp = c_ptr;
                let qp = qa_ptr;
                let bp = b_ptr;
                let biasp = bias_p;
                // SAFETY: `start_n..end_n` are disjoint; `qa` is valid for `m * nb` blocks.
                unsafe {
                    match dtype {
                        DType::Q8_0 => avx2::gemm::gemm_q8_0_qa_n_range(
                            cp.0, qp.0, bp.0, biasp.0, m, n, start_n..end_n, k_dim,
                        ),
                        DType::Q4_0 => avx2::gemm::gemm_q4_0_qa_n_range(
                            cp.0, qp.0, bp.0, biasp.0, m, n, start_n..end_n, k_dim,
                        ),
                        _ => {}
                    }
                }
            };
            if let Some(p) = pool {
                let nt = p.num_threads();
                if nt <= 1 || (m == 1 && n <= 64) {
                    run_n(0, n);
                } else {
                    let chunk = n.div_ceil(nt).max(1);
                    p.parallel_for(0, n, chunk, &|s, e, _| run_n(s, e));
                }
            } else {
                run_n(0, n);
            }
        });
        return;
    }

    let bias_ptr = bias.map_or(std::ptr::null(), |b| b.as_ptr());
    let c_ptr = SendPtr(c.as_mut_ptr());
    let a_ptr = SendConstPtr(a.as_ptr());
    let b_ptr = SendConstPtr(w.as_ptr());
    let bias_p = SendConstPtr(bias_ptr);
    let dtype = w.dtype;

    let run_n = |start_n: usize, end_n: usize| {
        let cp = c_ptr;
        let ap = a_ptr;
        let bp = b_ptr;
        let biasp = bias_p;
        // SAFETY: `start_n..end_n` are disjoint across workers; buffers are valid for `m * n` and `m * k_dim`.
        unsafe {
            match dtype {
                DType::F32 => (kernels.gemm_f32_n_range)(
                    cp.0,
                    ap.0,
                    bp.0.cast::<f32>(),
                    biasp.0,
                    m,
                    n,
                    start_n..end_n,
                    k_dim,
                ),
                DType::Q8_0 => (kernels.gemm_q8_0_n_range)(
                    cp.0,
                    ap.0,
                    bp.0,
                    biasp.0,
                    m,
                    n,
                    start_n..end_n,
                    k_dim,
                ),
                DType::Q4_0 => (kernels.gemm_q4_0_n_range)(
                    cp.0,
                    ap.0,
                    bp.0,
                    biasp.0,
                    m,
                    n,
                    start_n..end_n,
                    k_dim,
                ),
                DType::I32 => {}
            }
        }
    };

    if let Some(p) = pool {
        let nt = p.num_threads();
        if nt <= 1 || (m == 1 && n <= 64) {
            run_n(0, n);
        } else {
            let chunk = n.div_ceil(nt).max(1);
            p.parallel_for(0, n, chunk, &|s, e, _| run_n(s, e));
        }
    } else {
        run_n(0, n);
    }
}

pub struct GemmProj<'a> {
    pub out: &'a mut [f32],
    pub w: Weight<'a>,
    pub bias: Option<&'a [f32]>,
    pub n: usize,
}

#[derive(Clone, Copy)]
struct RawProj {
    c: SendPtr<f32>,
    b: SendConstPtr<u8>,
    bias: SendConstPtr<f32>,
    dtype: DType,
    n: usize,
}

pub fn gemm_multi(
    a: &[f32],
    m: usize,
    k_dim: usize,
    projs: &mut [GemmProj<'_>],
    pool: Option<&ThreadPool>,
) {
    let total_n: usize = projs.iter().map(|p| p.n).sum();
    if total_n == 0 {
        return;
    }
    let kernels = k();

    let raw_projs: Vec<RawProj> = projs
        .iter_mut()
        .map(|p| RawProj {
            c: SendPtr(p.out.as_mut_ptr()),
            b: SendConstPtr(p.w.as_ptr()),
            bias: SendConstPtr(p.bias.map_or(std::ptr::null(), |b| b.as_ptr())),
            dtype: p.w.dtype,
            n: p.n,
        })
        .collect();

    #[cfg(target_arch = "x86_64")]
    let use_avx2_qa = kernels.backend == Backend::Avx2
        && k_dim.is_multiple_of(MINIAI_BLOCK_SIZE)
        && raw_projs
            .iter()
            .all(|p| matches!(p.dtype, DType::Q8_0 | DType::Q4_0));
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2_qa = false;

    if use_avx2_qa {
        #[cfg(target_arch = "x86_64")]
        {
            let nb = k_dim / MINIAI_BLOCK_SIZE;
            QA_SCRATCH.with(|cell| {
                let mut qa = cell.borrow_mut();
                let need = m * nb;
                if qa.len() < need {
                    qa.resize(need, BlockQ8_0 { d: 0.0, qs: [0; 32] });
                }
                for row in 0..m {
                    unsafe {
                        avx2::gemm::quantize_row_q8_0(
                            a.as_ptr().add(row * k_dim),
                            qa.as_mut_ptr().add(row * nb),
                            k_dim,
                        );
                    }
                }
                let qa_ptr = SendConstPtr(qa.as_ptr());
                let run_n = |start_n: usize, end_n: usize| {
                    let qp = qa_ptr;
                    let mut offset = 0usize;
                    for p in &raw_projs {
                        let p_end = offset + p.n;
                        let lo = start_n.max(offset);
                        let hi = end_n.min(p_end);
                        if lo < hi {
                            let s = lo - offset;
                            let e = hi - offset;
                            unsafe {
                                match p.dtype {
                                    DType::Q8_0 => avx2::gemm::gemm_q8_0_qa_n_range(
                                        p.c.0, qp.0, p.b.0, p.bias.0, m, p.n, s..e, k_dim,
                                    ),
                                    DType::Q4_0 => avx2::gemm::gemm_q4_0_qa_n_range(
                                        p.c.0, qp.0, p.b.0, p.bias.0, m, p.n, s..e, k_dim,
                                    ),
                                    _ => {}
                                }
                            }
                        }
                        offset = p_end;
                    }
                };
                if let Some(p) = pool {
                    let nt = p.num_threads();
                    if nt <= 1 || (m == 1 && total_n <= 64) {
                        run_n(0, total_n);
                    } else {
                        let chunk = total_n.div_ceil(nt).max(1);
                        p.parallel_for(0, total_n, chunk, &|s, e, _| run_n(s, e));
                    }
                } else {
                    run_n(0, total_n);
                }
            });
            return;
        }
    }

    let a_ptr = SendConstPtr(a.as_ptr());
    let run_n = |start_n: usize, end_n: usize| {
        let ap = a_ptr;
        let mut offset = 0usize;
        for p in &raw_projs {
            let p_end = offset + p.n;
            let lo = start_n.max(offset);
            let hi = end_n.min(p_end);
            if lo < hi {
                let s = lo - offset;
                let e = hi - offset;
                unsafe {
                    match p.dtype {
                        DType::F32 => (kernels.gemm_f32_n_range)(
                            p.c.0,
                            ap.0,
                            p.b.0.cast::<f32>(),
                            p.bias.0,
                            m,
                            p.n,
                            s..e,
                            k_dim,
                        ),
                        DType::Q8_0 => (kernels.gemm_q8_0_n_range)(
                            p.c.0, ap.0, p.b.0, p.bias.0, m, p.n, s..e, k_dim,
                        ),
                        DType::Q4_0 => (kernels.gemm_q4_0_n_range)(
                            p.c.0, ap.0, p.b.0, p.bias.0, m, p.n, s..e, k_dim,
                        ),
                        DType::I32 => {}
                    }
                }
            }
            offset = p_end;
        }
    };

    if let Some(p) = pool {
        let nt = p.num_threads();
        if nt <= 1 || (m == 1 && total_n <= 64) {
            run_n(0, total_n);
        } else {
            let chunk = total_n.div_ceil(nt).max(1);
            p.parallel_for(0, total_n, chunk, &|s, e, _| run_n(s, e));
        }
    } else {
        run_n(0, total_n);
    }
}

pub fn gemm_swiglu(
    c: &mut [f32],
    a: &[f32],
    w_gate: Weight<'_>,
    w_up: Weight<'_>,
    tmp_up: &mut [f32],
    m: usize,
    n: usize,
    k_dim: usize,
    pool: Option<&ThreadPool>,
) {
    let mut projs = [
        GemmProj {
            out: c,
            w: w_gate,
            bias: None,
            n,
        },
        GemmProj {
            out: tmp_up,
            w: w_up,
            bias: None,
            n,
        },
    ];
    gemm_multi(a, m, k_dim, &mut projs, pool);
    swiglu(&mut c[..m * n], &tmp_up[..m * n]);
}

pub fn rmsnorm(
    out: &mut [f32],
    x: &[f32],
    gamma: Option<&[f32]>,
    num_rows: usize,
    dim: usize,
    eps: f32,
) {
    (k().rmsnorm_range)(out, x, gamma, 0, num_rows, dim, eps);
}

pub fn rmsnorm_1p(
    out: &mut [f32],
    x: &[f32],
    gamma: Option<&[f32]>,
    num_rows: usize,
    dim: usize,
    eps: f32,
) {
    scalar::norm_act::rmsnorm_1p(out, x, gamma, num_rows, dim, eps);
}

pub fn layernorm(
    out: &mut [f32],
    x: &[f32],
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    num_rows: usize,
    dim: usize,
    eps: f32,
) {
    (k().layernorm_range)(out, x, gamma, beta, 0, num_rows, dim, eps);
}

pub fn silu(x: &mut [f32]) {
    (k().silu)(x);
}

pub fn gelu(x: &mut [f32]) {
    (k().gelu)(x);
}

pub fn quick_gelu(x: &mut [f32]) {
    (k().quick_gelu)(x);
}

pub fn swiglu(gate: &mut [f32], up: &[f32]) {
    (k().swiglu)(gate, up);
}

pub fn softmax(x: &mut [f32], num_rows: usize, row_len: usize) {
    (k().softmax)(x, num_rows, row_len);
}

pub fn tanh_softcap(x: &mut [f32], cap: f32) {
    (k().tanh_softcap)(x, cap);
}

pub fn conv1d(
    out: &mut [f32],
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    in_channels: usize,
    out_channels: usize,
    in_len: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    pool: Option<&ThreadPool>,
) {
    scalar::conv_moe::conv1d(
        out,
        input,
        weight,
        bias,
        in_channels,
        out_channels,
        in_len,
        kernel_size,
        stride,
        padding,
        pool,
    );
}

pub fn conv1d_dilated(
    out: &mut [f32],
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    in_channels: usize,
    out_channels: usize,
    in_len: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    pool: Option<&ThreadPool>,
) {
    scalar::conv_moe::conv1d_dilated(
        out,
        input,
        weight,
        bias,
        in_channels,
        out_channels,
        in_len,
        kernel_size,
        stride,
        padding,
        dilation,
        pool,
    );
}

pub fn conv_transpose1d(
    out: &mut [f32],
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    in_channels: usize,
    out_channels: usize,
    in_len: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    groups: usize,
    pool: Option<&ThreadPool>,
) {
    scalar::conv_moe::conv_transpose1d(
        out,
        input,
        weight,
        bias,
        in_channels,
        out_channels,
        in_len,
        kernel_size,
        stride,
        padding,
        groups,
        pool,
    );
}

pub fn snake1d(x: &mut [f32], alpha: &[f32], channels: usize, len: usize) {
    snake1d_parallel(x, alpha, channels, len, None);
}

pub fn snake1d_parallel(
    x: &mut [f32],
    alpha: &[f32],
    channels: usize,
    len: usize,
    pool: Option<&ThreadPool>,
) {
    if channels == 0 || len == 0 {
        return;
    }
    let func = k().snake1d_range;
    if let Some(p) = pool
        && p.num_threads() > 1
        && channels > 1
    {
        let x_ptr = x.as_mut_ptr() as usize;
        let x_len = x.len();
        let chunk = channels.div_ceil(p.num_threads()).max(1);
        p.parallel_for(0, channels, chunk, &|start, end, _| {
            // SAFETY: Each worker processes disjoint channel rows `start..end` of `x`.
            let x_slice = unsafe { std::slice::from_raw_parts_mut(x_ptr as *mut f32, x_len) };
            func(x_slice, alpha, start, end, len);
        });
    } else {
        func(x, alpha, 0, channels, len);
    }
}

pub fn instance_norm_1d(
    in_out: &mut [f32],
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    channels: usize,
    len: usize,
    eps: f32,
) {
    scalar::conv_moe::instance_norm_1d(in_out, gamma, beta, channels, len, eps);
}

pub fn sinusoidal_pos_embedding(out: &mut [f32], max_len: usize, dim: usize) {
    scalar::conv_moe::sinusoidal_pos_embedding(out, max_len, dim);
}

pub fn leaky_relu(x: &mut [f32], negative_slope: f32) {
    scalar::conv_moe::leaky_relu(x, negative_slope);
}

#[allow(clippy::too_many_arguments)]
pub fn bilstm(
    out: &mut [f32],
    input: &[f32],
    w_ih_fwd: &[f32],
    w_hh_fwd: &[f32],
    b_ih_fwd: Option<&[f32]>,
    b_hh_fwd: Option<&[f32]>,
    w_ih_rev: &[f32],
    w_hh_rev: &[f32],
    b_ih_rev: Option<&[f32]>,
    b_hh_rev: Option<&[f32]>,
    seq_len: usize,
    in_dim: usize,
    hidden_dim: usize,
    pool: Option<&ThreadPool>,
) {
    scalar::conv_moe::bilstm(
        out,
        input,
        w_ih_fwd,
        w_hh_fwd,
        b_ih_fwd,
        b_hh_fwd,
        w_ih_rev,
        w_hh_rev,
        b_ih_rev,
        b_hh_rev,
        seq_len,
        in_dim,
        hidden_dim,
        pool,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn moe_route_topk(
    hidden_state: &[f32],
    router_weight: Weight<'_>,
    expert_bias: Option<&[f32]>,
    num_experts: usize,
    hidden_dim: usize,
    top_k: usize,
    norm_topk_prob: bool,
    out_indices: &mut [usize],
    out_weights: &mut [f32],
) {
    scalar::conv_moe::moe_route_topk(
        hidden_state,
        router_weight,
        expert_bias,
        num_experts,
        hidden_dim,
        top_k,
        norm_topk_prob,
        out_indices,
        out_weights,
    );
}

pub fn attention(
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
    pool: Option<&ThreadPool>,
) {
    (k().attention)(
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
    (k().gqa_step)(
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
    (k().gqa_prefill)(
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
