use miniai::format::{DType, MINIAI_BLOCK_SIZE};
use miniai::kernels::quant::{
    dequantize_row_q4_0, dequantize_row_q8_0, quantize_row_q4_0, quantize_row_q8_0,
};
use miniai::kernels::sampling::sample_token_ex;
use miniai::kernels::{
    Backend, GemmProj, active_backend, gelu, gemm, gemm_multi, gemm_swiglu, gqa_prefill,
    gqa_step, layernorm, moe_route_topk, rmsnorm, set_backend, silu, softmax, swiglu,
};
use miniai::models::common::rope_partial;
use miniai::tensor::{BlockQ4_0, BlockQ8_0, Weight};

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let bits = ((*seed >> 32) as u32) as f32 / (u32::MAX as f32);
    bits * 2.0 - 1.0
}

#[test]
fn test_quant_roundtrip() {
    let mut seed = 42u64;
    let src: Vec<f32> = (0..128).map(|_| lcg(&mut seed) * 3.0).collect();

    let mut q8 = vec![BlockQ8_0 { d: 0.0, qs: [0; 32] }; 128 / MINIAI_BLOCK_SIZE];
    let mut dec8 = vec![0.0f32; 128];
    quantize_row_q8_0(&src, &mut q8);
    dequantize_row_q8_0(&q8, &mut dec8);
    for (a, b) in src.iter().zip(dec8.iter()) {
        assert!((a - b).abs() < 0.05, "Q8_0 err: {a} vs {b}");
    }

    let mut q4 = vec![BlockQ4_0 { d: 0.0, qs: [0; 16] }; 128 / MINIAI_BLOCK_SIZE];
    let mut dec4 = vec![0.0f32; 128];
    quantize_row_q4_0(&src, &mut q4);
    dequantize_row_q4_0(&q4, &mut dec4);
    for (a, b) in src.iter().zip(dec4.iter()) {
        assert!((a - b).abs() < 0.45, "Q4_0 err: {a} vs {b}");
    }
}

#[test]
fn test_gemm_cross_backend_parity() {
    let m = 3usize;
    let n = 37usize;
    let k = 64usize;
    let mut seed = 12345u64;
    let a: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
    let b_f32: Vec<f32> = (0..n * k).map(|_| lcg(&mut seed)).collect();
    let bias: Vec<f32> = (0..n).map(|_| lcg(&mut seed)).collect();

    let mut b_q8 = vec![BlockQ8_0 { d: 0.0, qs: [0; 32] }; n * (k / 32)];
    let mut b_q4 = vec![BlockQ4_0 { d: 0.0, qs: [0; 16] }; n * (k / 32)];
    for row in 0..n {
        quantize_row_q8_0(&b_f32[row * k..(row + 1) * k], &mut b_q8[row * (k / 32)..]);
        quantize_row_q4_0(&b_f32[row * k..(row + 1) * k], &mut b_q4[row * (k / 32)..]);
    }

    let mut c_scalar_f32 = vec![0.0f32; m * n];
    let mut c_scalar_q8 = vec![0.0f32; m * n];
    let mut c_scalar_q4 = vec![0.0f32; m * n];

    set_backend("scalar").unwrap();
    assert_eq!(active_backend(), Backend::Scalar);

    let w_f32 = Weight {
        dtype: DType::F32,
        ndim: 2,
        shape: [n as i64, k as i64, 0, 0],
        // SAFETY: b_f32 is valid f32 slice.
        data: unsafe { std::slice::from_raw_parts(b_f32.as_ptr().cast::<u8>(), b_f32.len() * 4) },
    };
    let w_q8 = Weight {
        dtype: DType::Q8_0,
        ndim: 2,
        shape: [n as i64, k as i64, 0, 0],
        data: unsafe {
            std::slice::from_raw_parts(b_q8.as_ptr().cast::<u8>(), std::mem::size_of_val(&*b_q8))
        },
    };
    let w_q4 = Weight {
        dtype: DType::Q4_0,
        ndim: 2,
        shape: [n as i64, k as i64, 0, 0],
        data: unsafe {
            std::slice::from_raw_parts(b_q4.as_ptr().cast::<u8>(), std::mem::size_of_val(&*b_q4))
        },
    };

    gemm(&mut c_scalar_f32, &a, w_f32, Some(&bias), m, n, k, None);
    gemm(&mut c_scalar_q8, &a, w_q8, Some(&bias), m, n, k, None);
    gemm(&mut c_scalar_q4, &a, w_q4, Some(&bias), m, n, k, None);

    // Check AVX2 if supported
    let _ = set_backend("avx2");
    if active_backend() == Backend::Avx2 {
        let mut c_simd_f32 = vec![0.0f32; m * n];
        let mut c_simd_q8 = vec![0.0f32; m * n];
        let mut c_simd_q4 = vec![0.0f32; m * n];

        gemm(&mut c_simd_f32, &a, w_f32, Some(&bias), m, n, k, None);
        gemm(&mut c_simd_q8, &a, w_q8, Some(&bias), m, n, k, None);
        gemm(&mut c_simd_q4, &a, w_q4, Some(&bias), m, n, k, None);

        for i in 0..m * n {
            assert!(
                (c_scalar_f32[i] - c_simd_f32[i]).abs() < 1e-4,
                "F32 mismatch at {i}: {} vs {}",
                c_scalar_f32[i],
                c_simd_f32[i]
            );
            assert!(
                (c_scalar_q8[i] - c_simd_q8[i]).abs() < 0.25,
                "Q8_0 mismatch at {i}: {} vs {}",
                c_scalar_q8[i],
                c_simd_q8[i]
            );
            assert!(
                (c_scalar_q4[i] - c_simd_q4[i]).abs() < 0.25,
                "Q4_0 mismatch at {i}: {} vs {}",
                c_scalar_q4[i],
                c_simd_q4[i]
            );
        }
    }
}

#[test]
fn test_norm_act_and_gqa() {
    let x = vec![1.0f32, -2.0, 3.0, -4.0, 0.5, 1.5, -0.5, 2.5];
    let g = vec![1.0f32; 8];
    let b = vec![0.0f32; 8];
    let mut out_s = vec![0.0f32; 8];
    let mut out_v = vec![0.0f32; 8];

    set_backend("scalar").unwrap();
    rmsnorm(&mut out_s, &x, Some(&g), 1, 8, 1e-5);
    let _ = set_backend("avx2");
    rmsnorm(&mut out_v, &x, Some(&g), 1, 8, 1e-5);
    for (s, v) in out_s.iter().zip(out_v.iter()) {
        assert!((s - v).abs() < 1e-5);
    }

    layernorm(&mut out_v, &x, Some(&g), Some(&b), 1, 8, 1e-5);
    let mean: f32 = out_v.iter().sum::<f32>() / 8.0;
    assert!(mean.abs() < 1e-5);

    let mut s_buf = x.clone();
    silu(&mut s_buf);
    let mut g_buf = x.clone();
    gelu(&mut g_buf);
    let mut sg_buf = x.clone();
    swiglu(&mut sg_buf, &g);
    let mut sm_buf = x.clone();
    softmax(&mut sm_buf, 1, 8);
    assert!((sm_buf.iter().sum::<f32>() - 1.0).abs() < 1e-5);

    // GQA prefill vs step at pos=0
    let q = vec![0.5f32; 4];
    let k = [0.25f32; 4];
    let v = [1.0f32, 2.0, 3.0, 4.0];
    let k_bytes = unsafe { std::slice::from_raw_parts(k.as_ptr().cast::<u8>(), 16) };
    let v_bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), 16) };
    let mut out_step = vec![0.0f32; 4];
    let mut out_prefill = vec![0.0f32; 4];
    let mut scores = vec![0.0f32; 2];
    gqa_step(&mut out_step, &mut scores, &q, k_bytes, v_bytes, DType::F32, 2, 2, 2, 1, 0.707, None);
    gqa_prefill(&mut out_prefill, &q, k_bytes, v_bytes, DType::F32, 2, 2, 2, 1, 0, 0.707, None);
    for (a, b) in out_step.iter().zip(out_prefill.iter()) {
        assert!((a - b).abs() < 1e-5);
    }

    let mut logits = vec![0.1, 0.9, 0.3, -1.0];
    assert_eq!(sample_token_ex(&mut logits, 0.0, 1.0, 0, 0.0), 1);
}

#[test]
fn test_moe_swiglu_multi_and_partial_rope() {
    // 1. moe_route_topk
    let h = vec![1.0f32, 0.0, 0.0, 0.0];
    let router_f32 = [
        0.1f32, 0.0, 0.0, 0.0, // expert 0
        2.0, 0.0, 0.0, 0.0, // expert 1 (highest)
        0.5, 0.0, 0.0, 0.0, // expert 2 (second)
        -1.0, 0.0, 0.0, 0.0, // expert 3
    ];
    let rw = Weight {
        dtype: DType::F32,
        ndim: 2,
        shape: [4, 4, 0, 0],
        data: unsafe { std::slice::from_raw_parts(router_f32.as_ptr().cast::<u8>(), 64) },
    };
    let mut indices = [0usize; 2];
    let mut weights = [0.0f32; 2];
    moe_route_topk(&h, rw, None, 4, 4, 2, true, &mut indices, &mut weights);
    assert_eq!(indices, [1, 2]);
    assert!((weights[0] + weights[1] - 1.0).abs() < 1e-5);
    assert!(weights[0] > weights[1]);

    // 2. gemm_swiglu & gemm_multi parity against separate gemm + swiglu
    let a = vec![0.5f32, -0.25, 0.75, 0.1];
    let w1_f32 = [1.0f32, 0.5, -0.5, 0.25, 0.2, 0.4, 0.6, 0.8];
    let w2_f32 = [0.3f32, -0.1, 0.2, 0.4, -0.5, 0.6, 0.1, -0.2];
    let w1 = Weight {
        dtype: DType::F32,
        ndim: 2,
        shape: [2, 4, 0, 0],
        data: unsafe { std::slice::from_raw_parts(w1_f32.as_ptr().cast::<u8>(), 32) },
    };
    let w2 = Weight {
        dtype: DType::F32,
        ndim: 2,
        shape: [2, 4, 0, 0],
        data: unsafe { std::slice::from_raw_parts(w2_f32.as_ptr().cast::<u8>(), 32) },
    };
    let mut fused_out = vec![0.0f32; 2];
    let mut tmp_up = vec![0.0f32; 2];
    gemm_swiglu(&mut fused_out, &a, w1, w2, &mut tmp_up, 1, 2, 4, None);

    let mut m1 = vec![0.0f32; 2];
    let mut m2 = vec![0.0f32; 2];
    let mut projs = [
        GemmProj { out: &mut m1, w: w1, bias: None, n: 2 },
        GemmProj { out: &mut m2, w: w2, bias: None, n: 2 },
    ];
    gemm_multi(&a, 1, 4, &mut projs, None);
    swiglu(&mut m1, &m2);
    for (x, y) in fused_out.iter().zip(m1.iter()) {
        assert!((x - y).abs() < 1e-5);
    }

    // 3. rope_partial rotates first `rope_angles` pairs (x[i], x[i + head_dim/2]) and leaves the rest untouched
    let mut q = vec![1.0f32, 2.0, 3.0, 4.0];
    rope_partial(&mut q, 1, 4, 3, 10000.0, 0.5);
    assert_eq!(q[1], 2.0);
    assert_eq!(q[3], 4.0);
}

#[test]
fn attention_and_gqa_simd_scalar_parity() {
    use miniai::kernels::quant::{quantize_row_q4_0, quantize_row_q8_0};
    use miniai::kernels::scalar::attention as scalar_attn;
    use miniai::kernels::{attention, gqa_prefill, gqa_step};
    use miniai::tensor::{BlockQ4_0, BlockQ8_0};

    // 1. Batched causal attention
    let batch = 1;
    let num_heads = 2;
    let q_len = 5;
    let kv_len = 5;
    let head_dim = 64;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let q: Vec<f32> = (0..batch * num_heads * q_len * head_dim)
        .map(|i| ((i * 17 % 97) as f32 - 48.0) * 0.02)
        .collect();
    let k: Vec<f32> = (0..batch * num_heads * kv_len * head_dim)
        .map(|i| ((i * 31 % 89) as f32 - 44.0) * 0.02)
        .collect();
    let v: Vec<f32> = (0..batch * num_heads * kv_len * head_dim)
        .map(|i| ((i * 13 % 73) as f32 - 36.0) * 0.02)
        .collect();

    let mut out_active = vec![0.0f32; q.len()];
    let mut out_scalar = vec![0.0f32; q.len()];
    attention(
        &mut out_active,
        None,
        &q,
        &k,
        &v,
        batch,
        num_heads,
        q_len,
        kv_len,
        head_dim,
        scale,
        true,
        None,
        None,
    );
    scalar_attn::attention(
        &mut out_scalar,
        None,
        &q,
        &k,
        &v,
        batch,
        num_heads,
        q_len,
        kv_len,
        head_dim,
        scale,
        true,
        None,
        None,
    );
    for (a, b) in out_active.iter().zip(out_scalar.iter()) {
        assert!((a - b).abs() < 1e-4, "attention mismatch: {a} vs {b}");
    }

    // 2. gqa_step across F32, Q8_0, Q4_0
    let gqa_heads = 4;
    let kv_heads = 2;
    let kv_steps = 19;
    let kv_dim = kv_heads * head_dim;
    let q_step: Vec<f32> = (0..gqa_heads * head_dim)
        .map(|i| ((i * 23 % 59) as f32 - 29.0) * 0.03)
        .collect();
    let k_f32: Vec<f32> = (0..kv_steps * kv_dim)
        .map(|i| ((i * 19 % 71) as f32 - 35.0) * 0.025)
        .collect();
    let v_f32: Vec<f32> = (0..kv_steps * kv_dim)
        .map(|i| ((i * 29 % 67) as f32 - 33.0) * 0.025)
        .collect();

    let k_f32_bytes = unsafe {
        std::slice::from_raw_parts(k_f32.as_ptr().cast::<u8>(), k_f32.len() * 4)
    };
    let v_f32_bytes = unsafe {
        std::slice::from_raw_parts(v_f32.as_ptr().cast::<u8>(), v_f32.len() * 4)
    };

    let nb_step = kv_dim / 32;
    let mut k_q8 = vec![BlockQ8_0 { d: 0.0, qs: [0; 32] }; kv_steps * nb_step];
    let mut v_q8 = vec![BlockQ8_0 { d: 0.0, qs: [0; 32] }; kv_steps * nb_step];
    let mut k_q4 = vec![BlockQ4_0 { d: 0.0, qs: [0; 16] }; kv_steps * nb_step];
    let mut v_q4 = vec![BlockQ4_0 { d: 0.0, qs: [0; 16] }; kv_steps * nb_step];
    for t in 0..kv_steps {
        quantize_row_q8_0(
            &k_f32[t * kv_dim..(t + 1) * kv_dim],
            &mut k_q8[t * nb_step..(t + 1) * nb_step],
        );
        quantize_row_q8_0(
            &v_f32[t * kv_dim..(t + 1) * kv_dim],
            &mut v_q8[t * nb_step..(t + 1) * nb_step],
        );
        quantize_row_q4_0(
            &k_f32[t * kv_dim..(t + 1) * kv_dim],
            &mut k_q4[t * nb_step..(t + 1) * nb_step],
        );
        quantize_row_q4_0(
            &v_f32[t * kv_dim..(t + 1) * kv_dim],
            &mut v_q4[t * nb_step..(t + 1) * nb_step],
        );
    }

    let k_q8_bytes = unsafe {
        std::slice::from_raw_parts(
            k_q8.as_ptr().cast::<u8>(),
            std::mem::size_of_val(k_q8.as_slice()),
        )
    };
    let v_q8_bytes = unsafe {
        std::slice::from_raw_parts(
            v_q8.as_ptr().cast::<u8>(),
            std::mem::size_of_val(v_q8.as_slice()),
        )
    };
    let k_q4_bytes = unsafe {
        std::slice::from_raw_parts(
            k_q4.as_ptr().cast::<u8>(),
            std::mem::size_of_val(k_q4.as_slice()),
        )
    };
    let v_q4_bytes = unsafe {
        std::slice::from_raw_parts(
            v_q4.as_ptr().cast::<u8>(),
            std::mem::size_of_val(v_q4.as_slice()),
        )
    };

    for (dt, kb, vb) in [
        (DType::F32, k_f32_bytes, v_f32_bytes),
        (DType::Q8_0, k_q8_bytes, v_q8_bytes),
        (DType::Q4_0, k_q4_bytes, v_q4_bytes),
    ] {
        let mut o_act = vec![0.0f32; gqa_heads * head_dim];
        let mut o_sca = vec![0.0f32; gqa_heads * head_dim];
        let mut sc_act = vec![0.0f32; gqa_heads * kv_steps];
        let mut sc_sca = vec![0.0f32; gqa_heads * kv_steps];
        gqa_step(
            &mut o_act,
            &mut sc_act,
            &q_step,
            kb,
            vb,
            dt,
            gqa_heads,
            kv_heads,
            head_dim,
            kv_steps,
            scale,
            None,
        );
        scalar_attn::gqa_step(
            &mut o_sca,
            &mut sc_sca,
            &q_step,
            kb,
            vb,
            dt,
            gqa_heads,
            kv_heads,
            head_dim,
            kv_steps,
            scale,
            None,
        );
        for (a, b) in o_act.iter().zip(o_sca.iter()) {
            assert!((a - b).abs() < 1e-4, "gqa_step ({dt:?}) mismatch: {a} vs {b}");
        }
    }

    // 3. gqa_prefill
    let pf_q_len = 10;
    let start_pos = 3;
    let q_pf: Vec<f32> = (0..pf_q_len * gqa_heads * head_dim)
        .map(|i| ((i * 11 % 53) as f32 - 26.0) * 0.03)
        .collect();
    let mut pf_act = vec![0.0f32; q_pf.len()];
    let mut pf_sca = vec![0.0f32; q_pf.len()];
    gqa_prefill(
        &mut pf_act,
        &q_pf,
        k_f32_bytes,
        v_f32_bytes,
        DType::F32,
        gqa_heads,
        kv_heads,
        head_dim,
        pf_q_len,
        start_pos,
        scale,
        None,
    );
    scalar_attn::gqa_prefill(
        &mut pf_sca,
        &q_pf,
        k_f32_bytes,
        v_f32_bytes,
        DType::F32,
        gqa_heads,
        kv_heads,
        head_dim,
        pf_q_len,
        start_pos,
        scale,
        None,
    );
    for (a, b) in pf_act.iter().zip(pf_sca.iter()) {
        assert!((a - b).abs() < 1e-4, "gqa_prefill mismatch: {a} vs {b}");
    }

    // 4. gelu & tanh_softcap SIMD vs scalar parity including extreme values
    let extreme = [
        -100.0f32, -50.0, -10.0, -3.0, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0, 10.0, 50.0, 100.0, -75.0,
        25.0, 0.5,
    ];
    let mut g_act = extreme;
    let mut g_sca = extreme;
    miniai::kernels::gelu(&mut g_act);
    miniai::kernels::scalar::norm_act::gelu(&mut g_sca);
    for (a, b) in g_act.iter().zip(g_sca.iter()) {
        assert!(a.is_finite() && (a - b).abs() < 1e-3, "gelu mismatch: {a} vs {b}");
    }

    let mut t_act = extreme;
    let mut t_sca = extreme;
    miniai::kernels::tanh_softcap(&mut t_act, 30.0);
    miniai::kernels::scalar::norm_act::tanh_softcap(&mut t_sca, 30.0);
    for (a, b) in t_act.iter().zip(t_sca.iter()) {
        assert!(a.is_finite() && (a - b).abs() < 1e-3, "tanh_softcap mismatch: {a} vs {b}");
    }
}

#[test]
fn snake1d_simd_scalar_parity() {
    let channels = 5;
    let len = 53; // covers 16-wide, 8-wide, and scalar tail
    let alpha = [0.25f32, -1.5, 0.0, 2.75, 10.0];
    let init: Vec<f32> = (0..channels * len)
        .map(|i| ((i * 29 % 97) as f32 - 48.0) * 0.15)
        .collect();
    let mut act = init.clone();
    let mut sca = init;
    miniai::kernels::snake1d(&mut act, &alpha, channels, len);
    miniai::kernels::scalar::conv_moe::snake1d(&mut sca, &alpha, channels, len);
    for (i, (&a, &b)) in act.iter().zip(sca.iter()).enumerate() {
        assert!(
            a.is_finite() && (a - b).abs() < 1e-3,
            "snake1d mismatch at {i}: {a} vs {b}"
        );
    }
}
