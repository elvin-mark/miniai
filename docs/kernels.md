# Kernels, SIMD Dispatch & Sampling

Located in `crates/miniai/src/kernels/`.

## 1. Backend Dispatch (`mod.rs`, `dispatch.rs`)

`Kernels` is a static vtable of function pointers selected once at startup (or switched via `kernels::set_backend(name)`):

| Backend | Target / Feature Gate | Notes |
|---|---|---|
| `Scalar` | Always available | Pure-Rust reference implementation for every kernel |
| `Avx2` | `x86_64` with `avx2` + `fma` | Uses thread-local `QA_SCRATCH` to pre-quantize activations `a` to `Q8_0` once per GEMM |
| `Avx512` | `x86_64` with `avx512f`, `avx512bw`, `avx512dq`, `avx512vl` | 512-bit GEMM, norms, Snake1D, and attention |
| `Neon` | `aarch64` | 128-bit ARM NEON GEMM, norms, Snake1D, and attention |
| `Wasm` | `wasm32` with `simd128` | 128-bit WASM SIMD GEMM, norms, Snake1D, and attention |

`dispatch::auto_select()` reads `MINIAI_BACKEND` (`Backend::parse`) and falls back to the highest supported SIMD backend on the host CPU.

### Vtable Operations
- **GEMM**: `gemm_f32_n_range`, `gemm_q8_0_n_range`, `gemm_q4_0_n_range`, plus `gemm_multi` (fuses multiple projections sharing the same input activation `a` and `QA_SCRATCH` quantization) and `gemm_swiglu`.
- **Norms & Activations**: `rmsnorm_range` (plus `rmsnorm_1p` for Gemma/Qwen `1 + gamma`), `layernorm_range`, `silu`, `gelu`, `quick_gelu`, `swiglu`, `softmax`, `tanh_softcap`, `snake1d_range`.
- **Attention**: `attention`, `gqa_step`, `gqa_prefill`.
- **DSP / Sequence Kernels** (in `crates/miniai/src/kernels/mod.rs` & `scalar/conv_moe.rs`): `conv1d`, `conv1d_dilated`, `conv_transpose1d`, `bilstm`, `sinusoidal_pos_embedding`, `leaky_relu`, `moe_top_k_softmax_and_ffn`.

---

## 2. Shared Attention & GQA Tiling (`attention_common.rs`)

All 5 backends implement the `AttentionOps` trait (`dot_f32`, `fmadd_f32`, `scale_f32`, plus optional SIMD `dot_q8_0_f32`, `fmadd_q8_0`, `dot_q4_0_f32`, `fmadd_q4_0`, `softmax_scores`) and delegate to three monomorphized implementations:
- **`attention_impl`**: Tiled FlashAttention (`ATTN_TILE_BC = 64`) with online softmax rescaling (`m_prev`, `l_prev`), optional causal masking, and optional additive attention mask.
- **`gqa_step_impl`**: Single-token GQA decode over `F32`, `Q8_0`, or `Q4_0` KV caches, parallelized across query heads.
- **`gqa_prefill_impl`**: Prompt prefill GQA tiled across `GQA_TILE_BQ = 8` × `GQA_TILE_BKV = 32` blocks, dequantizing KV rows on the fly via `load_kv_row_f32`.

---

## 3. Quantization & Sampling

- **`quant.rs`**: `quantize_row_q8_0`, `dequantize_row_q8_0`, `quantize_row_q4_0`, `dequantize_row_q4_0`.
- **`sampling.rs`**:
  - `apply_penalties`: Repetition penalty, frequency penalty, and presence penalty over `repeat_last_n` tokens.
  - `sample_token_ex`: NaN-safe greedy `argmax_f32` when `temperature <= 0.0` (or `top_p <= 0.0 && top_k <= 1`), or temperature-scaled softmax followed by direct multinomial, `min_p`, `top_k` (`select_nth_unstable_by`), and `top_p` nucleus filtering using thread-local `CANDS_BUF` (zero allocation).
  - Deterministic RNG seedable via `MINIAI_SEED`.

---

## 4. Cross-Backend Parity Verification

`crates/miniai/tests/kernels.rs` verifies numerical parity between the active SIMD backend and `scalar` across non-aligned sizes for GEMM (`F32`/`Q8_0`/`Q4_0`), norms, activations, Snake1D, RoPE, MoE, and attention/GQA.
