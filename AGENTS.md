# AGENTS.md — Contributor & Architectural Guide for miniai

## Non-Negotiable Invariants

1. **Zero-Dependency Spirit**: Keep `crates/miniai` free of external runtime crates. Use `std` + minimal `extern "C"` declarations for `mmap`/`munmap`/`sysconf` where needed. (`zune-jpeg` and `zune-png` are strictly optional behind the `image` feature; core builds must keep passing `--no-default-features`.)
2. **Zero Runtime Allocations in Hot Paths**: Pre-allocate scratch buffers (`Arena`), KV caches (`KvCache`), and recurrent/conv state at model load. Never allocate (`Vec::new`, `String::new`, `Box::new`, `.collect::<Vec<_>>()`) inside token generation or per-layer forward-pass loops.
3. **Safety & `unsafe` Hygiene**: Every `unsafe` block MUST have a concise `// SAFETY:` comment explaining why pointer/alignment/bounds/CPU-feature invariants hold. Never panic on untrusted file, CLI, FFI, or network input; return `Result<T, miniai::Error>`.
4. **Universal SIMD Dispatch with Scalar Parity**: Every SIMD kernel (`avx2`, `avx512`, `neon`, `wasm`) must have an identical scalar reference in `crates/miniai/src/kernels/scalar/` and pass cross-backend parity tests (`tests/kernels.rs` and `MINIAI_BACKEND=scalar`).

---

## Codebase Map

### Core Engine (`crates/miniai/src/`)
- **Binary format & memory**:
  - `format.rs` — `.miniai` v2 header (`MINIAI_MAGIC`, `MINIAI_VERSION`, `MINIAI_ALIGNMENT = 64`, `MINIAI_BLOCK_SIZE = 32`), `DType`, `ArchId`
  - `mmap.rs`, `model_file.rs` — `mmap`-backed zero-copy model loader, tensor lookup (`tensor`, `require_tensor`), vocab/mel section slicing
  - `arena.rs`, `tensor.rs` — 64-byte aligned bump `Arena`, `AlignedBuffer`/`AlignedF32`, `Weight`, `BlockQ8_0`, `BlockQ4_0`
  - `threadpool.rs` — Scoped work-stealing/parallel-for thread pool (`parallel_for`)
- **Architecture dispatch & public API**:
  - `arch/mod.rs`, `arch/registry.rs` — Capability traits (`Architecture`, `Generator`, `Embedder`, `QuestionAnswerer`, `Decider`, `VisionClassifier`, `ObjectDetector`, `ZeroShotClassifier`, `Transcriber`, `TtsSynthesizer`, `VisionLanguageGenerator`) and `ArchId` factory registry
  - `model.rs` — High-level `Model` facade dispatching to capability traits
  - `generation.rs` — `GenParams`, `generate_autoregressive`, shared chat template formatter (`format_chat_messages`), and `format_translation_instruction`
- **Kernels (`crates/miniai/src/kernels/`)**:
  - `mod.rs`, `dispatch.rs` — `Kernels` vtable, `Backend::parse`, runtime CPU feature detection (`select_for`, `auto_select`), thread-local AVX2 `QA_SCRATCH` quantization, `gemm`, `gemm_multi`, `gemm_swiglu`, `rmsnorm`, `layernorm`, `attention`, `gqa_step`, `gqa_prefill`
  - `attention_common.rs` — Shared monomorphized `AttentionOps` trait and FlashAttention/GQA tiling (`attention_impl`, `gqa_step_impl`, `gqa_prefill_impl`, `load_kv_row_f32`) used by all 5 backends
  - `scalar/`, `avx2/`, `avx512/`, `neon/`, `wasm/` — Per-backend leaf kernels (`gemm.rs`, `norm_act.rs`, `attention.rs`, plus `scalar/conv_moe.rs`)
  - `quant.rs`, `sampling.rs` — Q8_0/Q4_0 quantize/dequantize, penalty application, and temperature/top-k/top-p/min-p sampling
- **Model implementations (`crates/miniai/src/models/`)**:
  - `common.rs` — Shared model primitives (see below)
  - `llm/` — `gpt2.rs`, `llama.rs` (also serves SmolLM2 & HunYuan), `nanbeige.rs`, `qwen3.rs`, `lfm2_moe.rs`, `lfm3.rs`
  - `encoder/` — `bert.rs`, `modernbert.rs`, `laya.rs`
  - `vision/` — `vit.rs`, `yolos.rs`, `clip.rs`
  - `audio/` — `whisper.rs`, `kokoro/{mod,blocks,forward,phonemizer}.rs`
  - `multimodal/` — `embeddinggemma.rs`, `smolvlm.rs`, `gemma4.rs`, `lfm3_omni.rs`
- **Processing (`crates/miniai/src/processing/`)**:
  - `tokenizer/{mod,bpe,wordpiece}.rs` — `TextTokenizer`, GPT-2/SentencePiece BPE, WordPiece
  - `audio.rs` — WAV I/O, resampling, `hann_window`, `dft_tables`, Whisper log-mel spectrogram
  - `image.rs` — BMP + optional JPEG/PNG decoding (`channels_to_rgb`), planar resize/normalize, patch extraction
  - `json.rs` — Zero-dependency JSON parser and `Value::to_json_string()`

### Downstream Crates
- `crates/miniai-server/src/` — `http.rs` (HTTP/1.1 + SSE + multipart), `config.rs` (`ServerState`, lazy loading + LRU eviction), `handlers.rs` (OpenAI-compatible routes + static Web UI), `agent.rs` (autonomous tool loop), `lib.rs` (`spawn_server`, `start_server`)
- `crates/miniai-cli/src/main.rs` — CLI subcommands (`COMMANDS` table + `cmd_*` handlers)
- `crates/miniai-ffi/src/lib.rs` & `include/miniai_ffi.h` — C ABI exports (`#[unsafe(no_mangle)] pub unsafe extern "C"`)

---

## Shared Helpers to Reuse (Avoid Re-Introducing Duplication)

Before writing a local helper, check whether it already exists:

- **Attention/GQA kernels**: Implement `AttentionOps` in `kernels/attention_common.rs` rather than copying tiling/masking/dequantization loops into backend `attention.rs` files.
- **Weight & tensor lookup**: Use `models::common::{opt_f32, req_f32, resolve_weight, resolve_f32, resolve_weight_prefixes, resolve_f32_prefixes, load_labels}` instead of ad-hoc `.tensor(...).map(|w| w.as_f32()).transpose()?` chains.
- **Model forward primitives**: Use `models::common::{embedding_lookup, add_sequential_embeddings, vec_add, vec_add_inplace, rope, rope_partial, mha_attention, rmsnorm_inplace, rmsnorm_inplace_rows, relu_inplace, sigmoid_inplace, l2_normalize, mean_pool_rows, mean_pool_and_normalize, extract_planar_patches, validate_prefill_tokens, KvCache}`.
- **SwiGLU**: Use `kernels::gemm_swiglu` instead of separate gate/up `gemm` + `silu` + elementwise multiply loops.
- **Chat & translation prompts**: Use `generation::format_chat_messages` and `generation::format_translation_instruction` across CLI, server, and agent.
- **JSON serialization**: Use `miniai::processing::json::Value::to_json_string()` rather than writing custom `Value` formatters.
- **Audio DSP**: Use `processing::audio::{hann_window, dft_tables}` (note: Kokoro's ISTFT uses `+2π` sign convention in `kokoro/blocks.rs::dft_tables`).

---

## Adding a New Architecture

1. Add the enum variant and metadata in `crates/miniai/src/format.rs` (`ArchId`) and `crates/miniai/src/arch/registry.rs` (`arch_info` + loader dispatch).
2. Implement the model in `crates/miniai/src/models/<family>/<arch>.rs`, reusing `models::common` and `Arena`/`KvCache` for zero hot-path allocations.
3. Keep Python tooling synchronized and verify with `python3 tools/check_arch_sync.py`.
4. Add a synthetic end-to-end test in `crates/miniai/tests/synthetic.rs` so CI exercises the architecture without needing large `.miniai` weights.

## Adding or Modifying a SIMD Kernel

1. Implement or update the scalar reference in `crates/miniai/src/kernels/scalar/` first.
2. Add the SIMD implementation under `avx2/`, `avx512/`, `neon/`, `wasm/` with proper `#[cfg(...)]`, `#[target_feature(...)]`, and `// SAFETY:` comments.
3. Wire it into `Kernels` (`kernels/mod.rs`) and `kernels/dispatch.rs`.
4. Add/extend cross-backend parity assertions in `crates/miniai/tests/kernels.rs` covering edge sizes (non-multiples of SIMD width / block size).

---

## Verification

Run the full check suite after changes:

```bash
cargo build --release
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
MINIAI_BACKEND=scalar cargo test --workspace --release
```

Notes on tests:
- `crates/miniai/tests/kernels.rs` — Cross-backend SIMD vs scalar parity for GEMM, norms, activations, Snake1D, RoPE, MoE, and attention/GQA.
- `crates/miniai/tests/synthetic.rs` — End-to-end synthetic models for LLMs (`F32`/`Q8_0`/`Q4_0` + KV quant), BERT/QA/Laya, ViT/YOLOS, Whisper, LFM2-MoE/LFM3.
- `crates/miniai/tests/audio.rs` & `tokenizers_json.rs` — DSP, mel-spectrogram, BPE, WordPiece, and JSON tests.
- `crates/miniai-server/tests/server_integration.rs` — End-to-end HTTP/SSE server and agent tool-parsing tests.
- `crates/miniai-ffi` unit test — C ABI roundtrip test.
- `crates/miniai/tests/parity.rs` (`test_load_all_models_headers`) expects `.miniai` files under `models/`; if running without local models, filter with `-- --skip test_load_all_models_headers`.
- Testing against real `.miniai` binaries (`.agents/skills/test-real-models/SKILL.md`) is **manual-only** — do not run it automatically unless explicitly requested by the user.

### Useful Debugging Environment Variables
- `MINIAI_BACKEND=scalar|avx2|avx512|neon|wasm` — Force a specific kernel backend
- `MINIAI_KV_DTYPE=f32|q8_0|q4_0` — Force KV cache precision
- `MINIAI_MAX_SEQ_LEN=<n>` — Cap context length / KV cache memory
- `MINIAI_SEED=<n>` — Deterministic sampling RNG seed
- `MINIAI_DUMP_LOGITS=<path>` — Dump raw f32 logits for C/Python numerical parity diffs
- `MINIAI_LOG_LEVEL=debug` — Verbose runtime diagnostics
