# Engine Architecture & Runtime

## 1. Zero-Dependency & Zero-Allocation Design

`crates/miniai` is designed around two strict runtime guarantees:

1. **Zero external runtime dependencies**: Threading, memory mapping, JSON parsing/serialization, tokenization (BPE & WordPiece), audio DSP, and BMP decoding are all implemented in pure `std` Rust. Optional JPEG/PNG decoding (`zune-jpeg`, `zune-png`) is gated behind the `image` Cargo feature (`--no-default-features` builds cleanly).
2. **Zero hot-path heap allocations**: Model weights are memory-mapped directly from disk, while per-token and per-layer scratch buffers, KV caches, and recurrent/conv states are pre-allocated at model load or reused via a 64-byte aligned bump arena (`Arena`).

---

## 2. Memory Management

### Zero-Copy Model Backing (`crates/miniai/src/mmap.rs`)

`Backing` abstracts read-only model storage:
- **Unix (`#[cfg(unix)]`)**: Maps the `.miniai` file with `mmap(..., PROT_READ, MAP_SHARED, fd, 0)` via `extern "C"` and unmaps on `Drop` via `munmap`. Tensor slices borrow directly from the mapped pages with zero copy.
- **Non-Unix / In-Memory**: `Backing::Owned(Vec<u8>)` supports non-Unix platforms and `Model::from_bytes(...)` / `miniai_model_load_from_memory(...)`.

### Aligned Buffers & Bump Arena (`crates/miniai/src/arena.rs`)

- **`AlignedBuffer`**: Allocates zeroed memory with `std::alloc::alloc_zeroed` at `>= MINIAI_ALIGNMENT` (64-byte) alignment for cache-line and AVX-512 alignment.
- **`AlignedF32`**: Typed 64-byte aligned `f32` buffer wrapper.
- **`Arena`**: Bump allocator backed by a single `AlignedBuffer`:
  - `alloc_bytes` / `alloc_f32` round each allocation up to a 64-byte boundary.
  - `reset()` resets the bump offset to `0` between forward passes without freeing or re-allocating memory, tracking `peak` usage.

### KV Cache (`crates/miniai/src/models/common.rs`)

`KvCache` pre-allocates `k` and `v` `AlignedBuffer`s sized for `[num_layers, max_seq_len, kv_dim]` in `F32`, `Q8_0`, or `Q4_0` precision (configurable via `MINIAI_KV_DTYPE` or `Model::set_kv_dtype`). If `kv_dim` is not a multiple of `MINIAI_BLOCK_SIZE` (32), `KvCache::new` automatically falls back to `DType::F32`.

---

## 3. Thread Pool (`crates/miniai/src/threadpool.rs`)

`ThreadPool` implements a custom scoped parallel-for pool without external crates:
- Workers spin for `SPIN_COUNT = 200_000` iterations using `std::hint::spin_loop()` before sleeping on a `Mutex` + `Condvar`, minimizing wake latency during token-by-token decode.
- Work is partitioned dynamically via an atomic `current_index.fetch_add(chunk_size, Ordering::Relaxed)` work-stealing counter.
- On `wasm32`, `num_threads` is clamped so execution runs single-threaded.

---

## 4. Capability & Architecture Dispatch (`crates/miniai/src/arch/`)

Instead of a monolithic enum switch on every API call, `miniai` uses capability traits in `crates/miniai/src/arch/mod.rs`:

| Trait | Purpose |
|---|---|
| `Architecture` | Base trait (`info()`, `file()`, `tokenizer()`, `set_kv_dtype()`, and optional capability accessors) |
| `Generator` | Autoregressive LLM decoding (`prefill`, `step`, `reset`, `extra_eos`, `checkpoint_linear_state`, `restore_linear_state`) |
| `Embedder` | Dense embeddings (`embedding_dim`, `embed_text`, `embed_image`, `embed_audio`) |
| `QaModel` | Extractive question answering (`answer(context, question)`) |
| `Decider` | Laya policy decision scoring (`decide(state, question, options, descriptions) -> LayaDecision`) |
| `VisionClassifier` | Image classification (`classify(image_bytes, top_k)`) |
| `ObjectDetector` | Object detection (`detect(image_bytes, threshold)`) |
| `ZeroShotClassifier` | Open-vocabulary image classification (`zero_shot(image_bytes, labels)`) |
| `Transcriber` | Speech-to-text (`transcribe_wav(wav_bytes)`) |
| `TextToSpeech` | Neural TTS (`synthesize(text, voice, speed) -> (Vec<f32>, sample_rate)`) |
| `VlmGenerator` | Vision/multimodal generation (`generate_vlm`, `generate_multimodal`) |

### Registry & Facade (`arch/registry.rs`, `model.rs`)

1. `Model::load` / `Model::from_bytes` opens `ModelFile`, validates the `.miniai` header and tensor table, and calls `registry::build_architecture(file, pool)`.
2. `Model` (`crates/miniai/src/model.rs`) wraps `Box<dyn Architecture>` plus a `GenerationState` (logits buffer, `gen_tokens`, `cached_tokens` for prefix KV-cache reuse across turns).
3. Calling `model.embed_text(...)`, `model.generate(...)`, `model.classify(...)`, etc. dispatches through the corresponding capability trait or returns `Error::Unsupported`.
