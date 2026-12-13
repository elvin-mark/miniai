# miniai (`miniai-rs`)

A zero-dependency Rust inference engine for running modern LLMs, text encoders, vision, audio, and multimodal architectures on commodity CPUs with high numerical fidelity.

## Core Design Principles

- **Zero-dependency core**: `crates/miniai` uses only Rust `std` plus minimal `extern "C"` declarations for `mmap`/`munmap`/`sysconf`. Thread pool, JSON parser/serializer, BPE & WordPiece tokenizers, audio DSP (WAV/resampling/mel-spectrogram), BMP decoder, and the HTTP/1.1 + SSE server are all hand-written. (`zune-jpeg` and `zune-png` are optional behind the default `image` Cargo feature and can be disabled with `--no-default-features`.)
- **Zero-allocation hot paths**: `.miniai` weights are memory-mapped directly from disk; forward passes reuse 64-byte aligned bump arenas (`Arena`), stack-buffered norms, and pre-allocated KV/recurrent caches (`F32`, `Q8_0`, or `Q4_0`).
- **Universal SIMD dispatch with scalar parity**: Runtime-selected backends for **AVX-512**, **AVX2+FMA**, **ARM NEON**, **WASM SIMD128**, and a **pure-Rust Scalar** reference (overridable via `MINIAI_BACKEND`).
- **Unified `.miniai` binary format**: Single-file, 64-byte aligned model format with embedded vocabulary/merges and filterbanks supporting `F32`, `Q8_0`, and `Q4_0` block-quantized weights (32-element blocks).

---

## Supported Architectures (19)

| Family | Architecture | Capabilities |
|---|---|---|
| **LLM** | `GPT-2` | Text generation / completion |
| **LLM** | `LLaMA` (incl. `SmolLM2`) | Text generation, chat, FIM |
| **LLM** | `HunYuan` (`Hy-MT3`) | Multilingual translation, chat |
| **LLM** | `Qwen3` / `Qwen3.5` | Text generation, chat, reasoning |
| **LLM** | `Nanbeige` | Looped-layer LLM generation, chat |
| **LLM** | `LFM2-MoE` | Hybrid gated-conv + MoE attention LLM |
| **LLM** | `LFM3` | Hybrid gated-conv + partial-RoPE GQA LLM |
| **Encoder** | `BERT` / `DistilBERT` (MiniLM, SQuAD) | Text embeddings, similarity, extractive QA |
| **Encoder** | `ModernBERT` | RoPE bidirectional text embeddings |
| **Encoder** | `Laya` | Policy decision scoring & escalation |
| **Vision** | `ViT` | Image classification (top-k) |
| **Vision** | `YOLOS` | Object detection with bounding boxes |
| **Vision** | `CLIP` (`TinyCLIP`) | Zero-shot image classification, image & text embeddings |
| **Audio** | `Whisper` | Speech-to-text transcription (ASR) |
| **Audio** | `Kokoro-82M` | Neural text-to-speech synthesis (24 kHz WAV) |
| **Multimodal** | `EmbeddingGemma` | Unified 768-d text, image, and audio embeddings |
| **Multimodal** | `SmolVLM` | Vision-language generation (image + text) |
| **Multimodal** | `Gemma 4` | Multimodal chat (text, image, and Conformer audio) |
| **Multimodal** | `LFM3-Omni` | Multimodal chat (text, vision, and audio) |

---

## Workspace & Repository Layout

| Path | Purpose |
|---|---|
| `crates/miniai` | Core inference engine: `.miniai` loader, `Arena`, `ThreadPool`, SIMD/scalar kernels, tokenizers, image/audio DSP, and all 19 architectures |
| `crates/miniai-server` | OpenAI-compatible HTTP/1.1 + SSE server, lazy model manager with LRU RAM eviction, static Web UI host, and autonomous tool-calling agent |
| `crates/miniai-cli` | Unified `miniai` CLI binary covering all 18 subcommands |
| `crates/miniai-ffi` | C ABI shared/static libraries (`libminiai.so`, `libminiai.a`) and header (`include/miniai_ffi.h`) |
| `tools/` | Python utilities for converting HuggingFace models to `.miniai` (`convert.py`), inspecting (`inspect_model.py`), diffing (`diff_models.py`), verifying (`verify.py`), and checking arch sync (`check_arch_sync.py`) |
| `web/` | Static Web UI served by `miniai serve` |
| `deploy/k8s/` | Kubernetes Kustomize deployment manifests |
| `samples/` | Sample images (`cats.jpg`, etc.) and audio (`jfk.wav`) for verification |

---

## Building

Requires **Rust 1.89+** (Edition 2024).

```bash
# Release build (LTO + single codegen unit)
cargo build --release

# Pure std-only core build without JPEG/PNG decoders (BMP still supported)
cargo build --release -p miniai --no-default-features
```

Build outputs:
- CLI & server binary: `target/release/miniai`
- C ABI libraries: `target/release/libminiai.so`, `target/release/libminiai.a`
- C header: `crates/miniai-ffi/include/miniai_ffi.h`

---

## CLI Usage

```bash
miniai serve [model_or_dir...] [--port 3141] [--host 127.0.0.1] [--threads 4] [--max-ram-gb N]
miniai chat <model.miniai> [--system "..."] [--temp 0.7] [--top-p 0.9] [--max-tokens 512]
miniai agent <model.miniai> ["task"] [-y/--auto-approve] [--max-steps 25] [--rules file]
miniai generate <model.miniai> "prompt text" [max_tokens] [temperature]
miniai translate <model.miniai> "text" --to <lang> [--from <lang>] [--max-tokens N]
miniai embed <model.miniai> "text to embed"
miniai similarity <model.miniai> "item 1" "item 2"
miniai qa <model.miniai> "<context>" "<question>"
miniai transcribe <model.miniai> <audio.wav>
miniai tts <model.miniai> "text to speak" <out.wav> [--voice af_bella] [--speed 1.0]
miniai detect <model.miniai> <image.jpg/png> [threshold]
miniai classify <model.miniai> <image.jpg/png> [top_k]
miniai zero-shot <model.miniai> <image.jpg/png> "label 1" "label 2" ...
miniai vlm <model.miniai> <image.jpg/png> "prompt" [--temp 0.7] [--max-tokens 256]
miniai decide <model.miniai> "question" "opt1" "opt2" ... [--state "..."]
miniai info <model.miniai>
miniai inspect <model.miniai>
miniai benchmark <model.miniai> [iterations] [threads] [sample_path]
```

### Quick Examples

```bash
# Text generation (greedy)
./target/release/miniai generate models/smollm2_135m_instruct_q8_0.miniai "The capital of France is" 32 0.0

# Interactive chat (auto-detects ChatML, Llama-3, Gemma, or HunYuan templates)
./target/release/miniai chat models/qwen3.5_0.8b_q4_0.miniai

# Translation
./target/release/miniai translate models/hy_mt3_1.8b_q4_0.miniai "Good morning!" --to Spanish

# Embeddings & cosine similarity
./target/release/miniai similarity models/minilm_l6_v2_q8_0.miniai "A cat on a mat" "A feline on a rug"

# Speech-to-text & text-to-speech
./target/release/miniai transcribe models/whisper_tiny_q8_0.miniai samples/jfk.wav
./target/release/miniai tts models/kokoro_82m_q8_0.miniai "Hello from miniai." out.wav --voice af_bella

# Vision & VLM
./target/release/miniai classify models/vit_tiny_patch16_224_q8_0.miniai samples/cats.jpg 3
./target/release/miniai detect models/yolos_tiny_q8_0.miniai samples/cats.jpg 0.5
./target/release/miniai zero-shot models/tinyclip_8m_3m_q8_0.miniai samples/cats.jpg "cats" "dog" "car"
./target/release/miniai vlm models/smolvlm_256m_q8_0.miniai samples/cats.jpg "Describe this image." --temp 0.0
```

---

## HTTP/SSE Server & Web UI

`miniai serve` exposes an OpenAI-compatible HTTP/1.1 + SSE API and hosts the static Web UI from `web/` (override via `MINIAI_WEB_DIR`). Multiple models in a directory are discovered automatically, lazy-loaded on first request, and optionally evicted LRU when `--max-ram-gb` is set.

### Running Locally

```bash
# Serve a directory of .miniai models
./target/release/miniai serve models/ --host 127.0.0.1 --port 3141 --threads 4 --max-ram-gb 8

# Or serve a single model eagerly
./target/release/miniai serve models/gemma4_e2b_it_q4_0.miniai --port 3141
```

Open `http://127.0.0.1:3141/` for the Web UI (`/docs`, `/architectures`, `/wasm`, and `/openapi.json` are also served).

### Docker & Kubernetes

```bash
# Docker
docker build -t miniai-rs:latest .
docker run --rm -p 3141:3141 -v /path/to/models:/models miniai-rs:latest

# Kubernetes (manifests in deploy/k8s/)
kubectl apply -k deploy/k8s
```

### API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check and loaded model count |
| `GET` | `/openapi.json` | OpenAPI 3.1 specification |
| `GET` | `/v1/models`, `/v1/models/available` | List discovered/loaded models |
| `POST` | `/v1/chat/completions` | Chat completions (JSON & SSE `stream: true`; supports multimodal `image_url` and `input_audio` data URIs) |
| `POST` | `/v1/completions`, `/v1/fim/completions` | Text / fill-in-the-middle completions (JSON & SSE) |
| `POST` | `/v1/embeddings` | Text embeddings (single string or batch array) |
| `POST` | `/v1/images/embeddings`, `/v1/vision/embeddings` | Image embeddings (multipart `file` or raw image body) |
| `POST` | `/v1/audio/embeddings` | Audio embeddings (multipart `file` or raw WAV body) |
| `POST` | `/v1/qa` | Extractive question answering |
| `POST` | `/v1/translate` | Translation (JSON & SSE) |
| `POST` | `/v1/decide` | Policy decision scoring (Laya) |
| `POST` | `/v1/audio/speech` | Text-to-speech (`audio/wav`, Kokoro-82M) |
| `POST` | `/v1/audio/transcriptions` | Speech-to-text (Whisper, multipart/raw WAV) |
| `POST` | `/v1/vision/detections` | Object detection (YOLOS, multipart/raw image) |
| `POST` | `/v1/vision/classifications` | Image classification (ViT, multipart/raw image) |
| `POST` | `/v1/vision/zero-shot` | Zero-shot image classification (CLIP, multipart/raw image + `candidate_labels`) |
| `POST` | `/v1/tokenize`, `/v1/detokenize` | Tokenize / detokenize text |
| `POST` | `/v1/models/unload` | Unload an idle model (same-origin protected) |

### Example Requests

```bash
# Streaming chat completion
curl http://127.0.0.1:3141/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "smollm2_135m_instruct_q8_0",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 64,
    "stream": true
  }'

# Image embeddings (EmbeddingGemma or TinyCLIP)
curl -X POST http://127.0.0.1:3141/v1/images/embeddings \
  -F "file=@samples/cats.jpg" \
  -F "model=embeddinggemma-2_q8_0"
```

---

## C ABI / FFI (`crates/miniai-ffi`)

Include `crates/miniai-ffi/include/miniai_ffi.h` and link against `target/release/libminiai.so` or `libminiai.a`. Key entry points include:
- Lifecycle: `miniai_model_load`, `miniai_model_load_from_memory`, `miniai_model_free`, `miniai_last_error`
- Generation: `miniai_model_generate`, `miniai_model_generate_ex` (with `MiniaiGenParams` and streaming callback)
- Embeddings & Audio: `miniai_model_embed_text`, `miniai_model_embed_image_memory`, `miniai_model_synthesize`

---

## Environment Variables

| Variable | Values / Default | Purpose |
|---|---|---|
| `MINIAI_BACKEND` | `scalar` \| `avx2` \| `avx512` \| `neon` \| `wasm` | Override runtime SIMD backend selection |
| `MINIAI_KV_DTYPE` | `f32` \| `q8_0` \| `q4_0` | Override KV cache quantization format |
| `MINIAI_MAX_SEQ_LEN` | integer | Cap maximum sequence / KV-cache context length |
| `MINIAI_SEED` | integer | Seed deterministic RNG for sampling |
| `MINIAI_LOG` / `MINIAI_LOG_LEVEL` | `error` \| `warn` \| `info` \| `debug` | Control engine log verbosity |
| `MINIAI_WEB_DIR` | path (default `web`) | Override static Web UI directory for `miniai serve` |
| `MINIAI_DUMP_LOGITS` | file path | Dump raw little-endian `f32` logits for parity debugging |

---

## Model Conversion & Tooling (`tools/`)

- `tools/convert.py` — Convert HuggingFace checkpoints into `.miniai` (`F32`, `Q8_0`, `Q4_0`)
- `tools/inspect_model.py` — Inspect `.miniai` headers, tensor tables, and metadata
- `tools/diff_models.py` — Compare two `.miniai` models tensor-by-tensor
- `tools/verify.py` — End-to-end numerical verification against reference outputs
- `tools/check_arch_sync.py` — Verify `ArchId` definitions stay synchronized between Rust and Python tools

---

## Verification

```bash
cargo build --release
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
MINIAI_BACKEND=scalar cargo test --workspace --release
```
