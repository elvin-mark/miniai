# miniai (`miniai-rs`)

A zero-dependency Rust rewrite of the miniai inference engine for running modern LLMs, encoders, vision, audio, and multimodal architectures on commodity CPUs with high numerical fidelity.

## Invariants & Architecture

- **Zero-dependency spirit**: `std`-only core (`mmap`/`munmap` via `extern "C"`), hand-written threadpool, JSON parser, WordPiece/BPE tokenizers, DSP, and HTTP/SSE server (`zune-jpeg` / `zune-png` are optional behind the default `image` feature).
- **Zero-allocation hot paths**: `.miniai` weights are memory-mapped, and inference uses pre-allocated 64-byte aligned scratch buffers and KV/recurrent caches.
- **Universal SIMD dispatch**: Scalar reference + AVX2+FMA, AVX-512, NEON, and WASM SIMD128, selected at runtime (overridable via `MINIAI_BACKEND=scalar|avx2|avx512|neon|wasm`).
- **Binary-compatible `.miniai` format**: Loads existing `.miniai` models unchanged across all 19 architectures (`BERT`, `ModernBERT`, `Laya`, `ViT`, `YOLOS`, `CLIP`, `GPT-2`, `LLaMA`, `HunYuan`, `Qwen3 / 3.5`, `Nanbeige`, `LFM2-MoE`, `LFM3`, `Whisper`, `Kokoro-82M`, `EmbeddingGemma`, `SmolVLM`, `Gemma4`, `LFM3-Omni`).

## Workspace Layout

| Crate | Purpose |
|---|---|
| `crates/miniai` | Core inference engine, SIMD kernels, tokenizers, audio/image DSP, and 19 model architectures |
| `crates/miniai-server` | OpenAI-compatible HTTP/1.1 + SSE server, static Web UI server, and autonomous coding agent |
| `crates/miniai-cli` | Unified `miniai` CLI binary |
| `crates/miniai-ffi` | C ABI shared/static library (`libminiai.so`, `libminiai.a`, `include/miniai_ffi.h`) |

## Building

```bash
# Build the CLI, server, and FFI libraries in release mode
cargo build --release
```

The CLI binary is produced at `target/release/miniai`, and the C ABI libraries at `target/release/libminiai.so` and `target/release/libminiai.a`.

## Serving the HTTP/SSE API & Web UI

`miniai serve` starts the OpenAI-compatible HTTP/1.1 + SSE server and serves the Web UI from `web/` (configurable via `MINIAI_WEB_DIR`).

### Local

```bash
# Serve a directory of .miniai models (lazy-loaded on demand)
./target/release/miniai serve /path/to/models --host 127.0.0.1 --port 3141 --threads 4 --max-ram-gb 8

# Or serve a single model file directly
./target/release/miniai serve /path/to/models/smollm2_135m_instruct_q8_0.miniai --port 3141
```

Then open `http://127.0.0.1:3141/` in a browser for the Web UI (`/docs`, `/architectures`, `/wasm`, `/openapi.json` are also served).

### Docker

```bash
docker build -t miniai-rs:latest .
docker run --rm -p 3141:3141 -v /path/to/models:/models miniai-rs:latest
```

### Kubernetes

Manifests are provided under [deploy/k8s/](deploy/k8s/kustomization.yaml):

```bash
kubectl apply -k deploy/k8s
```

### Server Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check and loaded model count |
| `GET` | `/openapi.json` | OpenAPI 3.1 specification |
| `GET` | `/v1/models`, `/v1/models/available` | List discovered/loaded models |
| `POST` | `/v1/chat/completions` | Chat completions (JSON & SSE `stream: true`) |
| `POST` | `/v1/completions`, `/v1/fim/completions` | Text / FIM completions (JSON & SSE) |
| `POST` | `/v1/embeddings` | Text embeddings |
| `POST` | `/v1/qa` | Extractive question answering |
| `POST` | `/v1/translate` | Translation |
| `POST` | `/v1/decide` | Policy decision scoring (Laya) |
| `POST` | `/v1/audio/speech` | Text-to-speech (`audio/wav`, Kokoro-82M) |
| `POST` | `/v1/audio/transcriptions` | Speech-to-text (Whisper) |
| `POST` | `/v1/tokenize`, `/v1/detokenize` | Tokenize / detokenize text |
| `POST` | `/v1/models/unload` | Unload an idle model (same-origin protected) |

### Example Request

```bash
curl http://127.0.0.1:3141/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "smollm2_135m_instruct_q8_0",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 64,
    "stream": true
  }'
```

## CLI Commands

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

## Verification

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
MINIAI_BACKEND=scalar cargo test --workspace --release
```
