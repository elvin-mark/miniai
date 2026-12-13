# Server & CLI

## 1. HTTP/SSE Server & Agent (`crates/miniai-server/`)

### Transport & State (`http.rs`, `config.rs`, `lib.rs`)
- **HTTP/1.1 + Keep-Alive + SSE**: Pure `std::net::TcpListener` / `TcpStream` server (`spawn_server`, `start_server`) with `read_http_request` (64 MB body cap), `start_sse_stream`, `send_sse_data`, and `finish_sse_stream`.
- **Lazy Loading & LRU Eviction (`ServerState`)**: Scans model files/directories on startup without loading weights into RAM (unless a single model file is passed directly). Models are loaded on demand via `ensure_loaded` and evicted LRU (skipping models currently in use) when `--max-ram-gb` is configured.
- **Same-Origin Protection**: Model management routes (`/v1/models/unload`, `/v1/models/download`) reject cross-origin browser requests (`HttpRequest::is_same_origin`).

### Endpoints (`handlers.rs`)
- `GET /health`, `GET /openapi.json`, `GET /v1/models`, `GET /v1/models/available`
- `POST /v1/chat/completions` — Chat completions (JSON & SSE `stream: true`), supporting multimodal `image_url` (data URI / base64) and `input_audio` (`data` base64) content parts
- `POST /v1/completions`, `POST /v1/fim/completions` — Text & FIM completions (JSON & SSE)
- `POST /v1/embeddings` — Text embeddings (single string or array)
- `POST /v1/images/embeddings`, `POST /v1/vision/embeddings` — Image embeddings (multipart or raw image bytes)
- `POST /v1/audio/embeddings` — Audio embeddings (multipart or raw `RIFF` WAV bytes)
- `POST /v1/qa` — Extractive question answering
- `POST /v1/translate` — Translation (JSON & SSE)
- `POST /v1/decide` — Laya decision scoring
- `POST /v1/audio/speech` — Kokoro TTS (`audio/wav`)
- `POST /v1/audio/transcriptions` — Whisper ASR
- `POST /v1/vision/detections` — YOLOS object detection
- `POST /v1/vision/classifications` — ViT classification
- `POST /v1/vision/zero-shot` — CLIP zero-shot classification
- `POST /v1/tokenize`, `POST /v1/detokenize` — Tokenizer utilities
- `POST /v1/models/unload` — Unload a model from RAM
- Static Web UI (`/` → `index.html`, `/docs`, `/architectures`, `/wasm`, plus assets under `MINIAI_WEB_DIR` or `web/`).

### Autonomous Agent (`agent.rs`)
`run_agent` implements a multi-step tool-calling loop parsing `<tool_call>{"name":...,"arguments":...}</tool_call>` blocks with 4 built-in tools: `read_file`, `list_dir`, `write_file`, and `run_command` (prompting for confirmation unless `-y` / `--auto-approve` is set, with output clamped to `MAX_OUTPUT_CLAMP_BYTES`).

---

## 2. CLI (`crates/miniai-cli/src/main.rs`)

18 subcommands defined in `COMMANDS`:
- Serving & Interactive: `serve`, `chat`, `agent`
- Text & Language: `generate`, `translate`, `embed`, `similarity`, `qa`, `decide`
- Audio: `transcribe`, `tts`
- Vision & Multimodal: `detect`, `classify`, `zero-shot`, `vlm`
- Diagnostics: `info`, `inspect`, `benchmark`

---

## 3. WebAssembly Notes
`crates/miniai` includes `wasm32` + `simd128` kernels (`crates/miniai/src/kernels/wasm/`) and single-threaded `ThreadPool` support (`cfg!(target_arch = "wasm32")`).
