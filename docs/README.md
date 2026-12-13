# miniai Documentation

Welcome to the technical documentation for **miniai** (`miniai-rs`), a zero-dependency Rust inference engine for LLMs, text encoders, vision, audio, and multimodal models on commodity CPUs.

## Documentation Index

| Document | Contents |
|---|---|
| [architecture.md](architecture.md) | Workspace crates, capability trait system (`ArchId`, `Architecture`), `mmap` loader, 64-byte aligned `Arena` / `KvCache`, and `ThreadPool` |
| [format.md](format.md) | `.miniai` binary format specification (`FileHeader`, `RawTensorEntry`, `DType`, `Q8_0`/`Q4_0` blocks, vocab/mel sections, and Python `tools/`) |
| [kernels.md](kernels.md) | `Kernels` vtable, runtime CPU dispatch (`avx512`, `avx2`, `neon`, `wasm`, `scalar`), `AttentionOps` FlashAttention/GQA tiling, and sampling |
| [models.md](models.md) | Implementation details for all 19 architectures (LLM, Encoder, Vision, Audio, Multimodal), `models::common`, and chat/translation templates |
| [server-cli.md](server-cli.md) | `miniai-server` (HTTP/1.1 + SSE, LRU model cache, endpoints, agent), `miniai-cli` (18 subcommands), and WASM notes |

## Workspace Crates

- **`crates/miniai`**: Core inference library. Uses only Rust `std` + minimal `extern "C"` declarations for `mmap`/`munmap`/`sysconf` on Unix (`zune-jpeg` and `zune-png` are optional behind the default `image` feature).
- **`crates/miniai-server`**: Hand-written HTTP/1.1 + SSE server, multipart parser, lazy model manager with LRU RAM eviction, static Web UI server, and autonomous tool-calling agent.
- **`crates/miniai-cli`**: Unified `miniai` binary exposing all 18 subcommands.
