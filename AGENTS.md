# AGENTS.md — Contributor & Architectural Guide for miniai

## Non-Negotiable Invariants

1. **Zero-Dependency Spirit**: Keep `crates/miniai` free of external runtime crates. Use `std` + minimal `extern "C"` declarations for `mmap`/`munmap`/`sysconf` where needed.
2. **Zero Runtime Allocations in Hot Paths**: Pre-allocate scratch buffers, KV caches, and recurrent state at model load. Never allocate (`Vec::new`, `String::new`, `Box::new`) inside token generation or forward-pass loops.
3. **Safety & `unsafe` Hygiene**: Every `unsafe` block MUST have a concise `// SAFETY:` comment explaining why invariants hold. Avoid panics on untrusted file/network input; return `Result<T, miniai::Error>`.
4. **Universal SIMD Dispatch with Scalar Parity**: Every SIMD kernel (`avx2`, `avx512`, `neon`, `wasm`) must have an identical scalar reference in `crates/miniai/src/kernels/scalar/` and pass cross-backend parity tests.

## Verification

```bash
cargo build --release
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
MINIAI_BACKEND=scalar cargo test --workspace --release
```
