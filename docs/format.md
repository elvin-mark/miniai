# `.miniai` Binary Format & Tooling

Defined in `crates/miniai/src/format.rs` and loaded by `crates/miniai/src/model_file.rs`.

## 1. Constants & Data Types

- `MINIAI_MAGIC`: `0x4941_494D` (`"MIAI"` in little-endian)
- `MINIAI_VERSION`: `1`
- `MINIAI_BLOCK_SIZE`: `32` elements per quantized block
- `MINIAI_ALIGNMENT`: `64` bytes

### `DType` (`#[repr(u32)]`)

| Value | Variant | Description | Storage Size |
|---|---|---|---|
| `0` | `F32` | 32-bit IEEE float | `4 * numel` bytes |
| `1` | `Q8_0` | 8-bit block quantized | `36` bytes per 32 elements (`f32 d` + `[i8; 32] qs`) |
| `2` | `Q4_0` | 4-bit block quantized | `20` bytes per 32 elements (`f32 d` + `[u8; 16] qs`) |
| `3` | `I32` | 32-bit signed integer | `4 * numel` bytes |

Quantized block structs (`#[repr(C)]`) are defined in `crates/miniai/src/tensor.rs`:
- **`BlockQ8_0`**: `x[i] = d * qs[i]`
- **`BlockQ4_0`**: `qs[0..16]` packs two 4-bit unsigned nibbles per byte (low nibble for `0..16`, high nibble for `16..32`), offset by `8`: `x[i] = d * (nibble - 8)`

---

## 2. File Layout

A `.miniai` file consists of:
1. **`FileHeader`** (112 bytes, `#[repr(C, packed)]`)
2. **Vocabulary / Labels / Merges section** (`[vocab_offset .. vocab_offset + vocab_size_bytes]`)
3. **Mel filterbank section** (`[mel_offset .. mel_offset + mel_size_bytes]`, used by Whisper/audio models)
4. **Tensor table** (`num_tensors` × `RawTensorEntry`, each 120 bytes)
5. **Weights blob** (`[weights_offset .. weights_offset + weights_size_bytes]`, 64-byte aligned tensor payloads)

### `FileHeader` (112 bytes)

| Field | Type | Description |
|---|---|---|
| `magic` | `u32` | `0x4941_494D` |
| `version` | `u32` | `1` |
| `arch` | `u32` | `ArchId` (`0..=18`) |
| `weight_dtype` | `u32` | Default `DType` |
| `vocab_size` | `i32` | Vocabulary or class count |
| `max_seq_len` | `i32` | Maximum sequence length (or image size for ViT) |
| `hidden_dim` | `i32` | Model hidden dimension |
| `num_layers` | `i32` | Number of encoder/LLM layers |
| `num_heads` | `i32` | Number of attention heads |
| `intermediate_dim` | `i32` | FFN intermediate dimension |
| `num_decoder_layers` | `i32` | Decoder layers (or KV heads / patch size depending on arch) |
| `num_decoder_heads` | `i32` | Decoder heads (or image/vocab auxiliary field) |
| `layer_norm_eps` | `f32` | Norm epsilon |
| `vocab_offset`, `vocab_size_bytes` | `u64` | Embedded vocab/labels byte range |
| `mel_offset`, `mel_size_bytes` | `u64` | Embedded mel filterbank byte range |
| `tensor_table_offset`, `num_tensors` | `u64`, `u32` | Tensor table location and count |
| `weights_offset`, `weights_size_bytes` | `u64`, `u64` | Tensor data blob range |

### `RawTensorEntry` (120 bytes)

- `name: [u8; 64]` — NUL-terminated UTF-8 tensor name (max 63 chars)
- `dtype: u32` — `DType`
- `ndim: u32` — Number of dimensions (`<= 4`)
- `shape: [i64; 4]` — Dimension sizes
- `offset: u64` — Byte offset relative to `weights_offset`
- `size_bytes: u64` — Payload size in bytes

### Vocabulary & Merges Convention

`ModelFile::split_bpe_vocab_and_merges()` slices `vocab_bytes()` at the `#MERGES\n` marker:
- Before `#MERGES\n`: line-delimited token vocabulary (used by BPE, WordPiece, and vision label lists).
- After `#MERGES\n`: BPE merge rules (if present).

---

## 3. Python Tooling (`tools/`)

- `tools/convert.py` & `tools/converter/` — Converts HuggingFace models into `.miniai` (`F32`, `Q8_0`, `Q4_0`).
- `tools/miniai_format.py` — Python writer/reader matching `FileHeader` and `RawTensorEntry`.
- `tools/inspect_model.py` & `tools/inspector/` — Prints `.miniai` header metadata and tensor tables.
- `tools/diff_models.py` — Compares tensors and metadata between two `.miniai` files.
- `tools/verify.py` — Reference numerical verification script.
- `tools/check_arch_sync.py` — Ensures `ArchId` variants stay in sync between `crates/miniai/src/format.rs` and Python tools.
- `tools/gen_synthetic_models.py` & `tools/synthetic/` — Generates small synthetic `.miniai` test models.
