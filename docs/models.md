# Models, Processing & Generation

## 1. Shared Model Primitives (`crates/miniai/src/models/common.rs`)

`models::common` provides reusable building blocks shared across architectures:
- **Tensor Lookup**: `opt_f32`, `req_f32`, `resolve_weight`, `resolve_f32`, `resolve_weight_prefixes`, `resolve_f32_prefixes`, `load_labels`.
- **Embeddings & Math**: `embedding_lookup`, `add_sequential_embeddings` (non-allocating sequential position embedding addition), `vec_add`, `vec_add_inplace`, `relu_inplace`, `sigmoid_inplace`, `l2_normalize`, `mean_pool_rows`, `mean_pool_and_normalize`.
- **Norms, RoPE & Attention**: `rmsnorm_inplace`, `rmsnorm_inplace_rows` (256-float stack buffer for zero heap allocation on head norms), `rope`, `rope_partial`, `mha_attention` (head-transpose → `kernels::attention` → inverse-transpose), `KvCache`.
- **Vision & Validation**: `extract_planar_patches`, `validate_prefill_tokens`, `dump_logits_if_requested` (`MINIAI_DUMP_LOGITS`).

---

## 2. Implemented Architectures (19)

### LLMs (`crates/miniai/src/models/llm/`)
- **`gpt2.rs` (`ArchId::Gpt2`)**: Standard causal GPT-2 with learned position embeddings, LayerNorm, GELU MLP.
- **`llama.rs` (`ArchId::Llama`, `ArchId::Hunyuan`)**: GQA + RoPE + RMSNorm + SwiGLU (`gemm_swiglu`), optional Q/K RMSNorm (`rmsnorm_inplace_rows`). Serves LLaMA, SmolLM2, and HunYuan (`Hy-MT3`) models.
- **`qwen3.rs` (`ArchId::Qwen3`)**: Supports Qwen3 and Qwen3.5 (including `1 + gamma` RMSNorm (`rmsnorm_1p`), Q-gate attention, and hybrid/GQA variants).
- **`nanbeige.rs` (`ArchId::Nanbeige`)**: Looped-layer GQA LLM (`num_loops` scalar metadata tensor).
- **`lfm2_moe.rs` (`ArchId::Lfm2Moe`)**: Hybrid gated-BCX 1D conv (`LFM2_CONV_KERNEL = 3`) + GQA attention + Sparse MoE (`moe_top_k_softmax_and_ffn`) with checkpointable recurrent conv state.
- **`lfm3.rs` (`ArchId::Lfm3`)**: Hybrid gated-BCX 1D conv (`LFM3_CONV_KERNEL = 7`) + partial-RoPE GQA with sliding window and sigmoid head gating, plus checkpointable conv state.

### Encoders (`crates/miniai/src/models/encoder/`)
- **`bert.rs` (`ArchId::Bert`)**: Post-LN BERT / MiniLM / DistilBERT supporting both `Embedder` (mean pooling + L2 norm) and `QaModel` (extractive span scoring).
- **`modernbert.rs` (`ArchId::ModernBert`)**: RoPE bidirectional encoder with GeGLU (`Wi` + GELU gate) MLP and mean-pooled L2-normalized embeddings.
- **`laya.rs` (`ArchId::Laya`)**: ModernBERT backbone + multi-layer decision head (`Decider`) producing calibrated option probabilities, `act_score`, and `should_escalate`.

### Vision (`crates/miniai/src/models/vision/`)
- **`vit.rs` (`ArchId::Vit`)**: Pre-LN ViT image classifier (`VisionClassifier`).
- **`yolos.rs` (`ArchId::Yolos`)**: ViT backbone with 2D-interpolated position embeddings + 100 detection tokens + 3-layer class/bbox MLPs (`ObjectDetector`).
- **`clip.rs` (`ArchId::Clip`)**: Dual vision + causal text Pre-LN encoders (`Embedder` + `ZeroShotClassifier`).

### Audio (`crates/miniai/src/models/audio/`)
- **`whisper.rs` (`ArchId::Whisper`)**: Log-mel spectrogram → 2× Conv1d + sinusoidal/learned pos → Transformer encoder → cached cross/self-attention autoregressive decoder (`Transcriber`).
- **`kokoro/` (`ArchId::Kokoro`)**: Rule/lexicon phonemizer (`phonemizer.rs`) → ALBERT text encoder + BiLSTM prosody/duration predictor (`F0`/`N` AdaIN ResBlocks) + ISTFT neural vocoder (`blocks.rs`, `forward.rs`) outputting 24 kHz PCM (`TextToSpeech`).

### Multimodal (`crates/miniai/src/models/multimodal/`)
- **`embeddinggemma.rs` (`ArchId::EmbeddingGemma`)**: Unified `Embedder` for text (bidirectional Gemma4/PLE LM), images (ViT / patch embedder), and audio (Conformer / mel projection) into 768-d L2-normalized vectors.
- **`smolvlm.rs` (`ArchId::SmolVlm`)**: Vision encoder + pixel-shuffle connector + LLaMA text decoder (`VlmGenerator`).
- **`gemma4.rs` (`ArchId::Gemma4`)**: Gemma 4 multimodal `Generator` + `VlmGenerator` supporting text, vision tokens, Conformer audio tokens, Per-Layer Embeddings (PLE), sliding-window + global KV-shared attention, and `1 + gamma` RMSNorm.
- **`lfm3_omni.rs` (`ArchId::Lfm3Omni`)**: LFM3 backbone + axial-RoPE vision encoder + LFM audio encoder (`VlmGenerator::generate_multimodal`).

---

## 3. Processing & Generation (`processing/`, `generation.rs`)

- **Tokenizers (`processing/tokenizer/`)**:
  - `bpe.rs`: GPT-2 byte-level BPE and SentencePiece (`▁`) BPE with UTF-8 boundary backtracking (`backtrack_utf8_boundary`).
  - `wordpiece.rs`: BERT WordPiece tokenizer (`[PAD]`, `[UNK]`, `[CLS]`, `[SEP]`, `[MASK]`).
- **Image (`processing/image.rs`)**: Pure-Rust BMP decoder + optional `zune-jpeg` / `zune-png` decoding (`channels_to_rgb`), planar resize/normalize (`resize_normalize_planar`), and patch extraction (`extract_patches`).
- **Audio (`processing/audio.rs`)**: WAV PCM reader/writer (`load_wav_bytes`, `write_wav_bytes`), linear resampler, `hann_window`, `dft_tables`, and `compute_log_mel_spectrogram`.
- **JSON (`processing/json.rs`)**: Zero-dependency `Value` parser (`parse`) and serializer (`Value::to_json_string()`).
- **Generation (`generation.rs`)**:
  - `generate_autoregressive`: Handles prefix KV-cache reuse, linear/conv state checkpointing, EOS collection, UTF-8 streaming decode (`pending_bytes`), penalties, and sampling.
  - `format_chat_messages`: Unified formatter auto-detecting HunYuan (`<｜hy_User｜>`), ChatML (`<|im_start|>`), Llama-3 (`<|start_header_id|>`), Gemma (`<|turn>`), or plain fallback.
  - `format_translation_instruction`: Standard prompt template for translation endpoints and CLI.
