---
name: test-real-models
description: >-
  MANUAL TRIGGER ONLY. Tests all miniai capabilities against
  real .miniai models available in models/ across text
  embeddings, QA, text generation/chat, translation, ASR, TTS, image
  classification, object detection, zero-shot classification, VLM, and decision
  scoring. Activate only when the user explicitly asks to test against real
  models.
---

# Test All Capabilities Against Real Models

> [!CAUTION]
> **Manual invocation only.** Never trigger this skill automatically after routine edits; follow the verification rules in `AGENTS.md` unless the user explicitly asks to verify against real models.

## Pre-Flight

1. Ensure `./target/release/miniai` is up to date:
   ```bash
   cargo build --release
   ```
2. Locate the models and samples directories:
   ```bash
   MODELS_DIR=models
   SAMPLES_DIR=samples
   ls -lh "$MODELS_DIR"/*.miniai
   ```
3. For any capability whose model binary is missing, mark it **SKIPPED** in the final report instead of failing. Pick the fastest/smallest available quantization (`q8_0` or `q4_0`) unless the user requests a specific variant.

---

## Batch 1: Embeddings, QA, Audio, Vision, VLM & Decision

1. **Text Embeddings & Similarity** (`minilm_l6_v2_*.miniai`, `modernbert_embed_base_*.miniai`, `embeddinggemma-2_*.miniai`):
   ```bash
   ./target/release/miniai embed "$MODELS_DIR/minilm_l6_v2_q8_0.miniai" "The quick brown fox jumps over the lazy dog."
   ./target/release/miniai similarity "$MODELS_DIR/minilm_l6_v2_q8_0.miniai" "A cat sitting on a mat" "A feline resting on a rug"
   ./target/release/miniai embed "$MODELS_DIR/modernbert_embed_base_q8_0.miniai" "miniai zero dependency Rust inference engine"
   ./target/release/miniai similarity "$MODELS_DIR/embeddinggemma-2_q8_0.miniai" "A cat sleeping on a sofa." "A feline resting on a couch."
   ```
   *Sanity check:* Finite non-zero vectors; cat/feline cosine similarity > 0.50.

2. **Extractive QA** (`distilbert_squad_*.miniai`):
   ```bash
   ./target/release/miniai qa "$MODELS_DIR/distilbert_squad_q8_0.miniai" \
     "miniai is a zero-dependency Rust inference engine built for commodity CPUs." \
     "What language is miniai written in?"
   ```
   *Sanity check:* Answer extracts `"rust"`.

3. **ASR / Speech-to-Text** (`whisper_tiny_*.miniai`):
   ```bash
   ./target/release/miniai transcribe "$MODELS_DIR/whisper_tiny_q8_0.miniai" "$SAMPLES_DIR/jfk.wav"
   ```
   *Sanity check:* Recognizes `"fellow American"` and `"what your country can do for you"`.

4. **TTS / Text-to-Speech** (`kokoro_82m_*.miniai`):
   ```bash
   ./target/release/miniai tts "$MODELS_DIR/kokoro_82m_q8_0.miniai" "Hello from miniai." /tmp/miniai_verify_tts.wav
   ls -lh /tmp/miniai_verify_tts.wav && rm -f /tmp/miniai_verify_tts.wav
   ```
   *Sanity check:* Non-empty WAV file (> 20 KB) synthesized cleanly at 24 kHz; remove temp WAV afterward.

5. **Image Classification** (`vit_tiny_patch16_224_*.miniai`):
   ```bash
   ./target/release/miniai classify "$MODELS_DIR/vit_tiny_patch16_224_q8_0.miniai" "$SAMPLES_DIR/cats.jpg" 3
   ```
   *Sanity check:* Top-1 label is a cat class (`tabby, tabby cat`).

6. **Object Detection** (`yolos_tiny_*.miniai`):
   ```bash
   ./target/release/miniai detect "$MODELS_DIR/yolos_tiny_q8_0.miniai" "$SAMPLES_DIR/cats.jpg" 0.5
   ```
   *Sanity check:* Detects `cat` and `remote` with valid bounding boxes.

7. **Zero-Shot Image Classification** (`tinyclip_8m_3m_*.miniai`):
   ```bash
   ./target/release/miniai zero-shot "$MODELS_DIR/tinyclip_8m_3m_q8_0.miniai" "$SAMPLES_DIR/cats.jpg" \
     "a photo of cats" "a photo of a dog" "a photo of a car"
   ```
   *Sanity check:* `"a photo of cats"` ranks #1 with high probability (> 0.90).

8. **Vision-Language / VLM** (`smolvlm_256m_*.miniai`):
   ```bash
   ./target/release/miniai vlm "$MODELS_DIR/smolvlm_256m_q8_0.miniai" "$SAMPLES_DIR/cats.jpg" \
     "Describe what you see in one sentence." --temp 0.0 --max-tokens 32
   ```
   *Sanity check:* Coherent description of the cats / couch / scene.

9. **Decision Scoring & Escalation** (`laya_*.miniai`):
   ```bash
   ./target/release/miniai decide "$MODELS_DIR/laya_q8_0.miniai" \
     "User reports unauthorized login from unknown IP" \
     "reset_password" "ignore_alert" "lock_account_and_notify" \
     --state "severity=high"
   ```
   *Sanity check:* Selects `"lock_account_and_notify"` with calibrated probabilities summing to 1.0.

10. **Multimodal Image & Audio Embeddings** (`embeddinggemma-2_*.miniai`, `tinyclip_8m_3m_*.miniai` via HTTP server):
    Start a temporary server (`./target/release/miniai serve "$MODELS_DIR/embeddinggemma-2_q8_0.miniai" "$MODELS_DIR/tinyclip_8m_3m_q8_0.miniai" --port 3151`) and verify:
    - **EmbeddingGemma Image vs Text**: `POST /v1/images/embeddings` (`$SAMPLES_DIR/cats.jpg`) vs `POST /v1/embeddings` (`"Two domestic cats resting peacefully together on a soft living room couch."`) -> 768-d vectors, cosine similarity > 0.50.
    - **EmbeddingGemma Audio vs Text**: `POST /v1/audio/embeddings` (`$SAMPLES_DIR/jfk.wav`) vs `POST /v1/embeddings` (`"Ask not what your country can do for you, ask what you can do for your country."`) -> 768-d vectors, cosine similarity > 0.50.
    - **TinyCLIP Image vs Text**: `POST /v1/images/embeddings` (`$SAMPLES_DIR/cats.jpg`) vs `POST /v1/embeddings` (`"two cats sleeping on a pink couch"`) -> 512-d vectors, positive cosine similarity (> 0.25).
    Stop the temporary server afterward.

---

## Batch 2: Translation & Multi-Architecture LLMs

Use greedy decoding (`temp = 0.0`) and short token budgets (12–32 tokens) for deterministic, fast verification.

10. **Translation** (`hy_mt3_1.8b_*.miniai`):
    ```bash
    ./target/release/miniai translate "$MODELS_DIR/hy_mt3_1.8b_q4_0.miniai" "Good morning, how are you today?" --to Spanish --max-tokens 32
    ```
    *Sanity check:* Produces natural Spanish translation.

11. **Text Completion / Base LLMs**:
    ```bash
    ./target/release/miniai generate "$MODELS_DIR/smollm2_135m_instruct_q8_0.miniai" "The capital of France is" 16 0.0
    ./target/release/miniai generate "$MODELS_DIR/gpt2_q8_0.miniai" "The capital of France is" 16 0.0
    ./target/release/miniai generate "$MODELS_DIR/qwen3.5_0.8b_q4_0.miniai" "The capital of France is" 16 0.0
    ./target/release/miniai generate "$MODELS_DIR/lfm3_1_7b_q4_0.miniai" "The capital of France is" 16 0.0
    ./target/release/miniai generate "$MODELS_DIR/nanbeige4.2-3B_q4_0.miniai" "The capital of France is" 12 0.0
    ```
    *Sanity check:* Coherent continuation mentioning Paris / France.

12. **Chat-Template Instruct Models**:
    - **LFM3-Omni & LFM2.5 MoE** (ChatML):
      ```bash
      ./target/release/miniai generate "$MODELS_DIR/lfm3_omni_2b_q4_0.miniai" "<|startoftext|><|im_start|>user
      What is the capital of France?<|im_end|>
      <|im_start|>assistant
      " 16 0.0

      ./target/release/miniai generate "$MODELS_DIR/lfm2.5-8B-A1B_q4_0.miniai" "<|startoftext|><|im_start|>user
      What is the capital of France?<|im_end|>
      <|im_start|>assistant
      " 16 0.0
      ```
    - **Gemma 4 IT** (Gemma turn template with `<bos>`):
      ```bash
      ./target/release/miniai generate "$MODELS_DIR/gemma4_e2b_it_q4_0.miniai" "<bos><|turn>user
      What is the capital of France?<turn|>
      <|turn>model
      " 24 0.0
      ```
    *Sanity check:* Coherent answer identifying Paris (or coherent `<think>` reasoning trace).

---

## Optional Backend Parity Spot-Check

If validating kernel changes, re-run representative models (e.g., `minilm`, `smollm2`, `vit`) with `MINIAI_BACKEND=scalar` and confirm identical outputs against the default SIMD backend.

## Reporting

Present a concise Markdown table summarizing:
- **Capability**
- **Model binary**
- **Status** (`PASS`, `FAIL`, or `SKIPPED`)
- **Output / Key metric**
- **Latency / Throughput**

Explicitly flag any NaNs, crashes, empty outputs, or degenerate repetition.
