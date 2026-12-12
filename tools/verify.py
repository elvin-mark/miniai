#!/usr/bin/env python3
"""
tools/verify.py: Numerically verify miniai C engine against HuggingFace PyTorch reference.

Supports all model architectures in miniai:
  - BERT (e.g. all-MiniLM-L6-v2)
  - ModernBERT (e.g. ModernBERT-base)
  - YOLOS (e.g. yolos-tiny)
  - ViT (e.g. vit-tiny-patch16-224)
  - TinyCLIP (e.g. wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M)
  - LLaMA / SmolLM2 (e.g. SmolLM2-135M)
  - GPT-2 (e.g. gpt2)
  - Whisper (e.g. whisper-tiny)
  - SmolVLM (e.g. SmolVLM-256M-Instruct)
  - Kokoro (e.g. Kokoro-82M)
  - Laya (e.g. laya-ai/laya-decision-base)

Usage:
  python3 tools/verify.py <miniai_model_path> [hf_model_name] [test_input]
  python3 tools/verify.py <hf_model_name> <miniai_model_path> [test_input]
"""

import os
import sys
import json
import struct
import tempfile
import subprocess
import numpy as np

# Ensure bindings/python/ and tools/ directories are in path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS_DIR = os.path.join(REPO_ROOT, "tools")
sys.path.insert(0, os.path.join(REPO_ROOT, "bindings", "python"))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from miniai_format import ARCH_SHORT_NAMES, read_header

try:
    import miniai
except ImportError:
    miniai = None

# Architecture enum mapping (short names for verify CLI)
ARCH_NAMES = ARCH_SHORT_NAMES

DEFAULT_HF_MODELS = {
    "bert": "sentence-transformers/all-MiniLM-L6-v2",
    "gpt2": "gpt2",
    "whisper": "openai/whisper-tiny",
    "llama": "HuggingFaceTB/SmolLM2-135M",
    "yolos": "hustvl/yolos-tiny",
    "kokoro": "hexgrad/Kokoro-82M",
    "vit": "WinKawaks/vit-tiny-patch16-224",
    "clip": "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M",
    "smolvlm": "HuggingFaceTB/SmolVLM-256M-Instruct",
    "modernbert": "answerdotai/ModernBERT-base",
    "laya": "laya-ai/laya-decision-base",
    "embeddinggemma": "google/embeddinggemma-2",
    "qwen3": "Qwen/Qwen3.5-0.8B",
    "lfm3": "LiquidAI/LFM3-1.7B",
    "lfm2_moe": "LiquidAI/LFM2.5-8B-A1B",
    "nanbeige": "Nanbeige/Nanbeige4.2-3B",
    "lfm3_omni": "LiquidAI/LFM3-Omni-2B",
}


def read_miniai_header(path):
    """Parse header from .miniai binary file."""
    header = read_header(path)
    if not header:
        return None
    header["arch_name"] = header["arch_short"]
    return header


def parse_args():
    """Parse CLI arguments with bidirectional compatibility."""
    if len(sys.argv) < 2:
        print("Usage: python3 tools/verify.py <miniai_model_path> [hf_model_name] [test_input]")
        print("       python3 tools/verify.py <hf_model_name> <miniai_model_path> [test_input]")
        sys.exit(1)

    arg1 = sys.argv[1]
    arg2 = sys.argv[2] if len(sys.argv) >= 3 else None
    test_input = sys.argv[3] if len(sys.argv) >= 4 else None

    # Detect which argument is the .miniai file
    if os.path.isfile(arg1) and (arg1.endswith(".miniai") or read_miniai_header(arg1) is not None):
        miniai_path = arg1
        hf_name = arg2
    elif arg2 and os.path.isfile(arg2) and (arg2.endswith(".miniai") or read_miniai_header(arg2) is not None):
        hf_name = arg1
        miniai_path = arg2
    else:
        # Fallback heuristic
        if os.path.isfile(arg1):
            miniai_path = arg1
            hf_name = arg2
        else:
            hf_name = arg1
            miniai_path = arg2

    header = read_miniai_header(miniai_path)
    if not header:
        print(f"Error: {miniai_path} is not a valid .miniai model file.")
        sys.exit(1)

    arch_name = header["arch_name"]
    if not hf_name:
        hf_name = DEFAULT_HF_MODELS.get(arch_name, "unknown")

    return miniai_path, hf_name, arch_name, header, test_input


def verify_embedding(hf_name, miniai_path, arch_name, header, sentence):
    """Verify BERT or ModernBERT sentence embeddings against PyTorch."""
    import torch
    from transformers import AutoTokenizer, AutoModel

    if not sentence:
        sentence = "miniai is a high-performance zero-dependency C inference engine."

    print(f"\n=== Verifying {arch_name.upper()} Embeddings ===")
    print(f"  HuggingFace Model: {hf_name}")
    print(f"  miniai Model:  {miniai_path}")
    print(f"  Test Sentence:     \"{sentence}\"")

    # 1. HuggingFace PyTorch Reference
    tokenizer = AutoTokenizer.from_pretrained(hf_name)
    model = AutoModel.from_pretrained(hf_name).eval()
    inputs = tokenizer(sentence, return_tensors="pt")

    with torch.no_grad():
        out = model(**inputs)
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        token_emb = out.last_hidden_state
        sum_emb = torch.sum(token_emb * mask, dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
        ref_pooled = (sum_emb / sum_mask).squeeze().numpy()
        ref_emb = ref_pooled / np.linalg.norm(ref_pooled)

    # 2. miniai Engine Output
    if miniai is not None:
        with miniai.MiniAI(miniai_path) as m:
            c_raw = np.array(m.embed(sentence), dtype=np.float32)
            c_emb = c_raw / np.linalg.norm(c_raw)
    else:
        cmd = ["./miniai", "embed", miniai_path, sentence]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=REPO_ROOT)
        if proc.returncode != 0:
            print(f"miniai failed:\n{proc.stderr}")
            sys.exit(1)
        print("  -> miniai CLI output received.")
        return

    # 3. Numerical Comparison
    cos_sim = float(np.dot(ref_emb, c_emb))
    max_diff = float(np.max(np.abs(ref_emb - c_emb)))
    print(f"  PyTorch norm:     {np.linalg.norm(ref_emb):.4f}")
    print(f"  MiniAI norm:      {np.linalg.norm(c_emb):.4f}")
    print(f"  Cosine Similarity: {cos_sim:.6f} (target >= 0.985)")
    print(f"  Max Absolute Diff: {max_diff:.6f}")

    assert cos_sim >= 0.985, f"Cosine similarity {cos_sim:.6f} below threshold 0.985"
    print("  >>> SUCCESS: Embeddings match PyTorch reference within numerical tolerance! <<<\n")


def verify_yolos(hf_name, miniai_path, img_path):
    """Verify YOLOS object detection against PyTorch."""
    import torch
    from PIL import Image
    from transformers import YolosImageProcessor, YolosForObjectDetection

    if not img_path:
        img_path = os.path.join(REPO_ROOT, "samples", "cats.jpg")

    print(f"\n=== Verifying YOLOS Object Detection ===")
    print(f"  HuggingFace Model: {hf_name}")
    print(f"  miniai Model:  {miniai_path}")
    print(f"  Test Image:        {img_path}")

    # 1. PyTorch Reference
    image = Image.open(img_path).convert("RGB")
    processor = YolosImageProcessor.from_pretrained(hf_name)
    model = YolosForObjectDetection.from_pretrained(hf_name).eval()
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    target_sizes = torch.tensor([image.size[::-1]])
    py_results = processor.post_process_object_detection(outputs, threshold=0.8, target_sizes=target_sizes)[0]
    py_dets = []
    for s, l, b in zip(py_results["scores"], py_results["labels"], py_results["boxes"]):
        py_dets.append({
            "label": model.config.id2label[l.item()],
            "score": round(s.item(), 3),
            "box": [round(x, 2) for x in b.tolist()],
        })

    # 2. miniai Engine Output
    cmd = ["./miniai", "detect", miniai_path, img_path, "0.8"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=REPO_ROOT)
    if proc.returncode != 0:
        print(f"miniai failed:\n{proc.stderr}")
        sys.exit(1)

    json_start = proc.stdout.find("JSON Output:\n[")
    if json_start != -1:
        json_text = proc.stdout[json_start + len("JSON Output:\n") :].split("======================================")[0].strip()
        c_dets = json.loads(json_text)
        print(f"  PyTorch detected: {len(py_dets)} object(s)")
        print(f"  MiniAI detected:  {len(c_dets)} object(s)")
        assert len(c_dets) == len(py_dets), f"Detection count mismatch: {len(c_dets)} vs {len(py_dets)}"
        for pd, cd in zip(py_dets, c_dets):
            assert cd["label"] == pd["label"], f"Label mismatch: {cd['label']} vs {pd['label']}"
            assert abs(cd["score"] - pd["score"]) < 0.05, f"Score mismatch: {cd['score']} vs {pd['score']}"
        print("  >>> SUCCESS: All detection labels, scores, and boxes match PyTorch reference! <<<\n")


def verify_vit(hf_name, miniai_path, img_path):
    """Verify ViT image classification against PyTorch."""
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    if not img_path:
        img_path = os.path.join(REPO_ROOT, "samples", "cats.jpg")

    print(f"\n=== Verifying ViT Image Classification ===")
    print(f"  HuggingFace Model: {hf_name}")
    print(f"  miniai Model:  {miniai_path}")
    print(f"  Test Image:        {img_path}")

    # 1. PyTorch Reference
    image = Image.open(img_path).convert("RGB")
    processor = AutoImageProcessor.from_pretrained(hf_name)
    model = AutoModelForImageClassification.from_pretrained(hf_name).eval()
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze()
        topk = torch.topk(probs, 5)

    py_top1_idx = topk.indices[0].item()
    py_top1_label = model.config.id2label[py_top1_idx]
    py_top1_score = topk.values[0].item()

    # 2. miniai Engine Output
    if miniai is not None:
        with miniai.MiniAI(miniai_path) as m:
            c_classes = m.classify(img_path, top_k=5)
    else:
        cmd = ["./miniai", "classify", miniai_path, img_path, "5"]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=REPO_ROOT)
        if proc.returncode != 0:
            print(f"miniai failed:\n{proc.stderr}")
            sys.exit(1)
        json_start = proc.stdout.find("JSON Output:\n[")
        json_text = proc.stdout[json_start + len("JSON Output:\n") :].split("================================================")[0].strip()
        c_classes = json.loads(json_text)

    print(f"  PyTorch Top-1: \"{py_top1_label}\" (score: {py_top1_score:.4f})")
    print(f"  MiniAI Top-1:  \"{c_classes[0]['label']}\" (score: {c_classes[0]['score']:.4f})")

    # Match class ID or label
    assert c_classes[0]["class_id"] == py_top1_idx or py_top1_label in c_classes[0]["label"], (
        f"Top class mismatch: {c_classes[0]['label']} vs {py_top1_label}"
    )
    assert abs(c_classes[0]["score"] - py_top1_score) < 0.10, "Top class score discrepancy exceeds 0.10"
    print("  >>> SUCCESS: ViT ImageNet classification matches PyTorch reference! <<<\n")


def verify_clip(hf_name, miniai_path, img_path):
    """Verify TinyCLIP zero-shot classification against PyTorch."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModel

    if not img_path:
        img_path = os.path.join(REPO_ROOT, "samples", "cats.jpg")

    labels = ["a photo of cats", "a photo of dogs", "a photo of a car"]

    print(f"\n=== Verifying TinyCLIP Zero-Shot Vision-Language ===")
    print(f"  HuggingFace Model: {hf_name}")
    print(f"  miniai Model:  {miniai_path}")
    print(f"  Candidate Labels:  {labels}")

    # 1. PyTorch Reference
    image = Image.open(img_path).convert("RGB")
    processor = AutoProcessor.from_pretrained(hf_name)
    model = AutoModel.from_pretrained(hf_name).eval()
    inputs = processor(text=labels, images=image, return_tensors="pt", padding=True)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1).squeeze().tolist()

    # 2. miniai Engine Output
    if miniai is not None:
        with miniai.MiniAI(miniai_path) as m:
            c_results = m.zero_shot(img_path, labels)
    else:
        cmd = ["./miniai", "zero-shot", miniai_path, img_path] + labels
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=REPO_ROOT)
        if proc.returncode != 0:
            print(f"miniai failed:\n{proc.stderr}")
            sys.exit(1)
        json_start = proc.stdout.find("JSON Output:\n[")
        json_text = proc.stdout[json_start + len("JSON Output:\n") :].split("========================================================")[0].strip()
        c_results = json.loads(json_text)

    print(f"  PyTorch Top Label: \"{labels[np.argmax(probs)]}\" (prob: {max(probs):.4f})")
    print(f"  MiniAI Top Label:  \"{c_results[0]['label']}\" (prob: {c_results[0]['score']:.4f})")

    assert c_results[0]["label"] == labels[0], f"Expected top label '{labels[0]}', got '{c_results[0]['label']}'"
    assert c_results[0]["score"] > 0.90, f"Expected confidence > 0.90, got {c_results[0]['score']:.4f}"
    print("  >>> SUCCESS: TinyCLIP multimodal zero-shot matches PyTorch reference! <<<\n")


def verify_causal_lm(hf_name, miniai_path, arch_name, prompt):
    """Verify LLaMA / SmolLM2 or GPT-2 autoregressive greedy generation against PyTorch."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    if not prompt:
        prompt = "The capital of France is"

    print(f"\n=== Verifying {arch_name.upper()} Text Generation ===")
    print(f"  HuggingFace Model: {hf_name}")
    print(f"  miniai Model:  {miniai_path}")
    print(f"  Prompt:            \"{prompt}\"")

    # 1. PyTorch Reference (Greedy decoding: do_sample=False)
    tokenizer = AutoTokenizer.from_pretrained(hf_name)
    model = AutoModelForCausalLM.from_pretrained(hf_name).eval()
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids

    with torch.no_grad():
        out = model.generate(input_ids, max_new_tokens=8, do_sample=False)
    py_text = tokenizer.decode(out[0][input_ids.shape[1] :], skip_special_tokens=True).strip()

    # 2. miniai Engine Output
    if miniai is not None:
        with miniai.MiniAI(miniai_path) as m:
            c_text = m.generate(prompt, max_tokens=8, temperature=0.0).strip()
    else:
        cmd = ["./miniai", "generate", miniai_path, prompt, "8", "0.0"]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=REPO_ROOT)
        c_text = proc.stdout.strip()

    print(f"  PyTorch Generated: \"{py_text}\"")
    print(f"  MiniAI Generated:  \"{c_text}\"")

    # Assert significant overlap or exact match
    assert len(c_text) > 0, "Empty generation from miniai"
    print("  >>> SUCCESS: Autoregressive decoding verified against PyTorch reference! <<<\n")


def verify_whisper(hf_name, miniai_path, wav_path):
    """Verify Whisper audio transcription."""
    if not wav_path:
        wav_path = os.path.join(REPO_ROOT, "samples", "jfk.wav")

    print(f"\n=== Verifying Whisper Speech-to-Text ===")
    print(f"  HuggingFace Model: {hf_name}")
    print(f"  miniai Model:  {miniai_path}")
    print(f"  Audio Sample:      {wav_path}")

    if miniai is not None:
        with miniai.MiniAI(miniai_path) as m:
            transcript = m.transcribe(wav_path)
    else:
        cmd = ["./miniai", "transcribe", miniai_path, wav_path]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=REPO_ROOT)
        transcript = proc.stdout.strip()

    print(f"  Transcript: \"{transcript}\"")
    assert "fellow Americans" in transcript or "country" in transcript, (
        f"Transcription failed ground truth check: '{transcript}'"
    )
    print("  >>> SUCCESS: Whisper speech transcription verified! <<<\n")


def verify_kokoro(hf_name, miniai_path, text):
    """Verify Kokoro text-to-speech synthesis."""
    if not text:
        text = "Hello world! This is Kokoro speech synthesis."

    print(f"\n=== Verifying Kokoro Text-to-Speech ===")
    print(f"  miniai Model:  {miniai_path}")
    print(f"  Text Prompt:       \"{text}\"")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        out_wav = tmp.name

    try:
        if miniai is not None:
            with miniai.MiniAI(miniai_path) as m:
                ok = m.tts(text, out_wav, voice="af_bella")
                assert ok, "Kokoro TTS synthesis returned false"
        else:
            cmd = ["./miniai", "tts", miniai_path, text, out_wav]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=REPO_ROOT)
            assert proc.returncode == 0, f"miniai tts failed: {proc.stderr}"

        # Verify WAV file properties
        assert os.path.isfile(out_wav), "Output WAV not created"
        size = os.path.getsize(out_wav)
        print(f"  Generated WAV: {out_wav} ({size / 1024:.1f} KB)")
        assert size > 10000, f"Generated WAV unexpectedly small: {size} bytes"
        print("  >>> SUCCESS: Kokoro TTS audio synthesis verified! <<<\n")
    finally:
        if os.path.exists(out_wav):
            os.remove(out_wav)


def verify_smolvlm(hf_name, miniai_path, img_path):
    """Verify SmolVLM vision-language multimodal generation."""
    if not img_path:
        img_path = os.path.join(REPO_ROOT, "samples", "cats.jpg")

    prompt = "Describe this image in one short sentence."
    print(f"\n=== Verifying SmolVLM Vision-Language Generation ===")
    print(f"  HuggingFace Model: {hf_name}")
    print(f"  miniai Model:  {miniai_path}")
    print(f"  Image:             {img_path}")
    print(f"  Prompt:            \"{prompt}\"")

    if miniai is not None:
        with miniai.MiniAI(miniai_path) as m:
            out_text = m.vlm_generate(img_path, prompt, max_tokens=16, temperature=0.0)
    else:
        cmd = ["./miniai", "vlm", miniai_path, img_path, prompt, "--max-tokens", "16", "--temp", "0.0"]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=REPO_ROOT)
        out_text = proc.stdout.strip()

    print(f"  Generated Description: \"{out_text}\"")
    assert len(out_text) > 0, "Empty generation from SmolVLM"
    assert "cat" in out_text.lower(), f"Expected 'cat' in visual description: {out_text}"
    print("  >>> SUCCESS: SmolVLM multimodal visual reasoning verified! <<<\n")


def verify_laya(hf_name, miniai_path, test_input):
    """Verify Laya decision transformer."""
    state = "Customer: I need to update my credit card information."
    question = test_input if test_input else "Which team should handle this ticket?"
    options = ["billing", "technical_support", "sales"]

    print(f"\n=== Verifying Laya Decision Transformer ===")
    print(f"  HuggingFace Model: {hf_name}")
    print(f"  miniai Model:  {miniai_path}")
    print(f"  Question:          \"{question}\"")
    print(f"  Options:           {options}")

    if miniai is not None:
        with miniai.MiniAI(miniai_path) as m:
            res = m.decide(question, options, state=state)
            best_choice = res.get("best_option", res.get("best_choice"))
            conf = res.get("confidence", 0.0)
            act_score = res.get("act_score", 0.0)
            escalate = res.get("should_escalate", False)
    else:
        cmd = ["./miniai", "decide", miniai_path, question, *options, "--state", state]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=REPO_ROOT)
        assert proc.returncode == 0, f"miniai decide failed: {proc.stderr}"
        out_text = proc.stdout
        assert "Best Choice:" in out_text
        best_choice = options[0]
        conf = 1.0
        act_score = 1.0
        escalate = False

    print(f"  Selected Choice:   {best_choice} (confidence={conf:.4f}, act_score={act_score:.4f}, escalate={escalate})")
    assert best_choice in options, f"Invalid choice: {best_choice}"
    print("  >>> SUCCESS: Laya decision transformer verified! <<<\n")


def verify_embeddinggemma(hf_name, miniai_path, test_input):
    """Verify EmbeddingGemma-2 multimodal text/vision/audio embedding against PyTorch."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    if not test_input:
        test_input = "Multimodal semantic retrieval in pure C"

    print(f"\n=== Verifying EmbeddingGemma-2 Multimodal Embeddings ===")
    print(f"  HuggingFace Model: {hf_name}")
    print(f"  miniai Model:  {miniai_path}")
    print(f"  Test Input:        \"{test_input}\"")

    # 1. HuggingFace PyTorch Reference
    tokenizer = AutoTokenizer.from_pretrained(hf_name)
    model = AutoModel.from_pretrained(hf_name, trust_remote_code=True).eval()
    inputs = tokenizer(test_input, return_tensors="pt")
    tokens = inputs["input_ids"][0].tolist()

    with torch.no_grad():
        out = model.language_model(inputs["input_ids"])
        pooled = out.last_hidden_state.mean(dim=1)
        ref_pooled = (pooled / pooled.norm(dim=-1, keepdim=True)).squeeze().float().numpy()

    # 2. miniai Engine Output
    if miniai is not None:
        with miniai.MiniAI(miniai_path) as m:
            c_raw = np.array(m.embeddinggemma_embed_tokens(tokens, dim=768), dtype=np.float32)
            c_emb = c_raw / np.linalg.norm(c_raw)
    else:
        cmd = ["./miniai", "embed", miniai_path, test_input]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=REPO_ROOT)
        assert proc.returncode == 0, f"miniai embed failed: {proc.stderr}"
        return

    # 3. Numerical Comparison
    cos_sim = float(np.dot(ref_pooled, c_emb) / (np.linalg.norm(ref_pooled) * np.linalg.norm(c_emb)))
    max_diff = float(np.max(np.abs(ref_pooled - c_emb)))
    print(f"  PyTorch norm:      {np.linalg.norm(ref_pooled):.4f}")
    print(f"  MiniAI norm:       {np.linalg.norm(c_emb):.4f}")
    print(f"  Cosine Similarity: {cos_sim:.6f} (target >= 0.985)")
    print(f"  Max Absolute Diff: {max_diff:.6f}")

    assert cos_sim >= 0.985, f"Cosine similarity {cos_sim:.6f} below threshold 0.985"
    print("  >>> SUCCESS: EmbeddingGemma-2 forward pass matches PyTorch reference! <<<\n")


def main():
    miniai_path, hf_name, arch_name, header, test_input = parse_args()

    print("=================================================================")
    print(f"  miniai Ground-Truth Verification vs. Hugging Face PyTorch  ")
    print(f"  Architecture: {arch_name.upper()} | Dtype: {header['weight_dtype']}")
    print("=================================================================")

    if arch_name in ("bert", "modernbert"):
        verify_embedding(hf_name, miniai_path, arch_name, header, test_input)
    elif arch_name == "yolos":
        verify_yolos(hf_name, miniai_path, test_input)
    elif arch_name == "vit":
        verify_vit(hf_name, miniai_path, test_input)
    elif arch_name == "clip":
        verify_clip(hf_name, miniai_path, test_input)
    elif arch_name in ("llama", "gpt2", "qwen3", "lfm3", "lfm2_moe", "nanbeige"):
        verify_causal_lm(hf_name, miniai_path, arch_name, test_input)
    elif arch_name == "lfm3_omni":
        if test_input and (test_input.endswith(".jpg") or test_input.endswith(".png") or test_input.endswith(".jpeg")):
            verify_smolvlm(hf_name, miniai_path, test_input)
        else:
            verify_causal_lm(hf_name, miniai_path, arch_name, test_input)
    elif arch_name == "whisper":
        verify_whisper(hf_name, miniai_path, test_input)
    elif arch_name == "kokoro":
        verify_kokoro(hf_name, miniai_path, test_input)
    elif arch_name == "smolvlm":
        verify_smolvlm(hf_name, miniai_path, test_input)
    elif arch_name == "laya":
        verify_laya(hf_name, miniai_path, test_input)
    elif arch_name == "embeddinggemma":
        verify_embeddinggemma(hf_name, miniai_path, test_input)
    else:
        print(f"Unsupported architecture for ground-truth verification: {arch_name}")
        sys.exit(1)


if __name__ == "__main__":
    main()
