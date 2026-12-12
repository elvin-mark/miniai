"""Main Hugging Face -> .miniai conversion pipeline and CLI."""

import argparse
import gc
import json
import os
import struct
import sys

import numpy as np
import torch
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    GPT2LMHeadModel,
    WhisperForConditionalGeneration,
)

from converter.naming import normalize_tensor_name
from converter.quant import quantize_q4_0, quantize_q8_0, transform_and_quantize_tensor
from converter.safetensors import convert_low_memory, resolve_safetensors_weight_map
from miniai_format import (
    ARCH_BERT,
    ARCH_CLIP,
    ARCH_EMBEDDINGGEMMA,
    ARCH_GEMMA4,
    ARCH_GPT2,
    ARCH_HUNYUAN,
    ARCH_KOKORO,
    ARCH_LAYA,
    ARCH_LFM2_MOE,
    ARCH_LFM3,
    ARCH_LFM3_OMNI,
    ARCH_LLAMA,
    ARCH_MODERNBERT,
    ARCH_NANBEIGE,
    ARCH_QWEN3,
    ARCH_SMOLVLM,
    ARCH_VIT,
    ARCH_WHISPER,
    ARCH_YOLOS,
    BLOCK_SIZE,
    DTYPE_F32,
    DTYPE_I32,
    DTYPE_Q4_0,
    DTYPE_Q8_0,
    MINIAI_MAGIC,
    MINIAI_VERSION,
    align_to,
    pack_header,
    pack_tensor_entry,
)


def main():
    parser = argparse.ArgumentParser(description="Convert HF models to miniai format")
    parser.add_argument("--model", type=str, required=True, help="HF model name or path")
    parser.add_argument("--output", type=str, required=True, help="Output .miniai path")
    parser.add_argument("--quantize", type=str, default="fp32", choices=["fp32", "q8_0", "q4_0"])
    parser.add_argument("--max-seq-len", type=int, default=None, help="Override maximum sequence length (e.g. 2048, 4096)")
    parser.add_argument("--low-mem", action="store_true", help="Enable low-memory streaming quantization (tensor-by-tensor from safetensors, peak RAM < 500MB)")
    args = parser.parse_args()

    arch = ARCH_BERT
    config_json = {}
    if "kokoro" in args.model.lower():
        arch = ARCH_KOKORO
        model_type = "kokoro"
    elif "laya" in args.model.lower():
        arch = ARCH_LAYA
        model_type = "laya"
    else:
        print(f"Loading config and model: {args.model}")
        try:
            config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
        except Exception:
            config = AutoConfig.from_pretrained(args.model)
        model_type = getattr(config, "model_type", "")
        if "clip" in model_type or "clip" in args.model.lower():
            arch = ARCH_CLIP
        elif any(k in model_type.lower() or k in args.model.lower() for k in ["smolvlm", "idefics3"]):
            arch = ARCH_SMOLVLM
        elif "yolos" in model_type or "yolos" in args.model.lower():
            arch = ARCH_YOLOS
        elif "vit" in model_type or "vit" in args.model.lower():
            arch = ARCH_VIT
        elif "gpt2" in model_type or "gpt" in model_type:
            arch = ARCH_GPT2
        elif "whisper" in model_type:
            arch = ARCH_WHISPER
        elif any(k in model_type.lower() or k in args.model.lower() for k in ["qwen3", "qwen3_5", "qwen_3"]):
            arch = ARCH_QWEN3
        elif any(k in model_type.lower() or k in args.model.lower() for k in ["lfm3_omni", "lfm3-omni", "omni"]):
            arch = ARCH_LFM3_OMNI
        elif any(k in model_type.lower() or k in args.model.lower() for k in ["lfm2_moe", "lfm2.5", "lfm2"]):
            arch = ARCH_LFM2_MOE
        elif any(k in model_type.lower() or k in args.model.lower() for k in ["lfm3", "lfm", "liquid"]):
            arch = ARCH_LFM3
        elif any(k in model_type.lower() or k in args.model.lower() for k in ["nanbeige"]) or "nanbeige" in str(getattr(config, "architectures", "")).lower():
            arch = ARCH_NANBEIGE
        elif any(k in model_type.lower() or k in args.model.lower() for k in ["hunyuan", "hy-mt", "hymt"]) or "hunyuan" in str(getattr(config, "architectures", "")).lower():
            arch = ARCH_HUNYUAN
        elif any(k in model_type.lower() for k in ["llama", "smollm", "qwen", "mistral"]):
            arch = ARCH_LLAMA
        elif "embeddinggemma" in model_type.lower() or "embeddinggemma" in args.model.lower():
            arch = ARCH_EMBEDDINGGEMMA
        elif "gemma4" in model_type.lower() or "gemma4" in args.model.lower() or "gemma-4" in args.model.lower():
            arch = ARCH_GEMMA4
        elif "modernbert" in model_type.lower() or "modernbert" in args.model.lower():
            arch = ARCH_MODERNBERT
        elif "bert" in model_type or "distilbert" in model_type:
            arch = ARCH_BERT

    print(f"Detected Architecture: {model_type} -> code {arch}")

    # Load tokenizer (if applicable)
    tokenizer = None
    if arch == ARCH_LAYA:
        tok_dir = os.path.join(args.model, "tokenizer") if os.path.isdir(args.model) else None
        if tok_dir and os.path.isdir(tok_dir):
            tokenizer = AutoTokenizer.from_pretrained(tok_dir)
        else:
            try:
                tokenizer = AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer")
            except Exception:
                tokenizer = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-large")
    elif arch not in [ARCH_YOLOS, ARCH_KOKORO, ARCH_VIT]:
        try:
            tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(args.model)

    # Extract hyperparameters
    if arch == ARCH_KOKORO:
        from huggingface_hub import hf_hub_download
        repo_id = "hexgrad/Kokoro-82M" if "kokoro" in args.model.lower() else args.model
        cfg_file = hf_hub_download(repo_id=repo_id, filename="config.json")
        with open(cfg_file, "r", encoding="utf-8") as f:
            config_json = json.load(f)
        hidden_dim = config_json.get("hidden_dim", 512)
        num_layers = config_json.get("plbert", {}).get("num_hidden_layers", 12)
        num_heads = config_json.get("plbert", {}).get("num_attention_heads", 12)
        intermediate_dim = config_json.get("plbert", {}).get("intermediate_size", 2048)
        vocab_size = config_json.get("n_token", 178)
        max_seq_len = config_json.get("plbert", {}).get("max_position_embeddings", 512)
        layer_norm_eps = 1e-5
        num_dec_layers = config_json.get("n_layer", 3)
        num_dec_heads = config_json.get("style_dim", 128)
        print(f"Kokoro TTS Config: Hidden={hidden_dim}, Layers={num_layers}, Heads={num_heads}, Vocab={vocab_size}, StyleDim={num_dec_heads}")
    elif arch == ARCH_LAYA:
        enc_dir = os.path.join(args.model, "encoder") if os.path.isdir(args.model) else None
        if enc_dir and os.path.isdir(enc_dir):
            cfg_obj = AutoConfig.from_pretrained(enc_dir)
        else:
            try:
                cfg_obj = AutoConfig.from_pretrained(args.model, subfolder="encoder")
            except Exception:
                cfg_obj = AutoConfig.from_pretrained("answerdotai/ModernBERT-large")
        hidden_dim = getattr(cfg_obj, "hidden_size", 1024)
        num_layers = getattr(cfg_obj, "num_hidden_layers", 28)
        num_heads = getattr(cfg_obj, "num_attention_heads", 16)
        intermediate_dim = getattr(cfg_obj, "intermediate_size", 2624)
        vocab_size = getattr(cfg_obj, "vocab_size", 50368)
        max_seq_len = args.max_seq_len or 512
        layer_norm_eps = getattr(cfg_obj, "norm_eps", 1e-5)
        num_dec_layers = 2
        num_dec_heads = 0
        print(f"Laya Decision Model Config: Backbone=ModernBERT-large(L={num_layers}, H={num_heads}, D={hidden_dim}), Head=2-layer, MaxSeq={max_seq_len}")
    elif arch == ARCH_EMBEDDINGGEMMA:
        tcfg = getattr(config, "text_config", config)
        if hasattr(tcfg, "allow_global_per_layer_attribute_access"):
            tcfg.allow_global_per_layer_attribute_access = True
        t_dict = tcfg.to_dict() if hasattr(tcfg, "to_dict") else vars(tcfg)
        hidden_dim = t_dict.get("hidden_size", 512)
        num_layers = t_dict.get("num_hidden_layers", 24)
        num_heads = t_dict.get("num_attention_heads", 4)
        num_kv_heads = t_dict.get("num_key_value_heads", 2)
        intermediate_dim = t_dict.get("intermediate_size", 2048)
        vocab_size = t_dict.get("vocab_size", len(tokenizer) if tokenizer else 262144)
        max_seq_len = getattr(args, "max_seq_len", None) or 2048
        layer_norm_eps = t_dict.get("rms_norm_eps", 1e-6)
        rope_params = t_dict.get("rope_parameters", {}) or {}
        rope_theta = 10000.0
        if isinstance(rope_params, dict) and "sliding_attention" in rope_params:
            rope_theta = rope_params["sliding_attention"].get("rope_theta", 10000.0)
        num_dec_heads = num_kv_heads
        num_dec_layers = int(rope_theta)
        print(f"EmbeddingGemma Config: Hidden={hidden_dim}, Layers={num_layers}, Heads={num_heads}, KV_Heads={num_kv_heads}, RoPE Theta={rope_theta}")
    else:
        cfg = getattr(config, "text_config", config)
        hidden_dim = getattr(cfg, "hidden_size", getattr(cfg, "d_model", 384))
        num_layers = getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layer", getattr(cfg, "encoder_layers", 6)))
        num_heads = getattr(cfg, "num_attention_heads", getattr(cfg, "n_head", getattr(cfg, "encoder_attention_heads", 12)))
        intermediate_dim = getattr(cfg, "intermediate_size", None) or getattr(cfg, "n_inner", None) or (hidden_dim * 4)
        vocab_size = getattr(cfg, "vocab_size", len(tokenizer) if tokenizer else 0)
        max_seq_len = getattr(cfg, "max_position_embeddings", getattr(cfg, "n_positions", 512))
        if getattr(args, "max_seq_len", None):
            max_seq_len = args.max_seq_len
        layer_norm_eps = getattr(cfg, "rms_norm_eps", getattr(cfg, "layer_norm_eps", getattr(cfg, "layer_norm_epsilon", 1e-5))) or 1e-5

        num_dec_layers = getattr(cfg, "decoder_layers", 0) or 0
        num_dec_heads = getattr(cfg, "decoder_attention_heads", 0) or 0

    if arch in [ARCH_LLAMA, ARCH_QWEN3, ARCH_LFM3, ARCH_LFM2_MOE, ARCH_NANBEIGE, ARCH_LFM3_OMNI, ARCH_GEMMA4, ARCH_HUNYUAN]:
        cfg = getattr(config, "text_config", config)
        num_kv_heads = getattr(cfg, "num_key_value_heads", num_heads)
        rope_params = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
        rope_theta = getattr(cfg, "rope_theta", None)
        if rope_theta is None and isinstance(rope_params, dict):
            rope_theta = rope_params.get("rope_theta", None)
        if rope_theta is None:
            rope_theta = 10000.0
        if arch == ARCH_HUNYUAN and isinstance(rope_params, dict) and rope_params.get("alpha"):
            alpha = float(rope_params["alpha"])
            hd = getattr(cfg, "head_dim", None) or getattr(cfg, "attention_head_dim", None) or (hidden_dim // num_heads)
            if alpha > 1.0 and hd > 2:
                rope_theta = float(rope_theta) * (alpha ** (float(hd) / (float(hd) - 2.0)))
        num_dec_heads = num_kv_heads
        num_dec_layers = int(rope_theta)
        if arch in [ARCH_LFM3, ARCH_LFM3_OMNI, ARCH_GEMMA4]:
            sliding_window = getattr(cfg, "sliding_window", 512 if arch == ARCH_GEMMA4 else 256)
            num_dec_layers = sliding_window
        print(f"LFM2.5 / LFM3 / Omni / LLaMA / Qwen / Nanbeige Config: Q_Heads={num_heads}, KV_Heads={num_kv_heads} (GQA {num_heads//num_kv_heads}x), RoPE/Window={num_dec_layers}")
    elif arch == ARCH_YOLOS:
        id2label = getattr(config, "id2label", {})
        vocab_size = len(id2label)
        max_seq_len = 4251
        num_dec_heads = getattr(config, "num_detection_tokens", 100)
        num_dec_layers = getattr(config, "patch_size", 16)
        layer_norm_eps = getattr(config, "layer_norm_eps", 1e-12)
        print(f"YOLOS Vision Config: Tokens={max_seq_len}, DetTokens={num_dec_heads}, PatchSize={num_dec_layers}, Classes={vocab_size}")
    elif arch == ARCH_VIT:
        id2label = getattr(config, "id2label", {})
        vocab_size = len(id2label)
        patch_size = getattr(config, "patch_size", 16)
        img_size = getattr(config, "image_size", 224)
        num_patches = (img_size // patch_size) * (img_size // patch_size)
        max_seq_len = num_patches + 1
        num_dec_heads = patch_size
        num_dec_layers = img_size
        layer_norm_eps = getattr(config, "layer_norm_eps", 1e-12)
        print(f"ViT Vision Config: ImageSize={img_size}, PatchSize={patch_size}, Patches={num_patches}, SeqLen={max_seq_len}, Classes={vocab_size}")
    elif arch == ARCH_CLIP:
        vcfg = getattr(config, "vision_config", config)
        tcfg = getattr(config, "text_config", config)
        hidden_dim = getattr(vcfg, "hidden_size", 256)
        num_layers = getattr(vcfg, "num_hidden_layers", 10)
        num_heads = getattr(vcfg, "num_attention_heads", 4)
        intermediate_dim = getattr(vcfg, "intermediate_size", 1024)
        vocab_size = getattr(tcfg, "vocab_size", 49408)
        max_seq_len = getattr(tcfg, "max_position_embeddings", 77)
        num_dec_layers = getattr(tcfg, "num_hidden_layers", 3)
        num_dec_heads = getattr(tcfg, "num_attention_heads", 4)
        layer_norm_eps = getattr(vcfg, "layer_norm_eps", 1e-5)
        print(f"CLIP Multimodal Config: Vision(L={num_layers}, H={num_heads}, D={hidden_dim}) + Text(L={num_dec_layers}, H={num_dec_heads}, MaxSeq={max_seq_len}, Vocab={vocab_size})")
    elif arch == ARCH_SMOLVLM:
        tcfg = getattr(config, "text_config", config)
        vcfg = getattr(config, "vision_config", config)
        hidden_dim = getattr(tcfg, "hidden_size", 576)
        num_layers = getattr(tcfg, "num_hidden_layers", 30)
        num_heads = getattr(tcfg, "num_attention_heads", 9)
        intermediate_dim = getattr(tcfg, "intermediate_size", 1536)
        vocab_size = getattr(tcfg, "vocab_size", 49152)
        max_seq_len = getattr(tcfg, "max_position_embeddings", 2048)
        layer_norm_eps = getattr(tcfg, "rms_norm_eps", 1e-5)
        num_kv_heads = getattr(tcfg, "num_key_value_heads", num_heads)
        rope_params = getattr(tcfg, "rope_scaling", None)
        rope_theta = getattr(tcfg, "rope_theta", None)
        if rope_theta is None and isinstance(rope_params, dict):
            rope_theta = rope_params.get("rope_theta", None)
        if rope_theta is None:
            rope_theta = 10000.0
        if arch == ARCH_HUNYUAN and isinstance(rope_params, dict) and rope_params.get("alpha"):
            alpha = float(rope_params["alpha"])
            hd = getattr(cfg, "head_dim", None) or getattr(cfg, "attention_head_dim", None) or (hidden_dim // num_heads)
            if alpha > 1.0 and hd > 2:
                rope_theta = float(rope_theta) * (alpha ** (float(hd) / (float(hd) - 2.0)))
        num_dec_heads = num_kv_heads
        num_dec_layers = int(rope_theta)
        print(f"SmolVLM Multimodal Config: Text(L={num_layers}, H={num_heads}, D={hidden_dim}, KV={num_kv_heads}), Vision(D={getattr(vcfg, 'hidden_size', 768)}, L={getattr(vcfg, 'num_hidden_layers', 12)})")

    target_dtype = DTYPE_F32
    if args.quantize == "q8_0":
        target_dtype = DTYPE_Q8_0
    elif args.quantize == "q4_0":
        target_dtype = DTYPE_Q4_0

    print(f"Hyperparams: hidden={hidden_dim}, layers={num_layers}, heads={num_heads}, vocab={vocab_size}, quant={args.quantize}")

    # Prepare Tokenizer Vocab Buffer
    vocab_bytes = bytearray()
    if arch == ARCH_BERT:
        # WordPiece: serialize vocab in order of token ID
        vocab_dict = tokenizer.get_vocab()
        sorted_vocab = sorted(vocab_dict.items(), key=lambda x: x[1])
        for tok_str, _ in sorted_vocab:
            vocab_bytes.extend(tok_str.encode('utf-8') + b'\n')
    elif arch in [ARCH_GPT2, ARCH_WHISPER, ARCH_LLAMA, ARCH_CLIP, ARCH_SMOLVLM, ARCH_MODERNBERT, ARCH_LAYA, ARCH_EMBEDDINGGEMMA, ARCH_QWEN3, ARCH_LFM3, ARCH_LFM2_MOE, ARCH_NANBEIGE, ARCH_LFM3_OMNI, ARCH_GEMMA4, ARCH_HUNYUAN]:
        # BPE: vocab tokens + merges
        vocab_dict = tokenizer.get_vocab()
        sorted_vocab = sorted(vocab_dict.items(), key=lambda x: x[1])
        for tok_str, _ in sorted_vocab:
            escaped = tok_str.replace('\\', '\\\\').replace('\n', '\\n').replace('\r', '\\r')
            vocab_bytes.extend(escaped.encode('utf-8') + b'\n')

        merges = getattr(tokenizer, "_merges", None)
        if not merges and hasattr(tokenizer, "backend_tokenizer"):
            try:
                tok_json = json.loads(tokenizer.backend_tokenizer.to_str())
                merges = tok_json.get("model", {}).get("merges", [])
            except Exception:
                pass
        if not merges and hasattr(tokenizer, "bpe_ranks"):
            merges = sorted(tokenizer.bpe_ranks.keys(), key=lambda k: tokenizer.bpe_ranks[k])

        if merges:
            vocab_bytes.extend(b"#MERGES\n")
            for m in merges:
                if isinstance(m, (tuple, list)):
                    m0 = m[0].replace('\\', '\\\\').replace('\n', '\\n').replace('\r', '\\r')
                    m1 = m[1].replace('\\', '\\\\').replace('\n', '\\n').replace('\r', '\\r')
                    vocab_bytes.extend(f"{m0} {m1}\n".encode('utf-8'))
                else:
                    mesc = str(m).replace('\\', '\\\\').replace('\n', '\\n').replace('\r', '\\r')
                    vocab_bytes.extend(f"{mesc}\n".encode('utf-8'))
    elif arch in [ARCH_YOLOS, ARCH_VIT]:
        id2label = getattr(config, "id2label", {})
        for i in range(len(id2label)):
            lbl = id2label.get(i, id2label.get(str(i), f"class_{i}"))
            vocab_bytes.extend(lbl.encode('utf-8') + b'\n')
    elif arch == ARCH_KOKORO:
        kokoro_vocab = config_json.get("vocab", {})
        vocab_bytes.extend(b"#PHONEMES\n")
        for sym, id_val in sorted(kokoro_vocab.items(), key=lambda x: x[1]):
            vocab_bytes.extend(f"{id_val}\t{sym}\n".encode('utf-8'))

        vocab_bytes.extend(b"#LEXICON\n")
        try:
            import misaki
            misaki_gold = os.path.join(os.path.dirname(misaki.__file__), "data", "us_gold.json")
            if os.path.exists(misaki_gold):
                with open(misaki_gold, "r", encoding="utf-8") as f:
                    gold_dict = json.load(f)
                cleaned = {}
                for w, p in gold_dict.items():
                    val = p.get("DEFAULT") if isinstance(p, dict) else p
                    if val and isinstance(val, str):
                        cleaned[w.lower()] = val
                for w, p in sorted(cleaned.items()):
                    vocab_bytes.extend(f"{w}\t{p}\n".encode('utf-8'))
                print(f"Packed {len(cleaned)} lexicon words from {misaki_gold}")
        except Exception as e:
            print(f"Notice: Misaki lexicon not packed: {e}")

    # Prepare Mel Filterbank (Whisper)
    mel_bytes = bytearray()
    if arch == ARCH_WHISPER:
        import librosa
        mel_filters = librosa.filters.mel(sr=16000, n_fft=400, n_mels=80)
        mel_bytes.extend(mel_filters.astype(np.float32).tobytes())

    # --- Mode Selection: Streaming Low-Memory vs Previous In-Memory ---
    if args.low_mem:
        convert_low_memory(
            args,
            arch,
            target_dtype,
            vocab_bytes,
            mel_bytes,
            hidden_dim,
            num_layers,
            num_heads,
            intermediate_dim,
            vocab_size,
            max_seq_len,
            num_dec_layers,
            num_dec_heads,
            layer_norm_eps,
        )
        return

    # Standard In-Memory Conversion (Previous Implementation)
    print("Loading model weights into memory (standard in-memory mode)...")
    if arch == ARCH_BERT:
        try:
            hf_model = AutoModelForQuestionAnswering.from_pretrained(args.model)
        except Exception:
            hf_model = AutoModel.from_pretrained(args.model)
        state_dict = hf_model.state_dict()
    elif arch == ARCH_MODERNBERT:
        hf_model = AutoModel.from_pretrained(args.model)
        state_dict = hf_model.state_dict()
    elif arch == ARCH_LAYA:
        from safetensors.torch import load_file
        safetensors_path = os.path.join(args.model, "model.safetensors") if os.path.isdir(args.model) else None
        if not safetensors_path or not os.path.isfile(safetensors_path):
            from huggingface_hub import hf_hub_download
            safetensors_path = hf_hub_download(repo_id=args.model, filename="model.safetensors")
        state_dict = load_file(safetensors_path)
    elif arch == ARCH_GPT2:
        hf_model = GPT2LMHeadModel.from_pretrained(args.model)
        state_dict = hf_model.state_dict()
    elif arch == ARCH_WHISPER:
        hf_model = WhisperForConditionalGeneration.from_pretrained(args.model)
        state_dict = hf_model.state_dict()
    elif arch == ARCH_LFM3_OMNI:
        from transformers import AutoModelForImageTextToText
        hf_model = AutoModelForImageTextToText.from_pretrained(args.model, trust_remote_code=True)
        state_dict = hf_model.state_dict()
        try:
            from huggingface_hub import hf_hub_download
            from safetensors import safe_open
            codec_file = hf_hub_download(args.model, "audio_tokenizer/model.safetensors")
            with safe_open(codec_file, framework="pt", device="cpu") as sf:
                for ck in sf.keys():
                    state_dict[f"codec.{ck}"] = sf.get_tensor(ck)
        except Exception as e:
            print(f"Warning: could not load audio_tokenizer: {e}")
    elif arch == ARCH_GEMMA4:
        from transformers import Gemma4ForConditionalGeneration
        hf_model = Gemma4ForConditionalGeneration.from_pretrained(args.model, trust_remote_code=True)
        state_dict = hf_model.state_dict()
        tcfg = getattr(config, "text_config", config)
        lt = getattr(tcfg, "layer_types", None)
        if lt:
            state_dict["gemma4.layer_types"] = torch.tensor(
                [0.0 if x == "sliding_attention" else 1.0 for x in lt], dtype=torch.float32
            )
        state_dict["gemma4.sliding_window"] = torch.tensor([float(getattr(tcfg, "sliding_window", 512))], dtype=torch.float32)
        state_dict["gemma4.num_kv_shared_layers"] = torch.tensor([float(getattr(tcfg, "num_kv_shared_layers", 0) or 0)], dtype=torch.float32)
        state_dict["gemma4.final_logit_softcapping"] = torch.tensor([float(getattr(tcfg, "final_logit_softcapping", 30.0) or 0.0)], dtype=torch.float32)
        rp = getattr(tcfg, "rope_parameters", {}) or {}
        fa_rp = rp.get("full_attention", {}) if isinstance(rp, dict) else {}
        sa_rp = rp.get("sliding_attention", {}) if isinstance(rp, dict) else {}
        state_dict["gemma4.partial_rotary_factor"] = torch.tensor([float(fa_rp.get("partial_rotary_factor", 0.25))], dtype=torch.float32)
        state_dict["gemma4.full_rope_theta"] = torch.tensor([float(fa_rp.get("rope_theta", 1000000.0))], dtype=torch.float32)
        state_dict["gemma4.sliding_rope_theta"] = torch.tensor([float(sa_rp.get("rope_theta", 10000.0))], dtype=torch.float32)
    elif arch in [ARCH_LLAMA, ARCH_QWEN3, ARCH_LFM3, ARCH_LFM2_MOE, ARCH_NANBEIGE, ARCH_HUNYUAN]:
        hf_model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True)
        state_dict = hf_model.state_dict()
    elif arch == ARCH_YOLOS:
        from transformers import YolosForObjectDetection
        hf_model = YolosForObjectDetection.from_pretrained(args.model)
        state_dict = hf_model.state_dict()
    elif arch == ARCH_VIT:
        from transformers import AutoModelForImageClassification
        hf_model = AutoModelForImageClassification.from_pretrained(args.model)
        state_dict = hf_model.state_dict()
    elif arch == ARCH_CLIP:
        from transformers import CLIPModel
        hf_model = CLIPModel.from_pretrained(args.model)
        state_dict = hf_model.state_dict()
    elif arch == ARCH_SMOLVLM:
        try:
            from transformers import AutoModelForVision2Seq
            hf_model = AutoModelForVision2Seq.from_pretrained(args.model)
        except Exception:
            hf_model = AutoModel.from_pretrained(args.model)
        state_dict = hf_model.state_dict()
    elif arch == ARCH_EMBEDDINGGEMMA:
        try:
            hf_model = AutoModel.from_pretrained(args.model)
        except Exception:
            hf_model = AutoModelForCausalLM.from_pretrained(args.model)
        state_dict = hf_model.state_dict()
    elif arch == ARCH_KOKORO:
        from huggingface_hub import hf_hub_download
        repo_id = "hexgrad/Kokoro-82M" if "kokoro" in args.model.lower() else args.model
        pth_file = hf_hub_download(repo_id=repo_id, filename="kokoro-v1_0.pth")
        raw_state = torch.load(pth_file, map_location="cpu", weights_only=True)

        flat = {}
        for mod_name, mod_dict in raw_state.items():
            for k, v in mod_dict.items():
                if k.startswith("module."):
                    k = k[7:]
                full_name = f"{mod_name}.{k}"
                if "albert_layer_groups.0.albert_layers.0." in full_name:
                    full_name = full_name.replace("albert_layer_groups.0.albert_layers.0.", "layer.")
                flat[full_name] = v

        # Fold weight_norm
        folded = {}
        weight_g_keys = [k for k in flat if k.endswith(".weight_g")]
        for g_key in weight_g_keys:
            base = g_key[:-len(".weight_g")]
            v_key = base + ".weight_v"
            g = flat.pop(g_key)
            v = flat.pop(v_key)
            dims = list(range(1, v.ndim))
            norm = torch.norm(v, p=2, dim=dims, keepdim=True).clamp(min=1e-12)
            folded[base + ".weight"] = g * (v / norm)
        flat.update(folded)

        # Load voice packs
        voice_names = ["af_bella", "af_sarah", "am_adam", "am_michael", "bf_emma", "bm_george"]
        for v_name in voice_names:
            try:
                v_path = hf_hub_download(repo_id=repo_id, filename=f"voices/{v_name}.pt")
                v_t = torch.load(v_path, map_location="cpu", weights_only=True)
                if v_t.ndim == 3 and v_t.shape[1] == 1:
                    v_t = v_t.squeeze(1)
                flat[f"voices.{v_name}"] = v_t
            except Exception as e:
                print(f"Warning: could not download voice {v_name}: {e}")

        state_dict = flat

    # Process Tensors in memory
    tensor_entries = []
    weight_data = bytearray()

    print(f"Processing {len(state_dict)} tensors in memory...")
    for name, tensor in state_dict.items():
        res = transform_and_quantize_tensor(name, tensor, arch, target_dtype)
        if res is None:
            continue
        name, raw_bytes, t_dtype, ndim, shape = res

        # 64-byte alignment
        offset = len(weight_data)
        pad = (64 - (offset % 64)) % 64
        if pad > 0:
            weight_data.extend(b'\x00' * pad)
            offset += pad

        weight_data.extend(raw_bytes)
        size_bytes = len(raw_bytes)

        tensor_entries.append({
            "name": name,
            "dtype": t_dtype,
            "ndim": ndim,
            "shape": shape,
            "offset": offset,
            "size_bytes": size_bytes
        })

    # Build Header and File Layout
    header_size = 112 # sizeof(miniai_file_header_t)
    vocab_offset = header_size
    vocab_size_bytes = len(vocab_bytes)

    mel_offset = vocab_offset + vocab_size_bytes
    mel_size_bytes = len(mel_bytes)

    # Tensor table offset (64-byte aligned)
    tensor_table_offset = align_to(mel_offset + mel_size_bytes, 64)
    num_tensors = len(tensor_entries)
    entry_size = 120 # sizeof(miniai_tensor_entry_t)
    table_size = num_tensors * entry_size

    weights_offset = align_to(tensor_table_offset + table_size, 64)
    weights_size_bytes = len(weight_data)

    print(f"Writing .miniai file: {args.output}")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "wb") as f:
        header_data = pack_header(
            arch=arch,
            weight_dtype=target_dtype,
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            intermediate_dim=intermediate_dim,
            num_decoder_layers=num_dec_layers,
            num_decoder_heads=num_dec_heads,
            layer_norm_eps=layer_norm_eps,
            vocab_offset=vocab_offset,
            vocab_size_bytes=vocab_size_bytes,
            mel_offset=mel_offset,
            mel_size_bytes=mel_size_bytes,
            tensor_table_offset=tensor_table_offset,
            num_tensors=num_tensors,
            weights_offset=weights_offset,
            weights_size_bytes=weights_size_bytes,
        )
        f.write(header_data)

        # Write vocab
        if vocab_bytes:
            f.write(vocab_bytes)

        # Write mel
        if mel_bytes:
            f.write(mel_bytes)

        # Align to tensor table
        pos = f.tell()
        if pos < tensor_table_offset:
            f.write(b'\x00' * (tensor_table_offset - pos))

        # Write tensor table
        for entry in tensor_entries:
            f.write(pack_tensor_entry(
                name=entry["name"],
                dtype=entry["dtype"],
                ndim=entry["ndim"],
                shape=entry["shape"],
                offset=entry["offset"],
                size_bytes=entry["size_bytes"],
            ))

        # Align to weights
        pos = f.tell()
        if pos < weights_offset:
            f.write(b'\x00' * (weights_offset - pos))

        # Write weights
        f.write(weight_data)

    file_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"Successfully converted model to {args.output} ({file_mb:.2f} MB)")

