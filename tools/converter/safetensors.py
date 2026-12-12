"""Safetensors shard discovery and low-memory out-of-core streaming conversion."""

import gc
import json
import os
import struct

import numpy as np
import torch

from converter.naming import normalize_tensor_name
from converter.quant import quantize_q4_0, quantize_q8_0, transform_and_quantize_tensor
from miniai_format import (
    ARCH_GEMMA4,
    ARCH_GPT2,
    ARCH_HUNYUAN,
    ARCH_KOKORO,
    ARCH_LFM2_MOE,
    ARCH_LFM3,
    ARCH_LFM3_OMNI,
    ARCH_LLAMA,
    ARCH_NANBEIGE,
    ARCH_QWEN3,
    BLOCK_SIZE,
    DTYPE_F32,
    DTYPE_Q4_0,
    DTYPE_Q8_0,
    MINIAI_MAGIC,
    MINIAI_VERSION,
    align_to,
    pack_header,
    pack_tensor_entry,
)


def resolve_safetensors_weight_map(model_path: str):
    """
    Resolves tensor name -> shard mapping for local directories or Hugging Face repos.
    Returns: (weight_map, shard_loader_fn)
    """
    # 1. Local path
    if os.path.isdir(model_path):
        idx_file = os.path.join(model_path, "model.safetensors.index.json")
        if os.path.isfile(idx_file):
            with open(idx_file, "r", encoding="utf-8") as f:
                idx = json.load(f)
            weight_map = dict(idx.get("weight_map", {}))
            codec_file = os.path.join(model_path, "audio_tokenizer", "model.safetensors")
            if os.path.isfile(codec_file):
                from safetensors import safe_open
                with safe_open(codec_file, framework="pt", device="cpu") as sf_c:
                    for ck in sf_c.keys():
                        weight_map[f"codec.{ck}"] = "audio_tokenizer/model.safetensors"
            return weight_map, lambda s: os.path.join(model_path, s)

        single_file = os.path.join(model_path, "model.safetensors")
        if os.path.isfile(single_file):
            from safetensors import safe_open
            with safe_open(single_file, framework="pt", device="cpu") as sf:
                keys = list(sf.keys())
            weight_map = {k: "model.safetensors" for k in keys}
            codec_file = os.path.join(model_path, "audio_tokenizer", "model.safetensors")
            if os.path.isfile(codec_file):
                with safe_open(codec_file, framework="pt", device="cpu") as sf_c:
                    for ck in sf_c.keys():
                        weight_map[f"codec.{ck}"] = "audio_tokenizer/model.safetensors"
            return weight_map, lambda s: os.path.join(model_path, s)

        import glob
        st_files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
        if st_files:
            from safetensors import safe_open
            weight_map = {}
            for sf_path in st_files:
                base = os.path.basename(sf_path)
                with safe_open(sf_path, framework="pt", device="cpu") as sf:
                    for k in sf.keys():
                        weight_map[k] = base
            return weight_map, lambda s: os.path.join(model_path, s)

    # 2. Hugging Face Hub (on-demand download per shard)
    from huggingface_hub import hf_hub_download
    try:
        idx_file = hf_hub_download(repo_id=model_path, filename="model.safetensors.index.json")
        with open(idx_file, "r", encoding="utf-8") as f:
            idx = json.load(f)
        weight_map = dict(idx.get("weight_map", {}))
        file_map = {}
        try:
            codec_file = hf_hub_download(repo_id=model_path, filename="audio_tokenizer/model.safetensors")
            from safetensors import safe_open
            with safe_open(codec_file, framework="pt", device="cpu") as sf_c:
                for ck in sf_c.keys():
                    weight_map[f"codec.{ck}"] = "audio_tokenizer/model.safetensors"
            file_map["audio_tokenizer/model.safetensors"] = codec_file
        except Exception:
            pass
        return weight_map, lambda s: file_map.get(s, hf_hub_download(repo_id=model_path, filename=s))
    except Exception:
        pass

    try:
        single_file = hf_hub_download(repo_id=model_path, filename="model.safetensors")
        from safetensors import safe_open
        with safe_open(single_file, framework="pt", device="cpu") as sf:
            keys = list(sf.keys())
        weight_map = {k: "model.safetensors" for k in keys}
        file_map = {"model.safetensors": single_file}
        try:
            codec_file = hf_hub_download(repo_id=model_path, filename="audio_tokenizer/model.safetensors")
            with safe_open(codec_file, framework="pt", device="cpu") as sf_c:
                for ck in sf_c.keys():
                    weight_map[f"codec.{ck}"] = "audio_tokenizer/model.safetensors"
            file_map["audio_tokenizer/model.safetensors"] = codec_file
        except Exception:
            pass
        return weight_map, lambda s: file_map.get(s, hf_hub_download(repo_id=model_path, filename=s))
    except Exception as e:
        raise RuntimeError(f"Could not locate safetensors for model '{model_path}': {e}")


def convert_low_memory(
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
):
    """
    Performs out-of-core streaming quantization tensor-by-tensor from safetensors directly to disk.
    Large 2D matrices (e.g. embed_tokens.weight) are sliced in row chunks so peak RAM remains < 500 MB.
    """
    weight_map, shard_loader = resolve_safetensors_weight_map(args.model)
    valid_keys = [
        k for k in weight_map
        if not (arch == ARCH_QWEN3 and (k.startswith("model.visual.") or k.startswith("mtp.")))
    ]

    has_lm_head = any("lm_head" in k for k in valid_keys)
    tie_needed = (arch in [ARCH_LLAMA, ARCH_QWEN3, ARCH_LFM3, ARCH_LFM2_MOE, ARCH_NANBEIGE, ARCH_GPT2, ARCH_LFM3_OMNI, ARCH_GEMMA4, ARCH_HUNYUAN]) and not has_lm_head
    extra_meta = 8 if arch == ARCH_GEMMA4 else 0
    num_tensors_est = len(valid_keys) + (1 if tie_needed else 0) + extra_meta

    header_size = 112 # sizeof(miniai_file_header_t)
    vocab_offset = header_size
    vocab_size_bytes = len(vocab_bytes)

    mel_offset = vocab_offset + vocab_size_bytes
    mel_size_bytes = len(mel_bytes)

    # Tensor table offset (64-byte aligned)
    cur = mel_offset + mel_size_bytes
    pad = (64 - (cur % 64)) % 64
    tensor_table_offset = cur + pad
    entry_size = 120 # sizeof(miniai_tensor_entry_t)
    table_size = num_tensors_est * entry_size

    cur = tensor_table_offset + table_size
    pad = (64 - (cur % 64)) % 64
    weights_offset = cur + pad

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    print(f"Opening output {args.output} for low-memory streaming quantization...")
    print(f"Layout: Vocab@{vocab_offset}, Table@{tensor_table_offset} (~{num_tensors_est} entries), Weights@{weights_offset}")

    shards_to_keys = {}
    for k in valid_keys:
        shard = weight_map[k]
        shards_to_keys.setdefault(shard, []).append(k)

    tensor_entries = []
    embed_tokens_entry = None
    current_weight_bytes = 0

    from safetensors import safe_open
    total_keys = len(valid_keys)
    processed = 0
    CHUNK_ROWS = 2048

    with open(args.output, "wb") as f_out:
        # Seek directly to weights start offset
        f_out.seek(weights_offset)

        shard_names = sorted(shards_to_keys.keys())
        for shard_idx, shard_name in enumerate(shard_names):
            keys = shards_to_keys[shard_name]
            shard_path = shard_loader(shard_name)
            print(f"Processing shard [{shard_idx + 1}/{len(shard_names)}]: {shard_name} ({len(keys)} tensors)")

            with safe_open(shard_path, framework="pt", device="cpu") as sf:
                for k in keys:
                    orig_k = k[6:] if k.startswith("codec.") else k
                    slice_obj = sf.get_slice(orig_k)
                    shape = slice_obj.get_shape()

                    norm_name = normalize_tensor_name(k, arch)
                    if norm_name is None:
                        continue

                    # Decide quantization rules
                    is_small_table = (
                        "cls_token" in norm_name or "detection_tokens" in norm_name or "position_embeddings" in norm_name or
                        "position_embedding" in norm_name or "class_embedding" in norm_name or "logit_scale" in norm_name or
                        "type_emb.weight" in norm_name or "temperature" in norm_name or "act_head" in norm_name or
                        ("layers.2.weight" in norm_name and len(shape) >= 1 and shape[0] < 32)
                    )
                    is_kokoro_skip = (arch == ARCH_KOKORO) and (
                        "voices." in norm_name or len(shape) != 2 or shape[1] % BLOCK_SIZE != 0 or
                        "embedding" in norm_name or "duration_proj" in norm_name or "norm" in norm_name or "fc" in norm_name or
                        "linear_layer" in norm_name or "lstm" in norm_name or "shared" in norm_name
                    )
                    do_quant = (
                        (target_dtype != DTYPE_F32) and (len(shape) == 2) and (shape[1] % BLOCK_SIZE == 0) and
                        ("bias" not in norm_name) and ("LayerNorm" not in norm_name) and ("layer_norm" not in norm_name) and
                        ("ln_" not in norm_name) and not is_small_table and not is_kokoro_skip
                    )

                    offset = current_weight_bytes
                    pad = (64 - (offset % 64)) % 64
                    if pad > 0:
                        f_out.write(b'\x00' * pad)
                        offset += pad
                        current_weight_bytes += pad

                    # Chunked row streaming for giant 2D matrices (e.g. embed_tokens.weight > 2048 rows)
                    # Prevents multi-gigabyte memory spikes on large vocabularies.
                    # Exclude GPT-2 Conv1D weights which require transposition in transform_and_quantize_tensor().
                    is_gpt2_conv1d = (
                        arch == ARCH_GPT2
                        and any(k.endswith(s) for s in (".c_attn.weight", ".c_fc.weight", ".c_proj.weight", "c_attn.weight", "c_fc.weight", "c_proj.weight"))
                    )
                    if do_quant and not is_gpt2_conv1d and len(shape) == 2 and shape[0] > CHUNK_ROWS:
                        total_rows = shape[0]
                        tensor_bytes = 0
                        t_dtype = target_dtype
                        for start in range(0, total_rows, CHUNK_ROWS):
                            end = min(start + CHUNK_ROWS, total_rows)
                            chunk_tensor = slice_obj[start:end]
                            chunk_arr = chunk_tensor.detach().to(torch.float32).cpu().numpy()
                            del chunk_tensor
                            if target_dtype == DTYPE_Q8_0:
                                chunk_bytes = quantize_q8_0(chunk_arr)
                            else:
                                chunk_bytes = quantize_q4_0(chunk_arr)
                            del chunk_arr
                            f_out.write(chunk_bytes)
                            tensor_bytes += len(chunk_bytes)
                            del chunk_bytes

                        current_weight_bytes += tensor_bytes
                        entry_shape = [shape[0], shape[1], 1, 1]
                        ndim = 2
                    else:
                        raw_tensor = sf.get_tensor(orig_k)
                        res = transform_and_quantize_tensor(k, raw_tensor, arch, target_dtype)
                        del raw_tensor
                        if res is None:
                            continue
                        norm_name, raw_bytes, t_dtype, ndim, entry_shape = res

                        f_out.write(raw_bytes)
                        tensor_bytes = len(raw_bytes)
                        current_weight_bytes += tensor_bytes
                        del raw_bytes

                    entry = {
                        "name": norm_name,
                        "dtype": t_dtype,
                        "ndim": ndim,
                        "shape": entry_shape,
                        "offset": offset,
                        "size_bytes": tensor_bytes
                    }
                    tensor_entries.append(entry)

                    if norm_name in ["model.embed_tokens.weight", "embed_tokens.weight", "model.language_model.embed_tokens.weight", "language_model.embed_tokens.weight", "transformer.wte.weight", "wte.weight"]:
                        embed_tokens_entry = entry

                    processed += 1
                    if processed % 50 == 0 or processed == total_keys:
                        print(f"  [{processed}/{total_keys}] Streamed {norm_name} -> offset {offset} ({entry['size_bytes'] / (1024*1024):.2f} MB)")
                        f_out.flush()
                        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                            try:
                                os.posix_fadvise(f_out.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                            except Exception:
                                pass
                        gc.collect()

            # Evict file system cache pages after each shard completes
            del sf
            f_out.flush()
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(f_out.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except Exception:
                    pass
            gc.collect()

        if tie_needed and embed_tokens_entry is not None:
            tensor_entries.append({
                "name": "lm_head.weight",
                "dtype": embed_tokens_entry["dtype"],
                "ndim": embed_tokens_entry["ndim"],
                "shape": embed_tokens_entry["shape"],
                "offset": embed_tokens_entry["offset"],
                "size_bytes": embed_tokens_entry["size_bytes"]
            })
            print(f"  Added tied lm_head.weight pointing to {embed_tokens_entry['name']} offset {embed_tokens_entry['offset']}")

        if arch == ARCH_GEMMA4:
            from transformers import AutoConfig
            g4_cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
            tcfg = getattr(g4_cfg, "text_config", g4_cfg)
            rp = getattr(tcfg, "rope_parameters", {}) or {}
            fa_rp = rp.get("full_attention", {}) if isinstance(rp, dict) else {}
            sa_rp = rp.get("sliding_attention", {}) if isinstance(rp, dict) else {}
            meta_tensors = []
            lt = getattr(tcfg, "layer_types", None)
            if lt:
                meta_tensors.append(("gemma4.layer_types", [len(lt)], np.array([0.0 if x == "sliding_attention" else 1.0 for x in lt], dtype=np.float32)))
            meta_tensors.append(("gemma4.sliding_window", [1], np.array([float(getattr(tcfg, "sliding_window", 512))], dtype=np.float32)))
            meta_tensors.append(("gemma4.final_logit_softcapping", [1], np.array([float(getattr(tcfg, "final_logit_softcapping", 30.0) or 0.0)], dtype=np.float32)))
            meta_tensors.append(("gemma4.partial_rotary_factor", [1], np.array([float(fa_rp.get("partial_rotary_factor", 0.25))], dtype=np.float32)))
            meta_tensors.append(("gemma4.full_rope_theta", [1], np.array([float(fa_rp.get("rope_theta", 1000000.0))], dtype=np.float32)))
            meta_tensors.append(("gemma4.sliding_rope_theta", [1], np.array([float(sa_rp.get("rope_theta", 10000.0))], dtype=np.float32)))
            meta_tensors.append(("gemma4.num_kv_shared_layers", [1], np.array([float(getattr(tcfg, "num_kv_shared_layers", 0) or 0)], dtype=np.float32)))
            for m_name, m_shape, m_arr in meta_tensors:
                pad = (64 - (current_weight_bytes % 64)) % 64
                if pad > 0:
                    f_out.write(b"\x00" * pad)
                    current_weight_bytes += pad
                offset = current_weight_bytes
                raw_bytes = np.ascontiguousarray(m_arr).tobytes()
                f_out.write(raw_bytes)
                current_weight_bytes += len(raw_bytes)
                tensor_entries.append({
                    "name": m_name,
                    "dtype": DTYPE_F32,
                    "ndim": 1,
                    "shape": m_shape,
                    "offset": offset,
                    "size_bytes": len(raw_bytes)
                })

        weights_size_bytes = current_weight_bytes
        num_tensors = len(tensor_entries)
        if tensor_table_offset + num_tensors * entry_size > weights_offset:
            raise RuntimeError(
                f"Tensor table overflow: {num_tensors} entries ({num_tensors * entry_size} bytes) "
                f"exceed reserved space ({weights_offset - tensor_table_offset} bytes)"
            )

        # Seek back to beginning and write header, vocab, mel, and tensor table
        f_out.seek(0)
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
        f_out.write(header_data)

        if vocab_bytes:
            f_out.write(vocab_bytes)
        if mel_bytes:
            f_out.write(mel_bytes)

        f_out.seek(tensor_table_offset)
        for entry in tensor_entries:
            f_out.write(pack_tensor_entry(
                name=entry["name"],
                dtype=entry["dtype"],
                ndim=entry["ndim"],
                shape=entry["shape"],
                offset=entry["offset"],
                size_bytes=entry["size_bytes"],
            ))

    file_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"Successfully converted model (streaming low-mem) to {args.output} ({file_mb:.2f} MB)")

