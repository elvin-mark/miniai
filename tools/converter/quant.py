"""Block quantization (Q8_0, Q4_0) and tensor transform helpers."""

import numpy as np
import torch

from converter.naming import normalize_tensor_name
from miniai_format import (
    ARCH_CLIP,
    ARCH_EMBEDDINGGEMMA,
    ARCH_GEMMA4,
    ARCH_GPT2,
    ARCH_KOKORO,
    ARCH_LFM2_MOE,
    ARCH_LFM3,
    ARCH_LFM3_OMNI,
    ARCH_LLAMA,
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
)


def quantize_q8_0(weight_arr: np.ndarray) -> bytes:
    """Quantize 1D or 2D float32 array to Q8_0 blocks of 32."""
    flat = weight_arr.astype(np.float32).flatten()
    n = flat.size
    pad = (BLOCK_SIZE - (n % BLOCK_SIZE)) % BLOCK_SIZE
    if pad > 0:
        flat = np.pad(flat, (0, pad))
    
    num_blocks = flat.size // BLOCK_SIZE
    blocks = flat.reshape(num_blocks, BLOCK_SIZE)
    
    # Compute scale per block
    max_vals = np.max(np.abs(blocks), axis=1)
    scales = max_vals / 127.0
    scales = np.where(scales == 0, 1.0, scales).astype(np.float32)
    
    # Quantize
    quants = np.round(blocks / scales[:, None]).clip(-128, 127).astype(np.int8)
    
    # Interleave scale (4 bytes float32) + 32 bytes int8 (vectorized via packed structured array)
    out = np.empty(num_blocks, dtype=np.dtype([('d', '<f4'), ('qs', 'i1', (BLOCK_SIZE,))]))
    out['d'] = scales
    out['qs'] = quants
    return out.tobytes()


def quantize_q4_0(weight_arr: np.ndarray) -> bytes:
    """Quantize float32 array to Q4_0 blocks of 32."""
    flat = weight_arr.astype(np.float32).flatten()
    n = flat.size
    pad = (BLOCK_SIZE - (n % BLOCK_SIZE)) % BLOCK_SIZE
    if pad > 0:
        flat = np.pad(flat, (0, pad))
    
    num_blocks = flat.size // BLOCK_SIZE
    blocks = flat.reshape(num_blocks, BLOCK_SIZE)
    
    max_vals = np.max(np.abs(blocks), axis=1)
    scales = (max_vals / -8.0).astype(np.float32)
    with np.errstate(divide='ignore'):  # all-zero blocks are masked to 0.0 below
        inv_scales = np.where(scales == 0, 0.0, 1.0 / scales).astype(np.float32)
    
    # Vectorized quantization: element i goes in the low nibble, element i + 16 in the high nibble
    q = np.clip(np.round(blocks * inv_scales[:, None]) + 8, 0, 15).astype(np.uint8)
    half = BLOCK_SIZE // 2
    nibbles = q[:, :half] | (q[:, half:] << 4)

    # Interleave scale (4 bytes float32) + 16 bytes of packed nibbles
    out = np.empty(num_blocks, dtype=np.dtype([('d', '<f4'), ('qs', 'u1', (half,))]))
    out['d'] = scales
    out['qs'] = nibbles
    return out.tobytes()


def transform_and_quantize_tensor(name: str, tensor, arch: int, target_dtype: int):
    """
    Transforms tensor name, shape, and applies quantization according to architecture rules.
    Returns: (transformed_name, raw_bytes, tensor_dtype, ndim, shape) or None if skipped.
    """
    name = normalize_tensor_name(name, arch)
    if name is None:
        return None

    if isinstance(tensor, np.ndarray):
        arr = tensor.astype(np.float32)
    elif hasattr(tensor, "detach"):
        arr = tensor.detach().to(torch.float32).cpu().numpy()
    else:
        arr = np.array(tensor, dtype=np.float32)

    # Transpose GPT-2 Conv1D weights from (in_features, out_features) to (out_features, in_features)
    if arch == ARCH_GPT2 and ("c_attn.weight" in name or "c_fc.weight" in name or "c_proj.weight" in name):
        arr = np.ascontiguousarray(arr.T)

    # Reshape YOLOS/ViT patch embeddings projection weight to 2D [192, 768]
    if arch in [ARCH_YOLOS, ARCH_VIT] and "patch_embeddings.projection.weight" in name:
        arr = np.ascontiguousarray(arr.reshape(arr.shape[0], -1))
    if arch in [ARCH_CLIP, ARCH_SMOLVLM] and "patch_embedding.weight" in name:
        arr = np.ascontiguousarray(arr.reshape(arr.shape[0], -1))

    # Flatten scalar logit_scale to 1D [1]
    if arr.ndim == 0:
        arr = np.ascontiguousarray(arr.reshape(1))

    # Squeeze 3D YOLOS/ViT embeddings [1, S, D] -> [S, D]
    if arch in [ARCH_YOLOS, ARCH_VIT] and name in [
        "vit.embeddings.cls_token",
        "vit.embeddings.detection_tokens",
        "vit.embeddings.position_embeddings"
    ]:
        arr = np.ascontiguousarray(arr.squeeze(0))

    # Squeeze 3D short-conv weights [H, 1, 7] -> [H, 7] for LFM3, [H, 1, 3] -> [H, 3] for LFM2.5
    if arch in [ARCH_LFM3, ARCH_LFM2_MOE, ARCH_LFM3_OMNI] and "conv.conv.weight" in name and arr.ndim == 3:
        arr = np.ascontiguousarray(arr.squeeze(1))
    if arch == ARCH_LFM3_OMNI and "spatial_conv.weight" in name and arr.ndim == 4:
        arr = np.ascontiguousarray(arr.reshape(arr.shape[0], -1))
    if arch == ARCH_LFM3_OMNI:
        if "downsample.conv_" in name and "weight" in name and arr.ndim == 4:
            arr = np.ascontiguousarray(arr.reshape(arr.shape[0], -1))
        elif ("lin_mid.weight" in name or "lin_end.weight" in name) and arr.ndim == 4:
            arr = np.ascontiguousarray(arr.squeeze(-1).squeeze(-1))
        elif "lin_out.weight" in name and arr.ndim == 3:
            arr = np.ascontiguousarray(arr.squeeze(-1))

    # Decide whether to quantize this tensor
    # Rule: Only quantize 2D weight matrices of size >= 256. Keep biases, 1D layer norms, and small tables in FP32!
    is_small_table = (
        "cls_token" in name or "detection_tokens" in name or "position_embeddings" in name or
        "position_embedding" in name or "class_embedding" in name or "logit_scale" in name or
        "type_emb.weight" in name or "temperature" in name or "act_head" in name or
        ("layers.2.weight" in name and arr.shape[0] < 32)
    )
    is_kokoro_skip = (arch == ARCH_KOKORO) and (
        "voices." in name or arr.ndim != 2 or arr.shape[1] % BLOCK_SIZE != 0 or
        "embedding" in name or "duration_proj" in name or "norm" in name or "fc" in name or
        "linear_layer" in name or "lstm" in name or "shared" in name
    )
    do_quant = (
        (target_dtype != DTYPE_F32) and (arr.ndim == 2) and (arr.shape[1] % BLOCK_SIZE == 0) and
        ("bias" not in name) and ("LayerNorm" not in name) and ("layer_norm" not in name) and
        ("ln_" not in name) and not is_small_table and not is_kokoro_skip
    )

    if do_quant:
        if target_dtype == DTYPE_Q8_0:
            raw_bytes = quantize_q8_0(arr)
            t_dtype = DTYPE_Q8_0
        else:
            raw_bytes = quantize_q4_0(arr)
            t_dtype = DTYPE_Q4_0
    else:
        raw_bytes = arr.tobytes()
        t_dtype = DTYPE_F32

    shape = [1, 1, 1, 1]
    for i, s in enumerate(arr.shape[:4]):
        shape[i] = s

    return name, raw_bytes, t_dtype, arr.ndim, shape

