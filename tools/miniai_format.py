"""
miniai (.miniai) Binary Container Specification, Constants, & Serialization.

Single source of truth for all tools (convert.py, inspect_model.py, diff_models.py,
gen_synthetic_models.py, verify.py) and external Python utilities.
"""

from __future__ import annotations
import os
import struct
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

# Format Magic & Container Constants
MINIAI_MAGIC = 0x4941494D  # "MIAI" little-endian
MINIAI_VERSION = 1
HEADER_FORMAT = "<IIIIiiiiiiiifQQQQQIQQ"
HEADER_SIZE = 112
TENSOR_ENTRY_SIZE = 120
BLOCK_SIZE = 32

# Architecture Enumerations (matching include/core/tensor.h & include/miniai/miniai.h)
ARCH_BERT = 0
ARCH_GPT2 = 1
ARCH_WHISPER = 2
ARCH_LLAMA = 3          # LLaMA / SmolLM2 / Qwen2 / Mistral (RoPE + GQA + SwiGLU + RMSNorm)
ARCH_YOLOS = 4          # YOLOS Vision Transformer (Object Detection)
ARCH_KOKORO = 5         # Kokoro-82M Text-to-Speech (StyleTTS 2 + ISTFTNet)
ARCH_VIT = 6            # Vision Transformer (ViT Image Classification)
ARCH_CLIP = 7           # TinyCLIP / CLIP (Vision-Language Zero-Shot & Multimodal Embeddings)
ARCH_SMOLVLM = 8        # SmolVLM / Idefics3 (Compact Vision-Language Model)
ARCH_MODERNBERT = 9     # ModernBERT (Bidirectional RoPE + GeGLU + Unpad/Sliding Attention)
ARCH_LAYA = 10          # Laya (ModernBERT Backbone + Calibrated System 1 Decision Head)
ARCH_EMBEDDINGGEMMA = 11  # EmbeddingGemma 2 (Multimodal Text, Vision & Audio MRL Embedding)
ARCH_QWEN3 = 12         # Qwen3 / Qwen3.5 (Hybrid Gated DeltaNet + GQA)
ARCH_LFM3 = 13          # Liquid AI LFM3 Tri-Hybrid (ShortConv + SWA + Global)
ARCH_LFM2_MOE = 14      # Liquid AI LFM2.5 MoE (ShortConv + GQA + Sparse MoE)
ARCH_NANBEIGE = 15      # Nanbeige 4.2 Looped Transformer (Decoupled Head Dim + GQA)
ARCH_LFM3_OMNI = 16     # Liquid AI LFM3-Omni (Omni-modal LLM + Vision + Audio)
ARCH_GEMMA4 = 17        # Gemma 4 (E2B/E4B Omni-modal: PLE + Shared KV + Sliding/Global RoPE + Vision + Audio)
ARCH_HUNYUAN = 18       # HunYuan Dense V1 / Hy-MT3 (LLaMA + QK-RMSNorm)

# Data Types (matching include/core/tensor.h)
DTYPE_F32 = 0
DTYPE_Q8_0 = 1
DTYPE_Q4_0 = 2
DTYPE_I32 = 3

# Canonical Architecture Human-Readable Names
ARCH_NAMES: Dict[int, str] = {
    ARCH_BERT: "BERT / MiniLM / DistilBERT",
    ARCH_GPT2: "GPT-2 Autoregressive",
    ARCH_WHISPER: "OpenAI Whisper (Audio Encoder-Decoder)",
    ARCH_LLAMA: "LLaMA / SmolLM2 / Qwen2 / Mistral",
    ARCH_YOLOS: "YOLOS Vision Transformer (Object Detection)",
    ARCH_KOKORO: "Kokoro-82M Text-to-Speech (StyleTTS 2)",
    ARCH_VIT: "ViT Vision Transformer (Image Classification)",
    ARCH_CLIP: "TinyCLIP / CLIP Vision-Language",
    ARCH_SMOLVLM: "SmolVLM / Idefics3 Compact VLM",
    ARCH_MODERNBERT: "ModernBERT (Bidirectional RoPE + GeGLU)",
    ARCH_LAYA: "Laya Decision Model (ModernBERT Backbone + Decision Head)",
    ARCH_EMBEDDINGGEMMA: "EmbeddingGemma-2 (Multimodal Text, Vision & Audio MRL Embedding)",
    ARCH_QWEN3: "Qwen3 / Qwen3.5 (Gated DeltaNet + GQA Hybrid)",
    ARCH_LFM3: "Liquid AI LFM3 Tri-Hybrid (ShortConv + SWA + Global)",
    ARCH_LFM2_MOE: "Liquid AI LFM2.5 MoE (ShortConv + GQA + Sparse MoE)",
    ARCH_NANBEIGE: "Nanbeige 4.2 Looped Transformer (Decoupled Head Dim + GQA)",
    ARCH_LFM3_OMNI: "Liquid AI LFM3-Omni (Omni-modal LLM + Vision + Audio)",
    ARCH_GEMMA4: "Gemma 4 (Omni-modal LLM + PLE + Shared KV + Vision + Audio)",
    ARCH_HUNYUAN: "HunYuan Dense V1 / Hy-MT3 (LLaMA + QK-RMSNorm)",
}

# Canonical Architecture Short Identifiers (for CLI subcommands & verify script)
ARCH_SHORT_NAMES: Dict[int, str] = {
    ARCH_BERT: "bert",
    ARCH_GPT2: "gpt2",
    ARCH_WHISPER: "whisper",
    ARCH_LLAMA: "llama",
    ARCH_YOLOS: "yolos",
    ARCH_KOKORO: "kokoro",
    ARCH_VIT: "vit",
    ARCH_CLIP: "clip",
    ARCH_SMOLVLM: "smolvlm",
    ARCH_MODERNBERT: "modernbert",
    ARCH_LAYA: "laya",
    ARCH_EMBEDDINGGEMMA: "embeddinggemma",
    ARCH_QWEN3: "qwen3",
    ARCH_LFM3: "lfm3",
    ARCH_LFM2_MOE: "lfm2_moe",
    ARCH_NANBEIGE: "nanbeige",
    ARCH_LFM3_OMNI: "lfm3_omni",
    ARCH_GEMMA4: "gemma4",
    ARCH_HUNYUAN: "hunyuan",
}

# Inverted mapping: name/short_name -> arch ID
ARCH_BY_NAME: Dict[str, int] = {
    name.lower(): arch_id for arch_id, name in ARCH_SHORT_NAMES.items()
}

# Canonical Data Type Names
DTYPE_NAMES: Dict[int, str] = {
    DTYPE_F32: "F32",
    DTYPE_Q8_0: "Q8_0",
    DTYPE_Q4_0: "Q4_0",
    DTYPE_I32: "I32",
}

DTYPE_BY_NAME: Dict[str, int] = {
    name.lower(): dtype_id for dtype_id, name in DTYPE_NAMES.items()
}


def align_to(offset: int, alignment: int = 64) -> int:
    """Align byte offset up to the nearest multiple of alignment."""
    pad = (alignment - (offset % alignment)) % alignment
    return offset + pad


def padding_needed(offset: int, alignment: int = 64) -> int:
    """Calculate number of padding bytes required to reach the next alignment boundary."""
    return (alignment - (offset % alignment)) % alignment


def pack_header(
    arch: int,
    weight_dtype: int,
    vocab_size: int,
    max_seq_len: int,
    hidden_dim: int,
    num_layers: int,
    num_heads: int,
    intermediate_dim: int,
    num_decoder_layers: int,
    num_decoder_heads: int,
    layer_norm_eps: float,
    vocab_offset: int,
    vocab_size_bytes: int,
    mel_offset: int,
    mel_size_bytes: int,
    tensor_table_offset: int,
    num_tensors: int,
    weights_offset: int,
    weights_size_bytes: int,
    version: int = MINIAI_VERSION,
    magic: int = MINIAI_MAGIC,
) -> bytes:
    """Pack .miniai 112-byte container header matching miniai_file_header_t."""
    return struct.pack(
        HEADER_FORMAT,
        magic,
        version,
        arch,
        weight_dtype,
        vocab_size,
        max_seq_len,
        hidden_dim,
        num_layers,
        num_heads,
        intermediate_dim,
        num_decoder_layers,
        num_decoder_heads,
        layer_norm_eps,
        vocab_offset,
        vocab_size_bytes,
        mel_offset,
        mel_size_bytes,
        tensor_table_offset,
        num_tensors,
        weights_offset,
        weights_size_bytes,
    )


def unpack_header(data: bytes) -> Dict[str, Any]:
    """Unpack raw 112 header bytes into a dictionary with verified magic and metadata."""
    if len(data) < HEADER_SIZE:
        raise ValueError(
            f"Header data truncated ({len(data)} bytes, expected {HEADER_SIZE} bytes)"
        )

    fields = struct.unpack(HEADER_FORMAT, data[:HEADER_SIZE])
    (
        magic,
        version,
        arch,
        weight_dtype,
        vocab_size,
        max_seq_len,
        hidden_dim,
        num_layers,
        num_heads,
        intermediate_dim,
        num_decoder_layers,
        num_decoder_heads,
        layer_norm_eps,
        vocab_offset,
        vocab_size_bytes,
        mel_offset,
        mel_size_bytes,
        tensor_table_offset,
        num_tensors,
        weights_offset,
        weights_size_bytes,
    ) = fields

    if magic != MINIAI_MAGIC:
        raise ValueError(
            f"Invalid magic 0x{magic:08X} (expected 0x{MINIAI_MAGIC:08X} 'MIAI'). Not a .miniai model!"
        )

    return {
        "magic": hex(magic),
        "magic_int": magic,
        "version": version,
        "arch": arch,
        "arch_name": ARCH_NAMES.get(arch, f"Unknown ({arch})"),
        "arch_short": ARCH_SHORT_NAMES.get(arch, f"unknown_{arch}"),
        "weight_dtype": weight_dtype,
        "weight_dtype_name": DTYPE_NAMES.get(weight_dtype, f"Unknown ({weight_dtype})"),
        "vocab_size": vocab_size,
        "max_seq_len": max_seq_len,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "intermediate_dim": intermediate_dim,
        "num_decoder_layers": num_decoder_layers,
        "num_decoder_heads": num_decoder_heads,
        "layer_norm_eps": layer_norm_eps,
        "vocab_offset": vocab_offset,
        "vocab_size_bytes": vocab_size_bytes,
        "mel_offset": mel_offset,
        "mel_size_bytes": mel_size_bytes,
        "tensor_table_offset": tensor_table_offset,
        "num_tensors": num_tensors,
        "weights_offset": weights_offset,
        "weights_size_bytes": weights_size_bytes,
    }


def read_header(f_or_path: Union[str, bytes, os.PathLike, BinaryIO]) -> Optional[Dict[str, Any]]:
    """Read and unpack header from an open file or file path."""
    close_file = False
    if isinstance(f_or_path, (str, bytes, os.PathLike)):
        if not os.path.isfile(f_or_path):
            return None
        f = open(f_or_path, "rb")
        close_file = True
    else:
        f = f_or_path

    try:
        f.seek(0)
        data = f.read(HEADER_SIZE)
        if len(data) < HEADER_SIZE:
            return None
        return unpack_header(data)
    except Exception:
        return None
    finally:
        if close_file:
            f.close()


def pack_tensor_entry(
    name: str,
    dtype: int,
    ndim: int,
    shape: Union[List[int], Tuple[int, ...]],
    offset: int,
    size_bytes: int,
) -> bytes:
    """Pack a single 120-byte miniai_tensor_entry_t descriptor."""
    name_bytes = name.encode("utf-8")[:63].ljust(64, b"\x00")
    shape_padded = list(shape) + [0] * (4 - len(shape))
    return (
        name_bytes
        + struct.pack("<II", dtype, ndim)
        + struct.pack("<qqqq", *shape_padded[:4])
        + struct.pack("<QQ", offset, size_bytes)
    )


def unpack_tensor_entry(data: bytes, index: int = 0) -> Dict[str, Any]:
    """Unpack a single 120-byte miniai_tensor_entry_t descriptor."""
    if len(data) < TENSOR_ENTRY_SIZE:
        raise ValueError(
            f"Tensor entry buffer truncated: expected {TENSOR_ENTRY_SIZE} bytes, got {len(data)}"
        )

    name = data[:64].split(b"\x00")[0].decode("utf-8", errors="replace")
    dtype, ndim = struct.unpack("<II", data[64:72])
    raw_shape = list(struct.unpack("<qqqq", data[72:104]))
    shape = raw_shape[:ndim]
    offset, size_bytes = struct.unpack("<QQ", data[104:120])

    num_elements = 1
    for s in shape:
        num_elements *= s

    return {
        "index": index,
        "name": name,
        "dtype": dtype,
        "dtype_name": DTYPE_NAMES.get(dtype, f"UNK({dtype})"),
        "ndim": ndim,
        "shape": shape,
        "num_elements": num_elements,
        "offset": offset,
        "size_bytes": size_bytes,
    }


def read_tensor_table(
    f_or_path: Union[str, bytes, os.PathLike, BinaryIO],
    header: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Read all tensor descriptors from a .miniai file or stream."""
    close_file = False
    if isinstance(f_or_path, (str, bytes, os.PathLike)):
        f = open(f_or_path, "rb")
        close_file = True
    else:
        f = f_or_path

    try:
        if header is None:
            header = read_header(f)
            if header is None:
                raise ValueError("Failed to read header from model file")

        t_offset = header["tensor_table_offset"]
        num_t = header["num_tensors"]
        f.seek(t_offset)
        tensors: List[Dict[str, Any]] = []
        for i in range(num_t):
            raw = f.read(TENSOR_ENTRY_SIZE)
            if len(raw) < TENSOR_ENTRY_SIZE:
                break
            tensors.append(unpack_tensor_entry(raw, index=i))
        return tensors
    finally:
        if close_file:
            f.close()
