"""Multimodal architecture synthetic generators (SmolVLM, EmbeddingGemma, LFM3-Omni, Gemma 4)."""

import math
import random
import struct

from miniai_format import (
    ARCH_SMOLVLM,
    ARCH_EMBEDDINGGEMMA,
    ARCH_LFM3_OMNI,
    ARCH_GEMMA4,
    DTYPE_F32,
)
from synthetic.writer import float_bytes, q4_0_bytes, q8_0_bytes, write_miniai_binary


def gen_synthetic_smolvlm(filepath):
    """Generate synthetic SmolVLM multimodal vision-language model."""
    random.seed(42)
    H = 64
    L = 1
    NH = 2
    I = 128
    V = 128

    vocab_words = ["<s>", "</s>", "<unk>", "<image>"]
    for c in range(32, 127):
        vocab_words.append(chr(c))
    while len(vocab_words) < V:
        vocab_words.append(f"v_{len(vocab_words)}")
    vocab_bytes = "\n".join(vocab_words).encode("utf-8") + b"\n#MERGES\n"

    tensors = []
    # Vision encoder
    tensors.append(("vision_model.embeddings.patch_embedding.weight", [H, 768], float_bytes(H * 768)))
    tensors.append(("vision_model.embeddings.patch_embedding.bias", [H], float_bytes(H, val=0.0)))
    tensors.append(("vision_model.embeddings.position_embedding.weight", [1024, H], float_bytes(1024 * H)))

    for l in range(L):
        tensors.append((f"vision_model.encoder.layers.{l}.layer_norm1.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"vision_model.encoder.layers.{l}.layer_norm1.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"vision_model.encoder.layers.{l}.self_attn.q_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"vision_model.encoder.layers.{l}.self_attn.q_proj.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"vision_model.encoder.layers.{l}.self_attn.k_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"vision_model.encoder.layers.{l}.self_attn.k_proj.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"vision_model.encoder.layers.{l}.self_attn.v_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"vision_model.encoder.layers.{l}.self_attn.v_proj.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"vision_model.encoder.layers.{l}.self_attn.out_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"vision_model.encoder.layers.{l}.self_attn.out_proj.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"vision_model.encoder.layers.{l}.layer_norm2.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"vision_model.encoder.layers.{l}.layer_norm2.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"vision_model.encoder.layers.{l}.mlp.fc1.weight", [I, H], float_bytes(I * H)))
        tensors.append((f"vision_model.encoder.layers.{l}.mlp.fc1.bias", [I], float_bytes(I, val=0.0)))
        tensors.append((f"vision_model.encoder.layers.{l}.mlp.fc2.weight", [H, I], float_bytes(H * I)))
        tensors.append((f"vision_model.encoder.layers.{l}.mlp.fc2.bias", [H], float_bytes(H, val=0.0)))

    tensors.append(("vision_model.post_layernorm.weight", [H], float_bytes(H, val=1.0)))
    tensors.append(("vision_model.post_layernorm.bias", [H], float_bytes(H, val=0.0)))

    # Pixel-shuffle projector (4 * H -> H)
    tensors.append(("connector.modality_projection.proj.weight", [H, 4 * H], float_bytes(H * 4 * H)))
    tensors.append(("connector.modality_projection.proj.bias", [H], float_bytes(H, val=0.0)))

    # Language decoder
    tensors.append(("embed_tokens.weight", [V, H], float_bytes(V * H)))
    for l in range(L):
        tensors.append((f"layers.{l}.input_layernorm.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"layers.{l}.self_attn.q_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"layers.{l}.self_attn.k_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"layers.{l}.self_attn.v_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"layers.{l}.self_attn.o_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"layers.{l}.post_attention_layernorm.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"layers.{l}.mlp.gate_proj.weight", [I, H], float_bytes(I * H)))
        tensors.append((f"layers.{l}.mlp.up_proj.weight", [I, H], float_bytes(I * H)))
        tensors.append((f"layers.{l}.mlp.down_proj.weight", [H, I], float_bytes(H * I)))

    tensors.append(("norm.weight", [H], float_bytes(H, val=1.0)))
    tensors.append(("lm_head.weight", [V, H], float_bytes(V * H)))

    return write_miniai_binary(
        filepath=filepath,
        arch=ARCH_SMOLVLM,
        hidden_dim=H,
        num_layers=L,
        num_heads=NH,
        intermediate_dim=I,
        vocab_size=V,
        max_seq_len=512,
        num_dec_layers=10000, # rope_theta
        num_dec_heads=NH,
        vocab_bytes=vocab_bytes,
        tensors=tensors
    )


def gen_synthetic_embeddinggemma(filepath):
    """Generate synthetic EmbeddingGemma-2 multimodal embedding model."""
    random.seed(42)
    H = 64
    L = 2
    NH = 2
    I = 128
    V = 128
    S = 128
    D = 768

    vocab_words = ["<pad>", "<s>", "</s>", "<unk>"]
    for c in range(32, 127):
        vocab_words.append(chr(c))
    while len(vocab_words) < V:
        vocab_words.append(f"g_{len(vocab_words)}")
    vocab_bytes = "\n".join(vocab_words).encode("utf-8") + b"\n#MERGES\n"

    tensors = []
    # 1. Text Tower (Gemma-style transformer)
    tensors.append(("embed_tokens.weight", [V, H], float_bytes(V * H)))

    for l in range(L):
        tensors.append((f"layers.{l}.input_layernorm.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"layers.{l}.self_attn.q_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"layers.{l}.self_attn.k_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"layers.{l}.self_attn.v_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"layers.{l}.self_attn.o_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"layers.{l}.post_attention_layernorm.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"layers.{l}.mlp.gate_proj.weight", [I, H], float_bytes(I * H)))
        tensors.append((f"layers.{l}.mlp.up_proj.weight", [I, H], float_bytes(I * H)))
        tensors.append((f"layers.{l}.mlp.down_proj.weight", [H, I], float_bytes(H * I)))

    tensors.append(("norm.weight", [H], float_bytes(H, val=1.0)))
    tensors.append(("text_projection.weight", [D, H], float_bytes(D * H)))

    # 2. Vision Tower (Patch embedding + projection)
    patch_dim = 3 * 16 * 16  # 768
    tensors.append(("vision_model.embeddings.patch_embedding.weight", [H, patch_dim], float_bytes(H * patch_dim)))
    tensors.append(("vision_model.embeddings.position_embedding.weight", [197 * H], float_bytes(197 * H)))
    tensors.append(("vision_projection.weight", [D, H], float_bytes(D * H)))

    # 3. Audio Front-End (Mel projection)
    tensors.append(("audio_projection.weight", [D, 80], float_bytes(D * 80)))

    return write_miniai_binary(
        filepath=filepath,
        arch=ARCH_EMBEDDINGGEMMA,
        hidden_dim=H,
        num_layers=L,
        num_heads=NH,
        intermediate_dim=I,
        vocab_size=V,
        max_seq_len=S,
        vocab_bytes=vocab_bytes,
        tensors=tensors
    )


def gen_synthetic_lfm3_omni(filepath):
    """Generate synthetic Liquid AI LFM3-Omni (Tri-Hybrid Backbone + Vision Tower + Multimodal Projector) model."""
    random.seed(42)
    H = 256
    L = 4
    NH = 4
    NKV = 2
    DH = H // NH
    KV_DIM = NKV * DH
    I = 512
    V = 128
    S = 128
    WIN = 64

    # Vision constants
    VH = 128
    VNH = 4
    VNKV = 2
    VDH = VH // VNH # 32
    VI = 256
    VL = 4
    PATCH_DIM = 3 * 2 * 16 * 16 # 1536
    PROJ_HIDDEN = 256

    vocab_words = ["<|im_start|>", "<|endoftext|>", "<|im_end|>", "<|vision_start|>", "<|image|>", "<|vision_end|>"]
    for c in range(32, 127):
        vocab_words.append(chr(c))
    while len(vocab_words) < V:
        vocab_words.append(f"w_{len(vocab_words)}")
    vocab_bytes = "\n".join(vocab_words).encode("utf-8") + b"\n#MERGES\n"

    tensors = []
    # 1. Language Model Backbone
    tensors.append(("embed_tokens.weight", [V, H], float_bytes(V * H)))

    for l in range(L):
        is_conv = (l < 2)
        tensors.append((f"layers.{l}.operator_norm.weight", [H], float_bytes(H, val=1.0)))

        if is_conv:
            tensors.append((f"layers.{l}.conv.in_proj.weight", [3 * H, H], float_bytes(3 * H * H, val=0.01)))
            tensors.append((f"layers.{l}.conv.conv.weight", [H, 7], float_bytes(H * 7, val=0.01)))
            tensors.append((f"layers.{l}.conv.out_proj.weight", [H, H], float_bytes(H * H, val=0.01)))
        else:
            tensors.append((f"layers.{l}.self_attn.q_proj.weight", [H, H], float_bytes(H * H, val=0.01)))
            tensors.append((f"layers.{l}.self_attn.k_proj.weight", [KV_DIM, H], float_bytes(KV_DIM * H, val=0.01)))
            tensors.append((f"layers.{l}.self_attn.v_proj.weight", [KV_DIM, H], float_bytes(KV_DIM * H, val=0.01)))
            tensors.append((f"layers.{l}.self_attn.gate_proj.weight", [NH, H], float_bytes(NH * H, val=0.01)))
            tensors.append((f"layers.{l}.self_attn.q_norm.weight", [DH], float_bytes(DH, val=1.0)))
            tensors.append((f"layers.{l}.self_attn.k_norm.weight", [DH], float_bytes(DH, val=1.0)))
            tensors.append((f"layers.{l}.self_attn.o_proj.weight", [H, H], float_bytes(H * H, val=0.01)))

        tensors.append((f"layers.{l}.post_operator_norm.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"layers.{l}.ffn_norm.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"layers.{l}.mlp.w1.weight", [I, H], float_bytes(I * H, val=0.01)))
        tensors.append((f"layers.{l}.mlp.w3.weight", [I, H], float_bytes(I * H, val=0.01)))
        tensors.append((f"layers.{l}.mlp.w2.weight", [H, I], float_bytes(H * I, val=0.01)))
        tensors.append((f"layers.{l}.post_ffn_norm.weight", [H], float_bytes(H, val=1.0)))

    tensors.append(("norm.weight", [H], float_bytes(H, val=1.0)))
    tensors.append(("lm_head.weight", [V, H], float_bytes(V * H)))

    # 2. Vision Tower
    tensors.append(("vision.patchifier.weight", [VH, PATCH_DIM], float_bytes(VH * PATCH_DIM, val=0.01)))
    tensors.append(("vision.norm.weight", [VH], float_bytes(VH, val=1.0)))

    for l in range(VL):
        is_conv = (l % 2 == 0)
        tensors.append((f"vision.layers.{l}.operator_norm.weight", [VH], float_bytes(VH, val=1.0)))

        if is_conv:
            tensors.append((f"vision.layers.{l}.conv.in_proj.weight", [3 * VH, VH], float_bytes(3 * VH * VH, val=0.01)))
            tensors.append((f"vision.layers.{l}.conv.spatial_conv.weight", [VH, 9], float_bytes(VH * 9, val=0.01)))
            tensors.append((f"vision.layers.{l}.conv.out_proj.weight", [VH, VH], float_bytes(VH * VH, val=0.01)))
        else:
            tensors.append((f"vision.layers.{l}.self_attn.q_proj.weight", [VH, VH], float_bytes(VH * VH, val=0.01)))
            tensors.append((f"vision.layers.{l}.self_attn.k_proj.weight", [VNKV * VDH, VH], float_bytes(VNKV * VDH * VH, val=0.01)))
            tensors.append((f"vision.layers.{l}.self_attn.v_proj.weight", [VNKV * VDH, VH], float_bytes(VNKV * VDH * VH, val=0.01)))
            tensors.append((f"vision.layers.{l}.self_attn.q_norm.weight", [VDH], float_bytes(VDH, val=1.0)))
            tensors.append((f"vision.layers.{l}.self_attn.k_norm.weight", [VDH], float_bytes(VDH, val=1.0)))
            tensors.append((f"vision.layers.{l}.self_attn.o_proj.weight", [VH, VH], float_bytes(VH * VH, val=0.01)))

        tensors.append((f"vision.layers.{l}.ffn_norm.weight", [VH], float_bytes(VH, val=1.0)))
        tensors.append((f"vision.layers.{l}.mlp.w1.weight", [VI, VH], float_bytes(VI * VH, val=0.01)))
        tensors.append((f"vision.layers.{l}.mlp.w3.weight", [VI, VH], float_bytes(VI * VH, val=0.01)))
        tensors.append((f"vision.layers.{l}.mlp.w2.weight", [VH, VI], float_bytes(VH * VI, val=0.01)))

    # 3. MultiModal Projector
    tensors.append(("projector.layer_norm.weight", [VH], float_bytes(VH, val=1.0)))
    tensors.append(("projector.layer_norm.bias", [VH], float_bytes(VH, val=0.0)))
    tensors.append(("projector.linear_1.weight", [PROJ_HIDDEN, 4 * VH], float_bytes(PROJ_HIDDEN * 4 * VH, val=0.01)))
    tensors.append(("projector.linear_1.bias", [PROJ_HIDDEN], float_bytes(PROJ_HIDDEN, val=0.0)))
    tensors.append(("projector.linear_2.weight", [H, PROJ_HIDDEN], float_bytes(H * PROJ_HIDDEN, val=0.01)))
    tensors.append(("projector.linear_2.bias", [H], float_bytes(H, val=0.0)))

    return write_miniai_binary(
        filepath=filepath,
        arch=ARCH_LFM3_OMNI,
        hidden_dim=H,
        num_layers=L,
        num_heads=NH,
        intermediate_dim=I,
        vocab_size=V,
        max_seq_len=S,
        num_dec_heads=NKV,
        num_dec_layers=WIN,
        layer_norm_eps=1e-5,
        vocab_bytes=vocab_bytes,
        tensors=tensors
    )


def gen_synthetic_gemma4(filepath):
    """Generate a lightweight synthetic Gemma 4 model (PLE + Shared KV + Sliding/Global RoPE)."""
    H, L, NH, NKV, I, V, S = 64, 6, 4, 1, 128, 256, 256
    HD_SLIDING, HD_FULL, PLE_DIM, WIN = 16, 32, 16, 32
    FIRST_SHARED = 4  # 4 non-shared, 2 shared layers with double-wide MLP

    vocab_words = ["<pad>", "<eos>", "<bos>", "Hello", "world", "Gemma", "4", "test"]
    while len(vocab_words) < V:
        vocab_words.append(f"tok_{len(vocab_words)}")
    vocab_bytes = "\n".join(vocab_words).encode("utf-8") + b"\n#MERGES\n"

    tensors = []
    tensors.append(("model.language_model.embed_tokens.weight", [V, H], float_bytes(V * H, val=0.02)))
    tensors.append(("model.language_model.embed_tokens_per_layer.weight", [V, L * PLE_DIM], float_bytes(V * L * PLE_DIM, val=0.01)))
    tensors.append(("model.language_model.per_layer_model_projection.weight", [L * PLE_DIM, H], float_bytes(L * PLE_DIM * H, val=0.01)))
    tensors.append(("model.language_model.per_layer_projection_norm.weight", [PLE_DIM], float_bytes(PLE_DIM, val=1.0)))
    tensors.append(("model.language_model.norm.weight", [H], float_bytes(H, val=1.0)))

    layer_types = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    tensors.append(("gemma4.layer_types", [L], struct.pack(f"<{L}f", *layer_types)))
    tensors.append(("gemma4.sliding_window", [1], struct.pack("<f", float(WIN))))
    tensors.append(("gemma4.final_logit_softcapping", [1], struct.pack("<f", 30.0)))
    tensors.append(("gemma4.partial_rotary_factor", [1], struct.pack("<f", 0.25)))
    tensors.append(("gemma4.sliding_rope_theta", [1], struct.pack("<f", 10000.0)))
    tensors.append(("gemma4.full_rope_theta", [1], struct.pack("<f", 1000000.0)))

    for l in range(L):
        p = f"model.language_model.layers.{l}"
        hd = HD_FULL if layer_types[l] == 1 else HD_SLIDING
        qd = NH * hd
        kvd = NKV * hd
        is_shared = l >= FIRST_SHARED
        inter = I * 2 if is_shared else I

        tensors.append((f"{p}.layer_scalar", [1], struct.pack("<f", 1.0)))
        tensors.append((f"{p}.input_layernorm.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"{p}.post_attention_layernorm.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"{p}.pre_feedforward_layernorm.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"{p}.post_feedforward_layernorm.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"{p}.self_attn.q_proj.weight", [qd, H], float_bytes(qd * H, val=0.01)))
        tensors.append((f"{p}.self_attn.q_norm.weight", [hd], float_bytes(hd, val=1.0)))
        if not is_shared:
            tensors.append((f"{p}.self_attn.k_proj.weight", [kvd, H], float_bytes(kvd * H, val=0.01)))
            tensors.append((f"{p}.self_attn.v_proj.weight", [kvd, H], float_bytes(kvd * H, val=0.01)))
            tensors.append((f"{p}.self_attn.k_norm.weight", [hd], float_bytes(hd, val=1.0)))
        tensors.append((f"{p}.self_attn.o_proj.weight", [H, qd], float_bytes(H * qd, val=0.01)))
        tensors.append((f"{p}.mlp.gate_proj.weight", [inter, H], float_bytes(inter * H, val=0.01)))
        tensors.append((f"{p}.mlp.up_proj.weight", [inter, H], float_bytes(inter * H, val=0.01)))
        tensors.append((f"{p}.mlp.down_proj.weight", [H, inter], float_bytes(H * inter, val=0.01)))
        tensors.append((f"{p}.per_layer_input_gate.weight", [PLE_DIM, H], float_bytes(PLE_DIM * H, val=0.01)))
        tensors.append((f"{p}.per_layer_projection.weight", [H, PLE_DIM], float_bytes(H * PLE_DIM, val=0.01)))
        tensors.append((f"{p}.post_per_layer_input_norm.weight", [H], float_bytes(H, val=1.0)))

    return write_miniai_binary(
        filepath=filepath,
        arch=ARCH_GEMMA4,
        hidden_dim=H,
        num_layers=L,
        num_heads=NH,
        intermediate_dim=I,
        vocab_size=V,
        max_seq_len=S,
        num_dec_heads=NKV,
        num_dec_layers=WIN,
        layer_norm_eps=1e-6,
        vocab_bytes=vocab_bytes,
        tensors=tensors
    )

