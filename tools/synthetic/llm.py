"""LLM architecture synthetic generators (LLaMA, GPT-2, Qwen3, LFM3, LFM2-MoE, Nanbeige)."""

import math
import random
import struct

from miniai_format import (
    ARCH_LLAMA,
    ARCH_GPT2,
    ARCH_QWEN3,
    ARCH_LFM3,
    ARCH_LFM2_MOE,
    ARCH_NANBEIGE,
    DTYPE_F32,
    DTYPE_Q8_0,
    DTYPE_Q4_0,
)
from synthetic.writer import float_bytes, q4_0_bytes, q8_0_bytes, write_miniai_binary


def gen_synthetic_llama(filepath, weight_dtype=DTYPE_F32):
    """Generate synthetic LLaMA/SmolLM2 causal language model."""
    random.seed(42)
    H = 64
    L = 2
    NH = 2
    I = 128
    V = 128
    S = 128

    vocab_words = ["<s>", "</s>", "<unk>", "<|im_end|>", "<|eot_id|>"]
    for c in range(32, 127):
        vocab_words.append(chr(c))
    while len(vocab_words) < V:
        vocab_words.append(f"w_{len(vocab_words)}")
    vocab_bytes = "\n".join(vocab_words).encode("utf-8") + b"\n#MERGES\n"

    def make_weight(n_elem):
        if weight_dtype == DTYPE_Q8_0:
            return q8_0_bytes(n_elem), DTYPE_Q8_0
        elif weight_dtype == DTYPE_Q4_0:
            return q4_0_bytes(n_elem), DTYPE_Q4_0
        return float_bytes(n_elem), DTYPE_F32

    tensors = []
    wte_bytes, wte_dt = make_weight(V * H)
    tensors.append(("embed_tokens.weight", [V, H], wte_bytes, wte_dt))

    for l in range(L):
        tensors.append((f"layers.{l}.input_layernorm.weight", [H], float_bytes(H, val=1.0), DTYPE_F32))
        q_b, q_dt = make_weight(H * H)
        tensors.append((f"layers.{l}.self_attn.q_proj.weight", [H, H], q_b, q_dt))
        k_b, k_dt = make_weight(H * H)
        tensors.append((f"layers.{l}.self_attn.k_proj.weight", [H, H], k_b, k_dt))
        v_b, v_dt = make_weight(H * H)
        tensors.append((f"layers.{l}.self_attn.v_proj.weight", [H, H], v_b, v_dt))
        o_b, o_dt = make_weight(H * H)
        tensors.append((f"layers.{l}.self_attn.o_proj.weight", [H, H], o_b, o_dt))

        tensors.append((f"layers.{l}.post_attention_layernorm.weight", [H], float_bytes(H, val=1.0), DTYPE_F32))
        gate_b, gate_dt = make_weight(I * H)
        tensors.append((f"layers.{l}.mlp.gate_proj.weight", [I, H], gate_b, gate_dt))
        up_b, up_dt = make_weight(I * H)
        tensors.append((f"layers.{l}.mlp.up_proj.weight", [I, H], up_b, up_dt))
        down_b, down_dt = make_weight(H * I)
        tensors.append((f"layers.{l}.mlp.down_proj.weight", [H, I], down_b, down_dt))

    tensors.append(("norm.weight", [H], float_bytes(H, val=1.0), DTYPE_F32))
    lm_b, lm_dt = make_weight(V * H)
    tensors.append(("lm_head.weight", [V, H], lm_b, lm_dt))

    return write_miniai_binary(
        filepath=filepath,
        arch=ARCH_LLAMA,
        weight_dtype=weight_dtype,
        hidden_dim=H,
        num_layers=L,
        num_heads=NH,
        intermediate_dim=I,
        vocab_size=V,
        max_seq_len=S,
        vocab_bytes=vocab_bytes,
        tensors=tensors
    )


def gen_synthetic_gpt2(filepath):
    """Generate synthetic GPT-2 causal language model."""
    random.seed(42)
    H = 64
    L = 2
    NH = 2
    I = 128
    V = 128
    S = 128

    vocab_words = ["<|endoftext|>"]
    for c in range(32, 127):
        vocab_words.append(chr(c))
    while len(vocab_words) < V:
        vocab_words.append(f"g_{len(vocab_words)}")
    vocab_bytes = "\n".join(vocab_words).encode("utf-8") + b"\n#MERGES\n"

    tensors = []
    tensors.append(("wte.weight", [V, H], float_bytes(V * H)))
    tensors.append(("wpe.weight", [S, H], float_bytes(S * H)))

    for l in range(L):
        tensors.append((f"h.{l}.ln_1.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"h.{l}.ln_1.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"h.{l}.attn.c_attn.weight", [3 * H, H], float_bytes(3 * H * H)))
        tensors.append((f"h.{l}.attn.c_attn.bias", [3 * H], float_bytes(3 * H, val=0.0)))
        tensors.append((f"h.{l}.attn.c_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"h.{l}.attn.c_proj.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"h.{l}.ln_2.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"h.{l}.ln_2.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"h.{l}.mlp.c_fc.weight", [I, H], float_bytes(I * H)))
        tensors.append((f"h.{l}.mlp.c_fc.bias", [I], float_bytes(I, val=0.0)))
        tensors.append((f"h.{l}.mlp.c_proj.weight", [H, I], float_bytes(H * I)))
        tensors.append((f"h.{l}.mlp.c_proj.bias", [H], float_bytes(H, val=0.0)))

    tensors.append(("ln_f.weight", [H], float_bytes(H, val=1.0)))
    tensors.append(("ln_f.bias", [H], float_bytes(H, val=0.0)))
    tensors.append(("lm_head.weight", [V, H], float_bytes(V * H)))

    return write_miniai_binary(
        filepath=filepath,
        arch=ARCH_GPT2,
        hidden_dim=H,
        num_layers=L,
        num_heads=NH,
        intermediate_dim=I,
        vocab_size=V,
        max_seq_len=S,
        vocab_bytes=vocab_bytes,
        tensors=tensors
    )


def gen_synthetic_qwen3(filepath):
    """Generate synthetic Qwen3 hybrid Gated DeltaNet + GQA model."""
    random.seed(42)
    H = 1024
    L = 2
    NH = 8
    I = 2048
    V = 128
    S = 128

    vocab_words = ["<|im_start|>", "<|endoftext|>", "<|im_end|>"]
    for c in range(32, 127):
        vocab_words.append(chr(c))
    while len(vocab_words) < V:
        vocab_words.append(f"w_{len(vocab_words)}")
    vocab_bytes = "\n".join(vocab_words).encode("utf-8") + b"\n#MERGES\n"

    tensors = []
    tensors.append(("embed_tokens.weight", [V, H], float_bytes(V * H)))

    # Layer 0: Gated DeltaNet Linear Attention
    tensors.append(("layers.0.input_layernorm.weight", [H], float_bytes(H, val=1.0)))
    tensors.append(("layers.0.linear_attn.in_proj_qkv.weight", [6144, H], float_bytes(6144 * H, val=0.01)))
    tensors.append(("layers.0.linear_attn.in_proj_z.weight", [2048, H], float_bytes(2048 * H, val=0.01)))
    tensors.append(("layers.0.linear_attn.in_proj_b.weight", [16, H], float_bytes(16 * H, val=0.01)))
    tensors.append(("layers.0.linear_attn.in_proj_a.weight", [16, H], float_bytes(16 * H, val=0.01)))
    tensors.append(("layers.0.linear_attn.conv1d.weight", [6144, 4], float_bytes(6144 * 4, val=0.01)))
    tensors.append(("layers.0.linear_attn.dt_bias", [16], float_bytes(16, val=0.0)))
    tensors.append(("layers.0.linear_attn.A_log", [16], float_bytes(16, val=0.0)))
    tensors.append(("layers.0.linear_attn.norm.weight", [128], float_bytes(128, val=1.0)))
    tensors.append(("layers.0.linear_attn.out_proj.weight", [H, 2048], float_bytes(H * 2048, val=0.01)))
    tensors.append(("layers.0.post_attention_layernorm.weight", [H], float_bytes(H, val=1.0)))
    tensors.append(("layers.0.mlp.gate_proj.weight", [I, H], float_bytes(I * H, val=0.01)))
    tensors.append(("layers.0.mlp.up_proj.weight", [I, H], float_bytes(I * H, val=0.01)))
    tensors.append(("layers.0.mlp.down_proj.weight", [H, I], float_bytes(H * I, val=0.01)))

    # Layer 1: Full Self-Attention with GQA & Partial RoPE
    tensors.append(("layers.1.input_layernorm.weight", [H], float_bytes(H, val=1.0)))
    tensors.append(("layers.1.self_attn.q_proj.weight", [4096, H], float_bytes(4096 * H, val=0.01)))
    tensors.append(("layers.1.self_attn.k_proj.weight", [512, H], float_bytes(512 * H, val=0.01)))
    tensors.append(("layers.1.self_attn.v_proj.weight", [512, H], float_bytes(512 * H, val=0.01)))
    tensors.append(("layers.1.self_attn.o_proj.weight", [H, 2048], float_bytes(H * 2048, val=0.01)))
    tensors.append(("layers.1.self_attn.q_norm.weight", [256], float_bytes(256, val=1.0)))
    tensors.append(("layers.1.self_attn.k_norm.weight", [256], float_bytes(256, val=1.0)))
    tensors.append(("layers.1.post_attention_layernorm.weight", [H], float_bytes(H, val=1.0)))
    tensors.append(("layers.1.mlp.gate_proj.weight", [I, H], float_bytes(I * H, val=0.01)))
    tensors.append(("layers.1.mlp.up_proj.weight", [I, H], float_bytes(I * H, val=0.01)))
    tensors.append(("layers.1.mlp.down_proj.weight", [H, I], float_bytes(H * I, val=0.01)))

    tensors.append(("norm.weight", [H], float_bytes(H, val=1.0)))
    tensors.append(("lm_head.weight", [V, H], float_bytes(V * H)))

    return write_miniai_binary(
        filepath=filepath,
        arch=ARCH_QWEN3,
        hidden_dim=H,
        num_layers=L,
        num_heads=NH,
        intermediate_dim=I,
        vocab_size=V,
        max_seq_len=S,
        vocab_bytes=vocab_bytes,
        tensors=tensors
    )


def gen_synthetic_lfm3(filepath):
    """Generate synthetic Liquid AI LFM3 tri-hybrid (ShortConv + SWA + Global Attention) model."""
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

    vocab_words = ["<|im_start|>", "<|endoftext|>", "<|im_end|>"]
    for c in range(32, 127):
        vocab_words.append(chr(c))
    while len(vocab_words) < V:
        vocab_words.append(f"w_{len(vocab_words)}")
    vocab_bytes = "\n".join(vocab_words).encode("utf-8") + b"\n#MERGES\n"

    tensors = []
    tensors.append(("embed_tokens.weight", [V, H], float_bytes(V * H)))

    for l in range(L):
        # Layer 0 & 1: Short-Conv; Layer 2: Full Attention; Layer 3: Sliding-Window Attention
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

    return write_miniai_binary(
        filepath=filepath,
        arch=ARCH_LFM3,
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


def gen_synthetic_lfm2_moe(filepath):
    """Generate synthetic Liquid AI LFM2.5 MoE (ShortConv + GQA + Sparse MoE) model."""
    random.seed(42)
    H = 256
    L = 3
    NH = 4
    NKV = 2
    DH = H // NH
    KV_DIM = NKV * DH
    I = 512
    MOE_I = 256
    NUM_EXPERTS = 4
    V = 128
    S = 128

    vocab_words = ["<|im_start|>", "<|endoftext|>", "<|im_end|>"]
    for c in range(32, 127):
        vocab_words.append(chr(c))
    while len(vocab_words) < V:
        vocab_words.append(f"w_{len(vocab_words)}")
    vocab_bytes = "\n".join(vocab_words).encode("utf-8") + b"\n#MERGES\n"

    tensors = []
    tensors.append(("embed_tokens.weight", [V, H], float_bytes(V * H)))

    for l in range(L):
        # Layer 0: ShortConv + Dense FFN
        # Layer 1: ShortConv + MoE FFN (4 experts)
        # Layer 2: Full GQA Attention + MoE FFN (4 experts)
        is_conv = (l < 2)
        is_moe = (l >= 1)

        tensors.append((f"layers.{l}.operator_norm.weight", [H], float_bytes(H, val=1.0)))

        if is_conv:
            tensors.append((f"layers.{l}.conv.in_proj.weight", [3 * H, H], float_bytes(3 * H * H, val=0.01)))
            tensors.append((f"layers.{l}.conv.conv.weight", [H, 3], float_bytes(H * 3, val=0.01)))
            tensors.append((f"layers.{l}.conv.out_proj.weight", [H, H], float_bytes(H * H, val=0.01)))
        else:
            tensors.append((f"layers.{l}.self_attn.q_proj.weight", [H, H], float_bytes(H * H, val=0.01)))
            tensors.append((f"layers.{l}.self_attn.k_proj.weight", [KV_DIM, H], float_bytes(KV_DIM * H, val=0.01)))
            tensors.append((f"layers.{l}.self_attn.v_proj.weight", [KV_DIM, H], float_bytes(KV_DIM * H, val=0.01)))
            tensors.append((f"layers.{l}.self_attn.q_norm.weight", [DH], float_bytes(DH, val=1.0)))
            tensors.append((f"layers.{l}.self_attn.k_norm.weight", [DH], float_bytes(DH, val=1.0)))
            tensors.append((f"layers.{l}.self_attn.o_proj.weight", [H, H], float_bytes(H * H, val=0.01)))

        tensors.append((f"layers.{l}.ffn_norm.weight", [H], float_bytes(H, val=1.0)))

        if not is_moe:
            tensors.append((f"layers.{l}.feed_forward.gate_proj.weight", [I, H], float_bytes(I * H, val=0.01)))
            tensors.append((f"layers.{l}.feed_forward.up_proj.weight", [I, H], float_bytes(I * H, val=0.01)))
            tensors.append((f"layers.{l}.feed_forward.down_proj.weight", [H, I], float_bytes(H * I, val=0.01)))
        else:
            tensors.append((f"layers.{l}.feed_forward.router.weight", [NUM_EXPERTS, H], float_bytes(NUM_EXPERTS * H, val=0.01)))
            tensors.append((f"layers.{l}.feed_forward.router.bias", [NUM_EXPERTS], float_bytes(NUM_EXPERTS, val=0.0)))
            for e in range(NUM_EXPERTS):
                tensors.append((f"layers.{l}.feed_forward.experts.{e}.gate_proj.weight", [MOE_I, H], float_bytes(MOE_I * H, val=0.01)))
                tensors.append((f"layers.{l}.feed_forward.experts.{e}.up_proj.weight", [MOE_I, H], float_bytes(MOE_I * H, val=0.01)))
                tensors.append((f"layers.{l}.feed_forward.experts.{e}.down_proj.weight", [H, MOE_I], float_bytes(H * MOE_I, val=0.01)))

    tensors.append(("norm.weight", [H], float_bytes(H, val=1.0)))
    tensors.append(("lm_head.weight", [V, H], float_bytes(V * H)))

    return write_miniai_binary(
        filepath=filepath,
        arch=ARCH_LFM2_MOE,
        hidden_dim=H,
        num_layers=L,
        num_heads=NH,
        intermediate_dim=I,
        vocab_size=V,
        max_seq_len=S,
        num_dec_heads=NKV,
        num_dec_layers=5000000,
        layer_norm_eps=1e-5,
        vocab_bytes=vocab_bytes,
        tensors=tensors
    )


def gen_synthetic_nanbeige(filepath, weight_dtype=DTYPE_F32):
    """Generate synthetic Nanbeige 4.2 Looped Transformer (Decoupled Head Dim + GQA) model."""
    random.seed(42)
    H = 64
    L = 2
    NH = 2
    DH = 64  # Decoupled head_dim (Q_DIM = 2 * 64 = 128)
    Q_DIM = NH * DH
    NKV = 1
    KV_DIM = NKV * DH
    I = 128
    V = 128
    S = 128

    vocab_words = ["<s>", "</s>", "<unk>", "<|im_start|>", "<|im_end|>"]
    for c in range(32, 127):
        vocab_words.append(chr(c))
    while len(vocab_words) < V:
        vocab_words.append(f"w_{len(vocab_words)}")
    vocab_bytes = "\n".join(vocab_words).encode("utf-8") + b"\n#MERGES\n"

    def make_weight(n_elem):
        if weight_dtype == DTYPE_Q8_0:
            return q8_0_bytes(n_elem), DTYPE_Q8_0
        elif weight_dtype == DTYPE_Q4_0:
            return q4_0_bytes(n_elem), DTYPE_Q4_0
        return float_bytes(n_elem), DTYPE_F32

    tensors = []
    wte_bytes, wte_dt = make_weight(V * H)
    tensors.append(("embed_tokens.weight", [V, H], wte_bytes, wte_dt))

    for l in range(L):
        tensors.append((f"layers.{l}.input_layernorm.weight", [H], float_bytes(H, val=1.0), DTYPE_F32))
        q_b, q_dt = make_weight(Q_DIM * H)
        tensors.append((f"layers.{l}.self_attn.q_proj.weight", [Q_DIM, H], q_b, q_dt))
        k_b, k_dt = make_weight(KV_DIM * H)
        tensors.append((f"layers.{l}.self_attn.k_proj.weight", [KV_DIM, H], k_b, k_dt))
        v_b, v_dt = make_weight(KV_DIM * H)
        tensors.append((f"layers.{l}.self_attn.v_proj.weight", [KV_DIM, H], v_b, v_dt))
        o_b, o_dt = make_weight(H * Q_DIM)
        tensors.append((f"layers.{l}.self_attn.o_proj.weight", [H, Q_DIM], o_b, o_dt))

        tensors.append((f"layers.{l}.post_attention_layernorm.weight", [H], float_bytes(H, val=1.0), DTYPE_F32))
        gate_b, gate_dt = make_weight(I * H)
        tensors.append((f"layers.{l}.mlp.gate_proj.weight", [I, H], gate_b, gate_dt))
        up_b, up_dt = make_weight(I * H)
        tensors.append((f"layers.{l}.mlp.up_proj.weight", [I, H], up_b, up_dt))
        down_b, down_dt = make_weight(H * I)
        tensors.append((f"layers.{l}.mlp.down_proj.weight", [H, I], down_b, down_dt))

    tensors.append(("norm.weight", [H], float_bytes(H, val=1.0), DTYPE_F32))
    lm_b, lm_dt = make_weight(V * H)
    tensors.append(("lm_head.weight", [V, H], lm_b, lm_dt))
    tensors.append(("model.num_loops", [1], float_bytes(1, val=2.0), DTYPE_F32))

    return write_miniai_binary(
        filepath=filepath,
        arch=ARCH_NANBEIGE,
        weight_dtype=weight_dtype,
        hidden_dim=H,
        num_layers=L,
        num_heads=NH,
        intermediate_dim=I,
        vocab_size=V,
        max_seq_len=S,
        num_dec_heads=NKV,
        num_dec_layers=70000000,
        layer_norm_eps=1e-5,
        vocab_bytes=vocab_bytes,
        tensors=tensors
    )

