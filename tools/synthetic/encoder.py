"""Encoder architecture synthetic generators (BERT, ModernBERT, Laya)."""

import math
import random
import struct

from miniai_format import (
    ARCH_BERT,
    ARCH_MODERNBERT,
    ARCH_LAYA,
    DTYPE_F32,
)
from synthetic.writer import float_bytes, q4_0_bytes, q8_0_bytes, write_miniai_binary


def gen_synthetic_bert(filepath):
    """Generate synthetic BERT/MiniLM encoder with pooler and QA heads."""
    random.seed(42)
    H = 64
    L = 2
    NH = 2
    I = 128
    V = 32
    S = 128

    vocab_words = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
        "hello", "world", "minimal", "ai", "deep",
        "learning", "in", "pure", "c", "inference",
        "engine", "fast", "optimal", "transformer", "semantic",
        "embeddings", "similarity", "search", "model", "test",
        "sentence", "token", "vector", "norm", "query", "key", "value"
    ]
    vocab_bytes = "\n".join(vocab_words).encode("utf-8") + b"\n"

    tensors = []
    # Embeddings
    tensors.append(("embeddings.word_embeddings.weight", [V, H], float_bytes(V * H)))
    tensors.append(("embeddings.position_embeddings.weight", [S, H], float_bytes(S * H)))
    tensors.append(("embeddings.token_type_embeddings.weight", [2, H], float_bytes(2 * H)))
    tensors.append(("embeddings.LayerNorm.weight", [H], float_bytes(H, val=1.0)))
    tensors.append(("embeddings.LayerNorm.bias", [H], float_bytes(H, val=0.0)))

    # Layers
    for l in range(L):
        tensors.append((f"encoder.layer.{l}.attention.self.query.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"encoder.layer.{l}.attention.self.query.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"encoder.layer.{l}.attention.self.key.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"encoder.layer.{l}.attention.self.key.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"encoder.layer.{l}.attention.self.value.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"encoder.layer.{l}.attention.self.value.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"encoder.layer.{l}.attention.output.dense.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"encoder.layer.{l}.attention.output.dense.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"encoder.layer.{l}.attention.output.LayerNorm.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"encoder.layer.{l}.attention.output.LayerNorm.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"encoder.layer.{l}.intermediate.dense.weight", [I, H], float_bytes(I * H)))
        tensors.append((f"encoder.layer.{l}.intermediate.dense.bias", [I], float_bytes(I, val=0.0)))
        tensors.append((f"encoder.layer.{l}.output.dense.weight", [H, I], float_bytes(H * I)))
        tensors.append((f"encoder.layer.{l}.output.dense.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"encoder.layer.{l}.output.LayerNorm.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"encoder.layer.{l}.output.LayerNorm.bias", [H], float_bytes(H, val=0.0)))

    # Pooler & QA head
    tensors.append(("pooler.dense.weight", [H, H], float_bytes(H * H)))
    tensors.append(("pooler.dense.bias", [H], float_bytes(H, val=0.0)))
    tensors.append(("qa_outputs.weight", [2, H], float_bytes(2 * H)))
    tensors.append(("qa_outputs.bias", [2], float_bytes(2, val=0.0)))

    return write_miniai_binary(
        filepath=filepath,
        arch=ARCH_BERT,
        hidden_dim=H,
        num_layers=L,
        num_heads=NH,
        intermediate_dim=I,
        vocab_size=V,
        max_seq_len=S,
        vocab_bytes=vocab_bytes,
        tensors=tensors
    )


def gen_synthetic_modernbert(filepath):
    """Generate synthetic ModernBERT model with RoPE and GeGLU."""
    random.seed(42)
    H = 64
    L = 2
    NH = 2
    I = 128
    V = 64
    S = 128

    vocab_words = [
        "<s>", "</s>", "<unk>", "<pad>", "[CLS]", "[SEP]", "[PAD]",
        "hello", "world", "from", "modern", "bert", "embedding", "!",
        "minimal", "ai", "inference", "c", "fast", "cpu"
    ]
    while len(vocab_words) < V:
        vocab_words.append(f"tok_{len(vocab_words)}")
    vocab_bytes = "\n".join(vocab_words).encode("utf-8") + b"\n#MERGES\n"

    tensors = []
    tensors.append(("embeddings.tok_embeddings.weight", [V, H], float_bytes(V * H)))
    tensors.append(("embeddings.norm.weight", [H], float_bytes(H, val=1.0)))

    for l in range(L):
        if l > 0:
            tensors.append((f"layers.{l}.attn_norm.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"layers.{l}.attn.Wqkv.weight", [3 * H, H], float_bytes(3 * H * H)))
        tensors.append((f"layers.{l}.attn.Wo.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"layers.{l}.mlp_norm.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"layers.{l}.mlp.Wi.weight", [2 * I, H], float_bytes(2 * I * H)))
        tensors.append((f"layers.{l}.mlp.Wo.weight", [H, I], float_bytes(H * I)))

    tensors.append(("final_norm.weight", [H], float_bytes(H, val=1.0)))

    return write_miniai_binary(
        filepath=filepath,
        arch=ARCH_MODERNBERT,
        hidden_dim=H,
        num_layers=L,
        num_heads=NH,
        intermediate_dim=I,
        vocab_size=V,
        max_seq_len=S,
        vocab_bytes=vocab_bytes,
        tensors=tensors
    )


def gen_synthetic_laya(filepath):
    """Generate synthetic Laya decision model with ModernBERT backbone and decision head."""
    random.seed(42)
    H = 64
    L = 2
    NH = 2
    I = 128
    V = 64
    S = 128

    vocab_words = [
        "<s>", "</s>", "<unk>", "<pad>", "[CLS]", "[SEP]", "[PAD]", "[MASK]",
        "hello", "world", "from", "modern", "bert", "embedding", "!",
        "minimal", "ai", "inference", "c", "fast", "cpu",
        "choice", "question", ":", "option", "a", "b", "c", "yes", "no"
    ]
    while len(vocab_words) < V:
        vocab_words.append(f"tok_{len(vocab_words)}")
    vocab_bytes = "\n".join(vocab_words).encode("utf-8") + b"\n#MERGES\n"

    tensors = []
    # ModernBERT encoder backbone
    tensors.append(("encoder.embeddings.tok_embeddings.weight", [V, H], float_bytes(V * H)))
    tensors.append(("encoder.embeddings.norm.weight", [H], float_bytes(H, val=1.0)))

    for l in range(L):
        if l > 0:
            tensors.append((f"encoder.layers.{l}.attn_norm.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"encoder.layers.{l}.attn.Wqkv.weight", [3 * H, H], float_bytes(3 * H * H)))
        tensors.append((f"encoder.layers.{l}.attn.Wo.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"encoder.layers.{l}.mlp_norm.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"encoder.layers.{l}.mlp.Wi.weight", [2 * I, H], float_bytes(2 * I * H)))
        tensors.append((f"encoder.layers.{l}.mlp.Wo.weight", [H, I], float_bytes(H * I)))

    tensors.append(("encoder.final_norm.weight", [H], float_bytes(H, val=1.0)))

    # Decision Head
    tensors.append(("type_emb.weight", [3, H], float_bytes(3 * H)))

    for l in range(2):
        tensors.append((f"head.layers.{l}.norm1.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"head.layers.{l}.norm1.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"head.layers.{l}.self_attn.in_proj_weight", [3 * H, H], float_bytes(3 * H * H)))
        tensors.append((f"head.layers.{l}.self_attn.in_proj_bias", [3 * H], float_bytes(3 * H, val=0.0)))
        tensors.append((f"head.layers.{l}.self_attn.out_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"head.layers.{l}.self_attn.out_proj.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"head.layers.{l}.norm2.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"head.layers.{l}.norm2.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"head.layers.{l}.linear1.weight", [4 * H, H], float_bytes(4 * H * H)))
        tensors.append((f"head.layers.{l}.linear1.bias", [4 * H], float_bytes(4 * H, val=0.0)))
        tensors.append((f"head.layers.{l}.linear2.weight", [H, 4 * H], float_bytes(H * 4 * H)))
        tensors.append((f"head.layers.{l}.linear2.bias", [H], float_bytes(H, val=0.0)))

    tensors.append(("scorer.0.weight", [H], float_bytes(H, val=1.0)))
    tensors.append(("scorer.0.bias", [H], float_bytes(H, val=0.0)))
    tensors.append(("scorer.1.weight", [H, H], float_bytes(H * H)))
    tensors.append(("scorer.1.bias", [H], float_bytes(H, val=0.0)))
    tensors.append(("scorer.3.weight", [1, H], float_bytes(H)))
    tensors.append(("scorer.3.bias", [1], float_bytes(1, val=0.0)))

    tensors.append(("act_head.0.weight", [256, H + 4], float_bytes(256 * (H + 4))))
    tensors.append(("act_head.0.bias", [256], float_bytes(256, val=0.0)))
    tensors.append(("act_head.2.weight", [2, 256], float_bytes(2 * 256)))
    tensors.append(("act_head.2.bias", [2], float_bytes(2, val=0.0)))
    tensors.append(("temperature", [3], float_bytes(3, val=1.0)))

    return write_miniai_binary(
        filepath=filepath,
        arch=ARCH_LAYA,
        hidden_dim=H,
        num_layers=L,
        num_heads=NH,
        intermediate_dim=I,
        vocab_size=V,
        max_seq_len=S,
        vocab_bytes=vocab_bytes,
        tensors=tensors
    )

