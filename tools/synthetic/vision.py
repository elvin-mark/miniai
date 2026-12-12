"""Vision architecture synthetic generators (ViT, YOLOS, TinyCLIP)."""

import math
import random
import struct

from miniai_format import (
    ARCH_VIT,
    ARCH_YOLOS,
    ARCH_CLIP,
    DTYPE_F32,
)
from synthetic.writer import float_bytes, q4_0_bytes, q8_0_bytes, write_miniai_binary


def gen_synthetic_vit(filepath):
    """Generate synthetic Vision Transformer (ViT) classification model."""
    random.seed(42)
    H = 64
    L = 1
    NH = 2
    I = 128
    num_classes = 5

    labels = ["cat", "dog", "car", "airplane", "bird"]
    vocab_bytes = "\n".join(labels).encode("utf-8") + b"\n"

    tensors = []
    # Patch embedding: 16x16 patch * 3 channels = 768
    tensors.append(("vit.embeddings.patch_embeddings.projection.weight", [H, 768], float_bytes(H * 768)))
    tensors.append(("vit.embeddings.patch_embeddings.projection.bias", [H], float_bytes(H, val=0.0)))
    tensors.append(("vit.embeddings.cls_token", [1, 1, H], float_bytes(H)))
    tensors.append(("vit.embeddings.position_embeddings", [1, 197, H], float_bytes(197 * H)))

    for l in range(L):
        tensors.append((f"vit.encoder.layer.{l}.layernorm_before.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"vit.encoder.layer.{l}.layernorm_before.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"vit.encoder.layer.{l}.attention.attention.query.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"vit.encoder.layer.{l}.attention.attention.query.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"vit.encoder.layer.{l}.attention.attention.key.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"vit.encoder.layer.{l}.attention.attention.key.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"vit.encoder.layer.{l}.attention.attention.value.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"vit.encoder.layer.{l}.attention.attention.value.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"vit.encoder.layer.{l}.attention.output.dense.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"vit.encoder.layer.{l}.attention.output.dense.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"vit.encoder.layer.{l}.layernorm_after.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"vit.encoder.layer.{l}.layernorm_after.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"vit.encoder.layer.{l}.intermediate.dense.weight", [I, H], float_bytes(I * H)))
        tensors.append((f"vit.encoder.layer.{l}.intermediate.dense.bias", [I], float_bytes(I, val=0.0)))
        tensors.append((f"vit.encoder.layer.{l}.output.dense.weight", [H, I], float_bytes(H * I)))
        tensors.append((f"vit.encoder.layer.{l}.output.dense.bias", [H], float_bytes(H, val=0.0)))

    tensors.append(("vit.layernorm.weight", [H], float_bytes(H, val=1.0)))
    tensors.append(("vit.layernorm.bias", [H], float_bytes(H, val=0.0)))
    tensors.append(("classifier.weight", [num_classes, H], float_bytes(num_classes * H)))
    tensors.append(("classifier.bias", [num_classes], float_bytes(num_classes, val=0.0)))

    return write_miniai_binary(
        filepath=filepath,
        arch=ARCH_VIT,
        hidden_dim=H,
        num_layers=L,
        num_heads=NH,
        intermediate_dim=I,
        vocab_size=num_classes,
        max_seq_len=197,
        vocab_bytes=vocab_bytes,
        tensors=tensors
    )


def gen_synthetic_yolos(filepath):
    """Generate synthetic YOLOS object detection model."""
    random.seed(42)
    H = 64
    L = 1
    NH = 2
    I = 128
    num_classes = 5

    labels = ["cat", "dog", "remote", "book", "person"]
    vocab_bytes = "\n".join(labels).encode("utf-8") + b"\n"

    tensors = []
    tensors.append(("vit.embeddings.patch_embeddings.projection.weight", [H, 768], float_bytes(H * 768)))
    tensors.append(("vit.embeddings.patch_embeddings.projection.bias", [H], float_bytes(H, val=0.0)))
    tensors.append(("vit.embeddings.cls_token", [1, 1, H], float_bytes(H)))
    tensors.append(("vit.embeddings.detection_tokens", [1, 100, H], float_bytes(100 * H)))
    tensors.append(("vit.embeddings.position_embeddings", [1, 4251, H], float_bytes(4251 * H)))

    for l in range(L):
        tensors.append((f"vit.encoder.layer.{l}.layernorm_before.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"vit.encoder.layer.{l}.layernorm_before.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"vit.encoder.layer.{l}.attention.attention.query.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"vit.encoder.layer.{l}.attention.attention.query.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"vit.encoder.layer.{l}.attention.attention.key.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"vit.encoder.layer.{l}.attention.attention.key.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"vit.encoder.layer.{l}.attention.attention.value.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"vit.encoder.layer.{l}.attention.attention.value.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"vit.encoder.layer.{l}.attention.output.dense.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"vit.encoder.layer.{l}.attention.output.dense.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"vit.encoder.layer.{l}.layernorm_after.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"vit.encoder.layer.{l}.layernorm_after.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"vit.encoder.layer.{l}.intermediate.dense.weight", [I, H], float_bytes(I * H)))
        tensors.append((f"vit.encoder.layer.{l}.intermediate.dense.bias", [I], float_bytes(I, val=0.0)))
        tensors.append((f"vit.encoder.layer.{l}.output.dense.weight", [H, I], float_bytes(H * I)))
        tensors.append((f"vit.encoder.layer.{l}.output.dense.bias", [H], float_bytes(H, val=0.0)))

    tensors.append(("vit.layernorm.weight", [H], float_bytes(H, val=1.0)))
    tensors.append(("vit.layernorm.bias", [H], float_bytes(H, val=0.0)))

    # Classifier MLP (3 layers)
    tensors.append(("class_labels_classifier.layers.0.weight", [H, H], float_bytes(H * H)))
    tensors.append(("class_labels_classifier.layers.0.bias", [H], float_bytes(H, val=0.0)))
    tensors.append(("class_labels_classifier.layers.1.weight", [H, H], float_bytes(H * H)))
    tensors.append(("class_labels_classifier.layers.1.bias", [H], float_bytes(H, val=0.0)))
    tensors.append(("class_labels_classifier.layers.2.weight", [num_classes + 1, H], float_bytes((num_classes + 1) * H)))
    tensors.append(("class_labels_classifier.layers.2.bias", [num_classes + 1], float_bytes(num_classes + 1, val=0.0)))

    # Bounding box MLP (3 layers)
    tensors.append(("bbox_predictor.layers.0.weight", [H, H], float_bytes(H * H)))
    tensors.append(("bbox_predictor.layers.0.bias", [H], float_bytes(H, val=0.0)))
    tensors.append(("bbox_predictor.layers.1.weight", [H, H], float_bytes(H * H)))
    tensors.append(("bbox_predictor.layers.1.bias", [H], float_bytes(H, val=0.0)))
    tensors.append(("bbox_predictor.layers.2.weight", [4, H], float_bytes(4 * H)))
    tensors.append(("bbox_predictor.layers.2.bias", [4], float_bytes(4, val=0.0)))

    return write_miniai_binary(
        filepath=filepath,
        arch=ARCH_YOLOS,
        hidden_dim=H,
        num_layers=L,
        num_heads=NH,
        intermediate_dim=I,
        vocab_size=num_classes,
        max_seq_len=4251,
        vocab_bytes=vocab_bytes,
        tensors=tensors
    )


def gen_synthetic_clip(filepath):
    """Generate synthetic TinyCLIP dual vision-language model."""
    random.seed(42)
    H = 64
    L = 1
    NH = 2
    I = 128
    V = 64
    proj_dim = 256

    vocab_words = ["<|startoftext|>", "<|endoftext|>", "a</w>", "photo</w>", "of</w>", "cats</w>", "dogs</w>", "car</w>"]
    while len(vocab_words) < V:
        vocab_words.append(f"w_{len(vocab_words)}</w>")
    vocab_bytes = "\n".join(vocab_words).encode("utf-8") + b"\n#MERGES\n"

    tensors = []
    # Vision branch
    tensors.append(("vision_model.embeddings.patch_embedding.weight", [H, 768], float_bytes(H * 768)))
    tensors.append(("vision_model.embeddings.class_embedding", [H], float_bytes(H)))
    tensors.append(("vision_model.embeddings.position_embedding.weight", [197, H], float_bytes(197 * H)))
    tensors.append(("vision_model.pre_layrnorm.weight", [H], float_bytes(H, val=1.0)))
    tensors.append(("vision_model.pre_layrnorm.bias", [H], float_bytes(H, val=0.0)))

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
    tensors.append(("visual_projection.weight", [proj_dim, H], float_bytes(proj_dim * H)))

    # Text branch
    tensors.append(("text_model.embeddings.token_embedding.weight", [V, H], float_bytes(V * H)))
    tensors.append(("text_model.embeddings.position_embedding.weight", [77, H], float_bytes(77 * H)))

    for l in range(L):
        tensors.append((f"text_model.encoder.layers.{l}.layer_norm1.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"text_model.encoder.layers.{l}.layer_norm1.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"text_model.encoder.layers.{l}.self_attn.q_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"text_model.encoder.layers.{l}.self_attn.q_proj.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"text_model.encoder.layers.{l}.self_attn.k_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"text_model.encoder.layers.{l}.self_attn.k_proj.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"text_model.encoder.layers.{l}.self_attn.v_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"text_model.encoder.layers.{l}.self_attn.v_proj.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"text_model.encoder.layers.{l}.self_attn.out_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"text_model.encoder.layers.{l}.self_attn.out_proj.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"text_model.encoder.layers.{l}.layer_norm2.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"text_model.encoder.layers.{l}.layer_norm2.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"text_model.encoder.layers.{l}.mlp.fc1.weight", [I, H], float_bytes(I * H)))
        tensors.append((f"text_model.encoder.layers.{l}.mlp.fc1.bias", [I], float_bytes(I, val=0.0)))
        tensors.append((f"text_model.encoder.layers.{l}.mlp.fc2.weight", [H, I], float_bytes(H * I)))
        tensors.append((f"text_model.encoder.layers.{l}.mlp.fc2.bias", [H], float_bytes(H, val=0.0)))

    tensors.append(("text_model.final_layer_norm.weight", [H], float_bytes(H, val=1.0)))
    tensors.append(("text_model.final_layer_norm.bias", [H], float_bytes(H, val=0.0)))
    tensors.append(("text_projection.weight", [proj_dim, H], float_bytes(proj_dim * H)))
    tensors.append(("logit_scale", [1], struct.pack('<f', 2.6592)))

    return write_miniai_binary(
        filepath=filepath,
        arch=ARCH_CLIP,
        hidden_dim=H,
        num_layers=L,
        num_heads=NH,
        intermediate_dim=I,
        vocab_size=V,
        max_seq_len=77,
        num_dec_layers=L,
        num_dec_heads=NH,
        vocab_bytes=vocab_bytes,
        tensors=tensors
    )

