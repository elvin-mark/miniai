"""Audio architecture synthetic generators (Whisper, Kokoro TTS)."""

import math
import random
import struct

from miniai_format import (
    ARCH_WHISPER,
    ARCH_KOKORO,
    DTYPE_F32,
)
from synthetic.writer import float_bytes, q4_0_bytes, q8_0_bytes, write_miniai_binary


def gen_synthetic_whisper(filepath):
    """Generate synthetic Whisper speech-to-text encoder-decoder."""
    random.seed(42)
    H = 64
    L = 1
    NH = 2
    I = 128
    V = 64
    S = 128

    vocab_words = [
        "<|startoftranscript|>", "<|en|>", "<|transcribe|>",
        "<|notimestamps|>", "<|endoftranscript|>", "And", "so", "my",
        "fellow", "Americans", "ask", "not", "what", "your", "country"
    ]
    while len(vocab_words) < V:
        vocab_words.append(f"tok_{len(vocab_words)}")
    vocab_bytes = "\n".join(vocab_words).encode("utf-8") + b"\n#MERGES\n"

    tensors = []
    # Conv1/2 audio front-end
    tensors.append(("encoder.conv1.weight", [H, 80, 3], float_bytes(H * 80 * 3)))
    tensors.append(("encoder.conv1.bias", [H], float_bytes(H, val=0.0)))
    tensors.append(("encoder.conv2.weight", [H, H, 3], float_bytes(H * H * 3)))
    tensors.append(("encoder.conv2.bias", [H], float_bytes(H, val=0.0)))
    tensors.append(("encoder.embed_positions.weight", [1500, H], float_bytes(1500 * H)))

    # Encoder layer
    for l in range(L):
        tensors.append((f"encoder.layers.{l}.self_attn_layer_norm.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"encoder.layers.{l}.self_attn_layer_norm.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"encoder.layers.{l}.self_attn.q_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"encoder.layers.{l}.self_attn.q_proj.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"encoder.layers.{l}.self_attn.k_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"encoder.layers.{l}.self_attn.v_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"encoder.layers.{l}.self_attn.v_proj.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"encoder.layers.{l}.self_attn.out_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"encoder.layers.{l}.self_attn.out_proj.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"encoder.layers.{l}.final_layer_norm.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"encoder.layers.{l}.final_layer_norm.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"encoder.layers.{l}.fc1.weight", [I, H], float_bytes(I * H)))
        tensors.append((f"encoder.layers.{l}.fc1.bias", [I], float_bytes(I, val=0.0)))
        tensors.append((f"encoder.layers.{l}.fc2.weight", [H, I], float_bytes(H * I)))
        tensors.append((f"encoder.layers.{l}.fc2.bias", [H], float_bytes(H, val=0.0)))

    tensors.append(("encoder.layer_norm.weight", [H], float_bytes(H, val=1.0)))
    tensors.append(("encoder.layer_norm.bias", [H], float_bytes(H, val=0.0)))

    # Decoder
    tensors.append(("decoder.token_embedding.weight", [V, H], float_bytes(V * H)))
    tensors.append(("decoder.positional_embedding", [S, H], float_bytes(S * H)))

    for l in range(L):
        tensors.append((f"decoder.layers.{l}.self_attn_layer_norm.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"decoder.layers.{l}.self_attn_layer_norm.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"decoder.layers.{l}.self_attn.q_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"decoder.layers.{l}.self_attn.q_proj.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"decoder.layers.{l}.self_attn.k_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"decoder.layers.{l}.self_attn.v_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"decoder.layers.{l}.self_attn.v_proj.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"decoder.layers.{l}.self_attn.out_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"decoder.layers.{l}.self_attn.out_proj.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"decoder.layers.{l}.encoder_attn_layer_norm.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"decoder.layers.{l}.encoder_attn_layer_norm.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"decoder.layers.{l}.encoder_attn.q_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"decoder.layers.{l}.encoder_attn.q_proj.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"decoder.layers.{l}.encoder_attn.k_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"decoder.layers.{l}.encoder_attn.v_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"decoder.layers.{l}.encoder_attn.v_proj.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"decoder.layers.{l}.encoder_attn.out_proj.weight", [H, H], float_bytes(H * H)))
        tensors.append((f"decoder.layers.{l}.encoder_attn.out_proj.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"decoder.layers.{l}.final_layer_norm.weight", [H], float_bytes(H, val=1.0)))
        tensors.append((f"decoder.layers.{l}.final_layer_norm.bias", [H], float_bytes(H, val=0.0)))
        tensors.append((f"decoder.layers.{l}.fc1.weight", [I, H], float_bytes(I * H)))
        tensors.append((f"decoder.layers.{l}.fc1.bias", [I], float_bytes(I, val=0.0)))
        tensors.append((f"decoder.layers.{l}.fc2.weight", [H, I], float_bytes(H * I)))
        tensors.append((f"decoder.layers.{l}.fc2.bias", [H], float_bytes(H, val=0.0)))

    tensors.append(("decoder.layer_norm.weight", [H], float_bytes(H, val=1.0)))
    tensors.append(("decoder.layer_norm.bias", [H], float_bytes(H, val=0.0)))

    return write_miniai_binary(
        filepath=filepath,
        arch=ARCH_WHISPER,
        hidden_dim=H,
        num_layers=L,
        num_heads=NH,
        intermediate_dim=I,
        vocab_size=V,
        max_seq_len=S,
        num_dec_layers=L,
        num_dec_heads=NH,
        vocab_bytes=vocab_bytes,
        tensors=tensors
    )


def gen_synthetic_kokoro(filepath):
    """Generate synthetic Kokoro-82M neural Text-to-Speech model using offset sharing."""
    random.seed(42)
    H = 768
    L = 12
    NH = 12
    I = 2048
    V = 178
    S = 512
    dec_layers = 3
    dec_heads = 128

    # Vocabulary section: phonemes and miniature lexicon
    vocab_lines = ["#PHONEMES"]
    phoneme_chars = [
        "_", ";", ":", ",", ".", "!", "?", "\"", "(", ")", "\xca\xa8", " ",
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
        "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z"
    ]
    for i in range(V):
        sym = phoneme_chars[i] if i < len(phoneme_chars) else f"p{i}"
        vocab_lines.append(f"{i}\t{sym}")
    vocab_lines.append("#LEXICON")
    vocab_lines.append("hello\thɛloʊ")
    vocab_lines.append("world\twɜːld")
    vocab_bytes = "\n".join(vocab_lines).encode("utf-8") + b"\n"

    # Enumerate all required Kokoro tensor names
    tensor_names = set()

    # Voices
    tensor_names.add("voices.af_bella")

    # ALBERT (PL-BERT)
    tensor_names.update([
        "bert.embeddings.word_embeddings.weight",
        "bert.embeddings.position_embeddings.weight",
        "bert.embeddings.token_type_embeddings.weight",
        "bert.embeddings.LayerNorm.weight",
        "bert.embeddings.LayerNorm.bias",
        "bert.encoder.embedding_hidden_mapping_in.weight",
        "bert.encoder.embedding_hidden_mapping_in.bias",
        "bert.encoder.layer.attention.query.weight",
        "bert.encoder.layer.attention.query.bias",
        "bert.encoder.layer.attention.key.weight",
        "bert.encoder.layer.attention.key.bias",
        "bert.encoder.layer.attention.value.weight",
        "bert.encoder.layer.attention.value.bias",
        "bert.encoder.layer.attention.dense.weight",
        "bert.encoder.layer.attention.dense.bias",
        "bert.encoder.layer.attention.LayerNorm.weight",
        "bert.encoder.layer.attention.LayerNorm.bias",
        "bert.encoder.layer.ffn.weight",
        "bert.encoder.layer.ffn.bias",
        "bert.encoder.layer.ffn_output.weight",
        "bert.encoder.layer.ffn_output.bias",
        "bert.encoder.layer.full_layer_layer_norm.weight",
        "bert.encoder.layer.full_layer_layer_norm.bias",
        "bert_encoder.weight",
        "bert_encoder.bias",
    ])

    # Text encoder
    tensor_names.add("text_encoder.embedding.weight")
    for c in range(3):
        tensor_names.add(f"text_encoder.cnn.{c}.0.weight")
        tensor_names.add(f"text_encoder.cnn.{c}.0.bias")
        tensor_names.add(f"text_encoder.cnn.{c}.1.gamma")
        tensor_names.add(f"text_encoder.cnn.{c}.1.beta")
    tensor_names.update([
        "text_encoder.lstm.weight_ih_l0",
        "text_encoder.lstm.weight_hh_l0",
        "text_encoder.lstm.bias_ih_l0",
        "text_encoder.lstm.bias_hh_l0",
        "text_encoder.lstm.weight_ih_l0_reverse",
        "text_encoder.lstm.weight_hh_l0_reverse",
        "text_encoder.lstm.bias_ih_l0_reverse",
        "text_encoder.lstm.bias_hh_l0_reverse",
    ])

    # Predictor
    for layer in range(3):
        idx = 2 * layer
        tensor_names.add(f"predictor.text_encoder.lstms.{idx}.weight_ih_l0")
        tensor_names.add(f"predictor.text_encoder.lstms.{idx}.weight_hh_l0")
        tensor_names.add(f"predictor.text_encoder.lstms.{idx}.bias_ih_l0")
        tensor_names.add(f"predictor.text_encoder.lstms.{idx}.bias_hh_l0")
        tensor_names.add(f"predictor.text_encoder.lstms.{idx}.weight_ih_l0_reverse")
        tensor_names.add(f"predictor.text_encoder.lstms.{idx}.weight_hh_l0_reverse")
        tensor_names.add(f"predictor.text_encoder.lstms.{idx}.bias_ih_l0_reverse")
        tensor_names.add(f"predictor.text_encoder.lstms.{idx}.bias_hh_l0_reverse")
        fc_idx = 2 * layer + 1
        tensor_names.add(f"predictor.text_encoder.lstms.{fc_idx}.fc.weight")
        tensor_names.add(f"predictor.text_encoder.lstms.{fc_idx}.fc.bias")

    tensor_names.update([
        "predictor.lstm.weight_ih_l0",
        "predictor.lstm.weight_hh_l0",
        "predictor.lstm.bias_ih_l0",
        "predictor.lstm.bias_hh_l0",
        "predictor.lstm.weight_ih_l0_reverse",
        "predictor.lstm.weight_hh_l0_reverse",
        "predictor.lstm.bias_ih_l0_reverse",
        "predictor.lstm.bias_hh_l0_reverse",
        "predictor.duration_proj.linear_layer.weight",
        "predictor.duration_proj.linear_layer.bias",
        "predictor.shared.weight_ih_l0",
        "predictor.shared.weight_hh_l0",
        "predictor.shared.bias_ih_l0",
        "predictor.shared.bias_hh_l0",
        "predictor.shared.weight_ih_l0_reverse",
        "predictor.shared.weight_hh_l0_reverse",
        "predictor.shared.bias_ih_l0_reverse",
        "predictor.shared.bias_hh_l0_reverse",
        "predictor.F0_proj.weight",
        "predictor.F0_proj.bias",
        "predictor.N_proj.weight",
        "predictor.N_proj.bias",
    ])

    # Decoder and Generator
    tensor_names.update([
        "decoder.F0_conv.weight",
        "decoder.F0_conv.bias",
        "decoder.N_conv.weight",
        "decoder.N_conv.bias",
        "decoder.asr_res.0.weight",
        "decoder.asr_res.0.bias",
        "decoder.generator.m_source.l_linear.weight",
        "decoder.generator.m_source.l_linear.bias",
        "decoder.generator.noise_convs.0.weight",
        "decoder.generator.noise_convs.0.bias",
        "decoder.generator.ups.0.weight",
        "decoder.generator.ups.0.bias",
        "decoder.generator.noise_convs.1.weight",
        "decoder.generator.noise_convs.1.bias",
        "decoder.generator.ups.1.weight",
        "decoder.generator.ups.1.bias",
        "decoder.generator.conv_post.weight",
        "decoder.generator.conv_post.bias",
    ])

    resblk_prefixes = [
        "predictor.F0.0", "predictor.F0.1", "predictor.F0.2",
        "predictor.N.0", "predictor.N.1", "predictor.N.2",
        "decoder.encode",
        "decoder.decode.0", "decoder.decode.1", "decoder.decode.2", "decoder.decode.3"
    ]
    for prefix in resblk_prefixes:
        tensor_names.add(f"{prefix}.conv1x1.weight")
        tensor_names.add(f"{prefix}.norm1.fc.weight")
        tensor_names.add(f"{prefix}.norm1.fc.bias")
        tensor_names.add(f"{prefix}.pool.weight")
        tensor_names.add(f"{prefix}.pool.bias")
        tensor_names.add(f"{prefix}.conv1.weight")
        tensor_names.add(f"{prefix}.conv1.bias")
        tensor_names.add(f"{prefix}.norm2.fc.weight")
        tensor_names.add(f"{prefix}.norm2.fc.bias")
        tensor_names.add(f"{prefix}.conv2.weight")
        tensor_names.add(f"{prefix}.conv2.bias")

    resblock_prefixes = [
        "decoder.generator.noise_res.0",
        "decoder.generator.noise_res.1",
    ] + [f"decoder.generator.resblocks.{j}" for j in range(6)]
    for prefix in resblock_prefixes:
        for b in range(3):
            tensor_names.add(f"{prefix}.adain1.{b}.fc.weight")
            tensor_names.add(f"{prefix}.adain1.{b}.fc.bias")
            tensor_names.add(f"{prefix}.alpha1.{b}")
            tensor_names.add(f"{prefix}.convs1.{b}.weight")
            tensor_names.add(f"{prefix}.convs1.{b}.bias")
            tensor_names.add(f"{prefix}.adain2.{b}.fc.weight")
            tensor_names.add(f"{prefix}.adain2.{b}.fc.bias")
            tensor_names.add(f"{prefix}.alpha2.{b}")
            tensor_names.add(f"{prefix}.convs2.{b}.weight")
            tensor_names.add(f"{prefix}.convs2.{b}.bias")

    # Allocate shared zero-filled float buffer sized to the largest convolution (3.35M floats)
    num_floats = 3350000
    weight_data = bytearray(b"\x00" * (num_floats * 4))

    # Append 50 floats of -10.0f for duration projection bias so that
    # duration is clamped to 1 frame per token, executing in < 50 ms.
    dur_bias = struct.pack("<50f", *([-10.0] * 50))
    pad = (64 - (len(weight_data) % 64)) % 64
    if pad > 0:
        weight_data.extend(b"\x00" * pad)
    dur_bias_offset = len(weight_data)
    weight_data.extend(dur_bias)

    custom_entries = []
    for name in sorted(tensor_names):
        if name == "predictor.duration_proj.linear_layer.bias":
            custom_entries.append({
                "name": name,
                "dtype": DTYPE_F32,
                "ndim": 1,
                "shape": [50, 1, 1, 1],
                "offset": dur_bias_offset,
                "size_bytes": len(dur_bias)
            })
        else:
            custom_entries.append({
                "name": name,
                "dtype": DTYPE_F32,
                "ndim": 2,
                "shape": [1, 1, 1, 1],
                "offset": 0,
                "size_bytes": num_floats * 4
            })

    return write_miniai_binary(
        filepath=filepath,
        arch=ARCH_KOKORO,
        hidden_dim=H,
        num_layers=L,
        num_heads=NH,
        intermediate_dim=I,
        vocab_size=V,
        max_seq_len=S,
        num_dec_layers=dec_layers,
        num_dec_heads=dec_heads,
        vocab_bytes=vocab_bytes,
        custom_entries=custom_entries,
        custom_weight_data=weight_data
    )

