"""Shared binary serialization and synthetic tensor helpers."""

import os
import random
import struct

from miniai_format import (
    DTYPE_F32,
    DTYPE_Q4_0,
    DTYPE_Q8_0,
    TENSOR_ENTRY_SIZE,
    align_to,
    pack_header,
    pack_tensor_entry,
)


def float_bytes(n_elements, val=None, scale=0.02):
    """Generate little-endian float32 bytes."""
    if val is not None:
        return struct.pack(f'<{n_elements}f', *([val] * n_elements))
    vals = [random.uniform(-scale, scale) for _ in range(n_elements)]
    return struct.pack(f'<{n_elements}f', *vals)


def q8_0_bytes(n_elements, scale=0.01):
    """Generate Q8_0 blocks (scale: float32, 32 x int8)."""
    assert n_elements % 32 == 0, f"n_elements {n_elements} must be multiple of 32"
    out = bytearray()
    num_blocks = n_elements // 32
    for _ in range(num_blocks):
        out.extend(struct.pack('<f', scale))
        quants = [random.randint(-15, 15) for _ in range(32)]
        out.extend(struct.pack('<32b', *quants))
    return bytes(out)


def q4_0_bytes(n_elements, scale=-0.01):
    """Generate Q4_0 blocks (scale: float32, 16 bytes for 32 x 4-bit nibbles)."""
    assert n_elements % 32 == 0, f"n_elements {n_elements} must be multiple of 32"
    out = bytearray()
    num_blocks = n_elements // 32
    for _ in range(num_blocks):
        out.extend(struct.pack('<f', scale))
        nibbles = [random.randint(0, 15) for _ in range(32)]
        packed = bytearray(16)
        for i in range(16):
            packed[i] = (nibbles[i] & 0x0F) | ((nibbles[i + 16] & 0x0F) << 4)
        out.extend(packed)
    return bytes(out)


def write_miniai_binary(
    filepath,
    arch,
    hidden_dim,
    num_layers,
    num_heads,
    intermediate_dim,
    vocab_size,
    max_seq_len,
    num_dec_layers=0,
    num_dec_heads=0,
    layer_norm_eps=1e-5,
    vocab_bytes=b"",
    mel_bytes=b"",
    tensors=None,
    weight_dtype=DTYPE_F32,
    custom_entries=None,
    custom_weight_data=None
):
    """Serialize header, vocab, mel, tensor table, and 64-byte aligned weights."""
    if custom_entries is not None and custom_weight_data is not None:
        tensor_entries = custom_entries
        weight_data = custom_weight_data
    else:
        if tensors is None:
            tensors = []

        # 1. Prepare weights buffer with 64-byte alignment
        weight_data = bytearray()
        tensor_entries = []

        for item in tensors:
            if len(item) == 4:
                name, shape, raw_bytes, dtype = item
            else:
                name, shape, raw_bytes = item
                dtype = DTYPE_F32
            offset = len(weight_data)
            pad = (64 - (offset % 64)) % 64
            if pad > 0:
                weight_data.extend(b'\x00' * pad)
                offset += pad
            weight_data.extend(raw_bytes)
            size_bytes = len(raw_bytes)

            full_shape = [1, 1, 1, 1]
            for i, s in enumerate(shape[:4]):
                full_shape[i] = s

            tensor_entries.append({
                "name": name,
                "dtype": dtype,
                "ndim": len(shape),
                "shape": full_shape,
                "offset": offset,
                "size_bytes": size_bytes
            })

    # 2. Header and section offsets (matching miniai_file_header_t layout)
    header_size = 112
    vocab_offset = header_size
    vocab_size_bytes = len(vocab_bytes)

    mel_offset = vocab_offset + vocab_size_bytes
    mel_size_bytes = len(mel_bytes)

    tensor_table_offset = align_to(mel_offset + mel_size_bytes, 64)
    num_tensors = len(tensor_entries)
    table_size = num_tensors * TENSOR_ENTRY_SIZE

    weights_offset = align_to(tensor_table_offset + table_size, 64)
    weights_size_bytes = len(weight_data)

    header_data = pack_header(
        arch=arch,
        weight_dtype=weight_dtype,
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

    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, "wb") as f:
        f.write(header_data)
        if vocab_bytes:
            f.write(vocab_bytes)
        if mel_bytes:
            f.write(mel_bytes)

        pos = f.tell()
        if pos < tensor_table_offset:
            f.write(b'\x00' * (tensor_table_offset - pos))

        for entry in tensor_entries:
            f.write(pack_tensor_entry(
                name=entry["name"],
                dtype=entry["dtype"],
                ndim=entry["ndim"],
                shape=entry["shape"],
                offset=entry["offset"],
                size_bytes=entry["size_bytes"],
            ))

        pos = f.tell()
        if pos < weights_offset:
            f.write(b'\x00' * (weights_offset - pos))

        f.write(weight_data)

    return os.path.getsize(filepath)

