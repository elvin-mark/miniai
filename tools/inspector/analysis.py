"""Binary parsing, tensor auditing, and memory/parameter analysis for .miniai models."""

import array
import json
import math
import mmap
import os
import re
import struct
import sys
from typing import Any, Dict, List, Optional, Tuple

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
    ARCH_NAMES,
    ARCH_NANBEIGE,
    ARCH_QWEN3,
    ARCH_SMOLVLM,
    ARCH_VIT,
    ARCH_WHISPER,
    ARCH_YOLOS,
    BLOCK_SIZE,
    DTYPE_F32,
    DTYPE_NAMES,
    DTYPE_Q4_0,
    DTYPE_Q8_0,
    HEADER_FORMAT,
    HEADER_SIZE,
    MINIAI_MAGIC,
    MINIAI_VERSION,
    TENSOR_ENTRY_SIZE,
    unpack_header,
    unpack_tensor_entry,
)

KNOWN_SPECIAL_TOKENS = [
    # General / ChatML / LLaMA-3
    "<|im_start|>",
    "<|im_end|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<|endoftext|>",
    "<s>",
    "</s>",
    "<unk>",
    "<pad>",
    # BERT / ModernBERT
    "[CLS]",
    "[SEP]",
    "[PAD]",
    "[UNK]",
    "[MASK]",
    # Whisper
    "<|startoftranscript|>",
    "<|transcribe|>",
    "<|translate|>",
    "<|notimestamps|>",
    "<|nospeech|>",
]


def format_bytes(num_bytes: int) -> str:
    """Format byte count into human readable string (B, KB, MB, GB)."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    elif num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024.0:.2f} KB"
    elif num_bytes < 1024 * 1024 * 1024:
        return f"{num_bytes / (1024.0 * 1024.0):.2f} MB"
    else:
        return f"{num_bytes / (1024.0 * 1024.0 * 1024.0):.2f} GB"


def format_params(num_params: int) -> str:
    """Format parameter count (K, M, B)."""
    if num_params < 1_000:
        return str(num_params)
    elif num_params < 1_000_000:
        return f"{num_params / 1_000.0:.2f} K"
    elif num_params < 1_000_000_000:
        return f"{num_params / 1_000_000.0:.2f} M"
    else:
        return f"{num_params / 1_000_000_000.0:.2f} B"


def estimate_scratch_arena_size(header: Dict[str, Any]) -> int:
    """Calculate expected scratch arena allocation matching src/core/model_loader.c."""
    arch = header["arch"]
    s = header["max_seq_len"] if header["max_seq_len"] > 0 else 2048
    h = header["hidden_dim"] if header["hidden_dim"] > 0 else 768
    inter = header["intermediate_dim"] if header["intermediate_dim"] > 0 else (4 * h)
    heads = header["num_heads"] if header["num_heads"] > 0 else 12

    if arch == ARCH_BERT:
        needed = (6 * s * h + heads * s * s + s * inter) * 4
        return max(16 * 1024 * 1024, needed + (8 * 1024 * 1024))
    elif arch in (ARCH_GPT2, ARCH_LLAMA, ARCH_QWEN3, ARCH_LFM3, ARCH_LFM2_MOE, ARCH_NANBEIGE):
        eff_s = min(s, 2048)
        prefill_act = (3 * h + 2 * inter + heads) * eff_s * 4
        return max(32 * 1024 * 1024, prefill_act + (16 * 1024 * 1024))
    elif arch in (ARCH_VIT, ARCH_CLIP):
        return 16 * 1024 * 1024
    elif arch == ARCH_KOKORO:
        return 96 * 1024 * 1024
    elif arch == ARCH_WHISPER:
        return 128 * 1024 * 1024
    elif arch in (ARCH_YOLOS, ARCH_SMOLVLM):
        return 256 * 1024 * 1024
    elif arch == ARCH_MODERNBERT:
        eff_s = min(s, 2048)
        needed = (8 * eff_s * h + heads * eff_s * eff_s + eff_s * 2 * inter) * 4
        return max(128 * 1024 * 1024, needed + (32 * 1024 * 1024))
    return 64 * 1024 * 1024



class TermColor:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled and sys.stdout.isatty()

    def _c(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def bold(self, text: str) -> str: return self._c("1", text)
    def dim(self, text: str) -> str: return self._c("2", text)
    def cyan(self, text: str) -> str: return self._c("36", text)
    def green(self, text: str) -> str: return self._c("32", text)
    def yellow(self, text: str) -> str: return self._c("33", text)
    def red(self, text: str) -> str: return self._c("31", text)
    def blue(self, text: str) -> str: return self._c("34", text)
    def magenta(self, text: str) -> str: return self._c("35", text)
    def bold_green(self, text: str) -> str: return self._c("1;32", text)
    def bold_yellow(self, text: str) -> str: return self._c("1;33", text)
    def bold_red(self, text: str) -> str: return self._c("1;31", text)
    def bold_cyan(self, text: str) -> str: return self._c("1;36", text)


class ModelAnalyzer:
    def __init__(self, filepath: str, color: bool = True):
        self.filepath = filepath
        self.filesize = os.path.getsize(filepath) if os.path.exists(filepath) else 0
        self.c = TermColor(enabled=color)
        self.header: Dict[str, Any] = {}
        self.tensors: List[Dict[str, Any]] = []
        self.vocab_info: Dict[str, Any] = {}
        self.sections: List[Dict[str, Any]] = []
        self.audit_results: List[Dict[str, Any]] = []
        self.critical_errors: List[str] = []
        self.warnings: List[str] = []

    def load_and_parse(self) -> bool:
        """Parse binary container header, sections, and tensor index table."""
        if not os.path.exists(self.filepath):
            self.critical_errors.append(f"File not found: {self.filepath}")
            return False

        if self.filesize < HEADER_SIZE:
            self.critical_errors.append(
                f"File truncated ({self.filesize} bytes), smaller than miniai header ({HEADER_SIZE} bytes)"
            )
            return False

        with open(self.filepath, "rb") as f:
            header_bytes = f.read(HEADER_SIZE)
            fields = struct.unpack(HEADER_FORMAT, header_bytes)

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
                self.critical_errors.append(
                    f"Invalid magic 0x{magic:08X} (expected 0x{MINIAI_MAGIC:08X} 'MIAI'). Not a .miniai model!"
                )
                return False

            if version != MINIAI_VERSION:
                self.warnings.append(f"Header version {version} differs from engine version {MINIAI_VERSION}")

            self.header = {
                "magic": hex(magic),
                "version": version,
                "arch": arch,
                "arch_name": ARCH_NAMES.get(arch, f"Unknown ({arch})"),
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

            # Architecture-specific interpretations
            if arch in (ARCH_LLAMA, ARCH_SMOLVLM, ARCH_QWEN3, ARCH_LFM3, ARCH_LFM2_MOE, ARCH_NANBEIGE):
                self.header["kv_heads"] = num_decoder_heads if num_decoder_heads > 0 else num_heads
                self.header["rope_theta"] = float(num_decoder_layers) if num_decoder_layers > 0 else 10000.0
                self.header["gqa_factor"] = (
                    self.header["num_heads"] // self.header["kv_heads"]
                    if self.header["kv_heads"] > 0
                    else 1
                )

            # Record and validate section layout
            self._parse_sections()

            # Parse vocabulary preview
            self._parse_vocabulary(f)

            # Parse tensor index table
            self._parse_tensor_table(f)

        return len(self.critical_errors) == 0

    def _parse_sections(self):
        """Build and validate memory section map."""
        expected_size = self.header["weights_offset"] + self.header["weights_size_bytes"]
        if self.filesize < expected_size:
            self.critical_errors.append(
                f"File is truncated: actual size {format_bytes(self.filesize)} < required size {format_bytes(expected_size)}"
            )

        self.sections = [
            {
                "name": "Header (miniai_file_header_t)",
                "offset": 0,
                "size_bytes": HEADER_SIZE,
                "aligned_64": True,
                "requires_alignment": True,
            },
            {
                "name": "Vocabulary Section",
                "offset": self.header["vocab_offset"],
                "size_bytes": self.header["vocab_size_bytes"],
                "aligned_64": (self.header["vocab_offset"] % 64 == 0),
                "requires_alignment": False,
            },
            {
                "name": "Mel Filterbank / Audio Section",
                "offset": self.header["mel_offset"],
                "size_bytes": self.header["mel_size_bytes"],
                "aligned_64": (self.header["mel_offset"] % 64 == 0),
                "requires_alignment": False,
            },
            {
                "name": "Tensor Table Index",
                "offset": self.header["tensor_table_offset"],
                "size_bytes": self.header["num_tensors"] * TENSOR_ENTRY_SIZE,
                "aligned_64": (self.header["tensor_table_offset"] % 64 == 0),
                "requires_alignment": True,
            },
            {
                "name": "Weights Section",
                "offset": self.header["weights_offset"],
                "size_bytes": self.header["weights_size_bytes"],
                "aligned_64": (self.header["weights_offset"] % 64 == 0),
                "requires_alignment": True,
            },
        ]

        # Verify weights alignment invariant
        if self.header["weights_offset"] % 64 != 0:
            self.critical_errors.append(
                f"Weights offset {self.header['weights_offset']} is NOT 64-byte aligned (modulo: {self.header['weights_offset'] % 64})"
            )

    def _parse_vocabulary(self, f):
        """Extract vocabulary stats, merges, and identify special tokens."""
        v_offset = self.header["vocab_offset"]
        v_size = self.header["vocab_size_bytes"]
        if v_size == 0 or v_offset >= self.filesize:
            self.vocab_info = {"type": "None", "token_count": 0, "tokens": [], "special_tokens": {}}
            return

        f.seek(v_offset)
        v_bytes = f.read(min(v_size, self.filesize - v_offset))

        v_type = "WordPiece / Line-Delimited"
        merges_count = 0
        lexicon_count = 0
        tokens_part = v_bytes

        if b"#MERGES\n" in v_bytes:
            v_type = "BPE (Byte-Pair Encoding)"
            parts = v_bytes.split(b"#MERGES\n", 1)
            tokens_part = parts[0]
            merges_count = len(parts[1].split(b"\n")) - 1
        elif b"#PHONEMES\n" in v_bytes:
            v_type = "Kokoro Phonemes + Lexicon"
            p_split = v_bytes.split(b"#PHONEMES\n", 1)[1]
            if b"#LEXICON\n" in p_split:
                p_part, lex_part = p_split.split(b"#LEXICON\n", 1)
                lexicon_count = len([l for l in lex_part.split(b"\n") if l.strip()])
                tokens_part = p_part
            else:
                tokens_part = p_split
        elif self.header["arch"] in (4, 6):  # YOLOS, ViT
            v_type = "Class Labels"

        raw_lines = tokens_part.split(b"\n")
        tokens = [line.decode("utf-8", errors="replace") for line in raw_lines if line]

        # Resolve special tokens
        special_found = {}
        for s in KNOWN_SPECIAL_TOKENS:
            try:
                idx = tokens.index(s)
                special_found[s] = idx
            except ValueError:
                pass

        self.vocab_info = {
            "type": v_type,
            "token_count": len(tokens),
            "merges_count": merges_count,
            "lexicon_count": lexicon_count,
            "first_tokens": tokens[:10],
            "last_tokens": tokens[-10:] if len(tokens) >= 10 else tokens,
            "special_tokens": special_found,
        }

    def _parse_tensor_table(self, f):
        """Read all tensor descriptors from the tensor table."""
        t_offset = self.header["tensor_table_offset"]
        num_t = self.header["num_tensors"]

        if t_offset + num_t * TENSOR_ENTRY_SIZE > self.filesize:
            self.critical_errors.append(
                f"Tensor table extends beyond file boundary ({t_offset + num_t * TENSOR_ENTRY_SIZE} > {self.filesize})"
            )
            return

        f.seek(t_offset)
        self.tensors = []
        for i in range(num_t):
            entry_bytes = f.read(TENSOR_ENTRY_SIZE)
            name_raw = entry_bytes[:64].split(b"\x00")[0]
            name = name_raw.decode("utf-8", errors="replace")
            dtype, ndim = struct.unpack("<II", entry_bytes[64:72])
            shape = list(struct.unpack("<qqqq", entry_bytes[72:104]))
            offset, size_bytes = struct.unpack("<QQ", entry_bytes[104:120])

            eff_shape = shape[:ndim]
            num_elements = 1
            for s in eff_shape:
                num_elements *= s

            self.tensors.append(
                {
                    "index": i,
                    "name": name,
                    "dtype": dtype,
                    "dtype_name": DTYPE_NAMES.get(dtype, f"UNK({dtype})"),
                    "ndim": ndim,
                    "shape": eff_shape,
                    "num_elements": num_elements,
                    "offset": offset,
                    "size_bytes": size_bytes,
                }
            )

    def audit(self, full_scan: bool = False, filter_regex: Optional[str] = None) -> bool:
        """Scan tensor weights for NaN, Inf, sparsity, and numerical degeneration."""
        if not self.tensors:
            return False

        self.audit_results = []
        w_base = self.header["weights_offset"]
        w_size = self.header["weights_size_bytes"]

        pattern = re.compile(filter_regex, re.IGNORECASE) if filter_regex else None

        with open(self.filepath, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                for t in self.tensors:
                    if pattern and not pattern.search(t["name"]):
                        continue

                    res = self._audit_single_tensor(mm, w_base, w_size, t, full_scan)
                    self.audit_results.append(res)
            finally:
                mm.close()

        has_critical = any(r["status"] == "FAIL" for r in self.audit_results)
        return not has_critical

    def _audit_single_tensor(
        self, mm: mmap.mmap, w_base: int, w_size: int, tensor: Dict[str, Any], full_scan: bool
    ) -> Dict[str, Any]:
        """Perform deep numerical inspection on a single tensor."""
        name = tensor["name"]
        dtype = tensor["dtype"]
        num_el = tensor["num_elements"]
        off = tensor["offset"]
        sz = tensor["size_bytes"]

        errors: List[str] = []
        warnings: List[str] = []
        stats: Dict[str, Any] = {}

        # 1. Structural Checks
        if off % 64 != 0:
            errors.append(f"Offset {off} not 64-byte aligned (mod 64 = {off % 64})")

        if off + sz > w_size:
            errors.append(f"Tensor offset {off} + size {sz} exceeds weights size {w_size}")

        abs_start = w_base + off
        abs_end = abs_start + sz
        if abs_end > len(mm):
            errors.append(f"Tensor end {abs_end} extends past end of file {len(mm)}")
            return {
                "name": name,
                "status": "FAIL",
                "errors": errors,
                "warnings": warnings,
                "stats": stats,
            }

        # 2. Expected Size Verification
        if dtype in (0, 3):  # F32 or I32
            expected_sz = num_el * 4
            if sz != expected_sz:
                errors.append(f"Size mismatch: expected {expected_sz} B ({num_el}*4), got {sz} B")
        elif dtype == 1:  # Q8_0
            expected_blocks = (num_el + BLOCK_SIZE - 1) // BLOCK_SIZE
            expected_sz = expected_blocks * 36
            if sz != expected_sz:
                errors.append(f"Size mismatch: expected {expected_sz} B ({expected_blocks}*36), got {sz} B")
        elif dtype == 2:  # Q4_0
            expected_blocks = (num_el + BLOCK_SIZE - 1) // BLOCK_SIZE
            expected_sz = expected_blocks * 20
            if sz != expected_sz:
                errors.append(f"Size mismatch: expected {expected_sz} B ({expected_blocks}*20), got {sz} B")

        raw_bytes = mm[abs_start:abs_end]

        # 3. Numerical Checks
        if dtype == 0:  # F32
            arr = array.array("f")
            arr.frombytes(raw_bytes)
            n_vals = len(arr)

            # High-speed C-level accumulation for NaN / Inf detection
            s = sum(arr)
            if math.isnan(s) or math.isinf(s):
                nan_count = sum(1 for x in arr if math.isnan(x))
                inf_count = sum(1 for x in arr if math.isinf(x))
                if nan_count > 0:
                    errors.append(f"CRITICAL: {nan_count} NaN values detected!")
                if inf_count > 0:
                    errors.append(f"CRITICAL: {inf_count} Inf values detected!")

            # Fast zero count
            z_count = arr.count(0.0)
            z_pct = (z_count / n_vals) * 100.0 if n_vals > 0 else 0.0

            # Min / Max calculation
            # Note: if NaN is present, min/max in python may be polluted, clean if needed
            valid_vals = [x for x in arr if not (math.isnan(x) or math.isinf(x))] if errors else arr
            min_v = min(valid_vals) if valid_vals else 0.0
            max_v = max(valid_vals) if valid_vals else 0.0
            mean_v = (s / n_vals) if (valid_vals and not errors) else 0.0

            stats = {
                "min": min_v,
                "max": max_v,
                "mean": mean_v,
                "zeros_pct": z_pct,
            }

            # Abnormal Sparsity Warning (exclude intentional biases or padding)
            if z_pct > 95.0 and num_el > 128 and not ("bias" in name or "norm" in name):
                warnings.append(f"Suspiciously high zero-sparsity: {z_pct:.1f}% zeros")

            # Extreme values warning (unusual in normalized transformer weights)
            if max(abs(min_v), abs(max_v)) > 1000.0 and not ("scale" in name or "logit" in name):
                warnings.append(f"Extremely large weight values: range [{min_v:.2f}, {max_v:.2f}]")

        elif dtype == 1:  # Q8_0
            num_blocks = len(raw_bytes) // 36
            # Sample or full scan
            step = 1 if (full_scan or num_blocks <= 10000) else max(1, num_blocks // 5000)
            scales = []
            bad_scales = 0
            deg_scales = 0

            for b in range(0, num_blocks, step):
                b_off = b * 36
                d = struct.unpack("<f", raw_bytes[b_off : b_off + 4])[0]
                if math.isnan(d) or math.isinf(d):
                    bad_scales += 1
                elif d <= 0.0:
                    deg_scales += 1
                else:
                    scales.append(d)

            if bad_scales > 0:
                errors.append(f"CRITICAL: {bad_scales} non-finite scales (NaN/Inf) detected in Q8_0 blocks")
            if deg_scales > 0:
                errors.append(f"CRITICAL: {deg_scales} non-positive scales (<= 0) detected in Q8_0 blocks")

            if scales:
                stats = {
                    "min_scale": min(scales),
                    "max_scale": max(scales),
                    "sampled_blocks": len(scales),
                    "total_blocks": num_blocks,
                }

        elif dtype == 2:  # Q4_0
            num_blocks = len(raw_bytes) // 20
            step = 1 if (full_scan or num_blocks <= 10000) else max(1, num_blocks // 5000)
            scales = []
            bad_scales = 0

            for b in range(0, num_blocks, step):
                b_off = b * 20
                d = struct.unpack("<f", raw_bytes[b_off : b_off + 4])[0]
                if math.isnan(d) or math.isinf(d):
                    bad_scales += 1
                else:
                    scales.append(d)

            if bad_scales > 0:
                errors.append(f"CRITICAL: {bad_scales} non-finite scales (NaN/Inf) detected in Q4_0 blocks")

            if scales:
                stats = {
                    "min_scale": min(scales),
                    "max_scale": max(scales),
                    "sampled_blocks": len(scales),
                    "total_blocks": num_blocks,
                }

        status = "FAIL" if errors else ("WARN" if warnings else "PASS")
        return {
            "name": name,
            "status": status,
            "errors": errors,
            "warnings": warnings,
            "stats": stats,
        }

    def get_parameter_distribution(self) -> Dict[str, Any]:
        """Group all tensors into architectural functional blocks and compute parameter & memory breakdown."""
        groups = {
            "Embeddings": {"params": 0, "bytes": 0, "count": 0},
            "Attention": {"params": 0, "bytes": 0, "count": 0},
            "Feed-Forward (MLP)": {"params": 0, "bytes": 0, "count": 0},
            "Normalization": {"params": 0, "bytes": 0, "count": 0},
            "Output / Projection": {"params": 0, "bytes": 0, "count": 0},
            "Vision / Audio Backbone": {"params": 0, "bytes": 0, "count": 0},
            "Other / Auxiliary": {"params": 0, "bytes": 0, "count": 0},
        }

        for t in self.tensors:
            n = t["name"].lower()
            if any(k in n for k in ["embed", "cls_token", "detection_tokens", "patch_embedding", "position_embedding", "token_type", "wte", "wpe"]):
                grp = "Embeddings"
            elif any(k in n for k in ["self_attn", "attn", "q_proj", "k_proj", "v_proj", "o_proj", "query", "key", "value", "c_attn", "c_proj", "cross_attn", "encoder_attn", "attention.dense", "q_lin", "k_lin", "v_lin", "out_lin"]):
                grp = "Attention"
            elif any(k in n for k in ["mlp", "gate_proj", "up_proj", "down_proj", "fc1", "fc2", "c_fc", "intermediate", "output.dense", "ffn", "ffn_output"]):
                grp = "Feed-Forward (MLP)"
            elif any(k in n for k in ["norm", "ln", "gamma", "beta"]):
                grp = "Normalization"
            elif any(k in n for k in ["lm_head", "classifier", "qa_outputs", "bbox", "pooler", "proj_out", "connector", "projection"]):
                grp = "Output / Projection"
            elif any(k in n for k in ["conv", "istft", "resblock", "prosody", "predictor", "voice", "generator", "asr_res", "ups", "adain", "alpha", "noise_res", "lstm"]):
                grp = "Vision / Audio Backbone"
            else:
                grp = "Other / Auxiliary"

            groups[grp]["params"] += t["num_elements"]
            groups[grp]["bytes"] += t["size_bytes"]
            groups[grp]["count"] += 1

        total_params = sum(g["params"] for g in groups.values())
        total_bytes = sum(g["bytes"] for g in groups.values())

        for g in groups.values():
            g["params_pct"] = (g["params"] / total_params * 100.0) if total_params > 0 else 0.0
            g["bytes_pct"] = (g["bytes"] / total_bytes * 100.0) if total_bytes > 0 else 0.0

        return {
            "total_parameters": total_params,
            "total_bytes": total_bytes,
            "groups": {k: v for k, v in groups.items() if v["count"] > 0},
        }

    def get_kv_cache_footprint(self) -> Dict[str, Any]:
        """Compute exact per-token and context-scaling memory requirements for the KV cache."""
        hdr = self.header
        arch = hdr["arch"]
        h = hdr["hidden_dim"]
        n_q = hdr["num_heads"] if hdr["num_heads"] > 0 else 1
        d_head = h // n_q if n_q > 0 else 64

        if arch in (1, 3, 8):  # GPT-2, LLaMA, SmolVLM
            n_layers = hdr["num_layers"]
            n_kv = hdr.get("kv_heads", n_q)
            gqa_factor = n_q // n_kv if n_kv > 0 else 1
            floats_per_tok = 2 * n_layers * n_kv * d_head
            bytes_fp32 = floats_per_tok * 4
            bytes_q8 = int(floats_per_tok * (36 / 32))

            ctx_lengths = [128, 512, 1024, 2048, 4096, 8192]
            ctx_table = []
            for ctx in ctx_lengths:
                ctx_table.append({
                    "tokens": ctx,
                    "fp32_bytes": ctx * bytes_fp32,
                    "q8_bytes": ctx * bytes_q8,
                })

            return {
                "is_autoregressive": True,
                "attention_type": f"Grouped-Query Attention (GQA, {gqa_factor}x sharing)" if gqa_factor > 1 else "Multi-Head Attention (MHA)",
                "num_layers": n_layers,
                "query_heads": n_q,
                "kv_heads": n_kv,
                "gqa_factor": gqa_factor,
                "head_dim": d_head,
                "floats_per_token": floats_per_tok,
                "bytes_per_token_fp32": bytes_fp32,
                "bytes_per_token_q8_0": bytes_q8,
                "context_table": ctx_table,
            }
        elif arch == 2:  # Whisper
            n_layers = hdr["num_decoder_layers"] if hdr["num_decoder_layers"] > 0 else hdr["num_layers"]
            n_heads = hdr["num_decoder_heads"] if hdr["num_decoder_heads"] > 0 else hdr["num_heads"]
            d_head = h // n_heads if n_heads > 0 else 64
            floats_per_tok = 2 * n_layers * n_heads * d_head
            bytes_fp32 = floats_per_tok * 4
            bytes_q8 = int(floats_per_tok * (36 / 32))

            # Cross-attention cache is fixed for 1500 acoustic frames (30s audio)
            cross_attn_floats = 2 * n_layers * n_heads * 1500 * d_head
            cross_attn_bytes = cross_attn_floats * 4
            cross_attn_q8 = int(cross_attn_floats * (36 / 32))

            ctx_lengths = [64, 128, 256, 448]
            ctx_table = []
            for ctx in ctx_lengths:
                ctx_table.append({
                    "tokens": ctx,
                    "fp32_bytes": (ctx * bytes_fp32) + cross_attn_bytes,
                    "q8_bytes": (ctx * bytes_q8) + cross_attn_q8,
                })

            return {
                "is_autoregressive": True,
                "attention_type": "Whisper Decoder Cross+Self Attention",
                "num_layers": n_layers,
                "query_heads": n_heads,
                "kv_heads": n_heads,
                "gqa_factor": 1,
                "head_dim": d_head,
                "floats_per_token": floats_per_tok,
                "bytes_per_token_fp32": bytes_fp32,
                "bytes_per_token_q8_0": bytes_q8,
                "cross_attention_fixed_ram": cross_attn_bytes,
                "context_table": ctx_table,
            }
        else:
            s = hdr["max_seq_len"] if hdr["max_seq_len"] > 0 else 512
            score_matrix_bytes = n_q * s * s * 4
            return {
                "is_autoregressive": False,
                "description": "Bidirectional full-sequence model (No autoregressive KV cache required — O(1) step memory footprint)",
                "score_matrix_ram": score_matrix_bytes,
                "max_seq_len": s,
            }

    def to_json(self) -> str:
        """Produce machine-readable JSON summary for CI/CD automation."""
        return json.dumps(
            {
                "file": {
                    "path": self.filepath,
                    "size_bytes": self.filesize,
                },
                "header": self.header,
                "sections": self.sections,
                "vocabulary": self.vocab_info,
                "tensors": self.tensors,
                "parameter_distribution": self.get_parameter_distribution(),
                "kv_cache_footprint": self.get_kv_cache_footprint(),
                "audit": {
                    "executed": len(self.audit_results) > 0,
                    "passed": sum(1 for r in self.audit_results if r["status"] == "PASS"),
                    "warnings": sum(1 for r in self.audit_results if r["status"] == "WARN"),
                    "failures": sum(1 for r in self.audit_results if r["status"] == "FAIL"),
                    "results": self.audit_results,
                },
            },
            indent=2,
        )
