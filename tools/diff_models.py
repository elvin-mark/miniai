#!/usr/bin/env python3
"""
miniai — Model Quantization Diff & Precision Loss Profiler
======================================================================
Compares two .miniai binary model files (e.g. FP32 baseline vs Q8_0 or Q4_0 candidate):
  1. Dequantizes tensors on-the-fly and aligns weights by tensor name.
  2. Computes per-tensor Cosine Similarity, Signal-to-Noise Ratio (SNR in dB),
     Root-Mean-Squared Error (RMSE), and Max Absolute Error.
  3. Measures per-tensor and model-wide parameter compression ratios.
  4. Warns or fails on precision degradation below configurable thresholds.

Vectorized with NumPy when available, with a pure Python standard-library
fallback (zero external dependencies required).
"""

import sys
import os
import struct
import math
import re
import argparse
import json
import mmap
import array
from typing import Dict, List, Tuple, Any, Optional

# Ensure tools/ is in sys.path
TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from miniai_format import (
    MINIAI_MAGIC,
    MINIAI_VERSION,
    HEADER_FORMAT,
    HEADER_SIZE,
    TENSOR_ENTRY_SIZE,
    BLOCK_SIZE,
    ARCH_NAMES,
    ARCH_SHORT_NAMES,
    DTYPE_NAMES,
    read_header,
    read_tensor_table,
)

try:
    import numpy as np
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False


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
    def magenta(self, text: str) -> str: return self._c("35", text)
    def bold_green(self, text: str) -> str: return self._c("1;32", text)
    def bold_yellow(self, text: str) -> str: return self._c("1;33", text)
    def bold_red(self, text: str) -> str: return self._c("1;31", text)
    def bold_cyan(self, text: str) -> str: return self._c("1;36", text)


def format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    elif num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024.0:.2f} KB"
    elif num_bytes < 1024 * 1024 * 1024:
        return f"{num_bytes / (1024.0 * 1024.0):.2f} MB"
    else:
        return f"{num_bytes / (1024.0 * 1024.0 * 1024.0):.2f} GB"


def load_model_metadata(filepath: str) -> Dict[str, Any]:
    """Parse header and tensor table from a .miniai file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found: {filepath}")

    filesize = os.path.getsize(filepath)
    if filesize < HEADER_SIZE:
        raise ValueError(f"File truncated ({filesize} bytes), smaller than header ({HEADER_SIZE} bytes)")

    with open(filepath, "rb") as f:
        header = read_header(f)
        if not header:
            raise ValueError(f"Failed to parse valid .miniai header in {filepath}")
        header["filesize"] = filesize

        tensor_list = read_tensor_table(f, header)
        tensors = {t["name"]: t for t in tensor_list}

    return {
        "filepath": filepath,
        "header": header,
        "tensors": tensors,
        "tensor_list": tensor_list,
    }

    return {
        "filepath": filepath,
        "header": header,
        "tensors": tensors,
        "tensor_list": tensor_list,
    }


def dequantize_tensor_numpy(raw_bytes: bytes, dtype: int, num_elements: int) -> "np.ndarray":
    """Dequantize tensor data into a float32 1D numpy array."""
    if dtype == 0:  # F32
        return np.frombuffer(raw_bytes[:num_elements * 4], dtype=np.float32)
    elif dtype == 1:  # Q8_0
        n_blocks = len(raw_bytes) // 36
        dt = np.dtype([("scale", "<f4"), ("qs", "i1", (32,))])
        data = np.frombuffer(raw_bytes[:n_blocks * 36], dtype=dt)
        scales = data["scale"][:, None]
        quants = data["qs"].astype(np.float32)
        return (quants * scales).reshape(-1)[:num_elements]
    elif dtype == 2:  # Q4_0
        n_blocks = len(raw_bytes) // 20
        dt = np.dtype([("scale", "<f4"), ("qs", "u1", (16,))])
        data = np.frombuffer(raw_bytes[:n_blocks * 20], dtype=dt)
        scales = data["scale"][:, None]
        qs = data["qs"]
        q0 = ((qs & 0x0F).astype(np.int32) - 8).astype(np.float32)
        q1 = (((qs >> 4) & 0x0F).astype(np.int32) - 8).astype(np.float32)
        blk_elements = np.concatenate([q0, q1], axis=1)
        return (blk_elements * scales).reshape(-1)[:num_elements]
    elif dtype == 3:  # I32
        return np.frombuffer(raw_bytes[:num_elements * 4], dtype=np.int32).astype(np.float32)
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")


def dequantize_tensor_pure_python(raw_bytes: bytes, dtype: int, num_elements: int) -> "array.array":
    """Pure Python dequantization using built-in array module (fallback when numpy is absent)."""
    out = array.array("f", [0.0]) * num_elements
    if dtype == 0:  # F32
        arr = array.array("f")
        arr.frombytes(raw_bytes[:num_elements * 4])
        return arr
    elif dtype == 1:  # Q8_0
        n_blocks = len(raw_bytes) // 36
        idx = 0
        for b in range(n_blocks):
            b_off = b * 36
            d = struct.unpack("<f", raw_bytes[b_off : b_off + 4])[0]
            qs = array.array("b")
            qs.frombytes(raw_bytes[b_off + 4 : b_off + 36])
            for q in qs:
                if idx < num_elements:
                    out[idx] = q * d
                    idx += 1
        return out
    elif dtype == 2:  # Q4_0
        n_blocks = len(raw_bytes) // 20
        idx = 0
        for b in range(n_blocks):
            b_off = b * 20
            d = struct.unpack("<f", raw_bytes[b_off : b_off + 4])[0]
            qs = raw_bytes[b_off + 4 : b_off + 20]
            for i in range(16):
                byte = qs[i]
                q0 = (byte & 0x0F) - 8
                q1 = (byte >> 4) - 8
                if idx < num_elements:
                    out[idx] = q0 * d
                    idx += 1
                if idx + 15 < num_elements:
                    out[idx + 15] = q1 * d
            idx += 16
        return out
    elif dtype == 3:  # I32
        arr = array.array("i")
        arr.frombytes(raw_bytes[:num_elements * 4])
        return array.array("f", [float(x) for x in arr])
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")


def compute_metrics(
    raw_a: bytes, dtype_a: int, raw_b: bytes, dtype_b: int, num_elements: int
) -> Dict[str, float]:
    """Compute Cosine Similarity, SNR (dB), RMSE, and Max Absolute Error between two weights."""
    if HAVE_NUMPY:
        arr_a = dequantize_tensor_numpy(raw_a, dtype_a, num_elements)
        arr_b = dequantize_tensor_numpy(raw_b, dtype_b, num_elements)

        norm_a = float(np.linalg.norm(arr_a))
        norm_b = float(np.linalg.norm(arr_b))

        # Handle zero vectors (e.g. zero biases)
        if norm_a <= 1e-12 and norm_b <= 1e-12:
            return {
                "cos_sim": 1.0,
                "snr_db": float("inf"),
                "rmse": 0.0,
                "max_abs_err": 0.0,
                "norm_a": 0.0,
                "norm_b": 0.0,
            }

        dot = float(np.dot(arr_a, arr_b))
        cos_sim = dot / (norm_a * norm_b + 1e-15)
        cos_sim = max(-1.0, min(1.0, cos_sim))

        diff = arr_a - arr_b
        diff_sq_sum = float(np.sum(diff * diff))
        rmse = math.sqrt(diff_sq_sum / num_elements)
        max_abs_err = float(np.max(np.abs(diff)))

        norm_a_sq = norm_a * norm_a
        if diff_sq_sum <= 1e-15:
            snr_db = 100.0  # Perfect or near-lossless
        else:
            snr_db = 10.0 * math.log10(max(1e-15, norm_a_sq) / diff_sq_sum)

        return {
            "cos_sim": cos_sim,
            "snr_db": snr_db,
            "rmse": rmse,
            "max_abs_err": max_abs_err,
            "norm_a": norm_a,
            "norm_b": norm_b,
        }
    else:
        # Pure Python fallback
        arr_a = dequantize_tensor_pure_python(raw_a, dtype_a, num_elements)
        arr_b = dequantize_tensor_pure_python(raw_b, dtype_b, num_elements)

        dot = 0.0
        norm_a_sq = 0.0
        norm_b_sq = 0.0
        diff_sq_sum = 0.0
        max_abs_err = 0.0

        for a, b in zip(arr_a, arr_b):
            dot += a * b
            norm_a_sq += a * a
            norm_b_sq += b * b
            d = a - b
            diff_sq_sum += d * d
            ad = abs(d)
            if ad > max_abs_err:
                max_abs_err = ad

        norm_a = math.sqrt(norm_a_sq)
        norm_b = math.sqrt(norm_b_sq)

        if norm_a <= 1e-12 and norm_b <= 1e-12:
            return {
                "cos_sim": 1.0,
                "snr_db": float("inf"),
                "rmse": 0.0,
                "max_abs_err": 0.0,
                "norm_a": 0.0,
                "norm_b": 0.0,
            }

        cos_sim = dot / (norm_a * norm_b + 1e-15)
        cos_sim = max(-1.0, min(1.0, cos_sim))
        rmse = math.sqrt(diff_sq_sum / num_elements)

        if diff_sq_sum <= 1e-15:
            snr_db = 100.0
        else:
            snr_db = 10.0 * math.log10(max(1e-15, norm_a_sq) / diff_sq_sum)

        return {
            "cos_sim": cos_sim,
            "snr_db": snr_db,
            "rmse": rmse,
            "max_abs_err": max_abs_err,
            "norm_a": norm_a,
            "norm_b": norm_b,
        }


def run_model_diff(
    model_a_info: Dict[str, Any],
    model_b_info: Dict[str, Any],
    min_cos_sim: float = 0.99,
    min_snr: float = 18.0,
    filter_pattern: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare all matched tensors between Model A (baseline) and Model B (candidate)."""
    tensors_a = model_a_info["tensors"]
    tensors_b = model_b_info["tensors"]

    w_off_a = model_a_info["header"]["weights_offset"]
    w_off_b = model_b_info["header"]["weights_offset"]

    pat = re.compile(filter_pattern, re.IGNORECASE) if filter_pattern else None

    results = []
    matched_names = set(tensors_a.keys()).intersection(tensors_b.keys())
    missing_in_b = sorted(list(set(tensors_a.keys()) - set(tensors_b.keys())))
    extra_in_b = sorted(list(set(tensors_b.keys()) - set(tensors_a.keys())))

    # Open both files with mmap for zero-copy slice access
    with open(model_a_info["filepath"], "rb") as f_a, open(model_b_info["filepath"], "rb") as f_b, \
         mmap.mmap(f_a.fileno(), 0, access=mmap.ACCESS_READ) as mm_a, \
         mmap.mmap(f_b.fileno(), 0, access=mmap.ACCESS_READ) as mm_b:
        for name, t_a in model_a_info["tensors"].items():
            if name not in matched_names:
                continue
            if pat and not pat.search(name):
                continue

            t_b = tensors_b[name]

            # Shape parity check
            if t_a["shape"] != t_b["shape"]:
                results.append(
                    {
                        "name": name,
                        "status": "FAIL",
                        "error": f"Shape mismatch: {t_a['shape']} vs {t_b['shape']}",
                        "shape": t_a["shape"],
                        "dtype_a": t_a["dtype_name"],
                        "dtype_b": t_b["dtype_name"],
                        "size_a": t_a["size_bytes"],
                        "size_b": t_b["size_bytes"],
                        "compression_ratio": t_a["size_bytes"] / max(1, t_b["size_bytes"]),
                        "cos_sim": 0.0,
                        "snr_db": -99.0,
                        "rmse": 99.0,
                        "max_abs_err": 99.0,
                    }
                )
                continue

            raw_a = mm_a[w_off_a + t_a["offset"] : w_off_a + t_a["offset"] + t_a["size_bytes"]]
            raw_b = mm_b[w_off_b + t_b["offset"] : w_off_b + t_b["offset"] + t_b["size_bytes"]]

            metrics = compute_metrics(raw_a, t_a["dtype"], raw_b, t_b["dtype"], t_a["num_elements"])

            # Classification of fidelity
            cos_sim = metrics["cos_sim"]
            snr_db = metrics["snr_db"]

            # Tolerance for zero/near-zero tensors (e.g. biases initialized to 0.0)
            if metrics["norm_a"] <= 1e-9 and metrics["norm_b"] <= 1e-9:
                status = "PASS"
            elif cos_sim >= min_cos_sim and snr_db >= min_snr:
                status = "PASS"
            elif cos_sim >= (min_cos_sim - 0.02) and snr_db >= (min_snr - 4.0):
                status = "WARN"
            else:
                status = "FAIL"

            compression_ratio = t_a["size_bytes"] / max(1, t_b["size_bytes"])

            results.append(
                {
                    "name": name,
                    "index": t_a["index"],
                    "shape": t_a["shape"],
                    "num_elements": t_a["num_elements"],
                    "dtype_a": t_a["dtype_name"],
                    "dtype_b": t_b["dtype_name"],
                    "size_a": t_a["size_bytes"],
                    "size_b": t_b["size_bytes"],
                    "compression_ratio": compression_ratio,
                    "status": status,
                    "cos_sim": cos_sim,
                    "snr_db": snr_db,
                    "rmse": metrics["rmse"],
                    "max_abs_err": metrics["max_abs_err"],
                }
            )

    return {
        "results": results,
        "missing_in_b": missing_in_b,
        "extra_in_b": extra_in_b,
    }


def print_diff_report(
    model_a_info: Dict[str, Any],
    model_b_info: Dict[str, Any],
    diff_data: Dict[str, Any],
    sort_key: str = "index",
    reverse: bool = False,
    head: Optional[int] = None,
    tail: Optional[int] = None,
    summary_only: bool = False,
    use_color: bool = True,
):
    """Print beautifully styled terminal diff report."""
    c = TermColor(enabled=use_color)
    hdr_a = model_a_info["header"]
    hdr_b = model_b_info["header"]
    results = diff_data["results"]

    # Calculate overall compression and macro stats
    size_a = hdr_a["filesize"]
    size_b = hdr_b["filesize"]
    file_ratio = size_a / max(1, size_b)
    file_savings_pct = (1.0 - (size_b / max(1, size_a))) * 100.0

    w_size_a = hdr_a["weights_size_bytes"]
    w_size_b = hdr_b["weights_size_bytes"]
    weight_ratio = w_size_a / max(1, w_size_b)
    weight_savings_pct = (1.0 - (w_size_b / max(1, w_size_a))) * 100.0

    print()
    print(c.bold_cyan("╭─────────────────────────────────────────────────────────────────────────────╮"))
    print(c.bold_cyan("│") + c.bold("  miniai Model Quantization Diff & Precision Loss Profiler              ") + c.bold_cyan("│"))
    print(c.bold_cyan("╰─────────────────────────────────────────────────────────────────────────────╯"))

    print(c.bold("\n[1] Model Comparison Overview"))
    print(f"  • Baseline Model (A):  {c.cyan(model_a_info['filepath'])}")
    print(f"    - Arch / Format:     {hdr_a['arch_name']} | {c.magenta(hdr_a['weight_dtype_name'])}")
    print(f"    - File Size:         {format_bytes(size_a)} ({size_a:,} bytes)")
    print(f"    - Weights Size:      {format_bytes(w_size_a)}")

    print(f"\n  • Candidate Model (B): {c.cyan(model_b_info['filepath'])}")
    print(f"    - Arch / Format:     {hdr_b['arch_name']} | {c.magenta(hdr_b['weight_dtype_name'])}")
    print(f"    - File Size:         {format_bytes(size_b)} ({size_b:,} bytes)")
    print(f"    - Weights Size:      {format_bytes(w_size_b)}")

    print(f"\n  • Compression Factor:  {c.bold_green(f'{file_ratio:.2f}x')} overall ({file_savings_pct:.1f}% space savings)")
    print(f"  • Weights Reduction:   {c.bold_green(f'{weight_ratio:.2f}x')} ({format_bytes(w_size_a)} ➔ {format_bytes(w_size_b)})")

    # Warn on missing or mismatched tensors
    if diff_data["missing_in_b"]:
        print(c.bold_yellow(f"\n  ⚠ {len(diff_data['missing_in_b'])} tensor(s) present in A are missing in B:"))
        for m in diff_data["missing_in_b"][:5]:
            print(f"    - {m}")
        if len(diff_data["missing_in_b"]) > 5:
            print(f"    ... and {len(diff_data['missing_in_b']) - 5} more")

    if diff_data["extra_in_b"]:
        print(c.bold_yellow(f"\n  ⚠ {len(diff_data['extra_in_b'])} extra tensor(s) found in B (not in A):"))
        for m in diff_data["extra_in_b"][:5]:
            print(f"    - {m}")

    if not results:
        print(c.yellow("\n  No matching tensors found to compare."))
        return

    # Compute Macro Statistics
    valid_results = [r for r in results if "error" not in r]
    n_pass = sum(1 for r in results if r["status"] == "PASS")
    n_warn = sum(1 for r in results if r["status"] == "WARN")
    n_fail = sum(1 for r in results if r["status"] == "FAIL")

    print(c.bold("\n[2] Global Precision & Fidelity Metrics"))
    if valid_results:
        total_weights = sum(r["num_elements"] for r in valid_results)
        weighted_cos_sim = sum(r["num_elements"] * r["cos_sim"] for r in valid_results) / max(1, total_weights)
        mean_cos_sim = sum(r["cos_sim"] for r in valid_results) / max(1, len(valid_results))
        finite_snrs = [r["snr_db"] for r in valid_results if not math.isinf(r["snr_db"])]
        mean_snr = (sum(finite_snrs) / len(finite_snrs)) if finite_snrs else 100.0
        weighted_rmse = math.sqrt(sum(r["num_elements"] * (r["rmse"] ** 2) for r in valid_results) / max(1, total_weights))
        worst_cos = min(valid_results, key=lambda x: x["cos_sim"])
        best_cos = max(valid_results, key=lambda x: x["cos_sim"])

        cos_color = c.bold_green if weighted_cos_sim >= 0.99 else (c.bold_yellow if weighted_cos_sim >= 0.98 else c.bold_red)
        print(f"  • Weighted Cosine Similarity: {cos_color(f'{weighted_cos_sim:.6f}')} (Mean: {mean_cos_sim:.6f})")
        print(f"  • Model Signal-to-Noise Ratio: {c.bold(f'{mean_snr:.2f} dB')}")
        print(f"  • Model Weighted RMSE:        {weighted_rmse:.6f}")
        print(f"  • Most Degraded Layer:        {c.yellow(worst_cos['name'])} (cos_sim={worst_cos['cos_sim']:.6f}, SNR={worst_cos['snr_db']:.1f} dB)")
        print(f"  • Highest Fidelity Layer:     {c.green(best_cos['name'])} (cos_sim={best_cos['cos_sim']:.6f})")
    else:
        print(c.yellow("  • No shape-compatible tensors available for precision metrics."))
    print(f"  • Tensor Fidelity Breakdown:  {c.green(f'{n_pass} PASS')}, {c.yellow(f'{n_warn} WARN')}, {c.red(f'{n_fail} FAIL')}")

    if summary_only:
        _print_verdict(c, n_pass, n_warn, n_fail, len(results))
        return

    # Sorting
    sort_funcs = {
        "index": lambda x: x.get("index", 0),
        "name": lambda x: x["name"],
        "cos_sim": lambda x: x["cos_sim"],
        "snr": lambda x: x["snr_db"],
        "rmse": lambda x: x["rmse"],
        "max_err": lambda x: x["max_abs_err"],
        "compression": lambda x: x.get("compression_ratio", 1.0),
        "size": lambda x: x["size_a"],
    }
    sorted_results = sorted(results, key=sort_funcs.get(sort_key, sort_funcs["index"]), reverse=reverse)

    # Truncation
    to_display = sorted_results
    h = max(0, head) if head is not None else None
    t = max(0, tail) if tail is not None else None
    if h is not None and t is not None and (h + t < len(sorted_results)):
        tail_part = sorted_results[-t:] if t > 0 else []
        to_display = sorted_results[:h] + [{"_ellipsis": True}] + tail_part
    elif h is not None and t is None and h < len(sorted_results):
        to_display = sorted_results[:h] + [{"_ellipsis": True}]
    elif t is not None and h is None and t < len(sorted_results):
        tail_part = sorted_results[-t:] if t > 0 else []
        to_display = [{"_ellipsis": True}] + tail_part

    print(c.bold("\n[3] Per-Tensor Precision & Quantization Loss Table"))
    tbl_hdr = f"  {'Tensor Name':<42} {'Dtype A➔B':<12} {'Size A➔B':<16} {'Ratio':<8} {'Cos Sim':<11} {'SNR (dB)':<10} {'RMSE':<10} {'MaxErr':<9} {'Status'}"
    print(c.dim(tbl_hdr))
    print(c.dim("  " + "─" * 125))

    for r in to_display:
        if "_ellipsis" in r:
            omitted = len(sorted_results) - (head or 0) - (tail or 0)
            print(c.dim(f"  ...  [ {omitted} tensors omitted ]  ..."))
            continue

        dtype_str = f"{r['dtype_a']}➔{r['dtype_b']}"
        size_str = f"{format_bytes(r['size_a'])}➔{format_bytes(r['size_b'])}"
        ratio_str = f"{r['compression_ratio']:.1f}x"
        cos_str = f"{r['cos_sim']:.6f}"
        snr_str = f"{r['snr_db']:.2f}" if not math.isinf(r["snr_db"]) else "Inf"
        rmse_str = f"{r['rmse']:.6f}"
        maxerr_str = f"{r['max_abs_err']:.4f}"

        if r["status"] == "PASS":
            status_col = c.green("PASS")
        elif r["status"] == "WARN":
            status_col = c.yellow("WARN")
        else:
            status_col = c.bold_red("FAIL")

        print(
            f"  {r['name']:<42} {dtype_str:<12} {size_str:<16} {ratio_str:<8} {cos_str:<11} {snr_str:<10} {rmse_str:<10} {maxerr_str:<9} {status_col}"
        )

    print(c.dim("  " + "─" * 125))
    _print_verdict(c, n_pass, n_warn, n_fail, len(results))


def _print_verdict(c: TermColor, n_pass: int, n_warn: int, n_fail: int, total: int):
    print(c.bold("\n[4] Quantization Quality Verdict"))
    if n_fail > 0:
        print(c.bold_red(f"  ✗ PRECISION FAILURE: {n_fail} / {total} tensors suffered severe precision degradation!"))
    elif n_warn > 0:
        print(c.bold_yellow(f"  ⚠ ACCEPTABLE WITH WARNINGS: {n_warn} / {total} tensors dropped below target fidelity threshold."))
    else:
        print(c.bold_green(f"  ✓ EXCELLENT FIDELITY: All {total} tensors passed precision thresholds (high numerical fidelity)."))


def main():
    parser = argparse.ArgumentParser(
        description="miniai Model Quantization Diff & Precision Loss Profiler",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python3 tools/diff_models.py models/minilm_l6_v2_f32.miniai models/minilm_l6_v2_q8_0.miniai
  python3 tools/diff_models.py models/minilm_l6_v2_f32.miniai models/minilm_l6_v2_q4_0.miniai --sort cos_sim
  python3 tools/diff_models.py models/smollm2_135m_instruct_f32.miniai models/smollm2_135m_instruct_q8_0.miniai -s
  python3 tools/diff_models.py models/tinyclip_8m_3m_f32.miniai models/tinyclip_8m_3m_q8_0.miniai --json
""",
    )
    parser.add_argument("model_a", type=str, help="Baseline model path (e.g. FP32)")
    parser.add_argument("model_b", type=str, help="Candidate / Quantized model path (e.g. Q8_0 or Q4_0)")
    parser.add_argument(
        "-f", "--filter", type=str, default=None, help="Filter tensors by regex or substring pattern"
    )
    parser.add_argument(
        "--min-cos-sim", type=float, default=0.99, help="Minimum acceptable Cosine Similarity threshold (default: 0.99)"
    )
    parser.add_argument(
        "--min-snr", type=float, default=18.0, help="Minimum acceptable Signal-to-Noise Ratio (dB) threshold (default: 18.0)"
    )
    parser.add_argument(
        "--sort",
        type=str,
        default="index",
        choices=["index", "name", "cos_sim", "snr", "rmse", "max_err", "compression", "size"],
        help="Sort table by metric (default: index)",
    )
    parser.add_argument("--reverse", action="store_true", help="Reverse sort order (e.g. lowest cos_sim first)")
    parser.add_argument("--head", type=int, default=None, help="Display top N tensors in the table")
    parser.add_argument("--tail", type=int, default=None, help="Display bottom N tensors in the table")
    parser.add_argument(
        "-s", "--summary", action="store_true", help="Display only global summary metrics and omit tensor table"
    )
    parser.add_argument("--json", action="store_true", help="Output full diff results as machine-readable JSON")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI terminal colors")

    args = parser.parse_args()

    use_color = not args.no_color
    try:
        model_a_info = load_model_metadata(args.model_a)
        model_b_info = load_model_metadata(args.model_b)
    except Exception as e:
        if args.json:
            print(json.dumps({"error": str(e)}, indent=2))
        else:
            c = TermColor(enabled=use_color)
            print(c.bold_red(f"Error loading models: {e}"), file=sys.stderr)
        sys.exit(1)

    diff_data = run_model_diff(
        model_a_info,
        model_b_info,
        min_cos_sim=args.min_cos_sim,
        min_snr=args.min_snr,
        filter_pattern=args.filter,
    )

    n_fail = sum(1 for r in diff_data["results"] if r.get("status") == "FAIL")

    if args.json:
        out_payload = {
            "model_a": {
                "path": args.model_a,
                "arch": model_a_info["header"]["arch_name"],
                "dtype": model_a_info["header"]["weight_dtype_name"],
                "size_bytes": model_a_info["header"]["filesize"],
            },
            "model_b": {
                "path": args.model_b,
                "arch": model_b_info["header"]["arch_name"],
                "dtype": model_b_info["header"]["weight_dtype_name"],
                "size_bytes": model_b_info["header"]["filesize"],
            },
            "compression_ratio": model_a_info["header"]["filesize"] / max(1, model_b_info["header"]["filesize"]),
            "summary": {
                "total_tensors": len(diff_data["results"]),
                "passed": sum(1 for r in diff_data["results"] if r.get("status") == "PASS"),
                "warnings": sum(1 for r in diff_data["results"] if r.get("status") == "WARN"),
                "failures": n_fail,
            },
            "results": diff_data["results"],
            "missing_in_b": diff_data["missing_in_b"],
            "extra_in_b": diff_data["extra_in_b"],
        }
        print(json.dumps(out_payload, indent=2))
        sys.exit(0 if n_fail == 0 else 1)

    print_diff_report(
        model_a_info,
        model_b_info,
        diff_data,
        sort_key=args.sort,
        reverse=args.reverse,
        head=args.head,
        tail=args.tail,
        summary_only=args.summary,
        use_color=use_color,
    )

    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    try:
        main()
    except (BrokenPipeError, KeyboardInterrupt):
        try:
            sys.stdout.close()
            sys.stderr.close()
        except Exception:
            pass
        sys.exit(0)
