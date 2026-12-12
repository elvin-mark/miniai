#!/usr/bin/env python3
"""
tools/convert.py — Convert Hugging Face / PyTorch models to .miniai format.

Thin CLI entrypoint that delegates to tools/converter/.
"""

import os
import sys

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from converter.naming import normalize_tensor_name
from converter.pipeline import main
from converter.quant import quantize_q4_0, quantize_q8_0, transform_and_quantize_tensor
from converter.safetensors import convert_low_memory, resolve_safetensors_weight_map

if __name__ == "__main__":
    main()
