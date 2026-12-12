#!/usr/bin/env python3
"""
tools/gen_synthetic_models.py — miniai Synthetic Model Generator

Zero-dependency CLI entrypoint that delegates to tools/synthetic/.
Generates tiny, valid .miniai model binaries for offline CI testing.
"""

import argparse
import os
import sys

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from synthetic import GENERATORS


def main():
    parser = argparse.ArgumentParser(
        description="Generate lightweight synthetic .miniai models for fast offline testing."
    )
    parser.add_argument(
        "--output-dir",
        default="models/synthetic",
        help="Target directory to save generated synthetic models (default: models/synthetic)",
    )
    parser.add_argument(
        "--arch",
        choices=list(GENERATORS.keys()) + ["all"],
        default="all",
        help="Architecture to generate (default: all)",
    )
    args = parser.parse_args()

    target_archs = list(GENERATORS.keys()) if args.arch == "all" else [args.arch]
    print(f"Generating synthetic models in: {args.output_dir}")

    total_bytes = 0
    count = 0
    for arch_key in target_archs:
        filename, gen_fn = GENERATORS[arch_key]
        filepath = os.path.join(args.output_dir, filename)
        sz = gen_fn(filepath)
        total_bytes += sz
        count += 1
        print(f"  [{count:2d}/{len(target_archs)}] {arch_key:12s} -> {filepath} ({sz / 1024:.1f} KB)")

    print(f"\nSuccessfully generated {count} synthetic models ({total_bytes / 1024:.1f} KB total).")


if __name__ == "__main__":
    main()
