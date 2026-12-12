#!/usr/bin/env python3
"""
tools/inspect_model.py — miniai Binary Inspector & Integrity Auditor

Zero-dependency CLI entrypoint that delegates to tools/inspector/.
"""

import argparse
import json
import os
import sys

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from inspector import MiniaiModelInspector, TermColor


def main():
    parser = argparse.ArgumentParser(
        description="miniai Model Tensor Inspector & Numerical Sanity Auditor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python3 tools/inspect_model.py models/smollm2_135m_q8_0.miniai
  python3 tools/inspect_model.py models/minilm_l6_v2_f32.miniai --audit
  python3 tools/inspect_model.py models/whisper_tiny_q8_0.miniai -f "encoder"
  python3 tools/inspect_model.py models/qwen2_5_0_5b_instruct_q8_0.miniai --audit --json
""",
    )
    parser.add_argument("model", type=str, help="Path to .miniai binary model file")
    parser.add_argument(
        "-a", "--audit", action="store_true", help="Perform numerical sanity audit on weights (NaN, Inf, scales, sparsity)"
    )
    parser.add_argument(
        "--full-audit", action="store_true", help="Audit 100%% of all blocks (disables sampling on multi-gigabyte models)"
    )
    parser.add_argument(
        "-f", "--filter", type=str, default=None, help="Filter tensors by regex or substring pattern (e.g. 'q_proj|attn')"
    )
    parser.add_argument(
        "--head", type=int, default=None, help="Display only first N tensors in the table"
    )
    parser.add_argument(
        "--tail", type=int, default=None, help="Display only last N tensors in the table"
    )
    parser.add_argument(
        "-g", "--graph", action="store_true", help="Display architecture flowchart, parameter distribution, and KV cache calculator"
    )
    parser.add_argument(
        "--mermaid", action="store_true", help="Output GitHub-compatible Mermaid flowchart markdown syntax"
    )
    parser.add_argument(
        "--export-mermaid", type=str, default=None, help="Export Mermaid architecture diagram to specified file (e.g. model.mmd)"
    )
    parser.add_argument(
        "--no-vocab", action="store_true", help="Suppress vocabulary and special token preview"
    )
    parser.add_argument(
        "-s", "--summary", action="store_true", help="Display only header metadata and audit summary (omit tensor rows)"
    )
    parser.add_argument(
        "--json", action="store_true", help="Output full inspection and audit as structured JSON"
    )
    parser.add_argument(
        "--no-color", action="store_true", help="Disable ANSI terminal color output"
    )

    args = parser.parse_args()

    use_color = not args.no_color
    inspector = MiniaiModelInspector(args.model, color=use_color)

    ok = inspector.load_and_parse()
    if not ok:
        if args.json:
            print(json.dumps({"error": inspector.critical_errors}, indent=2))
        else:
            c = TermColor(enabled=use_color)
            for err in inspector.critical_errors:
                print(c.bold_red(f"Error: {err}"), file=sys.stderr)
        sys.exit(1)

    # Export Mermaid diagram if requested
    if args.export_mermaid:
        mermaid_code = inspector.generate_mermaid_graph()
        with open(args.export_mermaid, "w", encoding="utf-8") as f_out:
            f_out.write(mermaid_code + "\n")
        if not args.json:
            print(f"Exported Mermaid diagram to: {args.export_mermaid}")
        sys.exit(0)

    # Print Mermaid diagram directly if requested
    if args.mermaid:
        print(inspector.generate_mermaid_graph())
        sys.exit(0)

    # Perform numerical audit if requested
    audit_ok = True
    if args.audit or args.full_audit:
        audit_ok = inspector.audit(full_scan=args.full_audit, filter_regex=args.filter)

    # JSON output mode
    if args.json:
        print(inspector.to_json())
        sys.exit(0 if audit_ok else 1)

    # Human-readable terminal output
    inspector.print_overview()
    inspector.print_sections()

    if not args.no_vocab:
        inspector.print_vocabulary_preview()

    if args.graph:
        inspector.print_architecture_graph()

    if not args.summary and not args.graph:
        inspector.print_tensor_table(
            filter_regex=args.filter,
            head=args.head,
            tail=args.tail,
        )

    if args.audit or args.full_audit:
        inspector.print_audit_verdict()

    sys.exit(0 if audit_ok else 1)



if __name__ == "__main__":
    main()
