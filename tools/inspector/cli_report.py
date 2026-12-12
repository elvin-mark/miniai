"""Terminal table and summary formatters for .miniai model inspection."""

import re
from typing import Optional

from inspector.analysis import TermColor, estimate_scratch_arena_size, format_bytes, format_params
from miniai_format import ARCH_NAMES, DTYPE_NAMES


class CliReportMixin:
    def print_overview(self):
        """Print stylized banner and container metadata."""
        c = self.c
        hdr = self.header
        arena_size = estimate_scratch_arena_size(hdr)

        print()
        print(c.bold_cyan("╭─────────────────────────────────────────────────────────────────────────────╮"))
        print(c.bold_cyan("│") + c.bold("  miniai Model Inspector & Sanity Auditor                               ") + c.bold_cyan("│"))
        print(c.bold_cyan("╰─────────────────────────────────────────────────────────────────────────────╯"))

        print(c.bold("\n[1] File & Container Metadata"))
        print(f"  • File Path:         {c.cyan(self.filepath)}")
        print(f"  • Total File Size:   {format_bytes(self.filesize)} ({self.filesize:,} bytes)")
        print(f"  • Format Magic:      {c.green(hdr['magic'])} ('MIAI') | Version: {hdr['version']}")
        print(f"  • Architecture:      {c.bold(hdr['arch_name'])} (ID: {hdr['arch']})")
        print(f"  • Primary Quant:     {c.magenta(hdr['weight_dtype_name'])} (ID: {hdr['weight_dtype']})")
        print(f"  • Total Tensors:     {c.bold(str(hdr['num_tensors']))}")
        print(f"  • Weights Buffer:    {format_bytes(hdr['weights_size_bytes'])} ({hdr['weights_size_bytes']:,} bytes)")

        print(c.bold("\n[2] Architecture Hyperparameters"))
        print(f"  • Hidden Dimension:  {hdr['hidden_dim']}")
        print(f"  • Number of Layers:  {hdr['num_layers']}")
        print(f"  • Attention Heads:   {hdr['num_heads']}")
        if "kv_heads" in hdr:
            print(f"  • KV Heads (GQA):    {hdr['kv_heads']} ({hdr['gqa_factor']}x sharing)")
            print(f"  • RoPE Theta:        {hdr['rope_theta']:.0f}")
        if hdr["arch"] == 2:  # Whisper
            print(f"  • Decoder Layers:    {hdr['num_decoder_layers']}")
            print(f"  • Decoder Heads:     {hdr['num_decoder_heads']}")
        print(f"  • Intermediate Dim:  {hdr['intermediate_dim']}")
        print(f"  • Vocab Size:        {hdr['vocab_size']:,}")
        print(f"  • Max Sequence Len:  {hdr['max_seq_len']:,}")
        print(f"  • LayerNorm Epsilon: {hdr['layer_norm_eps']}")
        print(f"  • Est. Arena Memory: {format_bytes(arena_size)} (Pre-allocated scratch arena)")

    def print_sections(self):
        """Print binary section layout table."""
        c = self.c
        print(c.bold("\n[3] Binary Section Layout (64-byte Alignment Verification)"))
        header_line = f"  {'Section Name':<34} {'Offset':<12} {'Size':<14} {'Aligned':<10} {'Status'}"
        print(c.dim(header_line))
        print(c.dim("  " + "─" * 75))

        for sec in self.sections:
            if not sec.get("requires_alignment", False):
                align_str = c.dim("N/A (Stream)")
                status = c.green("VALID")
            else:
                align_str = c.green("64B OK") if sec["aligned_64"] else c.bold_red("MISALIGNED")
                status = c.green("VALID") if sec["aligned_64"] else c.bold_red("FAIL")
            print(
                f"  {sec['name']:<34} {sec['offset']:<12} {format_bytes(sec['size_bytes']):<14} {align_str:<10} {status}"
            )

    def print_vocabulary_preview(self, count: int = 5):
        """Print vocabulary statistics and special token table."""
        c = self.c
        v = self.vocab_info
        if not v or v.get("type") == "None":
            print(c.bold("\n[4] Vocabulary: None / Embedded Class Labels Only"))
            return

        print(c.bold(f"\n[4] Vocabulary & Tokenizer Preview ({v['type']})"))
        print(f"  • Total Tokens:      {v['token_count']:,}")
        if v.get("merges_count", 0) > 0:
            print(f"  • BPE Merges:        {v['merges_count']:,}")
        if v.get("lexicon_count", 0) > 0:
            print(f"  • Lexicon Words:     {v['lexicon_count']:,}")

        # First and last tokens
        first_str = ", ".join(f"'{t}'" for t in v["first_tokens"][:count])
        last_str = ", ".join(f"'{t}'" for t in v["last_tokens"][-count:])
        print(f"  • First {count} tokens:    [{first_str}]")
        print(f"  • Last {count} tokens:     [{last_str}]")

        # Special Tokens Table
        if v.get("special_tokens"):
            print(c.dim("\n  Special Token Resolution Table:"))
            print(c.dim(f"    {'Special Token':<26} {'Token ID':<10} {'Status'}"))
            print(c.dim("    " + "─" * 46))
            for tok, idx in v["special_tokens"].items():
                print(f"    {tok:<26} {idx:<10} {c.green('RESOLVED')}")

    def print_tensor_table(
        self,
        filter_regex: Optional[str] = None,
        head: Optional[int] = None,
        tail: Optional[int] = None,
    ):
        """Print formatted tensor table with optional name filtering."""
        c = self.c
        print(c.bold("\n[5] Model Tensor Index"))

        filtered = self.tensors
        if filter_regex:
            pat = re.compile(filter_regex, re.IGNORECASE)
            filtered = [t for t in filtered if pat.search(t["name"])]
            print(f"  Filtering by pattern: {c.cyan(filter_regex)} ({len(filtered)} / {len(self.tensors)} match)")

        if not filtered:
            print(c.yellow("  No tensors matched the filter criteria."))
            return

        # Handle head/tail truncation
        to_display = filtered
        is_truncated = False
        h = max(0, head) if head is not None else None
        t = max(0, tail) if tail is not None else None
        if h is not None and t is not None and (h + t < len(filtered)):
            tail_part = filtered[-t:] if t > 0 else []
            to_display = filtered[:h] + [{"_ellipsis": True}] + tail_part
            is_truncated = True
        elif h is not None and t is None and h < len(filtered):
            to_display = filtered[:h] + [{"_ellipsis": True}]
            is_truncated = True
        elif t is not None and h is None and t < len(filtered):
            tail_part = filtered[-t:] if t > 0 else []
            to_display = [{"_ellipsis": True}] + tail_part
            is_truncated = True

        audit_map = {r["name"]: r for r in self.audit_results}
        has_audit = len(self.audit_results) > 0

        # Table Header
        if has_audit:
            tbl_hdr = f"  {'#':<4} {'Tensor Name':<42} {'Shape':<18} {'Dtype':<6} {'Offset':<10} {'Size':<10} {'Status':<6} {'Numerical Stats'}"
        else:
            tbl_hdr = f"  {'#':<4} {'Tensor Name':<45} {'Shape':<20} {'Dtype':<7} {'Offset':<12} {'Size'}"
        print(c.dim(tbl_hdr))
        print(c.dim("  " + "─" * (115 if has_audit else 95)))

        for t in to_display:
            if "_ellipsis" in t:
                print(c.dim(f"  ...  [ {len(filtered) - (head or 0) - (tail or 0)} tensors omitted ]  ..."))
                continue

            idx_str = f"{t['index']:02d}"
            shape_str = str(t["shape"])
            size_str = format_bytes(t["size_bytes"])
            dtype_str = t["dtype_name"]

            if has_audit:
                aud = audit_map.get(t["name"])
                if aud:
                    status_raw = aud["status"]
                    if status_raw == "PASS":
                        st_col = c.green("PASS")
                    elif status_raw == "WARN":
                        st_col = c.yellow("WARN")
                    else:
                        st_col = c.bold_red("FAIL")

                    # Format stats string
                    stats = aud["stats"]
                    stat_parts = []
                    if "min" in stats and "max" in stats:
                        stat_parts.append(f"[{stats['min']:.3f}, {stats['max']:.3f}]")
                    if "zeros_pct" in stats and stats["zeros_pct"] > 0.01:
                        stat_parts.append(f"zeros:{stats['zeros_pct']:.1f}%")
                    if "min_scale" in stats:
                        stat_parts.append(f"scale:[{stats['min_scale']:.4f},{stats['max_scale']:.4f}]")
                    if aud["errors"]:
                        stat_parts.append(c.red(aud["errors"][0]))
                    elif aud["warnings"]:
                        stat_parts.append(c.yellow(aud["warnings"][0]))

                    stat_str = " ".join(stat_parts)
                    print(
                        f"  {idx_str:<4} {t['name']:<42} {shape_str:<18} {dtype_str:<6} {t['offset']:<10} {size_str:<10} {st_col:<6} {stat_str}"
                    )
                else:
                    print(
                        f"  {idx_str:<4} {t['name']:<42} {shape_str:<18} {dtype_str:<6} {t['offset']:<10} {size_str:<10} {'-':<6}"
                    )
            else:
                print(
                    f"  {idx_str:<4} {t['name']:<45} {shape_str:<20} {dtype_str:<7} {t['offset']:<12} {size_str}"
                )

        # Bottom Summary Box
        total_elements = sum(t["num_elements"] for t in self.tensors)
        dtype_counts = {}
        dtype_sizes = {}
        for t in self.tensors:
            dt = t["dtype_name"]
            dtype_counts[dt] = dtype_counts.get(dt, 0) + 1
            dtype_sizes[dt] = dtype_sizes.get(dt, 0) + t["size_bytes"]

        breakdown = ", ".join(
            f"{dt}: {cnt} ({format_bytes(dtype_sizes[dt])})" for dt, cnt in sorted(dtype_counts.items())
        )

        print(c.dim("  " + "─" * (115 if has_audit else 95)))
        print(f"  Total Parameters:  {c.bold(format_params(total_elements))} ({total_elements:,} weights)")
        print(f"  Weights Breakdown: {breakdown}")

    def print_audit_verdict(self):
        """Print overall audit verdict banner and any failure/warning details."""
        c = self.c
        if not self.audit_results:
            return

        fails = [r for r in self.audit_results if r["status"] == "FAIL"]
        warns = [r for r in self.audit_results if r["status"] == "WARN"]
        passes = [r for r in self.audit_results if r["status"] == "PASS"]

        print(c.bold("\n[6] Numerical Sanity Audit Verdict"))
        if fails:
            print(
                c.bold_red(
                    f"  ✗ CRITICAL ERRORS DETECTED: {len(fails)} tensor(s) failed numerical sanity checks!"
                )
            )
            for f in fails:
                print(f"    • {c.bold(f['name'])}: {', '.join(f['errors'])}")
        elif warns:
            print(
                c.bold_yellow(
                    f"  ⚠ AUDIT PASSED WITH WARNINGS: {len(warns)} tensor(s) have suspicious values."
                )
            )
            for w in warns:
                print(f"    • {c.bold(w['name'])}: {', '.join(w['warnings'])}")
        else:
            print(
                c.bold_green(
                    f"  ✓ ALL CHECKS PASSED: All {len(passes)} tensors are numerically sound (0 NaNs, 0 Infs, valid scales)."
                )
            )
