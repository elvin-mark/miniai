"""miniai binary model inspector package."""

from inspector.analysis import (
    KNOWN_SPECIAL_TOKENS,
    ModelAnalyzer,
    estimate_scratch_arena_size,
    format_bytes,
    format_params,
)
from inspector.cli_report import CliReportMixin, TermColor
from inspector.graph_report import GraphReportMixin


class MiniaiModelInspector(CliReportMixin, GraphReportMixin, ModelAnalyzer):
    """Full-featured .miniai binary inspector combining analysis, CLI tables, and graph output."""
    pass
