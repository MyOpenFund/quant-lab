"""Academic reports with a plain-language box, the numbers-in-prose lint, the generated measures section of the
methods page, and the report of one backtest run directory."""

from quant_lab.report.backtest import (
    backtest_report_name,
    render_backtest_report,
    write_backtest_report,
    write_backtest_report_summary,
)
from quant_lab.report.lint import JARGON, lint_markdown, lint_narrative
from quant_lab.report.methods import methods_markdown
from quant_lab.report.paper import NARRATIVE_SECTIONS, REPORT_FILE, render_report, write_report

__all__ = [
    "JARGON",
    "NARRATIVE_SECTIONS",
    "REPORT_FILE",
    "backtest_report_name",
    "lint_markdown",
    "lint_narrative",
    "methods_markdown",
    "render_backtest_report",
    "render_report",
    "write_backtest_report",
    "write_backtest_report_summary",
    "write_report",
]
