"""Academic reports with a plain-language box, the numbers-in-prose lint, and the generated measures
section of the methods page."""

from quant_lab.report.lint import JARGON, lint_markdown, lint_narrative
from quant_lab.report.methods import methods_markdown
from quant_lab.report.paper import NARRATIVE_SECTIONS, REPORT_FILE, render_report, write_report

__all__ = [
    "JARGON",
    "NARRATIVE_SECTIONS",
    "REPORT_FILE",
    "lint_markdown",
    "lint_narrative",
    "methods_markdown",
    "render_report",
    "write_report",
]
