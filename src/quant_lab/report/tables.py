"""Formatting and the Markdown tables of the academic report: pure functions of the result's fields.

Numbers are printed with four significant digits (``num``); missing values are ``n/a``. Cells escape
``|`` and newlines, so any test id or message fits a table.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

__all__ = [
    "LRV_LABELS",
    "METHOD_REFERENCES",
    "flatten_numbers",
    "num",
    "pct",
    "summary_rows",
    "table",
]

METHOD_REFERENCES: dict[str, tuple[str, ...]] = {
    "partial_spearman": (),
    "ols_hac": (),
    "pesaran_timmermann": (
        (
            "Pesaran, M. H. and Timmermann, A. (1992), A simple nonparametric test of predictive performance, "
            "Journal of Business & Economic Statistics 10(4), 461-465"
        ),
    ),
    "fama_macbeth": (
        (
            "Fama, E. F. and MacBeth, J. D. (1973), Risk, return, and equilibrium: empirical tests, Journal of "
            "Political Economy 81(3), 607-636"
        ),
    ),
    "quantile_sorts": (),
    "lrv_ewc": (
        (
            "Lazarus, E., Lewis, D. J., Stock, J. H. and Watson, M. W. (2018), HAR inference: recommendations "
            "for practice, Journal of Business & Economic Statistics 36(4), 541-559"
        ),
        (
            "Müller, U. K. (2004), A theory of robust long-run variance estimation, working paper, Princeton "
            "University"
        ),
    ),
    "lrv_nw": (
        (
            "Newey, W. K. and West, K. D. (1987), A simple, positive semi-definite, heteroskedasticity and "
            "autocorrelation consistent covariance matrix, Econometrica 55(3), 703-708"
        ),
        (
            "Lazarus, E., Lewis, D. J., Stock, J. H. and Watson, M. W. (2018), HAR inference: recommendations "
            "for practice, Journal of Business & Economic Statistics 36(4), 541-559"
        ),
        (
            "Kiefer, N. M. and Vogelsang, T. J. (2005), A new asymptotic theory for heteroskedasticity-"
            "autocorrelation robust tests, Econometric Theory 21(6), 1130-1164"
        ),
    ),
    "lrv_nw_legacy": (
        (
            "Newey, W. K. and West, K. D. (1987), A simple, positive semi-definite, heteroskedasticity and "
            "autocorrelation consistent covariance matrix, Econometrica 55(3), 703-708"
        ),
    ),
    "freedman_lane": (
        (
            "Freedman, D. and Lane, D. (1983), A nonstochastic interpretation of reported significance levels, "
            "Journal of Business & Economic Statistics 1(4), 292-298"
        ),
    ),
    "empirical_p": (
        (
            "Phipson, B. and Smyth, G. K. (2010), Permutation p-values should never be zero: calculating exact "
            "p-values when permutations are randomly drawn, Statistical Applications in Genetics and Molecular "
            "Biology 9(1), Article 39"
        ),
    ),
    "benjamini_hochberg": (
        (
            "Benjamini, Y. and Hochberg, Y. (1995), Controlling the false discovery rate: a practical and powerful "
            "approach to multiple testing, Journal of the Royal Statistical Society B 57(1), 289-300"
        ),
    ),
    "power": (
        (
            "Fisher, R. A. (1915), Frequency distribution of the values of the correlation coefficient in samples "
            "from an indefinitely large population, Biometrika 10(4), 507-521"
        ),
    ),
}
"""Public references of the inference methods, cited when a test uses them; ``lrv_*`` by long-run variance."""

LRV_LABELS = {
    "ewc": "EWC, ν = {nu} cosine terms, t(ν)",
    "nw": "Newey–West, S = {lags}, fixed-b",
    "nw_legacy": "Newey–West (phase 1), {lags} lags",
}
"""How the Tests table names each test's long-run variance."""


def num(x: Any) -> str:
    """Four significant digits; ``n/a`` for a missing or non-finite value; ints and bools as they are."""
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return "n/a" if not math.isfinite(x) else f"{x:.4g}"
    return str(x)


def pct(x: Any) -> str:
    """A share in [0, 1] as a percentage with one decimal; ``n/a`` when missing."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{100 * float(x):.1f} %"


def _cell(x: Any) -> str:
    text = x if isinstance(x, str) else num(x)
    return text.replace("|", "\\|").replace("\n", " ")


def table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """A Markdown table (pipe syntax)."""
    lines = ["| " + " | ".join(_cell(h) for h in headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def flatten_numbers(obj: Any, prefix: str = "") -> dict[str, float]:
    """The finite numbers (not bools) of a nested mapping, keyed by dotted path; lists are skipped."""
    out: dict[str, float] = {}
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, Mapping):
                out.update(flatten_numbers(v, key))
            elif isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v):
                out[key] = float(v)
    return out


def summary_rows(items: Mapping[str, Any]) -> list[list[Any]]:
    """Per numeric diagnostic key over the items (in item-id order, i.e. over time for dated ids): the
    count, first, median, last, minimum and maximum."""
    series: dict[str, list[float]] = {}
    for item in sorted(items):
        for key, v in flatten_numbers(items[item]).items():
            series.setdefault(key, []).append(v)
    return [
        [key, len(v), v[0], statistics.median(v), v[-1], min(v), max(v)] for key, v in sorted(series.items())
    ]
