"""Specification curve.

Reference: Simonsohn, Simmons and Nelson (2020), "Specification curve analysis", Nature Human Behaviour 4.

``spec_curve(results, alpha=0.05)`` takes one row per specification with the columns

- ``spec_id`` (unique; ``[duplicate_spec]`` otherwise),
- ``estimate`` (the effect estimate, numeric),
- ``p`` (its p-value, in [0, 1]),
- any other columns: the specification's choices (e.g. window, control set), carried through unchanged.

Rows with a NaN ``estimate`` or ``p`` are dropped and counted. The output is a new frame sorted by
``estimate`` ascending (ties by ``spec_id``), with two added columns, ``rank`` (1..n) and ``significant``
(``p < alpha``), and a summary in ``DataFrame.attrs``: ``n_specs``, ``dropped``, ``alpha``,
``share_significant``, ``share_significant_positive``, ``share_significant_negative``, ``median_estimate``,
``min_estimate``, ``max_estimate`` (NaN shares and statistics when no row is left). ``attrs`` can be lost by
later pandas operations: read the summary right away.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from quant_lab.errors import QuantLabError
from quant_lab.stats._common import check_columns, check_open_unit

__all__ = ["spec_curve"]

REQUIRED = ("spec_id", "estimate", "p")


def spec_curve(results: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    check_columns(results, list(REQUIRED))
    alpha = check_open_unit(alpha, "alpha")
    if results["spec_id"].duplicated().any():
        raise QuantLabError("duplicate_spec", "spec_id values must be unique")
    out = results.copy()
    for c in ("estimate", "p"):
        if not pd.api.types.is_numeric_dtype(out[c]) or pd.api.types.is_bool_dtype(out[c]):
            raise QuantLabError("invalid_input", f"column {c!r} must be numeric")
        out[c] = out[c].astype(float)
    if np.isinf(out["estimate"]).any():
        raise QuantLabError("non_finite", "estimate contains an infinite value")
    keep = out["estimate"].notna() & out["p"].notna()
    dropped = int((~keep).sum())
    out = out[keep]
    if ((out["p"] < 0) | (out["p"] > 1)).any():
        raise QuantLabError("invalid_p_value", "every p-value must lie in [0, 1]")
    out = out.sort_values(["estimate", "spec_id"], kind="stable").reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    out["significant"] = out["p"] < alpha
    n = len(out)
    est, sig = out["estimate"], out["significant"]
    out.attrs = {
        "n_specs": n,
        "dropped": dropped,
        "alpha": alpha,
        "share_significant": float(sig.mean()) if n else math.nan,
        "share_significant_positive": float((sig & (est > 0)).mean()) if n else math.nan,
        "share_significant_negative": float((sig & (est < 0)).mean()) if n else math.nan,
        "median_estimate": float(est.median()) if n else math.nan,
        "min_estimate": float(est.min()) if n else math.nan,
        "max_estimate": float(est.max()) if n else math.nan,
    }
    return out
