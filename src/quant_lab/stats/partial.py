"""Partial Spearman correlation.

``partial_spearman(x, y, controls)`` ranks every variable with ``rank_scaled``, residualises the ranks of
``x`` and of ``y`` on ``[1, ranks of the controls]`` by OLS, and returns the Pearson correlation of the two
residual vectors. With ``k`` controls the degrees of freedom are ``df = n - 2 - k``; the p-value is two-sided
from Student's t with ``df`` degrees of freedom (``t = rho * sqrt(df / (1 - rho**2))``). Without controls this
is the ordinary Spearman correlation and its usual t-approximation p-value. Collinear controls (e.g. the
same control twice) are not an error: ``k`` is the effective number of controls, ``rank([1, controls]) - 1``,
so duplicates do not consume degrees of freedom.

Missing values: a row with NaN in ``x``, ``y`` or any control is dropped before ranking; ``n`` is the number
of rows used and ``dropped`` the number removed. Ranks are computed on the kept rows.

Degenerate inputs never raise and never return a number: ``rho`` and ``p`` are NaN and ``reason`` says why:

- ``too_few_observations``: ``df < 1``;
- ``constant_variable``: ``x``, ``y`` or a control has no spread on the kept rows;
- ``constant_residuals``: ``x`` or ``y`` is fully explained by the controls.

``controls`` is a sequence of 1-D arrays or a 2-D array with one column per control. Lengths must match
(``[length_mismatch]``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats as sps

from quant_lab.errors import QuantLabError
from quant_lab.stats._common import as_vector, is_constant, json_safe
from quant_lab.stats.ranks import rank_scaled

__all__ = ["PartialResult", "partial_spearman"]


@dataclass(frozen=True)
class PartialResult:
    """``rho``, two-sided ``p``, rows used ``n``, ``df = n - 2 - k``, rows ``dropped`` for NaN, ``reason``
    (None, or why ``rho``/``p`` are NaN)."""

    rho: float
    p: float
    n: int
    df: int
    reason: str | None = None
    dropped: int = 0

    def to_dict(self) -> dict:
        """JSON-safe dict (NaN -> None)."""
        return json_safe(
            {
                "rho": self.rho,
                "p": self.p,
                "n": self.n,
                "df": self.df,
                "reason": self.reason,
                "dropped": self.dropped,
            }
        )


def _controls_matrix(controls, n: int) -> np.ndarray:
    if controls is None:
        return np.empty((n, 0))
    if isinstance(controls, np.ndarray) and controls.ndim == 2:
        cols = [controls[:, j] for j in range(controls.shape[1])]
    else:
        cols = list(controls)
    vecs = [as_vector(c, f"controls[{j}]") for j, c in enumerate(cols)]
    for j, v in enumerate(vecs):
        if v.shape[0] != n:
            raise QuantLabError("length_mismatch", f"controls[{j}] has {v.shape[0]} rows, x has {n}")
    return np.column_stack(vecs) if vecs else np.empty((n, 0))


def _residuals(a: np.ndarray, Z: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(Z, a, rcond=None)
    return a - Z @ coef


def partial_spearman(x, y, controls) -> PartialResult:
    xv, yv = as_vector(x, "x"), as_vector(y, "y")
    if xv.shape != yv.shape:
        raise QuantLabError("length_mismatch", f"x has {xv.shape[0]} rows, y has {yv.shape[0]}")
    C = _controls_matrix(controls, xv.shape[0])
    k = C.shape[1]
    keep = ~(np.isnan(xv) | np.isnan(yv) | np.isnan(C).any(axis=1))
    n = int(keep.sum())
    dropped = int(xv.shape[0] - n)
    df = n - 2 - k

    def nan(reason: str) -> PartialResult:
        return PartialResult(math.nan, math.nan, n, df, reason, dropped)

    if n < 3:  # df < 1 whatever the controls
        return nan("too_few_observations")
    rx, ry = rank_scaled(xv[keep]), rank_scaled(yv[keep])
    rc = [rank_scaled(C[keep, j]) for j in range(k)]
    if any(is_constant(v) for v in (rx, ry, *rc)):
        return nan("constant_variable")
    Z = np.column_stack([np.ones(n), *rc])
    df = n - 1 - int(np.linalg.matrix_rank(Z))  # n - 2 - k with k the effective number of controls
    if df < 1:
        return nan("too_few_observations")
    ex, ey = _residuals(rx, Z), _residuals(ry, Z)
    if np.std(ex) < 1e-10 or np.std(ey) < 1e-10:  # ranks are O(1): this is numerical zero
        return nan("constant_residuals")
    rho = float(np.clip(np.corrcoef(ex, ey)[0, 1], -1.0, 1.0))
    if abs(rho) >= 1.0:
        p = 0.0
    else:
        t = rho * math.sqrt(df / (1.0 - rho * rho))
        p = float(2.0 * sps.t.sf(abs(t), df))
    return PartialResult(rho, p, n, df, None, dropped)
