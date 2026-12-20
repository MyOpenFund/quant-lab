"""Subspace novelty: how much of the new vectors' energy lies outside the previous window's top subspace.

``subspace_novelty(prev, new, r)``: let ``V_r`` be the top-``r`` right singular vectors of ``prev`` (the
top eigenvectors of the uncentred second moment ``prev.T @ prev / n_prev``) and ``P = V_r V_r^T``. The
value is ``sum ||(I - P) x||^2 / sum ||x||^2`` over the rows ``x`` of ``new``, in [0, 1]. Rows are used
as given (callers pass unit or mean-of-unit vectors).

Stability (Davis–Kahan): when ``prev`` moves, the projector ``P`` moves by at most
``||d(second moment)||_2 / eigengap``, where the eigengap is ``lambda_r - lambda_{r+1}`` of the second
moment (``lambda_{r+1} = 0`` when ``prev`` has rank ``r``). The eigengap is returned with the value so a
small gap (an unstable subspace) is visible.

Degenerate inputs (fewer than ``max(3, r + 1)`` previous rows, or no new row): ``(NaN, NaN)`` and a
``[graph_degenerate]`` warning. ``r`` must be an int in [1, d) (``[bad_params]``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from quant_lab.errors import QuantLabError
from quant_lab.graph._checks import MIN_NODES, warn_degenerate

__all__ = ["subspace_novelty"]


def _rows(X: Any, what: str) -> np.ndarray:
    try:
        A = np.asarray(X, dtype=float)
    except (TypeError, ValueError):
        raise QuantLabError("bad_vectors", f"{what} is not numeric") from None
    if A.ndim != 2 or A.shape[1] == 0 or not np.isfinite(A).all():
        raise QuantLabError("bad_vectors", f"{what} must be a finite 2-D array, got shape {A.shape}")
    return A


def subspace_novelty(prev: np.ndarray, new: np.ndarray, r: int) -> tuple[float, float]:
    """(energy share of ``new`` outside the top-``r`` subspace of ``prev``, eigengap); see the module."""
    P, N = _rows(prev, "prev"), _rows(new, "new")
    if P.shape[1] != N.shape[1]:
        raise QuantLabError("bad_vectors", f"dimensions differ: {P.shape[1]} and {N.shape[1]}")
    d = P.shape[1]
    if isinstance(r, bool) or not isinstance(r, (int, np.integer)) or not 1 <= r < d:
        raise QuantLabError("bad_params", f"r must be an int in [1, {d}), got {r!r}")
    if len(P) < max(MIN_NODES, r + 1) or len(N) == 0:
        warn_degenerate(
            f"subspace_novelty: {len(P)} previous and {len(N)} new row(s), need at least "
            f"{max(MIN_NODES, r + 1)} previous and one new"
        )
        return math.nan, math.nan
    _, s, Vt = np.linalg.svd(P, full_matrices=False)
    lam = np.zeros(d)
    lam[: len(s)] = s**2 / len(P)
    gap = float(lam[r - 1] - lam[r])
    Vr = Vt[:r]
    total = float(np.sum(N**2))
    if total == 0.0:
        return math.nan, gap
    outside = N - (N @ Vr.T) @ Vr
    return float(np.clip(np.sum(outside**2) / total, 0.0, 1.0)), gap
