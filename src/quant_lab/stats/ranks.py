"""Scaled ranks.

``rank_scaled(x)``: average ranks for ties (``scipy.stats.rankdata(method="average")``), mapped to
[-0.5, 0.5] by ``(rank - 1) / (n - 1) - 0.5``; a single value maps to 0.0. NaN is missing: its position
stays NaN and the other values are ranked among themselves (n counts the non-missing values only).
Infinite values are refused with ``[non_finite]``; anything but a 1-D array with ``[invalid_shape]``.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from quant_lab.stats._common import as_vector

__all__ = ["rank_scaled"]


def rank_scaled(x) -> np.ndarray:
    a = as_vector(x, "x")
    out = np.full(a.shape, np.nan)
    ok = ~np.isnan(a)
    n = int(ok.sum())
    if n == 1:
        out[ok] = 0.0
    elif n > 1:
        out[ok] = (rankdata(a[ok], method="average") - 1.0) / (n - 1) - 0.5
    return out
