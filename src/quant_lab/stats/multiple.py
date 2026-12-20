"""Multiple-testing corrections over a declared family of p-values.

- ``benjamini_hochberg(p, q=0.10)``: Benjamini and Hochberg (1995), "Controlling the false discovery rate",
  JRSS B 57(1). Step-up: with ``p_(1) <= ... <= p_(m)``, reject the ``i*`` smallest where
  ``i* = max{i : p_(i) <= i q / m}``.
- ``holm(p, alpha=0.05)``: Holm (1979), "A simple sequentially rejective multiple test procedure",
  Scand. J. Statistics 6(2). Step-down: reject ``p_(i)`` while ``p_(i) <= alpha / (m - i + 1)`` and stop at
  the first failure.

Both return a boolean array aligned with ``p`` (True = rejected). A NaN p-value (a declared test that
produced no p) is never rejected **and still counts in the family size m**, which is the conservative
choice: dropping it would loosen the thresholds of the others. p outside [0, 1] or infinite is refused
with ``[invalid_p_value]``; ``q``/``alpha`` outside (0, 1) with ``[invalid_parameter]``.
"""

from __future__ import annotations

import numpy as np

from quant_lab.errors import QuantLabError
from quant_lab.stats._common import check_open_unit

__all__ = ["benjamini_hochberg", "holm"]


def _p_values(p) -> np.ndarray:
    try:
        a = np.asarray(p, dtype=float)
    except (TypeError, ValueError):
        raise QuantLabError("invalid_p_value", "p must be numeric") from None
    if a.ndim != 1:
        raise QuantLabError("invalid_shape", f"p must be 1-D, got shape {a.shape}")
    ok = ~np.isnan(a)
    if np.isinf(a).any() or (a[ok] < 0).any() or (a[ok] > 1).any():
        raise QuantLabError("invalid_p_value", "every p-value must lie in [0, 1] (NaN allowed)")
    return a


def benjamini_hochberg(p, q: float = 0.10) -> np.ndarray:
    a = _p_values(p)
    q = check_open_unit(q, "q")
    m = a.size
    out = np.zeros(m, dtype=bool)
    finite = np.flatnonzero(~np.isnan(a))
    order = finite[np.argsort(a[finite], kind="stable")]
    passing = np.flatnonzero(a[order] <= q * np.arange(1, order.size + 1) / m)
    if passing.size:
        out[order[: passing[-1] + 1]] = True
    return out


def holm(p, alpha: float = 0.05) -> np.ndarray:
    a = _p_values(p)
    alpha = check_open_unit(alpha, "alpha")
    m = a.size
    out = np.zeros(m, dtype=bool)
    finite = np.flatnonzero(~np.isnan(a))
    order = finite[np.argsort(a[finite], kind="stable")]
    for i, idx in enumerate(order):
        if a[idx] > alpha / (m - i):
            break
        out[idx] = True
    return out
