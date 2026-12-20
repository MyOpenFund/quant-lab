"""Pesaran-Timmermann test of directional accuracy.

Reference: Pesaran and Timmermann (1992), "A simple nonparametric test of predictive performance",
Journal of Business & Economic Statistics 10(4).

``pesaran_timmermann(actual, predicted)``: a value counts as "up" when it is strictly positive (so booleans,
0/1 indicators and signed values all work; zero counts as "not up"). With ``n`` pairs,
``P`` the hit rate, ``Py``/``Px`` the up shares of actual/predicted, ``P* = Py Px + (1 - Py)(1 - Px)``,
``V(P) = P*(1 - P*) / n`` and
``V(P*) = (2Py - 1)^2 Px(1 - Px) / n + (2Px - 1)^2 Py(1 - Py) / n + 4 Py Px (1 - Py)(1 - Px) / n^2``,
the statistic is ``S = (P - P*) / sqrt(V(P) - V(P*))``, asymptotically N(0, 1); ``p`` is one-sided
(``1 - Phi(S)``: better than chance).

Pairs with a NaN are dropped. The result unpacks as ``(stat, p)`` and carries ``n``, ``dropped`` and
``reason``: ``single_class`` when actual or predicted is all up or all down, ``too_few_observations`` when
``n < 2`` (stat and p NaN in both). No other degenerate case exists: algebraically
``V(P) - V(P*) = 4 Py Px (1 - Py)(1 - Px)(n - 1) / n^2``, which is positive whenever both series have both
classes and ``n >= 2``. ``to_dict()`` is JSON-safe (NaN -> None).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

from quant_lab.errors import QuantLabError
from quant_lab.stats._common import as_vector, json_safe

__all__ = ["PTResult", "pesaran_timmermann"]


class PTResult(tuple):
    """``(stat, p)`` with ``n``, ``dropped`` and ``reason`` attributes."""

    n: int
    dropped: int
    reason: str | None

    def __new__(cls, stat: float, p: float, *, n: int, dropped: int, reason: str | None):
        obj = super().__new__(cls, (stat, p))
        obj.n, obj.dropped, obj.reason = n, dropped, reason
        return obj

    @property
    def stat(self) -> float:
        return self[0]

    @property
    def p(self) -> float:
        return self[1]

    def to_dict(self) -> dict:
        return json_safe(
            {"stat": self[0], "p": self[1], "n": self.n, "dropped": self.dropped, "reason": self.reason}
        )

    def __reduce__(self):
        return (_pt, (self[0], self[1], self.n, self.dropped, self.reason))


def _pt(stat, p, n, dropped, reason) -> PTResult:
    return PTResult(stat, p, n=n, dropped=dropped, reason=reason)


def pesaran_timmermann(actual, predicted) -> PTResult:
    a, f = as_vector(actual, "actual"), as_vector(predicted, "predicted")
    if a.shape != f.shape:
        raise QuantLabError("length_mismatch", f"actual has {a.shape[0]} rows, predicted has {f.shape[0]}")
    keep = ~(np.isnan(a) | np.isnan(f))
    up_a, up_f = a[keep] > 0, f[keep] > 0
    n, dropped = int(keep.sum()), int((~keep).sum())

    def nan(reason: str) -> PTResult:
        return PTResult(math.nan, math.nan, n=n, dropped=dropped, reason=reason)

    if n < 2:
        return nan("too_few_observations")
    py, px = up_a.mean(), up_f.mean()
    if py in (0.0, 1.0) or px in (0.0, 1.0):
        return nan("single_class")
    hit = float((up_a == up_f).mean())
    p_star = py * px + (1 - py) * (1 - px)
    v_p = p_star * (1 - p_star) / n
    v_star = (
        (2 * py - 1) ** 2 * px * (1 - px) / n
        + (2 * px - 1) ** 2 * py * (1 - py) / n
        + 4 * py * px * (1 - py) * (1 - px) / n**2
    )
    s = float((hit - p_star) / math.sqrt(v_p - v_star))  # v_p - v_star > 0 here (see the module docstring)
    return PTResult(s, float(norm.sf(s)), n=n, dropped=dropped, reason=None)
