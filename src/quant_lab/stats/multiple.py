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

Corrections for the best of N (possibly correlated) trials:

- ``sidak(p, n_eff)``: Sidak (1967), "Rectangular confidence regions for the means of multivariate normal
  distributions", JASA 62(318), 626-633. The corrected p of the best of ``n_eff`` independent trials,
  ``p* = 1 - (1 - p)^n_eff``; ``sidak_level(alpha, n_eff)`` is the per-trial level
  ``alpha* = 1 - (1 - alpha)^(1/n_eff)``. ``n_eff`` is a real number ``>= 1``; a NaN p gives NaN; p outside
  [0, 1] is refused with ``[invalid_parameter]``. Both are computed through ``log1p``/``expm1`` so a tiny p
  keeps its digits.
- ``effective_n(rho_bar, n)``: Bailey and Lopez de Prado (2014), "The deflated Sharpe ratio", J. of
  Portfolio Management 40(5), Appendix A.3, eq. (9): ``N_eff = rho_bar + (1 - rho_bar) n``, with ``n`` the
  number of trials and ``rho_bar`` their average pairwise correlation, clipped to [0, 1] (the caller reports
  the clip). The paper warns that the estimate is unreliable with more trials than observations: given the
  series length ``T``, ``n > T`` emits a ``[n_eff_unreliable]`` ``QuantLabWarning`` (the caller discloses it).
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from quant_lab.errors import QuantLabError, QuantLabWarning
from quant_lab.stats._common import check_int, check_n_eff, check_open_unit, check_p_values

__all__ = ["benjamini_hochberg", "effective_n", "holm", "sidak", "sidak_level"]


def benjamini_hochberg(p, q: float = 0.10) -> np.ndarray:
    a = check_p_values(p)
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
    a = check_p_values(p)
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


def sidak(p: float, n_eff: float) -> float:
    """``1 - (1 - p)^n_eff`` (Sidak 1967); NaN for a NaN ``p``."""
    n = check_n_eff(n_eff)
    try:
        pv = float(p)
    except (TypeError, ValueError):
        raise QuantLabError("invalid_parameter", f"p must be a number in [0, 1], got {p!r}") from None
    if isinstance(p, bool):
        raise QuantLabError("invalid_parameter", f"p must be a number in [0, 1], got {p!r}")
    if math.isnan(pv):
        return math.nan
    if not 0.0 <= pv <= 1.0:
        raise QuantLabError("invalid_parameter", f"p must be in [0, 1], got {p!r}")
    if pv == 1.0:
        return 1.0
    return float(-math.expm1(n * math.log1p(-pv)))


def sidak_level(alpha: float, n_eff: float) -> float:
    """``1 - (1 - alpha)^(1 / n_eff)``: the per-trial level whose Sidak-corrected level is ``alpha``."""
    a = check_open_unit(alpha, "alpha")
    n = check_n_eff(n_eff)
    return float(-math.expm1(math.log1p(-a) / n))


def effective_n(rho_bar: float, n: int, *, T: int | None = None) -> float:
    """``rho_bar + (1 - rho_bar) n`` with ``rho_bar`` clipped to [0, 1] (Bailey and Lopez de Prado 2014,
    Appendix A.3, eq. (9)); warns ``[n_eff_unreliable]`` when ``n > T``."""
    try:
        r = float(rho_bar)
    except (TypeError, ValueError):
        raise QuantLabError("invalid_parameter", f"rho_bar must be a number, got {rho_bar!r}") from None
    if isinstance(rho_bar, bool) or not math.isfinite(r):
        raise QuantLabError("invalid_parameter", f"rho_bar must be a finite number, got {rho_bar!r}")
    n = check_int(n, "n", minimum=1)
    if T is not None:
        T = check_int(T, "T", minimum=1)
        if n > T:
            warnings.warn(
                QuantLabWarning(
                    f"[n_eff_unreliable] {n} trials for {T} observations: the effective number of "
                    "trials is unreliable with more trials than observations"
                ),
                stacklevel=2,
            )
    r = min(1.0, max(0.0, r))
    return float(r + (1.0 - r) * n)
