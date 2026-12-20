"""Power of a (partial) correlation test with the Fisher z approximation.

Under a true correlation ``rho`` with ``k`` controls, ``atanh(r)`` is approximately normal with mean
``atanh(rho)`` and variance ``1 / (n - 3 - k)``. With ``z = atanh(|rho|) * sqrt(n - 3 - k)``:

- one-sided (default; the declared direction is taken as the sign of ``rho``):
  ``power = Phi(z - z_{1-alpha})``;
- two-sided: ``power = Phi(z - z_{1-alpha/2}) + Phi(-z - z_{1-alpha/2})``.

``power_at(150, 0.2)`` = 0.7919 (one-sided, alpha 0.05, k 0).

``n_required`` is the smallest integer ``n`` with ``power_at(n, ...) >= power``; it starts from the closed
form ``((z_a + z_b) / atanh|rho|)^2 + 3 + k`` and adjusts by single steps. Refusals:
``[invalid_parameter]`` (``|rho| >= 1``, ``rho == 0`` for ``n_required``, ``alpha``/``power`` outside (0, 1),
``k < 0``) and ``[too_few_observations]`` (``n - 3 - k < 1``).
"""

from __future__ import annotations

import math

from scipy.stats import norm

from quant_lab.errors import QuantLabError
from quant_lab.stats._common import check_int, check_open_unit

__all__ = ["n_required", "power_at"]


def _rho(rho) -> float:
    try:
        r = float(rho)
    except (TypeError, ValueError):
        raise QuantLabError("invalid_parameter", f"rho must be a number, got {rho!r}") from None
    if math.isnan(r) or abs(r) >= 1.0:
        raise QuantLabError("invalid_parameter", f"rho must lie in (-1, 1), got {rho!r}")
    return r


def _power(n: int, z_rho: float, alpha: float, k: int, one_sided: bool) -> float:
    z = z_rho * math.sqrt(n - 3 - k)
    if one_sided:
        return float(norm.cdf(z - norm.ppf(1.0 - alpha)))
    c = norm.ppf(1.0 - alpha / 2.0)
    return float(norm.cdf(z - c) + norm.cdf(-z - c))


def power_at(n: int, rho: float, alpha: float = 0.05, k: int = 0, one_sided: bool = True) -> float:
    n = check_int(n, "n", minimum=1)
    k = check_int(k, "k", minimum=0)
    r = _rho(rho)
    alpha = check_open_unit(alpha, "alpha")
    if n - 3 - k < 1:
        raise QuantLabError("too_few_observations", f"n - 3 - k = {n - 3 - k} < 1")
    return _power(n, math.atanh(abs(r)), alpha, k, bool(one_sided))


def n_required(
    rho: float, alpha: float = 0.05, power: float = 0.8, k: int = 0, one_sided: bool = True
) -> int:
    r = _rho(rho)
    if r == 0.0:
        raise QuantLabError("invalid_parameter", "rho = 0 cannot be detected at any n")
    alpha = check_open_unit(alpha, "alpha")
    power = check_open_unit(power, "power")
    k = check_int(k, "k", minimum=0)
    zr = math.atanh(abs(r))
    za = norm.ppf(1.0 - alpha) if one_sided else norm.ppf(1.0 - alpha / 2.0)
    lo = k + 4  # smallest n with n - 3 - k >= 1
    n = max(lo, math.ceil(((za + norm.ppf(power)) / zr) ** 2 + 3 + k))
    while n > lo and _power(n - 1, zr, alpha, k, one_sided) >= power:
        n -= 1
    while _power(n, zr, alpha, k, one_sided) < power:
        n += 1
    return n
