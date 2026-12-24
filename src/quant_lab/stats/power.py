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

``mde_t(se, nu, alpha_star)`` is the minimum detectable effect of a t test at the level ``alpha*`` (the level
after the multiplicity correction, ``sidak_level``): the effect ``delta se`` whose exact power is ``power``,
``delta`` solved on the noncentral t, ``P(t'(nu, delta) > t_{1-alpha*, nu}) = power`` one-sided, plus the far
tail ``P(t'(nu, delta) < -t_{1-alpha*/2, nu})`` two-sided (with ``alpha*/2`` for the critical value), and the
normal when ``nu`` is None (one-sided, the closed form ``(z_{1-alpha*} + z_power) se``). The textbook form
``(t_{1-alpha*, nu} + t_{power, nu}) se`` approximates it and misstates the power on few degrees of freedom: at
``alpha* = 0.005`` and ``nu = 2`` it has power 0.70, not 0.80. ``power_noncentral_t(effect, se, nu, alpha*)`` is
that exact power. A NaN ``se`` gives NaN; ``se < 0``, ``nu <= 0``, ``alpha*`` or ``power`` outside (0, 1), a
``power`` not above the test's own level (one-sided ``alpha*``, two-sided ``alpha*``) and ``sided`` other than
``"one"``/``"two"`` are refused with ``[invalid_parameter]``, and so is an effect whose solved power is not within
``MDE_POWER_TOL`` of the stated one; ``power_noncentral_t`` refuses ``se <= 0``.
"""

from __future__ import annotations

import math

from scipy.optimize import brentq
from scipy.stats import nct, norm
from scipy.stats import t as student_t

from quant_lab.errors import QuantLabError
from quant_lab.stats._common import check_int, check_open_unit

__all__ = ["mde_t", "n_required", "power_at", "power_noncentral_t"]

MDE_POWER_TOL = 1e-6
"""How far the solved effect's exact power may sit from the stated power before ``mde_t`` refuses."""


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


def _check_se(se, *, positive: bool = False) -> float:
    try:
        s = float(se)
    except (TypeError, ValueError):
        raise QuantLabError("invalid_parameter", f"se must be a number, got {se!r}") from None
    if isinstance(se, bool) or s < 0.0 or math.isinf(s) or (positive and not s > 0.0):
        need = "> 0" if positive else ">= 0"
        raise QuantLabError("invalid_parameter", f"se must be a finite number {need}, got {se!r}")
    return s


def _check_nu(nu) -> float | None:
    if nu is None:
        return None
    try:
        df = float(nu)
    except (TypeError, ValueError):
        raise QuantLabError("invalid_parameter", f"nu must be a number > 0, got {nu!r}") from None
    if not (df > 0.0) or math.isinf(df) or isinstance(nu, bool):
        raise QuantLabError("invalid_parameter", f"nu must be a finite number > 0, got {nu!r}")
    return df


def _check_sided(sided: str) -> None:
    if sided not in ("one", "two"):
        raise QuantLabError("invalid_parameter", f"sided must be 'one' or 'two', got {sided!r}")


def _power_of(delta: float, df: float | None, alpha_star: float, sided: str) -> float:
    """The exact power of the t test at the noncentrality ``delta`` (the normal when ``df`` is None)."""
    if sided == "one":
        if df is None:
            return float(norm.sf(norm.ppf(1.0 - alpha_star) - delta))
        return float(nct.sf(student_t.ppf(1.0 - alpha_star, df), df, delta))
    if df is None:
        c = norm.ppf(1.0 - alpha_star / 2.0)
        return float(norm.sf(c - delta) + norm.cdf(-c - delta))
    c = student_t.ppf(1.0 - alpha_star / 2.0, df)
    far = float(nct.sf(c, df, -delta))  # P(t'(delta) < -c) by symmetry; scipy's cdf turns NaN far in the tail
    return float(nct.sf(c, df, delta)) + (far if math.isfinite(far) else 0.0)


def power_noncentral_t(
    effect: float, se: float, nu: float | None, alpha_star: float, *, sided: str = "one"
) -> float:
    """The exact power of a t test at the level ``alpha_star`` against the true effect ``effect`` with standard
    error ``se``: ``P(t'(nu, effect / se) > t_{1-alpha*, nu})`` one-sided, plus the far tail two-sided (with
    ``alpha*/2``); the normal when ``nu`` is None."""
    s = _check_se(se, positive=True)
    df = _check_nu(nu)
    alpha_star = check_open_unit(alpha_star, "alpha_star")
    _check_sided(sided)
    try:
        e = float(effect)
    except (TypeError, ValueError):
        raise QuantLabError("invalid_parameter", f"effect must be a number, got {effect!r}") from None
    if not math.isfinite(e):
        raise QuantLabError("invalid_parameter", f"effect must be finite, got {effect!r}")
    return _power_of(e / s, df, alpha_star, sided)


def mde_t(
    se: float, nu: float | None, alpha_star: float, *, power: float = 0.80, sided: str = "one"
) -> float:
    """The effect whose exact power at the level ``alpha*`` is ``power`` (see the module docstring)."""
    s = _check_se(se)
    alpha_star = check_open_unit(alpha_star, "alpha_star")
    power = check_open_unit(power, "power")
    _check_sided(sided)
    df = _check_nu(nu)
    if not power > alpha_star:  # the power at no effect is the level (two-sided: also alpha*)
        raise QuantLabError("invalid_parameter", f"power must exceed the level {alpha_star!r}, got {power!r}")
    if math.isnan(s):
        return math.nan
    if sided == "one" and df is None:
        return float((norm.ppf(1.0 - alpha_star) + norm.ppf(power)) * s)
    a = alpha_star if sided == "one" else alpha_star / 2.0
    crit = norm.ppf(1.0 - a) if df is None else student_t.ppf(1.0 - a, df)
    guess = float(crit + (norm.ppf(power) if df is None else student_t.ppf(power, df)))
    hi = max(guess, 1.0)
    while _power_of(hi, df, alpha_star, sided) < power:  # the power rises with delta >= 0
        hi *= 2.0
    try:
        delta = brentq(lambda d: _power_of(d, df, alpha_star, sided) - power, 0.0, hi, xtol=1e-12, rtol=1e-12)
    except (ValueError, RuntimeError) as e:  # a power function scipy cannot evaluate there
        raise QuantLabError(
            "invalid_parameter", f"the minimum detectable effect was not solved: {e}"
        ) from None
    got = _power_of(delta, df, alpha_star, sided)
    if not abs(got - power) <= MDE_POWER_TOL:
        raise QuantLabError("invalid_parameter", f"the minimum detectable effect was not solved: its power is "
                            f"{got!r}, not {power!r}")  # fmt: skip
    return float(delta * s)
