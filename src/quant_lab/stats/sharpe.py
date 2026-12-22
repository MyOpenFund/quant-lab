"""The probabilistic and the deflated Sharpe ratio, and the minimum detectable Sharpe.

Every Sharpe here is **non-annualised**: mean over standard deviation of the per-period series, with
``T`` the number of periods.

- ``sharpe_moments(x)``: ``sr = mean / sd`` (``ddof = 1``), the sample skewness ``skew`` and the sample
  **non-excess** kurtosis ``kurt`` (moment estimators, ``scipy.stats.skew(bias=True)`` and
  ``kurtosis(fisher=False, bias=True)``). NaN values are dropped and counted.
- ``psr(m, sr_star)``: Bailey and Lopez de Prado (2012), "The Sharpe ratio efficient frontier",
  J. of Risk 15(2), eq. (11), built on the asymptotic distribution of the Sharpe estimate in eq. (8)::

      PSR(SR*) = Phi( (SR - SR*) sqrt(T - 1) / sqrt(1 - skew SR + (kurt - 1) / 4 SR^2) )

  ``sharpe_se(m, sr)`` is ``sqrt((1 - skew sr + (kurt - 1) / 4 sr^2) / (T - 1))``. A non-positive radicand
  (possible with a kurtosis close to 1 and a large ``|sr|``) gives NaN; it is reported, never clipped.
  Moments that no distribution has, ``kurt < 1 + skew^2`` (Pearson 1916, "Mathematical contributions to
  the theory of evolution XIX", Phil. Trans. R. Soc. A 216; typically an excess kurtosis passed as
  ``kurt``), also give NaN with ``degenerate_moments``, within ``KURT_BOUND_TOL`` (the paper's example sits
  exactly on the bound).
- ``expected_max_sharpe(V, N)``: Bailey and Lopez de Prado (2014), "The deflated Sharpe ratio",
  J. of Portfolio Management 40(5), 94-107, eq. (1)::

      SR0 = sqrt(V) ((1 - g) Phi^-1(1 - 1/N) + g Phi^-1(1 - 1/(N e))),  g = 0.5772156649 (Euler-Mascheroni)

  with ``V`` the variance of the trial Sharpes and ``N`` the number of independent trials, a real number
  ``>= 1`` (an effective N). The bracket is negative below N of about 1.28 (N = 1.05 gives about
  -0.48 sqrt(V)), which would make the deflated ratio larger than PSR(0); SR0 is therefore
  ``max(0, formula)``, and N = 1 gives 0. The quantiles are computed as ``Phi^-1`` of the upper tail
  (``norm.isf(1/N)``), which keeps their digits at large N.
- ``deflated_sharpe(m, trial_var=, n_eff=)``: the same paper, eq. (2): ``DSR = PSR(SR0)``. The trial
  variance used is ``max(trial_var, 1 / T)`` (``1 / T`` when ``trial_var`` is None: fewer than two
  comparable trials), the floor being the variance of a Sharpe estimate under the null. With ``n_eff == 1``
  the result is PSR(0) and is labelled ``"psr"``. The paper's numerical example (pp. 9-10: N = 100,
  V = 1/2 annualised, T = 1250, SR = 2.5 annualised, skew -3, kurtosis 10, 250 periods a year) gives
  SR0 = 0.1132 and DSR = 0.9004; the tests replicate it.
- ``mde_sharpe(m, sr0)``: the smallest Sharpe that a one-sided test of ``SR > SR0`` at ``level`` detects
  with probability ``power``, ``SR0 + (z_level + z_power) sharpe_se(m, SR0)``, the PSR standard error
  evaluated at SR0 (normal approximation of the Sharpe estimator). Multiply by the series' standard
  deviation for a mean.

Degenerate series (fewer than two values, zero variance) give NaN with a ``reason``. Bad parameters are
refused with ``[invalid_parameter]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats as sps

from quant_lab.errors import QuantLabError
from quant_lab.stats._common import (
    as_vector,
    check_n_eff,
    check_open_unit,
    check_real,
    is_constant,
    json_safe,
)

__all__ = [
    "EULER_GAMMA",
    "KURT_BOUND_TOL",
    "DSRResult",
    "SharpeMoments",
    "deflated_sharpe",
    "expected_max_sharpe",
    "mde_sharpe",
    "psr",
    "raw_sr0_factor",
    "sharpe_moments",
    "sharpe_se",
]

EULER_GAMMA = 0.5772156649015329
"""The Euler-Mascheroni constant of the expected-maximum formula."""

KURT_BOUND_TOL = 1e-9
"""Relative tolerance of the moment bound ``kurt >= 1 + skew^2``: moments below
``(1 + skew^2) (1 - KURT_BOUND_TOL)`` are degenerate."""


@dataclass(frozen=True)
class SharpeMoments:
    """The non-annualised Sharpe ratio of a series with the moments PSR needs.

    ``T`` is the number of non-missing values, ``dropped`` the NaN count; ``reason`` is
    ``too_few_observations`` (``T < 2``) or ``zero_variance``, with ``sr`` (and the moments) NaN."""

    sr: float
    T: int
    skew: float
    kurt: float
    reason: str | None = None
    dropped: int = 0

    @property
    def degenerate_reason(self) -> str | None:
        """Why the moments cannot give a PSR: ``reason`` when set, ``too_few_observations`` for ``T < 2``,
        ``degenerate_moments`` for a non-finite moment or ``kurt < 1 + skew^2``; None otherwise."""
        if self.reason is not None:
            return self.reason
        if self.T < 2:
            return "too_few_observations"
        if not all(math.isfinite(v) for v in (self.sr, self.skew, self.kurt)):
            return "degenerate_moments"
        bound = 1.0 + self.skew * self.skew
        if self.kurt < bound * (1.0 - KURT_BOUND_TOL):
            return "degenerate_moments"
        return None

    def to_dict(self) -> dict:
        return json_safe(
            {
                "sr": self.sr,
                "T": self.T,
                "skew": self.skew,
                "kurt": self.kurt,
                "reason": self.reason,
                "dropped": self.dropped,
            }
        )


@dataclass(frozen=True)
class DSRResult:
    """``dsr = PSR(sr0)``; ``trial_var_used`` the trial variance after the ``1 / T`` floor
    (``floor_applied``); ``sr0_clipped`` when the expected-maximum formula was negative and SR0 set to 0;
    ``label`` ``"psr"`` when ``n_eff == 1`` (the result is PSR(0)), else ``"dsr"``; ``reason`` names why
    ``dsr`` is NaN (``too_few_observations``, ``zero_variance``, ``degenerate_moments``)."""

    dsr: float
    sr0: float
    trial_var_used: float
    floor_applied: bool
    label: str
    n_eff: float
    sr0_clipped: bool = False
    reason: str | None = None

    def to_dict(self) -> dict:
        return json_safe(
            {
                "dsr": self.dsr,
                "sr0": self.sr0,
                "trial_var_used": self.trial_var_used,
                "floor_applied": self.floor_applied,
                "label": self.label,
                "n_eff": self.n_eff,
                "sr0_clipped": self.sr0_clipped,
                "reason": self.reason,
            }
        )


def sharpe_moments(x) -> SharpeMoments:
    a = as_vector(x, "x")
    nan = np.isnan(a)
    a = a[~nan]
    T, dropped = int(a.size), int(nan.sum())
    if T < 2:
        return SharpeMoments(math.nan, T, math.nan, math.nan, "too_few_observations", dropped)
    if is_constant(a, float(np.max(np.abs(a)))):
        return SharpeMoments(math.nan, T, math.nan, math.nan, "zero_variance", dropped)
    sr = float(a.mean() / a.std(ddof=1))
    skew = float(sps.skew(a, bias=True))
    kurt = float(sps.kurtosis(a, fisher=False, bias=True))
    return SharpeMoments(sr, T, skew, kurt, None, dropped)


def sharpe_se(m: SharpeMoments, sr: float) -> float:
    """``sqrt((1 - skew sr + (kurt - 1) / 4 sr^2) / (T - 1))``; NaN for a non-positive radicand or when
    ``m.degenerate_reason`` is set."""
    sr = float(sr)
    if m.degenerate_reason is not None or not math.isfinite(sr):
        return math.nan
    radicand = 1.0 - m.skew * sr + (m.kurt - 1.0) / 4.0 * sr * sr
    if radicand <= 0.0:
        return math.nan
    return math.sqrt(radicand / (m.T - 1))


def psr(m: SharpeMoments, sr_star: float = 0.0) -> float:
    """PSR(SR*) of Bailey and Lopez de Prado (2012), eq. (11); NaN on degenerate moments."""
    sr_star = check_real(sr_star, "sr_star")
    if not math.isfinite(m.sr):
        return math.nan
    se = sharpe_se(m, m.sr)
    if math.isnan(se):
        return math.nan
    return float(sps.norm.cdf((m.sr - sr_star) / se))


def raw_sr0_factor(n_eff: float) -> float:
    """The unclipped bracket of Bailey and Lopez de Prado (2014), eq. (1),
    ``(1 - g) Phi^-1(1 - 1/N) + g Phi^-1(1 - 1/(N e))``, through the upper-tail inverse ``norm.isf``;
    negative below N of about 1.28, ``-inf`` at N = 1."""
    n = check_n_eff(n_eff)
    return float((1.0 - EULER_GAMMA) * sps.norm.isf(1.0 / n) + EULER_GAMMA * sps.norm.isf(1.0 / (n * math.e)))


def _sr0(trial_var: float, n: float) -> tuple[float, bool]:
    if n == 1.0:
        return 0.0, False
    factor = raw_sr0_factor(n)
    if factor < 0.0:
        return 0.0, True
    return math.sqrt(trial_var) * factor, False


def expected_max_sharpe(trial_var: float, n_eff: float) -> float:
    """SR0 of Bailey and Lopez de Prado (2014), eq. (1), clipped at 0 (a plain ``0.0``, never ``-0.0``);
    0 at ``n_eff == 1``."""
    v = check_real(trial_var, "trial_var", minimum=0.0)
    return _sr0(v, check_n_eff(n_eff))[0]


def deflated_sharpe(
    m: SharpeMoments, *, trial_var: float | None, n_eff: float, T_floor: int | None = None
) -> DSRResult:
    """DSR = PSR(SR0), Bailey and Lopez de Prado (2014), eq. (2).

    ``trial_var`` is the variance of the comparable trials' (non-annualised) Sharpes, None with fewer than
    two; the floor ``1 / T`` uses ``T_floor`` when given, else ``m.T``.

    The PSR is asymptotic (the paper's eq. (8) rests on the central limit theorem): this function sets no
    minimum ``T`` beyond 2, and the caller gates short series."""
    n = check_n_eff(n_eff)
    if trial_var is not None:
        trial_var = check_real(trial_var, "trial_var", minimum=0.0)
    if T_floor is not None:
        if isinstance(T_floor, bool) or not isinstance(T_floor, (int, np.integer)) or T_floor < 1:
            raise QuantLabError("invalid_parameter", f"T_floor must be an integer >= 1, got {T_floor!r}")
        t_floor = int(T_floor)
    else:
        t_floor = m.T
    label = "psr" if n == 1.0 else "dsr"
    floor = 1.0 / t_floor if t_floor >= 1 else math.nan
    if trial_var is None:
        used, floor_applied = floor, True
    else:
        floor_applied = bool(trial_var < floor)
        used = floor if floor_applied else trial_var
    reason = m.degenerate_reason or (None if math.isfinite(used) else "too_few_observations")
    if reason is not None:
        return DSRResult(math.nan, math.nan, used, floor_applied, label, n, False, reason)
    sr0, clipped = _sr0(used, n)
    dsr = psr(m, sr0)
    reason = "degenerate_moments" if math.isnan(dsr) else None
    return DSRResult(dsr, sr0, used, floor_applied, label, n, clipped, reason)


def mde_sharpe(m: SharpeMoments, sr0: float, *, level: float = 0.95, power: float = 0.80) -> float:
    """``SR0 + (z_level + z_power) sharpe_se(m, SR0)``: the Sharpe a one-sided PSR(SR0) test at ``level``
    detects with probability ``power``. NaN on degenerate moments; ``m.degenerate_reason`` names why."""
    sr0 = check_real(sr0, "sr0")
    level = check_open_unit(level, "level")
    power = check_open_unit(power, "power")
    se = sharpe_se(m, sr0)
    if math.isnan(se):
        return math.nan
    return float(sr0 + (sps.norm.ppf(level) + sps.norm.ppf(power)) * se)
