"""The Amihud-Hurvich reduced-bias slope of a predictive regression with one persistent predictor.

Model (Stambaugh 1999, "Predictive regressions", Journal of Financial Economics 54(3), as written in Amihud and
Hurvich 2004, eqs. (1)-(2)): ``y_t = alpha + beta x_{t-1} + u_t``, ``x_t = theta + rho x_{t-1} + v_t``, with
``u_t = phi v_t + e_t`` and ``phi = sigma_uv / sigma_v^2`` (so ``y_t = alpha + beta x_{t-1} + phi v_t + e_t``,
their eq. (5)). The OLS slope is biased, ``E[beta_hat - beta] = phi E[rho_hat - rho]`` (their eq. (3)),
and ``E[rho_hat - rho] ~ -(1 + 3 rho) / n`` (Kendall 1954).

Reference: Amihud and Hurvich (2004), "Predictive regressions: a reduced-bias estimation method", Journal of
Financial and Quantitative Analysis 39(4), 813-841, eqs. (7) and (10). With ``n`` the number of pairs
``(x_{t-1}, x_t)``, t = 1..n:

1. ``rho_hat``: the OLS slope of ``x_t`` on ``(1, x_{t-1})``; ``Var(rho_hat)`` its OLS variance
   (``s^2 / sum (x_{t-1} - mean)^2``, ``s^2`` with ``n - 2`` degrees of freedom);
2. ``rho_c = rho_hat + (1 + 3 rho_hat) / n + 3 (1 + 3 rho_hat) / n^2`` (eq. (7));
3. ``v_c_t = x_t - theta_c - rho_c x_{t-1}`` with the paper's ``theta_c = (1 - rho_c) sum_{t=1..n} x_t / n``
   (their (E3.2)); any constant in ``v_c`` is absorbed by the intercept of step 4, so ``theta_c`` does not
   change ``beta_c``, ``phi`` or their standard errors;
4. OLS of ``y_t`` on ``(1, x_{t-1}, v_c_t)``: ``beta_c`` (the slope of ``x_{t-1}``), ``phi`` (of ``v_c``)
   and ``SE(beta_c)``. Steps 1-4 run on demeaned columns, scaled to unit SD for the solve and the rank
   test, so the result does not depend on the score's level or units;
5. ``SE^2 = phi^2 Var(rho_c) + SE(beta_c)^2`` with ``Var(rho_c) = (1 + 3/n + 9/n^2)^2 Var(rho_hat)``
   (eq. (10)); ``t = beta_c / SE``.

The paper calls this standard error heuristic and gives no reference distribution; quant-lab refers ``t`` to
the standard normal [OURS]. ``p`` is two-sided, ``p_one_sided["greater"] = 1 - Phi(t)`` and
``p_one_sided["less"] = Phi(t)``.

``amihud_hurvich(y, x, *, se="ols", min_n=AH_MIN_N)``

- ``y`` holds ``y_1..y_n``, the return over the period after ``x_{t-1}``; ``x`` the ``n + 1`` scores
  ``x_0..x_n``. Refusals: ``[length_mismatch]`` (``len(x) != len(y) + 1``), ``[missing_values]`` (a NaN: a hole
  in a time series is not dropped, the caller decides), ``[non_finite]``, ``[invalid_parameter]``.
- ``se="ols"`` (default): ``SE(beta_c)`` is the augmented regression's OLS standard error, the paper's iid
  assumption. ``se="ewc"`` replaces only that term by the EWC HAC standard error of ``ols_hac(lrv="ewc")``;
  the ``phi^2 Var(rho_c)`` term is unchanged.
- ``reason``: ``too_few_observations`` when ``n < min_n`` (every value NaN); ``zero_variance`` when the lagged
  score is constant (every value NaN), or when ``v_c`` is collinear with ``(1, x_{t-1})``, the returns are
  constant or ``SE`` is 0 (estimates kept, inference NaN); ``not_enough_data`` when ``|rho_c| >= 1``
  (tested first, so a trend or an explosive score is "not enough data"): ``beta_c``, ``rho_c`` and ``phi``
  are still returned (``beta_c`` and ``phi`` when ``v_c`` is not collinear), so bias can be measured on every world, but ``se``,
  ``t`` and ``p`` are NaN; ``degenerate_lrv`` when the EWC term is undefined.
- ``assumptions``: one stationary AR(1) predictor, non-overlapping one-period returns, iid errors.

``rho_c`` must be inside (-1, 1): the paper assumes ``|rho| < 1``; ``rho_c <= -1`` is refused like
``rho_c >= 1`` [OURS].

``ah_statistic_series(y, x)`` is the per-period series ``z_t = xt_{t-1} y_t / mean(xt^2)``, ``xt`` the lagged
score residualised on ``(1, v_c_t)``; by Frisch-Waugh ``mean(z) = beta_c``. All NaN when ``zero_variance``
or with fewer than 3 pairs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.stats import norm

from quant_lab.errors import QuantLabError
from quant_lab.stats._common import as_vector, check_int, is_constant, json_safe

__all__ = ["AH_MIN_N", "AH_SE_METHODS", "PredictiveResult", "ah_statistic_series", "amihud_hurvich"]

AH_MIN_N = 20
"""Fewer pairs than this give ``too_few_observations`` [OURS]."""

AH_SE_METHODS = ("ols", "ewc")

AH_ASSUMPTIONS = ("stationary_ar1_predictor", "non_overlapping_one_period_returns", "iid_errors")


@dataclass(frozen=True)
class PredictiveResult:
    """The Amihud-Hurvich slope, its standard error and the steps that produced it."""

    beta_ols: float
    beta_c: float
    se: float
    t: float
    p: float
    p_one_sided: dict[str, float]
    rho_hat: float
    rho_c: float
    phi: float
    n: int
    se_method: str
    reason: str | None
    assumptions: tuple[str, ...] = field(default=AH_ASSUMPTIONS)

    def to_dict(self) -> dict:
        return json_safe(
            {
                "beta_ols": self.beta_ols,
                "beta_c": self.beta_c,
                "se": self.se,
                "t": self.t,
                "p": self.p,
                "p_one_sided": self.p_one_sided,
                "rho_hat": self.rho_hat,
                "rho_c": self.rho_c,
                "phi": self.phi,
                "n": self.n,
                "se_method": self.se_method,
                "reason": self.reason,
                "assumptions": self.assumptions,
            }
        )


_NAN = math.nan


def _inputs(y, x) -> tuple[np.ndarray, np.ndarray]:
    yv, xv = as_vector(y, "y"), as_vector(x, "x")
    if xv.size != yv.size + 1:
        raise QuantLabError(
            "length_mismatch", f"x must hold one score more than y (n + 1 and n), got {xv.size} and {yv.size}"
        )
    if np.isnan(yv).any() or np.isnan(xv).any():
        raise QuantLabError(
            "missing_values", "y and x must be complete: a hole in a time series is not dropped"
        )
    return yv, xv


@dataclass(frozen=True)
class _Steps:
    rho_hat: float
    var_rho: float
    rho_c: float
    d_lag: np.ndarray
    """The lagged score, demeaned."""
    v_c: np.ndarray | None
    """``v_c`` up to a constant (demeaned); ``None`` when it is collinear with ``(1, x_{t-1})``."""


def _ar_steps(xv: np.ndarray) -> _Steps | None:
    """Steps 1-3 on demeaned columns, so the result does not depend on the score's level; ``None`` when the
    lagged score is constant."""
    n = xv.size - 1
    if n <= 2:  # Var(rho_hat) has n - 2 degrees of freedom
        return None
    x_lag, x_cur = xv[:-1], xv[1:]
    if is_constant(x_lag, float(np.max(np.abs(x_lag)))):
        return None
    d_lag, d_cur = x_lag - x_lag.mean(), x_cur - x_cur.mean()
    sxx = float(d_lag @ d_lag)
    if not sxx > 0.0:
        return None
    rho_hat = float(d_lag @ d_cur) / sxx
    resid = d_cur - rho_hat * d_lag
    var_rho = float(resid @ resid) / (n - 2) / sxx
    rho_c = rho_hat + (1.0 + 3.0 * rho_hat) / n + 3.0 * (1.0 + 3.0 * rho_hat) / n**2
    # v_c = x_t - theta_c - rho_c x_{t-1}; theta_c and the means are constants the intercept absorbs.
    v_c = d_cur - rho_c * d_lag
    sd_v = float(np.sqrt(np.mean(v_c * v_c)))
    sd_l = float(np.sqrt(np.mean(d_lag * d_lag)))
    if not sd_v > 1e-12 * float(np.sqrt(np.mean(d_cur * d_cur))):
        return _Steps(rho_hat, var_rho, rho_c, d_lag, None)
    if np.linalg.matrix_rank(np.column_stack([d_lag / sd_l, v_c / sd_v])) < 2:
        return _Steps(rho_hat, var_rho, rho_c, d_lag, None)
    return _Steps(rho_hat, var_rho, rho_c, d_lag, v_c)


def amihud_hurvich(y, x, *, se: Literal["ols", "ewc"] = "ols", min_n: int = AH_MIN_N) -> PredictiveResult:
    if se not in AH_SE_METHODS:
        raise QuantLabError("invalid_parameter", f"se must be one of {AH_SE_METHODS}, got {se!r}")
    min_n = check_int(min_n, "min_n", minimum=4)
    yv, xv = _inputs(y, x)
    n = yv.size
    nan_p = {"greater": _NAN, "less": _NAN}

    def result(reason, beta_ols=_NAN, beta_c=_NAN, rho_hat=_NAN, rho_c=_NAN, phi=_NAN, s=_NAN):
        t = beta_c / s if reason is None else _NAN
        if reason is None:
            p, p1 = float(2.0 * norm.sf(abs(t))), {"greater": float(norm.sf(t)), "less": float(norm.cdf(t))}
        else:
            p, p1 = _NAN, dict(nan_p)
        return PredictiveResult(
            beta_ols, beta_c, s if reason is None else _NAN, t, p, p1, rho_hat, rho_c, phi, n, se, reason
        )

    if n < min_n:
        return result("too_few_observations")
    steps = _ar_steps(xv)
    if steps is None:
        return result("zero_variance")
    d_y = yv - yv.mean()
    beta_ols = float(steps.d_lag @ d_y) / float(steps.d_lag @ steps.d_lag)
    est = {"beta_ols": beta_ols, "rho_hat": steps.rho_hat, "rho_c": steps.rho_c}
    if steps.v_c is not None:
        # Step 4 on demeaned columns scaled to unit SD (the intercept is the demeaning; df stays n - 3).
        sd_l = float(np.sqrt(np.mean(steps.d_lag**2)))
        sd_v = float(np.sqrt(np.mean(steps.v_c**2)))
        Z = np.column_stack([steps.d_lag / sd_l, steps.v_c / sd_v])
        b, *_ = np.linalg.lstsq(Z, d_y, rcond=None)
        est["beta_c"], est["phi"] = float(b[0]) / sd_l, float(b[1]) / sd_v
    if abs(steps.rho_c) >= 1.0:
        return result("not_enough_data", **est)
    if steps.v_c is None or is_constant(yv, float(np.max(np.abs(yv)))):
        return result("zero_variance", **est)
    if se == "ols":
        u = d_y - Z @ b
        se_aug2 = float(u @ u) / (n - 3) * float(np.linalg.inv(Z.T @ Z)[0, 0]) / sd_l**2
    else:
        from quant_lab.stats.hac import ols_hac

        se_aug2 = (float(ols_hac(yv, np.column_stack([np.ones(n), Z]), lrv="ewc").bse[1]) / sd_l) ** 2
        if math.isnan(se_aug2):
            return result("degenerate_lrv", **est)
    var_rho_c = (1.0 + 3.0 / n + 9.0 / n**2) ** 2 * steps.var_rho
    s = math.sqrt(est["phi"] ** 2 * var_rho_c + se_aug2)
    if not s > 0.0:
        return result("zero_variance", **est)
    return result(None, s=s, **est)


def ah_statistic_series(y, x) -> np.ndarray:
    yv, xv = _inputs(y, x)
    steps = _ar_steps(xv)
    if steps is None or steps.v_c is None:
        return np.full(yv.size, _NAN)
    # x_{t-1} residualised on (1, v_c): both demeaned, so the constant is already out
    v = steps.v_c
    xt = steps.d_lag - (float(steps.d_lag @ v) / float(v @ v)) * v
    return xt * yv / float(np.mean(xt * xt))
