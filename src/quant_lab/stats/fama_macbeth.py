"""Fama-MacBeth regressions on ranks.

Reference: Fama and MacBeth (1973), "Risk, return, and equilibrium: empirical tests", Journal of Political
Economy 81(3). Standard errors of the mean slope: the HAC t of ``quant_lab.stats.hac.hac_mean`` (EWC by
default, Lazarus, Lewis, Stock and Watson 2018).

``fama_macbeth(df, y, x, controls, period, min_entities=10, nw_lags=None, *, lrv="ewc", p_dist=None)``

Per period (periods in sorted order of the ``period`` column):

1. rows with NaN in ``y``, any ``x``, any control or the period are dropped (``dropped`` counts them);
2. ``y``, every ``x`` and every control are ranked within the period with ``rank_scaled``;
3. OLS of rank(y) on ``[1, rank(x...), rank(controls...)]``; the slope of each ``x`` is kept.

A period is skipped and counted in ``skipped_periods`` (only non-zero counts appear), checked in this order:

- ``too_few_entities``: fewer than ``min_entities`` complete rows;
- ``constant_target``: ``y`` has no spread (its slope would be zero by construction, not an estimate);
- ``constant_regressor``: an ``x`` or a control has no spread;
- ``singular_design``: the rank design is rank-deficient (e.g. two collinear regressors).

The slope of each ``x`` is the mean of its period slopes over the kept periods; its t and two-sided p are
``hac_mean(period slopes, lrv=lrv)``: by default EWC with Student's t(nu); ``lrv="nw"`` Newey-West with
fixed-b p; ``lrv="nw_legacy"`` the phase 1 Newey-West with ``nw_lags`` (6) and ``p_dist`` ("t"), whose p is
oversized with few periods (``analytic_p_oversized`` below 60 kept periods). ``lrv``, ``nu``, ``df`` and
``lags_used`` (0 for EWC, S for NW, the lag for ``nw_legacy``) are on the result. With fewer than ``min_periods`` (default 2, at least 2) kept periods
every slope, t and p is NaN and ``reason`` is ``too_few_periods``; when an ``x`` has the same slope in every kept period its t is NaN and
``reason`` is ``zero_variance``. The function never raises on degenerate data.

Shape with several ``x``: ``slopes`` and ``ts`` are dicts keyed by the ``x`` names; ``period_slopes`` is a
DataFrame indexed by the kept periods with one column per ``x``. ``slope`` and ``t`` return the single value
(``p`` likewise from ``ps``) when there is exactly one ``x`` and raise ``[ambiguous_slope]`` otherwise. ``periods`` is the number of kept
periods and ``obs`` the number of rows in them.

Refusals: ``[missing_column]``, ``[invalid_parameter]`` (empty ``x``, a column used twice,
``min_entities`` below ``len(x) + len(controls) + 2``, ``min_periods`` below 2, an unknown ``p_dist``),
``[invalid_input]`` (non-numeric column),
``[invalid_lags]``.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quant_lab.errors import QuantLabError
from quant_lab.stats._common import (
    OVERSIZED_BELOW_PERIODS,
    check_columns,
    check_int,
    is_constant,
    json_safe,
    numeric_frame,
    series_records,
)
from quant_lab.stats.hac import ewc_nu, hac_mean, lags_reported, resolve_hac
from quant_lab.stats.ranks import rank_scaled

__all__ = ["FMResult", "fama_macbeth"]


@dataclass(frozen=True)
class FMResult:
    """Fama-MacBeth result; per-``x`` values are dicts keyed by the ``x`` names.

    ``period_slopes`` is excluded from ``==`` and ``repr``; ``to_dict()`` is JSON-safe (NaN -> None,
    period keys as strings).
    """

    slopes: dict[str, float]
    ts: dict[str, float]
    periods: int
    obs: int
    skipped_periods: dict[str, int]
    period_slopes: pd.DataFrame = field(compare=False, repr=False, default_factory=pd.DataFrame)
    dropped: int = 0
    reason: str | None = None
    ps: dict[str, float] = field(default_factory=dict)
    p_dist: str = "t"
    lags_used: int = 0
    lrv: str = "ewc"
    nu: int | None = None
    p_bound: dict[str, bool] = field(default_factory=dict)

    @property
    def analytic_p_oversized(self) -> bool:
        """Only the legacy Newey-West t is oversized on short series."""
        return self.lrv == "nw_legacy" and self.periods < OVERSIZED_BELOW_PERIODS

    @property
    def df(self) -> int | None:
        if self.lrv == "ewc":
            return self.nu
        return self.periods - 1 if self.lrv == "nw_legacy" and self.p_dist == "t" else None

    def _single(self, values: dict[str, float]) -> float:
        if len(values) != 1:
            raise QuantLabError("ambiguous_slope", f"{len(values)} regressors: read slopes[name] / ts[name]")
        return next(iter(values.values()))

    @property
    def slope(self) -> float:
        return self._single(self.slopes)

    @property
    def t(self) -> float:
        return self._single(self.ts)

    @property
    def p(self) -> float:
        return self._single(self.ps)

    def to_dict(self) -> dict:
        ps = self.period_slopes
        return json_safe(
            {
                "slopes": self.slopes,
                "ts": self.ts,
                "ps": self.ps,
                "p_dist": self.p_dist,
                "periods": self.periods,
                "obs": self.obs,
                "skipped_periods": self.skipped_periods,
                "dropped": self.dropped,
                "reason": self.reason,
                "lags_used": self.lags_used,
                "analytic_p_oversized": self.analytic_p_oversized,
                "lrv": self.lrv,
                "nu": self.nu,
                "p_bound": self.p_bound,
                "period_slopes": series_records(ps.index, {c: ps[c].to_numpy() for c in ps.columns}),
            }
        )


def fama_macbeth(
    df: pd.DataFrame,
    y: str,
    x: Sequence[str],
    controls: Sequence[str],
    period: str,
    min_entities: int = 10,
    nw_lags: int | None = None,
    *,
    min_periods: int = 2,
    lrv: str = "ewc",
    p_dist: str | None = None,
) -> FMResult:
    x, controls = list(x), list(controls)
    if not x:
        raise QuantLabError("invalid_parameter", "x must name at least one column")
    check_columns(df, [y, *x, *controls, period])
    regs = [*x, *controls]
    min_entities = check_int(min_entities, "min_entities", minimum=len(regs) + 2)
    lrv, nw_lags, p_dist = resolve_hac(lrv, nw_lags, p_dist)
    min_periods = check_int(min_periods, "min_periods", minimum=2)
    values = numeric_frame(df, [y, *regs])
    values[period] = df[period]
    complete = values.notna().all(axis=1)
    dropped = int((~complete).sum())
    values = values[complete]

    skipped: Counter[str] = Counter()
    kept_index, kept_slopes, obs = [], [], 0
    for key, g in values.groupby(period, sort=True):
        m = len(g)
        if m < min_entities:
            skipped["too_few_entities"] += 1
            continue
        ry = rank_scaled(g[y].to_numpy())
        if is_constant(ry):
            skipped["constant_target"] += 1
            continue
        rr = [rank_scaled(g[c].to_numpy()) for c in regs]
        if any(is_constant(r) for r in rr):
            skipped["constant_regressor"] += 1
            continue
        Z = np.column_stack([np.ones(m), *rr])
        if np.linalg.matrix_rank(Z) < Z.shape[1]:
            skipped["singular_design"] += 1
            continue
        coef, *_ = np.linalg.lstsq(Z, ry, rcond=None)
        kept_index.append(key)
        kept_slopes.append(coef[1 : 1 + len(x)])
        obs += m

    per = pd.DataFrame(
        np.array(kept_slopes).reshape(-1, len(x)), index=pd.Index(kept_index, name=period), columns=x
    )
    lags_used = lags_reported(lrv, nw_lags, len(per))
    nu = ewc_nu(len(per)) if lrv == "ewc" else None
    if len(per) < min_periods:
        nan = dict.fromkeys(x, math.nan)
        return FMResult(
            nan,
            dict(nan),
            len(per),
            obs,
            dict(skipped),
            per,
            dropped,
            "too_few_periods",
            dict(nan),
            p_dist,
            lags_used,
            lrv,
            nu,
            dict.fromkeys(x, False),
        )
    slopes, ts, ps, bounds, reason = {}, {}, {}, {}, None
    for c in x:
        if lrv == "nw_legacy":
            r = hac_mean(per[c].to_numpy(), lrv=lrv, lags=nw_lags, p_dist=p_dist)
        else:
            r = hac_mean(per[c].to_numpy(), lrv=lrv)
        slopes[c], ts[c], ps[c], bounds[c] = r.mean, r.t, r.p, bool(r.p_bound)
        reason = reason or r.reason  # zero_variance: identical slopes in every period, t is NaN
    return FMResult(
        slopes, ts, len(per), obs, dict(skipped), per, dropped, reason, ps, p_dist, lags_used, lrv, nu, bounds
    )
