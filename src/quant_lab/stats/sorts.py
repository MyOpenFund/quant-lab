"""Quantile portfolio sorts.

``quantile_sorts(df, signal, target, period, q=5, *, overlapping, nw_lags=6, min_per_quantile=1,
min_periods=2, p_dist="t")``

Per period (sorted order of the ``period`` column), rows with NaN in ``signal``, ``target`` or the period are
dropped (``dropped`` counts them). Each row gets a quantile from its average rank of ``signal`` within the
period: ``bucket = floor(q * (rank - 0.5) / n)``, in ``0 .. q-1``. Tied signals share a rank and therefore
always share a bucket, so heavy ties can leave buckets unequal or empty. The period spread is the mean
``target`` of the top bucket minus that of the bottom bucket.

Skipped and counted in ``skipped_periods`` (only non-zero counts appear), checked in this order:

- ``too_few_entities``: fewer than ``q * min_per_quantile`` complete rows;
- ``constant_signal``: the signal has no spread;
- ``empty_extreme_quantile``: ties left the top or bottom bucket empty.

``spread`` is the mean of the period spreads over kept periods; ``t`` and the two-sided ``p`` are
``newey_west_mean(spreads, nw_lags, p_dist=p_dist)`` (default Student's t with ``periods - 1`` degrees of
freedom; the analytic p is oversized with few periods, see the size table in
``quant_lab.stats.hac.newey_west_mean``; ``analytic_p_oversized`` is True below 60 kept periods;
``lags_used`` is the lag actually used). Fewer than ``min_periods`` (default 2, at least 2) kept periods:
``spread``/``t``/``p`` NaN with ``reason`` ``too_few_periods`` (never a raise).

``overlapping`` is required and declares whether the target windows of consecutive periods overlap (e.g. a
6-month forward return sampled monthly). Overlapping windows make period spreads serially correlated by
construction and a Newey-West t with few lags still overstates significance; ``t_overstated`` is then True
and the t must be read as an upper bound.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import rankdata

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

__all__ = ["SortResult", "quantile_sorts"]


@dataclass(frozen=True)
class SortResult:
    """Quantile-sort result. ``period_spreads`` is excluded from ``==`` and ``repr``; ``to_dict()`` is
    JSON-safe (NaN -> None, period keys as strings)."""

    spread: float
    t: float
    periods: int
    t_overstated: bool
    skipped_periods: dict[str, int] = field(default_factory=dict)
    period_spreads: pd.Series = field(
        compare=False, repr=False, default_factory=lambda: pd.Series(dtype=float)
    )
    obs: int = 0
    dropped: int = 0
    reason: str | None = None
    p: float = math.nan
    p_dist: str = "t"
    lags_used: int = 0
    lrv: str = "ewc"
    nu: int | None = None

    @property
    def analytic_p_oversized(self) -> bool:
        """Only the legacy Newey-West t is oversized on short series."""
        return self.lrv == "nw_legacy" and self.periods < OVERSIZED_BELOW_PERIODS

    @property
    def df(self) -> int | None:
        if self.lrv == "ewc":
            return self.nu
        return self.periods - 1 if self.lrv == "nw_legacy" and self.p_dist == "t" else None

    def to_dict(self) -> dict:
        s = self.period_spreads
        return json_safe(
            {
                "spread": self.spread,
                "t": self.t,
                "p": self.p,
                "p_dist": self.p_dist,
                "periods": self.periods,
                "t_overstated": self.t_overstated,
                "skipped_periods": self.skipped_periods,
                "obs": self.obs,
                "dropped": self.dropped,
                "reason": self.reason,
                "lags_used": self.lags_used,
                "analytic_p_oversized": self.analytic_p_oversized,
                "lrv": self.lrv,
                "nu": self.nu,
                "period_spreads": series_records(s.index, {"spread": s.to_numpy()}),
            }
        )


def quantile_sorts(
    df: pd.DataFrame,
    signal: str,
    target: str,
    period: str,
    q: int = 5,
    *,
    overlapping: bool,
    nw_lags: int | None = None,
    min_per_quantile: int = 1,
    min_periods: int = 2,
    lrv: str = "ewc",
    p_dist: str | None = None,
) -> SortResult:
    if not isinstance(overlapping, bool):
        raise QuantLabError("invalid_parameter", f"overlapping must be True or False, got {overlapping!r}")
    check_columns(df, [signal, target, period])
    q = check_int(q, "q", minimum=2)
    min_per_quantile = check_int(min_per_quantile, "min_per_quantile", minimum=1)
    lrv, nw_lags, p_dist = resolve_hac(lrv, nw_lags, p_dist)
    min_periods = check_int(min_periods, "min_periods", minimum=2)
    values = numeric_frame(df, [signal, target])
    values[period] = df[period]
    complete = values.notna().all(axis=1)
    dropped = int((~complete).sum())
    values = values[complete]

    skipped: Counter[str] = Counter()
    keys, spreads, obs = [], [], 0
    for key, g in values.groupby(period, sort=True):
        n = len(g)
        if n < q * min_per_quantile:
            skipped["too_few_entities"] += 1
            continue
        s = g[signal].to_numpy()
        if is_constant(s, float(np.max(np.abs(s)))):
            skipped["constant_signal"] += 1
            continue
        bucket = np.floor(q * (rankdata(s, method="average") - 0.5) / n).astype(int)
        top, bottom = bucket == q - 1, bucket == 0
        if not top.any() or not bottom.any():
            skipped["empty_extreme_quantile"] += 1
            continue
        tv = g[target].to_numpy()
        keys.append(key)
        spreads.append(float(tv[top].mean() - tv[bottom].mean()))
        obs += n

    per = pd.Series(spreads, index=pd.Index(keys, name=period), name="spread", dtype=float)
    lags_used = lags_reported(lrv, nw_lags, len(per))
    nu = ewc_nu(len(per)) if lrv == "ewc" else None
    if len(per) < min_periods:
        return SortResult(
            math.nan,
            math.nan,
            len(per),
            overlapping,
            dict(skipped),
            per,
            obs,
            dropped,
            "too_few_periods",
            math.nan,
            p_dist,
            lags_used,
            lrv,
            nu,
        )
    if lrv == "nw_legacy":
        r = hac_mean(per.to_numpy(), lrv=lrv, lags=nw_lags, p_dist=p_dist)
    else:
        r = hac_mean(per.to_numpy(), lrv=lrv)
    return SortResult(
        r.mean,
        r.t,
        len(per),
        overlapping,
        dict(skipped),
        per,
        obs,
        dropped,
        r.reason,
        r.p,
        p_dist,
        lags_used,
        lrv,
        nu,
    )
