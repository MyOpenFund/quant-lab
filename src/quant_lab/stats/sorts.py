"""Quantile portfolio sorts.

``quantile_sorts(df, signal, target, period, q=5, *, overlapping, nw_lags=6, min_per_quantile=1)``

Per period (sorted order of the ``period`` column), rows with NaN in ``signal``, ``target`` or the period are
dropped (``dropped`` counts them). Each row gets a quantile from its average rank of ``signal`` within the
period: ``bucket = floor(q * (rank - 0.5) / n)``, in ``0 .. q-1``. Tied signals share a rank and therefore
always share a bucket, so heavy ties can leave buckets unequal or empty. The period spread is the mean
``target`` of the top bucket minus that of the bottom bucket.

Skipped and counted in ``skipped_periods`` (only non-zero counts appear), checked in this order:

- ``too_few_entities``: fewer than ``q * min_per_quantile`` complete rows;
- ``constant_signal``: the signal has no spread;
- ``empty_extreme_quantile``: ties left the top or bottom bucket empty.

``spread`` is the mean of the period spreads over kept periods and ``t`` is ``newey_west_mean(spreads,
nw_lags)``. Fewer than 2 kept periods: ``spread``/``t`` NaN with ``reason`` ``too_few_periods`` (never a raise).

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
from quant_lab.stats._common import check_columns, check_int, check_lags, is_constant, numeric_frame
from quant_lab.stats.hac import newey_west_mean

__all__ = ["SortResult", "quantile_sorts"]


@dataclass(frozen=True)
class SortResult:
    spread: float
    t: float
    periods: int
    t_overstated: bool
    skipped_periods: dict[str, int] = field(default_factory=dict)
    period_spreads: pd.Series = field(default=None, repr=False)
    obs: int = 0
    dropped: int = 0
    reason: str | None = None


def quantile_sorts(
    df: pd.DataFrame,
    signal: str,
    target: str,
    period: str,
    q: int = 5,
    *,
    overlapping: bool,
    nw_lags: int = 6,
    min_per_quantile: int = 1,
) -> SortResult:
    if not isinstance(overlapping, bool):
        raise QuantLabError("invalid_parameter", f"overlapping must be True or False, got {overlapping!r}")
    check_columns(df, [signal, target, period])
    q = check_int(q, "q", minimum=2)
    min_per_quantile = check_int(min_per_quantile, "min_per_quantile", minimum=1)
    nw_lags = check_lags(nw_lags)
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
    if len(per) < 2:
        return SortResult(math.nan, math.nan, len(per), overlapping, dict(skipped), per, obs, dropped,
                          "too_few_periods")
    r = newey_west_mean(per.to_numpy(), lags=nw_lags)
    return SortResult(r.mean, r.t, len(per), overlapping, dict(skipped), per, obs, dropped, r.reason)
