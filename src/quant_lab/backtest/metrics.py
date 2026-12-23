"""Performance and risk metrics of a backtest, on its attribution curve.

``performance_metrics(equity)`` reads the equity frame of a run (``BacktestResult.equity``): per session the
attribution level, the attribution return ``attribution_pnl[s] / E_attr(s - 1)`` (with ``E_attr`` before the
first session the initial equity), the cash return and the gross and net exposure. With ``P`` the periods per
year, ``r`` the finite attribution returns, ``T`` their count and ``x = r - cash_return`` the excess returns
(the raw returns when the sheet declares no cash rate, since the cash return is then 0):

- ``cagr = (E_T / E_0)^(P / T) - 1``, ``None`` when the attribution level is ever at or below zero (no real
  power of a negative ratio);
- ``volatility = sd(r) sqrt(P)`` (``ddof=1``);
- ``sharpe_naive = mean(x) / sd(x) sqrt(P)``;
- ``sharpe_lo = mean(x) / sqrt(ewc_lrv(x - mean(x), ewc_nu(T))) sqrt(P)``, the EWC long-run variance of
  ``quant_lab.stats.hac`` in place of the variance (Lo 2002 with the 2a estimator);
- ``sortino = mean(x) / sqrt(mean(min(x, 0)^2)) sqrt(P)`` (target 0);
- ``max_drawdown = min(E_s / max_{u <= s} E_u - 1)``, the running peak starting at ``E_0``;
- ``calmar = cagr / |max_drawdown|``;
- ``hit_rate``: the share of sessions with a positive return;
- ``turnover_per_decision`` (one-way: half of ``sum |target weight - held weight|``, averaged over the
  decisions) and ``turnover_annual`` (the one-way total over the years of the period, ``T / P``);
- ``gross_exposure`` and ``net_exposure``: the mean over sessions of the exposure over the booking equity
  (sessions with booking equity at or below zero left out);
- ``costs``, ``financing``, ``borrow`` (paid, positive when paid) and ``interest`` (earned): the cash legs'
  totals over the initial equity.

The frame is read as given: a run floored at its bankruptcy session (``evaluation.on_bankrupt: stop``) passes its
rows up to and including that session (``inference.metrics_cut``), so ``max_drawdown`` is -1 there, ``cagr`` and
``calmar`` are ``None`` and the dispersions include the fall to zero.

A quantity that is undefined is ``None``, never NaN or infinite: fewer than 2 returns for a dispersion, a
standard deviation (or a long-run variance's square root) at or below ``ZERO_SD_TOL`` (a flat curve), no
negative excess return for Sortino, no drawdown for Calmar.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from quant_lab.stats.hac import ewc_lrv, ewc_nu

__all__ = ["METRIC_KEYS", "PERIODS_PER_YEAR", "ZERO_SD_TOL", "excess_returns", "performance_metrics"]

PERIODS_PER_YEAR = 252
# A standard deviation at or below this is a flat curve: its ratios are None, not a float-noise infinity
# [OURS: constant returns leave a standard deviation of about 1e-19; daily returns of a live book are ~1e-2].
ZERO_SD_TOL = 1e-12

METRIC_KEYS = (
    "cagr", "volatility", "sharpe_naive", "sharpe_lo", "sortino", "max_drawdown", "calmar", "hit_rate",
    "turnover_per_decision", "turnover_annual", "gross_exposure", "net_exposure", "costs", "financing",
    "borrow", "interest", "sessions",
)  # fmt: skip


def _num(x) -> float | None:
    if x is None:
        return None
    f = float(x)
    return f if math.isfinite(f) else None


def excess_returns(equity: pd.DataFrame) -> np.ndarray:
    """``attribution_return - cash_return`` per session (NaN kept; no ``cash_return`` column: the raw returns)."""
    r = np.asarray(equity["attribution_return"], dtype=float) if len(equity) else np.zeros(0)
    if "cash_return" in equity and len(equity):
        c = np.asarray(equity["cash_return"], dtype=float)
        return r - np.where(np.isnan(c), 0.0, c)
    return r.copy()


def _initial(equity: pd.DataFrame, initial_equity: float | None) -> float | None:
    if initial_equity is not None:
        return float(initial_equity)
    if "attribution" not in equity or not len(equity):
        return 1.0
    lv0, r0 = float(equity["attribution"].iloc[0]), float(equity["attribution_return"].iloc[0])
    return lv0 / (1.0 + r0) if math.isfinite(r0) and r0 != -1.0 else lv0


def performance_metrics(
    equity: pd.DataFrame,
    *,
    periods_per_year: int = PERIODS_PER_YEAR,
    initial_equity: float | None = None,
    turnover: Sequence[float] | None = None,
    cash_legs: Mapping[str, float] | None = None,
) -> dict[str, float | None]:
    """The metrics of the module docstring, keyed as ``METRIC_KEYS`` (``sessions`` is ``T``). ``initial_equity``
    defaults to the level before the first row (read back from its return); ``turnover`` is the per-decision
    ``sum |target weight - held weight|`` (the journal's ``turnover``) and ``cash_legs`` the cash legs' totals;
    without them, those metrics are ``None``."""
    P = int(periods_per_year)
    out: dict[str, float | None] = dict.fromkeys(METRIC_KEYS)
    r_all = np.asarray(equity["attribution_return"], dtype=float) if len(equity) else np.zeros(0)
    ok = np.isfinite(r_all)
    r = r_all[ok]
    x = excess_returns(equity)[ok] if len(equity) else np.zeros(0)
    T = int(r.size)
    out["sessions"] = float(T)
    e0 = _initial(equity, initial_equity)
    if "attribution" in equity and len(equity):
        lv = np.asarray(equity["attribution"], dtype=float)
        lv = lv[np.isfinite(lv)]
    else:
        lv = (e0 or 1.0) * np.cumprod(1.0 + r)
    positive = e0 is not None and e0 > 0 and bool((lv > 0).all())
    if T and len(lv) and positive:
        out["cagr"] = _num((lv[-1] / e0) ** (P / T) - 1.0)
    if len(lv) and e0 is not None:
        peak = np.maximum.accumulate(np.concatenate([[e0], lv]))[1:]
        dd = np.where(peak > 0, lv / np.where(peak > 0, peak, 1.0) - 1.0, np.nan)
        out["max_drawdown"] = _num(np.nanmin(dd)) if np.isfinite(dd).any() else None
    if T:
        out["hit_rate"] = float((r > 0).mean())
    if T >= 2:
        sd = float(np.std(r, ddof=1))
        out["volatility"] = sd * math.sqrt(P)
        mx = float(x.mean())
        sdx = float(np.std(x, ddof=1))
        if sdx > ZERO_SD_TOL:
            out["sharpe_naive"] = _num(mx / sdx * math.sqrt(P))
            lrv = float(ewc_lrv(x - mx, ewc_nu(T)))
            if lrv > ZERO_SD_TOL**2:
                out["sharpe_lo"] = _num(mx / math.sqrt(lrv) * math.sqrt(P))
        down = math.sqrt(float(np.mean(np.minimum(x, 0.0) ** 2)))
        if down > ZERO_SD_TOL:
            out["sortino"] = _num(mx / down * math.sqrt(P))
    if out["cagr"] is not None and out["max_drawdown"] is not None and out["max_drawdown"] < 0:
        out["calmar"] = _num(out["cagr"] / abs(out["max_drawdown"]))
    if turnover is not None:
        t = np.asarray(list(turnover), dtype=float)
        if t.size:
            out["turnover_per_decision"] = _num(t.mean() / 2.0)
            if T:
                out["turnover_annual"] = _num(t.sum() / 2.0 / (T / P))
    if {"gross_exposure", "net_exposure", "booking"} <= set(equity.columns) and len(equity):
        b = np.asarray(equity["booking"], dtype=float)
        live = np.isfinite(b) & (b > 0)
        if live.any():
            out["gross_exposure"] = _num(
                np.mean(np.asarray(equity["gross_exposure"], dtype=float)[live] / b[live])
            )
            out["net_exposure"] = _num(
                np.mean(np.asarray(equity["net_exposure"], dtype=float)[live] / b[live])
            )
    if cash_legs is not None and e0:
        legs = {k: float(v) for k, v in cash_legs.items()}
        for k, sign in (("costs", -1.0), ("financing", -1.0), ("borrow", -1.0), ("interest", 1.0)):
            out[k] = _num(sign * legs.get(k, 0.0) / e0 + 0.0)  # + 0.0: no negative zero
    return out
