"""Backtest metrics on the attribution curve, against closed forms, and the attribution return's denominator."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from backtest_world import World
from quant_lab.backtest.engine import run_backtest
from quant_lab.backtest.metrics import METRIC_KEYS, ZERO_SD_TOL, excess_returns, performance_metrics
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.stats.hac import ewc_lrv, ewc_nu

CAL = TradingCalendar("XNYS")


def frame(returns, cash=None, initial=1.0, gross=None, net=None) -> pd.DataFrame:
    r = np.asarray(returns, dtype=float)
    lv = initial * np.cumprod(np.where(np.isnan(r), 0.0, r) + 1.0)
    n = len(r)
    return pd.DataFrame(
        {
            "session": list(range(n)),
            "booking": lv,
            "attribution": lv,
            "attribution_return": r,
            "cash_return": np.zeros(n) if cash is None else np.asarray(cash, dtype=float),
            "gross_exposure": np.zeros(n) if gross is None else np.asarray(gross, dtype=float),
            "net_exposure": np.zeros(n) if net is None else np.asarray(net, dtype=float),
        }
    )


def levels_frame(levels, initial=1.0) -> pd.DataFrame:
    lv = np.asarray(levels, dtype=float)
    prev = np.concatenate([[initial], lv[:-1]])
    df = frame(lv / prev - 1.0, initial=initial)
    df["attribution"] = lv
    df["booking"] = lv
    return df


def test_cagr_and_volatility_closed_form():  # 252 sessions of +0.001
    m = performance_metrics(frame([0.001] * 252))
    assert m["cagr"] == pytest.approx(1.001**252 - 1) and m["volatility"] == pytest.approx(0.0)


def test_hit_rate_counts_positive_sessions_only():
    assert performance_metrics(frame([0.01, 0.0, -0.01, 0.0]), initial_equity=1.0)["hit_rate"] == 0.25


def test_max_drawdown():  # attribution 1, 1.2, 0.9, 1.1
    m = performance_metrics(levels_frame([1.0, 1.2, 0.9, 1.1]), initial_equity=1.0)
    assert m["max_drawdown"] == pytest.approx(-0.25)


def test_max_drawdown_starts_its_peak_at_the_initial_equity():
    m = performance_metrics(levels_frame([0.8, 0.9]), initial_equity=1.0)
    assert m["max_drawdown"] == pytest.approx(-0.2)


def test_sharpe_lo_uses_ewc():
    rng = np.random.default_rng(3)
    r = rng.normal(0.0005, 0.01, 300)
    c = np.full(300, 0.0001)
    m = performance_metrics(frame(r, cash=c))
    x = r - c
    assert m["sharpe_lo"] == pytest.approx(
        x.mean() / math.sqrt(ewc_lrv(x - x.mean(), ewc_nu(len(x)))) * math.sqrt(252)
    )
    assert m["sharpe_naive"] == pytest.approx(x.mean() / x.std(ddof=1) * math.sqrt(252))
    down = math.sqrt(np.mean(np.minimum(x, 0.0) ** 2))
    assert m["sortino"] == pytest.approx(x.mean() / down * math.sqrt(252))
    assert m["hit_rate"] == pytest.approx((r > 0).mean())
    assert m["calmar"] == pytest.approx(m["cagr"] / abs(m["max_drawdown"]))


def test_excess_equals_raw_without_a_cash_return():
    r = np.random.default_rng(4).normal(0.0, 0.01, 50)
    df = frame(r)
    assert np.array_equal(excess_returns(df), r)
    assert performance_metrics(df)["sharpe_naive"] == pytest.approx(r.mean() / r.std(ddof=1) * math.sqrt(252))


def test_a_flat_curve_has_no_ratio():
    for r in ([0.0] * 30, [0.001] * 30):
        m = performance_metrics(frame(r))
        assert m["sharpe_naive"] is None and m["sharpe_lo"] is None and m["sortino"] is None
        assert m["volatility"] is not None and m["volatility"] <= ZERO_SD_TOL * math.sqrt(252)
    flat = performance_metrics(frame([0.0] * 30))
    assert flat["calmar"] is None and flat["max_drawdown"] == 0.0 and flat["cagr"] == 0.0


def test_one_session():
    m = performance_metrics(frame([0.01]))
    assert m["sessions"] == 1 and m["cagr"] == pytest.approx(1.01**252 - 1) and m["hit_rate"] == 1.0
    assert m["volatility"] is None and m["sharpe_naive"] is None and m["sharpe_lo"] is None


def test_all_returns_nan():
    m = performance_metrics(frame([math.nan] * 5))
    assert m["sessions"] == 0
    assert all(
        m[k] is None
        for k in METRIC_KEYS
        if k not in ("sessions", "max_drawdown", "gross_exposure", "net_exposure")
    )


def test_an_empty_frame():
    m = performance_metrics(frame([]))
    assert m["sessions"] == 0 and all(v is None for k, v in m.items() if k != "sessions")


def test_a_negative_equity_path_has_no_cagr_and_no_complex_number():
    m = performance_metrics(levels_frame([0.5, -0.2, -0.1]), initial_equity=1.0)
    assert m["cagr"] is None and m["calmar"] is None
    assert all(v is None or isinstance(v, float) for v in m.values())
    assert m["max_drawdown"] == pytest.approx(-1.2)


def test_turnover_exposure_and_cash_legs():
    df = frame([0.0, 0.01, 0.0, -0.01], gross=[0.0, 1.0, 1.0, 1.0], net=[0.0, 0.5, 0.5, 0.5])
    legs = {"costs": -0.002, "financing": -0.001, "borrow": -0.0005, "interest": 0.003}
    m = performance_metrics(df, turnover=[1.0, 0.5, 0.0], cash_legs=legs, initial_equity=1.0)
    assert m["turnover_per_decision"] == pytest.approx(0.25)
    assert m["turnover_annual"] == pytest.approx(0.75 / (4 / 252))
    b = df["booking"].to_numpy()
    assert m["gross_exposure"] == pytest.approx(np.mean(df["gross_exposure"] / b))
    assert m["net_exposure"] == pytest.approx(np.mean(df["net_exposure"] / b))
    assert (m["costs"], m["financing"], m["borrow"], m["interest"]) == pytest.approx(
        (0.002, 0.001, 0.0005, 0.003)
    )


def test_attribution_return_denominator():
    days = CAL.sessions_in_range(pd.Timestamp("2024-01-02").date(), pd.Timestamp("2024-03-29").date())
    w = World(("A", "B"), start=days[0], end=days[-1])
    for e, g in (("A", 1.002), ("B", 0.999)):
        p = 100.0
        for i, d in enumerate(days):
            p *= g if i else 1.0
            w.price(e, d, p)
    for d in days:
        w.rate(d, 5.0)
    s = w.sheet(
        signal={"model": {"name": "constant", "version": "1", "params": {}}},
        portfolio={"score": {}, "long_only": True},
        evaluation={"lookahead_check": "off"},
        cash={"rate": {"source": "mkt", "series_id": "rate"}, "initial_equity": 1.0},
    )
    eq = run_backtest(s, w.catalog()).equity
    lv = eq["attribution"].to_numpy()
    pnl0, pnl1 = lv[0] - 1.0, lv[1] - lv[0]
    assert pnl1 != 0.0
    assert eq.attribution_return.iloc[0] == pytest.approx(pnl0 / 1.0) and eq.attribution_return.iloc[
        1
    ] == pytest.approx(pnl1 / (1.0 + pnl0))
    prev = np.concatenate([[1.0], lv[:-1]])
    assert np.allclose(
        eq.attribution_return.to_numpy(), np.diff(np.concatenate([[1.0], lv])) / prev, rtol=1e-12
    )
