"""The registered statistic series of a run and its analytic inference (excess return, Dimson alpha, active
return, rank IC on first-release booked returns, Amihud-Hurvich on one entity), and the benchmark risk."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime

import numpy as np
import pytest
from scipy.stats import norm, spearmanr
from scipy.stats import t as student_t

from backtest_world import World, close_at
from quant_lab.backtest import (
    IC_MIN_NAMES,
    INFERENCE_MIN_N,
    Prediction,
    RegisteredInference,
    StatisticSeries,
    benchmark_risk,
    benchmark_run,
    benchmark_session_flags,
    booked_entity_returns,
    next_period_returns,
    registered_inference,
    run_backtest,
    statistic_series,
)
from quant_lab.backtest.engine import RunOptions
from quant_lab.backtest.inference import AH_PERSISTENT_RHO, _alpha_design
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.stats import amihud_hurvich, ols_hac

CAL = TradingCalendar("XNYS")
HIST = CAL.sessions_in_range(date(2023, 12, 1), date(2023, 12, 29))
KINDS = {
    "stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close"},
    "idx": {"kind": "index", "source": "mkt", "currency": "USD", "level": "level"},
}
BENCH = {"instrument": "idx", "entity": "SPX"}


def _sheet(w: World, *, hypothesis=None, evaluation=None, model="constant", portfolio=None, **over):
    d = {
        "kinds": KINDS,
        "signal": {"model": {"name": model, "version": "1", "params": {}}},
        "portfolio": portfolio or {"score": {}, "long_only": True},
        "cash": {"financing_spread_bp": 0.0},
        "evaluation": {"lookahead_check": "off", **(evaluation or {})},
    }
    if hypothesis is not None:
        d["hypothesis"] = hypothesis
    d.update(over)
    return w.sheet(**d)


def _paired_world(stock_returns, bench_returns, days, *, skip=(), rate=None) -> World:
    """Stock A and index SPX: flat in December, then the given daily returns on ``days`` (``skip``: sessions
    without an SPX level)."""
    w = World(("A",), start=days[0], end=days[-1])
    pa, lb = 100.0, 100.0
    for d in HIST:
        w.price("A", d, pa)
        w.level("SPX", d, lb)
    for d, ra, rb in zip(days, stock_returns, bench_returns, strict=True):
        pa *= 1.0 + ra
        lb *= 1.0 + rb
        w.price("A", d, pa)
        if d not in skip:
            w.level("SPX", d, lb)
        if rate is not None:
            w.rate(d, rate)
    if rate is not None:
        for d in HIST:
            w.rate(d, rate)
    return w


# --- excess return --------------------------------------------------------------------------------------------


def test_excess_return_series_closed_form():
    """Constant long-only, flat cash 2 %, prices +0.1 % a session: x_s = attribution return - cash return."""
    days = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 3, 28))
    w = _paired_world([0.001] * len(days), [0.0] * len(days), days, rate=2.0)
    s = _sheet(
        w,
        hypothesis={"quantity": "excess_return", "direction": "greater"},
        cash={"rate": {"source": "mkt", "series_id": "rate"}, "financing_spread_bp": 0.0},
    )
    res = run_backtest(s, w.catalog())
    st = statistic_series(s, res, benchmark=None)
    eq = res.equity
    assert st.quantity == "excess_return" and st.frequency == "session" and st.benchmark is None
    assert st.values == pytest.approx((eq["attribution_return"] - eq["cash_return"]).to_numpy(), abs=1e-15)
    assert st.dates == tuple(CAL.close_utc(d) for d in eq["session"])
    assert all(d.tzinfo is not None and d.utcoffset().total_seconds() == 0 for d in st.dates)
    invested = st.values[5:]
    assert invested == pytest.approx(0.001 - eq["cash_return"].to_numpy()[5:], abs=2e-5)
    assert st.dropped == {}
    df = st.to_frame()
    assert list(df.columns) == ["date", "value"] and len(df) == len(st.values)


def test_no_hypothesis_is_excess_return_and_no_cash_rate_meta():
    days = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 3, 28))
    w = _paired_world([0.001] * len(days), [0.0] * len(days), days)
    s = _sheet(w)
    res = run_backtest(s, w.catalog())
    st = statistic_series(s, res, benchmark=None)
    assert st.quantity == "excess_return" and st.meta["no_cash_rate"] is True
    assert st.values == pytest.approx(res.equity["attribution_return"].to_numpy(), abs=0)
    inf = registered_inference(s, res, st)
    assert (inf.direction, inf.threshold, inf.method) == ("greater", 0.0, "ewc_mean")


# --- Dimson alpha ---------------------------------------------------------------------------------------------


def _lagged_world(n_days=260, seed=3):
    """The stock earns 0.8 times the index's previous return plus noise; the index's mean is positive."""
    days = CAL.sessions_in_range(date(2024, 1, 2), date(2025, 12, 31))[:n_days]
    rng = np.random.default_rng(seed)
    rb = rng.normal(0.001, 0.01, len(days))
    ra = 0.8 * np.concatenate([[0.0], rb[:-1]]) + rng.normal(0.0, 0.002, len(days))
    return _paired_world(ra, rb, days), days


def test_dimson_alpha_removes_lagged_beta():
    w, _ = _lagged_world()
    s = _sheet(w, hypothesis={"quantity": "alpha", "benchmark": BENCH, "direction": "greater"})
    res = run_backtest(s, w.catalog())
    bench = res.benchmark
    assert bench is not None
    st = statistic_series(s, res, benchmark=bench)
    inf = registered_inference(s, res, st, benchmark=bench)
    y, x = _alpha_design(res, bench)
    plain = ols_hac(y, np.c_[np.ones(len(x)), x], lrv="ewc").params[0]
    assert inf.method == "dimson_ewc"
    assert abs(plain) > 4 * abs(inf.estimate)
    assert inf.extra["beta_sum"] == pytest.approx(0.8, abs=0.05)
    assert inf.extra["beta1"] == pytest.approx(0.8, abs=0.05) and abs(inf.extra["beta0"]) < 0.05


def test_alpha_residual_mean_is_the_intercept():
    w, _ = _lagged_world()
    s = _sheet(w, hypothesis={"quantity": "alpha", "benchmark": BENCH, "direction": "greater"})
    res = run_backtest(s, w.catalog())
    st = res.statistic
    inf = registered_inference(s, res, st, benchmark=res.benchmark)
    assert st.quantity == "alpha" and st.benchmark == "idx:SPX"
    assert st.values.mean() == pytest.approx(inf.estimate, abs=1e-12)
    y, x = _alpha_design(res, res.benchmark)
    X = np.c_[np.ones(len(y) - 1), x[1:], x[:-1]]
    ref = ols_hac(y[1:], X, lrv="ewc")
    assert inf.estimate == pytest.approx(ref.params[0], abs=1e-15)
    assert inf.se == pytest.approx(ref.bse[0], rel=1e-12) and inf.nu == ref.nu
    assert inf.n == len(y) - 1 and st.dropped["alpha_first_lag"] == 1


def test_alpha_needs_its_benchmark_run():
    w, _ = _lagged_world(60)
    s = _sheet(w, hypothesis={"quantity": "alpha", "benchmark": BENCH, "direction": "greater"})
    res = run_backtest(s, w.catalog())
    with pytest.raises(QuantLabError, match="benchmark_missing"):
        statistic_series(s, res, benchmark=None)


# --- active return, benchmark holes ---------------------------------------------------------------------------


def test_active_return_is_strategy_minus_benchmark():
    days = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 4, 30))
    rng = np.random.default_rng(5)
    w = _paired_world(rng.normal(0.001, 0.01, len(days)), rng.normal(0.0, 0.01, len(days)), days)
    s = _sheet(w, hypothesis={"quantity": "active_return", "benchmark": BENCH, "direction": "two_sided"})
    res = run_backtest(s, w.catalog())
    bench = res.benchmark
    st = statistic_series(s, res, benchmark=bench)
    ff = benchmark_session_flags(bench).first_fill
    a = res.equity.set_index("session")["attribution_return"]
    b = bench.equity.set_index("session")["attribution_return"]
    kept = [d for d in res.equity["session"] if d > ff]
    assert st.values == pytest.approx((a[kept] - b[kept]).to_numpy(), abs=1e-15)
    assert st.dates == tuple(CAL.close_utc(d) for d in kept)
    assert st.dropped == {"benchmark_uninvested": len(res.equity) - len(kept)}


def test_statistic_series_drops_and_counts_holes():
    """Two sessions without a benchmark print are merged into the catch-up session, on both
    sides (the strategy's return compounded over the same sessions), never filled with zero."""
    days = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 4, 30))
    gap = (days[40], days[41])
    rng = np.random.default_rng(6)
    ra, rb = rng.normal(0.0, 0.01, len(days)), rng.normal(0.0, 0.01, len(days))
    w = _paired_world(ra, rb, days, skip=gap)
    s = _sheet(w, hypothesis={"quantity": "active_return", "benchmark": BENCH, "direction": "greater"})
    res = run_backtest(s, w.catalog())
    bench = res.benchmark
    flags = benchmark_session_flags(bench)
    assert flags.stale == gap and flags.catch_up == (days[42],)
    st = statistic_series(s, res, benchmark=bench)
    assert st.dropped == {"benchmark_missing": 2, "benchmark_uninvested": len(flags.uninvested)}
    assert st.meta["benchmark_merged_sessions"] == 2
    assert not np.isnan(st.values).any()
    assert CAL.close_utc(days[40]) not in st.dates and CAL.close_utc(days[41]) not in st.dates
    a = res.equity.set_index("session")["attribution_return"]
    b = bench.equity.set_index("session")["attribution_return"]
    i = st.dates.index(CAL.close_utc(days[42]))
    want = np.prod(1.0 + a[list(days[40:43])].to_numpy()) - np.prod(1.0 + b[list(days[40:43])].to_numpy())
    assert st.values[i] == pytest.approx(want, abs=1e-15)
    assert b[days[40]] == pytest.approx(0.0, abs=1e-15)  # the benchmark earned 0 there: dropped, not used
    risk = benchmark_risk(res, bench)
    assert risk["n"] == len(st.values)


# --- rank IC ----------------------------------------------------------------------------------------------------

IC_DAYS = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 1, 26))  # decisions Jan 2, 9, 16, 23 (the last
# decision's window is truncated by the run's end: dropped from the IC)
NAMES = ("A", "B", "C", "D")
# return ranks per window: window 0 as the scores (IC 1), window 1 sum d^2 = 14 (IC -0.4), window 2 sum d^2 = 2
RANKS = {0: (1, 2, 3, 4), 1: (4, 1, 3, 2), 2: (2, 1, 3, 4)}
JUMP = {0: date(2024, 1, 5), 1: date(2024, 1, 12), 2: date(2024, 1, 18)}


def _ic_world(*, revise=None) -> World:
    """Four names, flat but for one jump per window: rank k earns 1 % k (plus a small name offset)."""
    w = World(NAMES, start=IC_DAYS[0], end=IC_DAYS[-1])
    level = dict.fromkeys(NAMES, 100.0)
    for d in list(HIST) + list(IC_DAYS):
        for j, e in enumerate(NAMES):
            for k, jd in JUMP.items():
                if d == jd:
                    level[e] *= 1.0 + 0.01 * RANKS[k][j] + 0.0001 * j
            w.price(e, d, level[e])
    if revise is not None:
        w.price(*revise)
    return w


def _ic_sheet(w: World, **over):
    return _sheet(
        w,
        hypothesis={"quantity": "signal_link", "direction": "greater"},
        portfolio={"quantile": {"n": 2}},
        **over,
    )


def _replay(scores_by_decision):
    return {d: Prediction(dict(s)) for d, s in scores_by_decision.items()}


SCORES = {d: dict(zip(NAMES, (1.0, 2.0, 3.0, 4.0), strict=True)) for d in range(4)}


def test_ic_series_closed_form():
    w = _ic_world()
    s = _ic_sheet(w)
    res = run_backtest(s, w.catalog(), options=RunOptions(replay=_replay(SCORES)))
    st = statistic_series(s, res, benchmark=None)
    assert st.quantity == "signal_link" and st.frequency == "decision"
    assert st.values == pytest.approx([1.0, -0.4, 0.8], abs=1e-12)
    assert st.dates == tuple(d.at for d in res.decisions[:3])
    assert st.meta["one_entity"] is False and st.dropped == {"ic_last_window": 1}
    assert res.statistic.values == pytest.approx(st.values)


def test_next_period_returns_window():
    """Decision d holds from its fill session (Wednesday) to the next fill session: (f_d, f_{d+1}]."""
    w = _ic_world()
    s = _ic_sheet(w)
    res = run_backtest(s, w.catalog(), options=RunOptions(replay=_replay(SCORES)))
    R = next_period_returns(res, CAL)
    assert list(R.index) == [0, 1, 2, 3] and list(R.columns) == list(NAMES)
    for k in range(3):
        for j, e in enumerate(NAMES):
            assert R.loc[k, e] == pytest.approx(0.01 * RANKS[k][j] + 0.0001 * j, rel=1e-12)
    assert (R.loc[3] == 0.0).all()  # the last window (Jan 24 to the run's end) is flat, not empty
    B = booked_entity_returns(res, CAL)
    assert list(B.index) == list(res.equity["session"])
    assert B.loc[date(2024, 1, 3), "A"] == 0.0 and B.loc[JUMP[0], "A"] == pytest.approx(0.01)


def test_fill_session_growth_belongs_to_the_window_before():
    """A's +5 % on Wednesday Jan 10 (decision 1's fill session, booked before the fill) is earned by decision 0's
    holding: window 0 is (Jan 3, Jan 10], window 1 starts after Jan 10."""
    w = World(("A", "B", "C"), start=IC_DAYS[0], end=IC_DAYS[-1])
    for d in list(HIST) + list(IC_DAYS):
        for e in ("A", "B", "C"):
            w.price(e, d, 105.0 if (e == "A" and d >= date(2024, 1, 10)) else 100.0)
    s = _ic_sheet(w)
    res = run_backtest(s, w.catalog(), options=RunOptions(replay=_replay({d: {"A": 1.0, "B": 2.0, "C": 3.0}
                                                                          for d in range(4)})))  # fmt: skip
    R = next_period_returns(res, CAL)
    assert R.loc[0, "A"] == pytest.approx(0.05, rel=1e-12)
    assert R.loc[1, "A"] == 0.0 and R.loc[2, "A"] == 0.0


def test_late_action_and_mark_correction_are_placed_as_attribution():
    """A rises 10 % on Jan 5; a late dividend of 1 (ex Jan 5, known Jan 8) turns that session's growth into
    111/100, booked on Jan 5 as the factor 1 + 0.01 / 1.1; a correction of the Jan 9 mark (110 to 112.2, known
    that evening, before the next print) books its ratio on Jan 9; the Jan 10 growth starts from 112.2."""
    w = World(("A", "B", "C"), start=IC_DAYS[0], end=IC_DAYS[-1])
    for d in list(HIST) + list(IC_DAYS):
        for e in ("A", "B", "C"):
            if e != "A" or d < date(2024, 1, 5):
                w.price(e, d, 100.0)
            else:
                w.price(e, d, 112.2 if d >= date(2024, 1, 10) else 110.0)
    w.dividend("A", date(2024, 1, 5), 1.0, known=close_at(date(2024, 1, 8)))
    w.price("A", date(2024, 1, 9), 112.2, known=datetime(2024, 1, 10, 1, 0, tzinfo=UTC))
    kinds = {"stock": {**KINDS["stock"], "dividends": "dividends"}}
    s = _ic_sheet(w, kinds=kinds)
    res = run_backtest(s, w.catalog(), options=RunOptions(replay=_replay({d: {"A": 1.0, "B": 2.0, "C": 3.0}
                                                                          for d in range(4)})))  # fmt: skip
    assert res.counters.get("late_actions") == 1 and res.counters.get("corrections_booked") == 1
    B = booked_entity_returns(res, CAL)
    assert B.loc[date(2024, 1, 5), "A"] == pytest.approx(0.11, rel=1e-12)
    assert B.loc[date(2024, 1, 9), "A"] == pytest.approx(0.02, rel=1e-12)
    assert B.loc[date(2024, 1, 10), "A"] == pytest.approx(0.0, abs=1e-15)
    R = next_period_returns(res, CAL)
    assert R.loc[0, "A"] == pytest.approx(1.11 * 1.02 - 1.0, rel=1e-12)


def test_ic_uses_first_release_booked_returns():
    """A revision of A's Jan 5 close known Jan 12, after newer prints (an older correction, never booked):
    IC_0 stays on the first release; the latest values would rank A first."""
    w = _ic_world(revise=("A", JUMP[0], 106.0, close_at(date(2024, 1, 12))))
    s = _ic_sheet(w)
    res = run_backtest(s, w.catalog(), options=RunOptions(replay=_replay(SCORES)))
    st = statistic_series(s, res, benchmark=None)
    assert st.values[0] == pytest.approx(1.0, abs=1e-12)
    R = next_period_returns(res, CAL)
    assert R.loc[0, "A"] == pytest.approx(0.01, rel=1e-12)
    assert res.counters.get("older_corrections") == 1


def test_ic_never_uses_a_later_return_version():
    """Point in time: every growth the IC uses was booked by the run (first release); the latest prices give
    another IC_0."""
    w = _ic_world(revise=("A", JUMP[0], 106.0, close_at(date(2024, 1, 12))))
    s = _ic_sheet(w)
    res = run_backtest(s, w.catalog(), options=RunOptions(replay=_replay(SCORES)))
    latest_a = 106.0 / 100.0 - 1.0
    latest = [latest_a] + [0.01 * RANKS[0][j] + 0.0001 * j for j in range(1, 4)]
    assert spearmanr([1, 2, 3, 4], latest)[0] < 1.0
    st = res.statistic
    assert st.values[0] == pytest.approx(1.0, abs=1e-12)
    booked = {(g[0], e) for rec in res.intervals for e, gs in rec.growths.items() for g in gs}
    B = booked_entity_returns(res, CAL)
    for e in NAMES:
        for d, v in B[e].dropna().items():
            assert (d, e) in booked or v == 0.0


def test_ic_with_nan_scores_and_too_few_names():
    scores = {
        0: {"A": 1.0, "B": float("nan"), "C": 3.0, "D": 4.0},  # three finite names: IC over A, C, D
        1: {"A": 1.0, "B": float("nan"), "C": float("nan"), "D": 4.0},  # two: dropped
        2: dict(SCORES[2]),
        3: dict(SCORES[3]),
    }
    w = _ic_world()
    s = _ic_sheet(w)
    res = run_backtest(s, w.catalog(), options=RunOptions(replay=_replay(scores)))
    st = statistic_series(s, res, benchmark=None)
    assert IC_MIN_NAMES == 3
    assert st.dropped == {"ic_too_few_names": 1, "ic_last_window": 1}
    assert st.dates == (res.decisions[0].at, res.decisions[2].at)
    ret0 = [0.01 * RANKS[0][j] + 0.0001 * j for j in (0, 2, 3)]
    assert st.values[0] == pytest.approx(spearmanr([1.0, 3.0, 4.0], ret0)[0], abs=1e-12)
    assert st.values[1] == pytest.approx(0.8, abs=1e-12)
    assert st.meta["score_missing_names"] == 3


def test_ic_with_ties_uses_average_ranks():
    scores = {0: {"A": 1.0, "B": 1.0, "C": 2.0, "D": 3.0}, 1: dict(SCORES[1]), 2: dict.fromkeys(NAMES, 5.0),
              3: dict(SCORES[3])}  # fmt: skip
    w = _ic_world()
    s = _ic_sheet(w)
    res = run_backtest(s, w.catalog(), options=RunOptions(replay=_replay(scores)))
    st = statistic_series(s, res, benchmark=None)
    ret0 = [0.01 * RANKS[0][j] + 0.0001 * j for j in range(4)]
    assert st.values[0] == pytest.approx(spearmanr([1.0, 1.0, 2.0, 3.0], ret0)[0], abs=1e-12)
    assert st.dropped == {"ic_constant": 1, "ic_last_window": 1}  # decision 2: every score tied


# --- one entity: Amihud-Hurvich ---------------------------------------------------------------------------------


def _one_entity_run(predictive_se="ols", direction="greater", end=date(2025, 6, 30), seed=11, rho=0.9):
    days = CAL.sessions_in_range(date(2024, 1, 2), end)
    rng = np.random.default_rng(seed)
    w = World(("A",), start=days[0], end=days[-1])
    p = 100.0
    for d in list(HIST) + list(days):
        p *= 1.0 + (rng.normal(0.0, 0.01) if d >= days[0] else 0.0)
        w.price("A", d, p)
    s = _sheet(
        w,
        hypothesis={"quantity": "signal_link", "direction": direction},
        evaluation={"predictive_se": predictive_se},
    )
    n = len(run_backtest(s, w.catalog(), options=RunOptions(statistic=False)).decisions)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = rho * x[i - 1] + rng.normal()
    replay = {i: Prediction({"A": float(x[i])}) for i in range(n)}
    return s, run_backtest(s, w.catalog(), options=RunOptions(replay=replay)), x


def test_one_entity_signal_link_routes_to_ah():
    s, res, x = _one_entity_run()
    st = res.statistic
    assert st.meta["one_entity"] is True and st.frequency == "decision"
    R = next_period_returns(res, CAL)["A"].to_numpy()
    ah = amihud_hurvich(R[:-1], x, se="ols")
    assert st.values.mean() == pytest.approx(ah.beta_c, rel=1e-10)
    assert st.dates == tuple(d.at for d in res.decisions[:-1])
    inf = registered_inference(s, res, st)
    assert inf.method == "amihud_hurvich" and inf.nu is None
    assert inf.estimate == pytest.approx(ah.beta_c, rel=1e-12) and inf.se == pytest.approx(ah.se, rel=1e-12)
    assert inf.p_one_sided == pytest.approx(norm.sf(inf.t), rel=1e-12)
    assert inf.p_two_sided == pytest.approx(ah.p, rel=1e-10)
    for k in ("rho_c", "phi", "beta_ols"):
        assert inf.extra[k] == pytest.approx(getattr(ah, k), rel=1e-12)
    assert inf.extra["se_method"] == "ols"
    assert inf.extra["rho_c"] < AH_PERSISTENT_RHO  # an AR(0.9) score: not persistent enough to disclose
    assert "ah_one_sided_oversized_near_unit_root" not in [d.code for d in inf.disclosures]


@pytest.mark.slow
def test_ah_disclosure_only_when_persistent():
    assert AH_PERSISTENT_RHO == 0.95
    s, res, _ = _one_entity_run(rho=1.0, end=date(2027, 6, 30))  # a random-walk score
    inf = registered_inference(s, res, res.statistic)
    assert inf.extra["rho_c"] >= AH_PERSISTENT_RHO
    d = {x.code: x for x in inf.disclosures}["ah_one_sided_oversized_near_unit_root"]
    assert "time shift" in d.message and "5 %" in d.message and "0.95" in d.message
    s2, res2, _ = _one_entity_run(rho=1.0, end=date(2027, 6, 30), direction="two_sided")
    assert "ah_one_sided_oversized_near_unit_root" not in [
        x.code for x in registered_inference(s2, res2, res2.statistic).disclosures
    ]


def test_predictive_se_maps_to_se():
    s, res, x = _one_entity_run(predictive_se="ewc", direction="two_sided")
    inf = registered_inference(s, res, res.statistic)
    R = next_period_returns(res, CAL)["A"].to_numpy()
    ah = amihud_hurvich(R[:-1], x, se="ewc")
    assert inf.extra["se_method"] == "ewc" and inf.se == pytest.approx(ah.se, rel=1e-12)
    assert inf.disclosures == ()  # two-sided: the one-sided oversize does not apply


def test_one_entity_too_short_is_not_enough_data():
    s, res, _ = _one_entity_run(end=date(2024, 3, 8))
    assert len(res.decisions) == 10
    inf = registered_inference(s, res, res.statistic)
    assert inf.method == "amihud_hurvich" and inf.n == 9
    assert (
        inf.reason == "not_enough_data"
        and math.isnan(inf.t)
        and inf.extra["ah_reason"] == "too_few_observations"
    )


# --- inference -------------------------------------------------------------------------------------------------


def _excess_run(direction="greater", threshold=0.0, n_days=120, seed=8):
    days = CAL.sessions_in_range(date(2024, 1, 2), date(2025, 6, 30))[:n_days]
    rng = np.random.default_rng(seed)
    w = _paired_world(rng.normal(0.0005, 0.01, len(days)), [0.0] * len(days), days)
    s = _sheet(w, hypothesis={"quantity": "excess_return", "direction": direction, "threshold": threshold})
    return s, run_backtest(s, w.catalog())


@pytest.mark.slow
def test_one_sided_p_follows_direction():
    s_g, res_g = _excess_run("greater")
    s_l, res_l = _excess_run("less")
    s_t, res_t = _excess_run("two_sided")
    inf_greater = registered_inference(s_g, res_g, res_g.statistic)
    inf_less = registered_inference(s_l, res_l, res_l.statistic)
    inf_two = registered_inference(s_t, res_t, res_t.statistic)
    assert inf_greater.p_one_sided == pytest.approx(1 - student_t.cdf(inf_greater.t, inf_greater.nu))
    assert inf_less.p_one_sided == pytest.approx(student_t.cdf(inf_less.t, inf_less.nu))
    assert inf_two.p_one_sided == pytest.approx(inf_two.p_two_sided)
    assert inf_greater.p_two_sided == pytest.approx(2 * student_t.sf(abs(inf_greater.t), inf_greater.nu))
    assert inf_greater.reason is None and inf_greater.method == "ewc_mean"
    st = res_g.statistic
    from quant_lab.stats import hac_mean

    ref = hac_mean(st.values)
    assert inf_greater.t == pytest.approx(ref.t, rel=1e-12) and inf_greater.nu == ref.nu
    assert inf_greater.n == len(st.values)


def test_threshold_shifts_the_t():
    s, res = _excess_run("greater", threshold=0.0001)
    st = res.statistic
    inf_thr = registered_inference(s, res, st)
    assert inf_thr.threshold == 0.0001 and inf_thr.estimate == pytest.approx(st.values.mean())
    assert inf_thr.t == pytest.approx((st.values.mean() - 0.0001) / inf_thr.se)
    from quant_lab.stats import hac_mean

    ref = hac_mean(st.values)  # the SE does not depend on the threshold
    assert inf_thr.se == pytest.approx(ref.mean / ref.t, rel=1e-12)


def test_series_shorter_than_the_minimum_is_not_enough_data():
    """Also the small-T gate of the deflated Sharpe ratio's caller."""
    s, res = _excess_run(n_days=INFERENCE_MIN_N - 1)
    st = res.statistic
    assert len(st.values) == INFERENCE_MIN_N - 1
    inf = registered_inference(s, res, st)
    assert inf.reason == "not_enough_data" and inf.n == INFERENCE_MIN_N - 1
    assert math.isnan(inf.t) and math.isnan(inf.p_one_sided) and math.isnan(inf.se)
    assert inf.estimate == pytest.approx(st.values.mean())
    d = inf.to_dict()
    assert d["t"] is None and d["reason"] == "not_enough_data"
    assert isinstance(inf, RegisteredInference)


def test_correlation_to_the_benchmark():
    """Strategy = 0.5 benchmark + independent noise of equal variance (orthogonalised in sample)."""
    days = CAL.sessions_in_range(date(2024, 1, 2), date(2025, 12, 31))[:400]
    rng = np.random.default_rng(9)
    rb = rng.normal(0.0, 0.01, len(days))
    e = rng.normal(0.0, 0.01, len(days))
    e -= (e @ (rb - rb.mean())) / ((rb - rb.mean()) @ (rb - rb.mean())) * (rb - rb.mean())
    e *= rb.std() / e.std()
    w = _paired_world(0.5 * rb + e, rb, days)
    s = _sheet(w, evaluation={"benchmark": BENCH})
    res = run_backtest(s, w.catalog())
    assert res.statistic.quantity == "excess_return" and res.benchmark is not None
    assert res.statistic.benchmark == "idx:SPX"
    risk = benchmark_risk(res, res.benchmark)
    assert risk["correlation"] == pytest.approx(0.5 / math.sqrt(0.25 + 1), abs=0.03)
    assert risk["beta_plain"] == pytest.approx(0.5, abs=0.05)
    assert risk["beta_dimson"] == pytest.approx(0.5, abs=0.1)
    assert risk["n"] > 300


# --- the run ---------------------------------------------------------------------------------------------------


def test_top_level_run_carries_its_statistic():
    days = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 3, 28))
    w = _paired_world([0.001] * len(days), [0.0] * len(days), days)
    sheet_excess = _sheet(w, hypothesis={"quantity": "excess_return", "direction": "greater"})
    cat = w.catalog()
    res = run_backtest(sheet_excess, cat)
    assert isinstance(res.statistic, StatisticSeries)
    assert res.statistic.quantity == "excess_return" and res.benchmark is None
    assert run_backtest(sheet_excess, cat, options=RunOptions(statistic=False)).statistic is None
    assert run_backtest(sheet_excess, cat, options=RunOptions(stop_after=3)).statistic is None


def test_benchmark_run_is_an_internal_rerun():
    w, _ = _lagged_world(60)
    s = _sheet(w, hypothesis={"quantity": "alpha", "benchmark": BENCH, "direction": "greater"})
    res = run_backtest(s, w.catalog())
    assert res.benchmark.statistic is None and res.benchmark.benchmark is None
    again = benchmark_run(s, w.catalog(), real=res)
    assert again.equity["attribution"].to_numpy() == pytest.approx(
        res.benchmark.equity["attribution"].to_numpy()
    )


def test_statistic_dates_are_aware_utc_instants():
    w = _ic_world()
    s = _ic_sheet(w)
    res = run_backtest(s, w.catalog(), options=RunOptions(replay=_replay(SCORES)))
    assert all(isinstance(d, datetime) and d.tzinfo == UTC for d in res.statistic.dates)


# --- edge cases ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("end", "n_decisions"), [(date(2024, 1, 12), 2), (date(2024, 1, 19), 3),
                                                  (date(2024, 1, 26), 4), (date(2024, 2, 2), 5)])  # fmt: skip
def test_one_entity_with_few_decisions_is_not_enough_data(end, n_decisions):
    s, res, _ = _one_entity_run(end=end)
    assert len(res.decisions) == n_decisions
    st = res.statistic
    assert st.meta["reason"] == "not_enough_data" and len(st.values) == 0
    assert registered_inference(s, res, st).reason == "not_enough_data"


def test_stale_name_at_the_fill_session_starts_at_its_first_print():
    """A has no print on Jan 8-10 and its +20 % (Jan 8) is first booked on Jan 11, from Jan 5: that growth spans
    decision 1's fill session (Jan 10), so decision 1's window leaves it out, as the fill (on Jan 11) does."""
    w = World(NAMES, start=IC_DAYS[0], end=IC_DAYS[-1])
    gap = {date(2024, 1, 8), date(2024, 1, 9), date(2024, 1, 10)}
    for d in list(HIST) + list(IC_DAYS):
        for e in NAMES:
            if e == "A" and d in gap:
                continue
            w.price(e, d, 120.0 if (e == "A" and d >= date(2024, 1, 8)) else 100.0)
    s = _ic_sheet(w)
    res = run_backtest(s, w.catalog(), options=RunOptions(replay=_replay(SCORES)))
    R = next_period_returns(res, CAL)
    assert R.loc[1, "A"] == 0.0 and R.loc[0, "A"] == 0.0
    assert R.attrs["return_spans_fill"] == 1
    assert res.statistic.dropped["return_spans_fill"] == 1


def _stopping_world(last_print: date, end: date = date(2024, 2, 9), resume: date | None = None):
    days = CAL.sessions_in_range(date(2024, 1, 2), end)
    w = World(NAMES, start=days[0], end=days[-1])
    for d in list(HIST) + list(days):
        for j, e in enumerate(NAMES):
            if e == "D" and d > last_print and (resume is None or d < resume):
                continue
            w.price(e, d, 100.0 * (1 + 0.001 * (j + 1) * (days.index(d) if d in days else 0)))
    s = _ic_sheet(w)
    first = run_backtest(s, w.catalog(), options=RunOptions(statistic=False))
    scores = {
        dl["decision"]: {e: float(NAMES.index(e) + 1) for e in dl["universe"]} for dl in first.decision_lines
    }
    return s, run_backtest(s, w.catalog(), options=RunOptions(replay=_replay(scores)))


def test_delisted_name_ends_at_the_delisting_return():
    """D's prints stop after Jan 11; the policy delists it at the Jan 22 close (5 sessions strictly between).
    The exit is booked once, as the strategy books it: in decision 2's window (Jan 17, Jan 24], which holds the
    delisting close. Decision 1's window (Jan 10, Jan 17], where the prints stop, keeps its booked growth (a full
    window for a name delisted later); later windows have no return for D."""
    s, res = _stopping_world(date(2024, 1, 11))
    R = next_period_returns(res, CAL)
    B = booked_entity_returns(res, CAL)
    assert R.loc[1, "D"] == pytest.approx(B.loc[date(2024, 1, 11), "D"], rel=1e-12)
    assert R.loc[2, "D"] == pytest.approx(-0.3, rel=1e-12)
    assert np.isnan(R.loc[3:, "D"]).all()
    assert (R.drop(columns="D") > -0.1).all().all()  # the exit appears in exactly one window
    assert R.attrs["delisted"] == 1 and R.attrs["partial_window"] == 0
    assert R.attrs["after_delisting"] == len(res.decisions) - 3
    st = res.statistic
    assert st.meta["ic_delisted_names"] == 1
    assert (
        "ic_after_delisting" not in st.dropped and "ic_partial_window" not in st.dropped
    )  # D unscored later
    assert "ic_delisting_return" in [d.code for d in res.disclosures]
    assert "ic_delisting_return" in [d.code for d in registered_inference(s, res, st).disclosures]
    assert st.values[2] == pytest.approx(spearmanr([1, 2, 3, 4], R.loc[2].to_numpy())[0], abs=1e-12)


def test_prints_stopping_without_delisting_is_a_partial_window():
    """D's prints stop after Feb 2 and the run ends before the policy delists it: decision 4's window
    (Jan 31, Feb 7] is only partly covered, so D has no return there."""
    _s, res = _stopping_world(date(2024, 2, 2))
    R = next_period_returns(res, CAL)
    assert np.isnan(R.loc[4, "D"]) and R.attrs["partial_window"] >= 1 and R.attrs["delisted"] == 0
    st = res.statistic
    assert st.dropped["ic_partial_window"] == 1
    assert st.values[-1] == pytest.approx(1.0, abs=1e-12)  # A, B, C only


def test_benchmark_quantities_with_a_cash_rate_against_hand_built_series():
    days = CAL.sessions_in_range(date(2024, 1, 2), date(2025, 6, 30))[:120]
    rng = np.random.default_rng(12)
    rb = rng.normal(0.0005, 0.01, len(days))
    w = _paired_world(0.3 * rb + rng.normal(0.0, 0.005, len(days)), rb, days, rate=2.0)
    cash = {"rate": {"source": "mkt", "series_id": "rate"}, "financing_spread_bp": 0.0}
    sa = _sheet(w, hypothesis={"quantity": "alpha", "benchmark": BENCH, "direction": "greater"}, cash=cash)
    res = run_backtest(sa, w.catalog())
    bench = res.benchmark
    ff = benchmark_session_flags(bench).first_fill
    a, b = res.equity.set_index("session"), bench.equity.set_index("session")
    kept = [d for d in res.equity["session"] if d > ff]
    assert a.loc[kept, "cash_return"].abs().min() > 0.0
    y = (a.loc[kept, "attribution_return"] - a.loc[kept, "cash_return"]).to_numpy()
    x = (b.loc[kept, "attribution_return"] - b.loc[kept, "cash_return"]).to_numpy()
    X = np.c_[np.ones(len(y) - 1), x[1:], x[:-1]]
    coef = np.linalg.lstsq(X, y[1:], rcond=None)[0]
    st = res.statistic
    assert st.values == pytest.approx(y[1:] - coef[1] * x[1:] - coef[2] * x[:-1], abs=1e-15)
    assert st.dates == tuple(CAL.close_utc(d) for d in kept[1:])
    inf = registered_inference(sa, res, st)
    assert inf.estimate == pytest.approx(coef[0], abs=1e-15) and inf.n == len(y) - 1
    risk = benchmark_risk(res, bench)
    ex = x - x.mean()
    assert risk["beta_plain"] == pytest.approx(ex @ (y - y.mean()) / (ex @ ex), rel=1e-12)
    ra, rb_ = a.loc[kept, "attribution_return"].to_numpy(), b.loc[kept, "attribution_return"].to_numpy()
    assert risk["correlation"] == pytest.approx(np.corrcoef(ra, rb_)[0, 1], rel=1e-12)
    assert risk["beta_dimson"] == pytest.approx(coef[1] + coef[2], rel=1e-12)
    sv = _sheet(
        w, hypothesis={"quantity": "active_return", "benchmark": BENCH, "direction": "greater"}, cash=cash
    )
    act = run_backtest(sv, w.catalog()).statistic
    assert act.values == pytest.approx(ra - rb_, abs=1e-15)


def test_inference_minimum_is_twenty():
    assert INFERENCE_MIN_N == 20
    s19, r19 = _excess_run(n_days=19)
    s20, r20 = _excess_run(n_days=20)
    assert registered_inference(s19, r19, r19.statistic).reason == "not_enough_data"
    inf = registered_inference(s20, r20, r20.statistic)
    assert inf.n == 20 and inf.reason is None and math.isfinite(inf.t)


def test_alpha_with_fifteen_pairs_and_a_threshold():
    w, _ = _lagged_world(18)
    s = _sheet(w, hypothesis={"quantity": "alpha", "benchmark": BENCH, "direction": "greater"})
    res = run_backtest(s, w.catalog())
    inf = registered_inference(s, res, res.statistic)
    y, x = _alpha_design(res, res.benchmark)
    coef = np.linalg.lstsq(np.c_[np.ones(len(y) - 1), x[1:], x[:-1]], y[1:], rcond=None)[0]
    assert inf.n == 15 and inf.reason == "not_enough_data" and math.isnan(inf.t)
    assert inf.estimate == pytest.approx(coef[0], abs=1e-15)
    w, _ = _lagged_world()
    s = _sheet(
        w, hypothesis={"quantity": "alpha", "benchmark": BENCH, "direction": "greater", "threshold": 1e-4}
    )
    res = run_backtest(s, w.catalog())
    inf = registered_inference(s, res, res.statistic)
    assert inf.threshold == 1e-4 and inf.t == pytest.approx((inf.estimate - 1e-4) / inf.se, rel=1e-12)


def test_alpha_series_must_match_the_run():
    w, _ = _lagged_world(60)
    s = _sheet(w, hypothesis={"quantity": "alpha", "benchmark": BENCH, "direction": "greater"})
    res = run_backtest(s, w.catalog())
    st = res.statistic
    shifted = StatisticSeries(
        "alpha", "session", st.dates, st.values + 1e-3, st.benchmark, st.dropped, st.meta
    )
    with pytest.raises(QuantLabError, match="bad_option"):
        registered_inference(s, res, shifted)
    short = StatisticSeries(
        "alpha", "session", st.dates[1:], st.values[1:], st.benchmark, st.dropped, st.meta
    )
    with pytest.raises(QuantLabError, match="bad_option"):
        registered_inference(s, res, short)
    other = StatisticSeries("alpha", "session", st.dates, st.values, "idx:OTHER", st.dropped, st.meta)
    with pytest.raises(QuantLabError, match="bad_option"):
        registered_inference(s, res, other)


def test_ah_threshold_shifts_the_t():
    s, res, _ = _one_entity_run()
    s_thr = s.model_copy(update={"hypothesis": s.hypothesis.model_copy(update={"threshold": 0.001})})
    base = registered_inference(s, res, res.statistic)
    inf = registered_inference(s_thr, res, res.statistic)
    assert inf.estimate == base.estimate and inf.se == base.se
    assert inf.t == pytest.approx((inf.estimate - 0.001) / inf.se, rel=1e-12)
    assert inf.p_one_sided == pytest.approx(norm.sf(inf.t), rel=1e-12)


def test_one_entity_series_must_match_the_run():
    """The one-entity leg reads the run: a series that is not the one recomputed from it is refused."""
    s, res, _ = _one_entity_run()
    st = res.statistic
    shifted = StatisticSeries(
        "signal_link", "decision", st.dates, st.values + 1e-3, None, st.dropped, st.meta
    )
    with pytest.raises(QuantLabError, match=r"\[bad_option\].*values differ"):
        registered_inference(s, res, shifted)
    short = StatisticSeries("signal_link", "decision", st.dates[1:], st.values[1:], None, st.dropped, st.meta)
    with pytest.raises(QuantLabError, match=r"\[bad_option\].*has \d+ values"):
        registered_inference(s, res, short)
    moved = StatisticSeries(
        "signal_link", "decision", (*st.dates[1:], st.dates[0]), st.values, None, st.dropped, st.meta
    )
    with pytest.raises(QuantLabError, match=r"\[bad_option\].*dates differ"):
        registered_inference(s, res, moved)
    several = StatisticSeries(
        "signal_link", "decision", st.dates, st.values, None, st.dropped, {**st.meta, "one_entity": False}
    )
    with pytest.raises(QuantLabError, match=r"\[bad_option\].*several entities"):
        registered_inference(s, res, several)
    assert registered_inference(s, res, st).method == "amihud_hurvich"


def _one_entity_scores(x_override):
    s, res, x = _one_entity_run()
    x = x.astype(float).copy()
    for i, v in x_override.items():
        x[i] = v
    replay = {i: Prediction({"A": float(x[i])}) for i in range(len(x))}
    w_cat = res.result_inputs["catalog"]
    return s, run_backtest(s, w_cat, options=RunOptions(replay=replay)), x


def test_one_entity_hole_inside_the_stretch():
    s, res, _ = _one_entity_scores({10: float("nan")})
    st = res.statistic
    assert st.meta["reason"] == "series_hole" and len(st.values) == 0 and st.dates == ()
    assert registered_inference(s, res, st).reason == "series_hole"


def test_one_entity_leading_unscored_decisions_are_trimmed():
    _s, res, x = _one_entity_scores({0: float("nan"), 1: float("nan"), 2: float("nan")})
    st = res.statistic
    assert st.dropped == {"score_missing": 3}
    assert st.dates[0] == res.decisions[3].at and st.dates == tuple(d.at for d in res.decisions[3:-1])
    R = next_period_returns(res, CAL)["A"].to_numpy()
    ah = amihud_hurvich(R[3:-1], x[3:])
    assert st.values.mean() == pytest.approx(ah.beta_c, rel=1e-10)


def test_late_dividend_inside_a_multi_session_gap():
    """A has no print on Jan 8-9; Jan 10 books 110/100 from Jan 5. A dividend of 1 ex Jan 9 known Jan 11 turns
    that segment into 111/100: the factor 1 + 0.01 / 1.1 is placed on Jan 9, a session without a print."""
    w = World(("A", "B", "C"), start=IC_DAYS[0], end=IC_DAYS[-1])
    for d in list(HIST) + list(IC_DAYS):
        for e in ("A", "B", "C"):
            if e == "A" and d in (date(2024, 1, 8), date(2024, 1, 9)):
                continue
            w.price(e, d, 110.0 if (e == "A" and d >= date(2024, 1, 10)) else 100.0)
    w.dividend("A", date(2024, 1, 9), 1.0, known=close_at(date(2024, 1, 11)))
    s = _ic_sheet(w, kinds={"stock": {**KINDS["stock"], "dividends": "dividends"}})
    res = run_backtest(s, w.catalog(), options=RunOptions(replay=_replay({d: {"A": 1.0, "B": 2.0, "C": 3.0}
                                                                          for d in range(4)})))  # fmt: skip
    B = booked_entity_returns(res, CAL)
    assert B.loc[date(2024, 1, 9), "A"] == pytest.approx(0.01 / 1.1, rel=1e-12)
    assert B.loc[date(2024, 1, 10), "A"] == pytest.approx(0.1, rel=1e-12)
    assert next_period_returns(res, CAL).loc[0, "A"] == pytest.approx(0.11, rel=1e-12)


def test_late_action_after_a_correction_on_the_segment_start():
    """Jan 5's close is corrected 100 -> 102 before the next print; Jan 8 books 112.2/102 = 1.1. A dividend of
    1.02 ex Jan 8 known Jan 9 makes the segment (Jan 5, Jan 8] 113.22/102 = 1.11: the factor is 1 + 0.01 / 1.1,
    the correction at the segment's start not counted in L(b) / L(a)."""
    w = World(("A", "B", "C"), start=IC_DAYS[0], end=IC_DAYS[-1])
    for d in list(HIST) + list(IC_DAYS):
        for e in ("A", "B", "C"):
            w.price(e, d, 112.2 if (e == "A" and d >= date(2024, 1, 8)) else 100.0)
    w.price("A", date(2024, 1, 5), 102.0, known=datetime(2024, 1, 6, 1, 0, tzinfo=UTC))
    w.dividend("A", date(2024, 1, 8), 1.02, known=close_at(date(2024, 1, 9)))
    s = _ic_sheet(w, kinds={"stock": {**KINDS["stock"], "dividends": "dividends"}})
    res = run_backtest(s, w.catalog(), options=RunOptions(replay=_replay({d: {"A": 1.0, "B": 2.0, "C": 3.0}
                                                                          for d in range(4)})))  # fmt: skip
    assert res.counters.get("corrections_booked") == 1 and res.counters.get("late_actions") == 1
    B = booked_entity_returns(res, CAL)
    assert B.loc[date(2024, 1, 5), "A"] == pytest.approx(0.02, rel=1e-12)
    assert B.loc[date(2024, 1, 8), "A"] == pytest.approx(1.1 * (1.0 + 0.01 / 1.1) - 1.0, rel=1e-12)


def test_ic_with_tied_returns():
    w = World(NAMES, start=IC_DAYS[0], end=IC_DAYS[-1])
    jump = dict(zip(NAMES, (0.01, 0.01, 0.02, 0.03), strict=True))
    for d in list(HIST) + list(IC_DAYS):
        for e in NAMES:
            w.price(e, d, 100.0 * (1.0 + jump[e]) if d >= JUMP[0] else 100.0)
    s = _ic_sheet(w)
    res = run_backtest(s, w.catalog(), options=RunOptions(replay=_replay(SCORES)))
    st = res.statistic
    assert st.values[0] == pytest.approx(spearmanr([1, 2, 3, 4], list(jump.values()))[0], abs=1e-12)
    assert st.values[0] != pytest.approx(1.0)


def test_skipped_decisions_are_dropped():
    """D is first priced on Jan 10 and the universe needs 4 names: decisions 0 and 1 are skipped."""
    w = World(NAMES, start=IC_DAYS[0], end=IC_DAYS[-1])
    for d in list(HIST) + list(IC_DAYS):
        for e in NAMES:
            if e == "D" and d < date(2024, 1, 10):
                continue
            w.price(e, d, 100.0 * (1.0 + 0.01 * NAMES.index(e)) if d >= JUMP[2] else 100.0)
    s = _ic_sheet(w, universe={"static": {"entities": list(NAMES)}, "min_size": 4})
    res = run_backtest(s, w.catalog(), options=RunOptions(replay=_replay(SCORES)))
    assert res.counters["skipped_universe_too_small"] == 2
    st = res.statistic
    assert st.dropped == {"decision_skipped": 2, "ic_last_window": 1}
    assert st.dates == (res.decisions[2].at,)


def test_trailing_stale_benchmark_sessions_are_dropped():
    days = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 4, 30))
    rng = np.random.default_rng(6)
    w = _paired_world(rng.normal(0.0, 0.01, len(days)), rng.normal(0.0, 0.01, len(days)), days,
                      skip=(days[-1], days[-2]))  # fmt: skip
    s = _sheet(w, hypothesis={"quantity": "active_return", "benchmark": BENCH, "direction": "greater"})
    res = run_backtest(s, w.catalog())
    st = res.statistic
    assert st.dropped["benchmark_missing"] == 2 and st.meta["benchmark_merged_sessions"] == 0
    assert st.dates[-1] == CAL.close_utc(days[-3])


def test_a_halt_that_resumes_is_not_a_delisting():
    """D has no print from Jan 12 to Jan 22 (stale under the policy from the Jan 22 close) and resumes on Jan 23:
    it is not delisted for good, so no window takes the delisting return; Jan 23's catch-up growth (from Jan 11)
    spans decision 2's fill and is left out."""
    _s, res = _stopping_world(date(2024, 1, 11), resume=date(2024, 1, 23))
    R = next_period_returns(res, CAL)
    assert R.attrs["delisted"] == 0
    B = booked_entity_returns(res, CAL)
    assert R.loc[2, "D"] == pytest.approx(B.loc[date(2024, 1, 24), "D"], rel=1e-12)
    assert R.loc[1, "D"] == pytest.approx(B.loc[date(2024, 1, 11), "D"], rel=1e-12)


def test_a_next_fill_after_the_period_caps_the_window():
    """The last decision is on the period's last session (Jan 23), so decision 2's next fill (Jan 24) lies after
    the period: its window ends with the period, and names printing to the end are not partial."""
    days = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 1, 23))
    w = World(NAMES, start=days[0], end=days[-1])
    for d in list(HIST) + list(days):
        for j, e in enumerate(NAMES):
            w.price(e, d, 100.0 * (1.0 + 0.01 * (j + 1)) if d >= JUMP[2] else 100.0)
    s = _ic_sheet(w)
    res = run_backtest(s, w.catalog(), options=RunOptions(replay=_replay(SCORES)))
    assert res.decisions[-1].session == days[-1]
    R = next_period_returns(res, CAL)
    assert R.attrs["partial_window"] == 0 and R.attrs["delisted"] == 0
    assert R.loc[2].to_numpy() == pytest.approx([0.01, 0.02, 0.03, 0.04], rel=1e-12)
    assert res.statistic.dropped == {"ic_constant": 2, "ic_last_window": 1}  # windows 0 and 1 are flat
    assert res.statistic.values[-1] == pytest.approx(1.0)


# --- the search ledger ------------------------------------------------------------------------------------------


def test_internal_reruns_record_nothing_and_carry_no_statistic(monkeypatch):
    """The benchmark run and the look-ahead reruns pass ledger=False and statistic=False; only the top-level run
    is recorded, with its registered statistic."""
    from quant_lab.backtest import SearchLedger, engine, search_counts

    seen = []
    real_recorded = engine._recorded_run

    def spy(sheet, catalog, opts, *a, **k):
        seen.append(opts)
        return real_recorded(sheet, catalog, opts, *a, **k)

    monkeypatch.setattr(engine, "_recorded_run", spy)
    w, _ = _lagged_world(60)
    s = _sheet(w, hypothesis={"quantity": "alpha", "benchmark": BENCH, "direction": "greater"},
               evaluation={"lookahead_check": "on"})  # fmt: skip
    res = run_backtest(s, w.catalog())
    assert len(seen) > 3 and res.lookahead.status != "not_run" and res.benchmark is not None
    top, *internal = seen
    assert top.ledger is None and top.statistic is True
    assert all(o.ledger is False and o.statistic is False for o in internal)
    entries = SearchLedger().entries()
    assert search_counts(entries, s).ledger_runs == 1
    assert res.benchmark.ledger["recorded"] is False and res.ledger["recorded"] is True


def test_the_ledger_stores_the_registered_statistic():
    import pandas as pd

    from quant_lab.backtest import SearchLedger

    w = _ic_world()
    s = _ic_sheet(w)
    res = run_backtest(s, w.catalog(), options=RunOptions(replay=_replay(SCORES)))
    led = SearchLedger()
    done = led.entries()[-1]
    assert (done.kind, done.quantity, done.frequency, done.n) == ("complete", "signal_link", "decision", 3)
    df = pd.read_parquet(led.path / done.series_file)
    st = res.statistic
    got = df.dropna(subset=["statistic"])
    assert list(got["date"]) == [d.astimezone(UTC).isoformat() for d in st.dates]
    assert got["statistic"].to_numpy() == pytest.approx(st.values, abs=1e-15)
    # the returns sit at the session closes; these decisions are at the close, so they share rows
    assert len(df) == len(res.equity) and df["attribution_return"].notna().all()


# --- the cut at a bankruptcy ---------------------------------------------------------------------------------


def test_statistic_cut_at_bankruptcy():
    from backtest_world import levered_crash_world

    r = levered_crash_world().run()
    assert len(r.statistic.values) == 31 and r.statistic.dropped["after_bankruptcy"] == len(r.equity) - 31
    assert r.statistic.values[30] == pytest.approx(-1.0) and r.statistic.dates[-1] == close_at(
        r.bankruptcy.session
    )


def test_continue_keeps_the_full_statistic():
    from backtest_world import levered_crash_world

    r = levered_crash_world(on_bankrupt="continue").run()
    assert len(r.statistic.values) == len(r.equity) and "after_bankruptcy" not in r.statistic.dropped


def test_bankrupt_on_the_last_session_keeps_every_observation():
    from backtest_world import levered_crash_world

    r = levered_crash_world(crash_row=59).run()
    assert r.bankruptcy.row == 59 and len(r.statistic.values) == 60
    assert "after_bankruptcy" not in r.statistic.dropped


def test_bankrupt_on_the_first_held_session_has_no_t():  # decision 0 fills at session 1: session 2 is held
    from backtest_world import levered_crash_world

    assert levered_crash_world(crash_row=1).run().bankruptcy is None  # not held yet
    r = levered_crash_world(crash_row=2).run()
    inf = registered_inference(r.result_inputs["sheet"], r, r.statistic)
    assert r.bankruptcy.row == 2 and len(r.statistic.values) == 3
    assert inf.reason == "not_enough_data" and math.isnan(inf.t)


def test_alpha_pairs_cut_at_bankruptcy():
    from backtest_world import levered_crash_world

    w = levered_crash_world()
    alpha = {"quantity": "alpha", "direction": "greater", "benchmark": {"instrument": "stock", "entity": "A"}}
    r = w.run(hypothesis=alpha)
    s = r.statistic
    assert s.dropped["after_bankruptcy"] > 0 and max(s.dates) <= close_at(r.bankruptcy.session)
    inf = registered_inference(r.result_inputs["sheet"], r, s)  # the recomputed regression is cut alike
    assert inf.n == len(s.values)


def test_signal_link_and_its_null_plan_cut_at_bankruptcy():  # a decision series: decisions up to b's close
    from backtest_world import crash_universe_world
    from quant_lab.backtest import nulls

    *_, real = crash_universe_world(quantity="signal_link", scores={"A": 5.0, "B": 4.0, "C": 1.0, "D": 2.0,
                                                                         "E": 3.0})  # fmt: skip
    b = close_at(real.bankruptcy.session)
    after = sum(1 for d in real.decisions if d.at > b)
    assert real.bankruptcy.row == 60 and after > 0
    assert real.statistic.dropped["after_bankruptcy"] == after and max(real.statistic.dates) <= b
    plan = nulls._ic_plan(real)
    assert all(it is None for it, d in zip(plan, real.decisions, strict=True) if d.at > b)


def test_benchmark_bankrupt_first_is_disclosed():
    from dataclasses import replace

    from backtest_world import levered_crash_world
    from quant_lab.backtest.inference import series_disclosures
    from quant_lab.backtest.ruin import Bankruptcy

    alpha = {"quantity": "alpha", "direction": "greater", "benchmark": {"instrument": "stock", "entity": "A"}}
    r = levered_crash_world(crash_row=None).run(hypothesis=alpha)
    s10 = r.benchmark.equity["session"].iloc[10]
    bench = replace(r.benchmark, bankruptcy=Bankruptcy(10, s10, "stop", -0.1, -0.1))
    s = statistic_series(r.result_inputs["sheet"], r, benchmark=bench)
    assert max(s.dates) < close_at(s10) and s.dropped["after_bankruptcy"] > 0  # strictly before its fall
    d = {x.code: x for x in series_disclosures(s)}["benchmark_bankrupt"]
    assert s10.isoformat() in d.message
    assert "benchmark_bankrupt" not in {x.code for x in series_disclosures(r.statistic)}


def test_strategy_bankrupt_first_is_not_a_benchmark_disclosure():
    from backtest_world import levered_crash_world
    from quant_lab.backtest.inference import series_disclosures

    alpha = {"quantity": "alpha", "direction": "greater", "benchmark": {"instrument": "stock", "entity": "A"}}
    r = levered_crash_world().run(hypothesis=alpha)
    assert "benchmark_bankrupt" not in {x.code for x in series_disclosures(r.statistic)}


@pytest.mark.parametrize("mode", ["stop", "continue"])
def test_a_bankrupt_benchmark_ends_the_pairs_the_session_before(mode):
    """One rule with the net leg: the benchmark's bankruptcy session is not an observation (its -100 % would read as
    a +100 % active return), in either mode."""
    from dataclasses import replace

    from backtest_world import levered_crash_world
    from quant_lab.backtest.inference import _benchmark_pairs
    from quant_lab.backtest.ruin import Bankruptcy

    active = {
        "quantity": "active_return",
        "direction": "greater",
        "benchmark": {"instrument": "stock", "entity": "A"},
    }
    r = levered_crash_world(crash_row=None).run(hypothesis=active)
    s10 = r.benchmark.equity["session"].iloc[10]
    bench = replace(r.benchmark, bankruptcy=Bankruptcy(10, s10, mode, -0.1, -0.1))
    p = _benchmark_pairs(r, bench)
    assert max(p.sessions) < s10 and p.benchmark_bankrupt == s10


def test_a_hole_in_a_statistic_series_says_series_hole():
    """One NaN among the values: no t, and the reason names the hole, not a zero variance."""
    s, r = _excess_run(n_days=40)
    st = r.statistic
    v = np.array(st.values, dtype=float)
    v[5] = np.nan
    holed = StatisticSeries(st.quantity, st.frequency, st.dates, v, st.benchmark, st.dropped, st.meta)
    inf = registered_inference(s, r, holed)
    assert inf.reason == "series_hole" and math.isnan(inf.t) and math.isnan(inf.se)
