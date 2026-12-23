"""The benchmark run: a one-entity, zero-cost, buy-and-hold engine run of the sheet's benchmark."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

import numpy as np
import pytest

from backtest_world import World, close_at
from quant_lab.backtest import (
    benchmark_run,
    benchmark_session_flags,
    benchmark_sheet,
    lookahead_test,
    run_backtest,
    sheet_hash,
)
from quant_lab.backtest.engine import RunOptions
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar

CAL = TradingCalendar("XNYS")
HIST = CAL.sessions_in_range(date(2023, 12, 1), date(2023, 12, 29))
DAYS = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 3, 28))
G = 1.0005  # the benchmark's growth on every session but Wednesdays (the fill session of a Tuesday decision)

KINDS = {
    "stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "cost_bp": 10.0},
    "idx": {"kind": "index", "source": "mkt", "currency": "USD", "level": "level", "cost_bp": 10.0},
}
BENCH = {"instrument": "idx", "entity": "SPX"}


def codes(ds):
    return [x.code for x in ds]


def _growth(d: date) -> float:
    return 1.0 if d.weekday() == 2 else G


def world(
    *, bench="SPX", others=(), history=True, skip=(), kind="index", days=DAYS, lag=None, since=None
) -> World:
    """Strategy names A and B (flat closes) over ``days``; the benchmark ``bench`` with history from December
    (unless ``history`` is off), growing ``G`` a session except on Wednesdays; ``others`` share its series; the
    sessions in ``skip``, and before ``since``, have no benchmark print; ``lag`` delays every benchmark
    ``known_at`` after its close."""
    w = World(("A", "B"), start=days[0], end=days[-1])
    sessions = (list(HIST) if history else []) + list(days)
    for d in sessions:
        for e in ("A", "B"):
            w.price(e, d, 100.0)
    for e in (bench, *others):
        lv = 100.0
        for d in sessions:
            lv *= _growth(d) if d >= days[0] else 1.0
            if e == bench and (d in skip or (since is not None and d < since)):
                continue
            k = close_at(d) + lag if lag is not None else None
            if kind == "index":
                w.level(e, d, lv, known=k, observed=close_at(d))
            else:
                w.ret(e, d, (_growth(d) - 1.0) if d >= days[0] else 0.0, known=k, observed=close_at(d))
    return w


def sheet(w: World, *, bench=BENCH, kinds=None, where="hypothesis", **over):
    d = {
        "kinds": kinds or KINDS,
        "signal": {"model": {"name": "momentum", "version": "1", "params": {"lookback": 5, "skip": 0}}},
        "portfolio": {"quantile": {"n": 2}},
        "cash": {"financing_spread_bp": 0.0},
        "evaluation": {"lookahead_check": "off"},
    }
    if where == "hypothesis":
        d["hypothesis"] = {"quantity": "alpha", "benchmark": bench, "direction": "greater"}
    elif where == "evaluation":
        d["evaluation"] = {"lookahead_check": "off", "benchmark": bench}
    d.update(over)
    return w.sheet(**d)


def stop_off(w: World) -> dict:
    """The delisting path of a one-name index class: the price-stop refusal off (it refuses such a gap first)."""
    return {"universe": {"static": {"entities": list(w.entities)}, "delisting": {"prices_stop_share": None}}}


def first_fill(res) -> date:
    return next(t.session for rec in res.intervals for t in rec.trades)


def ret_on(res, d: date) -> float:
    eq = res.equity
    return float(eq.loc[eq["session"] == d, "attribution_return"].iloc[0])


# --- the derived sheet ---------------------------------------------------------------------------------------


def test_benchmark_sheet_is_the_derived_sheet():
    w = world()
    s = sheet(w)
    b = benchmark_sheet(s)
    assert list(b.instruments) == ["idx"]
    cls = b.instruments["idx"]
    assert cls.entities == ["SPX"] and cls.cost_bp == 0.0 and cls.level == "level"
    assert b.universe.static.entities == ["SPX"]
    assert b.universe.static.selected_at == datetime.combine(DAYS[0], time(0, 0), CAL.tz)
    assert b.universe.delisting == s.universe.delisting and b.universe.min_size == 1
    assert (b.signal.model.name, b.signal.model.version, b.signal.model.params) == ("constant", "1", {})
    pf = b.portfolio
    assert pf.rule == "score" and pf.long_only and pf.gross == 1.0
    assert b.hypothesis is None and b.evaluation.lookahead_check == "off" and not b.evaluation.baselines
    for block in ("period", "schedule", "cash", "execution", "sources", "seed"):
        assert getattr(b, block) == getattr(s, block)
    assert sheet_hash(b) != sheet_hash(s)


def test_benchmark_sheet_reads_evaluation_benchmark():
    w = world()
    b = benchmark_sheet(sheet(w, where="evaluation"))
    assert b.universe.static.entities == ["SPX"]


def test_benchmark_missing_refused():
    w = world()
    s = sheet(w, where="none")
    with pytest.raises(QuantLabError, match="benchmark_missing"):
        benchmark_sheet(s)


# --- the run -------------------------------------------------------------------------------------------------


def test_benchmark_buy_and_hold_closed_form():
    """Index +0.05 % a session except Wednesdays, no cash rate: the Tuesday order fills on Wednesday at the
    decision's level, so the run is fully invested from the first fill and never rebalances."""
    w = world()
    b = benchmark_run(sheet(w), w.catalog())
    ff = first_fill(b)
    want = float(np.prod([_growth(d) for d in DAYS if d > ff]))
    assert b.equity["attribution"].iloc[-1] == pytest.approx(want, rel=1e-12)
    assert sum(len(rec.trades) for rec in b.intervals) == 1
    assert "survivorship_static" not in codes(b.disclosures)
    assert b.counters["benchmark_stale_sessions"] == 0
    assert "benchmark_stale_sessions" not in codes(b.disclosures)


def test_benchmark_return_class_closed_form():
    w = world(kind="return")
    kinds = {
        "stock": KINDS["stock"],
        "tr": {"kind": "return", "source": "mkt", "currency": "USD", "returns": "returns"},
    }
    b = benchmark_run(sheet(w, kinds=kinds, bench={"instrument": "tr", "entity": "SPX"}), w.catalog())
    ff = first_fill(b)
    want = float(np.prod([_growth(d) for d in DAYS if d > ff]))
    assert b.equity["attribution"].iloc[-1] == pytest.approx(want, rel=1e-12)


def test_benchmark_run_is_first_release_and_free():
    """A late print (known after the next session's print: never booked, the next growth spans it) and a
    correction of an older session (counted; its move attributed back to the session it corrects, from the next
    one, as the strategy's): the benchmark books the late print's session as first known, and the class's 10 bp
    cost is not charged."""
    w = world()
    late, corrected = date(2024, 2, 6), date(2024, 2, 13)  # Tuesdays, both after the first fill
    lv = {r["valid_date"]: r["value"] for r in w.rows if r["series_id"] == "level"}
    w.rows = [r for r in w.rows if not (r["series_id"] == "level" and r["valid_date"] == late)]
    w.level("SPX", late, lv[late], known=close_at(date(2024, 2, 8)), observed=close_at(late))
    w.level(
        "SPX",
        corrected,
        lv[corrected] * 1.01,
        known=close_at(date(2024, 2, 15)),
        observed=close_at(corrected),
    )
    b = benchmark_run(sheet(w), w.catalog())
    assert b.counters.get("late_prints") == 1 and b.counters.get("older_corrections") == 1
    assert sum(rec.cash_legs["costs"] for rec in b.intervals) == 0.0
    nxt = CAL.next_session(late)
    assert ret_on(b, late) == 0.0  # first released after the next print: the session was booked flat
    assert ret_on(b, nxt) == pytest.approx(G * _growth(nxt) - 1.0, rel=1e-9)
    assert ret_on(b, corrected) == pytest.approx(G * 1.01 - 1.0, rel=1e-9)  # the correction, on its session
    nxt = CAL.next_session(corrected)
    assert ret_on(b, nxt) == pytest.approx(_growth(nxt) / 1.01 - 1.0, rel=1e-9)
    assert b.counters["benchmark_stale_sessions"] == 1  # the late print's session was never booked


def test_benchmark_class_restricted_to_the_entity():
    """The benchmark's class holds 30 other names in its series: none is read into the benchmark run."""
    others = tuple(f"X{i:02d}" for i in range(30))
    w = world(others=others)
    b = benchmark_run(sheet(w), w.catalog())
    assert set(b.prepared.universes) == {("SPX",)}
    assert tuple(b.result_inputs["names"]) == ("SPX",)
    assert {e for cls in b.prepared.classes for e, _ in cls} == {"SPX"}


def test_benchmark_outside_the_strategy_universe_and_class():
    """The benchmark is a name of the strategy's own price class, outside its universe."""
    w = world()
    for d in list(HIST) + list(DAYS):
        w.price("SPY", d, 50.0)
    s = sheet(w, bench={"instrument": "stock", "entity": "SPY"})
    assert "SPY" not in s.universe.static.entities
    b = benchmark_run(s, w.catalog())
    assert tuple(b.result_inputs["names"]) == ("SPY",) and set(b.prepared.universes) == {("SPY",)}
    assert b.equity["attribution"].iloc[-1] == pytest.approx(1.0)
    real = run_backtest(s, w.catalog())
    assert all("SPY" not in u for u in real.prepared.universes)


def test_benchmark_history_starting_in_the_period_runs():
    """No benchmark history before period.start: the list is selected at its first known level, disclosed."""
    w = world(history=False)
    b = benchmark_run(sheet(w), w.catalog())
    assert "survivorship_static" in codes(b.disclosures)
    assert b.equity["attribution"].iloc[-1] > 1.0


def test_benchmark_absent_refused():
    w = world()
    with pytest.raises(QuantLabError, match="benchmark_absent"):
        benchmark_run(sheet(w, bench={"instrument": "idx", "entity": "NDX"}), w.catalog())


def test_benchmark_known_only_after_as_of_is_absent():
    w = world(bench="SPX")
    for d in DAYS:
        w.level("NDX", d, 100.0, known=datetime(2030, 6, 1, tzinfo=CAL.tz), observed=close_at(d))
    with pytest.raises(QuantLabError, match="benchmark_absent"):
        benchmark_run(sheet(w, bench={"instrument": "idx", "entity": "NDX"}), w.catalog())


def test_benchmark_excluded_by_its_class_refused():
    w = world()
    kinds = {**KINDS, "idx": {**KINDS["idx"], "entities": ["NDX"]}}
    with pytest.raises(QuantLabError, match="benchmark_absent"):
        benchmark_sheet(sheet(w, kinds=kinds))


def _gap(n: int) -> tuple[date, ...]:
    i = DAYS.index(date(2024, 2, 7))  # after the first fill: the benchmark is held
    return tuple(DAYS[i : i + n])


def test_benchmark_gap_refused_not_delisted():
    """Six sessions without a print reach stale_sessions (5) sessions strictly between the mark
    and a close, which would book the -30 % delisting return to the benchmark."""
    w = world(skip=_gap(6))
    with pytest.raises(QuantLabError, match="benchmark_delisted"):
        benchmark_run(sheet(w, **stop_off(w)), w.catalog())
    with pytest.raises(
        QuantLabError, match=r"^\[prices_stop\] class 'idx': 1 of 1"
    ):  # at the defaults, first
        benchmark_run(sheet(w), w.catalog())


def test_benchmark_gap_of_stale_sessions_is_disclosed_not_refused():
    """A gap of exactly stale_sessions missing prints leaves at most four sessions strictly between the mark and
    a close (the open interval): no delisting; the five sessions are counted and disclosed."""
    w = world(skip=_gap(5))
    b = benchmark_run(sheet(w), w.catalog())
    assert b.counters.get("delistings", 0) == 0
    assert b.counters["benchmark_stale_sessions"] == 5
    assert "benchmark_stale_sessions" in codes(b.disclosures)


def test_benchmark_stale_sessions_disclosed():
    w = world(skip=_gap(3))
    b = benchmark_run(sheet(w), w.catalog())
    assert "benchmark_stale_sessions" in codes(b.disclosures)
    assert b.counters["benchmark_stale_sessions"] == 3
    ff = first_fill(b)
    want = float(np.prod([_growth(d) for d in DAYS if d > ff]))
    # the next print carries the gap
    assert b.equity["attribution"].iloc[-1] == pytest.approx(want, rel=1e-12)


def test_benchmark_gap_follows_the_sheet_policy():
    """The delisting policy is the sheet's: with stale_sessions 10, a six-session gap is disclosed, not refused."""
    w = world(skip=_gap(6))
    s = sheet(w, universe={"static": {"entities": ["A", "B"]}, "delisting": {"stale_sessions": 10}})
    b = benchmark_run(s, w.catalog())
    assert b.counters["benchmark_stale_sessions"] == 6


def test_benchmark_run_is_point_in_time():
    """Every decision cut of the benchmark run reruns equal on data truncated there and with future rows
    injected, and so does its booking through each cut (the look-ahead test, at every decision)."""
    w = world(skip=_gap(3))
    w.level(
        "SPX", date(2024, 2, 20), 1.0, known=close_at(date(2024, 2, 23)), observed=close_at(date(2024, 2, 20))
    )
    s = sheet(w)
    b = benchmark_run(s, w.catalog())
    rep = lookahead_test(b.result_inputs["sheet"], w.catalog(), b, k=len(b.decisions))
    assert rep.status == "passed", rep.failures
    assert len(rep.tested) == len(b.decisions)


def test_benchmark_run_checks_the_real_run():
    w = world()
    s = sheet(w)
    real = run_backtest(s, w.catalog())
    assert benchmark_run(s, w.catalog(), real=real).equity is not None
    other = world()
    other.level("SPX", date(2024, 3, 28), 1.0, known=close_at(date(2024, 4, 2)))
    with pytest.raises(QuantLabError, match="data_mismatch"):
        benchmark_run(s, other.catalog(), real=real)
    s2 = sheet(w, seed=8)
    with pytest.raises(QuantLabError, match="bad_option"):
        benchmark_run(s2, w.catalog(), real=real)


def test_benchmark_run_records_nothing(tmp_path, monkeypatch):
    """An internal rerun: no look-ahead test, no run directory."""
    monkeypatch.chdir(tmp_path)
    w = world()
    s = sheet(w, evaluation={"lookahead_check": "on"})
    b = benchmark_run(s, w.catalog())
    assert b.lookahead.status == "not_run" and list(tmp_path.iterdir()) == []


# --- never held, held late, the session flags, return gaps, timing ----------------------------------------

LONG = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 6, 28))
MONTHLY = {"monthly": "last"}


def _sessions_to(d: date) -> int:
    return len(CAL.sessions_in_range(LONG[0], d))


def test_benchmark_never_held_refused():
    """Benchmark rows dated only after period.end: visible, never booked, never held."""
    w = world()
    w.rows = [r for r in w.rows if r["series_id"] != "level"]
    for d in CAL.sessions_in_range(date(2024, 4, 1), date(2024, 4, 30)):
        w.level("SPX", d, 100.0)
    with pytest.raises(QuantLabError, match="benchmark_never_held"):
        benchmark_run(sheet(w), w.catalog())


def test_benchmark_late_start_counts_uninvested_sessions():
    """First known 2024-04-15, monthly decisions: first held at the fill after the April decision."""
    w = world(days=LONG, history=False, since=date(2024, 4, 15))
    b = benchmark_run(sheet(w, schedule=MONTHLY), w.catalog())
    f = benchmark_session_flags(b)
    assert f.first_fill == date(2024, 5, 1)
    assert b.counters["benchmark_uninvested_sessions"] == _sessions_to(date(2024, 5, 1)) == len(f.uninvested)
    held_late = next(x for x in b.disclosures if x.code == "benchmark_held_late")
    assert held_late.count == _sessions_to(date(2024, 5, 1))
    assert f.stale == () and f.catch_up == ()


def test_benchmark_order_cancelled_stale_after_decision_0():
    """A six-session gap right after decision 0 (Jan 31): its order is cancelled stale (nothing held, so no
    delisting); the benchmark is first held after the February decision."""
    i = LONG.index(date(2024, 1, 31))
    gap = tuple(LONG[i + 1 : i + 7])
    w = world(days=LONG, skip=gap)
    b = benchmark_run(sheet(w, schedule=MONTHLY, **stop_off(w)), w.catalog())
    f = benchmark_session_flags(b)
    assert b.counters.get("cancelled_stale") == 1 and b.counters.get("delistings", 0) == 0
    assert f.first_fill == date(2024, 3, 1)
    assert b.counters["benchmark_uninvested_sessions"] == _sessions_to(date(2024, 3, 1))
    assert "benchmark_held_late" in codes(b.disclosures)
    assert f.stale == gap and f.catch_up == (LONG[i + 7],)


def test_benchmark_on_time_start_is_not_held_late():
    w = world()
    b = benchmark_run(sheet(w), w.catalog())
    f = benchmark_session_flags(b)
    assert f.first_fill == date(2024, 1, 3)  # the first Tuesday is Jan 2: its order fills on Jan 3
    assert b.counters["benchmark_uninvested_sessions"] == 2
    assert "benchmark_held_late" not in codes(b.disclosures)


def test_benchmark_session_flags_name_the_gap_and_its_catch_up():
    gap = _gap(3)
    w = world(skip=gap)
    b = benchmark_run(sheet(w), w.catalog())
    f = benchmark_session_flags(b)
    assert f.stale == gap == (date(2024, 2, 7), date(2024, 2, 8), date(2024, 2, 9))
    assert f.catch_up == (date(2024, 2, 12),)
    carried = float(np.prod([_growth(d) for d in (*gap, date(2024, 2, 12))]))
    assert ret_on(b, date(2024, 2, 12)) == pytest.approx(carried - 1.0, rel=1e-9)
    assert b.counters["benchmark_stale_sessions"] == len(f.stale)


def _return_sheet(w):
    kinds = {
        "stock": KINDS["stock"],
        "tr": {"kind": "return", "source": "mkt", "currency": "USD", "returns": "returns"},
    }
    return sheet(w, kinds=kinds, bench={"instrument": "tr", "entity": "SPX"})


def test_benchmark_return_gap_refused():
    """A return never received is a move lost: the total return would be wrong."""
    w = world(kind="return", skip=_gap(2))
    with pytest.raises(QuantLabError, match=r"benchmark_return_gap.*2 session"):
        benchmark_run(_return_sheet(w), w.catalog())


def test_benchmark_late_return_counts_as_booked():
    gap = _gap(2)
    w = world(kind="return", skip=gap)
    w.ret("SPX", gap[1], _growth(gap[1]) - 1.0, known=close_at(date(2024, 2, 20)), observed=close_at(gap[1]))
    with pytest.raises(QuantLabError, match=r"benchmark_return_gap.*1 session"):  # one session filled late
        benchmark_run(_return_sheet(w), w.catalog())
    w.ret("SPX", gap[0], _growth(gap[0]) - 1.0, known=close_at(date(2024, 2, 20)), observed=close_at(gap[0]))
    b = benchmark_run(_return_sheet(w), w.catalog())
    assert b.counters["late_returns"] == 2 and b.counters["benchmark_stale_sessions"] == 0
    ff = first_fill(b)
    want = float(np.prod([_growth(d) for d in DAYS if d > ff]))
    # the late returns are booked when known, through cash until the next rebalance: close, not exact
    assert b.equity["attribution"].iloc[-1] == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize(("missing", "refused"), [(4, False), (5, True)])
def test_benchmark_delisting_threshold_follows_publication_time(missing, refused):
    """Prints known two hours after their close: at a close the newest booked mark is the previous session's,
    so stale_sessions (5) missing prints already reach the stale check."""
    w = world(skip=_gap(missing), lag=timedelta(hours=2))
    if refused:
        with pytest.raises(QuantLabError, match="benchmark_delisted"):
            benchmark_run(sheet(w, **stop_off(w)), w.catalog())
    else:
        b = benchmark_run(sheet(w), w.catalog())
        assert b.counters["benchmark_stale_sessions"] == missing


def test_benchmark_close_to_buy_and_hold_on_a_random_path():
    """Default cash terms (financing spread 50 bp, no rate), 1 % daily volatility, weekly decisions: the order
    sized at the decision's level fills at the next close, so the weight drifts from 1 by that session's move and
    the run rebalances; [OURS] tolerance: within 10 bp a session and 20 bp over the run of the index after the
    first fill (measured at most 5.1 and 7.1 bp over ten seeds)."""
    for seed in range(3):
        rng = np.random.default_rng(seed)
        w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
        lv, g = 100.0, {}
        for d in list(HIST) + list(DAYS):
            for e in ("A", "B"):
                w.price(e, d, 100.0)
            g[d] = float(np.exp(rng.normal(0.0, 0.01))) if d >= DAYS[0] else 1.0
            lv *= g[d]
            w.level("SPX", d, lv)
        b = benchmark_run(sheet(w, cash={}), w.catalog())
        assert sum(rec.cash_legs["costs"] for rec in b.intervals) == 0.0
        ff = first_fill(b)
        eq = b.equity[b.equity["session"] > ff]
        r = eq["attribution_return"].to_numpy()
        ix = np.array([g[d] - 1.0 for d in eq["session"]])
        assert np.abs(r - ix).max() < 10e-4
        assert abs(np.prod(1 + r) / np.prod(1 + ix) - 1.0) < 20e-4


def test_benchmark_gap_after_the_last_decision():
    """The last two sessions (after the last decision, booked in the final window) without a print."""
    w = world(skip=tuple(DAYS[-2:]))
    b = benchmark_run(sheet(w), w.catalog())
    f = benchmark_session_flags(b)
    assert f.stale == tuple(DAYS[-2:]) and f.catch_up == ()


def test_benchmark_first_known_is_read_at_as_of():
    """A row known after period.as_of does not move the selection earlier."""
    w = world(history=False)
    w.level("SPX", HIST[0], 100.0, known=datetime(2030, 6, 1, tzinfo=CAL.tz), observed=close_at(HIST[0]))
    s = sheet(w)
    b = benchmark_run(s, w.catalog())
    assert b.result_inputs["sheet"].universe.static.selected_at == close_at(DAYS[0])
    assert benchmark_sheet(s, w.catalog()).universe.static.selected_at == close_at(DAYS[0])
    assert "survivorship_static" in codes(b.disclosures)


def test_benchmark_refuses_a_partial_real_run():
    w = world()
    s = sheet(w)
    cut = run_backtest(s, w.catalog(), options=RunOptions(stop_after=3))
    with pytest.raises(QuantLabError, match="bad_option"):
        benchmark_run(s, w.catalog(), real=cut)


def test_the_benchmark_run_records_nothing_in_the_ledger(tmp_path, monkeypatch):
    """An internal run: the benchmark of a recorded run never enters the search ledger."""
    from quant_lab.backtest.search import SearchLedger

    ledger = tmp_path / "ledger"
    monkeypatch.setenv("QUANT_LAB_LEDGER", str(ledger))
    w = world()
    benchmark_run(sheet(w), w.catalog())
    assert not ledger.exists() or SearchLedger(ledger).entries() == []


def test_an_absent_benchmark_is_refused_before_the_ledger_records_the_run(tmp_path):
    """A typo in the benchmark entity is found before the run starts: the ledger holds no entry for it."""
    from quant_lab.backtest.search import SearchLedger

    ledger = tmp_path / "ledger"
    w = world()
    s = sheet(w, bench={"instrument": "idx", "entity": "SPXX"})
    with pytest.raises(QuantLabError, match="benchmark_absent"):
        run_backtest(s, w.catalog(), options=RunOptions(ledger=ledger))
    assert not ledger.exists() or SearchLedger(ledger).entries() == []
    s = sheet(w, bench={"instrument": "idx", "entity": "SPXX"}, where="evaluation")
    with pytest.raises(QuantLabError, match="benchmark_absent"):
        run_backtest(s, w.catalog(), options=RunOptions(ledger=ledger))
    assert not ledger.exists() or SearchLedger(ledger).entries() == []


def test_benchmark_disclosures_reach_the_strategy_result():
    """The benchmark run's own disclosures (here its stale sessions) are the strategy result's too: a reader of
    the result alone sees that the benchmark it is measured against had a gap."""
    w = world(skip=_gap(3))
    real = run_backtest(sheet(w), w.catalog())
    assert real.benchmark is not None
    assert "benchmark_stale_sessions" in codes(real.benchmark.disclosures)
    assert "benchmark_stale_sessions" in codes(real.disclosures)
