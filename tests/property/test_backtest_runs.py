"""Whole-run properties."""

from __future__ import annotations

from collections import Counter
from datetime import date

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from backtest_world import World
from quant_lab.backtest.engine import run_backtest
from quant_lab.backtest.nulls import shift_offsets
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.invariance import results_equal

DAYS = TradingCalendar("XNYS").sessions_in_range(date(2024, 1, 2), date(2024, 4, 30))


def random_world(names, seed=0) -> World:
    rng = np.random.default_rng(seed)
    w = World(tuple(names), start=DAYS[0], end=DAYS[-1])
    for e in names:
        p = 100.0
        for d in DAYS:
            p *= float(np.exp(rng.normal(0.0005, 0.01)))
            w.price(e, d, p)
    return w


def sheet(w: World):
    return w.sheet(
        signal={"model": {"name": "momentum", "version": "1", "params": {"lookback": 10, "skip": 0}}},
        portfolio={"quantile": {"n": 3}},
        schedule={"weekly": "wed"},
        evaluation={"lookahead_check": "off"},
    )


def test_double_run_equality():
    w = random_world(["A", "B", "C", "D", "E", "F"])
    a, b = run_backtest(sheet(w), w.catalog()), run_backtest(sheet(w), w.catalog())
    assert results_equal(a.equity, b.equity)
    assert [dict(x, tree_log=None) for x in a.decision_lines] == [
        dict(x, tree_log=None) for x in b.decision_lines
    ]


def test_renaming_entities_changes_nothing():
    """An order-keeping rename gives the same run to the bit; a permuting rename (A -> ZF, ..., F -> ZA) the same
    targets, and equity equal up to the order of float sums over entities (a few ulps)."""
    names = ["A", "B", "C", "D", "E", "F"]
    w = random_world(names)
    a = run_backtest(sheet(w), w.catalog())
    for new, exact in (({n: f"Z{n}" for n in names}, True),
                       ({n: f"Z{chr(ord('F') - i)}" for i, n in enumerate(names)}, False)):  # fmt: skip
        w2 = random_world([new[n] for n in names])
        b = run_backtest(sheet(w2), w2.catalog())
        for i in a.targets:
            assert {new[k]: v for k, v in a.targets[i].weights.items()} == b.targets[i].weights
        if exact:
            assert results_equal(a.equity, b.equity)
        else:
            assert list(a.equity.columns) == list(b.equity.columns)
            assert (a.equity["session"] == b.equity["session"]).all()
            for c in a.equity.columns[1:]:
                assert np.allclose(
                    a.equity[c].to_numpy(float), b.equity[c].to_numpy(float), rtol=1e-12, atol=1e-14
                )


def messy_world(seed: int) -> World:
    """Late prints, corrections, dividends known late, prices that stop and resume (delisting and its
    reversal), members leaving, a cash rate known late: everything the booking stream can carry."""
    from datetime import timedelta

    from backtest_world import close_at

    cal = TradingCalendar("XNYS")
    rng = np.random.default_rng(seed)
    names = [f"E{i}" for i in range(6)]
    hist = cal.sessions_in_range(date(2023, 10, 2), date(2024, 4, 15))
    w = World(tuple(names), start=date(2024, 1, 2), end=date(2024, 3, 28))
    for k, e in enumerate(names):
        p = 100.0
        stop = date(2024, 2, 1) if k < 2 else None  # two names stop for 10-30 days, then resume
        gap = int(rng.integers(10, 30))
        for i, d in enumerate(hist):
            p *= float(np.exp(rng.normal(0.0005, 0.02)))
            if stop is not None and stop < d < stop + timedelta(days=gap):
                continue
            u = rng.random()
            later = close_at(hist[min(i + int(rng.integers(1, 7)), len(hist) - 1)])
            if u < 0.05:
                w.price(e, d, p, known=later, observed=close_at(d))  # a late print
            else:
                w.price(e, d, p)
                if u < 0.10:  # a correction, known later
                    w.price(e, d, p * float(np.exp(rng.normal(0, 0.01))), known=later, observed=close_at(d))
            if rng.random() < 0.03:  # a dividend, known before its ex-date or late
                w.dividend(e, d, 0.5, known=later if rng.random() < 0.5 else close_at(hist[max(i - 3, 0)]))
        w.member(e, date(2023, 12, 1), 1.0)
        if rng.random() < 0.4:
            out = hist[int(rng.integers(70, 110))]
            w.member(e, out, 0.0, known=close_at(out) + timedelta(days=int(rng.integers(0, 6))))
    for d in hist:
        w.rate(d, 4.0 + rng.normal(0, 0.1), known=close_at(d) + timedelta(days=int(rng.integers(0, 3))))
    return w


def messy_sheet(w: World):
    return w.sheet(
        kinds={
            "stock": {
                "kind": "price",
                "source": "mkt",
                "currency": "USD",
                "close": "close",
                "dividends": "dividends",
                "cost_bp": 20.0,
            }
        },
        signal={"model": {"name": "momentum", "version": "1", "params": {"lookback": 10, "skip": 1}}},
        portfolio={
            "quantile": {"n": 3, "long": "top", "short": "bottom"},
            "weighting": "inverse_vol",
            "vol_lookback": 10,
        },
        schedule={"weekly": "wed"},
        universe={"members": {"source": "mkt", "series_id": "members"}, "min_size": 2},
        cash={"rate": {"source": "mkt", "series_id": "rate"}},
        evaluation={"lookahead_check": "off"},
    )


def _same_run(a, b) -> None:
    assert results_equal(a.equity, b.equity)
    assert a.booking_curve == b.booking_curve and a.counters == b.counters
    assert a.targets == b.targets and a.decision_equity == b.decision_equity
    for x, y in zip(a.intervals, b.intervals, strict=True):
        assert (x.cash_start, x.cash_end, x.cash_legs) == (y.cash_start, y.cash_end, y.cash_legs)
        assert x.positions == y.positions and x.growths == y.growths and x.trades == y.trades


@pytest.mark.slow
def test_batched_marks_and_fills_equal_one_by_one_on_a_messy_world(monkeypatch):
    from quant_lab.backtest.accounting import Ledger
    from quant_lab.backtest.execution import DefaultExecutor

    seen: Counter = Counter()
    for seed in (0, 1, 2):
        w = messy_world(seed)
        batched = run_backtest(messy_sheet(w), w.catalog())
        seen.update(batched.counters)
        assert any(v < 0 for t in batched.targets.values() for v in t.weights.values())  # shorts
        with monkeypatch.context() as m:
            m.setattr(Ledger, "apply_marks", lambda self, batch: [self.apply(ev) for ev in batch.events])
            m.delattr(DefaultExecutor, "on_marks")  # fills one by one, through on_mark and Ledger.trade
            one_by_one = run_backtest(messy_sheet(w), w.catalog())
        _same_run(batched, one_by_one)
    for code in (
        "late_prints",
        "late_actions",
        "older_corrections",
        "delistings",
        "fills_repriced",
    ):
        assert seen[code] > 0, code


def test_prepared_replay_rerun_equals_the_run_on_a_messy_world():
    w = messy_world(1)
    full = run_backtest(messy_sheet(w), w.catalog())
    from quant_lab.backtest.engine import RunOptions

    again = run_backtest(
        messy_sheet(w),
        w.catalog(),
        options=RunOptions(prepared=full.prepared, replay=full.predictions, ledger=False),
    )
    _same_run(full, again)
    rerun_only = [
        d for d in again.disclosures if d.code != "not_recorded"
    ]  # an internal rerun is not recorded
    assert rerun_only == full.disclosures and again.ex_post_metadata == full.ex_post_metadata


def test_a_run_cut_at_decision_j_on_the_truncated_catalog_is_the_full_runs_prefix():
    from quant_lab.backtest.engine import RunOptions

    w = messy_world(1)
    full = run_backtest(messy_sheet(w), w.catalog())
    j = 5
    t_j = full.decisions[j].at
    cut = run_backtest(messy_sheet(w), w.catalog().truncated(t_j), options=RunOptions(stop_after=j))
    assert {k: v for k, v in full.decision_equity.items() if k <= j} == cut.decision_equity
    assert {k: v for k, v in full.targets.items() if k <= j} == cut.targets
    for x, y in zip(full.intervals[:j], cut.intervals[:j], strict=True):
        assert (x.cash_start, x.cash_end, x.cash_legs) == (y.cash_start, y.cash_end, y.cash_legs)
        assert x.positions == y.positions and x.growths == y.growths and x.trades == y.trades
    n = len(cut.booking_curve)
    assert full.booking_curve[:n] == cut.booking_curve and cut.booking_curve[-1][0] <= t_j


_HASHSEED_SCRIPT = """
import sys
sys.path[:0] = [{tests!r}, {prop!r}]
from test_backtest_runs import random_world
from quant_lab.backtest.engine import run_backtest
w = random_world([f"N{{i:03d}}" for i in range(60)], 3)
s = w.sheet(signal={{"model": {{"name": "momentum", "version": "1", "params": {{"lookback": 10, "skip": 0}}}}}},
            portfolio={{"rank": {{}}}}, schedule={{"weekly": "wed"}}, evaluation={{"lookahead_check": "off"}})
print(run_backtest(s, w.catalog()).journal[-1].hash)
"""


@pytest.mark.slow
def test_the_journal_does_not_depend_on_the_hash_seed():
    import os
    import subprocess
    import sys
    from pathlib import Path

    here = Path(__file__).resolve().parent
    code = _HASHSEED_SCRIPT.format(tests=str(here.parent), prop=str(here))
    out = [subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": seed},
                          capture_output=True, text=True, check=True).stdout.strip()
           for seed in ("0", "1")]  # fmt: skip
    assert len(out[0]) == 64 and out[0] == out[1]


@given(g=st.integers(1, 50), t_d=st.integers(2, 5000), m=st.integers(20, 600))
def test_time_shift_thinning_property(g, t_d, m):  # unique, inside the range, both ends kept, as many as fit
    o = list(shift_offsets(g, t_d, m))
    full = list(range(g, t_d - g + 1))
    assert o == sorted(set(o)) and set(o) <= set(full) and len(o) == min(len(full), m)
    assert not full or (o[0], o[-1]) == (full[0], full[-1])
