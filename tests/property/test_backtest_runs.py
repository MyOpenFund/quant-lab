"""Whole-run properties (plan 2b-1, Task 10)."""

from __future__ import annotations

from datetime import date

import numpy as np

from backtest_world import World
from quant_lab.backtest.engine import run_backtest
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
    names = ["A", "B", "C", "D", "E", "F"]
    new = {n: f"Z{n}" for n in names}
    w = random_world(names)
    w2 = random_world([new[n] for n in names])
    a, b = run_backtest(sheet(w), w.catalog()), run_backtest(sheet(w2), w2.catalog())
    assert results_equal(a.equity, b.equity)
    for i in a.targets:
        assert {new[k]: v for k, v in a.targets[i].weights.items()} == b.targets[i].weights
