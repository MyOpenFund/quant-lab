"""Opt-in null timings (QUANT_LAB_PERF=1) on the engine's perf world (`test_engine_speed.world`: 20 years daily, 500 entities, weekly momentum,
quantile 5): 200 relabelling draws within a 10-minute budget, stated at 4 workers; and the
time shift on a 5-entity copy (every offset rerun) within the same 10 minutes [OURS bound]."""

from __future__ import annotations

import os
import time

import pytest
from test_engine_speed import make_world, world  # noqa: F401 (the fixture)

from quant_lab.backtest import parse_sheet
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.backtest.nulls import NULL_START_METHOD, run_null, shift_gap

pytestmark = pytest.mark.perf


def _with(sheet, hypothesis):
    d = sheet.model_dump(mode="json", by_alias=True)
    d["hypothesis"] = hypothesis
    return parse_sheet(d)


def test_relabel_200_draws_budget(world):  # noqa: F811
    sheet, cat = world
    s = _with(sheet, {"quantity": "excess_return", "direction": "greater"})
    real = run_backtest(s, cat, options=RunOptions(ledger=False))
    t0 = time.perf_counter()
    one = run_null(s, cat, real, kind="relabel", draws=2, workers=1)
    serial = (time.perf_counter() - t0) / 2
    workers = min(4, os.cpu_count() or 1)
    rep = run_null(s, cat, real, kind="relabel", draws=200, workers=workers)
    print(f"\nrelabel excess: serial {serial:.2f} s/draw; 200 draws {rep.seconds:.1f} s at {workers} workers "
          f"({NULL_START_METHOD}), {rep.seconds / 200:.2f} s/draw; p {rep.p:.3f}")  # fmt: skip
    assert one.draws_detail == rep.draws_detail[:2]
    if workers < 4:  # the timing is printed above; the budget is not asserted on fewer workers
        pytest.skip(f"budget stated at 4 workers; {workers} available")
    assert rep.seconds < 600


def test_signal_link_200_draws(world):  # noqa: F811
    sheet, cat = world
    s = _with(sheet, {"quantity": "signal_link", "direction": "greater"})
    real = run_backtest(s, cat, options=RunOptions(ledger=False))
    rep = run_null(s, cat, real, kind="relabel", draws=200)
    print(f"\nrelabel signal link: 200 draws {rep.seconds:.1f} s at 1 worker, no rerun; p {rep.p:.3f}")
    assert rep.seconds < 60


def test_time_shift_small_universe_budget():
    """5 entities, 20 years daily, weekly momentum (lookback 126, so g = 31 decisions and about 930 offsets; the perf
    sheet's 252-session lookback gives g = 56 and fewer than 20 independent shifts), excess return: every offset in
    [g, T_d - g] reruns."""
    sheet, cat = make_world(5)
    s = _with(sheet, {"quantity": "excess_return", "direction": "greater"})
    d = s.model_dump(mode="json", by_alias=True)
    d["signal"]["model"]["params"] = {"lookback": 126, "skip": 0}
    s = parse_sheet(d)
    real = run_backtest(s, cat, options=RunOptions(ledger=False))
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    workers = min(4, cpus)  # the CPUs this process may use
    rep = run_null(s, cat, real, kind="time_shift", workers=workers)
    g = shift_gap(s, real).g_decisions
    print(f"\ntime shift excess, 5 entities: {rep.draws} offsets ({len(real.decisions)} decisions, g {g}, T_d "
          f"{rep.draws + 2 * g - 1}, n_independent "
          f"{rep.n_independent}) {rep.seconds:.1f} s at {workers} workers ({NULL_START_METHOD}), "
          f"{rep.seconds / max(rep.draws, 1):.2f} s an offset; p {rep.p:.3f}")  # fmt: skip
    assert rep.status == "done" and rep.reruns
    if workers < 4:  # the timing is printed above; the budget is not asserted on fewer workers
        pytest.skip(f"budget stated at 4 workers; {workers} available")
    assert rep.seconds < 600
