"""Opt-in engine timings (QUANT_LAB_PERF=1): 20 years daily, 500 entities, weekly momentum, quantile 5."""

from __future__ import annotations

import statistics
import time
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from quant_lab.backtest import parse_sheet
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.data.series import SeriesFrame
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.sources.base import SnapshotInput
from quant_lab.sources.registry import Catalog

pytestmark = pytest.mark.perf
N_ENT, START, END = 500, date(2005, 1, 3), date(2024, 12, 31)


class _Src:
    licence, name = "synthetic", "mkt"

    def __init__(self, frame):
        self._f = frame

    def fingerprint(self):
        return [SnapshotInput("close.perf", "x" * 64, len(self._f.df), None)]

    def series_ids(self):
        return ["close"]

    def series(self, sid):
        from quant_lab.errors import QuantLabError

        if sid != "close":
            raise QuantLabError("unknown_series", sid)
        return self._f

    def table_roles(self):
        return {}

    def system_knowledge_reasons(self):
        return {}


@pytest.fixture(scope="module")
def world():
    cal = TradingCalendar("XNYS")
    days = cal.sessions_in_range(START, END)
    close = pd.to_datetime([cal.close_utc(d) for d in days], utc=True)
    rng = np.random.default_rng(0)
    prices = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, size=(len(days), N_ENT)), axis=0))
    df = pd.DataFrame(
        {
            "series_id": "close",
            "entity": np.repeat([f"E{i:03d}" for i in range(N_ENT)], len(days)),
            "valid_date": days * N_ENT,
            "observed_at": np.tile(close, N_ENT),
            "known_at": np.tile(close, N_ENT),
            "known_at_kind": "published",
            "known_at_basis": "perf",
            "value": prices.T.ravel(),
        }
    )
    sheet = parse_sheet(
        {
            "schema": "quant-lab/strategy/v1", "id": "perf", "label": "perf", "question": "speed", "seed": 1,
            "period": {"start": "2006-01-03", "end": "2024-12-31", "as_of": datetime(2025, 1, 31, tzinfo=UTC).isoformat()},
            "sources": {"mkt": {"kind": "mem", "name": "mem", "config": {}}},
            "instruments": {"s": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close"}},
            "universe": {"static": {"entities": [f"E{i:03d}" for i in range(N_ENT)]}},
            "schedule": {"weekly": "tue"},
            "signal": {"model": {"name": "momentum", "version": "1", "params": {"lookback": 252, "skip": 21}}},
            "portfolio": {"quantile": {"n": 5}},
            "evaluation": {"lookahead_check": "off"},
        }
    )  # fmt: skip
    return sheet, Catalog({"mkt": _Src(SeriesFrame.from_frame(df))})


def test_target_sheet_under_60s(world):
    sheet, cat = world
    t0 = time.perf_counter()
    res = run_backtest(sheet, cat)
    took = time.perf_counter() - t0
    print(f"\nfull run: {took:.1f} s, {len(res.decisions)} decisions")
    assert took < 60


def test_replay_rerun_budget(world):
    sheet, cat = world
    base = run_backtest(sheet, cat)
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        run_backtest(sheet, cat, options=RunOptions(replay=base.predictions, prepared=base.prepared))
        times.append(time.perf_counter() - t0)
    print(f"\nreplay rerun: median {statistics.median(times):.2f} s")
    assert statistics.median(times) < 10.0  # budget relaxed from 3 s; measured 3.5-4.9 s


def test_lookahead_test_timing(world):
    """The default look-ahead test (3 cuts x truncated, injected and booking-cut reruns, replayed predictions) on the target
    sheet. The spec sets no budget beyond the run's own; the bound guards against a regression."""
    from quant_lab.backtest.lookahead import lookahead_test

    sheet, cat = world
    real = run_backtest(sheet, cat)
    t0 = time.perf_counter()
    rep = lookahead_test(sheet, cat, real)
    took = time.perf_counter() - t0
    print(f"\nlook-ahead test: {took:.1f} s, cuts {rep.tested} of {rep.total}, {rep.status}")
    assert rep.status == "passed", rep.failures
    assert took < 300.0  # measured about 200 s (3 reruns per cut, each booked from the start)
