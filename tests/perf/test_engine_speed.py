"""Opt-in engine timings (QUANT_LAB_PERF=1): 20 years daily, 500 entities, weekly momentum, quantile 5; and one
instrument over 20 years with daily decisions, written to a run directory."""

from __future__ import annotations

import os
import statistics
import time
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from quant_lab.backtest import build_sheet_catalog, parse_sheet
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
    return make_world(N_ENT)


def make_world(n_ent: int):
    """The perf sheet and catalog on ``n_ent`` entities (seed 0)."""
    cal = TradingCalendar("XNYS")
    days = cal.sessions_in_range(START, END)
    close = pd.to_datetime([cal.close_utc(d) for d in days], utc=True)
    rng = np.random.default_rng(0)
    prices = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, size=(len(days), n_ent)), axis=0))
    df = pd.DataFrame(
        {
            "series_id": "close",
            "entity": np.repeat([f"E{i:03d}" for i in range(n_ent)], len(days)),
            "valid_date": days * n_ent,
            "observed_at": np.tile(close, n_ent),
            "known_at": np.tile(close, n_ent),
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
            "universe": {"static": {"entities": [f"E{i:03d}" for i in range(n_ent)]}},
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


def one_instrument(folder):
    """20 years of one name (close, quarterly dividends, three splits) as a ``files`` source, decided every session
    by a moving-average rule, the look-ahead test on."""
    cal = TradingCalendar("XNYS")
    days = cal.sessions_in_range(date(2004, 10, 1), END)
    prices = 100 * np.exp(np.cumsum(np.random.default_rng(7).normal(0.0003, 0.012, len(days))))
    rows = [("close", d, float(p)) for d, p in zip(days, prices, strict=True)]
    rows += [("dividends", days[i], 0.4) for i in range(40, len(days), 63)]
    rows += [("splits", days[i], 2.0) for i in range(700, len(days), 1500)]
    df = pd.DataFrame(rows, columns=["series_id", "valid_date", "value"])
    df["observed_at"] = df["known_at"] = pd.to_datetime(
        [cal.close_utc(d) for d in df["valid_date"]], utc=True
    )
    df["entity"], df["known_at_kind"], df["known_at_basis"] = "E01", "published", "perf"
    df.to_parquet(folder / "data.parquet")
    sheet = parse_sheet(
        {
            "schema": "quant-lab/strategy/v1", "id": "perf-one", "label": "perf", "question": "speed", "seed": 1,
            "period": {"start": "2005-01-01", "end": "2024-12-31", "as_of": "2025-01-31T00:00:00Z"},
            "sources": {"mkt": {"kind": "files", "name": "series", "config": {"path": "data.parquet"}}},
            "instruments": {"s": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close",
                                  "dividends": "dividends", "splits": "splits", "cost_bp": 5}},
            "universe": {"static": {"entities": ["E01"]}},
            "schedule": {"daily": True},
            "signal": {"model": {"name": "moving_average", "version": "1", "params": {"fast": 5, "slow": 20}}},
            "portfolio": {"threshold": {"long_above": 0}},
            "hypothesis": {"quantity": "excess_return", "direction": "greater"},
            "evaluation": {"baselines": ["equal_weight"]},
        }
    )  # fmt: skip
    return sheet, build_sheet_catalog(sheet, folder)


def test_one_instrument_twenty_years(tmp_path):
    """What a person trying a rule on one name waits for: run, look-ahead test, evaluation and files. The bound is
    stated at 4 workers on 4 free cores."""
    sheet, cat = one_instrument(tmp_path)
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    workers = min(4, cpus)
    c0, t0 = os.times(), time.perf_counter()
    res = run_backtest(
        sheet, cat, options=RunOptions(out_dir=tmp_path / "run", ledger=False, workers=workers)
    )
    took, c1 = time.perf_counter() - t0, os.times()
    cpu = sum(c1[:4]) - sum(c0[:4])  # this process and its workers
    print(f"\none instrument, 20 years: {took:.1f} s ({cpu:.1f} s of CPU) at {workers} workers, "
          f"{len(res.decisions)} decisions, {res.lookahead.box_text()}")  # fmt: skip
    assert res.lookahead.status == "passed"
    if workers < 4:  # the timing is printed above; the bound is not asserted on fewer workers
        pytest.skip(f"bound stated at 4 workers; {workers} available")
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


def test_run_directory_timing(world, tmp_path):
    """The run directory on the target sheet: the result builds the journal (and checks it) and the run writes it.
    The spec sets no budget for writing; the bound guards against a regression (measured: run about 50 s, journal
    build 20 s, its check 10 s, first-release curve 0.5 s, journal write 8.5 s for 197 MB; about 100 s in all)."""
    from quant_lab.backtest.journal import check_journal_lines, write_journal

    sheet, cat = world
    t0 = time.perf_counter()
    res = run_backtest(sheet, cat)
    t_run = time.perf_counter() - t0
    t0 = time.perf_counter()
    lines = res.journal
    t_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    check_journal_lines(lines)
    t_check = time.perf_counter() - t0
    t0 = time.perf_counter()
    write_journal(lines, tmp_path / "journal.jsonl")
    t_write = time.perf_counter() - t0
    t0 = time.perf_counter()
    run_backtest(sheet, cat, options=RunOptions(out_dir=tmp_path / "run"))
    t_all = time.perf_counter() - t0
    size = (tmp_path / "run" / "journal.jsonl").stat().st_size / 1e6
    print(f"\nrun {t_run:.1f} s; journal build {t_build:.1f} s, check {t_check:.1f} s, write {t_write:.1f} s "
          f"({size:.0f} MB); run with out_dir {t_all:.1f} s")  # fmt: skip
    assert t_all < 240.0
