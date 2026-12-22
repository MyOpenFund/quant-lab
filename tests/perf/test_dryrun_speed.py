"""Opt-in dry-run timing (QUANT_LAB_PERF=1) on the backtest perf world (20 years daily, 500 entities, weekly momentum,
quantile 5) with a members universe: 20 + 10 look-ahead cuts, the fast path, 200 relabelling draws of the
null-inputs leg (excess return, so every draw reruns), the journal check with data. Bound 25 minutes [OURS: about
9 of cuts and 6 of draws at 4 workers, plus the run and the check], stated at 4 workers;
``QUANT_LAB_PERF_WORKERS`` caps the workers on a shared machine (the time is printed, the bound not asserted)."""

from __future__ import annotations

import os
import time
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
import yaml
from test_engine_speed import make_world

from quant_lab.backtest import build_sheet_catalog, load_sheet
from quant_lab.backtest.dryrun import DRYRUN_EXTRA_CUTS_MAX, dry_run_sheet
from quant_lab.backtest.nulls import NULL_START_METHOD
from quant_lab.pit.calendar import TradingCalendar

pytestmark = pytest.mark.perf
TOGGLES = 40  # members changes, each at its own decision


def _files_world(folder):
    """The perf world as a Parquet file read by a ``files`` source, every name a member from the start and
    ``TOGGLES`` names leaving the members once, each the day before its own decision."""
    sheet, cat = make_world(500)
    df = cat.get("mkt").series("close").df.copy()
    rng = np.random.default_rng(3)
    first = df["valid_date"].min()
    entities = sorted(df["entity"].unique())
    cal = TradingCalendar("XNYS")
    tuesdays = [d for d in cal.sessions_in_range(sheet.period.start, sheet.period.end) if d.weekday() == 1]
    rows = []
    for e in entities:
        rows.append({"series_id": "members", "entity": e, "valid_date": first, "value": 1.0})
    for e, k in zip(rng.choice(entities, TOGGLES, replace=False), rng.choice(range(60, len(tuesdays)), TOGGLES,
                                                                         replace=False), strict=True):  # fmt: skip
        before = cal.sessions_in_range(tuesdays[k] - timedelta(days=10), tuesdays[k] - timedelta(days=1))[-1]
        rows.append({"series_id": "members", "entity": e, "valid_date": before, "value": 0.0})
    m = pd.DataFrame(rows)
    at = pd.to_datetime([cal.close_utc(d) for d in m["valid_date"]], utc=True)
    m["observed_at"] = m["known_at"] = at
    m["known_at_kind"], m["known_at_basis"] = "published", "perf"
    pd.concat([df, m[df.columns]], ignore_index=True).to_parquet(folder / "data.parquet")
    d = sheet.model_dump(mode="json", by_alias=True)
    d["sources"] = {"mkt": {"kind": "files", "name": "series", "config": {"path": "data.parquet"}}}
    d["universe"] = {"members": {"source": "mkt", "series_id": "members"}}
    d["hypothesis"] = {"quantity": "excess_return", "direction": "greater"}
    d["evaluation"] = {"lookahead_check": "off", "nulls": {"kind": "relabel"}}
    path = folder / "sheet.yaml"
    path.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    return path


def test_dryrun_target_sheet_budget(tmp_path):
    path = _files_world(tmp_path)
    sheet = load_sheet(path)
    cat = build_sheet_catalog(sheet, tmp_path)
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    workers = min(4, cpus, int(os.environ.get("QUANT_LAB_PERF_WORKERS", "4")))
    t0 = time.perf_counter()
    d = dry_run_sheet(sheet, cat, tmp_path / "dry", sheet_path=path, workers=workers)
    took = time.perf_counter() - t0
    la = d.legs["lookahead"]
    print(f"\ndry run: {took:.0f} s at {workers} workers ({NULL_START_METHOD}); per phase "
          + ", ".join(f"{k} {v:.0f} s" for k, v in d.timings.items())
          + f"; cuts {len(la['tested'])} ({la['extra_tested']} extra of {la['extra_available']}); verdict {d.verdict} "
          f"{list(d.failing)}")  # fmt: skip
    assert d.verdict == "clean", d.failing
    assert la["extra_tested"] == DRYRUN_EXTRA_CUTS_MAX and la["extra_available"] >= TOGGLES
    if workers < 4:  # the timing is printed above; the budget is not asserted on fewer workers
        pytest.skip(f"budget stated at 4 workers; {workers} used")
    assert took < 25 * 60
