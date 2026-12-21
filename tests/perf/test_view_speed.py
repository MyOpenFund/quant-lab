"""Opt-in timings of the fast series paths (QUANT_LAB_PERF=1)."""

from __future__ import annotations

import statistics
import time
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from quant_lab.data.series import SeriesFrame
from quant_lab.pit.view import PointInTimeView
from quant_lab.sources.registry import Catalog

pytestmark = pytest.mark.perf


class _Frame:
    licence = "synthetic"

    def __init__(self, frame: SeriesFrame):
        self.name, self._f = "m", frame

    def fingerprint(self):
        return []

    def series_ids(self):
        return ["x"]

    def series(self, sid):
        return self._f

    def table_roles(self):
        return {}

    def system_knowledge_reasons(self):
        return {}


def _frame(n_entities: int, n_sessions: int) -> SeriesFrame:
    start = date(2005, 1, 3)
    dates = [start + timedelta(days=i) for i in range(n_sessions)]
    rng = np.random.default_rng(0)
    known = pd.to_datetime([datetime(d.year, d.month, d.day, 21, tzinfo=UTC) for d in dates], utc=True)
    df = pd.DataFrame(
        {
            "series_id": "x",
            "entity": np.repeat([f"E{i}" for i in range(n_entities)], n_sessions),
            "valid_date": dates * n_entities,
            "observed_at": np.tile(known, n_entities),
            "known_at": np.tile(known, n_entities),
            "known_at_kind": "published",
            "known_at_basis": "perf",
            "value": rng.normal(size=n_entities * n_sessions),
        }
    )
    return SeriesFrame.from_frame(df)


def test_series_200k_rows():
    frame = _frame(40, 5000)
    cat = Catalog({"m": _Frame(frame)})
    root = PointInTimeView(cat, datetime(2030, 1, 1, tzinfo=UTC))
    root.series("m", "x")  # builds the index
    times = []
    for k in range(10):
        t0 = time.perf_counter()
        root.at(datetime(2010, 1, 1, tzinfo=UTC) + timedelta(days=100 * k)).series("m", "x")
        times.append(time.perf_counter() - t0)
    print(f"\nseries() on 200,000 rows: median {statistics.median(times):.3f} s")
    assert statistics.median(times) < 0.15


def test_panel_1040_increasing_instants():
    frame = _frame(500, 5000)  # 2.5 M rows
    cat = Catalog({"m": _Frame(frame)})
    root = PointInTimeView(cat, datetime(2030, 1, 1, tzinfo=UTC))
    t0 = time.perf_counter()
    start = datetime(2005, 1, 3, 22, tzinfo=UTC)
    for k in range(1040):
        root.at(start + timedelta(days=4 * k + 1)).panel(
            "m", "x", start=date(2005, 1, 3) + timedelta(days=4 * k - 300)
        )
    total = time.perf_counter() - t0
    print(f"\n1,040 panel reads over 2.5 M rows: {total:.1f} s")
    assert total < 10
