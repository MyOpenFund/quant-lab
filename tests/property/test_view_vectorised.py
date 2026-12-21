"""The fast series paths equal the naive reference on random bitemporal tables (plan 2b-1, Task 1)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from backtest_world import MemSeries, row
from quant_lab.pit.invariance import assert_truncation_invariant, results_equal
from quant_lab.pit.view import PointInTimeView
from quant_lab.sources.registry import Catalog

BASE = datetime(2024, 1, 2, 21, 0, tzinfo=UTC)
DATES = [date(2024, 1, 2) + timedelta(days=i) for i in range(10)]
ENTS = ["A", "B", "C", "D"]


@st.composite
def tables(draw):
    """<= 4 entities, <= 10 dates, <= 3 versions per cell, distinct known_at per cell."""
    rows = []
    for e in draw(st.lists(st.sampled_from(ENTS), min_size=1, max_size=4, unique=True)):
        for d in draw(st.lists(st.sampled_from(DATES), min_size=1, max_size=10, unique=True)):
            offsets = draw(st.lists(st.integers(0, 40), min_size=1, max_size=3, unique=True))
            for k in sorted(offsets):
                known = BASE + timedelta(days=k, hours=draw(st.integers(0, 3)))
                obs = known - timedelta(hours=1)
                rows.append(
                    row("x", e, d, draw(st.floats(-1e3, 1e3, allow_nan=False)), known=known, observed=obs)
                )
    return rows


def instants():
    return st.integers(-2, 45).map(lambda k: BASE + timedelta(days=k, hours=2))


def naive_pivot(frame, entities=None, start=None, end=None) -> pd.DataFrame:
    df = frame.df
    if entities is not None:
        df = df[df["entity"].isin(entities)]
    if start is not None:
        df = df[[d >= start for d in df["valid_date"]]]
    if end is not None:
        df = df[[d <= end for d in df["valid_date"]]]
    if df.empty:
        return pd.DataFrame(
            index=pd.Index([], dtype=object, name="valid_date"), columns=pd.Index([], name="entity")
        )
    p = df.pivot(index="valid_date", columns="entity", values="value").sort_index()
    p = p.reindex(sorted(p.columns), axis=1).astype(float)
    p.index = pd.Index(list(p.index), dtype=object, name="valid_date")
    p.columns = pd.Index([str(c) for c in p.columns], name="entity")
    return p


def _filters(draw):
    ents = draw(st.none() | st.lists(st.sampled_from(ENTS), min_size=1, max_size=3, unique=True))
    start = draw(st.none() | st.sampled_from(DATES))
    return {"entities": ents, "start": start}


@settings(max_examples=200, deadline=None)
@given(tables(), st.lists(instants(), min_size=1, max_size=6), st.data())
def test_panel_equals_naive_pivot(rows, ts, data):
    cat = Catalog({"m": MemSeries(rows)})
    root = PointInTimeView(cat, BASE + timedelta(days=60))
    f = _filters(data.draw)
    for t in ts:  # one root view for the whole sequence, which goes backwards too
        got = root.at(t).panel("m", "x", **f)
        want = naive_pivot(root.at(t).series("m", "x").asof(t), **f)
        assert results_equal(got, want), (t, f)


@settings(max_examples=100, deadline=None)
@given(tables(), instants(), st.integers(0, 2**31))
def test_panel_and_series_since_are_truncation_invariant(rows, t, seed):
    cat = Catalog({"m": MemSeries(rows)})
    assert_truncation_invariant(
        lambda v: (v.panel("m", "x"), v.series_since("m", "x", None).df),
        cat,
        t,
        rng=np.random.default_rng(seed),
    )
