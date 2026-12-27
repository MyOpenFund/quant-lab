"""The fast series paths equal the naive reference on random bitemporal tables."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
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
                    row(
                        "x",
                        e,
                        d,
                        draw(st.floats(-1e3, 1e3) | st.just(float("nan"))),
                        known=known,
                        observed=obs,
                    )
                )
    return rows


def instants():
    return st.integers(-2, 45).map(lambda k: BASE + timedelta(days=k, hours=2))


def raw_latest(rows, t) -> pd.DataFrame:
    """The latest version of each cell known at t, straight from the raw rows (no index involved)."""
    df = pd.DataFrame([r for r in rows if r["known_at"] <= t])
    if df.empty:
        return df
    return df.sort_values("known_at", kind="stable").groupby(["entity", "valid_date"], sort=False).tail(1)


def naive_pivot(df, entities=None, start=None, end=None) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            index=pd.Index([], dtype=object, name="valid_date"), columns=pd.Index([], name="entity")
        )
    if entities is not None:
        df = df[df["entity"].isin(entities)]
    if start is not None:
        df = df.loc[[d >= start for d in df["valid_date"]]]
    if end is not None:
        df = df.loc[[d <= end for d in df["valid_date"]]]
    if df.empty:
        return pd.DataFrame(
            index=pd.Index([], dtype=object, name="valid_date"), columns=pd.Index([], name="entity")
        )
    p = df.pivot(index="valid_date", columns="entity", values="value").sort_index()  # NaN latest values kept
    p = p.reindex(sorted(p.columns), axis=1).astype(float)
    p.index = pd.Index(list(p.index), dtype=object, name="valid_date")
    p.columns = pd.Index([str(c) for c in p.columns], name="entity")
    return p


def _filters(draw):
    ents = draw(st.none() | st.lists(st.sampled_from(ENTS), min_size=1, max_size=3, unique=True))
    start = draw(st.none() | st.sampled_from(DATES))
    end = draw(st.none() | st.sampled_from(DATES))
    return {"entities": ents, "start": start, "end": end}


@pytest.mark.slow
@settings(max_examples=200, deadline=None)
@given(tables(), st.lists(instants(), min_size=1, max_size=6), st.data())
def test_panel_equals_naive_pivot(rows, ts, data):
    cat = Catalog({"m": MemSeries(rows)})
    root = PointInTimeView(cat, BASE + timedelta(days=60))
    f = _filters(data.draw)
    for t in ts:  # one root view for the whole sequence, which goes backwards too
        got = root.at(t).panel("m", "x", **f)
        want = naive_pivot(raw_latest(rows, t), **f)
        assert results_equal(got, want), (t, f)


@pytest.mark.slow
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


@pytest.mark.slow
@settings(max_examples=200, deadline=None)
@given(tables(), st.data())
def test_series_since_equals_raw_filter_and_sort(rows, data):
    cat = Catalog({"m": MemSeries(rows)})
    knowns = sorted({r["known_at"] for r in rows})
    t = data.draw(st.sampled_from(knowns) | instants())  # often exactly a known_at
    after = data.draw(st.none() | st.sampled_from(knowns))
    got = PointInTimeView(cat, t).series_since("m", "x", after).df
    want = [r for r in rows if r["known_at"] <= t and (after is None or r["known_at"] > after)]
    want.sort(key=lambda r: (r["known_at"], r["valid_date"], r["entity"]))
    assert [(k, d, e) for k, d, e in zip(got.known_at, got.valid_date, got.entity, strict=True)] == [
        (r["known_at"], r["valid_date"], r["entity"]) for r in want
    ]
