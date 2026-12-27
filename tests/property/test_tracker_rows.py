"""The tracker's rows read from the series index equal those of the pandas reader it replaced (kept here), on random
tables with late and corrected prints: same rows, same order, same events, same access log, same refusals."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from backtest_world import MemSeries, row
from quant_lab.backtest.instruments import _ACTION_ROLES, InstrumentBook, MarkTracker
from quant_lab.backtest.sheet import PriceClass
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView
from quant_lab.sources.registry import Catalog

# two weeks with a weekend and a holiday (2024-01-15): some rows are not dated on a session
DATES = [date(2024, 1, 5) + timedelta(days=i) for i in range(14)]
CAL = TradingCalendar("XNYS")
SESSIONS = CAL.sessions_in_range(DATES[0], DATES[-1])
BASE = datetime(2024, 1, 5, 21, 0, tzinfo=UTC)
END = BASE + timedelta(days=60)
ENTS = ["A", "B", "C"]
SERIES = ("close", "dividends", "splits")


def old_rows(book, view, after, until):
    """The rows of ``MarkTracker.advance`` as read with pandas before the index served them."""
    rows = []
    for s in book.series:
        df = view.series_since(s.source, s.series_id, after).df
        if df.empty:
            continue
        spec = book.classes[s.cls]
        if spec.entities is not None:
            df = df[df["entity"].isin(spec.entities)]
        if until is not None and len(df):
            df = df[(df["valid_date"] <= until).to_numpy(dtype=bool)]
        if s.role not in _ACTION_ROLES and spec.non_session_rows == "drop" and len(df):
            df = df[book._session_mask(df["valid_date"])]
        rank = 0 if s.role in _ACTION_ROLES else 1
        for e, d, v, k, o in zip(df["entity"], df["valid_date"], df["value"], df["known_at"], df["observed_at"],
                                 strict=True):  # fmt: skip
            rows.append((k.to_pydatetime(), rank, d, e, s, float(v), o.to_pydatetime()))
    rows.sort(key=lambda r: (r[0], r[1], r[2], r[3], r[4].role))
    return rows


@st.composite
def tables(draw):
    """Up to 3 versions of each value, first printed on time or late, sub-second clocks included."""
    rows = []
    for sid, values in (
        ("close", st.floats(1.0, 500.0)),
        ("dividends", st.sampled_from([0.0, 0.25, 1.5])),
        ("splits", st.sampled_from([0.5, 2.0, 3.0])),
    ):
        most = 14 if sid == "close" else 3
        for e in ENTS:
            days = draw(
                st.lists(st.sampled_from(DATES if sid == "close" else SESSIONS), max_size=most, unique=True)
            )
            for d in days:
                for k in draw(st.lists(st.integers(0, 12), min_size=1, max_size=3, unique=True)):
                    known = datetime(d.year, d.month, d.day, 21, tzinfo=UTC) + timedelta(
                        days=k, microseconds=draw(st.sampled_from([0, 0, 1, 999_999]))
                    )
                    seen = known - timedelta(seconds=draw(st.integers(0, 3)))
                    rows.append(row(sid, e, d, draw(values), known=known, observed=seen))
    return rows


def _book(entities, drop) -> InstrumentBook:
    spec = PriceClass(
        kind="price", source="m", currency="USD", close="close", dividends="dividends", splits="splits",
        entities=entities, non_session_rows="drop" if drop else "refuse",
    )  # fmt: skip
    return InstrumentBook({"s": spec}, "XNYS")


@settings(max_examples=200, deadline=None)
@given(
    tables(),
    st.lists(st.integers(0, 26), min_size=1, max_size=8, unique=True),
    st.none() | st.lists(st.sampled_from(ENTS), min_size=1, max_size=2, unique=True),
    st.booleans(),
    st.none() | st.sampled_from(SESSIONS),
)
def test_rows_equal_the_pandas_reader(rows, steps, entities, drop, until):
    book = _book(entities, drop)
    cat = Catalog({"m": MemSeries(rows)})
    old_root, new_root = PointInTimeView(cat, END), PointInTimeView(cat, END)
    after = None
    for k in sorted(steps):
        at = BASE + timedelta(days=k, microseconds=1 if k % 3 == 0 else 0)
        old, new = old_root.at(at), new_root.at(at)
        want = old_rows(book, old, after, until)
        got = MarkTracker(book)._rows(new, after, until)
        assert got == want
        assert [[type(x) for x in r] for r in got] == [[type(x) for x in r] for r in want]
        assert [(r[0].tzinfo, r[6].tzinfo) for r in got] == [(r[0].tzinfo, r[6].tzinfo) for r in want]
        assert new.access_log == old.access_log
        after = at


@settings(max_examples=100, deadline=None)
@given(tables(), st.lists(st.integers(0, 26), min_size=1, max_size=8, unique=True))
def test_events_equal_through_a_wrapped_view(rows, steps):
    """A view that wraps another is read through its own ``series_since``, so what it changes reaches the tracker:
    a wrapper that changes nothing gives the same events."""

    class Wrapped:
        def __init__(self, view):
            self._v = view
            self.calls = 0

        def __getattr__(self, name):
            return getattr(self._v, name)

        def series_since(self, *args):
            self.calls += 1
            return self._v.series_since(*args)

    root = PointInTimeView(Catalog({"m": MemSeries(rows)}), END)
    direct, wrapped = MarkTracker(_book(None, True)), MarkTracker(_book(None, True))
    after = None
    for k in sorted(steps):
        at = BASE + timedelta(days=k)
        view = Wrapped(root.at(at))
        assert direct.advance(root.at(at), after) == wrapped.advance(view, after)
        assert view.calls == len(SERIES)
        after = at
    assert direct.counts == wrapped.counts


def test_refusals_are_those_of_series_since():
    cat = Catalog({"m": MemSeries([], system_knowledge={"x": "latest"})})
    view = PointInTimeView(cat, END)
    for call in (view.series_since, view.rows_since):
        with pytest.raises(QuantLabError) as e:
            call("m", "x", None)
        assert e.value.code == "system_knowledge_stream"
        with pytest.raises(QuantLabError) as e:
            call("m", "y", datetime(2024, 1, 5))
        assert e.value.code == "naive_datetime"
    assert view.rows_since("m", "unknown", None) == []
    assert view.access_log[-1].args == ("m", "unknown", None) and view.access_log[-1].n_items == 0
