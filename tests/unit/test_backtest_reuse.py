"""A name that prints again after reuse_after_sessions is a new instrument; shorter gaps reverse the delisting."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pytest

from backtest_world import World, close_at
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.backtest.instruments import FirstMark, InstrumentBook, MarkTracker, NewMark
from quant_lab.backtest.market import MarketReader
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView

CAL = TradingCalendar("XNYS")
START, END = date(2024, 1, 2), date(2024, 12, 31)
LAST = date(2024, 3, 1)  # A's last print before the gap
DAYS = CAL.sessions_in_range(START - timedelta(days=30), END)


def resume_day(between: int) -> date:
    """The session with ``between`` sessions strictly between it and ``LAST``."""
    return DAYS[DAYS.index(LAST) + between + 1]


def gap_world(between: int | None, *, resume_price: float = 50.0, late_old_row: bool = False) -> World:
    """A rises to ``LAST``, prints nothing for ``between`` sessions, then prints flat at ``resume_price`` (never
    again with ``between=None``); B is flat throughout, so a resumed A held flat earns nothing."""
    w = World(("A", "B"), start=START, end=END)
    back = resume_day(between) if between is not None else None
    for i, d in enumerate(DAYS):
        w.price("B", d, 100.0)
        if d <= LAST:
            w.price("A", d, 100.0 * 1.001**i)
        elif back is not None and d >= back:
            w.price("A", d, resume_price)
    if late_old_row and back is not None:
        later = DAYS[DAYS.index(back) + 3]
        w.price(
            "A", DAYS[DAYS.index(LAST) + 2], 99.0, known=close_at(later)
        )  # a row of the old life, typed late
    return w


def sheet(w: World, **delisting):
    over = (
        {"universe": {"static": {"entities": list(w.entities)}, "delisting": delisting}} if delisting else {}
    )
    return w.sheet(
        signal={"model": {"name": "constant", "version": "1", "params": {}}},
        portfolio={"score": {}, "long_only": True},
        schedule={"weekly": "tue"},
        evaluation={"lookahead_check": "off"},
        **over,
    )


def run_quiet(w: World, **delisting):
    return run_backtest(
        sheet(w, **delisting), w.catalog(), options=RunOptions(lookahead=False, statistic=False)
    )


def disclosure(res, code):
    return {d.code: d for d in res.disclosures}.get(code)


def test_a_reused_ticker_books_no_gain():
    """At 7beb545 the resumed price (50 against about 106) was booked as the delisted holding's reversal."""
    reused = run_quiet(gap_world(80))
    never = run_quiet(gap_world(None))
    np.testing.assert_allclose(reused.equity["attribution"].to_numpy(), never.equity["attribution"].to_numpy(),
                               rtol=0, atol=1e-12)  # fmt: skip
    d = disclosure(reused, "prices_resumed_as_new")
    assert d is not None and d.count == 1 and "A" in d.message
    assert disclosure(reused, "delisting_reversed") is None and reused.counters.get("reversals", 0) == 0


@pytest.mark.parametrize(("between", "new"), [(59, False), (60, True)])
def test_reuse_boundary(between, new):
    r = run_quiet(gap_world(between))
    got = (r.counters.get("prices_resumed_as_new", 0), r.counters.get("reversals", 0))
    assert got == ((1, 0) if new else (0, 1))


def test_the_bound_is_the_sheet_parameter():
    r = run_quiet(gap_world(30), reuse_after_sessions=30)
    assert r.counters.get("prices_resumed_as_new", 0) == 1


def test_a_resume_within_the_bound_reverses_and_discloses():
    r = run_quiet(gap_world(10, resume_price=106.0))
    d = disclosure(r, "delisting_reversed")
    assert d is not None and d.count == 1 and "booked back" in d.message
    assert r.counters["reversals"] == 1


def test_a_late_row_of_the_old_life_is_counted_not_booked():
    r = run_quiet(gap_world(70, late_old_row=True))
    assert r.counters["late_after_reuse"] == 1


def _tracker_events(w: World):
    s = sheet(w)
    book = InstrumentBook.from_sheet(s)
    return MarkTracker(book).advance(PointInTimeView(w.catalog(), close_at(END)), None, until=END)


def test_the_tracker_restarts_with_a_first_mark():
    a = [e for e in _tracker_events(gap_world(60)) if e.entity == "A"]
    back = resume_day(60)
    assert [type(e).__name__ for e in a if e.session == back] == ["FirstMark"]
    a = [e for e in _tracker_events(gap_world(59)) if e.entity == "A"]
    assert [type(e).__name__ for e in a if e.session == resume_day(59)] == ["NewMark"]


def _market(w: World, at: date, n: int):
    s = sheet(w)
    book = InstrumentBook.from_sheet(s)
    view = PointInTimeView(w.catalog(), close_at(at))
    return MarketReader(view, book, book.calendar).total_return(["A"], n)["A"]


def test_models_see_no_growth_across_a_reuse_gap():
    for between, fresh in ((70, True), (10, False)):
        back = resume_day(between)
        at = DAYS[DAYS.index(back) + 5]
        tr = _market(gap_world(between), at, between + 12)
        r = tr / tr.shift(1)
        if fresh:
            assert math.isnan(r.loc[back]) and tr.loc[back] == pytest.approx(1.0)
            assert tr.loc[:LAST].isna().all()  # the old life is another instrument
            assert r.loc[back:].iloc[1:].notna().all()
        else:
            assert r.loc[back] == pytest.approx(50.0 / (100.0 * 1.001 ** DAYS.index(LAST)))


def test_models_and_the_tracker_agree_after_a_reuse():
    w = gap_world(70, resume_price=50.0)
    for i, d in enumerate(DAYS):  # the new life moves
        if d > resume_day(70):
            w.rows = [r for r in w.rows if not (r["entity"] == "A" and r["valid_date"] == d)]
            w.price("A", d, 50.0 * 1.002 ** (i - DAYS.index(resume_day(70))))
    at = DAYS[DAYS.index(resume_day(70)) + 10]
    tr = _market(w, at, 90)
    market = (tr / tr.shift(1)).dropna()
    tracked = {e.session: e.growth for e in _tracker_events(w) if e.entity == "A" and isinstance(e, NewMark)}
    first = [e.session for e in _tracker_events(w) if e.entity == "A" and isinstance(e, FirstMark)]
    assert first[-1] == resume_day(70) and resume_day(70) not in market.index
    for s, g in market.items():
        assert g == pytest.approx(tracked[s], rel=1e-12)


def test_reuse_world_journal_checks_with_data(tmp_path):
    from test_backtest_reference import constant, run_sheet, write_run_dir

    from quant_lab.backtest.journal import check_journal

    path = constant(gap_world(80), tmp_path / "data")
    res = run_sheet(path)
    assert res.counters.get("prices_resumed_as_new") == 1
    c = check_journal(write_run_dir(tmp_path / "run", res, path), sheet_path=path, with_data=True)
    assert c.ok, {k: v for k, v in c.checks.items() if not v.ok}
