"""The market reader: print-to-print growth in the mark conventions, window edge, calendar bounds (Task 8)."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from backtest_world import World, close_at
from quant_lab.backtest.instruments import InstrumentBook, MarkTracker, NewMark, SegmentDelta
from quant_lab.backtest.market import MarketReader
from quant_lab.backtest.models import InputServices, build_model, make_context
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView

CAL = TradingCalendar("XNYS")
DAYS = CAL.sessions_in_range(date(2023, 1, 3), date(2023, 12, 29))

PRICE = {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "dividends": "dividends",
         "splits": "splits"}  # fmt: skip


def reader(world: World, t: datetime, kinds=None) -> tuple[MarketReader, InstrumentBook, PointInTimeView]:
    book = InstrumentBook.from_sheet(world.sheet(kinds=kinds) if kinds else world.sheet())
    view = PointInTimeView(world.catalog(), t)
    return MarketReader(view, book, book.calendar), book, view


def score(world: World, t: datetime, name: str, params: dict, universe=("A",)) -> float:
    book = InstrumentBook.from_sheet(world.sheet())
    ctx = make_context(PointInTimeView(world.catalog(), t), t, universe, book, np.random.default_rng(0),
                       InputServices())  # fmt: skip
    return build_model(name, "1", params).predict(ctx).scores["A"]


def test_split_on_a_no_print_session_is_flat():
    w = World(("A",))
    for i, d in enumerate(DAYS[:12]):
        if i != 5:  # no print on the ex-date
            w.price("A", d, 100 if i < 5 else 50)
    w.split("A", DAYS[5], 2.0, known=close_at(DAYS[1]))
    for at in (5, 6, 11):
        tr = reader(w, close_at(DAYS[at]))[0].total_return(["A"], 8)
        assert tr["A"].dropna().tolist() == pytest.approx([1.0] * len(tr["A"].dropna()))
    assert score(w, close_at(DAYS[5]), "momentum", {"lookback": 5, "skip": 0}) == pytest.approx(0.0)
    assert score(w, close_at(DAYS[6]), "moving_average", {"fast": 2, "slow": 6}) == pytest.approx(0.0)


def test_close_known_after_the_close_with_a_split_announced_earlier():
    w = World(("A",))
    for i, d in enumerate(DAYS[:8]):
        late = close_at(d) + timedelta(minutes=15)
        w.price("A", d, 100 if i < 5 else 50, known=late, observed=close_at(d))
    w.split("A", DAYS[5], 2.0, known=close_at(DAYS[2]))
    at = close_at(DAYS[5])  # the ex-date decision: the split is known, the ex-date close not yet
    tr = reader(w, at)[0].total_return(["A"], 4)
    assert tr.index[-1] == DAYS[5]
    assert tr["A"].iloc[-1] == tr["A"].iloc[-2]  # carried, no jump
    assert score(w, at, "momentum", {"lookback": 4, "skip": 0}) == pytest.approx(0.0)
    later = close_at(DAYS[5]) + timedelta(minutes=20)  # the close is known: still flat through the split
    assert score(w, later, "momentum", {"lookback": 4, "skip": 0}) == pytest.approx(0.0)


@pytest.mark.parametrize("basis", ["post_split", "pre_split"])
def test_dividend_in_a_gap_equals_the_mark_growth(basis):
    w = World(("A",))
    for d in DAYS[:4]:
        w.price("A", d, 100.0)
    w.dividend("A", DAYS[4], 2.0, known=close_at(DAYS[0])).split("A", DAYS[4], 2.0, known=close_at(DAYS[0]))
    w.dividend("A", DAYS[5], 0.5, known=close_at(DAYS[0]))
    w.price("A", DAYS[6], 49.0)  # gap on DAYS[4] and DAYS[5]
    kinds = {"stock": {**PRICE, "dividend_basis": basis}}
    t = close_at(DAYS[6])
    mr, book, view = reader(w, t, kinds)
    tr = mr.total_return(["A"], 5)["A"]
    marks = [
        e for e in MarkTracker(book).advance(view, None) if isinstance(e, NewMark) and e.session == DAYS[6]
    ]
    assert len(marks) == 1
    assert tr.loc[DAYS[6]] / tr.loc[DAYS[3]] == pytest.approx(marks[0].growth, rel=1e-12)
    assert tr.loc[DAYS[4]] == tr.loc[DAYS[5]] == tr.loc[DAYS[3]]  # the gap carries the close


def test_index_and_return_classes_go_print_to_print():
    w = World(("I", "R"))
    for i, d in enumerate(DAYS[:6]):
        if i != 3:
            w.level("I", d, 100.0 + i).ret("R", d, 0.01 * i)
    kinds = {
        "idx": {"kind": "index", "source": "mkt", "currency": "USD", "level": "level", "entities": ["I"]},
        "ret": {
            "kind": "return",
            "source": "mkt",
            "currency": "USD",
            "returns": "returns",
            "entities": ["R"],
        },
    }
    tr = reader(w, close_at(DAYS[5]), kinds)[0].total_return(["I", "R"], 5)
    assert tr["I"].tolist() == pytest.approx([101 / 100, 102 / 100, 102 / 100, 104 / 100, 105 / 100])
    r = [1.0, 1.01, 1.01 * 1.02, 1.01 * 1.02, 1.01 * 1.02 * 1.04, 1.01 * 1.02 * 1.04 * 1.05]
    assert tr["R"].tolist() == pytest.approx(r[1:])


@pytest.mark.parametrize("lookback", [17, 18, 19])
def test_gap_at_the_window_base_keeps_the_carried_close(lookback):
    w = World(("A",))
    gap = {10, 11, 12}
    for i, d in enumerate(DAYS[:31]):
        if i not in gap:
            w.price("A", d, 100.0 + i)
    base = 30 - lookback  # 13 (printed), 12 and 11 (in the gap: carried from DAYS[9])
    carried = 100.0 + (base if base not in gap else 9)
    got = score(w, close_at(DAYS[30]), "momentum", {"lookback": lookback, "skip": 0})
    assert got == pytest.approx(130.0 / carried - 1)


def test_base_margin_is_a_documented_constant():
    from quant_lab.backtest import market

    assert isinstance(market.BASE_MARGIN_SESSIONS, int) and market.BASE_MARGIN_SESSIONS >= 1
    assert "BASE_MARGIN_SESSIONS" in market.__doc__


def test_dates_before_the_calendar_start_are_clamped():
    first = CAL.sessions_in_range(date(1980, 1, 2), date(1980, 1, 31))
    w = World(("A",), start=first[0], end=first[-1])
    for i, d in enumerate(first[:10]):
        w.price("A", d, 10.0 + i)
    tr = reader(w, close_at(first[9]))[0].total_return(["A"], 300)
    assert tr.index[0] == first[0] and tr.index[-1] == first[9]
    assert tr["A"].iloc[-1] / tr["A"].iloc[0] == pytest.approx(19 / 10)
    early = reader(w, datetime(1979, 6, 1, tzinfo=UTC))[0].total_return(["A"], 5)
    assert early.empty and list(early.columns) == ["A"]
    assert math.isnan(score(w, close_at(first[3]), "momentum", {"lookback": 252, "skip": 21}))


def test_total_return_equals_the_mark_chain_on_a_random_world():
    rng = np.random.default_rng(11)
    w = World(("A", "B", "C"))
    for e in w.entities:
        for i, d in enumerate(DAYS[:80]):
            if rng.random() < 0.8 or i == 0:
                w.price(e, d, 50 * float(np.exp(rng.normal(0, 0.05))))
            if rng.random() < 0.05:
                w.split(e, d, float(rng.choice([2.0, 0.5, 3.0])), known=close_at(DAYS[0]))
            if rng.random() < 0.08:
                w.dividend(e, d, float(rng.uniform(0.1, 1.0)), known=close_at(DAYS[0]))
    t = close_at(DAYS[79])
    mr, book, view = reader(w, t)
    tr = mr.total_return(list(w.entities), 50)
    level = {e: {} for e in w.entities}
    for ev in MarkTracker(book).advance(view, None):
        if isinstance(ev, NewMark):
            prev = level[ev.entity][ev.prev_session]
            level[ev.entity][ev.session] = prev * ev.growth
        elif type(ev).__name__ == "FirstMark":
            level[ev.entity][ev.session] = 1.0
    for e in w.entities:
        marks = sorted(level[e])
        carried = [level[e][max(m for m in marks if m <= s)] for s in tr.index]
        np.testing.assert_allclose(
            tr[e].to_numpy() / tr[e].iloc[0], np.array(carried) / carried[0], rtol=1e-12
        )


def test_an_unassigned_entity_admitted_by_two_classes_is_refused():
    w = World(("A",))
    for d in DAYS[:10]:
        w.price("A", d, 100.0)
    kinds = {"one": PRICE, "two": dict(PRICE)}
    r, book, _ = reader(w, close_at(DAYS[9]), kinds=kinds)
    assert book.class_of("A") is None
    from quant_lab.errors import QuantLabError

    with pytest.raises(QuantLabError, match="ambiguous_class"):
        r.total_return(["A"], 5)
    one = reader(
        w, close_at(DAYS[9]), kinds={"one": {**PRICE, "entities": ["A"]}, "two": {**PRICE, "entities": ["B"]}}
    )
    assert one[0].total_return(["A"], 5)["A"].iloc[-1] == pytest.approx(1.0)


def test_an_unassigned_name_takes_the_class_whose_series_it_has():
    """Two unrestricted classes on different series (closes and levels): a name with no mark yet takes the class
    whose price series has a visible row for it; none gives NaN."""
    w = World(("A", "B"))
    for d in DAYS[:30]:
        w.price("A", d, 100.0 + d.day % 5).level("B", d, 50.0 + d.day % 3)
    kinds = {"stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close"},
             "idx": {"kind": "index", "source": "mkt", "currency": "USD", "level": "level"}}  # fmt: skip
    r, _, _ = reader(w, close_at(DAYS[29]), kinds=kinds)
    tr = r.total_return(["A", "B", "Z"], 5)
    assert np.isfinite(tr[["A", "B"]].to_numpy()).all() and tr["Z"].isna().all()
    assert tr["B"].iloc[-1] == pytest.approx((50.0 + DAYS[29].day % 3) / (50.0 + DAYS[24].day % 3))


SAT = date(2024, 3, 16)
MON = date(2024, 3, 18)


def _split_world(day: date, *, dividend: bool = False) -> World:
    w = World(("A",))
    for i, d in enumerate(TradingCalendar("XNYS").sessions_in_range(date(2024, 2, 1), date(2024, 3, 28))):
        w.price("A", d, (100.0 + i) / (2.0 if d >= MON else 1.0))
    w.split("A", day, 2.0, known=close_at(date(2024, 2, 1)))
    if dividend:
        w.dividend(
            "A", date(2024, 3, 9), 1.5, known=close_at(date(2024, 2, 1))
        )  # a Saturday, moves to 11 March
    return w


@pytest.mark.parametrize("dividend", [False, True])
def test_models_see_the_moved_action_as_the_tracker_books_it(dividend):
    """``MarketReader`` and the mark tracker move an action on a non-session to the same session."""
    t = close_at(date(2024, 3, 28))
    sat = _split_world(SAT, dividend=dividend)
    tr = reader(sat, t, kinds={"stock": PRICE})[0].total_return(["A"], 20)["A"]
    market = (tr / tr.shift(1)).dropna()
    book = InstrumentBook.from_sheet(sat.sheet(kinds={"stock": PRICE}))
    tracker = {e.session: e.growth for e in MarkTracker(book).advance(PointInTimeView(sat.catalog(), t), None)
               if isinstance(e, NewMark)}  # fmt: skip
    for s, g in market.items():
        assert g == pytest.approx(tracker[s], rel=1e-12), s
    i = TradingCalendar("XNYS").sessions_in_range(date(2024, 2, 1), MON).index(MON)
    assert market[MON] == pytest.approx(tracker[MON]) and tracker[MON] == pytest.approx(
        (100.0 + i) / (99.0 + i)
    )
    mon = reader(_split_world(MON, dividend=dividend), t, kinds={"stock": PRICE})[0].total_return(["A"], 20)[
        "A"
    ]
    np.testing.assert_allclose(tr.to_numpy(), mon.to_numpy(), rtol=1e-14)


def test_a_withdrawn_crossing_split_reads_as_the_tracker_books_it():
    """Dividend 1.0 on Saturday, split 2.0 on Monday, the split withdrawn later: at a view before the withdrawal
    the models read the growth the tracker books (the dividend before the split, own dates)."""
    w = World(("A",))
    days = TradingCalendar("XNYS").sessions_in_range(date(2024, 3, 4), date(2024, 3, 28))
    for i, d in enumerate(days):
        w.price("A", d, 100.0 + i)
    w.dividend("A", SAT, 1.0, known=close_at(date(2024, 3, 4)))
    w.split("A", MON, 2.0, known=close_at(date(2024, 3, 4)))
    w.split("A", MON, 1.0, known=close_at(date(2024, 3, 25)))  # withdrawn
    for t in (close_at(date(2024, 3, 20)), close_at(date(2024, 3, 28))):
        tr = reader(w, t, kinds={"stock": PRICE})[0].total_return(["A"], 12)["A"]
        market = (tr / tr.shift(1)).dropna()
        book = InstrumentBook.from_sheet(w.sheet(kinds={"stock": PRICE}))
        tracker = {}
        for e in MarkTracker(book).advance(PointInTimeView(w.catalog(), t), None):
            if isinstance(e, NewMark):
                tracker[e.session] = e.growth
            elif isinstance(e, SegmentDelta):  # the withdrawal, booked on the segment that held the split
                tracker[e.end_session] += e.delta
        for s, g in market.items():
            assert g == pytest.approx(tracker[s], rel=1e-12), (t, s)
        assert tracker[MON] == pytest.approx(
            (110.0 + 1.0) / 109.0 if t.day == 28 else (2 * 110.0 + 1.0) / 109.0
        )


def test_total_return_printed_marks_the_sessions_with_a_price():
    w = World(("A", "B"))
    for i, d in enumerate(DAYS[:10]):
        if i != 6:
            w.price("A", d, 100.0 + i)
        if i >= 7:
            w.price("B", d, 50.0)
    r, _, _ = reader(w, close_at(DAYS[9]))
    level, printed = r.total_return_printed(["B", "A", "Z"], 5)
    assert level.equals(r.total_return(["B", "A", "Z"], 5))
    assert printed.dtype == bool and printed.shape == level.shape
    assert printed[:, 0].tolist() == [False, False, True, True, True]
    assert printed[:, 1].tolist() == [True, False, True, True, True]
    assert not printed[:, 2].any()
    assert level["A"].iloc[1] == level["A"].iloc[0]  # carried, which the mask tells from a price
