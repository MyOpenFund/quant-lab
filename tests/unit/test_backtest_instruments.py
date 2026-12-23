"""Instruments, input refusals and the mark tracker."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

import numpy as np
import pytest

from backtest_world import NY, World, close_at
from quant_lab.backtest.instruments import InstrumentBook, MarkCorrection, MarkTracker
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.invariance import assert_truncation_invariant
from quant_lab.pit.view import PointInTimeView

D = [
    date(2024, 1, 2),
    date(2024, 1, 3),
    date(2024, 1, 4),
    date(2024, 1, 5),
    date(2024, 1, 8),
    date(2024, 1, 9),
]
END = close_at(date(2024, 12, 31))
PRICE_ONLY = {"stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "dividends": "dividends",
                        "splits": "splits"}}  # fmt: skip


def run(world: World, *, kinds=None, as_of=END, **cls):
    k = kinds or {"stock": {**PRICE_ONLY["stock"], **cls}}
    sheet = world.sheet(kinds=k)
    book = InstrumentBook.from_sheet(sheet)
    view = PointInTimeView(world.catalog(), as_of)
    return book, MarkTracker(book), view


def events(world: World, **kw):
    _book, tr, view = run(world, **kw)
    return tr.advance(view, None)


def kinds(evs):
    return [type(e).__name__ for e in evs]


def test_growth_one_session_split_and_dividend():  # raw(m)=100, raw(s')=52, split 2 and dividend 1 ex s'
    w = World(("A",)).price("A", D[0], 100).price("A", D[1], 52).split("A", D[1], 2).dividend("A", D[1], 1)
    assert events(w)[-1].growth == pytest.approx((52 * 2 + 1 * 2) / 100)
    assert events(w, dividend_basis="pre_split")[-1].growth == pytest.approx((52 * 2 + 1) / 100)


def test_gap_over_ex_date_reinvests_at_next_mark():  # m=100, s'=110 two sessions later, dividend 2 between
    w = World(("A",)).price("A", D[0], 100).dividend("A", D[1], 2).price("A", D[2], 110)
    assert events(w)[-1].growth == pytest.approx(1.12)


def test_late_print_for_older_session_counted_not_booked():
    w = World(("A",)).price("A", D[0], 100).price("A", D[2], 101).price("A", D[1], 99, known=close_at(D[3]))
    evs = events(w)
    assert kinds(evs) == ["FirstMark", "NewMark", "LatePrint"]


def test_correction_of_current_mark():
    k = close_at(D[2])
    w = World(("A",)).price("A", D[0], 100).price("A", D[1], 100).price("A", D[1], 101, known=k)
    assert events(w)[-1] == MarkCorrection(entity="A", known_at=k, session=D[1], ratio=pytest.approx(1.01))


def test_correction_of_older_session_needs_no_entry():
    w = (
        World(("A",))
        .price("A", D[0], 100)
        .price("A", D[1], 102)
        .price("A", D[0], 101, known=close_at(D[2]) - timedelta(minutes=1))
    )
    w.price("A", D[2], 103)
    evs = events(w)
    assert kinds(evs)[-2:] == ["OlderCorrection", "NewMark"] and evs[-1].growth == pytest.approx(103 / 102)


def test_corporate_action_known_after_ex_date():  # dividend 1 ex D[1] in (D[0], D[2]], raw(D[0]) = 100
    w = World(("A",)).price("A", D[0], 100).price("A", D[2], 100).dividend("A", D[1], 1, known=close_at(D[3]))
    ev = events(w)[-1]
    assert (ev.start_session, ev.end_session, ev.session, ev.delta, ev.cause) == (
        D[0],
        D[2],
        D[1],
        pytest.approx(0.01),
        "late_action",
    )
    w2 = World(("A",)).price("A", D[0], 100).price("A", D[2], 50).split("A", D[1], 2, known=close_at(D[3]))
    assert events(w2)[-1].delta == pytest.approx(50 * (2 - 1) / 100)


def test_return_kind_late_and_corrected():
    ret = {"r": {"kind": "return", "source": "mkt", "currency": "USD", "returns": "returns"}}
    w = World(("A",)).ret("A", D[0], 0.0).ret("A", D[2], 0.02).ret("A", D[1], 0.01, known=close_at(D[3]))
    w.ret("A", D[1], 0.02, known=close_at(D[4]))
    seg = [e for e in events(w, kinds=ret) if type(e).__name__ == "SegmentDelta"]
    # segment (D0, D2] booked 1.02; late r(D1) 0.01 -> 1.02 * 1.01; revised to 0.02 -> 1.02 * 1.02
    assert [e.delta for e in seg] == [pytest.approx(1.02 * 0.01), pytest.approx(1.02 * 0.01)]
    assert [e.cause for e in seg] == ["late_return", "return_correction"]


def _rebase_world(n: int, spread: float = 0.0) -> World:
    from quant_lab.pit.calendar import TradingCalendar

    days = TradingCalendar("XNYS").sessions_in_range(date(2024, 2, 1), date(2024, 6, 28))[: n + 1]
    w = World(("A",))
    for d in days:
        w.price("A", d, 100.0)
    k = close_at(days[-1]) + timedelta(days=1)
    for i, d in enumerate(days[:-1]):
        w.price("A", d, 50.0 * (1 + (spread if i % 2 else 0.0)), known=k)
    return w


def _check(world: World, **cls):
    book, _, view = run(world, **cls)
    book.check_inputs(view)
    return book


def test_rebased_level_refused():
    with pytest.raises(QuantLabError, match="rebased_series") as e:
        _check(_rebase_world(25))
    assert "kind: index" in str(e.value)
    _check(_rebase_world(19))
    _check(_rebase_world(25, spread=1e-3))


def test_observed_after_known_refused():
    w = World(("A",)).price(
        "A", D[0], 100, known=close_at(D[0]), observed=close_at(D[0]) + timedelta(hours=1)
    )
    with pytest.raises(QuantLabError, match="observed_after_known"):
        _check(w)


def test_same_instant_action_and_close_use_the_mark_formula():
    w = World(("A",)).price("A", D[0], 100).price("A", D[1], 60).split("A", D[1], 2).dividend("A", D[1], 0.5)
    evs = [e for e in events(w) if type(e).__name__ != "FirstMark"]
    assert kinds(evs) == ["NewMark"] and evs[0].growth == pytest.approx((60 * 2 + 0.5 * 2) / 100)


def test_non_session_rows_refused_or_dropped():
    sat = date(2024, 1, 6)
    w = World(("A",)).price("A", D[0], 100).price("A", sat, 101)
    with pytest.raises(QuantLabError, match=r"not_a_session.*1 row"):
        _check(w)
    book = _check(w, non_session_rows="drop")
    assert book.disclosures[0].code == "non_session_rows_dropped"
    assert kinds(events(w, non_session_rows="drop")) == ["FirstMark"]


@pytest.mark.parametrize(
    "series, bad",
    [
        ("close", 0.0),
        ("close", -1.0),
        ("close", float("nan")),
        ("close", float("inf")),
        ("splits", 0.0),
        ("dividends", -1.0),
    ],
)
def test_bad_prices_refused(series, bad):
    w = World(("A",)).price("A", D[0], 100)
    w._add(series, "A", D[1], bad)
    with pytest.raises(QuantLabError, match="bad_price"):
        _check(w)


def test_bad_return_refused():
    ret = {"r": {"kind": "return", "source": "mkt", "currency": "USD", "returns": "returns"}}
    w = World(("A",)).ret("A", D[0], -1.0)
    book, _, view = run(w, kinds=ret)
    with pytest.raises(QuantLabError, match="bad_price"):
        book.check_inputs(view)


def test_check_inputs_ignores_rows_known_after_the_root_view():
    w = World(("A", "B")).price("A", D[0], 100).price("B", D[0], 50)
    t = close_at(D[1])
    book = InstrumentBook.from_sheet(w.sheet())
    book.check_inputs(
        PointInTimeView(w.catalog().with_future_rows(t, 20), t)
    )  # injected garbage is invisible


def test_entity_in_two_classes_refused_when_seen():
    two = {
        "a": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close"},
        "b": {"kind": "index", "source": "mkt", "currency": "USD", "level": "level"},
    }
    w = World(("A",)).price("A", D[0], 100).level("A", D[1], 10)
    _book, tr, view = run(w, kinds=two)
    with pytest.raises(QuantLabError, match="entity_in_two_classes"):
        tr.advance(view, None)


def test_advance_reads_only_through_the_view():
    w = (
        World(("A", "B"))
        .price("A", D[0], 100)
        .price("B", D[0], 50)
        .price("A", D[1], 101)
        .price("B", D[2], 51)
    )
    w.dividend("A", D[1], 1, known=close_at(D[3]))
    sheet = w.sheet()
    assert_truncation_invariant(
        lambda v: MarkTracker(InstrumentBook.from_sheet(sheet)).advance(v, None),
        w.catalog(),
        close_at(D[2]),
        rng=np.random.default_rng(0),
    )


def test_incremental_advance_equals_one_shot():
    w = World(("A",)).price("A", D[0], 100).price("A", D[1], 101).dividend("A", D[1], 1, known=close_at(D[3]))
    w.price("A", D[2], 102).price("A", D[1], 101.5, known=close_at(D[4]))
    _book, tr, view = run(w)
    one = tr.advance(view, None)
    book2 = InstrumentBook.from_sheet(w.sheet())
    tr2, out, prev = MarkTracker(book2), [], None
    for d in D:
        t = close_at(d)
        out += tr2.advance(view.at(t), prev)
        prev = t
    out += tr2.advance(view, prev)
    assert out == one


def test_back_adjusted_series_rewritten_after_split():  # spec §8: a vendor re-bases the past after a 2:1 split
    with pytest.raises(QuantLabError, match="rebased_series"):
        _check(_rebase_world(30))


# ---------------------------------------------------------------- edge cases


def _late_div_delta(w: World) -> float:
    return [e for e in events(w) if type(e).__name__ == "SegmentDelta"][-1].delta


def test_late_action_delta_isolates_the_action_after_a_mark_correction():  # C1
    w = World(("A",)).price("A", D[0], 100).price("A", D[2], 110).price("A", D[2], 121, known=close_at(D[3]))
    w.dividend("A", D[1], 1, known=close_at(D[4]))
    assert _late_div_delta(w) == pytest.approx(0.01)


def test_late_action_delta_after_older_corrections_of_either_end():  # C1
    w = World(("A",)).price("A", D[0], 100).price("A", D[2], 110).price("A", D[3], 112)
    w.price("A", D[2], 115, known=close_at(D[3]) + timedelta(hours=1)).dividend(
        "A", D[1], 1, known=close_at(D[4])
    )
    assert _late_div_delta(w) == pytest.approx(0.01)
    w2 = World(("A",)).price("A", D[0], 100).price("A", D[2], 110).price("A", D[3], 112)
    w2.price("A", D[0], 115, known=close_at(D[3]) + timedelta(hours=1)).dividend(
        "A", D[1], 1, known=close_at(D[4])
    )
    assert _late_div_delta(w2) == pytest.approx(1 / 115)


def test_action_revision_after_a_mark_correction():  # C1
    w = World(("A",)).price("A", D[0], 100).price("A", D[2], 110).dividend("A", D[1], 1, known=close_at(D[3]))
    w.price("A", D[2], 121, known=close_at(D[3]) + timedelta(hours=1)).dividend(
        "A", D[1], 2, known=close_at(D[4])
    )
    assert _late_div_delta(w) == pytest.approx(0.01)


RET = {"r": {"kind": "return", "source": "mkt", "currency": "USD", "returns": "returns"}}


def test_return_rows_at_or_before_the_first_mark_book_nothing():  # C2
    w = (
        World(("A",))
        .ret("A", D[2], 0.0)
        .ret("A", D[1], 0.05, known=close_at(D[3]))
        .ret("A", D[2], 0.03, known=close_at(D[4]))
    )
    evs = events(w, kinds=RET)
    assert not [e for e in evs if type(e).__name__ == "SegmentDelta"]
    assert kinds(evs) == ["FirstMark", "LatePrint", "OlderCorrection"]


def test_late_return_in_a_gap_names_the_booked_segment():  # I2
    w = World(("A",)).ret("A", D[0], 0.0).ret("A", D[3], 0.02).ret("A", D[1], 0.01, known=close_at(D[4]))
    seg = next(e for e in events(w, kinds=RET) if type(e).__name__ == "SegmentDelta")
    assert (seg.start_session, seg.end_session, seg.session) == (D[0], D[3], D[1])


def test_rebase_cluster_with_one_genuine_correction_refused():  # I1
    w = _rebase_world(30)
    w.price(
        "A", date(2024, 2, 1), 51.0, known=close_at(date(2024, 3, 14)) + timedelta(days=1)
    )  # a second ratio
    with pytest.raises(QuantLabError, match="rebased_series"):
        _check(w)


def test_dividend_announced_before_its_ex_date_is_not_observed_after_known():  # I3
    w = World(("A",)).price("A", D[0], 100).price("A", D[2], 101)
    w.rows.append(
        __import__("backtest_world").row(
            "dividends", "A", D[2], 1.0, known=close_at(D[0]), observed=close_at(D[2])
        )
    )
    _check(w)


def test_advance_refuses_a_backward_window():  # I5
    w = World(("A",)).price("A", D[0], 100).price("A", D[1], 101)
    _book, tr, view = run(w)
    tr.advance(view.at(close_at(D[1])), None)
    with pytest.raises(QuantLabError, match="backward_advance"):
        tr.advance(view, close_at(D[0]))


# --- value rows dated after they were known; actions on a day that is not a session --------------------------

NY_EVENING = 20  # 20:00 New York, after the close
CAL = TradingCalendar("XNYS")


def evening(d: date):
    return datetime.combine(d, time(NY_EVENING, 0), NY)


def test_a_close_typed_ten_months_later_is_refused():
    w = (
        World(("A",))
        .price("A", date(2024, 2, 12), 100)
        .price("A", date(2024, 12, 2), 101, known=close_at(date(2024, 2, 12)))
    )
    with pytest.raises(QuantLabError, match=r"^\[dated_after_known\].*A 2024-12-02"):
        _check(w)


@pytest.mark.parametrize(
    ("known_day", "valid_day", "ok"),
    [
        (date(2024, 3, 4), date(2024, 3, 5), True),  # Monday evening -> Tuesday
        (date(2024, 3, 4), date(2024, 3, 6), False),  # Monday evening -> Wednesday
        (date(2024, 3, 8), date(2024, 3, 11), True),  # Friday -> Monday
        (date(2024, 3, 9), date(2024, 3, 11), True),  # Saturday -> Monday
        (date(2024, 3, 8), date(2024, 3, 12), False),  # Friday -> Tuesday
        (date(2024, 12, 24), date(2024, 12, 26), True),  # Christmas Eve -> the next session
        (date(2024, 12, 24), date(2024, 12, 27), False),
    ],
)
def test_one_session_of_slack(known_day, valid_day, ok):
    w = World(("A",)).price("A", date(2024, 3, 1), 100).price("A", valid_day, 101, known=evening(known_day))
    if ok:
        _check(w)
    else:
        with pytest.raises(QuantLabError, match=r"^\[dated_after_known\]"):
            _check(w)


@pytest.mark.parametrize("series", ["level", "returns"])
def test_dated_after_known_covers_every_value_role(series):
    k = {
        "x": {
            "kind": "index" if series == "level" else "return",
            "source": "mkt",
            "currency": "USD",
            series: series,
        }
    }
    w = World(("A",))
    (w.level if series == "level" else w.ret)("A", date(2024, 3, 1), 100.0 if series == "level" else 0.01)
    (w.level if series == "level" else w.ret)("A", date(2024, 3, 6), 101.0 if series == "level" else 0.01,
                                              known=evening(date(2024, 3, 4)))  # fmt: skip
    with pytest.raises(QuantLabError, match=r"^\[dated_after_known\]"):
        _check(w, kinds=k)


def test_actions_are_exempt_from_dated_after_known():
    w = (
        World(("A",))
        .price("A", D[0], 100)
        .split("A", date(2024, 6, 14), 2.0, known=close_at(date(2024, 5, 31)))
    )
    _check(w)


def test_dated_after_known_slack_is_a_named_constant(monkeypatch):
    from quant_lab.backtest import instruments

    w = (
        World(("A",))
        .price("A", date(2024, 3, 1), 100)
        .price("A", date(2024, 3, 6), 101, known=evening(date(2024, 3, 4)))
    )
    monkeypatch.setattr(instruments, "DATED_AFTER_KNOWN_SLACK_SESSIONS", 2)
    _check(w)


SAT = date(2024, 3, 16)
MON = date(2024, 3, 18)


def _split_world(day: date) -> World:
    w = World(("A",))
    for d in CAL.sessions_in_range(date(2024, 3, 11), date(2024, 3, 22)):
        w.price("A", d, 100.0 if d < MON else 51.0)
    return w.split("A", day, 2.0, known=close_at(date(2024, 3, 8)))


@pytest.mark.parametrize("mode", ["refuse", "drop"])
def test_an_action_on_a_saturday_moves_to_the_next_session(mode):
    book = _check(_split_world(SAT), non_session_rows=mode)
    moved = [d for d in book.disclosures if d.code == "actions_moved_to_session"]
    assert [d.count for d in moved] == [1] and "mkt:splits" in moved[0].message
    sat = [e for e in events(_split_world(SAT), non_session_rows=mode) if type(e).__name__ == "NewMark"]
    mon = [e for e in events(_split_world(MON), non_session_rows=mode) if type(e).__name__ == "NewMark"]
    assert [(e.session, e.growth) for e in sat] == [(e.session, e.growth) for e in mon]
    assert next(e.growth for e in sat if e.session == MON) == pytest.approx(1.02)


def test_an_action_on_a_holiday_moves_to_the_next_session():
    good_friday = date(2024, 3, 29)
    w = (
        World(("A",))
        .price("A", date(2024, 3, 28), 100)
        .price("A", date(2024, 4, 1), 99.0)
        .dividend("A", good_friday, 1.0)
    )
    ev = [e for e in events(w) if type(e).__name__ == "NewMark"]
    assert ev[0].session == date(2024, 4, 1) and ev[0].growth == pytest.approx(1.0)


def test_a_late_action_on_a_saturday_books_on_the_segment_of_its_session():
    w = _split_world(SAT)
    w.rows = [r for r in w.rows if r["series_id"] != "splits"]
    w.split("A", SAT, 2.0, known=close_at(date(2024, 3, 20)))
    late = [e for e in events(w) if type(e).__name__ == "SegmentDelta"]
    assert len(late) == 1 and (late[0].start_session, late[0].end_session, late[0].session) == (
        date(2024, 3, 15),
        MON,
        MON,
    )


def test_drop_mode_drops_value_rows_only():
    w = _split_world(SAT).price("A", SAT, 99.0)
    book = _check(w, non_session_rows="drop")
    assert {d.code: d.count for d in book.disclosures} == {
        "non_session_rows_dropped": 1,
        "actions_moved_to_session": 1,
    }


def test_refuse_mode_message_says_actions_move():
    with pytest.raises(QuantLabError, match=r"^\[not_a_session\].*never dropped"):
        _check(_split_world(SAT).price("A", SAT, 99.0))


@pytest.mark.parametrize(
    ("role", "fix"), [("dividends", "summed dividend"), ("splits", "product of the split factors")]
)
def test_two_actions_landing_on_one_session_are_refused_with_the_fix(role, fix):
    w = World(("A",)).price("A", date(2024, 3, 15), 100).price("A", MON, 100)
    add = w.dividend if role == "dividends" else w.split
    add("A", SAT, 0.5 if role == "dividends" else 2.0)
    add("A", MON, 0.4 if role == "dividends" else 3.0)
    with pytest.raises(QuantLabError, match=rf"^\[action_session_collision\].*2024-03-16.*2024-03-18.*{fix}"):
        _check(w)


def test_a_revised_saturday_action_is_not_a_collision():
    w = _split_world(SAT).split("A", SAT, 3.0, known=close_at(date(2024, 3, 12)))
    _check(w)


def test_dividend_and_split_on_one_session_are_not_a_collision():
    _check(_split_world(SAT).dividend("A", MON, 0.5))


def test_action_session_helper():
    from quant_lab.backtest.instruments import action_sessions

    assert action_sessions(CAL, [SAT, MON, date(2024, 3, 17), date(2024, 12, 25)]) == [
        MON, MON, MON, date(2024, 12, 26)]  # fmt: skip
    book = InstrumentBook.from_sheet(World(("A",)).sheet())
    assert book.action_session(SAT) == MON and book.action_session(MON) == MON


# --- a dividend moved across a split, collisions on the latest values, the slack's residual ------------------

THANKSGIVING = date(2024, 11, 28)


def _cross_world(div_day: date, split_day: date, *, entity_split: str = "A") -> World:
    """Closes 100 then 50 from the session after ``div_day``; a 1.00 dividend and a 2:1 split."""
    w = World(("A", "B"))
    s = CAL.next_session(div_day) if not CAL.is_session(div_day) else div_day
    for d in CAL.sessions_in_range(s - timedelta(days=10), s + timedelta(days=10)):
        w.price("A", d, 100.0 if d < s else 50.0)
        w.price("B", d, 100.0)
    w.dividend("A", div_day, 1.0, known=close_at(date(2024, 3, 1)))
    return w.split(entity_split, split_day, 2.0, known=close_at(date(2024, 3, 1)))


@pytest.mark.parametrize(("div_day", "split_day"), [(SAT, MON), (THANKSGIVING, date(2024, 11, 29)),
                                                    (SAT, date(2024, 3, 17))])  # fmt: skip
def test_a_dividend_moved_across_a_split_is_refused(div_day, split_day):
    with pytest.raises(
        QuantLabError, match=r"^\[dividend_crosses_split\].*post-split units.*correct the date"
    ):
        _check(_cross_world(div_day, split_day))


def test_a_split_moved_before_a_dividend_is_booked_in_post_split_units():
    ev = [e for e in events(_cross_world(MON, SAT)) if type(e).__name__ == "NewMark" and e.session == MON]
    assert ev[0].growth == pytest.approx((50.0 * 2 + 1.0 * 2) / 100.0)


@pytest.mark.parametrize(
    "case",
    ["same_day", "other_entity", "pre_split", "after_the_period", "neutral_split"],
)
def test_a_moved_dividend_and_a_split_that_do_not_cross_pass(case):
    if case == "same_day":
        _check(_cross_world(SAT, SAT))
    elif case == "other_entity":
        _check(_cross_world(SAT, MON, entity_split="B"))
    elif case == "pre_split":
        _check(_cross_world(SAT, MON), dividend_basis="pre_split")
    elif case == "after_the_period":
        w = _cross_world(SAT, MON)
        w.end = date(2024, 3, 15)
        _check(w)
    else:
        w = _cross_world(SAT, MON)
        w.rows = [r for r in w.rows if r["series_id"] != "splits"]
        _check(w.split("A", MON, 1.0))


def test_collisions_read_the_latest_value_of_each_date():
    w = World(("A",)).price("A", date(2024, 3, 15), 100).price("A", MON, 100)
    w.dividend("A", SAT, 0.5, known=close_at(date(2024, 3, 1))).dividend("A", MON, 0.4)
    with pytest.raises(QuantLabError, match=r"^\[action_session_collision\]"):
        _check(w)
    w.dividend("A", SAT, 0.0, known=close_at(date(2024, 3, 5)))  # the Saturday row withdrawn
    _check(w)


def test_a_neutral_split_never_collides():
    w = (
        World(("A",))
        .price("A", date(2024, 3, 15), 100)
        .price("A", MON, 50)
        .split("A", SAT, 1.0)
        .split("A", MON, 2.0)
    )
    _check(w)


def test_a_collision_after_the_period_never_refuses():
    w = World(("A",), end=date(2024, 12, 31)).price("A", date(2024, 3, 15), 100)
    early = close_at(date(2024, 3, 1))
    w.dividend("A", date(2025, 3, 15), 0.5, known=early).dividend("A", date(2025, 3, 17), 0.4, known=early)
    _check(w)


def test_the_collision_message_names_the_superseded_row_first():
    w = World(("A",)).price("A", date(2024, 3, 15), 100).dividend("A", SAT, 0.5).dividend("A", MON, 0.4)
    with pytest.raises(
        QuantLabError, match=r"correct the date or remove the superseded row.*summed dividend"
    ):
        _check(w)


def test_a_withdrawn_saturday_dividend_beside_a_monday_one_books_the_monday_one():
    w = (
        World(("A",))
        .price("A", date(2024, 3, 15), 100)
        .price("A", MON, 99.0)
        .price("A", date(2024, 3, 19), 99.0)
    )
    w.dividend("A", SAT, 0.5, known=close_at(date(2024, 3, 1))).dividend(
        "A", MON, 1.0, known=close_at(date(2024, 3, 1))
    )
    w.dividend("A", SAT, 0.0, known=close_at(date(2024, 3, 5)))
    ev = [e for e in events(w) if type(e).__name__ == "NewMark" and e.session == MON]
    assert ev[0].growth == pytest.approx(1.0)


def test_an_action_outside_the_calendar_names_its_series_and_entity():
    w = World(("A",)).price("A", date(2024, 3, 15), 100).dividend("A", date(1975, 1, 4), 0.5)
    with pytest.raises(QuantLabError, match=r"^\[calendar_out_of_range\].*mkt:dividends.*A 1975-01-04"):
        _check(w)


def test_a_return_fixed_in_advance_is_still_refused_with_its_fix():
    """A bill bought at a declared rate is earned at its session, not when the rate is known: no option allows
    a row dated weeks after it was known."""
    k = {"bill": {"kind": "return", "source": "mkt", "currency": "USD", "returns": "returns"}}
    w = (
        World(("A",))
        .ret("A", date(2024, 1, 2), 0.0)
        .ret("A", date(2024, 1, 31), 0.004, known=close_at(date(2024, 1, 2)))
    )
    with pytest.raises(
        QuantLabError,
        match=r"^\[dated_after_known\].*still earned at its session: stamp known_at at that session's close.*"
        r"separate series",
    ):
        _check(w, kinds=k)
    k["bill"]["dated_after_known"] = "allow"
    with pytest.raises(Exception, match="dated_after_known"):  # the option does not exist
        World(("A",)).sheet(kinds=k)


def _book(calendar: str) -> InstrumentBook:
    return InstrumentBook({"stock": World(("A",)).sheet(kinds=PRICE_ONLY).instruments["stock"]}, calendar)


@pytest.mark.parametrize(
    ("calendar", "known", "valid", "ok"),
    [
        # Monday 20:00 UTC is Tuesday 07:00 in Sydney: the local date (Tuesday) decides, so Wednesday passes
        ("XASX", "mon", date(2024, 3, 6), True),
        ("XASX", "mon", date(2024, 3, 7), False),
        ("24/7", "mon", date(2024, 3, 5), True),  # Monday 20:00 UTC: Tuesday is the next session
        ("24/7", "mon", date(2024, 3, 6), False),
        ("24/7", "sat", date(2024, 3, 10), True),  # Saturday is a session on 24/7: Sunday passes
        ("24/7", "sat", date(2024, 3, 11), False),
    ],
)
def test_dated_after_known_on_other_calendars(calendar, known, valid, ok):
    from datetime import UTC

    k = datetime(2024, 3, 9, 12, 0, tzinfo=UTC) if known == "sat" else datetime(2024, 3, 4, 20, 0, tzinfo=UTC)
    w = World(("A",)).price("A", valid, 100.0, known=k, observed=k)
    book = _book(calendar)
    view = PointInTimeView(w.catalog(), END)
    if ok:
        book.check_inputs(view)
    else:
        with pytest.raises(QuantLabError, match=r"^\[dated_after_known\]"):
            book.check_inputs(view)


def test_value_rows_known_before_their_close_are_counted():
    """Within the one session of slack a close known before its session's close passes: it is disclosed."""
    w = (
        World(("A",))
        .price("A", date(2024, 3, 4), 100)
        .price("A", date(2024, 3, 5), 101, known=close_at(date(2024, 3, 4)) + timedelta(minutes=1))
    )
    w.price("A", date(2024, 3, 6), 102)  # known at its close: not counted
    book = _check(w)
    d = {x.code: x for x in book.disclosures}["value_rows_known_before_close"]
    assert d.count == 1 and "mkt:close" in d.message
    assert "value_rows_known_before_close" not in {
        x.code for x in _check(World(("A",)).price("A", D[0], 100)).disclosures
    }


def test_actions_moved_counts_only_the_rows_booked():
    """A withdrawn (zero) Saturday dividend, a superseded version and a move after the period are not counted."""
    early = close_at(date(2024, 3, 1))
    w = World(("A",), end=date(2024, 12, 31)).price("A", date(2024, 3, 15), 100).price("A", MON, 100)
    w.dividend("A", SAT, 0.5, known=early).dividend(
        "A", SAT, 0.6, known=close_at(date(2024, 3, 4))
    )  # revised
    w.dividend("A", date(2024, 3, 9), 0.5, known=early).dividend(
        "A", date(2024, 3, 9), 0.0, known=close_at(date(2024, 3, 5))
    )
    w.dividend("A", date(2025, 3, 15), 0.5, known=early)  # after the period
    moved = {d.code: d.count for d in _check(w).disclosures}
    assert moved["actions_moved_to_session"] == 1


def test_a_class_closing_before_the_sheet_calendar_is_said_plainly():
    """Every close of a Tokyo-like class known at 06:00 UTC, before the XNYS close: one plain line."""
    w = World(("A",))
    for d in CAL.sessions_in_range(date(2024, 3, 1), date(2024, 3, 28)):
        w.price("A", d, 100.0 + d.day, known=close_at(d) - timedelta(hours=9))
    d = {x.code: x for x in _check(w).disclosures}["value_rows_known_before_close"]
    assert d.message.startswith("class stock (mkt:close) closes before XNYS") and d.count == 20
