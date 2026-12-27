"""Orders and the next_close executor."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from backtest_world import close_at
from quant_lab.backtest.accounting import Ledger
from quant_lab.backtest.execution import DefaultExecutor, Order, get_executor
from quant_lab.backtest.instruments import FirstMark, NewMark
from quant_lab.errors import QuantLabError
from quant_lab.pit.availability import AvailabilityRule
from quant_lab.pit.calendar import TradingCalendar

TUE, WED, THU, FRI = date(2024, 1, 9), date(2024, 1, 10), date(2024, 1, 11), date(2024, 1, 12)
MON = date(2024, 1, 8)


def setup(units=1.0, at=None, first_session=None, rule=None, unfilled="carry_closed"):
    led = Ledger(100.0)
    led.apply(FirstMark("A", close_at(MON), MON, 10.0, close_at(MON)))
    rule = rule or AvailabilityRule()
    ex = DefaultExecutor(rule, calendar=TradingCalendar(rule.calendar), unfilled=unfilled)
    t = at or close_at(TUE)  # Tue 16:00 New York
    fs = first_session or rule.first_tradable_session(t)
    ex.place([Order(0, "A", units, t, fs)], t)
    return led, ex, t


def mark(s, prev=MON, r=1.0, known=None, observed=None, value=10.0):
    k = known or close_at(s)
    return NewMark("A", k, s, prev, r, value, observed or close_at(s))


def feed(led, ex, ev):
    """The one fill of a single pending order on ``ev``, or None."""
    led.apply(ev)
    trades = ex.on_mark(ev, led)
    assert len(trades) <= 1
    return trades[0] if trades else None


def test_fills_at_first_price_known_after_decision():  # decision Tue 16:00
    led, ex, t = setup()
    assert feed(led, ex, mark(TUE)) is None  # Tue close: known exactly at the decision, not after it
    tr = feed(led, ex, mark(WED, TUE))
    assert (tr.session, tr.fill_at) == (WED, close_at(WED)) and tr.decision_at == t


def test_decision_before_cutoff_fills_same_session():  # decision 15:00, close observed 16:00
    at = datetime(2024, 1, 9, 20, 0, tzinfo=UTC)  # 15:00 New York
    led, ex, _ = setup(at=at)
    tr = feed(led, ex, mark(TUE))
    assert tr is not None and tr.session == TUE


def test_late_print_for_session_after_decision_is_not_an_early_fill():  # Wed known Fri, Thu known Thu close
    led, ex, _ = setup()
    feed(led, ex, mark(TUE))
    tr = feed(led, ex, mark(THU, TUE))
    assert (tr.session, tr.fill_at) == (THU, close_at(THU))
    assert ex.pending() == {}


def test_row_known_exactly_at_decision_is_seen_not_filled():
    led, ex, t = setup()
    assert feed(led, ex, mark(TUE, known=t, observed=t)) is None and "A" in ex.pending()


def test_fill_on_an_ex_date_close_earns_no_dividend():  # bought at the ex-date close: value after fill == tau
    led, ex, _ = setup(units=2.0)
    tr = feed(led, ex, mark(WED, r=1.05))  # the growth to WED holds a dividend; the order was not in yet
    assert led.value("A") == pytest.approx(tr.value) and tr.value == pytest.approx(2.0 * 1.05)


def test_fill_on_a_split_close_keeps_units_consistent():  # a 2:1 split: raw halves, growth 1
    led, ex, _ = setup(units=3.0)
    feed(led, ex, mark(WED, r=1.0, value=5.0))
    assert led.units("A") == pytest.approx(3.0)


def test_unfilled_order_cancelled_at_next_decision_and_counted():
    _led, ex, _ = setup(unfilled="cancel")
    t_next = close_at(TUE) + timedelta(days=7)
    fs = AvailabilityRule().first_tradable_session(t_next)
    assert ex.place([Order(1, "A", 1.0, t_next, fs)], t_next) == 1
    assert ex.counters["unfilled_orders"] == 1 and [o.decision for o in ex.pending()["A"]] == [1]
    assert ex.counters["cancelled_after_session_closed"] == 1  # its Wednesday had closed


def test_unfilled_order_whose_session_closed_is_carried():
    _led, ex, _ = setup()
    t_next = close_at(TUE) + timedelta(days=7)
    fs = AvailabilityRule().first_tradable_session(t_next)
    assert ex.place([Order(1, "A", 1.0, t_next, fs)], t_next) == 0
    assert ex.counters["unfilled_orders"] == 0 and [o.decision for o in ex.pending()["A"]] == [0, 1]


def test_order_on_stale_or_delisted_entity_cancelled():
    _led, ex, t = setup()
    assert ex.cancel("A", "stale", t) and ex.counters["cancelled_stale"] == 1 and "A" not in ex.pending()
    assert not ex.cancel("A", "delisted", t)


def test_same_instant_prices_fill_in_session_order():
    led, ex, _ = setup()
    k = close_at(FRI)
    fills = [f for f in (feed(led, ex, mark(WED, TUE, known=k)), feed(led, ex, mark(THU, WED, known=k))) if f]
    assert len(fills) == 1 and fills[0].session == WED


def test_unknown_executor_refused():
    with pytest.raises(QuantLabError, match="unknown_executor"):
        get_executor("fancy", AvailabilityRule(), calendar=TradingCalendar("XNYS"), unfilled="cancel")
    ex = get_executor("default", AvailabilityRule(), calendar=TradingCalendar("XNYS"), unfilled="cancel")
    assert isinstance(ex, DefaultExecutor) and ex.unfilled == "cancel"


# ---------------------------------------------------------------- edge cases


def test_lag_sessions_skip_the_next_session():
    from datetime import time as _t

    led, ex, _ = setup(rule=AvailabilityRule(lag_sessions=1))
    assert feed(led, ex, mark(WED, TUE)) is None
    assert feed(led, ex, mark(THU, WED)).session == THU
    assert (
        AvailabilityRule(cutoff_local=_t(15, 30)).first_tradable_session(
            datetime(2024, 1, 9, 20, 45, tzinfo=UTC)
        )
        == WED
    )


def test_cutoff_before_the_decision_moves_to_the_next_session():
    from datetime import time as _t

    at = datetime(2024, 1, 9, 20, 45, tzinfo=UTC)  # 15:45 New York, cutoff 15:30
    led, ex, _ = setup(at=at, rule=AvailabilityRule(cutoff_local=_t(15, 30)))
    assert feed(led, ex, mark(TUE)) is None and feed(led, ex, mark(WED, TUE)).session == WED


def test_known_after_but_observed_exactly_at_the_decision_does_not_fill():
    at = datetime(2024, 1, 9, 20, 0, tzinfo=UTC)  # 15:00: the same session is tradable
    led, ex, _ = setup(at=at)
    assert feed(led, ex, mark(TUE, known=close_at(TUE), observed=at)) is None


def test_place_refuses_bad_orders():
    _led, ex, t = setup()
    fs = AvailabilityRule().first_tradable_session(t)
    for bad in (
        Order(1, "A", float("nan"), t, fs),
        Order(1, "A", 1.0, t, MON),
        Order(1, "A", 1.0, t - timedelta(hours=1), fs),
    ):
        with pytest.raises(QuantLabError, match="bad_order"):
            ex.place([bad], t)
    with pytest.raises(QuantLabError, match="bad_order"):
        ex.place([Order(1, "A", 1.0, t, fs), Order(1, "A", 2.0, t, fs)], t)


def test_on_mark_requires_the_mark_applied_first():
    led, ex, _ = setup()
    with pytest.raises(QuantLabError, match="mark_not_applied"):
        ex.on_mark(mark(WED, TUE), led)  # the ledger has not booked Wed yet
    with pytest.raises(QuantLabError, match="bad_event"):
        ex.on_mark(FirstMark("A", close_at(WED), WED, 10.0, close_at(WED)), led)


def test_cancel_reasons_are_closed():
    _led, ex, t = setup()
    assert set(ex.counters) >= {"unfilled_orders", "orders_placed", "cancelled_stale", "cancelled_delisted"}
    with pytest.raises(QuantLabError, match="bad_reason"):
        ex.cancel("A", "typo", t)


@settings(max_examples=200, deadline=None)
@given(st.lists(st.tuples(st.integers(1, 10), st.integers(-30, 600), st.integers(0, 300)), min_size=1, max_size=15),
       st.integers(-300, 300), st.sampled_from([0, 1, 2]))  # fmt: skip
def test_fill_is_the_first_eligible_event(stream, minutes, lag):
    rule = AvailabilityRule(lag_sessions=lag)
    t = close_at(TUE) + timedelta(minutes=minutes)
    fs = rule.first_tradable_session(t)
    led, ex, _ = setup(at=t, rule=rule)
    events, prev = [], MON
    for day_offset, known_min, obs_back in sorted(stream):
        s = MON + timedelta(days=day_offset)
        if s.weekday() >= 5 or s <= prev:
            continue
        known = close_at(s) + timedelta(minutes=known_min)
        events.append(
            mark(s, prev, known=known, observed=min(known, close_at(s)) - timedelta(minutes=obs_back))
        )
        prev = s
    events.sort(key=lambda e: (e.known_at, e.session))
    oracle = next((e for e in events if e.known_at > t and e.observed_at > t and e.session >= fs), None)
    fills = [f for f in (feed(led, ex, e) for e in events) if f]
    assert (fills[0].session if fills else None) == (oracle.session if oracle else None)


# ---------------------------------------------------------------- orders replaced before their session


def _daily_sheet(cal, start=date(2015, 1, 1), end=date(2019, 12, 31), **schedule):
    from backtest_world import sheet_dict
    from quant_lab.backtest import parse_sheet

    availability = schedule.pop("availability", {})
    d = sheet_dict(
        period={"start": start.isoformat(), "end": end.isoformat(), "as_of": "2030-01-01T00:00:00Z"},
        schedule={"calendar": cal, **({} if "weekly" in schedule else {"daily": True}), **schedule},
    )
    d["execution"] = {"availability": availability}
    return parse_sheet(d)


def _replaced(sheet):
    from quant_lab.backtest.execution import replaced_before_session
    from quant_lab.backtest.schedule import availability_rule, decision_schedule

    ds = decision_schedule(sheet)
    return replaced_before_session(ds, availability_rule(sheet), TradingCalendar(sheet.schedule.calendar)), ds


# measured on each calendar for 2015-01-01..2019-12-31 (24 and 31 December inside), daily, 16:00 and cutoff 16:00
@pytest.mark.parametrize(
    "cal,replaced,total",
    [("XLON", 1253, 1263), ("XPAR", 1271, 1277), ("XAMS", 1271, 1277), ("XMAD", 1271, 1277),
     ("XETR", 1256, 1261), ("XKRX", 5, 1226), ("XSWX", 1253, 1253), ("BVMF", 1233, 1233), ("24/7", 1825, 1825),
     ("XNYS", 0, 1257), ("XTKS", 0, 1221), ("XHKG", 0, 1229), ("XASX", 0, 1264), ("XSHG", 0, 1218),
     ("XTSE", 0, 1253), ("XBOM", 0, 1227)],
)  # fmt: skip
def test_replaced_counts_on_a_period_with_early_closes(cal, replaced, total):
    idx, ds = _replaced(_daily_sheet(cal, time="16:00", availability={"cutoff_local": "16:00"}))
    assert len(idx) == replaced and len(ds) - 1 == total
    assert all(0 <= i < len(ds) - 1 for i in idx) and list(idx) == sorted(set(idx))


def test_xkrx_replaced_orders_are_the_late_exam_days():  # the Korean exam day closes at 16:30
    idx, ds = _replaced(_daily_sheet("XKRX", time="16:00", availability={"cutoff_local": "16:00"}))
    assert [ds[i + 1].session for i in idx] == [date(2016, 11, 17), date(2017, 11, 16), date(2017, 11, 23),
                                                date(2018, 11, 15), date(2019, 11, 14)]  # fmt: skip


@pytest.mark.parametrize("cal", ["XNYS", "XLON", "XPAR", "XETR", "XKRX", "XTKS", "BVMF", "XSWX", "24/7"])
def test_defaults_replace_nothing_anywhere(cal):
    assert _replaced(_daily_sheet(cal))[0] == ()
    assert _replaced(_daily_sheet(cal, close_margin=15))[0] == ()


def test_weekly_at_16_replaces_nothing():
    assert _replaced(_daily_sheet("XLON", time="16:00", availability={"cutoff_local": "16:00"},
                                  weekly="tue"))[0] == ()  # fmt: skip


def test_lag_one_daily_replaces_all_but_the_last():
    idx, ds = _replaced(_daily_sheet("XNYS", end=date(2015, 3, 31), availability={"lag_sessions": 1}))
    assert len(idx) == len(ds) - 1


def test_the_replaced_test_reads_the_calendar_only():  # equality counts as closed: no price is involved
    from quant_lab.backtest.execution import replaced_before_session
    from quant_lab.backtest.schedule import Decision

    cal = TradingCalendar("XNYS")
    rule = AvailabilityRule()
    tue, wed = date(2024, 1, 9), date(2024, 1, 10)
    at_close = (Decision(0, tue, cal.close_utc(tue)), Decision(1, wed, cal.close_utc(wed)))
    assert replaced_before_session(at_close, rule, cal) == ()
    a_minute_early = (at_close[0], Decision(1, wed, cal.close_utc(wed) - timedelta(minutes=1)))
    assert replaced_before_session(a_minute_early, rule, cal) == (0,)
    assert replaced_before_session(at_close[:1], rule, cal) == ()


@pytest.mark.slow
def test_orders_cannot_fill_names_the_calendar_and_the_fixes():
    from quant_lab.backtest.execution import ORDERS_REPLACED_REFUSE_SHARE, check_orders_can_fill

    assert ORDERS_REPLACED_REFUSE_SHARE == 0.5
    s = _daily_sheet("XLON", end=date(2015, 3, 31), time="16:00", availability={"cutoff_local": "16:00"})
    with pytest.raises(QuantLabError, match=r"^\[orders_cannot_fill\]") as e:
        check_orders_can_fill(s)
    msg = str(e.value)
    assert (
        "XLON" in msg
        and "16:30 London" in msg
        and "schedule.time 16:00" in msg
        and "cutoff_local 16:00" in msg
    )
    assert "leave schedule.time and execution.availability.cutoff_local at close" in msg
    assert "decide less often" in msg
    assert check_orders_can_fill(_daily_sheet("XLON", end=date(2015, 3, 31))) == ()
    s = _daily_sheet("XKRX", start=date(2019, 10, 1), time="16:00", availability={"cutoff_local": "16:00"})
    assert len(check_orders_can_fill(s)) == 1


def test_lag_refusal_names_lag_sessions():
    from quant_lab.backtest.execution import check_orders_can_fill

    with pytest.raises(QuantLabError, match=r"^\[orders_cannot_fill\].*lag_sessions 1"):
        check_orders_can_fill(_daily_sheet("XNYS", end=date(2015, 3, 31), availability={"lag_sessions": 1}))


# ---------------------------------------------------------------- the pending queue and settle

XNYS = TradingCalendar("XNYS")


def executor(unfilled="carry_closed", book=None):
    return DefaultExecutor(AvailabilityRule(), book, calendar=XNYS, unfilled=unfilled)


def place_at(ex, day, *orders, index=0):
    """Place ``(entity, units)`` orders at ``day``'s 16:00 close, settling first."""
    at = close_at(day)
    fs = AvailabilityRule().first_tradable_session(at)
    ex.settle(at)
    ex.place([Order(index, e, u, at, fs) for e, u in orders], at)
    return at


def two_pending(ex, entity="A", units=(1.0, -0.2)):
    place_at(ex, TUE, (entity, units[0]), index=0)  # first session WED
    place_at(ex, WED, (entity, units[1]), index=1)  # WED closed at this decision: the first order is carried
    return ex


def ledger_with(*entities):
    led = Ledger(100.0)
    for e in entities:
        led.apply(FirstMark(e, close_at(MON), MON, 10.0, close_at(MON)))
    return led


def late_mark(entity, s, minutes=1, r=1.0):
    return NewMark(entity, close_at(s) + timedelta(minutes=minutes), s, MON, r, 10.0 * r, close_at(s))


def test_settle_carries_a_closed_session_and_cancels_the_rest():
    ex = executor()
    at = close_at(TUE)
    ex.place([Order(0, "A", 1.0, at, WED)], at)
    ex._pending["B"] = [Order(0, "B", 2.0, at, FRI)]  # a session still open at Wednesday's close
    cancelled, carried = ex.settle(close_at(WED))
    assert [o.entity for o in carried] == ["A"] and [o.entity for o in cancelled] == ["B"]
    assert ex.counters["orders_carried"] == 1 and ex.counters["unfilled_orders"] == 1
    assert ex.counters.get("cancelled_after_session_closed", 0) == 0
    assert ex.pending() == {"A": [Order(0, "A", 1.0, at, WED)]}


def test_a_close_exactly_at_the_decision_counts_as_closed_and_a_minute_before_does_not():
    ex = executor()
    at = close_at(TUE)
    ex.place([Order(0, "A", 1.0, at, WED)], at)
    assert ex.settle(close_at(WED) - timedelta(minutes=1)) == ([Order(0, "A", 1.0, at, WED)], [])
    ex.place([Order(0, "A", 1.0, at, WED)], at)
    assert ex.settle(close_at(WED))[1] == [Order(0, "A", 1.0, at, WED)]


def test_cancel_mode_carries_nothing():
    ex = executor(unfilled="cancel")
    at = close_at(TUE)
    ex.place([Order(0, "A", 1.0, at, WED)], at)
    assert ex.settle(close_at(WED)) == ([Order(0, "A", 1.0, at, WED)], [])
    assert ex.counters["cancelled_after_session_closed"] == 1 and ex.counters["unfilled_orders"] == 1
    assert ex.pending() == {} and "orders_carried" not in ex.counters


def test_an_order_carried_twice_is_counted_once():
    ex = two_pending(executor())
    ex.settle(close_at(FRI))
    assert ex.counters["orders_carried"] == 2 and [o.decision for o in ex.pending()["A"]] == [0, 1]


def test_place_settles_when_settle_was_not_called():
    ex = executor(unfilled="cancel")
    place_at(ex, TUE, ("A", 1.0))
    at = close_at(WED)
    assert ex.place([Order(1, "A", 2.0, at, THU)], at) == 1  # the Tuesday order, cancelled here
    assert [o.decision for o in ex.pending()["A"]] == [1]
    ex = executor()
    place_at(ex, TUE, ("A", 1.0))
    assert ex.place([Order(1, "A", 2.0, at, THU)], at) == 0  # carried: the Wednesday close is in
    assert [o.decision for o in ex.pending()["A"]] == [0, 1]


def test_fifo_fills_both_orders_on_one_mark():
    ex = two_pending(executor())
    led = ledger_with("A")
    ev = late_mark("A", THU)
    led.apply(ev)
    trades = ex.on_mark(ev, led)
    assert [t.units for t in trades] == [1.0, -0.2] and [t.decision for t in trades] == [0, 1]
    assert [t.session for t in trades] == [THU, THU] and ex.pending() == {}
    assert led.units("A") == pytest.approx(0.8, rel=1e-15)


def test_only_the_orders_the_rule_allows_fill():  # a print of WED fills the WED order, not the THU one
    ex = two_pending(executor())
    led = ledger_with("A")
    ev = late_mark("A", WED, minutes=24 * 60 + 60)  # known after the Thursday decision too
    led.apply(ev)
    assert [t.decision for t in ex.on_mark(ev, led)] == [0]
    assert [o.decision for o in ex.pending()["A"]] == [1]


def test_fills_on_one_mark_pay_the_cost_of_their_net():
    class Book:
        def cost_bp(self, e):
            return 10.0

    ex = two_pending(executor(book=Book()), units=(1.0, -0.5))
    led = ledger_with("A")
    ev = late_mark("A", THU, r=1.1)
    led.apply(ev)
    trades = ex.on_mark(ev, led)
    level = led.level("A")
    assert sum(t.cost for t in trades) == pytest.approx(abs(0.5 * level) * 10.0 / 1e4, rel=1e-15)  # the net


def test_batched_fills_equal_one_by_one_to_the_bit():
    from quant_lab.backtest.instruments import MarkBatch

    def run(batched):
        ex = executor()
        place_at(ex, TUE, ("A", 1.0), ("B", 2.0), ("C", -1.0), index=0)
        place_at(ex, WED, ("A", -0.3), ("C", 0.7), index=1)
        led = ledger_with("A", "B", "C")
        evs = [late_mark(e, THU, r=g) for e, g in (("A", 1.01), ("B", 0.97), ("C", 1.03))]
        b = MarkBatch(evs)
        if batched:
            led.apply_marks(b)
            trades = ex.on_marks(b, led)
        else:
            trades = []
            for ev in evs:
                led.apply(ev)
                trades += ex.on_mark(ev, led)
        return led.cash, [led.value(e) for e in "ABC"], trades, led.attribution[THU]

    a, b = run(True), run(False)
    assert a == b
    assert [(t.entity, t.decision) for t in a[2]] == [("A", 0), ("A", 1), ("B", 0), ("C", 0), ("C", 1)]


def test_pending_units_sum():
    assert two_pending(executor()).pending_units() == {"A": pytest.approx(0.8, rel=1e-15)}


def test_unfilled_and_calendar_are_required_keywords():
    with pytest.raises(TypeError):
        DefaultExecutor(AvailabilityRule(), None, calendar=XNYS)
    with pytest.raises(TypeError):
        DefaultExecutor(AvailabilityRule(), None, unfilled="cancel")
    with pytest.raises(QuantLabError, match="bad_unfilled"):
        DefaultExecutor(AvailabilityRule(), None, calendar=XNYS, unfilled="keep")
    with pytest.raises(QuantLabError, match="bad_calendar"):
        DefaultExecutor(AvailabilityRule(), None, calendar=TradingCalendar("XLON"), unfilled="cancel")
    with pytest.raises(TypeError):
        get_executor("default", AvailabilityRule())


def test_stale_cancels_every_order_of_the_entity():
    ex = two_pending(executor())
    assert ex.cancel("A", "stale", close_at(THU)) == 2
    assert ex.counters["cancelled_stale"] == 2 and ex.pending() == {}
    assert ex.cancel("A", "stale", close_at(THU)) == 0


# ---------------------------------------------------------------- one booking per entity and mark


class _Bp10:
    def cost_bp(self, e):
        return 10.0


def test_orders_filling_on_one_mark_book_once_at_the_net_units():
    """Two orders of A fill on one mark: one booking of the net units, its cost on the net value, split between
    the two records in proportion to their units."""
    ex = two_pending(executor(book=_Bp10()), units=(1.0, -0.5))
    led = ledger_with("A")
    ev = late_mark("A", THU, r=1.1)
    led.apply(ev)
    trades = ex.on_mark(ev, led)
    level = led.level("A")
    net_cost = abs(0.5 * level) * 10.0 / 1e4
    assert sum(t.cost for t in trades) == pytest.approx(net_cost, rel=1e-15)
    assert [t.cost for t in trades] == pytest.approx([net_cost * 1.0 / 1.5, net_cost * 0.5 / 1.5], rel=1e-15)
    assert [t.value for t in trades] == pytest.approx([1.0 * level, -0.5 * level], rel=1e-15)
    assert led.cash == 100.0 - 0.5 * level - net_cost and led.units("A") == pytest.approx(0.5, rel=1e-15)


def test_a_buy_and_a_sell_netting_to_zero_cost_nothing():
    ex = two_pending(executor(book=_Bp10()), units=(1.0, -1.0))
    led = ledger_with("A")
    ev = late_mark("A", THU)
    led.apply(ev)
    trades = ex.on_mark(ev, led)
    assert [t.cost for t in trades] == [0.0, 0.0] and led.cash == 100.0 and led.value("A") == 0.0


def test_a_fill_at_a_session_after_its_first_is_counted():
    ex = executor()
    place_at(ex, TUE, ("A", 1.0))  # first session WED; the THU print comes first
    led = ledger_with("A")
    ev = late_mark("A", THU)
    led.apply(ev)
    (t,) = ex.on_mark(ev, led)
    assert t.session == THU and ex.counters["filled_after_first_session"] == 1


@pytest.mark.parametrize("cal", ["24/7", "XSWX", "BVMF", "XLON", "XPAR"])
def test_every_fix_the_refusal_names_clears_it(cal):
    from quant_lab.backtest.execution import check_orders_can_fill

    end = date(2015, 3, 31)
    s = _daily_sheet(cal, end=end, time="16:00", availability={"cutoff_local": "16:00"})
    with pytest.raises(QuantLabError, match=r"^\[orders_cannot_fill\]") as e:
        check_orders_can_fill(s)
    msg = str(e.value)
    assert "set execution.availability.cutoff_local to close" in msg and "cutoff_local to 00:00" not in msg
    assert (
        "leave schedule.time and execution.availability.cutoff_local at close" in msg
        and "decide less often" in msg
    )
    fixed = (
        _daily_sheet(cal, end=end, time="16:00", availability={"cutoff_local": "close"}),
        _daily_sheet(cal, end=end),
        _daily_sheet(cal, end=end, time="16:00", availability={"cutoff_local": "16:00"}, weekly="tue"),
    )
    for f in fixed:
        assert check_orders_can_fill(f) == ()


def test_the_lag_fix_comes_first_and_clears_it():
    from quant_lab.backtest.execution import check_orders_can_fill

    s = _daily_sheet("XNYS", end=date(2015, 3, 31), availability={"lag_sessions": 1})
    with pytest.raises(QuantLabError) as e:
        check_orders_can_fill(s)
    assert str(e.value).split("; ")[-1].startswith("set execution.availability.lag_sessions to 0")
    assert check_orders_can_fill(_daily_sheet("XNYS", end=date(2015, 3, 31))) == ()


def test_a_short_period_is_disclosed_not_refused():
    from quant_lab.backtest.execution import ORDERS_REPLACED_REFUSE_MIN, check_orders_can_fill

    assert ORDERS_REPLACED_REFUSE_MIN == 5
    s = _daily_sheet("XLON", start=date(2015, 1, 5), end=date(2015, 1, 7), time="16:00",
                     availability={"cutoff_local": "16:00"})  # fmt: skip
    assert len(check_orders_can_fill(s)) == 2  # every one, but fewer than five
    s = _daily_sheet("XLON", start=date(2015, 1, 5), end=date(2015, 1, 12), time="16:00",
                     availability={"cutoff_local": "16:00"})  # fmt: skip
    with pytest.raises(QuantLabError, match="orders_cannot_fill"):
        check_orders_can_fill(s)


def test_a_tie_between_closes_goes_to_the_earlier(monkeypatch):
    from datetime import time

    from quant_lab.backtest import schedule

    days = [date(2024, 1, 2), date(2024, 1, 3)]
    late = {days[0]: time(17, 30), days[1]: time(16, 30)}

    class Cal:
        tz = UTC

        def __init__(self, name):
            pass

        def sessions_in_range(self, a, b):
            return days

        def close_utc(self, d):
            return datetime.combine(d, late[d], UTC)

    monkeypatch.setattr(schedule, "TradingCalendar", Cal)
    assert schedule.regular_close("X", days[0], days[1]) == time(16, 30)
