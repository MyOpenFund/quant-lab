"""Orders and the next_close executor (plan 2b-1, Task 7)."""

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

TUE, WED, THU, FRI = date(2024, 1, 9), date(2024, 1, 10), date(2024, 1, 11), date(2024, 1, 12)
MON = date(2024, 1, 8)


def setup(units=1.0, at=None, first_session=None, rule=None):
    led = Ledger(100.0)
    led.apply(FirstMark("A", close_at(MON), MON, 10.0, close_at(MON)))
    rule = rule or AvailabilityRule()
    ex = DefaultExecutor(rule)
    t = at or close_at(TUE)  # Tue 16:00 New York
    fs = first_session or rule.first_tradable_session(t)
    ex.place([Order(0, "A", units, t, fs)], t)
    return led, ex, t


def mark(s, prev=MON, r=1.0, known=None, observed=None, value=10.0):
    k = known or close_at(s)
    return NewMark("A", k, s, prev, r, value, observed or close_at(s))


def feed(led, ex, ev):
    led.apply(ev)
    return ex.on_mark(ev, led)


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
    _led, ex, _ = setup()
    t_next = close_at(TUE) + timedelta(days=7)
    fs = AvailabilityRule().first_tradable_session(t_next)
    assert ex.place([Order(1, "A", 1.0, t_next, fs)], t_next) == 1
    assert ex.counters["unfilled_orders"] == 1 and ex.pending()["A"].decision == 1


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
        get_executor("fancy", AvailabilityRule())
    assert isinstance(get_executor("default", AvailabilityRule()), DefaultExecutor)


# ---------------------------------------------------------------- Task 7 review fixes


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
