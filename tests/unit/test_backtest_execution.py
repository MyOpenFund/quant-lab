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


def setup(units=1.0, at=None, first_session=None):
    led = Ledger(100.0)
    led.apply(FirstMark("A", close_at(MON), MON, 10.0, close_at(MON)))
    ex = DefaultExecutor(AvailabilityRule())
    t = at or close_at(TUE) - timedelta(minutes=1) + timedelta(minutes=1)  # Tue 16:00 New York
    fs = first_session or AvailabilityRule().first_tradable_session(t)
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
    assert ex.on_mark(mark(TUE, known=t, observed=t), led) is None and "A" in ex.pending()


def test_fill_on_an_ex_date_close_earns_no_dividend():  # bought at the ex-date close: value after fill == tau
    led, ex, _ = setup(units=2.0)
    tr = feed(led, ex, mark(WED, r=1.05))  # the growth to WED holds a dividend; the order was not in yet
    assert led.value("A") == pytest.approx(tr.value) and tr.value == pytest.approx(2.0 * 1.05)


def test_fill_on_a_split_close_keeps_units_consistent():
    led, ex, _ = setup(units=3.0)
    feed(led, ex, mark(WED, r=0.5, value=5.0))
    assert led.units("A") == pytest.approx(3.0)


def test_unfilled_order_cancelled_at_next_decision_and_counted():
    _led, ex, _ = setup()
    t_next = close_at(TUE) + timedelta(days=7)
    assert ex.place([Order(1, "A", 1.0, t_next, FRI)], t_next) == 1
    assert ex.counters["unfilled_orders"] == 1 and ex.pending()["A"].decision == 1


def test_order_on_stale_or_delisted_entity_cancelled():
    _led, ex, t = setup()
    assert ex.cancel("A", "stale", t) and ex.counters["cancelled_stale"] == 1 and "A" not in ex.pending()
    assert not ex.cancel("A", "delisted", t)


def test_same_instant_prices_fill_in_session_order():
    led, ex, _ = setup()
    k = close_at(FRI)
    fills = [f for f in (feed(led, ex, mark(WED, TUE, known=k)), feed(led, ex, mark(THU, WED, known=k))) if f]
    assert [f.session for f in fills] == sorted(f.session for f in fills) and len(fills) == 1


def test_unknown_executor_refused():
    with pytest.raises(QuantLabError, match="unknown_executor"):
        get_executor("fancy", AvailabilityRule())
    assert isinstance(get_executor("default", AvailabilityRule()), DefaultExecutor)


@settings(max_examples=150, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 10), st.integers(-30, 600), st.integers(0, 300)), min_size=1, max_size=15),
       st.integers(-300, 300))  # fmt: skip
def test_fill_never_precedes_its_decision(stream, minutes):
    t = close_at(TUE) + timedelta(minutes=minutes)
    led, ex, _ = setup(at=t, first_session=AvailabilityRule().first_tradable_session(t))
    prev, fills = MON, []
    for day_offset, known_min, obs_back in sorted(stream):
        s = MON + timedelta(days=day_offset)
        if s.weekday() >= 5 or s <= prev:
            continue
        known = close_at(s) + timedelta(minutes=known_min)
        observed = min(known, close_at(s)) - timedelta(minutes=obs_back)
        f = feed(led, ex, mark(s, prev, known=known, observed=observed))
        prev = s
        if f:
            fills.append(f)
    assert all(f.fill_at > f.decision_at and f.observed_at > f.decision_at for f in fills)
