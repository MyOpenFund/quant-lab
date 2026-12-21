"""Ledger identity and batch path (plan 2b-1, Task 6)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quant_lab.backtest.accounting import Ledger
from quant_lab.backtest.instruments import FirstMark, MarkCorrection, NewMark, SegmentDelta
from quant_lab.backtest.universe import DelistingPolicy
from quant_lab.errors import QuantLabError

AT = datetime(2024, 1, 2, 21, tzinfo=UTC)
DAY0 = date(2024, 1, 2)
ENTS = ["A", "B", "C"]

steps = st.lists(
    st.tuples(
        st.sampled_from(["mark", "trade", "corr", "delta", "accrue", "delist"]),
        st.sampled_from(ENTS),
        st.floats(0.5, 1.5),
        st.floats(-2.0, 2.0),
    ),
    max_size=40,
)


def replay(seq, led: Ledger) -> None:
    marks = {e: DAY0 for e in ENTS}
    for e in ENTS:
        led.apply(FirstMark(e, AT, DAY0, 100.0, AT))
    day = DAY0
    for op, e, r, x in seq:
        if op == "mark":
            day += timedelta(days=1)
            led.apply(NewMark(e, AT, day, marks[e], r, 100.0, AT))
            marks[e] = day
        elif op == "trade":
            led.trade(e, x, AT, marks[e], 5.0)
        elif op == "corr":
            led.apply(MarkCorrection(e, AT, marks[e], r))
        elif op == "delta":
            led.apply(SegmentDelta(e, AT, DAY0, marks[e], marks[e], x / 10, "late_action"))
        elif op == "accrue":
            led.accrue(marks[e], AT, 1, abs(x))
        else:
            led.delist(e, AT, marks[e], DelistingPolicy())


@settings(max_examples=300, deadline=None)
@given(steps)
def test_identity_holds(seq):
    led = Ledger(10.0)
    replay(seq, led)
    led.check_identity()


@settings(max_examples=200, deadline=None)
@given(st.lists(st.tuples(st.sampled_from(ENTS), st.floats(0.5, 1.5)), max_size=20))
def test_vectorised_marks_equal_scalar(batch):
    def fresh():
        led = Ledger(10.0)
        for e in ENTS:
            led.apply(FirstMark(e, AT, DAY0, 100.0, AT))
            led.trade(e, 1.0, AT, DAY0, None)
        return led

    evs, day, marks = [], DAY0, dict.fromkeys(ENTS, DAY0)
    for e, r in batch:
        day += timedelta(days=1)
        evs.append(NewMark(e, AT, day, marks[e], r, 100.0, AT))
        marks[e] = day
    a, b = fresh(), fresh()
    a.apply_marks(evs)
    for ev in evs:
        b.apply(ev)
    assert a.state(AT) == b.state(AT)


def test_leak_is_caught(monkeypatch):
    led = Ledger(1.0)
    led.apply(FirstMark("A", AT, DAY0, 100.0, AT))
    real = Ledger.trade

    def leaky(self, e, units, at, session, cost_bp):
        booking = real(self, e, units, at, session, cost_bp)
        self.cash += booking.value  # the trade no longer debits cash
        return booking

    monkeypatch.setattr(Ledger, "trade", leaky)
    led.trade("A", 0.5, AT, DAY0, None)
    with pytest.raises(QuantLabError, match="ledger_identity"):
        led.check_identity()
