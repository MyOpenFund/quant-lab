"""The ledger: closed forms."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from quant_lab.backtest.accounting import CashTerms, Ledger
from quant_lab.backtest.instruments import FirstMark, MarkCorrection, NewMark, SegmentDelta
from quant_lab.backtest.universe import DelistingPolicy
from quant_lab.errors import QuantLabError

S = [date(2024, 1, d) for d in (2, 3, 4, 5, 8, 9, 10)]
AT = datetime(2024, 1, 2, 21, tzinfo=UTC)


def first(e, s=S[0]):
    return FirstMark(e, AT, s, 100.0, AT)


def mark(e, prev, s, r):
    return NewMark(e, AT, s, prev, r, 100.0 * r, AT)


def ledger_with(e="A", value=100.0, cash=0.0, **terms):
    led = Ledger(initial_equity=value + cash, terms=CashTerms(**terms))
    led.apply(first(e))
    led.trade(e, value, AT, S[0], None)  # L = 1 at the first mark: units = value
    return led


def test_new_mark_grows_value_and_level():
    led = ledger_with()
    led.apply(mark("A", S[0], S[1], 1.1))
    assert (led.value("A"), led.level("A")) == (pytest.approx(110.0), pytest.approx(1.1))
    led.check_identity()


def test_correction_applies_to_value_held_into_the_mark_only():
    led = ledger_with()
    led.apply(mark("A", S[0], S[1], 1.0))  # V_into(m) = 100
    led.trade("A", 50.0, AT, S[1], None)  # buy 50 at m
    led.apply(MarkCorrection("A", AT, S[1], 1.02))
    assert led.value("A") == pytest.approx(152.0)
    led.apply(mark("A", S[1], S[2], 1.1))
    assert led.value("A") == pytest.approx(167.2) and led.counters["fills_on_corrected_prices"] == 1
    led.check_identity()


def test_segment_delta_credits_cash_on_its_session():
    led = ledger_with(value=200.0)
    led.apply(mark("A", S[0], S[2], 1.0))
    cash0 = led.cash
    led.apply(SegmentDelta("A", AT, S[0], S[2], S[1], 0.01, "late_action"))
    assert led.cash - cash0 == pytest.approx(2.0) and led.attribution[S[1]] == pytest.approx(2.0)
    led.check_identity()


def test_late_split_grows_with_the_instrument():
    led = ledger_with()
    led.apply(mark("A", S[0], S[1], 0.5))  # unknown 2:1 split: booked 50
    led.apply(mark("A", S[1], S[2], 1.1))
    led.apply(SegmentDelta("A", AT, S[0], S[1], S[1], 0.5, "late_action"))
    assert led.equity == pytest.approx(110.0)
    led.check_identity()


def test_late_split_on_a_closed_position():
    led = ledger_with()
    led.apply(mark("A", S[0], S[1], 0.5))
    led.apply(mark("A", S[1], S[2], 1.1))
    led.trade("A", -led.units("A"), AT, S[2], None)  # sold at that mark
    cash_after_sale = led.cash
    led.apply(mark("A", S[2], S[3], 1.2))
    led.apply(SegmentDelta("A", AT, S[0], S[1], S[1], 0.5, "late_action"))
    assert led.cash - cash_after_sale == pytest.approx(55.0)
    led.check_identity()


def test_cash_interest_actual_365():
    led = Ledger(1.0)
    led.accrue(date(2024, 1, 8), AT, 3, 5.0)  # Fri -> Mon
    assert led.cash == pytest.approx(1.0 + 0.05 * 3 / 365)
    led.check_identity()


def test_accrual_uses_balances_carried_into_the_instant():
    led = Ledger(1.0)
    led.apply(first("A"))
    led.accrue(S[1], AT, 1, 5.0)
    led.trade("A", 0.5, AT, S[1], None)
    assert led.take_interval().cash_legs["interest"] == pytest.approx(1.0 * 0.05 / 365)


def test_negative_cash_pays_rate_plus_spread():
    led = Ledger(-1.0)
    led.accrue(S[1], AT, 1, 5.0)
    assert led.cash == pytest.approx(-1.0 - 0.055 / 365)


def test_short_borrow():
    led = Ledger(1.0)
    led.apply(first("A"))
    led.trade("A", -0.5, AT, S[0], None)
    led.accrue(S[1], AT, 1, None)
    assert led.take_interval().cash_legs["borrow"] == pytest.approx(-0.5 * 0.0025 / 365)
    assert led.counters["cash_rate_missing_days"] == 1


def test_short_through_a_dividend_pays_it():  # short V=-100, price flat, dividend 1 per raw 100: R = 1.01
    led = Ledger(200.0)
    led.apply(first("A"))
    led.trade("A", -100.0, AT, S[0], None)
    led.apply(mark("A", S[0], S[1], 1.01))
    assert led.value("A") == pytest.approx(-101.0)
    led.check_identity()


def test_costs_one_way_bp():
    led = Ledger(1.0)
    led.apply(first("A"))
    assert led.trade("A", 0.4, AT, S[0], 5.0).cost == pytest.approx(0.0002)
    led.check_identity()


def test_delisting_long_minus_30_and_reversal():
    led = ledger_with(value=1.0)
    cash0 = led.cash
    led.delist("A", AT, S[1], DelistingPolicy(5, -0.30, 0.0))
    cash_after_exit = led.cash
    led.apply(mark("A", S[0], S[2], 0.9))  # prices resume
    assert (cash_after_exit - cash0, led.cash - cash_after_exit) == (pytest.approx(0.7), pytest.approx(0.2))
    assert led.value("A") == 0.0
    led.check_identity()


def test_delisting_short_zero_and_reversal():
    led = Ledger(2.0)
    led.apply(first("A"))
    led.trade("A", -1.0, AT, S[0], None)
    cash0 = led.cash
    led.delist("A", AT, S[1], DelistingPolicy(5, -0.30, 0.0))
    cash_after_exit = led.cash
    led.apply(mark("A", S[0], S[2], 1.2))
    assert (cash_after_exit - cash0, led.cash - cash_after_exit) == (pytest.approx(-1.0), pytest.approx(-0.2))
    led.check_identity()


def test_attribution_vs_booking_of_a_late_entry():
    led = ledger_with(value=200.0)
    led.apply(mark("A", S[0], S[2], 1.0))
    led.sample(AT)
    led.apply(SegmentDelta("A", AT, S[0], S[2], S[1], 0.01, "late_action"))
    led.sample(datetime(2024, 1, 5, 21, tzinfo=UTC))
    assert led.attribution[S[1]] == pytest.approx(2.0)
    assert led.booking_curve[1][1] - led.booking_curve[0][1] == pytest.approx(2.0)


def test_zero_costs_book_no_cost_leg():
    led = Ledger(1.0)
    led.apply(first("A"))
    led.trade("A", 0.5, AT, S[0], None)
    assert led.take_interval().cash_legs["costs"] == 0.0


def test_entity_codes_follow_first_marks():
    led = Ledger(1.0)
    led.apply(first("B"))
    led.apply(first("A"))
    assert led.entities == ("B", "A")


def test_interval_records_steps():
    led = ledger_with()
    led.take_interval()
    led.apply(mark("A", S[0], S[1], 1.1))
    led.trade("A", -10.0, AT, S[1], 10.0)
    rec = led.take_interval()
    pos = rec.positions["A"]
    assert pos["start"] == pytest.approx(100.0) and pos["end"] == pytest.approx(99.0)
    assert [k for k, _ in pos["steps"]] == ["g", "t"] and rec.growths["A"] == [(S[1], 1.1)]


# ---------------------------------------------------------------- Task 6 review fixes


def test_correction_of_the_stale_mark_after_delisting():  # C1
    led = ledger_with(value=100.0)
    led.apply(mark("A", S[0], S[1], 1.0))
    led.delist("A", AT, S[3], DelistingPolicy(5, -0.30, 0.0))
    led.apply(MarkCorrection("A", AT, S[1], 1.02))  # the stale mark's own price is corrected
    assert led.value("A") == 0.0
    led.delist("A", AT, S[4], DelistingPolicy(5, -0.30, 0.0))  # a second stale check: no second exit
    led.apply(mark("A", S[1], S[5], 1.0))  # prices resume flat from the corrected mark
    assert led.equity == pytest.approx(102.0)
    led.check_identity()


def test_late_action_on_a_pre_delisting_segment():  # C1
    led = ledger_with(value=100.0)
    led.apply(mark("A", S[0], S[1], 0.5))  # an unknown 2:1 split
    led.delist("A", AT, S[3], DelistingPolicy(5, -0.30, 0.0))
    led.apply(SegmentDelta("A", AT, S[0], S[1], S[1], 0.5, "late_action"))
    assert led.equity == pytest.approx(50 * 0.7 + 50.0)
    led.check_identity()


def test_late_action_on_the_resumption_segment():  # C1
    led = ledger_with(value=100.0)
    led.delist("A", AT, S[3], DelistingPolicy(5, -0.30, 0.0))
    led.apply(mark("A", S[0], S[4], 0.5))  # resumes after an unknown split
    led.apply(SegmentDelta("A", AT, S[0], S[4], S[4], 0.5, "late_action"))
    assert led.equity == pytest.approx(100.0)
    led.check_identity()


def test_close_through_float_dust_is_a_close():  # I1
    led = ledger_with(value=100.0)
    led.apply(mark("A", S[0], S[1], 1.1))
    led.trade("A", -led.units("A") * (1 - 1e-15), AT, S[1], None)
    assert led.value("A") == 0.0
    led.apply(mark("A", S[1], S[2], 1.2))
    led.apply(SegmentDelta("A", AT, S[0], S[1], S[1], 0.1, "late_action"))
    assert led.cash == pytest.approx(110.0 + 100 * 0.1)


def test_two_late_splits_on_one_holding():  # I2: cross terms
    led = ledger_with(value=100.0)
    led.apply(mark("A", S[0], S[1], 0.5))
    led.apply(mark("A", S[1], S[2], 0.5))
    led.apply(SegmentDelta("A", AT, S[0], S[1], S[1], 0.5, "late_action"))
    led.apply(SegmentDelta("A", AT, S[1], S[2], S[2], 0.5, "late_action"))
    assert led.equity == pytest.approx(100.0)
    led.check_identity()


def test_interval_lists_holdings_without_a_step():  # I3
    led = ledger_with(value=10.0)
    led.take_interval()
    rec = led.take_interval()
    assert rec.positions["A"] == {"start": 10.0, "steps": [], "end": 10.0}


def test_identity_fails_on_nan():  # I4
    led = ledger_with(value=1.0, cash=1.0)
    led.accrue(S[1], AT, 1, float("nan"))
    with pytest.raises(Exception, match="ledger_identity"):
        led.check_identity()


def test_interval_snapshot_owns_its_lists():
    led = ledger_with()
    led.apply(mark("A", S[0], S[1], 1.1))
    rec = led.take_interval()
    rec.cancelled.append(("A", "stale", AT))
    snap = rec.snapshot()
    rec.cancelled.clear()
    rec.trades.append("x")
    rec.cash_legs["costs"] = 9.0
    assert snap.cancelled == [("A", "stale", AT)] and snap.trades == [] and snap.cash_legs["costs"] == 0.0


def test_identity_scales_on_the_gross_book():
    """A 1e9 long-short book whose equity passes near zero: float error of the gross book, not of the
    equity, is what the identity allows."""
    led = Ledger(0.0)
    led.apply(FirstMark("A", AT, S[0], 100.0, AT))
    led.apply(FirstMark("B", AT, S[0], 100.0, AT))
    led.trade("A", 1e7, AT, S[0], None)
    led.trade("B", -1e7, AT, S[0], None)
    led.cash += 2.0**-24  # an error of one ulp of the 1e9 book
    led.check_identity()
    led.cash += 1.0
    with pytest.raises(QuantLabError, match="ledger_identity"):
        led.check_identity()
