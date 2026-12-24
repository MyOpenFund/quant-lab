"""The ledger: closed forms."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from quant_lab.backtest.accounting import CashTerms, Ledger
from quant_lab.backtest.instruments import FirstMark, MarkCorrection, NewMark, OlderCorrection, SegmentDelta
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


def test_correction_reprices_a_fill_at_the_mark_at_constant_units():
    led = ledger_with()
    led.apply(mark("A", S[0], S[1], 1.0))  # V_into(m) = 100
    led.trade("A", 50.0, AT, S[1], None)  # buy 50 units at m
    cash, pnl = led.cash, led.attribution[S[1]]
    led.apply(MarkCorrection("A", AT, S[1], 1.02))
    assert led.value("A") == pytest.approx(153.0) and led.units("A") == pytest.approx(150.0)
    assert led.cash - cash == pytest.approx(-1.0)  # the 50 bought cost 51 at the corrected price
    assert led.attribution[S[1]] - pnl == pytest.approx(2.0)  # only the value held into the mark gains
    led.apply(mark("A", S[1], S[2], 1.1))
    assert led.value("A") == pytest.approx(168.3) and led.counters["fills_repriced"] == 1
    rec = led.take_interval()
    assert rec.cash_legs["repricing"] == pytest.approx(-1.0)
    assert [(x.entity, x.session) for x in rec.repriced] == [("A", S[1])]
    assert rec.repriced[0].d_value == pytest.approx(1.0) and rec.repriced[0].d_cost == 0.0
    assert rec.positions["A"]["steps"][-2] == ("c", pytest.approx(3.0))  # the position's value change
    led.check_identity()


def test_two_opposite_fills_on_one_session_reprice_cost_on_abs():
    """+0.3 and -0.1 of value at one session, ratio 10, 10 bp: the value difference on the net, the cost
    difference on the sum of the absolute values."""
    led = Ledger(initial_equity=1.0)
    led.apply(first("A"))
    led.apply(mark("A", S[0], S[1], 1.0))
    led.trade("A", 0.3, AT, S[1], 10.0)
    led.trade("A", -0.1, AT, S[1], 10.0)
    led.apply(MarkCorrection("A", AT, S[1], 10.0))
    (x,) = led.take_interval().repriced
    assert x.d_value == pytest.approx(0.2 * 9, rel=1e-12)
    assert x.d_cost == pytest.approx(0.4 * 9 * 10 / 1e4, rel=1e-12)
    assert x.d_traded == pytest.approx(0.4 * 9, rel=1e-12)
    assert led.value("A") == pytest.approx(2.0, rel=1e-12)
    led.check_identity()


@pytest.mark.parametrize("fix", [1.1, 10.0, 0.5])
def test_a_full_sale_at_the_corrected_mark_stays_closed(fix):
    """7beb545 left a short (fix above 1) or a long (below 1) after the correction of a full sale's mark."""
    led = ledger_with()
    led.apply(mark("A", S[0], S[1], 1.2))
    led.trade("A", -led.units("A"), AT, S[1], 10.0)
    assert led.value("A") == 0.0
    cash = led.cash
    led.apply(MarkCorrection("A", AT, S[1], fix))
    assert led.value("A") == 0.0
    assert led.cash - cash == pytest.approx(120.0 * (fix - 1.0) * (1 - 10 / 1e4), rel=1e-12)
    led.check_identity()


def test_an_older_correction_reprices_the_fill_and_moves_the_held_value_back():
    """A fill at S[1] (50 units bought next to 100 held), its print corrected by 2 after the mark moved to S[2]:
    the value does not change (it telescoped at S[2]), cash pays for the fill, and the attribution of the value
    held through S[1] moves from S[2] back to S[1]."""
    led = ledger_with()
    led.apply(mark("A", S[0], S[1], 0.5))  # the bad print: V_into(S[1]) = 50
    led.trade("A", 50.0, AT, S[1], 10.0)  # 50 units at 0.5: tau = 25
    led.apply(mark("A", S[1], S[2], 2.4))  # the true growth from S[0] is 1.2: V = 75 x 2.4 = 180
    v, cash = led.value("A"), led.cash
    att1, att2 = led.attribution[S[1]], led.attribution[S[2]]
    led.apply(OlderCorrection("A", AT, S[1], 2.0, S[2]))
    assert led.value("A") == v and led.level("A") == pytest.approx(1.2)
    d, dc = 25.0, 25.0 * 10 / 1e4
    assert led.cash - cash == pytest.approx(-(d + dc), rel=1e-12)
    assert led.attribution[S[1]] - att1 == pytest.approx(50.0 - dc, rel=1e-12)  # x = V_into (ratio - 1)
    assert led.attribution[S[2]] - att2 == pytest.approx(-50.0 - d, rel=1e-12)
    assert led.counters["fills_repriced"] == 1
    rec = led.take_interval()
    assert rec.cash_legs["repricing"] == pytest.approx(-(d + dc), rel=1e-12)
    assert led._level_at(0, S[1]) == pytest.approx(1.0) and led._v_after[
        led._row_of[S[1]], 0
    ] == pytest.approx(150.0)
    led.check_identity()


def test_an_older_correction_without_ratio_books_nothing():
    led = ledger_with()
    led.apply(mark("A", S[0], S[1], 0.5))
    led.apply(mark("A", S[1], S[2], 2.4))
    cash, att = led.cash, dict(led.attribution)
    led.apply(OlderCorrection("A", AT, S[1], None, None))
    assert led.cash == cash and dict(led.attribution) == att and not led.counters.get("fills_repriced")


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


# --- re-pricing against a truth ledger ------------------------------------------------------------------------

POL = DelistingPolicy(stale_sessions=2)


def _pair(bad_growth, true_growth, *, sell=None):
    """Two ledgers: ``A`` held at 100, a mark of S[1] with growth ``bad_growth`` (the truth ``true_growth``), 50
    units bought there (or ``sell`` of the units sold); both then delisted at S[3] at that mark."""
    out = []
    for g in (bad_growth, true_growth):
        led = ledger_with()
        led.apply(mark("A", S[0], S[1], g))
        led.trade("A", 50.0 if sell is None else -sell, AT, S[1], 10.0)
        led.delist("A", AT, S[3], POL)
        out.append(led)
    return out


@pytest.mark.parametrize("sell", [None, 30.0])
def test_a_correction_of_a_delisted_holdings_fill_reprices_it(sell):
    """A fill (a buy, or a partial sale) at the last print, then delisted at its stale mark, then the print
    corrected while delisted: cash, the exit value and every session's attribution equal the truth's."""
    bad, truth = _pair(0.1, 1.0, sell=sell)
    bad.apply(MarkCorrection("A", AT, S[1], 10.0))
    assert bad.counters["fills_repriced"] == 1
    assert bad.cash == pytest.approx(truth.cash, rel=1e-12) and bad.exit_value("A") == pytest.approx(
        truth.exit_value("A"), rel=1e-12
    )
    for s in S:
        assert bad.attribution.get(s, 0.0) == pytest.approx(
            truth.attribution.get(s, 0.0), rel=1e-12, abs=1e-12
        ), s
    for led in (bad, truth):  # prices resume: the reversal books the same
        led.apply(mark("A", S[1], S[4], 1.05))
        led.check_identity()
    assert bad.cash == pytest.approx(truth.cash, rel=1e-12)
    assert bad.attribution[S[4]] == pytest.approx(truth.attribution[S[4]], rel=1e-12)


def test_a_position_sold_before_an_older_correction():
    """Bought at a bad print at S[1], sold whole at S[2], the S[1] print corrected after: the position stays at 0
    and cash and attribution are the truth's."""
    leds = []
    for g in (0.1, 1.0):
        led = ledger_with()
        led.apply(mark("A", S[0], S[1], g))
        led.trade("A", 50.0, AT, S[1], 10.0)
        led.apply(mark("A", S[1], S[2], 1.1 / g))
        led.trade("A", -led.units("A"), AT, S[2], 10.0)
        leds.append(led)
    bad, truth = leds
    bad.apply(OlderCorrection("A", AT, S[1], 10.0, S[2]))
    assert bad.value("A") == 0.0 and bad.cash == pytest.approx(truth.cash, rel=1e-12)
    for s in S[:3]:
        assert bad.attribution[s] == pytest.approx(truth.attribution[s], rel=1e-12, abs=1e-12), s
    bad.check_identity()


# --- the tracker and the ledger together, against the truth (each scenario's prints replaced by their last
# version, repeats dropped) ---------------------------------------------------------------------------------------

_SS = [date(2024, 1, 2) + __import__("datetime").timedelta(days=d) for d in range(40)]
_BASE = [("p", 0, 100.0), ("t", 0, 2.0)]  # two units held (level 1 at the first mark)
_DV = [("div", 1, 2.0)]
SCENARIOS = {
    "buy at a bad stale mark, corrected while delisted, resume": _BASE + [("p", 1, 10.1), ("t", 1, 3.0), ("d", 4),
                                                                          ("p", 1, 101.0), ("p", 6, 104.0)],
    "the same, corrected after the resume": _BASE + [("p", 1, 10.1), ("t", 1, 3.0), ("d", 4), ("p", 6, 104.0),
                                                     ("p", 1, 101.0)],
    "partial sale at the bad mark, two corrections while delisted": _BASE + [("p", 1, 10.1), ("t", 1, -0.5), ("d", 4),
                                                                             ("p", 1, 50.0), ("p", 1, 101.0)],
    "short at the bad stale mark": [("p", 0, 100.0), ("p", 1, 10.1), ("t", 1, -3.0), ("d", 4), ("p", 1, 101.0),
                                    ("p", 6, 104.0)],
    "resume, resume print corrected": _BASE + [("p", 1, 10.1), ("t", 1, 3.0), ("d", 4), ("p", 1, 101.0),
                                               ("p", 6, 52.0), ("p", 6, 104.0)],
    "resume, re-bought, old stale mark corrected": _BASE + [("p", 1, 10.1), ("t", 1, 3.0), ("d", 4), ("p", 6, 104.0),
                                                            ("t", 6, 1.0), ("p", 1, 101.0)],
    "dividend on s, after the next print, fills at s and the next": _DV + _BASE + [
        ("p", 1, 10.1), ("t", 1, 3.0), ("p", 2, 102.0), ("t", 2, 1.5), ("p", 1, 101.0), ("p", 3, 103.0)],
    "dividend on s, held, corrected after a later print": _DV + _BASE + [("p", 1, 10.1), ("p", 2, 102.0),
                                                                        ("p", 3, 103.0), ("p", 1, 101.0)],
    "dividend on s, bought at s, ten times too high": _DV + [("p", 0, 100.0), ("p", 1, 1010.0), ("t", 1, 3.0),
                                                            ("p", 2, 102.0), ("p", 3, 103.0), ("p", 1, 101.0)],
    "dividend on s and a split on the next mark": _DV + [("split", 2, 2.0)] + _BASE + [
        ("p", 1, 10.1), ("t", 1, 3.0), ("p", 2, 51.0), ("t", 2, 1.5), ("p", 1, 101.0), ("p", 3, 51.5)],
    "dividend on s, delisted at the next mark, s corrected, resume": _DV + _BASE + [
        ("p", 1, 10.1), ("t", 1, 3.0), ("p", 2, 102.0), ("t", 2, 1.0), ("d", 5), ("p", 1, 101.0), ("p", 7, 105.0)],
    "dividend on s, two older corrections": _DV + _BASE + [("p", 1, 10.1), ("t", 1, 3.0), ("p", 2, 102.0),
                                                          ("p", 1, 50.0), ("p", 1, 101.0), ("p", 3, 103.0)],
    "dividend on s, s corrected, then the next mark": _DV + _BASE + [
        ("p", 1, 10.1), ("t", 1, 3.0), ("p", 2, 51.0), ("t", 2, 1.0), ("p", 1, 101.0), ("p", 2, 102.0),
        ("p", 3, 103.0)],
    "short, delisted, the resume print the stale mark of a second delisting, corrected while delisted": [
        ("p", 0, 100.0), ("t", 0, -2.0), ("p", 1, 101.0), ("d", 4), ("p", 6, 52.0), ("t", 6, -1.0), ("d", 9),
        ("p", 6, 104.0)],
    "dividend on the exit mark, corrected after the resume": _DV + _BASE + [
        ("p", 1, 10.1), ("t", 1, 3.0), ("d", 4), ("p", 6, 104.0), ("p", 1, 101.0), ("p", 7, 105.0)],
    "late dividend known between the bad print and its correction": _BASE + [
        ("p", 1, 10.1), ("t", 1, 3.0), ("div", 1, 2.0), ("p", 1, 101.0), ("p", 2, 102.0)],
}  # fmt: skip


def _play(steps, truth):
    from backtest_world import World
    from quant_lab.backtest.instruments import InstrumentBook, MarkTracker, _State

    final = {stp[1]: stp[2] for stp in steps if stp[0] == "p"}
    book = InstrumentBook.from_sheet(World(("A",)).sheet())
    tracker, led = MarkTracker(book), Ledger(1000.0)
    st = tracker._st["A"] = _State("stock", "price")
    book._assign("stock", "A", AT)
    seen: set[int] = set()
    for stp in steps:
        out = []
        if stp[0] == "p":
            i, v = stp[1], stp[2]
            if truth:
                if i in seen:
                    continue
                v = final[i]
            seen.add(i)
            out = tracker._on_value(st, "A", _SS[i], v, AT, AT)
        elif stp[0] in ("div", "split"):
            out = tracker._on_action(
                st, "A", "dividends" if stp[0] == "div" else "splits", _SS[stp[1]], stp[2], AT
            )
        elif stp[0] == "t":
            led.trade("A", stp[2], AT, _SS[stp[1]], 10.0)
        else:
            led.delist("A", AT, _SS[stp[1]], POL)
        for ev in out:
            led.apply(ev)
        led.check_identity()
    return led


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_tracker_and_ledger_against_the_truth(name):
    bad, truth = _play(SCENARIOS[name], False), _play(SCENARIOS[name], True)

    def held(led):
        return led.exit_value("A") if led.is_delisted("A") else led.value("A")

    assert bad.cash == pytest.approx(truth.cash, rel=1e-12, abs=1e-9)
    assert held(bad) == pytest.approx(held(truth), rel=1e-12, abs=1e-12)
    for s in _SS:
        assert bad.attribution.get(s, 0.0) == pytest.approx(truth.attribution.get(s, 0.0), abs=1e-9), s


def test_a_late_dividend_through_a_bad_print_keeps_its_cash():
    """A dividend known after its ex-date was booked went to cash, grown through the bad print then booked: the
    position is the truth's, the cash keeps that growth (a documented limit)."""
    steps = _BASE + [
        ("p", 1, 10.1),
        ("t", 1, 3.0),
        ("p", 2, 102.0),
        ("div", 1, 2.0),
        ("p", 1, 101.0),
        ("p", 3, 103.0),
    ]
    bad, truth = _play(steps, False), _play(steps, True)
    assert bad.value("A") == pytest.approx(truth.value("A"), rel=1e-12)
    assert bad.cash != pytest.approx(truth.cash, rel=1e-6)


@pytest.mark.parametrize(
    "v0, g1, u, fix, g2",
    [
        (0.971, 1.163, 0.188, 2.618, 0.962),
        (0.505, 0.994, 0.078, 2.766, 1.094),
        (0.85, 1.045, 0.26, 0.423, 1.002),
    ],
)  # cases where start * fix differs from start + (start * fix - start) in the last bit
def test_a_corrected_value_replays_to_the_bit_and_a_full_close_stays_closed(v0, g1, u, fix, g2):
    """The journal walks ``start + (new - start)``: the ledger's value is that sum, so a later full close
    leaves exactly 0 in the walk too."""
    from quant_lab.backtest.journal import _walk

    led = ledger_with(value=v0)
    led.apply(mark("A", S[0], S[1], g1))
    led.trade("A", u, AT, S[1], None)  # a fill at the mark: re-priced, new = start * fix
    led.apply(MarkCorrection("A", AT, S[1], fix))
    led.apply(mark("A", S[1], S[2], g2))
    led.trade("A", -led.units("A"), AT, S[2], None)
    assert led.value("A") == 0.0
    rec = led.take_interval()
    p = rec.positions["A"]
    assert _walk(p["start"], p["steps"])[0] == 0.0


def test_level_changes_are_recorded_with_their_place_among_the_growths():
    """A correction changes the level without a growth: the interval records it after the growths booked before
    it, held or flat."""
    led = ledger_with(value=0.0, cash=1.0)
    led.apply(mark("A", S[0], S[1], 1.1))
    led.apply(MarkCorrection("A", AT, S[1], 2.0))  # flat: no step, the level moves
    led.apply(mark("A", S[1], S[2], 1.05))
    rec = led.take_interval()
    assert rec.levels == {"A": [(1, 2.0)]}
    assert led.level("A") == pytest.approx(1.1 * 2.0 * 1.05, rel=1e-15)
