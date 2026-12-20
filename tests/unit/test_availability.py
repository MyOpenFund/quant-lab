from datetime import UTC, date, datetime, time
from zoneinfo import ZoneInfo

import pytest

from quant_lab.errors import QuantLabError
from quant_lab.pit.availability import AvailabilityRule
from quant_lab.pit.calendar import TradingCalendar


def ny(y, mo, d, h=0, mi=0, s=0):
    return datetime(y, mo, d, h, mi, s, tzinfo=ZoneInfo("America/New_York"))


def test_after_cutoff_moves_to_next_session_on_dst_friday():
    r = AvailabilityRule("XNYS")
    assert r.first_tradable_session(ny(2021, 3, 12, 16, 0, 1)) == date(2021, 3, 15)
    assert r.first_tradable_session(ny(2021, 3, 12, 15, 59)) == date(2021, 3, 12)


def test_close_observed_value_never_trades_at_that_close():
    assert AvailabilityRule("XNYS").first_tradable_session(ny(2024, 5, 1, 20, 20)) == date(2024, 5, 2)


def test_weekend_and_lag():
    assert AvailabilityRule("XNYS", lag_sessions=1).first_tradable_session(ny(2024, 5, 4, 10, 0)) == date(
        2024, 5, 7
    )


def test_exactly_at_cutoff_counts_as_after():
    assert AvailabilityRule("XNYS").first_tradable_session(ny(2024, 5, 1, 16, 0)) == date(2024, 5, 2)


def test_utc_input_uses_local_time_across_dst():
    r = AvailabilityRule("XNYS")
    # 20:30 UTC = 16:30 EDT (after cutoff) in May, but 15:30 EST (before) in January
    assert r.first_tradable_session(datetime(2024, 5, 1, 20, 30, tzinfo=UTC)) == date(2024, 5, 2)
    assert r.first_tradable_session(datetime(2024, 1, 3, 20, 30, tzinfo=UTC)) == date(2024, 1, 3)


def test_naive_refused():
    with pytest.raises(QuantLabError, match=r"\[naive_datetime\]"):
        AvailabilityRule("XNYS").first_tradable_session(datetime(2024, 5, 1, 10, 0))


def test_calendar_basics():
    c = TradingCalendar("XNYS")
    assert c.is_session(date(2024, 5, 3)) and not c.is_session(date(2024, 5, 4))
    assert c.next_session(date(2024, 5, 3)) == date(2024, 5, 6)
    assert c.next_session(date(2024, 5, 4)) == date(2024, 5, 6)
    assert c.close_utc(date(2024, 5, 3)) == datetime(2024, 5, 3, 20, 0, tzinfo=UTC)
    assert c.close_utc(date(2024, 1, 3)).hour == 21


def test_errors():
    with pytest.raises(QuantLabError, match=r"\[unknown_calendar\]"):
        TradingCalendar("NOPE")
    with pytest.raises(QuantLabError, match=r"\[calendar_out_of_range\]"):
        TradingCalendar("XNYS").is_session(date(1980, 1, 1))
    with pytest.raises(QuantLabError, match=r"\[calendar_out_of_range\]"):
        TradingCalendar("XNYS").next_session(date(2100, 1, 1))


def test_bad_lag():
    with pytest.raises(QuantLabError):
        AvailabilityRule("XNYS", lag_sessions=-1)


def test_cutoff_param():
    r = AvailabilityRule("XNYS", cutoff_local=time(9, 0))
    assert r.first_tradable_session(ny(2024, 5, 1, 10, 0)) == date(2024, 5, 2)


def test_early_close_uses_close_time():
    r = AvailabilityRule("XNYS")  # 2024-11-29 closes 13:00 ET
    assert r.first_tradable_session(ny(2024, 11, 29, 12, 59)) == date(2024, 11, 29)
    assert r.first_tradable_session(ny(2024, 11, 29, 13, 0, 0)) == date(2024, 12, 2)
    assert r.first_tradable_session(ny(2024, 11, 29, 13, 30)) == date(2024, 12, 2)
    assert r.first_tradable_session(ny(2024, 11, 29, 14, 0)) == date(2024, 12, 2)


def test_calendar_with_late_history_start():
    c = TradingCalendar("XTKS")
    assert c.is_session(date(2024, 5, 7))
    with pytest.raises(QuantLabError, match=r"\[calendar_out_of_range\]"):
        c.is_session(date(1990, 1, 4))


def test_holiday_and_lag_across_holiday():
    r = AvailabilityRule("XNYS")
    assert r.first_tradable_session(ny(2024, 7, 4, 10, 0)) == date(2024, 7, 5)
    assert AvailabilityRule("XNYS", lag_sessions=1).first_tradable_session(ny(2024, 7, 3, 10, 0)) == date(
        2024, 7, 5
    )


def test_utc_near_local_midnight():
    from datetime import UTC

    assert AvailabilityRule("XNYS").first_tradable_session(datetime(2024, 5, 2, 3, 0, tzinfo=UTC)) == date(
        2024, 5, 2
    )
