"""Decision schedule (plan 2b-1, Task 3)."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from backtest_world import sheet_dict
from quant_lab.backtest import parse_sheet
from quant_lab.backtest.schedule import decision_schedule
from quant_lab.errors import QuantLabError
from quant_lab.pit.availability import AvailabilityRule
from quant_lab.pit.calendar import TradingCalendar


def _sheet(start: date, end: date, as_of: str = "2030-01-01T00:00:00Z", **schedule):
    return parse_sheet(
        sheet_dict(
            period={"start": start.isoformat(), "end": end.isoformat(), "as_of": as_of}, schedule=schedule
        )
    )


def _sessions(**kw):
    return [d.session for d in decision_schedule(_sheet(**kw))]


def test_weekly_tuesday_holiday_rolls():  # 2023-07-04 is a Tuesday holiday
    week = {"start": date(2023, 7, 3), "end": date(2023, 7, 9)}
    assert _sessions(**week, weekly="tue", roll="next") == [date(2023, 7, 5)]
    assert _sessions(**week, weekly="tue", roll="previous") == [date(2023, 7, 3)]


def test_monthly_first_and_last():
    assert _sessions(start=date(2024, 1, 1), end=date(2024, 1, 31), monthly="first") == [date(2024, 1, 2)]
    assert _sessions(start=date(2024, 3, 1), end=date(2024, 3, 31), monthly="last") == [date(2024, 3, 28)]


def test_decision_instant_follows_dst():
    ds = decision_schedule(_sheet(start=date(2024, 1, 9), end=date(2024, 3, 12), weekly="tue"))
    at = {d.session: d.at for d in ds}
    assert at[date(2024, 1, 9)] == datetime(2024, 1, 9, 21, 0, tzinfo=UTC)
    assert at[date(2024, 3, 12)] == datetime(2024, 3, 12, 20, 0, tzinfo=UTC)
    assert [d.index for d in ds] == list(range(len(ds)))


def test_early_close_day():  # 2023-11-24 closes 13:00 New York
    d = decision_schedule(_sheet(start=date(2023, 11, 24), end=date(2023, 11, 24), daily=True))[0]
    assert d.at == datetime(2023, 11, 24, 21, 0, tzinfo=UTC)
    assert AvailabilityRule().first_tradable_session(d.at) == date(2023, 11, 27)


def test_daily_is_every_session():
    got = _sessions(start=date(2024, 1, 1), end=date(2024, 1, 31), daily=True)
    assert got == TradingCalendar("XNYS").sessions_in_range(date(2024, 1, 1), date(2024, 1, 31))


def test_decision_after_as_of_refused():
    with pytest.raises(QuantLabError, match="decision_after_as_of"):
        decision_schedule(
            _sheet(start=date(2024, 1, 2), end=date(2024, 1, 31), as_of="2024-01-15T00:00:00Z", daily=True)
        )


def test_empty_schedule_refused():
    with pytest.raises(QuantLabError, match="no_decisions"):
        decision_schedule(_sheet(start=date(2024, 1, 6), end=date(2024, 1, 7), daily=True))


def test_calendar_reaches_1986():
    assert TradingCalendar("XNYS").is_session(date(1986, 1, 2))


# ---------------------------------------------------------------- Task 2-3 review fixes


def test_monthly_picks_from_whole_months():
    assert _sessions(start=date(2024, 1, 16), end=date(2024, 2, 29), monthly="first") == [date(2024, 2, 1)]
    assert _sessions(start=date(2024, 2, 1), end=date(2024, 3, 15), monthly="last") == [date(2024, 2, 29)]


def test_weekly_roll_at_the_lower_edge():  # Good Friday 2024-03-29 rolls to Monday 04-01
    assert date(2024, 4, 1) in _sessions(start=date(2024, 4, 1), end=date(2024, 4, 3), weekly="fri")
