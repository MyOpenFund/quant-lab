"""Decision schedule."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pytest

from backtest_world import sheet_dict
from quant_lab.backtest import parse_sheet
from quant_lab.backtest.schedule import decision_schedule
from quant_lab.errors import QuantLabError
from quant_lab.pit.availability import AvailabilityRule
from quant_lab.pit.calendar import TradingCalendar

NY, LONDON = ZoneInfo("America/New_York"), ZoneInfo("Europe/London")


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
    assert d.at == datetime(2023, 11, 24, 18, 0, tzinfo=UTC)  # at its early close
    assert AvailabilityRule().first_tradable_session(d.at) == date(2023, 11, 27)
    d = decision_schedule(_sheet(start=date(2023, 11, 24), end=date(2023, 11, 24), daily=True, time="16:00"))[
        0
    ]
    assert d.at == datetime(2023, 11, 24, 21, 0, tzinfo=UTC)  # an explicit time keeps its local time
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


# ---------------------------------------------------------------- edge cases


def test_monthly_picks_from_whole_months():
    assert _sessions(start=date(2024, 1, 16), end=date(2024, 2, 29), monthly="first") == [date(2024, 2, 1)]
    assert _sessions(start=date(2024, 2, 1), end=date(2024, 3, 15), monthly="last") == [date(2024, 2, 29)]


def test_weekly_roll_at_the_lower_edge():  # Good Friday 2024-03-29 rolls to Monday 04-01
    assert date(2024, 4, 1) in _sessions(start=date(2024, 4, 1), end=date(2024, 4, 3), weekly="fri")


def test_default_decision_at_the_close():
    for cal in ("XLON", "XTKS", "24/7", "XPAR"):
        ds = decision_schedule(_sheet(start=date(2019, 3, 4), end=date(2019, 3, 8), daily=True, calendar=cal))
        assert [d.at for d in ds] == [TradingCalendar(cal).close_utc(d.session) for d in ds]


def test_early_closes_decide_at_their_close():  # XNYS 2019-12-24 closes 13:00; 31 December is a full day
    ds = decision_schedule(_sheet(start=date(2019, 12, 20), end=date(2019, 12, 31), daily=True))
    at = {d.session: d.at.astimezone(NY).time() for d in ds}
    assert at[date(2019, 12, 24)] == time(13, 0)
    assert at[date(2019, 12, 23)] == at[date(2019, 12, 31)] == time(16, 0)
    lon = decision_schedule(
        _sheet(start=date(2019, 12, 20), end=date(2019, 12, 31), daily=True, calendar="XLON")
    )
    at = {d.session: d.at.astimezone(LONDON).time() for d in lon}
    assert at[date(2019, 12, 24)] == at[date(2019, 12, 31)] == time(12, 30)
    assert at[date(2019, 12, 23)] == time(16, 30)


def test_margin_moves_the_decision():
    ds = decision_schedule(_sheet(start=date(2019, 3, 4), end=date(2019, 3, 8), daily=True, close_margin=15))
    cal = TradingCalendar("XNYS")
    assert all(d.at - cal.close_utc(d.session) == timedelta(minutes=15) for d in ds)


def test_xnys_defaults_keep_explicit_16_00_decisions_off_early_closes():
    kw = {"start": date(2015, 1, 1), "end": date(2019, 12, 31), "daily": True}
    old, new = decision_schedule(_sheet(**kw, time="16:00")), decision_schedule(_sheet(**kw))
    cal = TradingCalendar("XNYS")
    moved = [a.session for a, b in zip(old, new, strict=True) if a.at != b.at]
    early = [d.session for d in old if cal.close_utc(d.session).astimezone(NY).time() != time(16, 0)]
    assert moved == early and len(early) >= 10 and date(2019, 12, 24) in moved


def test_availability_rule_of_a_sheet():
    from quant_lab.backtest.schedule import availability_rule

    s = parse_sheet(sheet_dict(execution={"availability": {"lag_sessions": 1}}))
    assert availability_rule(s) == AvailabilityRule("XNYS", "close", 1)
    s = parse_sheet(sheet_dict(execution={"availability": {"cutoff_local": "15:30"}}))
    assert availability_rule(s) == AvailabilityRule("XNYS", time(15, 30), 0)
