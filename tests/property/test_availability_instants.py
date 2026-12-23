"""The availability rule on instants answers as the rule on local times of day wherever a session's close is on
its own local date."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time

from hypothesis import given, settings
from hypothesis import strategies as st

from quant_lab.pit.availability import AvailabilityRule
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.knownat import ensure_utc


@dataclass(frozen=True)
class LocalTimeRule:
    """The rule on local times of day: on a session day, the next session when the local time is at or after
    ``min(cutoff, local time of the close)``."""

    calendar: str
    cutoff: time
    lag_sessions: int = 0

    def first_tradable_session(self, known_at: datetime) -> date:
        cal = TradingCalendar(self.calendar)
        local = ensure_utc(known_at, "known_at").astimezone(cal.tz)
        day = local.date()
        if not cal.is_session(day) or local.time() >= min(
            self.cutoff, cal.close_utc(day).astimezone(cal.tz).time()
        ):
            day = cal.next_session(day)
        for _ in range(self.lag_sessions):
            day = cal.next_session(day)
        return day


INSTANTS = st.datetimes(
    min_value=datetime(2018, 12, 20), max_value=datetime(2020, 1, 5), timezones=st.just(UTC)
)
CUTOFFS = st.sampled_from([time(9), time(16), time(16, 30), "close"])


@settings(max_examples=600, deadline=None)
@given(st.sampled_from(["XNYS", "XLON", "XTKS"]), INSTANTS, CUTOFFS, st.integers(0, 2))
def test_instants_equal_times_of_day_off_24_7(cal, t, cutoff, lag):
    legacy = LocalTimeRule(cal, time.max if cutoff == "close" else cutoff, lag)
    assert AvailabilityRule(cal, cutoff, lag).first_tradable_session(t) == legacy.first_tradable_session(t)


@settings(max_examples=300, deadline=None)
@given(st.sampled_from(["XNYS", "XLON", "XTKS", "24/7"]), INSTANTS)
def test_close_cutoff_trades_until_the_close(cal, t):
    c = TradingCalendar(cal)
    s = AvailabilityRule(cal, "close").first_tradable_session(t)
    assert t < c.close_utc(s)  # never at or after the session's own close
    prev = [d for d in c.sessions_in_range(date(2018, 12, 1), s) if d < s]
    assert not prev or t >= c.close_utc(prev[-1])  # and the first such session
