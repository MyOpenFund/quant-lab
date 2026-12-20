"""When does a piece of information first become tradable?"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time

from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.knownat import ensure_utc


@dataclass(frozen=True, slots=True)
class AvailabilityRule:
    """Maps a ``known_at`` instant to the first session whose close may use it.

    The local date and time are taken in the calendar's own time zone (DST handled by zoneinfo). If that
    day is not a session, or the local time is at or after ``cutoff_local``, the next session is used;
    then ``lag_sessions`` further sessions are added. ``cutoff_local`` is used as given, also on early-close
    days (the rule does not switch to the early close time).
    """

    calendar: str = "XNYS"
    cutoff_local: time = time(16, 0)
    lag_sessions: int = 0

    def __post_init__(self) -> None:
        if self.lag_sessions < 0:
            raise QuantLabError("bad_availability_rule", f"lag_sessions must be >= 0, got {self.lag_sessions}")
        if self.cutoff_local.tzinfo is not None:
            raise QuantLabError("bad_availability_rule", "cutoff_local must be a naive local time")
        TradingCalendar(self.calendar)  # fail early on an unknown calendar

    def first_tradable_session(self, known_at: datetime) -> date:
        cal = TradingCalendar(self.calendar)
        local = ensure_utc(known_at, "known_at").astimezone(cal.tz)
        day = local.date()
        if not cal.is_session(day) or local.time() >= self.cutoff_local:
            day = cal.next_session(day)
        for _ in range(self.lag_sessions):
            day = cal.next_session(day)
        return day
