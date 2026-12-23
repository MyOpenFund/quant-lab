"""When does a piece of information first become tradable?"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from typing import Literal

from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.knownat import ensure_utc


@dataclass(frozen=True, slots=True)
class AvailabilityRule:
    """Maps a ``known_at`` instant to the first session whose close may use it.

    The local date is taken in the calendar's own time zone (DST handled by zoneinfo). If that day is not a
    session, the next session is used. On a session day ``day``, ``known_at`` trades at ``day`` when it is
    strictly before ``min(cutoff_instant(day), close_utc(day))``, else at the next session; then
    ``lag_sessions`` further sessions are added. ``cutoff_instant(day)`` is the session's close for
    ``cutoff_local="close"`` (the default), else ``cutoff_local`` on ``day`` in the calendar's time zone. The
    comparison is between instants, so an early close (or a calendar that closes before ``cutoff_local``) never
    lets later information trade at that close, and a close that falls on the next local date (``24/7``, at
    00:00) is compared as the instant it is.
    """

    calendar: str = "XNYS"
    cutoff_local: time | Literal["close"] = "close"
    lag_sessions: int = 0

    def __post_init__(self) -> None:
        if self.lag_sessions < 0:
            raise QuantLabError(
                "bad_availability_rule", f"lag_sessions must be >= 0, got {self.lag_sessions}"
            )
        if self.cutoff_local != "close":
            if not isinstance(self.cutoff_local, time):
                raise QuantLabError(
                    "bad_availability_rule",
                    f"cutoff_local must be 'close' or a naive local time, got {self.cutoff_local!r}",
                )
            if self.cutoff_local.tzinfo is not None:
                raise QuantLabError("bad_availability_rule", "cutoff_local must be a naive local time")
        TradingCalendar(self.calendar)  # fail early on an unknown calendar

    def cutoff_instant(self, day: date) -> datetime:
        """The cutoff on session ``day`` as an aware UTC instant (the close for ``close``)."""
        cal = TradingCalendar(self.calendar)
        if self.cutoff_local == "close":
            return cal.close_utc(day)
        return datetime.combine(day, self.cutoff_local, cal.tz).astimezone(UTC)

    def first_tradable_session(self, known_at: datetime) -> date:
        cal = TradingCalendar(self.calendar)
        t = ensure_utc(known_at, "known_at")
        day = t.astimezone(cal.tz).date()
        if not cal.is_session(day) or t >= min(self.cutoff_instant(day), cal.close_utc(day)):
            day = cal.next_session(day)
        for _ in range(self.lag_sessions):
            day = cal.next_session(day)
        return day
