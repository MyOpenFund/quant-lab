"""Trading calendars: a thin, cached wrapper over exchange_calendars."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from quant_lab.errors import QuantLabError

CALENDAR_START = date(1980, 1, 1)
_END_MARGIN_DAYS = 2 * 366

_CACHE: dict[str, xcals.ExchangeCalendar] = {}


def _load(name: str) -> xcals.ExchangeCalendar:
    cal = _CACHE.get(name)
    if cal is None:
        try:
            probe = xcals.get_calendar(name)
        except xcals.errors.InvalidCalendarName as exc:
            raise QuantLabError("unknown_calendar", f"unknown trading calendar {name!r}") from exc
        start = pd.Timestamp(CALENDAR_START)
        end = pd.Timestamp(date.today() + timedelta(days=_END_MARGIN_DAYS))
        lo, hi = probe.bound_min(), probe.bound_max()
        if lo is not None:
            start = max(start, pd.Timestamp(lo))
        if hi is not None:
            end = min(end, pd.Timestamp(hi))
        cal = xcals.get_calendar(name, start=start, end=end)
        _CACHE[name] = cal
    return cal


_CLOSES: dict[str, dict[date, datetime]] = {}  # session closes already computed, per calendar name
_DATES: dict[
    str, tuple[list[date], frozenset[date]]
] = {}  # the sessions as dates, sorted and as a set, per name


def _dates(name: str) -> tuple[list[date], frozenset[date]]:
    """The sessions of calendar ``name`` as plain dates: a run asks for them several times at each decision, and
    a look-up here costs far less than one in a pandas index."""
    out = _DATES.get(name)
    if out is None:
        days = [ts.date() for ts in _load(name).sessions]
        out = _DATES[name] = (days, frozenset(days))
    return out


class TradingCalendar:
    """Sessions of one exchange calendar (for example ``"XNYS"``): 1980 to about two years ahead, clamped to the calendar's own bounds."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._cal = _load(name)

    @property
    def first_session(self) -> date:
        """The calendar's first session."""
        return self._cal.first_session.date()

    @property
    def last_session(self) -> date:
        """The calendar's last session (about two years ahead, or the calendar's own bound)."""
        return self._cal.last_session.date()

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(str(self._cal.tz))

    def _check(self, d: date) -> pd.Timestamp:
        ts = pd.Timestamp(d)
        if ts < self._cal.first_session or ts > self._cal.last_session:
            raise QuantLabError(
                "calendar_out_of_range",
                f"{d} is outside the {self.name} calendar range "
                f"{self._cal.first_session.date()}..{self._cal.last_session.date()}",
            )
        return ts

    def is_session(self, d: date) -> bool:
        if type(d) is date and d in _dates(self.name)[1]:
            return True
        return bool(self._cal.is_session(self._check(d)))

    def next_session(self, d: date) -> date:
        """The first session strictly after ``d`` (``d`` need not be a session)."""
        if type(d) is date:
            days = _dates(self.name)[0]
            if days[0] <= d < days[-1]:
                return days[bisect_right(days, d)]
        ts = self._check(d)
        sessions = self._cal.sessions
        pos = sessions.searchsorted(ts, side="right")
        if pos >= len(sessions):
            raise QuantLabError(
                "calendar_out_of_range", f"no {self.name} session after {d} in the calendar range"
            )
        return sessions[pos].date()

    def session_days(self) -> np.ndarray:
        """Every session of the calendar range as a sorted ``datetime64[D]`` array (cached)."""
        days = self.__dict__.get("_days")
        if days is None:
            days = self._cal.sessions.values.astype("datetime64[D]")
            days.flags.writeable = False
            self.__dict__["_days"] = days
        return days

    def sessions_strictly_between(self, a: date, b: date) -> int:
        """How many sessions lie strictly between ``a`` and ``b`` (fast: binary search on the session index)."""
        days = self.session_days()
        lo = np.searchsorted(days, np.datetime64(a, "D"), side="right")
        hi = np.searchsorted(days, np.datetime64(b, "D"), side="left")
        return max(0, int(hi - lo))

    def sessions_in_range(self, start: date, end: date) -> list[date]:
        """The sessions from ``start`` to ``end`` inclusive, in order (both inside the calendar range)."""
        if type(start) is date and type(end) is date:
            days = _dates(self.name)[0]
            if days[0] <= start and end <= days[-1] and start <= end:
                return days[bisect_left(days, start) : bisect_right(days, end)]
        lo, hi = self._check(start), self._check(end)
        if hi < lo:
            return []
        return [ts.date() for ts in self._cal.sessions_in_range(lo, hi)]

    def close_utc(self, d: date) -> datetime:
        """The (possibly early) close of session ``d``, as an aware UTC datetime (memoised per calendar name)."""
        memo = _CLOSES.setdefault(self.name, {})
        out = memo.get(d)
        if out is not None:
            return out
        ts = self._check(d)
        if not self._cal.is_session(ts):
            raise QuantLabError("not_a_session", f"{d} is not a {self.name} session")
        out = memo[d] = self._cal.session_close(ts).to_pydatetime().astimezone(UTC)
        return out
