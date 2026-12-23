"""Decision dates and instants of a strategy sheet.

``decision_schedule(sheet)`` returns the ``Decision``s of ``sheet.period`` in order:

- ``daily``: every session of the calendar in ``[start, end]``;
- ``weekly: <weekday>``: that weekday in each calendar week; a day that is not a session rolls to the next
  session (``roll: next``, default) or the previous one (``previous``); days rolled out of the period are
  dropped and duplicates removed;
- ``monthly: first | last``: the first or last session of each month (no roll).

A decision's instant is ``schedule.time`` (local, default 16:00) on its session date in the calendar's time
zone, DST included through zoneinfo; early-close days keep the same local time (the availability rule then
moves trading to the next session). A schedule whose last instant is after ``period.as_of`` is refused
(``[decision_after_as_of]``), and so is an empty one (``[no_decisions]``).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

from quant_lab.errors import QuantLabError
from quant_lab.pit.availability import AvailabilityRule
from quant_lab.pit.calendar import TradingCalendar

__all__ = ["Decision", "availability_rule", "decision_schedule"]

_WEEKDAY = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4}


@dataclass(frozen=True, slots=True)
class Decision:
    """The ``index``-th decision: its session date and its instant (aware UTC)."""

    index: int
    session: date
    at: datetime


def _roll(cal: TradingCalendar, d: date, roll: str) -> date:
    if cal.is_session(d):
        return d
    if roll == "next":
        return cal.next_session(d)
    probe = d - timedelta(days=1)
    while not cal.is_session(probe):
        probe -= timedelta(days=1)
    return probe


def _sessions(sheet) -> list[date]:
    sch, per = sheet.schedule, sheet.period
    cal = TradingCalendar(sch.calendar)
    all_sessions = cal.sessions_in_range(per.start, per.end)
    if sch.daily:
        return all_sessions
    if sch.monthly is not None:
        # first / last session of each whole calendar month, then keep those inside the period
        lo = per.start.replace(day=1)
        nxt = (per.end.replace(day=28) + timedelta(days=4)).replace(day=1)
        whole = cal.sessions_in_range(lo, nxt - timedelta(days=1))
        by_month: dict[tuple[int, int], list[date]] = {}
        for d in whole:
            by_month.setdefault((d.year, d.month), []).append(d)
        pick = 0 if sch.monthly == "first" else -1
        return [v[pick] for _, v in sorted(by_month.items()) if per.start <= v[pick] <= per.end]
    wd = _WEEKDAY[sch.weekly]
    first = per.start - timedelta(days=per.start.weekday()) + timedelta(days=wd) - timedelta(days=7)
    out: list[date] = []  # one week before start too: a day rolled forward may land inside the period
    d = first
    while d <= per.end + timedelta(days=7):
        s = _roll(cal, d, sch.roll)
        if per.start <= s <= per.end and (not out or out[-1] != s):
            out.append(s)
        d += timedelta(days=7)
    return out


def _local_time(value: str) -> time:
    """A sheet's ``HH:MM``; ``close`` is read as 16:00 local time."""
    if value == "close":
        return time(16, 0)
    hh, mm = (int(x) for x in value.split(":"))
    return time(hh, mm)


def availability_rule(sheet) -> AvailabilityRule:
    """The sheet's ``AvailabilityRule``: its calendar, ``execution.availability.cutoff_local`` and
    ``lag_sessions``."""
    av = sheet.execution.availability
    return AvailabilityRule(sheet.schedule.calendar, _local_time(av.cutoff_local), av.lag_sessions)


def decision_schedule(sheet) -> tuple[Decision, ...]:
    cal = TradingCalendar(sheet.schedule.calendar)
    local = _local_time(sheet.schedule.time)
    out = tuple(
        Decision(i, s, datetime.combine(s, local, cal.tz).astimezone(UTC))
        for i, s in enumerate(_sessions(sheet))
    )
    if not out:
        raise QuantLabError(
            "no_decisions", f"no decision date between {sheet.period.start} and {sheet.period.end}"
        )
    if out[-1].at > sheet.period.as_of:
        raise QuantLabError(
            "decision_after_as_of",
            f"the last decision ({out[-1].at.isoformat()}) is after period.as_of ({sheet.period.as_of.isoformat()}): "
            "move as_of later or end earlier",
        )
    return out
