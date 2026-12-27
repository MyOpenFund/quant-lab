"""A deliberately naive reference path for the journal check with data.

It re-derives, from the raw rows a run's root view can see, the growth of every mark, the fill of every
order, the first tradable session of a decision and when an entity is stale, by its own reading of the rules,
so that it can disagree with the engine. It shares no booking code with the engine: of the backtest modules it
imports only the decision schedule, never the instruments, the ledger, the executor or the engine (a test
asserts it), nor the availability rule; it reads rows only through ``PointInTimeView.series`` (every version
known at the run's root instant). What it does share with the engine is semantics: the calendar's sessions
and closes (``TradingCalendar``), the view's visibility (``known_at <= as_of``) and the sheet's defaults.

The rules, as the reference applies them:

- **Rows.** For each instrument class, the rows of its series for the entities it admits, dated on or before
  the period's last session (later sessions never move a mark). A dividend or split dated on a day that is not
  a session keeps its date: the walk over ``(m, s]`` between two sessions sees it exactly as at the next
  session (its economic ex-date). A close, level or return so dated is dropped with ``non_session_rows: drop`` and refused (``[not_a_session]``) otherwise. A price or index series
  in which one ``known_at`` rewrites at least ``rebase_min_sessions`` earlier sessions by one common factor
  (the median of the ratios, the rewrites within ``rebase_tolerance`` of it, the median itself off 1 by more
  than the tolerance) is refused (``[rebased_series]``).
- **Marks.** An entity's rows are read in ``known_at`` order; within one instant, action rows (dividends,
  splits) first, then price rows in session order. The first price is the first mark. A price for a session
  newer than the mark is a new mark: its growth is computed with the latest values known at its ``known_at``,
  and it becomes the mark. A price for the mark's session or an older one moves no mark.
- **Growth.** ``price``: from the mark ``m`` to ``s``, one share held at ``m`` is walked through the ex-dates in
  ``(m, s]``: a split multiplies the shares, a dividend adds cash (per share held then, ``post_split``, or per
  share held at ``m``, ``pre_split``), and the cash is held to ``s``; the growth is ``(shares x raw(s) + cash)
  / raw(m)``. Reinvesting at the ex-date close instead would need that close known at ``s``'s ``known_at``; a
  known close after ``m`` would itself have become the mark, so the cash is always held to ``s``. ``index``:
  ``level(s) / level(m)``. ``return``: ``1 + r(s)``.
- **First tradable session** of an instant ``t``: the first session whose close is after ``t`` and whose
  cutoff (``execution.availability.cutoff_local`` on that day, local time; the close for ``close``) is after
  ``t``, then
  ``lag_sessions`` sessions later.
- **Fill.** An order of decision ``t_d`` fills at the first price that becomes known after ``t_d`` for a session
  newer than the entity's mark, on or after the first tradable session of ``t_d``, and observed after ``t_d``;
  it fills at that price's ``known_at``. The price is the raw close (``price``), the level (``index``) or the
  synthetic level, 1 at the first mark times every growth since (``return``).
- **Reused ids.** A price for a session at least ``universe.delisting.reuse_after_sessions`` sessions after the
  mark (strictly between) is the first mark of a new instrument: no growth crosses the gap (unless the class sets
  ``resume_beyond_bound: reverse``).
- **Staleness.** At a session's close, an entity is stale when at least ``universe.delisting.stale_sessions``
  sessions lie strictly between its mark (the newest mark known at that close) and the session.
- **Exit return.** ``delisting_return`` by the side of the position. With a table of exits
  (``universe.delisting.exits``), the row of the entity whose exit day (moved back to a session) is at most
  ``match_sessions`` sessions from the last price gives the reason: a move books 0; a takeover or a failure books the
  row's return when it was measured from the last price's own session; another takeover books ``takeover_return``,
  anything else ``delisting_return``.
"""

from __future__ import annotations

import bisect
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from typing import NamedTuple

from quant_lab.backtest.schedule import decision_schedule
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView

__all__ = ["GROWTH_TOL", "ReferenceFill", "ReferencePath", "growths_close", "interval_end", "reference_fill",
           "reference_growths"]  # fmt: skip

# a journal growth re-derives within GROWTH_TOL x max(1, |growth|) [OURS: 1e-10, the value recompute tolerance;
# the reference sums in its own order, so it is not bit-equal to the engine]
GROWTH_TOL = 1e-10
# sessions listed past the period's end, so a late decision's lagged first tradable session exists, up to the
# calendar's last session (a session still missing is [calendar_out_of_range]) [OURS]
SESSION_MARGIN_DAYS = 60

_ACTIONS = ("dividends", "splits")


class ReferenceFill(NamedTuple):
    session: date
    fill_at: datetime
    observed_at: datetime
    price: float


@dataclass(frozen=True)
class _Mark:
    session: date
    known_at: datetime
    observed_at: datetime
    growth: float | None  # None at the first mark
    price: float


@dataclass
class _Entity:
    kind: str
    basis: str
    new_instrument: bool = True  # the class's resume_beyond_bound: a print after the reuse bound restarts
    cost_bp: float = 0.0  # its class's trading cost
    rows: list[tuple] = field(default_factory=list)  # (known_at, rank, session, role, value, observed_at)
    marks: list[_Mark] = field(default_factory=list)
    known: list[datetime] = field(default_factory=list)  # the marks' known_at, for bisect
    versions: dict[date, list[tuple[datetime, float]]] = field(default_factory=dict)  # price / level versions
    # per session, each revision of a booked print: (known_at, old, new, level ratio, ratio after, next mark)
    corrections: dict[date, list[tuple]] = field(default_factory=dict)
    parts: dict[date, tuple[float, float]] = field(
        default_factory=dict
    )  # (shares, cash) of each price growth


class ReferencePath:
    """The reference marks of every entity of a sheet's classes, read once from ``catalog`` at ``root``
    (default ``period.as_of``: a run cut short has an earlier root)."""

    def __init__(self, catalog, sheet, root: datetime | None = None) -> None:
        self.sheet = sheet
        self.root = root if root is not None else sheet.period.as_of
        self.calendar = TradingCalendar(sheet.schedule.calendar)
        period = sheet.period
        self.last_session = self.calendar.sessions_in_range(period.start, period.end)[-1]
        av = sheet.execution.availability
        if av.cutoff_local == "close":
            self.cutoff = None  # the session's close
        else:
            hh, mm = (int(x) for x in av.cutoff_local.split(":"))
            self.cutoff = time(hh, mm)
        self.lag = av.lag_sessions
        self.stale_sessions = sheet.universe.delisting.stale_sessions
        self.reuse_after_sessions = sheet.universe.delisting.reuse_after_sessions
        self.entities: dict[str, _Entity] = {}
        self._session_ok: dict[date, bool] = {}
        self._closes: dict[date, datetime] = {}
        view = PointInTimeView(catalog, self.root)
        for cls in sheet.instruments.values():
            for role, sid in self._series(cls):
                self._read(view, cls, role, sid)
        spec = sheet.universe.delisting.exits
        self.exit_rows = () if spec is None else catalog.get(spec.source).exit_rows()
        first = min([period.start, *(r[2] for e in self.entities.values() for r in e.rows)])
        end = period.end + timedelta(days=SESSION_MARGIN_DAYS + 2 * self.lag)
        last = self.calendar.session_days()[-1].astype(date)  # the calendar may end inside the margin
        self.sessions = self.calendar.sessions_in_range(first - timedelta(days=10), min(end, last))
        self._index = {s: i for i, s in enumerate(self.sessions)}
        for e in self.entities.values():
            self._walk(e)
        # the period's closes up to the root: where the stale check runs
        period_sessions = self.calendar.sessions_in_range(period.start, self.last_session)
        self.period_closes = [(s, c) for s in period_sessions if (c := self.close(s)) <= self.root]
        self._close_times = [c for _, c in self.period_closes]

    @staticmethod
    def _series(spec) -> list[tuple[str, str]]:
        if spec.kind == "price":
            return [("close", spec.close)] + [(r, getattr(spec, r)) for r in _ACTIONS if getattr(spec, r)]
        if spec.kind == "index":
            return [("level", spec.level)]
        return [("returns", spec.returns)]

    def close(self, s: date) -> datetime:
        c = self._closes.get(s)
        if c is None:
            c = self._closes[s] = self.calendar.close_utc(s)
        return c

    def _is_session(self, d: date) -> bool:
        ok = self._session_ok.get(d)
        if ok is None:
            ok = self._session_ok[d] = self.calendar.is_session(d)
        return ok

    def _read(self, view, spec, role: str, sid: str) -> None:
        df = view.series(spec.source, sid).df
        if df.empty:
            return
        admitted = None if spec.entities is None else set(spec.entities)
        known = df["known_at"].dt.to_pydatetime().tolist()
        observed = df["observed_at"].dt.to_pydatetime().tolist()
        rows = []
        for e, d, v, k, o in zip(df["entity"].tolist(), df["valid_date"].tolist(), df["value"].tolist(), known,
                                 observed, strict=True):  # fmt: skip
            if admitted is not None and e not in admitted:
                continue
            if d > self.last_session:
                continue
            if role not in _ACTIONS and not self._is_session(d):
                if spec.non_session_rows == "drop":
                    continue
                raise QuantLabError(
                    "not_a_session", f"{spec.source}:{sid}: a row for {e} is dated {d}, not a session"
                )
            rows.append((str(e), d, float(v), k, o))
        if role in ("close", "level"):
            self._refuse_rebase(spec, sid, rows)
        rank = 0 if role in _ACTIONS else 1
        for e, d, v, k, o in rows:
            ent = self.entities.get(e)
            if ent is None:
                ent = self.entities[e] = _Entity(
                    spec.kind,
                    getattr(spec, "dividend_basis", "post_split"),
                    getattr(spec, "resume_beyond_bound", "new_instrument") == "new_instrument",
                    getattr(spec, "cost_bp", None) or 0.0,
                )
            ent.rows.append((k, rank, d, role, v, o))

    @staticmethod
    def _refuse_rebase(spec, sid: str, rows: list[tuple]) -> None:
        by_entity: dict[str, list[tuple]] = defaultdict(list)
        for e, d, v, k, _ in rows:
            by_entity[e].append((k, d, v))
        for e, versions in by_entity.items():
            versions.sort(key=lambda x: x[0])
            latest: dict[date, float] = {}
            ratios: dict[datetime, list[float]] = defaultdict(list)
            for k, d, v in versions:
                old = latest.get(d)
                if old is not None and old > 0:
                    ratios[k].append(v / old)
                latest[d] = v
            for k, rs in ratios.items():
                if len(rs) < spec.rebase_min_sessions:
                    continue
                med = statistics.median(rs)
                common = sum(1 for r in rs if abs(r / med - 1.0) <= spec.rebase_tolerance)
                if common >= spec.rebase_min_sessions and abs(med - 1.0) > spec.rebase_tolerance:
                    raise QuantLabError(
                        "rebased_series",
                        f"{spec.source}:{sid}: {e!r} had {common} past sessions rewritten by {med:.6g} at "
                        f"{k.isoformat()}",
                    )

    def _walk(self, ent: _Entity) -> None:
        ent.rows.sort(key=lambda r: (r[0], r[1], r[2]))
        values: dict[date, float] = {}  # latest close, level or return known so far
        actions: dict[str, dict[date, float]] = {"dividends": {}, "splits": {}}
        ex_dates: list[date] = []  # sorted ex-dates of every action known so far
        mark: date | None = None
        level = 1.0
        booked: set[date] = set()  # the sessions booked as marks so far
        for k, _, d, role, v, o in ent.rows:
            if role in _ACTIONS:
                if d not in actions["dividends"] and d not in actions["splits"]:
                    bisect.insort(ex_dates, d)
                actions[role][d] = v
                continue
            old = values.get(d)
            if ent.kind != "return" and old is not None and old != v and d in booked:
                nxt = next((m.session for m in ent.marks if m.session > d), None)
                ent.corrections.setdefault(d, []).append((k, old, v, *self._ratio(ent, d, old, v), nxt))
            values[d] = v
            if ent.kind != "return":
                ent.versions.setdefault(d, []).append((k, v))
            if mark is None:
                ent.marks.append(_Mark(d, k, o, None, v if ent.kind != "return" else 1.0))
                booked.add(d)
                mark = d
                continue
            if d <= mark:
                continue
            if (
                ent.new_instrument
                and self.calendar.sessions_strictly_between(mark, d) >= self.reuse_after_sessions
            ):
                # a print after the reuse bound: the id names a new instrument, its first mark (no growth)
                level = 1.0
                ent.marks.append(_Mark(d, k, o, None, v if ent.kind != "return" else 1.0))
                booked.add(d)  # a revision of its print corrects it, as the ledger books one
                mark = d
                continue
            g = self._growth(ent, mark, d, values, actions, ex_dates)
            if ent.kind == "price":
                ent.parts[d] = self._parts(ent, mark, d, actions, ex_dates)
            level *= g
            ent.marks.append(_Mark(d, k, o, g, v if ent.kind != "return" else level))
            booked.add(d)
            mark = d
        ent.known = [m.known_at for m in ent.marks]

    @staticmethod
    def _ratio(ent: _Entity, d: date, old: float, new: float) -> tuple[float, float]:
        """A revision of session ``d``'s print, by the reference's own reading: the price ratio, unless the growth
        booked at ``d`` held a dividend (a dividend known later is not in it), then ``(new x shares + cash) / (old
        x shares + cash)`` of that growth; and the ratio of the level from the next mark on, ``ratio x old /
        new`` (1 without such a dividend)."""
        shares, cash = ent.parts.get(d, (1.0, 0.0))
        if cash == 0.0:
            return new / old, 1.0
        ratio = (new * shares + cash) / (old * shares + cash)
        return ratio, ratio * old / new

    @staticmethod
    def _growth(ent: _Entity, m: date, s: date, values, actions, ex_dates) -> float:
        if ent.kind == "return":
            return 1.0 + values[s]
        if ent.kind == "index":
            return values[s] / values[m]
        shares, cash = ReferencePath._parts(ent, m, s, actions, ex_dates)
        return (shares * values[s] + cash) / values[m]

    @staticmethod
    def _parts(ent: _Entity, m: date, s: date, actions, ex_dates) -> tuple[float, float]:
        """One share held at ``m`` walked to ``s``: the shares and the dividend cash."""
        shares, cash = 1.0, 0.0
        for x in ex_dates[bisect.bisect_right(ex_dates, m) : bisect.bisect_right(ex_dates, s)]:
            if x in actions["splits"]:
                shares *= actions["splits"][x]
            if x in actions["dividends"]:
                cash += actions["dividends"][x] * (shares if ent.basis == "post_split" else 1.0)
        return shares, cash

    # --- queries ----------------------------------------------------------------------------------------

    def growths(self, after: datetime, until: datetime) -> dict[str, list[tuple[date, float]]]:
        """Per entity, the marks known in ``(after, until]`` with their growths (first marks have none)."""
        out: dict[str, list[tuple[date, float]]] = {}
        for e, ent in sorted(self.entities.items()):
            lo = bisect.bisect_right(ent.known, after)
            hi = bisect.bisect_right(ent.known, until)
            got = [(m.session, m.growth) for m in ent.marks[lo:hi] if m.growth is not None]
            if got:
                out[e] = got
        return out

    def marks_in(self, entity: str, after: datetime, until: datetime) -> list:
        """The entity's marks (``session``, ``known_at``, ``growth``, ``price``) known in ``(after, until]``."""
        ent = self.entities.get(entity)
        if ent is None:
            return []
        return ent.marks[bisect.bisect_right(ent.known, after) : bisect.bisect_right(ent.known, until)]

    def first_tradable_session(self, t: datetime) -> date:
        """The first session whose close and cutoff are after ``t``, then ``lag_sessions`` sessions later."""
        tz = self.calendar.tz
        i = bisect.bisect_left(self.sessions, t.astimezone(tz).date())
        while i < len(self.sessions):
            s = self.sessions[i]
            cutoff = (
                self.close(s) if self.cutoff is None else datetime.combine(s, self.cutoff, tz).astimezone(UTC)
            )
            if t < self.close(s) and t < cutoff:
                break
            i += 1
        if i + self.lag >= len(self.sessions):
            raise QuantLabError(
                "calendar_out_of_range",
                f"the {self.calendar.name} calendar ends on {self.sessions[-1]}, before the first tradable session "
                f"of {t.isoformat()}",
            )
        return self.sessions[i + self.lag]

    def fill(self, entity: str, t_d: datetime) -> ReferenceFill | None:
        """The fill of an order placed on ``entity`` at ``t_d`` (None when no row meets the rule)."""
        ent = self.entities.get(entity)
        if ent is None:
            return None
        first = self.first_tradable_session(t_d)
        for m in ent.marks[bisect.bisect_right(ent.known, t_d) :]:
            if m.session >= first and m.observed_at > t_d and m.known_at > t_d:
                return ReferenceFill(m.session, m.known_at, m.observed_at, m.price)
        return None

    def mark_at(self, entity: str, t: datetime) -> date | None:
        """The entity's mark at ``t``: the session of its newest mark known at or before ``t``."""
        ent = self.entities.get(entity)
        if ent is None:
            return None
        j = bisect.bisect_right(ent.known, t)
        return ent.marks[j - 1].session if j else None

    def stale_closes(self, entity: str, after: datetime, until: datetime) -> list[datetime]:
        """The period's closes in ``(after, until]`` at which the entity is stale."""
        out = []
        lo = bisect.bisect_right(self._close_times, after)
        hi = bisect.bisect_right(self._close_times, until)
        for s, c in self.period_closes[lo:hi]:
            m = self.mark_at(entity, c)
            if m is not None and m < s and self._index[s] - self._index[m] - 1 >= self.stale_sessions:
                out.append(c)
        return out

    def stale_at(self, entity: str, t: datetime, session: date) -> bool:
        """Whether the entity is stale at a decision at ``t`` on ``session``: its mark at ``t`` is at least
        ``stale_sessions`` sessions before ``session`` (a decision before the close sees no stale check yet)."""
        m = self.mark_at(entity, t)
        if m is None or m >= session or session not in self._index:
            return False
        return self._index[session] - self._index[m] - 1 >= self.stale_sessions

    def versions(self, entity: str, session: date) -> list[tuple[datetime, float]]:
        """The price or level versions of one session, in ``known_at`` order."""
        ent = self.entities.get(entity)
        return [] if ent is None else list(ent.versions.get(session, ()))

    def corrections(self, entity: str, session: date) -> list[tuple]:
        """The revisions of a booked print of one session, in ``known_at`` order: ``(known_at, old, new, ratio,
        after, next mark)``: the level ratio at the session (the price ratio unless the growth booked there held
        a dividend), the ratio of the level from the next mark on (1 without such a dividend) and that next mark
        (``None`` while the session is the mark)."""
        ent = self.entities.get(entity)
        return [] if ent is None else list(ent.corrections.get(session, ()))

    def all_corrections(self, entity: str) -> list[tuple]:
        """Every revision of the entity's booked prints, in ``known_at`` order: ``(known_at, session, old, new,
        ratio, after, next mark)``."""
        ent = self.entities.get(entity)
        if ent is None:
            return []
        out = [(c[0], d, *c[1:]) for d, cs in ent.corrections.items() for c in cs]
        return sorted(out, key=lambda c: (c[0], c[1]))

    def level_revisions(self, entity: str) -> list[tuple[datetime, date, float]]:
        """The revisions of the entity's booked prints that move its level, in ``known_at`` order: ``(known_at,
        session, factor)``. A revision of the then current mark (no later mark known yet) moves it by its level
        ratio; an older one only through a dividend booked in its growth, by its ``after`` ratio."""
        ent = self.entities.get(entity)
        if ent is None:
            return []
        known = {m.session: m.known_at for m in ent.marks}
        out = []
        for k, d, _, _, ratio, after, nxt in self.all_corrections(entity):
            if nxt is None or known.get(nxt, k) > k:
                out.append((k, d, ratio))
            elif after != 1.0:
                out.append((k, d, after))
        return out

    def exit_return(self, entity: str, last: date, value: float) -> tuple[float, str]:
        """The return and the case of an exit after the price of ``last`` on a position of signed ``value``."""
        dl = self.sheet.universe.delisting
        default = dl.delisting_return.long if value > 0 else dl.delisting_return.short
        for r in self.exit_rows:
            if r.entity != entity or abs((r.exit_day - last).days) > 366:
                continue
            day = r.exit_day
            while not self._is_session(day):
                day -= timedelta(days=1)
            lo, hi = min(day, last), max(day, last)
            apart = 0 if lo == hi else 1 + self.calendar.sessions_strictly_between(lo, hi)
            if apart > dl.exits.match_sessions:
                continue
            if r.reason == "move":
                return 0.0, "move"
            if r.reason == "unknown":
                return default, "unknown"
            if r.basis == "measured" and apart == 0:
                return float(r.ret), f"{r.reason}_measured"
            if r.reason == "takeover":
                t = dl.exits.takeover_return
                return (t.long if value > 0 else t.short), "takeover_assumed"
            return default, "failure_assumed"
        return default, "no_row"

    def cost_bp(self, entity: str) -> float:
        """The trading cost of the entity's class in basis points of the traded value (0 when none)."""
        ent = self.entities.get(entity)
        return 0.0 if ent is None else ent.cost_bp

    def kind(self, entity: str) -> str | None:
        ent = self.entities.get(entity)
        return None if ent is None else ent.kind


def interval_end(sheet, decision_id: int, root: datetime | None = None) -> datetime:
    """The end of decision ``decision_id``'s interval: the next decision's instant, the run's root (default
    ``period.as_of``) after its last decision."""
    root = root if root is not None else sheet.period.as_of
    decisions = [d for d in decision_schedule(sheet) if d.at <= root]
    nxt = decision_id + 1
    return decisions[nxt].at if nxt < len(decisions) else root


def reference_growths(
    catalog, sheet, line, *, until: datetime | None = None, path: ReferencePath | None = None
) -> dict[str, list[tuple[date, float]]]:
    """For every entity with a mark booked in the line's interval, ``(t_d, until]``, the marks and their
    growths, re-derived from the rows. ``until`` defaults to the next decision's instant of the sheet's
    schedule (``period.as_of`` after the last decision); ``path`` is a prebuilt ``ReferencePath``."""
    path = path if path is not None else ReferencePath(catalog, sheet)
    end = until if until is not None else interval_end(sheet, line.decision_id, path.root)
    return path.growths(line.t_d, end)


def reference_fill(catalog, sheet, trade, *, path: ReferencePath | None = None) -> ReferenceFill | None:
    """``(session, fill_at, observed_at, price)`` of the first row that meets the fill rule for the trade's
    order (its entity and decision instant), or None; ``path`` is a prebuilt ``ReferencePath``."""
    path = path if path is not None else ReferencePath(catalog, sheet)
    return path.fill(trade.entity, trade.decision_at)


def growths_close(a: float, b: float) -> bool:
    """A journal growth ``a`` against its reference ``b``, within ``GROWTH_TOL`` (relative above 1)."""
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= GROWTH_TOL * max(1.0, abs(b))
