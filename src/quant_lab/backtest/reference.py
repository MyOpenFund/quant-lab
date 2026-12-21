"""A deliberately naive reference path for the journal check with data.

It re-derives, from the raw rows a run's root view can see, the growth of every mark and the fill of every
trade, by its own reading of the rules, so that it can disagree with the engine. It shares no booking code with
the engine: of the backtest modules it imports only the decision schedule, never the instruments, the ledger,
the executor or the engine (a test asserts it), and it reads rows only through ``PointInTimeView.series``
(every version known at ``period.as_of``).

The rules, as the reference applies them:

- **Rows.** For each instrument class, the rows of its series for the entities it admits, dated on or before
  the period's last session (later sessions never move a mark). A row dated on a day that is not a session is
  dropped with ``non_session_rows: drop`` and refused (``[not_a_session]``) otherwise. A price or index series
  in which one ``known_at`` rewrites at least ``rebase_min_sessions`` earlier sessions by one common factor
  (the median of the ratios, the rewrites within ``rebase_tolerance`` of it, the median itself off 1 by more
  than the tolerance) is refused (``[rebased_series]``).
- **Marks.** An entity's rows are read in ``known_at`` order; within one instant, action rows (dividends,
  splits) first, then price rows in session order. The first price is the first mark. A price for a session
  newer than the mark is a new mark: its growth is computed with the latest values known at its ``known_at``,
  and it becomes the mark. A price for the mark's session or an older one moves no mark.
- **Growth.** ``price``: from the mark ``m`` to ``s``, one share held at ``m`` is walked through the ex-dates in
  ``(m, s]``: a split multiplies the shares, a dividend adds cash (per share held then, ``post_split``, or per
  share held at ``m``, ``pre_split``), and the cash is reinvested at the ex-date's close when that close is
  known, else held to ``s``; the growth is ``(shares x raw(s) + cash) / raw(m)``. ``index``:
  ``level(s) / level(m)``. ``return``: ``1 + r(s)``.
- **Fill.** An order of decision ``t_d`` fills at the first price that becomes known after ``t_d`` for a session
  newer than the entity's mark, on or after the availability rule's first tradable session of ``t_d``, and
  observed after ``t_d``; it fills at that price's ``known_at``. The price is the raw close (``price``), the level
  (``index``) or the synthetic level, 1 at the first mark times every growth since (``return``).
"""

from __future__ import annotations

import bisect
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, time
from typing import Any, NamedTuple

from quant_lab.backtest.schedule import decision_schedule
from quant_lab.errors import QuantLabError
from quant_lab.pit.availability import AvailabilityRule
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView

__all__ = ["GROWTH_TOL", "ReferenceFill", "ReferencePath", "growths_close", "interval_end", "reference_fill",
           "reference_growths"]  # fmt: skip

# a journal growth re-derives within GROWTH_TOL x max(1, |growth|) [OURS: 1e-10, the value recompute tolerance;
# the reference sums in its own order, so it is not bit-equal to the engine]
GROWTH_TOL = 1e-10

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
    rows: list[tuple] = field(default_factory=list)  # (known_at, rank, session, role, value, observed_at)
    marks: list[_Mark] = field(default_factory=list)
    known: list[datetime] = field(default_factory=list)  # the marks' known_at, for bisect


def _py(t: Any) -> datetime:
    return t.to_pydatetime() if hasattr(t, "to_pydatetime") else t


class ReferencePath:
    """The reference marks of every entity of a sheet's classes, read once from ``catalog``."""

    def __init__(self, catalog, sheet) -> None:
        self.sheet = sheet
        self.calendar = TradingCalendar(sheet.schedule.calendar)
        period = sheet.period
        self.last_session = self.calendar.sessions_in_range(period.start, period.end)[-1]
        hh, mm = (int(x) for x in sheet.execution.availability.cutoff_local.split(":"))
        self.rule = AvailabilityRule(
            sheet.schedule.calendar, time(hh, mm), sheet.execution.availability.lag_sessions
        )
        self.entities: dict[str, _Entity] = {}
        view = PointInTimeView(catalog, period.as_of)
        for name, cls in sheet.instruments.items():
            for role, sid in self._series(cls):
                self._read(view, name, cls, role, sid)
        for e in self.entities.values():
            self._walk(e)

    @staticmethod
    def _series(spec) -> list[tuple[str, str]]:
        if spec.kind == "price":
            out = [("close", spec.close)]
            out += [(r, getattr(spec, r)) for r in _ACTIONS if getattr(spec, r)]
            return out
        if spec.kind == "index":
            return [("level", spec.level)]
        return [("returns", spec.returns)]

    def _read(self, view, name: str, cls, role: str, sid: str) -> None:
        df = view.series(cls.source, sid).df
        if df.empty:
            return
        admitted = None if cls.entities is None else set(cls.entities)
        rows = []
        for e, d, v, k, o in zip(df["entity"], df["valid_date"], df["value"], df["known_at"], df["observed_at"],
                                 strict=True):  # fmt: skip
            if admitted is not None and e not in admitted:
                continue
            if d > self.last_session:
                continue
            if not self.calendar.is_session(d):
                if cls.non_session_rows == "drop":
                    continue
                raise QuantLabError(
                    "not_a_session", f"{cls.source}:{sid}: a row for {e} is dated {d}, not a session"
                )
            rows.append((str(e), d, float(v), _py(k), _py(o)))
        if role in ("close", "level"):
            self._refuse_rebase(cls, sid, rows)
        rank = 0 if role in _ACTIONS else 1
        for e, d, v, k, o in rows:
            ent = self.entities.get(e)
            if ent is None:
                basis = getattr(cls, "dividend_basis", "post_split")
                ent = self.entities[e] = _Entity(cls.kind, basis)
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
        for k, _, d, role, v, o in ent.rows:
            if role in _ACTIONS:
                if d not in actions["dividends"] and d not in actions["splits"]:
                    bisect.insort(ex_dates, d)
                actions[role][d] = v
                continue
            values[d] = v
            if mark is None:
                ent.marks.append(_Mark(d, k, o, None, v if ent.kind != "return" else 1.0))
                mark = d
                continue
            if d <= mark:
                continue
            g = self._growth(ent, mark, d, values, actions, ex_dates)
            level *= g
            ent.marks.append(_Mark(d, k, o, g, v if ent.kind != "return" else level))
            mark = d
        ent.known = [m.known_at for m in ent.marks]

    @staticmethod
    def _growth(ent: _Entity, m: date, s: date, values, actions, ex_dates) -> float:
        if ent.kind == "return":
            return 1.0 + values[s]
        if ent.kind == "index":
            return values[s] / values[m]
        shares, cash = 1.0, 0.0
        lo = bisect.bisect_right(ex_dates, m)
        hi = bisect.bisect_right(ex_dates, s)
        for x in ex_dates[lo:hi]:
            if x in actions["splits"]:
                shares *= actions["splits"][x]
            if x in actions["dividends"]:
                per = shares if ent.basis == "post_split" else 1.0
                cash += actions["dividends"][x] * per
            if x < s and x in values and cash:  # the ex-date close is known: reinvest there
                shares += cash / values[x]
                cash = 0.0
        return (shares * values[s] + cash) / values[m]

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

    def fill(self, entity: str, t_d: datetime) -> ReferenceFill | None:
        """The fill of an order placed on ``entity`` at ``t_d`` (None when no row meets the rule)."""
        ent = self.entities.get(entity)
        if ent is None:
            return None
        first = self.rule.first_tradable_session(t_d)
        for m in ent.marks[bisect.bisect_right(ent.known, t_d) :]:
            if m.session >= first and m.observed_at > t_d and m.known_at > t_d:
                return ReferenceFill(m.session, m.known_at, m.observed_at, m.price)
        return None


def interval_end(sheet, decision_id: int) -> datetime:
    """The end of decision ``decision_id``'s interval: the next decision's instant, ``period.as_of`` after the
    last decision."""
    decisions = decision_schedule(sheet)
    nxt = decision_id + 1
    return decisions[nxt].at if nxt < len(decisions) else sheet.period.as_of


def reference_growths(
    catalog, sheet, line, *, until: datetime | None = None
) -> dict[str, list[tuple[date, float]]]:
    """For every entity with a mark booked in the line's interval, ``(t_d, until]``, the marks and their
    growths, re-derived from the rows. ``until`` defaults to the next decision's instant of the sheet's
    schedule (``period.as_of`` after the last decision)."""
    end = until if until is not None else interval_end(sheet, line.decision_id)
    return ReferencePath(catalog, sheet).growths(line.t_d, end)


def reference_fill(catalog, sheet, trade) -> ReferenceFill | None:
    """``(session, fill_at, observed_at, price)`` of the first row that meets the fill rule for the trade's
    order (its entity and decision instant), or None."""
    return ReferencePath(catalog, sheet).fill(trade.entity, trade.decision_at)


def growths_close(a: float, b: float) -> bool:
    """A journal growth ``a`` against its reference ``b``, within ``GROWTH_TOL`` (relative above 1)."""
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= GROWTH_TOL * max(1.0, abs(b))
