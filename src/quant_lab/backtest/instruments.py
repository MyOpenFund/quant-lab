"""Instruments, input refusals and the mark tracker.

Price inputs are never re-based: ``price`` classes read raw closes plus corporate actions
(dividends with their ex-date, split factors), ``index`` classes a level never re-based, ``return`` classes
producer returns. ``InstrumentBook.check_inputs(view)`` refuses, on what the run's root view can see:

- ``[rebased_series]``: one ``known_at`` rewrites at least ``rebase_min_sessions`` earlier sessions of a
  price or index series by a common factor (``|ratio/median - 1| <= rebase_tolerance`` and
  ``|median - 1| > rebase_tolerance``);
- ``[observed_after_known]``: a row observed after it was known;
- ``[not_a_session]``: a row dated on a day that is not a session of the schedule's calendar (or, with
  ``non_session_rows: drop``, the rows are dropped and disclosed as ``non_session_rows_dropped``);
- ``[bad_price]``: a non-finite or non-positive close or level, a split factor <= 0, a negative dividend, a
  return <= -1.

``MarkTracker.advance(view, after)`` turns the rows that became known in ``(after, view.as_of]`` into data
events, in ``known_at`` order; within one instant, action rows first, then price rows in (session, entity)
order. Each entity has a **mark**: the last session whose price is booked.

- a first price gives ``FirstMark``; a price for a session after the mark gives ``NewMark`` with the growth
  from the mark (price: ``(raw(s') F(m, s') + sum_x D_x F(m, x)) / raw(m)``, ``F`` the product of split factors
  with ex-date in ``(m, x]``, ``x`` the dividend ex-dates in ``(m, s']``; ``pre_split`` dividends are not
  scaled; index: ``level(s')/level(m)``; return: ``1 + r(s')``);
- a new value for the mark's own session gives ``MarkCorrection`` whose ``ratio`` is that of the level:
  ``R_new / R_old`` of the segment ending at the mark (the price ratio ``new/old`` unless a dividend is ex in
  it);
- a first print for an older session gives ``LatePrint`` (counted, never booked); a revision of an older
  session gives ``OlderCorrection`` with the same level ``ratio`` and ``carried_to`` (counted; the next growth
  already used the corrected chain, so the ledger only re-prices a fill at that session and moves the held
  value's attribution back to it, see ``accounting``). When a dividend is ex in the segments around the session,
  the held value does not telescope: if the mark is still ``carried_to``, a ``MarkCorrection`` of it follows,
  ``ratio x R_new / R_booked`` of the segment from the session; once a later print has been booked the level
  stays off by that factor, ``(1 + D / p_new) / (1 + D / p_old)`` for a dividend ``D`` ex on the session [OURS:
  a known residual, first order in ``D / p``];
- an action first known (or revised) after its ex-date was booked gives ``SegmentDelta`` on the booked
  segment holding it: ``R_new - R_booked`` recomputed now (causes ``late_action`` / ``action_revision``);
- a return row for a session below the mark gives ``SegmentDelta`` with ``delta = r`` (``late_return``) or
  ``r_new - r_old`` (``return_correction``).

The tracker reads only through the view it is given and keeps no reference to the catalog.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Literal

import numpy as np
import pandas as pd

from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar

__all__ = [
    "DataEvent",
    "Disclosure",
    "FirstMark",
    "InstrumentBook",
    "LatePrint",
    "MarkBatch",
    "MarkCorrection",
    "MarkTracker",
    "NewMark",
    "OlderCorrection",
    "SegmentDelta",
]


# --- events -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FirstMark:
    entity: str
    known_at: datetime
    session: date
    value: float
    observed_at: datetime


@dataclass(frozen=True)
class NewMark:
    entity: str
    known_at: datetime
    session: date
    prev_session: date
    growth: float
    value: float
    observed_at: datetime


@dataclass(frozen=True)
class MarkCorrection:
    entity: str
    known_at: datetime
    session: date
    ratio: float


@dataclass(frozen=True)
class SegmentDelta:
    entity: str
    known_at: datetime
    start_session: date
    end_session: date
    session: date
    delta: float
    cause: Literal["late_action", "action_revision", "late_return", "return_correction"]


@dataclass(frozen=True)
class LatePrint:
    entity: str
    known_at: datetime
    session: date


@dataclass(frozen=True)
class OlderCorrection:
    """A revision of a session older than the mark. ``ratio`` is ``new / old``; ``carried_to`` is the end of the
    booked segment that starts at ``session`` (where the held-through value telescoped). Both are ``None`` when
    nothing booked can be re-priced: a return class, or a session that never was a mark."""

    entity: str
    known_at: datetime
    session: date
    ratio: float | None = None
    carried_to: date | None = None


DataEvent = FirstMark | NewMark | MarkCorrection | SegmentDelta | LatePrint | OlderCorrection


class MarkBatch:
    """Consecutive ``NewMark`` events, at most one per entity, booked at once (``Ledger.apply_marks``). The
    engine groups the marks of one instant, in stream order, and starts a new batch when an entity repeats.
    A batch keeps its marks as arrays and tuples, built once (a prepared rerun reuses them, and they add
    nothing for the garbage collector to scan); ``event(j)`` and ``events`` rebuild the ``NewMark`` objects."""

    __slots__ = ("_index", "entities", "growth", "known", "observed", "prev_inverse", "prev_sessions",
                 "session_inverse", "sessions", "unique_sessions", "values")  # fmt: skip

    def __init__(self, events) -> None:
        events = tuple(events)
        if not events or not all(type(ev) is NewMark for ev in events):
            raise QuantLabError("bad_event", "a mark batch holds one or more NewMark events")
        self.entities = tuple(ev.entity for ev in events)
        if len(set(self.entities)) != len(events):
            raise QuantLabError("bad_event", "a mark batch holds at most one mark per entity")
        n = len(events)
        self.growth = np.fromiter((ev.growth for ev in events), dtype=float, count=n)
        self.values = np.fromiter((ev.value for ev in events), dtype=float, count=n)
        self.sessions = tuple(ev.session for ev in events)
        self.known = tuple(ev.known_at for ev in events)
        self.observed = tuple(ev.observed_at for ev in events)
        self.unique_sessions, self.session_inverse = _uniques(self.sessions)
        self.prev_sessions, self.prev_inverse = _uniques(tuple(ev.prev_session for ev in events))
        self._index: dict[str, int] | None = None

    def __len__(self) -> int:
        return len(self.entities)

    def event(self, j: int) -> NewMark:
        return NewMark(self.entities[j], self.known[j], self.sessions[j],
                       self.prev_sessions[int(self.prev_inverse[j])], float(self.growth[j]),
                       float(self.values[j]), self.observed[j])  # fmt: skip

    @property
    def events(self) -> tuple[NewMark, ...]:
        return tuple(self.event(j) for j in range(len(self)))

    @property
    def index(self) -> dict[str, int]:
        """Each entity's position in the batch."""
        if self._index is None:
            self._index = {e: j for j, e in enumerate(self.entities)}
        return self._index

    @classmethod
    def split(cls, events) -> list[MarkBatch]:
        """Consecutive marks cut into batches wherever an entity repeats."""
        out, cur, seen = [], [], set()
        for ev in events:
            if ev.entity in seen:
                out.append(cls(cur))
                cur, seen = [], set()
            cur.append(ev)
            seen.add(ev.entity)
        if cur:
            out.append(cls(cur))
        return out


def _uniques(values: tuple) -> tuple[tuple, np.ndarray]:
    first = values[0]
    if all(v == first for v in values):  # the common case: one session for the whole batch
        return (first,), np.zeros(len(values), dtype=np.intp)
    uniq = tuple(dict.fromkeys(values))
    pos = {v: k for k, v in enumerate(uniq)}
    return uniq, np.fromiter((pos[v] for v in values), dtype=np.intp, count=len(values))


@dataclass(frozen=True)
class Disclosure:
    code: str
    message: str
    count: int = 0


# --- the book -----------------------------------------------------------------------------------------------

_ACTION_ROLES = ("dividends", "splits")


@dataclass(frozen=True)
class _Series:
    cls: str
    kind: str  # price / index / return
    role: str  # close / level / returns / dividends / splits
    source: str
    series_id: str


class InstrumentBook:
    """The sheet's instrument classes and their series; reads no data. ``class_of`` fills as entities are
    seen by the tracker."""

    def __init__(self, classes: dict, calendar: str) -> None:
        self.classes = dict(classes)
        self.calendar = TradingCalendar(calendar)
        self._class_of: dict[str, str] = {}
        self.disclosures: list[Disclosure] = []
        self.series: list[_Series] = []
        for name, c in self.classes.items():
            if c.kind == "price":
                self.series.append(_Series(name, "price", "close", c.source, c.close))
                if c.dividends:
                    self.series.append(_Series(name, "price", "dividends", c.source, c.dividends))
                if c.splits:
                    self.series.append(_Series(name, "price", "splits", c.source, c.splits))
            elif c.kind == "index":
                self.series.append(_Series(name, "index", "level", c.source, c.level))
            else:
                self.series.append(_Series(name, "return", "returns", c.source, c.returns))

    @classmethod
    def from_sheet(cls, sheet) -> InstrumentBook:
        return cls(sheet.instruments, sheet.schedule.calendar)

    def class_of(self, entity: str) -> str | None:
        return self._class_of.get(entity)

    def assignments(self) -> tuple[tuple[str, str], ...]:
        """The (entity, class) assignments seen so far, in the order entities became known."""
        return tuple(self._class_of.items())

    def restore(self, pairs) -> None:
        """Replay (entity, class) assignments recorded by an earlier run (a prepared rerun reads no rows)."""
        for e, c in pairs:
            if c not in self.classes:
                raise QuantLabError(
                    "prepared_mismatch", f"the prepared run assigns {e!r} to unknown class {c!r}"
                )
            have = self._class_of.get(e)
            if have is None:
                self._class_of[e] = c
            elif have != c:
                raise QuantLabError(
                    "prepared_mismatch", f"the prepared run assigns {e!r} to {c!r} and {have!r}"
                )

    def kind_of(self, entity: str) -> str | None:
        c = self._class_of.get(entity)
        return None if c is None else self.classes[c].kind

    def cost_bp(self, entity: str) -> float | None:
        c = self._class_of.get(entity)
        return None if c is None else self.classes[c].cost_bp

    def _admits(self, cls: str, entity: str) -> bool:
        ents = self.classes[cls].entities
        return ents is None or entity in ents

    def _assign(self, cls: str, entity: str, when: datetime) -> None:
        have = self._class_of.get(entity)
        if have is None:
            self._class_of[entity] = cls
        elif have != cls:
            raise QuantLabError(
                "entity_in_two_classes",
                f"entity {entity!r} appears in classes {have!r} and {cls!r} (seen at {when.isoformat()}); "
                "restrict each class with entities:",
            )

    def _session_mask(self, dates) -> np.ndarray:
        values = list(dates)
        ok = {d: self.calendar.is_session(d) for d in set(values)}
        return np.fromiter((ok[d] for d in values), dtype=bool, count=len(values))

    # --- refusals ---------------------------------------------------------------------------------------

    def check_inputs(self, view) -> None:
        """Refuse bad inputs among the rows ``view`` can see (see the module docstring)."""
        self.disclosures = [d for d in self.disclosures if d.code != "non_session_rows_dropped"]
        for s in self.series:
            spec = self.classes[s.cls]
            df = view.series(s.source, s.series_id).df
            if df.empty:
                continue
            if spec.entities is not None:
                df = df[df["entity"].isin(spec.entities)]
                if df.empty:
                    continue
            # value series only: an action is announced before its ex-date and observed at it
            late = df["observed_at"] > df["known_at"]
            if s.role not in _ACTION_ROLES and late.any():
                r = df[late].iloc[0]
                raise QuantLabError(
                    "observed_after_known",
                    f"{s.source}:{s.series_id}: {int(late.sum())} row(s) observed after they were known "
                    f"(first: {r['entity']} {r['valid_date']})",
                )
            ok = self._session_mask(df["valid_date"])
            if not ok.all():
                n = int((~ok).sum())
                if spec.non_session_rows == "refuse":
                    raise QuantLabError(
                        "not_a_session",
                        f"{s.source}:{s.series_id}: {n} row(s) dated on a day that is not a "
                        f"{self.calendar.name} session; set non_session_rows: drop on class {s.cls!r} to drop them",
                    )
                self.disclosures.append(
                    Disclosure("non_session_rows_dropped", f"{s.source}:{s.series_id}: {n} row(s) dropped", n)
                )
                df = df[ok]
            v = df["value"].to_numpy(dtype=float)
            bad = ~np.isfinite(v)
            if s.role in ("close", "level") or s.role == "splits":
                bad |= v <= 0
            elif s.role == "dividends":
                bad |= v < 0
            else:
                bad |= v <= -1
            if bad.any():
                r = df[bad].iloc[0]
                raise QuantLabError(
                    "bad_price",
                    f"{s.source}:{s.series_id} ({s.role}): {int(bad.sum())} bad value(s), first "
                    f"{r['entity']} {r['valid_date']} = {r['value']}",
                )
            if s.role in ("close", "level"):
                self._check_rebase(s, spec, df)

    def _check_rebase(self, s: _Series, spec, df: pd.DataFrame) -> None:
        df = df.sort_values(["known_at"], kind="stable")
        old = df.groupby(["entity", "valid_date"], sort=False)["value"].shift(1)
        rev = df.assign(old=old)
        rev = rev[rev["old"].notna() & (rev["old"] > 0)]
        if rev.empty:
            return
        sizes = rev.groupby(["entity", "known_at"], sort=False)["value"].transform("size")
        rev = rev[sizes >= spec.rebase_min_sessions]
        tol = spec.rebase_tolerance
        for (entity, known), g in rev.groupby(["entity", "known_at"], sort=False):
            r = np.sort((g["value"] / g["old"]).to_numpy(dtype=float))
            # the largest cluster of ratios within the tolerance of each other (a re-base may come with a
            # genuine correction at the same instant)
            hi = np.searchsorted(r, r * (1 + 2 * tol), side="right")
            best = int(np.argmax(hi - np.arange(r.size)))
            cluster = r[best : hi[best]]
            med = float(np.median(cluster)) if cluster.size else 1.0
            if cluster.size >= spec.rebase_min_sessions and abs(med - 1) > tol:
                raise QuantLabError(
                    "rebased_series",
                    f"{s.source}:{s.series_id}: entity {entity!r} had {cluster.size} past sessions rewritten by "
                    f"a common factor {med:.6g} at {pd.Timestamp(known).isoformat()}: use raw closes plus "
                    "corporate actions (kind: price), or kind: index only if the producer never re-bases",
                )


# --- the tracker --------------------------------------------------------------------------------------------


@dataclass
class _State:
    cls: str
    kind: str
    mark: date | None = None
    first: date | None = None
    mark_value: float = math.nan  # raw close / level, or the synthetic level for returns
    level: float = 1.0
    prices: dict[date, float] = field(default_factory=dict)
    returns: dict[date, float] = field(default_factory=dict)
    dividends: dict[date, float] = field(default_factory=dict)
    splits: dict[date, float] = field(default_factory=dict)
    segments: list[list] = field(default_factory=list)  # [a, b, R_booked]


class MarkTracker:
    """Turns newly known rows into data events (see the module docstring)."""

    def __init__(self, book: InstrumentBook) -> None:
        self.book = book
        self._st: dict[str, _State] = {}
        self.counts: dict[str, int] = defaultdict(int)
        self._high: datetime | None = None

    def mark(self, entity: str) -> date | None:
        st = self._st.get(entity)
        return None if st is None else st.mark

    def mark_value(self, entity: str) -> float:
        return self._st[entity].mark_value

    def entities(self) -> list[str]:
        return list(self._st)

    # --- growth -----------------------------------------------------------------------------------------

    def _growth(self, st: _State, m: date, s: date) -> float:
        if st.kind == "return":
            return 1.0 + st.returns[s]
        if st.kind == "index":
            return st.prices[s] / st.prices[m]
        basis = self.book.classes[st.cls].dividend_basis

        def factor(lo: date, hi: date) -> float:
            f = 1.0
            for x, k in st.splits.items():
                if lo < x <= hi:
                    f *= k
            return f

        div = 0.0
        for x, amount in st.dividends.items():
            if m < x <= s:
                div += amount * (factor(m, x) if basis == "post_split" else 1.0)
        return (st.prices[s] * factor(m, s) + div) / st.prices[m]

    @staticmethod
    def _dividend_in(st: _State, lo: date, hi: date) -> bool:
        return any(lo < x <= hi for x in st.dividends)

    def _level_ratio(self, st: _State, s: date, old: float, new: float) -> float:
        """The ratio a correction of session ``s``'s print (``old`` to ``new``, ``st.prices[s]`` already ``new``)
        applies to the level at ``s``: ``R_new / R_old`` of the booked segment ending at ``s``, which is the price
        ratio unless a dividend is ex in that segment (then computed: the dividend does not scale with the
        print); the price ratio at the first mark."""
        m = next((seg[0] for seg in st.segments if seg[1] == s), None)
        if m is None or not self._dividend_in(st, m, s):
            return new / old
        st.prices[s] = old
        r_old = self._growth(st, m, s)
        st.prices[s] = new
        return self._growth(st, m, s) / r_old

    # --- reading ----------------------------------------------------------------------------------------

    def advance(self, view, after: datetime | None, until: date | None = None) -> list:
        """The events of the rows known in ``(after, view.as_of]``; with ``until``, only rows dated on or before
        it are read (a run's period ends there: later sessions never move a mark)."""
        if self._high is not None and (after is None or after < self._high):
            raise QuantLabError(
                "backward_advance",
                f"advance after {after} would re-read rows already read up to {self._high.isoformat()}: windows must "
                "follow each other",
            )
        self._high = view.as_of
        rows = []
        for s in self.book.series:
            df = view.series_since(s.source, s.series_id, after).df
            if df.empty:
                continue
            spec = self.book.classes[s.cls]
            if spec.entities is not None:
                df = df[df["entity"].isin(spec.entities)]
            if until is not None and len(df):
                df = df[(df["valid_date"] <= until).to_numpy(dtype=bool)]
            if spec.non_session_rows == "drop" and len(df):
                df = df[self.book._session_mask(df["valid_date"])]
            rank = 0 if s.role in _ACTION_ROLES else 1
            for e, d, v, k, o in zip(df["entity"], df["valid_date"], df["value"], df["known_at"], df["observed_at"],
                                     strict=True):  # fmt: skip
                rows.append((k.to_pydatetime(), rank, d, e, s, float(v), o.to_pydatetime()))
        rows.sort(key=lambda r: (r[0], r[1], r[2], r[3], r[4].role))
        out: list = []
        for k, rank, d, e, s, v, o in rows:
            self.book._assign(s.cls, e, k)
            st = self._st.get(e)
            if st is None:
                st = self._st[e] = _State(s.cls, s.kind)
            if rank == 0:
                out.extend(self._on_action(st, e, s.role, d, v, k))
            else:
                out.extend(self._on_value(st, e, d, v, k, o))
        return out

    def _segment_of(self, st: _State, x: date) -> list | None:
        for seg in st.segments:
            if seg[0] < x <= seg[1]:
                return seg
        return None

    def _on_action(self, st: _State, e: str, role: str, x: date, v: float, k: datetime) -> list:
        store = st.dividends if role == "dividends" else st.splits
        revised = x in store
        if revised and store[x] == v:
            return []
        seg = self._segment_of(st, x) if st.mark is not None else None
        before = self._growth(st, seg[0], seg[1]) if seg is not None else math.nan
        store[x] = v
        if seg is None:
            return []  # ex-date after the mark (enters the next growth) or before the first mark
        # the delta isolates the action: both growths use the prices known now, so a price correction on the
        # segment (booked on its own) never leaks into it
        delta = self._growth(st, seg[0], seg[1]) - before
        seg[2] += delta
        self.counts["late_actions"] += 1
        return [SegmentDelta(e, k, seg[0], seg[1], x, delta, "action_revision" if revised else "late_action")]

    def _on_value(self, st: _State, e: str, s: date, v: float, k: datetime, o: datetime) -> list:
        if st.kind == "return":
            return self._on_return(st, e, s, v, k, o)
        if st.mark is None:
            st.prices[s] = v
            st.mark, st.first, st.mark_value = s, s, v
            return [FirstMark(e, k, s, v, o)]
        if s == st.mark:
            old = st.prices[s]
            st.prices[s] = v
            if v == old:
                return []
            st.mark_value = v
            self.counts["corrections_booked"] += 1
            return [MarkCorrection(e, k, s, self._level_ratio(st, s, old, v))]
        if s < st.mark:
            seen = s in st.prices
            old = st.prices.get(s)
            st.prices[s] = v
            if not seen:
                self.counts["late_prints"] += 1
                return [LatePrint(e, k, s)]
            if old == v:
                return []
            self.counts["older_corrections"] += 1
            carried = next((seg[1] for seg in st.segments if seg[0] == s), None)
            if carried is None:
                return [OlderCorrection(e, k, s, None, None)]
            ratio = self._level_ratio(st, s, old, v)
            out: list = [OlderCorrection(e, k, s, ratio, carried)]
            m = next((seg[0] for seg in st.segments if seg[1] == s), s)
            if st.mark == carried and self._dividend_in(st, m, carried):
                # through a dividend the held value does not telescope: the level at the mark moves by
                # ratio R_new / R_booked of the segment from s, a correction of the mark
                st.prices[s] = old
                booked = self._growth(st, s, carried)
                st.prices[s] = v
                k_to = ratio * self._growth(st, s, carried) / booked
                if k_to != 1.0:
                    out.append(MarkCorrection(e, k, carried, k_to))
            return out
        st.prices[s] = v
        m = st.mark
        g = self._growth(st, m, s)
        st.segments.append([m, s, g])
        st.mark, st.mark_value = s, v
        return [NewMark(e, k, s, m, g, v, o)]

    def _on_return(self, st: _State, e: str, s: date, r: float, k: datetime, o: datetime) -> list:
        if st.mark is None:
            st.returns[s] = r
            st.mark, st.first, st.level, st.mark_value = s, s, 1.0, 1.0
            return [FirstMark(e, k, s, 1.0, o)]
        if s > st.mark:
            st.returns[s] = r
            m = st.mark
            g = 1.0 + r
            st.segments.append([m, s, g])
            st.level *= g
            st.mark, st.mark_value = s, st.level
            return [NewMark(e, k, s, m, g, st.level, o)]
        old = st.returns.get(s)
        st.returns[s] = r
        if old is not None and old == r:
            return []
        seg = self._segment_of(st, s)
        if seg is None:  # at or before the first mark: no position could hold it
            self.counts["late_prints" if old is None else "older_corrections"] += 1
            return [LatePrint(e, k, s)] if old is None else [OlderCorrection(e, k, s)]
        # the segment's growth becomes R_seg (1 + r_new) / (1 + r_old): the delta keeps the growth to the
        # segment end (a late return inside a gap compounds with the booked return)
        base = 0.0 if old is None else old
        delta = seg[2] * ((1.0 + r) / (1.0 + base) - 1.0)
        seg[2] += delta
        if old is None:
            self.counts["late_returns"] += 1
            return [SegmentDelta(e, k, seg[0], seg[1], s, delta, "late_return")]
        return [SegmentDelta(e, k, seg[0], seg[1], s, delta, "return_correction")]
