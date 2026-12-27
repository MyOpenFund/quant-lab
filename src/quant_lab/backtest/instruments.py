"""Instruments, input refusals and the mark tracker.

Price inputs are never re-based: ``price`` classes read raw closes plus corporate actions
(dividends with their ex-date, split factors), ``index`` classes a level never re-based, ``return`` classes
producer returns. ``InstrumentBook.check_inputs(view)`` refuses, on what the run's root view can see:

- ``[rebased_series]``: one ``known_at`` rewrites at least ``rebase_min_sessions`` earlier sessions of a
  price or index series by a common factor (``|ratio/median - 1| <= rebase_tolerance`` and
  ``|median - 1| > rebase_tolerance``);
- ``[observed_after_known]``: a row observed after it was known;
- ``[dated_after_known]``: a value row (close, level, return) dated more than
  ``DATED_AFTER_KNOWN_SLACK_SESSIONS`` sessions after the local date (calendar time zone) of its ``known_at``:
  it describes a session that had not come when it was published (a typo in the date or the time);
- ``[not_a_session]``: a value row dated on a day that is not a session of the schedule's calendar (or, with
  ``non_session_rows: drop``, the rows are dropped and disclosed as ``non_session_rows_dropped``);
- an action row (dividend, split) dated on a day that is not a session is moved to the next session, its
  economic ex-date, in both modes (disclosed as ``actions_moved_to_session``; ``action_session`` and
  ``action_sessions`` give the session, and the tracker, ``MarketReader`` and the reference path all move it);
  two rows of one entity and series with different dates landing on one session are refused
  (``[action_session_collision]``, the message gives the fix);
- ``[bad_price]``: a non-finite or non-positive close or level, a split factor <= 0, a negative dividend, a
  return <= -1.

``MarkTracker.advance(view, after)`` turns the rows that became known in ``(after, view.as_of]`` into data
events, in ``known_at`` order (an action row counts at its ``action_session``); within one instant, action rows first, then price rows in (session, entity)
order. Each entity has a **mark**: the last session whose price is booked.

- a first price gives ``FirstMark``; a price for a session after the mark gives ``NewMark`` with the growth
  from the mark (price: ``(raw(s') F(m, s') + sum_x D_x F(m, x)) / raw(m)``, ``F`` the product of split factors
  with ex-date in ``(m, x]``, ``x`` the dividend ex-dates in ``(m, s']``; ``pre_split`` dividends are not
  scaled; index: ``level(s')/level(m)``; return: ``1 + r(s')``);
- a new value for the mark's own session gives ``MarkCorrection`` whose ``ratio`` is that of the level:
  ``R_new / R_old`` of the segment ending at the mark with the actions its growth booked (the price ratio
  ``new/old`` unless that growth held a dividend);
- a first print for an older session gives ``LatePrint`` (counted, never booked); a revision of an older
  session gives ``OlderCorrection`` with the same level ``ratio`` and ``carried_to`` (counted; the next growth
  already used the corrected chain, so the ledger only re-prices a fill at that session and moves the held
  value's attribution back to it, see ``accounting``). With a dividend booked in the growth of the segment
  ending at the session, the held value does not telescope: ``after`` (``ratio x old / new``) rescales the level
  from ``carried_to`` on;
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
from quant_lab.pit.view import PointInTimeView

__all__ = [
    "DATED_AFTER_KNOWN_SLACK_SESSIONS",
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
    "action_sessions",
]

# A value row may be dated at most this many sessions after the local date (calendar time zone) of its known_at:
# a close published in the evening, or on a weekend, describes the next session at the latest [OURS: one
# session of slack, so a print known before its session's UTC date passes and a date typed months ahead does not]
DATED_AFTER_KNOWN_SLACK_SESSIONS = 1
# From this share of a series' rows known before their session's close on the sheet's calendar, the class is read
# as closing earlier (another market), and value_rows_known_before_close says so in a plain line [OURS]
EARLY_CLASS_SHARE = 0.9


# --- events -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FirstMark:
    entity: str
    known_at: datetime
    session: date
    value: float
    observed_at: datetime
    across: float | None = None  # a reused id's restart: the growth the gap would have carried (never booked)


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
    """A revision of a session older than the mark. ``ratio`` is the level's at ``session`` (``R_new / R_old`` of
    the segment ending there, as booked: the price ratio ``new / old`` without a booked dividend); ``carried_to``
    is the end of the booked segment that starts at ``session`` (where the held-through value telescoped);
    ``after`` is the ratio of the level from ``carried_to`` on (``ratio x old / new``: 1 without a booked dividend,
    where the level telescopes). ``ratio`` and ``carried_to`` are ``None`` when nothing booked can be re-priced:
    a return class, or a session that never was a mark."""

    entity: str
    known_at: datetime
    session: date
    ratio: float | None = None
    carried_to: date | None = None
    after: float = 1.0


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
_COLLISION_FIX = {"dividends": "summed dividend", "splits": "product of the split factors"}


def action_sessions(calendar: TradingCalendar, dates) -> list[date]:
    """Each date's session: the date itself when it is a session, else the next session (an action dated on a
    weekend or a holiday takes effect at the next session, its economic ex-date). A date outside the calendar
    range is ``[calendar_out_of_range]``."""
    values = list(dates)
    if not values:
        return []
    days = calendar.session_days()
    arr = np.array(values, dtype="datetime64[D]")
    if arr.min() < days[0] or arr.max() > days[-1]:
        bad = values[int(np.argmin(arr))] if arr.min() < days[0] else values[int(np.argmax(arr))]
        raise QuantLabError(
            "calendar_out_of_range",
            f"{bad} is outside the {calendar.name} calendar range {days[0]}..{days[-1]}",
        )
    return list(days[np.searchsorted(days, arr, side="left")].astype(object))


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

    def __init__(self, classes: dict, calendar: str, period_end: date | None = None,
                 reuse_after_sessions: int | None = None) -> None:  # fmt: skip
        self.classes = dict(classes)
        self.calendar = TradingCalendar(calendar)
        self.period_end = period_end  # action rows taking effect after it never refuse a run
        # a name printing again after at least this many sessions without a price is a new instrument (None: never)
        self.reuse_after_sessions = reuse_after_sessions
        self._class_of: dict[str, str] = {}
        self._action_session: dict[date, date] = {}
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
        return cls(sheet.instruments, sheet.schedule.calendar, sheet.period.end,
                   sheet.universe.delisting.reuse_after_sessions)  # fmt: skip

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

    def action_session(self, d: date) -> date:
        """The session an action dated ``d`` takes effect at: ``d`` on a session, else the next session."""
        out = self._action_session.get(d)
        if out is None:
            out = self._action_session[d] = action_sessions(self.calendar, [d])[0]
        return out

    def action_dates(self, dates) -> list[date]:
        """``action_session`` of each date (memoised per date)."""
        values = list(dates)
        new = [d for d in set(values) if d not in self._action_session]
        if new:
            self._action_session.update(zip(new, action_sessions(self.calendar, new), strict=True))
        return [self._action_session[d] for d in values]

    # --- refusals ---------------------------------------------------------------------------------------

    def check_inputs(self, view) -> None:
        """Refuse bad inputs among the rows ``view`` can see (see the module docstring): the first refusal."""
        self._reset_disclosures()
        for s in self.series:
            self._check_series(view, s)

    def input_problems(self, view) -> list[QuantLabError]:
        """Every series' first refusal (at most one per series, in series order), without raising: what
        ``check_inputs`` would refuse, all at once (``validate`` lists them)."""
        self._reset_disclosures()
        out = []
        for s in self.series:
            try:
                self._check_series(view, s)
            except QuantLabError as e:
                out.append(e)
        return out

    def _reset_disclosures(self) -> None:
        drop = ("non_session_rows_dropped", "actions_moved_to_session", "value_rows_known_before_close")
        self.disclosures = [d for d in self.disclosures if d.code not in drop]

    def _check_series(self, view, s: _Series) -> None:
        spec = self.classes[s.cls]
        df = view.series(s.source, s.series_id).df
        if df.empty:
            return
        if spec.entities is not None:
            df = df[df["entity"].isin(spec.entities)]
            if df.empty:
                return
        if s.role in _ACTION_ROLES:
            df = self._move_actions(view, s, spec, df)
        else:
            df = self._check_values(s, spec, df)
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

    def _check_values(self, s: _Series, spec, df: pd.DataFrame) -> pd.DataFrame:
        """A value series: observed after known, then non-session rows (refused or dropped), then dated after
        known; the rows kept."""
        late = df["observed_at"] > df["known_at"]
        if late.any():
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
                    f"{s.source}:{s.series_id}: {n} row(s) dated on a day that is not a {self.calendar.name} "
                    f"session; set non_session_rows: drop on class {s.cls!r} to drop them (dividends and splits "
                    "are moved to the next session, never dropped)",
                )
            self.disclosures.append(
                Disclosure("non_session_rows_dropped", f"{s.source}:{s.series_id}: {n} row(s) dropped", n)
            )
            df = df[ok]
        self._check_dated_after_known(s, df)
        return df

    def _check_dated_after_known(self, s: _Series, df: pd.DataFrame) -> None:
        """``[dated_after_known]``, and the count of rows known before their session's close (the residual the
        slack lets through: disclosed)."""
        if df.empty:
            return
        days = self.calendar.session_days()
        known_utc = df["known_at"].dt.tz_convert(None).to_numpy()
        local = (
            df["known_at"]
            .dt.tz_convert(self.calendar.tz)
            .dt.tz_localize(None)
            .to_numpy()
            .astype("datetime64[D]")
        )
        pos = np.searchsorted(days, local, side="right") + (DATED_AFTER_KNOWN_SLACK_SESSIONS - 1)
        inside = pos < len(days)
        limit = np.where(inside, days[np.minimum(pos, len(days) - 1)], np.datetime64("9999-12-31", "D"))
        uniq, inv = np.unique(df["valid_date"].to_numpy(), return_inverse=True)  # each date converted once
        valid = np.array(list(uniq), dtype="datetime64[D]")[inv]
        bad = valid > limit
        if bad.any():
            r = df[bad].iloc[0]
            raise QuantLabError(
                "dated_after_known",
                f"{s.source}:{s.series_id}: {int(bad.sum())} row(s) dated more than "
                f"{DATED_AFTER_KNOWN_SLACK_SESSIONS} session(s) after the day they were known (first: {r['entity']} "
                f"{r['valid_date']}, known at {pd.Timestamp(r['known_at']).isoformat()}): stamp known_at when the "
                "value was published, its local date no earlier than the session before valid_date (a typed date "
                "or time is the usual cause); a value fixed in advance is still earned at its session: stamp "
                "known_at at that session's close, and publish the declared rate as a separate series for the model",
            )
        uniq_close = np.array(
            [np.datetime64(self.calendar.close_utc(d).replace(tzinfo=None), "ns") for d in uniq]
        )
        early = int((known_utc < uniq_close[inv]).sum())
        if early:
            cal = self.calendar.name
            message = (
                # nearly every row: the class's market closes before the sheet's calendar (or publishes at a fixed
                # earlier time), which is how it should read, not a residual of the slack
                f"class {s.cls} ({s.source}:{s.series_id}) closes before {cal}: its rows are known before {cal}'s "
                f"close ({early} of {len(df)} rows), so a decision at that close sees the session's prints"
                if early >= EARLY_CLASS_SHARE * len(df)
                else f"{s.source}:{s.series_id}: {early} row(s) known before their session's {cal} close (allowed "
                "within the one session of slack; a model reading them at an earlier decision may see a value its "
                "session had not yet closed on)"
            )
            self.disclosures.append(Disclosure("value_rows_known_before_close", message, early))

    def _latest_actions(self, s: _Series, df: pd.DataFrame) -> pd.DataFrame:
        """The latest value of each (entity, date) of an action series, neutral rows (a zero dividend, a split
        factor of 1) left out, with its session (``session``); rows taking effect after the period left out."""
        last = df.sort_values("known_at", kind="stable").drop_duplicates(
            ["entity", "valid_date"], keep="last"
        )
        neutral = 0.0 if s.role == "dividends" else 1.0
        last = last[last["value"].to_numpy(dtype=float) != neutral]
        out = pd.DataFrame(
            {
                "entity": last["entity"].to_numpy(),
                "date": list(last["valid_date"]),
                "session": self._sessions_of(s, last),
            },
        )
        if self.period_end is not None and len(out):
            out = out[[x <= self.period_end for x in out["session"]]]
        return out

    def _sessions_of(self, s: _Series, df: pd.DataFrame) -> list[date]:
        try:
            return self.action_dates(df["valid_date"])
        except QuantLabError as e:
            if e.code != "calendar_out_of_range":
                raise
            days = self.calendar.session_days()
            lo, hi = days[0].astype(date), days[-1].astype(date)
            r = next(r for _, r in df.iterrows() if not lo <= r["valid_date"] <= hi)
            raise QuantLabError(
                "calendar_out_of_range",
                f"{s.source}:{s.series_id} ({s.role}): {r['entity']} {r['valid_date']} is outside the "
                f"{self.calendar.name} calendar range {lo}..{hi}",
            ) from e

    def _move_actions(self, view, s: _Series, spec, df: pd.DataFrame) -> pd.DataFrame:
        """An action series with every row on its session (``action_session``): moved rows disclosed; refused,
        on the latest non-neutral value of each date up to the period's end, two rows of one entity with
        different dates on one session, and a dividend moved across a split of its entity."""
        orig = list(df["valid_date"])
        moved = self._sessions_of(s, df)
        is_moved = [a != b for a, b in zip(orig, moved, strict=True)]
        if not any(is_moved):
            return df
        latest = self._latest_actions(s, df)
        clash = latest[latest.duplicated(["entity", "session"], keep=False)]
        if not clash.empty:
            first = clash.sort_values(["entity", "session", "date"], kind="stable")
            e, sess = first["entity"].iloc[0], first["session"].iloc[0]
            dates = sorted(first[(first["entity"] == e) & (first["session"] == sess)]["date"])
            raise QuantLabError(
                "action_session_collision",
                f"{s.source}:{s.series_id}: {e} has {s.role} rows dated {', '.join(str(d) for d in dates)}, which "
                f"all take effect at session {sess} (an action on a day that is not a session moves to the next "
                "session): correct the date or remove the superseded row (a zero dividend or a split factor of 1 "
                f"withdraws one); if both are real, write one row on {sess} with the {_COLLISION_FIX[s.role]}",
            )
        if (
            s.role == "dividends"
            and spec.splits
            and getattr(spec, "dividend_basis", "post_split") == "post_split"
        ):
            self._refuse_crossing(view, s, spec, latest)
        # counted: the rows booked (the latest non-neutral value of each date, taking effect within the period)
        n = int(sum(d != x for d, x in zip(latest["date"], latest["session"], strict=True)))
        if n:
            self.disclosures.append(
                Disclosure(
                    "actions_moved_to_session",
                    f"{s.source}:{s.series_id}: {n} row(s) dated on a day that is not a {self.calendar.name} "
                    "session moved to the next session",
                    n,
                )
            )
        return df.assign(valid_date=moved)

    def _refuse_crossing(self, view, s: _Series, spec, dividends: pd.DataFrame) -> None:
        """``[dividend_crosses_split]``: a post-split dividend moved from ``d`` to session ``s`` while its entity
        has a split dated in ``(d, s]``: its units (before or after the split) are ambiguous."""
        moved = dividends[[d != x for d, x in zip(dividends["date"], dividends["session"], strict=True)]]
        if moved.empty:
            return
        sp = view.series(spec.source, spec.splits).df
        if spec.entities is not None:
            sp = sp[sp["entity"].isin(spec.entities)]
        sp = sp.sort_values("known_at", kind="stable").drop_duplicates(["entity", "valid_date"], keep="last")
        sp = sp[sp["value"].to_numpy(dtype=float) != 1.0]
        splits: dict[str, list[date]] = {}
        for e, d in zip(sp["entity"], sp["valid_date"], strict=True):
            splits.setdefault(str(e), []).append(d)
        for e, d, x in sorted(zip(moved["entity"], moved["date"], moved["session"], strict=True)):
            hit = sorted(y for y in splits.get(str(e), []) if d < y <= x)
            if hit:
                raise QuantLabError(
                    "dividend_crosses_split",
                    f"{s.source}:{s.series_id}: {e}'s dividend dated {d} moves to session {x}, across its split "
                    f"dated {hit[0]} ({spec.splits}): date the dividend on {x} in post-split units (or correct the "
                    "date)",
                )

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
    parts: dict[date, tuple[float, float]] = field(default_factory=dict)  # (F, div) booked at each price mark
    life: date | None = None  # the first mark of the current life, after a restart (a reused id)


def _known_since(view, s: _Series, after: datetime | None) -> list[tuple]:
    """The rows of ``s`` known in ``(after, view.as_of]`` as (entity, valid_date, value, known_at, observed_at). A
    plain view serves them as they are; one that wraps another is read through its own ``series_since``, so what
    it changes reaches the tracker (the look-ahead test's leaks are caught through such views)."""
    if type(view) is PointInTimeView:
        return view.rows_since(s.source, s.series_id, after)
    df = view.series_since(s.source, s.series_id, after).df
    return [
        (e, d, float(v), k.to_pydatetime(), o.to_pydatetime())
        for e, d, v, k, o in zip(df["entity"], df["valid_date"], df["value"], df["known_at"], df["observed_at"],
                                 strict=True)
    ]  # fmt: skip


class MarkTracker:
    """Turns newly known rows into data events (see the module docstring)."""

    def __init__(self, book: InstrumentBook, reuse_after_sessions: int | None = None) -> None:
        self.book = book
        self.reuse = reuse_after_sessions if reuse_after_sessions is not None else book.reuse_after_sessions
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
        f, div = self._parts(st, m, s)
        return (st.prices[s] * f + div) / st.prices[m]

    def _parts(self, st: _State, m: date, s: date) -> tuple[float, float]:
        """A price segment's split factor ``F(m, s)`` and its dividends in shares of ``s`` (the growth is
        ``(raw(s) F + div) / raw(m)``)."""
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
        return factor(m, s), div

    @staticmethod
    def _level_ratio(st: _State, s: date, old: float, new: float) -> tuple[float, float]:
        """The ratio a correction of session ``s``'s print (``old`` to ``new``) applies to the level at ``s``, and
        the one it applies from the next mark on. The first is ``R_new / R_old`` of the segment ending at ``s``
        with the actions its growth booked (a dividend known later went to cash, not into the level): ``(new F +
        D) / (old F + D)``, the price ratio without a booked dividend. The next growth divides by the print, so
        the level from the next mark on moves by ``ratio x old / new``: 1 without a booked dividend."""
        f, div = st.parts.get(s, (1.0, 0.0))
        if div == 0.0:
            return new / old, 1.0
        ratio = (new * f + div) / (old * f + div)
        return ratio, ratio * old / new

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
        out: list = []
        for k, rank, d, e, s, v, o in self._rows(view, after, until):
            self.book._assign(s.cls, e, k)
            st = self._st.get(e)
            if st is None:
                st = self._st[e] = _State(s.cls, s.kind)
            if rank == 0:
                out.extend(self._on_action(st, e, s.role, d, v, k))
            else:
                out.extend(self._on_value(st, e, d, v, k, o))
        return out

    def _rows(self, view, after: datetime | None, until: date | None) -> list[tuple]:
        """The rows ``advance`` books, in order: ``(known_at, rank, valid_date, entity, series, value, observed_at)``,
        an instant's action rows (rank 0) before its price rows."""
        rows = []
        for s in self.book.series:
            new = _known_since(view, s, after)
            spec = self.book.classes[s.cls]
            if spec.entities is not None:
                named = frozenset(spec.entities)
                new = [r for r in new if r[0] in named]
            # an action keeps its own date: for sessions m < s, m < d <= s exactly when m < action_session(d) <= s,
            # so every growth sees it at its session, and two dates of one session add up (dividends) or multiply
            # (splits) as two rows would; the cut at ``until`` (a session) is the same on either date
            if until is not None:
                new = [r for r in new if r[1] <= until]
            if s.role not in _ACTION_ROLES and spec.non_session_rows == "drop" and new:
                ok = self.book._session_mask([r[1] for r in new])
                new = [r for r, keep in zip(new, ok.tolist(), strict=True) if keep]
            rank = 0 if s.role in _ACTION_ROLES else 1
            rows.extend((k, rank, d, e, s, v, o) for e, d, v, k, o in new)
        rows.sort(key=lambda r: (r[0], r[1], r[2], r[3], r[4].role))
        return rows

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
        session = self.book.action_session(x)
        return [
            SegmentDelta(
                e, k, seg[0], seg[1], session, delta, "action_revision" if revised else "late_action"
            )
        ]

    def _restarts(self, st: _State, s: date, v: float) -> float | None:
        """A print ``s`` after at least ``reuse`` sessions without a price, on a class whose
        ``resume_beyond_bound`` is ``new_instrument``: the id names a new instrument. The state restarts (no
        growth across the gap, the old life's prices forgotten; actions dated after ``s``, the new life's, kept);
        counted. Returns the growth the gap would have carried (``FirstMark.across``), else None."""
        if self.reuse is None or st.mark is None or s <= st.mark or (s - st.mark).days - 1 < self.reuse:
            return (
                None  # fewer calendar days than the bound between them: fewer sessions too (the common case)
            )
        if getattr(self.book.classes[st.cls], "resume_beyond_bound", "new_instrument") != "new_instrument":
            return None
        if self.book.calendar.sessions_strictly_between(st.mark, s) < self.reuse:
            return None
        if st.kind == "return":
            across = 1.0 + v
        else:
            st.prices[s] = v
            across = self._growth(st, st.mark, s)
        fresh = _State(st.cls, st.kind)
        fresh.dividends = {x: a for x, a in st.dividends.items() if x > s}
        fresh.splits = {x: a for x, a in st.splits.items() if x > s}
        st.__dict__.update(fresh.__dict__)
        st.life = s
        self.counts["prices_resumed_as_new"] += 1
        return across

    def _old_life(self, st: _State, s: date) -> bool:
        """A row of the life before a restart, known after it: counted, never booked."""
        if st.life is not None and s < st.life:
            self.counts["late_after_reuse"] += 1
            return True
        return False

    def _on_value(self, st: _State, e: str, s: date, v: float, k: datetime, o: datetime) -> list:
        if st.kind == "return":
            return self._on_return(st, e, s, v, k, o)
        if self._old_life(st, s):
            return []
        across = self._restarts(st, s, v)
        if st.mark is None:
            st.prices[s] = v
            st.mark, st.first, st.mark_value = s, s, v
            return [FirstMark(e, k, s, v, o, across)]
        if s == st.mark:
            old = st.prices[s]
            st.prices[s] = v
            if v == old:
                return []
            st.mark_value = v
            self.counts["corrections_booked"] += 1
            return [MarkCorrection(e, k, s, self._level_ratio(st, s, old, v)[0])]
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
            ratio, after = self._level_ratio(st, s, old, v)
            return [OlderCorrection(e, k, s, ratio, carried, after)]
        st.prices[s] = v
        m = st.mark
        g = self._growth(st, m, s)
        if st.kind == "price":
            st.parts[s] = self._parts(st, m, s)
        st.segments.append([m, s, g])
        st.mark, st.mark_value = s, v
        return [NewMark(e, k, s, m, g, v, o)]

    def _on_return(self, st: _State, e: str, s: date, r: float, k: datetime, o: datetime) -> list:
        if self._old_life(st, s):
            return []
        across = self._restarts(st, s, r)
        if st.mark is None:
            st.returns[s] = r
            st.mark, st.first, st.level, st.mark_value = s, s, 1.0, 1.0
            return [FirstMark(e, k, s, 1.0, o, across)]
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
