"""Shared pieces of the designs: specifications, the design frame, session series and drop counting."""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

from quant_lab.data.records import Event
from quant_lab.data.series import SeriesFrame
from quant_lab.designs.targets import Target
from quant_lab.errors import LookAheadError, QuantLabError, QuantLabWarning
from quant_lab.measures.base import bind_measure, get_measure
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.knownat import ensure_utc
from quant_lab.pit.view import Basis, PointInTimeView
from quant_lab.sources.base import event_known_at
from quant_lab.stats._common import json_safe

__all__ = [
    "BASE_DROP_KEYS",
    "AttrControl",
    "DesignFrame",
    "ItemClocks",
    "MeasureSpec",
    "PriorEventControl",
    "TargetSpec",
]

BASE_DROP_KEYS = ("edge", "missing_target", "non_trading_day")

TARGET_VINTAGE = "latest_known_at_as_of"
"""Which version of a target series the designs read: the latest version known at the view's
``as_of`` (revisions published before ``as_of`` are used). A first-print option is future work."""
"""Always present in ``DesignFrame.dropped``; other keys appear only when their count is positive."""

NAN = float("nan")


def bad_design(msg: str) -> QuantLabError:
    return QuantLabError("bad_design", msg)


def bad_control(msg: str) -> QuantLabError:
    return QuantLabError("bad_control", msg)


# --- specifications ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TargetSpec:
    """A series read through the view: ``source`` (a market source), ``series_id``, the target ``fn``.

    ``entity`` selects the series' entity; ``None`` means the row's own entity (``event.entity.value``).
    As a design target, ``fn`` is evaluated at the row's position. As a control, ``fn`` must read only
    sessions before the row (its span ends at ``-1`` or earlier). A panel's total-return series has no
    ``fn``: its windows are the targets.
    """

    source: str
    series_id: str
    fn: Target | None = None
    entity: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or not self.source:
            raise bad_design(f"a target spec needs a source name, got {self.source!r}")
        if not isinstance(self.series_id, str) or not self.series_id:
            raise bad_design(f"a target spec needs a series id, got {self.series_id!r}")
        if self.fn is not None and not isinstance(self.fn, Target):
            raise bad_design(f"fn must be a Target, got {type(self.fn).__name__}")
        if self.entity is not None and (not isinstance(self.entity, str) or not self.entity):
            raise bad_design(f"entity must be a non-empty string or None, got {self.entity!r}")

    def entity_for(self, event: Event) -> str:
        return self.entity if self.entity is not None else event.entity.value


@dataclass(frozen=True, slots=True)
class MeasureSpec:
    """A registered measure (``name``) with fixed ``params``, computed for each row's event.

    The name is checked against the registry when a design uses it (``[unknown_measure]``)."""

    name: str
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise bad_design(f"a measure spec needs a measure name, got {self.name!r}")
        if not isinstance(self.params, Mapping):
            raise bad_design(f"measure {self.name!r}: params must be a mapping")


@dataclass(frozen=True, slots=True)
class AttrControl:
    """A numeric attribute of the event (``event.attrs[key]``), e.g. a surprise proxy.

    Missing, non-numeric or non-finite values are missing controls. The attribute must itself be
    known at the event (the event source is responsible for that).
    """

    key: str

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise bad_control(f"an attribute control needs a key, got {self.key!r}")

    def value(self, event: Event) -> float:
        raw = event.attrs.get(self.key)
        if isinstance(raw, bool) or not isinstance(raw, int | float | np.integer | np.floating):
            return NAN
        out = float(raw)
        return out if math.isfinite(out) else NAN


@dataclass(frozen=True, slots=True)
class PriorEventControl:
    """The information released by the latest earlier event of ``prior_type`` (event designs only).

    Its value is ``target.fn`` at that prior event's post row, aligned like the design's own events.
    The prior event is read through the view (``view.events(source, prior_type)``): the latest one with
    ``event_time`` strictly before the row's event and known (``event_known_at``) by the row's aligned
    instant. No such event, or a missing value, is a missing control. Series values are those known at
    the row's aligned instant. When the prior event's post row is at or after the event's own post row
    on the control's series (a same-day statement and event under ``close_to_close``), the control would
    repeat the target: the row is dropped under ``prior_same_row``, whatever the series' timestamps.
    """

    source: str
    prior_type: str
    target: TargetSpec

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or not self.source:
            raise bad_control(f"a prior-event control needs an event source, got {self.source!r}")
        if not isinstance(self.prior_type, str) or not self.prior_type:
            raise bad_control(f"a prior-event control needs a prior event type, got {self.prior_type!r}")
        if not isinstance(self.target, TargetSpec) or self.target.fn is None:
            raise bad_control("a prior-event control needs a TargetSpec with a target fn")


Control = TargetSpec | AttrControl | PriorEventControl


# --- the design frame ----------------------------------------------------------------------------


@dataclass(frozen=True)
class DesignFrame:
    """The rows of a design and what was left out.

    - ``df``: one row per kept event (columns documented by each design);
    - ``dropped``: counts by reason. ``"edge"``, ``"missing_target"`` and ``"non_trading_day"`` are always
      present; ``"missing_control"``, ``"measure_nan"``, ``"item_not_known"``, ``"prior_same_row"``,
      ``"not_in_universe"``, ``"universe_missing"``, ``"no_series"``, ``"series_ended"`` and
      ``"low_benchmark_coverage"`` appear only when positive. A dropped row is never filled (with zero or
      anything else);
    - ``dropped_ids``: the event ids behind each positive count, in input order;
    - ``diagnostics``: ``{event_id: {measure column: what the measure recorded}}`` for kept rows whose
      measures recorded something;
    - ``ex_post_metadata``: the view's disclosures after the design read its data (system-knowledge
      tables such as a universe definition, encoders with a late cutoff);
    - ``meta``: the design's parameters and summary facts, JSON-safe;
    - ``dropped_by_column``: ``{column: event ids}`` for rows dropped as ``missing_target``,
      ``missing_control`` or ``measure_nan``, under every column whose value was missing at the stage
      that dropped the row (targets, then controls, then measures: a row dropped for a control never
      had its measures computed).
    """

    df: pd.DataFrame
    dropped: dict[str, int]
    dropped_ids: dict[str, list[str]] = field(default_factory=dict)
    diagnostics: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    ex_post_metadata: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    dropped_by_column: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """A JSON-safe summary (no rows): row count, drops, disclosures, meta and diagnostics."""
        return json_safe(
            {
                "n_rows": len(self.df),
                "dropped": self.dropped,
                "dropped_ids": self.dropped_ids,
                "dropped_by_column": self.dropped_by_column,
                "ex_post_metadata": self.ex_post_metadata,
                "meta": self.meta,
                "diagnostics": self.diagnostics,
            }
        )


class Drops:
    """Counts dropped rows by reason, keeping the event ids."""

    def __init__(self) -> None:
        self._ids: dict[str, list[str]] = {}
        self._columns: dict[str, list[str]] = {}

    def add(self, reason: str, event_id: str, columns: Iterable[str] = ()) -> None:
        """Drop ``event_id`` for ``reason``; ``columns`` are the columns whose missing value caused it."""
        self._ids.setdefault(reason, []).append(event_id)
        for c in columns:
            self._columns.setdefault(c, []).append(event_id)

    def columns(self) -> dict[str, list[str]]:
        return {k: list(v) for k, v in self._columns.items()}

    def counts(self) -> dict[str, int]:
        out = {k: len(self._ids.get(k, [])) for k in BASE_DROP_KEYS}
        out.update({k: len(v) for k, v in self._ids.items() if k not in BASE_DROP_KEYS})
        return out

    def ids(self) -> dict[str, list[str]]:
        return {k: list(v) for k, v in self._ids.items()}


# --- input checks --------------------------------------------------------------------------------


def check_events(view: PointInTimeView, events: str | Sequence[Event], event_type: str | None) -> list[Event]:
    """Events from the view (``events`` names an event source) or a given list checked against it.

    A given event must be known at the view's ``as_of`` (``LookAheadError`` otherwise) and, when
    ``event_type`` is set, of that type (``[bad_events]``); ids must be unique.
    """
    if isinstance(events, str):
        if event_type is None:
            raise QuantLabError("bad_events", "name the event type to read events from a source")
        out = view.events(events, event_type)
    else:
        out = list(events)
        for e in out:
            if not isinstance(e, Event):
                raise QuantLabError("bad_events", f"expected Event objects, got {type(e).__name__}")
            if event_type is not None and e.event_type != event_type:
                raise QuantLabError(
                    "bad_events", f"event {e.event_id!r} is of type {e.event_type!r}, not {event_type!r}"
                )
            if event_known_at(e) > view.as_of:
                raise LookAheadError(
                    f"event {e.event_id!r} is known at {event_known_at(e).isoformat()}, "
                    f"after as_of {view.as_of.isoformat()}"
                )
    seen: set[str] = set()
    dup = sorted({e.event_id for e in out if e.event_id in seen or seen.add(e.event_id)})
    if dup:
        raise QuantLabError("bad_events", f"event ids appear more than once: {dup[:5]}")
    return out


def check_measures(measures: Mapping[str, MeasureSpec] | None) -> dict[str, MeasureSpec]:
    out = dict(measures or {})
    for k, v in out.items():
        if not isinstance(v, MeasureSpec):
            raise bad_design(f"measure {k!r} must be a MeasureSpec, got {type(v).__name__}")
        get_measure(v.name)  # an unknown name fails before any row is computed
    return out


def check_controls(controls: Mapping[str, Control] | None, *, prior_allowed: bool) -> dict[str, Control]:
    out = dict(controls or {})
    for k, c in out.items():
        if isinstance(c, PriorEventControl):
            if not prior_allowed:
                raise bad_control(f"control {k!r}: prior-event controls belong to event designs")
        elif isinstance(c, TargetSpec):
            if c.fn is None:
                raise bad_control(f"control {k!r}: a series control needs a target fn")
            if c.fn.span[1] > -1:
                raise bad_control(
                    f"control {k!r}: {c.fn.name} reads the row's session or later (span {c.fn.span}); "
                    "a control must end before the row"
                )
        elif not isinstance(c, AttrControl):
            raise bad_control(f"control {k!r} has unsupported type {type(c).__name__}")
    return out


def check_columns(*groups: Iterable[str]) -> None:
    seen: set[str] = set()
    for g in groups:
        for name in g:
            if not isinstance(name, str) or not name:
                raise bad_design(f"column names must be non-empty strings, got {name!r}")
            if name in seen:
                raise bad_design(f"column {name!r} is declared twice")
            seen.add(name)


# --- session series ------------------------------------------------------------------------------


@dataclass(frozen=True)
class SessionSeries:
    """One entity's values on every calendar session from its first to its last valid date.

    ``values`` is NaN where a session has no row; ``observed`` is NaT there. Rows on days that are not
    sessions of the calendar are left out and counted in ``off_calendar``.
    """

    sessions: list[date]
    values: np.ndarray
    observed: list[pd.Timestamp | None]
    off_calendar: int
    _pos: dict[date, int] = field(init=False, repr=False, compare=False)
    _days: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_pos", {d: i for i, d in enumerate(self.sessions)})
        object.__setattr__(self, "_days", np.array(self.sessions, dtype="datetime64[D]").astype(np.int64))

    def index(self, d: date) -> int | None:
        return self._pos.get(d)

    def day_numbers(self) -> np.ndarray:
        """The sessions as days since the epoch (int64), sorted."""
        return self._days

    def __len__(self) -> int:
        return len(self.sessions)


def session_series(
    frame: SeriesFrame, series_id: str, entity: str, calendar: TradingCalendar
) -> SessionSeries:
    """``frame`` (a single version per valid date, e.g. after ``asof``) on ``calendar``'s sessions."""
    df = frame.df
    return _session_series(
        df[(df["series_id"] == series_id) & (df["entity"] == entity)], series_id, entity, calendar
    )


def _session_series(
    df: pd.DataFrame, series_id: str, entity: str, calendar: TradingCalendar
) -> SessionSeries:
    """One entity's rows of one table (already selected) on ``calendar``'s sessions."""
    if df.empty:
        return SessionSeries([], np.array([], dtype=float), [], 0)
    if df["valid_date"].duplicated().any():
        raise QuantLabError("multiple_versions", f"series {series_id!r} entity {entity!r}: call asof() first")
    by_date = df.set_index("valid_date")
    try:
        sessions = calendar.sessions_in_range(min(by_date.index), max(by_date.index))
    except QuantLabError as e:
        if e.code != "calendar_out_of_range":
            raise
        raise QuantLabError(
            "calendar_out_of_range",
            f"series {series_id!r} entity {entity!r} leaves the calendar: {e.message}",
        ) from None
    on = set(sessions)
    off = sum(1 for d in by_date.index if d not in on)
    aligned = by_date.reindex(pd.Index(sessions, dtype=object))
    values = aligned["value"].to_numpy(dtype=float)
    observed = [None if pd.isna(o) else o for o in aligned["observed_at"]]
    return SessionSeries(sessions, values, observed, off)


class SeriesReader:
    """Reads tables through the view once and caches them (latest version known at ``as_of``)."""

    def __init__(self, view: PointInTimeView, calendar: TradingCalendar) -> None:
        self.view = view
        self.calendar = calendar
        self._raw: dict[tuple[str, str], SeriesFrame] = {}
        self._latest: dict[tuple[str, str], SeriesFrame] = {}
        self._sessions: dict[tuple[str, str, str], SessionSeries] = {}
        self._groups: dict[tuple[str, str], dict[str, pd.DataFrame]] = {}
        self._versions: dict[tuple[str, str], dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}

    def _entity_versions(
        self, source: str, series_id: str
    ) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Every version of the table (as served by the view), split once per entity and sorted by
        ``known_at``: ``(known_at in ns, valid_date as day numbers, value)``. Memory is one copy of the
        table, whatever the number of instants asked."""
        key = (source, series_id)
        if key not in self._versions:
            df = self.raw(source, series_id).df
            df = df[df["series_id"] == series_id].sort_values("known_at", kind="stable")
            out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            for entity, sub in df.groupby("entity", sort=False):
                out[str(entity)] = (
                    sub["known_at"].to_numpy(dtype="datetime64[ns]").astype(np.int64),
                    np.array(sub["valid_date"].tolist(), dtype="datetime64[D]").astype(np.int64),
                    sub["value"].to_numpy(dtype=float),
                )
            self._versions[key] = out
        return self._versions[key]

    def known_values(
        self, source: str, series_id: str, entity: str, ss: SessionSeries, t: datetime
    ) -> np.ndarray:
        """``ss``'s sessions with the values known at ``t`` (inclusive): for each valid date, the latest
        version with ``known_at <= t``, NaN if none (the same rule as ``SeriesFrame.asof``).

        Nothing is cached per instant: the cost is one pass over the entity's own versions."""
        out = np.full(len(ss), NAN)
        versions = self._entity_versions(source, series_id).get(entity)
        if versions is None or not len(ss):
            return out
        known, days, values = versions
        n = int(np.searchsorted(known, pd.Timestamp(t).value, side="right"))  # sorted by known_at
        if n == 0:
            return out
        grid = ss.day_numbers()
        at = np.searchsorted(grid, days[:n])
        ok = at < len(grid)
        ok[ok] = grid[at[ok]] == days[:n][ok]
        slots, vals = at[ok][::-1], values[:n][ok][::-1]  # newest version first
        slots, first = np.unique(slots, return_index=True)
        out[slots] = vals[first]
        return out

    def raw(self, source: str, series_id: str) -> SeriesFrame:
        key = (source, series_id)
        if key not in self._raw:
            self._raw[key] = self.view.series(source, series_id)
        return self._raw[key]

    def latest(self, source: str, series_id: str) -> SeriesFrame:
        key = (source, series_id)
        if key not in self._latest:
            self._latest[key] = self.raw(source, series_id).asof(self.view.as_of)
        return self._latest[key]

    def sessions(self, source: str, series_id: str, entity: str) -> SessionSeries:
        key = (source, series_id, entity)
        if key not in self._sessions:
            table = (source, series_id)
            if table not in self._groups:  # split the table once, not once per entity
                df = self.latest(source, series_id).df
                df = df[df["series_id"] == series_id]
                self._groups[table] = {str(k): g for k, g in df.groupby("entity", sort=False)}
            sub = self._groups[table].get(entity)
            if sub is None:
                sub = self.latest(source, series_id).df.iloc[0:0]
            self._sessions[key] = _session_series(sub, series_id, entity, self.calendar)
        return self._sessions[key]

    def off_calendar(self) -> dict[str, int]:
        return {
            f"{s}:{sid}:{e}": ss.off_calendar for (s, sid, e), ss in self._sessions.items() if ss.off_calendar
        }


# --- the row's instant ---------------------------------------------------------------------------


def row_view(view: PointInTimeView, t: datetime, basis: Basis | None = None) -> PointInTimeView:
    """The view a row's measures are computed in: ``view`` at the row's instant ``t`` (an instant after
    the view's ``as_of`` reads at ``as_of``: no view sees further than the study's)."""
    t = ensure_utc(pd.Timestamp(t).to_pydatetime(), "t")
    return view.at(min(t, view.as_of), basis)


class ItemClocks:
    """When each item document became readable, to check it is known at a row's instant.

    The item documents of an event are its ``doc_ids`` in the text source of each measure that names one
    (``params["text_source"]``); their clock is the document's ``known_at`` (or ``released_at`` under that
    basis), read once through ``view``. A document the view does not show at all counts as not known (a
    reader may not tell it from one known later). Measures naming no text source are not checked here: a
    read they make past the row's instant still raises ``LookAheadError`` in the row's view.
    """

    def __init__(self, view: PointInTimeView, measures: Mapping[str, MeasureSpec], basis: Basis) -> None:
        self.sources = sorted(
            {s for m in measures.values() if isinstance(s := m.params.get("text_source"), str) and s}
        )
        whole = view.at(view.as_of, basis)
        if basis == "released_at":
            clock = lambda d: d.released_at
        else:
            clock = lambda d: d.known_at.at
        self._clocks = {s: {d.doc_id: clock(d) for d in whole.documents(s)} for s in self.sources}

    def not_known(self, event: Event, t: datetime) -> bool:
        """Whether one of ``event``'s item documents was not known at ``t``."""
        for s in self.sources:
            clocks = self._clocks[s]
            for doc_id in event.doc_ids:
                c = clocks.get(doc_id)
                if c is None or c > t:
                    return True
        return False


def warn_item_not_known(drops: Drops, instant: str) -> None:
    """The ``[item_not_known]`` warning when rows were dropped because their document came later."""
    ids = drops.ids().get("item_not_known")
    if ids:
        warnings.warn(
            QuantLabWarning(
                f"[item_not_known] {len(ids)} row(s) dropped: their item document was not known at the "
                f"row's instant ({instant}), it was published later ({ids[:5]})"
            ),
            stacklevel=3,
        )


def compute_measures(
    view: PointInTimeView, event: Event, measures: Mapping[str, MeasureSpec]
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """Each measure through ``bind_measure`` with its own diagnostics sink, in ``view`` (the designs pass
    the view at the row's instant, ``row_view``)."""
    values: dict[str, float] = {}
    diags: dict[str, dict[str, Any]] = {}
    for col, spec in measures.items():
        sink: dict[str, Any] = {}
        values[col] = bind_measure(spec.name, event, spec.params, diagnostics=sink)(view)
        if sink:
            diags[col] = sink
    return values, diags
