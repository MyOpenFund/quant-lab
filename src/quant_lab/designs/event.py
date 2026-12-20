"""Event design: one row per event, the target a change of a series around the event.

``EventDesign(event_type, align, non_trading_day, trim=None, post_after=timedelta(0), max_shift=60)`` is a
retrospective event study. Each event is placed at its aligned instant ``t = event_time + post_after``
(``post_after`` delays the reaction window, e.g. to let a press conference end) and then on the
target series' sessions:

- ``"close_to_close"``: the post row is the first session of ``calendar`` whose close is strictly after
  ``t`` (an event at or after the close, or after hours, moves to the next session; DST and early
  closes come from the calendar). The pre row is the session before it.
- ``"event_time_aware"``: the post row is the first session whose observation instant (the series'
  ``observed_at``, e.g. 15:30 New York for a yield) is strictly after ``t``. A session with no row gets
  the series' most common local observation time on that date, in the calendar's time zone, so a
  missing row is still placed correctly across DST changes (and then counted as a missing target).
  The observation instants must increase strictly from session to session and each must fall on its
  valid date in the calendar's time zone; otherwise ``[bad_series]`` (a silent misalignment is worse).
- With ``"close_to_close"`` on a series observed intraday (``observed_at`` before the close), an event
  after its post row's observation instant is measured by a change that precedes it: a
  ``QuantLabWarning`` ``[observation_before_event]`` is emitted and the event ids are listed in
  ``meta["observation_before_event"]`` (kept rows only: such rows are kept; use ``event_time_aware`` for such series).
- ``non_trading_day``: when the local date of ``t`` is not a session, ``"next"`` keeps the alignment
  above (the next session) and ``"drop"`` drops the event (``non_trading_day``).

``trim = (pre, post)``: a kept row needs ``pre`` sessions before and ``post`` sessions after its post row
inside the target series (room for date-shift placebos); events closer to the series edges are dropped
as ``edge``. ``trim=None`` (default) derives it from the placebo's largest shift ``max_shift`` (default
60, the register's ±6…60) and the targets: ``pre = max_shift + largest backward span``, ``post =
max_shift + largest forward span`` (``trim_for``), so every shifted target stays inside the series: a
one-session forward target gives (60, 61), ``abs_change`` (span (-1, 0)) gives (61, 60).
``meta["trim"]`` records the trim used and ``meta["trim_derived"]`` whether it was derived. Trimming applies to these retrospective studies only; panels use availability instead.

``rows(view, events, measures, targets, controls)``:

- ``events``: a list of ``Event`` (each must be known at ``view.as_of``) or the name of an event source,
  read through the view;
- ``targets``: ``{column: TargetSpec}`` (at least one); each series is read through the view, latest
  version known at ``as_of``;
- ``controls``: ``{column: TargetSpec | AttrControl | PriorEventControl}``. A series control must end
  before the post row and is computed from the versions known at ``t``;
- ``measures``: ``{column: MeasureSpec}``, computed per event through ``bind_measure`` with a
  diagnostics sink, in a view at the row's aligned instant ``t`` (``view.at``, the view's basis;
  ``meta["measure_instant"]``; an instant after ``as_of`` reads at ``as_of``).

Drops, in this order of precedence: ``non_trading_day``; ``edge`` (a target's span with the trim, or a
series control's span, leaves its series, or the calendar has no session for it); ``missing_target``
(a NaN target); ``prior_same_row`` (a prior-event control whose prior post row is at or after the
event's own post row on that series: the control would repeat the target); ``missing_control``;
``item_not_known`` (the event's document, in a measure's ``text_source``, was not known at ``t``; a
``QuantLabWarning`` ``[item_not_known]`` is raised); ``measure_nan``. Nothing is ever filled with zero.

Target vintage: targets read the latest version known at ``as_of`` (``meta["target_vintage"]``);
series controls read the versions known at ``t``.

Columns of ``df``: ``event_id``, ``event_type``, ``entity``, ``event_time``, ``aligned_at``,
``pre_row_date`` and ``post_row_date`` (of the first target; with several targets, the others add
``<column>_post_row_date``), then the targets, controls and measures by column name.
"""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Any, Literal

import numpy as np
import pandas as pd

from quant_lab.data.records import Event
from quant_lab.designs._common import (
    NAN,
    TARGET_VINTAGE,
    AttrControl,
    Control,
    DesignFrame,
    Drops,
    ItemClocks,
    MeasureSpec,
    PriorEventControl,
    SeriesReader,
    SessionSeries,
    TargetSpec,
    bad_design,
    check_columns,
    check_controls,
    check_events,
    check_measures,
    compute_measures,
    row_view,
    warn_item_not_known,
)
from quant_lab.errors import QuantLabError, QuantLabWarning
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView
from quant_lab.sources.base import event_known_at

__all__ = ["ALIGNMENTS", "NON_TRADING_DAY", "EventDesign", "post_row_column"]

Alignment = Literal["close_to_close", "event_time_aware"]
ALIGNMENTS = ("close_to_close", "event_time_aware")
NON_TRADING_DAY = ("next", "drop")


def post_row_column(targets: Sequence[str], column: str) -> str:
    """The ``df`` column holding the post row date of target ``column``: ``"post_row_date"`` for the first
    of ``targets`` (in declaration order), ``"<column>_post_row_date"`` for the others."""
    names = list(targets)
    if column not in names:
        raise bad_design(f"{column!r} is not one of the targets {names}")
    return "post_row_date" if column == names[0] else f"{column}_post_row_date"


def _modal_local_time(ss: SessionSeries, tz: Any) -> time | None:
    times = [o.tz_convert(tz).time() for o in ss.observed if o is not None and not pd.isna(o)]
    if not times:
        return None
    return Counter(times).most_common(1)[0][0]


@dataclass(frozen=True)
class EventDesign:
    """A retrospective event study design; see the module documentation.

    ``calendar`` (default ``"XNYS"``) gives the sessions, closes and time zone used for alignment.
    """

    event_type: str
    align: Alignment
    non_trading_day: Literal["next", "drop"]
    trim: tuple[int, int] | None = None
    post_after: timedelta = timedelta(0)
    calendar: str = "XNYS"
    max_shift: int = 60

    def trim_for(self, targets: Mapping[str, TargetSpec]) -> tuple[int, int]:
        """The trim used with ``targets``: the explicit ``trim``, or the derived one when ``trim`` is None:
        ``(max_shift + largest backward span, max_shift + largest forward span)`` over the targets'
        ``fn.span`` (backward ``max(0, -lo)``, forward ``max(0, hi)``)."""
        if self.trim is not None:
            return self.trim
        spans = [spec.fn.span for spec in targets.values() if isinstance(spec, TargetSpec) and spec.fn]
        back = max((max(0, -lo) for lo, _ in spans), default=0)
        fwd = max((max(0, hi) for _, hi in spans), default=0)
        return (self.max_shift + back, self.max_shift + fwd)

    def __post_init__(self) -> None:
        if not isinstance(self.event_type, str) or not self.event_type:
            raise bad_design(f"event_type must be a non-empty string, got {self.event_type!r}")
        if self.align not in ALIGNMENTS:
            raise bad_design(f"align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.non_trading_day not in NON_TRADING_DAY:
            raise bad_design(
                f"non_trading_day must be one of {NON_TRADING_DAY}, got {self.non_trading_day!r}"
            )
        if (
            isinstance(self.max_shift, bool)
            or not isinstance(self.max_shift, int | np.integer)
            or self.max_shift < 0
        ):
            raise bad_design(f"max_shift must be an integer >= 0, got {self.max_shift!r}")
        object.__setattr__(self, "max_shift", int(self.max_shift))
        if self.trim is not None:
            trim = tuple(self.trim)
            if len(trim) != 2 or not all(
                isinstance(x, int | np.integer) and not isinstance(x, bool) and x >= 0 for x in trim
            ):
                raise bad_design(f"trim must be two integers >= 0 (pre, post), got {self.trim!r}")
            object.__setattr__(self, "trim", (int(trim[0]), int(trim[1])))
        if not isinstance(self.post_after, timedelta) or self.post_after < timedelta(0):
            raise bad_design(f"post_after must be a timedelta >= 0, got {self.post_after!r}")
        TradingCalendar(self.calendar)

    # --- alignment -------------------------------------------------------------------------------

    def _instants(self, ss: SessionSeries, cal: TradingCalendar, cache: dict) -> np.ndarray:
        key = id(ss)
        if key not in cache:
            fallback = _modal_local_time(ss, cal.tz)
            out = []
            for d, o in zip(ss.sessions, ss.observed, strict=True):
                if o is not None and not pd.isna(o):
                    out.append(pd.Timestamp(o).tz_convert("UTC"))
                else:
                    out.append(pd.Timestamp(datetime.combine(d, fallback, tzinfo=cal.tz)).tz_convert("UTC"))
            for d, o in zip(ss.sessions, ss.observed, strict=True):
                if o is not None and not pd.isna(o) and pd.Timestamp(o).tz_convert(cal.tz).date() != d:
                    raise QuantLabError(
                        "bad_series",
                        f"observed_at {pd.Timestamp(o).isoformat()} is not on its valid date {d} "
                        f"in {cal.tz.key}: event-time-aware alignment needs same-day observations",
                    )
            values = np.array([x.value for x in out], dtype=np.int64)
            if len(values) > 1 and not (np.diff(values) > 0).all():
                bad = int(np.argmin(np.diff(values) > 0))
                raise QuantLabError(
                    "bad_series",
                    f"observation instants do not increase strictly between sessions {ss.sessions[bad]} "
                    f"and {ss.sessions[bad + 1]}",
                )
            cache[key] = (ss, values)
        return cache[key][1]

    def post_index(
        self, ss: SessionSeries, t: datetime, cal: TradingCalendar | None = None, cache: dict | None = None
    ) -> int | None:
        """Position of the post row in ``ss`` for an event aligned at ``t`` (``event_time + post_after``),
        or None when it is outside the series or the calendar. ``cal`` defaults to the design's
        calendar; ``cache`` (a dict) keeps the observation instants of event-time-aware alignment
        between calls on the same series."""
        cal = cal if cal is not None else TradingCalendar(self.calendar)
        cache = cache if cache is not None else {}
        if not len(ss):
            return None
        if self.align == "close_to_close":
            day = t.astimezone(cal.tz).date()
            try:
                post = day if cal.is_session(day) and t < cal.close_utc(day) else cal.next_session(day)
            except QuantLabError as e:
                if e.code == "calendar_out_of_range":
                    return None
                raise
            return ss.index(post)
        instants = self._instants(ss, cal, cache)
        pos = int(np.searchsorted(instants, pd.Timestamp(t).value, side="right"))
        return pos if pos < len(ss) else None

    def _non_trading(self, t: datetime, cal: TradingCalendar) -> bool | None:
        try:
            return not cal.is_session(t.astimezone(cal.tz).date())
        except QuantLabError as e:
            if e.code == "calendar_out_of_range":
                return None
            raise

    # --- rows ------------------------------------------------------------------------------------

    def rows(
        self,
        view: PointInTimeView,
        events: str | Sequence[Event],
        measures: Mapping[str, MeasureSpec] | None = None,
        targets: Mapping[str, TargetSpec] | None = None,
        controls: Mapping[str, Control] | None = None,
    ) -> DesignFrame:
        evs = check_events(view, events, self.event_type)
        targets = dict(targets or {})
        if not targets:
            raise bad_design("an event design needs at least one target")
        for k, spec in targets.items():
            if not isinstance(spec, TargetSpec) or spec.fn is None:
                raise bad_design(f"target {k!r} must be a TargetSpec with a target fn")
        ms = check_measures(measures)
        cs = check_controls(controls, prior_allowed=True)
        trim = self.trim_for(targets)
        check_columns(targets, cs, ms)
        cal = TradingCalendar(self.calendar)
        reader = SeriesReader(view, cal)
        cache: dict = {}
        priors: dict[tuple[str, str], list[Event]] = {}
        items = ItemClocks(view, ms, view.basis)
        drops = Drops()
        out_rows: list[dict[str, Any]] = []
        diagnostics: dict[str, dict[str, dict[str, Any]]] = {}
        names = list(targets)
        early: list[str] = []

        for e in evs:
            t = e.event_time + self.post_after
            non_trading = self._non_trading(t, cal)
            if non_trading is None:
                drops.add("edge", e.event_id)
                continue
            if non_trading and self.non_trading_day == "drop":
                drops.add("non_trading_day", e.event_id)
                continue

            placed: dict[str, tuple[SessionSeries, int]] = {}
            edge = False
            for col, spec in targets.items():
                ss = reader.sessions(spec.source, spec.series_id, spec.entity_for(e))
                idx = self.post_index(ss, t, cal, cache)
                lo = min(-trim[0], spec.fn.span[0])
                hi = max(trim[1], spec.fn.span[1])
                if idx is None or idx + lo < 0 or idx + hi >= len(ss):
                    edge = True
                    break
                placed[col] = (ss, idx)
            if not edge:
                for col, c in cs.items():
                    if isinstance(c, TargetSpec):
                        ss = reader.sessions(c.source, c.series_id, c.entity_for(e))
                        idx = self.post_index(ss, t, cal, cache)
                        if idx is None or not c.fn.in_range(len(ss), idx):
                            edge = True
                            break
                        placed[col] = (ss, idx)
            if edge:
                drops.add("edge", e.event_id)
                continue
            flagged = False
            if self.align == "close_to_close":
                for col in targets:
                    ss, idx = placed[col]
                    obs = ss.observed[idx]
                    if obs is not None and not pd.isna(obs) and pd.Timestamp(obs) <= pd.Timestamp(t):
                        flagged = True
                        break

            row: dict[str, Any] = {}
            same_row = False
            for col, spec in targets.items():
                ss, idx = placed[col]
                row[col] = spec.fn(ss.values, idx)
            if any(np.isnan(row[c]) for c in targets):
                drops.add("missing_target", e.event_id, [c for c in targets if np.isnan(row[c])])
                continue

            for col, c in cs.items():
                if isinstance(c, AttrControl):
                    row[col] = c.value(e)
                elif isinstance(c, TargetSpec):
                    ss, idx = placed[col]
                    known = reader.known_values(c.source, c.series_id, c.entity_for(e), ss, t)
                    row[col] = c.fn(known, idx)
                else:
                    row[col], why = self._prior_value(view, reader, cal, cache, priors, c, e, t)
                    same_row = same_row or why == "prior_same_row"
            if same_row:
                drops.add("prior_same_row", e.event_id)
                continue
            if any(np.isnan(row[c]) for c in cs):
                drops.add("missing_control", e.event_id, [c for c in cs if np.isnan(row[c])])
                continue

            if items.not_known(e, t):
                drops.add("item_not_known", e.event_id)
                continue
            values, diags = compute_measures(row_view(view, t), e, ms)
            if any(np.isnan(v) for v in values.values()):
                drops.add("measure_nan", e.event_id, [c for c, v in values.items() if np.isnan(v)])
                continue
            row.update(values)
            if diags:
                diagnostics[e.event_id] = diags

            ss0, idx0 = placed[names[0]]
            head: dict[str, Any] = {
                "event_id": e.event_id,
                "event_type": e.event_type,
                "entity": e.entity.value,
                "event_time": pd.Timestamp(e.event_time),
                "aligned_at": pd.Timestamp(t),
                "pre_row_date": ss0.sessions[idx0 - 1] if idx0 >= 1 else None,
                post_row_column(names, names[0]): ss0.sessions[idx0],
            }
            if len(names) > 1:
                for col in names[1:]:
                    ss, idx = placed[col]
                    head[post_row_column(names, col)] = ss.sessions[idx]
            out_rows.append({**head, **row})
            if flagged:
                early.append(e.event_id)

        columns = [
            "event_id",
            "event_type",
            "entity",
            "event_time",
            "aligned_at",
            "pre_row_date",
            *(post_row_column(names, c) for c in names),
            *targets,
            *cs,
            *ms,
        ]
        df = pd.DataFrame(out_rows, columns=columns)
        if df.empty:  # no row: the value columns are still numeric, so estimators see an empty sample
            df = df.astype({c: float for c in [*targets, *cs, *ms]})
        meta = {
            "design": "event",
            "event_type": self.event_type,
            "align": self.align,
            "non_trading_day": self.non_trading_day,
            "trim": list(trim),
            "trim_derived": self.trim is None,
            "max_shift": self.max_shift,
            "post_after_seconds": self.post_after.total_seconds(),
            "calendar": self.calendar,
            "n_events": len(evs),
            "off_calendar_rows": reader.off_calendar(),
            "target_vintage": TARGET_VINTAGE,
            "measure_instant": "aligned_at",
            "observation_before_event": early,
        }
        if early:
            warnings.warn(
                QuantLabWarning(
                    f"[observation_before_event] {len(early)} event(s) fall after their post row's "
                    f"observation instant (close_to_close on an intraday-observed series): the measured "
                    f"change precedes the event; consider event_time_aware ({early[:5]})"
                ),
                stacklevel=2,
            )
        warn_item_not_known(drops, "its aligned instant")
        return DesignFrame(
            df, drops.counts(), drops.ids(), diagnostics, view.ex_post_metadata, meta, drops.columns()
        )

    def measure_instant(self, event: Event) -> datetime:
        """The instant a row's measures are computed at: the aligned instant ``event_time + post_after``."""
        return event.event_time + self.post_after

    def _prior_value(
        self,
        view: PointInTimeView,
        reader: SeriesReader,
        cal: TradingCalendar,
        cache: dict,
        priors: dict[tuple[str, str], list[Event]],
        c: PriorEventControl,
        e: Event,
        t: datetime,
    ) -> tuple[float, str | None]:
        """(value, None), or (NaN, "prior_same_row") when the prior event's post row is not strictly
        before the event's own post row on the control's series."""
        key = (c.source, c.prior_type)
        if key not in priors:
            priors[key] = view.events(c.source, c.prior_type)
        earlier = [p for p in priors[key] if p.event_time < e.event_time and event_known_at(p) <= t]
        if not earlier:
            return NAN, None
        p = max(earlier, key=lambda x: (x.event_time, x.event_id))
        spec = c.target
        entity = spec.entity_for(e)
        ss = reader.sessions(spec.source, spec.series_id, entity)
        idx = self.post_index(ss, p.event_time + self.post_after, cal, cache)
        own = self.post_index(ss, t, cal, cache)
        if idx is None or own is None:
            return NAN, None
        if idx >= own:
            return NAN, "prior_same_row"
        known = reader.known_values(spec.source, spec.series_id, entity, ss, t)
        return spec.fn(known, idx), None
