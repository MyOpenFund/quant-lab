"""Event design: one row per event, the target a change of a series around the event (spec §5.8).

``EventDesign(event_type, align, non_trading_day, trim=(60, 61), post_after=timedelta(0))`` is a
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
- ``non_trading_day``: when the local date of ``t`` is not a session, ``"next"`` keeps the alignment
  above (the next session) and ``"drop"`` drops the event (``non_trading_day``).

``trim = (pre, post)``: a kept row needs ``pre`` sessions before and ``post`` sessions after its post row
inside the target series (room for date-shift placebos); events closer to the series edges are dropped
as ``edge``. Trimming applies to these retrospective studies only; panels use availability instead.

``rows(view, events, measures, targets, controls)``:

- ``events``: a list of ``Event`` (each must be known at ``view.as_of``) or the name of an event source,
  read through the view;
- ``targets``: ``{column: TargetSpec}`` (at least one); each series is read through the view, latest
  version known at ``as_of``;
- ``controls``: ``{column: TargetSpec | AttrControl | PriorEventControl}``. A series control must end
  before the post row and is computed from the versions known at ``t``;
- ``measures``: ``{column: MeasureSpec}``, computed per event through ``bind_measure`` with a
  diagnostics sink.

Drops, in this order of precedence: ``non_trading_day``; ``edge`` (a target's span with the trim, or a
series control's span, leaves its series, or the calendar has no session for it); ``missing_target``
(a NaN target); ``missing_control``; ``measure_nan``. Nothing is ever filled with zero.

Columns of ``df``: ``event_id``, ``event_type``, ``entity``, ``event_time``, ``aligned_at``,
``pre_row_date`` and ``post_row_date`` (of the first target; with several targets, the others add
``<column>_post_row_date``), then the targets, controls and measures by column name.
"""

from __future__ import annotations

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
    AttrControl,
    Control,
    DesignFrame,
    Drops,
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
    values_known_at,
)
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView
from quant_lab.sources.base import event_known_at

__all__ = ["ALIGNMENTS", "NON_TRADING_DAY", "EventDesign"]

Alignment = Literal["close_to_close", "event_time_aware"]
ALIGNMENTS = ("close_to_close", "event_time_aware")
NON_TRADING_DAY = ("next", "drop")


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
    trim: tuple[int, int] = (60, 61)
    post_after: timedelta = timedelta(0)
    calendar: str = "XNYS"

    def __post_init__(self) -> None:
        if not isinstance(self.event_type, str) or not self.event_type:
            raise bad_design(f"event_type must be a non-empty string, got {self.event_type!r}")
        if self.align not in ALIGNMENTS:
            raise bad_design(f"align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.non_trading_day not in NON_TRADING_DAY:
            raise bad_design(
                f"non_trading_day must be one of {NON_TRADING_DAY}, got {self.non_trading_day!r}"
            )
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
            cache[key] = (ss, np.array([x.value for x in out], dtype=np.int64))
        return cache[key][1]

    def _post_index(self, ss: SessionSeries, t: datetime, cal: TradingCalendar, cache: dict) -> int | None:
        """Position of the post row in ``ss``, or None when it is outside the series or the calendar."""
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
        check_columns(targets, cs, ms)
        cal = TradingCalendar(self.calendar)
        reader = SeriesReader(view, cal)
        cache: dict = {}
        priors: dict[tuple[str, str], list[Event]] = {}
        drops = Drops()
        out_rows: list[dict[str, Any]] = []
        diagnostics: dict[str, dict[str, dict[str, Any]]] = {}
        names = list(targets)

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
                idx = self._post_index(ss, t, cal, cache)
                lo = min(-self.trim[0], spec.fn.span[0])
                hi = max(self.trim[1], spec.fn.span[1])
                if idx is None or idx + lo < 0 or idx + hi >= len(ss):
                    edge = True
                    break
                placed[col] = (ss, idx)
            if not edge:
                for col, c in cs.items():
                    if isinstance(c, TargetSpec):
                        ss = reader.sessions(c.source, c.series_id, c.entity_for(e))
                        idx = self._post_index(ss, t, cal, cache)
                        if idx is None or not c.fn.in_range(len(ss), idx):
                            edge = True
                            break
                        placed[col] = (ss, idx)
            if edge:
                drops.add("edge", e.event_id)
                continue

            row: dict[str, Any] = {}
            for col, spec in targets.items():
                ss, idx = placed[col]
                row[col] = spec.fn(ss.values, idx)
            if any(np.isnan(row[c]) for c in targets):
                drops.add("missing_target", e.event_id)
                continue

            for col, c in cs.items():
                if isinstance(c, AttrControl):
                    row[col] = c.value(e)
                elif isinstance(c, TargetSpec):
                    ss, idx = placed[col]
                    known = values_known_at(
                        reader.raw(c.source, c.series_id), ss, c.series_id, c.entity_for(e), t
                    )
                    row[col] = c.fn(known, idx)
                else:
                    row[col] = self._prior_value(view, reader, cal, cache, priors, c, e, t)
            if any(np.isnan(row[c]) for c in cs):
                drops.add("missing_control", e.event_id)
                continue

            values, diags = compute_measures(view, e, ms)
            if any(np.isnan(v) for v in values.values()):
                drops.add("measure_nan", e.event_id)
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
                "post_row_date": ss0.sessions[idx0],
            }
            if len(names) > 1:
                for col in names[1:]:
                    ss, idx = placed[col]
                    head[f"{col}_post_row_date"] = ss.sessions[idx]
            out_rows.append({**head, **row})

        columns = [
            "event_id",
            "event_type",
            "entity",
            "event_time",
            "aligned_at",
            "pre_row_date",
            "post_row_date",
            *(f"{c}_post_row_date" for c in names[1:]),
            *targets,
            *cs,
            *ms,
        ]
        df = pd.DataFrame(out_rows, columns=columns)
        meta = {
            "design": "event",
            "event_type": self.event_type,
            "align": self.align,
            "non_trading_day": self.non_trading_day,
            "trim": list(self.trim),
            "post_after_seconds": self.post_after.total_seconds(),
            "calendar": self.calendar,
            "n_events": len(evs),
            "off_calendar_rows": reader.off_calendar(),
        }
        return DesignFrame(df, drops.counts(), drops.ids(), diagnostics, view.ex_post_metadata, meta)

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
    ) -> float:
        key = (c.source, c.prior_type)
        if key not in priors:
            priors[key] = view.events(c.source, c.prior_type)
        earlier = [p for p in priors[key] if p.event_time < e.event_time and event_known_at(p) <= t]
        if not earlier:
            return NAN
        p = max(earlier, key=lambda x: (x.event_time, x.event_id))
        spec = c.target
        entity = spec.entity_for(e)
        ss = reader.sessions(spec.source, spec.series_id, entity)
        idx = self._post_index(ss, p.event_time + self.post_after, cal, cache)
        if idx is None:
            return NAN
        known = values_known_at(reader.raw(spec.source, spec.series_id), ss, spec.series_id, entity, t)
        return spec.fn(known, idx)
