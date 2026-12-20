"""Panel design: one row per (entity, document), targets forward abnormal returns (spec §5.8).

``PanelDesign(windows, period="month", min_entities=10, universe=...)``:

- each document event (a filing, a report) gets its row date from availability, never from trimming:
  ``availability.first_tradable_session(event_known_at(e))`` (default ``AvailabilityRule()``: XNYS,
  16:00 New York cutoff, so an after-hours or weekend document moves to the next session, DST handled
  by the calendar's time zone);
- ``windows = {name: (a, b)}``: sessions ``a..b`` after the row date, inclusive (``(2, 127)`` skips the
  first session and covers about six months; a pre-event placebo window such as ``(-5, -1)`` is
  declared the same way);
- the target series (``targets``: one ``TargetSpec`` without ``fn``) is a total return index per entity,
  read through the view (latest version known at ``as_of``). Its log is taken; a non-positive level is a
  missing value;
- **abnormal return** of window ``(a, b)`` = the entity's log total return over the window minus the
  equal-weighted mean of the same log return over the point-in-time universe at the row date. Members
  without a full window of values are left out of the mean (``n_universe_<window>`` counts the members
  used); a row whose universe has no usable member is dropped as ``universe_missing``;
- ``universe`` names a table (in ``universe_source``, default the target's source) with one row per
  (entity, valid_date): ``value > 0`` means a member from that date on, ``value <= 0`` means not a
  member. Membership at row date ``d`` is each entity's latest row with ``valid_date <= d``, as known at
  the close of ``d`` (no survivorship: an entity added later, or a membership change published later,
  is not used). A system-knowledge universe table is read latest (the view discloses it in
  ``ex_post_metadata``), still by ``valid_date``;
- ``require_member`` (default ``True``): a document whose entity is not a member at its row date is
  dropped as ``not_in_universe``;
- ``period`` (``"week"``, ``"month"``, ``"quarter"`` or ``"year"``) labels each row's cross-section;
  ``min_entities`` is recorded, and the periods with fewer rows are listed in
  ``meta["periods_below_min_entities"]``: rows are kept, the cross-sectional estimators skip and count
  those periods.

``rows(view, events, measures, targets, controls)``: ``events`` is a list of ``Event`` (each known at
``as_of``) or an event source name, read through the view with ``event_type``. Controls are
``AttrControl`` or series ``TargetSpec`` (ending before the row date, computed from the versions known at
the document's known_at). Measures go through ``bind_measure`` with a diagnostics sink.

Drops: ``edge`` (a window or a series control leaves the entity's series, or the calendar has no session
for the row), ``missing_target`` (a missing value inside a window), ``not_in_universe``,
``universe_missing``, ``missing_control``, ``measure_nan``; ``non_trading_day`` is always 0 (availability
maps every instant to a session). Nothing is ever filled with zero.

Columns of ``df``: ``event_id``, ``event_type``, ``entity``, ``known_at``, ``row_date``, ``period``; per
window ``<w>`` (abnormal), ``raw_<w>``, ``bench_<w>``, ``n_universe_<w>``; then controls and measures.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from quant_lab.data.records import Event
from quant_lab.data.series import SeriesFrame
from quant_lab.designs._common import (
    AttrControl,
    Control,
    DesignFrame,
    Drops,
    MeasureSpec,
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
from quant_lab.designs.targets import Target, window_change
from quant_lab.errors import QuantLabError
from quant_lab.pit.availability import AvailabilityRule
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView
from quant_lab.sources.base import event_known_at

__all__ = ["PERIODS", "PanelDesign"]

PERIODS = {"week": "W", "month": "M", "quarter": "Q", "year": "Y"}


@dataclass(frozen=True)
class PanelDesign:
    """A point-in-time panel design; see the module documentation."""

    windows: Mapping[str, tuple[int, int]]
    _: KW_ONLY
    period: str = "month"
    min_entities: int = 10
    universe: str
    universe_source: str | None = None
    availability: AvailabilityRule = field(default_factory=AvailabilityRule)
    require_member: bool = True
    event_type: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.windows, Mapping) or not self.windows:
            raise bad_design("a panel design needs at least one window {name: (a, b)}")
        windows: dict[str, tuple[int, int]] = {}
        for name, w in self.windows.items():
            ok = (
                isinstance(name, str)
                and name
                and isinstance(w, Sequence)
                and len(w) == 2
                and all(isinstance(x, int | np.integer) and not isinstance(x, bool) for x in w)
                and w[0] <= w[1]
            )
            if not ok:
                raise bad_design(f"window {name!r} must be (a, b) integers with a <= b, got {w!r}")
            windows[name] = (int(w[0]), int(w[1]))
        object.__setattr__(self, "windows", windows)
        if self.period not in PERIODS:
            raise bad_design(f"period must be one of {sorted(PERIODS)}, got {self.period!r}")
        if (
            isinstance(self.min_entities, bool)
            or not isinstance(self.min_entities, int)
            or self.min_entities < 1
        ):
            raise bad_design(f"min_entities must be an integer >= 1, got {self.min_entities!r}")
        if not isinstance(self.universe, str) or not self.universe:
            raise bad_design(f"universe must name a membership table, got {self.universe!r}")
        if self.universe_source is not None and (
            not isinstance(self.universe_source, str) or not self.universe_source
        ):
            raise bad_design(f"universe_source must be a source name or None, got {self.universe_source!r}")
        if not isinstance(self.availability, AvailabilityRule):
            raise bad_design("availability must be an AvailabilityRule")
        if not isinstance(self.require_member, bool):
            raise bad_design("require_member must be a bool")

    # --- membership ------------------------------------------------------------------------------

    def _members(self, frame: SeriesFrame, system_knowledge: bool, d: date, cal: TradingCalendar) -> set[str]:
        if system_knowledge:
            top = frame.max_known_at()
            known = frame.asof(top).df if top is not None else frame.df
        else:
            known = frame.asof(cal.close_utc(d)).df
        known = known[(known["series_id"] == self.universe) & (known["valid_date"] <= d)]
        if known.empty:
            return set()
        latest = known.sort_values("valid_date", kind="stable").groupby("entity", sort=False).tail(1)
        return {str(e) for e, v in zip(latest["entity"], latest["value"], strict=True) if v > 0}

    # --- rows ------------------------------------------------------------------------------------

    def rows(
        self,
        view: PointInTimeView,
        events: str | Sequence[Event],
        measures: Mapping[str, MeasureSpec] | None = None,
        targets: TargetSpec | Mapping[str, TargetSpec] | None = None,
        controls: Mapping[str, Control] | None = None,
    ) -> DesignFrame:
        tr = targets
        if isinstance(tr, Mapping):
            if len(tr) != 1:
                raise bad_design("a panel design takes one total-return series as its target")
            tr = next(iter(tr.values()))
        if not isinstance(tr, TargetSpec) or tr.fn is not None:
            raise bad_design(
                "a panel target is a TargetSpec of a total return index, without fn (windows are the targets)"
            )
        evs = check_events(view, events, self.event_type)
        ms = check_measures(measures)
        cs = check_controls(controls, prior_allowed=False)
        win_cols = [c for w in self.windows for c in (w, f"raw_{w}", f"bench_{w}", f"n_universe_{w}")]
        check_columns(win_cols, cs, ms)

        cal = TradingCalendar(self.availability.calendar)
        reader = SeriesReader(view, cal)
        usrc = self.universe_source or tr.source
        u_raw = reader.raw(usrc, self.universe)
        system_knowledge = f"{usrc}:{self.universe}" in view.ex_post_metadata
        wins: dict[str, Target] = {w: window_change(a, b) for w, (a, b) in self.windows.items()}
        members_cache: dict[date, set[str]] = {}
        logs: dict[str, tuple[SessionSeries, np.ndarray]] = {}

        def log_series(entity: str) -> tuple[SessionSeries, np.ndarray]:
            if entity not in logs:
                ss = reader.sessions(tr.source, tr.series_id, entity)
                with np.errstate(divide="ignore", invalid="ignore"):
                    lv = np.where(ss.values > 0, np.log(np.where(ss.values > 0, ss.values, 1.0)), np.nan)
                logs[entity] = (ss, lv)
            return logs[entity]

        drops = Drops()
        out_rows: list[dict[str, Any]] = []
        diagnostics: dict[str, dict[str, dict[str, Any]]] = {}
        for e in evs:
            known_at = event_known_at(e)
            try:
                d = self.availability.first_tradable_session(known_at)
            except QuantLabError as err:
                if err.code != "calendar_out_of_range":
                    raise
                drops.add("edge", e.event_id)
                continue
            if d not in members_cache:
                members_cache[d] = self._members(u_raw, system_knowledge, d, cal)
            members = members_cache[d]
            entity = e.entity.value
            if self.require_member and entity not in members:
                drops.add("not_in_universe", e.event_id)
                continue

            ss, lv = log_series(entity)
            idx = ss.index(d)
            edge = idx is None or not all(t.in_range(len(ss), idx) for t in wins.values())
            placed: dict[str, tuple[SessionSeries, int]] = {}
            if not edge:
                for col, c in cs.items():
                    if isinstance(c, TargetSpec):
                        css = reader.sessions(c.source, c.series_id, c.entity_for(e))
                        cidx = css.index(d)
                        if cidx is None or not c.fn.in_range(len(css), cidx):
                            edge = True
                            break
                        placed[col] = (css, cidx)
            if edge:
                drops.add("edge", e.event_id)
                continue

            raw = {w: t(lv, idx) for w, t in wins.items()}
            if any(np.isnan(v) for v in raw.values()):
                drops.add("missing_target", e.event_id)
                continue

            row: dict[str, Any] = {}
            empty = False
            for w, t in wins.items():
                vals = []
                for m in sorted(members):
                    mss, mlv = log_series(m)
                    midx = mss.index(d)
                    v = t(mlv, midx) if midx is not None else np.nan
                    if np.isfinite(v):
                        vals.append(v)
                if not vals:
                    empty = True
                    break
                bench = float(np.mean(vals))
                row[w] = raw[w] - bench
                row[f"raw_{w}"] = raw[w]
                row[f"bench_{w}"] = bench
                row[f"n_universe_{w}"] = len(vals)
            if empty:
                drops.add("universe_missing", e.event_id)
                continue

            for col, c in cs.items():
                if isinstance(c, AttrControl):
                    row[col] = c.value(e)
                else:
                    css, cidx = placed[col]
                    known = values_known_at(
                        reader.raw(c.source, c.series_id), css, c.series_id, c.entity_for(e), known_at
                    )
                    row[col] = c.fn(known, cidx)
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
            out_rows.append(
                {
                    "event_id": e.event_id,
                    "event_type": e.event_type,
                    "entity": entity,
                    "known_at": pd.Timestamp(known_at),
                    "row_date": d,
                    "period": str(pd.Period(d, freq=PERIODS[self.period])),
                    **row,
                }
            )

        columns = ["event_id", "event_type", "entity", "known_at", "row_date", "period", *win_cols, *cs, *ms]
        df = pd.DataFrame(out_rows, columns=columns)
        counts = Counter(df["period"])
        meta = {
            "design": "panel",
            "windows": {w: list(v) for w, v in self.windows.items()},
            "period": self.period,
            "min_entities": self.min_entities,
            "periods_below_min_entities": sorted(p for p, n in counts.items() if n < self.min_entities),
            "universe": f"{usrc}:{self.universe}",
            "universe_role": "system_knowledge" if system_knowledge else "observations",
            "require_member": self.require_member,
            "availability": {
                "calendar": self.availability.calendar,
                "cutoff_local": self.availability.cutoff_local.isoformat(),
                "lag_sessions": self.availability.lag_sessions,
            },
            "n_events": len(evs),
            "off_calendar_rows": reader.off_calendar(),
        }
        return DesignFrame(df, drops.counts(), drops.ids(), diagnostics, view.ex_post_metadata, meta)
