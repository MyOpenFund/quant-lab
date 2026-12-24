"""Panel design: one row per (entity, document), targets forward abnormal returns.

``PanelDesign(windows, period="month", min_entities=10, universe=...)``:

- **Row date and decision instant.** Each document event (a filing, a report) gets its row date ``d``
  from availability, never from trimming: ``availability.first_tradable_session(event_known_at(e))``
  (default ``AvailabilityRule(cutoff_local=time(16, 0))``: XNYS, 16:00 New York cutoff, so an after-hours or weekend document
  moves to the next session, DST handled by the calendar's time zone). The row's **decision instant**
  is the rule's effective cutoff on ``d``: ``min(cutoff_local on d, close of d)``. Universe membership
  and series controls are read as known **strictly before** that instant (a membership change stamped
  exactly at the cutoff, or after an early cutoff, is not used on ``d``; a bar published in the evening
  after an after-hours document is available for the next session's decision).
- ``windows = {name: (a, b)}``: sessions ``a..b`` after the row date, inclusive (``(2, 127)`` skips the
  first session and covers about six months; a pre-event placebo window such as ``(-5, -1)`` is
  declared the same way). The window's log return is ``log TR[d+b] - log TR[d+a-1]``. A window with
  ``a <= 0 <= b`` straddles the decision; the design accepts it, the study validator flags a test on it
  (``window_straddles_decision``).
- The target series (``targets``: one ``TargetSpec`` without ``fn``) is a total return index per entity,
  read through the view: the latest version known at ``as_of`` (``meta["target_vintage"]``; a
  first-print option is future work). Its log is taken; a non-positive level is a missing value.
- **Abnormal return** of a window = the entity's log total return minus the equal-weighted mean of the
  same log return over the point-in-time universe at ``d``. Benchmark members:

  - a member whose series ends inside the window (delisted, merged) while the data goes on is, with
    ``delisted_member="to_cash"`` (default), compounded up to its last observation in the window and
    held as cash afterwards (zero log return); with ``"exclude"`` it is left out. Open data usually
    lacks delisting returns, so the last observed price stands in for the exit price. Either way the
    member is counted in ``meta["benchmark_truncated"]`` per (row date, window), for the pairs that end
    up with at least one kept row;
  - a member with no observation at the window's start, or a missing value at its end while its series
    continues, is left out (missing data is not a delisting);
  - ``n_members`` is the point-in-time member count at ``d`` and ``n_universe_<w>`` the members used for
    window ``w``. Coverage ``n_universe_<w> / n_members`` below ``min_benchmark_coverage`` (default 0.0)
    drops the row as ``low_benchmark_coverage``; no usable member drops it as ``universe_missing``.

- ``universe`` names a table (in ``universe_source``, default the target's source) with one row per
  (entity, valid_date): ``value > 0`` means a member from that date on, ``value <= 0`` means not a
  member. Membership at ``d`` is each entity's latest row with ``valid_date <= d`` among the versions
  known before the decision instant (no survivorship: an entity added later, or a membership change
  published later, is not used). A system-knowledge universe table is read latest (the view discloses
  it in ``ex_post_metadata``), still by ``valid_date``.
- ``require_member`` (default ``True``): a document whose entity is not a member at ``d`` is dropped as
  ``not_in_universe``.
- ``own_series_ended``: the row's **own** entity's series ends inside a window while the data goes on
  (delisted, merged). ``"drop"`` (default) drops the row as ``series_ended``: keeping only entities that
  survive their windows is a survivorship choice, so a ``QuantLabWarning`` ``[series_ended]`` names the
  rows and the study's plain box and limitations disclose it. ``"to_cash"`` keeps the row: its return is
  compounded up to its last observation in the window and held as cash afterwards (the last observed
  price stands in for the exit price, as for benchmark members); such rows are listed in
  ``meta["own_series_to_cash"]`` and warned under the same code.
- ``period`` (``"week"``, ``"month"``, ``"quarter"`` or ``"year"``) labels each row's cross-section;
  ``min_entities`` is recorded, and the periods with fewer rows are listed in
  ``meta["periods_below_min_entities"]``: rows are kept, the cross-sectional estimators skip and count
  those periods.

``rows(view, events, measures, targets, controls)``: ``events`` is a list of ``Event`` (each known at
``as_of``) or an event source name, read through the view with ``event_type``. Controls are
``AttrControl`` or series ``TargetSpec`` (ending before the row date, read as known before the decision
instant). Measures go through ``bind_measure`` with a diagnostics sink, in a view at the row's decision
instant (``view.at``, ``known_at`` basis; ``meta["measure_instant"]``), so a row only reads text known
when it was decided.

Drops, in this order: ``not_in_universe``; ``no_series`` (the entity has no total-return row at all);
``edge`` (a window or a series control leaves the data: before the entity's first observation, past
the last session any entity has, or the calendar has no session for the row); ``series_ended`` (the
entity's own series ends before a window does while the data goes on, with ``own_series_ended="drop"``,
the default); ``missing_target`` (a missing
value at a window endpoint); ``universe_missing``; ``low_benchmark_coverage``; ``missing_control``;
``item_not_known`` (the event's document, in a measure's ``text_source``, was not known at the decision
instant: an event file records no known-at, so the document may come later than its event); ``measure_nan``.
``non_trading_day`` is always 0 (availability maps every instant to a session). Rows dropped as
``item_not_known`` raise a ``QuantLabWarning`` ``[item_not_known]``.
Nothing is ever filled with zero.

Columns of ``df``: ``event_id``, ``event_type``, ``entity``, ``known_at``, ``row_date``, ``decision_at``,
``period``, ``n_members``; per window ``<w>`` (abnormal), ``raw_<w>``, ``bench_<w>``, ``n_universe_<w>``;
then controls and measures.
"""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from datetime import date, datetime, time
from typing import Any, Literal

import numpy as np
import pandas as pd

from quant_lab.data.records import Event
from quant_lab.data.series import SeriesFrame
from quant_lab.designs._common import (
    TARGET_VINTAGE,
    AttrControl,
    Control,
    DesignFrame,
    Drops,
    ItemClocks,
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
    row_view,
    warn_item_not_known,
)
from quant_lab.errors import QuantLabError, QuantLabWarning
from quant_lab.pit.availability import AvailabilityRule
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView
from quant_lab.sources.base import event_known_at

__all__ = ["DELISTED_MEMBER", "OWN_SERIES_ENDED", "PERIODS", "PanelDesign", "decision_instant"]

PERIODS = {"week": "W", "month": "M", "quarter": "Q", "year": "Y"}
DELISTED_MEMBER = ("to_cash", "exclude")
OWN_SERIES_ENDED = ("drop", "to_cash")
_JUST_BEFORE = pd.Timedelta(1, "ns")


def decision_instant(rule: AvailabilityRule, d: date) -> datetime:
    """The rule's effective cutoff on session ``d``: ``min(cutoff_local on d, close of d)``, in UTC (the close
    for ``cutoff_local="close"``)."""
    return min(rule.cutoff_instant(d), TradingCalendar(rule.calendar).close_utc(d))


def _cutoff_text(cutoff) -> str:
    return cutoff if cutoff == "close" else cutoff.isoformat()


@dataclass(frozen=True)
class _Panel:
    """Log total returns of every entity on one session grid (NaN where an entity has no value)."""

    sessions: list[date]
    pos: dict[date, int]
    logs: dict[str, np.ndarray]
    first: dict[str, int]
    last: dict[str, int]
    off_calendar: int


def _panel(frame: SeriesFrame, series_id: str, cal: TradingCalendar) -> _Panel:
    df = frame.df
    df = df[df["series_id"] == series_id]
    if df.empty:
        return _Panel([], {}, {}, {}, {}, 0)
    sessions = cal.sessions_in_range(min(df["valid_date"]), max(df["valid_date"]))
    pos = {d: i for i, d in enumerate(sessions)}
    logs: dict[str, np.ndarray] = {}
    first: dict[str, int] = {}
    last: dict[str, int] = {}
    off = 0
    for entity, sub in df.groupby("entity", sort=True):
        arr = np.full(len(sessions), np.nan)
        idx = [pos.get(d) for d in sub["valid_date"]]
        keep = np.array([i is not None for i in idx], dtype=bool)
        on = [i for i in idx if i is not None]
        off += len(idx) - len(on)
        vals = sub["value"].to_numpy(dtype=float)[keep]
        with np.errstate(divide="ignore", invalid="ignore"):
            arr[on] = np.where(vals > 0, np.log(np.where(vals > 0, vals, 1.0)), np.nan)
        logs[str(entity)] = arr
        if on:
            first[str(entity)], last[str(entity)] = min(on), max(on)
    return _Panel(sessions, pos, logs, first, last, off)


@dataclass(frozen=True)
class PanelDesign:
    """A point-in-time panel design; see the module documentation."""

    windows: Mapping[str, tuple[int, int]]
    _: KW_ONLY
    period: str = "month"
    min_entities: int = 10
    universe: str
    universe_source: str | None = None
    availability: AvailabilityRule = field(default_factory=lambda: AvailabilityRule(cutoff_local=time(16, 0)))
    require_member: bool = True
    event_type: str | None = None
    delisted_member: Literal["to_cash", "exclude"] = "to_cash"
    min_benchmark_coverage: float = 0.0
    own_series_ended: Literal["drop", "to_cash"] = "drop"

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
        if self.delisted_member not in DELISTED_MEMBER:
            raise bad_design(
                f"delisted_member must be one of {DELISTED_MEMBER}, got {self.delisted_member!r}"
            )
        if self.own_series_ended not in OWN_SERIES_ENDED:
            raise bad_design(
                f"own_series_ended must be one of {OWN_SERIES_ENDED}, got {self.own_series_ended!r}"
            )
        cov = self.min_benchmark_coverage
        if isinstance(cov, bool) or not isinstance(cov, int | float) or not 0.0 <= cov <= 1.0:
            raise bad_design(f"min_benchmark_coverage must be in [0, 1], got {cov!r}")

    # --- membership ------------------------------------------------------------------------------

    def _members(
        self, versions: pd.DataFrame, system_knowledge: bool, d: date, decision: datetime
    ) -> set[str]:
        """Members at ``d``. ``versions`` is the universe table's rows sorted by ``known_at``."""
        known = versions if system_knowledge else versions[versions["known_at"] < pd.Timestamp(decision)]
        known = known[(known["series_id"] == self.universe) & (known["valid_date"] <= d)]
        if known.empty:
            return set()
        known = known.drop_duplicates(["entity", "valid_date"], keep="last")  # latest version of each
        latest = known.sort_values("valid_date", kind="stable").groupby("entity", sort=False).tail(1)
        return {str(e) for e, v in zip(latest["entity"], latest["value"], strict=True) if v > 0}

    # --- benchmark -------------------------------------------------------------------------------

    def _member_return(self, p: _Panel, m: str, s0: int, end: int) -> tuple[float, bool]:
        """(log return or NaN, truncated by the end of the member's series)."""
        lv = p.logs.get(m)
        if lv is None or m not in p.first or s0 < p.first[m] or s0 > p.last[m] or not np.isfinite(lv[s0]):
            return np.nan, False
        if end <= p.last[m]:
            return lv[end] - lv[s0], False
        if self.delisted_member == "exclude":
            return np.nan, True
        tail = lv[s0 : p.last[m] + 1]
        k = int(np.flatnonzero(np.isfinite(tail))[-1])
        return tail[k] - lv[s0], True

    def _own_return(self, p: _Panel, entity: str, s0: int, end: int) -> float:
        """The row's own log return over a window; past the end of its series (``own_series_ended``
        ``"to_cash"`` only, ``"drop"`` drops such rows first) up to its last observation, then cash."""
        lv = p.logs[entity]
        if end <= p.last[entity]:
            return lv[end] - lv[s0]
        tail = lv[s0 : p.last[entity] + 1]
        finite = np.flatnonzero(np.isfinite(tail))
        return tail[finite[-1]] - lv[s0] if finite.size else np.nan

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
        check_columns(["n_members", *win_cols], cs, ms)

        cal = TradingCalendar(self.availability.calendar)
        reader = SeriesReader(view, cal)
        usrc = self.universe_source or tr.source
        u_raw = reader.raw(usrc, self.universe)
        u_versions = u_raw.df.sort_values("known_at", kind="stable")
        system_knowledge = view.table_role(usrc, self.universe) == "system_knowledge"
        p = _panel(reader.latest(tr.source, tr.series_id), tr.series_id, cal)
        n_grid = len(p.sessions)

        members_cache: dict[date, frozenset[str]] = {}
        bench_cache: dict[tuple[date, str], tuple[float, int, int]] = {}
        truncated: dict[tuple[date, str], int] = {}  # only pairs that end up with a kept row

        def benchmark(d: date, w: str, i: int, members: frozenset[str]) -> tuple[float, int]:
            key = (d, w)
            if key not in bench_cache:
                a, b = self.windows[w]
                vals, cut = [], 0
                for m in sorted(members):
                    v, was_cut = self._member_return(p, m, i + a - 1, i + b)
                    cut += was_cut
                    if np.isfinite(v):
                        vals.append(v)
                bench_cache[key] = (float(np.mean(vals)) if vals else np.nan, len(vals), cut)
            return bench_cache[key]

        items = ItemClocks(view, ms, "known_at")
        drops = Drops()
        out_rows: list[dict[str, Any]] = []
        diagnostics: dict[str, dict[str, dict[str, Any]]] = {}
        own_to_cash: list[str] = []
        for e in evs:
            known_at = event_known_at(e)
            try:
                d = self.availability.first_tradable_session(known_at)
                decision = decision_instant(self.availability, d)
            except QuantLabError as err:
                if err.code != "calendar_out_of_range":
                    raise
                drops.add("edge", e.event_id)
                continue
            if d not in members_cache:
                members_cache[d] = frozenset(self._members(u_versions, system_knowledge, d, decision))
            members = members_cache[d]
            entity = e.entity.value
            if self.require_member and entity not in members:
                drops.add("not_in_universe", e.event_id)
                continue
            if entity not in p.first:
                drops.add("no_series", e.event_id)
                continue

            i = p.pos.get(d)
            reason = None if i is not None else "edge"
            ended = False
            if reason is None:
                for a, b in self.windows.values():
                    s0, end = i + a - 1, i + b
                    if s0 < p.first[entity] or s0 < 0 or end >= n_grid:
                        reason = "edge"
                        break
                    if end > p.last[entity]:
                        ended = True
                        if self.own_series_ended == "drop":
                            reason = "series_ended"
            placed: dict[str, tuple[SessionSeries, int]] = {}
            if reason is None:
                for col, c in cs.items():
                    if isinstance(c, TargetSpec):
                        css = reader.sessions(c.source, c.series_id, c.entity_for(e))
                        cidx = css.index(d)
                        if cidx is None or not c.fn.in_range(len(css), cidx):
                            reason = "edge"
                            break
                        placed[col] = (css, cidx)
            if reason is not None:
                drops.add(reason, e.event_id)
                continue

            raw = {w: self._own_return(p, entity, i + a - 1, i + b) for w, (a, b) in self.windows.items()}
            if any(not np.isfinite(v) for v in raw.values()):
                drops.add("missing_target", e.event_id)
                continue

            row: dict[str, Any] = {"n_members": len(members)}
            for w in self.windows:
                bench, used, _ = benchmark(d, w, i, members)
                if used == 0:
                    reason = "universe_missing"
                    break
                if used / max(len(members), 1) < self.min_benchmark_coverage:
                    reason = "low_benchmark_coverage"
                    break
                row[w] = raw[w] - bench
                row[f"raw_{w}"] = raw[w]
                row[f"bench_{w}"] = bench
                row[f"n_universe_{w}"] = used
            if reason is not None:
                drops.add(reason, e.event_id)
                continue

            just_before = pd.Timestamp(decision) - _JUST_BEFORE
            for col, c in cs.items():
                if isinstance(c, AttrControl):
                    row[col] = c.value(e)
                else:
                    css, cidx = placed[col]
                    known = reader.known_values(c.source, c.series_id, c.entity_for(e), css, just_before)
                    row[col] = c.fn(known, cidx)
            if any(np.isnan(row[c]) for c in cs):
                drops.add("missing_control", e.event_id, [c for c in cs if np.isnan(row[c])])
                continue

            if items.not_known(e, decision):
                drops.add("item_not_known", e.event_id)
                continue
            values, diags = compute_measures(row_view(view, decision, "known_at"), e, ms)
            if any(np.isnan(v) for v in values.values()):
                drops.add("measure_nan", e.event_id, [c for c, v in values.items() if np.isnan(v)])
                continue
            row.update(values)
            if diags:
                diagnostics[e.event_id] = diags
            for w in self.windows:
                cut = bench_cache[(d, w)][2]
                if cut:
                    truncated[(d, w)] = cut
            if ended:
                own_to_cash.append(e.event_id)
            out_rows.append(
                {
                    "event_id": e.event_id,
                    "event_type": e.event_type,
                    "entity": entity,
                    "known_at": pd.Timestamp(known_at),
                    "row_date": d,
                    "decision_at": pd.Timestamp(decision),
                    "period": str(pd.Period(d, freq=PERIODS[self.period])),
                    **row,
                }
            )

        columns = [
            "event_id", "event_type", "entity", "known_at", "row_date", "decision_at", "period", "n_members",
            *win_cols, *cs, *ms,
        ]  # fmt: skip
        df = pd.DataFrame(out_rows, columns=columns)
        if df.empty:  # no row: the value columns are still numeric, so estimators see an empty sample
            df = df.astype({c: float for c in ["n_members", *win_cols, *cs, *ms]})
        counts = Counter(df["period"])
        meta = {
            "design": "panel",
            "windows": {w: list(v) for w, v in self.windows.items()},
            "period": self.period,
            "min_entities": self.min_entities,
            "periods_below_min_entities": sorted(q for q, n in counts.items() if n < self.min_entities),
            "universe": f"{usrc}:{self.universe}",
            "universe_role": "system_knowledge" if system_knowledge else "observations",
            "require_member": self.require_member,
            "delisted_member": self.delisted_member,
            "own_series_ended": self.own_series_ended,
            "own_series_to_cash": own_to_cash,
            "min_benchmark_coverage": self.min_benchmark_coverage,
            "benchmark_truncated": [
                {"row_date": d.isoformat(), "window": w, "members": n} for (d, w), n in truncated.items()
            ],
            "availability": {
                "calendar": self.availability.calendar,
                "cutoff_local": _cutoff_text(self.availability.cutoff_local),
                "lag_sessions": self.availability.lag_sessions,
            },
            "target_vintage": TARGET_VINTAGE,
            "measure_instant": "decision_at",
            "n_events": len(evs),
            "off_calendar_rows": {f"{tr.source}:{tr.series_id}": p.off_calendar, **reader.off_calendar()},
        }
        warn_item_not_known(drops, "its decision instant")
        ended_ids = drops.ids().get("series_ended", [])
        if ended_ids:
            warnings.warn(
                QuantLabWarning(
                    f"[series_ended] {len(ended_ids)} row(s) dropped: the entity's own series ends inside a "
                    f"window while the data goes on (delisted, merged); keeping only rows whose entity "
                    f"survives the window is survivorship (own_series_ended='to_cash' keeps them) "
                    f"({ended_ids[:5]})"
                ),
                stacklevel=2,
            )
        if own_to_cash:
            warnings.warn(
                QuantLabWarning(
                    f"[series_ended] {len(own_to_cash)} row(s) kept with the entity's own return held as cash "
                    f"after its series ends inside a window (its last observed price stands in for the exit "
                    f"price) ({own_to_cash[:5]})"
                ),
                stacklevel=2,
            )
        return DesignFrame(
            df, drops.counts(), drops.ids(), diagnostics, view.ex_post_metadata, meta, drops.columns()
        )

    def measure_instant(self, event: Event) -> datetime | None:
        """The instant a row's measures are computed at: the decision instant of its row date (None when
        the calendar has no session for it)."""
        try:
            return decision_instant(
                self.availability, self.availability.first_tradable_session(event_known_at(event))
            )
        except QuantLabError as err:
            if err.code != "calendar_out_of_range":
                raise
            return None
