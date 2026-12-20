"""Event and panel designs, targets and the information timeline."""

import math
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from quant_lab.data.records import EntityRef, Event
from quant_lab.designs import (
    AttrControl,
    DesignFrame,
    EventDesign,
    MeasureSpec,
    PanelDesign,
    PriorEventControl,
    Target,
    TargetSpec,
    Timeline,
)
from quant_lab.designs.targets import (
    abs_change,
    fwd_mean_abs,
    signed_change,
    trailing_mean_abs,
    window_change,
)
from quant_lab.errors import LookAheadError, QuantLabError
from quant_lab.measures import base
from quant_lab.measures.base import MeasureInfo, measure, record
from quant_lab.pit.availability import AvailabilityRule
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView
from quant_lab.sources.registry import Catalog

NY = ZoneInfo("America/New_York")
CAL = TradingCalendar("XNYS")
SESSIONS = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 12, 31))
AS_OF = datetime(2025, 6, 1, tzinfo=UTC)


def ny(y, m, d, hh=0, mm=0, ss=0):
    return datetime(y, m, d, hh, mm, ss, tzinfo=NY)


def D(y, m, d):
    return date(y, m, d)


# --- in-memory sources -------------------------------------------------------------------------


class MemSeries:
    licence = "test"

    def __init__(self, frames, roles=None, name="mkt"):
        self.name = name
        self._frames = dict(frames)
        self._roles = dict(roles or {})

    def series_ids(self):
        return sorted(self._frames)

    def series(self, series_id):
        from quant_lab.data.series import SeriesFrame

        if series_id not in self._frames:
            raise QuantLabError("unknown_series", series_id)
        return SeriesFrame.from_frame(self._frames[series_id])

    def table_roles(self):
        return {s: self._roles.get(s, "observations") for s in self._frames}

    def system_knowledge_reasons(self):
        return {s: "test universe" for s, r in self._roles.items() if r == "system_knowledge"}

    def fingerprint(self):
        return []


class MemEvents:
    licence = "test"

    def __init__(self, events, name="ev"):
        self.name = name
        self._events = list(events)

    def event_types(self):
        return sorted({e.event_type for e in self._events})

    def events(self, event_type):
        out = [e for e in self._events if e.event_type == event_type]
        if not out:
            raise QuantLabError("unknown_event_type", event_type)
        return out

    def fingerprint(self):
        return []


def daily(series_id, entity, value_of, obs=time(15, 30), skip=(), delay=timedelta(hours=1)):
    """One row per 2024 XNYS session, observed at ``obs`` New York time, known ``delay`` later."""
    rows = []
    for i, d in enumerate(SESSIONS):
        if d in skip:
            continue
        observed = datetime.combine(d, obs, tzinfo=NY)
        rows.append(
            {
                "series_id": series_id,
                "entity": entity,
                "valid_date": d,
                "observed_at": observed,
                "known_at": observed + delay,
                "known_at_kind": "published",
                "known_at_basis": "test",
                "value": value_of(i),
            }
        )
    return pd.DataFrame(rows)


def yield_value(i):
    # Changes are never zero: +0.013 or -0.008 from one session to the next.
    return 4.0 + 0.01 * i + 0.003 * (i % 7)


def ev(event_id, when, event_type="e", entity="CB", **attrs):
    return Event(event_type, event_id, EntityRef("code", entity), when, (), attrs)


# --- a test measure, registered per test -------------------------------------------------------


@pytest.fixture(autouse=True)
def attr_measure(monkeypatch):
    monkeypatch.setattr(base, "_REGISTRY", dict(base._REGISTRY))

    @measure(MeasureInfo("test.design_attr", "custom", "attrs['x'] of the item", "exact", (), None, False))
    class AttrMeasure:
        def compute(self, ctx):
            record(ctx, "seen", ctx.item.event_id)
            return float(ctx.item.attrs.get("x", float("nan")))


M = {"m": MeasureSpec("test.design_attr")}
T_ABS = {"target": TargetSpec("mkt", "y", abs_change, entity="Y")}
C = {"surprise": AttrControl("surprise"), "vol": TargetSpec("mkt", "y", trailing_mean_abs(20), entity="Y")}


def level(values, i):
    return float(values[i])


LEVEL = Target("level", (0, 0), level)


def event_view(skip=(), events=(), as_of=datetime(2025, 1, 15, tzinfo=UTC), obs=time(15, 30), frame=None):
    cat = Catalog(
        {
            "mkt": MemSeries(
                {"y": frame if frame is not None else daily("y", "Y", yield_value, obs=obs, skip=skip)}
            ),
            "ev": MemEvents(events or [ev("dummy", ny(2024, 1, 3, 12))]),
        }
    )
    return PointInTimeView(cat, as_of)


# --- targets -----------------------------------------------------------------------------------


S = pd.Series([1.0, 1.5, 1.2, 1.2, 2.0, float("nan"), 3.0])


def test_targets_on_a_hand_built_series():
    assert abs_change(S, 1) == pytest.approx(0.5)
    assert signed_change(S, 2) == pytest.approx(-0.3 * 10_000)  # basis points of a decimal-unit series
    assert signed_change.with_scale(100)(S, 2) == pytest.approx(-30.0)  # a series quoted in percent
    assert fwd_mean_abs(2)(S, 1) == pytest.approx((0.3 + 0.0) / 2)
    assert trailing_mean_abs(2)(S, 3) == pytest.approx((0.5 + 0.3) / 2)
    assert window_change(1, 3)(S, 0) == pytest.approx(1.2 - 1.0)  # sessions 1..3 after the row
    assert window_change(0, 0)(S, 1) == pytest.approx(0.5)  # the row's own session change


@pytest.mark.parametrize(
    "target, i",
    [
        (abs_change, 0),
        (signed_change, 0),
        (fwd_mean_abs(3), 4),
        (trailing_mean_abs(3), 3),
        (window_change(2, 10), 0),
        (abs_change, 7),
        (abs_change, -1),
    ],
)
def test_targets_out_of_range_are_nan_not_errors(target, i):
    assert math.isnan(target(S, i))


def test_targets_propagate_missing_values_as_nan():
    assert math.isnan(abs_change(S, 5)) and math.isnan(abs_change(S, 6))
    assert math.isnan(fwd_mean_abs(2)(S, 4))


def test_target_spans_and_bad_parameters():
    assert abs_change.span == (-1, 0)
    assert fwd_mean_abs(5).span == (0, 5)
    assert trailing_mean_abs(20).span == (-21, -1)
    assert window_change(2, 127).span == (1, 127)
    for bad in (
        lambda: fwd_mean_abs(0),
        lambda: trailing_mean_abs(0),
        lambda: window_change(3, 2),
        lambda: fwd_mean_abs(1.5),
        lambda: Target("x", (1, 0), level),
    ):
        with pytest.raises(QuantLabError, match=r"^\[bad_target\]"):
            bad()


# --- event design ------------------------------------------------------------------------------


def events_with_edge_and_gap():
    return [
        ev("ok", ny(2024, 6, 12, 14), x=0.5, surprise=1.0),
        ev("edge", ny(2024, 2, 1, 14), x=0.5, surprise=1.0),  # 21 sessions after the series start
        ev("gap", ny(2024, 7, 10, 14), x=0.5, surprise=1.0),  # its post session row is missing
    ]


def test_event_near_edge_and_missing_target_are_dropped_and_counted():
    view = event_view(skip={D(2024, 7, 10)})
    f = EventDesign("e", "close_to_close", "drop").rows(view, events_with_edge_and_gap(), M, T_ABS, C)
    assert f.dropped == {"edge": 1, "missing_target": 1, "non_trading_day": 0}
    assert not (f.df["target"] == 0).any()
    assert list(f.df["event_id"]) == ["ok"]
    assert f.dropped_ids == {"edge": ["edge"], "missing_target": ["gap"]}
    i = SESSIONS.index(D(2024, 6, 12))
    assert f.df["target"].iloc[0] == pytest.approx(abs(yield_value(i) - yield_value(i - 1)))
    assert f.df["post_row_date"].iloc[0] == D(2024, 6, 12)
    assert f.df["pre_row_date"].iloc[0] == D(2024, 6, 11)


def test_event_far_edge_counts_too():
    view = event_view()
    f = EventDesign("e", "close_to_close", "drop").rows(view, [ev("late", ny(2024, 12, 2, 10))], {}, T_ABS)
    assert f.dropped["edge"] == 1 and f.df.empty


def test_trim_zero_keeps_events_near_the_edges():
    view = event_view()
    f = EventDesign("e", "close_to_close", "drop", trim=(0, 0)).rows(
        view, [ev("early", ny(2024, 1, 3, 10)), ev("first", ny(2024, 1, 2, 10))], {}, T_ABS
    )
    assert list(f.df["event_id"]) == ["early"]  # the first session has no pre row: edge
    assert f.dropped == {"edge": 1, "missing_target": 0, "non_trading_day": 0}


def test_event_time_aware_uses_observed_at():  # statement 14:00 ET, yield observed 15:30 ET same day
    view = event_view()
    ev_14h = ev("s", ny(2024, 5, 1, 14))
    f = EventDesign("e", "event_time_aware", "next").rows(view, [ev_14h], {}, T_ABS)
    assert f.df["post_row_date"].iloc[0] == D(2024, 5, 1)
    ev_16h = ev("s", ny(2024, 5, 1, 16))  # after the 15:30 observation: next session
    f = EventDesign("e", "event_time_aware", "next").rows(view, [ev_16h], {}, T_ABS)
    assert f.df["post_row_date"].iloc[0] == D(2024, 5, 2)


def test_close_to_close_uses_the_session_close():
    view = event_view(obs=time(16))  # observed at the close
    d = EventDesign("e", "close_to_close", "next")
    assert d.rows(view, [ev("a", ny(2024, 5, 1, 15, 59))], {}, T_ABS).df["post_row_date"].iloc[0] == D(
        2024, 5, 1
    )
    assert d.rows(view, [ev("a", ny(2024, 5, 1, 16))], {}, T_ABS).df["post_row_date"].iloc[0] == D(2024, 5, 2)


def post_dates(design, view, events, target=None):
    target = target or {"target": TargetSpec("mkt", "y", LEVEL, entity="Y")}
    f = design.rows(view, events, {}, target)
    return dict(zip(f.df["event_id"], f.df["post_row_date"], strict=True)), f


def test_close_to_close_across_dst_fridays_and_after_hours():
    view = event_view(obs=time(16))  # observed at the close
    design = EventDesign("e", "close_to_close", "next", trim=(0, 0))
    got, _ = post_dates(
        design,
        view,
        [
            ev("fri_1559", ny(2024, 3, 8, 15, 59)),
            ev("fri_160001", ny(2024, 3, 8, 16, 0, 1)),  # Friday before DST starts: next session Monday
            ev("mon_1630_edt", datetime(2024, 3, 11, 20, 30, tzinfo=UTC)),  # 16:30 EDT: after the close
            ev("fri_1630_edt", datetime(2024, 11, 1, 20, 30, tzinfo=UTC)),  # Friday before DST ends
            ev("mon_1530_est", datetime(2024, 11, 4, 20, 30, tzinfo=UTC)),  # 15:30 EST: before the close
        ],
    )
    assert got == {
        "fri_1559": D(2024, 3, 8),
        "fri_160001": D(2024, 3, 11),
        "mon_1630_edt": D(2024, 3, 12),
        "fri_1630_edt": D(2024, 11, 4),
        "mon_1530_est": D(2024, 11, 4),
    }


def test_event_time_aware_across_dst_and_on_a_missing_observation():
    design = EventDesign("e", "event_time_aware", "next", trim=(0, 0))
    events = [
        ev("fri", datetime(2024, 3, 8, 19, 45, tzinfo=UTC)),  # 14:45 EST, before the 15:30 observation
        ev("mon", datetime(2024, 3, 11, 19, 45, tzinfo=UTC)),  # 15:45 EDT, after the 15:30 observation
    ]
    got, _ = post_dates(design, event_view(), events)
    assert got == {"fri": D(2024, 3, 8), "mon": D(2024, 3, 12)}
    # With Monday's row missing, its observation instant is inferred at 15:30 local (EDT), not from UTC.
    got, f = post_dates(design, event_view(skip={D(2024, 3, 11)}), events)
    assert got == {"fri": D(2024, 3, 8), "mon": D(2024, 3, 12)}
    assert f.dropped["missing_target"] == 0


def test_non_trading_day_next_or_drop():
    view = event_view()
    sat = [ev("sat", ny(2024, 6, 15, 11)), ev("ok", ny(2024, 6, 12, 11))]
    f = EventDesign("e", "close_to_close", "drop").rows(view, sat, {}, T_ABS)
    assert f.dropped == {"edge": 0, "missing_target": 0, "non_trading_day": 1}
    assert f.dropped_ids == {"non_trading_day": ["sat"]}
    f = EventDesign("e", "close_to_close", "next").rows(view, sat, {}, T_ABS)
    assert dict(zip(f.df["event_id"], f.df["post_row_date"], strict=True))["sat"] == D(2024, 6, 17)
    f = EventDesign("e", "event_time_aware", "drop").rows(view, sat, {}, T_ABS)
    assert f.dropped["non_trading_day"] == 1


def test_post_after_is_added_before_alignment():
    view = event_view(obs=time(16))  # observed at the close
    e = [ev("a", ny(2024, 5, 1, 15, 30))]
    d0 = EventDesign("e", "close_to_close", "next").rows(view, e, {}, T_ABS)
    d1 = EventDesign("e", "close_to_close", "next", post_after=timedelta(hours=1)).rows(view, e, {}, T_ABS)
    assert d0.df["post_row_date"].iloc[0] == D(2024, 5, 1)
    assert d1.df["post_row_date"].iloc[0] == D(2024, 5, 2)
    assert d1.df["aligned_at"].iloc[0] == ny(2024, 5, 1, 16, 30)


def test_measures_controls_and_diagnostics():
    view = event_view()
    events = [
        ev("a", ny(2024, 6, 12, 14), x=0.25, surprise=2.0),
        ev("no_measure", ny(2024, 6, 13, 14), surprise=1.0),  # the measure is NaN: dropped, not zero
        ev("no_control", ny(2024, 6, 14, 14), x=0.5),  # no surprise attribute
    ]
    f = EventDesign("e", "close_to_close", "drop").rows(view, events, M, T_ABS, C)
    assert list(f.df["event_id"]) == ["a"]
    assert f.df["m"].iloc[0] == 0.25 and f.df["surprise"].iloc[0] == 2.0
    i = SESSIONS.index(D(2024, 6, 12))
    vol = np.mean([abs(yield_value(i - k) - yield_value(i - k - 1)) for k in range(1, 21)])
    assert f.df["vol"].iloc[0] == pytest.approx(vol)
    assert f.dropped == {
        "edge": 0,
        "missing_target": 0,
        "non_trading_day": 0,
        "measure_nan": 1,
        "missing_control": 1,
    }
    assert f.diagnostics == {"a": {"m": {"seen": "a"}}}
    assert f.dropped_by_column == {"surprise": ["no_control"], "m": ["no_measure"]}
    d = f.to_dict()
    assert d["n_rows"] == 1 and d["dropped"] == f.dropped and d["ex_post_metadata"] == []


def test_series_controls_must_look_before_the_row():
    with pytest.raises(QuantLabError, match=r"^\[bad_control\]"):
        EventDesign("e", "close_to_close", "drop").rows(
            event_view(),
            [ev("a", ny(2024, 6, 12, 14))],
            {},
            T_ABS,
            {"bad": TargetSpec("mkt", "y", abs_change, entity="Y")},
        )


def test_series_control_is_read_as_known_at_the_event():
    # The previous session's value is published 20 hours after its 15:30 observation: not yet known
    # at a 10:00 event, so the trailing control is missing (dropped and counted), never filled.
    cat = Catalog({"mkt": MemSeries({"y": daily("y", "Y", yield_value, delay=timedelta(hours=20))})})
    view = PointInTimeView(cat, AS_OF)
    f = EventDesign("e", "close_to_close", "drop").rows(
        view,
        [ev("a", ny(2024, 6, 12, 10)), ev("b", ny(2024, 6, 12, 14))],
        {},
        T_ABS,
        {"vol": TargetSpec("mkt", "y", trailing_mean_abs(20), entity="Y")},
    )
    assert list(f.df["event_id"]) == ["b"]
    assert f.dropped["missing_control"] == 1


def test_events_read_through_the_view_and_look_ahead_refused():
    events = [ev("a", ny(2024, 6, 12, 14)), ev("b", ny(2025, 3, 1, 14))]
    view = event_view(events=events, as_of=datetime(2025, 1, 15, tzinfo=UTC))
    f = EventDesign("e", "close_to_close", "drop").rows(view, "ev", {}, T_ABS)
    assert list(f.df["event_id"]) == ["a"]  # b is not known at as_of
    with pytest.raises(LookAheadError):
        EventDesign("e", "close_to_close", "drop").rows(view, events, {}, T_ABS)
    with pytest.raises(QuantLabError, match=r"^\[bad_events\]"):
        EventDesign("other", "close_to_close", "drop").rows(view, events[:1], {}, T_ABS)


def test_bad_event_design_parameters():
    for kwargs in ({"align": "open"}, {"non_trading_day": "skip"}, {"trim": (-1, 3)}):
        args = {"event_type": "e", "align": "close_to_close", "non_trading_day": "drop", **kwargs}
        with pytest.raises(QuantLabError, match=r"^\[bad_design\]"):
            EventDesign(**args)
    with pytest.raises(QuantLabError, match=r"^\[bad_design\]"):
        EventDesign("e", "close_to_close", "drop").rows(event_view(), [], {}, {})


def test_prior_event_control():
    statement = ev("st", ny(2024, 6, 12, 14), event_type="statement")
    later = ev("st2", ny(2024, 7, 31, 14), event_type="statement")
    minutes = ev("mn", ny(2024, 7, 2, 14), event_type="minutes")
    view = event_view(events=[statement, later, minutes])
    prior = PriorEventControl("ev", "statement", TargetSpec("mkt", "y", abs_change, entity="Y"))
    f = EventDesign("minutes", "close_to_close", "drop").rows(view, [minutes], {}, T_ABS, {"prior": prior})
    i = SESSIONS.index(D(2024, 6, 12))
    assert f.df["prior"].iloc[0] == pytest.approx(abs(yield_value(i) - yield_value(i - 1)))
    first = ev("mn0", ny(2024, 5, 22, 14), event_type="minutes")  # no statement before it
    f = EventDesign("minutes", "close_to_close", "drop").rows(view, [first], {}, T_ABS, {"prior": prior})
    assert f.df.empty and f.dropped["missing_control"] == 1


# --- timeline ----------------------------------------------------------------------------------


def test_prior_control_required_when_timeline_declares_priors():
    assert Timeline({"minutes": ["statement"]}).requires_prior_control("minutes") is True
    assert Timeline({"minutes": ["statement"]}).requires_prior_control("statement") is False


def test_timeline_validator_needs_a_prior_control_or_a_reason():
    tl = Timeline({"minutes": ["statement", "speech"]})
    target = TargetSpec("mkt", "y", abs_change, entity="Y")
    problems = tl.problems("minutes", {"p": PriorEventControl("ev", "statement", target)})
    assert len(problems) == 1 and "speech" in problems[0]
    assert tl.problems("minutes", {}, reason="the speech and statement days never overlap") == []
    assert tl.problems("statement", {}) == []
    stray = tl.problems("statement", {"p": PriorEventControl("ev", "speech", target)})
    assert len(stray) == 1 and "speech" in stray[0]
    with pytest.raises(QuantLabError, match=r"^\[bad_timeline\]"):
        Timeline({"minutes": "statement"})


# --- panel design ------------------------------------------------------------------------------

R = {"A": 0.001, "B": 0.002, "C": -0.001}  # daily log total returns


def tr_frame(skip=None, delay=timedelta(hours=1)):
    skip = skip or {}
    return pd.concat(
        [
            daily(
                "tr",
                e,
                lambda i, r=r: 100.0 * math.exp(r * i),
                obs=time(16),
                skip=skip.get(e, ()),
                delay=delay,
            )
            for e, r in R.items()
        ],
        ignore_index=True,
    )


def member_row(entity, valid, value, known):
    return {
        "series_id": "members",
        "entity": entity,
        "valid_date": valid,
        "observed_at": known,
        "known_at": known,
        "known_at_kind": "published",
        "known_at_basis": "test",
        "value": value,
    }


def members_frame():
    return pd.DataFrame(
        [
            member_row("A", D(2024, 1, 2), 1.0, ny(2024, 1, 2, 8)),
            member_row("B", D(2024, 1, 2), 1.0, ny(2024, 1, 2, 8)),
            member_row("B", D(2024, 6, 3), 0.0, ny(2024, 6, 3, 8)),  # B leaves in June
            # C joins as of April, but the change is published only in July (a backfill).
            member_row("C", D(2024, 4, 1), 1.0, ny(2024, 7, 1, 8)),
        ]
    )


def panel_view(roles=None, members=None, skip=None, delay=timedelta(hours=1)):
    cat = Catalog(
        {
            "mkt": MemSeries(
                {"tr": tr_frame(skip, delay), "members": members if members is not None else members_frame()},
                roles,
            )
        }
    )
    return PointInTimeView(cat, AS_OF)


TR = TargetSpec("mkt", "tr")


def filing(event_id, entity, when, **attrs):
    return ev(event_id, when, event_type="filing", entity=entity, **attrs)


def filings():
    return [
        filing("A_may", "A", ny(2024, 5, 1, 10)),
        filing("C_may", "C", ny(2024, 5, 1, 10)),  # C's membership is not yet known in May
        filing("A_aug", "A", ny(2024, 8, 1, 10)),
        filing("B_aug", "B", ny(2024, 8, 1, 10)),  # B has left
        filing("C_aug", "C", ny(2024, 8, 1, 10)),
    ]


def test_panel_abnormal_return_is_relative_to_pit_universe():
    f = PanelDesign({"fwd": (1, 5)}, universe="members").rows(panel_view(), filings(), {}, TR)
    got = f.df.set_index("event_id")
    assert sorted(got.index) == ["A_aug", "A_may", "C_aug"]
    # May: the universe is {A, B}; C's backfilled joining row was not known yet.
    assert got.loc["A_may", "fwd"] == pytest.approx(5 * R["A"] - 5 * (R["A"] + R["B"]) / 2)
    assert got.loc["A_may", "n_universe_fwd"] == 2
    # August: B has left and C has joined: the universe is {A, C}.
    assert got.loc["A_aug", "fwd"] == pytest.approx(5 * R["A"] - 5 * (R["A"] + R["C"]) / 2)
    assert got.loc["C_aug", "fwd"] == pytest.approx(5 * R["C"] - 5 * (R["A"] + R["C"]) / 2)
    assert got.loc["A_aug", "raw_fwd"] == pytest.approx(5 * R["A"])
    assert got.loc["A_aug", "bench_fwd"] == pytest.approx(5 * (R["A"] + R["C"]) / 2)
    assert got.loc["A_may", "period"] == "2024-05" and got.loc["A_aug", "row_date"] == D(2024, 8, 1)
    assert f.dropped == {"edge": 0, "missing_target": 0, "non_trading_day": 0, "not_in_universe": 2}
    assert sorted(f.dropped_ids["not_in_universe"]) == ["B_aug", "C_may"]
    assert f.ex_post_metadata == []
    assert f.meta["periods_below_min_entities"] == ["2024-05", "2024-08"]


def test_panel_rows_follow_availability_after_hours_and_dst():
    events = [
        filing("fri_1559", "A", ny(2024, 3, 8, 15, 59)),
        filing("fri_160001", "A", ny(2024, 3, 8, 16, 0, 1)),  # after hours on the Friday before DST
        # Released in the morning, but known only after the close: the known clock decides.
        filing("late_known", "A", ny(2024, 3, 8, 10), known_at=ny(2024, 3, 8, 16, 0, 1)),
        filing("sat", "A", ny(2024, 3, 9, 12)),
    ]
    f = PanelDesign({"fwd": (1, 5)}, universe="members").rows(panel_view(), events, {}, TR)
    got = dict(zip(f.df["event_id"], f.df["row_date"], strict=True))
    assert got == {
        "fri_1559": D(2024, 3, 8),
        "fri_160001": D(2024, 3, 11),
        "late_known": D(2024, 3, 11),
        "sat": D(2024, 3, 11),
    }
    assert f.dropped["non_trading_day"] == 0


def test_window_change_reads_only_its_endpoints():
    # A level index carries the return across a missing interior session.
    view = panel_view(skip={"A": (D(2024, 9, 5),)})
    f = PanelDesign({"fwd": (1, 5)}, universe="members").rows(
        view, [filing("a", "A", ny(2024, 9, 3, 10))], {}, TR
    )
    assert f.df["raw_fwd"].iloc[0] == pytest.approx(5 * R["A"])


def test_panel_edge_and_missing_target_dropped_never_zero():
    events = [
        filing("edge", "A", ny(2024, 12, 26, 10)),  # the window runs past the series end
        filing("gap", "A", ny(2024, 9, 3, 10)),  # the window's last session (9/10) has no row
        filing("ok", "A", ny(2024, 9, 16, 10)),
    ]
    view = panel_view(skip={"A": (D(2024, 9, 10),)})
    f = PanelDesign({"fwd": (1, 5)}, universe="members").rows(view, events, {}, TR)
    assert list(f.df["event_id"]) == ["ok"]
    assert f.dropped == {"edge": 1, "missing_target": 1, "non_trading_day": 0}


def test_panel_skips_universe_members_without_returns_and_counts_an_empty_universe():
    # B has no row at the window's end: the benchmark is over the members that have a full window.
    view = panel_view(skip={"B": (D(2024, 5, 8),)})
    f = PanelDesign({"fwd": (1, 5)}, universe="members").rows(view, filings()[:1], {}, TR)
    assert f.df["fwd"].iloc[0] == pytest.approx(0.0) and f.df["n_universe_fwd"].iloc[0] == 1
    members = pd.DataFrame([member_row("A", D(2024, 1, 2), 1.0, ny(2024, 1, 2, 8))])
    view = panel_view(members=members, skip={"A": (D(2024, 5, 8),)})
    f = PanelDesign({"fwd": (1, 5)}, universe="members", require_member=False).rows(
        view, [filing("B_may", "B", ny(2024, 5, 1, 10))], {}, TR
    )
    assert f.df.empty and f.dropped["universe_missing"] == 1


def test_panel_system_knowledge_universe_is_disclosed():
    # Published once, long after the sample: read latest and disclosed, membership still by valid date.
    later = ny(2026, 12, 1, 8)
    members = pd.DataFrame(
        [
            member_row("A", D(2024, 1, 2), 1.0, later),
            member_row("B", D(2024, 1, 2), 1.0, later),
            member_row("B", D(2024, 6, 3), 0.0, later),
            member_row("C", D(2024, 4, 1), 1.0, later),
        ]
    )
    view = panel_view(roles={"members": "system_knowledge"}, members=members)
    f = PanelDesign({"fwd": (1, 5)}, universe="members").rows(view, filings(), {}, TR)
    assert f.ex_post_metadata == ["mkt:members"]
    got = f.df.set_index("event_id")
    # Read latest, C counts from April: the May universe is {A, B, C}.
    assert got.loc["A_may", "n_universe_fwd"] == 3


def test_panel_measures_controls_and_bad_inputs():
    events = [filing("A_may", "A", ny(2024, 5, 1, 10), x=0.5, size=3.0)]
    f = PanelDesign({"fwd": (1, 5), "pre": (-5, -1)}, universe="members").rows(
        panel_view(), events, M, TR, {"size": AttrControl("size")}
    )
    assert f.df["m"].iloc[0] == 0.5 and f.df["size"].iloc[0] == 3.0
    assert f.df["pre"].iloc[0] == pytest.approx(5 * R["A"] - 5 * (R["A"] + R["B"]) / 2)
    assert f.diagnostics == {"A_may": {"m": {"seen": "A_may"}}}
    with pytest.raises(QuantLabError, match=r"^\[bad_design\]"):
        PanelDesign({}, universe="members")
    with pytest.raises(QuantLabError, match=r"^\[bad_design\]"):
        PanelDesign({"w": (5, 1)}, universe="members")
    with pytest.raises(QuantLabError, match=r"^\[bad_design\]"):
        PanelDesign({"w": (1, 5)}, universe="members", period="fortnight")
    with pytest.raises(QuantLabError, match=r"^\[bad_design\]"):
        PanelDesign({"w": (1, 5)}, universe="members").rows(
            panel_view(), events, {}, TargetSpec("mkt", "tr", abs_change)
        )
    with pytest.raises(QuantLabError, match=r"^\[bad_control\]"):
        PanelDesign({"w": (1, 5)}, universe="members").rows(
            panel_view(), events, {}, TR, {"p": PriorEventControl("ev", "x", TR)}
        )


def test_design_frame_defaults():
    f = DesignFrame(pd.DataFrame(), {"edge": 0, "missing_target": 0, "non_trading_day": 0})
    assert f.diagnostics == {} and f.ex_post_metadata == [] and f.dropped_ids == {}


def test_panel_availability_rule_is_configurable():
    lagged = PanelDesign({"fwd": (1, 5)}, universe="members", availability=AvailabilityRule(lag_sessions=1))
    f = lagged.rows(panel_view(), filings()[:1], {}, TR)
    assert f.df["row_date"].iloc[0] == D(2024, 5, 2)


# --- point-in-time: truncation invariance ------------------------------------------------------


def test_event_design_is_truncation_invariant():
    from quant_lab.pit.invariance import assert_truncation_invariant

    events = [
        ev("a", ny(2024, 6, 12, 14), surprise=1.0),
        ev("b", ny(2024, 8, 14, 14), surprise=2.0),
        ev("c", ny(2024, 12, 20, 14), surprise=3.0),
    ]
    cat = Catalog({"mkt": MemSeries({"y": daily("y", "Y", yield_value)}), "ev": MemEvents(events)})
    design = EventDesign("e", "close_to_close", "drop", trim=(5, 5))

    def fn(view):
        f = design.rows(
            view,
            "ev",
            {},
            T_ABS,
            {
                "surprise": AttrControl("surprise"),
                "vol": TargetSpec("mkt", "y", trailing_mean_abs(3), entity="Y"),
            },
        )
        return f.df, f.dropped

    assert_truncation_invariant(fn, cat, datetime(2024, 9, 1, tzinfo=UTC), rng=np.random.default_rng(3))


def test_panel_design_is_truncation_invariant():
    from quant_lab.pit.invariance import assert_truncation_invariant

    cat = Catalog(
        {
            "mkt": MemSeries({"tr": tr_frame(), "members": members_frame()}),
            "ev": MemEvents([*filings(), filing("A_nov", "A", ny(2024, 11, 1, 10))]),
        }
    )
    design = PanelDesign({"fwd": (1, 5)}, universe="members", event_type="filing")

    def fn(view):
        f = design.rows(view, "ev", {}, TR)
        return f.df, f.dropped

    for t in (datetime(2024, 8, 9, tzinfo=UTC), AS_OF):
        assert_truncation_invariant(fn, cat, t, rng=np.random.default_rng(4))


def test_calendar_sessions_in_range():
    assert CAL.sessions_in_range(D(2024, 3, 8), D(2024, 3, 11)) == [D(2024, 3, 8), D(2024, 3, 11)]
    assert CAL.sessions_in_range(D(2024, 3, 9), D(2024, 3, 10)) == []
    assert CAL.sessions_in_range(D(2024, 3, 11), D(2024, 3, 8)) == []


# --- fix round 1 -------------------------------------------------------------------------------


def test_event_time_aware_refuses_non_monotone_or_off_date_observations():
    design = EventDesign("e", "event_time_aware", "next", trim=(0, 0))
    events = [ev("s", ny(2024, 6, 12, 14))]
    frame = daily("y", "Y", yield_value)
    off_date = frame.copy()
    k = off_date.index[off_date["valid_date"] == D(2024, 6, 11)][0]
    off_date.loc[k, "observed_at"] = ny(2024, 6, 14, 15, 30)  # the 6/11 row observed three days later
    off_date.loc[k, "known_at"] = ny(2024, 6, 14, 16, 30)
    with pytest.raises(QuantLabError, match=r"^\[bad_series\]"):
        design.rows(event_view(frame=off_date), events, {}, T_ABS)
    early = frame.copy()
    early.loc[k, "observed_at"] = ny(2024, 6, 10, 23, 0)  # the 6/11 row observed the evening before
    with pytest.raises(QuantLabError, match=r"^\[bad_series\]"):
        design.rows(event_view(frame=early), events, {}, T_ABS)
    # Same-day instants at any time of day are fine (they then increase strictly with the dates).
    odd = frame.copy()
    odd.loc[k, "observed_at"] = ny(2024, 6, 11, 0, 0)
    assert design.rows(event_view(frame=odd), events, {}, T_ABS).df["post_row_date"].iloc[0] == D(2024, 6, 12)


@pytest.mark.parametrize(
    "delay",
    [timedelta(hours=1), timedelta(hours=-16)],  # timestamped (known 17:00) and date-stamped (known 00:00)
)
def test_prior_event_on_the_events_own_post_row_is_dropped(delay):
    frame = daily("y", "Y", yield_value, obs=time(16), delay=delay)
    statement = ev("st", ny(2024, 6, 12, 10), event_type="statement")
    minutes = ev("mn", ny(2024, 6, 12, 14), event_type="minutes")
    view = event_view(events=[statement, minutes], frame=frame)
    prior = PriorEventControl("ev", "statement", TargetSpec("mkt", "y", abs_change, entity="Y"))
    f = EventDesign("minutes", "close_to_close", "drop").rows(view, [minutes], {}, T_ABS, {"prior": prior})
    assert f.df.empty
    assert f.dropped == {"edge": 0, "missing_target": 0, "non_trading_day": 0, "prior_same_row": 1}


def test_close_to_close_on_an_intraday_series_warns_when_the_observation_precedes_the_event():
    from quant_lab.errors import QuantLabWarning

    view = event_view()  # observed 15:30
    with pytest.warns(QuantLabWarning, match=r"^\[observation_before_event\]"):
        f = EventDesign("e", "close_to_close", "next").rows(
            view, [ev("late", ny(2024, 5, 1, 15, 45)), ev("early", ny(2024, 5, 1, 15))], {}, T_ABS
        )
    assert f.meta["observation_before_event"] == ["late"]
    assert len(f.df) == 2  # kept, disclosed


def test_targets_use_the_latest_vintage_and_controls_the_version_known_at_the_event():
    frame = daily("y", "Y", yield_value)
    rows = frame[frame["valid_date"].isin([D(2024, 6, 12), D(2024, 6, 10)])].copy()
    rows["known_at"] = ny(2024, 9, 2, 9)  # a revision published after the event, before as_of
    rows["value"] = rows["value"] + 1.0
    view = event_view(frame=pd.concat([frame, rows], ignore_index=True))
    f = EventDesign("e", "close_to_close", "drop").rows(
        view,
        [ev("a", ny(2024, 6, 12, 14))],
        {},
        T_ABS,
        {"vol": TargetSpec("mkt", "y", trailing_mean_abs(3), entity="Y")},
    )
    i = SESSIONS.index(D(2024, 6, 12))
    assert f.df["target"].iloc[0] == pytest.approx(abs(yield_value(i) + 1.0 - yield_value(i - 1)))
    first_print = np.mean([abs(yield_value(i - k) - yield_value(i - k - 1)) for k in range(1, 4)])
    assert f.df["vol"].iloc[0] == pytest.approx(first_print)  # the 6/10 revision was not known yet
    assert f.meta["target_vintage"] == "latest_known_at_as_of"


def _ab_members(extra=()):
    return pd.DataFrame(
        [
            member_row("A", D(2024, 1, 2), 1.0, ny(2024, 1, 2, 8)),
            member_row("B", D(2024, 1, 2), 1.0, ny(2024, 1, 2, 8)),
            *extra,
        ]
    )


def test_panel_membership_stamped_at_the_cutoff_is_not_used_that_day():
    members = _ab_members([member_row("C", D(2024, 5, 1), 1.0, ny(2024, 5, 1, 16, 0, 0))])
    events = [filing("C1", "C", ny(2024, 5, 1, 10)), filing("C2", "C", ny(2024, 5, 2, 10))]
    f = PanelDesign({"fwd": (1, 5)}, universe="members").rows(panel_view(members=members), events, {}, TR)
    assert list(f.df["event_id"]) == ["C2"] and f.dropped_ids == {"not_in_universe": ["C1"]}
    assert f.df["decision_at"].iloc[0] == ny(2024, 5, 2, 16)


def test_panel_membership_after_an_early_cutoff_is_not_used():
    members = _ab_members([member_row("C", D(2024, 5, 1), 1.0, ny(2024, 5, 1, 14))])
    noon = PanelDesign(
        {"fwd": (1, 5)}, universe="members", availability=AvailabilityRule(cutoff_local=time(12))
    )
    f = noon.rows(panel_view(members=members), [filing("C1", "C", ny(2024, 5, 1, 10))], {}, TR)
    assert f.dropped["not_in_universe"] == 1
    f = PanelDesign({"fwd": (1, 5)}, universe="members").rows(
        panel_view(members=members), [filing("C1", "C", ny(2024, 5, 1, 10))], {}, TR
    )
    assert "not_in_universe" not in f.dropped  # with the 16:00 cutoff, 14:00 is known in time


def test_panel_after_hours_document_gets_the_evening_bar_as_a_control():
    # Bars are published at 20:20 New York; a 17:00 document trades the next session, by which time
    # the bar of its own day is known.
    view = panel_view(delay=timedelta(hours=4, minutes=20))
    vol = {"vol": TargetSpec("mkt", "tr", trailing_mean_abs(3))}
    f = PanelDesign({"fwd": (1, 5)}, universe="members").rows(
        view, [filing("A_pm", "A", ny(2024, 5, 1, 17))], {}, TR, vol
    )
    assert f.df["row_date"].iloc[0] == D(2024, 5, 2)
    i = SESSIONS.index(D(2024, 5, 2))
    level = [100.0 * math.exp(R["A"] * k) for k in range(len(SESSIONS))]
    want = np.mean([abs(level[i - k] - level[i - k - 1]) for k in range(1, 4)])
    assert f.df["vol"].iloc[0] == pytest.approx(want)


def test_panel_delisted_member_is_held_as_cash_and_own_row_is_series_ended():
    after = tuple(d for d in SESSIONS if d > D(2024, 5, 3))  # B's last price is 5/3 (two sessions after 5/1)
    view = panel_view(members=_ab_members(), skip={"B": after})
    events = [filing("A_may", "A", ny(2024, 5, 1, 10)), filing("B_may", "B", ny(2024, 5, 1, 10))]
    with pytest.warns(UserWarning, match=r"^\[series_ended\]"):
        f = PanelDesign({"fwd": (1, 5)}, universe="members").rows(view, events, {}, TR)
    assert list(f.df["event_id"]) == ["A_may"]
    assert f.dropped == {"edge": 0, "missing_target": 0, "non_trading_day": 0, "series_ended": 1}
    row = f.df.iloc[0]
    # Hand check: A earns 5 * 0.001; B earns 2 * 0.002 then cash; benchmark (0.005 + 0.004) / 2.
    assert row["bench_fwd"] == pytest.approx(0.0045)
    assert row["fwd"] == pytest.approx(0.0005)
    assert row["n_members"] == 2 and row["n_universe_fwd"] == 2
    assert f.meta["benchmark_truncated"] == [{"row_date": "2024-05-01", "window": "fwd", "members": 1}]

    ex = PanelDesign({"fwd": (1, 5)}, universe="members", delisted_member="exclude").rows(
        view, events[:1], {}, TR
    )
    assert ex.df["bench_fwd"].iloc[0] == pytest.approx(0.005) and ex.df["n_universe_fwd"].iloc[0] == 1
    assert ex.meta["benchmark_truncated"] == [{"row_date": "2024-05-01", "window": "fwd", "members": 1}]
    low = PanelDesign(
        {"fwd": (1, 5)}, universe="members", delisted_member="exclude", min_benchmark_coverage=0.9
    ).rows(view, events[:1], {}, TR)
    assert low.df.empty and low.dropped["low_benchmark_coverage"] == 1


def test_panel_entity_without_any_series_is_no_series():
    f = PanelDesign({"fwd": (1, 5)}, universe="members", require_member=False).rows(
        panel_view(), [filing("D1", "D", ny(2024, 5, 1, 10))], {}, TR
    )
    assert f.dropped == {"edge": 0, "missing_target": 0, "non_trading_day": 0, "no_series": 1}
    assert f.meta["target_vintage"] == "latest_known_at_as_of"


def test_bad_panel_delisting_parameters():
    with pytest.raises(QuantLabError, match=r"^\[bad_design\]"):
        PanelDesign({"w": (1, 5)}, universe="members", delisted_member="drop")
    with pytest.raises(QuantLabError, match=r"^\[bad_design\]"):
        PanelDesign({"w": (1, 5)}, universe="members", min_benchmark_coverage=1.5)


# --- fix round 2 -------------------------------------------------------------------------------


def test_known_values_match_series_frame_asof_on_a_revised_table():
    from quant_lab.data.series import SeriesFrame
    from quant_lab.designs._common import SeriesReader

    rng = np.random.default_rng(7)
    base = pd.concat([daily("v", e, lambda i: float(i)) for e in ("A", "B", "C")], ignore_index=True)
    rev = base.sample(n=120, random_state=1).copy()
    rev["known_at"] = rev["known_at"] + pd.to_timedelta(rng.integers(1, 90, size=len(rev)), unit="D")
    rev["value"] = rev["value"] + 1000.0
    rev2 = rev.sample(n=40, random_state=2).copy()
    rev2["known_at"] = rev2["known_at"] + pd.Timedelta(days=3)
    rev2["value"] = rev2["value"] + 1000.0
    table = pd.concat([base, rev, rev2], ignore_index=True)
    view = PointInTimeView(Catalog({"mkt": MemSeries({"v": table})}), AS_OF)
    reader = SeriesReader(view, CAL)
    frame = SeriesFrame.from_frame(table)
    for entity in ("A", "B", "C"):
        ss = reader.sessions("mkt", "v", entity)
        for t in [ny(2024, 3, 1, 12), ny(2024, 6, 14, 16, 30), ny(2024, 9, 30, 9), AS_OF, ny(2023, 1, 1)]:
            known = frame.asof(t).df
            known = known[known["entity"] == entity]
            lookup = dict(zip(known["valid_date"], known["value"], strict=True))
            want = np.array([lookup.get(d, np.nan) for d in ss.sessions])
            np.testing.assert_array_equal(reader.known_values("mkt", "v", entity, ss, t), want)


def test_observation_before_event_lists_kept_rows_only():
    from quant_lab.errors import QuantLabWarning

    view = event_view()  # observed 15:30
    events = [ev("late", ny(2024, 5, 1, 15, 45), surprise=1.0), ev("late_dropped", ny(2024, 5, 2, 15, 45))]
    with pytest.warns(QuantLabWarning, match=r"^\[observation_before_event\] 1 "):
        f = EventDesign("e", "close_to_close", "next").rows(
            view, events, {}, T_ABS, {"s": AttrControl("surprise")}
        )
    assert f.meta["observation_before_event"] == ["late"]
    assert f.dropped_ids == {"missing_control": ["late_dropped"]}


def test_benchmark_truncated_lists_only_pairs_with_kept_rows():
    after = tuple(d for d in SESSIONS if d > D(2024, 5, 3))
    view = panel_view(members=_ab_members(), skip={"B": after})
    design = PanelDesign(
        {"fwd": (1, 5)}, universe="members", delisted_member="exclude", min_benchmark_coverage=0.9
    )
    f = design.rows(view, [filing("A_may", "A", ny(2024, 5, 1, 10))], {}, TR)
    assert f.df.empty and f.meta["benchmark_truncated"] == []


def test_derived_trim_follows_max_shift_and_target_spans():
    d = EventDesign("e", "close_to_close", "drop")
    assert d.trim is None
    assert d.trim_for({"t": TargetSpec("mkt", "y", fwd_mean_abs(1))}) == (60, 61)
    assert d.trim_for({"t": TargetSpec("mkt", "y", abs_change)}) == (61, 60)
    both = {"a": TargetSpec("mkt", "y", abs_change), "b": TargetSpec("mkt", "y", fwd_mean_abs(5))}
    assert EventDesign("e", "close_to_close", "drop", max_shift=10).trim_for(both) == (11, 15)
    assert EventDesign("e", "close_to_close", "drop", trim=(3, 4)).trim_for(both) == (3, 4)
    with pytest.raises(QuantLabError, match=r"^\[bad_design\]"):
        EventDesign("e", "close_to_close", "drop", max_shift=-1)


# --- the item's document must be known at the row's instant ------------------------------------

WORDS = ["alpha", "beta", "gamma", "delta", "kappa", "omega", "sigma", "theta"]


def _write_jsonl(path, rows):
    import json

    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _doc_row(doc_id, entity, released, known, i):
    return {
        "doc_id": doc_id,
        "entity": {"scheme": "code", "value": entity},
        "doc_type": "note",
        "released_at": released.astimezone(UTC).isoformat(),
        "known_at": known.astimezone(UTC).isoformat(),
        "known_at_kind": "published",
        "known_at_basis": "test",
        "text": " ".join(WORDS[(i + k) % len(WORDS)] for k in range(5)),
    }


def _event_row(event_id, event_type, entity, when, doc_id):
    # JSONL events carry no known_at: the event is known at its event_time.
    return {
        "event_type": event_type,
        "event_id": event_id,
        "entity": {"scheme": "code", "value": entity},
        "event_time": when.astimezone(UTC).isoformat(),
        "doc_ids": [doc_id],
        "attrs": {},
    }


def _text_catalog(tmp_path, market, items, event_type, lateness):
    """``items``: (event id, entity, event time); the document of item ``k`` is known ``lateness[k]``
    after its event (negative: before). Each entity has one earlier reference document."""
    from quant_lab.sources.files import FileDocuments, FileEvents

    docs, events = [], []
    for entity in sorted({e for _, e, _ in items}):
        ref = ny(2024, 1, 3, 9)
        docs.append(_doc_row(f"{entity}_ref", entity, ref, ref, 99))
    for k, (eid, entity, when) in enumerate(items):
        known = when + lateness.get(eid, timedelta(hours=-1))
        docs.append(_doc_row(f"d_{eid}", entity, when - timedelta(hours=2), known, k))
        events.append(_event_row(eid, event_type, entity, when, f"d_{eid}"))
    return Catalog(
        {
            **market,
            "text": FileDocuments(_write_jsonl(tmp_path / "docs.jsonl", docs)),
            "ev": FileEvents(_write_jsonl(tmp_path / "events.jsonl", events)),
        }
    )


TERMS = {"terms": MeasureSpec("novelty.terms", {"text_source": "text"})}
NOTES = [(f"n{k}", "Y", ny(2024, 3, 4 + 7 * k, 12)) for k in range(4)]


def test_event_rows_drop_an_item_document_known_after_the_aligned_instant(tmp_path):
    from quant_lab.errors import QuantLabWarning

    market = {"mkt": MemSeries({"y": daily("y", "Y", yield_value)})}
    cat = _text_catalog(tmp_path, market, NOTES, "note", {"n2": timedelta(days=5)})
    view = PointInTimeView(cat, datetime(2025, 1, 15, tzinfo=UTC))
    design = EventDesign("note", "close_to_close", "next", trim=(0, 0))
    with pytest.warns(QuantLabWarning, match=r"^\[item_not_known\] 1 row"):
        f = design.rows(view, "ev", TERMS, T_ABS)
    assert list(f.df["event_id"]) == ["n0", "n1", "n3"]
    assert f.dropped["item_not_known"] == 1 and f.dropped_ids["item_not_known"] == ["n2"]
    # Kept rows: the measure at the row's instant is the value pinned to the item's clock.
    for eid, value in zip(f.df["event_id"], f.df["terms"], strict=True):
        e = next(x for x in cat.get("ev").events("note") if x.event_id == eid)
        assert value == base.bind_measure("novelty.terms", e, {"text_source": "text"})(view)


def test_event_rows_with_every_document_late_keep_nothing(tmp_path):
    market = {"mkt": MemSeries({"y": daily("y", "Y", yield_value)})}
    late = {eid: timedelta(days=5) for eid, _, _ in NOTES}
    cat = _text_catalog(tmp_path, market, NOTES, "note", late)
    view = PointInTimeView(cat, datetime(2025, 1, 15, tzinfo=UTC))
    with pytest.warns(UserWarning, match=r"item_not_known"):
        f = EventDesign("note", "close_to_close", "next", trim=(0, 0)).rows(view, "ev", TERMS, T_ABS)
    assert f.df.empty and f.dropped["item_not_known"] == 4


def test_event_rows_with_post_after_accept_a_document_known_before_the_aligned_instant(tmp_path):
    market = {"mkt": MemSeries({"y": daily("y", "Y", yield_value)})}
    cat = _text_catalog(tmp_path, market, NOTES, "note", {"n2": timedelta(minutes=30)})
    view = PointInTimeView(cat, datetime(2025, 1, 15, tzinfo=UTC))
    design = EventDesign("note", "close_to_close", "next", trim=(0, 0), post_after=timedelta(hours=1))
    f = design.rows(view, "ev", TERMS, T_ABS)
    assert list(f.df["event_id"]) == ["n0", "n1", "n2", "n3"] and "item_not_known" not in f.dropped


FILINGS = [(f"{e}_{k}", e, ny(2024, 4 + k, 3, 10)) for k in range(3) for e in ("A", "B")]


def test_panel_rows_drop_an_item_document_known_after_the_decision_instant(tmp_path):
    from quant_lab.errors import QuantLabWarning

    market = {"mkt": MemSeries({"tr": tr_frame(), "members": members_frame()})}
    # A_1's document comes 45 days late (past the window); B_2's at 17:00 the same day, after the
    # 16:00 decision instant of its 10:00 filing.
    late = {"A_1": timedelta(days=45), "B_2": timedelta(hours=7)}
    cat = _text_catalog(tmp_path, market, FILINGS, "filing", late)
    view = PointInTimeView(cat, AS_OF)
    design = PanelDesign({"fwd": (1, 5)}, universe="members", event_type="filing", require_member=False)
    with pytest.warns(QuantLabWarning, match=r"^\[item_not_known\] 2 row"):
        f = design.rows(view, "ev", TERMS, TR)
    assert sorted(f.dropped_ids["item_not_known"]) == ["A_1", "B_2"]
    assert sorted(f.df["event_id"]) == ["A_0", "A_2", "B_0", "B_1"]
    assert (pd.to_datetime(f.df["decision_at"]) >= pd.to_datetime(f.df["known_at"])).all()


def test_panel_rows_with_every_document_late_keep_nothing(tmp_path):
    market = {"mkt": MemSeries({"tr": tr_frame(), "members": members_frame()})}
    late = {eid: timedelta(days=45) for eid, _, _ in FILINGS}
    cat = _text_catalog(tmp_path, market, FILINGS, "filing", late)
    design = PanelDesign({"fwd": (1, 5)}, universe="members", event_type="filing", require_member=False)
    with pytest.warns(UserWarning, match=r"item_not_known"):
        f = design.rows(PointInTimeView(cat, AS_OF), "ev", TERMS, TR)
    assert f.df.empty and f.dropped["item_not_known"] == len(FILINGS)


# --- the row's own series ending inside a window (survivorship) ------------------------------------


def test_panel_own_series_ended_is_dropped_by_default_and_warned():
    from quant_lab.errors import QuantLabWarning

    after = tuple(d for d in SESSIONS if d > D(2024, 5, 3))
    view = panel_view(members=_ab_members(), skip={"B": after})
    events = [filing("A_may", "A", ny(2024, 5, 1, 10)), filing("B_may", "B", ny(2024, 5, 1, 10))]
    with pytest.warns(QuantLabWarning, match=r"^\[series_ended\] 1 row.*survivorship"):
        f = PanelDesign({"fwd": (1, 5)}, universe="members").rows(view, events, {}, TR)
    assert f.dropped_ids["series_ended"] == ["B_may"] and f.meta["own_series_ended"] == "drop"


def test_panel_own_series_ended_to_cash_keeps_the_row_at_its_last_price():
    after = tuple(d for d in SESSIONS if d > D(2024, 5, 3))
    view = panel_view(members=_ab_members(), skip={"B": after})
    events = [filing("A_may", "A", ny(2024, 5, 1, 10)), filing("B_may", "B", ny(2024, 5, 1, 10))]
    with pytest.warns(UserWarning, match=r"^\[series_ended\] 1 row.*held as cash"):
        f = PanelDesign({"fwd": (1, 5)}, universe="members", own_series_ended="to_cash").rows(
            view, events, {}, TR
        )
    got = f.df.set_index("event_id")
    assert sorted(got.index) == ["A_may", "B_may"] and "series_ended" not in f.dropped
    # B earns 2 * 0.002 up to its last price (5/3), then cash; the benchmark is (0.005 + 0.004) / 2.
    assert got.loc["B_may", "raw_fwd"] == pytest.approx(0.004)
    assert got.loc["B_may", "fwd"] == pytest.approx(0.004 - 0.0045)
    assert f.meta["own_series_ended"] == "to_cash" and f.meta["own_series_to_cash"] == ["B_may"]


def test_bad_own_series_ended_is_refused():
    with pytest.raises(QuantLabError, match=r"^\[bad_design\].*own_series_ended"):
        PanelDesign({"fwd": (1, 5)}, universe="members", own_series_ended="exclude")


def test_panel_universe_role_comes_from_the_source_not_from_disclosure_strings():
    # Source "mkt" discloses its system-knowledge table "x:members" as "mkt:x:members", the same string as
    # table "members" of source "mkt:x", which holds observations: the universe must stay point in time.
    sk = members_frame().assign(series_id="x:members")
    cat = Catalog(
        {
            "mkt": MemSeries({"tr": tr_frame(), "x:members": sk}, roles={"x:members": "system_knowledge"}),
            "mkt:x": MemSeries({"members": members_frame()}, name="mkt:x"),
        }
    )
    view = PointInTimeView(cat, AS_OF)
    view.series("mkt", "x:members")
    assert view.ex_post_metadata == ["mkt:x:members"]
    assert view.table_role("mkt:x", "members") == "observations"
    assert view.table_role("mkt", "x:members") == "system_knowledge"
    f = PanelDesign({"fwd": (1, 5)}, universe="members", universe_source="mkt:x").rows(
        view, filings(), {}, TR
    )
    assert f.meta["universe_role"] == "observations"
    assert sorted(f.dropped_ids["not_in_universe"]) == ["B_aug", "C_may"]  # C's backfill not used in May
