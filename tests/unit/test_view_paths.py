"""Vectorised and incremental series paths of PointInTimeView."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from backtest_world import MemSeries, close_at, row
from fixtures import T0, fixture
from quant_lab.data.series import SeriesFrame
from quant_lab.errors import QuantLabError
from quant_lab.pit.invariance import results_equal
from quant_lab.pit.view import PointInTimeView
from quant_lab.sources.files import FileSeries
from quant_lab.sources.registry import Catalog

SK = {"catalogue": "universe definition"}
CAT = Catalog({"m": FileSeries(fixture("mixed.parquet"), system_knowledge=SK)})
LAST = datetime(2030, 1, 1, tzinfo=UTC)


def _series_reference(cat: Catalog, t: datetime, source: str, sid: str) -> SeriesFrame:
    """The reference algorithm: a per-row mask on known_at, then a full normalisation."""
    frame = cat.get(source).series(sid)
    df = frame.df
    kept = df.loc[[k <= t for k in df["known_at"]]].reset_index(drop=True)
    return SeriesFrame.from_frame(kept, meta=frame.meta)


def _world() -> Catalog:
    d1, d2, d3 = date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)
    rows = [
        row("x", "A", d1, 10.0),
        row("x", "B", d1, 20.0),
        row("x", "A", d2, 11.0),
        row("x", "A", d1, 10.5, known=close_at(d3)),  # a correction of d1 known at d3's close
        row("x", "B", d3, 21.0),
        row("x", "C", d3, 5.0, known=close_at(d3) + timedelta(days=30)),  # a late entity
    ]
    return Catalog({"m": MemSeries(rows, system_knowledge={"catalogue": "universe"})})


def test_series_matches_the_reference_algorithm():
    for t in (T0, T0 - timedelta(days=1), T0 - timedelta(days=120), LAST):
        got = PointInTimeView(CAT, t).series("m", "level")
        assert results_equal(got, _series_reference(CAT, t, "m", "level")), t


def test_series_since_window_and_order():
    cat = _world()
    view = PointInTimeView(cat, LAST)
    after = close_at(date(2024, 1, 2))
    df = view.series_since("m", "x", after).df
    assert (df.known_at > after).all() and (df.known_at <= view.as_of).all()
    keys = list(zip(df.known_at, df.valid_date, df.entity, strict=True))
    assert keys == sorted(keys) and len(df) == 4
    assert len(view.series_since("m", "x", None).df) == 6
    rec = view.access_log[-1]
    assert rec.method == "series_since" and rec.args == ("m", "x", None) and rec.n_items == 6


def test_rows_since_keeps_each_name_as_the_table_has_it():
    """numpy's fixed-width strings drop a trailing NUL: two names that differ by one stay two."""
    names = ["A", "A\0", "B\0", "A"]
    days = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 3), date(2024, 1, 4)]
    cat = Catalog(
        {"m": MemSeries([row("x", e, d, i) for i, (e, d) in enumerate(zip(names, days, strict=True))])}
    )
    view = PointInTimeView(cat, LAST)
    df = view.series_since("m", "x", None).df
    got = view.rows_since("m", "x", None)
    assert [r[0] for r in got] == list(df["entity"]) == names and all(type(r[0]) is str for r in got)


def test_series_since_refuses_system_knowledge():
    view = PointInTimeView(_world(), LAST)
    with pytest.raises(QuantLabError, match="system_knowledge_stream"):
        view.series_since("m", "catalogue", None)


def test_panel_latest_version_per_cell():
    cat = _world()
    t = close_at(date(2024, 1, 4))
    p = PointInTimeView(cat, t).panel("m", "x")
    assert list(p.columns) == ["A", "B"] and list(p.index) == [
        date(2024, 1, 2),
        date(2024, 1, 3),
        date(2024, 1, 4),
    ]
    assert p.loc[date(2024, 1, 2), "A"] == 10.5 and np.isnan(p.loc[date(2024, 1, 3), "B"])
    earlier = PointInTimeView(cat, close_at(date(2024, 1, 3))).panel("m", "x")
    assert earlier.loc[date(2024, 1, 2), "A"] == 10.0


def test_panel_filters():
    p = PointInTimeView(_world(), LAST).panel("m", "x", entities=["B"], start=date(2024, 1, 3))
    assert list(p.columns) == ["B"] and list(p.index) == [date(2024, 1, 4)]


def test_panel_logs_access():
    view = PointInTimeView(_world(), close_at(date(2024, 1, 4)))
    view.panel("m", "x")
    rec = view.access_log[-1]
    assert rec.method == "panel" and rec.n_items == 4 and rec.max_known_at == close_at(date(2024, 1, 4))


def test_panel_incremental_state_survives_backward_instants():
    cat = _world()
    root = PointInTimeView(cat, LAST)
    for t in (LAST, close_at(date(2024, 1, 2)), close_at(date(2024, 1, 4)), LAST):
        a = root.at(t).panel("m", "x")
        b = PointInTimeView(cat, t).panel("m", "x")
        assert results_equal(a, b), t


def test_tracked_view_collects_child_reads():
    root = PointInTimeView(_world(), LAST)
    t = close_at(date(2024, 1, 4))
    d = root.at(t, track=True)
    d.at(t - timedelta(days=1)).series("m", "x")
    d.panel("m", "x")
    assert [r.method for r in d.tree_access_log] == ["series", "panel"]
    assert root.access_log == [] and root.tree_access_log == []


def test_panel_never_shows_a_future_entity_or_date():
    t = T0 - timedelta(days=60)
    visible = {d for d in CAT.truncated(t).get("m").series("level").df["valid_date"]}
    p = PointInTimeView(CAT.with_future_rows(t, 3), t).panel("m", "level")
    assert "future_entity" not in p.columns and set(p.index) <= visible


def test_normalize_fast_path_equals_object_path():
    base = [row("x", "A", date(2024, 1, 2), 1.0), row("x", "B", date(2024, 1, 3), 2.0)]
    objects = pd.DataFrame(base)
    aware64 = objects.copy()
    for c in ("observed_at", "known_at"):
        aware64[c] = pd.to_datetime(aware64[c], utc=True).dt.tz_convert("America/New_York")
    aware64["valid_date"] = pd.to_datetime(aware64["valid_date"])
    assert results_equal(SeriesFrame.from_frame(aware64).df, SeriesFrame.from_frame(objects).df)


def test_normalize_refuses_naive_datetime64():
    df = pd.DataFrame([row("x", "A", date(2024, 1, 2), 1.0)])
    df["known_at"] = pd.to_datetime(df["known_at"], utc=True).dt.tz_localize(None)
    with pytest.raises(QuantLabError, match="naive_datetime"):
        SeriesFrame.from_frame(df)


# ---------------------------------------------------------------- edge cases


def test_panel_keeps_a_cell_withdrawn_to_nan():
    d1, d3 = date(2024, 1, 2), date(2024, 1, 4)
    rows = [
        row("x", "A", d1, 10.0),
        row("x", "A", d1, float("nan"), known=close_at(d3)),
        row("x", "B", d1, 1.0),
    ]
    view = PointInTimeView(Catalog({"m": MemSeries(rows)}), close_at(d3))
    p = view.panel("m", "x")
    assert "A" in p.columns and np.isnan(p.loc[d1, "A"])
    assert view.access_log[-1].max_known_at == close_at(d3)


def test_extreme_instants_do_not_overflow():
    view = PointInTimeView(_world(), datetime(9000, 1, 1, tzinfo=UTC))
    assert (
        len(view.series("m", "x").df) == 6
        and len(view.series_since("m", "x", datetime(1500, 1, 1, tzinfo=UTC)).df) == 6
    )
    assert len(PointInTimeView(_world(), datetime(1500, 1, 1, tzinfo=UTC)).panel("m", "x").columns) == 0


def test_series_since_keeps_rows_known_exactly_at_as_of():
    t = close_at(date(2024, 1, 4))
    df = PointInTimeView(_world(), t).series_since("m", "x", close_at(date(2024, 1, 3))).df
    assert (
        len(df) == 2 and (df.known_at == t).all()
    )  # the d1 correction and B on d3, both known at d3's close


@pytest.mark.parametrize("call", ["series_since", "panel"])
def test_fast_paths_recheck_after_filtering(monkeypatch, call):
    from quant_lab.errors import LookAheadError
    from quant_lab.pit._series_index import SeriesIndex

    t = close_at(date(2024, 1, 3))
    if call == "series_since":
        monkeypatch.setattr(SeriesIndex, "since", lambda self, a, b: self.df.reset_index(drop=True))
        with pytest.raises(LookAheadError):
            PointInTimeView(_world(), t).series_since("m", "x", None)
    else:
        import numpy as _np

        monkeypatch.setattr(_np, "searchsorted", lambda a, v, side="left": len(a))
        with pytest.raises(LookAheadError):
            PointInTimeView(_world(), t).panel("m", "x")


def test_truncated_catalog_keeps_its_series_index():
    cat = _world().truncated(close_at(date(2024, 1, 4)))
    src = cat.get("m")
    assert src.series("x") is src.series("x")
