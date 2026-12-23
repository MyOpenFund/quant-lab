"""A price file that stops for a whole class ([prices_stop]) and sparse prints ([sparse_prints])."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from backtest_world import World
from quant_lab.backtest import validate_sheet
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar

CAL = TradingCalendar("XNYS")
START = date(2024, 1, 2)
END = date(2024, 12, 31)


def world_n(n, *, period_end=END, data_end=None, gap=None, stop=None, prints="daily", start=START):
    """``n`` names E00.. priced every session (``prints="monthly"``: the first session of each month) from
    ``start`` to ``data_end`` (default ``period_end``); ``gap``: {name: (from, k)} skips k sessions from ``from``;
    ``stop``: {name: last session}."""
    names = tuple(f"E{i:02d}" for i in range(n))
    w = World(names, start=start, end=period_end)
    last = data_end or period_end
    days = CAL.sessions_in_range(start - timedelta(days=30), last)
    if prints == "monthly":
        days = [d for i, d in enumerate(days) if i == 0 or d.month != days[i - 1].month]
    for e in names:
        skip: set[date] = set()
        if gap and e in gap:
            lo, k = gap[e]
            skip = set([d for d in days if d >= lo][:k])
        for i, d in enumerate(days):
            if d in skip or (stop and e in stop and d > stop[e]):
                continue
            w.price(e, d, 100.0 + 0.01 * i)
    return w


def sheet(w: World, **delisting):
    return w.sheet(
        kinds={"stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close"}},
        signal={"model": {"name": "constant", "version": "1", "params": {}}},
        portfolio={"score": {}, "long_only": True},
        schedule={"weekly": "tue"},
        evaluation={"lookahead_check": "off"},
        **(
            {"universe": {"static": {"entities": list(w.entities)}, "delisting": delisting}}
            if delisting
            else {}
        ),
    )


def run_quiet(w: World, **delisting):
    return run_backtest(
        sheet(w, **delisting), w.catalog(), options=RunOptions(lookahead=False, statistic=False)
    )


def test_a_file_that_ends_early_is_refused_before_the_ledger(tmp_path):
    w = world_n(20, data_end=date(2024, 12, 13))
    with pytest.raises(QuantLabError, match=r"^\[prices_stop\].*20 of 20.*2024-12-13.*another calendar") as e:
        run_backtest(sheet(w), w.catalog(), options=RunOptions(lookahead=False, ledger=tmp_path / "l"))
    assert "stale_sessions" in str(e.value) and "prices_stop_share: null" in str(e.value)
    assert not (tmp_path / "l" / "entries.jsonl").exists()


@pytest.mark.parametrize(("k", "refused"), [(27, True), (26, False)])
def test_share_boundary_on_30_names(k, refused):
    w = world_n(30, gap={f"E{i:02d}": (date(2024, 6, 14), 10) for i in range(k)})
    if refused:
        with pytest.raises(QuantLabError, match=r"^\[prices_stop\].*27 of 30"):
            run_quiet(w)
    else:
        assert run_quiet(w).counters["delistings"] == k


def test_a_one_name_class_is_refused_and_off_books_the_delisting():
    w = world_n(1, data_end=date(2024, 11, 29))
    with pytest.raises(QuantLabError, match=r"^\[prices_stop\].*1 of 1"):
        run_quiet(w)
    assert run_quiet(w, prices_stop_share=None).counters["delistings"] == 1


def test_an_outage_that_resumes_is_refused_by_the_run():
    with pytest.raises(QuantLabError, match=r"^\[prices_stop\].*20 of 20"):
        run_quiet(world_n(20, gap={f"E{i:02d}": (date(2024, 6, 3), 8) for i in range(20)}))


def test_monthly_prints_are_sparse_prints(tmp_path):
    w = world_n(10, prints="monthly")
    with pytest.raises(
        QuantLabError, match=r"^\[sparse_prints\].*every (19|2[0-3]) sessions.*stale_sessions"
    ) as e:
        run_backtest(sheet(w), w.catalog(), options=RunOptions(lookahead=False, ledger=tmp_path / "l"))
    assert "reuse_after_sessions" in str(e.value)
    assert not (tmp_path / "l" / "entries.jsonl").exists()
    ok = run_quiet(w, stale_sessions=25, reuse_after_sessions=80)
    assert ok.counters.get("delistings", 0) == 0


def test_names_already_stale_are_not_live():
    """Coverage below 1: 5 of 20 stop in March (delisted then), the 15 others at the data's end."""
    w = world_n(20, stop={f"E{i:02d}": date(2024, 3, 1) for i in range(5)}, data_end=date(2024, 12, 13))
    with pytest.raises(QuantLabError, match=r"^\[prices_stop\].*15 of 15"):
        run_quiet(w)


def test_validate_divides_by_live_names_like_the_run():
    w = world_n(20, stop={f"E{i:02d}": date(2024, 3, 1) for i in range(5)}, data_end=date(2024, 12, 13))
    d = sheet(w).model_dump(mode="json", by_alias=True)
    v = validate_sheet(d, catalog=w.catalog())
    hit = [p for p in v.errors if p.code == "prices_stop"]
    assert hit and hit[0].path == "period.end" and "15 of 15" in hit[0].message


def test_validate_reports_sparse_prints():
    w = world_n(10, prints="monthly")
    v = validate_sheet(sheet(w).model_dump(mode="json", by_alias=True), catalog=w.catalog())
    assert ("universe.delisting.stale_sessions", "sparse_prints") in {(p.path, p.code) for p in v.errors}


def test_data_ending_within_stale_sessions_is_not_refused():
    assert run_quiet(world_n(20, data_end=date(2024, 12, 23)))


def test_off_switch_books_the_stop_as_delistings():
    r = run_quiet(world_n(20, data_end=date(2024, 12, 13)), prices_stop_share=None)
    assert r.counters["delistings"] == 20


def test_a_mixed_class_counts_each_class_apart():
    """Two classes: the one whose file ends is refused, named in the message."""
    w = world_n(20, data_end=date(2024, 12, 13))
    names = list(w.entities)
    kinds = {
        "a": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "entities": names[:10]},
        "b": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "entities": names[10:]},
    }
    for d in CAL.sessions_in_range(date(2024, 12, 16), END):
        for e in names[10:]:
            w.price(e, d, 100.0)
    s = w.sheet(
        kinds=kinds,
        signal={"model": {"name": "constant", "version": "1", "params": {}}},
        portfolio={"score": {}, "long_only": True},
        evaluation={"lookahead_check": "off"},
    )
    with pytest.raises(QuantLabError, match=r"^\[prices_stop\] class 'a': 10 of 10"):
        run_backtest(s, w.catalog(), options=RunOptions(lookahead=False, statistic=False))
