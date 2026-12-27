"""A price file that stops for a whole class ([prices_stop]) and sparse prints ([sparse_prints])."""

from __future__ import annotations

import re
from datetime import date, timedelta

import pytest

from backtest_world import World, close_at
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


# --- staggered stops, renames, per-name spacing, forward-filled ends, per-class shares, lags -----------------

S = date(2024, 6, 14)


def after(d: date, k: int) -> date:
    days = CAL.sessions_in_range(START - timedelta(days=30), END)
    return days[days.index(d) + k]


def custom(
    n: int, skip, price=lambda e, i, d: 100.0 + 0.01 * i, known=lambda e, d: None, start=START, end=END
):
    names = tuple(f"E{i:03d}" for i in range(n))
    w = World(names, start=start, end=end)
    days = CAL.sessions_in_range(START - timedelta(days=30), END)
    for e in names:
        for i, d in enumerate(days):
            if not skip(int(e[1:]), d):
                w.price(e, d, price(e, i, d), known=known(e, d))
    return w


def disclosures(r):
    return {d.code: d for d in r.disclosures}


@pytest.mark.slow
@pytest.mark.parametrize(
    ("shares", "refused"), [((30, 30, 30), True), ((45, 44), False), ((34, 33, 33), True)]
)
def test_a_staggered_stop_is_measured_over_a_window(shares, refused, tmp_path):
    def skip(i, d):
        acc = 0
        for j, s in enumerate(shares):
            acc += s
            if i < acc:
                return d > after(S, j)
        return False

    w = custom(100, skip)
    if refused:
        with pytest.raises(QuantLabError, match=r"^\[prices_stop\]") as e:
            run_backtest(sheet(w), w.catalog(), options=RunOptions(lookahead=False, ledger=tmp_path / "l"))
        assert f"{sum(shares)} of 100" in str(e.value)
        assert not (tmp_path / "l" / "entries.jsonl").exists()
    else:
        assert run_quiet(w).counters["delistings"] == sum(shares)


def test_renamed_ids_with_backfilled_history_are_a_stop():
    """Every id stops on S; the same names come back under new ids, their history backfilled after S."""
    w = custom(20, lambda i, d: d > S)
    days = CAL.sessions_in_range(START - timedelta(days=30), END)
    for j in range(20):
        for i, d in enumerate(days):
            w.price(f"N{j:03d}", d, 100.0 + 0.01 * i, known=close_at(max(d, after(S, 3))))
    w.entities = (*w.entities, *(f"N{j:03d}" for j in range(20)))
    with pytest.raises(QuantLabError, match=r"^\[prices_stop\].*20 of 20"):
        run_quiet(w)


def test_names_that_stop_together_are_disclosed():
    r = run_quiet(custom(30, lambda i, d: i < 5 and d > S))
    d = disclosures(r)["names_stopped_together"]
    assert d.count == 1 and "5 names" in d.message and str(S) in d.message


def _monthly(d: date) -> bool:
    days = CAL.sessions_in_range(START - timedelta(days=30), END)
    i = days.index(d)
    return i == 0 or d.month != days[i - 1].month


@pytest.mark.parametrize(("monthly", "refused"), [(15, False), (18, True)])
def test_sparse_prints_are_measured_per_name(monthly, refused):
    w = custom(20, lambda i, d: i < monthly and not _monthly(d))
    if refused:
        with pytest.raises(QuantLabError, match=r"^\[sparse_prints\].*18 of 20.*E000") as e:
            run_quiet(w)
        assert "at least 2" in str(e.value)  # the longest spacing (23), not the median
    else:
        d = disclosures(run_quiet(w, prices_stop_share=None))["sparse_names"]
        assert d.count == 15


def test_a_staggered_end_and_a_late_listing_divide_like_the_run():
    end = date(2024, 12, 13)
    w = custom(20, lambda i, d: d > (end if i < 10 else after(end, -2)))
    with pytest.raises(QuantLabError, match=r"^\[prices_stop\].*20 of 20"):
        run_quiet(w)
    w = custom(11, lambda i, d: (i < 10 and d > end) or (i == 10 and d < after(end, 2)))
    with pytest.raises(QuantLabError, match=r"^\[prices_stop\].*10 of 10"):  # the new listing is not live yet
        run_quiet(w)


@pytest.mark.parametrize("back", [7, 20])
def test_data_that_ends_before_the_period_is_refused(back):
    days = CAL.sessions_in_range(START - timedelta(days=60), END)
    last = days[days.index(CAL.sessions_in_range(START, END)[0]) - back]
    w = World(tuple(f"E{i:02d}" for i in range(10)), start=START, end=END)
    for e in w.entities:
        for i, d in enumerate(days):
            if d <= last:
                w.price(e, d, 100.0 + i)
    with pytest.raises(QuantLabError, match=r"^\[prices_stop\].*no name"):
        run_quiet(w)


def test_a_class_listing_later_in_the_period_is_not_refused():
    w = custom(10, lambda i, d: d < date(2024, 6, 3))
    assert run_quiet(w).counters.get("delistings", 0) == 0


def test_forward_filled_prices_at_the_end_are_disclosed():
    days = CAL.sessions_in_range(START - timedelta(days=30), END)
    si = days.index(S)
    w = custom(20, lambda i, d: False, price=lambda e, i, d: 100.0 * 1.001 ** min(i, si))
    assert disclosures(run_quiet(w))["constant_prints_at_end"].count == 20  # disclosed, never refused
    w = custom(20, lambda i, d: False,
               price=lambda e, i, d: 100.0 * 1.001 ** (min(i, si) if int(e[1:]) < 3 else i))  # fmt: skip
    d = disclosures(run_quiet(w))["constant_prints_at_end"]
    assert d.count == 3


def test_the_share_is_settable_per_class():
    w = world_n(20, data_end=date(2024, 12, 13))
    names = list(w.entities)
    kinds = {
        "a": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "entities": names[:10],
              "prices_stop_share": "off"},
        "b": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "entities": names[10:]},
    }  # fmt: skip
    for d in CAL.sessions_in_range(date(2024, 12, 16), END):
        for e in names[10:]:
            w.price(e, d, 100.0)
    s = w.sheet(kinds=kinds, signal={"model": {"name": "constant", "version": "1", "params": {}}},
                portfolio={"score": {}, "long_only": True}, evaluation={"lookahead_check": "off"})  # fmt: skip
    r = run_backtest(s, w.catalog(), options=RunOptions(lookahead=False, statistic=False))
    assert r.counters["delistings"] == 10
    kinds["a"]["prices_stop_share"] = 0.95
    s = w.sheet(kinds=kinds, signal={"model": {"name": "constant", "version": "1", "params": {}}},
                portfolio={"score": {}, "long_only": True}, evaluation={"lookahead_check": "off"})  # fmt: skip
    with pytest.raises(QuantLabError, match=r"^\[prices_stop\] class 'a'.*0.95"):
        run_backtest(s, w.catalog(), options=RunOptions(lookahead=False, statistic=False))


def test_weekly_prints_published_late_are_refused_before_the_ledger(tmp_path):
    """Wednesday NAVs known two sessions later: at a Thursday close five sessions lie past the newest known
    print, so every name goes stale at once; the scan replays publication and refuses before the ledger."""
    w = custom(10, lambda i, d: d.weekday() != 2, known=lambda e, d: close_at(after(d, 2)))
    with pytest.raises(QuantLabError, match=r"^\[prices_stop\].*published") as e:
        run_backtest(sheet(w), w.catalog(), options=RunOptions(lookahead=False, ledger=tmp_path / "l"))
    assert "10 of 10" in str(e.value)
    assert not (tmp_path / "l" / "entries.jsonl").exists()


def test_the_first_close_reads_the_session_before_it_on_any_calendar():
    """XSHG is closed from 24 January to 2 February 2020: the session before 3 February is 23 January."""
    cal = TradingCalendar("XSHG")
    days = cal.sessions_in_range(date(2019, 12, 2), date(2020, 3, 31))
    w = World(("A", "B"), start=date(2020, 2, 3), end=date(2020, 3, 31))
    for e in ("A", "B"):
        for i, d in enumerate(days):
            w.price(e, d, 100.0 + i)
    s = w.sheet(kinds={"stock": {"kind": "price", "source": "mkt", "currency": "CNY", "close": "close"}},
                signal={"model": {"name": "constant", "version": "1", "params": {}}},
                portfolio={"score": {}, "long_only": True}, schedule={"weekly": "tue", "calendar": "XSHG"},
                evaluation={"lookahead_check": "off"})  # fmt: skip
    assert run_backtest(s, w.catalog(), options=RunOptions(lookahead=False, statistic=False))


# --- renames with no gap, the window's width -----------------------------------------------------------------


def _rename(new_from, known=None, n_new=10):
    """10 ids E000.. stop on S; ``n_new`` new ids N0.. print from ``new_from`` (``known``: their rows' known_at)."""
    days = CAL.sessions_in_range(START - timedelta(days=30), END)
    w = custom(10, lambda i, d: d > S)
    for j in range(n_new):
        for i, d in enumerate(days):
            if d >= new_from:
                w.price(f"N{j}", d, 100.0 + 0.01 * i, known=known(d) if known else None)
    w.entities = (*w.entities, *(f"N{j}" for j in range(n_new)))
    return w


@pytest.mark.parametrize("case", ["no_gap", "no_gap_backfilled", "nine_of_ten"])
def test_a_rename_with_no_gap_is_a_stop(case):
    nxt = after(S, 1)
    if case == "no_gap":
        w = _rename(nxt)
    elif case == "no_gap_backfilled":
        w = _rename(START - timedelta(days=30), known=lambda d: max(close_at(d), close_at(nxt)))
    else:
        w = _rename(nxt, n_new=9)
        days = CAL.sessions_in_range(START - timedelta(days=30), END)
        w.rows = [r for r in w.rows if not (r["entity"] == "E009" and r["valid_date"] > S)]
        for i, d in enumerate(days):
            if d > S:
                w.price("E009", d, 100.0 + 0.01 * i)
    with pytest.raises(QuantLabError, match=r"^\[prices_stop\]"):
        run_quiet(w)


def test_a_five_session_closure_passes_with_the_wider_window():
    w = custom(10, lambda i, d: date(2024, 9, 10) < d < date(2024, 9, 18))
    assert run_quiet(w)


@pytest.mark.slow
def test_the_off_spec_bounds_are_sheet_fields():
    w = custom(30, lambda i, d: i < 2 and d > S)
    assert "names_stopped_together" not in disclosures(run_quiet(w))
    assert disclosures(run_quiet(w, names_stopped_together=2))["names_stopped_together"].count == 1
    m = custom(20, lambda i, d: i < 15 and not _monthly(d))
    with pytest.raises(QuantLabError, match=r"^\[sparse_prints\]"):
        run_quiet(m, prices_stop_share=None, sparse_share=0.7)
    assert disclosures(run_quiet(m, prices_stop_share=None))["sparse_names"].count == 15


@pytest.mark.parametrize("case", ["known_all_along", "one_session_overlap"])
def test_a_rename_whose_new_ids_lived_before_the_stop_is_disclosed_not_refused(case):
    """The new ids were live at the window's start: half the class stops, as a real wave of delistings would;
    the run is not refused, the names stopping together are disclosed (a documented limit)."""
    start = START - timedelta(days=30) if case == "known_all_along" else after(S, -1)
    r = run_quiet(_rename(start), prices_stop_share=0.9)
    assert disclosures(r)["names_stopped_together"].count >= 1


def test_monthly_then_daily_data_points_at_the_print_spacing():
    w = custom(20, lambda i, d: d < date(2024, 7, 1) and not _monthly(d))
    with pytest.raises(QuantLabError, match=r"print sparsely for part of the period") as e:
        run_quiet(w)
    assert re.search(r"end the period before \d{4}-\d{2}-\d{2}", str(e.value))


def test_an_unquoted_off_in_yaml_turns_the_class_stop_off(tmp_path):
    import yaml

    from quant_lab.backtest.sheet import load_sheet

    d = sheet(world_n(3)).model_dump(mode="json", by_alias=True)
    text = yaml.safe_dump(d, sort_keys=False).replace(
        "close: close\n", "close: close\n    prices_stop_share: off\n", 1
    )
    p = tmp_path / "s.yaml"
    p.write_text(text, encoding="utf-8")
    assert load_sheet(p).instruments["stock"].prices_stop_share == "off"


def test_the_stop_fix_names_the_stale_sessions_that_keep_the_names_live_first():
    """Weekly prints published two sessions late: every name goes stale at a Thursday close and prints again; the
    fix offered first is the stale_sessions that keeps them live."""
    w = custom(10, lambda i, d: d.weekday() != 2, known=lambda e, d: close_at(after(d, 2)))
    with pytest.raises(
        QuantLabError, match=r"^\[prices_stop\].*: raise universe\.delisting\.stale_sessions to (\d+)"
    ) as e:
        run_quiet(w)
    n = int(re.search(r"stale_sessions to (\d+)", str(e.value)).group(1))
    assert run_quiet(w, stale_sessions=n, reuse_after_sessions=n + 2).counters.get("delistings", 0) == 0
    v = validate_sheet(sheet(w).model_dump(mode="json", by_alias=True), catalog=w.catalog())
    p = next(p for p in v.errors if p.code == "prices_stop")
    assert p.fix.startswith(f"raise universe.delisting.stale_sessions to {n}")


def test_the_sparse_advice_adds_the_publication_lag():
    w = custom(10, lambda i, d: not _monthly(d), known=lambda e, d: close_at(after(d, 3)))
    with pytest.raises(QuantLabError, match=r"^\[sparse_prints\].*plus the publication lag 3") as e:
        run_quiet(w)
    n = int(re.search(r"stale_sessions to at least (\d+)", str(e.value)).group(1))
    assert run_quiet(w, stale_sessions=n, reuse_after_sessions=n + 2).counters.get("delistings", 0) == 0


def test_validate_places_a_resumed_outage_at_stale_sessions():
    """Names that printed again: the first fix is to raise stale_sessions, so validate points there."""
    w = world_n(20, gap={f"E{i:02d}": (date(2024, 6, 3), 8) for i in range(20)})
    v = validate_sheet(sheet(w).model_dump(mode="json", by_alias=True), catalog=w.catalog())
    hit = [p for p in v.errors if p.code == "prices_stop"]
    assert hit and hit[0].path == "universe.delisting.stale_sessions"
    assert hit[0].fix.startswith("raise universe.delisting.stale_sessions to")
