"""The sheet block and the policy of exits by reason (no run)."""

from __future__ import annotations

from datetime import date

import pytest

from backtest_world import MemSeries, sheet_dict
from quant_lab.backtest.exits import EXIT_CASES, ExitTable, exit_table
from quant_lab.backtest.jobs import sheet_document
from quant_lab.backtest.sheet import (
    SheetError,
    booking_hash,
    load_sheet,
    parse_sheet,
    sheet_hash,
    variant_hash,
)
from quant_lab.backtest.universe import DelistingPolicy
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.sources.base import ExitRow
from quant_lab.sources.registry import Catalog

CAL = TradingCalendar("XNYS")
S = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 6, 28))
# the example sheets' hashes (sheet, booking, variant) before the block existed (0b08185)
BEFORE = {
    "price_momentum/strategy.yaml": (
        "c53e5442ff89a8024390ad65164b1533f7f55c6954617369cbfc92bc63419003",
        "32ee6a98c4c89d54f3d3aedd27ce9f0625975c00f2d22d6b3e9a5957b507252c",
        "428f2b62b5c0f096dc754ce037e09b1c9b1d84e18d08a94cc7c138fb2ebe49f8",
    ),
    "text_novelty/strategy.yaml": (
        "2d1c797772d28d9cc853dcdbae1975e5dfa108d7ceddb4a9c1f92c3460ea980a",
        "98cd21d80bb752ebd7fe1da652a2edaecc1fe3ae92ef5edf6b28d8d7c1f7467b",
        "84ff7e0fbab251cc002ec1c70f40f790dd6a8920f4c6ac3a66b58c211138d53b",
    ),
}


def row(entity="A", day=S[50], reason="takeover", ret=0.02, basis="measured"):
    return ExitRow(entity, day, reason, ret, basis, "test")


def policy(*rows, match=5, **kw):
    kw = {"takeover_long": -0.01, "takeover_short": 0.05} | kw
    return DelistingPolicy(5, -0.30, 0.0, table=ExitTable(rows, CAL, match), **kw)


def with_exits(**exits):
    d = sheet_dict()
    d["sources"]["exits"] = {"kind": "files", "name": "exits", "config": {"path": "e.csv"}}
    d["universe"]["delisting"] = {"exits": {"source": "exits", **exits}}
    return d


@pytest.mark.parametrize("name", sorted(BEFORE))
def test_a_sheet_without_a_table_keeps_its_hashes(name):
    from pathlib import Path

    s = load_sheet(Path(__file__).resolve().parents[2] / "examples" / name)
    assert (sheet_hash(s), booking_hash(s), variant_hash(s)) == BEFORE[name]


def test_null_is_left_out_and_a_block_is_another_variant():
    d = sheet_dict()
    base = parse_sheet(d)
    d["universe"]["delisting"] = {"exits": None}
    null, on = parse_sheet(d), parse_sheet(with_exits())
    for h in (sheet_hash, booking_hash, variant_hash):
        assert h(null) == h(base) != h(on)
        assert h(on) != h(parse_sheet(with_exits(match_sessions=3)))
    doc = sheet_document(on)
    assert sheet_hash(parse_sheet(doc)) == sheet_hash(on)
    e = on.universe.delisting.exits
    assert (e.match_sessions, e.takeover_return.long, e.takeover_return.short) == (5, 0.0, 0.0)


def problems(d):
    with pytest.raises(SheetError) as e:
        parse_sheet(d)
    return {(p.path, p.code) for p in e.value.problems}


def test_cross_checks():
    at = "universe.delisting.exits"
    d = with_exits()
    del d["sources"]["exits"]
    assert (f"{at}.source", "unknown_source") in problems(d)
    d["seed"] = "x"  # the schema fails too: the reference is still reported
    assert (f"{at}.source", "unknown_source") in problems(d)
    assert (f"{at}.match_sessions", "match_beyond_stale") in problems(with_exits(match_sessions=6))


@pytest.mark.parametrize(
    ("r", "long", "short", "case"),
    [
        (row(ret=0.2), 0.2, 0.2, "takeover_measured"),
        (row(reason="failure", ret=-1.0), -1.0, -1.0, "failure_measured"),
        (row(basis="assumed"), -0.01, 0.05, "takeover_assumed"),
        (row(ret=None, basis="assumed"), -0.01, 0.05, "takeover_assumed"),
        (row(reason="failure", ret=-0.55, basis="assumed"), -0.30, 0.0, "failure_assumed"),
        (row(reason="move", ret=None, basis="assumed"), 0.0, 0.0, "move"),
        (row(reason="unknown", ret=None, basis="assumed"), -0.30, 0.0, "unknown"),
        (row(entity="B"), -0.30, 0.0, "no_row"),
    ],
)
def test_what_each_case_books(r, long, short, case):
    p = policy(r)
    for value, want in ((3.0, long), (-3.0, short)):
        x = p.exit_for("A", S[50], value)
        assert (x.ret, x.case, x.day_differs) == (want, case, False)
        assert x.case in EXIT_CASES and (x.row is None) == (case == "no_row")


@pytest.mark.parametrize("off", [-6, -5, -1, 0, 1, 5, 6])
@pytest.mark.parametrize(("reason", "assumed"), [("takeover", -0.01), ("failure", -0.30)])
def test_the_reason_has_a_tolerance_and_the_return_has_none(off, reason, assumed):
    x = policy(row(reason=reason, ret=-0.9)).exit_for("A", S[50 + off], 1.0)
    if abs(off) > 5:
        assert (x.ret, x.case) == (-0.30, "no_row")
    elif off:
        assert (x.ret, x.case, x.day_differs) == (assumed, f"{reason}_assumed", True)
    else:
        assert (x.ret, x.case, x.day_differs) == (-0.9, f"{reason}_measured", False)


def test_without_a_table_the_single_value():
    p = DelistingPolicy(5, -0.30, 0.0)
    assert [p.exit_for("A", S[3], v).ret for v in (1.0, -1.0)] == [-0.30, 0.0]


def test_each_life_of_a_reused_id_takes_its_own_row():
    p = policy(row(day=S[20], ret=0.1), row(day=S[90], reason="failure", ret=-0.8))
    assert p.exit_for("A", S[20], 1.0).ret == 0.1 and p.exit_for("A", S[90], 1.0).ret == -0.8
    only_first = policy(row(day=S[20], ret=0.1))
    assert only_first.exit_for("A", S[90], 1.0).case == "no_row"


def test_rows_one_exit_could_both_match_are_refused():
    ExitTable([row(day=S[20]), row(day=S[31])], CAL, 5)
    with pytest.raises(QuantLabError, match="exit_rows_too_close"):
        ExitTable([row(day=S[20]), row(day=S[30])], CAL, 5)
    ExitTable([row(day=S[20]), row(entity="B", day=S[20])], CAL, 5)  # two shares


def test_a_weekend_day_is_the_friday_before():
    sat = date(2024, 3, 16)
    x = policy(row(day=sat, ret=0.03)).exit_for("A", date(2024, 3, 15), 1.0)
    assert (x.ret, x.case) == (0.03, "takeover_measured")


def test_rows_outside_the_calendar_are_left_out():
    t = ExitTable([row(day=date(1900, 1, 2)), row(day=date(2199, 1, 2))], CAL, 5)
    assert len(t) == 0 and t.match("A", S[0]) is None


def test_a_source_of_another_kind_is_refused():
    s = parse_sheet(with_exits())
    with pytest.raises(QuantLabError, match="not_an_exit_table"):
        exit_table(s, Catalog({"exits": MemSeries([])}))
    assert exit_table(parse_sheet(sheet_dict()), Catalog({})) is None
