"""What a run says of its exits, and that no decision reads the table."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from backtest_world import close_at
from exits_world import BOOKED, CAL, DAYS, LAST, catalog, market, row, run, sheet, write_sheet
from quant_lab.backtest import engine
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.backtest.exits import EXIT_CASES, EXIT_GUESSES
from quant_lab.backtest.jobs import read_status
from quant_lab.backtest.models import ModelInfo, Prediction, model
from quant_lab.backtest.result import load_strategy_result
from quant_lab.backtest.sheet import build_sheet_catalog, load_sheet
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.report import render_backtest_report

NAMES = ("A", "B", "C", "D", "E", "F")
LONG = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 8, 30))
WIDE = {"universe": {"static": {"entities": list(NAMES)}, "delisting": {"prices_stop_share": None}}}
TOP = RunOptions(ledger=False)


class _NoParams(__import__("pydantic").BaseModel):
    pass


def codes(res) -> dict:
    return {d.code: d for d in res.disclosures}


def wide_world():
    return market(gone=dict.fromkeys(NAMES[1:], lambda i: i > 20), names=NAMES)


ROWS = (
    row("B", ret=0.06),
    row("C", reason="failure", ret=-0.9, basis="assumed"),
    row("D", reason="move", ret=0.0),
    row("E", day=DAYS[18], ret=0.9),
)  # and F has no row


# --- the result -----------------------------------------------------------------------------------------------


def test_the_result_counts_each_case_and_shows_the_single_value():
    res = run(wide_world(), *ROWS, options=TOP, exits={"takeover_return": {"long": -0.02}}, **WIDE)
    b = res.result.exits
    want = dict.fromkeys(EXIT_CASES, 0) | {
        "takeover_measured": 1, "failure_assumed": 1, "move": 1, "takeover_assumed": 1, "no_row": 1,
    }  # fmt: skip
    assert b["by_case"] == want and b["booked"] == 5 and b["guesses"] == 3 and b["reversed"] == 0
    assert b["guesses"] == sum(b["by_case"][c] for c in EXIT_GUESSES)
    assert {x["entity"]: x["return"] for x in b["names"]} == {
        "B": 0.06,
        "C": -0.3,
        "D": 0.0,
        "E": -0.02,
        "F": -0.3,
    }
    assert b["names"][0] | {} == {
        "entity": "B", "last_price": LAST.isoformat(), "booked": BOOKED.isoformat(), "side": "long",
        "case": "takeover_measured", "return": 0.06, "source": "test", "reversed": False,
    }  # fmt: skip
    assert b["gain"]["final_equity"] == pytest.approx(1 + (0.06 - 0.3 - 0.02 - 0.3) / 6, rel=1e-12)
    assert b["single_value"]["final_equity"] == pytest.approx(1 - 5 * 0.3 / 6, rel=1e-12)
    assert b["gain"]["compounded"] == pytest.approx(res.result.metrics["cagr"], rel=1e-12)
    t = res.result.plain.exits_text
    assert t == b["text"]
    assert t.startswith("5 exits of shares held: 1 at a measured return (1 takeover), 1 moved to another market, "
                        "3 on an assumption. Gain a year: -")  # fmt: skip
    assert "with the same predictions and every exit at the single value (long -30.0 %, short +0.0 %): -" in t


def test_the_single_value_is_the_run_of_the_sheet_without_the_block():
    w = wide_world()
    res = run(w, *ROWS, options=TOP, **WIDE)
    replay = dict(res.predictions)
    plain = run_backtest(
        sheet(w, table=False, **WIDE), w.catalog(), options=RunOptions(ledger=False, replay=replay)
    )
    assert res.result.exits["single_value"]["compounded"] == plain.result.metrics["cagr"]
    assert plain.result.exits is None and plain.result.plain.exits_text is None


def test_the_disclosures_name_the_shares():
    d = codes(run(wide_world(), *ROWS, **WIDE))
    assert "E" in d["exit_day_differs"].message and d["exit_day_differs"].count == 1
    assert d["exit_takeover_assumed"].count == 1 and d["exit_moved"].message.endswith(": D")
    assert d["delisting_return_used"].count == 2 and "a guess" in d["delisting_return_used"].message
    assert d["exit_table_used"].count == 4 and "4 of the 5 exit(s)" in d["exit_table_used"].message
    assert not {"exit_rows_unmatched", "exit_not_booked_yet", "exit_return_large"} & set(d)
    for r, large in ((1.6, True), (-0.6, True), (0.5, False)):
        assert ("exit_return_large" in codes(run(market(), row(ret=r)))) == large


def test_without_a_table_the_disclosure_is_the_old_one():
    w = market()
    d = codes(
        run_backtest(sheet(w, table=False), w.catalog(), options=RunOptions(ledger=False, statistic=False))
    )
    assert (
        d["delisting_return_used"].message
        == "1 delisting(s) closed at the declared exit return (long -0.3, short 0.0)"
    )
    assert not [c for c in d if c.startswith("exit_")]


def test_rows_whose_day_no_price_stops_at_are_named_held_or_not():
    goes_on = row("A", day=DAYS[10], reason="failure", ret=-0.9)
    wrong = row("B", day=DAYS[14])
    late = row("A", day=DAYS[-4])  # too close to the end to tell
    move = row("A", day=DAYS[30], reason="move", ret=0.0)
    before = row("B", day=date(2023, 6, 1))
    d = codes(run(market(), goes_on, wrong, late, move, before))["exit_rows_unmatched"]
    assert d.count == 2 and f"A {DAYS[10]}, B {DAYS[14]}" in d.message
    # a share scored and never bought, whose prices do stop there, is not named
    w = market(gone={"B": lambda i: i > 20})
    cat = catalog(w, [row()])
    first = run_backtest(sheet(w), cat, options=RunOptions(ledger=False, statistic=False))
    replay = {k: Prediction({"A": 1.0}) for k in first.predictions}
    r = run_backtest(sheet(w), cat, options=RunOptions(ledger=False, statistic=False, replay=replay))
    assert r.exits == [] and "exit_rows_unmatched" not in codes(r)


def test_an_exit_the_data_end_before_is_named():
    n = len(DAYS)
    w = market(gone={"B": lambda i: i > n - 4})
    res = run(w, row(day=DAYS[n - 4], reason="failure", ret=-1.0))
    d = codes(res)
    assert res.exits == [] and d["exit_not_booked_yet"].message.endswith(": B")
    assert "exit_rows_unmatched" not in d
    assert "exit_not_booked_yet" not in codes(run(w, row("Z")))  # stopped, without a row
    assert "exit_not_booked_yet" not in codes(run(market(gone={}), row(day=DAYS[-2])))  # a row, still priced


def test_which_rows_are_named_at_the_limits():
    from quant_lab.backtest.exits import ExitTable, rows_not_met

    def named(day, stopped, known=("B",), end=40):
        t = ExitTable([row(day=day)], CAL, 5)
        return len(rows_not_met(t, {"B": stopped}, known, DAYS[0], DAYS[end], 5))

    assert [named(DAYS[20], [DAYS[k]]) for k in (14, 15, 25, 26)] == [1, 0, 0, 1]
    assert [named(DAYS[k], []) for k in (29, 30)] == [1, 0]  # 5 + 5 + 1 closes are needed to tell
    assert named(DAYS[20], [], known=("A",)) == 0 and named(DAYS[0], []) == 1


def test_an_undone_exit_and_a_short_are_said():
    w = market(gone={"B": lambda i: 20 < i <= 28})
    b = run(w, row(ret=-0.4), options=TOP).result.exits
    assert b["names"][0]["reversed"] is True and b["reversed"] == 1
    assert (
        "1 exit of shares held: 1 at a measured return (1 takeover). 1 undone since: prices came back."
        in b["text"]
    )
    over = {"portfolio": {"quantile": {"n": 2, "long": "top", "short": "bottom"}}}
    s, cat = sheet(market(), **over), catalog(market(), [row()])
    n = len(run_backtest(s, cat, options=RunOptions(ledger=False, statistic=False)).decisions)
    replay = {k: Prediction({"A": 2.0, "B": 1.0} if k < 5 else {"A": 1.0}) for k in range(n)}
    b = run_backtest(s, cat, options=RunOptions(ledger=False, replay=replay)).result.exits
    assert [x["side"] for x in b["names"]] == ["short"]


def test_a_bankruptcy_in_the_single_value_run_or_in_the_run():
    """At 8x, −30 % on half the book is a loss beyond the capital; a takeover at par is not."""
    over = {"portfolio": {"score": {}, "long_only": True, "gross": 8.0}}
    b = run(market(), row(ret=0.0), options=TOP, **over).result.exits
    assert (
        b["single_value"]["compounded"] is None
        and b["single_value"]["bankrupt_session"] == BOOKED.isoformat()
    )
    assert "single value (long -30.0 %, short +0.0 %): not defined (the capital fell to zero)." in b["text"]
    # A rises after the run went bankrupt: the decisions the run skipped are predicted in the other one
    w = market(price=lambda e, i: 100.0 * 1.002 ** max(i - 30, 0) if e == "A" else 100.0)
    over["universe"] = {"static": {"entities": ["A", "B"]}, "delisting": {"delisting_return": {"long": 0.0}}}
    c = run(w, row(reason="failure", ret=-1.0), options=TOP, **over).result.exits
    assert "Gain a year: not defined (the capital fell to zero)" in c["text"]
    plain = run_backtest(sheet(w, table=False, **over), w.catalog(), options=TOP)
    assert c["single_value"]["compounded"] == plain.result.metrics["cagr"] > 1.0


def test_no_comparison_when_nothing_changed_and_none_in_internal_runs(monkeypatch):
    calls = []
    real = engine._run
    monkeypatch.setattr(engine, "_run", lambda s, c, o, *a, **k: calls.append(o) or real(s, c, o, *a, **k))
    res = run(market(), row(reason="unknown", ret=None, basis="assumed"), options=TOP)
    assert len(calls) == 1 and res.exits_at_single_value is None
    assert res.result.exits["single_value"] is None and res.result.exits["text"].endswith(
        "1 on an assumption."
    )
    calls.clear()
    over = {"evaluation": {"lookahead_check": "on", "benchmark": {"instrument": "stock", "entity": "A"}}}
    res = run(market(), row(), options=TOP, **over)
    off = [o for o in calls if not o.exit_table]
    assert len(calls) > 4 and len(off) == 1 and res.exits_at_single_value is not None
    assert res.lookahead.status == "passed", res.lookahead.box_text()


def test_the_run_directory_the_report_and_an_older_result(tmp_path):
    path = write_sheet(market(), [row()], tmp_path / "in")
    s = load_sheet(path)
    out = tmp_path / "out"
    run_backtest(s, build_sheet_catalog(s, path.parent), options=RunOptions(ledger=False, out_dir=out))
    assert read_status(out)["state"] == "completed"
    r = load_strategy_result(out / "result.json")
    assert r.exits["names"][0]["entity"] == "B"
    md = render_backtest_report(out)
    md = md if isinstance(md, str) else md.markdown
    assert "Shares that left the market" in md and "takeover measured" in md
    d = r.model_dump(mode="json", by_alias=True)
    del d["exits"], d["plain"]["exits_text"]  # as written before
    assert type(r).model_validate(d).exits is None


# --- no look-ahead --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("model_name", ["constant", "momentum"])
def test_the_table_changes_no_decision(model_name):
    params = {} if model_name == "constant" else {"lookback": 5, "skip": 0}
    over = {"signal": {"model": {"name": model_name, "version": "1", "params": params}}}
    w = market(price=lambda e, i: 100.0 * (1 + 0.003 * i * (1 if e == "A" else 0.5)))
    tables = [row(ret=0.3), row(reason="failure", ret=-0.9), row(reason="move", ret=0.0), row(entity="Z")]
    runs = [run(w, r, **over) for r in tables]
    booked = CAL.close_utc(BOOKED)
    for r in runs[1:]:
        for a, b in zip(runs[0].decision_lines, r.decision_lines, strict=True):
            k = a["decision"]
            assert a["universe"] == b["universe"] and repr(runs[0].predictions[k]) == repr(r.predictions[k])
            assert runs[0].targets[k] == r.targets[k]  # weights: only the equity they apply to differs
            assert (a["equity"] == b["equity"]) == (a["at"] < booked.isoformat())
            assert a["tree_log"] == b["tree_log"]


def _reader(name, read):
    class M:
        info = ModelInfo(name, "1", _NoParams, 0, 0, ())

        def __init__(self, params):
            pass

        def fit(self, ctx, labels):
            return "f"

        def predict(self, ctx):
            gone = {r.entity for r in read(ctx)}
            return Prediction({e: 0.0 if e in gone else 1.0 for e in ctx.universe})

    return model(M)


_reader("exits_view", lambda ctx: ctx.view.series("exits", "exits"))
_reader("exits_raw", lambda ctx: ctx.view._catalog.get("exits").exit_rows())


def _signal(name):
    return {"signal": {"model": {"name": name, "version": "1", "params": {}}}}


def test_a_model_reading_the_table_through_the_view_is_refused():
    with pytest.raises(QuantLabError, match="exits"):
        run(market(), row(), **_signal("exits_view"))


def test_a_model_reading_the_raw_table_fails_the_look_ahead_test():
    over = {"evaluation": {"lookahead_check": "on", "lookahead_cuts": 3}}
    res = run(market(), row("A", day=DAYS[-10]), **_signal("exits_raw"), **over)
    assert res.lookahead.status == "failed"
    assert {"truncated"} <= {f.variant for f in res.lookahead.failures}


def _left_the_session_before(ctx):
    last = max(d for d in DAYS if CAL.close_utc(d) <= ctx.at)
    rows = ctx.view._catalog.get("exits").exit_rows()
    return [r for r in rows if r.exit_day == last and r.reason == "takeover"]


_reader("exits_yesterday", _left_the_session_before)


def test_the_look_ahead_test_cuts_the_last_closed_session():
    """A decision at 10:00 that asks the raw table who traded for the last time the session before: the default cut
    (the UTC date) would leave that row in."""
    from quant_lab.backtest.lookahead import lookahead_test

    over = {"schedule": {"daily": True, "time": "10:00"}}
    cat = catalog(market(), [row("A", day=DAYS[10])])
    for name, status in (("exits_yesterday", "failed"), ("constant", "passed")):
        s = sheet(market(), **_signal(name), **over)
        res = run_backtest(s, cat, options=RunOptions(ledger=False, statistic=False, lookahead=False))
        j = next(d.index for d in res.decisions if d.session == DAYS[11])
        rep = lookahead_test(s, cat, res, k=1, extra=(j,))
        assert rep.status == status, rep.box_text()
        if status == "failed":
            assert {(f.decision, f.variant) for f in rep.failures} >= {(j, "truncated"), (j, "future")}


def test_an_honest_run_passes_at_every_decision_around_an_exit():
    """Weekly decisions and their booking cuts before, inside and after the stale window, with other shares' rows
    just after the cuts."""
    w = market(gone={"B": lambda i: i > 20, "C": lambda i: i > 24}, names=("A", "B", "C"))
    rows = [
        row("B", ret=0.05),
        row("C", day=DAYS[24], reason="failure", ret=-0.7),
        row("A", day=DAYS[35], ret=0.4),
    ]
    over = {"evaluation": {"lookahead_check": "on", "lookahead_cuts": 12}, "schedule": {"daily": True}}
    s = sheet(w, **over)
    from quant_lab.backtest.lookahead import lookahead_test

    cat = catalog(w, rows)
    res = run_backtest(s, cat, options=RunOptions(ledger=False, statistic=False, lookahead=False))
    rep = lookahead_test(s, cat, res, k=2, extra=tuple(range(19, 34)))
    assert rep.status == "passed", rep.box_text()


@pytest.mark.parametrize(
    ("calendar", "hours"),
    [("XNYS", 0), ("XNYS", 4), ("XTKS", 0), ("XTKS", 9), ("24/7", 0), ("24/7", 5)],
)
def test_the_cut_hides_the_exits_of_the_last_closed_session(calendar, hours):
    """At the close and later the same evening (after midnight UTC for New York), on calendars whose close falls on
    another UTC date than the session."""
    from quant_lab.backtest.lookahead import _exits_before, _variant_catalog

    cal = TradingCalendar(calendar)
    days = cal.sessions_in_range(date(2024, 1, 29), date(2024, 2, 2))
    cat = catalog(market(), [row(entity=f"E{i}", day=d) for i, d in enumerate(days)])
    t = cal.close_utc(days[2]) + timedelta(hours=hours)
    assert _exits_before(cal, t) == days[2]
    cut = _variant_catalog(cat, "truncated", t, None, 1, days[2]).get("exits").exit_rows()
    assert [r.exit_day for r in cut] == days[:2]
    fut = _variant_catalog(cat, "future", t, np.random.default_rng(0), 1, days[2]).get("exits").exit_rows()
    assert [r.reason for r in fut] == ["takeover"] * 2 + ["failure"] * 3


# --- a stop that is not an exit ----------------------------------------------------------------------

HOLE = "false_exit"


def month(resumes: bool):
    """No price from DAYS[21] on, for a month of sessions or for good."""
    return lambda i: 20 < i <= 41 if resumes else i > 20


@pytest.mark.parametrize("resumes", [True, False])
@pytest.mark.parametrize("names", [("A", "B"), NAMES])
def test_a_month_without_any_price_is_refused_as_a_file_that_stops(resumes, names, tmp_path):
    w = market(gone=dict.fromkeys(names, month(resumes)), names=names)
    ledger = tmp_path / "ledger"
    with pytest.raises(QuantLabError, match="prices_stop"):
        run(w, *[row(e, day=DAYS[50]) for e in names], options=RunOptions(ledger=ledger))
    assert not (ledger / "entries.jsonl").exists()
    with pytest.raises(QuantLabError, match="prices_stop"):  # and without a row either
        run(w)


@pytest.mark.parametrize(
    "r",
    [
        row(day=DAYS[41]),
        row(day=DAYS[41], reason="failure", ret=-0.9),
        row(day=DAYS[41], reason="move", ret=0.0),
        row(day=DAYS[41], reason="unknown", ret=None, basis="assumed"),
        row(day=DAYS[26]),  # one session beyond the tolerance
        row(day=date(2026, 6, 1)),  # long after the period
    ],
)
def test_one_share_the_table_says_traded_after_our_last_price_refuses_the_run(r, tmp_path):
    ledger = tmp_path / "ledger"
    with pytest.raises(QuantLabError, match=HOLE) as e:
        run(market(), r, options=RunOptions(ledger=ledger))
    assert f"B (no price after {LAST}, last traded {r.exit_day} by the table)" in e.value.message
    assert not (ledger / "entries.jsonl").exists()  # before the search ledger's entry


def test_half_the_market_missing_names_every_share():
    w = market(gone=dict.fromkeys(("B", "C", "D"), month(False)), names=NAMES)
    with pytest.raises(QuantLabError, match=HOLE) as e:
        run(w, *[row(x, day=DAYS[41]) for x in "BCD"], **WIDE)
    assert e.value.message.startswith("3 share(s)") and all(
        f"{x} (no price after" in e.value.message for x in "BCD"
    )


def test_within_the_tolerance_the_reason_is_booked_and_no_loss_invented():
    res = run(market(), row(day=DAYS[25]))
    assert [x.booking.case for x in res.exits] == ["takeover_assumed"] and res.booking_curve[-1][1] == 1.0


DISCLOSE = {"unexplained_stops": "disclose"}


def named(w, *rows, **kw) -> str:
    """The message naming the shares of a run that goes on."""
    return codes(run(w, *rows, **kw))["false_exit"].message


def test_a_row_inside_the_gap_refuses_although_the_prices_come_back():
    """The table dates B's last trade in the hole: prices were missing before it, whoever prints afterwards."""
    w = market(gone={"B": lambda i: 20 < i <= 41})
    with pytest.raises(QuantLabError, match=HOLE) as e:
        run(w, row(day=DAYS[33]))
    assert f"last traded {DAYS[33]} by the table" in e.value.message


@pytest.mark.parametrize("last_missing", [27, 41, 79, 80, 81])  # gaps of 7, 21, 59, 60 and 61 sessions
@pytest.mark.parametrize("rows", [[], [row(day=LONG[110], ret=0.0)]])
def test_one_share_whose_prices_come_back_is_named(last_missing, rows):
    """On either side of reuse_after_sessions (60), whether a row dates its true exit later or none names it."""
    w = market(gone={"B": lambda i: 20 < i <= last_missing or (i > 110 and bool(rows))}, days=LONG)
    said = named(w, *rows)
    assert "had not left" in said
    assert f"B (no price after {LONG[20]}, prices again from {LONG[last_missing + 1]})" in said
    res = run(w, *rows, exits=DISCLOSE)
    assert codes(res)["false_exit"].count == 1 and res.exits[0].booking.case == "no_row"
    assert res.exits[0].reversed == (last_missing < 81 - 1)
    assert res.equity["attribution"].min() < 0.86  # the loss that never happened, on the curve


def test_a_gap_the_stale_rule_lets_pass_is_not_a_stop():
    for last_missing, refused in ((25, False), (26, True)):  # 5 sessions missing, then 6
        w = market(gone={"B": lambda i, k=last_missing: 20 < i <= k})
        if refused:
            said = named(w)
            assert "had not left" in said
        else:
            assert run(w).exits == []


def test_prices_repaired_later_were_still_missing():
    """The feed is down for 21 sessions and the prices are filled in afterwards: every day has a price today, and the
    run still knew none for a month."""
    w = market(gone={})
    for r in w.rows:
        if r["entity"] == "B" and DAYS[20] < r["valid_date"] <= DAYS[41]:
            r["known_at"] = close_at(DAYS[42]) - timedelta(hours=1)
    said = named(w)
    assert "had not left" in said
    assert f"no price after {LAST}, prices again from {DAYS[21]}" in said
    for r in w.rows:  # a routine lag of one day is not an outage
        r["known_at"] = close_at(r["valid_date"]) + timedelta(hours=20)
    assert run(w).exits == []


@pytest.mark.parametrize("kind", ["index", "return"])
def test_every_kind_of_instrument_is_checked(kind):
    w = market(gone={}, names=("A",))
    for e, stops in (("A", False), ("B", True)):
        for i, d in enumerate(DAYS):
            if not (stops and 20 < i <= 41):
                (w.level(e, d, 100.0) if kind == "index" else w.ret(e, d, 0.0))
    w.entities = ("A", "B")
    key = "level" if kind == "index" else "returns"
    series = {"index": "level", "return": "ret"}[kind]
    series = next(r["series_id"] for r in w.rows if r["series_id"] != "close")
    kinds = {"x": {"kind": kind, "source": "mkt", "currency": "USD", key: series}}
    said = named(w, kinds=kinds)
    assert "had not left" in said


def test_what_is_not_a_false_exit_is_not_refused():
    n = len(DAYS)
    late = market(gone={"B": lambda i: i > n - 6})  # the period ends before any exit is booked
    assert run(late, row(day=date(2024, 6, 3))).exits == []
    out = {"universe": {"static": {"entities": ["A"]}}}  # B has prices and is not in the universe
    assert run(market(), row(day=DAYS[41]), **out).exits == []
    assert [x.booking.case for x in run(market()).exits] == ["no_row"]  # nothing shows B later
    twice = market(gone={"B": lambda i: 20 < i < 100 or i > 120}, days=LONG)  # an id used again
    second = row(day=LONG[120])
    assert [x.booking.case for x in run(twice, row(), second).exits] == ["takeover_measured"] * 2
    said = named(twice, second)  # without a row for the first life
    assert "had not left" in said


@pytest.mark.parametrize(("first", "refused"), [(20, True), (26, True), (27, False)])
def test_a_stop_at_the_start_of_the_period(first, refused):
    """B's last price is LONG[20] and its exit would be booked at LONG[26]; decided every day, the period starts at
    ``first``: from 27 on, B was stale before the period and no close of it books the exit."""
    w = market(gone={"B": lambda i: 20 < i <= 41}, days=LONG)
    w.start = LONG[first]
    over = {"schedule": {"daily": True}}
    if refused:
        said = named(w, **over)
        assert "had not left" in said
    else:
        assert run(w, **over).exits == []


def test_a_members_universe_asks_about_who_could_be_held():
    over = {"universe": {"members": {"source": "mkt", "series_id": "members"}}}

    def world(*b):
        w = market(gone={"B": lambda i: 20 < i <= 41})
        w.member("A", DAYS[0], 1)
        for d, v in b:
            w.member("B", d, v)
        return w

    # a member then; one who left at the last decision before the stop, still held until it is sold
    for b in ([(DAYS[0], 1)], [(DAYS[0], 1), (DAYS[19], 0)]):
        said = named(world(*b), **over)
        assert "had not left" in said
    # never a member; a leaver sold long before; a share that joins after the hole
    for b in ([(DAYS[0], 0)], [(DAYS[0], 1), (DAYS[3], 0)], [(DAYS[0], 0), (DAYS[45], 1)]):
        assert run(world(*b), **over).exits == []


def test_prices_after_the_period_show_the_share_too():
    w = market(gone={"B": lambda i: 20 < i <= 41})
    w.end = DAYS[30]
    said = named(w)
    assert "had not left" in said
    assert f"prices again from {DAYS[42]}" in said


def test_a_run_stopped_by_hand_does_not_ask():
    w = market(gone={"B": lambda i: 20 < i <= 41})
    res = run(w, options=RunOptions(ledger=False, statistic=False, stop_after=10))
    assert [x.reversed for x in res.exits] == [True]


def test_validate_asks_only_of_prices_it_could_read(tmp_path):
    import json

    from quant_lab.backtest.validate import validate_sheet

    path = write_sheet(market(), [row(day=DAYS[41])], tmp_path)
    d = json.loads(path.read_text(encoding="utf-8"))
    d["instruments"]["stock"]["close"] = "absent"
    path.write_text(json.dumps(d), encoding="utf-8")
    v = validate_sheet(path, ledger=False)
    assert v.errors and not [p for p in v.errors if "exits" in p.path]


def test_a_cut_run_does_not_ask():
    """The look-ahead reruns stop inside B's hole, where its later exit row is not yet explained by its later
    prices: they book what the run booked, and never refuse."""
    from quant_lab.backtest.lookahead import lookahead_test

    w = market(gone={"B": lambda i: 20 < i <= 41 or i > 50})
    s, cat = sheet(w, exits=DISCLOSE, schedule={"daily": True}), catalog(w, [row(day=DAYS[50], ret=0.02)])
    res = run_backtest(s, cat, options=RunOptions(ledger=False, statistic=False, lookahead=False))
    rep = lookahead_test(s, cat, res, k=2, extra=(21, 25, 27, 30, 40, 43, 52, 57))
    assert rep.status == "passed", rep.box_text()


# --- before the run -------------------------------------------------------------------------------------------


def _validated(tmp_path, rows, w=None, **exits):
    from quant_lab.backtest.validate import validate_sheet

    path = write_sheet(w or market(), rows, tmp_path, exits=exits)
    return path, validate_sheet(path, ledger=False)


def test_validate_reads_the_table_as_the_run_does(tmp_path):
    at = "universe.delisting.exits.source"
    _, v = _validated(tmp_path / "ok", [row()])
    assert not [p for p in (*v.errors, *v.warnings) if "exits" in p.path]
    _, v = _validated(tmp_path / "close", [row(), row(day=DAYS[25])])
    assert [(p.path, p.code) for p in v.errors] == [(at, "exit_rows_too_close")]
    _, v = _validated(tmp_path / "ids", [row(entity="BBB")])
    assert [p.path for p in v.warnings if p.code == "exits_name_no_entity"] == [at]
    _, v = _validated(tmp_path / "hole", [row(day=DAYS[41])])
    assert [(p.path, p.code) for p in v.errors] == [(at, HOLE)]
    path, _ = _validated(tmp_path / "bad", [row()])
    f = path.parent / "exits.csv"
    f.write_text(f.read_text(encoding="utf-8").replace("0.02", "-30"), encoding="utf-8")
    from quant_lab.backtest.validate import validate_sheet

    v = validate_sheet(path, ledger=False)
    assert [(p.path, p.code) for p in v.errors] == [(at, "bad_exit_row")] and "decimal" in v.errors[0].message
    with pytest.raises(QuantLabError, match="bad_exit_row"):
        s = load_sheet(path)
        run_backtest(s, build_sheet_catalog(s, path.parent), options=TOP)


def test_a_kind_assumption_for_takeovers_warns(tmp_path):
    _, v = _validated(tmp_path, [row()], takeover_return={"long": 0.05, "short": -0.05})
    got = [p.path for p in v.warnings if p.code == "delisting_return_favourable"]
    assert got == [f"universe.delisting.exits.takeover_return.{x}" for x in ("long", "short")]


def test_explain_says_what_is_booked():
    from quant_lab.backtest.explain import explain_sheet

    w = market()
    on = explain_sheet(sheet(w, exits={"match_sessions": 2, "takeover_return": {"long": -0.01}})).text
    assert "why each share left" in on and "within 2 sessions" in on and "does not serve the table" in on
    assert "-0.01 on a long and 0 on a short" in on and "dates its last trade later refuse the run" in on
    assert "are named" in explain_sheet(sheet(w, exits=DISCLOSE)).text
    assert "why each share left" not in explain_sheet(sheet(w, table=False)).text


def test_sources_check_lists_the_table(tmp_path, monkeypatch, capsys):
    import argparse
    import json
    from types import SimpleNamespace

    from quant_lab import cli

    path = write_sheet(market(), [row()], tmp_path)
    s = load_sheet(path)
    loaded = SimpleNamespace(
        catalog=lambda: build_sheet_catalog(s, tmp_path), spec=SimpleNamespace(as_of=s.period.as_of)
    )
    monkeypatch.setattr(cli, "_load", lambda _: loaded)
    assert cli._sources_check(argparse.Namespace(study="x")) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["exits"]["kind"] == "exits" and out["exits"]["rows"] == 1


def test_the_command_line_and_the_report_say_the_exits(tmp_path, capsys):
    import json

    from quant_lab import cli

    path = write_sheet(market(gone={"B": lambda i: 20 < i <= 28}), [row(ret=-0.4)], tmp_path / "in")
    code = cli.main(
        ["backtest", "run", str(path), "--out", str(tmp_path / "out"), "--ledger", "off", "--degraded-ok"]
    )
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["exits"].startswith("1 exit of shares held")
    md = render_backtest_report(tmp_path / "out")
    assert "prices came back" in (md if isinstance(md, str) else md.markdown)
