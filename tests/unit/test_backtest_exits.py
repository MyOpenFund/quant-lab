"""Exits booked by their reason: the ledger, the signal link and the journal book the same return.

The market is flat at 100, so the equity moves by the exits alone. The book is long-only at half in ``A``, half in
``B``; ``B`` stops printing after ``LAST`` and leaves at the ``BOOKED`` close."""

from __future__ import annotations

import hashlib
from datetime import date, timedelta

import numpy as np
import pytest
from test_backtest_reference import rehash, write_run_dir

from backtest_world import close_at
from exits_world import BOOKED, CAL, DAYS, LAST, catalog, market, row, run, sheet, write_sheet
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.backtest.inference import next_period_returns
from quant_lab.backtest.journal import check_journal
from quant_lab.backtest.models import Prediction
from quant_lab.backtest.sheet import build_sheet_catalog, load_sheet
from quant_lab.errors import QuantLabError

JOURNAL_BEFORE = "14a0e21c28e7d4646e7e440bbc6ea4921fe01161fbce0ce1cb95e89841ff4589"


def final(res) -> float:
    return res.booking_curve[-1][1]


def cases(res) -> list[tuple]:
    return [(x.booking.entity, x.booking.case, x.booking.ret, x.reversed) for x in res.exits]


@pytest.mark.parametrize(
    ("r", "ret", "case"),
    [
        (row(ret=0.02), 0.02, "takeover_measured"),
        (row(ret=0.5, basis="assumed"), -0.01, "takeover_assumed"),
        (row(reason="failure", ret=-1.0), -1.0, "failure_measured"),
        (row(reason="failure", ret=-0.55, basis="assumed"), -0.3, "failure_assumed"),
        (row(reason="move", ret=None, basis="assumed"), 0.0, "move"),
        (row(reason="unknown", ret=None, basis="assumed"), -0.3, "unknown"),
        (row(entity="B2"), -0.3, "no_row"),  # the other share of the same company
        (row(day=DAYS[18]), -0.01, "takeover_assumed"),  # two sessions off: the reason, not the return
        (row(day=DAYS[14]), -0.3, "no_row"),  # one session beyond the tolerance, before the last price
    ],
)
def test_a_long_books_the_return_of_its_case(r, ret, case):
    res = run(market(), r, exits={"takeover_return": {"long": -0.01, "short": 0.05}})
    assert cases(res) == [("B", case, ret, False)]
    assert final(res) == pytest.approx(1.0 + 0.5 * ret, rel=1e-12)
    eq = res.equity.set_index("session")["attribution"]
    assert eq[DAYS[25]] == pytest.approx(1.0) and eq[BOOKED] == pytest.approx(1.0 + 0.5 * ret)
    assert res.counters["delistings"] == 1


@pytest.mark.parametrize(
    ("r", "ret"),
    [
        (row(ret=0.2), 0.2),  # the holder is paid more: the short pays it
        (row(ret=0.2, basis="assumed"), 0.05),
        (row(reason="failure", ret=-1.0), -1.0),  # measured: the short keeps the whole sale
        (row(reason="failure", ret=-0.9, basis="assumed"), 0.0),  # a guess is no windfall
        (row(reason="move", ret=0.0), 0.0),
    ],
)
def test_a_short_books_the_return_of_its_case(r, ret):
    w = market()
    s = sheet(w, exits={"takeover_return": {"long": -0.01, "short": 0.05}},
              portfolio={"quantile": {"n": 2, "long": "top", "short": "bottom"}})  # fmt: skip
    cat = catalog(w, [r])
    opts = RunOptions(ledger=False, statistic=False)
    n = len(run_backtest(s, cat, options=opts).decisions)
    replay = {k: Prediction({"A": 2.0, "B": 1.0} if k < 5 else {"A": 1.0}) for k in range(n)}
    res = run_backtest(s, cat, options=RunOptions(ledger=False, statistic=False, replay=replay))
    (x,) = res.exits
    assert x.value < 0 and x.booking.ret == ret
    assert final(res) == pytest.approx(1.0 + x.value * ret, rel=1e-12)


def test_the_run_without_the_table_books_the_single_value():
    w = market()
    off = RunOptions(ledger=False, statistic=False, exit_table=False)
    res = run(w, row(ret=0.02), options=off)
    assert cases(res) == [("B", "no_row", -0.3, False)] and final(res) == pytest.approx(0.85)
    with pytest.raises(QuantLabError, match="exit_table=False"):
        RunOptions(exit_table=False)


def test_a_share_that_never_stops_never_uses_its_row():
    w = market(gone={})
    a, b = run(w, row(ret=-0.9, reason="failure")), run(w)
    assert a.exits == [] and a.booking_curve == b.booking_curve


@pytest.mark.parametrize("reason", ["move", "takeover", "failure"])
def test_prices_that_come_back_undo_the_exit(reason):
    """B pauses for 8 sessions and comes back 10 % higher: whatever was booked, the holding is worth the gap."""
    w = market(gone={"B": lambda i: 20 < i <= 28}, price=lambda e, i: 110.0 if e == "B" and i > 28 else 100.0)
    res = run(w, row(reason=reason, ret=0.0 if reason == "move" else -0.5))
    assert [x.reversed for x in res.exits] == [True]
    assert final(res) == pytest.approx(1.05, rel=1e-12)


def test_a_late_last_price_undoes_the_exit_and_the_signal_link_books_the_last_one():
    """B's print of LAST is known 10 sessions late: the ledger undoes the exit booked after the session before and
    holds nothing any more (as without a table), while the signal link, which knows the last print, books its row."""
    w = market()
    for r in w.rows:
        if r["entity"] == "B" and r["valid_date"] == LAST:
            r["known_at"] = close_at(DAYS[30]) - timedelta(hours=1)
    res = run(w, row(ret=0.04), exits={"takeover_return": {"long": -0.01}})
    assert cases(res) == [("B", "takeover_assumed", -0.01, True)]
    assert final(res) == pytest.approx(1.0, rel=1e-12)
    assert next_period_returns(res, CAL)["B"].dropna().iloc[-1] == pytest.approx(0.04)


def test_each_life_of_a_reused_id_books_its_own_row():
    days = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 8, 30))
    w = market(gone={"B": lambda i: 20 < i < 100 or i > 120}, days=days)
    rows = [row(day=days[20], ret=0.1), row(day=days[120], reason="failure", ret=-0.8)]
    res = run(w, *rows)
    assert cases(res) == [("B", "takeover_measured", 0.1, False), ("B", "failure_measured", -0.8, False)]
    R = next_period_returns(res, CAL)["B"].to_numpy()
    assert sorted(R[np.isfinite(R) & (R != 0.0)]) == pytest.approx([-0.8, 0.1])
    first = run(w, rows[0])
    assert [c[1] for c in cases(first)] == ["takeover_measured", "no_row"]


def test_total_loss_then_a_corrected_last_price():
    w = market()
    w.price("B", LAST, 120.0, known=close_at(DAYS[30]) - timedelta(hours=1), observed=close_at(LAST))
    res = run(w, row(reason="failure", ret=-1.0))
    assert final(res) == pytest.approx(0.5, rel=1e-12) and np.isfinite(res.equity["attribution"]).all()
    res = run(w, row(ret=0.1))  # the holder is paid 10 % over the corrected price
    assert final(res) == pytest.approx(0.5 + 0.5 * 1.2 * 1.1, rel=1e-12)


def dividend_world(fix: float | None = 80.0):
    """B pays 5 on DAYS[15]; the close of that day is corrected to ``fix`` after the exit."""
    w = market()
    w.dividend("B", DAYS[15], 5.0)
    if fix is not None:
        known = close_at(DAYS[30]) - timedelta(hours=1)
        w.price("B", DAYS[15], fix, known=known, observed=close_at(DAYS[15]))
    return w


def test_a_price_corrected_through_a_dividend_scales_a_measured_exit():
    """One share bought at 100, its dividend held at the ex-date close: 1.05 shares, then 1 + 5 / 80 of them once the
    close is corrected. The exit was booked on the first, the correction moves it to the second."""
    for fix, shares in ((None, 1.05), (80.0, 1.0625)):
        s = {"schedule": {"monthly": "first"}}  # no rebalancing between the dividend and the exit
        res = run(dividend_world(fix), row(ret=0.1), **s)
        assert res.exits[0].value == pytest.approx(0.5 * shares, rel=1e-12)  # as corrected since
        assert final(res) == pytest.approx(0.5 + 0.5 * shares * 1.1, rel=1e-12)


# --- the signal link ------------------------------------------------------------------------------------------


NAMES = ("A", "B", "C", "D")


def _left_world():
    """B, C and D leave after LAST; the constant book holds all four."""
    gone = dict.fromkeys(("B", "C", "D"), lambda i: i > 20)
    return market(gone=gone, names=NAMES)


ROWS = (row("B", ret=0.07), row("C", reason="failure", ret=-0.6), row("D", reason="move", ret=0.0))


@pytest.mark.parametrize("held", [True, False])
def test_the_signal_link_books_what_the_ledger_books(held):
    w = _left_world()
    s = sheet(w, portfolio={"score": {}, "long_only": True},
              hypothesis={"quantity": "signal_link", "direction": "greater"},
              universe={"static": {"entities": list(NAMES)}, "delisting": {"prices_stop_share": None}})  # fmt: skip
    cat = catalog(w, ROWS)
    opts = RunOptions(ledger=False, statistic=False)
    first = run_backtest(s, cat, options=opts)
    if held:
        res = first
        assert {x.booking.entity: x.booking.ret for x in res.exits} == {"B": 0.07, "C": -0.6, "D": 0.0}
    else:  # scored, never bought
        replay = {
            dl["decision"]: Prediction({e: 1.0 if e == "A" else 0.0 for e in dl["universe"]})
            for dl in first.decision_lines
        }
        res = run_backtest(s, cat, options=RunOptions(ledger=False, statistic=False, replay=replay))
        assert res.exits == []
    R = next_period_returns(res, CAL)
    for e, want in (("B", 0.07), ("C", -0.6), ("D", 0.0)):
        assert R[e].dropna().iloc[-1] == pytest.approx(want, abs=1e-12)
        assert R[e].dropna().iloc[:-1].eq(0.0).all()


def test_the_signal_link_refuses_a_result_that_lost_its_policy():
    res = run(market(), row())
    del res.result_inputs["policy"]
    with pytest.raises(QuantLabError, match="exit_policy_missing"):
        next_period_returns(res, CAL)


# --- the journal ----------------------------------------------------------------------------------------------


def checked(tmp_path, w, rows, edit=None, **over):
    path = write_sheet(w, rows, tmp_path / "in", **over)
    s = load_sheet(path)
    res = run_backtest(
        s, build_sheet_catalog(s, path.parent), options=RunOptions(ledger=False, statistic=False)
    )
    lines = res.journal
    if edit is not None:
        lines = [x.model_copy(deep=True) for x in lines]
        edit(lines)
        lines = rehash(lines)
    out = write_run_dir(tmp_path / "run", res, path, lines)
    return res, check_journal(out, sheet_path=path, with_data=True)


@pytest.mark.parametrize("what", ["plain", "off_day", "back", "corrected", "dividend", "reused"])
def test_the_check_with_data_rederives_every_exit(tmp_path, what):
    rows, w = [row(ret=0.07)], market()
    if what == "off_day":
        rows = [row(day=DAYS[17], ret=0.07)]
    elif what == "back":
        w = market(gone={"B": lambda i: 20 < i <= 28})
    elif what == "corrected":
        w.price("B", LAST, 120.0, known=close_at(DAYS[30]) - timedelta(hours=1), observed=close_at(LAST))
    elif what == "dividend":
        w = dividend_world()
    elif what == "reused":
        days = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 8, 30))
        w = market(gone={"B": lambda i: 20 < i < 100 or i > 120}, days=days)
        rows.append(row(day=days[120], reason="failure", ret=-0.8))
    res, c = checked(tmp_path, w, rows, exits={"takeover_return": {"long": -0.02}})
    assert res.exits and sum(len(x.exits) for x in res.journal) == len(res.exits)
    assert c.ok, {k: v.detail for k, v in c.checks.items() if not v.ok}


def test_two_exits_with_swapped_returns_fail_the_check(tmp_path):
    w = _left_world()
    over = {"universe": {"static": {"entities": list(NAMES)}, "delisting": {"prices_stop_share": None}}}

    def swap(lines):
        (x,) = [x for x in lines if x.exits]
        a, b = x.exits[0], x.exits[1]
        a.ret, b.ret = b.ret, a.ret

    _, ok = checked(tmp_path / "ok", w, ROWS, **over)
    assert ok.ok
    _, bad = checked(tmp_path / "bad", w, ROWS, swap, **over)
    d = bad.checks["delistings_rederived"]
    assert not d.ok and "the exit of 'B'" in d.detail
    assert [k for k, v in bad.checks.items() if not v.ok] == ["delistings_rederived"]


def test_an_exit_written_twice_fails_the_check(tmp_path):
    def twice(lines):
        for x in lines:
            x.exits = [*x.exits, *x.exits]

    _, bad = checked(tmp_path, market(), [row()], twice)
    assert not bad.checks["delistings_rederived"].ok


def test_an_exit_left_out_of_the_journal_fails_the_check(tmp_path):
    def drop(lines):
        for x in lines:
            x.exits = []

    _, bad = checked(tmp_path, market(), [row()], drop)
    assert "the line does not" in bad.checks["delistings_rederived"].detail


def test_without_a_table_the_journal_says_nothing_of_exits():
    w = market()
    res = run_backtest(sheet(w, table=False), w.catalog(), options=RunOptions(ledger=False, statistic=False))
    assert len(res.exits) == 1 and all(x.exits == [] for x in res.journal)
    from quant_lab.backtest.journal import _line_json

    # the lines as 0b08185 wrote them, but for the hashes that chain them to the sheet
    text = "\n".join(_line_json(x.model_copy(update={"prev_hash": ""}), with_hash=False) for x in res.journal)
    assert hashlib.sha256(text.encode()).hexdigest() == JOURNAL_BEFORE
    assert all('"exits"' not in _line_json(x, with_hash=True) for x in res.journal)
