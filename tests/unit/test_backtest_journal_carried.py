"""The journal of carried orders: their lines, the check without data and the check with data."""

from __future__ import annotations

import json
import shutil
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest
import yaml

from carry_world import CAL, delayed_sheet, delayed_world
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.backtest.journal import check_journal, check_journal_lines, line_hash, write_journal
from quant_lab.backtest.sheet import build_sheet_catalog, load_sheet

FIXTURE_7BEB545 = Path(__file__).resolve().parents[1] / "fixtures" / "journal_7beb545" / "journal.jsonl"


def files_sheet(w, folder: Path, sheet) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(w.rows).to_parquet(folder / "data.parquet")
    d = sheet.model_dump(mode="json", by_alias=True)
    d["sources"] = {"mkt": {"kind": "files", "name": "series", "config": {"path": "data.parquet"}}}
    path = folder / "sheet.yaml"
    path.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    return path


def run_dir(w, tmp_path: Path, lines=None, **over):
    """Run ``delayed_sheet(w, **over)`` through files; returns ``(result, run directory, sheet path)``."""
    path = files_sheet(w, tmp_path / "data", delayed_sheet(w, **over))
    sheet = load_sheet(path)
    res = run_backtest(sheet, build_sheet_catalog(sheet, path.parent), options=RunOptions(ledger=False))
    out = tmp_path / "run"
    out.mkdir(parents=True, exist_ok=True)
    lines = res.journal if lines is None else lines(res.journal)
    write_journal(lines, out / "journal.jsonl")
    result = {
        "sheet": {"sheet_hash": res.sheet_hash},
        "data_fingerprint": {"snapshot_id": res.data_fingerprint},
        "journal": {"last_hash": lines[-1].hash},
        "period": {"root_as_of": res.root_as_of.isoformat()},
    }
    (out / "result.json").write_text(json.dumps(result), encoding="utf-8")
    shutil.copy(path, out / "sheet.yaml")
    return res, out, path


def rehash(lines):
    out = [x.model_copy(deep=True) for x in lines]
    prev = out[0].prev_hash
    for x in out:
        x.prev_hash = prev
        x.hash = line_hash(x)
        prev = x.hash
    return out


def failures(c) -> dict:
    return {k: v.detail for k, v in c.checks.items() if not v.ok}


def short_world(minutes: int, **kw):
    return delayed_world(minutes=minutes, end=date(2024, 2, 29), **kw)


@pytest.mark.parametrize("minutes", [1, 60, 24 * 60 + 1])
def test_journal_checks_carried_orders(tmp_path, minutes):
    res, out, path = run_dir(short_world(minutes), tmp_path)
    assert res.counters["orders_carried"] > 0 and any(x.carried for x in res.journal)
    assert check_journal(out).ok, failures(check_journal(out))
    c = check_journal(out, sheet_path=path, with_data=True)
    assert c.ok, failures(c)


def test_carried_lines_carry_the_value_counted_as_held(tmp_path):
    res, _, _ = run_dir(short_world(1), tmp_path)
    x = next(x for x in res.journal if x.carried)
    c = x.carried[0]
    dl = res.decision_lines[x.decision_id]
    assert (c.entity, c.decision, c.units, c.first_session) == dl["carried"][0][:4]
    assert c.value == pytest.approx(
        dl["held"][c.entity] * x.equity_at_decision, rel=1e-12
    )  # nothing booked held
    assert c.first_session == CAL.next_session(date.fromisoformat(res.decision_lines[c.decision]["session"]))


def test_a_trade_of_an_earlier_decision_without_carried_line_is_caught(tmp_path):
    res, _, _ = run_dir(short_world(1), tmp_path)
    lines = [x.model_copy(deep=True) for x in res.journal]
    i = next(
        k for k, x in enumerate(lines) if x.carried and any(t.decision < x.decision_id for t in x.trades)
    )
    t = next(t for t in lines[i].trades if t.decision < lines[i].decision_id)
    lines[i].carried = [c for c in lines[i].carried if (c.entity, c.decision) != (t.entity, t.decision)]
    d = check_journal_lines(rehash(lines)).checks["fills_after_decisions"].detail
    assert f"line {i}: trade on {t.entity!r} of decision {t.decision} without a carried order" in d


def test_a_carried_trade_of_other_units_is_caught(tmp_path):
    res, _, _ = run_dir(short_world(1), tmp_path)
    lines = [x.model_copy(deep=True) for x in res.journal]
    i = next(k for k, x in enumerate(lines) if any(t.decision < x.decision_id for t in x.trades))
    c = next(c for c in lines[i].carried if any(t.entity == c.entity for t in lines[i].trades))
    c.units *= 2.0
    d = check_journal_lines(rehash(lines)).checks["fills_after_decisions"].detail
    assert f"carried order on {c.entity!r} of decision {c.decision}" in d


def test_a_carried_order_that_vanishes_is_caught(tmp_path):
    """A carried order neither filled, carried on nor cancelled in its line."""
    res, _, _ = run_dir(short_world(24 * 60 + 1), tmp_path)
    lines = [x.model_copy(deep=True) for x in res.journal]
    i, c = next(
        (k, c)
        for k, x in enumerate(lines[:-1])
        for c in x.carried
        if not any((t.entity, t.decision) == (c.entity, c.decision) for t in x.trades)
    )
    key = (c.entity, c.decision)
    nxt = lines[i + 1]
    nxt.carried = [y for y in nxt.carried if (y.entity, y.decision) != key]
    nxt.trades = [t for t in nxt.trades if (t.entity, t.decision) != key]
    d = check_journal_lines(rehash(lines)).checks["fills_after_decisions"].detail
    assert (
        f"line {i}: carried order on {c.entity!r} of decision {c.decision} neither filled, carried on nor "
        in d
    )


def test_turnover_recomputes_with_carried_value_and_a_forged_value_is_caught(tmp_path):
    res, _, _ = run_dir(short_world(1), tmp_path)
    assert check_journal_lines(res.journal).checks["weights_reconcile"].ok
    lines = [x.model_copy(deep=True) for x in res.journal]
    i = next(k for k, x in enumerate(lines) if x.carried and x.target is not None)
    lines[i].carried[0].value += 0.01
    assert "turnover recomputes" in check_journal_lines(rehash(lines)).checks["weights_reconcile"].detail


def test_carried_fill_in_a_skipped_interval_is_accepted(tmp_path):
    w = short_world(1, names=("A", "B"))
    for e in ("A", "B"):
        w.member(e, date(2023, 11, 1), 1.0, known=CAL.close_utc(date(2023, 11, 1)))
    w.member("B", date(2024, 2, 6), 0.0, known=CAL.close_utc(date(2024, 2, 5)))
    w.member("B", date(2024, 2, 7), 1.0, known=CAL.close_utc(date(2024, 2, 6)))
    res, out, path = run_dir(w, tmp_path, universe={"members": {"source": "mkt", "series_id": "members"},
                                                    "min_size": 2})  # fmt: skip
    k = next(i for i, x in enumerate(res.journal) if x.skipped)
    assert res.journal[k].target is None and res.journal[k].trades
    assert check_journal(out).ok, failures(check_journal(out))
    assert check_journal(out, sheet_path=path, with_data=True).ok
    lines = [x.model_copy(deep=True) for x in res.journal]
    lines[k].carried = []
    assert "trades on a decision without a target" in check_journal_lines(rehash(lines)).checks[
        "fills_after_decisions"].detail  # fmt: skip


def test_an_old_carried_fill_beside_a_newer_cancelled_order_is_accepted(tmp_path):
    """B stops: its carried orders fill no more and are cancelled stale; A's go on. And a stale cancellation of
    a carried order names its decision."""
    w = delayed_world(minutes=1, end=date(2024, 3, 28), stop={"B": date(2024, 2, 9)})
    res, out, path = run_dir(w, tmp_path)
    stale = [(i, c) for i, x in enumerate(res.journal) for c in x.cancelled if c.reason == "stale"]
    assert len(stale) >= 2 and all(c.decision is not None for _, c in stale)
    assert any(c.decision < res.journal[i].decision_id for i, c in stale)  # a carried order cancelled stale
    assert check_journal(out).ok, failures(check_journal(out))
    assert check_journal(out, sheet_path=path, with_data=True).ok, failures(
        check_journal(out, sheet_path=path, with_data=True))  # fmt: skip


def test_filled_and_cancelled_is_per_order(tmp_path):
    res, _, _ = run_dir(short_world(1), tmp_path)
    lines = [x.model_copy(deep=True) for x in res.journal]
    i = next(k for k, x in enumerate(lines) if x.trades and x.cancelled == [])
    t = lines[i].trades[0]
    from quant_lab.backtest.journal import CancelLine

    lines[i].cancelled = [CancelLine(entity=t.entity, reason="stale", at=t.fill_at, decision=t.decision)]
    assert f"{t.entity!r} of decision {t.decision} is both filled and cancelled" in check_journal_lines(
        rehash(lines)).checks["fills_after_decisions"].detail  # fmt: skip


def test_a_carried_line_on_an_open_session_is_caught_with_data(tmp_path):
    def forge(lines):
        lines = [x.model_copy(deep=True) for x in lines]
        i = next(k for k, x in enumerate(lines) if x.carried)
        lines[i].carried[0].first_session = CAL.next_session(lines[i].carried[0].first_session)
        return rehash(lines)

    _, out, path = run_dir(short_world(1), tmp_path, lines=forge)
    d = check_journal(out, sheet_path=path, with_data=True).checks["fills_rederived"].detail
    assert "had not closed" in d or "first tradable session" in d


def test_an_unfilled_cancellation_of_a_closed_session_is_caught_with_data(tmp_path):
    """Under carry_closed, an order whose session had closed is carried, never cancelled unfilled."""
    from quant_lab.backtest.journal import CancelLine

    def forge(lines):
        lines = [x.model_copy(deep=True) for x in lines]
        i = next(k for k, x in enumerate(lines[:-1]) if lines[k + 1].carried)
        c = next(c for c in lines[i + 1].carried if c.decision == lines[i].decision_id)
        lines[i + 1].carried.remove(c)
        lines[i + 1].trades = [
            t for t in lines[i + 1].trades if (t.entity, t.decision) != (c.entity, c.decision)
        ]
        lines[i].cancelled.append(CancelLine(entity=c.entity, reason="unfilled", at=lines[i + 1].t_d,
                                             decision=c.decision))  # fmt: skip
        return rehash(lines)

    _, out, path = run_dir(short_world(1), tmp_path, lines=forge)
    d = check_journal(out, sheet_path=path, with_data=True).checks["fills_rederived"].detail
    assert "cancelled (unfilled)" in d and "had closed" in d


def test_a_carried_fill_at_a_corrected_print_is_repriced_like_the_truth(tmp_path):
    """A carried order fills at a print corrected 90 minutes later: re-priced at constant units, the run books
    the truth's equity, and the journal checks with the data."""

    def world(bad: bool):
        w = delayed_world(minutes=1, names=("A",), end=date(2024, 1, 31))
        if bad:
            d = date(2024, 1, 10)
            r = next(r for r in w.rows if r["entity"] == "A" and r["valid_date"] == d)
            true = r["value"]
            r["value"] = true / 2.0  # the first print, half the price
            w.price("A", d, true, known=CAL.close_utc(d) + timedelta(minutes=90), observed=CAL.close_utc(d))
        return w

    bad, truth = world(True), world(False)
    res, out, path = run_dir(bad, tmp_path / "bad")
    oracle, _, _ = run_dir(truth, tmp_path / "truth")
    assert res.counters["fills_repriced"] == 1 and res.counters["orders_carried"] > 0
    fill = next(t for x in res.journal for t in x.trades if t.session == date(2024, 1, 10))
    assert fill.decision < next(
        x.decision_id for x in res.journal if fill in x.trades
    )  # a carried order's fill
    assert res.equity["attribution"].to_numpy() == pytest.approx(
        oracle.equity["attribution"].to_numpy(), rel=1e-12
    )
    assert res.booking_curve[-1][1] == pytest.approx(oracle.booking_curve[-1][1], rel=1e-12)
    c = check_journal(out, sheet_path=path, with_data=True)
    assert c.ok, failures(c)


def test_7beb545_journal_lines_rehash_unchanged():
    from quant_lab.backtest.journal import read_journal

    assert all(line_hash(x) == x.hash for x in read_journal(FIXTURE_7BEB545))


def test_a_cancel_mode_journal_has_no_carried_lines_and_hashes_without_them(tmp_path):
    res, out, _ = run_dir(short_world(1), tmp_path, execution={"unfilled": "cancel"})
    assert not any(x.carried for x in res.journal)
    raw = [json.loads(s) for s in (out / "journal.jsonl").read_text().splitlines()]
    assert all("carried" not in r for r in raw)
    assert check_journal(out).ok


def test_a_carried_order_cancelled_stale_at_an_early_decision_checks_with_data(tmp_path):
    w = delayed_world(minutes=1, names=("A", "B"), end=date(2024, 3, 28))
    gap = set(CAL.sessions_in_range(date(2024, 2, 6), date(2024, 2, 12)))  # five sessions
    w.rows = [r for r in w.rows if not (r["entity"] == "B" and r["valid_date"] in gap)]
    res, out, path = run_dir(w, tmp_path, schedule={"daily": True, "time": "10:00"},
                             execution={"availability": {"cutoff_local": "close"}})  # fmt: skip
    t_ds = {x.t_d for x in res.journal}
    assert any(c.reason == "stale" and c.at in t_ds for x in res.journal for c in x.cancelled)
    assert check_journal(out).ok, failures(check_journal(out))
    c = check_journal(out, sheet_path=path, with_data=True)
    assert c.ok, failures(c)


# --- netted fills: a carried and a new order filling on one print ---------------------------------------------

from pydantic import BaseModel as _BaseModel

from backtest_world import World
from quant_lab.backtest.models import ModelInfo, Prediction, model

SCRIPT: dict[date, dict[str, float]] = {}


class _NoParams(_BaseModel):
    pass


@model
class _Scripted:
    """The scores of ``SCRIPT`` for the decision's session (its UTC date), else every name at 1."""

    info = ModelInfo("test_scripted_scores", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return ""

    def predict(self, ctx):
        return Prediction(SCRIPT.get(ctx.at.date(), {e: 1.0 for e in ctx.universe}))


def halt_world(second: dict[str, float]) -> tuple[World, dict]:
    """A and B on XNYS, closes known a minute late; A does not print on 2024-03-06, so the 2024-03-05 order on
    A is carried at the 2024-03-06 decision and fills with that decision's order on A's 2024-03-07 print. The
    first decision holds both names, the 2024-03-06 decision scores ``second``."""
    days = CAL.sessions_in_range(date(2024, 3, 1), date(2024, 3, 12))
    w = World(("A", "B"), start=days[1], end=days[-1])
    for i, d in enumerate(days):
        c = CAL.close_utc(d)
        for e, g in (("A", 0.99), ("B", 1.01)):  # A falls: each day buys a little more A
            if e == "A" and d == date(2024, 3, 6):
                continue
            w.price(e, d, 100.0 * g**i, known=c if i == 0 else c + timedelta(minutes=1), observed=c)
    SCRIPT.clear()
    SCRIPT[date(2024, 3, 6)] = second
    over = {
        "signal": {"model": {"name": "test_scripted_scores", "version": "1", "params": {}}},
        "kinds": {
            "stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "cost_bp": 10.0}
        },
        "universe": {"static": {"entities": ["A", "B"]}, "min_size": 1},
    }
    return w, over


NETTED = {"same_sign": {"A": 1.0}, "opposite_sign": {"B": 1.0}}


def netted(res, entity="A", session=date(2024, 3, 7)):
    return [t for x in res.journal for t in x.trades if t.entity == entity and t.session == session]


@pytest.mark.parametrize("kind", list(NETTED))
def test_a_carried_and_a_new_order_on_one_print_check(tmp_path, kind):
    w, over = halt_world(NETTED[kind])
    res, out, path = run_dir(w, tmp_path, **over)
    g = netted(res)
    assert len(g) == 2 and len({t.decision for t in g}) == 2
    assert (
        (g[0].units > 0) == (g[1].units > 0) if kind == "same_sign" else (g[0].units > 0) != (g[1].units > 0)
    )
    assert check_journal(out).ok, failures(check_journal(out))
    c = check_journal(out, sheet_path=path, with_data=True)
    assert c.ok, failures(c)


@pytest.mark.parametrize(
    "forge, caught",
    [("cost_onto_one", "fills_after_decisions"), ("value_between", "fills_after_decisions")],
)
def test_a_forged_split_of_a_netted_fill_is_caught(tmp_path, forge, caught):
    w, over = halt_world(NETTED["opposite_sign"])
    res, _, _ = run_dir(w, tmp_path, **over)
    lines = [x.model_copy(deep=True) for x in res.journal]
    i = next(k for k, x in enumerate(lines) if len(netted_in(x)) == 2)
    a, b = netted_in(lines[i])
    if forge == "cost_onto_one":
        a.cost, b.cost = a.cost + b.cost, 0.0
    else:
        a.value, b.value = a.value + 0.5, b.value - 0.5
    assert not check_journal_lines(rehash(lines)).checks[caught].ok


def netted_in(x, entity="A", session=date(2024, 3, 7)):
    return [t for t in x.trades if t.entity == entity and t.session == session]


def test_a_netted_cost_is_the_net_value_times_cost_bp_with_data(tmp_path):
    w, over = halt_world(NETTED["opposite_sign"])

    def forge(lines):
        lines = [x.model_copy(deep=True) for x in lines]
        i = next(k for k, x in enumerate(lines) if len(netted_in(x)) == 2)
        a, b = netted_in(lines[i])
        scale = 2.0  # both costs doubled alike, the costs leg and cash with them: only the data can tell
        extra = (a.cost + b.cost) * (scale - 1.0)
        a.cost, b.cost = a.cost * scale, b.cost * scale
        legs = dict(lines[i].cash.legs)
        legs["costs"] -= extra
        lines[i].cash.legs = legs
        lines[i].cash.end -= extra
        lines[i].equity_end -= extra
        for x in lines[i + 1 :]:
            x.cash.start -= extra
            x.cash.end -= extra
            x.equity_at_decision -= extra
            x.equity_end -= extra
        return rehash(lines)

    _, out, path = run_dir(w, tmp_path, lines=forge, **over)
    c = check_journal(out, sheet_path=path, with_data=True)
    assert "cost" in c.checks["fills_rederived"].detail


def test_traded_value_is_the_net_of_a_netted_fill(tmp_path):
    from quant_lab.backtest.costs import session_cost_terms

    w, over = halt_world(NETTED["opposite_sign"])
    res, _, _ = run_dir(w, tmp_path, **over)
    _, traded = session_cost_terms(res)
    prev = [1.0, *res.equity["attribution"].to_numpy()[:-1]]
    sessions = list(res.equity["session"])
    k = sessions.index(date(2024, 3, 7))
    day = [t for x in res.journal for t in x.trades if t.session == date(2024, 3, 7)]
    want = abs(sum(t.value for t in day if t.entity == "A")) + abs(
        sum(t.value for t in day if t.entity == "B")
    )
    assert traded[k] * prev[k] == pytest.approx(want, rel=1e-12)


# --- carried lines that do not hold -----------------------------------------------------------------------------


def fix_turnover(x):
    from quant_lab.backtest.journal import _exposure_and_turnover

    eq0 = x.equity_at_decision
    held = {e: (p.start / eq0 if eq0 else 0.0) for e, p in x.positions.items()}
    for c in x.carried if eq0 > 0 else ():
        held[c.entity] = held.get(c.entity, 0.0) + c.value / eq0
    g, n, t = _exposure_and_turnover(None if x.target is None else x.target.weights, held)
    x.exposure = x.exposure.model_copy(update={"gross": g, "net": n})
    x.turnover = t


def lives(lines):
    out: dict[tuple, list[int]] = {}
    for i, x in enumerate(lines):
        for c in x.carried:
            out.setdefault((c.entity, c.decision), []).append(i)
    return out


def _forged(lines, how):
    lines = [x.model_copy(deep=True) for x in lines]
    life = lives(lines)
    key, ls = next((k, v) for k, v in life.items() if how not in ("drop_first", "units_early") or len(v) > 1)

    def line_of(i):
        return next(c for c in lines[i].carried if (c.entity, c.decision) == key)

    i0, i1 = ls[0], ls[-1]
    if how == "value_x3":
        line_of(i1).value *= 3.0
        fix_turnover(lines[i1])
    elif how == "duplicate":
        lines[i0].carried.append(line_of(i0).model_copy())
        fix_turnover(lines[i0])
    elif how == "drop_first":
        lines[i0].carried.remove(line_of(i0))
        fix_turnover(lines[i0])
    elif how == "units_early":
        c = line_of(i0)
        c.units *= 2.0
        c.value *= 2.0
        fix_turnover(lines[i0])
    elif how == "units_with_trade":
        line_of(i1).units *= 2.0
        for t in lines[i1].trades:
            if (t.entity, t.decision) == key:
                t.units *= 2.0
    elif how == "drop_with_cancel":
        for i in ls:
            lines[i].carried.remove(line_of(i))
            fix_turnover(lines[i])
        for x in lines:
            x.cancelled = [c for c in x.cancelled if (c.entity, c.decision) != key]
            x.trades = [t for t in x.trades if (t.entity, t.decision) != key]
    return rehash(lines)


@pytest.mark.parametrize("how", ["value_x3", "duplicate", "drop_first", "units_early", "units_with_trade",
                                 "drop_with_cancel"])  # fmt: skip
def test_a_forged_carried_line_is_caught_without_data(tmp_path, how):
    w = delayed_world(minutes=24 * 60 + 1, end=date(2024, 2, 29), stop={"C": date(2024, 2, 9)})
    res, _, _ = run_dir(w, tmp_path)
    c = check_journal_lines(_forged(res.journal, how))
    assert not c.checks["fills_after_decisions"].ok, how


def test_a_cancellation_naming_an_earlier_decision_needs_a_carried_line(tmp_path):
    res, _, _ = run_dir(short_world(1), tmp_path)
    lines = [x.model_copy(deep=True) for x in res.journal]
    i = next(k for k, x in enumerate(lines) if k >= 2 and any(c.decision == k for c in x.cancelled))
    c = next(c for c in lines[i].cancelled if c.decision == i)
    c.decision = i - 2
    d = check_journal_lines(rehash(lines)).checks["fills_after_decisions"].detail
    assert "without a carried line" in d


def test_a_carried_line_whose_fill_was_known_is_caught_with_data(tmp_path):
    """A phantom: an order filled in its own interval also listed as carried at the next decision."""
    from quant_lab.backtest.journal import CarriedLine

    def forge(lines):
        lines = [x.model_copy(deep=True) for x in lines]
        j = next(k for k, x in enumerate(lines[:-2]) if any(t.decision == k for t in x.trades))
        t = next(t for t in lines[j].trades if t.decision == j)
        lines[j].trades.remove(t)  # moved to the next line, through a carried line
        lines[j + 1].trades.insert(0, t)
        lines[j + 1].carried.append(CarriedLine(entity=t.entity, decision=j, units=t.units, first_session=t.session,
                                                value=t.value))  # fmt: skip
        return rehash(lines)

    _, out, path = run_dir(short_world(0), tmp_path, lines=forge)
    d = check_journal(out, sheet_path=path, with_data=True).checks["fills_rederived"].detail
    assert d


def test_orders_carried_counts_no_order_cancelled_stale_at_its_carrying_decision(tmp_path):
    w = delayed_world(minutes=1, names=("A", "B"), end=date(2024, 3, 28))
    gap = set(CAL.sessions_in_range(date(2024, 2, 6), date(2024, 2, 12)))
    w.rows = [r for r in w.rows if not (r["entity"] == "B" and r["valid_date"] in gap)]
    res, _, _ = run_dir(w, tmp_path, schedule={"daily": True, "time": "10:00"},
                        execution={"availability": {"cutoff_local": "close"}})  # fmt: skip
    distinct = {(c.entity, c.decision) for x in res.journal for c in x.carried}
    assert res.counters["orders_carried"] == len(distinct)


def test_a_carried_fill_after_a_corrected_level_checks(tmp_path):
    """Every close known 25 hours late (orders carried), one print ten times too low corrected an hour later:
    the carried trades after the correction are their carried value grown through the corrected level."""
    from quant_lab.backtest.journal import _data_checks, journal_genesis

    days = CAL.sessions_in_range(date(2023, 12, 1), date(2024, 2, 29))
    w = World(("A", "B"), start=date(2024, 1, 2), end=date(2024, 2, 29))
    for k, e in enumerate(w.entities):
        p = 100.0
        for i, d in enumerate(days):
            p *= 1.001 + 0.002 * ((i + k) % 3)  # the names take turns: the book trades every day
            c = CAL.close_utc(d)
            known = c + timedelta(hours=25) if d >= w.start else c
            if e == "A" and d == date(2024, 1, 18):
                w.price(e, d, p / 10, known=known, observed=c)
                w.price(e, d, p, known=known + timedelta(hours=1), observed=c)
            else:
                w.price(e, d, p, known=known, observed=c)
    s = w.sheet(signal={"model": {"name": "constant", "version": "1", "params": {}}},
                portfolio={"score": {}, "long_only": True}, schedule={"daily": True},
                evaluation={"lookahead_check": "off"},
                kinds={"stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close"}})  # fmt: skip
    res = run_backtest(s, w.catalog(), options=RunOptions(ledger=False, statistic=False))
    assert res.counters["orders_carried"] > 0 and res.counters["fills_repriced"] > 0
    assert any(x.levels for x in res.journal)
    g = journal_genesis(res.sheet_hash, res.data_fingerprint)
    c = check_journal_lines(res.journal, last_hash=res.journal[-1].hash, genesis=g)
    assert c.ok, failures(c)
    bad = {
        k: v.detail for k, v in _data_checks(res.journal, w.catalog(), s, res.root_as_of).items() if not v.ok
    }
    assert not bad, bad


def test_a_forged_level_change_is_caught(tmp_path):
    res, _, _ = run_dir(short_world(1), tmp_path)
    lines = [x.model_copy(deep=True) for x in res.journal]
    i = next(k for k, x in enumerate(lines) if any(t.decision < x.decision_id for t in x.trades))
    t = next(t for t in lines[i].trades if t.decision < lines[i].decision_id)
    lines[i].levels = {t.entity: [(0, 1.5)]}
    assert "carried value grown" in check_journal_lines(rehash(lines)).checks["fills_after_decisions"].detail


def _late_world(correct: bool):
    """A and B, every close of the period known 25 hours late; with ``correct``, A's 2024-01-18 print first ten
    times too low, corrected an hour later."""
    days = CAL.sessions_in_range(date(2023, 12, 1), date(2024, 2, 29))
    w = World(("A", "B"), start=date(2024, 1, 2), end=date(2024, 2, 29))
    for k, e in enumerate(w.entities):
        p = 100.0
        for i, d in enumerate(days):
            p *= 1.001 + 0.002 * ((i + k) % 3)
            c = CAL.close_utc(d)
            known = c + timedelta(hours=25) if d >= w.start else c
            if correct and e == "A" and d == date(2024, 1, 18):
                w.price(e, d, p / 10, known=known, observed=c)
                w.price(e, d, p, known=known + timedelta(hours=1), observed=c)
            else:
                w.price(e, d, p, known=known, observed=c)
    s = w.sheet(signal={"model": {"name": "constant", "version": "1", "params": {}}},
                portfolio={"score": {}, "long_only": True}, schedule={"daily": True},
                evaluation={"lookahead_check": "off"},
                kinds={"stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close"}})  # fmt: skip
    return w, s


@pytest.mark.parametrize("fake", [1.5, 0.2])
def test_an_invented_level_change_is_caught_with_data(monkeypatch, fake):
    """A level change the data never had, booked consistently (the journal checks without data): the check with
    data re-derives the level changes from the revisions of booked prints."""
    from quant_lab.backtest.accounting import Ledger
    from quant_lab.backtest.journal import _data_checks, journal_genesis

    w, s = _late_world(correct=False)
    apply0, marks0 = Ledger.apply, Ledger.apply_marks
    done = []

    def bump(led, e, session):
        if not done and e == "A" and session == date(2024, 1, 18):
            i = led._code["A"]
            led._L[i] *= fake
            led._op("L", i, fake)
            done.append(1)

    def apply(led, ev):
        if hasattr(ev, "growth") and hasattr(ev, "session"):
            bump(led, ev.entity, ev.session)
        return apply0(led, ev)

    def apply_marks(led, b):
        for e, session in zip(b.entities, b.sessions, strict=True):
            bump(led, e, session)
        return marks0(led, b)

    monkeypatch.setattr(Ledger, "apply", apply)
    monkeypatch.setattr(Ledger, "apply_marks", apply_marks)
    res = run_backtest(s, w.catalog(), options=RunOptions(ledger=False, statistic=False))
    monkeypatch.undo()
    assert done and any(x.levels for x in res.journal)
    g = journal_genesis(res.sheet_hash, res.data_fingerprint)
    assert check_journal_lines(res.journal, last_hash=res.journal[-1].hash, genesis=g).ok
    c = _data_checks(res.journal, w.catalog(), s, res.root_as_of)
    assert not c["levels_rederived"].ok and "no revision" in c["levels_rederived"].detail


@pytest.mark.parametrize("forge", ["drop", "x1.5", "shift"])
def test_a_forged_recorded_level_change_is_caught_with_data(forge):
    from quant_lab.backtest.journal import _data_checks

    w, s = _late_world(correct=True)
    res = run_backtest(s, w.catalog(), options=RunOptions(ledger=False, statistic=False))
    c = _data_checks(res.journal, w.catalog(), s, res.root_as_of)
    assert c["levels_rederived"].ok, c["levels_rederived"].detail
    lines = [x.model_copy(deep=True) for x in res.journal]
    i = next(k for k, x in enumerate(lines) if x.levels)
    e = next(iter(lines[i].levels))
    m = list(lines[i].levels[e])
    if forge == "drop":
        m.pop(0)
    elif forge == "x1.5":
        m[0] = (m[0][0], m[0][1] * 1.5)
    else:
        m[0] = (m[0][0] + 1, m[0][1])
    lines[i].levels = {**lines[i].levels, e: m} if m else {k: v for k, v in lines[i].levels.items() if k != e}
    assert not _data_checks(rehash(lines), w.catalog(), s, res.root_as_of)["levels_rederived"].ok


def test_a_corrected_first_print_of_a_reused_id_checks_with_data():
    """A name that prints again after the reuse bound is a new instrument; its first print, corrected later,
    moves the ledger's level: the reference records the revision too."""
    from quant_lab.backtest.journal import _data_checks

    days = CAL.sessions_in_range(date(2023, 12, 1), date(2024, 2, 29))
    w = World(("A", "B"), start=date(2024, 1, 2), end=date(2024, 2, 29))
    restart = date(2024, 1, 22)
    for k, e in enumerate(w.entities):
        p = 100.0
        for i, d in enumerate(days):
            p *= 1.001 + 0.002 * ((i + k) % 3)
            if e == "A" and date(2024, 1, 10) <= d < restart:
                continue  # eight sessions without a price: the reuse bound is 6
            c = CAL.close_utc(d)
            if e == "A" and d == restart:
                w.price(e, d, p * 0.7, known=c, observed=c)
                w.price(e, d, p, known=c + timedelta(hours=3), observed=c)
            else:
                w.price(e, d, p, known=c, observed=c)
    s = w.sheet(signal={"model": {"name": "constant", "version": "1", "params": {}}},
                portfolio={"score": {}, "long_only": True}, schedule={"weekly": "wed"},
                evaluation={"lookahead_check": "off"},
                universe={"static": {"entities": ["A", "B"]}, "min_size": 1,
                          "delisting": {"stale_sessions": 2, "reuse_after_sessions": 6}},
                kinds={"stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close"}})  # fmt: skip
    res = run_backtest(s, w.catalog(), options=RunOptions(ledger=False, statistic=False))
    assert res.counters["prices_resumed_as_new"] == 1 and any("A" in x.levels for x in res.journal)
    bad = {
        k: v.detail for k, v in _data_checks(res.journal, w.catalog(), s, res.root_as_of).items() if not v.ok
    }
    assert not bad, bad
