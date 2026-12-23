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
