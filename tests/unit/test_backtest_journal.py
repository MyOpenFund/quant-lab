"""The hash-chained journal and its check without data (plan 2b-1, Task 11)."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from backtest_world import MemSeries, World, close_at
from quant_lab.backtest.engine import run_backtest
from quant_lab.backtest.journal import (
    ENTITY_LISTING_MAX,
    JOURNAL_SCHEMA,
    JournalLine,
    check_journal_lines,
    journal_genesis,
    line_hash,
    read_journal,
    write_journal,
)
from quant_lab.backtest.models import ModelInfo, Prediction, model
from quant_lab.data.records import Document, EntityRef
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.knownat import KnownAt
from quant_lab.sources.registry import Catalog

CAL = TradingCalendar("XNYS")
DAYS = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 3, 29))
HIST = CAL.sessions_in_range(date(2023, 11, 1), DAYS[-1])
CHECKS = ("chain", "monotone_decisions", "fills_after_decisions", "weights_reconcile", "positions_recompute",
          "cash_recomputes", "equity_recomputes", "last_hash_bound")  # fmt: skip


class _NoParams(__import__("pydantic").BaseModel):
    pass


def _messy_world() -> World:
    """Two names on random walks, a correction of A's mark known an hour after its close, a late dividend on B
    known three sessions after its ex-date, and a cash rate."""
    rng = np.random.default_rng(11)
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    for e in ("A", "B"):
        p = 100.0
        for d in HIST:
            p *= float(np.exp(rng.normal(0.0005, 0.02)))
            w.price(e, d, p)
    fix = date(2024, 2, 6)  # A's close of Feb 6 corrected before the next print
    a = next(r for r in w.rows if r["entity"] == "A" and r["valid_date"] == fix)
    w.price("A", fix, a["value"] * 1.01, known=close_at(fix) + timedelta(hours=1), observed=close_at(fix))
    w.dividend("B", date(2024, 2, 14), 1.5, known=close_at(date(2024, 2, 20)))
    for d in HIST:
        w.rate(d, 5.0)
    return w


def _messy_sheet(w: World):
    base = {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "dividends": "dividends",
            "splits": "splits", "cost_bp": 20.0}  # fmt: skip
    return w.sheet(
        kinds={"stock": base},
        signal={"model": {"name": "momentum", "version": "1", "params": {"lookback": 10, "skip": 0}}},
        portfolio={"quantile": {"n": 2, "long": "top", "short": "bottom"}},
        cash={"rate": {"source": "mkt", "series_id": "rate", "entity": "cash"}},
        evaluation={"lookahead_check": "off"},
    )


@pytest.fixture(scope="module")
def messy():
    w = _messy_world()
    return run_backtest(_messy_sheet(w), w.catalog())


def _copy(lines: list[JournalLine]) -> list[JournalLine]:
    return [x.model_copy(deep=True) for x in lines]


def rehash(lines: list[JournalLine]) -> list[JournalLine]:
    """Re-chain edited lines (what a forger would do): every check but the chain must still see the edit."""
    out = _copy(lines)
    prev = out[0].prev_hash if out else None
    for x in out:
        x.prev_hash = prev
        x.hash = line_hash(x)
        prev = x.hash
    return out


# --- the brief's tests ---------------------------------------------------------------------------------------


def test_line_fields_and_listing_limit(messy):
    lines = messy.journal
    assert len(lines) == len(messy.decisions)
    first = lines[0]
    assert first.schema_ == JOURNAL_SCHEMA
    assert first.decision_id == 0 and first.t_d == messy.decisions[0].at and first.view_as_of == first.t_d
    assert first.universe.count == 2 and first.universe.entities == ["A", "B"]
    assert first.model.name == "momentum" and first.model.version == "1" and first.refit
    assert first.max_known_at["mkt"] <= first.t_d
    assert first.newest_price_age_hours is not None and first.newest_price_age_hours >= 0.0
    assert first.prediction.count == 2 and len(first.prediction.top5) == 2


def test_universe_over_the_limit_lists_no_entity():
    n = ENTITY_LISTING_MAX + 1
    names = tuple(f"E{i:03d}" for i in range(n))
    days = DAYS[:8]
    w = World(names, start=days[0], end=days[-1])
    for e in names:
        for d in days:
            w.price(e, d, 100.0)
    s = w.sheet(
        signal={"model": {"name": "constant", "version": "1", "params": {}}},
        portfolio={"score": {}, "long_only": True},
        evaluation={"lookahead_check": "off"},
    )
    line = run_backtest(s, w.catalog()).journal[0]
    assert line.universe.count == n and line.universe.entities is None and len(line.universe.hash) == 64


doc_known_at = datetime(2024, 1, 8, 14, 0, tzinfo=UTC)


@model
class _Reader:
    """Reads text in a child view at the document's clock, and a system-knowledge table."""

    info = ModelInfo("test_journal_reader", "1", _NoParams, 0, 0, ("documents",))

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return "state-1"

    def predict(self, ctx):
        if ctx.at > doc_known_at:
            ctx.view.at(doc_known_at).documents("text")
        ctx.view.series("mkt", "meta")
        return Prediction({e: 1.0 for e in ctx.universe})


def _doc() -> Document:
    return Document(
        "d1", EntityRef("ticker", "A"), "report", doc_known_at, KnownAt(doc_known_at, "published", "test")
    )


class _MemText:
    licence = "test"
    name = "text"

    def documents(self):
        return [_doc()]

    def chunks(self, doc_ids=None):
        return []

    def fingerprint(self):
        return []


def test_max_known_at_includes_child_view_reads():
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    for e in ("A", "B"):
        for d in DAYS:
            w.price(e, d, 100.0)
    w.rows.append({**w.rows[0], "series_id": "meta", "known_at": datetime(2029, 1, 1, tzinfo=UTC)})
    cat = Catalog(
        {"mkt": MemSeries(w.rows, name="mkt", system_knowledge={"meta": "test"}), "text": _MemText()}
    )
    s = w.sheet(
        signal={"model": {"name": "test_journal_reader", "version": "1", "params": {}}},
        portfolio={"score": {}, "long_only": True},
        evaluation={"lookahead_check": "off"},
    )
    lines = run_backtest(s, cat).journal
    assert lines[2].t_d > doc_known_at and lines[2].max_known_at["text"] == doc_known_at
    assert "text" not in lines[0].max_known_at  # decision 0 (Jan 2) reads no text
    assert lines[2].system_knowledge_reads == ["mkt:meta"]
    # the system-knowledge read (known in 2029) is listed apart, never as an observation clock
    assert all(t is None or t <= lines[2].t_d for t in lines[2].max_known_at.values())
    assert (
        lines[2].state_fingerprint == "state-1" and lines[2].access_fingerprint != lines[0].access_fingerprint
    )


def test_chain_detects_tampering(messy):
    lines = _copy(messy.journal)
    e = next(iter(lines[2].target.weights))
    lines[2].target.weights[e] += 1e-9
    c = check_journal_lines(lines)
    assert not c.ok and not c.checks["chain"].ok and "line 2" in c.checks["chain"].detail


def test_positions_and_equity_recompute(messy):
    lines = messy.journal
    assert messy.counters.get("late_actions", 0) >= 1  # the world exercises what it claims
    assert any(s[0] == "c" for x in lines for p in x.positions.values() for s in p.steps)
    assert any(x.cash.legs["segment_deltas"] != 0.0 for x in lines)
    assert any(x.cash.legs["costs"] < 0.0 for x in lines)
    assert any(v < 0 for x in lines if x.target for v in x.target.weights.values())  # a short
    c = check_journal_lines(lines, last_hash=lines[-1].hash)
    assert c.ok, {k: v.detail for k, v in c.checks.items() if not v.ok}
    assert set(c.checks) == set(CHECKS) and c.n_lines == len(lines) and c.last_hash == lines[-1].hash
    assert c.checks["positions_recompute"].ok and c.checks["equity_recomputes"].ok


def test_edited_growth_breaks_the_recompute(messy):
    lines = _copy(messy.journal)
    pos = next(p for p in lines[1].positions.values() if p.steps and p.steps[0][0] == "g")
    kind, x = pos.steps[0]
    pos.steps[0] = (kind, x * 1.001)
    c = check_journal_lines(rehash(lines))
    assert c.checks["chain"].ok and not c.checks["positions_recompute"].ok
    assert "line 1" in c.checks["positions_recompute"].detail


def test_genesis_binds_sheet_and_data(messy):
    lines = messy.journal
    assert lines[0].prev_hash == journal_genesis(messy.sheet_hash, messy.data_fingerprint)
    assert journal_genesis(messy.sheet_hash, "0" * 64) != lines[0].prev_hash
    assert check_journal_lines(lines, genesis=lines[0].prev_hash).checks["chain"].ok
    bad = check_journal_lines(lines, genesis=journal_genesis(messy.sheet_hash, "0" * 64))
    assert not bad.checks["chain"].ok and "line 0" in bad.checks["chain"].detail


def test_round_trip(messy, tmp_path):
    lines = messy.journal
    write_journal(lines, tmp_path / "j.jsonl")
    back = read_journal(tmp_path / "j.jsonl")
    assert back == lines and [line_hash(x) for x in back] == [x.hash for x in lines]
    text = (tmp_path / "j.jsonl").read_text(encoding="utf-8")
    assert len(text.splitlines()) == len(lines) and "/home" not in text


# --- adversarial ---------------------------------------------------------------------------------------------


def _edit_each_section():
    def decision(x):
        x.t_d += timedelta(seconds=1)

    def reads(x):
        x.max_known_at["mkt"] -= timedelta(seconds=1)

    def universe(x):
        x.universe.count += 1

    def model_(x):
        x.model.version = "2"

    def prediction(x):
        x.prediction.nan_count += 1

    def portfolio(x):
        x.turnover += 1e-9

    def interval(x):
        x.cash.end += 1e-9

    return [decision, reads, universe, model_, prediction, portfolio, interval]


@pytest.mark.parametrize("edit", _edit_each_section(), ids=lambda f: f.__name__)
def test_tampering_in_each_section_breaks_the_chain(messy, edit):
    lines = _copy(messy.journal)
    edit(lines[3])
    c = check_journal_lines(lines)
    assert not c.checks["chain"].ok and "line 3" in c.checks["chain"].detail


def test_edited_step_breaks_positions_after_rehash(messy):
    lines = _copy(messy.journal)
    i, pos = next((i, p) for i, x in enumerate(lines) for p in x.positions.values()
                  if any(s[0] == "t" for s in p.steps))  # fmt: skip
    j = next(k for k, s in enumerate(pos.steps) if s[0] == "t")
    pos.steps[j] = ("t", pos.steps[j][1] * 1.01)
    c = check_journal_lines(rehash(lines))
    assert c.checks["chain"].ok and not c.checks["positions_recompute"].ok
    assert f"line {i}" in c.checks["positions_recompute"].detail


def test_edited_cash_leg_breaks_cash_after_rehash(messy):
    lines = _copy(messy.journal)
    lines[4].cash.legs["interest"] += 1e-6
    c = check_journal_lines(rehash(lines))
    assert not c.checks["cash_recomputes"].ok and "line 4" in c.checks["cash_recomputes"].detail


def test_next_equity_at_decision_mismatch_breaks_equity(messy):
    lines = _copy(messy.journal)
    lines[5].equity_at_decision *= 1.0 + 1e-6
    c = check_journal_lines(rehash(lines))
    assert not c.checks["equity_recomputes"].ok and "line 5" in c.checks["equity_recomputes"].detail


def test_fill_at_or_before_its_decision_breaks_fills(messy):
    lines = _copy(messy.journal)
    i = next(k for k, x in enumerate(lines) if x.trades)
    lines[i].trades[0].fill_at = lines[i].t_d
    c = check_journal_lines(rehash(lines))
    assert (
        not c.checks["fills_after_decisions"].ok and f"line {i}" in c.checks["fills_after_decisions"].detail
    )
    lines = _copy(messy.journal)
    lines[i].trades[0].observed_at = lines[i].t_d - timedelta(hours=1)
    assert not check_journal_lines(rehash(lines)).checks["fills_after_decisions"].ok


def test_unordered_decisions_break_monotone(messy):
    lines = _copy(messy.journal)
    lines[2].t_d = lines[1].t_d
    c = check_journal_lines(rehash(lines))
    assert not c.checks["monotone_decisions"].ok and "line 2" in c.checks["monotone_decisions"].detail


def test_target_off_by_more_than_tolerance_breaks_weights(messy):
    lines = _copy(messy.journal)
    lines[1].target.cash += 1e-9
    c = check_journal_lines(rehash(lines))
    assert not c.checks["weights_reconcile"].ok and "line 1" in c.checks["weights_reconcile"].detail


def test_wrong_last_hash_breaks_the_binding(messy):
    lines = messy.journal
    c = check_journal_lines(lines, last_hash="0" * 64)
    assert not c.ok and not c.checks["last_hash_bound"].ok and c.checks["chain"].ok
    assert check_journal_lines(lines).checks["last_hash_bound"].ok  # nothing to bind


def test_nan_prediction_is_hashed_as_null_and_round_trips(tmp_path):
    from quant_lab.backtest.journal import prediction_summary

    with_nan = prediction_summary(Prediction({"A": 1.0, "B": math.nan, "C": -1.0}))
    assert with_nan.nan_count == 1 and with_nan.count == 3
    assert [e for e, _ in with_nan.top5] == ["A", "C"] and [e for e, _ in with_nan.bottom5] == ["C", "A"]
    w = _messy_world()
    lines = run_backtest(_messy_sheet(w), w.catalog()).journal
    x = lines[0].model_copy(deep=True)
    x.prediction = with_nan
    x.newest_price_age_hours = math.nan  # a NaN float anywhere is written as null
    x.hash = line_hash(x)
    write_journal([x], tmp_path / "j.jsonl")
    assert "NaN" not in (tmp_path / "j.jsonl").read_text(encoding="utf-8")
    (back,) = read_journal(tmp_path / "j.jsonl")
    assert back.newest_price_age_hours is None and line_hash(back) == x.hash


def test_empty_journal():
    c = check_journal_lines([])
    assert c.ok and c.n_lines == 0 and c.last_hash is None
    g = journal_genesis("a" * 64, "b" * 64)
    assert check_journal_lines([], genesis=g).last_hash == g
    assert check_journal_lines([], genesis=g, last_hash=g).ok
    assert not check_journal_lines([], last_hash="0" * 64).checks["last_hash_bound"].ok


def test_unreadable_journal_line_names_it(tmp_path, messy):
    write_journal(messy.journal[:2], tmp_path / "j.jsonl")
    p = tmp_path / "j.jsonl"
    p.write_text(p.read_text(encoding="utf-8") + "{not json\n", encoding="utf-8")
    with pytest.raises(QuantLabError, match="line 2"):
        read_journal(p)


def test_trades_and_cancellations_are_journaled(messy):
    lines = messy.journal
    trades = [t for x in lines for t in x.trades]
    assert trades and all(t.decision == x.decision_id for x in lines for t in x.trades)
    assert all(t.fill_at > t.decision_at for t in trades)
    assert sum(len(r.trades) for r in messy.intervals) == len(trades)


def test_unfilled_orders_are_journaled_as_cancelled():
    """A's prints of Jan 3 to Jan 9 are known only on Jan 10: decision 0's order on A is still pending at
    decision 1 (Jan 9) and is cancelled there, in decision 0's interval."""
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    late = [d for d in DAYS if date(2024, 1, 3) <= d <= date(2024, 1, 9)]
    for e in ("A", "B"):
        for d in DAYS:
            if e == "A" and d in late:
                w.price(e, d, 100.0, known=close_at(date(2024, 1, 10)), observed=close_at(d))
            else:
                w.price(e, d, 100.0)
    s = w.sheet(
        signal={"model": {"name": "constant", "version": "1", "params": {}}},
        portfolio={"score": {}, "long_only": True},
        evaluation={"lookahead_check": "off"},
    )
    lines = run_backtest(s, w.catalog()).journal
    assert [(c.entity, c.reason, c.at) for c in lines[0].cancelled] == [("A", "unfilled", lines[1].t_d)]
    assert check_journal_lines(lines).ok
