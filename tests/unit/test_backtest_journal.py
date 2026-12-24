"""The hash-chained journal and its check without data."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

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
CHECKS = ("chain", "monotone_decisions", "reads_before_decision", "universe_and_prediction", "fills_after_decisions",
          "weights_reconcile", "positions_recompute", "cash_recomputes", "equity_recomputes", "last_hash_bound")  # fmt: skip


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
    assert f"line {i}: trade on" in c.checks["fills_after_decisions"].detail
    assert "not after the decision" in c.checks["fills_after_decisions"].detail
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
        execution={"unfilled": "cancel"},  # its session closed: carried otherwise
        evaluation={"lookahead_check": "off"},
    )
    lines = run_backtest(s, w.catalog()).journal
    assert [(c.entity, c.reason, c.at) for c in lines[0].cancelled] == [("A", "unfilled", lines[1].t_d)]
    assert check_journal_lines(lines).ok
    s = w.sheet(
        signal={"model": {"name": "constant", "version": "1", "params": {}}},
        portfolio={"score": {}, "long_only": True},
        evaluation={"lookahead_check": "off"},
    )
    lines = run_backtest(s, w.catalog()).journal  # carry_closed: carried at decision 1, it fills on Jan 10
    assert lines[0].cancelled == [] and [(c.entity, c.decision) for c in lines[1].carried] == [("A", 0)]
    assert any(t.decision == 0 for t in lines[1].trades) and check_journal_lines(lines).ok


# --- review fixes ---------------------------------------------------------------------------------------------

from dataclasses import replace as dc_replace

from quant_lab.backtest import parse_sheet
from quant_lab.backtest.engine import RunOptions
from quant_lab.backtest.journal import (
    TOP_N,
    VALUE_TOL,
    WEIGHTS_TOL,
    CancelLine,
    PositionRecord,
    _reads,
    build_journal,
    prediction_summary,
)
from quant_lab.backtest.universe import members_hash
from quant_lab.pit.view import AccessRecord


def _const_sheet(w: World, **over):
    d = {
        "signal": {"model": {"name": "constant", "version": "1", "params": {}}},
        "portfolio": {"score": {}, "long_only": True},
        "evaluation": {"lookahead_check": "off"},
    }
    d.update(over)
    return w.sheet(**d)


def _members_world() -> World:
    rng = np.random.default_rng(5)
    w = World(("A", "B", "C"), start=DAYS[0], end=DAYS[-1])
    for e in ("A", "B", "C"):
        p = 100.0
        for d in HIST:
            p *= float(np.exp(rng.normal(0.0005, 0.02)))
            w.price(e, d, p)
        w.member(e, date(2023, 11, 1), 1.0)
    w.member("C", date(2024, 2, 5), 0.0)
    return w


def _members_sheet(w: World):
    return w.sheet(
        signal={"model": {"name": "momentum", "version": "1", "params": {"lookback": 10, "skip": 0}}},
        portfolio={"quantile": {"n": 2, "long": "top", "short": "bottom"}},
        universe={"members": {"source": "mkt", "series_id": "members"}},
        evaluation={"lookahead_check": "off"},
    )


def test_prepared_rerun_journal_equals_the_fresh_one_on_a_members_universe():
    w = _members_world()
    s, cat = _members_sheet(w), w.catalog()
    fresh = run_backtest(s, cat)
    again = run_backtest(s, cat, options=RunOptions(prepared=fresh.prepared))
    assert [x.hash for x in again.journal] == [x.hash for x in fresh.journal]
    # the universe is a booking read: the members table is never among the decision's reads
    assert all(r.args[:2] != ("mkt", "members") for dl in fresh.decision_lines for r in dl["tree_log"])
    assert fresh.journal[8].universe.entities == ["A", "B"]


def test_replayed_lines_say_so(messy):
    w = _messy_world()
    again = run_backtest(_messy_sheet(w), w.catalog(),
                         options=RunOptions(replay=messy.predictions, prepared=messy.prepared))  # fmt: skip
    assert not any(x.replayed for x in messy.journal)
    assert all(x.replayed for x in again.journal if x.skipped is None)
    assert check_journal_lines(again.journal).ok
    a, b = messy.journal[1], again.journal[1]
    assert a.prediction == b.prediction and a.access_fingerprint != b.access_fingerprint
    assert a.model_copy(update={"replayed": True}).model_dump(exclude={"hash", "prev_hash", "access_fingerprint",
        "max_known_at", "newest_price_age_hours"}) == b.model_dump(exclude={"hash", "prev_hash",
        "access_fingerprint", "max_known_at", "newest_price_age_hours"})  # fmt: skip


def _detail(lines, check):
    c = check_journal_lines(lines)
    assert c.checks["chain"].ok, c.checks["chain"].detail
    return c.checks[check].detail


def _held_line(lines):
    return next(
        i for i, x in enumerate(lines) if any(s[0] == "g" for p in x.positions.values() for s in p.steps)
    )


def test_growth_steps_must_be_booked_growths(messy):
    lines = _copy(messy.journal)
    i = _held_line(lines)
    e = next(e for e, p in lines[i].positions.items() if any(s[0] == "g" for s in p.steps))
    lines[i].growths[e] = [(d, r * 1.01) for d, r in lines[i].growths[e]]
    assert f"line {i}: {e!r} has growth steps" in _detail(rehash(lines), "positions_recompute")


def _delisting_world() -> World:
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    for e in ("A", "B"):
        for d in DAYS:
            if e == "B" and d > date(2024, 2, 1):
                continue
            w.price(e, d, 100.0)
    return w


def test_delisting_world_checks_and_its_step_matches_the_running_value():
    lines = run_backtest(_const_sheet(_delisting_world()), _delisting_world().catalog()).journal
    assert check_journal_lines(lines).ok
    i, e, j = next((i, e, j) for i, x in enumerate(lines) for e, p in x.positions.items()
                   for j, s in enumerate(p.steps) if s[0] == "d")  # fmt: skip
    edited = _copy(lines)
    p = edited[i].positions[e]
    p.steps[j] = ("d", p.steps[j][1] * 1.5)
    assert f"line {i}: {e!r} is delisted at" in _detail(rehash(edited), "positions_recompute")


@pytest.mark.parametrize("field", ["gross", "net"])
def test_edited_exposure_breaks_weights(messy, field):
    lines = _copy(messy.journal)
    setattr(lines[2].exposure, field, getattr(lines[2].exposure, field) + 1e-6)
    assert "line 2: exposure recomputes" in _detail(rehash(lines), "weights_reconcile")


def test_edited_turnover_breaks_weights(messy):
    lines = _copy(messy.journal)
    lines[2].turnover += 1e-6
    assert "line 2: turnover recomputes" in _detail(rehash(lines), "weights_reconcile")


def test_universe_count_and_hash_match_the_names(messy):
    lines = _copy(messy.journal)
    lines[1].universe.count += 1
    lines[2].universe.entities = ["A", "Z"]
    d = _detail(rehash(lines), "universe_and_prediction")
    assert "line 1: universe count" in d and "line 2: universe hash" in d


def test_target_outside_the_listed_universe_breaks_weights(messy):
    lines = _copy(messy.journal)
    w = lines[1].target.weights
    e = next(iter(w))
    w["ZZZ"] = w.pop(e)
    assert "line 1: target weights outside the universe: ['ZZZ']" in _detail(
        rehash(lines), "weights_reconcile"
    )


def test_reads_after_the_decision_are_refused(messy):
    lines = _copy(messy.journal)
    lines[1].max_known_at["mkt"] = lines[1].t_d + timedelta(seconds=1)
    lines[2].system_knowledge_reads = ["b:x", "a:y"]
    lines[3].mark_age_hours = -1.0
    d = _detail(rehash(lines), "reads_before_decision")
    assert "line 1: source 'mkt'" in d and "line 2: system-knowledge" in d and "line 3: mark_age_hours" in d


def test_unknown_cash_leg_and_negative_cost_break_cash(messy):
    lines = _copy(messy.journal)
    lines[1].cash.legs["bonus"] = 0.0
    i = next(k for k, x in enumerate(lines) if x.trades)
    lines[i].trades[0].cost = -lines[i].trades[0].cost
    d = _detail(rehash(lines), "cash_recomputes")
    assert "line 1: unknown cash legs ['bonus']" in d and f"line {i}: trade on" in d and "negative cost" in d


def test_trade_session_and_cancellation_out_of_their_interval(messy):
    lines = _copy(messy.journal)
    i = next(k for k, x in enumerate(lines) if x.trades)
    lines[i].trades[0].session = lines[i].t_d.date() - timedelta(days=10)
    assert f"line {i}: trade on" in _detail(rehash(lines), "fills_after_decisions")
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    for e in ("A", "B"):
        for d in DAYS:
            if e == "A" and date(2024, 1, 3) <= d <= date(2024, 1, 9):
                w.price(e, d, 100.0, known=close_at(date(2024, 1, 10)), observed=close_at(d))
            else:
                w.price(e, d, 100.0)
    lines = _copy(run_backtest(_const_sheet(w, execution={"unfilled": "cancel"}), w.catalog()).journal)
    assert lines[0].cancelled[0].reason == "unfilled"
    lines[0].cancelled[0].at = lines[0].t_d
    assert "line 0: unfilled cancellation of 'A'" in _detail(rehash(lines), "fills_after_decisions")


def test_prediction_counts_are_consistent(messy):
    lines = _copy(messy.journal)
    lines[1].prediction.nan_count = lines[1].prediction.count + 1
    lines[2].prediction.count = 0
    d = _detail(rehash(lines), "universe_and_prediction")
    assert "line 1: prediction NaN count" in d and "line 2:" in d


def test_first_line_after_the_genesis_is_decision_zero(messy):
    x = messy.journal[0].model_copy(deep=True)
    x.decision_id = 7
    x.hash = line_hash(x)
    c = check_journal_lines([x], genesis=x.prev_hash)
    assert c.checks["chain"].ok and not c.checks["monotone_decisions"].ok
    assert check_journal_lines([x]).checks["monotone_decisions"].ok


def test_a_large_book_with_little_cash_checks():
    """Flat prices, 1e9 of equity in 7 names: cash ends near zero after large trades and its recompute error
    scales on the amounts moved, not on the cash left."""
    names = tuple(f"E{i}" for i in range(7))
    w = World(names, start=DAYS[0], end=DAYS[-1])
    for e in names:
        for d in DAYS:
            w.price(e, d, 100.0)
    d = _const_sheet(w).model_dump(mode="json", by_alias=True)
    d["cash"]["initial_equity"] = 1e9
    lines = run_backtest(parse_sheet(d), w.catalog()).journal
    assert abs(lines[1].cash.end) < 1.0 < abs(lines[1].equity_end)
    c = check_journal_lines(lines)
    assert c.ok, {k: v.detail for k, v in c.checks.items() if not v.ok}


def test_mark_age_is_the_booking_side_age():
    """Closes known two hours after the close: at a Tuesday 16:00 decision the newest mark booked is
    Monday's, known at Monday 18:00, 22 hours earlier; a constant model reads no price."""
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    for e in ("A", "B"):
        for d in DAYS:
            w.price(e, d, 100.0, known=close_at(d) + timedelta(hours=2), observed=close_at(d))
    lines = run_backtest(_const_sheet(w), w.catalog()).journal
    x = lines[1]
    assert x.t_d.weekday() == 1 and x.newest_price_age_hours is None
    assert x.mark_age_hours == 22.0


# --- mutants: one test per check branch ---------------------------------------------------------------------


def test_every_prev_hash_is_linked(messy):
    lines = _copy(messy.journal)
    lines[3].prev_hash = "0" * 64
    lines[3].hash = line_hash(lines[3])
    d = check_journal_lines(lines).checks["chain"].detail
    assert "line 3: prev_hash does not match the previous line's hash" in d


def test_lines_are_written_with_sorted_keys(messy, tmp_path):
    import json

    write_journal(messy.journal[:3], tmp_path / "j.jsonl")
    for raw in (tmp_path / "j.jsonl").read_text(encoding="utf-8").splitlines():
        assert raw == json.dumps(json.loads(raw), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def test_fill_after_the_next_decision_breaks_fills(messy):
    lines = _copy(messy.journal)
    i = next(k for k, x in enumerate(lines[:-1]) if x.trades)
    lines[i].trades[0].fill_at = lines[i + 1].t_d + timedelta(seconds=1)
    assert f"line {i}: trade on" in _detail(rehash(lines), "fills_after_decisions")
    assert "after the next decision" in _detail(rehash(lines), "fills_after_decisions")


def test_trade_of_another_decision_breaks_fills(messy):
    lines = _copy(messy.journal)
    i = next(k for k, x in enumerate(lines) if x.trades)
    lines[i].trades[0].decision = 99
    assert "of decision 99 without a carried order" in _detail(rehash(lines), "fills_after_decisions")
    lines = _copy(messy.journal)
    lines[i].trades[0].decision_at -= timedelta(seconds=1)
    assert f"belongs to decision {lines[i].decision_id} at" in _detail(rehash(lines), "fills_after_decisions")


def test_view_not_at_the_decision_breaks_monotone(messy):
    lines = _copy(messy.journal)
    lines[2].view_as_of -= timedelta(seconds=1)
    assert "line 2: the decision view" in _detail(rehash(lines), "monotone_decisions")


def test_skipped_decision_id_breaks_monotone(messy):
    lines = _copy(messy.journal)
    for x in lines[3:]:
        x.decision_id += 1
    d = _detail(rehash(lines), "monotone_decisions")
    assert "line 3:" in d and "line 4:" not in d


def test_no_target_on_an_unskipped_decision_breaks_weights(messy):
    lines = _copy(messy.journal)
    lines[2].target = None
    assert "line 2: no target" in _detail(rehash(lines), "weights_reconcile")


def test_start_differs_from_the_previous_end(messy):
    lines = _copy(messy.journal)
    i = next(k for k, x in enumerate(lines) if k and any(p.start for p in x.positions.values()))
    p = next(p for p in lines[i].positions.values() if p.start)
    p.start += 1e-3
    p.end += 1e-3 if not any(s[0] == "g" for s in p.steps) else 0.0
    assert f"line {i}:" in _detail(rehash(lines), "positions_recompute")
    assert "starts at" in _detail(rehash(lines), "positions_recompute")


def test_cash_start_differs_from_the_previous_end(messy):
    lines = _copy(messy.journal)
    lines[3].cash.start += 1e-3
    assert "line 3: cash start differs" in _detail(rehash(lines), "cash_recomputes")


def test_trade_value_differs_from_its_step(messy):
    lines = _copy(messy.journal)
    i = next(k for k, x in enumerate(lines) if x.trades)
    lines[i].trades[0].value += 1e-3
    assert f"line {i}: trades on" in _detail(rehash(lines), "cash_recomputes")


def test_costs_leg_differs_from_the_trade_costs(messy):
    lines = _copy(messy.journal)
    i = next(k for k, x in enumerate(lines) if x.trades)
    lines[i].cash.legs["costs"] -= 1e-3
    assert f"line {i}: trade costs" in _detail(rehash(lines), "cash_recomputes")


def test_equity_end_differs_from_the_sum(messy):
    lines = _copy(messy.journal)
    lines[-1].equity_end += 1e-3
    d = _detail(rehash(lines), "equity_recomputes")
    assert f"line {len(lines) - 1}: positions and cash sum to" in d


def test_next_equity_link_alone(messy):
    lines = _copy(messy.journal)
    lines[5].equity_at_decision += 1e-3
    d = _detail(rehash(lines), "equity_recomputes")
    assert "line 4: equity_end" in d and "next decision's equity" in d


def test_weights_tolerance_is_tight(messy):
    assert WEIGHTS_TOL == 1e-12
    lines = _copy(messy.journal)
    lines[1].target.cash += 1e-11
    assert "line 1: weights and cash" in _detail(rehash(lines), "weights_reconcile")
    lines = _copy(messy.journal)
    lines[1].target.cash += 1e-13
    assert "line 1: weights and cash" not in _detail(rehash(lines), "weights_reconcile")


def test_value_tolerance_is_tight(messy):
    lines = _copy(messy.journal)
    lines[-1].equity_end += 100 * VALUE_TOL * abs(lines[-1].equity_end)
    assert not check_journal_lines(rehash(lines)).checks["equity_recomputes"].ok


def test_swapped_lines_break_chain_and_order(messy):
    lines = _copy(messy.journal)
    lines[2], lines[3] = lines[3], lines[2]
    c = check_journal_lines(lines)
    assert not c.checks["chain"].ok and not c.checks["monotone_decisions"].ok


def test_depleted_and_too_small_worlds_check():
    w = World(("A",), start=DAYS[0], end=DAYS[-1])
    for i, d in enumerate(DAYS):
        w.price("A", d, 100.0 if i < 10 else 1.0)
    lines = run_backtest(_const_sheet(w, portfolio={"score": {}, "long_only": True, "gross": 3.0}),
                         w.catalog()).journal  # fmt: skip
    assert lines[-1].skipped == "equity_depleted" and lines[-1].target.weights == {}
    assert check_journal_lines(lines).ok
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    for e in ("A", "B"):
        for d in DAYS:
            w.price(e, d, 100.0)
    lines = run_backtest(_const_sheet(w, universe={"static": {"entities": ["A", "B"]}, "min_size": 3}),
                         w.catalog()).journal  # fmt: skip
    assert all(x.skipped == "universe_too_small" and x.target is None for x in lines)
    assert check_journal_lines(lines).ok


def test_turnover_exposure_and_hash_values(messy):
    first, second = messy.journal[0], messy.journal[1]
    w = first.target.weights
    assert first.exposure.gross == pytest.approx(sum(abs(v) for v in w.values()))
    assert first.exposure.net == pytest.approx(sum(w.values()))
    assert first.turnover == pytest.approx(first.exposure.gross)  # nothing held before decision 0
    held = {e: p.start / second.equity_at_decision for e, p in second.positions.items()}
    w2 = second.target.weights
    assert second.turnover == pytest.approx(
        sum(abs(w2.get(e, 0.0) - held.get(e, 0.0)) for e in set(w2) | set(held))
    )
    assert second.turnover != pytest.approx(second.exposure.gross)
    assert not second.refit and second.state_fingerprint == first.state_fingerprint
    assert first.universe.hash == members_hash(first.universe.entities)
    import hashlib
    import json

    pairs = sorted([e, float(s)] for e, s in messy.predictions[1].scores.items())
    text = json.dumps(pairs, separators=(",", ":"))
    assert second.prediction.hash == hashlib.sha256(text.encode()).hexdigest()


def test_access_fingerprint_covers_method_args_items_and_clock():
    t = datetime(2024, 1, 5, tzinfo=UTC)
    base = AccessRecord("series", ("mkt", "close"), 3, t)
    variants = [base, AccessRecord("panel", ("mkt", "close"), 3, t), AccessRecord("series", ("mkt", "other"), 3, t),
                AccessRecord("series", ("mkt", "close"), 4, t),
                AccessRecord("series", ("mkt", "close"), 3, t - timedelta(seconds=1))]  # fmt: skip
    fps = {_reads([r], t, frozenset(), frozenset())[2] for r in variants}
    assert len(fps) == len(variants)


def test_price_age_counts_only_price_tables():
    t = datetime(2024, 1, 5, 21, tzinfo=UTC)
    log = [AccessRecord("series", ("mkt", "close"), 3, t - timedelta(hours=2)),
           AccessRecord("series", ("mkt", "volume"), 3, t - timedelta(hours=1))]  # fmt: skip
    top, _, _, age = _reads(log, t, frozenset(), frozenset({("mkt", "close")}))
    assert age == 2.0 and top["mkt"] == t - timedelta(hours=1)


def test_unknown_read_argument_is_refused():
    t = datetime(2024, 1, 5, tzinfo=UTC)
    with pytest.raises(QuantLabError, match="journal_unhashable_read"):
        _reads([AccessRecord("series", ("mkt", object()), 3, t)], t, frozenset(), frozenset())


def test_universe_of_exactly_the_limit_is_listed():
    names = tuple(f"E{i:03d}" for i in range(ENTITY_LISTING_MAX))
    days = DAYS[:3]
    w = World(names, start=days[0], end=days[-1])
    for e in names:
        for d in days:
            w.price(e, d, 100.0)
    line = run_backtest(_const_sheet(w), w.catalog()).journal[0]
    assert line.universe.count == ENTITY_LISTING_MAX and line.universe.entities == list(names)


@pytest.mark.parametrize("kind", ["level", "returns"])
def test_price_age_reads_level_and_return_tables(kind):
    """Rows known an hour after the close: momentum at a Tuesday 16:00 decision reads Monday's row, 23 hours
    old, whether the class is a level or a return series."""
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    rng = np.random.default_rng(2)
    for e in ("A", "B"):
        v = 100.0
        for d in HIST:
            r = float(rng.normal(0.0, 0.01))
            v *= 1.0 + r
            add = w.level if kind == "level" else w.ret
            add(
                e,
                d,
                v if kind == "level" else r,
                known=close_at(d) + timedelta(hours=1),
                observed=close_at(d),
            )
    cls = {"kind": "index" if kind == "level" else "return", "source": "mkt", "currency": "USD", kind: kind}
    s = w.sheet(kinds={"x": cls}, signal={"model": {"name": "momentum", "version": "1",
                "params": {"lookback": 5, "skip": 0}}}, evaluation={"lookahead_check": "off"},
                portfolio={"score": {}, "long_only": True})  # fmt: skip
    x = run_backtest(s, w.catalog()).journal[1]
    assert x.t_d.weekday() == 1 and x.newest_price_age_hours == 23.0 and x.mark_age_hours == 23.0


def test_stale_and_end_of_run_cancellations_are_journaled():
    """A's prints stop after Jan 2: decision 1's order on A is cancelled as stale at the Jan 10 close; a run
    cut after decision 2 cancels what is pending at its end."""
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    for e in ("A", "B"):
        for d in DAYS:
            if e == "A" and d > date(2024, 1, 2):
                continue
            w.price(e, d, 100.0)
    # cancel: the order's session closes before the next decision without a price (carried otherwise)
    lines = run_backtest(_const_sheet(w, execution={"unfilled": "cancel"}), w.catalog()).journal
    stale = [(c.entity, c.reason, c.at) for c in lines[1].cancelled]
    assert ("A", "stale", close_at(date(2024, 1, 10))) in stale
    assert check_journal_lines(lines).ok
    carried = run_backtest(_const_sheet(w), w.catalog()).journal  # carried, then cancelled stale as such
    stale = [(c.entity, c.reason, c.decision) for x in carried for c in x.cancelled if c.reason == "stale"]
    assert ("A", "stale", 0) in stale and check_journal_lines(carried).ok
    w = _messy_world()
    cut = run_backtest(_messy_sheet(w), w.catalog(), options=RunOptions(stop_after=2)).journal
    ends = cut[-1].cancelled
    assert ends and {c.reason for c in ends} == {"end_of_run"} and all(c.at == cut[-1].t_d for c in ends)
    assert check_journal_lines(cut).ok


def test_the_journal_is_a_snapshot_of_the_run(messy):
    """Editing the result after the run, or replacing its fields, never changes its journal."""
    w = _messy_world()
    res = run_backtest(_messy_sheet(w), w.catalog())
    hashes = [x.hash for x in messy.journal]
    res.targets[1].weights.clear()
    res.decision_lines[2]["equity"] = 0.0
    res.decision_lines[2]["held"].clear()
    res.intervals[1].trades.clear()
    res.intervals[1].cash_legs["costs"] = 5.0
    next(iter(res.intervals[2].positions.values()))["steps"].clear()
    res.predictions[3].scores.clear()
    res.fits.clear()
    assert [x.hash for x in res.journal] == hashes
    assert [x.hash for x in dc_replace(res, targets={}, sheet_hash="0" * 64).journal] == hashes


def test_non_finite_required_floats_are_refused(messy):
    inputs = dict(messy.journal_inputs)
    lines = list(inputs["decision_lines"])
    lines[1] = dict(lines[1], equity=math.nan)
    with pytest.raises(QuantLabError, match="journal_not_finite") as e:
        build_journal(**{**inputs, "decision_lines": lines})
    assert "decision 1" in str(e.value)


def test_lines_validate_strictly_on_assignment_and_read(messy, tmp_path):
    from pydantic import ValidationError

    x = messy.journal[0].model_copy(deep=True)
    with pytest.raises(ValidationError):
        x.turnover = "0.3"
    with pytest.raises(ValidationError):
        x.decision_id = 3.0
    with pytest.raises(ValidationError):
        x.equity_at_decision = math.inf
    write_journal(messy.journal[:1], tmp_path / "j.jsonl")
    raw = (tmp_path / "j.jsonl").read_text(encoding="utf-8")
    for bad in (raw.replace('"decision_id":0', '"decision_id":0.0'),
                raw.replace(f'"turnover":{messy.journal[0].turnover!r}', '"turnover":"0.3"'),
                raw.replace(f'"equity_end":{messy.journal[0].equity_end!r}', '"equity_end":null')):  # fmt: skip
        assert bad != raw
        (tmp_path / "b.jsonl").write_text(bad, encoding="utf-8")
        with pytest.raises(QuantLabError, match="bad_journal"):
            read_journal(tmp_path / "b.jsonl")


def test_prediction_hash_covers_expected_return_and_uncertainty():
    plain = prediction_summary(Prediction({"A": 1.0, "B": 2.0}))
    er = prediction_summary(Prediction({"A": 1.0, "B": 2.0}, expected_return={"A": 0.01, "B": 0.02}))
    er2 = prediction_summary(Prediction({"A": 1.0, "B": 2.0}, expected_return={"A": 0.01, "B": 0.03}))
    unc = prediction_summary(Prediction({"A": 1.0, "B": 2.0}, uncertainty={"A": 0.1, "B": 0.2}))
    assert len({plain.hash, er.hash, er2.hash, unc.hash}) == 4


def test_top_lists_are_bounded_by_top_n():
    p = prediction_summary(Prediction({f"E{i}": float(i) for i in range(20)}))
    assert len(p.top5) == len(p.bottom5) == TOP_N
    with pytest.raises(__import__("pydantic").ValidationError):
        p.top5 = p.top5 + [("X", 1.0)]


def test_positions_list_only_held_or_stepped_names():
    """B is priced but outside the universe: its marks are in the growths, never in the positions."""
    w = _delisting_world()
    lines = run_backtest(_const_sheet(w, universe={"static": {"entities": ["A"]}}), w.catalog()).journal
    for x in lines:
        for p in x.positions.values():
            assert p.steps or p.start != 0.0 or p.end != 0.0
    assert all("B" not in x.positions for x in lines) and any("B" in x.growths for x in lines)
    assert all("A" in x.positions for x in lines) and check_journal_lines(lines).ok


# --- re-review follow-ups -------------------------------------------------------------------------------------


def _forward_stamped_world() -> World:
    """B's print of each session is known an hour after the previous close, before 00:00 UTC of its session."""
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    for i, d in enumerate(DAYS):
        w.price("A", d, 100.0)
        if i == 0:
            w.price("B", d, 100.0)
        else:
            early = close_at(DAYS[i - 1]) + timedelta(hours=1)
            w.price("B", d, 100.0, known=early, observed=early)
    return w


def test_a_fill_known_before_its_sessions_utc_date_checks():
    w = _forward_stamped_world()
    lines = run_backtest(_const_sheet(w), w.catalog()).journal
    assert any(t.fill_at.date() < t.session for x in lines for t in x.trades)
    c = check_journal_lines(lines)
    assert c.ok, {k: v.detail for k, v in c.checks.items() if not v.ok}


def test_line_zero_after_the_genesis_holds_nothing(messy):
    lines = _copy(messy.journal)
    x = lines[0]
    x.positions["ZZ"] = PositionRecord(start=0.5, steps=[("t", -0.5)], end=0.0)
    x.cash.start -= 0.5
    lines = rehash(lines)
    c = check_journal_lines(lines, genesis=lines[0].prev_hash)
    assert "line 0: 'ZZ' is held before the first decision" in c.checks["positions_recompute"].detail
    assert "held before" not in check_journal_lines(lines).checks["positions_recompute"].detail


def test_target_and_prediction_no_larger_than_the_universe(messy):
    lines = _copy(messy.journal)
    lines[1].universe.count = 1
    lines[1].universe.entities = None  # hidden universe: the sizes still bind
    lines[2].prediction.count = lines[2].universe.count + 1
    d = _detail(rehash(lines), "universe_and_prediction")
    assert "line 1: target lists" in d and "line 2: prediction of" in d


def test_a_decision_without_target_has_no_trades(messy):
    lines = _copy(messy.journal)
    i = next(k for k, x in enumerate(lines) if x.trades)
    lines[i].target, lines[i].skipped = None, "universe_too_small"
    assert f"line {i}: trades on a decision without a target" in _detail(
        rehash(lines), "fills_after_decisions"
    )


def test_top_and_bottom_names_are_consistent(messy):
    lines = _copy(messy.journal)
    lines[1].prediction.top5 = [("NOPE", 5.0)] + lines[1].prediction.top5[1:]
    lines[2].prediction.top5 = lines[2].prediction.top5[::-1]
    lines[3].prediction.bottom5 = [(e, s + 100.0) for e, s in lines[3].prediction.bottom5]
    d = _detail(rehash(lines), "universe_and_prediction")
    assert "line 1: top or bottom names outside the universe" in d
    assert "line 2: top names not sorted" in d and "line 3:" in d


def test_a_name_cancelled_and_filled_in_one_interval_is_refused(messy):
    lines = _copy(messy.journal)
    i = next(k for k, x in enumerate(lines[:-1]) if x.trades)
    t = lines[i].trades[0]
    lines[i].cancelled.append(CancelLine(entity=t.entity, reason="unfilled", at=lines[i + 1].t_d))
    assert f"line {i}: {t.entity!r} is both filled and cancelled" in _detail(
        rehash(lines), "fills_after_decisions"
    )


def test_an_unlisted_small_universe_is_refused(messy):
    lines = _copy(messy.journal)
    lines[1].universe.entities = None
    assert "line 1: a universe of" in _detail(rehash(lines), "universe_and_prediction")


def test_end_of_run_cancellation_only_on_the_last_line(messy):
    lines = _copy(messy.journal)
    lines[1].cancelled.append(CancelLine(entity="A", reason="end_of_run", at=lines[1].t_d))
    assert "line 1: end_of_run cancellation" in _detail(rehash(lines), "fills_after_decisions")


@pytest.mark.parametrize("where", ["at the decision", "after the next decision"])
def test_stale_cancellation_inside_its_interval(messy, where):
    lines = _copy(messy.journal)
    at = lines[1].t_d if where == "at the decision" else lines[2].t_d + timedelta(seconds=1)
    lines[1].cancelled.append(CancelLine(entity="A", reason="stale", at=at))
    assert "line 1: stale cancellation" in _detail(rehash(lines), "fills_after_decisions")


def test_nested_records_validate_strictly(messy):
    from pydantic import ValidationError

    x = messy.journal[1].model_copy(deep=True)
    p = next(iter(x.positions.values()))
    for obj, field, bad in ((p, "start", "0.3"), (x.cash, "end", "1"), (x.target, "cash", "0.5"),
                            (x.universe, "count", 2.0)):  # fmt: skip
        with pytest.raises(ValidationError):
            setattr(obj, field, bad)
    with pytest.raises(ValidationError):
        PositionRecord(start=1.0, steps=[("g", math.nan)], end=1.0)
    with pytest.raises(ValidationError):
        x.equity_end = math.inf


def test_non_finite_steps_and_other_invalid_values_have_their_codes(messy):
    inputs = dict(messy.journal_inputs)
    lines = list(inputs["decision_lines"])
    lines[1] = dict(lines[1], skipped=7)
    with pytest.raises(QuantLabError, match="journal_invalid") as e:
        build_journal(**{**inputs, "decision_lines": lines})
    assert "decision 1" in str(e.value) and "journal_not_finite" not in str(e.value)


def test_a_first_mark_sets_the_mark_age():
    """A's only print is its first one, known at the decision instant: the mark age is 0, not unknown (the
    price-stop refusal, which a one-print file meets, is off)."""
    w = World(("A",), start=DAYS[0], end=DAYS[-1])
    w.price("A", DAYS[0], 100.0)
    off = {"static": {"entities": ["A"]}, "delisting": {"prices_stop_share": None}}
    lines = run_backtest(_const_sheet(w, universe=off), w.catalog()).journal
    assert lines[0].t_d == close_at(DAYS[0]) and lines[0].mark_age_hours == 0.0


def test_a_listed_position_is_held_or_stepped(messy):
    lines = _copy(messy.journal)
    lines[2].positions["QQ"] = PositionRecord(start=0.0, steps=[], end=0.0)
    assert "line 2: 'QQ' is listed but neither held nor stepped" in _detail(
        rehash(lines), "positions_recompute"
    )


# --- re-priced fills and the journal of an older version -------------------------------------------------------

JOURNAL_7BEB545 = Path(__file__).resolve().parents[1] / "fixtures" / "journal_7beb545" / "journal.jsonl"


def test_7beb545_journal_reads_and_checks_without_the_repricing_leg():
    """``fixtures/journal_7beb545`` (see its README): its lines carry no ``repricing`` leg and no ``repriced``
    field, and still read, hash and check."""
    lines = read_journal(JOURNAL_7BEB545)
    assert lines and all("repricing" not in x.cash.legs and not x.repriced for x in lines)
    assert all(line_hash(x) == x.hash for x in lines)
    assert check_journal_lines(lines).ok


def test_an_empty_repriced_field_is_not_written(messy, tmp_path):
    write_journal(messy.journal, tmp_path / "j.jsonl")
    raw = (tmp_path / "j.jsonl").read_text(encoding="utf-8").splitlines()
    assert raw and all('"repriced"' not in x and '"repricing":0.0' in x for x in raw)


def _badprint_lines(when="after_next_print"):
    from backtest_world import badprint_world

    return badprint_world(when).run().journal


@pytest.mark.parametrize("when", ["same_evening", "after_next_print"])
def test_a_repriced_journal_checks(when):
    lines = _badprint_lines(when)
    assert [len(x.repriced) for x in lines] == [1]
    assert check_journal_lines(lines).ok
    (r,) = lines[0].repriced
    assert (r.entity, r.session) == ("A", date(2024, 1, 3))
    assert lines[0].cash.legs["repricing"] == pytest.approx(-(r.d_value + r.d_cost), rel=1e-12)


@pytest.mark.parametrize("field", ["d_value", "d_cost"])
def test_a_tampered_repricing_record_is_caught(field):
    lines = _copy(_badprint_lines())
    i = next(k for k, x in enumerate(lines) if x.repriced)
    setattr(lines[i].repriced[0], field, getattr(lines[i].repriced[0], field) + 1e-6)
    c = check_journal_lines(rehash(lines))
    assert not c.checks["cash_recomputes"].ok and f"line {i}" in c.checks["cash_recomputes"].detail


def test_a_dropped_repricing_record_is_caught():
    lines = _copy(_badprint_lines())
    lines[0].repriced = []
    c = check_journal_lines(rehash(lines))
    assert not c.checks["cash_recomputes"].ok
