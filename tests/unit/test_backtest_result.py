"""The exploratory result ``quant-lab/backtest-result/v1``, its card split, and the run directory."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
from datetime import date, timedelta
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from backtest_world import World, close_at
from ledger_game import LedgerGame, game_sheet, game_world, noise, record_noise
from quant_lab.backtest import jobs
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.backtest.jobs import RUN_FILES, STATUS_SCHEMA, read_status, write_status
from quant_lab.backtest.journal import check_journal, read_journal
from quant_lab.backtest.models import ModelCard, ModelInfo, Prediction, model
from quant_lab.backtest.result import (
    CANCELLED_WARN_SHARE,
    STRATEGY_RESULT_SCHEMA,
    StrategyResult,
    load_strategy_result,
    read_result,
)
from quant_lab.backtest.search import SearchLedger
from quant_lab.backtest.sheet import load_sheet, sheet_hash
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.stats import sidak
from text_world import CARD, TERMS, panel_catalog, panel_data
from text_world import sheet as text_sheet

CAL = TradingCalendar("XNYS")
DAYS = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 3, 29))


class _NoParams(BaseModel):
    pass


def flat_world(entities=("A", "B"), days=DAYS) -> World:
    w = World(entities, start=days[0], end=days[-1])
    for i, e in enumerate(entities):
        p = 100.0
        for k, d in enumerate(days):
            p *= (1.001 + 0.002 * i * (-1) ** k) if k else 1.0
            w.price(e, d, p)
    return w


def constant_sheet(w: World, **over):
    d = {
        "signal": {"model": {"name": "constant", "version": "1", "params": {}}},
        "portfolio": {"score": {}, "long_only": True},
        "schedule": {"weekly": "tue"},
        "evaluation": {"lookahead_check": "off"},
    }
    d.update(over)
    return w.sheet(**d)


def codes(xs):
    return {x.code for x in xs}


def strip(r: StrategyResult, *names: str) -> dict:
    d = r.model_dump(mode="json", by_alias=True)
    for n in names:
        d.pop(n)
    return d


def _cutoff_model(name: str, cutoff: date):
    @model
    class _Dated:
        info = ModelInfo(name, "1", _NoParams, 0, 0, (),
                         ModelCard(name, "a dated test model", cutoff, "test", "trained up to its cutoff"))  # fmt: skip

        def __init__(self, params):
            pass

        def fit(self, ctx, labels):
            return ""

        def predict(self, ctx):
            return Prediction({e: 1.0 for e in ctx.universe})

    return _Dated


_cutoff_model("test_dated_mid", date(2024, 2, 15))
_cutoff_model("test_dated_early", date(2023, 6, 1))
_cutoff_model("test_dated_late", date(2025, 6, 1))


def dated(w, name):
    return constant_sheet(w, signal={"model": {"name": name, "version": "1", "params": {}}})


@pytest.fixture(scope="module")
def base():
    w = flat_world()
    return w, run_backtest(constant_sheet(w), w.catalog())


# --- the result -------------------------------------------------------------------------------------------


def test_exploratory_answer_is_an_indication(base):
    _, res = base
    r = res.result
    assert r.plain.answer == "indication, not a test" and "verdict" not in r.model_dump()
    assert r.label == "exploratory" and r.schema_ == STRATEGY_RESULT_SCHEMA
    assert (
        r.plain.question == "Do past winners keep winning?" and r.plain.lookahead == "look-ahead test not run"
    )
    assert r.plain.what_it_does_not_show


def test_result_metrics_match_the_metrics_of_its_equity(base):
    from quant_lab.backtest.metrics import performance_metrics

    _, res = base
    m = performance_metrics(res.equity, initial_equity=1.0)
    assert res.result.metrics["cagr"] == pytest.approx(m["cagr"])
    assert res.result.metrics["turnover_per_decision"] is not None
    ex = res.result.inference.excess_return
    assert ex is not None and ex.n == len(res.equity) and ex.lrv == "ewc"


def test_card_split_on_encoder_cutoff(
    tmp_path_factory,
):  # measure_score with an encoder cutoff inside the period
    data = panel_data(tmp_path_factory.mktemp("panel"))
    cat = panel_catalog(data)
    vec = cat.get("vec")
    vec.encoder = dataclasses.replace(CARD, release_date=date(2023, 5, 1))
    vec._set = dataclasses.replace(vec._set, card=vec.encoder)
    params = {
        **TERMS,
        "measure": "novelty.embedding",
        "measure_params": {"part": "text", "vector_source": "vec"},
    }
    r = run_backtest(text_sheet(params), cat).result
    assert r.card_split.before.n > 0 and r.card_split.after.n > 0
    assert r.card_split.cutoff == "2023-05-01" and r.card_split.basis == "encoder_release_date"
    assert r.card_split.source == "vec"
    assert r.encoders and r.encoders[0]["effective_cutoff"] == "2023-05-01"


def test_card_split_on_an_encoder_training_cutoff(tmp_path_factory):
    data = panel_data(tmp_path_factory.mktemp("panel_tc"))
    cat = panel_catalog(data)
    vec = cat.get("vec")
    vec.encoder = dataclasses.replace(
        CARD, release_date=date(2023, 6, 1), training_cutoff=date(2023, 5, 1), cutoff_source="the card"
    )
    vec._set = dataclasses.replace(vec._set, card=vec.encoder)
    params = {
        **TERMS,
        "measure": "novelty.embedding",
        "measure_params": {"part": "text", "vector_source": "vec"},
    }
    r = run_backtest(text_sheet(params), cat).result
    assert r.card_split.cutoff == "2023-05-01" and r.card_split.basis == "encoder_training_cutoff"


def test_card_split_on_a_model_card_cutoff():
    w = flat_world()
    r = run_backtest(dated(w, "test_dated_mid"), w.catalog()).result
    s = r.card_split
    assert s.basis == "model_training_cutoff" and s.cutoff == "2024-02-15"
    assert s.before.n + s.after.n == len(DAYS) and s.before.n > 0 and s.after.n > 0
    assert CAL.is_session(date(2024, 2, 15))  # the cutoff session itself is on the before side
    assert s.before.n == sum(d <= date(2024, 2, 15) for d in DAYS)
    assert "card_split_one_sided" not in codes(r.disclosures)


@pytest.mark.parametrize(("name", "empty"), [("test_dated_early", "before"), ("test_dated_late", "after")])
def test_a_cutoff_outside_the_period_leaves_one_side_empty_and_says_so(name, empty):
    w = flat_world()
    r = run_backtest(dated(w, name), w.catalog()).result
    side = getattr(r.card_split, empty)
    other = getattr(r.card_split, "after" if empty == "before" else "before")
    assert side.n == 0 and side.mean is None and side.t is None and side.p is None and side.note
    assert other.n == len(DAYS)
    assert "card_split_one_sided" in codes(r.disclosures)


def test_no_cutoff_gives_no_card_split_and_discloses_it(base):
    _, res = base
    assert res.result.card_split is None and "no_card_cutoff" in codes(res.result.disclosures)


def test_cancelled_warning_follows_its_share(monkeypatch):
    from quant_lab.backtest import result as result_mod

    late = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    for d in CAL.sessions_in_range(date(2023, 11, 1), DAYS[-1]):
        for e in ("A", "B"):
            late.price(e, d, 100.0, known=close_at(d) + timedelta(days=10))
    s = constant_sheet(
        late,
        universe={"static": {"entities": ["A", "B"]}, "delisting": {"stale_sessions": 30}},
        execution={"unfilled": "cancel"},  # carried otherwise: their sessions close before the next decision
    )
    res = run_backtest(s, late.catalog())
    share = res.counters["unfilled_orders"] / res.counters["orders_placed"]
    monkeypatch.setattr(result_mod, "CANCELLED_WARN_SHARE", share)  # more than the share warns, not equal
    assert "most_orders_cancelled" not in codes(result_mod.build_strategy_result(res).warnings)
    monkeypatch.setattr(result_mod, "CANCELLED_WARN_SHARE", share - 1e-9)
    assert "most_orders_cancelled" in codes(result_mod.build_strategy_result(res).warnings)
    carried = run_backtest(s.model_copy(update={"execution": s.execution.model_copy(update={"unfilled": "carry_closed"})}),
                           late.catalog())  # fmt: skip
    assert carried.counters["unfilled_orders"] == 0 and carried.counters["orders_carried"] > 0
    assert "most_orders_cancelled" not in codes(result_mod.build_strategy_result(carried).warnings)


def test_diagnostics_count_universe_exits_and_price_ages():
    w = flat_world()
    w.rows = [r for r in w.rows if not (r["entity"] == "B" and r["valid_date"] > date(2024, 2, 1))]
    mom = {"model": {"name": "momentum", "version": "1", "params": {"lookback": 5, "skip": 0}}}
    dg = run_backtest(constant_sheet(w, signal=mom), w.catalog()).result.diagnostics
    assert dg.universe_exits == 1  # B leaves the tradable universe once its prices go stale
    a = dg.newest_price_age_hours
    assert a.min is not None and 0.0 <= a.min <= a.median <= a.max <= 24.0 * 4


def test_the_plain_box_says_when_the_lookahead_test_was_not_run(base, run_dir):
    line = "whether the model reads ahead: the look-ahead test was not run"
    assert line in base[1].result.plain.what_it_does_not_show
    assert line not in run_dir[2].result.plain.what_it_does_not_show


def test_disclosures():
    w = flat_world()
    w.rows = [r for r in w.rows if not (r["entity"] == "B" and r["valid_date"] > date(2024, 2, 1))]
    r = run_backtest(constant_sheet(w), w.catalog()).result
    assert {"no_costs", "no_cash_rate", "delisting_return_used"} <= codes(r.disclosures)


def test_excess_is_raw_without_a_cash_rate_and_disclosed(base):
    _, res = base
    r = res.result
    assert "excess_is_raw" in codes(r.disclosures)
    w = flat_world()
    for d in DAYS:
        w.rate(d, 5.0)
    rated = run_backtest(
        constant_sheet(w, cash={"rate": {"source": "mkt", "series_id": "rate"}}), w.catalog()
    )
    assert "excess_is_raw" not in codes(rated.result.disclosures)
    assert rated.result.inference.excess_return.mean < res.result.inference.excess_return.mean


def test_warnings_on_skipped_and_cancelled():
    w = flat_world()
    r_all_skipped = run_backtest(constant_sheet(w, universe={"static": {"entities": ["A", "B"]}, "min_size": 5}),
                                 w.catalog()).result  # fmt: skip
    late = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    for d in CAL.sessions_in_range(date(2023, 11, 1), DAYS[-1]):  # every close known ten days late
        for e in ("A", "B"):
            late.price(e, d, 100.0, known=close_at(d) + timedelta(days=10))
    s = constant_sheet(
        late,
        universe={"static": {"entities": ["A", "B"]}, "delisting": {"stale_sessions": 30}},
        execution={"unfilled": "cancel"},  # carried otherwise: their sessions close before the next decision
    )
    res = run_backtest(s, late.catalog())
    r_cancelled = res.result
    assert res.counters["unfilled_orders"] / res.counters["orders_placed"] > CANCELLED_WARN_SHARE
    assert "all_decisions_skipped" in codes(r_all_skipped.warnings) and "most_orders_cancelled" in codes(
        r_cancelled.warnings
    )
    assert "all_decisions_skipped" not in codes(r_cancelled.warnings)


def test_result_json_round_trip_with_none_for_nan(base, tmp_path):
    _, res = base
    r = res.result
    w = flat_world()
    flat = run_backtest(constant_sheet(w, universe={"static": {"entities": ["A", "B"]}, "min_size": 5}),
                        w.catalog()).result  # fmt: skip
    assert flat.metrics["sharpe_naive"] is None  # all cash: a flat curve
    for x in (r, flat):
        text = x.model_dump_json(by_alias=True)
        assert "NaN" not in text and "Infinity" not in text
        (tmp_path / "r.json").write_text(text, encoding="utf-8")
        assert load_strategy_result(tmp_path / "r.json") == x


def test_result_refuses_an_unknown_key_and_nan(base):
    _, res = base
    d = res.result.model_dump(mode="json", by_alias=True)
    with pytest.raises(ValidationError):
        StrategyResult.model_validate({**d, "verdict": "yes"})
    with pytest.raises(ValidationError):
        StrategyResult.model_validate({**d, "metrics": {**d["metrics"], "cagr": float("nan")}})


def test_load_refuses_another_file(tmp_path):
    (tmp_path / "x.json").write_text('{"schema": "quant-lab/result/v1"}', encoding="utf-8")
    with pytest.raises(QuantLabError, match="bad_result"):
        load_strategy_result(tmp_path / "x.json")


def test_first_release_gap_is_zero_on_first_releases_and_on_a_correction_but_shows_a_late_print():
    w = flat_world()
    clean = run_backtest(constant_sheet(w), w.catalog()).result.curves
    # only the financing spread on the float-small negative cash a fill at a later price leaves
    assert clean.first_release_gap.max_abs == pytest.approx(0.0, abs=1e-8)
    d = date(2024, 2, 7)
    old = next(r for r in w.rows if r["entity"] == "A" and r["valid_date"] == d)
    w.price("A", d, old["value"] * 1.05, known=close_at(d) + timedelta(days=2))  # corrected two days later
    fixed = run_backtest(constant_sheet(w), w.catalog()).result.curves
    # the correction is attributed to the session it corrects, as the latest returns place it
    assert fixed.first_release_gap.max_abs == pytest.approx(0.0, abs=1e-8)
    assert fixed.booking_final == pytest.approx(fixed.attribution_final)
    w = flat_world()
    w.rows = [r for r in w.rows if not (r["entity"] == "A" and r["valid_date"] == d)]
    w.price("A", d, old["value"] * 1.05, known=close_at(d) + timedelta(days=2), observed=close_at(d))
    late = run_backtest(constant_sheet(w), w.catalog()).result.curves
    assert (
        late.first_release_gap.max_abs > 1e-4
    )  # a late first print is never booked: the next growth spans it


@pytest.mark.parametrize("lag", [0, 1])
def test_first_release_gap_is_zero_when_closes_are_known_after_the_close(lag):
    # closes known an hour after the close instant: the positions are those at each session's mark, not
    # those at the close instant (which still hold the previous session's fills)
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    for i, e in enumerate(("A", "B")):
        p = 100.0
        for k, d in enumerate(DAYS):
            p *= (1.001 + 0.002 * i * (-1) ** k) if k else 1.0
            w.price(e, d, p, known=close_at(d) + timedelta(hours=lag))
    res = run_backtest(constant_sheet(w), w.catalog())
    gap = res.result.curves.first_release_gap
    # what remains is the financing spread (here the whole financing leg: the sheet has no cash rate) on the
    # negative cash of fills at a later price than sized
    financing = sum(rec.cash_legs["financing"] for rec in res.intervals)
    assert gap.final == pytest.approx(financing, rel=1e-6, abs=1e-14)
    assert gap.max_abs == pytest.approx(abs(financing), rel=1e-6, abs=1e-14)


def test_first_release_gap_unavailable_names_no_absolute_path(monkeypatch):
    from quant_lab.backtest import result as result_mod

    def broken(res):
        raise QuantLabError("no_returns", "cannot read /home/someone/data/close.csv")

    monkeypatch.setattr(result_mod, "first_release_curve", broken)
    w = flat_world()
    r = run_backtest(constant_sheet(w), w.catalog()).result
    note = next(d for d in r.disclosures if d.code == "first_release_gap_unavailable")
    assert note.message == "[no_returns] cannot read <path>"
    assert r.curves.first_release_gap is None


@model
class _Wave:
    """Long-short scores that change with the decision date."""

    info = ModelInfo("test_wave", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return ""

    def predict(self, ctx):
        import math

        k = ctx.at.toordinal() // 7
        return Prediction({e: math.sin(1.7 * (i + 1) * (k + 1)) for i, e in enumerate(sorted(ctx.universe))})


def test_first_release_gap_is_zero_when_a_delisted_holdings_stale_mark_is_corrected():
    """B stops printing after 2024-02-01 and is delisted while held; its 2/1 close is corrected (+10 %) while it is
    delisted, then its later closes arrive as a late backfill. With no spread and no borrow, the gap is zero."""
    import numpy as np

    pre = CAL.sessions_in_range(date(2023, 11, 1), date(2023, 12, 29))
    ents = ("A", "B", "C", "D")
    w = World(ents, start=DAYS[0], end=DAYS[-1])
    rng = np.random.default_rng(3)
    stop, backfill = date(2024, 2, 1), close_at(date(2024, 2, 20)) + timedelta(hours=3)
    for e in ents:
        p = 100.0
        for d in pre + DAYS:
            p *= float(np.exp(rng.normal(0.0005, 0.02)))
            if e == "B" and d == stop:
                w.price(e, d, p, known=close_at(d) + timedelta(hours=1))
                w.price(e, d, p * 1.1, known=close_at(date(2024, 2, 14)))  # corrected while delisted
            elif e == "B" and d > stop:
                w.price(e, d, p * 1.1, known=max(close_at(d) + timedelta(hours=1), backfill))
            else:
                w.price(e, d, p, known=close_at(d) + timedelta(hours=1))
    for d in (pre + DAYS)[::5]:
        w.rate(d, 5.0)
    s = constant_sheet(
        w,
        signal={"model": {"name": "test_wave", "version": "1", "params": {}}},
        portfolio={"quantile": {"n": 2, "long": "top", "short": "bottom"}},
        cash={"rate": {"source": "mkt", "series_id": "rate", "entity": "cash"}, "short_borrow_bp": 0,
              "financing_spread_bp": 0},
    )  # fmt: skip
    res = run_backtest(s, w.catalog())
    assert res.counters["delistings"] == 1
    assert res.result.curves.first_release_gap.final == pytest.approx(0.0, abs=1e-12)


# --- the run directory ------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    w = flat_world()
    root = tmp_path_factory.mktemp("rd")
    res = run_backtest(
        constant_sheet(w, evaluation={}), w.catalog(), options=RunOptions(out_dir=root / "run")
    )
    return root, root / "run", res


def test_run_dir_files_and_status_has_no_pnl(run_dir):
    _, run, res = run_dir
    st = read_status(run)
    assert all((run / f).exists() for f in RUN_FILES) and not {"equity", "pnl", "return"} & set(
        read_status(run)
    )
    assert st["schema"] == STATUS_SCHEMA and st["state"] == "completed" and st["error"] is None
    assert st["done"] == st["total"]
    assert "out_dir_ignored" not in codes(res.disclosures)
    assert sorted(p.name for p in run.iterdir()) == sorted(RUN_FILES)


def test_result_has_no_absolute_paths(run_dir):
    tmp_path, _, _ = run_dir
    files = ("result.json", "journal.jsonl", "status.json", "sheet.yaml")
    assert all(str(tmp_path) not in (tmp_path / "run" / f).read_text() for f in files)
    assert all(os.uname().nodename not in (tmp_path / "run" / f).read_text() for f in files)


def test_result_binds_journal_last_hash(run_dir):
    _, run, res = run_dir
    r = load_strategy_result(run / "result.json")
    assert r.journal.last_hash == read_journal(run / "journal.jsonl")[-1].hash
    assert r.journal.lines == len(res.journal) and r.journal.check["ok"]
    assert r == res.result and r.lookahead_test["status"] == "passed"
    assert r.plain.lookahead.startswith("look-ahead test passed")


def test_equity_parquet_and_sheet_yaml(run_dir):
    import pandas as pd

    _, run, res = run_dir
    eq = pd.read_parquet(run / "equity.parquet")
    assert list(eq["attribution"]) == pytest.approx(list(res.equity["attribution"]))
    assert "first_release" in eq.columns
    again = load_sheet(run / "sheet.yaml")
    assert sheet_hash(again) == res.sheet_hash


def test_double_run_results_differ_only_in_run_id_and_created_at():
    # unrecorded, so the search counts do not move (test_backtest_evaluate checks the recorded case)
    w = flat_world()
    off = RunOptions(ledger=False)
    a = run_backtest(constant_sheet(w), w.catalog(), options=off).result
    b = run_backtest(constant_sheet(w), w.catalog(), options=off).result
    assert a.run_id != b.run_id
    assert strip(a, "run_id", "created_at") == strip(b, "run_id", "created_at")


def test_a_failed_run_writes_a_failed_status(tmp_path):
    w = flat_world()
    s = constant_sheet(w, signal={"model": {"name": "test_raises", "version": "1", "params": {}}})
    with pytest.raises(RuntimeError):
        run_backtest(s, w.catalog(), options=RunOptions(out_dir=tmp_path / "run"))
    st = read_status(tmp_path / "run")
    assert st["state"] == "failed" and st["phase"] == "decisions" and "boom" in st["error"]
    assert str(tmp_path) not in (tmp_path / "run" / "status.json").read_text()


def test_a_failed_run_into_a_completed_run_dir_removes_the_old_files(tmp_path):
    w = flat_world()
    out = tmp_path / "run"
    run_backtest(constant_sheet(w), w.catalog(), options=RunOptions(out_dir=out))
    assert check_journal(out).ok
    s = constant_sheet(w, signal={"model": {"name": "test_raises", "version": "1", "params": {}}})
    with pytest.raises(RuntimeError):
        run_backtest(s, w.catalog(), options=RunOptions(out_dir=out))
    assert sorted(p.name for p in out.iterdir()) == ["status.json"]  # the old run's files are gone
    assert read_status(out)["state"] == "failed"
    with pytest.raises(QuantLabError, match="run_not_completed"):
        check_journal(out)


def test_journal_check_refuses_a_run_dir_whose_status_is_not_completed(run_dir, tmp_path):
    import shutil

    copy = tmp_path / "run"
    shutil.copytree(run_dir[1], copy)
    for state in ("running", "failed"):
        write_status(copy, state, "writing", 1, 4, None)
        with pytest.raises(QuantLabError, match=rf"run_not_completed.*{state}"):
            check_journal(copy)
    write_status(copy, "completed", "done", 1, 1, None)
    assert check_journal(copy).ok


def test_out_dir_on_a_file_is_a_coded_error(tmp_path):
    w = flat_world()
    f = tmp_path / "file"
    f.write_text("x", encoding="utf-8")
    with pytest.raises(QuantLabError, match="bad_out_dir"):
        run_backtest(constant_sheet(w), w.catalog(), options=RunOptions(out_dir=f))
    assert f.read_text(encoding="utf-8") == "x"


def test_out_dir_under_a_file_or_on_a_dangling_link_is_a_coded_error(tmp_path):
    w = flat_world()
    f = tmp_path / "file"
    f.write_text("x", encoding="utf-8")
    os.symlink(tmp_path / "nowhere", tmp_path / "dangling")
    for out in (f / "sub", tmp_path / "dangling"):
        with pytest.raises(QuantLabError, match="bad_out_dir"):
            run_backtest(constant_sheet(w), w.catalog(), options=RunOptions(out_dir=out))


def test_a_failed_status_that_cannot_be_written_keeps_the_run_error(tmp_path, monkeypatch):
    w = flat_world()
    s = constant_sheet(w, signal={"model": {"name": "test_raises", "version": "1", "params": {}}})
    real = jobs.write_status

    def flaky(directory, state, *a, **k):
        if state == "failed":
            raise OSError("disk full")
        return real(directory, state, *a, **k)

    monkeypatch.setattr(jobs, "write_status", flaky)
    with pytest.raises(RuntimeError, match="boom"):
        run_backtest(s, w.catalog(), options=RunOptions(out_dir=tmp_path / "run"))


def test_a_dir_with_run_files_but_no_quant_lab_status_is_not_cleared(tmp_path):
    w = flat_world()
    out = tmp_path / "mine"
    out.mkdir()
    (out / "result.json").write_text("my own file", encoding="utf-8")
    with pytest.raises(QuantLabError, match="bad_out_dir"):
        run_backtest(constant_sheet(w), w.catalog(), options=RunOptions(out_dir=out))
    assert sorted(p.name for p in out.iterdir()) == ["result.json"]
    assert (out / "result.json").read_text(encoding="utf-8") == "my own file"


def test_a_dir_with_other_files_only_is_run_into(tmp_path):
    w = flat_world()
    out = tmp_path / "notes"
    out.mkdir()
    (out / "notes.txt").write_text("n", encoding="utf-8")
    run_backtest(constant_sheet(w), w.catalog(), options=RunOptions(out_dir=out))
    assert sorted(p.name for p in out.iterdir()) == sorted([*RUN_FILES, "notes.txt"])


def test_the_running_status_is_written_before_old_files_are_removed(run_dir, tmp_path, monkeypatch):
    import shutil

    out = tmp_path / "run"
    shutil.copytree(run_dir[1], out)
    seen = []
    real_status, real_clear = jobs.write_status, jobs.clear_run_files
    monkeypatch.setattr(
        jobs, "write_status", lambda d, st, *a, **k: seen.append(st) or real_status(d, st, *a, **k)
    )
    monkeypatch.setattr(jobs, "clear_run_files", lambda d, **k: seen.append("clear") or real_clear(d, **k))
    w = flat_world()
    run_backtest(constant_sheet(w), w.catalog(), options=RunOptions(out_dir=out))
    assert seen[:2] == ["running", "clear"]


def test_a_second_run_into_a_locked_dir_is_refused(run_dir, tmp_path):
    import shutil
    import threading

    out = tmp_path / "run"
    shutil.copytree(run_dir[1], out)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    held, release = threading.Event(), threading.Event()

    def holder():
        with jobs.run_lock(out):
            held.set()
            release.wait(30)

    t = threading.Thread(target=holder)
    t.start()
    try:
        assert held.wait(30)
        w = flat_world()
        with pytest.raises(QuantLabError, match="run_in_progress"):
            run_backtest(constant_sheet(w), w.catalog(), options=RunOptions(out_dir=out))
    finally:
        release.set()
        t.join(30)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before  # untouched, the lock file gone
    run_backtest(constant_sheet(w), w.catalog(), options=RunOptions(out_dir=out))  # free again


@pytest.mark.parametrize("swap", ["sheet.yaml", "equity.parquet"])
def test_a_mixed_run_dir_fails_the_check(tmp_path, swap):
    import shutil

    w = flat_world()
    a, b = tmp_path / "a", tmp_path / "b"
    run_backtest(constant_sheet(w), w.catalog(), options=RunOptions(out_dir=a))
    run_backtest(constant_sheet(w, portfolio={"score": {}, "long_only": True, "gross": 0.5}), w.catalog(),
                 options=RunOptions(out_dir=b))  # fmt: skip
    assert check_journal(b).ok
    shutil.copy(a / swap, b / swap)
    c = check_journal(b)
    name = {"sheet.yaml": "sheet_bound", "equity.parquet": "equity_bound"}[swap]
    assert not c.ok and not c.checks[name].ok


@pytest.mark.parametrize(
    "body",
    [
        {"schema": STATUS_SCHEMA, "phase": "done", "done": 1, "total": 1},
        {"schema": STATUS_SCHEMA, "state": "running", "done": 1, "total": 1},
        {"schema": STATUS_SCHEMA, "state": "done", "phase": "done", "done": 1, "total": 1},
    ],
)
def test_a_status_without_its_state_or_phase_is_bad_status(run_dir, tmp_path, body):
    import shutil

    out = tmp_path / "run"
    shutil.copytree(run_dir[1], out)
    (out / "status.json").write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(QuantLabError, match="bad_status"):
        check_journal(out)
    with pytest.raises(QuantLabError, match="bad_status"):
        read_status(out)


def test_a_dangling_status_link_is_bad_status(run_dir, tmp_path):
    import shutil

    out = tmp_path / "run"
    shutil.copytree(run_dir[1], out)
    (out / "status.json").unlink()
    os.symlink(tmp_path / "nowhere.json", out / "status.json")
    with pytest.raises(QuantLabError, match="bad_status"):
        check_journal(out)


@model
class _Raises:
    info = ModelInfo("test_raises", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return ""

    def predict(self, ctx):
        raise RuntimeError("boom in /some/abs/path/model.py")


# --- status -----------------------------------------------------------------------------------------------


def test_write_status_is_atomic(tmp_path, monkeypatch):
    write_status(tmp_path, "running", "decisions", 1, 10, None)
    assert read_status(tmp_path)["done"] == 1
    assert [p.name for p in tmp_path.iterdir()] == ["status.json"]  # the temp file is gone

    def crash(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(jobs.os, "replace", crash)
    with pytest.raises(OSError):
        write_status(tmp_path, "running", "decisions", 2, 10, None)
    assert read_status(tmp_path)["done"] == 1  # the old status stands
    assert [p.name for p in tmp_path.iterdir()] == ["status.json"]


def test_status_error_names_no_absolute_path(tmp_path):
    body = write_status(tmp_path, "failed", "decisions", 0, 1, "RuntimeError: boom in /home/someone/m.py")
    assert body["error"] == "RuntimeError: boom in <path>" == read_status(tmp_path)["error"]


def test_sheet_document_leaves_source_configs_out():
    from backtest_world import sheet_dict
    from quant_lab.backtest import parse_sheet
    from quant_lab.backtest.jobs import sheet_document

    d = sheet_document(parse_sheet(sheet_dict(mkt_path="/home/someone/data/p.csv")))
    assert d["sources"]["mkt"] == {"kind": "files", "name": "series"}
    assert "/home/" not in json.dumps(d)


def test_status_refuses_a_bad_state(tmp_path):
    with pytest.raises(QuantLabError, match="bad_status"):
        write_status(tmp_path, "paused", "decisions", 0, 1, None)


def test_status_keys_are_progress_only(tmp_path):
    write_status(tmp_path, "running", "decisions", 0, 3, None)
    assert set(json.loads((tmp_path / "status.json").read_text())) == {
        "schema", "state", "phase", "done", "total", "error", "updated_at"
    }  # fmt: skip


def test_corrections_of_the_current_mark_are_counted_held_or_not():
    """A close corrected before the next close is a correction of the current mark: counted for a held name
    (A) and for a name never held (C, priced but outside the universe)."""
    w = flat_world(("A", "B", "C"))
    for e, d in (("A", date(2024, 2, 7)), ("C", date(2024, 2, 13))):
        old = next(r for r in w.rows if r["entity"] == e and r["valid_date"] == d)
        w.price(e, d, old["value"] * 1.01, known=close_at(d) + timedelta(hours=2))  # before the next close
    res = run_backtest(constant_sheet(w, universe={"static": {"entities": ["A", "B"]}}), w.catalog())
    assert res.counters["corrections_booked"] == 2 and res.counters.get("older_corrections", 0) == 0
    assert res.result.diagnostics.corrections_booked == 2


def test_delistings_count_held_positions_only():
    w = flat_world()
    w.rows = [r for r in w.rows if not (r["entity"] == "B" and r["valid_date"] > date(2024, 2, 1))]
    held = run_backtest(constant_sheet(w), w.catalog()).result.diagnostics
    assert held.delistings == 1
    w2 = flat_world(("A", "B"))
    w2.rows = [r for r in w2.rows if not (r["entity"] == "B" and r["valid_date"] > date(2024, 2, 1))]
    s = constant_sheet(w2, universe={"static": {"entities": ["A"]}})  # B priced, never held
    assert run_backtest(s, w2.catalog()).result.diagnostics.delistings == 0


# --- observed_status and the run lock ------------------------------------------------------------------------


def _running(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    write_status(d, "running", "nulls", 7, 20)
    return d


def test_observed_status_without_a_lock_file_is_interrupted(tmp_path):
    pytest.importorskip("fcntl")
    d = _running(tmp_path)
    body = jobs.observed_status(d)
    assert body["state"] == "failed" and body["error"] == jobs.INTERRUPTED
    assert not (d / jobs.LOCK_FILE).exists()  # the probe never creates the lock file


def test_observed_status_keeps_a_left_lock_file(tmp_path):
    pytest.importorskip("fcntl")
    d = _running(tmp_path)
    (d / jobs.LOCK_FILE).write_text("")
    assert jobs.observed_status(d)["state"] == "failed"
    assert (d / jobs.LOCK_FILE).exists()  # nor removes it


def test_a_run_completing_during_the_probe_reads_completed(tmp_path, monkeypatch):
    d = _running(tmp_path)

    def completes_then_probes(directory):
        write_status(d, "completed", "done", 20, 20)  # the run finished and released its lock in between
        return False

    monkeypatch.setattr(jobs, "_lock_held", completes_then_probes)
    body = jobs.observed_status(d)
    assert body["state"] == "completed" and "written_state" not in body


def test_without_fcntl_the_status_is_as_written(tmp_path, monkeypatch):
    d = _running(tmp_path)
    monkeypatch.setattr(jobs, "fcntl", None)
    assert jobs.observed_status(d)["state"] == "running"


def test_an_unreadable_lock_file_leaves_the_status_as_written(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    d = _running(tmp_path)
    (d / jobs.LOCK_FILE).write_text("")
    real_open = os.open

    def refuse(path, *a, **k):
        if str(path).endswith(jobs.LOCK_FILE):
            raise PermissionError("no")
        return real_open(path, *a, **k)

    monkeypatch.setattr(jobs.os, "open", refuse)
    assert jobs._lock_held(d) is None and jobs.observed_status(d)["state"] == "running"


def test_run_lock_waits_out_a_probe(tmp_path, monkeypatch):
    """A probe's shared lock held when a run starts does not refuse it: the run retries, and the probe lets go
    during the first pause (released there, deterministically, not by a timer)."""
    fcntl = pytest.importorskip("fcntl")
    d = tmp_path / "run"
    d.mkdir()
    (d / jobs.LOCK_FILE).write_text("")
    fd = os.open(d / jobs.LOCK_FILE, os.O_RDONLY)
    fcntl.flock(fd, fcntl.LOCK_SH)
    pauses = []

    def pause(seconds):
        if not pauses:
            fcntl.flock(fd, fcntl.LOCK_UN)
        pauses.append(seconds)

    monkeypatch.setattr(jobs.time, "sleep", pause)
    with jobs.run_lock(d):
        assert len(pauses) == 1
    os.close(fd)


def test_run_lock_reopens_a_lock_file_unlinked_under_it(tmp_path, monkeypatch):
    """A start colliding with a finishing run locks the inode the finisher unlinked: it opens the path again."""
    pytest.importorskip("fcntl")
    d = tmp_path / "run"
    d.mkdir()
    real_stat = jobs.os.stat
    calls = []

    def stat(path, *a, **k):
        st = real_stat(path, *a, **k)
        if str(path).endswith(jobs.LOCK_FILE) and not calls:
            calls.append(1)
            return os.stat_result((st.st_mode, st.st_ino + 1, *tuple(st)[2:]))  # another inode: orphaned
        return st

    monkeypatch.setattr(jobs.os, "stat", stat)
    monkeypatch.setattr(jobs.time, "sleep", lambda s: None)
    with jobs.run_lock(d):
        assert calls == [1]
    assert not jobs._HELD_LOCKS


def test_run_lock_without_flock_support_is_a_coded_error(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    import errno
    import types

    def flock(fd, op):
        raise OSError(errno.EINVAL, "no locks here")

    stub = types.SimpleNamespace(flock=flock, LOCK_EX=2, LOCK_NB=4, LOCK_SH=1, LOCK_UN=8)
    monkeypatch.setattr(jobs, "fcntl", stub)
    d = tmp_path / "run"
    d.mkdir()
    with pytest.raises(QuantLabError, match="lock_unsupported"), jobs.run_lock(d):
        pass
    assert not jobs._HELD_LOCKS


def test_observed_status_probes_again_when_the_status_moved(tmp_path, monkeypatch):
    """The re-read shows a newer running status: the run is alive and wrote since; the probe runs again."""
    d = _running(tmp_path)
    answers = iter([False, True])

    def probe(directory):
        held = next(answers)
        if not held:
            write_status(d, "running", "nulls", 8, 20)  # the live run moved on
        return held

    monkeypatch.setattr(jobs, "_lock_held", probe)
    body = jobs.observed_status(d)
    assert body["state"] == "running" and body["done"] == 8


def test_the_probe_cannot_tell_on_an_orphaned_lock_file(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    d = _running(tmp_path)
    (d / jobs.LOCK_FILE).write_text("")
    real_stat = jobs.os.stat

    def stat(path, *a, **k):
        st = real_stat(path, *a, **k)
        return (
            os.stat_result((st.st_mode, st.st_ino + 1, *tuple(st)[2:]))
            if str(path).endswith(jobs.LOCK_FILE)
            else st
        )

    monkeypatch.setattr(jobs.os, "stat", stat)
    assert jobs._lock_held(d) is None and jobs.observed_status(d)["state"] == "running"


def test_run_lock_still_refuses_a_held_directory(tmp_path):
    fcntl = pytest.importorskip("fcntl")
    d = tmp_path / "run"
    d.mkdir()
    (d / jobs.LOCK_FILE).write_text("")
    fd = os.open(d / jobs.LOCK_FILE, os.O_RDONLY)
    fcntl.flock(fd, fcntl.LOCK_SH)
    try:
        with pytest.raises(QuantLabError, match="run_in_progress"), jobs.run_lock(d):
            pass
    finally:
        os.close(fd)


def test_the_plain_box_names_data_reasons_in_words():
    from quant_lab.backtest.result import _cannot_answer

    assert _cannot_answer(["too_few_observations", "bankrupt"], stated={"bankrupt"}) == (
        "; cannot answer: too few observations"
    )
    assert _cannot_answer(["bankrupt"], stated={"bankrupt"}) == "; the run cannot answer"
    assert _cannot_answer([], stated=set()) == ""


# --- reading a result later: read_result -----------------------------------------------------------------------

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


@pytest.fixture
def ledger_game(tmp_path):
    return LedgerGame(tmp_path)


def _sidak(r) -> str:
    """The plain line after its conclusion sentence: the Šidák p on today's count and the run's confidence line."""
    return r.plain.split(". ", 1)[1]


def test_new_results_carry_their_ledger_run(ledger_game):
    r = ledger_game.first
    assert r.result.ledger == {"run_id": r.ledger["run_id"], "prefix_hash": r.ledger["prefix_hash"]}
    assert run_backtest(game_sheet(ledger_game.w, 0), ledger_game.cat,
                        options=RunOptions(ledger=False)).result.ledger is None  # fmt: skip


def test_first_of_twenty_runs_is_out_of_date(ledger_game):  # 19 variants recorded after it
    r = read_result(ledger_game.dirs[0], ledger=ledger_game.ledger)
    s, first = r.since, ledger_game.first.evaluation
    assert (s.status, s.runs_after, s.variants_after, s.counts) == ("runs_after", 19, 19, "n_eff")
    assert s.corrected_p_then == first.decision["analytic_p_corrected"]
    assert s.n_eff_then == first.search.n_eff
    assert s.corrected_p_now == sidak(first.registered.p_one_sided, s.n_eff_now)
    assert s.corrected_p_now > s.corrected_p_then
    assert "runs_recorded_after" in {n.code for n in r.notices}
    assert _sidak(r).startswith(f"Šidák p on today's count {s.corrected_p_now:.4g} (on the count then "
                              f"{s.corrected_p_then:.4g}; at the run: recorded {s.corrected_p_then:.4g} by Šidák); "
                              "older technical line, kept for the audit: ")  # fmt: skip
    assert s.corrected_p_recorded == s.corrected_p_then and s.correction_recorded == "sidak"
    assert "then_differs_from_recorded" not in {n.code for n in r.notices}
    assert r.plain.endswith(ledger_game.first.result.plain.confidence)


def test_ledger_wide_counts(ledger_game):
    ledger_game.run_other_family(5)
    s = read_result(ledger_game.dirs[0], ledger=ledger_game.ledger).since
    assert (s.ledger_runs_after, s.ledger_variants_after, s.variants_after) == (24, 24, 19)
    assert s.ledger_wide_corrected_p_now >= s.corrected_p_now


def test_last_run_is_current(ledger_game):
    r = read_result(ledger_game.dirs[-1], ledger=ledger_game.ledger)
    assert r.since.status == "current" and "runs_recorded_after" not in {n.code for n in r.notices}
    assert r.since.corrected_p_now == r.since.corrected_p_then == r.result.decision["analytic_p_corrected"]
    assert ", unchanged since the run (at the run: recorded " in r.plain


def test_show_carries_the_runs_search_disclosures(ledger_game):
    r = read_result(ledger_game.dirs[-1], ledger=ledger_game.ledger)
    notes = {n.code: n for n in r.notices}
    assert notes["ledger_not_default"].message.startswith("at the run: ")  # the game's ledger is its own


def test_an_identical_series_in_another_family_is_a_rename(ledger_game):
    from datetime import datetime

    import pandas as pd

    from quant_lab.backtest.search import series_file_of

    first = ledger_game.first
    df = pd.read_parquet(ledger_game.ledger / series_file_of(first.ledger["run_id"]))
    df = df[df["statistic"].notna()]
    dates = [datetime.fromisoformat(x) for x in df["date"]]
    other = game_sheet(ledger_game.w, 0, family="elsewhere",
                       signal={"model": {"name": "momentum", "version": "1", "params": {"lookback": 40, "skip": 0}}})  # fmt: skip
    record_noise(SearchLedger(ledger_game.ledger), other, df["statistic"].to_numpy(dtype=float), dates)
    r = read_result(ledger_game.dirs[0], ledger=ledger_game.ledger)
    assert r.since.renamed == {"family": "elsewhere", "variants": 1, "by": "series"}
    note = {n.code: n for n in r.notices}["variant_in_other_family"]
    assert "stored series" in note.message and "(1 variant)" in note.message
    assert "(the stored series is also in family 'elsewhere'" in r.plain


def test_show_on_a_missing_directory_or_file_names_it(tmp_path):
    with pytest.raises(QuantLabError, match="no run directory 'nowhere'"):
        read_result(tmp_path / "nowhere")
    (tmp_path / "empty").mkdir()
    with pytest.raises(QuantLabError, match="no result.json in the run directory 'empty'"):
        read_result(tmp_path / "empty")


def test_a_rerun_adds_a_run_not_a_variant(ledger_game):
    ledger_game.run(0)
    s = read_result(ledger_game.dirs[-2], ledger=ledger_game.ledger).since
    assert (s.runs_after, s.variants_after, s.n_eff_now == s.n_eff_then) == (1, 0, True)


def test_sheet_yaml_is_never_read(ledger_game):
    (ledger_game.dirs[0] / "sheet.yaml").write_text("tampered: true\n", encoding="utf-8")
    assert read_result(ledger_game.dirs[0], ledger=ledger_game.ledger).since.status == "runs_after"


def test_ledger_without_the_run(tmp_path, ledger_game):
    s = read_result(ledger_game.dirs[0], ledger=tmp_path / "empty").since
    assert s.status == "run_not_in_ledger" and s.corrected_p_now is None


def test_truncated_ledger_is_ledger_changed(ledger_game):
    f = ledger_game.ledger / "entries.jsonl"
    lines = f.read_text(encoding="utf-8").splitlines(keepends=True)
    f.write_text("".join(lines[:-3]), encoding="utf-8")
    r = read_result(ledger_game.dirs[-1], ledger=ledger_game.ledger)
    assert r.since.status == "ledger_changed" and _sidak(r).startswith(
        "Šidák p not available (ledger changed)"
    )


def test_ledger_off_is_not_checked(ledger_game):
    assert read_result(ledger_game.dirs[0], ledger="off").since.status == "not_checked"


def test_an_unrecorded_run_is_not_recorded(tmp_path):
    w = game_world()
    out = tmp_path / "r"
    run_backtest(game_sheet(w, 0), w.catalog(), options=RunOptions(ledger=False, out_dir=out))
    assert read_result(out).since.status == "not_recorded"


def test_a_directory_not_completed_is_refused(tmp_path):
    write_status(tmp_path / "f", "failed", "decisions", 0, 1, error="boom")
    with pytest.raises(QuantLabError, match="run_not_completed"):
        read_result(tmp_path / "f")


def test_net_leg_result_recomputed_on_variants(tmp_path):
    from backtest_world import index_book_world

    w = index_book_world(gross=2.0, years=2, drift_annual=0.08, selection_annual=0.05, n_names=10,
                         idio_annual=0.05)  # fmt: skip
    led = tmp_path / "ledger"
    first = w.real(w.sheet(family="lb"), ledger=led, out_dir=tmp_path / "r0")
    assert first.evaluation.decision["analytic_leg"] == "net_leg"
    for k in range(1, 4):
        record_noise(SearchLedger(led), w.sheet(seed=k, family="lb"), noise(k))
    s = read_result(tmp_path / "r0", ledger=led).since
    assert s.counts == "variants" and (s.n_eff_then, s.n_eff_now) == (1.0, 4.0)
    assert s.corrected_p_now == sidak(first.evaluation.net_leg.judged.p_one_sided, 4)
    assert s.corrected_p_then == first.evaluation.decision["analytic_p_corrected"]


def _copy_fixture(name: str, dst: Path) -> Path:
    shutil.copytree(FIXTURES / name, dst / name, ignore=shutil.ignore_patterns("README"))
    return dst / name


def test_7beb545_run_directory(tmp_path):
    """A run directory and its ledger written by 7beb545 (no ledger run id in the result, the DSR route, a long-only
    book whose plain leg stands): matched by content, read on its two variants."""
    run = _copy_fixture("run_7beb545", tmp_path)
    r = read_result(run, ledger=_copy_fixture("ledger_7beb545", tmp_path))
    assert r.result.ledger is None and r.result.decision["correction"] == "dsr"
    s = r.since
    assert s.status == "current" and s.counts == "variants" and s.n_eff_now == s.n_eff_then == 2.0
    assert s.corrected_p_now == sidak(r.result.registered["p_one_sided"], 2)
    notes = {n.code: n for n in r.notices}
    assert {"run_matched_by_content", "then_differs_from_recorded"} <= set(notes)
    assert notes["run_matched_by_content"].count == 1
    assert (
        s.corrected_p_recorded == r.result.decision["analytic_p_corrected"] and s.correction_recorded == "dsr"
    )
    assert _sidak(r).startswith(f"Šidák p {s.corrected_p_now:.4g}, unchanged since the run (at the run: recorded "
                              f"{s.corrected_p_recorded:.4g} by the deflated Sharpe ratio")  # fmt: skip
    assert json.loads(json.dumps(r.to_dict()))["since"]["status"] == "current"


FIXTURE_RUN_ID = (
    "20261223T134543-1dbaab2d72264723"  # the second run of ledger_7beb545, the one run_7beb545 wrote
)


def test_7beb545_matches_its_own_run(tmp_path, monkeypatch):
    from quant_lab.backtest import result as result_mod

    run = _copy_fixture("run_7beb545", tmp_path)
    led = _copy_fixture("ledger_7beb545", tmp_path)
    seen = {}
    real = result_mod._match_by_content

    def spy(entries, res):
        out = real(entries, res)
        seen["match"] = out
        return out

    monkeypatch.setattr(result_mod, "_match_by_content", spy)
    read_result(run, ledger=led)
    assert seen["match"][0] == FIXTURE_RUN_ID and seen["match"][2] == 1


@pytest.mark.parametrize("drop", [1, 2])
def test_an_old_result_on_a_truncated_ledger_is_ledger_changed(tmp_path, drop):
    """The run's completion lost (its start stays), or both its entries lost (the ledger's first entry is the
    result's): the ledger changed, the run is not missing from another ledger."""
    run = _copy_fixture("run_7beb545", tmp_path)
    led = _copy_fixture("ledger_7beb545", tmp_path)
    f = led / "entries.jsonl"
    lines = f.read_text(encoding="utf-8").splitlines(keepends=True)
    f.write_text("".join(lines[:-drop]), encoding="utf-8")
    assert read_result(run, ledger=led).since.status == "ledger_changed"


def _as_old(run_dir: Path) -> None:
    """Remove the result's ledger identity, as results written before it lack it."""
    f = run_dir / "result.json"
    body = json.loads(f.read_text(encoding="utf-8"))
    body.pop("ledger")
    f.write_text(json.dumps(body), encoding="utf-8")


def test_content_match_of_two_identical_runs_takes_the_right_one(ledger_game):
    rerun = ledger_game.run(0)  # the first variant again: one sheet hash, one fingerprint, one series
    for d in (ledger_game.dirs[0], ledger_game.dirs[-1]):
        _as_old(d)
    first = read_result(ledger_game.dirs[0], ledger=ledger_game.ledger)
    again = read_result(ledger_game.dirs[-1], ledger=ledger_game.ledger)
    assert first.since.status == "runs_after" and first.since.ledger_runs_after == 20
    assert again.since.status == "current" and again.since.ledger_runs_after == 0
    assert again.since.corrected_p_then == rerun.evaluation.decision["analytic_p_corrected"]


def test_a_run_completed_after_is_not_current(ledger_game):
    """A run started before the read run completed and completed after it: the ledger moved."""
    book = SearchLedger(ledger_game.ledger)
    rid = book.start(game_sheet(ledger_game.w, 900), data_fingerprint="fp", model_code_version={})
    last = ledger_game.run(901)
    from ledger_game import NOISE_DATES, _Stat

    v = noise(900)
    book.complete(rid, returns=__import__("pandas").Series(v, index=list(NOISE_DATES[: v.size])),
                  statistic=_Stat("excess_return", "session", NOISE_DATES[: v.size], v))  # fmt: skip
    s = read_result(ledger_game.dirs[-1], ledger=ledger_game.ledger).since
    assert last.ledger["recorded"] and s.status == "runs_after"
    assert (s.ledger_runs_after, s.completed_after) == (0, 1)


def test_a_renamed_variant_headlines_the_whole_ledger(ledger_game):
    book = SearchLedger(ledger_game.ledger)
    record_noise(book, game_sheet(ledger_game.w, 0, family="renamed"), noise(0))  # the first variant, renamed
    r = read_result(ledger_game.dirs[0], ledger=ledger_game.ledger)
    assert r.since.renamed == {"family": "renamed", "variants": 1, "by": "variant"}
    assert _sidak(r).startswith(f"Šidák p on the whole ledger's count {r.since.ledger_wide_corrected_p_now:.4g} "
                              "(the variant is also in family 'renamed'")  # fmt: skip


def test_a_whole_ledger_twin_reads_the_whole_ledger(ledger_game):
    record_noise(SearchLedger(ledger_game.ledger), game_sheet(ledger_game.w, 0, family="*"), noise(0))
    r = read_result(ledger_game.dirs[0], ledger=ledger_game.ledger)
    assert r.since.renamed["family"] is None
    note = {n.code: n for n in r.notices}["variant_in_other_family"]
    assert "the whole ledger" in note.message and "None" not in note.message


def test_an_unreadable_middle_line_is_ledger_changed(ledger_game):
    f = ledger_game.ledger / "entries.jsonl"
    lines = f.read_text(encoding="utf-8").splitlines(keepends=True)
    lines[3] = "{not json\n"
    f.write_text("".join(lines), encoding="utf-8")
    r = read_result(ledger_game.dirs[0], ledger=ledger_game.ledger)
    assert r.since.status == "ledger_changed" and "ledger_unreadable" in {n.code for n in r.notices}


def test_a_result_without_hypothesis_names_the_registered_quantity(tmp_path):
    w = game_world()
    out = tmp_path / "r"
    led = tmp_path / "ledger"
    run_backtest(game_sheet(w, 0, hypothesis=None), w.catalog(), options=RunOptions(ledger=led, out_dir=out))
    r = read_result(out, ledger=led)
    assert _sidak(r).startswith("Šidák p of the registered quantity ")
    assert (
        "no corrected p recorded (no hypothesis)" in r.plain and "corrected p " not in _sidak(r).split("(")[0]
    )


def test_correlated_variants_correct_over_n_eff_below_n(tmp_path):
    g = LedgerGame(tmp_path, between=4, correlated=True)
    s = read_result(g.dirs[0], ledger=g.ledger).since
    assert s.counts == "n_eff" and 1.0 < s.n_eff_now < 6.0  # six variants, correlated
    assert s.corrected_p_now == sidak(g.first.evaluation.registered.p_one_sided, s.n_eff_now)


def test_a_run_dir_whose_model_is_not_installed_is_not_called_a_mismatch(tmp_path, monkeypatch):
    from quant_lab.backtest.models import base

    w = flat_world()
    run_backtest(constant_sheet(w), w.catalog(), options=RunOptions(out_dir=tmp_path / "a"))
    monkeypatch.setattr(
        base, "params_dump", lambda name, version, params: None
    )  # the model not installed here
    c = check_journal(tmp_path / "a")
    assert not c.checks["sheet_bound"].ok
    assert (
        c.checks["sheet_bound"].detail
        == "model 'constant' version '1' not installed: cannot verify the sheet hash"
    )
    with pytest.raises(QuantLabError, match=r"^\[model_not_installed\]"):
        check_journal(tmp_path / "a", sheet_path=tmp_path / "a" / "sheet.yaml", with_data=True)


def test_an_old_whole_ledger_result_matches_its_run(tmp_path):
    """A family "*" result without its ledger identity: its family runs are the ledger's runs."""
    w = game_world()
    led, out = tmp_path / "ledger", tmp_path / "r"
    record_noise(SearchLedger(led), game_sheet(w, 5, family="other"), noise(5))
    run_backtest(game_sheet(w, 0, family="*"), w.catalog(), options=RunOptions(ledger=led, out_dir=out))
    _as_old(out)
    r = read_result(out, ledger=led)
    assert r.since.status == "current" and "run_matched_by_content" in {n.code for n in r.notices}


# --- the conclusion -----------------------------------------------------------------------------------------


def test_every_result_carries_its_conclusion(base):
    _, res = base
    r = res.result
    c = r.conclusion
    assert c is not None and c["label"] == "exploratory" and c["computed_later"] is False
    assert r.plain.gain_text == c["gain"]["text"] and r.plain.conclusion_text == c["text"]
    d = r.model_dump(mode="json", by_alias=True)
    assert list(d["plain"])[:3] == ["question", "gain_text", "conclusion_text"]  # the two answers first


def test_a_cut_run_cannot_answer():
    w = flat_world()
    cut = run_backtest(constant_sheet(w, hypothesis={"quantity": "excess_return", "direction": "greater"}),
                       w.catalog(), options=RunOptions(stop_after=5))  # fmt: skip
    c = cut.result.conclusion
    assert c["status"] == "cannot_answer" and c["case"] == "evaluation_not_run"
    assert cut.result.plain.conclusion_text == c["text"]


def test_a_result_without_a_conclusion_still_loads():
    old = Path(__file__).parents[1] / "fixtures" / "rundir_8063f1a"
    found = list(old.rglob("result.json"))
    assert found
    r = load_strategy_result(found[0])
    assert r.conclusion is None and r.plain.gain_text is None and r.plain.conclusion_text is None


def test_useful_gain_changed_is_a_search_notice():
    from quant_lab.backtest.result import SEARCH_NOTICE_CODES

    assert "useful_gain_changed" in SEARCH_NOTICE_CODES


# --- reading a result later: the conclusion at the run and on today's count -------------------------------------


def _rundir(name: str, dst: Path) -> Path:
    shutil.copytree(FIXTURES / name, dst / name, ignore=shutil.ignore_patterns("README"))
    return dst / name


def test_show_computes_block_for_8063f1a(tmp_path):
    """A result written before results concluded: the block is built from its stored fields, its sheet's useful
    gain, and no volatility, mean or reference return (not stored then)."""
    d = _rundir("rundir_8063f1a", tmp_path)
    r = read_result(d / "run", ledger=d / "ledger")
    assert r.result.conclusion is None  # the result as written
    c, n = r.conclusion, r.conclusion["numbers"]
    assert c["computed_later"] is True and c["label"] == "exploratory"
    assert (n["useful_gain"], n["useful_gain_source"]) == (0.01, "sheet")  # its sheet.yaml, at the default
    assert n["volatility_annual"] is None and n["volatility_needed"] is None
    g = c["gain"]
    assert (
        g["net_annual"] is None and g["reference_compounded"] is None and g["vs_reference_compounded"] is None
    )
    assert g["text"].startswith("Does it make money? No: ") and "Does it beat cash? No: " in g["text"]
    d0 = r.result.decision
    assert n["corrected_p"] == d0["analytic_p_corrected"]
    assert n["detectable_annual"] == pytest.approx(r.result.mde["excess_return"]["annualised"], rel=1e-12)
    assert n["tries"] == r.result.search["counts"]["family_variants"] == 4
    assert c["status"] == "cannot_conclude"
    now = r.conclusion_now
    assert r.since.status == "current" and now["status"] == c["status"] and now["numbers"]["tries"] == 4
    assert r.plain.startswith("Cannot conclude after 4 tries, at the run and today. Šidák p ")


def test_show_without_the_runs_sheet_uses_the_default_useful_gain(tmp_path):
    d = _rundir("rundir_8063f1a", tmp_path)
    (d / "run" / "sheet.yaml").unlink()
    n = read_result(d / "run", ledger=d / "ledger").conclusion["numbers"]
    assert (n["useful_gain"], n["useful_gain_source"]) == (0.01, "default")


def test_show_ignores_a_sheet_that_is_not_the_runs(tmp_path):
    """A sheet.yaml edited after the run is not the run's sheet: its useful gain is not read."""
    d = _rundir("rundir_8063f1a", tmp_path)
    f = d / "run" / "sheet.yaml"
    f.write_text(f.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")  # same sheet: still read
    assert read_result(d / "run", ledger="off").conclusion["numbers"]["useful_gain_source"] == "sheet"
    text = f.read_text(encoding="utf-8")
    import yaml

    body = yaml.safe_load(text)
    body.setdefault("evaluation", {})["useful_gain"] = 0.05
    f.write_text(yaml.safe_dump(body), encoding="utf-8")
    n = read_result(d / "run", ledger="off").conclusion["numbers"]
    assert (n["useful_gain"], n["useful_gain_source"]) == (0.01, "default")


def test_show_7beb545(tmp_path):
    """A run of 7beb545 without a hypothesis, recorded in no ledger: cannot answer, and nothing to restate today."""
    d = _rundir("rundir_7beb545", tmp_path)
    r = read_result(d / "run", ledger=tmp_path / "ledger")
    c = r.conclusion
    assert c["status"] == "cannot_answer" and c["computed_later"] is True
    assert [x["code"] for x in c["reasons"]] == ["no_hypothesis"]
    assert r.conclusion_now is None
    assert r.plain.startswith("At the run: cannot answer; today: not known (")


@pytest.fixture(scope="module")
def flipped(tmp_path_factory):
    """Sharpe 1.5 over 3 years, the shuffle test at 20 draws (shuffle p 1/21: too few to pass), then at the 200 it asks for:
    seed 4 is significant on its own (net leg p 0.0087, shuffle p 1/201); 30 noise variants of its family are recorded
    after it."""
    from conclusion_world import edge_world
    from conclusion_world import run as world_run

    root = tmp_path_factory.mktemp("flip")
    w, s = edge_world(1.5, 3, vol_annual=0.05, seed=4, draws=20, family="flip")
    few = world_run(w, s, ledger=root / "ledger").result
    w, s = edge_world(1.5, 3, vol_annual=0.05, seed=4, draws=200, family="flip")
    res = world_run(w, s, ledger=root / "ledger", out_dir=root / "run", workers=2).result
    book = SearchLedger(root / "ledger")
    for k in range(1, 31):
        record_noise(book, s.model_copy(update={"seed": 100 + k}), noise(k))
    return few, res, root


def test_the_draws_a_waiting_run_asks_for_settle_it(flipped):
    """Decision of 2026-12-29: a pass on 20 draws waits for 200, and the run that makes them is the same try."""
    few, res, _ = flipped
    c = few.conclusion
    assert (c["status"], c["case"]) == ("cannot_answer", "null_draws_too_few_to_pass")
    assert few.decision["null_p"] == pytest.approx(1 / 21) and not few.decision["attainable"]
    assert c["next"][0]["action"] == "run the shuffle test with 200 draws" and not c["next"][0]["new_try"]
    assert res.conclusion["status"] == "significant" and res.conclusion["numbers"]["tries"] == 1


def test_show_today_flips_status(flipped):
    _, res, root = flipped
    assert res.conclusion["status"] == "significant"
    r = read_result(root / "run", ledger=root / "ledger")
    assert r.conclusion == res.conclusion  # the stored block, unchanged
    now, s = r.conclusion_now, r.since
    assert s.counts == "variants" and s.n_eff_now == 31.0
    assert now["status"] == "cannot_conclude" and now["computed_later"] is True
    assert (now["numbers"]["count"], now["numbers"]["tries"]) == (31.0, 31)
    assert now["numbers"]["corrected_p"] == s.corrected_p_now
    assert now["numbers"]["useful_gain"] == res.conclusion["numbers"]["useful_gain"]
    assert now["numbers"]["volatility_annual"] == res.conclusion["numbers"]["volatility_annual"]
    assert r.plain.startswith("At the run: significant after 1 try; today: cannot conclude after 31 tries. ")
    off = read_result(root / "run", ledger="off")
    assert off.conclusion_now is None and off.conclusion == res.conclusion
    assert off.plain.startswith("At the run: significant after 1 try; today: not known (no ledger read). ")


def test_show_new_result_returns_stored_block(ledger_game):
    from quant_lab.backtest import conclusion_of

    r = ledger_game.first.result
    assert r.conclusion is not None and conclusion_of(r) is r.conclusion
    body = read_result(ledger_game.dirs[0], ledger=ledger_game.ledger).to_dict()
    assert body["conclusion"] == r.conclusion and body["conclusion_now"]["computed_later"] is True


def test_show_restates_on_the_whole_ledger_for_a_renamed_variant(ledger_game):
    record_noise(SearchLedger(ledger_game.ledger), game_sheet(ledger_game.w, 0, family="renamed"), noise(0))
    r = read_result(ledger_game.dirs[0], ledger=ledger_game.ledger)
    n, s = r.conclusion_now["numbers"], r.since
    assert n["count"] == s.ledger_wide_n_eff_now and n["corrected_p"] == s.ledger_wide_corrected_p_now
    counts = r.result.search["counts"]
    assert n["tries"] == counts["ledger_variants"] + s.ledger_variants_after


@pytest.mark.parametrize(
    "over", [{"n_eff_now": float("nan")}, {"corrected_p_now": float("inf")}, {"n_eff_now": None}]
)
def test_no_conclusion_today_on_a_count_that_is_not_a_number(ledger_game, over):
    """``conclude`` reads a non-finite count as missing (the run's own): today's block is then not built."""
    from quant_lab.backtest.result import _conclusion_now

    r = read_result(ledger_game.dirs[0], ledger=ledger_game.ledger)
    assert _conclusion_now(r.result, r.conclusion, dataclasses.replace(r.since, **over)) is None


def test_useful_gain_changed_notice(ledger_game):
    out = ledger_game.root / "moved"
    s = game_sheet(ledger_game.w, 0, evaluation={"lookahead_check": "off", "useful_gain": 0.005})
    run_backtest(s, ledger_game.cat, options=RunOptions(ledger=ledger_game.ledger, out_dir=out))
    note = {n.code: n for n in read_result(out, ledger=ledger_game.ledger).notices}["useful_gain_changed"]
    assert note.message.startswith(
        "at the run: earlier runs of the family set evaluation.useful_gain to 0.01"
    )


def test_conclusion_of_reads_a_result_or_its_body(tmp_path):
    """The report reads result.json as a mapping, show as a StrategyResult: one block for both."""
    from quant_lab.backtest import conclusion_of

    d = _rundir("rundir_8063f1a", tmp_path)
    f = d / "run" / "result.json"
    by_model, by_body = (
        conclusion_of(load_strategy_result(f)),
        conclusion_of(json.loads(f.read_text("utf-8"))),
    )
    assert by_model == by_body and by_body["numbers"]["useful_gain_source"] == "default"
    assert by_body["computed_later"] is True


def test_a_ledger_whose_later_entries_were_cut_is_not_unchanged(ledger_game):
    """m2 of #15: a cut tail leaves the run's prefix whole; the series the removed entries completed are still on
    disk, and say so."""
    f = ledger_game.ledger / "entries.jsonl"
    lines = f.read_text(encoding="utf-8").splitlines(keepends=True)
    f.write_text("".join(lines[:-4]), encoding="utf-8")  # the last run and the noise before it
    r = read_result(ledger_game.dirs[0], ledger=ledger_game.ledger)
    assert r.since.status == "ledger_changed"
    n = next(n for n in r.notices if n.code == "ledger_entries_removed")
    assert n.count == 2 and "series" in n.message
    assert "unchanged since the run" not in r.plain


def test_show_heads_the_old_line_as_kept_for_the_audit(ledger_game):
    """m4 of #16: the run's confidence line, older than the answer, is named for what it is."""
    r = read_result(ledger_game.dirs[0], ledger=ledger_game.ledger)
    old = r.result.plain.confidence
    assert (
        f"; older technical line, kept for the audit: {old}" in r.plain
        and f"; at the run: {old}" not in r.plain
    )


def test_a_completion_whose_append_failed_is_not_a_removed_entry(ledger_game):
    """Review of #18: a run whose series was written but whose completion failed has start and fail entries: its
    series file is no trace of a cut tail."""
    import shutil as _shutil

    from quant_lab.backtest.search import SearchLedger, series_file_of

    book = SearchLedger(ledger_game.ledger)
    rid = book.start(
        game_sheet(ledger_game.w, 900), data_fingerprint="fp", model_code_version={"source_sha256": "x"}
    )
    src = ledger_game.ledger / series_file_of(ledger_game.first.ledger["run_id"])
    _shutil.copy(src, ledger_game.ledger / series_file_of(rid))
    book.fail(rid, "ledger_locked")
    r = read_result(ledger_game.dirs[0], ledger=ledger_game.ledger)
    assert r.since.status != "ledger_changed"
    assert "ledger_entries_removed" not in {n.code for n in r.notices}
