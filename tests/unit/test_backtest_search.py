"""The search ledger: locked, hash-chained, an entry at start, stored statistic series, counts and trials."""

from __future__ import annotations

import errno
import json
import math
import multiprocessing as mp
import os
import shutil
import socket
import sys
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from backtest_world import World
from quant_lab.backtest import search
from quant_lab.backtest import sheet as sheet_module
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.backtest.models import ModelInfo, Prediction, model
from quant_lab.backtest.search import (
    COMMON_DATES_MIN,
    LEDGER_SCHEMA,
    LedgerEntry,
    SearchLedger,
    _dumps,
    _locked,
    check_ledger,
    effective_trials,
    entry_hash,
    ledger_genesis,
    ledger_prefix,
    resolve_ledger,
    rho_bar_matrix,
    search_counts,
    since_run,
    statistic_key,
    variant_key,
)
from quant_lab.backtest.sheet import sheet_hash, variant_hash
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.stats.multiple import sidak
from quant_lab.stats.sharpe import deflated_sharpe, psr, sharpe_moments

CAL = TradingCalendar("XNYS")
DAYS = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 3, 29))


@dataclass(frozen=True)
class Stat:
    quantity: str
    frequency: str
    dates: tuple
    values: np.ndarray
    benchmark: str | None = None


def world(entities=("A", "B")) -> World:
    w = World(entities, start=DAYS[0], end=DAYS[-1])
    for i, e in enumerate(entities):
        p = 100.0
        for k, d in enumerate(DAYS):
            p *= 1.0 + 0.001 * (i + 1) * (1 if k % 3 else -1)
            w.price(e, d, p)
    return w


def run_sheet(w: World, **over):
    d = {
        "signal": {"model": {"name": "constant", "version": "1", "params": {}}},
        "portfolio": {"score": {}, "long_only": True},
        "schedule": {"weekly": "tue"},
        "evaluation": {"lookahead_check": "off"},
    }
    d.update(over)
    return w.sheet(**d)


def sheet(seed=0, family=None, hypothesis=None, evaluation=None):
    """A parsed sheet; ``seed`` makes a distinct variant."""
    return run_sheet(world(), seed=seed, family=family, hypothesis=hypothesis,
                     evaluation=evaluation or {"lookahead_check": "off"})  # fmt: skip


def alpha(entity="A"):
    return {
        "quantity": "alpha",
        "benchmark": {"instrument": "stock", "entity": entity},
        "direction": "greater",
    }


DATES = tuple(pd.bdate_range("2010-01-01", periods=600).date)
BIG_DATES = tuple(pd.bdate_range("2000-01-03", periods=2500).date)


def record(led: SearchLedger, s, values, *, dates=DATES, quantity=None, frequency="session", kind="run",
           returns=None, fp="fp", **start) -> str:  # fmt: skip
    """A start and a completion with a synthetic statistic series; returns the run id."""
    q = quantity or (s.hypothesis.quantity if s.hypothesis is not None else "excess_return")
    rid = led.start(
        s, data_fingerprint=fp, model_code_version={"source_sha256": "x"}, kind_of_run=kind, **start
    )
    vals = np.asarray(values, dtype=float)
    r = returns if returns is not None else pd.Series(vals, index=list(dates[: vals.size]))
    led.complete(rid, returns=r, statistic=Stat(q, frequency, tuple(dates[: vals.size]), vals))
    return rid


def codes(ds):
    return [x.code for x in ds]


# --- the engine hook ------------------------------------------------------------------------------------


class _NoParams(__import__("pydantic").BaseModel):
    pass


class _Seen:
    entries: ClassVar[list] = []
    fail_at: int | None = None
    calls = 0


@model
class _LedgerSpy:
    info = ModelInfo("test_ledger_spy", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return ""

    def predict(self, ctx):
        if _Seen.calls == 0:
            _Seen.entries.append(SearchLedger().entries())
        if _Seen.fail_at is not None and _Seen.calls == _Seen.fail_at:
            _Seen.calls += 1
            raise RuntimeError("the model broke")
        _Seen.calls += 1
        return Prediction({e: 1.0 for e in ctx.universe})


@pytest.fixture
def spy():
    _Seen.entries, _Seen.fail_at, _Seen.calls = [], None, 0
    yield _Seen
    _Seen.entries, _Seen.fail_at, _Seen.calls = [], None, 0


def spy_sheet(**over):
    return run_sheet(
        world(), signal={"model": {"name": "test_ledger_spy", "version": "1", "params": {}}}, **over
    )


def test_start_entry_is_written_before_the_first_decision(spy):
    res = run_backtest(spy_sheet(), world().catalog())
    seen = spy.entries[0]
    assert [e.kind for e in seen] == ["start"] and seen[-1].run_id == res.ledger["run_id"]
    assert [e.kind for e in SearchLedger().entries()] == ["start", "complete"]
    assert res.ledger["recorded"] and res.ledger["prefix_hash"] == SearchLedger().entries()[-1].hash


def test_killed_run_counts_without_series(spy, tmp_path):
    spy.fail_at = 5
    s = spy_sheet()
    with pytest.raises(RuntimeError):
        run_backtest(s, world().catalog())
    led = SearchLedger()
    entries = led.entries()
    assert [e.kind for e in entries] == ["start", "fail"] and entries[-1].error_code == "RuntimeError"
    c = search_counts(entries, s)
    assert c.ledger_runs == 1 and c.killed_or_failed == 1
    killed = led.start(sheet(seed=3), data_fingerprint="fp", model_code_version={})  # no completion: killed
    s2 = sheet(seed=1)
    rid = record(led, s2, np.random.default_rng(0).normal(size=300))
    t = effective_trials(led.entries(), s2, current_run_id=rid, path=led.path)
    assert t.n == 3 and t.n_comparable == 1 and t.n_eff == 3.0 and t.not_comparable == {"no_series": 2}
    assert search_counts(led.entries(), s2).killed_or_failed == 2 and killed


def test_rerun_of_a_hash_is_a_run_not_a_variant():
    w = world()
    s = run_sheet(w)
    a, b = run_backtest(s, w.catalog()), run_backtest(s, w.catalog())
    assert a.ledger["run_id"] != b.ledger["run_id"]
    c = search_counts(SearchLedger().entries(), s)
    assert (c.ledger_runs, c.ledger_variants, c.killed_or_failed) == (2, 1, 0)


def test_draws_edit_is_one_variant_two_runs():  # 20 then 200 draws, everything else the same
    s1 = sheet(evaluation={"lookahead_check": "off", "nulls": {"draws": 20}})
    s2 = sheet(evaluation={"lookahead_check": "off", "nulls": {"draws": 200}})
    assert sheet_hash(s1) != sheet_hash(s2) and variant_hash(s1) == variant_hash(s2)
    w = world()
    run_backtest(s1, w.catalog())
    r2 = run_backtest(s2, w.catalog())
    entries = SearchLedger().entries()
    c = search_counts(ledger_prefix(entries, r2.ledger["run_id"]), s2)
    assert (c.ledger_runs, c.ledger_variants, c.family_runs, c.family_variants) == (2, 1, 2, 1)
    starts = [e for e in entries if e.kind == "start"]
    assert [e.variant_hash for e in starts] == [variant_hash(s1)] * 2
    assert [e.sheet_hash for e in starts] == [sheet_hash(s1), sheet_hash(s2)]  # the record keeps the sheet
    t = effective_trials(entries, s2, current_run_id=r2.ledger["run_id"], path=SearchLedger().path)
    assert t.n == 1


def test_kind_edit_is_two_variants():
    s1 = sheet(evaluation={"lookahead_check": "off", "nulls": {"kind": "relabel"}})
    s2 = sheet(evaluation={"lookahead_check": "off", "nulls": {"kind": "time_shift"}})
    led = SearchLedger()
    record(led, s1, np.ones(10))
    rid = record(led, s2, np.ones(10))
    c = search_counts(ledger_prefix(led.entries(), rid), s2)
    assert (c.ledger_runs, c.ledger_variants, c.family_variants) == (2, 2, 2)


def test_family_narrows_and_both_counts_shown():
    led = SearchLedger()
    rng = np.random.default_rng(1)
    for k in range(3):
        record(led, sheet(seed=k), rng.normal(size=50))
    sx = sheet(seed=10, family="x")
    record(led, sheet(seed=11, family="x"), rng.normal(size=50))
    record(led, sx, rng.normal(size=50))
    record(led, sx, rng.normal(size=50))
    c = search_counts(led.entries(), sx)
    assert c.family == "x" and (c.family_runs, c.family_variants) == (3, 2)
    assert (c.ledger_runs, c.ledger_variants) == (6, 5) and c.family_variants < c.ledger_variants
    assert c.first_entry_at == led.entries()[0].at
    t = effective_trials(led.entries(), sx, current_run_id=led.entries()[-1].run_id, path=led.path)
    assert t.n == 2
    # undeclared: the family is the sheet id, and the starts that declared family x are not in it
    by_id = search_counts(led.entries(), sheet(seed=0))
    assert by_id.family == "momentum-test" and (by_id.family_runs, by_id.ledger_runs) == (3, 6)
    # a declared family equal to an id gathers that id's undeclared starts too: both read as one family
    same = search_counts(led.entries(), sheet(seed=0, family="momentum-test"))
    assert (same.family, same.family_runs) == ("momentum-test", 3)


def test_family_default_ledger_counts_the_whole_ledger(monkeypatch):
    monkeypatch.setattr(search, "FAMILY_DEFAULT", "ledger")
    led = SearchLedger()
    rng = np.random.default_rng(1)
    record(led, sheet(seed=0), rng.normal(size=50))
    record(led, sheet(seed=1, family="x"), rng.normal(size=50))
    whole = search_counts(led.entries(), sheet(seed=0))
    assert whole.family is None and whole.family_runs == whole.ledger_runs == 2
    assert search_counts(led.entries(), sheet(seed=1, family="x")).family_runs == 1


def test_effective_family():
    assert search.effective_family(sheet()) == "momentum-test"
    assert search.effective_family(sheet(family="x")) == "x"
    assert search.FAMILY_DEFAULT == "id"


def test_unknown_family_default_is_refused(monkeypatch):
    monkeypatch.setattr(search, "FAMILY_DEFAULT", "project")
    with pytest.raises(QuantLabError, match="bad_option"):
        search.effective_family(sheet())


def unrelated(led: SearchLedger, n: int) -> None:
    """``n`` completed variants of other strategies (other sheet ids, no family)."""
    rng = np.random.default_rng(5)
    for k in range(n):
        record(led, run_sheet(world(), id=f"other-{k}"), rng.normal(size=30))


def test_family_defaults_to_the_id_and_is_disclosed():  # 30 unrelated variants elsewhere in the ledger
    unrelated(SearchLedger(), 30)
    w = world()
    r = run_backtest(run_sheet(w, id="mom"), w.catalog())
    s = r.evaluation.search
    assert (s.counts.family, s.counts.family_variants, s.counts.ledger_variants) == ("mom", 1, 31)
    assert s.trials.n == 1
    d = next(x for x in r.evaluation.disclosures if x.code == "family_defaulted")
    assert "mom" in d.message and "31 variants" in d.message


def test_declared_family_is_not_disclosed_as_defaulted():
    w = world()
    r = run_backtest(run_sheet(w, id="mom", family="mom"), w.catalog())
    assert "family_defaulted" not in codes(r.evaluation.disclosures)


def test_family_default_ledger_option(monkeypatch):
    monkeypatch.setattr(search, "FAMILY_DEFAULT", "ledger")
    unrelated(SearchLedger(), 30)
    w = world()
    r = run_backtest(run_sheet(w, id="mom"), w.catalog())
    c = r.evaluation.search.counts
    assert c.family is None and c.family_variants == 31 and r.evaluation.search.trials.n == 31
    assert "family_defaulted" not in codes(r.evaluation.disclosures)


# --- the variant hash in the ledger, and a ledger written before it ----------------------------------------

LEDGER_A282090 = Path(__file__).resolve().parents[1] / "fixtures" / "ledger_a282090"


def copy_fixture(tmp_path) -> Path:
    dst = tmp_path / "ledger"
    shutil.copytree(LEDGER_A282090, dst, ignore=shutil.ignore_patterns("README"))
    return dst


def legacy_start_entry(sheet_hash: str = "a" * 64) -> LedgerEntry:
    """A start entry as the code before the variant hash wrote it (no ``variant_hash``)."""
    e = LedgerEntry(kind="start", run_id="r", at=datetime(2024, 1, 2, tzinfo=UTC), prev_hash=ledger_genesis(),
                    sheet_id="s", sheet_hash=sheet_hash, data_fingerprint="fp", model_code_version={},
                    kind_of_run="run", prepared=False)  # fmt: skip
    return e.model_copy(update={"hash": entry_hash(e)})


def test_a282090_ledger_still_chains(tmp_path, monkeypatch):  # bytes written before the variant hash
    led = copy_fixture(tmp_path)
    assert check_ledger(led).ok
    entries = SearchLedger(led).entries()
    starts = [e for e in entries if e.kind == "start"]
    assert len(starts) == 3 and all(e.variant_hash is None for e in starts)
    assert [_dumps(e.dump()) for e in entries] == (led / "entries.jsonl").read_text().splitlines()
    last = entries[-1]
    s = run_sheet(world(), evaluation={"lookahead_check": "off", "nulls": {"draws": 20}})
    # the sheet hash of that run predates the evaluation parameters: bind the record check to the stored one
    stored = {e.run_id: e.sheet_hash for e in starts}[last.run_id]
    monkeypatch.setattr(sheet_module, "sheet_hash", lambda _s: stored)
    t = effective_trials(entries, s, current_run_id=last.run_id, path=led)
    # a rerun of one sheet, and another sheet hash: two variants. Their stored series are identical, but entries
    # written before the inference hash cannot show they were put to the same test: they never merge
    assert (t.n, t.n_comparable, t.merged_identical) == (2, 2, 0)
    c = search_counts(entries, s)
    assert (c.ledger_runs, c.ledger_variants, c.family, c.family_variants) == (3, 2, "momentum-test", 2)


def test_appending_to_a282090_ledger_keeps_the_chain(tmp_path):
    led = copy_fixture(tmp_path)
    w = world()
    s = run_sheet(w)
    r = run_backtest(s, w.catalog(), options=RunOptions(ledger=led))
    assert check_ledger(led).ok
    entries = SearchLedger(led).entries()
    assert entries[-1].run_id == r.ledger["run_id"] and entries[-2].variant_hash == variant_hash(s)
    # the old starts key by their sheet hash, the new one by its variant hash: one more variant
    assert search_counts(entries, s).family_variants == 3
    # the three variants stored the same series, but older entries never merge: three trials
    t = effective_trials(entries, s, current_run_id=r.ledger["run_id"], path=led)
    assert (t.n, t.merged_identical) == (3, 0)


# --- time_shift.max_offsets is a try, and the ledgers written when it was not (decision of 2026-12-29) ---------

LEDGER_0_1_1 = Path(__file__).resolve().parents[1] / "fixtures" / "ledger_0_1_1"


def _shifted(max_offsets=None, draws=20, **over):
    """The sheet of ``fixtures/ledger_0_1_1`` with this ``max_offsets``."""
    shift = {} if max_offsets is None else {"time_shift": {"max_offsets": max_offsets}}
    nulls = {"kind": "time_shift", **shift, **({} if draws is None else {"draws": draws})}
    d = {"hypothesis": {"quantity": "excess_return", "direction": "greater"},
         "evaluation": {"lookahead_check": "off", "nulls": nulls}}  # fmt: skip
    return run_sheet(world(), **{**d, **over})


@pytest.fixture
def of_0_1_1(tmp_path) -> Path:
    shutil.copytree(LEDGER_0_1_1, tmp_path / "ledger", ignore=shutil.ignore_patterns("README"))
    return tmp_path / "ledger"


def _tries_after(led, s) -> tuple[int, int, float]:
    """Run ``s`` into ``led``: the family's variants, ``n`` and ``n_eff`` the run was corrected with."""
    search_ = run_backtest(s, world().catalog(), options=RunOptions(ledger=led)).evaluation.search
    return search_.counts.family_variants, search_.trials.n, search_.trials.n_eff


def test_each_value_of_max_offsets_is_a_try(tmp_path):
    led = tmp_path / "ledger"
    assert _tries_after(led, _shifted()) == (1, 1, 1.0)
    assert _tries_after(led, _shifted(500)) == (1, 1, 1.0)  # the default, written
    for draws in (20, 20, 30):  # run again as it is, and with other draws: they only switch the test on
        assert _tries_after(led, _shifted(40, draws)) == (2, 2, 2.0)
    assert _tries_after(led, _shifted(25)) == (3, 3, 3.0)
    alone = tmp_path / "alone"  # without a run at the default
    assert [_tries_after(alone, _shifted(m))[0] for m in (40, 40, None, 40)] == [1, 1, 2, 2]


def test_a_ledger_of_0_1_1_reads_and_counts_the_same(of_0_1_1):
    assert check_ledger(of_0_1_1).ok
    entries = SearchLedger(of_0_1_1).entries()
    starts = [e for e in entries if e.kind == "start"]
    assert [e.sheet_hash for e in starts] == [
        sheet_hash(_shifted(m, d)) for m, d in ((40, None), (40, 20), (25, 20))
    ]
    done = [e for e in entries if e.kind == "complete"]
    for m, c in ((40, done[1]), (25, done[2])):
        s = _shifted(m)
        assert search_counts(entries, s).family_variants == 1
        assert effective_trials(entries, s, current_run_id=c.run_id, path=of_0_1_1).n == 1
        read = since_run(entries, run_id=c.run_id, prefix_hash=c.hash, p_one_sided=0.01, path=of_0_1_1)
        assert (read.n_eff_then, read.n_eff_now, read.variants_after) == (1.0, 1.0, 0)


@pytest.mark.parametrize("max_offsets", [40, 25])
def test_a_sheet_0_1_1_recorded_is_no_new_try_after_the_upgrade(of_0_1_1, max_offsets):
    assert _tries_after(of_0_1_1, _shifted(max_offsets)) == (1, 1, 1.0)
    assert check_ledger(of_0_1_1).ok
    start = [e for e in SearchLedger(of_0_1_1).entries() if e.kind == "start"]
    keys = ("variant_hash", "inference_hash", "seedless_hash", "rename_hash", "sheet_hash")
    was = start[1 if max_offsets == 40 else 2]
    assert [getattr(start[-1], k) for k in keys] == [getattr(was, k) for k in keys]


def test_the_shuffle_test_added_to_a_run_of_0_1_1_is_no_new_try(tmp_path, of_0_1_1):
    """0.1.1 ran ``max_offsets: 40`` without draws; its advice, "run the shuffle test with 200 draws", counted no try."""
    lines = (of_0_1_1 / "entries.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    (of_0_1_1 / "entries.jsonl").write_text("".join(lines[:2]), encoding="utf-8")
    assert _tries_after(of_0_1_1, _shifted(40, draws=200)) == (1, 1, 1.0)


def test_a_value_0_1_1_never_ran_is_a_new_try_in_its_ledger(of_0_1_1):
    assert _tries_after(of_0_1_1, _shifted(30)) == (2, 2, 2.0)
    assert _tries_after(of_0_1_1, _shifted(40)) == (2, 2, 2.0)


def test_a_sheet_validated_against_a_ledger_of_0_1_1_counts_as_its_run_will(of_0_1_1):
    from quant_lab.backtest.validate import _tries

    assert [_tries(_shifted(m), of_0_1_1)[0] for m in (40, 25, 30)] == [1, 1, 2]


def test_dump_omits_absent_variant_hash():
    e = legacy_start_entry()
    assert "variant_hash" not in e.dump() and "variant_hash" not in e.dump(with_hash=False)
    with_vh = LedgerEntry(**{**e.dump(), "at": e.at, "variant_hash": "b" * 64, "hash": ""})
    assert with_vh.dump()["variant_hash"] == "b" * 64 and entry_hash(with_vh) != entry_hash(e)


def test_entry_without_variant_hash_keys_by_sheet_hash():
    assert variant_key(legacy_start_entry(sheet_hash="a" * 64))[0] == "a" * 64
    led = SearchLedger()
    s = sheet()
    led.start(s, data_fingerprint="fp", model_code_version={})
    start = led.entries()[0]
    assert start.variant_hash == variant_hash(s) and variant_key(start)[0] == variant_hash(s)


@pytest.mark.parametrize("kind", ["complete", "fail"])
def test_variant_hash_only_on_start(kind):
    fields = {
        "complete": {"series_file": "series/r.parquet", "series_sha256": "x", "n": 1, "frequency": "session",
                     "quantity": "excess_return"},
        "fail": {"error_code": "x"},
    }[kind]  # fmt: skip
    base = {"kind": kind, "run_id": "r", "at": datetime(2024, 1, 2, tzinfo=UTC), "prev_hash": "p", **fields}
    assert LedgerEntry(**base).variant_hash is None
    with pytest.raises(ValidationError, match="variant_hash"):
        LedgerEntry(**base, variant_hash="x")


def test_effective_trials_still_checks_the_sheet_hash():  # the record identity is unchanged
    w = world()
    s20 = sheet(evaluation={"lookahead_check": "off", "nulls": {"draws": 20}})
    s200 = sheet(evaluation={"lookahead_check": "off", "nulls": {"draws": 200}})
    r = run_backtest(s20, w.catalog())
    with pytest.raises(QuantLabError, match="ledger_sheet_mismatch"):
        effective_trials(SearchLedger().entries(), s200, current_run_id=r.ledger["run_id"])


def test_rho_bar_uses_statistic_series_not_returns():
    """Two alpha variants share a beta: returns correlate about 0.9, the residual statistic about 0."""
    rng = np.random.default_rng(2)
    bench = rng.normal(0, 0.01, 600)
    led = SearchLedger()
    rids = []
    for k in range(2):
        resid = rng.normal(0, 0.0033, 600)
        rets = pd.Series(1.0 * bench + resid, index=list(DATES))
        rids.append(record(led, sheet(seed=k, hypothesis=alpha()), resid, returns=rets))
    df = [pd.read_parquet(led.path / "series" / f"{r}.parquet") for r in rids]
    assert np.corrcoef(df[0]["attribution_return"], df[1]["attribution_return"])[0, 1] > 0.85
    t = effective_trials(
        led.entries(), sheet(seed=1, hypothesis=alpha()), current_run_id=rids[1], path=led.path
    )
    assert t.n_comparable == 2 and t.pairs_used == 1 and t.rho_bar < 0.1 and t.n_eff > 1.9


def test_pairs_need_252_common_dates():
    """Fewer than 252 common sessions: no pair, rho_bar 0, every variant independent."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=600)
    led = SearchLedger()
    record(led, sheet(seed=0), x[:400], dates=DATES[:400])
    rid = record(led, sheet(seed=1), x[200:], dates=DATES[200:])  # 200 common dates, identical values
    t = effective_trials(led.entries(), sheet(seed=1), current_run_id=rid, path=led.path)
    assert COMMON_DATES_MIN["session"] == 252
    assert t.pairs_used == 0 and t.rho_bar == 0.0 and t.n_eff == 2.0 and not t.rho_clipped


def test_negative_correlation_is_clipped():
    x = np.random.default_rng(4).normal(size=300)
    led = SearchLedger()
    record(led, sheet(seed=0), x)
    rid = record(led, sheet(seed=1), -x)
    t = effective_trials(led.entries(), sheet(seed=1), current_run_id=rid, path=led.path)
    assert t.rho_bar == 0.0 and t.rho_clipped and t.pairs_used == 1 and t.n_eff == 2.0


def test_non_comparable_variants_are_independent():
    x = np.random.default_rng(5).normal(size=300)
    led = SearchLedger()
    record(led, sheet(seed=0, hypothesis=alpha("B")), x)  # another benchmark
    hyp = {
        "quantity": "active_return",
        "benchmark": {"instrument": "stock", "entity": "A"},
        "direction": "greater",
    }
    record(led, sheet(seed=1, hypothesis=hyp), x)  # another quantity
    s = sheet(seed=2, hypothesis=alpha("A"))
    rid = record(led, s, x)
    t = effective_trials(led.entries(), s, current_run_id=rid, path=led.path)
    assert t.not_comparable == {"benchmark": 1, "quantity": 1} and t.n == 3 and t.n_comparable == 1
    assert t.n_eff == 3.0 and t.trial_sharpe_var is None


def test_frequency_and_currency_split_comparability():
    x = np.random.default_rng(6).normal(size=300)
    led = SearchLedger()
    record(led, sheet(seed=0), x, frequency="decision")
    s = sheet(seed=1)
    rid = record(led, s, x)
    assert effective_trials(led.entries(), s, current_run_id=rid, path=led.path).not_comparable == {
        "frequency": 1
    }


def _writer(path: str, k: int, n: int) -> None:
    led = SearchLedger(path)
    s = sheet(seed=k)
    for i in range(n):
        record(led, s, np.arange(5, dtype=float) + i)


def test_concurrent_writers_keep_the_chain(tmp_path):
    """Two processes, 20 runs each (start and complete), interleaved under the lock."""
    ctx = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
    procs = [ctx.Process(target=_writer, args=(str(tmp_path), k, 20)) for k in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
        assert p.exitcode == 0
    chk = check_ledger(tmp_path)
    assert chk.ok and chk.chain and chk.series_hashes and chk.n_entries == 80, chk.detail
    entries = SearchLedger(tmp_path).entries()
    assert search_counts(entries, sheet()).ledger_runs == 40


def test_lock_held_gives_ledger_locked(tmp_path):
    led = SearchLedger(tmp_path, lock_timeout=0.05)
    with _locked(tmp_path):
        t0 = time.monotonic()
        with pytest.raises(QuantLabError, match="ledger_locked"):
            led.start(sheet(), data_fingerprint="fp", model_code_version={})
        assert time.monotonic() - t0 < 5
    led.start(sheet(), data_fingerprint="fp", model_code_version={})  # released
    assert len(led.entries()) == 1


class _FakeMsvcrt:
    """``msvcrt.locking`` stand-in: one byte per file, refused while held (by inode)."""

    LK_NBLCK, LK_UNLCK = 2, 0

    def __init__(self):
        self.held: set[int] = set()
        self.calls: list[int] = []

    def locking(self, fd, mode, nbytes):
        assert nbytes == 1 and os.lseek(fd, 0, os.SEEK_CUR) == 0
        self.calls.append(mode)
        ino = os.fstat(fd).st_ino
        if mode == self.LK_NBLCK:
            if ino in self.held:
                raise OSError(errno.EACCES, "locked")
            self.held.add(ino)
        else:
            self.held.discard(ino)


def test_windows_lock_fallback(tmp_path, monkeypatch):
    from quant_lab.backtest import search

    fake = _FakeMsvcrt()
    monkeypatch.setattr(search, "_WINDOWS", True)
    monkeypatch.setitem(sys.modules, "msvcrt", fake)
    led = SearchLedger(tmp_path, lock_timeout=0.05)
    rid = record(led, sheet(), np.ones(4))
    assert fake.calls and set(fake.calls) == {fake.LK_NBLCK, fake.LK_UNLCK} and not fake.held
    with _locked(tmp_path), pytest.raises(QuantLabError, match="ledger_locked"):
        led.fail(rid, "x")
    assert check_ledger(tmp_path).ok


def test_tampered_entry_breaks_the_chain(tmp_path):
    led = SearchLedger(tmp_path)
    for k in range(3):
        record(led, sheet(seed=k), np.ones(5))
    p = tmp_path / "entries.jsonl"
    lines = p.read_text().splitlines()
    d = json.loads(lines[1])
    d["n"] = 4  # a plausible edit: the JSON stays valid
    lines[1] = json.dumps(d, sort_keys=True, separators=(",", ":"))
    p.write_text("\n".join(lines) + "\n")
    chk = check_ledger(tmp_path)
    assert not chk.ok and not chk.chain and "line 2" in chk.detail
    lines = p.read_text().splitlines()
    del lines[1]
    p.write_text("\n".join(lines) + "\n")
    assert not check_ledger(tmp_path).chain


def test_rehashed_edit_still_breaks_the_chain(tmp_path):
    """An edit with its own hash recomputed breaks the next entry's prev_hash."""
    from quant_lab.backtest.search import _parse, entry_hash

    led = SearchLedger(tmp_path)
    for k in range(2):
        record(led, sheet(seed=k), np.ones(5))
    p = tmp_path / "entries.jsonl"
    lines = p.read_text().splitlines()
    e = _parse(lines[1]).model_copy(update={"n": 3})
    e = e.model_copy(update={"hash": entry_hash(e)})
    lines[1] = json.dumps(e.dump(), sort_keys=True, separators=(",", ":"))
    p.write_text("\n".join(lines) + "\n")
    chk = check_ledger(tmp_path)
    assert not chk.chain and "line 3: prev_hash" in chk.detail


def test_tampered_series_detected(tmp_path):
    led = SearchLedger(tmp_path)
    rid = record(led, sheet(), np.random.default_rng(7).normal(size=300))
    f = tmp_path / "series" / f"{rid}.parquet"
    b = bytearray(f.read_bytes())
    b[len(b) // 2] ^= 0xFF
    f.write_bytes(bytes(b))
    chk = check_ledger(tmp_path)
    assert chk.chain and not chk.series_hashes and not chk.ok
    # the run's own series no longer checks: it is not comparable, so every variant counts as independent
    t = effective_trials(led.entries(), sheet(), current_run_id=rid, path=tmp_path)
    assert t.n_comparable == 1 and t.not_comparable == {"series_hash": 1} and t.n_eff == 1.0
    assert t.n_measured == 0


def test_crash_mid_append_leaves_a_readable_ledger(tmp_path):
    led = SearchLedger(tmp_path)
    rid = record(led, sheet(), np.ones(5))
    p = tmp_path / "entries.jsonl"
    with open(p, "ab") as f:
        f.write(b'{"kind":"start","run_id":"half')  # the process died inside the write
    assert [e.kind for e in led.entries()] == ["start", "complete"]
    chk = check_ledger(tmp_path)
    assert not chk.ok and chk.chain and chk.n_entries == 2 and "partial last line" in chk.detail
    assert effective_trials(led.entries(), sheet(), current_run_id=rid, path=tmp_path).n == 1
    led.start(sheet(seed=1), data_fingerprint="fp", model_code_version={})  # the next write moves it aside
    chk = check_ledger(tmp_path)
    assert chk.ok and chk.n_entries == 3 and p.read_bytes().endswith(b"\n")
    aside = list(tmp_path.glob("entries.partial-*"))
    assert len(aside) == 1 and aside[0].read_bytes() == b'{"kind":"start","run_id":"half'
    assert "kept aside" in chk.detail


def test_unreadable_middle_line_is_refused(tmp_path):
    led = SearchLedger(tmp_path)
    record(led, sheet(), np.ones(5))
    p = tmp_path / "entries.jsonl"
    lines = p.read_text().splitlines()
    lines.insert(1, "{not json")
    p.write_text("\n".join(lines) + "\n")
    with pytest.raises(QuantLabError, match="ledger_corrupt"):
        led.entries()
    assert not check_ledger(tmp_path).chain


def test_a_run_closes_once(tmp_path):
    led = SearchLedger(tmp_path)
    rid = record(led, sheet(), np.ones(5))
    with pytest.raises(QuantLabError, match="ledger_run_closed"):
        led.fail(rid, "late")
    with pytest.raises(QuantLabError, match="ledger_unknown_run"):
        led.fail("nope", "x")
    with pytest.raises(QuantLabError, match="ledger_run_not_complete"):
        ledger_prefix(led.entries(), "nope")


def test_internal_reruns_never_record():
    """The look-ahead test's reruns and a replayed prepared rerun (as nulls and baselines run) record nothing."""
    w = world()
    s = run_sheet(w, evaluation={"lookahead_check": "on", "lookahead_cuts": 2})
    real = run_backtest(s, w.catalog())
    assert real.lookahead.status != "not_run"
    assert search_counts(SearchLedger().entries(), s).ledger_runs == 1
    rerun = run_backtest(s, w.catalog(), options=RunOptions(replay=real.predictions, prepared=real.prepared,
                                                             lookahead=False, ledger=False))  # fmt: skip
    assert search_counts(SearchLedger().entries(), s).ledger_runs == 1
    assert not rerun.ledger["recorded"] and rerun.ledger["run_id"] is None


def test_env_and_default_resolution(monkeypatch, tmp_path):
    monkeypatch.setenv("QUANT_LAB_LEDGER", str(tmp_path))
    assert resolve_ledger() == tmp_path
    assert resolve_ledger(tmp_path / "x") == tmp_path / "x"
    monkeypatch.delenv("QUANT_LAB_LEDGER")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert resolve_ledger() == tmp_path / "home" / ".quant-lab" / "ledger"
    assert not (tmp_path / "home").exists()  # created on first write only


def test_explicit_ledger_option(tmp_path):
    w = world()
    res = run_backtest(run_sheet(w), w.catalog(), options=RunOptions(ledger=tmp_path / "mine"))
    assert [e.run_id for e in SearchLedger(tmp_path / "mine").entries()] == [res.ledger["run_id"]] * 2
    assert SearchLedger().entries() == []
    assert "ledger_not_default" in codes(res.evaluation.disclosures) and res.ledger["route"] == "option"


def test_not_recorded_is_disclosed():
    w = world()
    res = run_backtest(run_sheet(w), w.catalog(), options=RunOptions(ledger=False))
    assert "not_recorded" in codes(res.disclosures) and not res.ledger["recorded"]
    assert SearchLedger().entries() == []
    plain = codes(run_backtest(run_sheet(w), w.catalog()).disclosures)
    assert not {"not_recorded", "replayed_run_recorded"} & set(plain)


def test_out_dir_run_is_recorded(tmp_path):
    w = world()
    res = run_backtest(run_sheet(w), w.catalog(), options=RunOptions(out_dir=tmp_path / "run"))
    assert res.ledger["recorded"] and [e.kind for e in SearchLedger().entries()] == ["start", "complete"]


def test_ledger_has_no_absolute_paths(tmp_path):
    w = world()
    res = run_backtest(run_sheet(w), w.catalog(), options=RunOptions(ledger=tmp_path))
    text = (tmp_path / "entries.jsonl").read_text()
    assert str(tmp_path) not in text and os.path.expanduser("~") not in text
    host = socket.gethostname()
    assert len(host) < 6 or host not in text
    done = SearchLedger(tmp_path).entries()[-1]
    assert done.series_file == f"series/{res.ledger['run_id']}.parquet"
    df = pd.read_parquet(tmp_path / done.series_file)
    assert list(df.columns) == ["date", "attribution_return", "statistic"] and len(df) == len(res.equity)
    excess = res.equity["attribution_return"] - res.equity["cash_return"]
    assert df["statistic"].to_numpy() == pytest.approx(excess.to_numpy())
    first = json.loads(text.splitlines()[0])
    assert first["schema"] == LEDGER_SCHEMA and first["kind_of_run"] == "run" and first["currency"] == "USD"
    assert first["sheet_hash"] == res.sheet_hash and first["data_fingerprint"] == res.data_fingerprint


def test_series_frame_joins_sessions_and_statistic_dates(tmp_path):
    led = SearchLedger(tmp_path)
    s = sheet()
    rid = led.start(s, data_fingerprint="fp", model_code_version={})
    rets = pd.Series([0.01, 0.02, 0.03], index=list(DATES[:3]))
    led.complete(rid, returns=rets, statistic=Stat("signal_link", "decision", (DATES[1], DATES[5]),
                                                   np.array([0.5, -0.5])))  # fmt: skip
    df = pd.read_parquet(tmp_path / "series" / f"{rid}.parquet")
    assert list(df["date"]) == [DATES[k].isoformat() for k in (0, 1, 2, 5)]
    assert (
        np.isnan(df["statistic"][0]) and df["statistic"][1] == 0.5 and np.isnan(df["attribution_return"][3])
    )
    e = led.entries()[-1]
    assert (e.n, e.frequency, e.quantity, e.estimate) == (2, "decision", "signal_link", 0.0)


def test_counts_are_bound_to_the_run_prefix():
    rng = np.random.default_rng(8)
    led = SearchLedger()
    record(led, sheet(seed=0), rng.normal(size=300))
    s1 = sheet(seed=1)
    rid_a = record(led, s1, rng.normal(size=300))
    at_completion = effective_trials(led.entries(), s1, current_run_id=rid_a, path=led.path)
    counts_a = search_counts(ledger_prefix(led.entries(), rid_a), s1)
    pending = led.start(sheet(seed=5), data_fingerprint="fp", model_code_version={})
    for k in range(2, 5):
        record(led, sheet(seed=k), rng.normal(size=300))
    led.complete(
        pending, returns=pd.Series(dtype=float), statistic=Stat("excess_return", "session", (), np.zeros(0))
    )
    later = effective_trials(led.entries(), s1, current_run_id=rid_a, path=led.path)
    assert later == at_completion and at_completion.n == 2
    assert search_counts(ledger_prefix(led.entries(), rid_a), s1) == counts_a
    assert search_counts(led.entries(), s1).ledger_runs == 6


def _pairwise_rho(cols: list[pd.Series], min_common: int = COMMON_DATES_MIN["session"]) -> float:
    """The oracle: over every pair of the trials in a qualifying pair, the share times the correlation of a
    qualifying pair, 0 otherwise."""
    pairs, measured = {}, set()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            both = pd.concat([cols[i], cols[j]], axis=1).dropna()
            share = len(both) / np.sqrt(cols[i].notna().sum() * cols[j].notna().sum())
            ok = len(both) >= min_common and both.iloc[:, 0].std() > 0 and both.iloc[:, 1].std() > 0
            pairs[(i, j)] = share * float(np.corrcoef(both.iloc[:, 0], both.iloc[:, 1])[0, 1]) if ok else 0.0
            if ok:
                measured |= {i, j}
    rs = [v for (i, j), v in pairs.items() if i in measured and j in measured]
    return min(1.0, max(0.0, float(np.mean(rs)))) if measured else 0.0


def test_rho_is_the_correlation_of_the_sample_means():
    """Two windows of one series sharing half their dates: the pair correlates at 1 on the common dates, but their
    means correlate at the overlap share n_common / sqrt(n_i n_j) = 0.5."""
    x = np.random.default_rng(90).normal(size=900)
    f = np.full((900, 2), np.nan)
    f[:600, 0] = x[:600]
    f[300:900, 1] = x[300:900]
    got = rho_bar_matrix(pd.DataFrame(f))
    assert got.pairs_used == 1 and got.rho_bar == pytest.approx(0.5, abs=1e-12)


def test_period_picking_does_not_collapse_n_eff():
    """Eight 750-session windows of one driftless series, each shifted by 250: N_eff stays well above 1."""
    x = np.random.default_rng(91).normal(0.0, 0.01, 2500)
    led = SearchLedger()
    rid = None
    for k in range(8):
        a = 250 * k
        rid = record(led, sheet(seed=k), x[a : a + 750], dates=BIG_DATES[a : a + 750])
    t = effective_trials(led.entries(), sheet(seed=7), current_run_id=rid, path=led.path)
    # 7 pairs share 500 of 750 dates (2/3); 6 share 250, too few to measure, and 15 share none: both enter at 0
    assert t.rho_bar == pytest.approx(7 * (2 / 3) / 28, abs=1e-9)
    assert t.n_eff == pytest.approx(1 / 6 + 5 / 6 * 8, abs=1e-9) and t.n_eff <= t.n


def test_rho_matrix_equals_pairwise_oracle():
    rng = np.random.default_rng(9)
    f = rng.normal(size=600)
    led = SearchLedger()
    spans = [(0, 600), (100, 500), (250, 600)]  # pairwise overlaps 400, 350, 250 (the last pair is dropped)
    cols, rid = [], None
    for k, (a, b) in enumerate(spans):
        v = 0.5 * f[a:b] + rng.normal(size=b - a) * (1 + k)
        cols.append(pd.Series(v, index=list(DATES[a:b])))
        rid = record(led, sheet(seed=k), v, dates=DATES[a:b])
    t = effective_trials(led.entries(), sheet(seed=2), current_run_id=rid, path=led.path)
    assert t.pairs_used == 2
    assert t.rho_bar == pytest.approx(_pairwise_rho(cols), abs=1e-12)
    assert t.n_eff == pytest.approx(t.rho_bar + (1 - t.rho_bar) * 3)


def test_rho_matrix_skips_constant_series():
    x = np.random.default_rng(10).normal(size=(300, 3))
    x[:, 2] = 1.0
    rho, pairs, _, _ = rho_bar_matrix(pd.DataFrame(x))
    assert pairs == 1 and rho == pytest.approx(max(0.0, np.corrcoef(x[:, 0], x[:, 1])[0, 1]), abs=1e-12)


@pytest.mark.slow
def test_rho_matrix_5000_variants_is_fast():
    """5,000 variants on 1,260 dates (5 years of sessions), each missing a random 10 % of dates."""
    rng = np.random.default_rng(11)
    x = rng.normal(size=(1260, 5000)) + rng.normal(size=(1260, 1))
    x[rng.random(x.shape) < 0.1] = np.nan
    t0 = time.perf_counter()
    rho, pairs, _, _ = rho_bar_matrix(pd.DataFrame(x))
    elapsed = time.perf_counter() - t0
    assert pairs == 5000 * 4999 // 2 and rho == pytest.approx(
        0.45, abs=0.03
    )  # 0.5 times the overlap share 0.9
    assert elapsed < 60, elapsed
    sub = pd.DataFrame(x[:, :30])
    oracle = _pairwise_rho([sub[c].dropna() for c in sub.columns])
    assert rho_bar_matrix(sub)[0] == pytest.approx(oracle, abs=1e-10)


def test_n_eff_unreliable_when_trials_exceed_observations():
    rng = np.random.default_rng(12)
    led = SearchLedger()
    rid = None
    for k in range(5):
        rid = record(led, sheet(seed=k), rng.normal(size=3))
    t = effective_trials(led.entries(), sheet(seed=4), current_run_id=rid, path=led.path)
    assert t.n_comparable == 5 and t.n_eff_unreliable and t.n_eff == 5.0 and t.pairs_used == 0


def test_dryrun_real_run_is_recorded_as_a_run():
    s = sheet()
    led = SearchLedger()
    record(led, s, np.ones(5), kind="dryrun")
    record(led, s, np.ones(5))
    c = search_counts(led.entries(), s)
    assert (c.ledger_runs, c.ledger_variants) == (2, 1)
    assert [e.kind_of_run for e in led.entries() if e.kind == "start"] == ["dryrun", "run"]


def test_near_identical_variants_do_not_pass_dsr():
    """Momentum 126 versus 127 days, a modest true Sharpe: V about 0 and N_eff about 1 must not let
    the DSR pass, the 1/T floor applies and SR0 is never negative."""
    rng = np.random.default_rng(13)
    base = 0.0003 + rng.normal(0, 0.01, 1000)
    near = base + rng.normal(0, 0.0002, 1000)
    led = SearchLedger()
    record(led, sheet(seed=0), base, dates=tuple(pd.bdate_range("2010-01-01", periods=1000).date))
    rid = record(led, sheet(seed=1), near, dates=tuple(pd.bdate_range("2010-01-01", periods=1000).date))
    t = effective_trials(led.entries(), sheet(seed=1), current_run_id=rid, path=led.path)
    assert t.rho_bar > 0.99 and t.n_eff < 1.01 and t.trial_sharpe_var < 1e-4 and t.trial_var_n == 2
    m = sharpe_moments(near)
    r = deflated_sharpe(m, trial_var=t.trial_sharpe_var, n_eff=t.n_eff)
    assert r.floor_applied and r.sr0 >= 0.0 and r.dsr <= psr(m, 0.0) and math.isfinite(r.dsr)


# --- variants, chain, series, lock -----------------------------------------------------------------------


def rechain(p, entries) -> list:
    """Rewrite ``entries.jsonl`` with ``entries`` re-chained (a forger who recomputes every hash)."""
    prev, out = ledger_genesis(), []
    for e in entries:
        e = e.model_copy(update={"prev_hash": prev, "hash": ""})
        e = e.model_copy(update={"hash": entry_hash(e)})
        prev = e.hash
        out.append(e)
    (p / "entries.jsonl").write_text("".join(_dumps(e.dump()) + "\n" for e in out))
    return out


def test_replays_are_variants_and_disclosed():
    """A recorded replay of other predictions is another trial, not the sheet's own variant."""
    w = world()
    s = run_sheet(w)
    r0 = run_backtest(s, w.catalog())
    for k in range(3):
        rep = {i: Prediction({"A": float(k), "B": float(2 - k)}) for i in range(len(r0.decisions))}
        r = run_backtest(s, w.catalog(), options=RunOptions(replay=rep))
        assert "replayed_run_recorded" in codes(r.disclosures)
    entries = SearchLedger().entries()
    c = search_counts(entries, s)
    assert (c.ledger_runs, c.ledger_variants) == (4, 4)
    starts = [e for e in entries if e.kind == "start"]
    assert starts[0].replay_sha256 is None and len({e.replay_sha256 for e in starts[1:]}) == 3
    t = effective_trials(entries, s, current_run_id=r0.ledger["run_id"], path=SearchLedger().path)
    assert t.n == 1  # its prefix ends before the replays


def test_same_sheet_on_two_catalogs_is_two_variants():
    w1, w2 = world(), world(("A", "B", "C"))
    s = run_sheet(w1)
    run_backtest(s, w1.catalog())
    run_backtest(s, w2.catalog())
    entries = SearchLedger().entries()
    assert len({e.data_fingerprint for e in entries if e.kind == "start"}) == 2
    assert search_counts(entries, s).ledger_variants == 2


def test_cut_and_prepared_runs_are_marked():
    w = world()
    s = run_sheet(w)
    full = run_backtest(s, w.catalog())
    run_backtest(s, w.catalog(), options=RunOptions(stop_after=2))
    run_backtest(s, w.catalog(), options=RunOptions(prepared=full.prepared))
    starts = [e for e in SearchLedger().entries() if e.kind == "start"]
    assert [(e.stop_after, e.cut, e.prepared) for e in starts] == [(None, False, False), (2, True, False),
                                                                    (None, False, True)]  # fmt: skip


def test_cut_run_does_not_replace_the_full_series():
    rng = np.random.default_rng(20)
    x = rng.normal(size=600)
    led = SearchLedger()
    s0, s1 = sheet(seed=0), sheet(seed=1)
    record(led, s0, x)
    record(led, s0, rng.normal(size=20), stop_after=3)  # a later cut run of the same variant
    rid = record(led, s1, x + 0.1 * rng.normal(size=600))
    t = effective_trials(led.entries(), s1, current_run_id=rid, path=led.path)
    assert t.pairs_used == 1 and t.rho_bar > 0.9
    # a cut run alone stands for its variant
    led2 = SearchLedger(led.path.parent / "only-cut")
    record(led2, s0, x, stop_at=datetime(2024, 1, 5, tzinfo=UTC))
    rid = record(led2, s1, x + 0.1 * rng.normal(size=600))
    assert effective_trials(led2.entries(), s1, current_run_id=rid, path=led2.path).pairs_used == 1


def test_latest_completed_run_stands_for_its_variant():
    rng = np.random.default_rng(21)
    x = rng.normal(size=600)
    led = SearchLedger()
    s0, s1 = sheet(seed=0), sheet(seed=1)
    record(led, s0, rng.normal(size=600))  # uncorrelated, then replaced by a rerun
    record(led, s0, x + 0.5)
    rid = record(led, s1, x)
    t = effective_trials(led.entries(), s1, current_run_id=rid, path=led.path)
    assert t.n == 2 and t.rho_bar > 0.99
    later = [e for e in led.entries() if e.kind == "complete"]
    assert t.trial_sharpe_var == pytest.approx(np.var([later[1].sharpe, later[2].sharpe], ddof=1))


def test_unmeasured_variant_does_not_inherit_rho():
    """A and B almost identical, C never overlaps 252 dates with either: N_eff about 2, not 1."""
    rng = np.random.default_rng(22)
    x = rng.normal(size=600)
    led = SearchLedger()
    record(led, sheet(seed=0), x)
    record(led, sheet(seed=1), x + 1e-9 * rng.normal(size=600))
    rid = record(led, sheet(seed=2), rng.normal(size=100), dates=DATES[500:])
    t = effective_trials(led.entries(), sheet(seed=2), current_run_id=rid, path=led.path)
    assert t.n_measured == 2 and t.pairs_used == 1 and t.n_eff == pytest.approx(2.0, abs=1e-6)


def test_rho_with_non_comparable_variants():
    rng = np.random.default_rng(23)
    f = rng.normal(size=600)
    led = SearchLedger()
    record(led, sheet(seed=0), f + rng.normal(size=600))
    record(led, sheet(seed=1), rng.normal(size=600), frequency="decision")  # not comparable
    s = sheet(seed=2)
    rid = record(led, s, f + rng.normal(size=600))
    t = effective_trials(led.entries(), s, current_run_id=rid, path=led.path)
    assert 0.3 < t.rho_bar < 0.7 and t.n == 3 and t.n_comparable == 2 and t.trial_var_n == 2
    assert t.n_eff == pytest.approx(t.rho_bar + (1 - t.rho_bar) * 2 + 1)


def test_trial_sharpe_variance_is_ddof_one():
    rng = np.random.default_rng(24)
    led = SearchLedger()
    for k in range(3):
        rid = record(led, sheet(seed=k), rng.normal(size=300) + 0.1 * k)
    t = effective_trials(led.entries(), sheet(seed=2), current_run_id=rid, path=led.path)
    sh = [e.sharpe for e in led.entries() if e.kind == "complete"]
    assert t.trial_sharpe_var == pytest.approx(np.var(sh, ddof=1), rel=1e-12)
    assert t.trial_sharpe_var != pytest.approx(np.var(sh, ddof=0), rel=1e-3)


def test_reruns_of_a_variant_are_one_trial():
    led = SearchLedger()
    s = sheet()
    for _ in range(3):
        rid = record(led, s, np.random.default_rng(25).normal(size=50))
    assert effective_trials(led.entries(), s, current_run_id=rid, path=led.path).n == 1


def test_evaluation_checks_the_chain():
    """An edited entry (a family moved) breaks the chain; effective_trials refuses to count on it."""
    led = SearchLedger()
    record(led, sheet(seed=0), np.ones(10))
    rid = record(led, sheet(seed=1), np.ones(10))
    entries = led.entries()
    entries[0] = entries[0].model_copy(update={"family": "elsewhere"})
    with pytest.raises(QuantLabError, match="ledger_chain_broken"):
        effective_trials(entries, sheet(seed=1), current_run_id=rid, path=led.path)


def test_deleting_series_files_keeps_the_trial_variance():
    """V comes from the chained completion entries; only rho_bar needs the files."""
    rng = np.random.default_rng(26)
    led = SearchLedger()
    for k in range(5):
        record(led, sheet(seed=k), rng.normal(size=600) + 0.2 * (k - 2))
    s = sheet(seed=5)
    rid = record(led, s, rng.normal(size=600))
    before = effective_trials(led.entries(), s, current_run_id=rid, path=led.path)
    first = next(e for e in led.entries() if e.kind == "complete")
    (led.path / first.series_file).unlink()
    after = effective_trials(led.entries(), s, current_run_id=rid, path=led.path)
    assert after.trial_sharpe_var == before.trial_sharpe_var and after.trial_var_n == 6
    assert after.not_comparable == {"series_missing": 1} and after.n_comparable == 6
    assert after.n_measured < before.n_measured and after.n == 6
    chk = check_ledger(led.path)
    assert not chk.series_hashes and not chk.ok and "series file missing" in chk.detail


def test_truncated_ledger_leaves_orphan_series(tmp_path):
    """Removing the last run's lines passes the chain, but its series file is an orphan."""
    led = SearchLedger(tmp_path)
    record(led, sheet(seed=0), np.ones(5))
    record(led, sheet(seed=1), np.ones(5))
    p = tmp_path / "entries.jsonl"
    p.write_text("".join(x + "\n" for x in p.read_text().splitlines()[:2]))
    chk = check_ledger(tmp_path)
    assert chk.chain and chk.series_hashes and chk.orphan_series == 1 and not chk.ok
    assert "orphan series" in chk.detail


def test_killed_run_series_is_not_an_orphan(tmp_path):
    led = SearchLedger(tmp_path)
    rid = led.start(sheet(), data_fingerprint="fp", model_code_version={})
    (tmp_path / "series").mkdir()
    (tmp_path / "series" / f"{rid}.parquet").write_bytes(b"x")  # written, then killed before completion
    assert check_ledger(tmp_path).orphan_series == 0


def test_stripped_newline_is_not_laundered(tmp_path):
    """A whole last entry without its newline is refused, never deleted as a partial line."""
    led = SearchLedger(tmp_path)
    record(led, sheet(), np.ones(5))
    p = tmp_path / "entries.jsonl"
    p.write_bytes(p.read_bytes()[:-1])
    assert len(led.entries()) == 1
    chk = check_ledger(tmp_path)
    assert not chk.ok and "whole entry" in chk.detail
    with pytest.raises(QuantLabError, match="ledger_partial_line_valid"):
        led.start(sheet(seed=1), data_fingerprint="fp", model_code_version={})
    p.write_bytes(p.read_bytes() + b"\n")
    assert check_ledger(tmp_path).ok and len(led.entries()) == 2


def test_lock_unsupported_is_not_locked(tmp_path, monkeypatch):
    """A lock error other than "held elsewhere" (NFS without locks: ENOLCK) is raised at once."""
    import fcntl

    def no_locks(fd, op):
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(fcntl, "flock", no_locks)
    led = SearchLedger(tmp_path, lock_timeout=5.0)
    t0 = time.monotonic()
    with pytest.raises(QuantLabError, match="ledger_lock_unsupported"):
        led.start(sheet(), data_fingerprint="fp", model_code_version={})
    assert time.monotonic() - t0 < 1.0


def test_unwritable_ledger_is_a_coded_error(tmp_path):
    """A ledger directory that cannot be created (its parent is a file, so even root cannot) is
    [ledger_unwritable], naming QUANT_LAB_LEDGER and ledger=False; a run records nothing and raises it."""
    blocker = tmp_path / "file"
    blocker.write_text("x")
    led = SearchLedger(blocker / "ledger")
    with pytest.raises(QuantLabError, match="ledger_unwritable") as e:
        led.start(sheet(), data_fingerprint="fp", model_code_version={})
    assert "QUANT_LAB_LEDGER" in str(e.value) and "ledger=False" in str(e.value)
    w = world()
    with pytest.raises(QuantLabError, match="ledger_unwritable"):
        run_backtest(run_sheet(w), w.catalog(), options=RunOptions(ledger=blocker / "ledger"))


def test_lock_held_errnos_wait(tmp_path, monkeypatch):
    import fcntl

    calls = []

    def busy_then_free(fd, op):
        calls.append(op)
        if len(calls) == 1:
            raise OSError(errno.EAGAIN, "busy")

    monkeypatch.setattr(fcntl, "flock", busy_then_free)
    SearchLedger(tmp_path, lock_timeout=5.0).start(sheet(), data_fingerprint="fp", model_code_version={})
    assert len(calls) >= 3  # busy, taken, released


def test_check_hashes_series_outside_the_lock(tmp_path, monkeypatch):
    """The series files are hashed after the lock is released, so a long check never blocks writers."""
    from quant_lab.backtest import search

    led = SearchLedger(tmp_path)
    record(led, sheet(), np.ones(5))
    real, seen = search._sha, []

    def probe(x):
        if isinstance(x, bytes) and x[:4] == b"PAR1":
            with _locked(tmp_path, 0.0):  # [ledger_locked] if the check still held it
                seen.append(len(x))
        return real(x)

    monkeypatch.setattr(search, "_sha", probe)
    assert check_ledger(tmp_path).ok and seen


def test_expect_hash_catches_a_full_rewrite(tmp_path):
    rng = np.random.default_rng(27)
    led = SearchLedger(tmp_path)
    record(led, sheet(seed=0), rng.normal(size=50))
    b = record(led, sheet(seed=1), rng.normal(size=50))
    record(led, sheet(seed=2), rng.normal(size=50))
    kept = led.entries()[-1].hash
    rechain(tmp_path, [e for e in led.entries() if e.run_id != b])
    (tmp_path / "series" / f"{b}.parquet").unlink()
    assert check_ledger(tmp_path).ok  # a full rewrite is invisible without a hash kept elsewhere
    chk = check_ledger(tmp_path, expect_hash=kept)
    assert not chk.ok and chk.expect_found is False and "expected hash" in chk.detail
    assert check_ledger(tmp_path, expect_hash=led.entries()[-1].hash).expect_found


def test_close_without_an_open_start_breaks_the_chain(tmp_path):
    led = SearchLedger(tmp_path)
    rid = record(led, sheet(), np.ones(5))
    e = led.entries()
    rechain(tmp_path, [*e, e[1].model_copy(update={"kind": "fail", "error_code": "x"})])
    chk = check_ledger(tmp_path)
    assert not chk.chain and f"run {rid}: a fail entry without an open start" in chk.detail
    rechain(tmp_path, [e[1], e[0]])  # a completion before its start
    assert "a complete entry without an open start" in check_ledger(tmp_path).detail


def test_two_starts_for_one_run_break_the_chain(tmp_path):
    led = SearchLedger(tmp_path)
    record(led, sheet(), np.ones(5))
    e = led.entries()
    rechain(tmp_path, [e[0], e[0], e[1]])
    chk = check_ledger(tmp_path)
    assert not chk.chain and "two start entries" in chk.detail


def test_series_file_is_fixed(tmp_path):
    """A forged entry pointing outside the ledger is unreadable."""
    led = SearchLedger(tmp_path)
    record(led, sheet(), np.ones(5))
    e = led.entries()
    with pytest.raises(ValueError, match="series_file must be"):
        type(e[1])(**{**e[1].model_dump(), "series_file": "../outside.bin"})
    lines = (tmp_path / "entries.jsonl").read_text().splitlines()
    d = json.loads(lines[1])
    d["series_file"] = "../outside.bin"
    (tmp_path / "entries.jsonl").write_text(lines[0] + "\n" + json.dumps(d) + "\n")
    chk = check_ledger(tmp_path)
    assert not chk.chain and "line 2 unreadable" in chk.detail


def test_open_run_matches_the_parsed_run_id(tmp_path):
    led = SearchLedger(tmp_path)
    a = led.start(sheet(seed=0), data_fingerprint="fp", model_code_version={})
    b = led.start(sheet(seed=1), data_fingerprint="fp", model_code_version={})
    led.fail(a, b)  # b's id appears inside a's entry, as a value
    led.fail(b, "x")
    assert check_ledger(tmp_path).ok


def test_killed_or_failed_counts_within_the_family():
    led = SearchLedger()
    led.start(sheet(seed=0), data_fingerprint="fp", model_code_version={})  # killed, outside family x
    sx = sheet(seed=1, family="x")
    record(led, sx, np.ones(5))
    c = search_counts(led.entries(), sx)
    assert c.killed_or_failed == 0 and c.family_runs == 1 and c.ledger_runs == 2
    assert search_counts(led.entries(), sheet(seed=0)).killed_or_failed == 1


@pytest.mark.parametrize(("variants", "unreliable"), [(3, False), (4, True)])
def test_n_eff_unreliable_boundary(variants, unreliable):
    rng = np.random.default_rng(28)
    led = SearchLedger()
    for k in range(variants):
        rid = record(led, sheet(seed=k), rng.normal(size=3))
    t = effective_trials(led.entries(), sheet(seed=variants - 1), current_run_id=rid, path=led.path)
    assert led.entries()[-1].n == 3 and t.n_eff_unreliable is unreliable


@pytest.mark.parametrize(("common", "pairs"), [(251, 0), (252, 1)])
def test_common_dates_boundary(common, pairs):
    rng = np.random.default_rng(29)
    a, b = rng.normal(size=300), rng.normal(size=300)
    x = np.full((600, 2), np.nan)
    x[:300, 0] = a
    x[300 - common : 600 - common, 1] = b
    assert rho_bar_matrix(pd.DataFrame(x)).pairs_used == pairs


def test_rho_matrix_random_partial_overlaps_match_the_oracle():
    rng = np.random.default_rng(30)
    worst = 0.0
    for _ in range(60):
        k, n = int(rng.integers(2, 7)), 700
        f = rng.normal(size=n)
        x = np.full((n, k), np.nan)
        for j in range(k):
            lo = int(rng.integers(0, 300))
            hi = int(rng.integers(lo + 200, n))
            x[lo:hi, j] = rng.normal() * f[lo:hi] + rng.normal(size=hi - lo) + rng.normal() * 100
            x[rng.random(n) < 0.1, j] = np.nan
        df = pd.DataFrame(x)
        cols = [df[c].dropna() for c in df.columns]
        used = sum(len(pd.concat([cols[i], cols[j]], axis=1).dropna()) >= COMMON_DATES_MIN["session"]
                   for i in range(k) for j in range(i + 1, k))  # fmt: skip
        got = rho_bar_matrix(df)
        assert got.pairs_used == used
        want = _pairwise_rho(cols)
        worst = max(worst, abs(got.rho_bar - want))
    assert worst < 1e-9


def test_rho_is_clipped_after_the_mean_not_per_pair():
    rng = np.random.default_rng(31)
    f, g = rng.normal(size=600), rng.normal(size=600)
    x = np.c_[f, f + g, -f + 3 * g]  # pairs: about +0.7, -0.7, +0.4: mean about 0.15
    got = rho_bar_matrix(pd.DataFrame(x))
    r = np.corrcoef(x.T)
    assert got.rho_bar == pytest.approx((r[0, 1] + r[0, 2] + r[1, 2]) / 3, abs=1e-12)
    assert got.n_measured == 3 and not got.clipped


def test_intraday_statistic_instants(tmp_path):
    """Two decisions on one day are two keys: aware instants are stored as UTC ISO instants."""
    led = SearchLedger(tmp_path)
    rid = led.start(sheet(), data_fingerprint="fp", model_code_version={})
    ts = tuple(pd.date_range("2024-01-02 14:00", periods=4, freq="6h", tz="UTC").to_pydatetime())
    rets = pd.Series([0.1, 0.2], index=[ts[0].date(), ts[2].date()])
    led.complete(rid, returns=rets, statistic=Stat("signal_link", "decision", ts, np.arange(4.0)))
    df = pd.read_parquet(tmp_path / "series" / f"{rid}.parquet")
    assert list(df["date"]) == sorted([ts[0].date().isoformat(), ts[2].date().isoformat(),
                                       *(t.isoformat() for t in ts)])  # fmt: skip
    assert led.entries()[-1].n == 4
    rid2 = led.start(sheet(seed=1), data_fingerprint="fp", model_code_version={})
    naive = (datetime(2024, 1, 2, 14, 0),)
    with pytest.raises(QuantLabError, match="ledger_bad_series"):
        led.complete(rid2, returns=pd.Series(dtype=float), statistic=Stat("x", "decision", naive, np.ones(1)))


def test_evaluation_checks_the_links_too():
    """An edit with its own hash recomputed still breaks the next entry's prev_hash."""
    led = SearchLedger()
    record(led, sheet(seed=0), np.ones(10))
    rid = record(led, sheet(seed=1), np.ones(10))
    entries = led.entries()
    e = entries[0].model_copy(update={"family": "elsewhere"})
    entries[0] = e.model_copy(update={"hash": entry_hash(e)})
    with pytest.raises(QuantLabError, match="ledger_chain_broken.*prev_hash"):
        effective_trials(entries, sheet(seed=1), current_run_id=rid, path=led.path)


def test_family_star_counts_the_whole_ledger():
    led = SearchLedger()
    rng = np.random.default_rng(1)
    record(led, run_sheet(world(), id="a"), rng.normal(size=30))
    record(led, run_sheet(world(), id="b", family="x"), rng.normal(size=30))
    star = sheet(seed=3, family="*")
    rid = record(led, star, rng.normal(size=30))
    assert search.effective_family(star) is None
    c = search_counts(led.entries(), star)
    assert c.family is None and c.family_variants == c.ledger_variants == 3
    assert effective_trials(led.entries(), star, current_run_id=rid, path=led.path).n == 3
    # a start of family * belongs to no named family
    assert search_counts(led.entries(), sheet(seed=4, family="x")).family_runs == 1


def test_family_star_is_not_disclosed_as_defaulted():
    w = world()
    r = run_backtest(run_sheet(w, family="*"), w.catalog())
    assert "family_defaulted" not in codes(r.evaluation.disclosures)
    assert r.evaluation.search.counts.family is None


def test_variant_hash_format_is_checked():
    e = legacy_start_entry()
    for bad in ("", "x", "A" * 64, "a" * 63):
        with pytest.raises(ValidationError):
            LedgerEntry(**{**e.dump(), "at": e.at, "variant_hash": bad, "hash": ""})


def test_only_an_absent_variant_hash_falls_back_to_the_sheet_hash():
    e = legacy_start_entry(sheet_hash="a" * 64)
    assert variant_key(e.model_copy(update={"variant_hash": "b" * 64}))[0] == "b" * 64
    assert (
        variant_key(e.model_copy(update={"variant_hash": ""}))[0] == ""
    )  # set, even if empty: never the sheet's


def test_ledger_statistic_fallback_is_cut_at_bankruptcy():
    from backtest_world import levered_crash_world
    from quant_lab.backtest.search import ledger_statistic

    r = levered_crash_world().run(options=RunOptions(ledger=False, statistic=False))
    assert r.statistic is None
    s = ledger_statistic(r)
    assert len(s.values) == len(s.dates) == 31 and s.values[30] == pytest.approx(-1.0)
    cont = levered_crash_world(on_bankrupt="continue").run(options=RunOptions(ledger=False, statistic=False))
    assert len(ledger_statistic(cont).values) == 60


# --- N_eff: the common-dates minimum per frequency, identical series --------------------------------------------

IC = {"quantity": "signal_link", "direction": "greater"}
MONTHS = tuple(pd.date_range("2010-01-29", periods=240, freq="BME").date)


def near_identical(led: SearchLedger, k: int, length: int, *, noise: float, frequency: str, dates=None,
                   evaluation=None) -> tuple[str, object]:  # fmt: skip
    """``k`` variants of one common series plus independent noise of sd ``noise``; the last run id and sheet."""
    rng = np.random.default_rng([k, length])
    f = rng.normal(size=length)
    dates = dates if dates is not None else (MONTHS if frequency == "decision" else DATES)
    hyp = IC if frequency == "decision" else None
    rid = s = None
    for j in range(k):
        s = sheet(seed=j, hypothesis=hyp, evaluation=evaluation)
        rid = record(led, s, f + noise * rng.normal(size=length), dates=dates, frequency=frequency)
    return rid, s


def trials_of(led: SearchLedger, rid: str, s):
    return effective_trials(led.entries(), s, current_run_id=rid, path=led.path)


def test_monthly_ic_variants_pair_from_60_decisions():  # 20 near-identical monthly IC variants over 10 years
    led = SearchLedger()
    rid, s = near_identical(led, 20, 120, noise=0.05, frequency="decision")
    t = trials_of(led, rid, s)
    assert t.n == 20 and t.merged_identical == 0
    assert t.pairs_used > 0 and t.n_eff < 3.0  # 20 with a 252-date minimum


def test_session_series_keep_252():  # 200 sessions in common: no pair
    led = SearchLedger()
    rid, s = near_identical(led, 5, 200, noise=0.05, frequency="session")
    t = trials_of(led, rid, s)
    assert t.pairs_used == 0 and t.n_eff == 5.0


def test_under_60_common_decisions_stay_independent():
    led = SearchLedger()
    rid, s = near_identical(led, 5, 50, noise=0.05, frequency="decision")
    assert trials_of(led, rid, s).n_eff == 5.0


def test_sheet_search_parameters_set_the_minimum():
    led = SearchLedger()
    ev = {"lookahead_check": "off", "search": {"common_dates_decision": 40}}
    rid, s = near_identical(led, 5, 50, noise=0.05, frequency="decision", evaluation=ev)
    assert trials_of(led, rid, s).pairs_used == 10
    led2 = SearchLedger(led.path.parent / "other")
    ev = {"lookahead_check": "off", "search": {"common_dates_session": 300}}
    rid, s = near_identical(led2, 3, 280, noise=0.05, frequency="session", evaluation=ev)
    assert trials_of(led2, rid, s).pairs_used == 0


def test_unknown_frequency_takes_the_larger_minimum():
    led = SearchLedger()
    rid, s = near_identical(led, 3, 100, noise=0.05, frequency="weekly", dates=DATES)
    t = trials_of(led, rid, s)
    assert t.n_comparable == 3 and t.pairs_used == 0 and t.n_eff == 3.0


def test_common_dates_min_are_the_sheet_defaults():
    spec = sheet_module.SearchSpec()
    assert COMMON_DATES_MIN == {"session": spec.common_dates_session, "decision": spec.common_dates_decision}
    assert COMMON_DATES_MIN == {"session": 252, "decision": 60}


WEEKDAYS = ("mon", "tue", "wed", "thu", "fri")


def construction(k: int, *, hypothesis=IC, evaluation=None, seed=0):
    """Variant ``k`` of one signal: another construction (here its decision weekday), the same test."""
    return run_sheet(world(), seed=seed, hypothesis=hypothesis, schedule={"weekly": WEEKDAYS[k]},
                     evaluation=evaluation or {"lookahead_check": "off"})  # fmt: skip


def same_ic_two_portfolios(led: SearchLedger) -> tuple[str, object]:
    """Two constructions on one signal: their IC series are the same, their sheets two variants."""
    ic = np.random.default_rng(31).normal(0.02, 0.1, 120)
    ic[[3, 40]] = np.nan
    rid = s = None
    for k in (0, 1):
        s = construction(k)
        rid = record(led, s, ic, dates=MONTHS, frequency="decision")
    return rid, s


def test_identical_series_are_one_trial():
    led = SearchLedger()
    rid, s = same_ic_two_portfolios(led)
    t = trials_of(led, rid, s)
    assert (t.n, t.merged_identical, t.trial_var_n) == (1, 1, 1)
    assert t.n_comparable == 1 and t.n_eff == 1.0 and t.pairs_used == 0


def test_identical_series_leave_the_trial_variance():  # 3 variants, two identical: 2 Sharpes in V
    led = SearchLedger()
    rng = np.random.default_rng(32)
    x, y = rng.normal(0.01, 1, 120), rng.normal(0.2, 1, 120)
    record(led, construction(0), x, dates=MONTHS, frequency="decision")
    record(led, construction(1), y, dates=MONTHS, frequency="decision")
    rid = record(led, construction(2), x, dates=MONTHS, frequency="decision")
    t = trials_of(led, rid, construction(2))
    assert (t.n, t.n_comparable, t.merged_identical, t.trial_var_n) == (2, 2, 1, 2)
    sh = [e.sharpe for e in led.entries() if e.kind == "complete"][:2]
    assert t.trial_sharpe_var == pytest.approx(float(np.var(sh, ddof=1)))


def test_missing_file_never_merges():  # a variant without a readable series is independent
    led = SearchLedger()
    rid, s = same_ic_two_portfolios(led)
    first = next(e for e in led.entries() if e.kind == "complete")
    (led.path / first.series_file).unlink()
    t = trials_of(led, rid, s)
    assert t.n == 2 and t.merged_identical == 0 and t.not_comparable["series_missing"] == 1
    assert t.trial_var_n == 2


def test_changed_file_never_merges():
    led = SearchLedger()
    rid, s = same_ic_two_portfolios(led)
    first = next(e for e in led.entries() if e.kind == "complete")
    f = led.path / first.series_file
    f.write_bytes(f.read_bytes() + b"\0")
    t = trials_of(led, rid, s)
    assert t.n == 2 and t.merged_identical == 0 and t.not_comparable["series_hash"] == 1


def ic_pair(led: SearchLedger, first, second, *, dates=MONTHS, second_dates=None) -> tuple[str, object]:
    record(led, construction(0), first, dates=dates, frequency="decision")
    rid = record(led, construction(1), second, dates=second_dates or dates, frequency="decision")
    return rid, construction(1)


def test_series_without_a_finite_value_never_merge():
    led = SearchLedger()
    rid, s = ic_pair(led, np.full(10, np.nan), np.full(10, np.nan))
    t = trials_of(led, rid, s)
    assert t.n == 2 and t.merged_identical == 0


def test_shifted_dates_are_not_identical():
    led = SearchLedger()
    x = np.random.default_rng(33).normal(size=100)
    rid, s = ic_pair(led, x, x, dates=MONTHS[:100], second_dates=MONTHS[1:101])
    assert trials_of(led, rid, s).merged_identical == 0


def test_seed_only_difference_is_another_trial():  # the seed draws every null: k seeds are k null p values
    led = SearchLedger()
    ic = np.random.default_rng(35).normal(0.02, 0.1, 120)
    for seed in (0, 1):
        s = construction(0, seed=seed)
        rid = record(led, s, ic, dates=MONTHS, frequency="decision")
    assert (trials_of(led, rid, s).n, trials_of(led, rid, s).merged_identical) == (2, 0)


def test_identical_return_series_never_merge():  # their nulls and net legs differ with the construction
    led = SearchLedger()
    x = np.random.default_rng(36).normal(0.001, 0.01, 300)
    record(led, construction(0, hypothesis=None), x)
    rid = record(led, construction(1, hypothesis=None), x)
    t = trials_of(led, rid, construction(1, hypothesis=None))
    assert (t.n, t.merged_identical) == (2, 0)
    alpha_led = SearchLedger(led.path.parent / "alpha")
    record(alpha_led, construction(0, hypothesis=alpha()), x)
    rid = record(alpha_led, construction(1, hypothesis=alpha()), x)
    assert trials_of(alpha_led, rid, construction(1, hypothesis=alpha())).n == 2


def test_statistic_key_ignores_nan():
    d3 = np.array([date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)], dtype=object)
    assert statistic_key(d3, np.array([0.1, np.nan, 0.2])) == statistic_key(d3[[0, 2]], np.array([0.1, 0.2]))
    iso = np.array([d.isoformat() for d in d3], dtype=object)  # as the series file stores them
    assert statistic_key(iso, np.array([0.1, 0.0, 0.2])) == statistic_key(d3, np.array([0.1, -0.0, 0.2]))
    assert statistic_key(d3[::-1], np.array([0.2, 0.0, 0.1])) == statistic_key(d3, np.array([0.1, 0.0, 0.2]))
    assert statistic_key(d3, np.array([0.1, 0.0, 0.2])) != statistic_key(
        d3, np.array([0.1, 0.0, 0.2 + 1e-16])
    )
    assert statistic_key(d3, np.array([0.1, 0.0, 0.2])) != statistic_key(d3, np.array([0.1, 0.0, np.inf]))


def test_statistic_key_is_injective_and_order_free():
    same = np.array(["2024-01-02", "2024-01-02"], dtype=object)  # equal dates: their order is irrelevant
    assert statistic_key(same, np.array([0.1, 0.2])) == statistic_key(same, np.array([0.2, 0.1]))
    assert statistic_key(np.array(["a"], dtype=object), np.array([0.1])) != statistic_key(
        np.array([], dtype=object), np.array([])
    )
    for bad in ("2024-01-02\n2024-01-03", "2024-01-02\0"):
        with pytest.raises(QuantLabError, match="ledger_bad_series"):
            statistic_key(np.array([bad], dtype=object), np.array([0.1]))


def test_draws_edit_on_short_signal_link_does_not_double_n_eff():
    """Guards the variant hash's exclusion of the draws (one variant run twice), not the identical-series merge."""
    w = world()
    ev = {"lookahead_check": "off", "nulls": {"draws": 20}}
    run_backtest(run_sheet(w, hypothesis=IC, evaluation=ev), w.catalog())
    ev = {"lookahead_check": "off", "nulls": {"draws": 200}}
    r = run_backtest(run_sheet(w, hypothesis=IC, evaluation=ev), w.catalog())
    assert r.evaluation.search.trials.n == 1 and r.evaluation.search.trials.n_eff == 1.0


def test_search_parameters_disclosed():
    w = world()
    ev = {"lookahead_check": "off", "search": {"common_dates_decision": 40}}
    r = run_backtest(run_sheet(w, hypothesis=IC, evaluation=ev), w.catalog())
    d = next(x for x in r.evaluation.disclosures if x.code == "search_parameters_changed")
    assert "common_dates_decision 40" in d.message and "this run's pairs need 40 common dates" in d.message
    assert r.evaluation.search.trials.min_common == 40
    plain = run_backtest(run_sheet(w, hypothesis=IC), w.catalog())
    assert "search_parameters_changed" not in codes(plain.evaluation.disclosures)
    off = run_backtest(
        run_sheet(w, hypothesis=IC, evaluation=ev), w.catalog(), options=RunOptions(ledger=False)
    )
    assert "search_parameters_changed" not in codes(off.evaluation.disclosures)


def test_other_frequency_parameter_says_it_does_not_apply():
    w = world()
    ev = {"lookahead_check": "off", "search": {"common_dates_decision": 40}}
    r = run_backtest(run_sheet(w, evaluation=ev), w.catalog())  # a per-session series
    d = next(x for x in r.evaluation.disclosures if x.code == "search_parameters_changed")
    assert "this run's pairs need 252 common dates" in d.message


def test_min_common_is_recorded():
    led = SearchLedger()
    rid, s = near_identical(led, 2, 70, noise=0.05, frequency="decision")
    assert trials_of(led, rid, s).min_common == 60
    led2 = SearchLedger(led.path.parent / "sessions")
    rid, s = near_identical(led2, 2, 70, noise=0.05, frequency="session")
    assert trials_of(led2, rid, s).min_common == 252


# --- a merge needs the same test as well as the same series ---------------------------------------------------


def one_series_two_tests(led: SearchLedger, first: dict, second: dict) -> tuple[str, object]:
    """Two variants storing one IC series, with the sheet fields ``first`` and ``second`` (``hypothesis`` and
    ``evaluation`` overrides)."""
    ic = np.random.default_rng(34).normal(0.02, 0.1, 120)
    rid = s = None
    for k, over in enumerate((first, second)):
        hyp = {**IC, **over.get("hypothesis", {})}
        ev = {"lookahead_check": "off", **over.get("evaluation", {})}
        s = construction(k, hypothesis=hyp, evaluation=ev)
        rid = record(led, s, ic, dates=MONTHS, frequency="decision")
    return rid, s


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({"hypothesis": {"direction": "greater"}}, {"hypothesis": {"direction": "less"}}),
        ({"hypothesis": {"threshold": 0.0}}, {"hypothesis": {"threshold": 0.05}}),
        ({"evaluation": {"predictive_se": "ols"}}, {"evaluation": {"predictive_se": "ewc"}}),
        ({"evaluation": {"nulls": {"kind": "relabel"}}}, {"evaluation": {"nulls": {"kind": "time_shift"}}}),
        ({}, {"evaluation": {"search": {"common_dates_decision": 40}}}),
    ],
)
def test_same_series_another_test_is_another_trial(first, second):
    led = SearchLedger()
    rid, s = one_series_two_tests(led, first, second)
    t = trials_of(led, rid, s)
    assert (t.n, t.merged_identical) == (2, 0)


def test_same_series_same_test_is_one_trial():
    led = SearchLedger()
    rid, s = one_series_two_tests(led, {"evaluation": {"nulls": {"draws": 20}}}, {})
    assert (trials_of(led, rid, s).n, trials_of(led, rid, s).merged_identical) == (1, 1)


def test_start_entry_records_the_inference_hash():
    led = SearchLedger()
    s = sheet(hypothesis=IC)
    led.start(s, data_fingerprint="fp", model_code_version={})
    e = led.entries()[0]
    assert e.inference_hash == search.inference_hash(s)
    assert search.inference_hash(construction(2)) == search.inference_hash(
        construction(3)
    )  # the construction
    assert search.inference_hash(sheet(seed=5, hypothesis=IC)) != e.inference_hash  # the seed draws the nulls
    other = sheet(hypothesis={**IC, "direction": "less"})
    assert search.inference_hash(other) != e.inference_hash


def test_dump_omits_absent_inference_hash():
    e = legacy_start_entry()
    assert "inference_hash" not in e.dump()
    with_ih = LedgerEntry(**{**e.dump(), "at": e.at, "inference_hash": "c" * 64, "hash": ""})
    assert with_ih.dump()["inference_hash"] == "c" * 64 and entry_hash(with_ih) != entry_hash(e)
    with pytest.raises(ValidationError, match="inference_hash"):
        LedgerEntry(kind="fail", run_id="r", at=e.at, prev_hash="p", error_code="x", inference_hash="c" * 64)


def test_entries_without_inference_hash_never_merge(monkeypatch):
    monkeypatch.setattr(search, "inference_hash", lambda _s: None)  # entries as written before it
    led = SearchLedger()
    rid, s = one_series_two_tests(led, {}, {})  # one series, one test: the older entries cannot show it
    assert (trials_of(led, rid, s).n, trials_of(led, rid, s).merged_identical) == (2, 0)


def test_an_older_entry_never_merges_with_a_newer_one(monkeypatch):
    led = SearchLedger()
    ic = np.random.default_rng(37).normal(0.02, 0.1, 120)
    real = search.inference_hash
    monkeypatch.setattr(search, "inference_hash", lambda _s: None)
    record(led, construction(0), ic, dates=MONTHS, frequency="decision")
    monkeypatch.setattr(search, "inference_hash", real)
    rid = record(led, construction(1), ic, dates=MONTHS, frequency="decision")
    starts = [e for e in led.entries() if e.kind == "start"]
    assert [e.inference_hash is None for e in starts] == [True, False]
    assert trials_of(led, rid, construction(1)).n == 2


def test_constant_series_never_merge():  # e.g. two signals that score every name alike
    led = SearchLedger()
    rid, s = ic_pair(led, np.zeros(120), np.zeros(120))
    assert trials_of(led, rid, s).n == 2
    led2 = SearchLedger(led.path.parent / "one-value")
    one = np.full(120, np.nan)
    one[7] = 0.3
    rid, s = ic_pair(led2, one, one)
    assert trials_of(led2, rid, s).n == 2


def noisy_world(entities=("A", "B", "C", "D", "E")) -> World:
    """Random daily returns, so a rank IC varies from decision to decision."""
    rng = np.random.default_rng(38)
    w = World(entities, start=DAYS[0], end=DAYS[-1])
    for e in entities:
        p = 100.0
        for d in DAYS:
            p *= 1.0 + rng.normal(0.0, 0.02)
            w.price(e, d, p)
    return w


def test_merge_is_disclosed_and_in_the_plain_box():
    w = noisy_world()
    sig = {"model": {"name": "momentum", "version": "1", "params": {"lookback": 5, "skip": 0}}}
    # one signal, two constructions: the same rank IC series
    run_backtest(
        run_sheet(w, signal=sig, hypothesis=IC, portfolio={"score": {}, "long_only": True}), w.catalog()
    )
    r = run_backtest(run_sheet(w, signal=sig, hypothesis=IC, portfolio={"score": {}, "long_only": False}),
                     w.catalog())  # fmt: skip
    assert r.evaluation.search.trials.merged_identical == 1
    d = next(x for x in r.evaluation.disclosures if x.code == "identical_series_merged")
    assert d.count == 1 and "1 variant" in d.message
    assert "1 identical series merged" in r.result.plain.n_variants


# --- runs recorded after a result (since_run) --------------------------------------------------------------


def _noise(seed: int, n: int = 600) -> np.ndarray:
    return np.random.default_rng([seed, 31]).normal(0.0, 0.01, n)


def _since(led: SearchLedger, rid: str, **kw):
    entries = led.entries()
    c = next(e for e in entries if e.kind == "complete" and e.run_id == rid)
    kw = {"p_one_sided": 0.003, "leg": "registered", "net_leg_p": None, **kw}
    return since_run(entries, run_id=rid, prefix_hash=kw.pop("prefix_hash", c.hash), path=led.path, **kw)


def test_since_counts_the_family_and_the_ledger():
    led = SearchLedger()
    first = record(led, sheet(seed=0, family="f"), _noise(0))
    for k in range(1, 4):
        record(led, sheet(seed=k, family="f"), _noise(k))
    for k in range(2):
        record(led, sheet(seed=10 + k, family="g"), _noise(10 + k))
    s = _since(led, first)
    assert s.status == "runs_after" and s.counts == "n_eff"
    assert (s.runs_after, s.variants_after, s.ledger_runs_after, s.ledger_variants_after) == (3, 3, 5, 5)
    assert s.n_eff_then == 1.0 and 3.5 < s.n_eff_now <= 4.0  # independent noise: about four trials
    assert s.corrected_p_then == sidak(0.003, 1.0) and s.corrected_p_now == sidak(0.003, s.n_eff_now)
    assert s.corrected_p_now > s.corrected_p_then
    assert s.ledger_wide_n_eff_now > s.n_eff_now and s.ledger_wide_corrected_p_now >= s.corrected_p_now
    assert s.renamed is None


def test_since_on_the_last_run_is_current():
    led = SearchLedger()
    record(led, sheet(seed=0, family="f"), _noise(0))
    last = record(led, sheet(seed=1, family="f"), _noise(1))
    s = _since(led, last)
    assert (s.status, s.runs_after, s.ledger_runs_after) == ("current", 0, 0)
    assert s.n_eff_now == s.n_eff_then and s.corrected_p_now == s.corrected_p_then


def test_since_a_rerun_adds_a_run_not_a_variant():
    led = SearchLedger()
    first = record(led, sheet(seed=0, family="f"), _noise(0))
    other = record(led, sheet(seed=1, family="f"), _noise(1))
    record(led, sheet(seed=0, family="f"), _noise(0))  # the first variant run again
    s = _since(led, other)
    assert (s.status, s.runs_after, s.variants_after) == ("runs_after", 1, 0)
    assert s.n_eff_now == s.n_eff_then
    assert _since(led, first).variants_after == 1


def test_own_completion_represents_the_run():
    """Two completions of one variant with different series: read later, each run is its variant's trial."""
    led = SearchLedger()
    base = _noise(1)
    record(led, sheet(seed=5, family="f"), base + 0.002 * _noise(7))  # close to the first series
    first = record(led, sheet(seed=0, family="f"), base)
    second = record(led, sheet(seed=0, family="f"), _noise(2))
    s = _since(led, first)
    entries = led.entries()
    own = effective_trials(entries, sheet(seed=0, family="f"), current_run_id=first, through="ledger").n_eff
    latest = effective_trials(
        entries, sheet(seed=0, family="f"), current_run_id=second, through="ledger"
    ).n_eff
    assert s.n_eff_now == own != latest and own < 1.2 < latest
    assert effective_trials(entries, sheet(seed=0, family="f"), current_run_id=first).n_eff == own  # prefix


def test_effective_trials_through_refuses_another_word():
    led = SearchLedger()
    rid = record(led, sheet(), _noise(0))
    with pytest.raises(QuantLabError, match="bad_option"):
        effective_trials(led.entries(), sheet(), current_run_id=rid, through="all")


@pytest.mark.parametrize("leg", ["net_leg", "full_n"])
def test_since_on_variants_for_the_net_leg_and_a_long_biased_plain_leg(leg):
    led = SearchLedger()
    first = record(led, sheet(seed=0, family="f"), _noise(0))
    for k in range(1, 4):
        record(led, sheet(seed=k, family="f"), _noise(0) + 0.001 * _noise(k))  # correlated: N_eff below 4
    s = _since(led, first, leg=leg, net_leg_p=0.01 if leg == "net_leg" else None, p_one_sided=0.02)
    p = 0.01 if leg == "net_leg" else 0.02
    assert s.counts == "variants" and (s.n_eff_then, s.n_eff_now) == (1.0, 4.0)
    assert s.corrected_p_now == sidak(p, 4) and s.corrected_p_then == sidak(p, 1)
    assert _since(led, first).n_eff_now < 2.0  # the registered leg: N_eff


def test_since_statuses():
    led = SearchLedger()
    rid = record(led, sheet(seed=0, family="f"), _noise(0))
    record(led, sheet(seed=1, family="f"), _noise(1))
    entries = led.entries()
    first_at = entries[0].at
    assert _since(led, rid, prefix_hash="0" * 64).status == "ledger_changed"
    assert since_run(entries, run_id=None, prefix_hash=None, p_one_sided=0.1).status == "not_recorded"
    gone = since_run(entries, run_id="nope", prefix_hash="0" * 64, p_one_sided=0.1, path=led.path)
    assert gone.status == "run_not_in_ledger" and gone.corrected_p_now is None
    same = since_run(entries, run_id="nope", prefix_hash="0" * 64, p_one_sided=0.1, path=led.path,
                     first_entry_at=first_at)  # fmt: skip
    assert same.status == "ledger_changed"  # the ledger the run was recorded in lost its entries
    started = since_run(
        entries[:-1], run_id=entries[-1].run_id, prefix_hash=None, p_one_sided=0.1, path=led.path
    )
    assert started.status == "ledger_changed"  # its start without its completion
    broken = [entries[0], entries[2], entries[1], *entries[3:]]
    assert (
        since_run(broken, run_id=rid, prefix_hash=None, p_one_sided=0.1, path=led.path).status
        == "ledger_changed"
    )
    assert (
        since_run([], run_id=rid, prefix_hash=None, p_one_sided=0.1, path=led.path).status
        == "run_not_in_ledger"
    )
    with pytest.raises(QuantLabError, match="bad_option"):
        _since(led, rid, leg="other")


def test_since_finds_the_variant_in_another_family():
    led = SearchLedger()
    rid = record(led, sheet(seed=0, family="f"), _noise(0))
    record(led, sheet(seed=9, family="g"), _noise(9))
    assert _since(led, rid).renamed is None  # a new variant in a new family is not a rename
    record(led, sheet(seed=0, family="g"), _noise(0))  # the same variant hash under family g
    assert _since(led, rid).renamed == {"family": "g", "variants": 2, "by": "variant"}


def test_a_direction_or_threshold_picked_after_the_data_is_another_trial():
    """One series put to greater, less, two-sided and a threshold: four tests of one series are four trials, outside
    the correlation measure (the series correlate at 1)."""
    v = np.random.default_rng(92).normal(0.0, 0.01, 600)
    led = SearchLedger()
    rid = None
    for h in ({"quantity": "excess_return", "direction": "greater"},
              {"quantity": "excess_return", "direction": "less"},
              {"quantity": "excess_return", "direction": "two_sided"},
              {"quantity": "excess_return", "direction": "greater", "threshold": 0.001}):  # fmt: skip
        rid = record(led, sheet(hypothesis=h), v)
    last = sheet(hypothesis={"quantity": "excess_return", "direction": "greater", "threshold": 0.001})
    t = effective_trials(led.entries(), last, current_run_id=rid, path=led.path)
    assert (t.n, t.test_variants, t.seed_variants) == (4, 3, 0)
    assert t.n_eff == pytest.approx(4.0) and t.n_eff <= t.n  # one column for the series, three tests added


def test_seeds_on_one_series_stay_one_trial_and_are_counted():
    v = np.random.default_rng(93).normal(0.0, 0.01, 600)
    led = SearchLedger()
    rid = None
    for k in range(6):
        rid = record(led, sheet(seed=k), v)
    t = effective_trials(led.entries(), sheet(seed=5), current_run_id=rid, path=led.path)
    assert (t.n, t.seed_variants, t.test_variants) == (6, 5, 0) and t.n_eff == pytest.approx(1.0)


def test_seedless_hash_joins_seeds_only():
    from quant_lab.backtest.search import seedless_hash

    assert (
        seedless_hash(sheet(seed=1))
        == seedless_hash(sheet(seed=2))
        != seedless_hash(sheet(seed=1, hypothesis={"quantity": "excess_return", "direction": "less"}))
    )
    led = SearchLedger()
    record(led, sheet(seed=3), np.zeros(5))
    start = led.entries()[0]
    assert start.seedless_hash == seedless_hash(sheet(seed=3)) and start.variant_hash == variant_hash(
        sheet(seed=3)
    )


def test_rename_and_seed_twin_detectors():
    from quant_lab.backtest.search import seed_twin_in_other_family, variant_in_other_family

    led = SearchLedger()
    record(led, sheet(seed=0, family="old"), np.zeros(5))
    record(led, sheet(seed=4, family="old"), np.zeros(5))
    record(led, sheet(seed=0, family="new"), np.zeros(5))
    record(led, sheet(seed=8, family="*"), np.zeros(5))
    entries = led.entries()
    starts = [e for e in entries if e.kind == "start"]
    assert variant_in_other_family(entries, starts[2]) == ("old", 2)
    assert seed_twin_in_other_family(entries, starts[2]) == ("old", 2)  # seed 4 differs only by its seed
    assert variant_in_other_family(entries, starts[3]) is None
    assert seed_twin_in_other_family(entries, starts[3])[0] == "old"
    old = starts[0].model_copy(update={"variant_hash": None, "seedless_hash": None, "rename_hash": None})
    assert variant_in_other_family(entries, old) is None and seed_twin_in_other_family(entries, old) is None


def test_ledger_route_and_home(monkeypatch, tmp_path):
    from quant_lab.backtest.search import is_home_ledger, ledger_route

    assert ledger_route(tmp_path) == "option" and ledger_route() == "environment"
    monkeypatch.delenv("QUANT_LAB_LEDGER")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert ledger_route() == "home" and is_home_ledger() and not is_home_ledger(tmp_path / "x")
    assert is_home_ledger(tmp_path / ".quant-lab" / "ledger")


def test_staggered_near_twins_count_their_models_not_their_windows():
    """Ten models, each with a near-twin on its own window of 260 sessions, staggered by 10: the twins correlate at
    about 1; models share 250 dates, too few to measure, and enter at 0: N_eff stays near the ten models, not
    below."""
    rng = np.random.default_rng(94)
    led = SearchLedger()
    rid = None
    for i in range(10):
        a, base = 10 * i, rng.normal(0.0, 0.01, 260)
        for k, v in enumerate((base, base + 0.0005 * rng.normal(size=260))):
            rid = record(led, sheet(seed=2 * i + k), v, dates=BIG_DATES[a : a + 260])
    t = effective_trials(led.entries(), sheet(seed=19), current_run_id=rid, path=led.path)
    assert t.n_measured == 20 and t.pairs_used == 10
    assert 10.0 <= t.n_eff <= 20.0


@pytest.mark.parametrize(
    "evaluation",
    [
        {"predictive_se": "ewc"},
        {"net_leg": {"against": "cash"}},
        {"net_leg": {"exposure_threshold": 1.0}},
        {"on_bankrupt": "continue"},
    ],
)
def test_another_evaluation_setting_on_one_series_is_another_trial(evaluation):
    v = np.random.default_rng(95).normal(0.0, 0.01, 600)
    led = SearchLedger()
    record(led, sheet(seed=1), v)
    other = sheet(seed=1, evaluation={"lookahead_check": "off", **evaluation})
    rid = record(led, other, v)
    t = effective_trials(led.entries(), other, current_run_id=rid, path=led.path)
    assert (t.n, t.test_variants, t.seed_variants) == (2, 1, 0) and t.n_eff == pytest.approx(2.0)


def test_n_eff_never_exceeds_the_trials():
    """Two directions on one series and two independent series: four trials, at most four."""
    rng = np.random.default_rng(96)
    v = rng.normal(0.0, 0.01, 600)
    led = SearchLedger()
    record(led, sheet(seed=1), v)
    record(led, sheet(seed=1, hypothesis={"quantity": "excess_return", "direction": "two_sided"}), v)
    record(led, sheet(seed=2), rng.normal(0.0, 0.01, 600))
    rid = record(led, sheet(seed=3), rng.normal(0.0, 0.01, 600))
    t = effective_trials(led.entries(), sheet(seed=3), current_run_id=rid, path=led.path)
    assert t.test_variants == 1 and 3.5 < t.n_eff <= t.n == 4


def test_identical_short_series_of_two_seeds_are_one_trial():
    v = np.random.default_rng(97).normal(0.0, 0.01, 200)  # shorter than the common-dates minimum
    led = SearchLedger()
    record(led, sheet(seed=1), v)
    rid = record(led, sheet(seed=2), v)
    t = effective_trials(led.entries(), sheet(seed=2), current_run_id=rid, path=led.path)
    assert (t.seed_variants, t.n_eff) == (1, 1.0)


def _with_id(s, new_id):
    return s.model_copy(update={"id": new_id})


def test_an_id_only_change_on_one_series_adds_no_trial():
    from quant_lab.backtest.search import rename_hash, seedless_hash

    assert seedless_hash(sheet(seed=1)) == seedless_hash(_with_id(sheet(seed=1), "other-id"))
    assert rename_hash(sheet(seed=1)) == rename_hash(_with_id(sheet(seed=1), "other-id"))
    assert rename_hash(sheet(seed=1)) != rename_hash(sheet(seed=2))
    v = np.random.default_rng(98).normal(0.0, 0.01, 600)
    led = SearchLedger()
    record(led, sheet(seed=1, family="f"), v)
    other = _with_id(sheet(seed=1, family="f"), "other-id")
    rid = record(led, other, v)
    t = effective_trials(led.entries(), other, current_run_id=rid, path=led.path)
    assert (t.n, t.test_variants, t.seed_variants) == (2, 0, 1) and t.n_eff == pytest.approx(1.0)


@pytest.mark.parametrize("seed", [0, 5])
def test_an_id_and_family_rename_is_detected(seed):
    from quant_lab.backtest.search import seed_twin_in_other_family, variant_in_other_family

    led = SearchLedger()
    record(led, sheet(seed=0, family="old"), np.zeros(5))
    record(led, _with_id(sheet(seed=seed, family="new"), "new-id"), np.zeros(5))
    entries = led.entries()
    start = [e for e in entries if e.kind == "start"][-1]
    if seed == 0:  # id and family renamed: the same variant otherwise
        assert variant_in_other_family(entries, start) == ("old", 1)
        assert seed_twin_in_other_family(entries, start) is None
    else:  # id, family and seed: a seed twin
        assert variant_in_other_family(entries, start) is None
        assert seed_twin_in_other_family(entries, start) == ("old", 1)


def test_a_rename_across_the_upgrade_is_detected_by_the_variant_hash():
    """An entry written before ``rename_hash`` existed (none) and a new one of the same variant hash in another
    family: a rename."""
    from quant_lab.backtest.search import seed_twin_in_other_family, variant_in_other_family

    led = SearchLedger()
    record(led, sheet(seed=0, family="old"), np.zeros(5))
    record(led, sheet(seed=0, family="new"), np.zeros(5))
    entries = led.entries()
    starts = [e for e in entries if e.kind == "start"]
    old = starts[0].model_copy(update={"rename_hash": None, "seedless_hash": None})
    mixed = [old if e is starts[0] else e for e in entries]
    assert variant_in_other_family(mixed, starts[1]) == ("old", 1)
    assert variant_in_other_family(mixed, old) == ("new", 1)
    assert seed_twin_in_other_family(mixed, starts[1]) is None  # the same variant: not a seed twin


# --- the useful gain on start entries ------------------------------------------------------------------------

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def test_ledger_records_useful_gain(tmp_path):
    from backtest_world import sheet_dict
    from quant_lab.backtest import parse_sheet

    book = SearchLedger(tmp_path / "led")
    for ug, want in ((None, 0.01), (0.03, 0.03), (0, 0.0)):
        d = sheet_dict() if ug is None else sheet_dict(evaluation={"useful_gain": ug})
        rid = book.start(parse_sheet(d), data_fingerprint="fp", model_code_version={"source_sha256": "x"})
        e = next(x for x in book.entries() if x.run_id == rid)
        assert e.useful_gain == want and isinstance(e.useful_gain, float) and e.dump()["useful_gain"] == want
        assert entry_hash(e) == e.hash
    assert check_ledger(tmp_path / "led").ok
    lines = (FIXTURES / "ledger_7beb545" / "entries.jsonl").read_text(encoding="utf-8").splitlines()
    for line in lines:  # written before the field: dumped without it, each re-hashes to its stored hash
        e = search._parse(line)
        assert e.useful_gain is None and "useful_gain" not in e.dump() and entry_hash(e) == e.hash
    done = next(json.loads(x) for x in lines if json.loads(x)["kind"] == "complete")
    with pytest.raises(ValidationError, match="useful_gain is written on start entries only"):
        search._parse(json.dumps({**done, "useful_gain": 0.01}))


def _start(run_id: str, family: str | None, useful_gain: float | None) -> LedgerEntry:
    return LedgerEntry(
        kind="start", run_id=run_id, at=datetime(2026, 1, 1, tzinfo=UTC), prev_hash="0" * 64,
        sheet_id="s", sheet_hash="h", family=family, data_fingerprint="fp", model_code_version={},
        kind_of_run="run", prepared=False, useful_gain=useful_gain,
    )  # fmt: skip


def test_useful_gain_changed():
    from quant_lab.backtest.search import useful_gain_changed

    run = _start("r9", "f", 0.005)
    prefix = [_start("r1", "f", 0.01), _start("r2", "f", 0.01), _start("r3", "f", 0.02),
              _start("o1", "other", 0.5), _start("n1", "f", None), run]  # fmt: skip
    assert useful_gain_changed(prefix, run) == (0.01, 0.02)
    same = _start("r9", "f", 0.01)
    assert useful_gain_changed([_start("r1", "f", 0.01), _start("o1", "other", 0.5), same], same) == ()
    # a start without the field (written before it) ran at the default 0.01
    assert useful_gain_changed([_start("n1", "f", None), run], run) == (0.01,)
    assert (
        useful_gain_changed([_start("n1", "f", None), _start("r9", "f", 0.01)], _start("r9", "f", 0.01)) == ()
    )
    assert useful_gain_changed(prefix, _start("r9", "f", None)) == (0.02,)


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _rundir_8063f1a(tmp_path):
    from quant_lab.backtest.sheet import load_sheet

    d = tmp_path / "old"
    shutil.copytree(FIXTURES / "rundir_8063f1a", d, ignore=shutil.ignore_patterns("README"))
    rid = json.loads((d / "run" / "result.json").read_text(encoding="utf-8"))["ledger"]["run_id"]
    return SearchLedger(d / "ledger"), load_sheet(d / "run" / "sheet.yaml"), rid


def test_effective_trials_reads_a_run_written_by_8063f1a(tmp_path):
    """Its start entry records the sheet hash of revision 2 (before evaluation.useful_gain): still its sheet."""
    led, s, rid = _rundir_8063f1a(tmp_path)
    t = effective_trials(led.entries(), s, current_run_id=rid, path=led.path)
    assert t.n == 4


def test_effective_trials_refuses_another_sheet_than_an_8063f1a_run(tmp_path):
    led, s, rid = _rundir_8063f1a(tmp_path)
    with pytest.raises(QuantLabError, match="ledger_sheet_mismatch"):
        effective_trials(led.entries(), s.model_copy(update={"seed": s.seed + 1}), current_run_id=rid,
                         path=led.path)  # fmt: skip


# --- an upgrade of quant-lab is not a try --------------------------------------------------------------------


def _code(distribution, version, sha="a" * 64):
    return {"distribution": distribution, "version": version, "source_sha256": sha}


def _variants_of(root, *codes):
    led = SearchLedger(root)
    for code in codes:
        led.start(sheet(), data_fingerprint="fp", model_code_version=code)
    return search_counts(led.entries(), sheet()).family_variants


@pytest.fixture
def own(monkeypatch):
    """quant-lab installed as ``the-lab``, whatever the test environment holds."""
    monkeypatch.setattr("quant_lab.backtest.search._own_names", lambda: frozenset({"the-lab"}))


def test_an_upgrade_or_a_checkout_of_quant_lab_is_not_another_variant(tmp_path, own):
    codes = _code("the-lab", "0.1.0"), _code("the-lab", "0.1.1"), _code(None, None)
    assert _variants_of(tmp_path, *codes) == 1


def test_a_built_in_model_whose_source_changed_is_another_variant(tmp_path, own):
    assert _variants_of(tmp_path, _code("the-lab", "0.1.0"), _code("the-lab", "0.1.1", "b" * 64)) == 2


def test_another_version_of_a_plugin_stays_another_variant(tmp_path, own):
    assert _variants_of(tmp_path, _code("tp-model", "1.0"), _code("tp-model", "1.1")) == 2


def test_a_rerun_after_an_upgrade_adds_a_run_and_no_trial(tmp_path, own):
    """The whole trial set, not only the counts: the deflated Sharpe ratio reads its ``n``."""
    led, s = SearchLedger(tmp_path), sheet()
    values = np.random.default_rng(3).normal(0.0005, 0.01, 300)
    trials = []
    for v in ("0.1.0", "0.1.1"):
        rid = led.start(s, data_fingerprint="fp", model_code_version=_code("the-lab", v))
        series = pd.Series(values, index=list(DATES[:300]))
        led.complete(rid, returns=series, statistic=Stat("excess_return", "session", DATES[:300], values))
        trials.append(effective_trials(led.entries(), s, current_run_id=rid, path=tmp_path))
    assert trials[0].to_dict() == trials[1].to_dict() and trials[1].n == 1
    counts = search_counts(led.entries(), s)
    assert (counts.family_runs, counts.family_variants) == (2, 1)


def test_a_release_that_changed_a_signal_makes_another_variant(tmp_path, own, monkeypatch):
    """The model's source hash is the same: the formulas or the measures it calls changed."""
    monkeypatch.setattr("quant_lab.backtest.search.SIGNAL_CHANGED_IN", ("0.1.2",))
    versions = ("0.1.0", "0.1.1", "0.1.2", "0.1.10")
    assert _variants_of(tmp_path / "a", *(_code("the-lab", v) for v in versions)) == 2
    assert _variants_of(tmp_path / "b", _code("the-lab", "0.1.2"), _code(None, None)) == 2


def test_a_record_that_cannot_be_told_apart_is_kept_whole(tmp_path, own):
    """No source hash, or a version that is not three numbers: rather one variant too many."""
    assert _variants_of(tmp_path / "a", _code("the-lab", "0.1.0", None), _code("the-lab", "0.1.1", None)) == 2
    assert _variants_of(tmp_path / "b", _code("the-lab", "0.1.0"), _code("the-lab", "0.2.0rc1")) == 2


def test_a_shipped_model_in_an_installed_package_is_told_as_ours(tmp_path, monkeypatch):
    """No stub of the names: the distribution a run records for a shipped model is the one the ledger knows."""
    import importlib.metadata as md

    from quant_lab.backtest.models import build_model, model_code_version
    from quant_lab.study.runner import own_distribution

    momentum = build_model("momentum", "1", {})
    checkout = model_code_version(momentum)
    monkeypatch.setattr(md, "packages_distributions", lambda: {"quant_lab": own_distribution()})
    installed = model_code_version(momentum)
    assert installed["distribution"] and installed["version"]
    codes = checkout, installed, {**installed, "version": "0.0.9"}
    assert _variants_of(tmp_path, *codes) == 1
