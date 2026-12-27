"""The dry run of a strategy sheet: the real run recorded as a dry run, the look-ahead test with extra cuts at the
refits and universe changes (capped), the journal check with data, the null fast path, the random-text location
criterion, the information-only null-inputs leg, the verdict and ``dryrun.json``."""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pydantic
import pytest
import yaml

from backtest_world import World, close_at
from examples_util import materialise
from quant_lab.backtest import dryrun, execution, instruments
from quant_lab.backtest.dryrun import (
    DEFAULT_CRITERIA,
    DRYRUN_EXTRA_CUTS_MAX,
    DRYRUN_SCHEMA,
    BacktestDryRun,
    dry_run_sheet,
    dry_run_verdict,
    extra_cuts,
    location_check,
)
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.backtest.jobs import PHASES, read_status
from quant_lab.backtest.lookahead import lookahead_test
from quant_lab.backtest.models import ModelInfo, Prediction, model
from quant_lab.backtest.models.builtin import Momentum, MomentumParams
from quant_lab.backtest.search import SearchLedger, resolve_ledger, search_counts
from quant_lab.backtest.sheet import build_sheet_catalog, load_sheet
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView

CAL = TradingCalendar("XNYS")
HIST = CAL.sessions_in_range(date(2023, 11, 1), date(2024, 7, 31))
FAST = {"lookahead_cuts": 2, "null_draws": 20, "random_text_draws": 20}  # small criteria for unit tests
IC = {"quantity": "signal_link", "direction": "greater"}


# --- worlds ---------------------------------------------------------------------------------------------------


def _price_world(n: int = 8, seed: int = 3) -> World:
    rng = np.random.default_rng(seed)
    w = World(tuple(f"E{i}" for i in range(n)), start=date(2024, 1, 2), end=date(2024, 7, 23))
    for e in w.entities:
        p = 100.0
        for d in HIST:
            p *= float(np.exp(rng.normal(0.0003, 0.015)))
            w.price(e, d, p)
    return w


def _write(w: World, folder: Path, **over) -> Path:
    """The world's rows as a Parquet file and a sheet reading them through the ``files`` source."""
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(w.rows).to_parquet(folder / "data.parquet")
    d = {
        "signal": {"model": {"name": "momentum", "version": "1", "params": {"lookback": 10, "skip": 0}}},
        "portfolio": {"quantile": {"n": 2, "long": "top", "short": "bottom"}},
        "universe": {"static": {"entities": list(w.entities)}},
        "hypothesis": IC,
        "evaluation": {"lookahead_check": "off", "lookahead_cuts": 1, "nulls": {"kind": "relabel"}},
    }
    d.update(over)
    sheet = w.sheet(**d).model_dump(mode="json", by_alias=True)
    sheet["sources"] = {"mkt": {"kind": "files", "name": "series", "config": {"path": "data.parquet"}}}
    path = folder / "sheet.yaml"
    path.write_text(yaml.safe_dump(sheet, sort_keys=False), encoding="utf-8")
    return path


def _load(path: Path):
    s = load_sheet(path)
    return s, build_sheet_catalog(s, path.parent)


def _dry(path: Path, out: Path, **kw) -> BacktestDryRun:
    s, cat = _load(path)
    return dry_run_sheet(s, cat, out, sheet_path=path, **{**FAST, **kw})


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    folder = tmp_path_factory.mktemp("clean")
    path = _write(_price_world(), folder / "data")
    return path, _dry(path, folder / "dry"), folder / "dry"


# --- models ---------------------------------------------------------------------------------------------------


class _NoParams(pydantic.BaseModel):
    pass


@model
class _Peek:
    """Scores each name by its close 30 days after the decision."""

    info = ModelInfo("dr_peek", "1", _NoParams, 0, 0, ("prices",))

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return "f"

    def predict(self, ctx):
        later = PointInTimeView(ctx.view._catalog, ctx.at + timedelta(days=30))
        df = later.series("mkt", "close").df.sort_values(["valid_date", "known_at"])
        last = df.groupby("entity")["value"].last()
        return Prediction({e: float(last.get(e, math.nan)) for e in ctx.universe})


class _FakeTextParams(MomentumParams):
    text_source: str = "text"


@model
class _FakeText(Momentum):
    """Declares documents and names a text source, but scores by price momentum; it reads the substituted tokens
    only to add a term far below the score differences, so a random-text draw differs from the real run without
    changing any rank."""

    info = ModelInfo("dr_fake_text", "1", _FakeTextParams, 15, 0, ("documents", "prices"))

    def __init__(self, params):
        super().__init__(params)
        self.info = type(self).info

    def predict(self, ctx):
        p = super().predict(ctx)
        if ctx.inputs.tokens is None:
            return p
        tiny = 1e-12 * (len(ctx.inputs.tokens("probe text", chunk_id="probe")) % 7 + 1)
        return Prediction({e: v + tiny for e, v in p.scores.items()})


# --- the verdict and the location criterion (pure) ------------------------------------------------------------


def _leg(status, causes=()):
    return {"status": status, "causes": [{"code": c, "detail": d} for c, d in causes]}


def test_verdict_clean_when_every_criterion_passes_or_does_not_apply():
    legs = {"lookahead": _leg("pass"), "journal": _leg("pass"), "null_fast_path": _leg("pass"),
            "random_text_effect": _leg("not_applicable"), "null_inputs": _leg("info")}  # fmt: skip
    assert dry_run_verdict(legs) == ("clean", ())


def test_verdict_suspect_lists_one_entry_per_cause_in_leg_order():
    legs = {"lookahead": _leg("pass"), "journal": _leg("fail", [("fills_rederived", "1 fill"), ("chain", "x")]),
            "null_fast_path": _leg("pass"), "random_text_effect": _leg("fail", [("location", "far")]),
            "null_inputs": _leg("info")}  # fmt: skip
    verdict, failing = dry_run_verdict(legs)
    assert verdict == "suspect"
    assert failing == (
        "journal: fills_rederived (1 fill)",
        "journal: chain (x)",
        "random_text_effect: location (far)",
    )


def test_verdict_never_reads_the_information_leg():
    """The null-inputs leg is a null draw taken as real: its p passes about 5 % of the time whatever the
    pipeline, so it never enters the verdict."""
    legs = {n: _leg("pass") for n in ("lookahead", "journal", "null_fast_path")}
    legs |= {
        "random_text_effect": _leg("not_applicable"),
        "null_inputs": {"status": "info", "p": 0.001, "causes": []},
    }
    assert dry_run_verdict(legs)[0] == "clean"


def test_verdict_accepts_not_applicable_only_on_random_text_and_causes_only_on_failures():
    base = {n: _leg("pass") for n in ("lookahead", "journal", "null_fast_path")}
    base |= {"random_text_effect": _leg("not_applicable"), "null_inputs": _leg("info")}
    for name in ("lookahead", "journal", "null_fast_path"):
        with pytest.raises(QuantLabError, match="bad_dryrun"):
            dry_run_verdict({**base, name: _leg("not_applicable")})
        with pytest.raises(QuantLabError, match="bad_dryrun"):
            dry_run_verdict({**base, name: _leg("pass", [("x", "a cause on a pass")])})
    with pytest.raises(QuantLabError, match="bad_dryrun"):
        dry_run_verdict({**base, "random_text_effect": _leg("not_applicable", [("x", "y")])})


def test_verdict_refuses_a_missing_or_unknown_leg():
    legs = {n: _leg("pass") for n in ("lookahead", "journal", "null_fast_path", "random_text_effect")}
    with pytest.raises(QuantLabError, match="bad_dryrun"):
        dry_run_verdict(legs)  # null_inputs missing
    with pytest.raises(QuantLabError, match="bad_dryrun"):
        dry_run_verdict({**legs, "null_inputs": _leg("info"), "journal": _leg("maybe")})
    with pytest.raises(QuantLabError, match="bad_dryrun"):
        dry_run_verdict(
            {**legs, "null_inputs": _leg("info"), "journal": _leg("fail")}
        )  # a failure without a cause


def test_location_check_passes_centred_draws_and_flags_a_shift():
    rng = np.random.default_rng(0)
    null = rng.normal(0.0, 1.0, 200)
    ok = location_check(rng.normal(0.0, 1.0, 20), null, 3.29)
    assert ok["suspect"] is False and ok["n_rt"] == 20 and ok["n_null"] == 200
    assert ok["bound"] == pytest.approx(3.29 * math.sqrt(ok["sd_rt"] ** 2 / 20 + ok["sd_null"] ** 2 / 200))
    far = location_check(rng.normal(2.0, 0.01, 20), null, 3.29)
    assert far["suspect"] is True and far["difference"] > far["bound"]


def test_location_check_without_spread_compares_the_means():
    assert location_check(np.full(20, 0.5), np.full(20, 0.5), 3.29)["suspect"] is False
    assert location_check(np.full(20, 0.5), np.full(20, 0.0), 3.29)["suspect"] is True


def test_location_check_below_the_finite_floor_is_untestable():
    rng = np.random.default_rng(1)
    rt = np.append(rng.normal(0.0, 1.0, 19), [math.nan])
    assert location_check(rt, rng.normal(0.0, 1.0, 200), 3.29, min_n=20)["suspect"] is None
    assert location_check(rt[:19], rng.normal(0.0, 1.0, 19), 3.29, min_n=20)["suspect"] is None
    assert location_check(rt[:19], rng.normal(0.0, 1.0, 200), 3.29, min_n=19)["suspect"] is False


def test_location_check_with_too_few_draws_is_untestable():
    """NaN draws are left out; fewer than two finite on a side cannot be compared."""
    out = location_check(np.array([1.0, math.nan]), np.zeros(20), 3.29)
    assert out["suspect"] is None and out["n_rt"] == 1


def test_extra_cuts_are_refits_and_universe_changes_stratified_when_too_many():
    lines = [{"universe_hash": h} for h in "aabbbcdd"]
    fake = SimpleNamespace(fits={0: "f", 4: "f"}, decision_lines=lines)
    available, tested = extra_cuts(fake, seed=7)
    assert available == (2, 4, 5, 6) and tested == available  # decision 0's fit is the first fit, not a refit
    both = SimpleNamespace(fits={0: "f", 2: "f"}, decision_lines=lines)  # a refit at a universe change: once
    assert extra_cuts(both, seed=7) == ((2, 5, 6), (2, 5, 6))
    many = SimpleNamespace(fits={0: "f"}, decision_lines=[{"universe_hash": str(i)} for i in range(30)])
    available, tested = extra_cuts(many, seed=7)
    assert len(available) == 29 and len(tested) == DRYRUN_EXTRA_CUTS_MAX and set(tested) <= set(available)
    assert extra_cuts(many, seed=7) == (available, tested)  # seeded
    refits = {k: "f" for k in (0, 3, 12, 25)}
    mixed = SimpleNamespace(fits=refits, decision_lines=many.decision_lines)
    available, tested = extra_cuts(mixed, seed=7)
    assert {3, 12, 25} <= set(tested) and len(tested) == DRYRUN_EXTRA_CUTS_MAX  # every refit, then 7 changes
    lots = SimpleNamespace(
        fits={k: "f" for k in range(0, 30, 2)}, decision_lines=[{"universe_hash": "a"}] * 30
    )
    available, tested = extra_cuts(lots, seed=7)  # 14 refits: stratified among them
    assert len(available) == 14 and len(tested) == DRYRUN_EXTRA_CUTS_MAX
    available, tested = extra_cuts(many, seed=7)
    blocks = np.array_split(np.arange(29), DRYRUN_EXTRA_CUTS_MAX)
    assert [sum(available[i] in tested for i in b) for b in blocks] == [1] * DRYRUN_EXTRA_CUTS_MAX


def test_default_criteria():
    assert DEFAULT_CRITERIA == {"lookahead_cuts": 20, "fast_path_draws": 3, "random_text_draws": 20,
                                "null_draws": 200, "z_location": 3.29, "min_finite_draws": 20}  # fmt: skip


# --- the dry run on a price world -----------------------------------------------------------------------------


def test_clean_on_a_small_price_world(clean):
    path, d, out = clean
    assert d.verdict == "clean" and d.failing == ()
    assert {k: v["status"] for k, v in d.legs.items()} == {
        "lookahead": "pass", "journal": "pass", "null_fast_path": "pass", "random_text_effect": "not_applicable",
        "null_inputs": "info",
    }  # fmt: skip
    from quant_lab.backtest.sheet import sheet_hash

    assert d.sheet_hash == sheet_hash(load_sheet(path)) == sheet_hash(load_sheet(out / "run" / "sheet.yaml"))
    assert (out / "run" / "result.json").exists() and (out / "dryrun.json").exists()
    st = read_status(out)
    assert (st["state"], st["phase"]) == ("completed", "done")
    assert d.legs["null_fast_path"]["draws"] == ["relabel:0", "relabel:1", "relabel:2"]
    assert d.legs["null_inputs"]["kind"] == "relabel" and d.legs["null_inputs"]["criterion"] is False
    assert d.legs["null_inputs"]["null_status"] == "done" and 0.0 < d.legs["null_inputs"]["p"] <= 1.0


def test_dryrun_json_has_no_path(clean):
    path, d, out = clean
    text = (out / "dryrun.json").read_text(encoding="utf-8")
    assert str(out) not in text and str(path.parent) not in text and "/tmp" not in text
    body = json.loads(text)
    assert body["schema"] == DRYRUN_SCHEMA
    assert set(body) == {"schema", "sheet_hash", "data_fingerprint", "criteria", "legs", "verdict", "failing", "seed",
                         "created_at", "timings", "ledger"}  # fmt: skip
    assert body["ledger"]["recorded"] is True and body["ledger"]["kind_of_run"] == "dryrun"
    assert isinstance(body["ledger"]["run_id"], str) and body["ledger"] == d.ledger
    assert body["criteria"] == {**DEFAULT_CRITERIA, **FAST} and body["verdict"] == "clean"
    assert body == json.loads(json.dumps(d.to_dict()))
    assert set(body["timings"]) == {"run", "lookahead", "nulls", "journal", "total"}


def test_dry_run_real_run_is_recorded(clean):
    """The dry run's real run is a look at the real result: recorded, as a dry run, and nothing else is."""
    path, d, out = clean
    # the module fixture ran under the session ledger; this test's own dry run below is in a fresh one
    s, cat = _load(path)
    dry_run_sheet(s, cat, out.parent / "again", sheet_path=path, **FAST)
    entries = SearchLedger(resolve_ledger()).entries()
    c = search_counts(entries, s)
    assert (c.ledger_runs, c.ledger_variants) == (1, 1)
    assert [e.kind for e in entries] == ["start", "complete"] and entries[0].kind_of_run == "dryrun"
    assert entries[0].sheet_hash == d.sheet_hash


def test_a_rerun_of_the_sheet_adds_a_run_not_a_variant(tmp_path):
    path = _write(_price_world(), tmp_path / "data")
    s, cat = _load(path)
    run_backtest(s, cat, options=RunOptions(lookahead=False))
    _dry(path, tmp_path / "dry", lookahead_cuts=1)
    entries = SearchLedger(resolve_ledger()).entries()
    c = search_counts(entries, s)
    assert (c.ledger_runs, c.ledger_variants) == (2, 1)
    assert [e.kind_of_run for e in entries if e.kind == "start"] == ["run", "dryrun"]


def test_peeking_model_is_suspect(tmp_path):
    path = _write(_price_world(), tmp_path / "data", signal={"model": {"name": "dr_peek", "version": "1"}})
    d = _dry(path, tmp_path / "dry")
    assert d.verdict == "suspect" and d.failing[0].startswith("lookahead: failed (")
    assert d.legs["lookahead"]["status"] == "fail" and d.legs["journal"]["status"] == "pass"


def test_journal_leg_catches_an_early_fill(tmp_path, monkeypatch):
    """The executor patched to accept ``observed_at == t_d`` (an order fills on a close observed at its own
    decision instant): the journal check with data re-derives the fills by the rule and refuses them."""
    w = World(("A", "B"), start=date(2024, 1, 2), end=date(2024, 3, 29))
    for e in ("A", "B"):
        for i, d in enumerate(HIST):
            prev = CAL.sessions_in_range(d - timedelta(days=10), d - timedelta(days=1))[-1]
            observed = close_at(prev) if prev.weekday() == 1 and d > w.start else None
            w.price(e, d, 100.0 + (1.0 if e == "A" else 0.5) * i, observed=observed)
    path = _write(w, tmp_path / "data", signal={"model": {"name": "constant", "version": "1", "params": {}}},
                  portfolio={"score": {}, "long_only": True}, hypothesis={"quantity": "excess_return",
                                                                          "direction": "greater"})  # fmt: skip
    monkeypatch.setattr(
        execution, "_fills", lambda k, o, s, order: k > order.placed_at and o >= order.placed_at and s >= order.first_session
    )  # fmt: skip
    d = _dry(path, tmp_path / "dry", lookahead_cuts=1)
    assert d.verdict == "suspect"
    joined = " ".join(d.failing)
    assert "journal: fills_rederived (" in joined
    assert d.legs["journal"]["status"] == "fail"


def test_fast_path_mismatch_is_suspect(tmp_path, monkeypatch):
    """The prepared rerun patched to book no costs: its equity differs from the replay without ``prepared``."""
    path = _write(_price_world(), tmp_path / "data", instruments={
        "stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "cost_bp": 10}})  # fmt: skip
    real = dryrun._rerun

    def no_costs(sheet, catalog, replay, prepared=None):
        if prepared is None:
            return real(sheet, catalog, replay, prepared)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(instruments.InstrumentBook, "cost_bp", lambda self, e: 0.0)
            return real(sheet, catalog, replay, prepared)

    monkeypatch.setattr(dryrun, "_rerun", no_costs)
    d = _dry(path, tmp_path / "dry", lookahead_cuts=1)
    fast = [f for f in d.failing if f.startswith("null_fast_path:")]
    assert d.verdict == "suspect" and len(fast) == 3 and all(" (relabel:" in f for f in fast)
    assert d.legs["null_fast_path"]["status"] == "fail"


def test_fast_path_follows_the_time_shift(tmp_path):
    """A sheet whose main null is the time shift checks the fast path on shifted predictions."""
    path = _write(_price_world(), tmp_path / "data", evaluation={"lookahead_check": "off", "lookahead_cuts": 1,
                                                                 "nulls": {"kind": "time_shift"}})  # fmt: skip
    d = _dry(path, tmp_path / "dry", lookahead_cuts=1)
    assert d.legs["null_fast_path"]["status"] == "pass"
    assert d.legs["null_fast_path"]["kind"] == "time_shift"
    assert all(x.startswith("offset:") for x in d.legs["null_fast_path"]["draws"])
    assert len(d.legs["null_fast_path"]["draws"]) == 3


def _members_world(changes: set[int], n_decisions: int) -> tuple[World, list[date]]:
    """Seven names always members; ``F`` enters or leaves the members the day before each decision of
    ``changes`` (weekly Tuesday decisions from the first Tuesday of 2024; ``F`` starts outside)."""
    rng = np.random.default_rng(11)
    days = CAL.sessions_in_range(date(2023, 11, 1), date(2025, 2, 28))
    tuesdays = [d for d in days if d.weekday() == 1 and d >= date(2024, 1, 2)][:n_decisions]
    w = World(tuple("ABCDEFGH"), start=tuesdays[0], end=tuesdays[-1])
    for e in w.entities:
        p = 100.0
        for d in days:
            p *= float(np.exp(rng.normal(0.0003, 0.015)))
            w.price(e, d, p)
    for e in w.entities:
        w.member(e, date(2023, 12, 1), 1.0 if e != "F" else 0.0)
    inside = False
    for k in sorted(changes):
        inside = not inside
        w.member("F", tuesdays[k] - timedelta(days=1), 1.0 if inside else 0.0)
    return w, tuesdays


def _members_sheet(tmp_path: Path, changes: set[int], n: int, every: int) -> Path:
    w, _ = _members_world(changes, n)
    return _write(w, tmp_path / "data", universe={"members": {"source": "mkt", "series_id": "members"}},
                  signal={"model": {"name": "momentum", "version": "1", "params": {"lookback": 10, "skip": 0}},
                          "refit": {"every": every}})  # fmt: skip


def test_extra_cuts_cover_refits_and_universe_changes(tmp_path):
    path = _members_sheet(tmp_path, {5, 9}, 20, 8)
    d = _dry(path, tmp_path / "dry", lookahead_cuts=1)
    la = d.legs["lookahead"]
    assert set(la["extra"]) == {5, 8, 9, 16} and la["refits"] == [8, 16] and la["universe_changes"] == [5, 9]
    assert set(la["tested"]) >= {5, 8, 9, 16} and la["status"] == "pass"
    assert (la["extra_available"], la["extra_tested"]) == (4, 4)


@pytest.mark.slow
def test_extra_cuts_are_capped(tmp_path):
    n, every = 52, 15
    refits = {15, 30, 45}
    changes = set([k for k in range(1, n) if k not in refits][:40])
    path = _members_sheet(tmp_path, changes, n, every)
    d = _dry(path, tmp_path / "dry", lookahead_cuts=1)
    la = d.legs["lookahead"]
    assert la["extra_tested"] == 10 and la["extra_available"] == 43
    assert set(la["extra"]) <= changes | refits and set(la["extra"]) <= set(la["tested"])
    assert la["universe_changes"] == sorted(changes) and la["refits"] == sorted(refits)
    assert refits <= set(la["extra"])  # the refits first, then the universe changes stratified


def test_status_shows_the_dry_run_phases(tmp_path, monkeypatch):
    from quant_lab.backtest import jobs

    assert {"dryrun_run", "dryrun_lookahead", "dryrun_nulls", "dryrun_journal"} <= set(PHASES)
    seen = []
    real = jobs.write_status

    def spy(directory, state, phase, done, total, error=None):
        if Path(directory) == tmp_path / "dry":
            seen.append((state, phase, done, total))
        return real(directory, state, phase, done, total, error)

    monkeypatch.setattr(jobs, "write_status", spy)
    _dry(_write(_price_world(), tmp_path / "data"), tmp_path / "dry", lookahead_cuts=1)
    phases = [p for _, p, _, _ in seen]
    order = ["dryrun_run", "dryrun_lookahead", "dryrun_nulls", "dryrun_journal", "done"]
    assert [p for i, p in enumerate(phases) if i == 0 or phases[i - 1] != p] == order
    la = [(dn, t) for _, p, dn, t in seen if p == "dryrun_lookahead"]
    assert la[0][0] == 0 and la[-1][0] == la[-1][1] and la[-1][1] % 3 == 0
    assert seen[-1] == ("completed", "done", 1, 1)


@pytest.mark.slow
def test_a_failing_dry_run_writes_failed_and_no_verdict(tmp_path, monkeypatch):
    path = _write(_price_world(), tmp_path / "data")
    out = tmp_path / "dry"
    _dry(path, out, lookahead_cuts=1)
    assert (out / "dryrun.json").exists()

    def boom(*a, **k):
        raise RuntimeError("journal down")

    monkeypatch.setattr(dryrun, "check_journal", boom)
    with pytest.raises(RuntimeError, match="journal down"):
        _dry(path, out, lookahead_cuts=1)
    st = read_status(out)
    assert (st["state"], st["phase"]) == ("failed", "dryrun_journal") and "journal down" in st["error"]
    assert not (out / "dryrun.json").exists()  # an earlier verdict never outlives a failed dry run


def test_a_sheet_file_of_another_sheet_is_refused_before_the_run(tmp_path):
    """The journal check with data reads ``sheet_path``: a file of another sheet is refused up front, nothing run
    or recorded."""
    path = _write(_price_world(), tmp_path / "data")
    other = _write(_price_world(), tmp_path / "other", seed=9)
    s, cat = _load(path)
    with pytest.raises(QuantLabError, match="bad_option"):
        dry_run_sheet(s, cat, tmp_path / "dry", sheet_path=other, **FAST)
    assert not (tmp_path / "dry" / "run").exists() and SearchLedger(resolve_ledger()).entries() == []


def test_bad_options_are_refused(clean, tmp_path):
    path, _, _ = clean
    s, cat = _load(path)
    for bad in ({"workers": 0}, {"lookahead_cuts": 0}, {"null_draws": 19}, {"random_text_draws": 1},
                {"fast_path_draws": 0}, {"z_location": 0.0}, {"z_location": math.inf}, {"z_location": math.nan},
                {"min_finite_draws": 1}):  # fmt: skip
        with pytest.raises(QuantLabError, match="bad_option"):
            dry_run_sheet(s, cat, tmp_path / "x", sheet_path=path, **{**FAST, **bad})


@pytest.mark.slow
def test_main_null_of_the_evaluation_is_reused_when_it_is_the_compared_statistic(tmp_path):
    """A text sheet registering the rank IC with its own null draws: the evaluation's legs are the comparison's."""
    folder = _text_folder(tmp_path)
    path = _text_sheet(folder, "honest.yaml", hypothesis=IC, nulls={"draws": 20, "random_text_draws": 20})
    s, cat = _load(path)
    d = dry_run_sheet(s, cat, tmp_path / "dry", sheet_path=path, **{**FAST, "lookahead_cuts": 1})
    rt = d.legs["random_text_effect"]
    assert rt["reused"] == {"main": True, "random_text": True} and rt["compared"] == "ic_t"
    ev = json.loads((tmp_path / "dry" / "run" / "result.json").read_text(encoding="utf-8"))
    assert rt["null"]["n"] == ev["nulls"]["main"]["n_used"]


# --- text sheets ----------------------------------------------------------------------------------------------


def _text_folder(tmp_path: Path) -> Path:
    return materialise("text_novelty", tmp_path / "text")


def _text_sheet(folder: Path, name: str, *, model=None, hypothesis=None, nulls=None) -> Path:
    d = yaml.safe_load((folder / "strategy.yaml").read_text(encoding="utf-8"))
    if model is not None:
        d["signal"]["model"] = model
    d.pop("hypothesis", None)  # the example's own hypothesis and evaluation are replaced
    if hypothesis is not None:
        d["hypothesis"] = hypothesis
    d["evaluation"] = {
        "lookahead_check": "off",
        "lookahead_cuts": 1,
        "nulls": {"kind": "relabel", **(nulls or {})},
    }
    path = folder / name
    path.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def text(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("textdry")
    folder = _text_folder(tmp)
    path = _text_sheet(folder, "honest.yaml")
    s, cat = _load(path)
    return dry_run_sheet(s, cat, tmp / "dry", sheet_path=path, **{**FAST, "lookahead_cuts": 1})


@pytest.mark.slow
def test_honest_text_model_is_clean(text):
    assert text.verdict == "clean", text.failing
    rt = text.legs["random_text_effect"]
    assert rt["status"] == "pass" and rt["suspect"] is False and rt["rt"]["n"] == 20 and rt["null"]["n"] == 20


@pytest.mark.slow
def test_random_text_effect_uses_ic_not_net_t(text):
    """No hypothesis registers the excess return; the text sheet ranks names, so the location is compared on the
    rank IC t, which no cost enters (relabelling adds turnover random text does not)."""
    rt = text.legs["random_text_effect"]
    assert rt["compared"] == "ic_t" and rt["main_kind"] == "relabel"
    assert rt["reused"] == {"main": False, "random_text": False}


@pytest.mark.slow
def test_text_model_reading_prices_is_suspect(tmp_path):
    """A model that declares documents but earns its effect from prices keeps it on random text: its random-text
    draws sit at the real rank IC, away from the relabelling null. The sheet turns its own random-text leg off;
    the dry run runs it anyway."""
    folder = _text_folder(tmp_path)
    fake = {
        "name": "dr_fake_text",
        "version": "1",
        "params": {"lookback": 15, "skip": 0, "text_source": "text"},
    }
    path = _text_sheet(folder, "fake.yaml", model=fake, hypothesis=IC, nulls={"random_text": "off"})
    s, cat = _load(path)
    d = dry_run_sheet(
        s, cat, tmp_path / "dry", sheet_path=path, **{**FAST, "lookahead_cuts": 1, "null_draws": 200}
    )
    assert any(f.startswith("random_text_effect: location (") for f in d.failing), d.failing
    rt = d.legs["random_text_effect"]
    assert rt["suspect"] is True and rt["difference"] > rt["bound"] and rt["sheet_random_text"] == "off"


@pytest.mark.slow
def test_lookahead_workers_do_not_change_the_report(clean):
    path, _, _ = clean
    s, cat = _load(path)
    real = run_backtest(s, cat, options=RunOptions(ledger=False, lookahead=False))
    steps: list[tuple[int, int]] = []
    one = lookahead_test(s, cat, real, k=4, workers=1)
    two = lookahead_test(s, cat, real, k=4, workers=2, progress=lambda d, t: steps.append((d, t)))
    assert one.to_dict() == two.to_dict() and one.status == "passed"
    assert (
        steps[0] == (0, 12) and steps[-1] == (12, 12) and [d for d, _ in steps] == sorted(d for d, _ in steps)
    )
    with pytest.raises(QuantLabError, match="bad_option"):
        lookahead_test(s, cat, real, workers=0)


@pytest.mark.slow
def test_lookahead_workers_keep_the_failures_in_order(tmp_path):
    path = _write(_price_world(), tmp_path / "data", signal={"model": {"name": "dr_peek", "version": "1"}})
    s, cat = _load(path)
    real = run_backtest(s, cat, options=RunOptions(ledger=False, lookahead=False))
    one = lookahead_test(s, cat, real, k=4, workers=1)
    assert one.status == "failed" and one.to_dict() == lookahead_test(s, cat, real, k=4, workers=2).to_dict()


@pytest.mark.slow
def test_dry_run_legs_do_not_depend_on_workers(clean, tmp_path):
    path, d, _ = clean
    s, cat = _load(path)
    two = dry_run_sheet(s, cat, tmp_path / "two", sheet_path=path, workers=2, **FAST)
    assert two.legs == d.legs and (two.verdict, two.failing, two.criteria) == (
        d.verdict,
        d.failing,
        d.criteria,
    )


def test_compared_statistic_needs_enough_names_per_decision(tmp_path):
    """Two names ranked by ``quantile n=2``: a rank IC needs at least ``IC_MIN_NAMES`` names a decision, so the
    comparison falls back on the gross t; the count is per decision, not the union over time."""
    from quant_lab.backtest.inference import IC_MIN_NAMES

    path = _write(
        _price_world(2), tmp_path / "data", hypothesis={"quantity": "excess_return", "direction": "greater"}
    )
    s, _ = _load(path)
    two = SimpleNamespace(decision_lines=[{"universe": ("E0", "E1")}] * 5)
    assert IC_MIN_NAMES == 3 and dryrun._compared(s, two) == "gross_t"
    moving = SimpleNamespace(
        decision_lines=[{"universe": (f"A{k}", f"B{k}")} for k in range(5)]
    )  # 10 over time
    assert dryrun._compared(s, moving) == "gross_t"
    three = SimpleNamespace(decision_lines=[{"universe": ("E0", "E1", "E2")}] * 5)
    assert dryrun._compared(s, three) == "ic_t"


def test_an_error_in_the_information_leg_does_not_abort(tmp_path, monkeypatch):
    """The null draws cannot be built: the fast path fails with the error (suspect), the information leg records it,
    and the dry run still writes its verdict."""

    def boom(*a, **k):
        raise RuntimeError("no draws")

    monkeypatch.setattr(dryrun, "_draws", boom)
    d = _dry(_write(_price_world(), tmp_path / "data"), tmp_path / "dry")
    assert (
        d.legs["null_inputs"]["status"] == "info"
        and "RuntimeError: no draws" in d.legs["null_inputs"]["detail"]
    )
    assert d.legs["null_inputs"]["null_status"] == "error"
    assert any(f.startswith("null_fast_path: error (") for f in d.failing)
    assert (tmp_path / "dry" / "dryrun.json").exists()


def test_no_verdict_outlives_an_error_after_it_is_written(tmp_path, monkeypatch):
    from quant_lab.backtest import jobs

    real = jobs.write_status

    def fail_on_completed(directory, state, phase, done, total, error=None):
        if state == "completed" and Path(directory) == tmp_path / "dry":
            raise OSError("disk full")
        return real(directory, state, phase, done, total, error)

    monkeypatch.setattr(jobs, "write_status", fail_on_completed)
    with pytest.raises(OSError, match="disk full"):
        _dry(_write(_price_world(), tmp_path / "data"), tmp_path / "dry")
    assert not (tmp_path / "dry" / "dryrun.json").exists()


@pytest.mark.slow
def test_run_result_points_at_the_dry_run_and_the_sheet_cuts_count(tmp_path):
    """The real run's own look-ahead test is the dry run's: its result says so; a sheet asking for more cuts than
    the dry run's gets them."""
    path = _write(_price_world(), tmp_path / "data", evaluation={"lookahead_check": "off", "lookahead_cuts": 5,
                                                                 "nulls": {"kind": "relabel"}})  # fmt: skip
    d = _dry(path, tmp_path / "dry", lookahead_cuts=2)
    assert d.criteria["lookahead_cuts"] == 5 and len(d.legs["lookahead"]["tested"]) == 5
    body = json.loads((tmp_path / "dry" / "run" / "result.json").read_text(encoding="utf-8"))
    assert "lookahead_in_dryrun" in json.dumps(body["disclosures"])


def test_a_refused_main_null_is_no_comparison(monkeypatch, clean):
    """The random-text comparison with its main null refused (an identity relabelling) cannot compare."""
    from quant_lab.backtest.nulls import NullReport

    path, _, _ = clean
    s, cat = _load(path)
    real = run_backtest(s, cat, options=RunOptions(ledger=False, lookahead=False))

    def report(kind, status):
        return NullReport(kind, status, "gross", 20, 0, 0, 1.0, None, math.nan, None, math.nan, "positive", None,
                          None, None, 0.0, 1, False)  # fmt: skip

    def fake(sheet, catalog, real, **kw):
        if kw["kind"] == "random_text":
            return report("random_text", "done"), None
        return report(kw["kind"], "refused"), None

    monkeypatch.setattr(dryrun, "_reads_text", lambda sheet: True)
    monkeypatch.setattr(dryrun, "_try_null", fake)
    leg = dryrun._random_text_leg(s, cat, real, "relabel", dict(DEFAULT_CRITERIA), 1, lambda d, n: None)
    assert leg["status"] == "fail" and [c["code"] for c in leg["causes"]] == ["no_comparison"]
    assert "refused" in leg["causes"][0]["detail"]


def test_a_run_directory_is_not_a_dry_run_directory(clean, tmp_path):
    """A run directory's files are not the dry run's to remove: refused, left as they are."""
    path, _, _ = clean
    s, cat = _load(path)
    out = tmp_path / "r"
    run_backtest(s, cat, options=RunOptions(out_dir=out, ledger=False, lookahead=False))
    before = (out / "result.json").read_bytes()
    with pytest.raises(QuantLabError, match="bad_out_dir"):
        dry_run_sheet(s, cat, out, sheet_path=path, **FAST)
    assert (out / "result.json").read_bytes() == before and not (out / "dryrun.json").exists()


def test_a_path_in_a_leg_error_is_scrubbed_and_legs_hold_one_blas_thread(tmp_path, monkeypatch):
    from threadpoolctl import threadpool_info, threadpool_limits

    secret = tmp_path / "secret" / "draws.bin"

    def boom(*a, **k):
        raise RuntimeError(f"cannot read {secret}")

    seen: set[int] = set()
    journal = dryrun._journal_leg

    def spy(*a, **k):
        seen.update(i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas")
        return journal(*a, **k)

    monkeypatch.setattr(dryrun, "_draws", boom)
    monkeypatch.setattr(dryrun, "_journal_leg", spy)
    with threadpool_limits(2):
        _dry(_write(_price_world(), tmp_path / "data"), tmp_path / "dry", lookahead_cuts=1)
    text = (tmp_path / "dry" / "dryrun.json").read_text(encoding="utf-8")
    assert "cannot read <path>" in text and str(tmp_path) not in text
    assert seen == {1}
