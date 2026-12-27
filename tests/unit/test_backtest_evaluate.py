"""The evaluation of a run: baselines on the prepared run, the search (Sidak on the ledger prefix, the DSR beside it), the
null legs, the minimum detectable effect, the decision components, and the result blocks they feed."""

from __future__ import annotations

import importlib
import json
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from backtest_world import World
from null_world import one_entity_world
from quant_lab.backtest import (
    Evaluation,
    RunOptions,
    SearchLedger,
    effective_trials,
    evaluate,
    jobs,
    parse_sheet,
    required_baselines,
    run_backtest,
    run_baseline,
    sheet_hash,
)
from quant_lab.backtest import engine as engine_mod
from quant_lab.backtest.sheet import booking_hash, canonical_sheet
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.stats import mde_sharpe, mde_t, sharpe_moments, sidak, sidak_level
from text_world import TERMS, panel_catalog, panel_data
from text_world import sheet as text_sheet

CAL = TradingCalendar("XNYS")
HIST = CAL.sessions_in_range(date(2023, 11, 1), date(2023, 12, 29))
DAYS = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 12, 31))
NAMES = tuple(f"E{i:02d}" for i in range(12))
KINDS = {
    "stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close"},
    "idx": {"kind": "index", "source": "mkt", "currency": "USD", "level": "level"},
}
BENCH = {"instrument": "idx", "entity": "SPX"}
EXCESS = {"quantity": "excess_return", "direction": "greater"}
MOMENTUM = {"model": {"name": "momentum", "version": "1", "params": {"lookback": 20, "skip": 0}}}
EMB = {**TERMS, "measure": "novelty.embedding", "measure_params": {"part": "text", "vector_source": "vec"}}
SPAN = ("2023-03-01", "2024-06-30")
# the module (the package's ``evaluate`` attribute is the function)
evaluate_mod = importlib.import_module("quant_lab.backtest.evaluate")


def _world(seed: int = 1, names=NAMES) -> World:
    """``names`` with random daily returns (a small drift) and an index SPX, two months of history first."""
    rng = np.random.default_rng([seed, 10])
    w = World(names + ("SPX",), start=DAYS[0], end=DAYS[-1])
    days = HIST + DAYS
    r = rng.normal(0.0004, 0.012, (len(days), len(names)))
    rb = rng.normal(0.0003, 0.008, len(days))
    p = 100.0 * np.cumprod(1.0 + r, axis=0)
    lb = 100.0 * np.cumprod(1.0 + rb)
    for i, d in enumerate(days):
        for j, e in enumerate(names):
            w.price(e, d, float(p[i, j]))
        w.level("SPX", d, float(lb[i]))
    return w


def _sheet(w: World, names=NAMES, *, hypothesis=EXCESS, evaluation=None, **over):
    d = {
        "kinds": KINDS,
        "universe": {"static": {"entities": list(names)}},
        "signal": MOMENTUM,
        "portfolio": {"quantile": {"n": 3, "long": "top", "short": "bottom"}},
        "cash": {"financing_spread_bp": 0.0},
        "evaluation": {"lookahead_check": "off", **(evaluation or {})},
    }
    if hypothesis is not None:
        d["hypothesis"] = hypothesis
    d.update(over)
    return w.sheet(**d)


def _nulls(sheet, **kw):
    """``sheet`` with ``evaluation.nulls`` fields set without validation (a library caller's sheet)."""
    ev = sheet.evaluation
    return sheet.model_copy(
        update={"evaluation": ev.model_copy(update={"nulls": ev.nulls.model_copy(update=kw)})}
    )


@pytest.fixture(scope="module")
def world():
    return _world()


@pytest.fixture(scope="module")
def cat(world):
    return world.catalog()


@pytest.fixture
def s(world):
    return _sheet(world)


@pytest.fixture
def real(s, cat):
    return run_backtest(s, cat)


# --- baselines --------------------------------------------------------------------------------------------------


def _ew_world():
    """A, B, C flat at 100 except A, which gains 1 % every session; no costs, no cash rate."""
    w = World(("A", "B", "C"), start=DAYS[0], end=DAYS[60])
    for d in HIST + DAYS[:61]:
        k = (HIST + DAYS).index(d)
        w.price("A", d, 100.0 * 1.01**k)
        w.price("B", d, 100.0)
        w.price("C", d, 100.0)
    return w


def test_equal_weight_baseline_closed_form():
    """Daily decisions at the close, fills at the next close: the units filled at close k+1 are sized at
    decision k, ``E_k / (3 L_A(k))``, and earn A's 1 % over session k+2, so ``E_{k+2} = E_{k+1} + c E_k`` with
    ``c = 1.01 * 0.01 / 3``; flat B and C add nothing."""
    w = _ew_world()
    s = _sheet(w, ("A", "B", "C"), schedule={"daily": True}, signal=MOMENTUM,
               portfolio={"quantile": {"n": 2, "long": "top", "short": "bottom"}},
               evaluation={"equal_weight": {"exposure": 1.0}})  # fmt: skip
    real = run_backtest(s, w.catalog(), options=RunOptions(ledger=False))
    b = run_baseline(s, w.catalog(), real, "equal_weight")
    assert b.exposure == 1.0
    eq = real.equity
    E = [1.0, 1.0]
    c = 1.01 * 0.01 / 3.0
    while len(E) < len(eq):
        E.append(E[-1] + c * E[-2])
    T = len(eq)
    closed = E[-1] ** (252 / T) - 1.0
    assert b.name == "equal_weight" and b.reused_prepared
    assert b.metrics["cagr"] == pytest.approx(closed, rel=1e-9)
    assert b.registered is not None and b.registered.quantity == "excess_return"


def test_equal_weight_sheet_is_constant_score_long_only(s):
    b = evaluate_mod.baseline_sheet(s, "equal_weight", 0.8)
    assert b.signal.model.name == "constant" and b.portfolio.rule == "score" and b.portfolio.long_only
    assert (b.portfolio.gross, b.portfolio.net, b.signal.model.params["value"]) == (0.8, 0.8, 1.0)
    assert b.universe == s.universe and b.instruments == s.instruments
    assert booking_hash(b) == booking_hash(s)


def test_baseline_metrics_are_the_result_metrics(s, cat, real):
    assert evaluate_mod._run_metrics(real) == real.result.metrics


def test_baselines_reuse_the_prepared_run(monkeypatch, s, cat, real):
    count = []
    orig = engine_mod._stream

    def spy(*a, **k):
        count.append(1)
        return orig(*a, **k)

    monkeypatch.setattr(engine_mod, "_stream", spy)
    b = run_baseline(s, cat, real, "equal_weight", exposure=1.0)
    assert count == [] and b.reused_prepared


def test_baseline_runs_are_internal(monkeypatch, s, cat, real):
    seen = []
    orig = evaluate_mod.run_backtest

    def spy(sheet, catalog, *, options):
        seen.append(options)
        return orig(sheet, catalog, options=options)

    monkeypatch.setattr(evaluate_mod, "run_backtest", spy)
    run_baseline(s, cat, real, "equal_weight", exposure=1.0)
    (o,) = seen
    assert (o.ledger, o.statistic, o.lookahead, o.out_dir, o.prepared) == (
        False,
        False,
        False,
        None,
        real.prepared,
    )


def _swap_measure(sheet, measure, measure_params):
    d = canonical_sheet(sheet) | {"label": sheet.label}
    d["sources"] = {k: {**v, "config": {}} for k, v in d["sources"].items()}
    d["signal"]["model"]["params"].update(measure=measure, measure_params=measure_params)
    return parse_sheet(d)


@pytest.fixture(scope="module")
def tcat(tmp_path_factory):
    return panel_catalog(panel_data(tmp_path_factory.mktemp("panel")))


def test_encoder_free_baseline_swaps_the_measure(tcat):
    free = {"measure": "novelty.terms", "measure_params": {"part": "text"}}
    s_enc = text_sheet(EMB, *SPAN, hypothesis=EXCESS, evaluation={"lookahead_check": "off",
                                                                  "baselines": [{"encoder_free": free}]})  # fmt: skip
    real = run_backtest(s_enc, tcat, options=RunOptions(ledger=False))
    b = run_baseline(s_enc, tcat, real, "encoder_free")
    assert b.sheet_hash == sheet_hash(_swap_measure(s_enc, "novelty.terms", {"part": "text"}))
    assert b.name == "encoder_free" and b.reused_prepared and b.registered.quantity == "excess_return"
    assert required_baselines(s_enc) == ("equal_weight", "encoder_free")


def test_encoder_free_needs_its_declaration(s, cat, real):
    with pytest.raises(QuantLabError, match="baseline_missing"):
        run_baseline(s, cat, real, "encoder_free")
    with pytest.raises(QuantLabError, match="bad_option"):
        run_baseline(s, cat, real, "buy_and_hold")


def test_benchmark_baseline_is_the_benchmark_run(world, cat):
    s = _sheet(world, hypothesis={"quantity": "alpha", "benchmark": BENCH, "direction": "greater"})
    real = run_backtest(s, cat)
    b = run_baseline(s, cat, real, "benchmark")
    assert b.sheet_hash == real.benchmark.sheet_hash and not b.reused_prepared
    assert b.registered.quantity == "excess_return" and b.registered.n > 20
    assert "benchmark" in required_baselines(s)


def test_required_baselines(world):
    assert required_baselines(_sheet(world)) == ("equal_weight",)  # a cross-sectional rule
    one = _sheet(world, ("E00",), portfolio={"score": {}}, hypothesis={"quantity": "signal_link",
                                                                       "direction": "greater"})  # fmt: skip
    assert required_baselines(one) == ()
    timing = _sheet(world, portfolio={"threshold": {"long_above": 0.0}})
    assert required_baselines(timing) == ("equal_weight",)  # a median universe of 12 names
    small = _sheet(world, NAMES[:3], portfolio={"threshold": {"long_above": 0.0}})
    assert required_baselines(small) == ()


def test_missing_baseline_is_warned(s, cat, real):
    e = evaluate(s, cat, real)
    assert [b.name for b in e.baselines] == []
    assert any(w.code == "baseline_missing" and "equal_weight" in w.message for w in e.warnings)


def test_declared_baselines_run_in_order(world, cat):
    s = _sheet(world, hypothesis={"quantity": "alpha", "benchmark": BENCH, "direction": "greater"},
               evaluation={"baselines": ["equal_weight"]})  # fmt: skip
    e = evaluate(s, cat, run_backtest(s, cat))
    assert [b.name for b in e.baselines] == ["equal_weight", "benchmark"]
    assert not any(w.code == "baseline_missing" for w in e.warnings)


# --- the search -------------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_correction_choice(world, cat):
    def corr(h):
        sh = _sheet(world, hypothesis=h)
        return evaluate(sh, cat, run_backtest(sh, cat)).search.correction

    assert corr(EXCESS) == "sidak"
    assert corr({"quantity": "excess_return", "direction": "less"}) == "sidak"
    assert corr({"quantity": "excess_return", "direction": "greater", "threshold": 0.001}) == "sidak"
    assert corr({"quantity": "alpha", "benchmark": BENCH, "direction": "greater"}) == "sidak"
    assert corr({"quantity": "active_return", "benchmark": BENCH, "direction": "greater"}) == "sidak"
    assert corr({"quantity": "signal_link", "direction": "greater"}) == "sidak"
    assert corr(None) == "none"


def test_dsr_indicated_hypotheses(world):
    def ind(h):
        return evaluate_mod.dsr_indicated(_sheet(world, hypothesis=h))

    assert ind(EXCESS) and ind({"quantity": "alpha", "benchmark": BENCH, "direction": "greater"})
    assert not ind({"quantity": "excess_return", "direction": "less"})
    assert not ind({"quantity": "excess_return", "direction": "greater", "threshold": 0.001})
    assert not ind({"quantity": "active_return", "benchmark": BENCH, "direction": "greater"})
    assert not ind(None)


def test_excess_return_greater_zero_takes_sidak(s, cat, real):
    e = real.evaluation
    assert e.decision["correction"] == e.search.correction == "sidak"
    assert e.decision["analytic_p_corrected"] == sidak(e.registered.p_one_sided, e.search.n_eff)
    assert math.isfinite(e.decision["dsr"]) and e.search.dsr is not None
    assert e.decision["dsr"] == e.search.dsr.dsr  # the DSR beside it, an indication
    assert e.search.by_quantity["excess_return"]["correction"] == "sidak"


SEED_AR = 5  # an AR(1) 0.3 series without drift whose PSR passes and whose EWC p does not


def _ar1(rho: float, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 0.01, n + 100)
    e = np.empty_like(z)
    e[0] = z[0]
    for i in range(1, z.size):
        e[i] = rho * e[i - 1] + z[i]
    return e[100:]


def test_autocorrelated_series_psr_passes_sidak_does_not(world):
    from quant_lab.backtest.inference import StatisticSeries, registered_inference

    v = _ar1(0.3, 1250, SEED_AR)
    sh = _sheet(world)
    dates = tuple(pd.Timestamp("2020-01-01", tz="UTC") + pd.Timedelta(days=i) for i in range(v.size))
    reg = registered_inference(sh, None, StatisticSeries("excess_return", "session", dates, v))
    correction, corrected_p, dsr = evaluate_mod._route(sh, reg, v, None)
    assert correction == "sidak" and dsr.label == "psr"
    assert (
        1 - dsr.dsr < 0.05 and corrected_p > 0.05
    )  # the PSR assumes independent returns; the EWC t does not
    assert corrected_p == reg.p_one_sided


def test_dsr_uses_ledger_trials(world, cat):
    for lookback in (10, 40):  # two other variants recorded first
        mom = {"model": {"name": "momentum", "version": "1", "params": {"lookback": lookback, "skip": 0}}}
        run_backtest(_sheet(world, signal=mom), cat)
    sh = _sheet(world)
    real = run_backtest(sh, cat)
    e = evaluate(sh, cat, real)
    assert e.search.trials.n == 3 and e.search.trials.n_comparable == 3
    assert 1.0 < e.search.trials.n_eff < 3.0 and e.search.trials.pairs_used == 3
    assert e.search.dsr.n_eff == e.search.trials.n_eff and e.search.dsr.label == "dsr"
    assert e.search.corrected_p == sidak(e.registered.p_one_sided, e.search.trials.n_eff)
    assert e.search.counts.ledger_variants == 3 and e.search.ledger_check.ok


def test_single_variant_is_psr(s, cat, real):
    e = evaluate(s, cat, real)
    assert e.search.trials.n == 1 and e.search.dsr.label == "psr" and e.search.dsr.floor_applied


def test_identical_variants_do_not_deflate(world, cat):  # two seeds of a model that draws nothing
    run_backtest(_sheet(world, seed=11), cat)
    sh = _sheet(world)
    e = evaluate(sh, cat, run_backtest(sh, cat))
    t = e.search.trials  # the same excess-return series: never merged, one column of the correlation, N_eff 1
    assert (t.n, t.merged_identical) == (2, 0) and t.n_eff == pytest.approx(1.0)
    assert e.search.dsr.label == "psr" and e.search.dsr.sr0 == 0.0
    d = {x.code: x for x in e.disclosures}["seed_variants"]
    assert (
        d.count == 1
        and "same settings under another seed or another sheet id" in d.message
        and t.seed_variants == 1
    )


def test_a_direction_flip_on_one_series_is_disclosed_and_counted(world, cat):
    run_backtest(_sheet(world, hypothesis={"quantity": "excess_return", "direction": "less"}), cat)
    sh = _sheet(world)
    e = evaluate(sh, cat, run_backtest(sh, cat))
    assert e.search.trials.test_variants == 1 and e.search.trials.n_eff == pytest.approx(2.0)
    assert {x.code: x for x in e.disclosures}["test_variants"].count == 1


def test_sidak_corrected_p(world, cat):
    for seed in (11, 12):
        run_backtest(
            _sheet(world, seed=seed, hypothesis={"quantity": "excess_return", "direction": "less"}), cat
        )
    sh = _sheet(world, hypothesis={"quantity": "excess_return", "direction": "less"})
    e = evaluate(sh, cat, run_backtest(sh, cat))
    assert e.search.dsr is None
    assert e.search.corrected_p == pytest.approx(sidak(e.registered.p_one_sided, e.search.trials.n_eff))


def test_unrecorded_run_counts_as_one_trial(s, cat):
    real = run_backtest(s, cat, options=RunOptions(ledger=False))
    e = evaluate(s, cat, real)
    assert e.search.counts is None and e.search.trials is None and e.search.ledger_check is None
    assert e.search.dsr.label == "psr" and "search_not_recorded" in {d.code for d in e.disclosures}


def test_unrecorded_is_degraded(s, cat):
    e = run_backtest(s, cat, options=RunOptions(ledger=False)).evaluation
    assert "not_recorded" in e.decision["degraded_reasons"] and not e.decision["attainable"]
    assert e.decision["degraded_reasons"][-1] == evaluate_mod.NOT_RECORDED_REASON == "not_recorded"
    assert "not_recorded" not in e.decision["not_enough_data"] and e.degraded


@pytest.mark.slow
def test_unrecorded_with_nulls_is_never_attainable(world, cat):
    sh = _sheet(world, evaluation={"nulls": {"draws": 20}})
    e = run_backtest(sh, cat, options=RunOptions(ledger=False)).evaluation
    assert e.nulls.main.status == "done" and e.decision["not_enough_data"] == []
    assert e.decision["degraded_reasons"] == ["not_recorded"] and not e.decision["attainable"]
    assert (
        "a run not recorded in a search ledger"
        in run_backtest(sh, cat, options=RunOptions(ledger=False)).result.plain.confidence
    )


def test_recorded_runs_unchanged(real):
    assert "not_recorded" not in real.evaluation.decision["degraded_reasons"]


def test_lazy_evaluation_is_bound_to_its_ledger_prefix(world, cat):
    a_sheet = _sheet(world)
    run_a = run_backtest(a_sheet, cat)
    book = SearchLedger()
    trials_at_a_completion = effective_trials(book.entries(), a_sheet, current_run_id=run_a.ledger["run_id"])
    run_backtest(_sheet(world, seed=21), cat)  # run B, another variant
    assert run_a.evaluation.search.trials == trials_at_a_completion
    assert run_a.evaluation.search.counts.ledger_runs == 1


# --- the minimum detectable effect --------------------------------------------------------------------------------


def test_mde_matches_stats(world, cat):
    s_sidak = _sheet(world, hypothesis={"quantity": "excess_return", "direction": "less"})
    e = evaluate(s_sidak, cat, run_backtest(s_sidak, cat))
    r = e.registered
    m = e.mde[r.quantity]
    assert m["value"] == pytest.approx(mde_t(r.se, r.nu, sidak_level(0.05, e.search.trials.n_eff)))
    assert m["method"] == "t" and m["level"] == pytest.approx(sidak_level(0.05, e.search.trials.n_eff))
    two = _sheet(world, hypothesis={"quantity": "excess_return", "direction": "two_sided"})
    e2 = evaluate(two, cat, run_backtest(two, cat))
    r2 = e2.registered
    assert e2.search.trials.test_variants == 1  # the same series put to less, then two-sided: two trials
    assert e2.mde["excess_return"]["value"] == pytest.approx(
        mde_t(r2.se, r2.nu, sidak_level(0.05, 2.0), sided="two")
    )


def test_mde_in_sharpe_units_for_dsr(s, cat, real):
    e = evaluate(s, cat, real)
    m = e.mde["excess_return"]["dsr_form"]
    v = np.asarray(real.statistic.values, dtype=float)
    sm = sharpe_moments(v)
    sr = mde_sharpe(sm, e.search.dsr.sr0)
    assert m["method"] == "dsr" and m["sharpe"] == pytest.approx(sr)
    assert m["value"] == pytest.approx(sr * v.std(ddof=1))


def test_mde_is_t_form_with_dsr_form_beside(world, cat, real):
    e = real.evaluation
    m = e.mde["excess_return"]
    assert m["method"] == "t" and "sharpe" not in m and "sharpe_annualised" not in m
    assert set(m["dsr_form"]) >= {"sharpe", "value", "sharpe_annualised", "level", "power", "reason"}
    r = e.registered
    assert m["value"] == pytest.approx(mde_t(r.se, r.nu, sidak_level(0.05, e.search.n_eff)))
    assert m["level"] == pytest.approx(sidak_level(0.05, e.search.n_eff))
    less = _sheet(world, hypothesis={"quantity": "excess_return", "direction": "less"})
    assert "dsr_form" not in evaluate(less, cat, run_backtest(less, cat)).mde["excess_return"]


def test_exploratory_without_hypothesis_reports_every_quantity(world, cat):
    s_nohyp = _sheet(world, hypothesis=None, evaluation={"benchmark": BENCH})
    e = evaluate(s_nohyp, cat, run_backtest(s_nohyp, cat))
    assert {"excess_return", "alpha", "active_return", "signal_link"} == set(e.mde)
    assert e.search.correction == "none" and e.search.corrected_p is None
    q = e.search.by_quantity
    assert set(q) == set(e.mde) and all(x["correction"] == "sidak" for x in q.values())
    assert q["signal_link"]["corrected_p"] == pytest.approx(sidak(q["signal_link"]["p_one_sided"], 1.0))
    assert e.decision["verdict"] is None and e.decision["analytic_p_corrected"] is None
    plain = _sheet(world, hypothesis=None)
    assert set(evaluate(plain, cat, run_backtest(plain, cat)).mde) == {"excess_return", "signal_link"}


def test_risk_block_reports_correlation(world, cat):
    s_alpha = _sheet(world, hypothesis={"quantity": "alpha", "benchmark": BENCH, "direction": "greater"})
    e = evaluate(s_alpha, cat, run_backtest(s_alpha, cat))
    assert e.risk["correlation"] is not None and math.isfinite(e.risk["correlation"]) and e.risk["n"] > 20
    assert evaluate(_sheet(world), cat, run_backtest(_sheet(world), cat)).risk is None


# --- nulls and the decision ---------------------------------------------------------------------------------------


def test_nulls_not_run_without_draws(s, cat, real):
    e = evaluate(s, cat, real)
    assert e.nulls.main is None and e.nulls.random_text is None
    assert "nulls_not_run" in {d.code for d in e.disclosures}
    d = e.decision
    assert d["null_p"] is None and not d["attainable"] and "nulls_not_run" in d["disclosures"]
    assert d["not_enough_data"] == [] and not e.degraded


def test_decision_has_components_and_no_verdict(world, cat):
    sh = _sheet(world, evaluation={"nulls": {"draws": 20}})
    e = evaluate(sh, cat, run_backtest(sh, cat))
    d = e.decision
    assert d["verdict"] is None and d["reason"] == "exploratory: no confirmatory gate yet"
    assert {
        "rule",
        "analytic_p_corrected",
        "dsr",
        "null_p",
        "null_legs",
        "attainable",
        "not_enough_data",
    } <= set(d)
    assert d["rule"] == "corrected analytic p < 0.05 and null p < 0.05"
    assert e.nulls.main.kind == "relabel" and e.nulls.main.status == "done" and e.nulls.random_text is None
    assert d["null_p"] == pytest.approx(e.nulls.main.p) and d["dsr"] == pytest.approx(e.search.dsr.dsr)
    assert d["null_legs"] == [{"kind": "relabel", "status": "done", "p": e.nulls.main.p, "n_used": 20}]
    assert d["attainable"] and d["not_enough_data"] == []


def test_unattainable_with_few_draws(world, cat):
    def evaluate_with_draws(n):
        sh = _nulls(_sheet(world), draws=n)
        return evaluate(sh, cat, run_backtest(sh, cat))

    e = evaluate_with_draws(19)  # min p 1/20 = 0.05, not below
    assert "null_draws_below_20" in e.decision["not_enough_data"] and not e.decision["attainable"]
    assert e.degraded


@pytest.mark.slow
def test_null_leg_draws_and_kinds(monkeypatch, world, cat):
    seen = []
    orig = evaluate_mod.run_null

    def spy(sheet, catalog, real, **kw):
        seen.append(kw)
        return orig(sheet, catalog, real, **kw)

    monkeypatch.setattr(evaluate_mod, "run_null", spy)
    sh = _sheet(world, evaluation={"nulls": {"draws": 20, "kind": "time_shift"}})
    e = evaluate(sh, cat, run_backtest(sh, cat), workers=1)
    assert seen[-1]["kind"] == "time_shift" and seen[-1]["draws"] is None
    assert e.nulls.main.kind == "time_shift"
    small = _sheet(world, NAMES[:4], evaluation={"nulls": {"draws": 20}})  # auto, median universe below 10
    evaluate(small, cat, run_backtest(small, cat))
    assert seen[-1]["kind"] == "time_shift" and seen[-1]["draws"] is None
    big = _sheet(world, evaluation={"nulls": {"draws": 21}})
    evaluate(big, cat, run_backtest(big, cat))
    assert seen[-1]["kind"] == "relabel" and seen[-1]["draws"] == 21


def test_time_shift_not_enough_data_is_named(world, cat):
    sh = _sheet(world, NAMES[:4], evaluation={"nulls": {"draws": 20}})  # 52 weekly decisions: few shifts
    e = evaluate(sh, cat, run_backtest(sh, cat))
    assert e.nulls.main.status == "not_enough_data"
    assert "independent_shifts_below_min" in e.decision["not_enough_data"] and e.degraded
    assert e.nulls.main.details["min_independent"] == 20


def test_forced_relabel_on_one_entity_is_refused_not_raised(world, cat):
    sh = _sheet(
        world, ("E00",), portfolio={"score": {}}, evaluation={"nulls": {"draws": 20, "kind": "relabel"}}
    )
    e = evaluate(sh, cat, run_backtest(sh, cat))
    assert e.nulls.main.status == "refused" and "null_identity" in {d.code for d in e.nulls.main.disclosures}
    assert not e.decision["attainable"]


def test_one_entity_signal_link_reasons():
    w = one_entity_world(1, seed=5, hypothesis={"quantity": "signal_link", "direction": "greater"})
    real = w.real(ledger=None)
    e = evaluate(w.sheet, w.catalog, real)
    assert (
        "too_few_observations" in e.decision["not_enough_data"]
    )  # 12 monthly decisions: fewer than 20 pairs
    assert e.mde["signal_link"]["method"] == "t"


def test_random_text_off_is_disclosed_in_the_decision(tcat):
    sh = text_sheet(TERMS, *SPAN, hypothesis={"quantity": "signal_link", "direction": "greater"},
                    evaluation={"lookahead_check": "off", "nulls": {"draws": 20, "random_text": "off"}})  # fmt: skip
    e = evaluate(sh, tcat, run_backtest(sh, tcat))
    assert e.nulls.random_text.status == "not_run"
    assert "random_text_off" in e.decision["disclosures"]
    assert [x["kind"] for x in e.decision["null_legs"]] == ["relabel", "random_text"]
    assert e.decision["null_p"] == pytest.approx(e.nulls.main.p)  # the rule rests on one leg


def test_random_text_leg_takes_its_draws(monkeypatch, tcat):
    seen = []
    orig = evaluate_mod.run_null

    def spy(sheet, catalog, real, **kw):
        seen.append(kw)
        if kw["kind"] == "random_text":
            kw = {**kw, "draws": 2}  # the leg's count is checked; two draws keep the test fast
        return orig(sheet, catalog, real, **kw)

    monkeypatch.setattr(evaluate_mod, "run_null", spy)
    sh = text_sheet(TERMS, *SPAN, hypothesis={"quantity": "signal_link", "direction": "greater"},
                    evaluation={"lookahead_check": "off", "nulls": {"draws": 20, "random_text_draws": 25}})  # fmt: skip
    e = evaluate(sh, tcat, run_backtest(sh, tcat))
    assert [(k["kind"], k["draws"]) for k in seen] == [("relabel", 20), ("random_text", 25)]
    assert e.nulls.random_text.status == "done"
    assert e.decision["null_p"] == pytest.approx(max(e.nulls.main.p, e.nulls.random_text.p))


def test_evaluate_refuses_another_sheet_or_a_cut_run(world, cat, s, real):
    with pytest.raises(QuantLabError, match="bad_option"):
        evaluate(_sheet(world, seed=99), cat, real)
    cut = run_backtest(s, cat, options=RunOptions(stop_after=5))
    with pytest.raises(QuantLabError, match="bad_option"):
        evaluate(s, cat, cut)
    assert cut.evaluation is None and cut.result.decision is None


def test_evaluation_to_dict_is_json(s, cat, real):
    e = evaluate(s, cat, real)
    assert isinstance(e, Evaluation)
    json.dumps(e.to_dict(), allow_nan=False)


# --- the result -------------------------------------------------------------------------------------------------


def test_result_blocks_and_plain_box(s, cat, real):
    r = real.result
    assert r.plain.answer == "indication, not a test" and " tried" in r.plain.n_variants
    assert r.decision["verdict"] is None and r.hypothesis == {"quantity": "excess_return", "direction": "greater",
                                                              "threshold": 0.0, "benchmark": None}  # fmt: skip
    assert r.registered["quantity"] == "excess_return" and r.search["correction"] == "sidak"
    assert r.search["ledger_check"]["ok"] and r.search["first_entry_at"] is not None
    assert r.nulls == {"main": None, "random_text": None} and r.baselines == []
    assert "could not have been detected" in r.plain.mde_text
    x = r.mde["excess_return"]["value"]
    assert f"{x:.4g}" in r.plain.mde_text
    assert "PSR" in r.plain.confidence and f"{r.search['dsr']['dsr']:.4g}" in r.plain.confidence
    assert (
        r.plain.confidence.startswith("Šidák-corrected analytic p")
        and "an indication only" in r.plain.confidence
    )
    assert "1 variant tried" in r.plain.n_variants and "1 variants" not in r.plain.n_variants
    assert not any("variants tried" in x for x in r.plain.what_it_does_not_show)
    assert any("null" in x for x in r.plain.what_it_does_not_show)


def _run_dir_text(d) -> str:
    return "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted(d.rglob("*"))
                     if p.is_file() and p.suffix != ".parquet")  # fmt: skip


@pytest.mark.slow
def test_result_has_no_ledger_path(tmp_path, monkeypatch, world, cat):
    led = tmp_path / "private-ledger"
    monkeypatch.setenv("QUANT_LAB_LEDGER", str(led))
    sh = _sheet(world, evaluation={"nulls": {"draws": 20}})
    run_backtest(sh, cat, options=RunOptions(out_dir=tmp_path / "run"))
    text = _run_dir_text(tmp_path / "run")
    assert str(led) not in text and "private-ledger" not in text
    assert (tmp_path / "run" / "nulls" / "relabel.jsonl").is_file()


def _strip(d: dict, *paths: str) -> dict:
    d = json.loads(json.dumps(d))
    for p in paths:
        *head, last = p.split(".")
        x = d
        for k in head:
            x = x[k]
        x.pop(last)
    # the ledger's size is a count: the disclosure that states it moves with every run recorded
    d["disclosures"] = [x for x in d.get("disclosures", []) if x["code"] != "ledger_not_default"]
    return d


@pytest.mark.slow
def test_double_run_results_differ_only_in_identity_and_counts(world, cat):
    sh = _sheet(world, evaluation={"nulls": {"draws": 20}, "baselines": ["equal_weight"]})
    a = run_backtest(sh, cat).result.model_dump(mode="json", by_alias=True)
    b = run_backtest(sh, cat).result.model_dump(mode="json", by_alias=True)
    keys = ("run_id", "created_at", "ledger", "search.counts", "search.trials", "plain.n_variants")
    assert a["search"]["counts"]["ledger_runs"] + 1 == b["search"]["counts"]["ledger_runs"]
    assert a["ledger"]["run_id"] != b["ledger"]["run_id"]  # each run's own ledger identity
    assert _strip(a, *keys) == _strip(b, *keys)


def _phases(monkeypatch):
    seen = []
    orig = jobs.write_status

    def spy(directory, state, phase, *a, **k):
        if not seen or seen[-1] != phase:
            seen.append(phase)
        return orig(directory, state, phase, *a, **k)

    monkeypatch.setattr(jobs, "write_status", spy)
    from quant_lab.backtest import nulls

    monkeypatch.setattr(nulls, "write_status", spy)
    return seen


@pytest.mark.slow
def test_status_phases_cover_nulls(tmp_path, monkeypatch, world, cat):
    phases_seen = _phases(monkeypatch)
    sh = _sheet(world, evaluation={"nulls": {"draws": 20}, "lookahead_check": "on", "lookahead_cuts": 1})
    res = run_backtest(sh, cat, options=RunOptions(out_dir=tmp_path / "run"))
    assert [p for p in phases_seen] == ["decisions", "lookahead", "baselines", "nulls", "writing", "done"]
    st = jobs.read_status(tmp_path / "run")
    assert (st["state"], st["phase"]) == ("completed", "done")
    on_disk = json.loads((tmp_path / "run" / "result.json").read_text())
    assert on_disk["nulls"]["main"]["status"] == "done" and res.evaluation.nulls.main.status == "done"


def test_status_phases_cover_random_text(tmp_path, monkeypatch, tcat):
    phases_seen = _phases(monkeypatch)
    sh = _nulls(text_sheet(TERMS, *SPAN, hypothesis={"quantity": "signal_link", "direction": "greater"},
                           evaluation={"lookahead_check": "off", "nulls": {"draws": 20}}), random_text_draws=2)  # fmt: skip
    run_backtest(sh, tcat, options=RunOptions(out_dir=tmp_path / "run"))
    assert phases_seen == ["decisions", "baselines", "nulls", "random_text", "writing", "done"]
    assert (tmp_path / "run" / "nulls" / "random_text.jsonl").is_file()


@pytest.mark.slow
def test_workers_option_reaches_the_null(monkeypatch, tmp_path, world, cat):
    seen = []
    orig = evaluate_mod.run_null

    def spy(sheet, catalog, real, **kw):
        seen.append(kw["workers"])
        return orig(sheet, catalog, real, **kw)

    monkeypatch.setattr(evaluate_mod, "run_null", spy)
    sh = _sheet(world, evaluation={"nulls": {"draws": 20}})
    run_backtest(sh, cat, options=RunOptions(out_dir=tmp_path / "run", workers=2))
    assert seen == [2]
    with pytest.raises(QuantLabError, match="bad_option"):
        RunOptions(workers=0)


# --- run directories, checkpoints and the decision's edge cases ------------------------------------------------


def _result_json(d) -> dict:
    return json.loads((d / "result.json").read_text(encoding="utf-8"))


@pytest.mark.slow
def test_stale_checkpoint_is_moved_aside_not_fatal(tmp_path, world, cat):
    out = tmp_path / "run"
    run_backtest(_sheet(world, evaluation={"nulls": {"draws": 20}}), cat, options=RunOptions(out_dir=out))
    old = (out / "nulls" / "relabel.jsonl").read_text()
    sh = _sheet(world, evaluation={"nulls": {"draws": 21}})  # another sheet hash: the head does not match
    res = run_backtest(sh, cat, options=RunOptions(out_dir=out))
    assert (out / "nulls" / "relabel.stale.jsonl").read_text() == old
    lines = (out / "nulls" / "relabel.jsonl").read_text().splitlines()
    assert json.loads(lines[0])["sheet_hash"] == sheet_hash(sh) and len(lines) == 1 + 21
    codes = {d["code"] for d in _result_json(out)["disclosures"]}
    assert "null_checkpoint_discarded" in codes and res.evaluation.nulls.main.status == "done"
    # other data, same sheet: discarded again, the earlier stale file replaced
    prev = (out / "nulls" / "relabel.jsonl").read_text()
    other = _world(seed=2).catalog()
    run_backtest(sh, other, options=RunOptions(out_dir=out))
    assert (out / "nulls" / "relabel.stale.jsonl").read_text() == prev
    # a clean rerun discards nothing
    run_backtest(sh, other, options=RunOptions(out_dir=out))
    assert "null_checkpoint_discarded" not in {d["code"] for d in _result_json(out)["disclosures"]}


@pytest.mark.slow
def test_explicit_checkpoint_mismatch_stays_hard(tmp_path, world, cat):
    from quant_lab.backtest.nulls import run_null

    ck = tmp_path / "ck.jsonl"
    a = _sheet(world, evaluation={"nulls": {"draws": 20}})
    run_null(a, cat, run_backtest(a, cat), kind="relabel", draws=20, checkpoint=ck)
    b = _sheet(world, evaluation={"nulls": {"draws": 21}})
    with pytest.raises(QuantLabError, match="bad_checkpoint"):
        run_null(b, cat, run_backtest(b, cat), kind="relabel", draws=21, checkpoint=ck)


KEYS = ("run_id", "created_at", "ledger", "search.counts", "search.trials", "plain.n_variants")


@pytest.mark.slow
def test_result_does_not_depend_on_workers(tmp_path, world, cat):
    sh = _sheet(world, evaluation={"nulls": {"draws": 20}})
    one = tmp_path / "one"
    two = tmp_path / "two"
    run_backtest(sh, cat, options=RunOptions(out_dir=one, workers=1))
    run_backtest(sh, cat, options=RunOptions(out_dir=two, workers=2))
    a, b = _result_json(one), _result_json(two)
    assert "workers" not in a["nulls"]["main"]
    assert _strip(a, *KEYS) == _strip(b, *KEYS)
    run_backtest(sh, cat, options=RunOptions(out_dir=two, workers=2))  # every draw from the checkpoint
    assert _strip(_result_json(two), *KEYS) == _strip(b, *KEYS)


def test_no_hypothesis_is_not_attainable(world, cat):
    sh = _sheet(world, hypothesis=None, evaluation={"nulls": {"draws": 20}})
    e = evaluate(sh, cat, run_backtest(sh, cat))
    assert not e.decision["attainable"] and "no_hypothesis" in e.decision["disclosures"]
    assert "no_hypothesis" in {d.code for d in e.disclosures}


def test_levered_disclosure_is_gone(world, cat):
    sh = _sheet(world, portfolio={"quantile": {"n": 3, "long": "top", "short": "bottom"}, "gross": 2.0},
                evaluation={"baselines": ["equal_weight"]})  # fmt: skip
    e = evaluate(sh, cat, run_backtest(sh, cat))
    assert "equal_weight_levered" not in {d.code for d in e.disclosures}


# --- the realised exposure and the matched equal-weight baseline -----------------------------------------------


def _timing(w, *, long_only=False, ew=None, names=("E00",)):
    """One asset timed by the sign of its momentum: long when it is positive, short (or cash, long only) when
    negative. The rule declares no net exposure (0 with a short leg, the gross long only)."""
    ev = {"baselines": ["equal_weight"], **({"equal_weight": ew} if ew is not None else {})}
    return _sheet(w, names, portfolio={"threshold": {"long_above": 0.0, "short_below": 0.0}, "long_only": long_only},
                  evaluation=ev)  # fmt: skip


def _baseline(e, name):
    return next(b for b in e.baselines if b.name == name)


def _equity_weighted(eq) -> float:
    live = np.isfinite(eq["booking"]) & (eq["booking"] > 0)
    return float(eq["net_exposure"][live].sum() / eq["booking"][live].sum())


def test_target_mean_drives_the_baseline(world, cat):  # the default: the mean target net exposure
    sh = _timing(world)
    real = run_backtest(sh, cat)
    e = evaluate(sh, cat, real)
    b = _baseline(e, "equal_weight")
    x = e.exposure
    assert (x["declared"], x["source"], x["realised_method"], x["clamped"]) == (0.0, "target_mean",
                                                                                "equity_weighted", False)  # fmt: skip
    assert x["target_mean"] == pytest.approx(evaluate_mod.target_exposure(real), rel=1e-12)
    assert x["realised"] == pytest.approx(_equity_weighted(real.equity), rel=1e-12)  # a diagnostic beside it
    assert (
        0.2 < x["target_mean"] < 0.3
    )  # long half the book when the momentum is positive, short half otherwise
    assert b.exposure == x["target_mean"] == x["equal_weight"] and b.sheet_hash is not None
    assert b.metrics["net_exposure"] == pytest.approx(b.exposure, rel=0.05)
    assert "ex-post exposure-matched, not an investable benchmark" in b.note
    assert e.to_dict()["exposure"] == json.loads(json.dumps(x))


def test_realised_mean_is_kept_as_an_option(world, cat):
    sh = _timing(world, ew={"exposure": "realised_mean"})
    real = run_backtest(sh, cat)
    e = evaluate(sh, cat, real)
    b = _baseline(e, "equal_weight")
    assert e.exposure["source"] == "realised" and b.exposure == e.exposure["realised"]
    assert "ex-post exposure-matched, not an investable benchmark" in b.note


def test_a_target_realised_gap_is_disclosed(monkeypatch, world, cat):
    """Unfilled orders or skipped decisions part the target mean from the realised exposure."""
    sh = _timing(world)
    real = run_backtest(sh, cat)
    t = evaluate_mod.target_exposure(real)
    monkeypatch.setattr(evaluate_mod, "_realised", lambda eq, method: t + 0.1)
    d = {c.code: c for c in evaluate(sh, cat, real).disclosures}["exposure_target_realised_gap"]
    assert f"{t:.4g}" in d.message and f"{t + 0.1:.4g}" in d.message
    wide = _timing(world, ew={"target_gap": 0.5})
    assert "exposure_target_realised_gap" not in {
        c.code for c in evaluate(wide, cat, run_backtest(wide, cat)).disclosures
    }


def test_mean_of_ratios_is_kept_as_an_option(world, cat):
    sh = _timing(world, ew={"realised": "mean_of_ratios"})
    real = run_backtest(sh, cat)
    x = evaluate_mod.exposure_of(sh, real)
    eq = real.equity
    live = eq["booking"] > 0
    assert x["realised_method"] == "mean_of_ratios"
    assert x["realised"] == pytest.approx(
        float((eq["net_exposure"][live] / eq["booking"][live]).mean()), rel=1e-12
    )


def test_an_equity_collapse_does_not_inflate_the_realised_exposure():
    """Adversarial: a 2.4x long book loses 96 % of its equity on one session (a -40 % fall) and lives on. That
    session's exposure over its tiny equity is about 35, so the mean of ratios reads 2.9 for a 2.4x book; the
    equity-weighted ratio stays near the declared 2.4 and the matched book does not go bankrupt."""
    from backtest_world import levered_crash_world

    w = levered_crash_world(gross=2.4, crash=-0.40)
    r = w.run()
    sh = r.result_inputs["sheet"]
    assert r.bankruptcy is None
    eq = r.equity
    live = eq["booking"] > 0
    assert float((eq["net_exposure"][live] / eq["booking"][live]).max()) > 30.0
    x = evaluate_mod.exposure_of(sh, r)
    assert x["realised"] == pytest.approx(2.4, abs=0.05) and x["declared"] == 2.4
    assert float((eq["net_exposure"][live] / eq["booking"][live]).mean()) > 2.8  # what mean_of_ratios reads


def test_a_huge_realised_exposure_is_clamped_and_disclosed(monkeypatch, world, cat):
    sh = _timing(world, ew={"exposure": "realised_mean"})
    real = run_backtest(sh, cat)
    monkeypatch.setattr(evaluate_mod, "_realised", lambda eq, method: 12.5)
    x = evaluate_mod.exposure_of(sh, real)
    assert x["realised"] == evaluate_mod.EW_EXPOSURE_MAX == x["equal_weight"] and x["clamped"]
    e = evaluate(sh, cat, real)
    d = {c.code: c for c in e.disclosures}["exposure_clamped"]
    assert "12.5" in d.message and "10" in d.message
    target = _timing(world)  # the realised exposure is a diagnostic here: nothing used is clamped
    assert "exposure_clamped" not in {
        c.code for c in evaluate(target, cat, run_backtest(target, cat)).disclosures
    }


def test_sd_decision_is_holding_time_weighted():
    """Two decisions a week apart then one alone: the sd weighs each target's net weight by the sessions it is
    held, and a decision without a target (holdings kept) carries the previous target's net weight."""
    from types import SimpleNamespace

    sess = [date(2024, 1, d) for d in (2, 3, 4, 5, 8, 9, 10, 11, 12)]
    eq = pd.DataFrame({"session": sess, "booking": 1.0, "net_exposure": 0.0})
    decisions = [SimpleNamespace(index=0, session=sess[0]), SimpleNamespace(index=1, session=sess[6]),
                 SimpleNamespace(index=2, session=sess[8])]  # fmt: skip
    targets = {0: SimpleNamespace(weights={"A": 1.0}), 2: SimpleNamespace(weights={"A": 0.5, "B": -0.5})}
    sd = evaluate_mod._sd_decision(eq, decisions, targets, 3)
    x, w = np.array([1.0, 1.0, 0.0]), np.array([6, 2, 1])  # held 6, 2 and 1 sessions; the second carries 1
    m = float((w * x).sum() / w.sum())
    assert sd == pytest.approx(math.sqrt(float((w * (x - m) ** 2).sum() / w.sum())), rel=1e-12)


def test_a_skipped_decision_carries_the_previous_target():
    """A 1x book that skips one decision in five (too small a universe: holdings kept) reads a mean target of 1,
    not 0.8; before the first target the exposure is 0."""
    from types import SimpleNamespace

    sess = [date(2024, 1, d) for d in (2, 3, 4, 5, 8, 9, 10, 11, 12, 15)]
    eq = pd.DataFrame({"session": sess, "booking": 1.0, "net_exposure": 0.0})
    decisions = [SimpleNamespace(index=k, session=sess[2 * k]) for k in range(5)]
    targets = {k: SimpleNamespace(weights={"A": 1.0}) for k in (0, 1, 2, 4)}
    assert evaluate_mod._target_moments(eq, decisions, targets, 5) == (1.0, 0.0)
    late = {k: SimpleNamespace(weights={"A": 1.0}) for k in (2, 3, 4)}  # no target before decision 2
    assert evaluate_mod._target_moments(eq, decisions, late, 5)[0] == pytest.approx(0.6)


def test_declared_zero_is_cash_without_a_sheet(monkeypatch, world, cat):
    sh = _timing(world, ew={"exposure": "declared"})
    real = run_backtest(sh, cat)
    calls = []
    orig = evaluate_mod.run_backtest
    monkeypatch.setattr(evaluate_mod, "run_backtest", lambda *a, **k: calls.append(1) or orig(*a, **k))
    b = run_baseline(
        sh, cat, real, "equal_weight"
    )  # the baseline alone: the net leg books its own matched book
    assert evaluate_mod.exposure_of(sh, real)["source"] == "declared"
    assert calls == [] and b.sheet_hash is None and not b.reused_prepared and b.registered is None
    assert b.exposure == 0.0 and b.note == "held at cash: net exposure 0 below cash_below 0.05"
    eq, _ = evaluate_mod.metrics_cut(real)
    assert b.metrics["net_exposure"] == 0.0 and b.metrics["sessions"] == len(eq)
    assert b.metrics["sharpe_naive"] is None and b.metrics["turnover_per_decision"] == 0.0
    c = np.asarray(eq["cash_return"], dtype=float)
    growth = float(np.prod(1.0 + c))
    assert b.metrics["cagr"] == pytest.approx(growth ** (252 / len(c)) - 1.0, rel=1e-12)
    assert b.metrics["interest"] == pytest.approx(growth - 1.0, rel=1e-12)  # as an all-cash run books it
    assert b.to_dict()["sheet_hash"] is None and b.to_dict()["exposure"] == 0.0


def test_declared_reads_portfolio_net(world, cat):
    sh = _sheet(world, NAMES[:4], portfolio={"quantile": {"n": 2, "long": "top", "short": "bottom"}, "net": 0.3},
                evaluation={"baselines": ["equal_weight"], "equal_weight": {"exposure": "declared"}})  # fmt: skip
    e = evaluate(sh, cat, run_backtest(sh, cat))
    assert e.exposure["declared"] == 0.3 and _baseline(e, "equal_weight").exposure == 0.3


def test_cash_below_is_read(world, cat):
    sh = _timing(world, ew={"exposure": 0.3, "cash_below": 0.5})
    b = _baseline(evaluate(sh, cat, run_backtest(sh, cat)), "equal_weight")
    assert b.sheet_hash is None and b.note == "held at cash: net exposure 0.3 below cash_below 0.5"


def test_negative_exposure_is_short_only(s):  # a short-only equal-weight book at net -0.5
    bs = evaluate_mod.baseline_sheet(s, "equal_weight", -0.5)
    p = bs.portfolio
    assert (p.rule, p.long_only, p.gross, p.net, bs.signal.model.params["value"]) == (
        "score",
        False,
        0.5,
        -0.5,
        -1.0,
    )
    with pytest.raises(QuantLabError, match="bad_option"):
        evaluate_mod.baseline_sheet(s, "equal_weight", 0.0)  # no book at zero exposure: cash


def test_negative_exposure_books_short(world, cat):
    sh = _timing(world, names=NAMES[:4], ew={"exposure": -0.5})
    e = evaluate(sh, cat, run_backtest(sh, cat))
    b = _baseline(e, "equal_weight")
    assert e.exposure["source"] == "number" and b.exposure == -0.5
    assert b.metrics["net_exposure"] == pytest.approx(-0.5, rel=0.05)
    assert b.metrics["gross_exposure"] == pytest.approx(0.5, rel=0.05)


@pytest.mark.parametrize(
    ("nu", "financing", "borrow"), [(1.5, True, False), (-0.5, False, True), (1.0, False, False)]
)
def test_the_matched_book_pays_what_its_exposure_costs(world, cat, nu, financing, borrow):
    """Financing 100 bp over the cash rate, borrow 200 bp over a year: a 1.5x long book finances its extra half
    (about 0.5 %), a short-only book at 0.5 pays borrow (about 1 %), a 1x long book neither (units sized at the
    decision and filled at the next close leave a cash balance of a rounding: below 1e-5)."""
    sh = _sheet(world, NAMES[:4], portfolio={"threshold": {"long_above": 0.0, "short_below": 0.0}},
                cash={"financing_spread_bp": 100.0, "short_borrow_bp": 200.0})  # fmt: skip
    real = run_backtest(sh, cat)
    m = run_baseline(sh, cat, real, "equal_weight", exposure=nu).metrics
    assert (m["financing"] > 1e-3) is financing and (m["borrow"] > 1e-3) is borrow
    assert all(
        0.0 <= m[k] < (0.02 if on else 1e-5) for k, on in (("financing", financing), ("borrow", borrow))
    )


def test_long_only_realises_its_drift(
    world, cat
):  # long-only timing declares 1, realises the share held long
    sh = _timing(world, long_only=True)
    real = run_backtest(sh, cat)
    e = evaluate(sh, cat, real)
    held = float(np.mean([bool(real.targets[d].weights) for d in real.targets]))
    assert e.exposure["declared"] == 1.0 and e.exposure["realised"] == pytest.approx(held, abs=0.03)


def test_number_exposure_is_used_as_given(world, cat):
    sh = _timing(world, names=NAMES[:4], ew={"exposure": 1.5})
    e = evaluate(sh, cat, run_backtest(sh, cat))
    b = _baseline(e, "equal_weight")
    assert b.exposure == 1.5 == e.exposure["equal_weight"] and e.exposure["source"] == "number"
    assert b.metrics["net_exposure"] == pytest.approx(1.5, rel=0.05)
    assert "not an investable benchmark" not in (b.note or "")  # a number is not matched ex post


def test_built_baselines_stop_at_the_strategy_bankruptcy():
    """A 3x book bankrupt at session 30 of 60: the equal-weight book at 1x lives on, and is measured on the
    strategy's 31 sessions only (metrics and registered quantity)."""
    from backtest_world import levered_crash_world

    w = levered_crash_world()
    r = w.run()
    sh = r.result_inputs["sheet"]
    b = run_baseline(sh, w.catalog(), r, "equal_weight", exposure=1.0)
    assert r.bankruptcy.row == 30 and b.bankrupt is None
    assert b.metrics["sessions"] == 31 and b.registered.n <= 31


def test_a_bankrupt_baseline_is_noted_and_disclosed():
    """The matched book at 3x (the number given) goes bankrupt as the strategy does under continue."""
    from backtest_world import levered_crash_world

    w = levered_crash_world(on_bankrupt="continue")
    sh0 = w.strategy_sheet()
    d = sh0.model_dump(mode="json", by_alias=True, exclude_none=True)
    d["evaluation"].update(baselines=["equal_weight"], equal_weight={"exposure": 3.0})
    sh = parse_sheet(d)
    cat = w.catalog()
    e = evaluate(sh, cat, run_backtest(sh, cat))
    b = _baseline(e, "equal_weight")
    assert b.bankrupt == w.sessions[30].isoformat() and "went bankrupt" in b.note
    assert "baseline_bankrupt" in {c.code for c in e.disclosures}


def test_coverage_below_one_and_a_singleton_class():
    """Adversarial: four of ten names have no price for the first 40 % of the year (unscored), and the universe
    holds a one-name index class beside the stocks."""
    names = tuple(f"E{i:02d}" for i in range(10))
    rng = np.random.default_rng([3, 10])
    w = World(names + ("SPX",), start=DAYS[0], end=DAYS[-1])
    days = HIST + DAYS
    late = days[int(0.4 * len(days))]
    for j, e in enumerate(names):
        p = 100.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.012, len(days)))
        for i, d in enumerate(days):
            if j < 6 or d >= late:
                w.price(e, d, float(p[i]))
    for i, d in enumerate(days):
        w.level("SPX", d, 100.0 * (1.0003**i))
    sh = _sheet(w, names + ("SPX",), portfolio={"threshold": {"long_above": 0.0, "short_below": 0.0}},
                evaluation={"baselines": ["equal_weight"],
                            "equal_weight": {"cash_below": 0.0, "exposure": "realised_mean"}})  # fmt: skip
    cat = w.catalog()
    real = run_backtest(sh, cat)
    e = evaluate(sh, cat, real)
    b = _baseline(e, "equal_weight")
    assert e.exposure["realised"] == pytest.approx(_equity_weighted(real.equity), rel=1e-12)
    assert -1.0 < e.exposure["realised"] < 1.0 and math.isfinite(e.exposure["sd_decision"])
    assert b.exposure == e.exposure["realised"] and b.metrics["sessions"] == len(real.equity)
    assert b.metrics["net_exposure"] == pytest.approx(b.exposure, abs=0.05)


def test_ledger_check_is_on_the_prefix(world, cat):
    a = run_backtest(_sheet(world), cat)
    run_backtest(_sheet(world, seed=31), cat)
    (led,) = [x for x in [SearchLedger().path]]
    with (led / "entries.jsonl").open("ab") as f:
        f.write(b'{"torn')  # a partial line written after the run's prefix
    ev = a.evaluation
    assert ev.search.ledger_check.ok and ev.search.ledger_check.n_entries == 2  # start and completion of A


def test_too_few_observations_whatever_the_reason():
    from quant_lab.backtest.inference import RegisteredInference

    r = RegisteredInference("excess_return", "greater", 0.0, 0.0, math.nan, math.nan, 10, math.nan, math.nan,
                            5, "ewc_mean", "zero_variance")  # fmt: skip
    d = evaluate_mod._decision(r, "sidak", None, None, evaluate_mod.NullsBlock(None, None))
    assert d["not_enough_data"] == ["too_few_observations"]


def test_dsr_mde_names_its_sharpe_se(s, cat, real):
    m = evaluate(s, cat, real).mde["excess_return"]
    assert m["se"] > 0 and m["dsr_form"]["se_sharpe"] > 0 and m["dsr_form"]["level"] == 0.05


def test_gaps_name_refused_nulls_text_off_and_missing_baselines(world, cat, tcat):
    sh = _sheet(
        world, ("E00",), portfolio={"score": {}}, evaluation={"nulls": {"draws": 20, "kind": "relabel"}}
    )
    r = run_backtest(sh, cat).result
    assert any("refused" in x for x in r.plain.what_it_does_not_show)
    t = text_sheet(TERMS, *SPAN, hypothesis={"quantity": "signal_link", "direction": "greater"},
                   evaluation={"lookahead_check": "off", "nulls": {"draws": 20, "random_text": "off"}})  # fmt: skip
    rt = run_backtest(t, tcat).result
    assert any("random-text" in x for x in rt.plain.what_it_does_not_show)
    assert any("equal_weight" in x for x in rt.plain.what_it_does_not_show)
    codes = {d.code for d in rt.disclosures}
    assert {"random_text_off", "baseline_missing"} <= codes


def test_benchmark_run_once_per_evaluation(monkeypatch, world, cat):
    sh = _sheet(world, hypothesis={"quantity": "alpha", "benchmark": BENCH, "direction": "greater"},
                evaluation={"baselines": ["equal_weight"]})  # fmt: skip
    real = run_backtest(sh, cat, options=RunOptions(statistic=False))
    calls = []
    orig = evaluate_mod.benchmark_run

    def spy(*a, **k):
        calls.append(1)
        return orig(*a, **k)

    monkeypatch.setattr(evaluate_mod, "benchmark_run", spy)
    e = evaluate(sh, cat, real)
    assert len(calls) == 1 and [b.name for b in e.baselines] == ["equal_weight", "benchmark"]


def test_decision_no_longer_notes_net_anticonservative():
    """A leg whose net p is anti-conservative keeps its compared (gross) p: the decision reads it, attainable,
    and does not list the net-bias disclosure (information on p_net only)."""
    from dataclasses import replace as dc_replace

    from quant_lab.backtest.inference import RegisteredInference
    from quant_lab.backtest.instruments import Disclosure

    r = RegisteredInference("excess_return", "greater", 0.0, 0.002, 0.0004, 5.0, None, 1e-6, 2e-6, 500,
                            "ewc_mean", None)  # fmt: skip
    bad = dc_replace(_leg(), disclosures=(Disclosure("null_net_anticonservative", "x"),))
    d = evaluate_mod._decision(r, "sidak", 0.001, None, evaluate_mod.NullsBlock(bad, None))
    assert d["null_p"] == 0.01 and d["attainable"]
    assert "null_net_anticonservative" not in d["disclosures"]


def _leg(**over):
    from dataclasses import replace as dc_replace

    from quant_lab.backtest.nulls import NullReport

    leg = NullReport("relabel", "done", "gross", 200, 200, 0, 2.0, 1.9, 0.01, 0.02, 0.007, "positive", 0.4,
                     0.55, None, 0.0, 1, False)  # fmt: skip
    return dc_replace(leg, **over)


def _inference(n: int = 500, reason=None, t: float = 5.0):
    from quant_lab.backtest.inference import RegisteredInference

    return RegisteredInference("excess_return", "greater", 0.0, 0.002, 0.0004, t, None, 1e-6, 2e-6, n,
                               "ewc_mean", reason)  # fmt: skip


def test_attainable_needs_a_finite_corrected_analytic_p():
    """A done null leg with p 0.01 but no corrected p: the corrected leg is missing, so not attainable."""
    nulls = evaluate_mod.NullsBlock(_leg(), None)
    d = evaluate_mod._decision(_inference(), "sidak", math.nan, None, nulls)
    assert not d["attainable"] and d["analytic_p_corrected"] is None
    assert "analytic_leg_unavailable" in d["disclosures"] and d["not_enough_data"] == []
    assert evaluate_mod._decision(_inference(), "sidak", 0.001, None, nulls)["attainable"]
    why = evaluate_mod._analytic_unavailable(_inference(reason="degenerate_lrv"), "sidak", None)
    assert why is not None and "degenerate_lrv" in why


def test_dsr_never_changes_attainable():
    from quant_lab.stats.sharpe import DSRResult

    nulls = evaluate_mod.NullsBlock(_leg(p=0.005), None)
    for why in ("too_few_observations", "degenerate_moments"):
        dsr = DSRResult(math.nan, math.nan, math.nan, False, "dsr", 3.0, False, why)
        d = evaluate_mod._decision(_inference(n=300), "sidak", 0.01, dsr, nulls)
        assert d["attainable"] and why not in d["not_enough_data"] and d["not_enough_data"] == []
        assert "analytic_leg_unavailable" not in d["disclosures"] and d["dsr"] is None
        assert evaluate_mod._analytic_unavailable(_inference(), "sidak", 0.01) is None


def test_a_null_whose_p_floor_is_above_the_level_is_not_attainable():
    from quant_lab.backtest.instruments import Disclosure

    leg = _leg(disclosures=(Disclosure("null_p_floor_above_level", "x"),))
    d = evaluate_mod._decision(_inference(), "sidak", 0.001, None, evaluate_mod.NullsBlock(leg, None))
    assert not d["attainable"] and d["not_enough_data"] == ["null_p_floor_above_level"]


def test_a_missing_observed_t_from_zero_variance_has_its_own_reason():
    leg = _leg(status="not_enough_data", observed=math.nan, p=math.nan, n_used=0)
    r = _inference(reason="zero_variance", t=math.nan)
    d = evaluate_mod._decision(r, "sidak", None, None, evaluate_mod.NullsBlock(leg, None))
    assert d["not_enough_data"] == ["zero_variance"] and not d["attainable"]
    short = _inference(n=5, reason="not_enough_data", t=math.nan)
    d = evaluate_mod._decision(short, "sidak", None, None, evaluate_mod.NullsBlock(leg, None))
    assert d["not_enough_data"] == ["too_few_observations"]


@pytest.mark.slow
def test_a_run_dir_checkpoint_with_another_observed_is_discarded_not_fatal(tmp_path, world, cat):
    """A head equal but for ``observed`` passes the stale check and fails the checkpoint's own: it is moved
    aside and the leg reruns, so the run completes."""
    out = tmp_path / "run"
    sh = _sheet(world, evaluation={"nulls": {"draws": 20}})
    run_backtest(sh, cat, options=RunOptions(out_dir=out))
    ck = out / "nulls" / "relabel.jsonl"
    lines = ck.read_text().splitlines()
    head = json.loads(lines[0])
    head["observed"] = float(head["observed"]) + 1.0
    edited = "\n".join([json.dumps(head, sort_keys=True), *lines[1:]]) + "\n"
    ck.write_text(edited)
    res = run_backtest(sh, cat, options=RunOptions(out_dir=out))
    assert res.evaluation.nulls.main.status == "done"
    assert (out / "nulls" / "relabel.stale.jsonl").read_text() == edited
    msg = {d["code"]: d["message"] for d in _result_json(out)["disclosures"]}["null_checkpoint_discarded"]
    assert "belongs to" in msg  # the checkpoint's own refusal is named
    assert str(tmp_path) not in msg
    assert jobs.read_status(out)["state"] == "completed"


def test_a_baseline_note_names_no_path(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise QuantLabError("bad_option", f"cannot read {tmp_path / 'secret' / 'file.parquet'}")

    monkeypatch.setattr(evaluate_mod, "_registered", boom)
    reg, note = evaluate_mod._try_registered(None, None, None)
    assert reg is None and str(tmp_path) not in note and "<path>" in note


def _blas_threads() -> set[int]:
    from threadpoolctl import threadpool_info

    return {i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"}


def test_runs_reruns_and_serial_null_draws_hold_one_blas_thread(monkeypatch, world, cat):
    """Compared exactly with each other, the real run, the look-ahead reruns and the serial null draws all run
    on one BLAS thread, whatever the caller's limit."""
    from threadpoolctl import threadpool_limits

    from quant_lab.backtest import lookahead as lookahead_mod
    from quant_lab.backtest import nulls as nulls_mod

    seen: dict[str, set[int]] = {}

    def spy(mod, name):
        orig = getattr(mod, name)

        def wrapped(*a, **k):
            seen.setdefault(name, set()).update(_blas_threads())
            return orig(*a, **k)

        monkeypatch.setattr(mod, name, wrapped)

    spy(engine_mod, "_run")
    spy(nulls_mod, "_draw_chunk")
    spy(lookahead_mod, "_cut_failures")
    sh = _sheet(world, evaluation={"nulls": {"draws": 20}})
    with threadpool_limits(2):
        assert _blas_threads() == {2}
        real = run_backtest(sh, cat, options=RunOptions(lookahead=False))
        nulls_mod.run_null(sh, cat, real, kind="relabel", draws=2)
        lookahead_mod.lookahead_test(sh, cat, real, k=1)
        assert _blas_threads() == {2}  # the caller's limit is given back
    assert set(seen) == {"_run", "_draw_chunk", "_cut_failures"}
    assert all(v == {1} for v in seen.values()), seen


# --- bankruptcy: metrics, the decision -----------------------------------------------------------------------


def _crash_returns_up_to_30() -> np.ndarray:
    from backtest_world import levered_crash_world

    eq = levered_crash_world(on_bankrupt="continue").run().equity
    r = eq["attribution_return"].to_numpy(dtype=float)[:31].copy()
    r[30] = -1.0  # the fall to zero
    return r


def test_metrics_up_to_bankruptcy():  # pinned on the crash fixture: the result's and the baselines' metrics
    from backtest_world import levered_crash_world

    r = levered_crash_world().run()
    evaluate_mod = importlib.import_module("quant_lab.backtest.evaluate")
    vol = np.std(_crash_returns_up_to_30(), ddof=1) * math.sqrt(252)
    for m in (dict(r.result.metrics), evaluate_mod._run_metrics(r)):
        assert m["sessions"] == 31 and m["max_drawdown"] == -1.0 and m["cagr"] is None and m["calmar"] is None
        assert m["volatility"] == pytest.approx(vol, rel=1e-12)
    full = levered_crash_world(on_bankrupt="continue").run()
    t_before = [dl for dl in r.decision_lines if dl["decision"] <= 30]
    assert (
        len(t_before) == 31
        and evaluate_mod._run_metrics(r)["turnover_per_decision"]
        != evaluate_mod._run_metrics(full)["turnover_per_decision"]
    )  # the decisions after the bankruptcy session leave the turnover


def test_metrics_continue_keep_every_session():
    from backtest_world import levered_crash_world

    m = levered_crash_world(on_bankrupt="continue").run().result.metrics
    m = m.model_dump() if hasattr(m, "model_dump") else m
    assert m["sessions"] == 60


def test_bankrupt_is_its_own_reason_not_not_enough_data():
    from backtest_world import levered_crash_world

    w = levered_crash_world()
    d = w.run().evaluation.decision
    assert d["degraded_reasons"] == ["bankrupt"] and "bankrupt" not in d["not_enough_data"]
    assert d["attainable"] is False
    assert d["bankrupt"] == {"session": w.sessions[30].isoformat(), "mode": "stop",
                             "raw_final_attribution": pytest.approx(d["bankrupt"]["raw_final_attribution"])}  # fmt: skip
    assert d["bankrupt"]["raw_final_attribution"] < 0 and d["ruin"] is None


def test_continue_is_flagged_bankrupt():
    from backtest_world import levered_crash_world

    ev = levered_crash_world(on_bankrupt="continue").run().evaluation
    assert ev.decision["degraded_reasons"] == ["bankrupt"] and ev.decision["bankrupt"]["mode"] == "continue"
    assert ev.degraded and ev.to_dict()["degraded"] is True


def test_bankrupt_too_early_lists_both_reasons():
    from backtest_world import levered_crash_world

    d = levered_crash_world(crash_row=5).run().evaluation.decision
    assert d["degraded_reasons"] == ["too_few_observations", "bankrupt"]
    assert d["not_enough_data"] == ["too_few_observations"]


def test_never_bankrupt_is_not_degraded():
    from backtest_world import levered_crash_world

    ev = levered_crash_world(crash_row=None).run().evaluation
    assert ev.decision["degraded_reasons"] == [] and ev.decision["bankrupt"] is None and not ev.degraded


def test_ruin_flag_is_not_degraded():
    from backtest_world import levered_crash_world

    w = levered_crash_world(gross=1.0, crash=-0.95, ruin_level=0.9)
    d = w.run().evaluation.decision
    assert d["ruin"] == {"session": w.sessions[30].isoformat(), "drawdown": pytest.approx(d["ruin"]["drawdown"]),
                         "level": 0.9}  # fmt: skip
    assert d["ruin"]["drawdown"] < -0.9 and d["degraded_reasons"] == [] and d["bankrupt"] is None


def test_result_carries_the_bankrupt_decision():
    from backtest_world import levered_crash_world

    res = levered_crash_world().run().result
    assert res.decision["degraded_reasons"] == ["bankrupt"] and res.decision["bankrupt"]["mode"] == "stop"


# --- after a bankruptcy: the result's other blocks, the cash legs, the turnover, attainability ----------------


def test_result_blocks_after_bankruptcy_read_the_session_up_to_b():
    from backtest_world import levered_crash_world

    stop, cont = levered_crash_world().run(), levered_crash_world(on_bankrupt="continue").run()
    rs, rc = stop.result, cont.result
    # the gaps are on the raw attribution curve: the floor is not a correction
    assert rs.curves.gap == rc.curves.gap and abs(rs.curves.gap.final) < 1e-9
    assert rs.curves.first_release_gap == rc.curves.first_release_gap  # was +0.2115 against the floored curve
    assert rs.curves.first_release_gap.final == pytest.approx(-0.0013446805738142054, rel=1e-9)
    assert rs.curves.attribution_final == 0.0 and rs.curves.booking_final == rc.curves.booking_final
    assert rs.inference.excess_return.n == 31 and rc.inference.excess_return.n == 60
    count = {d.code: d.count for d in rs.disclosures}["equity_not_positive"]
    assert count == {d.code: d.count for d in rc.disclosures}["equity_not_positive"] == 30  # raw rows


def test_card_split_after_bankruptcy_reads_the_sessions_up_to_b(monkeypatch):
    from backtest_world import levered_crash_world
    from quant_lab.backtest import result as result_mod

    w = levered_crash_world()
    monkeypatch.setattr(
        result_mod, "_card_cutoff", lambda mdl, catalog: (w.sessions[10], "model_training_cutoff", None)
    )
    split = w.run().result.card_split
    assert (split.before.n, split.after.n) == (11, 20)


def test_cash_legs_and_turnover_stop_at_the_bankruptcy_session():
    from backtest_world import close_at, levered_crash_world

    stop, cont = levered_crash_world().run(), levered_crash_world(on_bankrupt="continue").run()
    cut = close_at(stop.bankruptcy.session)
    n = sum(1 for d in stop.decisions if d.at < cut)  # the decision at b's close trades after the bankruptcy
    assert n == 30
    financing = sum(rec.cash_legs["financing"] for rec in cont.intervals[:n])
    turnover = [x.turnover for x in cont.journal[:n]]
    evaluate_mod = importlib.import_module("quant_lab.backtest.evaluate")
    for m in (dict(stop.result.metrics), evaluate_mod._run_metrics(stop)):
        assert m["financing"] == pytest.approx(-financing, rel=1e-12) and m["financing"] > 0
        assert m["turnover_per_decision"] == pytest.approx(np.mean(turnover) / 2, rel=1e-12)
    assert dict(cont.result.metrics)["financing"] > dict(stop.result.metrics)["financing"]


@pytest.mark.parametrize("mode", ["stop", "continue"])
def test_a_bankruptcy_alone_makes_the_rule_unattainable(mode):
    """Everything else passes (a done leg with null p 0.01, a corrected p, a hypothesis): the bankruptcy alone
    flips attainable. The worst-value rule for null draws relies on this."""
    from types import SimpleNamespace

    from quant_lab.backtest.ruin import Bankruptcy

    nulls = evaluate_mod.NullsBlock(_leg(), None)
    clean = SimpleNamespace(bankruptcy=None, ruin=None, ledger={"recorded": True})
    assert evaluate_mod._decision(_inference(), "sidak", 0.001, None, nulls, clean)["attainable"]
    bk = Bankruptcy(30, date(2024, 2, 14), mode, -0.2, -0.3)
    d = evaluate_mod._decision(
        _inference(),
        "sidak",
        0.001,
        None,
        nulls,
        SimpleNamespace(bankruptcy=bk, ruin=None, ledger={"recorded": True}),
    )
    assert not d["attainable"] and d["degraded_reasons"] == ["bankrupt"] and d["not_enough_data"] == []
    assert d["bankrupt"]["mode"] == mode


def test_ruin_text_when_the_fall_exceeds_the_peak():
    from backtest_world import levered_crash_world

    r = levered_crash_world(ruin_level=0.5).run()
    assert r.ruin.drawdown < -1.0
    msg = {d.code: d for d in r.disclosures}["ruin_level_reached"].message
    assert "more than its running peak" in msg and "%" not in msg.split("(")[0]


@pytest.mark.parametrize(
    ("n_independent", "draws", "too_few_finite", "reason"),
    [
        (25, 100, False, "independent_shifts_below_min"),  # 25 shifts against min_independent 30
        (31, 25, False, "independent_shifts_below_min"),  # enough shifts, 25 offsets
        (31, 100, True, "finite_shifts_below_min"),  # enough offsets, 25 with a finite t
    ],
)
def test_time_shift_reasons_read_the_legs_min_independent(n_independent, draws, too_few_finite, reason):
    """The decision names a time shift short of its own min_independent (here 30, not the default 20), whatever
    the default: 25 shifts or offsets are enough for 20 and too few here."""
    from quant_lab.backtest.instruments import Disclosure

    disc = (Disclosure("shift_too_few_finite", "x", 25),) if too_few_finite else ()
    leg = _leg(kind="time_shift", status="not_enough_data", p=math.nan, n_used=25 if too_few_finite else 0,
               draws=draws, n_independent=n_independent, mc_se=None, disclosures=disc,
               details={"min_independent": 30})  # fmt: skip
    d = evaluate_mod._decision(_inference(), "sidak", 0.001, None, evaluate_mod.NullsBlock(leg, None))
    assert d["not_enough_data"] == [reason] and not d["attainable"]


def test_time_shift_below_20_finite_offsets_is_the_p_floor():  # min_independent 10, 15 offsets with a t: done
    leg = _leg(kind="time_shift", status="done", n_used=15, draws=15, n_independent=12, mc_se=None,
               details={"min_independent": 10})  # fmt: skip
    d = evaluate_mod._decision(_inference(), "sidak", 0.001, None, evaluate_mod.NullsBlock(leg, None))
    assert d["not_enough_data"] == ["null_draws_below_20"]


def test_zero_exposure_is_cash_even_with_cash_below_zero(world, cat):
    sh = _timing(world, ew={"exposure": "declared", "cash_below": 0.0})
    b = _baseline(evaluate(sh, cat, run_backtest(sh, cat)), "equal_weight")
    assert b.sheet_hash is None and b.note == "held at cash: net exposure 0"


# --- comparisons side by side, low beta, timing by the realised exposure -----------------------------------------


def test_comparisons_in_order_with_no_benchmark(s, cat, real):
    e = evaluate(s, cat, real)
    c = e.comparisons
    assert list(c) == list(evaluate_mod.COMPARISONS) == ["cash", "equal_weight", "benchmark", "alpha"]
    assert c["benchmark"]["reason"] == c["alpha"]["reason"] == "no_benchmark"
    assert c["benchmark"]["t"] is None and c["alpha"]["estimate"] is None
    # beat cash is the net excess return, uncorrected, in the hypothesis' direction against 0
    assert c["cash"]["t"] == pytest.approx(e.registered.t, rel=1e-12) and c["cash"]["n"] == e.registered.n
    assert c["cash"]["p_one_sided"] == pytest.approx(e.registered.p_one_sided, rel=1e-12)
    # a dollar-neutral book's matched equal-weight book is held at cash: the same figures as cash
    assert {k: c["equal_weight"][k] for k in ("estimate", "t", "p_one_sided", "n")} == {
        k: c["cash"][k] for k in ("estimate", "t", "p_one_sided", "n")
    }
    assert c["equal_weight"]["note"].startswith("held at cash")
    assert json.loads(json.dumps(e.to_dict()["comparisons"])) == e.to_dict()["comparisons"]


def test_comparisons_with_a_benchmark(world, cat):
    sh = _sheet(world, hypothesis={"quantity": "alpha", "benchmark": BENCH, "direction": "greater"})
    e = evaluate(sh, cat, run_backtest(sh, cat))
    c = e.comparisons
    assert all(c[k]["reason"] is None for k in evaluate_mod.COMPARISONS)
    assert c["alpha"]["estimate"] == pytest.approx(e.registered.estimate, rel=1e-12)
    assert c["alpha"]["method"] == "dimson_ewc" and c["benchmark"]["method"] == "ewc_mean"
    assert c["benchmark"]["n"] > 20 and math.isfinite(c["benchmark"]["t"])


def test_comparisons_use_zero_and_the_hypothesis_direction(world, cat):
    sh = _sheet(world, hypothesis={"quantity": "excess_return", "direction": "less", "threshold": 0.001})
    e = evaluate(sh, cat, run_backtest(sh, cat))
    c = e.comparisons["cash"]
    assert c["direction"] == "less" and c["threshold"] == 0.0
    assert c["estimate"] == pytest.approx(e.registered.estimate, rel=1e-12)
    assert c["t"] != pytest.approx(
        e.registered.t
    )  # the registered t is on the threshold, the comparison on 0
    two = _sheet(world, hypothesis={"quantity": "excess_return", "direction": "two_sided"})
    assert evaluate(two, cat, run_backtest(two, cat)).comparisons["cash"]["direction"] == "greater"


def test_the_equal_weight_comparison_is_the_net_legs_matched_book(monkeypatch):
    from backtest_world import index_book_world

    w = index_book_world(gross=2.0, years=3, drift_annual=0.08, n_names=6, idio_annual=0.1)
    calls = []
    orig = evaluate_mod.equal_weight_run
    monkeypatch.setattr(evaluate_mod, "equal_weight_run", lambda *a, **k: calls.append(a[3]) or orig(*a, **k))
    e = w.evaluate()
    c = e.comparisons["equal_weight"]
    assert e.net_leg.against == "equal_weight" and len(calls) == 1  # one matched book for both
    assert c["t"] == pytest.approx(e.net_leg.judged.t, rel=1e-12) and c["exposure"] == e.net_leg.exposure
    assert c["n"] == e.net_leg.judged.n and c["reason"] is None


def test_low_beta_disclosed_for_market_neutral(world, cat):
    sh = _sheet(world, hypothesis={"quantity": "alpha", "benchmark": BENCH, "direction": "greater"})
    e = evaluate(sh, cat, run_backtest(sh, cat))
    assert abs(e.risk["beta_dimson"]) < evaluate_mod.BENCHMARK_LOW_BETA == 0.2
    d = {x.code: x for x in e.disclosures}["benchmark_explains_little"]
    assert "0.2" in d.message
    assert "benchmark_explains_little" not in {x.code for x in evaluate(_sheet(world), cat,
                                                                        run_backtest(_sheet(world), cat)).disclosures}  # fmt: skip


def test_a_book_on_the_market_is_not_low_beta():
    from backtest_world import index_book_world

    w = index_book_world(gross=1.0, years=2, drift_annual=0.08, n_names=3)
    e = w.evaluate(hypothesis={"quantity": "alpha", "benchmark": {"instrument": "idx", "entity": "SPX"},
                               "direction": "greater"})  # fmt: skip
    assert e.risk["beta_dimson"] == pytest.approx(1.0, abs=0.1)
    assert "benchmark_explains_little" not in {x.code for x in e.disclosures}


def _balanced_threshold(world, cat, names=NAMES):
    """A threshold rule on fixed scores, half the names above 0 and half below at every decision: both legs are
    never empty and the net exposure stays at 0."""
    from quant_lab.backtest import Prediction

    sh = _sheet(world, names, portfolio={"threshold": {"long_above": 0.0, "short_below": 0.0}},
                signal={"model": {"name": "constant", "version": "1", "params": {}}},
                evaluation={"nulls": {"draws": 20, "kind": "relabel"}})  # fmt: skip
    first = run_backtest(sh, cat, options=RunOptions(ledger=False, statistic=False))
    half = len(names) // 2
    replay = {dl["decision"]: Prediction({e: (1.0 if i < half else -1.0) for i, e in enumerate(names)})
              for dl in first.decision_lines}  # fmt: skip
    return sh, run_backtest(sh, cat, options=RunOptions(replay=replay, prepared=first.prepared, ledger=False))


def test_threshold_rule_whose_legs_never_empty_is_not_flagged(world, cat):
    sh, real = _balanced_threshold(world, cat)
    e = evaluate(sh, cat, real)
    assert e.exposure["sd_decision"] == pytest.approx(0.0, abs=1e-12)
    assert e.nulls.main.kind == "relabel" and "timing_not_tested" not in {
        x.code for x in e.nulls.main.disclosures
    }


def test_threshold_rule_that_empties_a_leg_is_flagged(monkeypatch, world, cat):
    seen = []
    orig = evaluate_mod.run_null
    monkeypatch.setattr(evaluate_mod, "run_null", lambda *a, **k: seen.append(k) or orig(*a, **k))
    sh = _sheet(world, NAMES[:4], portfolio={"threshold": {"long_above": 0.0, "short_below": 0.0}},
                evaluation={"nulls": {"draws": 20, "kind": "relabel"}})  # fmt: skip
    e = evaluate(sh, cat, run_backtest(sh, cat))
    sd = e.exposure["sd_decision"]
    assert sd > 0.1 and seen[-1]["exposure_sd"] == sd
    d = {x.code: x for x in e.nulls.main.disclosures}["timing_not_tested"]
    assert f"{sd:.2g}" in d.message and "0.1" in d.message


# --- the null run-time estimate (opt-in) and the annualised minimum detectable effect ------------------------------

nulls_mod = importlib.import_module("quant_lab.backtest.nulls")


def test_estimate_scales_one_timed_draw(monkeypatch, s, cat, real):
    from quant_lab.backtest.validate import PROPOSED_NULL_DRAWS

    monkeypatch.setattr(nulls_mod, "time_one_draw", lambda *a, **k: 3.0)
    e = evaluate(s, cat, real, workers=4, null_estimate=True).null_estimate
    assert PROPOSED_NULL_DRAWS == 200
    assert (e["kind"], e["status"], e["draws"], e["workers"], e["seconds_per_draw"], e["seconds"]) == (
        "relabel", "timed", 200, 4, 3.0, 150.0)  # fmt: skip
    assert e["reason"] is None and e["random_text"] is None  # momentum reads no text


@pytest.mark.slow
def test_estimate_is_opt_in_and_skipped_with_draws(monkeypatch, s, cat, real):
    calls = []
    monkeypatch.setattr(nulls_mod, "time_one_draw", lambda *a, **k: calls.append(1) or 1.0)
    assert evaluate(s, cat, real).null_estimate is None and calls == []
    s20 = _nulls(s, draws=20)
    r20 = run_backtest(s20, cat)
    assert evaluate(s20, cat, r20, null_estimate=True).null_estimate is None and calls == []


def test_one_real_draw_is_timed_and_nothing_is_written(tmp_path, s, cat, real):
    before = sorted(tmp_path.rglob("*"))
    secs = nulls_mod.time_one_draw(s, cat, real, "relabel")
    assert isinstance(secs, float) and 0.0 < secs < 60.0 and sorted(tmp_path.rglob("*")) == before


def test_estimate_of_a_refused_leg(world, cat):
    sh = _sheet(world, ("E00",), portfolio={"score": {}}, evaluation={"nulls": {"kind": "relabel"}})
    e = evaluate(sh, cat, run_backtest(sh, cat), null_estimate=True).null_estimate
    assert (e["kind"], e["status"], e["seconds"], e["seconds_per_draw"]) == ("relabel", "refused", None, None)
    assert "one entity" in e["reason"]


def test_estimate_of_a_time_shift_short_of_data(world, cat):
    sh = _sheet(world, NAMES[:4])  # 52 weekly decisions: too few independent shifts
    e = evaluate(sh, cat, run_backtest(sh, cat), null_estimate=True).null_estimate
    assert (e["kind"], e["status"], e["seconds"]) == ("time_shift", "not_enough_data", None)
    assert e["reason"] == "independent_shifts_below_min"


def test_time_shift_estimate_counts_offsets(monkeypatch):
    w = one_entity_world(15)
    monkeypatch.setattr(nulls_mod, "time_one_draw", lambda *a, **k: 0.5)
    e = evaluate(w.sheet, w.catalog, w.real(), null_estimate=True).null_estimate
    plan = nulls_mod.time_shift_plan(w.sheet)
    assert e["kind"] == "time_shift" and e["status"] == "timed" and e["draws"] == plan.offsets_used
    assert e["seconds"] == pytest.approx(0.5 * plan.offsets_used)


@pytest.mark.slow
def test_estimate_never_in_the_result(s, cat):
    r = run_backtest(s, cat, options=RunOptions(null_estimate=True))
    assert r.evaluation.null_estimate is not None and r.evaluation.null_estimate["status"] == "timed"
    assert "null_estimate" not in r.evaluation.to_dict()
    assert "null_estimate" not in json.dumps(r.result.model_dump(mode="json"))
    assert run_backtest(s, cat).evaluation.null_estimate is None  # off by default


def test_plain_texts_cover_every_kind():
    t = nulls_mod.NULL_PLAIN_TEXT
    assert set(t) == {"relabel", "time_shift", "random_text"} == set(nulls_mod.NULL_KINDS)
    assert "every allowed offset" in t["time_shift"] and "max_offsets" in t["time_shift"]
    assert "at random" in t["relabel"] and "random words" in t["random_text"]
    assert all("small p" in x for x in t.values())


def test_mde_annualised(s, cat, real):
    m = evaluate(s, cat, real).mde["excess_return"]
    assert m["method"] == "t" and m["annualised"] == pytest.approx(m["value"] * 252, rel=1e-12)
    f = m["dsr_form"]
    assert f["sharpe_annualised"] == pytest.approx(f["sharpe"] * math.sqrt(252), rel=1e-12)
    assert f["annualised"] == pytest.approx(f["value"] * 252, rel=1e-12)


def test_mde_annualised_on_the_t_form_and_not_for_a_rank_ic(world, cat):
    sh = _sheet(world, hypothesis={"quantity": "excess_return", "direction": "two_sided"})
    m = evaluate(sh, cat, run_backtest(sh, cat)).mde["excess_return"]
    assert m["method"] == "t" and m["annualised"] == pytest.approx(m["value"] * 252, rel=1e-12)
    ic = _sheet(world, hypothesis={"quantity": "signal_link", "direction": "greater"})
    mi = evaluate(ic, cat, run_backtest(ic, cat)).mde["signal_link"]
    assert mi["annualised"] is None and mi["annualised_reason"] == "not a return"


def test_a_missing_observed_t_from_a_series_hole_keeps_its_reason():
    leg = _leg(status="not_enough_data", observed=math.nan, p=math.nan, n_used=0)
    r = _inference(reason="series_hole", t=math.nan)
    d = evaluate_mod._decision(r, "sidak", None, None, evaluate_mod.NullsBlock(leg, None))
    assert d["not_enough_data"] == ["series_hole"] and not d["attainable"]


def test_old_result_with_dsr_correction_loads():
    from pathlib import Path

    from quant_lab.backtest import load_strategy_result

    f = Path(__file__).resolve().parents[1] / "fixtures" / "run_7beb545" / "result.json"
    r = load_strategy_result(f)
    assert r.decision["correction"] == "dsr" and r.search["correction"] == "dsr"
    assert r.mde["excess_return"]["method"] == "dsr" and "dsr_form" not in r.mde["excess_return"]


def test_sidak_passing_where_the_dsr_does_not_is_disclosed():
    from quant_lab.stats.sharpe import DSRResult

    def dsr(x):
        return DSRResult(x, 0.0, 0.01, False, "psr", 1.0, False, None)

    d = evaluate_mod._route_disagreement(0.01, dsr(0.90))
    assert d.code == "sidak_passes_dsr_does_not" and "0.1" in d.message and "Šidák" in d.message
    assert "hurdle" not in d.message  # one trial: no search to raise it
    many = evaluate_mod._route_disagreement(0.01, DSRResult(0.90, 0.1, 0.01, False, "dsr", 3.0, False, None))
    assert "variance of the trials' Sharpe ratios" in many.message
    assert evaluate_mod._route_disagreement(0.01, dsr(0.97)) is None  # both pass
    assert evaluate_mod._route_disagreement(0.20, dsr(0.90)) is None  # neither: nothing to flag
    assert evaluate_mod._route_disagreement(0.01, None) is None
    assert evaluate_mod._route_disagreement(0.01, dsr(math.nan)) is None


# --- the ledger, the family and renamed variants ---------------------------------------------------------------


def _ratio_game(tmp_path, ledger_variants: int, family_variants: int, *, renamed_seed=None):
    """A real run in family ``game`` after ``family_variants - 1`` noise variants of its family and the rest of
    ``ledger_variants`` in other families; with ``renamed_seed``, a variant of that seed recorded in family ``old``
    first (the same variant hash)."""
    from ledger_game import game_sheet, game_world, noise, record_noise

    w = game_world()
    led = tmp_path / "ledger"
    book = SearchLedger(led)
    if renamed_seed is not None:
        record_noise(book, game_sheet(w, renamed_seed, family="old"), noise(7))
    for k in range(family_variants - 1):
        record_noise(book, game_sheet(w, 100 + k), noise(k))
    others = ledger_variants - family_variants - (renamed_seed is not None)
    for k in range(others):
        other = {"model": {"name": "momentum", "version": "1", "params": {"lookback": 30 + k, "skip": 0}}}
        record_noise(book, game_sheet(w, 0, family=f"other{k % 3}", signal=other), noise(300 + k))
    s = game_sheet(w, 0)
    return run_backtest(s, w.catalog(), options=RunOptions(ledger=led)).evaluation


def _codes(e):
    return {d.code: d for d in e.disclosures}


@pytest.mark.parametrize(
    ("ledger", "family", "fires"), [(5, 1, True), (4, 1, False), (16, 4, False), (100, 20, True)]
)
def test_family_small_ledger_large_at_the_ratio(tmp_path, ledger, family, fires):
    e = _ratio_game(tmp_path, ledger, family)
    assert (e.search.counts.ledger_variants, e.search.counts.family_variants) == (ledger, family)
    assert ("family_small_ledger_large" in _codes(e)) is fires
    assert (e.search.ledger_wide is not None) is fires
    if fires:
        lw = e.search.ledger_wide
        assert lw["corrected_p"] == sidak(e.registered.p_one_sided, lw["n_eff"])
        assert lw["n_eff"] > e.search.n_eff and lw["corrected_p"] >= e.decision["analytic_p_corrected"]
        assert e.to_dict()["search"]["ledger_wide"] == lw


def test_a_renamed_variant_is_disclosed_with_the_whole_ledger(tmp_path):
    e = _ratio_game(tmp_path, 6, 1, renamed_seed=0)  # the run's own variant first recorded in family "old"
    c = _codes(e)
    assert "family_small_ledger_large" in c and "old" in c["variant_in_other_family"].message
    assert c["variant_in_other_family"].count == 1
    assert not set(c) & set(e.decision["disclosures"]) - {"nulls_not_run"}  # disclosed, nothing is blocked


def test_a_new_variant_in_a_new_family_is_not_a_rename(tmp_path):
    assert "variant_in_other_family" not in _codes(_ratio_game(tmp_path, 6, 1))


def test_a_seed_twin_in_another_family_is_flagged(tmp_path):
    e = _ratio_game(tmp_path, 6, 1, renamed_seed=9)  # another seed of the run's sheet, in family "old"
    c = _codes(e)
    assert "variant_in_other_family" not in c and "old" in c["seed_twin_in_other_family"].message


def test_the_environment_ledger_discloses_its_age_and_size(monkeypatch, tmp_path, s, cat):
    monkeypatch.setenv("QUANT_LAB_LEDGER", str(tmp_path / "x"))
    run_backtest(s, cat)
    e = run_backtest(s, cat).evaluation
    m = _codes(e)["ledger_not_default"].message
    assert "QUANT_LAB_LEDGER" in m and "2 runs" in m and "1 variant" in m and "first entry" in m


def test_an_option_ledger_names_the_option(tmp_path, s, cat):
    e = run_backtest(s, cat, options=RunOptions(ledger=tmp_path / "own")).evaluation
    m = _codes(e)["ledger_not_default"].message
    assert "RunOptions.ledger" in m and "1 run" in m
    assert "private_ledger" not in _codes(e)


def test_the_home_ledger_discloses_nothing(monkeypatch, tmp_path, s, cat):
    monkeypatch.delenv("QUANT_LAB_LEDGER")
    monkeypatch.setenv("HOME", str(tmp_path))
    e = run_backtest(s, cat).evaluation
    assert "ledger_not_default" not in _codes(e) and e.search.counts is not None


def test_a_rename_alone_gives_the_whole_ledger_count(tmp_path):
    e = _ratio_game(tmp_path, 2, 1, renamed_seed=0)  # 2 variants in all: below the ratio
    c = _codes(e)
    assert "variant_in_other_family" in c and "family_small_ledger_large" not in c
    assert e.search.ledger_wide is not None and e.search.ledger_wide["n_eff"] >= e.search.n_eff


# --- the inputs of the conclusion the result does not store elsewhere ---------------------------------------------


def test_gain_inputs_on_the_registered_leg(s, cat, real):
    from quant_lab.backtest.inference import metrics_cut

    e = evaluate(s, cat, real)
    assert e.decision["analytic_leg"] == "registered"
    v = np.asarray(real.statistic.values, dtype=float)
    v = v[np.isfinite(v)]
    assert e.gain_inputs["volatility_annual"] == pytest.approx(np.std(v, ddof=1) * math.sqrt(252), rel=1e-12)
    eq, _ = metrics_cut(real)
    r = eq["attribution_return"].to_numpy(dtype=float)
    assert e.gain_inputs["net_mean_annual"] == pytest.approx(np.mean(r[np.isfinite(r)]) * 252, rel=1e-12)
    c = eq["cash_return"].to_numpy(dtype=float)
    assert e.gain_inputs["reference_compounded"] == pytest.approx(_compounded(c), abs=1e-15)  # cash
    assert "gain_inputs" not in e.to_dict()


def _compounded(r) -> float:
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    return float(np.prod(1.0 + r) ** (252 / r.size) - 1.0)


def test_gain_inputs_on_the_net_leg():
    from backtest_world import index_book_world

    w = index_book_world(gross=1.0, years=2, drift_annual=0.08, selection_annual=0.05, n_names=6,
                         idio_annual=0.1)  # fmt: skip
    s = w.sheet()
    real = w.real(s, ledger=None)
    e = evaluate(s, w.catalog(), real)
    assert e.decision["analytic_leg"] == "net_leg"
    nl = e.net_leg
    ew = evaluate_mod.equal_weight_run(s, w.catalog(), real, nl.exposure)
    js = evaluate_mod.judged_series(s, real, against="equal_weight", exposure=nl.exposure, ew_matched=ew)
    assert nl.judged_sd == pytest.approx(np.std(js.values, ddof=1), rel=1e-12)
    assert e.gain_inputs["volatility_annual"] == pytest.approx(nl.judged_sd * math.sqrt(252), rel=1e-12)
    from quant_lab.backtest.inference import metrics_cut

    eq, _ = metrics_cut(real)
    b = ew.equity.set_index("session")["attribution_return"]
    ref = b.reindex(list(eq["session"])).to_numpy(dtype=float)
    assert e.gain_inputs["reference_compounded"] == pytest.approx(
        _compounded(ref), rel=1e-12
    )  # the matched book
    assert e.gain_inputs["reference_compounded"] != 0.0
    assert "judged_sd" not in nl.to_dict()


def test_gain_inputs_without_a_return_series():
    from backtest_world import index_book_world

    w = index_book_world(gross=1.0, years=1, drift_annual=0.08, selection_annual=0.05, n_names=6,
                         idio_annual=0.1)  # fmt: skip
    s = w.sheet(hypothesis={"quantity": "signal_link", "direction": "greater"})
    e = evaluate(s, w.catalog(), w.real(s, ledger=None))
    assert e.gain_inputs["volatility_annual"] is None  # a rank correlation moves no money
    assert e.gain_inputs["net_mean_annual"] is not None


@pytest.mark.slow
@pytest.mark.parametrize("net_alpha", [False, True])
def test_alpha_has_no_compounded_reference(tmp_path, net_alpha):
    """The benchmark at a beta of one is not alpha's reference: the gain line follows the tested alpha."""
    from backtest_world import index_book_world
    from conclusion_world import run

    bench = {"instrument": "idx", "entity": "SPX"}
    w = index_book_world(gross=0.5 if net_alpha else 0.3, years=3, drift_annual=0.15, selection_annual=0.04,
                         n_names=6, idio_annual=0.03, vol_annual=0.10, seed=1, n_long=3)  # fmt: skip
    if net_alpha:
        s = w.sheet(hypothesis={"quantity": "excess_return", "direction": "greater", "benchmark": bench},
                    evaluation={"net_leg": {"against": "alpha"}})  # fmt: skip
    else:
        s = w.sheet(hypothesis={"quantity": "alpha", "benchmark": bench, "direction": "greater"})
    r = run(w, s, ledger=tmp_path / "l").result
    g = r.conclusion["gain"]
    assert g["reference_compounded"] is None and g["vs_reference_compounded"] is None
    assert g["vs_reference_annual"] > 0 and g["gains"] == "yes" and "swing" not in g["text"]


def test_compounded_reference_needs_every_session():
    import importlib

    ev_mod = importlib.import_module("quant_lab.backtest.evaluate")
    full = np.full(504, 0.0005)
    holed = full.copy()
    holed[:252] = np.nan
    assert ev_mod._compounded(full) is not None
    assert ev_mod._compounded(holed, expected=504) is None
