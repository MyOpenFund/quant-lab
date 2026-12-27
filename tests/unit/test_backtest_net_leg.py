"""The net leg of long-biased books: the judged series against the exposure-matched equal-weight book, the
benchmark scaled to the book's exposure, or the registered alpha; its inference and its degenerate cases."""

from __future__ import annotations

import importlib
from datetime import date

import numpy as np
import pytest

from backtest_world import IndexBookWorld, index_book_world, levered_crash_world
from quant_lab.backtest import parse_sheet
from quant_lab.backtest.inference import registered_inference, statistic_series
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.stats import sidak, sidak_level

ev = importlib.import_module("quant_lab.backtest.evaluate")
CAL = TradingCalendar("XNYS")
EXCESS = {"quantity": "excess_return", "direction": "greater"}
SPX = {"instrument": "idx", "entity": "SPX"}


def codes(xs) -> set[str]:
    return {x.code for x in xs}


def _matched(w, s, real, nu=None):
    nu = ev.target_exposure(real) if nu is None else nu
    return nu, ev.equal_weight_run(s, w.catalog(), real, nu)


def _js(s, real, w, against="equal_weight", nu=None):
    nu, m = _matched(w, s, real, nu)
    return ev.judged_series(s, real, against=against, exposure=nu, ew_matched=m, benchmark=None)


# --- the judged inference ----------------------------------------------------------------------------------


def _fake(values, threshold=0.0):
    s = index_book_world(gross=1.0, years=1, drift_annual=0.0, n_names=2).sheet(threshold=threshold)
    sess = tuple(CAL.sessions_in_range(date(2024, 1, 2), date(2024, 12, 31))[: len(values)])
    return s, ev.JudgedSeries("equal_weight", sess, np.asarray(values, dtype=float), None, 1.0)


@pytest.mark.parametrize("value", [0.0, 0.0004])
def test_a_series_without_variance_answers_no_edge(value):  # a book that is its own matched baseline
    s, js = _fake([value] * 60)
    inf = ev.judged_inference(s, js)
    assert (inf.t, inf.p_one_sided, inf.p_two_sided, inf.reason) == (0.0, 1.0, 1.0, None)
    assert inf.estimate == pytest.approx(value) and inf.n == 60
    assert "net_leg_identical_to_baseline" in codes(inf.disclosures)


def test_too_few_judged_values_is_not_enough_data():
    s, js = _fake(np.linspace(-0.01, 0.01, 10))
    assert ev.judged_inference(s, js).reason == "not_enough_data"


def test_the_judged_inference_is_the_ewc_mean():
    rng = np.random.default_rng(1)
    v = rng.normal(0.0005, 0.01, 500)
    s, js = _fake(v)
    inf = ev.judged_inference(s, js)
    from quant_lab.stats.hac import hac_mean

    assert inf.method == "ewc_mean" and inf.t == pytest.approx(hac_mean(v).t, rel=1e-12)
    assert inf.extra["against"] == "equal_weight" and inf.extra["exposure"] == 1.0


def test_threshold_is_a_margin_over_the_baseline():
    rng = np.random.default_rng(2)
    v = rng.normal(0.0005, 0.01, 500)
    s0, js = _fake(v)
    s1, _ = _fake(v, threshold=1e-4)
    a, b = ev.judged_inference(s0, js), ev.judged_inference(s1, js)
    assert b.estimate == a.estimate and b.t < a.t and b.threshold == 1e-4


# --- the judged series -------------------------------------------------------------------------------------


def test_a_constant_gross_book_is_its_own_matched_book():
    """One name held at 2x: matched at its mean target exposure (exactly 2) the equal-weight book is the same
    book, so the judged series is 0 at every session; matched at the drifting realised ratio it would keep a
    small market exposure ((2 - nu) times the market), whose t is the market's."""
    w = index_book_world(gross=2.0, years=3, drift_annual=0.08, n_names=1)
    s = w.sheet()
    real = w.real(s)
    assert ev.target_exposure(real) == 2.0
    js = _js(s, real, w)
    assert js.values.size > 500 and np.all(js.values == 0.0) and js.cut_at is None
    inf = ev.judged_inference(s, js)
    assert (inf.t, inf.p_one_sided) == (0.0, 1.0)
    drift = _js(s, real, w, nu=ev.exposure_of(s, real)["realised"])
    assert np.ptp(drift.values) > 0.0


def test_judged_values_are_the_strategy_minus_the_matched_book():
    """30 names, the first 15 earning 2 % a year more: the 1x long book of those 15 against the 30-name book at
    1x; the judged mean is about half the edge."""
    w = index_book_world(gross=1.0, years=3, drift_annual=0.08, selection_annual=0.02, n_names=30)
    s = w.sheet()
    real = w.real(s)
    nu, m = _matched(w, s, real)
    js = ev.judged_series(s, real, against="equal_weight", exposure=nu, ew_matched=m, benchmark=None)
    a = real.equity.set_index("session")["attribution_return"]
    b = m.equity.set_index("session")["attribution_return"]
    d = (a - b).dropna()
    assert list(js.dates) == list(d.index) and np.array_equal(js.values, d.to_numpy())
    assert js.values.mean() == pytest.approx(w.selection_per_session / 2, rel=0.1)


def test_net_leg_common_sessions_and_bankrupt_cut():  # both cut at the earlier bankruptcy session
    w = levered_crash_world(gross=3.0)
    r = w.run()
    s = r.result_inputs["sheet"]
    m = ev.equal_weight_run(s, w.catalog(), r, 1.0)
    js = ev.judged_series(s, r, against="equal_weight", exposure=1.0, ew_matched=m, benchmark=None)
    assert js.cut_at == w.sessions[30] and len(js.values) <= 31 and js.dates[-1] <= w.sessions[30]
    assert "net_leg_baseline_bankrupt" not in codes(js.disclosures)


def _bankrupt_first_world():
    """A 3x book long B (flat) beside A, which falls 80 % on session 20: the matched equal-weight book at 3x
    holds 1.5x of A and goes bankrupt; the strategy never holds A."""
    days = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 6, 28))
    hist = CAL.sessions_in_range(date(2023, 12, 1), date(2023, 12, 29))
    w = IndexBookWorld(["A", "B", "SPX"], {"B"}, days[0], days[-1], 3.0, 0.0)
    w.names = ["A", "B"]
    pa = 100.0
    for i, d in enumerate(hist + days):
        k = i - len(hist)
        pa *= 0.2 if k == 20 else 1.0
        w.price("A", d, pa)
        w.price("B", d, 100.0 * 1.0001**i)
        w.level("SPX", d, 100.0)
    return w, days


@pytest.mark.parametrize("mode", ["stop", "continue"])
def test_a_bankrupt_matched_book_cuts_the_series_before_it_and_degrades(mode):
    """The matched book at 3x goes bankrupt on session 20 while the strategy lives: the judged series stops the
    session before (its last value is not the strategy minus a -100 % session), in either on_bankrupt mode, and the
    decision cannot answer (net_leg_reference_bankrupt)."""
    w, days = _bankrupt_first_world()
    s = w.sheet(schedule={"daily": True}, evaluation={"on_bankrupt": mode})
    real = w.real(s)
    assert real.bankruptcy is None
    m = ev.equal_weight_run(s, w.catalog(), real, 3.0)
    bs = m.bankruptcy.session
    assert bs == days[20] and m.bankruptcy.mode == mode
    js = ev.judged_series(s, real, against="equal_weight", exposure=3.0, ew_matched=m, benchmark=None)
    d = {x.code: x for x in js.disclosures}["net_leg_baseline_bankrupt"]
    assert bs.isoformat() in d.message and js.cut_at == bs and js.reference_bankrupt == bs
    assert js.dates[-1] < bs and len(js.values) == 20  # sessions 0 to 19 and np.all(np.abs(js.values) < 0.01)
    from quant_lab.backtest import evaluate

    e = evaluate(s, w.catalog(), real)
    assert e.net_leg.reference_bankrupt == bs.isoformat()
    assert "net_leg_reference_bankrupt" in e.decision["degraded_reasons"] and not e.decision["attainable"]
    assert "net_leg_reference_bankrupt" not in e.decision["not_enough_data"]


@pytest.mark.slow
def test_scaled_benchmark_values():
    w = index_book_world(gross=2.0, years=3, drift_annual=0.08, n_names=30)
    hyp = {
        "quantity": "active_return",
        "direction": "greater",
        "benchmark": {"instrument": "idx", "entity": "SPX"},
    }
    s = w.sheet(hypothesis=hyp)
    real = w.real(s)
    from quant_lab.backtest.inference import _benchmark_pairs, benchmark_run

    bench = benchmark_run(s, w.catalog(), real=real)
    js = ev.judged_series(s, real, against="scaled_benchmark", exposure=2.0, ew_matched=None, benchmark=bench)
    p = _benchmark_pairs(real, bench)
    assert js.against == "scaled_benchmark"
    assert np.allclose(js.values, (p.y - p.y_cash) - 2.0 * (p.x - p.x_cash), atol=0, rtol=0)


@pytest.mark.slow
def test_alpha_is_the_registered_alpha():
    w = index_book_world(gross=2.0, years=3, drift_annual=0.08, n_names=30)
    s = w.sheet(hypothesis={**EXCESS, "benchmark": SPX}, evaluation={"net_leg": {"against": "alpha"}})
    real = w.real(s)
    from quant_lab.backtest.inference import benchmark_run

    bench = benchmark_run(s, w.catalog(), real=real)
    out = ev.judged_series(s, real, against="alpha", exposure=2.0, ew_matched=None, benchmark=bench)
    d = s.model_dump(mode="json", by_alias=True, exclude_none=True)
    d["hypothesis"] = {
        "quantity": "alpha",
        "direction": "greater",
        "benchmark": {"instrument": "idx", "entity": "SPX"},
    }
    a = parse_sheet(d)
    ref = registered_inference(a, real, statistic_series(a, real, benchmark=bench), benchmark=bench)
    assert out.method == "dimson_ewc" and out.quantity == "alpha"
    assert out.estimate == ref.estimate and out.t == ref.t


def test_equal_weight_needs_the_matched_run():
    w = index_book_world(gross=2.0, years=1, drift_annual=0.08, n_names=2)
    s = w.sheet()
    from quant_lab.errors import QuantLabError

    with pytest.raises(QuantLabError, match="bad_option"):
        ev.judged_series(s, w.real(s), against="equal_weight", exposure=2.0, ew_matched=None, benchmark=None)


# --- the net leg in the decision -----------------------------------------------------------------------------


@pytest.mark.slow
def test_a_2x_index_book_is_judged_against_its_matched_book():
    """30 names on one factor held at 2x: the plain leg sees the market; the net leg judges the book
    against the equal-weight book at its own 2x, which is the same book: no edge, corrected p 1, not degraded."""
    e = index_book_world(gross=2.0, years=5, drift_annual=0.08, n_names=30, vol_annual=0.04).evaluate()
    nl = e.net_leg
    assert e.registered.p_one_sided < 0.01  # the plain leg passes on the market alone
    assert (nl.against, nl.exposure, nl.reference_exposure, nl.gap) == ("equal_weight", 2.0, 0.0, 2.0)
    assert nl.judged.t == 0.0 and nl.corrected_p == 1.0 and nl.match == "target_mean"
    d = e.decision
    assert d["analytic_leg"] == "net_leg" and d["analytic_p_corrected"] == 1.0 and d["correction"] == "sidak"
    assert d["degraded_reasons"] == ["not_recorded"]  # the world's runs are recorded in no ledger
    c = {x.code for x in e.disclosures}
    assert {"net_leg_exposure_matched", "net_leg_sidak_full_n", "net_leg_identical_to_baseline"} <= c
    assert e.to_dict()["net_leg"]["against"] == "equal_weight"


def test_a_selection_edge_passes_the_net_leg():
    e = index_book_world(gross=1.0, years=3, drift_annual=0.08, selection_annual=0.2, n_names=30,
                         idio_annual=0.05).evaluate()  # fmt: skip
    nl = e.net_leg
    assert nl.against == "equal_weight" and nl.judged.estimate > 0 and nl.corrected_p < 0.01
    assert e.decision["analytic_p_corrected"] == nl.corrected_p
    assert e.mde["excess_return"]["level"] == pytest.approx(1 - 0.95 ** (1 / nl.n_trials))


@pytest.mark.slow
def test_sidak_uses_the_full_variant_count():
    """Three recorded variants of a 2x book (three seeds): the net leg's Sidak uses the family's three variants,
    not N_eff."""
    w = index_book_world(gross=1.0, years=3, drift_annual=0.08, selection_annual=0.05, n_names=30,
                         idio_annual=0.05)  # fmt: skip
    from quant_lab.backtest import evaluate

    for seed in (1, 2):
        w.real(w.sheet(seed=seed), ledger=None)
    s = w.sheet(seed=3)
    e = evaluate(s, w.catalog(), w.real(s, ledger=None))
    nl = e.net_leg
    assert nl.n_trials == 3 == e.search.trials.n
    assert nl.corrected_p == pytest.approx(1 - (1 - nl.judged.p_one_sided) ** 3, rel=1e-12)
    msg = {x.code: x for x in e.disclosures}["net_leg_sidak_full_n"].message
    assert "3 variants" in msg
    assert e.search.trials.n_eff < nl.n_trials  # the raw series share the market: N_eff would correct less


def test_market_neutral_stays_against_cash():
    w = index_book_world(gross=1.0, years=2, drift_annual=0.08, selection_annual=0.05, n_names=30)
    e = w.evaluate(portfolio={"threshold": {"long_above": 0.5, "short_below": 0.5}})
    nl = e.net_leg
    assert nl.against == "cash" and nl.judged is None and abs(nl.gap) <= 0.2
    assert e.decision["analytic_leg"] == "registered"
    assert "net_leg_sidak_full_n" not in codes(e.disclosures)  # within the threshold: N_eff
    assert e.decision["analytic_p_corrected"] == sidak(e.registered.p_one_sided, e.search.n_eff)


@pytest.mark.slow
def test_long_biased_cash_leg_uses_full_n():
    """Three recorded variants of a long-biased book whose plain leg stands (net_leg against cash): the registered
    p is corrected by Sidak over the family's three variants, not N_eff."""
    w = index_book_world(gross=1.0, years=3, drift_annual=0.08, selection_annual=0.05, n_names=30,
                         idio_annual=0.05)  # fmt: skip
    from quant_lab.backtest import evaluate

    cash = {"net_leg": {"against": "cash"}}
    for seed in (1, 2):
        w.real(w.sheet(seed=seed, evaluation=cash), ledger=None)
    s = w.sheet(seed=3, evaluation=cash)
    e = evaluate(s, w.catalog(), w.real(s, ledger=None))
    assert e.search.trials.n == 3 and e.search.n_eff < 3 and e.net_leg.judged is None
    p = e.registered.p_one_sided
    assert e.decision["analytic_p_corrected"] == sidak(p, 3) == e.search.corrected_p
    assert e.search.by_quantity["excess_return"]["corrected_p"] == sidak(p, 3)
    assert e.decision["analytic_leg"] == "registered" and e.decision["correction"] == "sidak"
    msg = {x.code: x for x in e.disclosures}["net_leg_sidak_full_n"]
    assert "3 variants" in msg.message and msg.count == 3
    assert e.mde["excess_return"]["level"] == pytest.approx(sidak_level(0.05, 3))


@pytest.mark.slow
def test_active_return_on_a_2x_book_uses_the_scaled_benchmark():
    hyp = {"quantity": "active_return", "direction": "greater", "benchmark": SPX}
    e = index_book_world(gross=2.0, years=3, drift_annual=0.08, n_names=30).evaluate(hypothesis=hyp)
    nl = e.net_leg
    assert nl.against == "scaled_benchmark" and nl.reference_exposure == 1.0 and nl.gap == pytest.approx(1.0)
    assert nl.judged.extra["against"] == "scaled_benchmark"


@pytest.mark.slow
def test_alpha_against_is_the_registered_alpha():
    e = index_book_world(gross=2.0, years=3, drift_annual=0.08, n_names=30).evaluate(
        hypothesis={**EXCESS, "benchmark": SPX}, evaluation={"net_leg": {"against": "alpha"}})  # fmt: skip
    assert e.net_leg.against == "alpha" and e.net_leg.judged.method == "dimson_ewc"


def test_against_cash_is_disclosed_above_the_threshold():
    e = index_book_world(gross=2.0, years=2, drift_annual=0.08, n_names=30).evaluate(
        evaluation={"net_leg": {"against": "cash"}})  # fmt: skip
    assert e.net_leg.against == "cash" and e.net_leg.judged is None
    assert (
        "net_leg_against_cash" in {x.code for x in e.disclosures}
        and e.decision["analytic_leg"] == "registered"
    )


def test_alpha_and_signal_link_have_no_net_leg():
    w = index_book_world(gross=2.0, years=2, drift_annual=0.08, n_names=30)
    e = w.evaluate(hypothesis={"quantity": "alpha", "direction": "greater", "benchmark": SPX})
    assert e.net_leg.against == "not_applicable" and e.net_leg.reference_exposure is None


@pytest.mark.slow
def test_the_display_setting_never_moves_the_test():
    w = index_book_world(gross=1.0, years=3, drift_annual=0.08, selection_annual=0.05, n_names=30,
                         idio_annual=0.05)  # fmt: skip
    a = w.evaluate().net_leg
    b = w.evaluate(evaluation={"equal_weight": {"exposure": "declared"}}).net_leg
    c = w.evaluate(evaluation={"equal_weight": {"exposure": 0.3}}).net_leg
    assert a.judged.t == b.judged.t == c.judged.t and a.exposure == b.exposure == c.exposure


def test_the_realised_match_is_kept_as_an_option():
    w = index_book_world(gross=2.0, years=3, drift_annual=0.08, n_names=30)
    nl = w.evaluate(evaluation={"net_leg": {"match": "realised"}}).net_leg
    assert nl.match == "realised" and nl.exposure != 2.0 and abs(nl.exposure - 2.0) < 0.01


def test_too_few_judged_observations_degrade_the_decision():
    """The judged series, not the registered one, is short: the decision names it."""
    from quant_lab.backtest.inference import RegisteredInference

    reg = RegisteredInference("excess_return", "greater", 0.0, 0.002, 0.0004, 5.0, 100, 1e-6, 2e-6, 500,
                              "ewc_mean", None)  # fmt: skip
    short = RegisteredInference("excess_return", "greater", 0.0, 0.001, float("nan"), float("nan"), 9,
                                float("nan"), float("nan"), 10, "ewc_mean", "not_enough_data")  # fmt: skip
    nl = ev.NetLeg(2.0, 0.0, 2.0, 0.0, "equal_weight", short, "sidak", 1, None, "target_mean")
    d = ev._decision(reg, "sidak", 0.001, None, ev.NullsBlock(None, None), net_leg=nl)
    assert "too_few_observations" in d["not_enough_data"] and d["analytic_leg"] == "net_leg"
    assert d["analytic_p_corrected"] is None and not d["attainable"]


# --- what the result shows -----------------------------------------------------------------------------------


@pytest.mark.slow
def test_the_result_shows_the_net_leg_not_the_plain_dsr():
    w = index_book_world(gross=2.0, years=3, drift_annual=0.08, n_names=30)
    s = w.sheet()
    real = w.real(s)
    e = real.evaluation
    assert e.search.correction == "sidak" and e.net_leg.judged is not None
    assert e.decision["dsr"] is None and e.decision["correction"] == "sidak"
    assert e.search.to_dict()["corrected_p_leg"] == "registered"
    r = real.result
    assert r.net_leg["against"] == "equal_weight" and r.exposure["target_mean"] == 2.0
    assert r.plain.confidence.startswith(
        "judged against an equal-weight book at 2x exposure: t 0, Šidák p 1 over 1 trial"
    )
    assert r.comparisons["equal_weight"]["exposure"] == 2.0 and set(r.comparisons) >= {"cash", "equal_weight"}
    assert r.costs is not None and "break_even_bp" in r.costs
    assert "DSR" not in r.plain.confidence and "PSR" not in r.plain.confidence


def test_the_mde_of_a_book_identical_to_its_matched_book_is_none():
    e = index_book_world(gross=2.0, years=2, drift_annual=0.08, n_names=30).evaluate()
    m = e.mde["excess_return"]
    assert m["value"] is None and m["reason"] == "net_leg_identical_to_baseline"
    assert (m["annualised"], m["annualised_reason"], m["se"]) == (None, "net_leg_identical_to_baseline", None)


# --- adversarial books ---------------------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize(
    "seed", [0, 2, 3]
)  # fixed seeds (the judged t is N(0, 1) across seeds: sd 0.88 over 30)
def test_another_composition_at_2x_passes_on_beta_and_fails_the_net_leg(seed):
    """15 of 30 names with their own noise and no edge, held at 2x: the plain leg passes on the market, the net
    leg against the 30-name book at 2x finds no edge."""
    e = index_book_world(gross=2.0, years=5, drift_annual=0.08, n_names=30, n_long=15, idio_annual=0.10,
                         vol_annual=0.03, seed=seed).evaluate()  # fmt: skip
    assert e.registered.p_one_sided < 0.01
    assert e.net_leg.against == "equal_weight" and e.net_leg.corrected_p > 0.05


@pytest.mark.slow
def test_an_edge_smaller_than_its_costs_fails_the_net_leg():
    """+1 %/y on the held names, which rotate every week (about the whole long leg traded each week at 4 bp: about
    2 %/y of costs); the 30-name matched book barely trades."""
    e = index_book_world(gross=1.0, years=5, drift_annual=0.08, selection_annual=0.01, cost_bp=4.0, n_names=30,
                         n_long=15, rotate=True).evaluate()  # fmt: skip
    nl = e.net_leg
    assert nl.against == "equal_weight" and nl.judged.estimate < 0 and nl.corrected_p > 0.5


@pytest.mark.parametrize("seed", [0, 2, 3])  # fixed seeds (the judged t across 30 seeds: sd 1.00, mean -0.12)
def test_a_timing_book_without_edge_is_not_significant(seed):
    """The book holds the market or cash by a coin flip: its target exposure varies, the matched book sits at the
    mean, and the judged series is (nu_s - mean) times the market, about Cov(nu, m): no edge."""
    w = index_book_world(gross=1.0, years=5, drift_annual=0.08, n_names=10, timing=True, seed=seed)
    e = w.evaluate()
    nl = e.net_leg
    assert 0.3 < nl.exposure < 0.7 and nl.against == "equal_weight"
    assert nl.corrected_p > 0.05 and abs(nl.judged.t) < 2.0


def test_signal_link_has_no_net_leg():
    e = index_book_world(gross=1.0, years=2, drift_annual=0.08, n_names=30).evaluate(
        hypothesis={"quantity": "signal_link", "direction": "greater"})  # fmt: skip
    assert e.net_leg.against == "not_applicable" and e.decision["analytic_leg"] == "registered"


def test_realised_match_with_another_threshold():
    w = index_book_world(gross=1.0, years=2, drift_annual=0.08, n_names=30)
    nl = w.evaluate(evaluation={"net_leg": {"match": "realised", "exposure_threshold": 0.5}}).net_leg
    assert (nl.match, nl.threshold, nl.against) == ("realised", 0.5, "equal_weight")
    assert nl.exposure != 1.0 and abs(nl.exposure - 1.0) < 0.01


def test_an_active_return_book_within_the_threshold_keeps_the_plain_leg():
    hyp = {"quantity": "active_return", "direction": "greater", "benchmark": SPX}
    nl = index_book_world(gross=1.1, years=2, drift_annual=0.08, n_names=30).evaluate(hypothesis=hyp).net_leg
    assert nl.against == "plain" and nl.judged is None


def test_the_displayed_baseline_run_is_reused_for_the_matched_book(monkeypatch):
    w = index_book_world(gross=2.0, years=2, drift_annual=0.08, n_names=30)
    calls = []
    orig = ev.run_backtest
    monkeypatch.setattr(ev, "run_backtest", lambda *a, **k: calls.append(1) or orig(*a, **k))
    s = w.sheet(evaluation={"baselines": ["equal_weight"]})
    real = w.real(s)
    calls.clear()
    from quant_lab.backtest import evaluate

    e = evaluate(s, w.catalog(), real)
    assert e.net_leg.judged is not None and len(calls) == 1  # one equal-weight run, for both


def _count_runs(monkeypatch):
    calls = []
    orig = ev.run_backtest
    monkeypatch.setattr(ev, "run_backtest", lambda *a, **k: calls.append(1) or orig(*a, **k))
    return calls


@pytest.mark.parametrize(
    "portfolio",
    [{"quantile": {"n": 2, "long": "top"}, "long_only": True, "gross": 1.1},
     {"threshold": {"long_above": 0.5}, "long_only": True, "gross": 1.1}],
)  # fmt: skip
def test_a_rule_holding_every_name_is_identical_to_its_matched_book(monkeypatch, portfolio):
    """Every score equal: the rule holds every name, as the matched book does; the two differ by rounding only
    (about 1e-18 a session), which is no edge: t 0, p 1, no MDE; the displayed baseline declared at 1.1 is the
    matched book (one equal-weight run)."""
    w = index_book_world(gross=1.1, years=2, drift_annual=0.08, n_names=6)
    s = w.sheet(
        portfolio=portfolio,
        evaluation={"baselines": ["equal_weight"], "equal_weight": {"exposure": "declared"}},
    )
    real = w.real(s)
    calls = _count_runs(monkeypatch)
    from quant_lab.backtest import evaluate

    e = evaluate(s, w.catalog(), real)
    nl = e.net_leg
    assert nl.exposure == 1.1 and e.exposure["equal_weight"] == 1.1
    assert (nl.judged.t, nl.judged.p_one_sided, nl.corrected_p) == (0.0, 1.0, 1.0)
    assert "net_leg_identical_to_baseline" in codes(nl.judged.disclosures)
    assert e.mde["excess_return"]["value"] is None and len(calls) == 1


def test_identical_is_relative_to_the_strategy_returns():
    """The tolerance scales with the strategy's own returns: a judged series a thousandth of them is an edge to
    test, one below NET_LEG_IDENTICAL_TOL of them is rounding."""
    s, js = _fake(np.zeros(60))
    rng = np.random.default_rng(3)
    r = rng.normal(0.0, 0.01, 60)
    tiny = ev.JudgedSeries("equal_weight", js.dates, r * 1e-12, None, 1.0, strategy_sd=float(np.std(r)))
    small = ev.JudgedSeries("equal_weight", js.dates, r * 1e-3, None, 1.0, strategy_sd=float(np.std(r)))
    assert ev.NET_LEG_IDENTICAL_TOL == 1e-9
    assert ev.judged_inference(s, tiny).t == 0.0 and "net_leg_identical_to_baseline" in codes(
        ev.judged_inference(s, tiny).disclosures)  # fmt: skip
    assert ev.judged_inference(s, small).t != 0.0


def test_the_matched_run_is_reused_under_the_realised_match(monkeypatch):
    w = index_book_world(gross=2.0, years=2, drift_annual=0.08, n_names=30)
    s = w.sheet(evaluation={"baselines": ["equal_weight"], "equal_weight": {"exposure": "realised_mean"},
                            "net_leg": {"match": "realised"}})  # fmt: skip
    real = w.real(s)
    calls = _count_runs(monkeypatch)
    from quant_lab.backtest import evaluate

    e = evaluate(s, w.catalog(), real)
    assert e.net_leg.exposure == e.exposure["equal_weight"] and len(calls) == 1


def test_a_clamped_matched_book_cannot_judge():
    """A book holding every name at 12x: a matched book at the 10x bound would leave 2x of the market in the
    judged series (a leverage-only t near 19). The net leg cannot judge: the decision degrades
    (net_leg_exposure_clamped), the equal-weight comparison carries the reason, the raw exposure is kept."""
    w = index_book_world(gross=12.0, years=1, drift_annual=0.02, n_names=4, vol_annual=0.001)
    e = w.evaluate()
    nl = e.net_leg
    assert (nl.exposure, nl.exposure_raw, nl.gap, nl.against) == (
        ev.EW_EXPOSURE_MAX,
        12.0,
        12.0,
        "equal_weight",
    )
    assert nl.judged is None and nl.corrected_p is None
    d = e.decision
    assert "net_leg_exposure_clamped" in d["degraded_reasons"] and not d["attainable"]
    assert d["analytic_leg"] == "net_leg" and d["analytic_p_corrected"] is None
    msg = {x.code: x for x in nl.disclosures}["net_leg_exposure_clamped"].message
    assert "12" in msg and "10" in msg
    assert [x.code for x in e.disclosures].count("net_leg_exposure_clamped") == 1
    c = e.comparisons["equal_weight"]
    assert c["reason"] == "net_leg_exposure_clamped" and c["t"] is None


def test_the_scaled_benchmark_is_not_clamped():  # it builds no book: the raw exposure is the reference's
    hyp = {"quantity": "active_return", "direction": "greater", "benchmark": SPX}
    e = index_book_world(gross=12.0, years=1, drift_annual=0.02, n_names=4, vol_annual=0.001).evaluate(
        hypothesis=hyp)  # fmt: skip
    nl = e.net_leg
    assert nl.against == "scaled_benchmark" and nl.exposure == nl.exposure_raw == 12.0
    assert "net_leg_exposure_clamped" not in e.decision["degraded_reasons"]


def test_no_net_leg_clamp_without_a_matched_book():
    w = index_book_world(gross=12.0, years=1, drift_annual=0.02, n_names=4, vol_annual=0.001)
    for over in ({"hypothesis": {"quantity": "signal_link", "direction": "greater"}},
                 {"evaluation": {"net_leg": {"against": "cash"}}}):  # fmt: skip
        e = w.evaluate(**over)
        assert "net_leg_exposure_clamped" not in {x.code for x in e.disclosures}
        assert "net_leg_exposure_clamped" not in e.decision["degraded_reasons"]


@pytest.mark.slow
def test_the_plain_box_names_the_margin_over_the_matched_book():
    w = index_book_world(
        gross=1.0, years=3, drift_annual=0.08, selection_annual=0.2, n_names=30, idio_annual=0.05
    )
    r = w.real(w.sheet()).result
    assert (
        "over the matched equal-weight book" in r.plain.mde_text
        and "on excess_return" not in r.plain.mde_text
    )


def test_the_equal_weight_comparison_carries_a_reference_bankruptcy():
    w, days = _bankrupt_first_world()
    s = w.sheet(schedule={"daily": True})
    from quant_lab.backtest import evaluate

    c = evaluate(s, w.catalog(), w.real(s)).comparisons["equal_weight"]
    assert c["reason"] == "net_leg_reference_bankrupt" and days[20].isoformat() in c["note"]


def test_the_benchmark_comparisons_carry_a_benchmark_bankruptcy(monkeypatch):
    """A benchmark bankrupt before the strategy: the benchmark and alpha comparisons say so."""
    from dataclasses import replace

    from quant_lab.backtest.ruin import Bankruptcy

    w = index_book_world(gross=1.0, years=1, drift_annual=0.08, n_names=4, idio_annual=0.1)
    s = w.sheet(hypothesis={**EXCESS, "benchmark": SPX})
    real = w.real(s)
    from quant_lab.backtest.inference import benchmark_run

    bench = benchmark_run(s, w.catalog(), real=real)
    s10 = bench.equity["session"].iloc[100]
    broke = replace(bench, bankruptcy=Bankruptcy(100, s10, "stop", -0.1, -0.1))
    c = ev.comparisons(s, real, benchmark=broke, exposure=1.0, ew_matched=None)
    assert c["benchmark"]["reason"] == "benchmark_bankrupt" == c["alpha"]["reason"]
    assert c["cash"]["reason"] is None


def test_identical_needs_a_mean_within_the_tolerance():
    s, js = _fake(np.zeros(60))
    r = np.random.default_rng(4).normal(0.0, 0.01, 60)
    shifted = ev.JudgedSeries(
        "equal_weight", js.dates, r * 1e-12 + 1e-6, None, 1.0, strategy_sd=float(np.std(r))
    )
    inf = ev.judged_inference(s, shifted)
    assert "net_leg_identical_to_baseline" not in codes(inf.disclosures) and inf.t != 0.0


def test_a_non_finite_exposure_is_not_clamped_to_the_bound(monkeypatch):
    monkeypatch.setattr(ev, "target_exposure", lambda real: float("nan"))
    w = index_book_world(gross=2.0, years=1, drift_annual=0.02, n_names=4)
    s = w.sheet()
    assert ev._net_leg_raw_exposure(s, w.real(s)) == 0.0


def test_the_plain_box_says_a_clamped_net_leg_cannot_judge():
    w = index_book_world(gross=12.0, years=1, drift_annual=0.02, n_names=4, vol_annual=0.001)
    r = w.real(w.sheet()).result
    assert r.plain.confidence.startswith("the net leg cannot judge: the book's exposure 12x is beyond ±10")


def test_a_short_only_book_declares_the_net_it_builds():
    """A threshold book with a short leg only: half the gross stays in cash, the declared net is -0.5, the
    declared equal-weight baseline a -0.5x book, and explain expects the net leg to judge."""
    from quant_lab.backtest.explain import net_leg_judges

    w = index_book_world(gross=1.0, years=1, drift_annual=0.08, n_names=4, n_long=2)
    pf = {"threshold": {"short_below": 0.5}, "long_only": False}
    assert ev.declared_exposure(w.sheet(portfolio=pf)) == -0.5
    e = w.evaluate(
        portfolio=pf, evaluation={"baselines": ["equal_weight"], "equal_weight": {"exposure": "declared"}}
    )
    assert e.exposure["declared"] == -0.5
    assert next(b for b in e.baselines if b.name == "equal_weight").exposure == -0.5
    assert net_leg_judges(w.sheet(portfolio=pf))


@pytest.mark.slow
def test_a_raised_threshold_keeps_the_full_n_correction_and_is_disclosed():
    """A 1x long-only book with exposure_threshold 1: the plain leg stands, but it is still corrected over the
    family's variants (the default threshold's rule) and the raised threshold is disclosed."""
    w = index_book_world(gross=1.0, years=3, drift_annual=0.08, selection_annual=0.05, n_names=30,
                         idio_annual=0.05)  # fmt: skip
    from quant_lab.backtest import evaluate

    raised = {"net_leg": {"exposure_threshold": 1.0}}
    for seed in (1, 2):
        w.real(w.sheet(seed=seed, evaluation=raised), ledger=None)
    s = w.sheet(seed=3, evaluation=raised)
    e = evaluate(s, w.catalog(), w.real(s, ledger=None))
    assert e.net_leg.judged is None and e.search.n_eff < 3
    assert e.decision["analytic_p_corrected"] == sidak(e.registered.p_one_sided, 3)
    c = {x.code: x for x in e.disclosures}
    assert "net_leg_sidak_full_n" in c and "1" in c["net_leg_threshold_raised"].message
    full = c["net_leg_sidak_full_n"].message
    assert "more than 0.2 from the reference" in full and "the sheet's threshold is 1" in full


def test_the_threshold_is_capped():
    from quant_lab.backtest import SheetError

    w = index_book_world(gross=1.0, years=1, drift_annual=0.0, n_names=2)
    with pytest.raises(SheetError):
        w.sheet(evaluation={"net_leg": {"exposure_threshold": 5.0}})
