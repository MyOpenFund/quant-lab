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


def test_baseline_bankrupt_first_is_disclosed():
    w, _ = _bankrupt_first_world()
    s = w.sheet(schedule={"daily": True})
    real = w.real(s)
    assert real.bankruptcy is None
    m = ev.equal_weight_run(s, w.catalog(), real, 3.0)
    assert m.bankruptcy is not None
    js = ev.judged_series(s, real, against="equal_weight", exposure=3.0, ew_matched=m, benchmark=None)
    d = {x.code: x for x in js.disclosures}["net_leg_baseline_bankrupt"]
    assert m.bankruptcy.session.isoformat() in d.message and js.cut_at == m.bankruptcy.session
    assert js.dates[-1] <= m.bankruptcy.session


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
    assert d["degraded_reasons"] == []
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


def test_market_neutral_stays_against_cash():
    w = index_book_world(gross=1.0, years=2, drift_annual=0.08, selection_annual=0.05, n_names=30)
    e = w.evaluate(portfolio={"threshold": {"long_above": 0.5, "short_below": 0.5}})
    nl = e.net_leg
    assert nl.against == "cash" and nl.judged is None and abs(nl.gap) <= 0.2
    assert e.decision["analytic_leg"] == "registered"


def test_active_return_on_a_2x_book_uses_the_scaled_benchmark():
    hyp = {"quantity": "active_return", "direction": "greater", "benchmark": SPX}
    e = index_book_world(gross=2.0, years=3, drift_annual=0.08, n_names=30).evaluate(hypothesis=hyp)
    nl = e.net_leg
    assert nl.against == "scaled_benchmark" and nl.reference_exposure == 1.0 and nl.gap == pytest.approx(1.0)
    assert nl.judged.extra["against"] == "scaled_benchmark"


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
