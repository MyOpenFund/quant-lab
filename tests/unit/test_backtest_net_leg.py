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

