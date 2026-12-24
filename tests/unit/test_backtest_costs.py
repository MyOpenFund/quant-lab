"""Cost sensitivity from booked costs: the break-even cost, the break-even multiple of the declared costs and the
net excess at twice and five times them, in closed form and on runs (no rerun)."""

from __future__ import annotations

import importlib
import math

import numpy as np
import pytest

from backtest_world import badprint_world, index_book_world, levered_crash_world
from quant_lab.backtest import RunOptions, run_backtest
from quant_lab.backtest.costs import COST_MULTIPLES, cost_sensitivity, costs_text, session_cost_terms
from quant_lab.backtest.nulls import gross_returns
from quant_lab.stats.hac import hac_mean

ev = importlib.import_module("quant_lab.backtest.evaluate")


def _noise(n: int, scale: float = 1e-3, seed: int = 0) -> np.ndarray:
    x = np.random.default_rng(seed).normal(0.0, scale, n)
    return x - x.mean()  # mean exactly 0: the closed forms hold to rounding


def test_closed_form():  # gross 4e-4, drag 1e-4 at 10 bp => traded 0.1 a session
    n = 500
    g = np.full(n, 4e-4) + _noise(n)
    r = cost_sensitivity(g, np.full(n, 1e-4), np.full(n, 0.1), has_costs=True)
    assert COST_MULTIPLES == (2.0, 5.0)
    assert r["break_even_multiple"] == pytest.approx(4.0, rel=1e-9)
    assert r["break_even_bp"] == pytest.approx(40.0, rel=1e-9)
    two, five = r["net_at"]["2x"], r["net_at"]["5x"]
    assert two["mean"] == pytest.approx(2e-4, rel=1e-9) and five["mean"] == pytest.approx(-1e-4, rel=1e-9)
    assert two["annual"] == pytest.approx(2e-4 * 252, rel=1e-9) and two["multiple"] == 2.0
    m = hac_mean(g - 2 * 1e-4)
    assert two["t"] == pytest.approx(m[1], rel=1e-12) and two["p_one_sided"] < 0.5 < five["p_one_sided"]
    assert r["loses_before_costs"] is False and r["n"] == n


def test_no_costs_declared():  # break-even from traded value, no multiple, no net_at
    r = cost_sensitivity(np.full(100, 4e-4), np.zeros(100), np.full(100, 0.1), has_costs=False)
    assert (
        r["break_even_bp"] == pytest.approx(40.0) and r["break_even_multiple"] is None and r["net_at"] is None
    )


def test_loses_before_costs():  # a negative gross mean: reported as computed, worded
    r = cost_sensitivity(np.full(100, -1e-4), np.full(100, 1e-5), np.full(100, 0.1), has_costs=True)
    assert r["break_even_bp"] == pytest.approx(-10.0) and r["loses_before_costs"] is True
    assert costs_text(r) == "the strategy does not beat cash before costs: no cost level breaks even"


def test_no_trading():
    r = cost_sensitivity(np.zeros(50), np.zeros(50), np.zeros(50), has_costs=True)
    assert r["break_even_bp"] is None and r["break_even_multiple"] is None
    assert r["net_at"]["2x"]["mean"] == 0.0


def test_nan_rows_leave_together():
    g = np.array([1e-3, np.nan, 2e-3, 3e-3])
    k = np.array([1e-4, 1e-4, np.nan, 1e-4])
    v = np.array([0.1, 0.1, 0.1, np.nan])
    r = cost_sensitivity(g, k, v, has_costs=True)
    assert r["n"] == 1 and r["break_even_bp"] == pytest.approx(1e4 * 1e-3 / 0.1)


def test_empty():
    r = cost_sensitivity(np.zeros(0), np.zeros(0), np.zeros(0), has_costs=True)
    assert (
        r["n"] == 0 and r["break_even_bp"] is None and r["net_at"] is None and r["loses_before_costs"] is None
    )


def test_text_names_the_figures():
    n = 500
    r = cost_sensitivity(np.full(n, 4e-4) + _noise(n), np.full(n, 1e-4), np.full(n, 0.1), has_costs=True)
    t = costs_text(r)
    assert t.startswith("break-even cost 40 bp of the traded value") and "twice the declared costs" in t
    assert "5.04%" in t and "-2.52%" in t  # 2e-4 and -1e-4 a session, a year
    r0 = cost_sensitivity(np.full(n, 4e-4), np.zeros(n), np.full(n, 0.1), has_costs=False)
    assert costs_text(r0) == "break-even cost 40 bp of the traded value; no costs declared"


@pytest.fixture(scope="module")
def costly():
    w = index_book_world(gross=1.0, years=2, drift_annual=0.08, n_names=6, idio_annual=0.2, cost_bp=10.0)
    s = w.sheet(portfolio={"quantile": {"n": 3, "long": "top", "short": "bottom"}},
                signal={"model": {"name": "momentum", "version": "1", "params": {"lookback": 20, "skip": 0}}})  # fmt: skip
    return s, w.catalog(), run_backtest(s, w.catalog(), options=RunOptions(ledger=False))


def test_terms_match_the_booked_costs(costly):  # the sum of drags x previous equity is the booked total
    real = costly[2]
    k, v = session_cost_terms(real)
    eq = real.equity
    prev = np.concatenate([[float(real.result_inputs["initial_equity"])], eq["attribution"].to_numpy()[:-1]])
    trades = [t for i in real.intervals for t in i.trades]
    assert len(trades) > 50 and len(k) == len(v) == len(eq)
    assert (k * prev).sum() == pytest.approx(sum(t.cost for t in trades), rel=1e-12)
    assert (v * prev).sum() == pytest.approx(sum(abs(t.value) for t in trades), rel=1e-12)
    # 10 bp of the traded value: the drag is a thousandth of the traded value, session by session
    assert np.allclose(k, 1e-3 * v, rtol=1e-9, atol=1e-15)


def test_the_evaluation_reads_booked_costs(costly):
    s, cat, real = costly
    e = ev.evaluate(s, cat, real)
    c = e.costs
    k, v = session_cost_terms(real)
    g = gross_returns(real) - real.equity["cash_return"].to_numpy(dtype=float)
    want = cost_sensitivity(g, k, v, has_costs=True)
    assert c["break_even_bp"] == pytest.approx(want["break_even_bp"], rel=1e-12)
    assert c["break_even_multiple"] == pytest.approx(want["break_even_multiple"], rel=1e-12)
    # at 1x the declared costs the series is the net excess return the run registered
    net = g - k
    assert float(np.nanmean(net)) == pytest.approx(e.registered.estimate, rel=1e-9)
    assert c["net_at"]["2x"]["mean"] > c["net_at"]["5x"]["mean"]
    assert c["declared_bp"] == {"stock": 10.0} and c["text"] == costs_text(c)
    assert "costs_scaled_first_order" in {x.code for x in e.disclosures}
    assert e.to_dict()["costs"]["break_even_bp"] == pytest.approx(c["break_even_bp"])


def test_borrow_is_not_scaled(costly):  # a short book pays borrow; it stays out of the booked trading costs
    real = costly[2]
    borrow = sum(float(rec.cash_legs.get("borrow", 0.0)) for rec in real.intervals)
    assert borrow != 0.0  # the short leg pays borrow
    k, _ = session_cost_terms(real)
    eq = real.equity
    prev = np.concatenate([[float(real.result_inputs["initial_equity"])], eq["attribution"].to_numpy()[:-1]])
    assert (k * prev).sum() == pytest.approx(sum(t.cost for i in real.intervals for t in i.trades), rel=1e-12)


def test_frictionless_run_has_a_break_even_and_no_multiples():
    w = index_book_world(gross=1.0, years=1, drift_annual=0.08, n_names=4, idio_annual=0.2)
    s = w.sheet(portfolio={"quantile": {"n": 2, "long": "top", "short": "bottom"}},
                signal={"model": {"name": "momentum", "version": "1", "params": {"lookback": 20, "skip": 0}}})  # fmt: skip
    e = ev.evaluate(s, w.catalog(), run_backtest(s, w.catalog(), options=RunOptions(ledger=False)))
    assert e.costs["net_at"] is None and e.costs["break_even_multiple"] is None
    assert e.costs["break_even_bp"] is not None and math.isfinite(e.costs["break_even_bp"])
    assert e.costs["declared_bp"] == {}


def test_terms_stop_at_the_bankruptcy_row():
    w = levered_crash_world(gross=3.0, crash=-0.40, crash_row=30)
    real = w.run()
    k, v = session_cost_terms(real)
    assert real.bankruptcy is not None and len(k) == len(v) == real.bankruptcy.row + 1


def test_rows_without_equity_to_scale_by_are_dropped():  # on_bankrupt continue: equity below zero after the fall
    w = levered_crash_world(gross=3.0, crash=-0.40, crash_row=30, on_bankrupt="continue")
    real = w.run()
    k, v = session_cost_terms(real)
    eq = real.equity
    prev = np.concatenate([[float(real.result_inputs["initial_equity"])], eq["attribution"].to_numpy()[:-1]])
    dead = prev <= 0.0
    assert len(k) == len(eq) and dead.any()
    assert np.isnan(k[dead]).all() and np.isnan(v[dead]).all() and np.isfinite(v[~dead]).all()


def test_cost_tiers_are_one_patch_of_both():
    from quant_lab.backtest.validate import COST_TIERS

    assert [t[:2] for t in COST_TIERS] == [(5.0, 25.0), (10.0, 50.0), (25.0, 150.0), (0.0, 0.0)]


def test_net_at_names_its_side():  # the cost multiples test beating cash, whatever the hypothesis' direction
    r = cost_sensitivity(
        np.full(100, 4e-4) + _noise(100), np.full(100, 1e-4), np.full(100, 0.1), has_costs=True
    )
    assert all(x["direction"] == "greater" for x in r["net_at"].values())


def test_run_costs_on_a_bankrupt_run():
    w = levered_crash_world(gross=3.0, crash=-0.40, crash_row=30)
    real = w.run()
    c = ev.run_costs(real.result_inputs["sheet"], real)
    assert real.bankruptcy is not None and 0 < c["n"] <= real.bankruptcy.row + 1
    assert c["mean_gross"] is not None and math.isfinite(c["mean_gross"])


def test_costs_with_two_classes_at_different_rates():
    """Stocks at 10 bp and the index at 30 bp, both traded: the drag is each trade's own cost."""
    w = index_book_world(gross=1.0, years=1, drift_annual=0.08, n_names=4, idio_annual=0.2, cost_bp=10.0)
    kinds = {
        "stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "cost_bp": 10.0},
        "idx": {"kind": "index", "source": "mkt", "currency": "USD", "level": "level", "cost_bp": 30.0},
    }
    s = w.sheet(kinds=kinds, universe={"static": {"entities": [*w.names, "SPX"]}},
                portfolio={"quantile": {"n": 2, "long": "top", "short": "bottom"}},
                signal={"model": {"name": "momentum", "version": "1", "params": {"lookback": 20, "skip": 0}}})  # fmt: skip
    real = run_backtest(s, w.catalog(), options=RunOptions(ledger=False))
    trades = [t for i in real.intervals for t in i.trades]
    rates = {round(t.cost / abs(t.value) * 1e4, 6) for t in trades if t.value}
    assert rates == {10.0, 30.0}
    c = ev.run_costs(s, real)
    assert c["declared_bp"] == {"stock": 10.0, "idx": 30.0}
    k, _ = session_cost_terms(real)
    prev = np.concatenate(
        [[float(real.result_inputs["initial_equity"])], real.equity["attribution"].to_numpy()[:-1]]
    )
    assert (k * prev).sum() == pytest.approx(sum(t.cost for t in trades), rel=1e-12)


def test_costs_text_with_a_break_even_and_declared_costs():
    g = np.linspace(0.001, 0.002, 50)
    r = cost_sensitivity(g, np.full(50, 1e-4), np.full(50, 0.1), has_costs=True)
    assert costs_text(r).startswith("break-even cost ") and "at twice the declared costs" in costs_text(r)


def test_the_plain_box_states_the_break_even_and_both_multiples():
    w = index_book_world(
        gross=1.0, years=2, drift_annual=0.10, n_names=4, cost_bp=10.0, rotate=True, n_long=2
    )
    r = w.real(w.sheet()).result
    c = r.costs
    assert c["loses_before_costs"] is False
    two, five = c["net_at"]["2x"]["annual"], c["net_at"]["5x"]["annual"]
    assert r.plain.costs_text == (
        f"break-even cost {c['break_even_bp']:.3g} bp of the traded value; at twice the declared costs the mean "
        f"excess is {two:.2%} a year, at five times {five:.2%}"
    )


@pytest.mark.parametrize("when", ["same_evening", "after_next_print"])
def test_session_cost_terms_read_the_repriced_fills(when):
    """A fill re-priced at a corrected print: its cost and traded value are the truth's, on the fill session."""
    bad, truth = badprint_world(when).run(), badprint_world(None).run()
    for got, want in zip(session_cost_terms(bad), session_cost_terms(truth), strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=0.0)
    assert session_cost_terms(bad)[0][1] > 0.0  # the fill session's row
