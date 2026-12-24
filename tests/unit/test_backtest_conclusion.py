"""The conclusion of a backtest result: the figures behind its sentences (bars, bounds, the detectable gain, the
years a smaller gain would need) and the Sharpe a sheet needs before it runs."""

from __future__ import annotations

import math

import pytest

from quant_lab.backtest import conclusion as cm
from quant_lab.backtest.conclusion import Leg, figures, leg_of, sharpe_needed
from quant_lab.stats import sidak_level

Z95 = 1.6448536269514722
Z80 = 0.8416212335729143


def leg(**over) -> Leg:
    base = {
        "kind": "registered",
        "quantity": "excess_return",
        "direction": "greater",
        "threshold": 0.0,
        "estimate": 2e-4,
        "se": 1e-4,
        "nu": None,
        "n": 2520,
        "corrected_p": 0.02,
        "count": 1.0,
        "count_kind": "n_eff",
        "tries": 1,
        "reference": "cash",
        "units": "return per session",
    }
    base.update(over)
    return Leg(**base)


def test_figures_normal_closed_form():
    f = figures(leg(), useful_gain=0.01, volatility_annual=None)
    assert f.corrected_level == pytest.approx(0.05)
    assert f.crit == pytest.approx(1.644854, abs=1e-6)
    assert f.detectable == pytest.approx((Z95 + Z80) * 1e-4)
    assert f.noise_annual == pytest.approx(0.0252)
    assert f.years == 10.0
    assert f.detectable_over_noise == pytest.approx(2.486475, abs=1e-6)
    assert f.bar_annual == pytest.approx(Z95 * 1e-4 * 252)
    assert f.upper_annual == pytest.approx((2e-4 + Z95 * 1e-4) * 252)
    assert f.lower_annual is None
    assert f.sharpe_annual == pytest.approx(2e-4 / (1e-4 * math.sqrt(2520)) * math.sqrt(252))
    assert f.detectable_sharpe == pytest.approx(f.detectable / (1e-4 * math.sqrt(2520)) * math.sqrt(252))


def test_sidak_count_raises_level():
    one = figures(leg(), useful_gain=0.01, volatility_annual=None)
    f = figures(leg(count=12.0), useful_gain=0.01, volatility_annual=None)
    assert f.corrected_level == pytest.approx(sidak_level(0.05, 12))
    assert f.crit > one.crit and f.detectable > one.detectable
    over = figures(leg(count=12.0), useful_gain=0.01, volatility_annual=None, count=1.0)
    assert over.corrected_level == pytest.approx(0.05)


def _leg_for(detectable_annual: float, observed_annual: float, years: float = 10.0) -> Leg:
    """A normal-case leg whose 80 %-power detectable gain is ``detectable_annual`` over ``years``."""
    n = round(years * 252)
    se = detectable_annual / 252 / (Z95 + Z80)
    return leg(estimate=observed_annual / 252, se=se, n=n)


def test_years_needed_scaling():
    f = figures(
        _leg_for(0.06, 0.03), useful_gain=0.01, volatility_annual=0.08
    )  # 0.03 is below the bar (0.040)
    assert f.detectable_annual == pytest.approx(0.06)
    assert f.bar_annual == pytest.approx(0.06 * Z95 / (Z95 + Z80))
    assert f.target_annual == pytest.approx(0.03)
    assert f.years_needed == pytest.approx(40.0)
    assert f.volatility_needed == pytest.approx(0.08 * 0.03 / 0.06)
    assert not f.years_needed_over_cap
    assert figures(_leg_for(0.06, 0.03), useful_gain=0.01, volatility_annual=None).volatility_needed is None
    small = figures(_leg_for(0.06, 0.005), useful_gain=0.01, volatility_annual=0.08)
    assert small.target_annual == pytest.approx(0.01)
    assert small.years_needed is None and small.years_needed_over_cap  # 360 years, beyond the cap
    assert small.volatility_needed is None
    cleared = figures(_leg_for(0.06, 0.07), useful_gain=0.01, volatility_annual=0.08)
    assert cleared.years_needed is None and not cleared.years_needed_over_cap


def test_years_needed_never_at_or_below_the_years_used():
    f = figures(_leg_for(0.06, 0.059), useful_gain=0.01, volatility_annual=0.08)  # clears the bar
    assert f.years_needed is None
    g = figures(
        _leg_for(0.06, 0.03, years=10.0), useful_gain=0.065, volatility_annual=None
    )  # target above detectable
    assert g.years_needed is None and not g.years_needed_over_cap


def test_bounds_by_direction():
    less = figures(leg(direction="less", estimate=-2e-4), useful_gain=0.01, volatility_annual=None)
    assert less.upper_annual is None
    assert less.lower_annual == pytest.approx((-2e-4 - Z95 * 1e-4) * 252)
    assert less.bar_annual == pytest.approx(-Z95 * 1e-4 * 252)
    two = figures(leg(direction="two_sided"), useful_gain=0.01, volatility_annual=None)
    z975 = 1.959963984540054
    assert two.crit == pytest.approx(z975, abs=1e-9)
    assert two.upper_annual == pytest.approx((2e-4 + z975 * 1e-4) * 252)
    assert two.lower_annual == pytest.approx((2e-4 - z975 * 1e-4) * 252)
    shifted = figures(leg(threshold=1e-4), useful_gain=0.01, volatility_annual=None)
    base = figures(leg(), useful_gain=0.01, volatility_annual=None)
    assert shifted.bar_annual - base.bar_annual == pytest.approx(0.0252)
    assert shifted.upper_annual == pytest.approx(base.upper_annual)


def test_signal_link_has_no_year():
    f = figures(leg(quantity="signal_link", reference="not_a_return", units="rank correlation"),
                useful_gain=0.01, volatility_annual=0.08)  # fmt: skip
    for name in ("bar_annual", "upper_annual", "lower_annual", "detectable_annual", "noise_annual",
                 "target_annual", "years_needed", "volatility_needed", "detectable_sharpe", "sharpe_annual"):  # fmt: skip
        assert getattr(f, name) is None, name
    assert f.detectable == pytest.approx((Z95 + Z80) * 1e-4)
    assert not f.years_needed_over_cap


def test_no_figures_without_a_finite_se():
    f = figures(leg(se=0.0, estimate=0.0), useful_gain=0.01, volatility_annual=None)
    assert f.detectable is None and f.bar_annual is None and f.years_needed is None
    assert f.corrected_level == pytest.approx(0.05) and f.years == 10.0


def test_sharpe_needed_values():
    assert sharpe_needed(14, 12, "greater") == pytest.approx(0.92791, abs=1e-3)
    assert sharpe_needed(10, 1, "greater") == pytest.approx((Z95 + Z80) / math.sqrt(10), abs=1e-9)
    assert sharpe_needed(10, 1, "greater") == pytest.approx(0.78629, abs=1e-4)
    assert sharpe_needed(10, 20, "greater") == pytest.approx(1.15133, abs=1e-3)
    assert sharpe_needed(10, 1, "two_sided") > sharpe_needed(10, 1, "greater")
    assert sharpe_needed(10, 12, "greater") > sharpe_needed(10, 1, "greater")


def test_sentence_formatting_constants():
    assert cm.SENTENCE_PCT_DECIMALS == 1 and cm.SENTENCE_SHARPE_DECIMALS == 2
    assert cm.YEARS_NEEDED_CAP == 100


# --- the leg of a stored result -------------------------------------------------------------------------------


def _body(w, s):
    return w.real(s, ledger=None).result.model_dump(by_alias=True, mode="json")


@pytest.fixture(scope="module")
def three_bodies():
    from backtest_world import index_book_world

    w = index_book_world(gross=1.0, years=3, drift_annual=0.08, selection_annual=0.05, n_names=30,
                         idio_annual=0.05)  # fmt: skip
    neutral = _body(w, w.sheet(portfolio={"threshold": {"long_above": 0.5, "short_below": 0.5}}))
    full_n = _body(w, w.sheet(seed=2, evaluation={"net_leg": {"against": "cash"}}))
    net = _body(w, w.sheet(seed=3))
    return {"registered": neutral, "full_n": full_n, "net_leg": net}


def test_figures_match_stored_mde_on_each_leg(three_bodies):
    for kind, b in three_bodies.items():
        lg = leg_of(b)
        assert lg is not None and lg.kind == kind, kind
        q = b["hypothesis"]["quantity"]
        trials = b["search"]["trials"]
        assert lg.count == (trials["n"] if kind != "registered" else trials["n_eff"]), kind
        assert lg.count_kind == ("variants" if kind != "registered" else "n_eff")
        assert lg.tries == b["search"]["counts"]["family_variants"]
        f = figures(lg, useful_gain=0.01, volatility_annual=None)
        stored = b["mde"][q]
        assert f.corrected_level == pytest.approx(stored["level"], rel=1e-12), kind
        if stored["value"] is None:
            assert f.detectable is None, kind
        else:
            assert f.detectable == pytest.approx(stored["value"], rel=1e-12), kind
    q = "excess_return"
    assert all(
        b["mde"][q]["value"] is not None for b in three_bodies.values()
    )  # the comparison is not vacuous
    assert leg_of(three_bodies["net_leg"]).reference == "matched_book"
    assert leg_of(three_bodies["full_n"]).reference == "cash"


def test_leg_of_none_without_hypothesis(three_bodies):
    b = dict(three_bodies["registered"], hypothesis=None)
    assert leg_of(b) is None
    assert leg_of(dict(three_bodies["registered"], registered=None)) is None


def test_result_leg_of_delegates(three_bodies):
    from quant_lab.backtest.result import StrategyResult, _leg_of

    for kind, b in three_bodies.items():
        assert _leg_of(StrategyResult.model_validate(b))[0] == kind == cm.leg_kind(b)
