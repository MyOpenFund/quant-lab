"""Multiplicity and power: Sidak with an effective number of trials, the probabilistic and deflated
Sharpe ratios (Bailey and Lopez de Prado 2012, 2014) and the minimum detectable effect."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy import stats as sps
from scipy.stats import norm

from quant_lab.errors import QuantLabError, QuantLabWarning
from quant_lab.stats import (
    DSRResult,
    SharpeMoments,
    deflated_sharpe,
    effective_n,
    expected_max_sharpe,
    mde_sharpe,
    mde_t,
    power_noncentral_t,
    psr,
    sharpe_moments,
    sharpe_se,
    sidak,
    sidak_level,
)
from quant_lab.stats.sharpe import EULER_GAMMA, raw_sr0_factor

PAPER = SharpeMoments(sr=2.5 / math.sqrt(250), T=1250, skew=-3.0, kurt=10.0)
M = SharpeMoments(sr=0.08, T=500, skew=-0.5, kurt=5.0)


# --- deflated and probabilistic Sharpe ---------------------------------------------------------------


def test_dsr_replicates_the_paper_example():
    # Bailey and Lopez de Prado (2014), numerical example pp. 9-10: N = 100, V = 1/2 annualised,
    # T = 1250, SR = 2.5 annualised, skew -3, kurtosis 10 -> SR0 = 0.1132, DSR = 0.9004.
    r = deflated_sharpe(PAPER, trial_var=0.5 / 250, n_eff=100)
    assert isinstance(r, DSRResult)
    assert round(r.sr0, 4) == 0.1132 and round(r.dsr, 4) == 0.9004
    assert r.label == "dsr" and not r.floor_applied and not r.sr0_clipped and r.reason is None
    assert r.trial_var_used == pytest.approx(0.002) and r.n_eff == 100


def test_expected_max_sharpe_is_the_paper_formula():
    v, n = 0.002, 100
    expected = math.sqrt(v) * (
        (1 - EULER_GAMMA) * norm.ppf(1 - 1 / n) + EULER_GAMMA * norm.ppf(1 - 1 / (n * math.e))
    )
    assert expected_max_sharpe(v, n) == pytest.approx(expected, rel=1e-12)
    assert EULER_GAMMA == pytest.approx(0.5772156649015329, abs=1e-15)


def test_psr_at_one_trial():
    r = deflated_sharpe(M, trial_var=0.01, n_eff=1)
    assert r.label == "psr" and r.dsr == pytest.approx(psr(M, 0.0)) and r.sr0 == 0.0
    assert expected_max_sharpe(0.01, 1) == 0.0


def test_dsr_clip_near_one():
    # N_eff = 1.05 gives a negative expected maximum (about -0.48 sqrt(V)); it is clipped at 0.
    assert raw_sr0_factor(1.05) == pytest.approx(-0.4835, abs=1e-4)
    assert expected_max_sharpe(0.01, 1.05) == 0.0
    r = deflated_sharpe(M, trial_var=0.01, n_eff=1.05)
    assert r.sr0 == 0.0 and r.sr0_clipped and r.label == "dsr"
    assert r.dsr <= psr(M, 0.0)
    assert r.dsr == pytest.approx(psr(M, 0.0))


def test_sr0_sign_change_near_1_3():
    assert raw_sr0_factor(1.25) < 0 < raw_sr0_factor(1.35)
    assert expected_max_sharpe(0.01, 1.35) > 0


def test_near_identical_variants_cannot_beat_psr():
    # Two near-identical variants: V ~ 0 and N_eff ~ 1; the floor and the clip keep DSR <= PSR(0).
    for n_eff in (1.0, 1.001, 1.1, 1.28, 1.3, 2.0, 10.0):
        r = deflated_sharpe(M, trial_var=0.0, n_eff=n_eff)
        assert r.dsr <= psr(M, 0.0) + 1e-15 and r.sr0 >= 0.0


def test_n_eff_enters_as_a_real_number():
    a = deflated_sharpe(M, trial_var=0.01, n_eff=7.5).sr0
    assert (
        deflated_sharpe(M, trial_var=0.01, n_eff=7).sr0 < a < deflated_sharpe(M, trial_var=0.01, n_eff=8).sr0
    )


def test_trial_variance_floor():
    r = deflated_sharpe(SharpeMoments(0.05, 500, 0.0, 3.0), trial_var=1e-9, n_eff=10)
    assert r.floor_applied and r.trial_var_used == pytest.approx(1 / 500)


def test_trial_variance_none_is_the_floor():
    r = deflated_sharpe(SharpeMoments(0.05, 500, 0.0, 3.0), trial_var=None, n_eff=10)
    assert r.floor_applied and r.trial_var_used == pytest.approx(1 / 500)


def test_trial_variance_floor_on_another_length():
    r = deflated_sharpe(SharpeMoments(0.05, 500, 0.0, 3.0), trial_var=None, n_eff=10, T_floor=250)
    assert r.trial_var_used == pytest.approx(1 / 250)


def test_psr_normal_case_closed_form():
    assert psr(SharpeMoments(0.1, 101, 0.0, 3.0)) == pytest.approx(
        norm.cdf(0.1 * 10 / math.sqrt(1 + 0.5 * 0.01))
    )


def test_psr_uses_the_observed_sharpe_in_the_denominator():
    m = SharpeMoments(0.1, 101, -1.0, 6.0)
    den = math.sqrt(1 + 1.0 * 0.1 + 5 / 4 * 0.01)
    assert psr(m, 0.03) == pytest.approx(norm.cdf((0.1 - 0.03) * 10 / den))
    assert sharpe_se(m, 0.1) == pytest.approx(den / 10)


def test_degenerate_moments_give_nan_with_a_reason():
    # 1 - skew * sr + (kurt - 1) / 4 * sr^2 <= 0: reported, never clipped.
    m = SharpeMoments(sr=1.0, T=100, skew=3.0, kurt=1.0)
    assert math.isnan(psr(m)) and math.isnan(sharpe_se(m, 1.0))
    r = deflated_sharpe(m, trial_var=0.01, n_eff=10)
    assert math.isnan(r.dsr) and r.reason == "degenerate_moments"


def test_impossible_raw_moments_are_degenerate():
    # kurt < 1 + skew^2 has no distribution: here an excess kurtosis of 0 passed as kurt.
    m = SharpeMoments(0.1, 250, 0.0, 0.0)
    assert m.degenerate_reason == "degenerate_moments"
    assert math.isnan(psr(m)) and math.isnan(sharpe_se(m, 0.1)) and math.isnan(mde_sharpe(m, 0.0))
    r = deflated_sharpe(m, trial_var=0.01, n_eff=10)
    assert math.isnan(r.dsr) and r.reason == "degenerate_moments"
    # The paper's example sits exactly on the bound (10 = 1 + 9) and stays valid.
    assert PAPER.degenerate_reason is None and math.isfinite(psr(PAPER))
    just_below = SharpeMoments(PAPER.sr, PAPER.T, -3.0, 10.0 * (1 - 1e-6))
    assert just_below.degenerate_reason == "degenerate_moments"


def test_sharpe_moments_built_with_one_observation():
    m = SharpeMoments(0.1, 1, 0.0, 3.0)
    assert m.degenerate_reason == "too_few_observations" and math.isnan(psr(m))
    assert deflated_sharpe(m, trial_var=0.01, n_eff=3).reason == "too_few_observations"


def test_mde_sharpe_with_a_non_finite_sharpe():
    m = SharpeMoments(math.nan, 100, 0.0, 3.0)
    assert math.isnan(mde_sharpe(m, 0.05)) and m.degenerate_reason == "degenerate_moments"
    assert deflated_sharpe(m, trial_var=0.01, n_eff=3).reason == "degenerate_moments"


def test_sr0_factor_keeps_its_digits_at_large_n():
    # Phi^-1 of the upper tail: 1 - 1/N in floating point would lose the digits (and be 1.0 at 1e18).
    got = raw_sr0_factor(1e15)
    assert got == pytest.approx(8.012394087828731, rel=1e-12)
    for p in (1e-15, 1 / (1e15 * math.e)):
        assert norm.sf(norm.isf(p)) == pytest.approx(p, rel=1e-12)
    assert expected_max_sharpe(1.0, 1e15) == pytest.approx(got, rel=1e-12)
    assert math.isfinite(raw_sr0_factor(1e18)) and raw_sr0_factor(1e18) > got


def test_clipped_sr0_is_a_plain_zero():
    v = expected_max_sharpe(0.0, 1.05)
    assert v == 0.0 and math.copysign(1.0, v) == 1.0
    r = deflated_sharpe(M, trial_var=0.0, n_eff=1.05)
    assert r.sr0_clipped and math.copysign(1.0, r.sr0) == 1.0


def test_sharpe_moments_estimators():
    x = np.random.default_rng(3).standard_t(5, size=400) * 0.01 + 0.001
    m = sharpe_moments(x)
    assert m.sr == pytest.approx(x.mean() / x.std(ddof=1))
    assert m.skew == pytest.approx(sps.skew(x, bias=True))
    assert m.kurt == pytest.approx(sps.kurtosis(x, fisher=False, bias=True))
    assert m.T == 400 and m.reason is None and m.dropped == 0


def test_sharpe_moments_drop_and_count_nan():
    m = sharpe_moments([0.01, np.nan, -0.02, 0.03, np.nan, 0.005])
    assert m.T == 4 and m.dropped == 2


def test_sharpe_moments_zero_variance():
    m = sharpe_moments(np.full(50, 0.001))
    assert math.isnan(m.sr) and m.reason == "zero_variance" and m.T == 50
    assert math.isnan(psr(m))
    r = deflated_sharpe(m, trial_var=0.01, n_eff=5)
    assert math.isnan(r.dsr) and r.reason == "zero_variance"


@pytest.mark.parametrize("x", [[], [0.01]])
def test_sharpe_moments_fewer_than_two(x):
    m = sharpe_moments(x)
    assert math.isnan(m.sr) and m.reason == "too_few_observations"
    assert math.isnan(deflated_sharpe(m, trial_var=None, n_eff=3).dsr)


def test_sharpe_moments_to_dict_is_json_safe():
    d = sharpe_moments(np.full(5, 0.0)).to_dict()
    assert d["sr"] is None and d["reason"] == "zero_variance"
    d = deflated_sharpe(PAPER, trial_var=0.002, n_eff=100).to_dict()
    assert d["label"] == "dsr" and round(d["dsr"], 4) == 0.9004


@pytest.mark.parametrize(
    "kwargs",
    [
        {"trial_var": -0.1, "n_eff": 3},
        {"trial_var": math.inf, "n_eff": 3},
        {"trial_var": 0.01, "n_eff": 0.5},
        {"trial_var": 0.01, "n_eff": math.nan},
        {"trial_var": 0.01, "n_eff": 3, "T_floor": 0},
    ],
)
def test_deflated_sharpe_refusals(kwargs):
    with pytest.raises(QuantLabError, match="invalid_parameter"):
        deflated_sharpe(M, **kwargs)


def test_sharpe_moments_refuse_infinite_values():
    with pytest.raises(QuantLabError, match="non_finite"):
        sharpe_moments([0.1, math.inf, 0.2])


# --- Sidak and the effective number of trials ---------------------------------------------------------


def test_sidak_closed_form_and_level():
    assert sidak(0.01, 5) == pytest.approx(1 - 0.99**5)
    assert sidak_level(0.05, 5) == pytest.approx(1 - 0.95**0.2)


def test_sidak_round_trip_and_endpoints():
    lvl = sidak_level(0.05, 7.3)
    assert sidak(lvl, 7.3) == pytest.approx(0.05)
    assert sidak(0.03, 1) == pytest.approx(0.03) and sidak_level(0.05, 1) == pytest.approx(0.05)
    assert sidak(0.0, 9) == 0.0 and sidak(1.0, 9) == 1.0
    assert sidak(1e-14, 10) == pytest.approx(1e-13, rel=1e-6)  # no cancellation at tiny p
    assert math.isnan(sidak(math.nan, 3))


@pytest.mark.parametrize(
    "args", [(-0.1, 3), (1.1, 3), (0.01, 0.9), (0.01, math.nan), (0.01, math.inf), (True, 3)]
)
def test_sidak_refusals(args):
    with pytest.raises(QuantLabError, match="invalid_parameter"):
        sidak(*args)


@pytest.mark.parametrize("args", [(0.0, 3), (1.0, 3), (0.05, 0.5)])
def test_sidak_level_refusals(args):
    with pytest.raises(QuantLabError, match="invalid_parameter"):
        sidak_level(*args)


def test_effective_n_endpoints():
    assert effective_n(0.0, 7) == 7 and effective_n(1.0, 7) == 1 and effective_n(-0.2, 7) == 7
    assert effective_n(1.3, 7) == 1 and effective_n(0.5, 7) == pytest.approx(4.0)
    assert effective_n(0.9, 1) == 1


def test_effective_n_more_trials_than_observations_warns():
    with pytest.warns(QuantLabWarning, match=r"\[n_eff_unreliable\]"):
        assert effective_n(0.2, 300, T=250) == pytest.approx(0.2 + 0.8 * 300)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        effective_n(0.2, 250, T=250)
        effective_n(0.2, 300)


@pytest.mark.parametrize("args", [(math.nan, 3), (0.1, 0), (0.1, 2.5), (0.1, True)])
def test_effective_n_refusals(args):
    with pytest.raises(QuantLabError, match="invalid_parameter"):
        effective_n(*args)


# --- minimum detectable effect ------------------------------------------------------------------------


def _exact_power(delta, nu, a, sided="one"):
    if sided == "one":
        return sps.nct.sf(sps.t.ppf(1 - a, nu), nu, delta)
    c = sps.t.ppf(1 - a / 2, nu)
    return sps.nct.sf(c, nu, delta) + np.nan_to_num(sps.nct.sf(c, nu, -delta))


def test_mde_t_form():
    # the normal limit is the closed form (z_{1-a} + z_power) se; two-sided adds the far tail's tiny power
    assert mde_t(1.0, None, 0.05) == pytest.approx(norm.ppf(0.95) + norm.ppf(0.80), abs=1e-9)
    assert mde_t(1.0, None, 0.05, power=0.9) == pytest.approx(norm.ppf(0.95) + norm.ppf(0.90), abs=1e-9)
    closed = 2.0 * (norm.ppf(0.975) + norm.ppf(0.80))
    assert mde_t(2.0, None, 0.05, sided="two") == pytest.approx(closed, rel=1e-5)
    assert mde_t(2.0, None, 0.05, sided="two") < closed
    # on t(nu) it is solved on the noncentral t, close to the closed form at many degrees of freedom
    assert mde_t(2.0, 60, 0.05) == pytest.approx(2.0 * (sps.t.ppf(0.95, 60) + sps.t.ppf(0.80, 60)), rel=0.01)
    assert mde_t(2.0, 60, 0.05) < 2.0 * (sps.t.ppf(0.95, 60) + sps.t.ppf(0.80, 60))


def test_mde_has_eighty_percent_power():
    # 4,000 iid normal samples of n = 120 at mean = MDE, one-sided 5 %.
    n, sigma = 120, 1.0
    mde = mde_t(sigma / math.sqrt(n), n - 1, 0.05)
    x = np.random.default_rng(20261221).standard_normal((4000, n)) * sigma + mde
    t = x.mean(axis=1) / (x.std(axis=1, ddof=1) / math.sqrt(n))
    reject_rate = float((t > sps.t.ppf(0.95, n - 1)).mean())
    assert 0.78 <= reject_rate <= 0.82


@pytest.mark.parametrize("nu", [2, 3, 5, 6, 10, 15, 30, 119, 1000])
@pytest.mark.parametrize("sided", ["one", "two"])
def test_mde_t_has_the_stated_noncentral_t_power(nu, sided):
    # the exact power at the MDE is P(t'(nu, delta) beyond the critical value): the stated 0.80, also at the
    # corrected levels and few degrees of freedom where the closed form gave 0.70 (nu 2, a* 0.005)
    for a in (0.05, 0.005):
        assert _exact_power(mde_t(1.0, nu, a, sided=sided), nu, a, sided) == pytest.approx(0.80, abs=1e-6)


@pytest.mark.parametrize("nu", [2, 3, 6, 15])
def test_mde_power_holds_at_few_dof(nu):
    se, level = 1.0, 0.005
    assert power_noncentral_t(mde_t(se, nu, level, power=0.8), se, nu, level) == pytest.approx(
        0.80, abs=0.005
    )


def test_power_noncentral_t():
    assert power_noncentral_t(0.0, 1.0, 30, 0.05) == pytest.approx(0.05)
    assert power_noncentral_t(2.5, 1.0, 30, 0.05) == pytest.approx(_exact_power(2.5, 30, 0.05))
    assert power_noncentral_t(2.5, 1.0, 30, 0.05, sided="two") == pytest.approx(
        _exact_power(2.5, 30, 0.05, "two")
    )
    assert power_noncentral_t(2.5, 1.0, None, 0.05) == pytest.approx(norm.sf(norm.ppf(0.95) - 2.5))
    with pytest.raises(QuantLabError, match="invalid_parameter"):
        power_noncentral_t(1.0, 0.0, 30, 0.05)


def test_mde_at_the_corrected_level_is_larger():
    assert mde_t(1.0, 60, sidak_level(0.05, 10)) > mde_t(1.0, 60, 0.05)


def test_mde_degenerate_se():
    assert mde_t(0.0, 60, 0.05) == 0.0 and math.isnan(mde_t(math.nan, 60, 0.05))


@pytest.mark.parametrize(
    "args, kwargs",
    [
        ((-1.0, 60, 0.05), {}),
        ((True, 60, 0.05), {}),
        ((1.0, 0, 0.05), {}),
        ((1.0, 60, 0.0), {}),
        ((1.0, 60, 0.05), {"power": 1.0}),
        ((1.0, 60, 0.05), {"sided": "both"}),
        ((1.0, 60, 0.5), {"power": 0.4}),
    ],
)
def test_mde_t_refusals(args, kwargs):
    with pytest.raises(QuantLabError, match="invalid_parameter"):
        mde_t(*args, **kwargs)


def test_mde_sharpe_is_decision_seven():
    r = deflated_sharpe(PAPER, trial_var=0.002, n_eff=100)
    got = mde_sharpe(PAPER, r.sr0)
    assert got == pytest.approx(r.sr0 + (norm.ppf(0.95) + norm.ppf(0.80)) * sharpe_se(PAPER, r.sr0))
    assert got > r.sr0


def test_mde_sharpe_refusals():
    with pytest.raises(QuantLabError, match="invalid_parameter"):
        mde_sharpe(PAPER, 0.1, level=1.0)


def test_mde_t_refuses_an_effect_it_did_not_solve(monkeypatch):
    from quant_lab.stats import power

    monkeypatch.setattr(power, "brentq", lambda f, a, b, **kw: 0.5 * (a + b))  # a wrong root
    with pytest.raises(QuantLabError, match="invalid_parameter"):
        mde_t(1.0, 10, 0.05)

    def boom(*a, **kw):
        raise ValueError("f(a) and f(b) must have different signs")

    monkeypatch.setattr(power, "brentq", boom)
    with pytest.raises(QuantLabError, match="not solved"):
        mde_t(1.0, 10, 0.05)
