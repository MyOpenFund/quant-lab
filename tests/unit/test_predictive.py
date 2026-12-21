"""The Amihud-Hurvich (2004) reduced-bias predictive slope, eqs. (7) and (10)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy.stats import norm

from predictive_world import stambaugh_world
from quant_lab.errors import QuantLabError
from quant_lab.stats import AH_MIN_N, PredictiveResult, ah_statistic_series, amihud_hurvich, ols_hac

# n = 6 pairs; the values below were computed independently with statsmodels OLS, step by step.
X6 = np.array([0.5, 1.1, 0.7, 1.6, 1.2, 2.0, 1.5])
Y6 = np.array([0.3, -0.4, 0.8, -0.1, 0.6, -0.5])
RHO6 = 0.11302475780409005
VAR_RHO6 = 0.16069224984676303
SE_AUG6 = 0.1558109019429452
BETA_C6 = -0.36631485743010356
PHI6 = 0.8318118888985024
SE6 = 0.6039704447083845
BETA_OLS6 = -0.6447793326157164


def _world(T=260, rho=0.9, corr=-0.5, beta=0.0, seed=7):
    return stambaugh_world(T, rho, corr, beta, rng=np.random.default_rng(seed))


def test_ah_steps_by_hand():
    r = amihud_hurvich(Y6, X6, min_n=6)
    rho = RHO6
    assert r.n == 6 and r.reason is None and r.se_method == "ols"
    assert r.rho_hat == pytest.approx(rho, rel=1e-12)
    assert r.rho_c == pytest.approx(rho + (1 + 3 * rho) / 6 + 3 * (1 + 3 * rho) / 36, rel=1e-12)
    assert r.beta_ols == pytest.approx(BETA_OLS6, rel=1e-12)
    assert r.beta_c == pytest.approx(BETA_C6, rel=1e-12)
    assert r.phi == pytest.approx(PHI6, rel=1e-12)
    assert r.se**2 == pytest.approx(r.phi**2 * (1 + 3 / 6 + 9 / 36) ** 2 * VAR_RHO6 + SE_AUG6**2, rel=1e-12)
    assert r.se == pytest.approx(SE6, rel=1e-12)
    assert r.t == pytest.approx(BETA_C6 / SE6, rel=1e-12)
    assert r.p == pytest.approx(2 * norm.sf(abs(r.t)), rel=1e-12)
    assert r.p_one_sided["greater"] == pytest.approx(norm.sf(r.t), rel=1e-12)
    assert r.p_one_sided["less"] == pytest.approx(norm.cdf(r.t), rel=1e-12)


def test_ah_is_the_augmented_regression_on_v_c():
    # v_c = x_t - theta_c - rho_c * x_{t-1} with the paper's theta_c = (1 - rho_c) * mean(x_1..x_n), (E3.2):
    # the regression of y on (1, x_{t-1}, v_c) is what amihud_hurvich reports (theta_c is absorbed by the
    # intercept).
    r = amihud_hurvich(Y6, X6, min_n=6)
    v = X6[1:] - (1 - r.rho_c) * X6[1:].mean() - r.rho_c * X6[:-1]
    b, *_ = np.linalg.lstsq(np.c_[np.ones(6), X6[:-1], v], Y6, rcond=None)
    assert (r.beta_c, r.phi) == pytest.approx((b[1], b[2]), rel=1e-12)


def test_ah_default_minimum_is_twenty_pairs():
    assert AH_MIN_N == 20
    r = amihud_hurvich(Y6, X6)
    assert r.reason == "too_few_observations" and math.isnan(r.se) and math.isnan(r.p)
    y, x = _world(T=20, rho=0.3)
    assert amihud_hurvich(y, x).reason is None
    assert amihud_hurvich(y[:19], x[:20]).reason == "too_few_observations"


def test_ah_rho_c_at_or_above_one_is_not_enough_data():
    rng = np.random.default_rng(3)
    rw = np.cumsum(np.r_[0.0, 1.0 + 0.1 * rng.standard_normal(100)])  # random walk with a large drift
    y = rng.standard_normal(100)
    r = amihud_hurvich(y, rw)
    assert r.rho_c >= 1 and r.reason == "not_enough_data"
    assert math.isnan(r.p) and math.isnan(r.se) and math.isnan(r.t)
    assert all(math.isnan(v) for v in r.p_one_sided.values())
    # beta_c and rho_c are still returned, so bias can be measured over every world
    assert math.isfinite(r.beta_c) and math.isfinite(r.beta_ols) and math.isfinite(r.phi)


def test_ah_ewc_option_changes_only_the_augmented_se():
    y, x = _world()
    a, b = amihud_hurvich(y, x), amihud_hurvich(y, x, se="ewc")
    assert a.beta_c == b.beta_c and a.phi == b.phi and a.rho_c == b.rho_c and a.se != b.se
    assert b.se_method == "ewc"
    v = x[1:] - (1 - a.rho_c) * x.mean() - a.rho_c * x[:-1]
    se_ewc = ols_hac(y, np.c_[np.ones(y.size), x[:-1], v], lrv="ewc").bse[1]
    term = a.se**2 - _se_aug_ols(y, x, v) ** 2  # phi^2 * Var(rho_c), shared by both options
    assert b.se**2 == pytest.approx(term + se_ewc**2, rel=1e-10)


def _se_aug_ols(y, x, v):
    X = np.c_[np.ones(y.size), x[:-1], v]
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    return math.sqrt(r @ r / (y.size - 3) * np.linalg.inv(X.T @ X)[1, 1])


def test_ah_statistic_series_mean_is_the_slope():
    y, x = _world()
    z = ah_statistic_series(y, x)
    assert z.shape == y.shape
    assert z.mean() == pytest.approx(amihud_hurvich(y, x).beta_c, abs=1e-12)
    assert ah_statistic_series(Y6, X6).mean() == pytest.approx(BETA_C6, abs=1e-12)


def test_ah_zero_variance():
    y, _ = _world(T=40)
    r = amihud_hurvich(y, np.ones(41))
    assert r.reason == "zero_variance" and math.isnan(r.p)
    _, x = _world(T=40, rho=0.5)
    r = amihud_hurvich(np.full(40, 0.01), x)
    assert r.reason == "zero_variance" and math.isnan(r.p)
    assert np.isnan(ah_statistic_series(y, np.ones(41))).all()


def test_ah_refusals():
    y, x = _world(T=40)
    with pytest.raises(QuantLabError, match=r"\[length_mismatch\]"):
        amihud_hurvich(y, x[:-1])
    with pytest.raises(QuantLabError, match=r"\[missing_values\]"):
        amihud_hurvich(np.r_[np.nan, y[1:]], x)
    with pytest.raises(QuantLabError, match=r"\[non_finite\]"):
        amihud_hurvich(np.r_[np.inf, y[1:]], x)
    with pytest.raises(QuantLabError, match=r"\[invalid_parameter\]"):
        amihud_hurvich(y, x, se="nw")
    with pytest.raises(QuantLabError, match=r"\[invalid_parameter\]"):
        amihud_hurvich(y, x, min_n=3)
    with pytest.raises(QuantLabError, match=r"\[length_mismatch\]"):
        ah_statistic_series(y, x[:-1])


def test_ah_result_is_json_safe_and_discloses_assumptions():
    y, x = _world()
    r = amihud_hurvich(y, x)
    assert isinstance(r, PredictiveResult)
    d = json.loads(json.dumps(r.to_dict()))
    assert d["se_method"] == "ols" and d["n"] == 260 and set(d["p_one_sided"]) == {"greater", "less"}
    assert set(r.assumptions) == {
        "stationary_ar1_predictor",
        "non_overlapping_one_period_returns",
        "iid_errors",
    }
    rng = np.random.default_rng(3)
    rw = np.cumsum(np.r_[0.0, 1.0 + 0.1 * rng.standard_normal(100)])
    d = amihud_hurvich(rng.standard_normal(100), rw).to_dict()
    assert d["p"] is None and d["se"] is None and d["beta_c"] is not None


def test_ah_finds_a_real_slope():
    y, x = _world(T=520, rho=0.95, corr=-0.9, beta=0.1, seed=11)
    r = amihud_hurvich(y, x)
    assert r.reason is None and r.p_one_sided["greater"] < 0.01


@pytest.mark.parametrize("L, s", [(1e12, 1e10), (3e7, 1.0), (3.0, 1e-7), (0.0, 1e8)])
def test_ah_invariant_to_the_scores_level_and_units(L, s):
    y, x0 = stambaugh_world(260, 0.95, -0.9, rng=np.random.default_rng(0))
    xm = L + s * x0
    # the scores the moved series actually holds once rounded (at L = 3, s = 1e-7 rounding alone moves x by
    # about 1e-8 relative); the comparison is then on the algorithm, not on the inputs' representation
    x = (xm - L) / s
    base, moved = amihud_hurvich(y, x), amihud_hurvich(y, xm)
    assert base.reason is None and moved.reason == base.reason
    assert moved.t == pytest.approx(base.t, rel=1e-8)
    assert moved.beta_c * s == pytest.approx(base.beta_c, rel=1e-8)
    assert moved.rho_c == pytest.approx(base.rho_c, rel=1e-8)
    ewc, ewc_moved = amihud_hurvich(y, x, se="ewc"), amihud_hurvich(y, xm, se="ewc")
    assert ewc_moved.t == pytest.approx(ewc.t, rel=1e-8)
    z, z_moved = ah_statistic_series(y, x), ah_statistic_series(y, xm)
    assert z_moved * s == pytest.approx(z, rel=1e-6, abs=1e-8 * np.abs(z).max())


@pytest.mark.parametrize("x", [np.arange(41.0), 1.05 ** np.arange(41.0)], ids=["trend", "explosive"])
def test_ah_trend_or_explosive_score_is_not_enough_data(x):
    y = np.random.default_rng(5).standard_normal(40)
    r = amihud_hurvich(y, x)
    assert r.reason == "not_enough_data" and r.rho_c >= 1 and math.isnan(r.p)


def test_ah_rho_c_at_or_below_minus_one_is_not_enough_data():
    rng = np.random.default_rng(9)
    x = (-1.0) ** np.arange(61) * (1.0 + 0.01 * rng.standard_normal(61))  # alternating: rho_hat about -1
    r = amihud_hurvich(rng.standard_normal(60), x)
    assert r.rho_hat < -0.95 and r.rho_c <= -1 and r.reason == "not_enough_data" and math.isnan(r.p)


def test_ah_tails_have_the_sign_of_the_slope():
    # a positive true slope: `greater` is 1 - Phi(t), small; `less` is Phi(t), near 1
    y, x = _world(T=520, rho=0.5, corr=0.0, beta=0.5, seed=13)
    r = amihud_hurvich(y, x)
    assert r.t > 3
    assert (
        r.p_one_sided["greater"] == pytest.approx(norm.sf(r.t), rel=1e-12) and r.p_one_sided["greater"] < 0.01
    )
    assert r.p_one_sided["less"] > 0.99
