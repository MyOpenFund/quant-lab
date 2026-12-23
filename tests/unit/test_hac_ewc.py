"""EWC long-run variance (Lazarus, Lewis, Stock and Watson 2018), ``hac_mean`` and ``ols_hac``'s ``lrv`` switch."""

from __future__ import annotations

import math

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats as sps

from quant_lab.errors import QuantLabError
from quant_lab.stats import ewc_lrv, ewc_nu, hac_mean, nw_truncation, ols_hac


def _dct_brute(z: np.ndarray, nu: int) -> np.ndarray:
    """Eq. (10) of LLSW 2018 written out with explicit loops."""
    z = np.atleast_2d(z.T).T
    T, k = z.shape
    out = np.zeros((k, k))
    for j in range(1, nu + 1):
        lam = np.zeros(k)
        for t in range(1, T + 1):
            lam += math.sqrt(2.0 / T) * z[t - 1] * math.cos(math.pi * j * (t - 0.5) / T)
        out += np.outer(lam, lam)
    return out / nu


def test_ewc_nu_rule():
    assert [ewc_nu(T) for T in (1, 5, 12, 24, 60, 120, 200, 1000)] == [1, 1, 2, 3, 6, 9, 13, 40]


def test_nw_truncation_rule():
    assert [nw_truncation(T) for T in (12, 200, 1000)] == [5, 19, 42]  # paper: T = 200 gives S = 19


def test_ewc_lrv_matches_dct_definition():
    z = np.random.default_rng(1).normal(size=(50, 2))
    np.testing.assert_allclose(ewc_lrv(z, 5), _dct_brute(z, 5), rtol=1e-12, atol=1e-12)
    v = z[:, 0]
    assert ewc_lrv(v, 5) == pytest.approx(_dct_brute(v, 5)[0, 0], rel=1e-12)


def test_ewc_lrv_is_psd_and_ignores_a_constant():
    z = np.random.default_rng(2).normal(size=(40, 3))
    np.testing.assert_allclose(ewc_lrv(z + 7.0, 4), ewc_lrv(z, 4), rtol=1e-10, atol=1e-12)
    assert np.linalg.eigvalsh(ewc_lrv(z, 4)).min() >= -1e-12


def test_hac_mean_ewc_t_and_p():
    s = np.random.default_rng(3).normal(0.3, 1.0, 60)
    r = hac_mean(s)
    mean = s.mean()
    t = mean / math.sqrt(ewc_lrv(s - mean, 6) / 60)
    assert r.lrv == "ewc" and r.nu == 6 and r.df == 6
    assert r.mean == pytest.approx(mean) and r.t == pytest.approx(t, rel=1e-12)
    assert r.p == pytest.approx(2 * sps.t.sf(abs(t), 6), rel=1e-12)
    assert r.analytic_p_oversized is False and r.lags_used == 0
    assert r.to_dict()["lrv"] == "ewc" and r.to_dict()["nu"] == 6


def test_hac_mean_drops_nan_before_basis():
    s = np.random.default_rng(4).normal(size=40)
    s[[3, 17]] = np.nan
    r, ref = hac_mean(s), hac_mean(s[~np.isnan(s)])
    assert r.dropped == 2 and r.n == 38
    assert (r.mean, r.t, r.p) == (ref.mean, ref.t, ref.p)


def test_hac_mean_zero_variance():
    assert hac_mean([2.0] * 30).reason == "zero_variance"


def test_ewc_tiny_samples():
    assert hac_mean([1.0]).reason == "too_few_observations"
    r = hac_mean([0.1, -0.3, 0.5])
    assert r.nu == 1 and math.isfinite(r.p)


def test_ols_hac_ewc_slope():
    rng = np.random.default_rng(5)
    x = rng.normal(size=100)
    y = 1.0 + 0.5 * x + rng.normal(size=100)
    X = np.column_stack([np.ones(100), x])
    r = ols_hac(y, X)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    inv = np.linalg.inv(X.T @ X)
    cov = 100 * inv @ ewc_lrv(X * (y - X @ beta)[:, None], 8) @ inv
    np.testing.assert_allclose(r.params, beta, rtol=1e-10)
    np.testing.assert_allclose(r.bse, np.sqrt(np.diag(cov)), rtol=1e-10)
    np.testing.assert_allclose(r.p, 2 * sps.t.sf(np.abs(beta / np.sqrt(np.diag(cov))), 8), rtol=1e-10)
    assert r.lrv == "ewc" and r.nu == 8 and r.to_dict()["lrv"] == "ewc"


def test_ols_hac_nw_legacy_equals_the_legacy_estimator():
    rng = np.random.default_rng(6)
    x = rng.normal(size=120)
    y = 0.2 * x + rng.normal(size=120)
    X = sm.add_constant(x)
    r = ols_hac(y, X, 4, lrv="nw_legacy")
    ref = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 4, "use_correction": False})
    np.testing.assert_allclose(r.bse, ref.bse, rtol=1e-10)
    np.testing.assert_allclose(r.p, ref.pvalues, rtol=1e-8)
    assert r.lrv == "nw_legacy" and r.nu is None


def test_nw_lags_refused_without_nw_legacy():
    with pytest.raises(QuantLabError, match="invalid_parameter"):
        hac_mean([0.1, 0.2, 0.3], lrv="ewc", lags=3)
    with pytest.raises(QuantLabError, match="invalid_parameter"):
        ols_hac([0.1, 0.2, 0.3, 0.5], np.ones(4), 2)


def test_unknown_lrv_refused():
    with pytest.raises(QuantLabError, match="invalid_parameter"):
        hac_mean([0.1, 0.2, 0.3], lrv="qs")


# ---------------------------------------------------------------- Task 1 review fixes


def test_ewc_mean_palindrome_is_degenerate_not_infinite():
    r = hac_mean([-1e5, 0.0, 2e5 + 3, 0.0, -1e5])  # one cosine, antisymmetric: Lambda_1 = 0
    assert r.reason == "degenerate_lrv" and math.isnan(r.t) and math.isnan(r.p)


def test_ewc_mean_small_scale_series_is_not_zero_variance():
    r = hac_mean(np.random.default_rng(10).normal(0, 1e-13, 50))
    assert r.reason is None and math.isfinite(r.t)


def test_ewc_ols_palindrome_coefficient_is_nan():
    r = ols_hac([1.0, 2.0, 3.0, 2.0, 1.0], np.ones(5))
    assert math.isnan(r.t[0]) and math.isnan(r.p[0]) and math.isnan(r.bse[0])


def test_ols_intercept_only_equals_hac_mean():
    s = np.random.default_rng(11).normal(0.2, 1.0, 80)
    r, m = ols_hac(s, np.ones(80)), hac_mean(s)
    assert r.t[0] == pytest.approx(m.t, rel=1e-10) and r.p[0] == pytest.approx(m.p, rel=1e-10)


def test_ewc_lrv_input_checks():
    with pytest.raises(QuantLabError, match="invalid_parameter"):
        ewc_lrv(np.ones(5), 5)  # nu must be below T
    with pytest.raises(QuantLabError, match="invalid_parameter"):
        ewc_lrv(np.ones(5), 1.5)
    with pytest.raises(QuantLabError, match="invalid_parameter"):
        ewc_nu(-1)


def test_hac_mean_refuses_p_dist_without_nw_legacy():
    with pytest.raises(QuantLabError, match="invalid_parameter"):
        hac_mean([0.1, 0.2, 0.3], p_dist="bogus")


def test_mean_t_pickles_new_fields():
    import pickle

    r = pickle.loads(pickle.dumps(hac_mean(np.random.default_rng(12).normal(size=30))))
    assert r.lrv == "ewc" and r.nu == ewc_nu(30) and r.p_bound is False
