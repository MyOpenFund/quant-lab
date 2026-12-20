"""Core statistics: ranks, partial Spearman, HAC OLS, Newey-West mean, Fama-MacBeth, quantile sorts,
BH and Holm, power, Pesaran-Timmermann, specification curve."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats as sps

from quant_lab.errors import QuantLabError
from quant_lab.stats import (
    benjamini_hochberg,
    fama_macbeth,
    holm,
    n_required,
    newey_west_mean,
    ols_hac,
    partial_spearman,
    pesaran_timmermann,
    power_at,
    quantile_sorts,
    rank_scaled,
    spec_curve,
)


def rank(v):
    return rank_scaled(np.asarray(v, dtype=float))


def resid(a, c):
    return sm.OLS(a, sm.add_constant(np.column_stack([c]))).fit().resid


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------- ranks


def test_rank_scaled_average_ties_and_bounds():
    r = rank_scaled(np.array([3.0, 1.0, 2.0, 2.0, 5.0]))
    # average ranks 4, 1, 2.5, 2.5, 5 -> (rank - 1) / 4 - 0.5
    assert r.tolist() == pytest.approx([0.25, -0.5, -0.125, -0.125, 0.5])
    assert rank_scaled(np.array([7.0])).tolist() == [0.0]
    assert rank_scaled(np.array([])).shape == (0,)


def test_rank_scaled_keeps_nan_positions_and_ranks_the_rest():
    r = rank_scaled(np.array([1.0, np.nan, 3.0]))
    assert r[0] == -0.5 and np.isnan(r[1]) and r[2] == 0.5


def test_rank_scaled_refuses_bad_input():
    with pytest.raises(QuantLabError, match=r"^\[invalid_shape\]"):
        rank_scaled(np.ones((2, 2)))
    with pytest.raises(QuantLabError, match=r"^\[non_finite\]"):
        rank_scaled(np.array([1.0, np.inf]))


# ---------------------------------------------------------------- partial Spearman


@pytest.fixture
def xyc():
    rng = np.random.default_rng(0)
    c = rng.normal(size=80)
    x = c + rng.normal(size=80)
    y = 0.5 * x + c + rng.normal(size=80)
    return x, y, c


def test_partial_spearman_matches_statsmodels_on_ranks(xyc):
    x, y, c = xyc
    r = partial_spearman(x, y, [c])
    assert r.rho == pytest.approx(pearson(resid(rank(x), rank(c)), resid(rank(y), rank(c))))
    assert r.n == 80 and r.df == 77 and r.dropped == 0 and r.reason is None
    t = r.rho * math.sqrt(77 / (1 - r.rho**2))
    assert r.p == pytest.approx(2 * sps.t.sf(abs(t), 77))


def test_partial_spearman_without_controls_is_spearman(xyc):
    x, y, _ = xyc
    r = partial_spearman(x, y, [])
    assert r.rho == pytest.approx(sps.spearmanr(x, y).statistic)
    assert r.p == pytest.approx(sps.spearmanr(x, y).pvalue)


def test_partial_spearman_drops_nan_rows_and_reports(xyc):
    x, y, c = (a.copy() for a in xyc)
    x[0] = np.nan
    c[5] = np.nan
    r = partial_spearman(x, y, [c])
    keep = np.ones(80, bool)
    keep[[0, 5]] = False
    ref = partial_spearman(x[keep], y[keep], [c[keep]])
    assert r.n == 78 and r.dropped == 2 and r.rho == pytest.approx(ref.rho)


def test_partial_spearman_degenerate_cases_give_nan_with_reason():
    r = partial_spearman(np.ones(10), np.arange(10.0), [])
    assert np.isnan(r.rho) and np.isnan(r.p) and r.reason == "constant_variable"
    r = partial_spearman(np.arange(3.0), np.arange(3.0), [np.array([1.0, 0.0, 2.0])])
    assert r.df == 0 and np.isnan(r.rho) and r.reason == "too_few_observations"
    x = np.arange(10.0)
    r = partial_spearman(x, np.sin(x), [x * 2])  # x fully explained by the control
    assert np.isnan(r.rho) and r.reason == "constant_residuals"


def test_partial_spearman_refuses_length_mismatch():
    with pytest.raises(QuantLabError, match=r"^\[length_mismatch\]"):
        partial_spearman(np.arange(5.0), np.arange(6.0), [])


# ---------------------------------------------------------------- HAC OLS


@pytest.fixture
def ar_reg():
    rng = np.random.default_rng(1)
    n = 200
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.6 * e[i - 1] + rng.normal()
    x = rng.normal(size=n)
    X = sm.add_constant(x)
    return 1.0 + 0.3 * x + e, X


@pytest.mark.parametrize("small_sample", [False, True])
def test_ols_hac_matches_statsmodels(ar_reg, small_sample):
    y, X = ar_reg
    r = ols_hac(y, X, lags=5, small_sample=small_sample)
    ref = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5, "use_correction": small_sample})
    np.testing.assert_allclose(r.params, ref.params, rtol=1e-10)
    np.testing.assert_allclose(r.bse, ref.bse, rtol=1e-10)
    np.testing.assert_allclose(r.t, ref.tvalues, rtol=1e-10)
    np.testing.assert_allclose(r.p, ref.pvalues, rtol=1e-8)
    assert r.lags == 5 and r.n == 200 and r.small_sample is small_sample


def test_ols_hac_default_lags_newey_west_1994(ar_reg):
    y, X = ar_reg
    r = ols_hac(y, X)
    assert r.lags == math.floor(4 * (200 / 100) ** (2 / 9)) == 4
    ref = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    np.testing.assert_allclose(r.bse, ref.bse, rtol=1e-10)


def test_ols_hac_drops_nan_rows_and_refuses_singular(ar_reg):
    y, X = ar_reg
    y = y.copy()
    y[3] = np.nan
    r = ols_hac(y, X, lags=2)
    assert r.n == 199 and r.dropped == 1
    with pytest.raises(QuantLabError, match=r"^\[singular_design\]"):
        ols_hac(y, np.column_stack([X, X[:, 1] * 2]), lags=2)
    with pytest.raises(QuantLabError, match=r"^\[invalid_lags\]"):
        ols_hac(y, X, lags=-1)


# ---------------------------------------------------------------- Newey-West mean


def test_newey_west_lag0_equals_iid_t():
    s = np.random.default_rng(2).normal(0.1, 1.0, size=60)
    m, t = newey_west_mean(s, lags=0)
    assert m == pytest.approx(s.mean())
    assert t == pytest.approx(s.mean() / (s.std(ddof=0) / np.sqrt(len(s))))


def test_newey_west_mean_matches_statsmodels_hac_on_a_constant():
    s = np.random.default_rng(3).normal(0.2, 1.0, size=120)
    r = newey_west_mean(s, lags=6)
    ref = sm.OLS(s, np.ones((120, 1))).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    assert r.t == pytest.approx(ref.tvalues[0], rel=1e-10)
    assert r.n == 120 and r.lags == 6


def test_newey_west_mean_degenerate_and_nan():
    r = newey_west_mean(np.array([1.0]), lags=6)
    assert np.isnan(r.t) and r.reason == "too_few_observations"
    r = newey_west_mean(np.array([2.0, 2.0, 2.0]), lags=1)
    assert r.mean == 2.0 and np.isnan(r.t) and r.reason == "zero_variance"
    r = newey_west_mean(np.array([1.0, np.nan, 2.0, 4.0]), lags=0)
    assert r.n == 3 and r.dropped == 1 and r.mean == pytest.approx(7 / 3)


# ---------------------------------------------------------------- Fama-MacBeth


def _panel(seed=4, months=24, n=30, beta=0.5):
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(months):
        x = rng.normal(size=n)
        c = rng.normal(size=n)
        y = beta * x + 0.3 * c + rng.normal(size=n)
        for i in range(n):
            rows.append({"month": m, "entity": i, "x": x[i], "c": c[i], "y": y[i]})
    return pd.DataFrame(rows)


def panel_with_constant_month():
    df = _panel()
    df.loc[df.month == 3, "x"] = 1.0  # constant measure in one month
    df = df[~((df.month == 7) & (df.entity >= 5))]  # 5 rows in another
    return df.reset_index(drop=True)


def test_fama_macbeth_skips_degenerate_periods():
    r = fama_macbeth(panel_with_constant_month(), "y", ["x"], [], "month")
    assert r.skipped_periods == {"constant_regressor": 1, "too_few_entities": 1} and np.isfinite(r.t)
    assert r.periods == 22 and r.obs == 22 * 30 and r.slope > 0


def test_fama_macbeth_matches_manual_rank_ols_and_newey_west():
    df = _panel(months=12)
    r = fama_macbeth(df, "y", ["x"], ["c"], "month", nw_lags=2)
    slopes = []
    for _, g in df.groupby("month"):
        X = sm.add_constant(np.column_stack([rank(g.x), rank(g.c)]))
        slopes.append(sm.OLS(rank(g.y), X).fit().params[1])
    assert r.slope == pytest.approx(np.mean(slopes))
    assert r.t == pytest.approx(newey_west_mean(np.array(slopes), lags=2).t)
    assert r.period_slopes["x"].tolist() == pytest.approx(slopes)


def test_fama_macbeth_several_x_and_ambiguous_slope():
    df = _panel(months=8)
    r = fama_macbeth(df, "y", ["x", "c"], [], "month")
    assert set(r.slopes) == {"x", "c"} and all(np.isfinite(v) for v in r.ts.values())
    with pytest.raises(QuantLabError, match=r"^\[ambiguous_slope\]"):
        _ = r.slope


def test_fama_macbeth_too_few_kept_periods_is_nan_not_crash():
    df = _panel(months=3)
    df.loc[df.month >= 1, "x"] = 0.0
    r = fama_macbeth(df, "y", ["x"], [], "month")
    assert np.isnan(r.slope) and np.isnan(r.t) and r.reason == "too_few_periods"
    assert r.periods == 1 and r.skipped_periods == {"constant_regressor": 2}


def test_fama_macbeth_singular_design_and_nan_rows():
    df = _panel(months=6)
    df["x2"] = df["x"] * 3.0
    df.loc[0, "y"] = np.nan
    r = fama_macbeth(df, "y", ["x"], ["x2"], "month")
    assert r.skipped_periods == {"singular_design": 6} and np.isnan(r.slope)
    assert r.dropped == 1


def test_fama_macbeth_refuses_missing_column():
    with pytest.raises(QuantLabError, match=r"^\[missing_column\]"):
        fama_macbeth(_panel(months=2), "y", ["nope"], [], "month")


# ---------------------------------------------------------------- quantile sorts


def _sort_panel(months=20, n=50, seed=5):
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(months):
        s = rng.normal(size=n)
        f = 0.2 * s + rng.normal(size=n)
        rows += [{"month": m, "s": s[i], "fwd6": f[i]} for i in range(n)]
    return pd.DataFrame(rows)


def test_overlapping_sorts_flag_overstated_t():
    df = _sort_panel()
    assert quantile_sorts(df, "s", "fwd6", "month", overlapping=True).t_overstated is True
    assert quantile_sorts(df, "s", "fwd6", "month", overlapping=False).t_overstated is False


def test_quantile_sorts_spread_matches_manual():
    df = _sort_panel(months=4, n=10)
    r = quantile_sorts(df, "s", "fwd6", "month", q=5, overlapping=False, nw_lags=0)
    spreads = []
    for _, g in df.groupby("month"):
        o = g.sort_values("s")
        spreads.append(o.fwd6.iloc[-2:].mean() - o.fwd6.iloc[:2].mean())
    assert r.spread == pytest.approx(np.mean(spreads))
    assert r.t == pytest.approx(newey_west_mean(np.array(spreads), lags=0).t)
    assert r.periods == 4


def test_quantile_sorts_skip_degenerate_periods():
    df = _sort_panel(months=6, n=20)
    df.loc[df.month == 0, "s"] = 1.0
    df = df[~((df.month == 1) & (df.index % 20 >= 3))]
    r = quantile_sorts(df, "s", "fwd6", "month", q=5, overlapping=False)
    assert r.skipped_periods == {"constant_signal": 1, "too_few_entities": 1}
    assert r.periods == 4 and np.isfinite(r.t)


# ---------------------------------------------------------------- BH, Holm


def test_bh_known_case():
    assert benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.2]), q=0.10).tolist() == [True, True, True, False]


def test_bh_step_up_and_nan():
    # sorted 0.02, 0.03, 0.06, 0.07: thresholds 0.0125, 0.025, 0.0375, 0.05 -> none pass at q=0.05
    assert not benjamini_hochberg(np.array([0.07, 0.02, 0.06, 0.03]), q=0.05).any()
    # NaN is never rejected and counts in the family size m
    out = benjamini_hochberg(np.array([0.01, np.nan]), q=0.02)
    assert out.tolist() == [True, False]
    assert benjamini_hochberg(np.array([0.015, np.nan]), q=0.02).tolist() == [False, False]


def test_holm_step_down():
    # alpha/m sequence 0.0125, 0.0167, 0.025, 0.05
    p = np.array([0.01, 0.015, 0.03, 0.04])
    assert holm(p, alpha=0.05).tolist() == [True, True, False, False]
    # 0.03 > 0.05 / 2: rejected only if the NaN were dropped from m
    assert holm(np.array([0.03, np.nan]), alpha=0.05).tolist() == [False, False]


def test_multiple_refuses_out_of_range():
    with pytest.raises(QuantLabError, match=r"^\[invalid_p_value\]"):
        benjamini_hochberg(np.array([0.5, 1.2]))


# ---------------------------------------------------------------- power


def test_power_rho_02_n150_one_sided():
    assert power_at(150, 0.2) == pytest.approx(0.82, abs=0.03)
    exact = sps.norm.cdf(math.atanh(0.2) * math.sqrt(147) - sps.norm.ppf(0.95))
    assert power_at(150, 0.2) == pytest.approx(exact)


def test_power_two_sided_and_controls():
    z = math.atanh(0.2) * math.sqrt(150 - 3 - 2)
    c = sps.norm.ppf(0.975)
    assert power_at(150, 0.2, k=2, one_sided=False) == pytest.approx(sps.norm.cdf(z - c) + sps.norm.cdf(-z - c))


def test_n_required_is_smallest_n_reaching_target():
    n = n_required(0.2)
    assert power_at(n, 0.2) >= 0.8 > power_at(n - 1, 0.2)
    n2 = n_required(0.3, power=0.9, k=3, one_sided=False)
    assert power_at(n2, 0.3, k=3, one_sided=False) >= 0.9 > power_at(n2 - 1, 0.3, k=3, one_sided=False)


def test_power_refuses_bad_input():
    with pytest.raises(QuantLabError, match=r"^\[invalid_parameter\]"):
        power_at(100, 1.0)
    with pytest.raises(QuantLabError, match=r"^\[too_few_observations\]"):
        power_at(3, 0.2)
    with pytest.raises(QuantLabError, match=r"^\[invalid_parameter\]"):
        n_required(0.0)


# ---------------------------------------------------------------- Pesaran-Timmermann


def test_pesaran_timmermann_hand_computed():
    actual = np.array([1, 1, 1, -1, -1, -1, 1, -1, 1, -1, 1, 1], dtype=float)
    pred = np.array([1, 1, -1, -1, -1, 1, 1, -1, 1, 1, 1, -1], dtype=float)
    n = 12
    py, px = (actual > 0).mean(), (pred > 0).mean()
    p_hat = ((actual > 0) == (pred > 0)).mean()
    p_star = py * px + (1 - py) * (1 - px)
    v_p = p_star * (1 - p_star) / n
    v_star = ((2 * py - 1) ** 2 * px * (1 - px) / n + (2 * px - 1) ** 2 * py * (1 - py) / n
              + 4 * py * px * (1 - py) * (1 - px) / n**2)
    s = (p_hat - p_star) / math.sqrt(v_p - v_star)
    r = pesaran_timmermann(actual, pred)
    stat, p = r
    assert stat == pytest.approx(s) and p == pytest.approx(sps.norm.sf(s))
    assert r.n == 12


def test_pesaran_timmermann_degenerate():
    r = pesaran_timmermann(np.ones(10), np.r_[np.ones(5), -np.ones(5)])
    assert np.isnan(r.stat) and np.isnan(r.p) and r.reason == "single_class"


# ---------------------------------------------------------------- specification curve


def test_spec_curve_sorted_with_summary():
    res = pd.DataFrame({
        "spec_id": ["a", "b", "c", "d"],
        "estimate": [0.3, -0.1, 0.2, np.nan],
        "p": [0.01, 0.5, 0.04, 0.2],
        "window": [5, 10, 5, 10],
    })
    out = spec_curve(res)
    assert out.spec_id.tolist() == ["b", "c", "a"] and out["rank"].tolist() == [1, 2, 3]
    assert out.significant.tolist() == [False, True, True]
    assert out.attrs["n_specs"] == 3 and out.attrs["dropped"] == 1
    assert out.attrs["share_significant"] == pytest.approx(2 / 3)
    assert out.attrs["median_estimate"] == pytest.approx(0.2)
    assert out.attrs["min_estimate"] == pytest.approx(-0.1) and out.attrs["max_estimate"] == pytest.approx(0.3)
    assert "window" in out.columns


def test_spec_curve_refuses_bad_frames():
    with pytest.raises(QuantLabError, match=r"^\[missing_column\]"):
        spec_curve(pd.DataFrame({"spec_id": ["a"], "estimate": [1.0]}))
    with pytest.raises(QuantLabError, match=r"^\[duplicate_spec\]"):
        spec_curve(pd.DataFrame({"spec_id": ["a", "a"], "estimate": [1.0, 2.0], "p": [0.1, 0.2]}))
