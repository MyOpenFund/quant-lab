"""Newey-West with the LLSW (2018) truncation rule and simulated fixed-b p-values (Bartlett kernel)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from quant_lab.errors import QuantLabError
from quant_lab.stats import hac_mean, ols_hac
from quant_lab.stats.fixed_b import load_fixed_b_table, nw_fixed_b_p


def test_table_metadata():
    meta = load_fixed_b_table()["meta"]
    assert meta["draws"] == 200_000 and meta["seed"] == 20261221 and meta["n"] == 2000
    assert meta["kernel"] == "bartlett, weights 1 - j/S for j < S (LLSW 2018 eq. (6))"


def test_fixed_b_reduces_to_normal_as_b_vanishes():
    p, bound = nw_fixed_b_p(1.96, 0.0)
    assert abs(float(p) - 0.05) < 1e-3 and not bool(bound)


def test_fixed_b_critical_value_grows_with_b():
    table = load_fixed_b_table()
    i = table["alphas"].index(0.05)
    cv = [row[i] for row in table["quantiles"]]
    assert all(b > a for a, b in itertools.pairwise(cv))
    assert min(cv) > 1.96


def test_fixed_b_monotone_in_t():
    p, _ = nw_fixed_b_p(np.linspace(0, 6, 200), 0.1)
    assert np.all(np.diff(p) <= 1e-12) and p[0] == pytest.approx(1.0)


def test_nw_fixed_b_p_bounds():
    p, bound = nw_fixed_b_p(50.0, 0.1)
    assert float(p) == 0.001 and bool(bound)
    with pytest.raises(QuantLabError, match="invalid_parameter"):
        nw_fixed_b_p(2.0, 0.6)


def test_hac_mean_nw_uses_rule_and_table():
    s = np.random.default_rng(8).normal(0.2, 1.0, 200)
    r = hac_mean(s, lrv="nw")
    d = s - s.mean()
    lrv = d @ d / 200 + 2 * sum((1 - j / 19) * (d[j:] @ d[:-j]) / 200 for j in range(1, 19))
    assert r.lrv == "nw" and r.lags_used == 19 and r.nu is None
    assert r.t == pytest.approx(s.mean() / np.sqrt(lrv / 200), rel=1e-12)
    assert r.p == pytest.approx(float(nw_fixed_b_p(r.t, 19 / 200)[0]), rel=1e-12)
    assert r.p_bound is False and r.analytic_p_oversized is False


def test_ols_hac_nw_slope():
    rng = np.random.default_rng(9)
    x = rng.normal(size=150)
    y = 0.1 * x + rng.normal(size=150)
    r = ols_hac(y, np.column_stack([np.ones(150), x]), lrv="nw")
    assert r.lrv == "nw" and r.lags_used == 16
    assert r.p[1] == pytest.approx(float(nw_fixed_b_p(r.t[1], 16 / 150)[0]), rel=1e-12)


def test_nw_tiny_sample_flags_bound():
    r = hac_mean([0.1, -0.2, 0.4, 0.3, -0.1], lrv="nw")  # S = 3, b = 0.6 beyond the table
    assert r.p_bound is True
