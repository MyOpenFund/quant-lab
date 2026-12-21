"""Size of the Amihud-Hurvich (2004) test on Stambaugh's (1999) fixture: rho = 0.99, corr(u, v) = -0.9,
beta = 0, at T = 260 and 520 pairs.

Two sizes are measured, per tail (``greater``, ``less``, two-sided at 5 %):

- *unconditional*: the share of all worlds where the test rejects; a world with "not enough data"
  (rho_c >= 1) counts as no rejection. This is the chance a user is told "significant" under H0;
- *conditional*: the share among the tested worlds.

Bounds (asserted on the full calibration; independent 8,000 / 3,000-world simulations in brackets):

- AH ``greater`` unconditional <= 0.085 [5.9-6.5 % at 260, 5.4-6.0 % at 520]: a missing rho_c correction or a
  missing phi^2 Var(rho_c) term gives 20 % or more;
- AH ``less`` unconditional <= 0.065 [0.2 %, 2.3-3.0 %];
- AH two-sided conditional in [0.035, 0.065] [4.3 %, 4.3 %];
- AH ``greater`` conditional <= 0.12 [8.0-8.7 %, 6.0-6.7 %], the oversizing near a unit root that the
  result discloses;
- share "not enough data" at 260 in [0.15, 0.35] [25-26 %].

The full calibration (marker ``calibration``, QUANT_LAB_CALIBRATION=1) uses 4,000 worlds per T. The ``slow``
copy runs the same code on 500 worlds with every rate bound moved outwards by 3 Monte Carlo standard errors
at that size. Run with ``-s`` to print every rate.

These size tests barely see the O(1/n^2) terms of eqs. (7) and (10): they are pinned by
``tests/unit/test_predictive.py::test_ah_steps_by_hand`` alone (n = 6), so that fixture must not be relaxed.
"""

from __future__ import annotations

import functools
import math

import numpy as np
import pytest

from predictive_world import stambaugh_world
from quant_lab.stats import amihud_hurvich

SEED = 20261222
REPS = {"full": 4000, "ci": 500}
SIZES = [pytest.param("full", marks=pytest.mark.calibration), pytest.param("ci", marks=pytest.mark.slow)]
RHO, CORR = 0.99, -0.9
ALPHA = 0.05
Z_ONE = 1.6448536269514722  # one-sided 5 %, the standard normal reference of the AH t
Z_TWO = 1.959963984540054
KENDALL_REL = 0.35


def _wide(bound: float, n: int, size: str, side: str) -> float:
    """The bound, moved outwards by 3 Monte Carlo s.e. at ``n`` worlds for the reduced CI copy."""
    if size == "full":
        return bound
    se = math.sqrt(bound * (1 - bound) / n)
    return bound + 3 * se if side == "upper" else bound - 3 * se


def _ols_t(y: np.ndarray, x_lag: np.ndarray) -> tuple[float, float]:
    X = np.c_[np.ones(y.size), x_lag]
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    s2 = r @ r / (y.size - 2)
    return b[1], b[1] / math.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])


@functools.cache
def sims(T: int, reps: int, rho: float = RHO, corr: float = CORR) -> dict[str, np.ndarray]:
    """Per world: the OLS slope and t, rho_hat, beta_c, the AH t (NaN when not tested) and the reason."""
    rng = np.random.default_rng([SEED, T, reps, round(rho * 1000), round(corr * 1000) + 1000])
    out = {k: np.empty(reps) for k in ("b_ols", "t_ols", "rho_hat", "beta_c", "t_ah")}
    out["not_enough"] = np.zeros(reps, dtype=bool)
    for i in range(reps):
        y, x = stambaugh_world(T, rho, corr, rng=rng)
        r = amihud_hurvich(y, x)
        assert r.reason in (None, "not_enough_data"), r.reason
        out["b_ols"][i], out["t_ols"][i] = _ols_t(y, x[:-1])
        out["rho_hat"][i], out["beta_c"][i], out["t_ah"][i] = r.rho_hat, r.beta_c, r.t
        out["not_enough"][i] = r.reason == "not_enough_data"
    return out


def rates(t: np.ndarray, tested: np.ndarray) -> dict[str, float]:
    """Unconditional (over all worlds, untested = no) and conditional (over tested worlds) rejection rates."""
    t = np.where(tested, t, 0.0)
    rej = {"greater": t > Z_ONE, "less": t < -Z_ONE, "two_sided": np.abs(t) > Z_TWO}
    out = {}
    for k, r in rej.items():
        out[f"{k}_unconditional"] = float(r.mean())
        out[f"{k}_conditional"] = float(r[tested].mean())
    return out


def _record(label: str, values: dict) -> None:
    print(f"\n[calibration] {label}: " + ", ".join(f"{k}={v:.4f}" for k, v in values.items()))


def _ah(T: int, size: str) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    s = sims(T, REPS[size])
    r = rates(s["t_ah"], ~s["not_enough"])
    return r, s


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("T", [260, 520])
def test_stambaugh_ols_bias(T, size):
    s = sims(T, REPS[size])
    phi_d_rho = CORR * (s["rho_hat"] - RHO)
    resid = s["b_ols"] - phi_d_rho
    se = resid.std(ddof=1) / math.sqrt(resid.size)
    kendall = CORR * -(1 + 3 * RHO) / T
    _record(
        f"Stambaugh OLS bias T={T} ({size})",
        {
            "ols_bias": s["b_ols"].mean(),
            "phi_E_drho": phi_d_rho.mean(),
            "kendall": kendall,
            "ratio_to_kendall": s["b_ols"].mean() / kendall,
        },
    )
    assert s["b_ols"].mean() == pytest.approx(phi_d_rho.mean(), abs=3 * se)  # the exact identity in phi
    assert s["b_ols"].mean() == pytest.approx(kendall, rel=KENDALL_REL)  # about 1.20 x Kendall at rho 0.99


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("T", [260, 520])
def test_ah_reduces_the_bias_over_all_worlds(T, size):
    s = sims(T, REPS[size])
    ok = ~s["not_enough"]
    ratio = abs(s["beta_c"].mean()) / abs(s["b_ols"].mean())
    ratio_cond = abs(s["beta_c"][ok].mean()) / abs(s["b_ols"][ok].mean())
    _record(
        f"AH bias T={T} ({size})",
        {"beta_c_mean_all": s["beta_c"].mean(), "bias_ratio_all": ratio, "bias_ratio_tested": ratio_cond},
    )
    assert ratio < 0.5


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("T", [260, 520])
def test_ah_greater_tail_bounded(T, size):
    r, s = _ah(T, size)
    n, n_tested = s["t_ah"].size, int((~s["not_enough"]).sum())
    _record(f"AH rates T={T} ({size}, {n} worlds, {n_tested} tested)", r)
    assert r["greater_unconditional"] <= _wide(0.085, n, size, "upper")
    assert r["greater_conditional"] <= _wide(0.12, n_tested, size, "upper")


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("T", [260, 520])
def test_ah_less_tail_bounded(T, size):
    r, s = _ah(T, size)
    assert r["less_unconditional"] <= _wide(0.065, s["t_ah"].size, size, "upper")


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("T", [260, 520])
def test_ah_two_sided_in_band(T, size):
    r, s = _ah(T, size)
    n_tested = int((~s["not_enough"]).sum())
    assert (
        _wide(0.035, n_tested, size, "lower")
        <= r["two_sided_conditional"]
        <= _wide(0.065, n_tested, size, "upper")
    )


@pytest.mark.parametrize("size", SIZES)
def test_not_enough_data_share(size):
    shares = {T: float(sims(T, REPS[size])["not_enough"].mean()) for T in (260, 520)}
    _record(f"share not enough data ({size})", {f"T={T}": v for T, v in shares.items()})
    n = REPS[size]
    assert _wide(0.15, n, size, "lower") <= shares[260] <= _wide(0.35, n, size, "upper")


@pytest.mark.parametrize("size", SIZES)
def test_ols_t_over_rejects_more_than_ah(size):
    # the known answer the AH test fixes: in the bias direction (greater, since phi < 0)
    r, s = _ah(260, size)
    ols = rates(s["t_ols"], np.ones(s["t_ols"].size, dtype=bool))
    _record(f"OLS t rates T=260 ({size})", ols)
    assert ols["greater_unconditional"] > r["greater_unconditional"]


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("rho", [0.99, 1.0], ids=["ar099", "random_walk"])
def test_ah_size_without_stambaugh_bias_recorded(rho, size):
    # corr = 0: no Stambaugh bias. Recorded; independent simulations measured 5.5 / 5.2 % per tail on tested worlds for
    # AR(0.99) and 4.8 / 3.7 % for the random walk (about half its worlds "not enough data").
    s = sims(260, REPS[size], rho=rho, corr=0.0)
    r = rates(s["t_ah"], ~s["not_enough"])
    _record(f"AH corr=0 rho={rho} T=260 ({size})", {**r, "not_enough": float(s["not_enough"].mean())})
    assert all(0.0 <= v <= 1.0 for v in r.values())
