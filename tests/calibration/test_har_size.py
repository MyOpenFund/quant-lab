"""Size of the HAC tests under the null (spec phase 2 §6.1): the EWC t of a mean within 3.5-6.5 % at every T
from 12 to 120; OLS slopes within the distortion LLSW 2018 report for the unrestricted estimator.

Run with ``-s`` to print the size table quoted in docs/INFERENCE.md.
"""

from __future__ import annotations

import numpy as np
import pytest

from quant_lab.stats import hac_mean, ols_hac

pytestmark = pytest.mark.slow

SEED = 20261221
T_GRID = (12, 24, 36, 60, 120)
BAND = (0.035, 0.065)
# OLS slopes with the unrestricted EWC estimator (the paper's recommendation) are oversized in short samples,
# mostly from estimated residuals (about 7.6 % at T = 12 even with i.i.d. x and u; Task 1 review). The anchor
# is LLSW 2018 Table 1 row 3: 6.2 % at T = 200 with rho_x = rho_u = 0.3 ** 0.5, replicated below. Upper
# bounds sit at least 3 Monte Carlo s.e. above the sizes measured over several seeds (about 8.2 % at T = 12).
SLOPE_BAND = {12: 0.095, 24: 0.085, 36: 0.08, 60: 0.075, 120: 0.07}
BURN = 100
NW_AR_BAND = {24: 0.085, 60: 0.07, 120: 0.065}
KIND_SEED = {"iid": 1, "ar1_0.3": 2, "garch": 3}


def _ar1(rho: float, T: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.normal(size=T + BURN)
    e = np.empty_like(z)
    e[0] = z[0]
    for i in range(1, z.size):
        e[i] = rho * e[i - 1] + z[i]
    return e[BURN:]


def _series(kind: str, T: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "iid":
        return rng.normal(size=T + BURN)[BURN:]
    if kind == "ar1_0.3":
        return _ar1(0.3, T, rng)
    z = rng.normal(size=T + BURN)
    if kind == "garch":  # GARCH(1,1): omega 0.05, alpha 0.10, beta 0.85
        e, s2 = np.empty_like(z), 0.05 / (1 - 0.10 - 0.85)
        for i in range(z.size):
            e[i] = np.sqrt(s2) * z[i]
            s2 = 0.05 + 0.10 * e[i] ** 2 + 0.85 * s2
        return e[BURN:]
    raise ValueError(kind)


def _size_mean(kind: str, T: int, draws: int, **kw) -> float:
    rng = np.random.default_rng([SEED, T, KIND_SEED[kind]])
    rejections = sum(hac_mean(_series(kind, T, rng), **kw).p < 0.05 for _ in range(draws))
    return rejections / draws


def _size_slope(T: int, draws: int, rho: float = 0.3) -> float:
    rng = np.random.default_rng([SEED, T, 7])
    rej = 0
    for _ in range(draws):
        x, e = _ar1(rho, T, rng), _ar1(rho, T, rng)
        rej += ols_hac(e, np.column_stack([np.ones(T), x])).p[1] < 0.05
    return rej / draws


@pytest.mark.parametrize("kind", ["iid", "ar1_0.3", "garch"])
def test_ewc_mean_size_in_band_at_every_T(kind):
    sizes = {T: _size_mean(kind, T, 20_000) for T in T_GRID}
    print(f"\nEWC mean, {kind}: " + ", ".join(f"T={T}: {s:.3f}" for T, s in sizes.items()))
    assert all(BAND[0] <= s <= BAND[1] for s in sizes.values()), sizes


def test_ewc_slope_size_within_the_papers_distortion():
    sizes = {T: _size_slope(T, 40_000) for T in T_GRID}
    print(
        "\nEWC OLS slope, AR(1) 0.3 regressor and error: "
        + ", ".join(f"T={T}: {s:.3f}" for T, s in sizes.items())
    )
    assert all(BAND[0] <= s <= SLOPE_BAND[T] for T, s in sizes.items()), sizes
    assert sizes[120] < sizes[12]  # the distortion shrinks with T


CONTROLS_BAND = {24: 0.10, 60: 0.085, 120: 0.075}


def _size_slope_with_controls(T: int, draws: int, controls: int) -> float:
    rng = np.random.default_rng([SEED, T, 11, controls])
    rej = 0
    for _ in range(draws):
        x, e = _ar1(0.3, T, rng), _ar1(0.3, T, rng)
        C = [_ar1(0.3, T, rng) for _ in range(controls)]
        rej += ols_hac(e, np.column_stack([np.ones(T), x, *C])).p[1] < 0.05
    return rej / draws


def test_ewc_slope_with_controls_oversized_but_shrinking():
    """The study design is y ~ 1 + measure + controls: controls add distortion on short samples, which is
    why ols_hac tests are flagged below 60 rows whatever the lrv (final review I1)."""
    sizes = {T: _size_slope_with_controls(T, 20_000, 2) for T in CONTROLS_BAND}
    print("\nEWC OLS slope, 2 controls, AR(1) 0.3: " + ", ".join(f"T={T}: {s:.3f}" for T, s in sizes.items()))
    assert all(BAND[0] <= s <= CONTROLS_BAND[T] for T, s in sizes.items()), sizes
    assert sizes[120] < sizes[24]


def test_ewc_slope_replicates_llsw_table_1():
    size = _size_slope(200, 20_000, rho=0.3**0.5)
    print(f"\nEWC OLS slope, T=200, rho_x = rho_u = 0.3 ** 0.5: {size:.3f} (LLSW Table 1 row 3: 0.062)")
    assert abs(size - 0.062) < 0.008


def test_nw_legacy_lags_6_is_oversized_at_12_periods():
    size = _size_mean("iid", 12, 20_000, lrv="nw_legacy", lags=6)
    print(f"\nNW legacy lags 6, iid, T=12: {size:.3f}")
    assert size > 0.15


@pytest.mark.parametrize("kind", ["iid", "ar1_0.3"])
def test_nw_fixed_b_mean_size_in_band(kind):
    sizes = {T: _size_mean(kind, T, 20_000, lrv="nw") for T in (24, 60, 120)}
    print(f"\nNW S = 1.3 T^(1/2), fixed-b, {kind}: " + ", ".join(f"T={T}: {s:.3f}" for T, s in sizes.items()))
    if kind == "iid":  # validates the simulated fixed-b table itself
        assert all(BAND[0] <= s <= BAND[1] for s in sizes.values()), sizes
    else:  # NW is more distorted than EWC under persistence (LLSW 2018 Table 1, rows 2 and 3)
        assert all(BAND[0] <= s <= NW_AR_BAND[T] for T, s in sizes.items()), sizes
        assert sizes[120] < sizes[24]


def test_nw_fixed_b_beats_nw_legacy_at_12_periods():
    nw = _size_mean("iid", 12, 20_000, lrv="nw")
    legacy = _size_mean("iid", 12, 20_000, lrv="nw_legacy", lags=6)
    print(f"\nT=12 iid: NW fixed-b {nw:.3f}, NW legacy lags 6 {legacy:.3f}")
    assert nw < legacy
