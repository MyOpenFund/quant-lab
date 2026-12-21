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
# OLS slopes with the unrestricted EWC estimator (the paper's recommendation) are mildly oversized in short
# samples with persistent regressor and error: LLSW 2018 Table 1 row 3 reports 6.2 % at T = 200 for
# rho_x = rho_u = 0.3 ** 0.5. The band for slopes follows the paper, not the location-model band.
SLOPE_BAND = {12: 0.085, 24: 0.08, 36: 0.075, 60: 0.07, 120: 0.07}
BURN = 100
NW_AR_BAND = {24: 0.085, 60: 0.07, 120: 0.065}
KIND_SEED = {"iid": 1, "ar1_0.3": 2, "garch": 3}


def _series(kind: str, T: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.normal(size=T + BURN)
    if kind == "iid":
        return z[BURN:]
    if kind == "ar1_0.3":
        e = np.empty_like(z)
        e[0] = z[0]
        for i in range(1, z.size):
            e[i] = 0.3 * e[i - 1] + z[i]
        return e[BURN:]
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


def _size_slope(T: int, draws: int) -> float:
    rng = np.random.default_rng([SEED, T, 7])
    rej = 0
    for _ in range(draws):
        x, e = _series("ar1_0.3", T, rng), _series("ar1_0.3", T, rng)
        rej += ols_hac(e, np.column_stack([np.ones(T), x])).p[1] < 0.05
    return rej / draws


@pytest.mark.parametrize("kind", ["iid", "ar1_0.3", "garch"])
def test_ewc_mean_size_in_band_at_every_T(kind):
    sizes = {T: _size_mean(kind, T, 20_000) for T in T_GRID}
    print(f"\nEWC mean, {kind}: " + ", ".join(f"T={T}: {s:.3f}" for T, s in sizes.items()))
    assert all(BAND[0] <= s <= BAND[1] for s in sizes.values()), sizes


def test_ewc_slope_size_within_the_papers_distortion():
    sizes = {T: _size_slope(T, 10_000) for T in T_GRID}
    print(
        "\nEWC OLS slope, AR(1) 0.3 regressor and error: "
        + ", ".join(f"T={T}: {s:.3f}" for T, s in sizes.items())
    )
    assert all(BAND[0] <= s <= SLOPE_BAND[T] for T, s in sizes.items()), sizes
    assert sizes[120] < sizes[12]  # the distortion shrinks with T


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
