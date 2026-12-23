"""Size of the Sidak route on small autocorrelated families: the best of N equicorrelated AR(1) series without
drift, its registered one-sided p (``inference.registered_inference``: the EWC t of the mean) corrected by
``sidak(p, N_eff)`` with N_eff from the series' mean pairwise correlation as the search ledger measures it
(``search.rho_bar_matrix``, ``stats.effective_n``). A family is a false alarm when the corrected p is below 0.05.

The full-size test (marker ``calibration``, opt-in with QUANT_LAB_CALIBRATION=1) runs ``FAMILIES`` families at N 5
and 20 and asserts the 95 % Wilson upper bound of the false-alarm rate at most ``SIZE_BOUND``; its rates are
recorded (``calibration_record.record``) and quoted in docs/INFERENCE.md. The reduced copy (``slow``) runs the
first ``REDUCED_FAMILIES`` families of the same seeds through the same code and asserts that the rate is not
significantly above the bound (its 95 % Wilson lower bound at most ``SIZE_BOUND``): at 300 families the Monte Carlo
error is about 1.4 points, so its own rate may exceed 8 % while the full-size rate does not, and a route without
the correction (18 % at N 5, 35 % at N 20 on these families: Wilson lower bounds 14 % and 30 %) still fails it. Every rate is a function of the seeds only.

Measured (seed 20261223, 2,000 families, T 1250, AR(1) 0.3, innovation correlation 0.5): N 5, 6.1 % (Wilson upper
bound 7.2 %); N 20, 5.7 % (6.8 %). The reduced copy (first 300 families): N 5, 9.0 % (Wilson lower bound 6.2 %);
N 20, 5.0 %.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter

from backtest_world import sheet_dict
from calibration_record import record
from quant_lab.backtest import parse_sheet
from quant_lab.backtest.inference import StatisticSeries, registered_inference
from quant_lab.backtest.search import rho_bar_matrix
from quant_lab.stats import effective_n, sidak

SEED = 20261223
AR = 0.3
RHO = 0.5
T = 1250
BURN = 200
N_GRID = (5, 20)
FAMILIES = 2_000
REDUCED_FAMILIES = 300
LEVEL = 0.05
SIZE_BOUND = 0.08
"""The bound on the route's false-alarm rate at a nominal 5 % [OURS: the statistics review measured 5.6-7.1 % for
Sidak at N_eff on small equicorrelated families]."""

SHEET = parse_sheet(sheet_dict(hypothesis={"quantity": "excess_return", "direction": "greater"}))
DATES = tuple(pd.Timestamp("2020-01-01", tz="UTC") + pd.Timedelta(days=i) for i in range(T))


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """The 95 % Wilson score interval of ``k`` hits in ``n``."""
    p = k / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    d = 1 + z * z / n
    return (centre - half) / d, (centre + half) / d


def family(n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` AR(1) ``AR`` series of ``T`` values whose innovations share a common factor (correlation ``RHO``)."""
    common = rng.standard_normal(T + BURN)
    own = rng.standard_normal((n, T + BURN))
    shocks = math.sqrt(RHO) * common + math.sqrt(1.0 - RHO) * own
    return lfilter([1.0], [1.0, -AR], shocks, axis=1)[:, BURN:] * 0.01


def corrected_best(x: np.ndarray) -> float:
    """The Sidak-corrected p of the family's best series, over the family's N_eff."""
    ps = [registered_inference(SHEET, None, StatisticSeries("excess_return", "session", DATES, v)).p_one_sided
          for v in x]  # fmt: skip
    rb = rho_bar_matrix(pd.DataFrame(x.T))
    with warnings.catch_warnings():  # the search keeps the flag; the rate does not need it
        warnings.simplefilter("ignore")
        n_eff = effective_n(rb.rho_bar, rb.n_measured, T=T) + (x.shape[0] - rb.n_measured)
    return float(sidak(min(ps), n_eff))


def size(n: int, families: int) -> tuple[int, int]:
    rng = np.random.default_rng([SEED, n])
    hits = sum(corrected_best(family(n, rng)) < LEVEL for _ in range(families))
    return hits, families


@pytest.mark.calibration
@pytest.mark.parametrize("n", N_GRID)
def test_sidak_route_size_on_autocorrelated_families(n):
    k, m = size(n, FAMILIES)
    upper = wilson(k, m)[1]
    record("sidak_route_size", k / m, n=n, families=m, ar=AR, rho=RHO, T=T, seed=SEED, wilson_upper=upper)
    assert upper <= SIZE_BOUND, (n, k / m, upper)


@pytest.mark.slow
@pytest.mark.parametrize("n", N_GRID)
def test_sidak_route_size_reduced(n):
    k, m = size(n, REDUCED_FAMILIES)
    lower = wilson(k, m)[0]
    record("sidak_route_size_reduced", k / m, n=n, families=m, wilson_lower=lower)
    assert lower <= SIZE_BOUND, (n, k / m, lower)
