"""Size and power of the relabelling null on no-effect worlds with structure (``null_world``: a common factor,
heterogeneous betas and persistent means, scores with a permanent component), 199 draws.

Size is P(p < 0.05) over all worlds, a world whose observed statistic has no t (``not_enough_data``) counted as no
rejection. With 199 draws, p < 0.05 means at most 8 draws at least as extreme, so the attainable size of an exact
null is 9/200 = 0.045: the size bands are centred there, at 2 Monte Carlo SE for the number of worlds (a
correction of the 5 % centre, not a widening). The full-size tests (marker ``calibration``) are opt-in
(QUANT_LAB_CALIBRATION=1) and print their rates; reduced copies (fixed seed, fewer or smaller worlds, wider
bounds) run under ``slow``. The worlds run in a process pool (``WORLD_PROCESSES``); every rate is a function of
the seeds only.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from null_world import no_effect_world, per_date_shuffle_predictions
from quant_lab.backtest import nulls
from quant_lab.backtest.nulls import run_null
from quant_lab.stats._common import monte_carlo_p

DRAWS = 199
ALPHA = 0.05
ATTAINABLE = 9 / 200  # the exact null's P(p < 0.05) with 199 draws
WORLD_PROCESSES = max(
    1, min(int(os.environ.get("QUANT_LAB_CALIBRATION_PROCESSES", "2")), os.cpu_count() or 1)
)
SEED0 = 20261222
EXCESS = {"quantity": "excess_return", "direction": "greater"}
SLOPE_FLOOR = 0.01
"""The slope rule: |slope| <= max(3 SE, SLOPE_FLOOR). The slope of a correct null is 0; 3 SE keeps a false alarm
near 0.3 % on one calibration, and the floor keeps a slope too small to matter (0.01: the null's mean moves by a
hundredth of the observed t) from failing a very precise estimate. A derangement sits near -1/(|S| - 1), about
-0.04 at 24 names; the stateful map measured +0.119."""
SMOKE_SLOPE_MAX = 0.05
"""The smoke's bound on |slope| (120 small worlds). Its measured SE is 0.0074 (slope -0.0000), so 0.05 is about 7 SE
from a correct null's 0 (no false alarm in practice) and still fails the stateful map (+0.119) and the circular
order on 20 names (about -1/(|S| - 1), near -0.07)."""

TESTED_MIN = 0.95
"""The least share of the IC worlds with an observed t: an untested world counts as no rejection, so many of them
would lower the size without the null being right (every world was tested in a 30-world check)."""


def size_band(worlds: int) -> tuple[float, float]:
    se = math.sqrt(ATTAINABLE * (1.0 - ATTAINABLE) / worlds)
    return ATTAINABLE - 2.0 * se, ATTAINABLE + 2.0 * se


def _ic_world(args) -> tuple[float, float, float, float]:
    """One world on the IC path: the relabelling null's p, the per-date shuffle's p (NaN when not run), the
    observed t and the mean null t."""
    seed, n, years, effect, shuffle, coverage = args
    w = no_effect_world(n, years, coverage=coverage, churn=0.10, rho_score=0.95, seed=seed, effect=effect)
    real = w.real()
    rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=DRAWS)
    if rep.status != "done":
        return math.nan, math.nan, math.nan, math.nan
    q = math.nan
    if shuffle:
        pl = nulls._payload(w.sheet, w.catalog, real, "signal_link", None)
        stats = [nulls._ic_stat(pl, nulls._replayed_scores(per_date_shuffle_predictions(real, b, seed)))[0]
                 for b in range(DRAWS)]  # fmt: skip
        q = monte_carlo_p(np.asarray(stats), rep.observed, "positive")[0]
    null_mean = float(np.nanmean([d.statistic for d in rep.draws_detail]))
    return rep.p, q, rep.observed, null_mean


def _excess_world(args):
    seed, n, years = args
    w = no_effect_world(n, years, coverage=0.8, churn=0.10, rho_score=0.95, seed=seed, cost_bp=10.0,
                        hypothesis=EXCESS, portfolio={"quantile": {"n": 5, "long": "top", "short": "bottom"}})  # fmt: skip
    real = w.real()
    rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=DRAWS)
    if rep.status != "done":
        return None
    no_t = [d.bankrupt == "no_t" for d in rep.draws_detail]  # scored per tail when a rate is computed
    return (rep.observed_net, rep.observed, [d.statistic for d in rep.draws_detail],
            [d.statistic_gross for d in rep.draws_detail], rep.real_turnover, rep.null_turnover_mean, rep.p,
            no_t)  # fmt: skip


def scored(values, no_t, tail) -> np.ndarray:
    """The draws as a p in ``tail`` reads them: a draw bankrupt before it has a t is that tail's worst value
    (``nulls.WORST_VALUE``), whatever tail the run registered."""
    v = np.asarray(values, dtype=float)
    return np.where(np.asarray(no_t, dtype=bool), nulls.WORST_VALUE[tail], v)


def _pool_map(fn, items):
    ctx = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
    if WORLD_PROCESSES <= 1:
        return [fn(x) for x in items]
    with ProcessPoolExecutor(WORLD_PROCESSES, mp_context=ctx) as ex:
        return list(ex.map(fn, items, chunksize=2))


def _rate(ps) -> float:
    a = np.asarray(ps, dtype=float)
    return float(np.sum(np.nan_to_num(a, nan=1.0) < ALPHA) / a.size)  # NaN (not tested): no rejection


def _ic(worlds, n, years, *, effect=0.0, shuffle=False, coverage=0.8, seed0=SEED0):
    out = _pool_map(_ic_world, [(seed0 + i, n, years, effect, shuffle, coverage) for i in range(worlds)])
    p, q, obs, mean = (np.asarray(x, dtype=float) for x in zip(*out, strict=True))
    return p, q, obs, mean


def _slope(obs, mean) -> tuple[float, float]:
    ok = np.isfinite(obs) & np.isfinite(mean)
    x, y = obs[ok], mean[ok]
    X = np.column_stack([np.ones(x.size), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = float(resid @ resid) / (x.size - 2)
    se = math.sqrt(s2 / float(((x - x.mean()) ** 2).sum()))
    return float(beta[1]), se


@pytest.mark.calibration
def test_relabel_size_on_ic():
    """1,000 factor worlds, 30 names, 5 years weekly, coverage 0.8, churn 10 %/y, rho 0.95: the size within the
    band at the attainable 0.045, and the mean null t unrelated to the observed t across worlds (a null that
    shares part of the real assignment follows the observed t)."""
    p, _, obs, mean = _ic(1000, 30, 5)
    rate, (lo, hi) = _rate(p), size_band(1000)
    slope, se = _slope(obs, mean)
    print(f"\nrelabel IC size {rate:.4f} (band [{lo:.4f}, {hi:.4f}], tested {int(np.isfinite(p).sum())}/1000); "
          f"slope of the null mean on the observed t {slope:+.4f} (SE {se:.4f})")  # fmt: skip
    assert np.isfinite(p).mean() >= TESTED_MIN
    assert lo <= rate <= hi
    assert se <= SLOPE_FLOOR / 3.0  # precise enough that the floor, not 3 SE, sets the bound
    assert abs(slope) <= max(3.0 * se, SLOPE_FLOOR)


@pytest.mark.calibration
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="the per-date shuffle did not over-reject on these worlds (4.8 % on 1,000 IC worlds, measured with the "
    "stateful map): they do not separate it from the relabelling, so this negative control has no power here; the "
    "world is not changed to force it",
)
def test_per_date_shuffle_is_a_negative_control():
    """The per-date shuffle on the same worlds and statistic: it breaks the persistence of the scores, so on
    worlds whose structure shows it, its null is too narrow and it over-rejects. A strict expected failure: the
    rate is printed, and a pass (the worlds now separate the two nulls) fails the run so the docs are revisited."""
    _, q, _, _ = _ic(1000, 30, 5, shuffle=True)
    shuffle_rate = _rate(q)
    print(f"\nper-date shuffle {shuffle_rate:.4f}")
    assert shuffle_rate > 0.10


@pytest.mark.calibration
def test_relabel_power_at_high_coverage():
    """200 worlds at coverage 0.99 with a planted IC of about 0.05 (where the first donor map had drifted to
    the identity)."""
    p, _, _, _ = _ic(200, 30, 5, effect=0.05, coverage=0.99, seed0=SEED0 + 30000)
    rate = _rate(p)
    print(f"\nrelabel IC power at coverage 0.99: {rate:.4f}")
    assert rate >= 0.8


@pytest.mark.calibration
def test_relabel_size_on_excess_return():
    """400 factor worlds, 10 bp costs, quantile 5 long-short: the acceptance on the compared p (gross returns,
    ``nulls.NULL_COMPARED_ON``) in the recentred band. The other tails, the two-sided rate and the net rates are
    recorded beside it. Measured on the gross comparison (all 400 worlds tested, 199 draws): gross 3.50 %
    ``greater``, 6.00 % ``less``, 4.75 % two-sided; net 9.50 % ``greater``, 2.25 % ``less`` (the null's reassignments
    add turnover: null 0.552 against real 0.408 one-way per decision).
    The ``less`` tail on gross sits near the band top: a rate above it fails the run (a stop, never a widening)."""
    out = _pool_map(_excess_world, [(SEED0 + 5000 + i, 30, 5) for i in range(400)])
    tested = [x for x in out if x is not None]
    rates = {}
    for name, obs_i, null_i in (("net", 0, 2), ("gross", 1, 3)):
        for tail in ("positive", "negative", "abs"):
            ps = [monte_carlo_p(scored(x[null_i], x[7], tail), x[obs_i], tail)[0] for x in tested]
            k = float(np.sum(np.asarray(ps) < ALPHA))
            rates[(name, tail)] = (k / 400, k / max(len(tested), 1))
    for key, (u, c) in rates.items():
        print(
            f"\nrelabel excess {key[0]} {key[1]}: {u:.4f} over all worlds, {c:.4f} over {len(tested)} tested"
        )
    rt = np.nanmean([x[4] for x in tested])
    nt = np.nanmean([x[5] for x in tested])
    print(f"turnover real {rt:.4f}, null {nt:.4f}")
    compared = float(np.sum(np.nan_to_num(np.asarray([x[6] for x in tested], dtype=float), nan=1.0) < ALPHA))
    assert compared / 400 == rates[("gross", "positive")][0]  # the report's p is the gross one
    lo, hi = size_band(400)
    assert lo <= rates[("gross", "positive")][0] <= hi
    assert rates[("gross", "negative")][0] <= hi


@pytest.mark.slow
def test_relabel_size_smoke():
    """120 factor worlds (20 names, 3 years) on the IC path, fixed seed."""
    p, _, obs, mean = _ic(120, 20, 3, seed0=SEED0 + 9000)
    rate = _rate(p)
    slope, se = _slope(obs, mean)
    print(
        f"\nrelabel IC size smoke {rate:.4f} (tested {int(np.isfinite(p).sum())}/120); slope {slope:+.4f} (SE {se:.4f})"
    )
    assert 0.01 <= rate <= 0.11
    assert abs(slope) <= SMOKE_SLOPE_MAX


@pytest.mark.slow
def test_relabel_power_on_a_planted_effect():
    """60 worlds (30 names, 5 years, coverage 0.8) with a planted IC of about 0.05 (measured mean IC 0.047)."""
    p, _, _, _ = _ic(60, 30, 5, effect=0.05, seed0=SEED0 + 8000)
    rate = _rate(p)
    print(f"\nrelabel IC power {rate:.4f}")
    assert rate > 0.7
