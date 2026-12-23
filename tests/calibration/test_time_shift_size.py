"""Size and power of the time-shift null.

**One entity** (``signal_link``, the Amihud-Hurvich t as the statistic). The worlds are Stambaugh's
(``predictive_world``): ``T`` returns after ``T + 1`` scores, so ``T_d = T + 1`` decisions; monthly decisions with
lookback 0 and horizon 0 give a gap of one decision before ``TIME_SHIFT_EXTRA_PERIODS`` (``GAP`` is set here;
``shift_gap`` now gives 2), and every offset in ``[1, T]`` is a draw. A world
runs the null's own draw code (``nulls._one_draw`` on a one-entity payload, ``nulls.shift_offsets``,
``nulls._one_entity_t`` for the observed t) on the world's arrays, without an engine run; that the engine path
gives the same numbers is ``tests/unit/test_backtest_time_shift.py``. Both tails come from the same draws.

- Size is the share of all worlds where the rule says yes, a world without an observed t ("not enough data",
  rho_c >= 1) counted as no; the conditional rate is over the tested worlds. Every rate is printed (run with
  ``-s``).
- Bounds (set from independent simulations; conditional measured rates in brackets): shift alone with
  corr 0, per tail, unconditional <= 0.065 and conditional <= 0.08 [AR(0.99) 4.6 / 5.7 %, random walk 3.7 / 4.8 %];
  on the Stambaugh fixture (rho 0.99, corr -0.9) the conjunction (AH one-sided and shift) ``greater``
  unconditional <= 0.065 and conditional <= 0.085 [5.6-6.5 % at 260, 5.0-5.4 % at 520], ``less`` unconditional
  <= 0.065 [<= 0.1 %], and the shift alone ``greater`` conditional <= 0.13 [8.6-9.1 %, 7.6 %].
- Power: AR(0.9) score, corr -0.9, beta planted at 2.8 x its analytic SE ``sqrt((1 - rho^2) / T)`` (the OLS SE
  with unit innovations; the Amihud-Hurvich SE has the same leading term), conjunction power > 0.5.

The full size (marker ``calibration``, QUANT_LAB_CALIBRATION=1) uses 4,000 worlds per case; the ``slow`` copy runs
the same code on 400 worlds (power 200) with every bound moved outwards by 3 Monte Carlo SE at that size.

**Five names, cost-bearing** (``excess_return``, threshold rule long above 0 and short below 0, 10 bp costs, the
factor worlds of ``null_world``, weekly over 5 years): every offset reruns through ``run_null``; net size over all
worlds <= 0.08 (the gross rate and the other tail recorded). Full size only (200 worlds, about an hour on four
processes).

The worlds run in a process pool of ``WORLD_PROCESSES`` (the CPUs this process may use); every rate is a function
of the seeds only.
"""

from __future__ import annotations

import functools
import math
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from null_world import no_effect_world, one_entity_world
from predictive_world import stambaugh_world
from quant_lab.backtest import nulls
from quant_lab.backtest.inference import _OneEntity
from quant_lab.backtest.nulls import run_null, shift_offsets
from quant_lab.stats._common import monte_carlo_p

SEED = 20261222
ALPHA = 0.05
Z_ONE = 1.6448536269514722  # one-sided 5 %, the N(0, 1) reference of the AH t
REPS = {"full": 4000, "ci": 400}
POWER_REPS = {"full": 4000, "ci": 200}
SIZES = [pytest.param("full", marks=pytest.mark.calibration), pytest.param("ci", marks=pytest.mark.slow)]
GAP = 1  # monthly decisions, lookback 0, horizon 0: T counted in decisions
EXCESS = {"quantity": "excess_return", "direction": "greater"}
WORLD_PROCESSES = max(
    1, min(4, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)
)

CASES = {  # name: (rho, corr, beta in analytic SEs)
    "ar_0.99": (0.99, 0.0, 0.0),
    "random_walk": (1.0, 0.0, 0.0),
    "stambaugh": (0.99, -0.9, 0.0),
    "power": (0.9, -0.9, 2.8),
}


def _wide(bound: float, n: int, size: str) -> float:
    """An upper bound, moved outwards by 3 Monte Carlo SE at ``n`` worlds for the reduced CI copy."""
    return bound if size == "full" else bound + 3 * math.sqrt(bound * (1 - bound) / max(n, 1))


def _record(label: str, values: dict) -> None:
    print(f"\n[calibration] {label}: " + ", ".join(f"{k}={v:.4f}" for k, v in values.items()))


@functools.cache
def _sheet():
    return one_entity_world(
        1
    ).sheet  # signal_link, greater; predictive_se ols. The t does not depend on the tail


def _payload(y: np.ndarray, x: np.ndarray) -> nulls._Payload:
    """A one-entity time-shift payload on arrays: ``x`` the scores at the ``T + 1`` decisions, ``y_t`` the return
    of the period after decision ``t - 1`` (the last decision has none)."""
    D = x.size
    one = _OneEntity(np.append(y, np.nan), None, None, None, None)
    return nulls._Payload(_sheet(), None, None, {}, {}, [], 0, "signal_link", None, None, kind="time_shift",
                          span=(0, D - 1), one=one, one_x=x)  # fmt: skip


def _one_world(args) -> tuple[float, float, float]:
    """The observed AH t and the shift null's p per tail (NaN when not tested)."""
    case, T, i = args
    rho, corr, k = CASES[case]
    rng = np.random.default_rng([SEED, T, i, sorted(CASES).index(case)])
    beta = k * math.sqrt((1.0 - rho**2) / T)
    y, x = stambaugh_world(T, rho, corr, beta, rng=rng)
    pl = _payload(y, x)
    t_obs, _ = nulls._one_entity_t(pl, x)
    offsets = shift_offsets(GAP, x.size)
    if math.isnan(t_obs) or x.size // GAP < nulls.TIME_SHIFT_MIN_INDEPENDENT or not offsets:
        return math.nan, math.nan, math.nan
    ts = np.array([nulls._one_draw(pl, o).statistic for o in offsets])
    return t_obs, monte_carlo_p(ts, t_obs, "positive")[0], monte_carlo_p(ts, t_obs, "negative")[0]


def _pool_map(fn, items):
    if WORLD_PROCESSES <= 1:
        return [fn(x) for x in items]
    ctx = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
    with ProcessPoolExecutor(WORLD_PROCESSES, mp_context=ctx) as ex:
        return list(ex.map(fn, items, chunksize=8))


@functools.cache
def sims(case: str, T: int, reps: int) -> dict[str, np.ndarray]:
    t, pg, pl = (
        np.asarray(v, dtype=float)
        for v in zip(*_pool_map(_one_world, [(case, T, i) for i in range(reps)]), strict=True)
    )
    return {"t": t, "p_greater": pg, "p_less": pl, "tested": np.isfinite(t)}


def rates(s: dict[str, np.ndarray]) -> dict[str, float]:
    """Per tail: the shift alone, the AH test alone and the conjunction, unconditional (over all worlds, untested =
    no) and conditional (over tested worlds)."""
    ok = s["tested"]
    t = np.where(ok, s["t"], 0.0)
    out = {"tested": float(ok.mean())}
    for tail, ah in (("greater", t > Z_ONE), ("less", t < -Z_ONE)):
        shift = np.nan_to_num(s[f"p_{tail}"], nan=1.0) < ALPHA
        for name, r in (("shift", shift), ("ah", ah & ok), ("both", shift & ah & ok)):
            out[f"{name}_{tail}_unconditional"] = float(r.mean())
            out[f"{name}_{tail}_conditional"] = float(r[ok].mean()) if ok.any() else math.nan
    return out


def _case(case: str, T: int, size: str, reps=REPS) -> tuple[dict[str, float], int, int]:
    s = sims(case, T, reps[size])
    r = rates(s)
    n, n_tested = s["t"].size, int(s["tested"].sum())
    _record(f"time shift {case} T={T} ({size}, {n} worlds, {n_tested} tested)", r)
    return r, n, n_tested


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("tail", ["greater", "less"])
@pytest.mark.parametrize("score", ["ar_0.99", "random_walk"])
def test_shift_null_size_without_effect(score, tail, size):  # corr 0, returns iid, independent of the score
    r, n, n_tested = _case(score, 260, size)
    assert r[f"shift_{tail}_unconditional"] <= _wide(0.065, n, size)
    assert r[f"shift_{tail}_conditional"] <= _wide(0.08, n_tested, size)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("T", [260, 520])
def test_stambaugh_conjunction(T, size):  # rho 0.99, innovation corr -0.9
    r, n, n_tested = _case("stambaugh", T, size)
    assert r["both_greater_unconditional"] <= _wide(0.065, n, size)
    assert r["both_greater_conditional"] <= _wide(0.085, n_tested, size)
    assert r["both_less_unconditional"] <= _wide(0.065, n, size)
    assert r["shift_greater_conditional"] <= _wide(
        0.13, n_tested, size
    )  # the shift alone, recorded and guarded


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("T", [260, 520])
def test_shift_power_on_a_planted_effect(T, size):  # one entity, AR(0.9) score, beta at 2.8 x its analytic SE
    r, _, _ = _case("power", T, size, POWER_REPS)
    assert r["both_greater_unconditional"] > 0.5


# --- five names, cost-bearing ---------------------------------------------------------------------------------


def _five_world(i: int) -> tuple[float, float, float]:
    w = no_effect_world(5, 5, coverage=0.8, churn=0.10, rho_score=0.95, seed=SEED + 7000 + i, cost_bp=10.0,
                        hypothesis=EXCESS, portfolio={"threshold": {"long_above": 0.0, "short_below": 0.0}})  # fmt: skip
    real = w.real()
    rep = run_null(w.sheet, w.catalog, real, kind="time_shift")
    if rep.status != "done":
        return math.nan, math.nan, math.nan
    # the less tail's own worst value for a draw bankrupt before it has a t (not the registered tail's)
    gross = [
        nulls.WORST_VALUE["negative"] if d.bankrupt == "no_t" else d.statistic_gross for d in rep.draws_detail
    ]
    less = monte_carlo_p(gross, rep.observed, "negative")[0]
    return rep.p_net, rep.p, less


@pytest.mark.calibration
def test_small_universe_cost_bearing_size():
    """200 worlds: 5 names, factor world, threshold rule, 10 bp costs, excess return, weekly over 5 years, every
    offset rerun. The acceptance is on the compared p (gross returns, ``nulls.NULL_COMPARED_ON``); the net rate is
    recorded beside it. Measured on the gross comparison (g = 5, all 200 worlds tested): gross 6.0 %, ``less`` tail
    6.0 %, net 5.5 % (bound 8 %): the move to gross is one rule across the legs, not a calibration gain."""
    p, pg, pl = (np.asarray(v, dtype=float) for v in zip(*_pool_map(_five_world, range(200)), strict=True))
    ok = np.isfinite(pg)  # tested: the compared p exists

    def rate(x, cond=False):
        r = np.nan_to_num(x, nan=1.0) < ALPHA
        return float(r[ok].mean() if cond else r.mean())

    r = {"tested": float(ok.mean()), "net_unconditional": rate(p), "net_conditional": rate(p, True),
         "gross_unconditional": rate(pg), "gross_conditional": rate(pg, True),
         "gross_less_unconditional": rate(pl), "gross_less_conditional": rate(pl, True)}  # fmt: skip
    _record("time shift 5 names, 10 bp, excess return (200 worlds)", r)
    assert r["gross_unconditional"] <= 0.08
