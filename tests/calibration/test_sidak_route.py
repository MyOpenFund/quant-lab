"""Size of the Sidak route on search families, through the engine's own pieces: each series' registered one-sided p
(``inference.registered_inference``, the EWC t of the mean), the family's trials (``search._trial_set`` on ledger
entries and series files, as a ledger holds them) and the corrected p of the family's best series
(``evaluate._route``). A family is a false alarm when the corrected p is below 0.05.

Families:

- ``equicorrelated``: N series without drift (N 5 and 20), each AR(1) 0.3 with innovations correlated at 0.5,
  T 1250;
- ``period``: one driftless series of 2,500 sessions cut into 8 windows of 750, each shifted by 250 (a period picked
  after the data); the windows correlate at 1 on their common dates, so N_eff rests on the overlap share;
- ``staggered``: 10 models, each with a near-twin (its series plus noise of 5 % of its scale), on windows of 260
  sessions staggered by 10: the twins correlate at about 1, the models share 250 dates, too few to measure;
- ``drifted``: the equicorrelated families of N 5 with a drift on one series (t about 8): the route must reject;
- ``skewed``: one monthly series of 60 values, left-skewed (a centred, negated gamma of shape 2) without drift: the
  EWC t's size on a short skewed sample, with the PSR's beside it (a measure, recorded; its bound only guards a
  regression).

The full-size tests (marker ``calibration``, opt-in with QUANT_LAB_CALIBRATION=1) assert the 95 % Wilson upper
bound of each false-alarm rate at most ``SIZE_BOUND`` (the skewed case at most ``SKEW_BOUND``) and record the rates
(``calibration_record.record``), quoted in docs/INFERENCE.md. The reduced copy (``slow``) runs the first
``REDUCED_FAMILIES`` families of the same seeds through the same code and pins the hit counts measured there
(``REDUCED_HITS``, within ``REDUCED_SLACK``), with three controls: the uncorrected best p is oversized (its Wilson
lower bound above ``SIZE_BOUND``), the route sits between Sidak over the full N and no correction (and rejects at
least once), and every drifted family is rejected. Every rate is a function of the seeds only.

Measured (seed 20261223, full size, the route's false-alarm rate with its Wilson upper bound; uncorrected; Sidak over
the full N): equicorrelated N 5, 6.1 % (7.2 %; 14.7 %; 4.3 %); N 20, 5.7 % (6.8 %; 33.3 %; 3.9 %); period, 3.7 %
(4.6 %; 23.5 %; 3.4 %); staggered near-twins, 2.4 % (3.2 %; 40.8 %; 2.1 %); skewed monthly (10,000 series), the
route 6.7 % (7.2 %), the PSR 5.1 %. Reduced copy (300 families): route hits 27, 15, 6 and 9; 27 of 300 (9 %) at N 5
is 2.1 binomial standard errors above the full-size 6.1 %: a draw that happens about once in fifty, the first 300
families of the 2,000 the full-size test measures.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import math
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter

from backtest_world import sheet_dict
from calibration_record import record
from quant_lab.backtest import parse_sheet
from quant_lab.backtest.inference import StatisticSeries, registered_inference
from quant_lab.backtest.search import LedgerEntry, LedgerHypothesis, _trial_set, series_file_of
from quant_lab.stats import sidak

evaluate_mod = importlib.import_module("quant_lab.backtest.evaluate")

SEED = 20261223
AR = 0.3
RHO = 0.5
T = 1250
BURN = 200
N_GRID = (5, 20)
FAMILIES = 2_000
REDUCED_FAMILIES = 300
PERIOD_LENGTH, PERIOD_WINDOW, PERIOD_SHIFT, PERIOD_N = 2_500, 750, 250, 8
STAGGER_K, STAGGER_WINDOW, STAGGER_SHIFT, STAGGER_TWIN = 10, 260, 10, 0.05
DRIFT = 0.003  # a return per session on one series of the drifted families: a t of about 8
DRIFTED_FAMILIES = 50
SKEW_T = 60
SKEW_SHAPE = 2.0
LEVEL = 0.05
SIZE_BOUND = 0.08
"""The bound on the route's false-alarm rate at a nominal 5 % [OURS: measured]."""
SKEW_BOUND = 0.15
"""The bound on the skewed monthly case [OURS: a regression guard on a measured oversize]."""
REDUCED_HITS = {
    ("equicorrelated", 5): 27,
    ("equicorrelated", 20): 15,
    ("period", PERIOD_N): 6,
    ("staggered", 2 * STAGGER_K): 9,
}
REDUCED_SLACK = 2

SHEET = parse_sheet(sheet_dict(hypothesis={"quantity": "excess_return", "direction": "greater"}))
HYP = LedgerHypothesis(quantity="excess_return", benchmark=None, direction="greater", threshold=0.0)
AT = datetime(2026, 1, 1, tzinfo=UTC)


def _dates(n: int) -> tuple:
    return tuple(pd.Timestamp("2000-01-03", tz="UTC") + pd.Timedelta(days=i) for i in range(n))


DATES = _dates(PERIOD_LENGTH)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """The 95 % Wilson score interval of ``k`` hits in ``n``."""
    p = k / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    d = 1 + z * z / n
    return (centre - half) / d, (centre + half) / d


def equicorrelated(n: int, rng: np.random.Generator, drift: float = 0.0) -> list[tuple[tuple, np.ndarray]]:
    """``n`` AR(1) ``AR`` series of ``T`` values whose innovations share a common factor (correlation ``RHO``); the
    first one drifts by ``drift``."""
    common = rng.standard_normal(T + BURN)
    own = rng.standard_normal((n, T + BURN))
    shocks = math.sqrt(RHO) * common + math.sqrt(1.0 - RHO) * own
    x = lfilter([1.0], [1.0, -AR], shocks, axis=1)[:, BURN:] * 0.01
    x[0] += drift
    return [(DATES[:T], v) for v in x]


def period_windows(rng: np.random.Generator) -> list[tuple[tuple, np.ndarray]]:
    x = rng.normal(0.0, 0.01, PERIOD_LENGTH)
    return [(DATES[a : a + PERIOD_WINDOW], x[a : a + PERIOD_WINDOW])
            for a in range(0, PERIOD_SHIFT * PERIOD_N, PERIOD_SHIFT)]  # fmt: skip


def staggered(rng: np.random.Generator) -> list[tuple[tuple, np.ndarray]]:
    out = []
    for i in range(STAGGER_K):
        a = STAGGER_SHIFT * i
        base = rng.normal(0.0, 0.01, STAGGER_WINDOW)
        twin = base + STAGGER_TWIN * 0.01 * rng.standard_normal(STAGGER_WINDOW)
        out += [(DATES[a : a + STAGGER_WINDOW], base), (DATES[a : a + STAGGER_WINDOW], twin)]
    return out


def _key(d) -> str:
    return d.isoformat()


def _entries(series: list[tuple[tuple, np.ndarray]], root: Path) -> list[tuple[LedgerEntry, LedgerEntry]]:
    """A start and a completion per series (one variant each, one family), its series file written under ``root``."""
    out = []
    for k, (dates, v) in enumerate(series):
        rid = f"r{k:04d}"
        f = root / series_file_of(rid)
        f.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        pd.DataFrame({"date": [_key(d) for d in dates], "attribution_return": v, "statistic": v}).to_parquet(
            buf, index=False
        )
        raw = buf.getvalue()
        f.write_bytes(raw)
        h = hashlib.sha256(str(k).encode()).hexdigest()
        start = LedgerEntry(kind="start", run_id=rid, at=AT, prev_hash="g", sheet_id="cal", sheet_hash=h,
                            variant_hash=h, family="cal", hypothesis=HYP, currency="USD", data_fingerprint="fp",
                            model_code_version={}, kind_of_run="run", prepared=False)  # fmt: skip
        done = LedgerEntry(kind="complete", run_id=rid, at=AT, prev_hash="g", series_file=series_file_of(rid),
                           series_sha256=hashlib.sha256(raw).hexdigest(), n=int(v.size), frequency="session",
                           quantity="excess_return")  # fmt: skip
        out.append((start, done))
    return out


def family_ps(series: list[tuple[tuple, np.ndarray]]) -> tuple[float, float, float]:
    """The best series' p uncorrected, through the route (``evaluate._route`` on ``search._trial_set``), and Sidak
    over the full N."""
    regs = [
        registered_inference(SHEET, None, StatisticSeries("excess_return", "session", d, v))
        for d, v in series
    ]
    best = int(np.argmin([r.p_one_sided for r in regs]))
    with tempfile.TemporaryDirectory() as tmp:
        pairs = _entries(series, Path(tmp))
        window = [e for pair in pairs for e in pair]
        trials = _trial_set(
            window, pairs[best][0], pairs[best][1], family="cal", min_common=252, root=Path(tmp)
        )
    p = regs[best].p_one_sided
    _, routed, _ = evaluate_mod._route(SHEET, regs[best], series[best][1], trials)
    return float(p), float(routed), float(sidak(p, len(series)))


def _families(kind: str, n: int, count: int, drift: float = 0.0):
    rng = np.random.default_rng(
        [SEED, n, {"equicorrelated": 0, "period": 1, "drifted": 2, "staggered": 4}[kind]]
    )
    for _ in range(count):
        if kind == "period":
            yield period_windows(rng)
        elif kind == "staggered":
            yield staggered(rng)
        else:
            yield equicorrelated(n, rng, drift)


def hits(kind: str, n: int, count: int, drift: float = 0.0) -> dict[str, int]:
    out = {"uncorrected": 0, "route": 0, "full_n": 0}
    for fam in _families(kind, n, count, drift):
        p, routed, full = family_ps(fam)
        out["uncorrected"] += p < LEVEL
        out["route"] += routed < LEVEL
        out["full_n"] += full < LEVEL
    return out


def skewed(count: int) -> tuple[int, int]:
    """Route (N 1) and PSR false alarms on ``count`` left-skewed monthly series without drift."""
    rng = np.random.default_rng([SEED, SKEW_T, 3])
    route = psr = 0
    dates = DATES[:SKEW_T]
    for _ in range(count):
        v = -(rng.gamma(SKEW_SHAPE, 1.0, SKEW_T) - SKEW_SHAPE) / math.sqrt(SKEW_SHAPE) * 0.04
        reg = registered_inference(SHEET, None, StatisticSeries("excess_return", "session", dates, v))
        _, routed, dsr = evaluate_mod._route(SHEET, reg, v, None)
        route += routed < LEVEL
        psr += 1.0 - dsr.dsr < LEVEL
    return route, psr


CASES = [("equicorrelated", 5), ("equicorrelated", 20), ("period", PERIOD_N), ("staggered", 2 * STAGGER_K)]


@pytest.mark.calibration
@pytest.mark.parametrize(("kind", "n"), CASES)
def test_sidak_route_size(kind, n):
    h = hits(kind, n, FAMILIES)
    upper = wilson(h["route"], FAMILIES)[1]
    record(f"sidak_route_size_{kind}", h["route"] / FAMILIES, n=n, families=FAMILIES, seed=SEED, wilson_upper=upper,
           uncorrected=h["uncorrected"] / FAMILIES, full_n=h["full_n"] / FAMILIES)  # fmt: skip
    assert upper <= SIZE_BOUND, (kind, n, h)


@pytest.mark.calibration
def test_skewed_monthly_size():
    route, psr = skewed(FAMILIES * 5)
    m = FAMILIES * 5
    record("sidak_route_size_skewed_monthly", route / m, psr=psr / m, T=SKEW_T, series=m, seed=SEED,
           wilson_upper=wilson(route, m)[1])  # fmt: skip
    assert wilson(route, m)[1] <= SKEW_BOUND, (route / m, psr / m)


@pytest.mark.slow
@pytest.mark.parametrize(("kind", "n"), CASES)
def test_sidak_route_size_reduced(kind, n):
    h = hits(kind, n, REDUCED_FAMILIES)
    record(f"sidak_route_size_reduced_{kind}", h["route"] / REDUCED_FAMILIES, n=n, **h)
    pinned = REDUCED_HITS[(kind, n)]
    if pinned is not None:
        assert abs(h["route"] - pinned) <= REDUCED_SLACK, h
    assert wilson(h["uncorrected"], REDUCED_FAMILIES)[0] > SIZE_BOUND, h  # the search is there to correct
    assert h["full_n"] <= h["route"] <= h["uncorrected"] and h["route"] > 0, h


@pytest.mark.slow
def test_sidak_route_rejects_a_drifted_family():
    h = hits("drifted", 5, DRIFTED_FAMILIES, drift=DRIFT)
    assert h["route"] == DRIFTED_FAMILIES, h
