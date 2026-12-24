"""Calibration of the conclusion's status (``conclusion.status_of``) on search families with a known truth, through
the engine's own pieces: each series' registered inference (``inference.registered_inference``, the EWC t of the
mean), the family's trials (``search._trial_set`` on ledger entries and series files), the corrected p of the series
judged (``evaluate._route``), then the figures and the status of a registered leg built from them
(``conclusion.figures``, ``conclusion.status_of``). The shuffle test is taken as passed (``null_p`` 0): the worst
case for a false ``significant``, since a real null can only refuse more.

Families (seed ``SEED``):

- ``luck``: 20 driftless series, each AR(1) 0.3 with innovations correlated at 0.5, T 1250; the best series (the
  lowest registered p) is judged. A ``significant`` is a false alarm: its rate is the conclusion's size.
- ``useful_edge``: 5 such series of T 2520 (10 years), the first with a true mean of exactly the useful gain
  (``USEFUL_GAIN`` a year); the first series is judged. A ``no_useful_gain`` denies a gain that is useful: its rate
  is the size of that answer (the bound is at the corrected level, so it sits at or below the level).
- ``power``: one iid normal series of sd ``SIGMA``, T 2520, true mean ``0.4 SIGMA / sqrt(252)`` (an annual Sharpe
  ratio of 0.4 over 10 years). The rate at which the corrected p passes is set against the exact power of the EWC t
  (``stats.power.power_noncentral_t`` at ``ewc_nu(T)``, about 0.35).

The full-size tests (marker ``calibration``, opt-in with QUANT_LAB_CALIBRATION=1) run ``FAMILIES`` families a case,
assert the 95 % Wilson upper bound of the two sizes at most ``SIZE_BOUND`` and the expected power inside the Wilson
interval widened by ``POWER_SLACK``, and record the rates (``calibration_record.record``), quoted in
docs/INFERENCE.md. The reduced copy (``slow``) runs the first ``REDUCED_FAMILIES`` families of the same streams
through the same code and pins the hit counts measured there (``REDUCED_HITS``, within ``REDUCED_SLACK``).

Measured (seed 20261224, full size, the rate with its binomial standard error and 95 % Wilson interval): ``luck``,
``significant`` in 5.65 % of families (0.52 %; [4.7 %, 6.7 %]), every one also passing the corrected p, the other
94.35 % ``cannot_conclude``; ``useful_edge``, ``no_useful_gain`` in 1.9 % (0.31 %; [1.4 %, 2.6 %]), ``significant``
2.3 %; ``power``, the corrected p passes in 34.8 % (1.07 %; [32.7 %, 36.9 %]) against an exact power of 34.8 %.
Reduced copy (300 families): hits 12, 4 and 104.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

from backtest_world import sheet_dict
from calibration_record import record
from calibration_world import dates, entries, equicorrelated, wilson
from quant_lab.backtest import parse_sheet
from quant_lab.backtest.conclusion import Leg, figures, status_of
from quant_lab.backtest.evaluate import _route
from quant_lab.backtest.inference import StatisticSeries, registered_inference
from quant_lab.backtest.metrics import PERIODS_PER_YEAR
from quant_lab.backtest.search import _trial_set
from quant_lab.stats.hac import ewc_nu
from quant_lab.stats.power import power_noncentral_t

SEED = 20261224
LEVEL = 0.05
USEFUL_GAIN = 0.01
"""The sheet's default useful gain, a return a year."""
FAMILIES = 2_000
REDUCED_FAMILIES = 300
LUCK_N, LUCK_T = 20, 1250
EDGE_N, EDGE_T = 5, 2520
POWER_T, POWER_SHARPE, SIGMA = 2520, 0.4, 0.01
SIZE_BOUND = 0.08
"""The bound on a nominal 5 % answer's rate [OURS: as the Sidak route's calibration]."""
POWER_SLACK = 0.03
"""The widening of the Wilson interval the expected power must fall in [OURS: the EWC t's own size distortion]."""
REDUCED_HITS = {"luck": 12, "useful_edge": 4, "power": 104}
REDUCED_SLACK = 2
CASES = ("luck", "useful_edge", "power")

SHEET = parse_sheet(sheet_dict(hypothesis={"quantity": "excess_return", "direction": "greater"}))
POWER_MEAN = POWER_SHARPE * SIGMA / math.sqrt(PERIODS_PER_YEAR)


def _families(case: str, count: int):
    rng = np.random.default_rng([SEED, CASES.index(case)])
    for _ in range(count):
        if case == "luck":
            yield equicorrelated(LUCK_N, rng, t=LUCK_T)
        elif case == "useful_edge":
            yield equicorrelated(EDGE_N, rng, USEFUL_GAIN / PERIODS_PER_YEAR, t=EDGE_T)
        else:
            yield [(dates(POWER_T), rng.normal(POWER_MEAN, SIGMA, POWER_T))]


def outcome(series: list[tuple[tuple, np.ndarray]], pick: str) -> tuple[str, bool]:
    """The status of the judged series (the best, or the first) and whether its corrected p passed."""

    def reg(i: int):
        return registered_inference(SHEET, None, StatisticSeries("excess_return", "session", *series[i]))

    if pick == "best":
        regs = [reg(i) for i in range(len(series))]
        k = int(np.argmin([r.p_one_sided for r in regs]))
        r = regs[k]
    else:
        k, r = 0, reg(0)
    trials = None  # one series: N_eff is 1, as a run alone in its family
    if len(series) > 1:
        with tempfile.TemporaryDirectory() as tmp:
            pairs = entries(series, Path(tmp))
            window = [e for pair in pairs for e in pair]
            trials = _trial_set(
                window, pairs[k][0], pairs[k][1], family="cal", min_common=252, root=Path(tmp)
            )
    _, routed, _ = _route(SHEET, r, series[k][1], trials)
    count = 1.0 if trials is None else float(trials.n_eff)
    leg = Leg(kind="registered", quantity="excess_return", direction="greater", threshold=0.0, estimate=r.estimate,
              se=r.se, nu=r.nu, n=r.n, corrected_p=routed, count=count, count_kind="n_eff",
              tries=len(series), reference="cash", units="return per session")  # fmt: skip
    fig = figures(leg, useful_gain=USEFUL_GAIN, volatility_annual=None)
    decision = {"attainable": True, "degraded_reasons": [], "disclosures": [], "analytic_p_corrected": routed,
                "null_p": 0.0}  # fmt: skip
    status, _, _ = status_of(leg, fig, decision, USEFUL_GAIN)
    return status, routed is not None and float(routed) < LEVEL


def tally(case: str, count: int) -> dict[str, int]:
    """Per status, plus ``analytic_pass`` (corrected p below the level) and ``hits`` (the case's measured event)."""
    out = {
        "significant": 0,
        "cannot_conclude": 0,
        "no_useful_gain": 0,
        "cannot_answer": 0,
        "analytic_pass": 0,
    }
    for fam in _families(case, count):
        status, passed = outcome(fam, "best" if case == "luck" else "first")
        out[status] += 1
        out["analytic_pass"] += passed
    out["hits"] = out[
        {"luck": "significant", "useful_edge": "no_useful_gain", "power": "analytic_pass"}[case]
    ]
    return out


def expected_power() -> float:
    return power_noncentral_t(POWER_MEAN, SIGMA / math.sqrt(POWER_T), ewc_nu(POWER_T), LEVEL)


def _check_controls(case: str, h: dict[str, int]) -> None:
    assert h["cannot_answer"] == 0, h
    if case == "luck":
        assert h["significant"] <= h["analytic_pass"], h  # the conclusion never passes what the rule refuses
    if case == "power":
        assert h["significant"] == h["analytic_pass"], (
            h
        )  # a Sharpe of 0.4 that passes is far above 1 % a year


@pytest.mark.calibration
@pytest.mark.parametrize("case", CASES)
def test_conclusion_size(case):
    h = tally(case, FAMILIES)
    lo, hi = wilson(h["hits"], FAMILIES)
    rate = h["hits"] / FAMILIES
    record(f"conclusion_{case}", rate, families=FAMILIES, seed=SEED, wilson_lower=lo, wilson_upper=hi,
           se=math.sqrt(rate * (1 - rate) / FAMILIES), **({"expected": expected_power()} if case == "power" else {}),
           **{k: v for k, v in h.items() if k != "hits"})  # fmt: skip
    _check_controls(case, h)
    if case == "power":
        assert lo - POWER_SLACK <= expected_power() <= hi + POWER_SLACK, (h, expected_power())
    else:
        assert hi <= SIZE_BOUND, h


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES)
def test_conclusion_size_reduced(case):
    h = tally(case, REDUCED_FAMILIES)
    record(f"conclusion_reduced_{case}", h["hits"] / REDUCED_FAMILIES, **h)
    _check_controls(case, h)
    assert abs(h["hits"] - REDUCED_HITS[case]) <= REDUCED_SLACK, h
