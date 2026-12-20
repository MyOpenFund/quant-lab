"""Decision rule over a declared family of tests.

``decide(tests, rule) -> list[Verdict]`` (one verdict per test, in order). A test is **supported** iff

1. its ``estimate`` has the sign of ``rule.direction`` (``> 0`` for ``"positive"``, ``< 0`` for
   ``"negative"``; zero is the wrong direction);
2. ``p_analytic < rule.analytic_alpha`` (default 0.05);
3. ``p_null < rule.null_alpha`` (default 0.05; the random-text null or permutation p);
4. Benjamini-Hochberg at ``q = rule.bh_q`` (default 0.10; Benjamini and Hochberg 1995) rejects on
   ``p_max = max(p_analytic, p_null)`` across **every test passed to** ``decide`` (the family).

``p_max`` uses NaN-propagating max: a missing p in either leg makes ``p_max`` NaN, the test is not
supported, and it still counts in the family size m (see ``quant_lab.stats.multiple``), so a missing test
never loosens the others' thresholds. Likewise a test in the wrong direction, or with a NaN estimate,
enters BH with p = 1.0 (its ``Verdict.p_max`` still reports ``max(p_analytic, p_null)``): it stays in m
but its small p cannot loosen the thresholds of the tests in the declared direction.

``Verdict.reason`` names the first failed condition, checked in this order: ``missing_estimate`` (NaN
estimate), ``missing_p`` (NaN in either p), ``wrong_direction``, ``analytic``, ``null``, ``bh``; it is
``None`` when the test is supported. ``Verdict.bh`` is BH's own decision on its input (``p_max``, or
1.0 as above).

Refusals: ``[invalid_parameter]`` (direction or a level outside (0, 1)), ``[duplicate_test]`` (a test id
used twice), ``[invalid_p_value]`` (a p outside [0, 1]).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from quant_lab.errors import QuantLabError
from quant_lab.stats._common import check_direction, check_open_unit, check_p_values, json_safe
from quant_lab.stats.multiple import benjamini_hochberg

__all__ = ["DecisionRule", "TestOutcome", "Verdict", "decide"]


@dataclass(frozen=True)
class DecisionRule:
    direction: Literal["positive", "negative"]
    analytic_alpha: float = 0.05
    null_alpha: float = 0.05
    bh_q: float = 0.10

    def __post_init__(self) -> None:
        check_direction(self.direction)
        for name in ("analytic_alpha", "null_alpha", "bh_q"):
            object.__setattr__(self, name, check_open_unit(getattr(self, name), name))

    def to_dict(self) -> dict:
        return json_safe(
            {
                "direction": self.direction,
                "analytic_alpha": self.analytic_alpha,
                "null_alpha": self.null_alpha,
                "bh_q": self.bh_q,
            }
        )


@dataclass(frozen=True)
class TestOutcome:
    __test__ = False  # not a pytest test class

    test_id: str
    estimate: float
    p_analytic: float
    p_null: float


@dataclass(frozen=True)
class Verdict:
    test_id: str
    supported: bool
    p_max: float
    bh: bool
    reason: str | None = None

    def to_dict(self) -> dict:
        return json_safe(
            {
                "test_id": self.test_id,
                "supported": self.supported,
                "p_max": self.p_max,
                "bh": self.bh,
                "reason": self.reason,
            }
        )


def decide(tests: list[TestOutcome], rule: DecisionRule) -> list[Verdict]:
    if not isinstance(rule, DecisionRule):
        raise QuantLabError("invalid_parameter", f"rule must be a DecisionRule, got {type(rule).__name__}")
    tests = list(tests)
    if not tests:
        return []
    ids = [t.test_id for t in tests]
    if len(set(ids)) != len(ids):
        raise QuantLabError("duplicate_test", f"test ids must be unique, got {ids}")
    pa = check_p_values([t.p_analytic for t in tests])
    pn = check_p_values([t.p_null for t in tests])
    p_max = np.maximum(pa, pn)  # NaN in either -> NaN
    est = np.array([float(t.estimate) for t in tests])
    right_way = est > 0 if rule.direction == "positive" else est < 0  # False for NaN
    bh = benjamini_hochberg(np.where(right_way | np.isnan(p_max), p_max, 1.0), rule.bh_q)
    out = []
    for i, t in enumerate(tests):
        if math.isnan(est[i]):
            reason = "missing_estimate"
        elif math.isnan(p_max[i]):
            reason = "missing_p"
        elif not right_way[i]:
            reason = "wrong_direction"
        elif not pa[i] < rule.analytic_alpha:
            reason = "analytic"
        elif not pn[i] < rule.null_alpha:
            reason = "null"
        elif not bh[i]:
            reason = "bh"
        else:
            reason = None
        out.append(Verdict(t.test_id, reason is None, float(p_max[i]), bool(bh[i]), reason))
    return out
