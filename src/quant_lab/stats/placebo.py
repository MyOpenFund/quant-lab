"""Date-shift placebo for event designs.

``shift_placebo(stat_at_shift, shifts=range(-60, 61), min_abs=6)``

``stat_at_shift(s)`` returns the test statistic computed with every event moved ``s`` sessions (rows)
along its series; ``s = 0`` is the real statistic. The null is the statistic at every shift with
``|s| >= min_abs`` (the default register: ±6 … ±60 sessions); shifts inside the band, and 0, are never
used as placebos. A shift whose statistic is NaN is dropped and counted (``n_nan``).

``p_two_sided = (1 + #{|null| >= |observed|}) / (1 + S)`` with ``S`` the number of usable shifts
(Phipson and Smyth 2010; see ``quant_lab.stats._common.monte_carlo_p``), and ``mc_se = sqrt(p (1 - p) / S)``.
A NaN observed statistic gives p NaN with ``reason`` ``observed_nan``; no usable shift gives ``no_placebo``.
Shifts of the same series are not independent draws: read the p as a placebo check, not an exact test.

``exclusion_mask(rows, shift, event_rows, within=1)``

True for each event row whose shifted row ``rows + shift`` lies within ``within`` rows of any row in
``event_rows`` (the events of the same type): such a shifted day would measure a real event, not a
placebo, and must be excluded. How callers combine the two: inside ``stat_at_shift(s)``, compute
``mask = exclusion_mask(rows, s, same_type_event_rows)`` and evaluate the statistic on the events
``rows[~mask]`` shifted by ``s`` (and on all events at ``s = 0``); the statistic at a shift where
every event is excluded should be NaN, which ``shift_placebo`` drops and counts.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from quant_lab.errors import QuantLabError
from quant_lab.stats._common import check_int, json_safe, mc_se, monte_carlo_p

__all__ = ["PlaceboResult", "exclusion_mask", "shift_placebo"]


@dataclass(frozen=True, eq=False)
class PlaceboResult:
    """The observed statistic, the usable placebo statistics (``null``, aligned with ``shifts``) and the
    two-sided p. ``to_dict()`` is JSON-safe (NaN -> None)."""

    observed: float
    null: np.ndarray
    shifts: np.ndarray
    p_two_sided: float
    n_nan: int
    min_abs: int
    reason: str | None = None

    @property
    def n_used(self) -> int:
        return int(self.null.size)

    @property
    def mc_se(self) -> float:
        return mc_se(self.p_two_sided, self.n_used)

    def to_dict(self) -> dict:
        return json_safe(
            {
                "observed": self.observed,
                "null": self.null,
                "shifts": self.shifts,
                "p_two_sided": self.p_two_sided,
                "mc_se": self.mc_se,
                "n_used": self.n_used,
                "n_nan": self.n_nan,
                "min_abs": self.min_abs,
                "reason": self.reason,
            }
        )


def _value(stat_at_shift: Callable[[int], float], s: int) -> float:
    v = stat_at_shift(s)
    if isinstance(v, bool | np.bool_) or not isinstance(v, int | float | np.integer | np.floating):
        raise QuantLabError(
            "bad_placebo_value", f"statistic at shift {s} is {type(v).__name__}, not a number"
        )
    v = float(v)
    if math.isinf(v):
        raise QuantLabError("bad_placebo_value", f"statistic at shift {s} is infinite")
    return v


def shift_placebo(
    stat_at_shift: Callable[[int], float], shifts: Iterable[int] = range(-60, 61), min_abs: int = 6
) -> PlaceboResult:
    min_abs = check_int(min_abs, "min_abs", minimum=1)
    shift_list = list(shifts)
    for s in shift_list:
        if isinstance(s, bool) or not isinstance(s, int | np.integer):
            raise QuantLabError("invalid_parameter", f"shifts must be integers, got {s!r}")
    if len(set(shift_list)) != len(shift_list):
        raise QuantLabError("invalid_parameter", "shifts contain a duplicate")
    observed = _value(stat_at_shift, 0)
    used = [int(s) for s in shift_list if abs(int(s)) >= min_abs]
    values = np.array([_value(stat_at_shift, s) for s in used], dtype=float)
    keep = ~np.isnan(values)
    p, n_used, n_nan = monte_carlo_p(values, observed, "abs")
    reason = "observed_nan" if math.isnan(observed) else ("no_placebo" if n_used == 0 else None)
    return PlaceboResult(observed, values[keep], np.array(used, dtype=int)[keep], p, n_nan, min_abs, reason)


def exclusion_mask(rows, shift: int, event_rows: Iterable[int], within: int = 1) -> np.ndarray:
    r = np.asarray(rows)
    if r.ndim != 1 or (r.size and not np.issubdtype(r.dtype, np.integer)):
        raise QuantLabError("invalid_input", f"rows must be a 1-D integer array, got {r.dtype} {r.shape}")
    if isinstance(shift, bool) or not isinstance(shift, int | np.integer):
        raise QuantLabError("invalid_parameter", f"shift must be an integer, got {shift!r}")
    within = check_int(within, "within", minimum=0)
    events = np.unique(np.asarray(list(event_rows), dtype=np.int64))
    target = r.astype(np.int64) + int(shift)
    if events.size == 0 or target.size == 0:
        return np.zeros(target.shape, dtype=bool)
    # nearest event at or above target - within; excluded when it is also at or below target + within
    pos = np.searchsorted(events, target - within, side="left")
    found = pos < events.size
    nearest = events[np.minimum(pos, events.size - 1)]
    return found & (nearest <= target + within)
