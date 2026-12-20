"""eigenmind's reference selectors, the comparators any graph-based selection must beat at the same budget.

``select_reference(name, C, budget, relevance=None, **params)`` (indices) and ``select_reference_details``
(indices plus the completion disclosure) dispatch to eigenmind 0.2.0; the parameters below are eigenmind's
defaults and can be changed through keyword arguments:

* ``mmr``: ``selection_baselines.mmr(relevance, C, budget)`` (``mmr_lambda`` 0.5), Maximal Marginal
  Relevance (Carbonell and Goldstein 1998). Needs ``relevance``. Under a uniform relevance it reduces to
  ``farthest_first`` from row 0 (same picks), so with uniform relevance the five comparators are effectively
  four;
* ``facility_location``: ``selection_baselines.facility_location(C, budget)``, lazy greedy on the positive
  part of ``C`` (Lin and Bilmes 2011);
* ``kdpp_greedy``: ``selection_baselines.kdpp_greedy(C, budget)``, greedy MAP of a DPP with kernel ``C``
  (Kulesza and Taskar 2012; Chen et al. 2018);
* ``farthest_first``: ``selection_baselines.farthest_first(C, budget)``, k-centre greedy on ``1 - C``,
  starting from row ``farthest_first_start`` (0);
* ``diverse_coverage``: ``coverage.diverse_coverage(K, budget, relevance)`` with the Gaussian chord kernel
  ``K = exp(-(1 - C) / sigma^2)``, unit diagonal, ``sigma = coverage_bandwidth`` (0.5) and ``eta = coverage_relevance_weight`` (0.25).
  eigenmind builds this kernel from vectors (``build_gaussian_kernel``); here it is built from the cosine
  matrix, which gives the same matrix when ``C`` is the vectors' cosine matrix. Needs ``relevance``
  (non-negative, eigenmind's requirement).

Behaviour of eigenmind 0.2.0 relied on (read from its source): every function is deterministic (no seed,
ties broken by lower index or heap order) and returns distinct row indices in selection order;
``mmr``, ``facility_location`` and ``farthest_first`` always return ``budget`` indices; ``kdpp_greedy``
stops early when the determinant gains vanish (a rank-deficient ``C``) and ``diverse_coverage`` stops
early when no marginal gain is positive. In those two cases the selection is completed here, so the
result always has ``budget`` indices: the remaining rows are added by increasing maximum cosine to the
rows already chosen (ties by lower index), which keeps the spirit of both diversity objectives. The
completion is disclosed twice: ``select_reference_details`` returns ``native`` and ``completed`` counts
(store them with the selection), and a ``QuantLabWarning("[selector_completed] ...")`` says how many
indices were completed.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
from eigenmind.coverage import diverse_coverage
from eigenmind.defaults import COVERAGE_BANDWIDTH, COVERAGE_RELEVANCE_WEIGHT
from eigenmind.selection_baselines import facility_location, farthest_first, kdpp_greedy, mmr

from quant_lab.errors import QuantLabError, QuantLabWarning
from quant_lab.graph._checks import square

__all__ = [
    "COMPLETION_RULE",
    "COVERAGE_BANDWIDTH",
    "COVERAGE_RELEVANCE_WEIGHT",
    "FARTHEST_FIRST_START",
    "MMR_LAMBDA",
    "REFERENCE_SELECTORS",
    "coverage_kernel",
    "select_reference",
    "select_reference_details",
]

REFERENCE_SELECTORS: tuple[str, ...] = (
    "mmr",
    "facility_location",
    "kdpp_greedy",
    "farthest_first",
    "diverse_coverage",
)

_NEEDS_RELEVANCE = ("mmr", "diverse_coverage")

MMR_LAMBDA = 0.5  # eigenmind's mmr default
FARTHEST_FIRST_START = 0  # eigenmind's farthest_first default (start=None means row 0)


def coverage_kernel(C: np.ndarray, bandwidth: float = COVERAGE_BANDWIDTH) -> np.ndarray:
    """Gaussian chord kernel ``exp(-(1 - C) / bandwidth^2)`` of a cosine matrix, with a unit diagonal."""
    K = np.exp(-(1.0 - np.clip(C, -1.0, 1.0)) / bandwidth**2)
    np.fill_diagonal(K, 1.0)
    return K


def _relevance(relevance: Any, n: int, name: str) -> np.ndarray | None:
    if relevance is None:
        if name in _NEEDS_RELEVANCE:
            raise QuantLabError("missing_relevance", f"selector {name!r} needs a relevance vector")
        return None
    try:
        r = np.asarray(relevance, dtype=float)
    except (TypeError, ValueError):
        raise QuantLabError("bad_relevance", "relevance is not numeric") from None
    if r.shape != (n,) or not np.isfinite(r).all():
        raise QuantLabError(
            "bad_relevance", f"relevance must be a finite vector of length {n}, got shape {r.shape}"
        )
    if name == "diverse_coverage" and np.any(r < 0):
        raise QuantLabError("bad_relevance", "diverse_coverage needs a non-negative relevance")
    return r


COMPLETION_RULE = "lowest maximum cosine to the rows already chosen, ties by lower index"


def _complete(name: str, C: np.ndarray, picked: list[int], budget: int) -> list[int]:
    """Add rows by increasing maximum cosine to the chosen ones (ties by index) until ``budget``."""
    picked = [int(i) for i in picked]
    missing = budget - len(picked)
    if missing <= 0:
        return picked
    warnings.warn(
        f"[selector_completed] {name} stopped after {len(picked)} of {budget} picks (no positive gain left); "
        f"{missing} indices completed by lowest maximum cosine to the chosen rows",
        QuantLabWarning,
        stacklevel=4,
    )
    n = len(C)
    closeness = np.full(n, -np.inf) if not picked else C[:, picked].max(axis=1)
    available = np.ones(n, dtype=bool)
    available[picked] = False
    while len(picked) < budget:
        score = np.where(available, closeness, np.inf)
        j = int(np.argmin(score))  # first minimum: lowest index among ties
        picked.append(j)
        available[j] = False
        closeness = np.maximum(closeness, C[:, j])
    return picked


def _real(value: Any, name: str, *, lo: float, hi: float = math.inf, open_lo: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise QuantLabError("bad_selector_param", f"{name} must be a number, got {value!r}")
    v = float(value)
    if not math.isfinite(v) or v > hi or v < lo or (open_lo and v == lo):
        raise QuantLabError("bad_selector_param", f"{name}={value!r} is outside its allowed range")
    return v


def select_reference_details(
    name: str,
    C: Any,
    budget: int,
    relevance: Any = None,
    *,
    mmr_lambda: float = MMR_LAMBDA,
    coverage_bandwidth: float = COVERAGE_BANDWIDTH,
    coverage_relevance_weight: float = COVERAGE_RELEVANCE_WEIGHT,
    farthest_first_start: int = FARTHEST_FIRST_START,
) -> dict[str, Any]:
    """The reference selection with its disclosure, as a JSON-safe dict:

    ``selector``; ``indices`` (list of ``budget`` distinct ints, in selection order); ``native`` (how many
    of them eigenmind picked itself, a prefix of ``indices``); ``completed`` (how many were added by the
    completion rule, ``budget - native``); ``completion_rule``; ``params`` (the parameters the selector
    used: ``lambda`` for mmr, ``bandwidth`` and ``relevance_weight`` for diverse_coverage, ``start`` for
    farthest_first, empty otherwise).

    Keyword parameters (eigenmind's defaults; each is used only by its selector):

    * ``mmr_lambda`` in [0, 1] (0.5): MMR's relevance weight, ``1 - lambda`` weighting redundancy;
    * ``coverage_bandwidth`` > 0 (0.5): the Gaussian chord kernel's ``sigma``;
    * ``coverage_relevance_weight`` >= 0 (0.25): ``diverse_coverage``'s ``eta`` (relevance against coverage);
    * ``farthest_first_start`` in [0, n) (0): the first row of ``farthest_first``.

    Refused with ``[unknown_selector]`` (``name`` not in ``REFERENCE_SELECTORS``), ``[bad_matrix]``
    (``C`` not a finite symmetric square matrix), ``[bad_budget]`` (not an int in [1, n]),
    ``[missing_relevance]``, ``[bad_relevance]`` (not a finite vector of length n; negative values for
    ``diverse_coverage``) and ``[bad_selector_param]`` (a keyword parameter outside its range).
    """
    if name not in REFERENCE_SELECTORS:
        raise QuantLabError("unknown_selector", f"{name!r} is not one of {REFERENCE_SELECTORS}")
    C = square(C, "C", adjacency=False)
    n = len(C)
    if isinstance(budget, bool) or not isinstance(budget, (int, np.integer)) or not 1 <= budget <= n:
        raise QuantLabError("bad_budget", f"budget must be an int in [1, {n}], got {budget!r}")
    budget = int(budget)
    lam = _real(mmr_lambda, "mmr_lambda", lo=0.0, hi=1.0)
    bandwidth = _real(coverage_bandwidth, "coverage_bandwidth", lo=0.0, open_lo=True)
    eta = _real(coverage_relevance_weight, "coverage_relevance_weight", lo=0.0)
    if (
        isinstance(farthest_first_start, bool)
        or not isinstance(farthest_first_start, (int, np.integer))
        or not 0 <= farthest_first_start < n
    ):
        raise QuantLabError(
            "bad_selector_param",
            f"farthest_first_start must be an int in [0, {n}), got {farthest_first_start!r}",
        )
    r = _relevance(relevance, n, name)
    params: dict[str, Any] = {}
    if name == "mmr":
        params = {"lambda": lam}
        picked = mmr(r, C, budget, lam=lam)
    elif name == "facility_location":
        picked = facility_location(C, budget)
    elif name == "kdpp_greedy":
        picked = kdpp_greedy(C, budget)
    elif name == "farthest_first":
        params = {"start": int(farthest_first_start)}
        picked = farthest_first(C, budget, start=int(farthest_first_start))
    else:
        params = {"bandwidth": bandwidth, "relevance_weight": eta}
        picked = diverse_coverage(coverage_kernel(C, bandwidth), budget, r, relevance_weight=eta)["indices"]
    native = len(picked)
    indices = _complete(name, C, list(picked), budget)
    return {
        "selector": name,
        "indices": indices,
        "native": native,
        "completed": budget - native,
        "completion_rule": COMPLETION_RULE,
        "params": params,
    }


def select_reference(
    name: str,
    C: Any,
    budget: int,
    relevance: Any = None,
    *,
    mmr_lambda: float = MMR_LAMBDA,
    coverage_bandwidth: float = COVERAGE_BANDWIDTH,
    coverage_relevance_weight: float = COVERAGE_RELEVANCE_WEIGHT,
    farthest_first_start: int = FARTHEST_FIRST_START,
) -> np.ndarray:
    """Indices (``int64``, distinct, in selection order, exactly ``budget`` of them) picked by the
    reference selector ``name`` on the cosine matrix ``C``; deterministic given its inputs.

    ``relevance`` is required by ``mmr`` and ``diverse_coverage`` and ignored by the others. The keyword
    parameters, the refusals and the completion disclosure are those of ``select_reference_details``,
    which a caller that stores the selection should use instead (it says how many indices were completed).
    """
    details = select_reference_details(
        name,
        C,
        budget,
        relevance,
        mmr_lambda=mmr_lambda,
        coverage_bandwidth=coverage_bandwidth,
        coverage_relevance_weight=coverage_relevance_weight,
        farthest_first_start=farthest_first_start,
    )
    return np.asarray(details["indices"], dtype=np.int64)
