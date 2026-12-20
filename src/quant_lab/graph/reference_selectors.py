"""eigenmind's reference selectors, the comparators any graph-based selection must beat at the same budget.

``select_reference(name, C, budget, relevance=None)`` dispatches to eigenmind 0.2.0:

* ``mmr``: ``selection_baselines.mmr(relevance, C, budget)`` (lam 0.5), Maximal Marginal Relevance
  (Carbonell and Goldstein 1998). Needs ``relevance``;
* ``facility_location``: ``selection_baselines.facility_location(C, budget)``, lazy greedy on the positive
  part of ``C`` (Lin and Bilmes 2011);
* ``kdpp_greedy``: ``selection_baselines.kdpp_greedy(C, budget)``, greedy MAP of a DPP with kernel ``C``
  (Kulesza and Taskar 2012; Chen et al. 2018);
* ``farthest_first``: ``selection_baselines.farthest_first(C, budget)``, k-centre greedy on ``1 - C``,
  starting from row 0;
* ``diverse_coverage``: ``coverage.diverse_coverage(K, budget, relevance)`` with the Gaussian chord kernel
  ``K = exp(-(1 - C) / sigma^2)``, unit diagonal, ``sigma = COVERAGE_BANDWIDTH`` (0.5, eigenmind's default).
  eigenmind builds this kernel from vectors (``build_gaussian_kernel``); here it is built from the cosine
  matrix, which gives the same matrix when ``C`` is the vectors' cosine matrix. Needs ``relevance``
  (non-negative, eigenmind's requirement).

Behaviour of eigenmind 0.2.0 relied on (read from its source): every function is deterministic (no seed,
ties broken by lower index or heap order) and returns distinct row indices in selection order;
``mmr``, ``facility_location`` and ``farthest_first`` always return ``budget`` indices; ``kdpp_greedy``
stops early when the determinant gains vanish (a rank-deficient ``C``) and ``diverse_coverage`` stops
early when no marginal gain is positive. In those two cases the selection is completed here, so the
result always has ``budget`` indices: the remaining rows are added by increasing maximum cosine to the
rows already chosen (ties by lower index), which keeps the spirit of both diversity objectives, and a
``QuantLabWarning("[selector_completed] ...")`` says how many indices were completed.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from eigenmind.coverage import diverse_coverage
from eigenmind.defaults import COVERAGE_BANDWIDTH
from eigenmind.selection_baselines import facility_location, farthest_first, kdpp_greedy, mmr

from quant_lab.errors import QuantLabError, QuantLabWarning
from quant_lab.graph._checks import square

__all__ = ["COVERAGE_BANDWIDTH", "REFERENCE_SELECTORS", "coverage_kernel", "select_reference"]

REFERENCE_SELECTORS: tuple[str, ...] = (
    "mmr",
    "facility_location",
    "kdpp_greedy",
    "farthest_first",
    "diverse_coverage",
)

_NEEDS_RELEVANCE = ("mmr", "diverse_coverage")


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
        stacklevel=3,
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


def select_reference(name: str, C: Any, budget: int, relevance: Any = None) -> np.ndarray:
    """Indices (``int64``, distinct, in selection order, exactly ``budget`` of them) picked by the
    reference selector ``name`` on the cosine matrix ``C``. Deterministic given its inputs.

    ``relevance`` is required by ``mmr`` and ``diverse_coverage`` and ignored by the others.

    Refused with ``[unknown_selector]`` (``name`` not in ``REFERENCE_SELECTORS``), ``[bad_matrix]``
    (``C`` not a finite symmetric square matrix), ``[bad_budget]`` (not an int in [1, n]),
    ``[missing_relevance]`` and ``[bad_relevance]`` (not a finite vector of length n; negative values for
    ``diverse_coverage``).
    """
    if name not in REFERENCE_SELECTORS:
        raise QuantLabError("unknown_selector", f"{name!r} is not one of {REFERENCE_SELECTORS}")
    C = square(C, "C", adjacency=False)
    n = len(C)
    if isinstance(budget, bool) or not isinstance(budget, (int, np.integer)) or not 1 <= budget <= n:
        raise QuantLabError("bad_budget", f"budget must be an int in [1, {n}], got {budget!r}")
    budget = int(budget)
    r = _relevance(relevance, n, name)
    if name == "mmr":
        picked = mmr(r, C, budget)
    elif name == "facility_location":
        picked = facility_location(C, budget)
    elif name == "kdpp_greedy":
        picked = kdpp_greedy(C, budget)
    elif name == "farthest_first":
        picked = farthest_first(C, budget)
    else:
        picked = diverse_coverage(coverage_kernel(C), budget, r)["indices"]
    return np.asarray(_complete(name, C, picked, budget), dtype=np.int64)
