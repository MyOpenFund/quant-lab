"""Node-free summaries of a cosine matrix: the Betti-0 curve of a quantile filtration and the H0 heights.

* ``betti0_curve(C, quantiles)``: for each quantile ``q`` (strictly increasing, in (0, 1)), the threshold
  ``tau_q`` is eigenmind's ``quantile_threshold(C, q)`` (the ``q``-quantile of the off-diagonal cosines,
  clipped to [0, 1 - 1e-12]) and the graph is eigenmind's ``threshold_graph(C, tau_q)`` (edges where
  ``C > tau_q``); the curve value is its number of connected components (isolates included) divided by
  ``n``. A higher quantile gives a higher threshold and a sub-graph, so the curve is non-decreasing.
  Stability: persistence stability (the bottleneck distance between the H0 diagrams is at most the sup
  norm of the change of ``C``); the curve itself is a step function of the thresholds.
  ``betti0_distance(a, b)`` is the L1 distance between two curves of the same length.
* ``h0_heights(C)``: the single-linkage merge heights of the similarities ``C`` (the H0 death times of
  the superlevel filtration), i.e. the ``n - 1`` edge weights of a maximum spanning tree of ``C``, in
  descending order. The ``j``-th height is the largest ``t`` at which ``{C >= t}`` has at most ``n - j``
  components, a monotone function of ``C``: each height moves by at most ``max |dC|``.

Degenerate inputs (fewer than three nodes): NaN arrays and a ``[graph_degenerate]`` warning.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import numpy as np
from eigenmind.graph_construction import quantile_threshold, threshold_graph
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from quant_lab.errors import QuantLabError
from quant_lab.graph._checks import MIN_NODES, square, warn_degenerate

__all__ = [
    "FILTRATION_QUANTILES",
    "betti0_curve",
    "betti0_distance",
    "h0_heights",
    "max_spanning_tree",
]

# Parameter register: filtration quantiles.
FILTRATION_QUANTILES: tuple[float, ...] = (0.90, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995)


def check_quantiles(quantiles: Any) -> tuple[float, ...]:
    """Strictly increasing reals in (0, 1); ``[bad_params]`` otherwise."""
    try:
        qs = tuple(float(q) for q in quantiles if not isinstance(q, bool))
        ok = len(qs) == len(tuple(quantiles)) and len(qs) >= 1
    except (TypeError, ValueError):
        ok, qs = False, ()
    if not ok or not all(0 < q < 1 for q in qs) or any(b <= a for a, b in pairwise(qs)):
        raise QuantLabError(
            "bad_params", f"quantiles must be strictly increasing numbers in (0, 1), got {quantiles!r}"
        )
    return qs


def betti0_curve(C: Any, quantiles: Sequence[float] = FILTRATION_QUANTILES) -> np.ndarray:
    """Components / n of the threshold graph at each quantile threshold of ``C`` (see the module)."""
    qs = check_quantiles(quantiles)
    S = square(C, "C", adjacency=False)
    n = len(S)
    if n < MIN_NODES:
        warn_degenerate(f"betti0_curve: {n} node(s), need {MIN_NODES}")
        return np.full(len(qs), np.nan)
    out = np.empty(len(qs))
    for i, q in enumerate(qs):
        W = threshold_graph(S, quantile_threshold(S, q))
        count, _ = connected_components(sparse.csr_matrix(W), directed=False)
        out[i] = count / n
    return out


def betti0_distance(a: Any, b: Any) -> float:
    """L1 distance between two Betti-0 curves of the same length (``[bad_params]`` otherwise); NaN if
    either holds a NaN."""
    a, b = np.asarray(a, dtype=float).ravel(), np.asarray(b, dtype=float).ravel()
    if len(a) != len(b) or len(a) == 0:
        raise QuantLabError(
            "bad_params", f"curves must have the same non-zero length, got {len(a)}, {len(b)}"
        )
    if np.isnan(a).any() or np.isnan(b).any():
        return math.nan
    return float(np.abs(a - b).sum())


def max_spanning_tree(S: np.ndarray) -> list[tuple[int, int, float]]:
    """Edges ``(i, j, S[i, j])`` of a maximum spanning tree of the complete graph weighted by ``S``
    (Prim, O(n^2), diagonal ignored). Ties go to the lower index."""
    n = len(S)
    if n < 2:
        return []
    in_tree = np.zeros(n, dtype=bool)
    in_tree[0] = True
    best = S[0].astype(float).copy()
    parent = np.zeros(n, dtype=int)
    edges = []
    for _ in range(n - 1):
        cand = np.where(in_tree, -np.inf, best)
        j = int(np.argmax(cand))
        edges.append((int(parent[j]), j, float(S[parent[j], j])))
        in_tree[j] = True
        better = (~in_tree) & (S[j] > best)
        best[better] = S[j][better]
        parent[better] = j
    return edges


def h0_heights(C: Any) -> np.ndarray:
    """Single-linkage merge heights of the similarities ``C``, descending (``n - 1`` values)."""
    S = square(C, "C", adjacency=False)
    n = len(S)
    if n < MIN_NODES:
        warn_degenerate(f"h0_heights: {n} node(s), need {MIN_NODES}")
        return np.full(1, np.nan)
    return np.sort(np.array([w for _, _, w in max_spanning_tree(S)]))[::-1]
