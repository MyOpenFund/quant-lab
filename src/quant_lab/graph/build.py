"""Building graphs from vectors under a ``GraphRule``, through eigenmind only, and comparing rules.

Pipeline: ``normalize_embeddings`` -> ``cosine_matrix`` -> ``quantile_threshold`` / ``threshold_graph`` /
``knn_graph(mutual=True)`` -> ``graph_summary``. Behaviour of eigenmind 0.2.0 this module relies on
(read from its source and checked by the tests):

* ``cosine_matrix`` returns a symmetric matrix clipped to [-1, 1] with an exact unit diagonal;
* ``quantile_threshold`` takes the quantile of the strict upper triangle (diagonal excluded) and clips
  it to [0, 1 - 1e-12];
* ``threshold_graph`` keeps ``C > tau`` (strict) with the cosine as weight and a zero diagonal;
* ``knn_graph`` excludes the vertex itself, breaks ties at the k-th neighbour by lower index (stable
  sort), keeps an edge only if both endpoints pick each other, and drops edges with cosine <= 0;
* ``graph_summary`` counts isolated nodes as components (and also reports them as ``isolates``);
* ``normalize_embeddings`` refuses a zero input row and, when centring leaves a zero row (identical
  points, too few points), falls back to plain row normalisation with a RuntimeWarning. Here that one
  warning (matched on its message) is captured and disclosed as ``summary["centring_applied"] = "none"``
  and ``summary["centring_fallback"] = True``; any other warning is re-emitted unchanged.

Degenerate inputs: with fewer than three nodes, or a mutual k-NN rule with ``k >= n - 1`` (no node can
have k neighbours that are not all the others), the rule is not applied: the graph is edgeless,
``threshold_used`` is ``None`` and ``summary["rule_skipped"]`` is ``True``. ``summary["graph_degenerate"]``
is ``True`` whenever fewer than three nodes are non-isolated (which includes every skipped graph);
graph measures read it and return NaN. Bad arrays and zero vectors are coded errors; identical vectors
give a defined graph.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from eigenmind.graph_construction import (
    cosine_matrix,
    graph_summary,
    knn_graph,
    normalize_embeddings,
    quantile_threshold,
    threshold_graph,
)
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from quant_lab.errors import QuantLabError
from quant_lab.graph.rule import (
    ADAPTIVE_FALLBACK_QUANTILE,
    ADAPTIVE_FLOOR,
    ADAPTIVE_MAX_SHARE,
    ADAPTIVE_MIN_COMPONENTS,
    ADAPTIVE_QUANTILES,
    GRAPH_MAX_NODES,
    GraphRule,
)

__all__ = [
    "COMPARE_COLUMNS",
    "Graph",
    "build_graph",
    "compare_rules",
    "mutual_knn",
    "mutual_knn_rowwise",
    "quantile_graph",
]

COMPARE_COLUMNS = [
    "set_index",
    "rule",
    "rule_hash",
    "n",
    "edge_jaccard",
    "giant_share",
    "isolates_share",
    "components_per_100",
    "rule_fallback",
    "jaccard_nan",
    "centring_applied",
    "subsample_centring_fallbacks",
    "subsample_rule_fallbacks",
]

# The start of eigenmind 0.2.0's own centring-fallback warning (graph_construction.normalize_embeddings).
_CENTRING_FALLBACK_MESSAGE = "Centring/top-PC removal leaves a zero row"


@dataclass(frozen=True, eq=False)
class Graph:
    """A built graph: weighted adjacency ``W`` (cosines, zero diagonal), the cosine matrix ``C`` it was
    cut from, the threshold actually used (``None`` for mutual k-NN and skipped graphs) and the
    summary: eigenmind's ``graph_summary(W)`` plus ``rule_hash``, ``threshold_used``,
    ``raw_threshold`` (the quantile before eigenmind's clipping to [0, 1 - 1e-12]; ``tau`` for ``fixed``),
    ``threshold_clipped``, ``giant_share``, ``rule_fallback``, ``adaptive_quantile``, ``centring``
    (declared), ``centring_applied`` (used), ``centring_fallback``, ``rule_skipped`` and
    ``graph_degenerate``."""

    W: np.ndarray
    C: np.ndarray
    threshold_used: float | None
    summary: dict[str, Any]


def _vectors(vectors: Any) -> np.ndarray:
    try:
        V = np.asarray(vectors, dtype=float)
    except (TypeError, ValueError) as exc:
        raise QuantLabError("bad_vector", f"vectors are not numeric: {exc}") from None
    if V.ndim != 2 or V.shape[0] == 0 or V.shape[1] == 0:
        raise QuantLabError("bad_vector", f"vectors must be a non-empty 2-D array, got shape {V.shape}")
    if not np.isfinite(V).all():
        raise QuantLabError("bad_vector", "vectors contain NaN or infinite values")
    if len(V) > GRAPH_MAX_NODES:
        raise QuantLabError(
            "graph_too_large", f"{len(V)} nodes exceed the dense graph limit of {GRAPH_MAX_NODES}"
        )
    if np.any(np.linalg.norm(V, axis=1) == 0):
        raise QuantLabError("zero_vector", "a vector has zero norm and no direction")
    return V


def _normalise(V: np.ndarray, rule: GraphRule) -> tuple[np.ndarray, bool]:
    center = rule.centring != "none"
    remove_top = rule.top_d if rule.centring == "all_but_top" else 0
    if remove_top >= V.shape[1]:
        raise QuantLabError("bad_rule", f"top_d={remove_top} must be below the dimension {V.shape[1]}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        U = normalize_embeddings(V, center=center, remove_top=remove_top)
    fallback = False
    for w in caught:
        if issubclass(w.category, RuntimeWarning) and str(w.message).startswith(_CENTRING_FALLBACK_MESSAGE):
            fallback = True
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno, source=w.source)
    return U, fallback


def _component_sizes(W: np.ndarray) -> np.ndarray:
    _, labels = connected_components(sparse.csr_matrix(W), directed=False)
    return np.bincount(labels)


def _meets_adaptive_rule(W: np.ndarray) -> bool:
    sizes = _component_sizes(W)
    return bool(
        int(np.sum(sizes >= 2)) >= ADAPTIVE_MIN_COMPONENTS and sizes.max() <= ADAPTIVE_MAX_SHARE * len(W)
    )


def _raw_quantile(C: np.ndarray, q: float) -> float:
    """The off-diagonal quantile eigenmind's ``quantile_threshold`` computes before clipping."""
    return float(np.quantile(C[np.triu_indices(len(C), 1)], q))


def _adaptive(C: np.ndarray) -> tuple[np.ndarray, float, float, float | None]:
    """(W, threshold, raw quantile behind it, accepted quantile or None when the fallback was used)."""
    for q in ADAPTIVE_QUANTILES:
        tau = quantile_threshold(C, q)
        if tau < ADAPTIVE_FLOOR:
            continue
        W = threshold_graph(C, tau)
        if _meets_adaptive_rule(W):
            return W, tau, _raw_quantile(C, q), q
    tau = max(quantile_threshold(C, ADAPTIVE_FALLBACK_QUANTILE), ADAPTIVE_FLOOR)
    return threshold_graph(C, tau), tau, _raw_quantile(C, ADAPTIVE_FALLBACK_QUANTILE), None


def build_graph(vectors: np.ndarray, rule: GraphRule) -> Graph:
    """Build the graph of ``vectors`` (one row per node) under ``rule``.

    Refused with ``[bad_vector]`` (not a finite non-empty 2-D numeric array), ``[graph_too_large]``
    (more than ``GRAPH_MAX_NODES`` rows, checked before any n x n allocation), ``[zero_vector]``,
    and ``[bad_rule]`` (``top_d`` not below the dimension, or not a ``GraphRule``). Small graphs are
    never an error (see the module docstring).
    """
    if not isinstance(rule, GraphRule):
        raise QuantLabError("bad_rule", f"expected a GraphRule, got {type(rule).__name__}")
    V = _vectors(vectors)
    n = len(V)
    U, centring_fallback = _normalise(V, rule)
    C = cosine_matrix(U)
    adaptive_q: float | None = None
    rule_fallback = False
    skipped = n < 3 or (rule.rule == "mutual_knn" and rule.k >= n - 1)
    tau: float | None
    raw: float | None
    if skipped:
        W, tau, raw = np.zeros((n, n)), None, None
    elif rule.rule == "quantile":
        tau, raw = quantile_threshold(C, rule.q), _raw_quantile(C, rule.q)
        W = threshold_graph(C, tau)
    elif rule.rule == "fixed":
        tau = raw = float(rule.tau)
        W = threshold_graph(C, tau)
    elif rule.rule == "mutual_knn":
        W, tau, raw = knn_graph(C, rule.k, mutual=True), None, None
    else:
        W, tau, raw, adaptive_q = _adaptive(C)
        rule_fallback = adaptive_q is None
    # clipped: eigenmind moved the quantile into [0, 1 - 1e-12] (the adaptive floor is not a clip)
    clipped = raw is not None and float(np.clip(raw, 0.0, 1 - 1e-12)) != raw
    summary = dict(graph_summary(W))
    summary.update(
        rule_hash=rule.rule_hash,
        threshold_used=tau,
        raw_threshold=raw,
        threshold_clipped=bool(clipped),
        giant_share=summary["largest_component"] / n,
        rule_fallback=rule_fallback,
        adaptive_quantile=adaptive_q,
        centring=rule.centring,
        centring_applied="none" if centring_fallback else rule.centring,
        centring_fallback=centring_fallback,
        rule_skipped=skipped,
        graph_degenerate=n - summary["isolates"] < 3,
    )
    return Graph(W=W, C=C, threshold_used=tau, summary=summary)


def mutual_knn(vectors: np.ndarray, k: int = 10, *, centring: str = "mean", top_d: int = 0) -> Graph:
    """The mutual k-nearest-neighbour graph of ``vectors``: ``build_graph(vectors, GraphRule(rule="mutual_knn",
    k=k, centring=centring, top_d=top_d))``. The default ``k`` is the parameters register's (10)."""
    return build_graph(vectors, GraphRule(rule="mutual_knn", k=k, centring=centring, top_d=top_d))  # type: ignore[arg-type]


def quantile_graph(vectors: np.ndarray, q: float = 0.97, *, centring: str = "mean", top_d: int = 0) -> Graph:
    """The graph keeping cosines strictly above their ``q``-quantile: ``build_graph(vectors,
    GraphRule(rule="quantile", q=q, centring=centring, top_d=top_d))``. The default ``q`` is the parameters
    register's (0.97)."""
    return build_graph(vectors, GraphRule(rule="quantile", q=q, centring=centring, top_d=top_d))  # type: ignore[arg-type]


def mutual_knn_rowwise(C: np.ndarray, k: int, rows: Sequence[int]) -> dict[int, list[int]]:
    """Mutual k-NN neighbours of the given rows only, equal row by row to eigenmind's
    ``knn_graph(C, k, mutual=True)`` (neighbour indices in increasing order).

    Same conventions as eigenmind: a vertex is not its own neighbour; the k nearest of a row are the
    first k of a stable descending sort, so ties are broken by lower index; an edge needs each endpoint
    among the other's k nearest and a cosine > 0. Cost per row: one O(n log n) sort plus one O(n) rank
    check per candidate, without building the n x n graph.

    Refused with ``[bad_matrix]`` (not a finite square matrix), ``[bad_rule]`` (``k`` not an int >= 1),
    ``[knn_k_too_large]`` (``k >= n``) and ``[bad_rows]`` (a row that is not an int in [0, n)).
    """
    C = np.asarray(C, dtype=float)
    if C.ndim != 2 or C.shape[0] != C.shape[1] or not np.isfinite(C).all():
        raise QuantLabError("bad_matrix", f"C must be a finite square matrix, got shape {C.shape}")
    n = len(C)
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise QuantLabError("bad_rule", f"k must be an int >= 1, got {k!r}")
    if k >= n:
        raise QuantLabError("knn_k_too_large", f"k={k} must be below the number of nodes {n}")
    try:
        rows = list(rows)
    except TypeError:
        raise QuantLabError("bad_rows", "rows must be an iterable of ints") from None
    if any(isinstance(r, bool) or not isinstance(r, (int, np.integer)) or not 0 <= r < n for r in rows):
        raise QuantLabError("bad_rows", f"rows must be ints in [0, {n})")
    rows = [int(r) for r in rows]

    def nearest(i: int) -> np.ndarray:
        s = C[i].copy()
        s[i] = -np.inf
        return np.argsort(-s, kind="stable")[:k]

    def picks(j: int, i: int) -> bool:
        """Whether i is among j's k nearest: fewer than k others rank before it in j's stable order."""
        s = C[j].copy()
        s[j] = -np.inf
        ahead = np.count_nonzero(s > s[i]) + np.count_nonzero(s[:i] == s[i])
        return ahead < k

    out: dict[int, list[int]] = {}
    for i in rows:
        if i in out:
            continue
        out[i] = sorted(int(j) for j in nearest(i) if C[i, j] > 0.0 and picks(int(j), i))
    return out


def _edge_set(W: np.ndarray) -> set[tuple[int, int]]:
    i, j = np.nonzero(np.triu(W, 1))
    return set(zip(i.tolist(), j.tolist(), strict=True))


def _jaccard(a: set, b: set) -> float:
    """Jaccard index; NaN when both sets are empty (no edges is no evidence of stability)."""
    union = a | b
    return math.nan if not union else len(a & b) / len(union)


def compare_rules(
    vector_sets: Sequence[np.ndarray],
    rules: Sequence[GraphRule],
    *,
    rng: np.random.Generator,
    B: int = 20,
    frac: float = 0.8,
) -> pd.DataFrame:
    """Score candidate rules on stability and structure only (vectors in, no outcome of any kind).

    One row per (vector set, rule), sets in order then rules in order, with the columns
    ``COMPARE_COLUMNS``:

    * ``edge_jaccard``: mean, ignoring NaN, over ``B`` subsamples of ``round(frac * n)`` nodes drawn
      without replacement of the Jaccard index between the edge set of the graph rebuilt on the
      subsample (centring and threshold recomputed there, as the rule would on that data) and the full
      graph's edges restricted to the subsample's nodes. Two empty edge sets give NaN, counted in
      ``jaccard_nan``; all NaN gives NaN. The subsamples are drawn once per vector set and shared by all
      rules, so rules are compared on the same draws. The score is not comparable across rule families:
      a quantile rule fixes the edge count, a k-NN rule the degree, a fixed threshold neither, so read it
      next to the structure columns;
    * ``giant_share``, ``isolates_share``, ``components_per_100``: from the full graph, as
      ``largest_component / n``, ``isolates / n`` and ``100 * components / n``;
    * ``rule_fallback`` and ``centring_applied``: the full graph's adaptive fallback flag and the centring
      actually used; ``subsample_centring_fallbacks`` and ``subsample_rule_fallbacks``: how many of the
      ``B`` subsample graphs fell back.

    Refused with ``[bad_compare]``: ``vector_sets`` or ``rules`` not an iterable or empty, a rule that
    is not a ``GraphRule``, ``B`` not an int >= 1, ``frac`` outside (0, 1], ``rng`` not a
    ``numpy.random.Generator``. Building errors (``[bad_vector]``...) propagate unchanged.
    """
    try:
        vector_sets, rules = list(vector_sets), list(rules)
    except TypeError:
        raise QuantLabError("bad_compare", "vector_sets and rules must be sequences") from None
    if not vector_sets or not rules:
        raise QuantLabError("bad_compare", "need at least one vector set and one rule")
    if any(not isinstance(r, GraphRule) for r in rules):
        raise QuantLabError("bad_compare", "rules must be GraphRule instances")
    if isinstance(B, bool) or not isinstance(B, int) or B < 1:
        raise QuantLabError("bad_compare", f"B must be an int >= 1, got {B!r}")
    if isinstance(frac, bool) or not isinstance(frac, (int, float)) or not 0 < frac <= 1:
        raise QuantLabError("bad_compare", f"frac must lie in (0, 1], got {frac!r}")
    if not isinstance(rng, np.random.Generator):
        raise QuantLabError("bad_compare", "rng must be a numpy.random.Generator")

    records = []
    for s, raw in enumerate(vector_sets):
        V = _vectors(raw)
        n = len(V)
        m = max(1, round(frac * n))
        draws = [np.sort(rng.choice(n, size=m, replace=False)) for _ in range(B)]
        for rule in rules:
            full = build_graph(V, rule)
            scores = []
            centring_fallbacks = rule_fallbacks = 0
            for idx in draws:
                sub = build_graph(V[idx], rule)
                scores.append(_jaccard(_edge_set(sub.W), _edge_set(full.W[np.ix_(idx, idx)])))
                centring_fallbacks += sub.summary["centring_fallback"]
                rule_fallbacks += sub.summary["rule_fallback"]
            finite = [x for x in scores if not math.isnan(x)]
            fs = full.summary
            records.append(
                {
                    "set_index": s,
                    "rule": rule.rule,
                    "rule_hash": rule.rule_hash,
                    "n": n,
                    "edge_jaccard": float(np.mean(finite)) if finite else math.nan,
                    "giant_share": fs["largest_component"] / n,
                    "isolates_share": fs["isolates"] / n,
                    "components_per_100": 100 * fs["components"] / n,
                    "rule_fallback": fs["rule_fallback"],
                    "jaccard_nan": len(scores) - len(finite),
                    "centring_applied": fs["centring_applied"],
                    "subsample_centring_fallbacks": centring_fallbacks,
                    "subsample_rule_fallbacks": rule_fallbacks,
                }
            )
    return pd.DataFrame.from_records(records, columns=COMPARE_COLUMNS)
