"""Bridges between two sets of nodes: the similarity at which they would connect, and how many bridges
join them directly. Computed through eigenmind's ``semantic_bridges``.

eigenmind 0.2.0 behaviour relied on (read from its source, ``eigenmind/semantic_bridges.py``):

* ``semantic_bridges(W, C, chunks=None, *, mode, top_m, min_component_size, max_bridges, min_similarity,
  tie_atol, tie_rtol)`` validates ``W`` (adjacency) and ``C`` (finite, symmetric, unit diagonal, entries
  in [-1, 1]; ``ValueError`` otherwise), finds the connected components of ``W`` and bridges only the
  components with at least ``min_component_size`` nodes; with ``min_component_size=2`` isolates are
  excluded (listed in ``excluded_components``);
* the affinity of two components is the maximum of ``C`` over their node pairs (single linkage); with
  ``mode="spanning_tree"`` it returns a maximum spanning tree of the component-affinity graph (Kruskal):
  ``k - 1`` bridges for ``k`` eligible components, the merges single linkage would perform if the threshold
  were lowered;
* it returns a dict; we read ``components`` (``id``, ``indices``, ``eligible``) and ``component_bridges``
  (``component_a``, ``component_b``, ``maximum_cosine_similarity``).

``bridge_similarity(C, W, members_a, members_b)``: the single-linkage merge height between the two sets
over the non-isolated nodes, i.e. the highest ``t`` at which some node of A and some node of B are joined
by a path of similarities ``>= t`` that goes through the components of ``W`` and the spanning-tree bridges
between them. Two parts, maximised:

* between components: the highest bridge-tree path minimum joining a component holding A members to a
  different component holding B members (the first such merge of the bridge tree in descending order);
* within a component holding both A and B members: their single-linkage merge height on ``C`` restricted
  to that component (a maximum spanning tree of the component, merged in descending order).

On a threshold graph (``W = C > tau``) this is the H0 merge height between A and B in single linkage on
``C`` over the non-isolated nodes (tested). Stability: for a fixed ``W`` it moves by at most
``max |dC|`` (bottleneck path similarities are 1-Lipschitz in the sup norm); ``W`` changing with ``C``
can move the components and therefore the value discontinuously, hence the measured bootstrap stability.

``bridge_count(C, W, members_a, members_b)``: the number of spanning-tree bridges with one end in a
component holding A members and the other in a different component holding B members. Bridge counts grow
mechanically with the member-set sizes: compare them with a size-matched null.

Members that are isolates are dropped (bridging them would rank off-topic nodes first); with no
non-isolated member on either side, ``bridge_similarity`` is NaN and ``bridge_count`` 0. Members must be
non-empty, disjoint sequences of node indices (``[bad_members]``). Degenerate graphs (fewer than three
non-isolated nodes): NaN and a ``[graph_degenerate]`` warning from both functions (``bridge_count``
then returns a float NaN instead of an int).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from eigenmind.semantic_bridges import semantic_bridges

from quant_lab.errors import QuantLabError
from quant_lab.graph._checks import MIN_NODES, non_isolated, square, warn_degenerate
from quant_lab.graph.filtration import max_spanning_tree

__all__ = ["bridge_count", "bridge_similarity"]


def _members(members: Any, n: int, what: str) -> list[int]:
    try:
        out = list(members)
    except TypeError:
        raise QuantLabError("bad_members", f"{what} must be a sequence of node indices") from None
    if not out or any(
        isinstance(m, (bool, np.bool_)) or not isinstance(m, (int, np.integer)) or not 0 <= m < n for m in out
    ):
        raise QuantLabError("bad_members", f"{what} must be a non-empty sequence of ints in [0, {n})")
    return sorted({int(m) for m in out})


class _UnionFind:
    def __init__(self, keys: Any, has_a: set, has_b: set) -> None:
        self.parent = {k: k for k in keys}
        self.a = {k: k in has_a for k in keys}
        self.b = {k: k in has_b for k in keys}

    def find(self, x: Any) -> Any:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union_joins(self, x: Any, y: Any) -> bool:
        """Merge the sets of x and y; True when one side held A and the other B."""
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return False
        joins = (self.a[rx] and self.b[ry]) or (self.b[rx] and self.a[ry])
        self.parent[ry] = rx
        self.a[rx] = self.a[rx] or self.a[ry]
        self.b[rx] = self.b[rx] or self.b[ry]
        return joins


def _prepare(C: Any, W: Any, members_a: Sequence[int], members_b: Sequence[int], fn: str):
    """(S, labels, bridges, A, B) or None when degenerate (after warning)."""
    S = square(C, "C", adjacency=False)
    A_ = square(W, "W", adjacency=True)
    n = len(S)
    if A_.shape != S.shape:
        raise QuantLabError("bad_matrix", f"C and W shapes differ: {S.shape} and {A_.shape}")
    a, b = _members(members_a, n, "members_a"), _members(members_b, n, "members_b")
    if set(a) & set(b):
        raise QuantLabError("bad_members", "members_a and members_b must be disjoint")
    keep = non_isolated(A_)
    if keep.sum() < MIN_NODES:
        warn_degenerate(f"{fn}: {int(keep.sum())} non-isolated node(s), need {MIN_NODES}")
        return None
    try:
        res = semantic_bridges(A_, S, mode="spanning_tree", min_component_size=2)
    except ValueError as exc:
        raise QuantLabError("bad_matrix", f"{fn}: {exc}") from None
    labels = np.full(n, -1)
    for comp in res["components"]:
        if comp["eligible"]:
            labels[comp["indices"]] = comp["id"]
    a = [i for i in a if labels[i] >= 0]
    b = [i for i in b if labels[i] >= 0]
    return S, labels, res["component_bridges"], a, b


def bridge_similarity(C: Any, W: Any, members_a: Sequence[int], members_b: Sequence[int]) -> float:
    """Single-linkage merge height between two node sets, isolates excluded (see the module)."""
    prep = _prepare(C, W, members_a, members_b, "bridge_similarity")
    if prep is None:
        return math.nan
    S, labels, bridges, a, b = prep
    if not a or not b:
        return math.nan
    ca, cb = {int(labels[i]) for i in a}, {int(labels[i]) for i in b}
    best = -math.inf
    # between components: the bridge tree merged in descending order
    uf = _UnionFind(sorted({int(x) for x in labels if x >= 0}), ca, cb)
    for br in sorted(bridges, key=lambda r: -r["maximum_cosine_similarity"]):
        if uf.union_joins(br["component_a"], br["component_b"]):
            best = br["maximum_cosine_similarity"]
            break
    # within a component holding both sets
    for c in ca & cb:
        nodes = np.flatnonzero(labels == c)
        local = {int(v): i for i, v in enumerate(nodes)}
        tree = max_spanning_tree(S[np.ix_(nodes, nodes)])
        inner = _UnionFind(
            range(len(nodes)), {local[i] for i in a if i in local}, {local[i] for i in b if i in local}
        )
        for i, j, w in sorted(tree, key=lambda e: -e[2]):
            if inner.union_joins(i, j):
                best = max(best, w)
                break
    return float(best) if best > -math.inf else math.nan


def bridge_count(C: Any, W: Any, members_a: Sequence[int], members_b: Sequence[int]) -> int | float:
    """Spanning-tree bridges joining a component of A to a different component of B (see the module)."""
    prep = _prepare(C, W, members_a, members_b, "bridge_count")
    if prep is None:
        return math.nan
    _, labels, bridges, a, b = prep
    ca, cb = {int(labels[i]) for i in a}, {int(labels[i]) for i in b}
    return sum(
        1
        for br in bridges
        if (br["component_a"] in ca and br["component_b"] in cb)
        or (br["component_a"] in cb and br["component_b"] in ca)
    )
