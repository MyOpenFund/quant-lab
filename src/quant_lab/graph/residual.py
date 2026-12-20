"""Graph residual: a node's value minus the weighted mean of its neighbours' values.

``graph_residual(x, W) = x - D^{-1} W x`` with ``D`` the weighted degrees of ``W``: the part of ``x``
that the network does not explain. It is linear in ``x`` for a fixed graph (record the graph with it).
Isolated nodes have no neighbours and get NaN. Degenerate graphs (fewer than three non-isolated nodes):
all NaN and a ``[graph_degenerate]`` warning.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from quant_lab.errors import QuantLabError
from quant_lab.graph._checks import MIN_NODES, non_isolated, square, warn_degenerate

__all__ = ["graph_residual"]


def graph_residual(x: Any, W: Any) -> np.ndarray:
    """``x - D^{-1} W x`` (NaN on isolates). ``x`` must be finite with one value per node
    (``[bad_values]``); ``W`` a finite, symmetric, non-negative square matrix (``[bad_matrix]``)."""
    A = square(W, "W", adjacency=True)
    v = np.asarray(x, dtype=float)
    if v.shape != (len(A),) or not np.isfinite(v).all():
        raise QuantLabError("bad_values", f"x must hold {len(A)} finite values, got shape {v.shape}")
    keep = non_isolated(A)
    out = np.full(len(A), np.nan)
    if keep.sum() < MIN_NODES:
        warn_degenerate(f"graph_residual: {int(keep.sum())} non-isolated node(s), need {MIN_NODES}")
        return out
    deg = A.sum(axis=1)
    out[keep] = v[keep] - (A[keep] @ v) / deg[keep]
    return out
