"""Shared input checks and the degenerate-graph warning of the node-free graph measures."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from quant_lab.errors import QuantLabError, QuantLabWarning

MIN_NODES = 3  # a graph with fewer non-isolated nodes is degenerate


def warn_degenerate(message: str) -> None:
    """Emit ``QuantLabWarning("[graph_degenerate] <message>")``; the caller then returns NaN."""
    warnings.warn(f"[graph_degenerate] {message}", QuantLabWarning, stacklevel=3)


def square(M: Any, what: str, *, adjacency: bool) -> np.ndarray:
    """A finite, symmetric (to 1e-10) square float matrix; an adjacency must also be non-negative.

    Refused with ``[bad_matrix]``. The result is symmetrised exactly; an adjacency gets a zero diagonal.
    """
    try:
        A = np.asarray(M, dtype=float)
    except (TypeError, ValueError):
        raise QuantLabError("bad_matrix", f"{what} is not numeric") from None
    if A.ndim != 2 or A.shape[0] != A.shape[1] or not np.isfinite(A).all():
        raise QuantLabError("bad_matrix", f"{what} must be a finite square matrix, got shape {A.shape}")
    if not np.allclose(A, A.T, atol=1e-10, rtol=0):
        raise QuantLabError("bad_matrix", f"{what} must be symmetric")
    A = 0.5 * (A + A.T)
    if adjacency:
        if np.any(A < 0):
            raise QuantLabError("bad_matrix", f"{what} must be non-negative")
        np.fill_diagonal(A, 0.0)
    return A


def non_isolated(W: np.ndarray) -> np.ndarray:
    """Boolean mask of the nodes with at least one edge."""
    return W.sum(axis=1) > 0
