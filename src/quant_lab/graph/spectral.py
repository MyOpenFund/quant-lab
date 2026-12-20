"""Spectrum of the normalised Laplacian of a graph, and the distance between two spectra.

``normalized_laplacian(W)`` is ``L = I - D^{-1/2} W D^{-1/2}`` on the non-isolated nodes of ``W`` (an
isolate has no degree to normalise by and only adds an eigenvalue fixed by convention, so it is dropped).
``laplacian_spectrum(W, k)`` is the ``k`` smallest eigenvalues of ``L`` in ascending order (all of them
when ``L`` has fewer than ``k`` rows). Weyl's inequality gives the stability statement: for two graphs
over the same non-isolated nodes, each eigenvalue moves by at most ``||L(W') - L(W)||_2``.

``spectral_distance(a, b)`` is the L2 distance between the first ``min(len(a), len(b))`` eigenvalues.

Degenerate graphs (fewer than three non-isolated nodes): ``laplacian_spectrum`` returns ``k`` NaN and
emits ``[graph_degenerate]``; ``spectral_distance`` returns NaN when either spectrum holds a NaN or is
empty.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.linalg import eigh

from quant_lab.errors import QuantLabError
from quant_lab.graph._checks import MIN_NODES, non_isolated, square, warn_degenerate

__all__ = ["SPECTRUM_LENGTH", "laplacian_spectrum", "normalized_laplacian", "spectral_distance"]

SPECTRUM_LENGTH = 20  # parameter register: spectrum length 20


def normalized_laplacian(W: Any) -> np.ndarray:
    """``I - D^{-1/2} W D^{-1/2}`` on the non-isolated nodes of ``W`` (in index order).

    ``W`` must be a finite, symmetric, non-negative square matrix (``[bad_matrix]``); its diagonal is
    ignored.
    """
    A = square(W, "W", adjacency=True)
    keep = non_isolated(A)
    A = A[np.ix_(keep, keep)]
    d = 1.0 / np.sqrt(A.sum(axis=1))
    return np.eye(len(A)) - d[:, None] * A * d[None, :]


def laplacian_spectrum(W: Any, k: int = SPECTRUM_LENGTH) -> np.ndarray:
    """The ``k`` smallest eigenvalues of the normalised Laplacian of ``W``, ascending, isolates dropped.

    Refused with ``[bad_params]`` when ``k`` is not an int >= 1. Degenerate graphs give ``k`` NaN and a
    ``[graph_degenerate]`` warning.
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise QuantLabError("bad_params", f"k must be an int >= 1, got {k!r}")
    L = normalized_laplacian(W)
    m = len(L)
    if m < MIN_NODES:
        warn_degenerate(f"laplacian_spectrum: {m} non-isolated node(s), need {MIN_NODES}")
        return np.full(int(k), np.nan)
    top = min(int(k), m)
    vals = eigh(L, eigvals_only=True, subset_by_index=[0, top - 1])
    return np.sort(np.asarray(vals, dtype=float))


def spectral_distance(a: Any, b: Any) -> float:
    """L2 distance between two spectra on their common length; NaN if either is empty or holds NaN."""
    a, b = np.asarray(a, dtype=float).ravel(), np.asarray(b, dtype=float).ravel()
    m = min(len(a), len(b))
    if m == 0 or np.isnan(a[:m]).any() or np.isnan(b[:m]).any():
        return math.nan
    return float(np.linalg.norm(a[:m] - b[:m]))
