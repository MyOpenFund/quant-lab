"""Audit-only picks: which rows eigenmind's selection mechanisms would point a reader to, for reading only.

Selections of individual rows (chunks) are not stable enough to be measured: under resampling or small
noise their Jaccard stability is typically well below ``AUDIT_ONLY_FLOOR`` while groups of rows (themes)
are far more stable. ``audit_picks`` therefore returns a JSON-safe record to read, store and compare by
eye. It is never registered as a measure, never a time series and never an input to inference.

* Spectral Attention (``eigenmind.spectral_attention``) on the graph's adjacency, spectral vertices only,
  with ``vertex_min_degree_quantile = VERTEX_MIN_DEGREE_QUANTILE`` (0.25, parameters register: SPA
  candidates are restricted to rows whose weighted degree reaches the component's 0.25 quantile, which
  makes the picks more stable). eigenmind's per-row reasons and warnings are kept.
* Supported Diversity (``eigenmind.supported_diversity``): a budgeted set of pairwise non-adjacent,
  supported rows maximising explicit utilities, solved by HiGHS MILP (``scipy.optimize.milp``) under a
  time limit. The solver ``status``, proven absolute and relative gap, solver and time limit are stored
  as quality flags. Utilities are required (relevance to a theme, recency...): without them the
  mechanism is not run (``status = "not_run"``). If the solver cannot be imported the status is
  ``"unavailable"`` and if eigenmind's numerical checks fail it is ``"failed"``, each with a ``reason``.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
from eigenmind import __version__ as EIGENMIND_VERSION
from eigenmind.defaults import DIVERSITY_BUDGET, DIVERSITY_SOLVER, DIVERSITY_TIME_LIMIT
from eigenmind.spectral_attention import spectral_attention

from quant_lab.errors import QuantLabError
from quant_lab.graph.build import Graph

__all__ = ["VERTEX_MIN_DEGREE_QUANTILE", "audit_picks"]

VERTEX_MIN_DEGREE_QUANTILE = 0.25  # parameters register


def _load_supported_diversity() -> Any:
    """Import eigenmind's Supported Diversity (it needs scipy's MILP solver at import time)."""
    from eigenmind.supported_diversity import supported_diversity

    return supported_diversity


def _json_safe(x: Any) -> Any:
    """Plain Python types; non-finite floats become ``None``."""
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return _json_safe(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    return x


def _spectral(W: np.ndarray) -> dict[str, Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # eigenmind also lists them in result["warnings"]
        res = spectral_attention(
            W, selection="vertices", vertex_min_degree_quantile=VERTEX_MIN_DEGREE_QUANTILE
        )
    picks = sorted({i for s in res["selections"] if s["kind"] == "spectral_vertex" for i in s["indices"]})
    return {
        "vertex_min_degree_quantile": VERTEX_MIN_DEGREE_QUANTILE,
        "picks": picks,
        "n_components": res["n_components"],
        "isolated_rows": res["isolated_chunks"],
        "retained_positive_count": res["retained_positive_count"],
        "selected_chunks": res["selected_chunks"],
        "warnings": res["warnings"],
    }


def _diversity(W: np.ndarray, utilities: np.ndarray | None, budget: int, time_limit: float) -> dict[str, Any]:
    base: dict[str, Any] = {"solver": DIVERSITY_SOLVER, "time_limit": float(time_limit), "budget": budget}
    if utilities is None:
        return base | {"status": "not_run", "reason": "supported diversity needs explicit utilities"}
    try:
        sd = _load_supported_diversity()
    except ImportError as exc:
        return base | {"status": "unavailable", "reason": f"solver not importable: {exc}"}
    try:
        res = sd(W, utilities, budget=budget, solver=DIVERSITY_SOLVER, time_limit=float(time_limit))
    except (RuntimeError, ValueError) as exc:
        return base | {"status": "failed", "reason": str(exc)}
    return base | {
        "status": res["status"],
        "reason": None,
        "selected_indices": res["selected_indices"],
        "selected_utility": res["selected_utility"],
        "upper_bound": res["upper_bound"],
        "absolute_gap": res["absolute_gap"],
        "relative_gap": res["relative_gap"],
        "strategy": res["strategy"],
        "mip": res["mip"],
        "selected_chunks": res["selected_chunks"],
        "excluded_nodes": res["excluded_nodes"],
    }


def audit_picks(
    graph: Graph,
    vectors: Any,
    *,
    utilities: Any = None,
    budget: int = DIVERSITY_BUDGET,
    time_limit: float = DIVERSITY_TIME_LIMIT,
) -> dict[str, Any]:
    """Audit-only picks on a built graph, for reading only: never a measure, a series or an input to a test.

    ``vectors`` are the rows the graph was built from (checked for alignment, one row per node);
    ``utilities`` (non-negative, one per row) feed Supported Diversity, which is not run without them;
    ``budget`` and ``time_limit`` are Supported Diversity's (eigenmind defaults 10 and 10 seconds).

    Returns a JSON-safe dict: ``audit_only`` (always ``True``), ``eigenmind_version``, ``n``,
    ``rule_hash``, ``graph_degenerate``, ``spectral_attention`` (``picks``, eigenmind's per-row reasons,
    warnings) and ``supported_diversity`` (``status``, ``reason``, gaps, solver, ``time_limit``, picks).
    A degenerate graph is flagged, not refused.

    Refused with ``[bad_graph]`` (not a ``Graph``), ``[bad_vector]`` (not a 2-D array with one row per
    node), ``[bad_relevance]`` (utilities not a finite non-negative vector of length n), ``[bad_budget]``
    (not an int >= 1) and ``[bad_time_limit]`` (not a positive number).
    """
    if not isinstance(graph, Graph):
        raise QuantLabError("bad_graph", f"expected a Graph, got {type(graph).__name__}")
    n = len(graph.W)
    try:
        V = np.asarray(vectors, dtype=float)
    except (TypeError, ValueError):
        raise QuantLabError("bad_vector", "vectors are not numeric") from None
    if V.ndim != 2 or len(V) != n:
        raise QuantLabError(
            "bad_vector", f"vectors must be a 2-D array with {n} rows (one per node), got {V.shape}"
        )
    r = None
    if utilities is not None:
        try:
            r = np.asarray(utilities, dtype=float)
        except (TypeError, ValueError):
            raise QuantLabError("bad_relevance", "utilities are not numeric") from None
        if r.shape != (n,) or not np.isfinite(r).all() or np.any(r < 0):
            raise QuantLabError(
                "bad_relevance", f"utilities must be a finite non-negative vector of length {n}"
            )
    if isinstance(budget, bool) or not isinstance(budget, (int, np.integer)) or budget < 1:
        raise QuantLabError("bad_budget", f"budget must be an int >= 1, got {budget!r}")
    if isinstance(time_limit, bool) or not isinstance(time_limit, (int, float)) or not time_limit > 0:
        raise QuantLabError(
            "bad_time_limit", f"time_limit must be a positive number of seconds, got {time_limit!r}"
        )
    out = {
        "audit_only": True,
        "eigenmind_version": EIGENMIND_VERSION,
        "n": n,
        "rule_hash": graph.summary.get("rule_hash"),
        "graph_degenerate": bool(graph.summary.get("graph_degenerate", False)),
        "spectral_attention": _spectral(graph.W),
        "supported_diversity": _diversity(graph.W, r, int(budget), time_limit),
    }
    return _json_safe(out)
