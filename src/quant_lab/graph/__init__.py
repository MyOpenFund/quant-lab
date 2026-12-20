"""Graphs over vectors: a hashed rule, building through eigenmind, rule comparison, node-free measures,
measured stability, reference selectors, audit-only picks, thematic sub-graphs and the movement score.

``mutual_knn`` and ``quantile_graph`` are shorthands for ``build_graph`` with a ``GraphRule`` of that
kind; every graph, theirs included, is built under a hashed rule.
"""

from quant_lab.graph.audit import VERTEX_MIN_DEGREE_QUANTILE, audit_picks
from quant_lab.graph.bridges import bridge_count, bridge_similarity
from quant_lab.graph.build import (
    Graph,
    build_graph,
    compare_rules,
    mutual_knn,
    mutual_knn_rowwise,
    quantile_graph,
)
from quant_lab.graph.filtration import betti0_curve, betti0_distance, h0_heights
from quant_lab.graph.reference_selectors import (
    REFERENCE_SELECTORS,
    select_reference,
    select_reference_details,
)
from quant_lab.graph.residual import graph_residual
from quant_lab.graph.rule import GraphRule
from quant_lab.graph.spectral import laplacian_spectrum, normalized_laplacian, spectral_distance
from quant_lab.graph.stability import (
    AUDIT_ONLY_FLOOR,
    bootstrap_stability,
    bootstrap_stability_details,
    is_audit_only,
)
from quant_lab.graph.subgraph import (
    MOVEMENT_THRESHOLD,
    diffusion_members,
    hidden_members,
    movement_details,
    movement_score,
    seed_members,
)
from quant_lab.graph.subspace import subspace_novelty

__all__ = [
    "AUDIT_ONLY_FLOOR",
    "MOVEMENT_THRESHOLD",
    "REFERENCE_SELECTORS",
    "VERTEX_MIN_DEGREE_QUANTILE",
    "Graph",
    "GraphRule",
    "audit_picks",
    "betti0_curve",
    "betti0_distance",
    "bootstrap_stability",
    "bootstrap_stability_details",
    "bridge_count",
    "bridge_similarity",
    "build_graph",
    "compare_rules",
    "diffusion_members",
    "graph_residual",
    "h0_heights",
    "hidden_members",
    "is_audit_only",
    "laplacian_spectrum",
    "movement_details",
    "movement_score",
    "mutual_knn",
    "mutual_knn_rowwise",
    "normalized_laplacian",
    "quantile_graph",
    "seed_members",
    "select_reference",
    "select_reference_details",
    "spectral_distance",
    "subspace_novelty",
]
