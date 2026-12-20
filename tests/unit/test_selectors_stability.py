"""Measured bootstrap stability, eigenmind reference selectors and audit-only picks."""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest
from eigenmind.coverage import build_gaussian_kernel
from eigenmind.graph_construction import cosine_matrix
from eigenmind.selection_baselines import facility_location, farthest_first, kdpp_greedy, mmr

import quant_lab.graph.audit as audit_mod
from quant_lab.errors import QuantLabError, QuantLabWarning
from quant_lab.graph.audit import VERTEX_MIN_DEGREE_QUANTILE, audit_picks
from quant_lab.graph.build import build_graph
from quant_lab.graph.reference_selectors import REFERENCE_SELECTORS, select_reference
from quant_lab.graph.rule import GraphRule
from quant_lab.graph.stability import (
    AUDIT_ONLY_FLOOR,
    bootstrap_stability,
    bootstrap_stability_details,
    is_audit_only,
)
from quant_lab.measures import list_measures

RNG = np.random.default_rng(7)


def rand_unit(n, dim=16, seed=0):
    V = np.random.default_rng(seed).normal(size=(n, dim))
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def cos(U):
    return cosine_matrix(U)


def top_pc_extremes(V):
    """The 5 rows with the largest |projection| on the input's own first principal axis: on isotropic
    data that axis is noise and moves with every subsample, like a spectral vertex selection."""
    X = V - V.mean(axis=0)
    axis = np.linalg.svd(X, full_matrices=False)[2][0]
    return set(np.argsort(-np.abs(X @ axis), kind="stable")[:5].tolist())


def clustered(per=15, k=4, dim=16, noise=0.2, seed=3):
    rng = np.random.default_rng(seed)
    centres = np.linalg.qr(rng.normal(size=(dim, k)))[0].T
    V = np.repeat(centres, per, axis=0) + noise * rng.normal(size=(per * k, dim))
    return V / np.linalg.norm(V, axis=1, keepdims=True)


# ---------------------------------------------------------------- brief tests


def test_each_reference_selector_returns_budget_distinct_indices():
    for name in REFERENCE_SELECTORS:
        idx = select_reference(name, cos(rand_unit(100)), 10, relevance=np.ones(100))
        assert len(set(idx)) == 10


@pytest.mark.xfail(
    strict=True,
    reason="as written in the brief: top-5 by the first coordinate is a stable selection "
    "(measured ~0.82 here; pairwise between subsamples ~0.60), so it does not score below the floor",
)
def test_unstable_selection_scores_below_floor():
    assert (
        bootstrap_stability(lambda V: set(np.argsort(V[:, 0])[:5]), rand_unit(300), rng=RNG)
        < AUDIT_ONLY_FLOOR
    )


def test_audit_picks_are_not_registered_measures():
    assert not any(m.info.name.startswith("audit.") for m in list_measures())


# ---------------------------------------------------------------- stability


def test_selection_driven_by_the_sample_itself_scores_below_floor():
    s = bootstrap_stability(top_pc_extremes, rand_unit(300), rng=np.random.default_rng(7))
    assert s < AUDIT_ONLY_FLOOR
    assert is_audit_only(s)


def test_row_by_row_decision_is_exactly_stable():
    """A rule deciding each row on its own (a fixed threshold) keeps exactly the surviving rows."""
    s = bootstrap_stability(
        lambda X: set(np.flatnonzero(X[:, 0] < -0.3).tolist()), rand_unit(300), rng=np.random.default_rng(1)
    )
    assert s == 1.0
    assert not is_audit_only(s)


def test_top_k_must_replace_the_rows_a_draw_loses():
    """A fixed-size selection replaces each lost row by another one: about k * (1 - frac) misses."""
    V = rand_unit(300)
    V[:5, 0] = -5.0  # five rows far below the rest on the first coordinate
    d = bootstrap_stability_details(
        lambda X: set(np.argsort(X[:, 0])[:5].tolist()), V, rng=np.random.default_rng(1)
    )
    assert set(d["scores"]) <= {1.0, 0.8, 0.6, 0.4, 0.2, 0.0}  # (5 - lost) / 5
    assert 0.6 < d["value"] < 1.0


def test_indices_are_mapped_back_to_original_rows():
    """fn returns positions in its input; a row-wise rule must then agree exactly with the full set."""
    V = rand_unit(50)
    s = bootstrap_stability(lambda X: {int(np.argmax(X[:, 1]))}, V, rng=np.random.default_rng(2), B=30)
    # whenever the full argmax survives the draw the subsample picks it too; otherwise the restricted
    # full set is empty against a one-element set: Jaccard 0
    d = bootstrap_stability_details(
        lambda X: {int(np.argmax(X[:, 1]))}, V, rng=np.random.default_rng(2), B=30
    )
    assert s == d["value"]
    assert set(d["scores"]) <= {0.0, 1.0}
    assert 0.5 < s < 1.0


def test_row_wise_score_array_has_spearman_one():
    s = bootstrap_stability(lambda X: X[:, 0] * 3.0 + 1.0, rand_unit(80), rng=np.random.default_rng(3))
    assert s == pytest.approx(1.0)


def test_sample_dependent_scores_are_less_stable():
    def centred_projection(X):
        Y = X - X.mean(axis=0)
        return np.abs(Y @ np.linalg.svd(Y, full_matrices=False)[2][0])

    s = bootstrap_stability(centred_projection, rand_unit(200), rng=np.random.default_rng(4))
    assert s < 0.9


def test_empty_sets_on_both_sides_are_nan_draws_and_counted():
    d = bootstrap_stability_details(lambda X: set(), rand_unit(20), rng=np.random.default_rng(0), B=5)
    assert d["nan_draws"] == 5 and d["draws"] == 5
    assert math.isnan(d["value"])
    assert d["kind"] == "set"


def test_constant_scores_are_nan_draws():
    d = bootstrap_stability_details(
        lambda X: np.ones(len(X)), rand_unit(20), rng=np.random.default_rng(0), B=4
    )
    assert d["nan_draws"] == 4 and math.isnan(d["value"])
    assert d["kind"] == "array"


def test_partial_nan_draws_use_nanmean():
    calls = {"n": 0}

    def fn(X):
        calls["n"] += 1
        return set() if calls["n"] == 2 else {0}

    d = bootstrap_stability_details(fn, rand_unit(20), rng=np.random.default_rng(0), B=3)
    # call 1 is the full set ({0}); call 2 the first draw (empty set vs {0} if row 0 kept, else vs empty)
    assert d["draws"] == 3
    assert d["nan_draws"] + sum(not math.isnan(x) for x in d["scores"]) == 3
    assert not math.isnan(d["value"])


def test_stability_is_reproducible_with_the_same_generator():
    a = bootstrap_stability(top_pc_extremes, rand_unit(120), rng=np.random.default_rng(11))
    b = bootstrap_stability(top_pc_extremes, rand_unit(120), rng=np.random.default_rng(11))
    assert a == b


@pytest.mark.parametrize(
    "kwargs",
    [
        {"B": 0},
        {"B": True},
        {"B": 2.0},
        {"frac": 0.0},
        {"frac": 1.5},
        {"frac": "x"},
        {"rng": 7},
    ],
)
def test_bad_stability_parameters_are_coded(kwargs):
    args = {"rng": np.random.default_rng(0), "B": 3, "frac": 0.8} | kwargs
    with pytest.raises(QuantLabError, match=r"^\[bad_stability\]"):
        bootstrap_stability(lambda X: {0}, rand_unit(10), **args)


@pytest.mark.parametrize("V", [np.zeros((0, 3)), np.ones(4), [[1.0, np.nan]], [["a", "b"]], np.ones((1, 3))])
def test_bad_or_too_small_vectors_are_coded(V):
    with pytest.raises(QuantLabError, match=r"^\[bad_vector\]"):
        bootstrap_stability(lambda X: {0}, V, rng=np.random.default_rng(0))


@pytest.mark.parametrize(
    "fn",
    [
        lambda X: {len(X)},  # out of range
        lambda X: {-1},
        lambda X: {0.5},
        lambda X: [0, 1],  # neither a set nor an array
        lambda X: np.ones(len(X) + 1),  # wrong length
        lambda X: np.ones((len(X), 2)),
        lambda X: np.full(len(X), np.nan),
        lambda X: np.array(["a"] * len(X)),
    ],
)
def test_bad_fn_outputs_are_coded(fn):
    with pytest.raises(QuantLabError, match=r"^\[bad_stability_output\]"):
        bootstrap_stability(fn, rand_unit(10), rng=np.random.default_rng(0), B=2)


def test_switching_output_kind_is_coded():
    calls = {"n": 0}

    def fn(X):
        calls["n"] += 1
        return {0} if calls["n"] == 1 else np.arange(len(X), dtype=float)

    with pytest.raises(QuantLabError, match=r"^\[bad_stability_output\]"):
        bootstrap_stability(fn, rand_unit(10), rng=np.random.default_rng(0), B=2)


def test_frac_too_small_for_two_rows_is_coded():
    with pytest.raises(QuantLabError, match=r"^\[bad_stability\]"):
        bootstrap_stability(lambda X: {0}, rand_unit(4), rng=np.random.default_rng(0), frac=0.1)


def test_is_audit_only_treats_nan_as_unmeasured():
    assert AUDIT_ONLY_FLOOR == 0.5
    assert is_audit_only(math.nan)
    assert is_audit_only(0.49) and not is_audit_only(0.5)


# ---------------------------------------------------------------- reference selectors


def test_selectors_match_eigenmind_directly():
    U = rand_unit(60, seed=4)
    C = cos(U)
    rel = np.random.default_rng(5).uniform(0.1, 1.0, 60)
    np.testing.assert_array_equal(select_reference("mmr", C, 8, relevance=rel), mmr(rel, C, 8))
    np.testing.assert_array_equal(select_reference("facility_location", C, 8), facility_location(C, 8))
    np.testing.assert_array_equal(select_reference("kdpp_greedy", C, 8), kdpp_greedy(C, 8))
    np.testing.assert_array_equal(select_reference("farthest_first", C, 8), farthest_first(C, 8))
    from eigenmind.coverage import diverse_coverage

    K = build_gaussian_kernel(U)
    expected = diverse_coverage(K, 8, rel)["indices"]
    np.testing.assert_array_equal(select_reference("diverse_coverage", C, 8, relevance=rel), expected)


def test_selectors_are_deterministic_and_return_int_arrays():
    C = cos(rand_unit(40, seed=9))
    rel = np.linspace(0.1, 1.0, 40)
    for name in REFERENCE_SELECTORS:
        a = select_reference(name, C, 7, relevance=rel)
        b = select_reference(name, C, 7, relevance=rel)
        assert isinstance(a, np.ndarray) and a.dtype.kind == "i" and a.shape == (7,)
        np.testing.assert_array_equal(a, b)


def test_budget_equal_to_n_is_allowed_and_complete():
    C = cos(rand_unit(12, seed=2))
    for name in REFERENCE_SELECTORS:
        idx = select_reference(name, C, 12, relevance=np.ones(12))
        assert sorted(idx.tolist()) == list(range(12))


def test_rank_deficient_kdpp_is_completed_with_a_warning():
    """30 vectors in 3 dimensions: the DPP gains vanish after 3 picks; the selection is completed."""
    C = cos(rand_unit(30, dim=3, seed=1))
    with pytest.warns(QuantLabWarning, match=r"\[selector_completed\]"):
        idx = select_reference("kdpp_greedy", C, 10)
    assert len(set(idx.tolist())) == 10
    np.testing.assert_array_equal(idx[:3], kdpp_greedy(C, 10)[:3])


def test_zero_relevance_duplicates_complete_diverse_coverage():
    C = np.kron(np.eye(2), np.ones((5, 5)))  # two points, five exact copies each, orthogonal
    with pytest.warns(QuantLabWarning, match=r"\[selector_completed\]"):
        idx = select_reference("diverse_coverage", C, 4, relevance=np.zeros(10))
    assert len(set(idx.tolist())) == 4


def test_unknown_selector_is_coded():
    with pytest.raises(QuantLabError, match=r"^\[unknown_selector\]"):
        select_reference("random", cos(rand_unit(10)), 3)


@pytest.mark.parametrize("budget", [0, -1, 11, 2.0, True, "3"])
def test_bad_budget_is_coded(budget):
    with pytest.raises(QuantLabError, match=r"^\[bad_budget\]"):
        select_reference("farthest_first", cos(rand_unit(10)), budget)


@pytest.mark.parametrize("name", ["mmr", "diverse_coverage"])
def test_missing_relevance_is_coded(name):
    with pytest.raises(QuantLabError, match=r"^\[missing_relevance\]"):
        select_reference(name, cos(rand_unit(10)), 3)


@pytest.mark.parametrize("rel", [np.ones(9), np.full(10, np.nan), np.ones((10, 1)), ["a"] * 10])
def test_bad_relevance_is_coded(rel):
    with pytest.raises(QuantLabError, match=r"^\[bad_relevance\]"):
        select_reference("mmr", cos(rand_unit(10)), 3, relevance=rel)


def test_negative_relevance_is_refused_for_diverse_coverage_only():
    C = cos(rand_unit(10))
    rel = np.linspace(-1, 1, 10)
    assert len(select_reference("mmr", C, 3, relevance=rel)) == 3
    with pytest.raises(QuantLabError, match=r"^\[bad_relevance\]"):
        select_reference("diverse_coverage", C, 3, relevance=rel)


@pytest.mark.parametrize("C", [np.ones((3, 4)), np.full((3, 3), np.nan), [[1.0, 0.2], [0.5, 1.0]], "x"])
def test_bad_matrix_is_coded(C):
    with pytest.raises(QuantLabError, match=r"^\[bad_matrix\]"):
        select_reference("facility_location", C, 1)


# ---------------------------------------------------------------- audit picks


def _graph(V, q=0.9):
    return build_graph(V, GraphRule(rule="quantile", q=q))


def test_audit_picks_are_json_safe_and_complete():
    V = clustered()
    g = _graph(V)
    out = audit_picks(g, V, utilities=np.ones(len(V)))
    json.dumps(out, allow_nan=False)
    assert out["audit_only"] is True
    sa = out["spectral_attention"]
    assert sa["vertex_min_degree_quantile"] == VERTEX_MIN_DEGREE_QUANTILE == 0.25
    assert sa["picks"] and all(0 <= i < len(V) for i in sa["picks"])
    assert sa["picks"] == sorted(set(sa["picks"]))
    sd = out["supported_diversity"]
    assert sd["status"] in {"milp_proven_optimal", "milp_time_limit_best_feasible", "trivial_empty_optimum"}
    assert sd["time_limit"] == 10.0 and sd["absolute_gap"] >= 0 and sd["relative_gap"] >= 0
    assert sd["selected_indices"]
    assert out["rule_hash"] == g.summary["rule_hash"]


def test_audit_uses_the_degree_quantile_filter():
    V = clustered(seed=5)
    g = _graph(V)
    from eigenmind.spectral_attention import spectral_attention

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ref = spectral_attention(g.W, vertex_min_degree_quantile=0.25)
    expected = sorted({i for s in ref["selections"] if s["kind"] == "spectral_vertex" for i in s["indices"]})
    assert audit_picks(g, V)["spectral_attention"]["picks"] == expected


def test_audit_without_utilities_does_not_run_supported_diversity():
    V = clustered()
    sd = audit_picks(_graph(V), V)["supported_diversity"]
    assert sd["status"] == "not_run" and "utilities" in sd["reason"]
    assert sd["time_limit"] == 10.0


def test_missing_solver_is_reported_as_unavailable(monkeypatch):
    def broken():
        raise ImportError("no MILP solver")

    monkeypatch.setattr(audit_mod, "_load_supported_diversity", broken)
    V = clustered()
    sd = audit_picks(_graph(V), V, utilities=np.ones(len(V)))["supported_diversity"]
    assert sd["status"] == "unavailable" and "no MILP solver" in sd["reason"]


def test_audit_on_a_degenerate_graph_is_flagged_not_raised():
    V = rand_unit(2)
    out = audit_picks(_graph(V), V, utilities=np.ones(2))
    json.dumps(out, allow_nan=False)
    assert out["graph_degenerate"] is True
    assert out["spectral_attention"]["picks"] == []


def test_audit_inputs_are_checked():
    V = clustered()
    g = _graph(V)
    with pytest.raises(QuantLabError, match=r"^\[bad_graph\]"):
        audit_picks("not a graph", V)
    with pytest.raises(QuantLabError, match=r"^\[bad_vector\]"):
        audit_picks(g, V[:-1])
    with pytest.raises(QuantLabError, match=r"^\[bad_relevance\]"):
        audit_picks(g, V, utilities=-np.ones(len(V)))
    with pytest.raises(QuantLabError, match=r"^\[bad_budget\]"):
        audit_picks(g, V, utilities=np.ones(len(V)), budget=0)


def test_audit_docstring_says_reading_only():
    assert "reading only" in audit_picks.__doc__
