"""GraphRule, graph building through eigenmind, graph_summary and rule comparison."""

import warnings

import numpy as np
import pandas as pd
import pytest
from eigenmind.graph_construction import cosine_matrix, knn_graph, normalize_embeddings

from quant_lab.errors import QuantLabError
from quant_lab.graph import rule as rule_mod
from quant_lab.graph.build import Graph, build_graph, compare_rules, mutual_knn_rowwise
from quant_lab.graph.rule import (
    ADAPTIVE_FALLBACK_QUANTILE,
    ADAPTIVE_FLOOR,
    ADAPTIVE_MAX_SHARE,
    ADAPTIVE_MIN_COMPONENTS,
    ADAPTIVE_QUANTILES,
    GRAPH_MAX_NODES,
    GraphRule,
)

RNG = np.random.default_rng(7)


def rand_unit(n, dim=16, seed=0):
    V = np.random.default_rng(seed).normal(size=(n, dim))
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def cos(U):
    return cosine_matrix(U)


def offdiag(C):
    return C[np.triu_indices(len(C), 1)]


def three_clusters(per=20, dim=16, noise=0.15, seed=3):
    """Three tight clusters around orthogonal centres: the 0.88 quantile already meets the rule."""
    rng = np.random.default_rng(seed)
    centres = np.eye(dim)[:3] * 3.0
    return np.vstack([c + noise * rng.normal(size=(per, dim)) for c in centres])


def one_blob(n=100, dim=32, seed=4):
    """One isotropic blob: centred cosines stay far below the 0.65 floor at every candidate quantile."""
    return np.random.default_rng(seed).normal(size=(n, dim))


def edges(W):
    i, j = np.nonzero(np.triu(W, 1))
    return set(zip(i.tolist(), j.tolist(), strict=True))


# ---- plan tests -------------------------------------------------------------------------------


def test_rowwise_mutual_knn_equals_eigenmind():
    C = cos(rand_unit(300))
    W = knn_graph(C, 10, mutual=True)
    rows = mutual_knn_rowwise(C, 10, range(300))
    assert all(set(rows[i]) == set(np.nonzero(W[i])[0]) for i in range(300))


def test_adaptive_cogmaps_picks_first_quantile_meeting_the_rule():
    g = build_graph(three_clusters(), GraphRule("adaptive_cogmaps"))
    assert g.threshold_used == pytest.approx(np.quantile(offdiag(g.C), 0.88))
    assert g.summary["components"] >= 3
    assert g.summary["rule_fallback"] is False
    assert g.summary["adaptive_quantile"] == 0.88


def test_adaptive_cogmaps_falls_back_to_0_88_and_floor():
    g = build_graph(one_blob(), GraphRule("adaptive_cogmaps"))
    assert g.summary["rule_fallback"] is True
    assert g.summary["adaptive_quantile"] is None
    q88 = np.quantile(offdiag(g.C), 0.88)
    assert q88 < ADAPTIVE_FLOOR
    assert g.threshold_used == pytest.approx(max(q88, ADAPTIVE_FLOOR))


def test_graph_too_large_refused():
    with pytest.raises(QuantLabError, match=r"^\[graph_too_large\]"):
        build_graph(rand_unit(6001), GraphRule("quantile", q=0.97))


def test_rule_hash_changes_with_parameters():
    assert GraphRule("quantile", q=0.97).rule_hash != GraphRule("quantile", q=0.99).rule_hash


def test_compare_rules_uses_no_market_data():  # signature takes vectors only
    df = compare_rules([rand_unit(200)], [GraphRule("quantile", q=0.97)], rng=RNG)
    assert set(df.columns) >= {"edge_jaccard", "giant_share"}


# ---- parameter register -----------------------------------------------------------------------


def test_register_constants_verbatim():
    assert ADAPTIVE_QUANTILES == (0.88, 0.90, 0.92, 0.94, 0.95, 0.96)
    assert (ADAPTIVE_FLOOR, ADAPTIVE_FALLBACK_QUANTILE) == (0.65, 0.88)
    assert (ADAPTIVE_MIN_COMPONENTS, ADAPTIVE_MAX_SHARE) == (3, 0.85)
    assert GRAPH_MAX_NODES == 6000


# ---- GraphRule validation and hash ------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rule": "spectral"},
        {"rule": "quantile", "q": 0.97, "centring": "median"},
        {"rule": "quantile"},
        {"rule": "quantile", "q": 1.0},
        {"rule": "quantile", "q": 0.0},
        {"rule": "quantile", "q": True},
        {"rule": "quantile", "q": 0.97, "k": 10},
        {"rule": "quantile", "q": 0.97, "tau": 0.5},
        {"rule": "mutual_knn"},
        {"rule": "mutual_knn", "k": 0},
        {"rule": "mutual_knn", "k": 2.0},
        {"rule": "mutual_knn", "k": True},
        {"rule": "mutual_knn", "k": 10, "q": 0.9},
        {"rule": "fixed"},
        {"rule": "fixed", "tau": 1.0},
        {"rule": "fixed", "tau": -0.1},
        {"rule": "fixed", "tau": float("nan")},
        {"rule": "fixed", "tau": 0.5, "k": 3},
        {"rule": "adaptive_cogmaps", "q": 0.9},
        {"rule": "adaptive_cogmaps", "k": 3},
        {"rule": "adaptive_cogmaps", "tau": 0.7},
        {"rule": "quantile", "q": 0.97, "centring": "all_but_top"},
        {"rule": "quantile", "q": 0.97, "centring": "all_but_top", "top_d": -1},
        {"rule": "quantile", "q": 0.97, "centring": "mean", "top_d": 2},
        {"rule": "quantile", "q": 0.97, "centring": "none", "top_d": 1},
    ],
)
def test_bad_rule_refused(kwargs):
    with pytest.raises(QuantLabError, match=r"^\[bad_rule\]"):
        GraphRule(**kwargs)


def test_rule_hash_is_stable_and_covers_every_field_and_the_library_version(monkeypatch):
    base = GraphRule("quantile", q=0.97)
    assert base.rule_hash == GraphRule("quantile", q=0.97).rule_hash
    assert len(base.rule_hash) >= 16 and all(c in "0123456789abcdef" for c in base.rule_hash)
    others = [
        GraphRule("quantile", q=0.97, centring="none"),
        GraphRule("quantile", q=0.97, centring="all_but_top", top_d=1),
        GraphRule("mutual_knn", k=10),
        GraphRule("fixed", tau=0.97),
        GraphRule("adaptive_cogmaps"),
    ]
    assert len({base.rule_hash, *(r.rule_hash for r in others)}) == 1 + len(others)
    before = base.rule_hash
    monkeypatch.setattr(rule_mod, "EIGENMIND_VERSION", "9.9.9")
    assert base.rule_hash != before


def test_rule_describe_discloses_adaptive_constants():
    d = GraphRule("adaptive_cogmaps").describe()
    assert d["adaptive"]["quantiles"] == list(ADAPTIVE_QUANTILES)
    assert d["adaptive"]["floor"] == 0.65 and d["eigenmind"] == "0.2.0"
    assert "adaptive" not in GraphRule("mutual_knn", k=10).describe()


# ---- build_graph ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rule, center, remove_top",
    [
        (GraphRule("quantile", q=0.9, centring="none"), False, 0),
        (GraphRule("quantile", q=0.9, centring="mean"), True, 0),
        (GraphRule("quantile", q=0.9, centring="all_but_top", top_d=2), True, 2),
    ],
)
def test_centring_maps_to_eigenmind(rule, center, remove_top):
    V = np.random.default_rng(5).normal(size=(40, 8)) + 2.0
    g = build_graph(V, rule)
    np.testing.assert_allclose(g.C, cos(normalize_embeddings(V, center=center, remove_top=remove_top)))


def test_quantile_graph_and_summary_keys():
    V = rand_unit(120)
    g = build_graph(V, GraphRule("quantile", q=0.97))
    assert isinstance(g, Graph)
    assert g.threshold_used == pytest.approx(np.quantile(offdiag(g.C), 0.97))
    assert np.all(np.diag(g.W) == 0) and np.allclose(g.W, g.W.T)
    s = g.summary
    for key in (
        "n",
        "edges",
        "density",
        "components",
        "isolates",
        "largest_component",
        "component_size_quantiles",
    ):
        assert key in s
    assert s["rule_hash"] == GraphRule("quantile", q=0.97).rule_hash
    assert s["threshold_used"] == g.threshold_used and s["rule_fallback"] is False
    assert s["giant_share"] == s["largest_component"] / s["n"]
    assert s["edges"] == len(edges(g.W)) > 0
    # strict threshold: every kept weight exceeds it
    assert g.W[g.W > 0].min() > g.threshold_used


def test_fixed_rule_uses_tau_and_mutual_knn_has_no_threshold():
    V = rand_unit(80)
    g = build_graph(V, GraphRule("fixed", tau=0.3))
    assert g.threshold_used == 0.3 and g.W[g.W > 0].min() > 0.3
    h = build_graph(V, GraphRule("mutual_knn", k=5))
    assert h.threshold_used is None and h.summary["threshold_used"] is None
    np.testing.assert_array_equal(h.W, knn_graph(h.C, 5, mutual=True))


@pytest.mark.parametrize("n, skipped", [(2, True), (5, True), (10, True), (11, True), (12, False)])
def test_mutual_knn_on_small_graphs_is_one_policy(n, skipped):
    # k >= n - 1 (or n < 3): the rule is not applied, edgeless degenerate graph, never an error or a clipped k
    g = build_graph(rand_unit(n), GraphRule("mutual_knn", k=10))
    assert g.summary["rule_skipped"] is skipped
    if skipped:
        assert not g.W.any() and g.threshold_used is None and g.summary["graph_degenerate"] is True
    else:
        np.testing.assert_array_equal(g.W, knn_graph(g.C, 10, mutual=True))


def test_graph_degenerate_means_fewer_than_three_non_isolated_nodes():
    allisolated = build_graph(rand_unit(50), GraphRule("fixed", tau=0.99))
    assert allisolated.summary["isolates"] == 50
    assert allisolated.summary["graph_degenerate"] is True and allisolated.summary["rule_skipped"] is False
    # one edge: two non-isolated nodes, still degenerate; two disjoint edges: four, not degenerate
    pair = np.array([[1.0, 0, 0, 0], [0.99, 0.1, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]])
    assert build_graph(pair, GraphRule("fixed", tau=0.9, centring="none")).summary["graph_degenerate"] is True
    two = np.array([[1.0, 0, 0], [0.99, 0.1, 0], [0, 0, 1.0], [0, 0.1, 0.99], [0, 1.0, 0]])
    assert build_graph(two, GraphRule("fixed", tau=0.9, centring="none")).summary["graph_degenerate"] is False


def test_raw_threshold_and_clipping_are_disclosed():
    V = rand_unit(60)
    low = build_graph(V, GraphRule("quantile", q=0.1, centring="none"))
    assert low.summary["raw_threshold"] < 0 and low.threshold_used == 0.0
    assert low.summary["threshold_clipped"] is True
    high = build_graph(V, GraphRule("quantile", q=0.97))
    assert high.summary["raw_threshold"] == pytest.approx(high.threshold_used)
    assert high.summary["threshold_clipped"] is False
    fixed = build_graph(V, GraphRule("fixed", tau=0.3)).summary
    assert (fixed["raw_threshold"], fixed["threshold_clipped"]) == (0.3, False)
    knn = build_graph(V, GraphRule("mutual_knn", k=5)).summary
    assert (knn["raw_threshold"], knn["threshold_clipped"]) == (None, False)


def test_unrelated_warnings_are_re_emitted_and_do_not_mark_a_centring_fallback(monkeypatch):
    import quant_lab.graph.build as build_mod

    real = build_mod.normalize_embeddings

    def noisy(V, **kw):
        warnings.warn("overflow encountered somewhere", RuntimeWarning, stacklevel=1)
        return real(V, **kw)

    monkeypatch.setattr(build_mod, "normalize_embeddings", noisy)
    with pytest.warns(RuntimeWarning, match="overflow encountered"):
        g = build_graph(rand_unit(30), GraphRule("quantile", q=0.9))
    assert g.summary["centring_fallback"] is False and g.summary["centring_applied"] == "mean"


def test_isolates_count_as_components():
    # eigenmind counts singletons as components: verified here so consumers read the summary right
    V = np.array([[1.0, 0, 0], [0.99, 0.1, 0], [0, 1.0, 0], [0, 0, 1.0]])
    g = build_graph(V, GraphRule("fixed", tau=0.9, centring="none"))
    assert (g.summary["components"], g.summary["isolates"], g.summary["edges"]) == (3, 2, 1)


@pytest.mark.parametrize(
    "bad", [np.zeros((0, 4)), np.ones(5), np.array([[1.0, np.nan], [0.0, 1.0]]), np.array([["a", "b"]])]
)
def test_bad_vectors_refused(bad):
    with pytest.raises(QuantLabError, match=r"^\[bad_vectors\]"):
        build_graph(bad, GraphRule("quantile", q=0.9))


def test_zero_vector_refused():
    V = rand_unit(10)
    V[3] = 0.0
    with pytest.raises(QuantLabError, match=r"^\[zero_vector\]"):
        build_graph(V, GraphRule("quantile", q=0.9))


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize(
    "rule",
    [
        GraphRule("quantile", q=0.9),
        GraphRule("mutual_knn", k=10),
        GraphRule("fixed", tau=0.5),
        GraphRule("adaptive_cogmaps"),
    ],
)
def test_fewer_than_three_nodes_gives_edgeless_degenerate_graph(n, rule):
    g = build_graph(rand_unit(n), rule)
    assert g.W.shape == (n, n) and not g.W.any()
    assert g.threshold_used is None
    assert g.summary["graph_degenerate"] is True and g.summary["n"] == n
    assert g.summary["rule_skipped"] is True
    assert g.summary["components"] == n and g.summary["isolates"] == n


def test_identical_vectors_give_a_defined_graph_and_disclose_the_centring_fallback():
    V = np.tile(np.array([1.0, 2.0, 3.0]), (10, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no raw warning leaks
        g = build_graph(V, GraphRule("quantile", q=0.9))
        a = build_graph(V, GraphRule("adaptive_cogmaps"))
    assert g.summary["centring_fallback"] is True
    assert (g.summary["centring"], g.summary["centring_applied"]) == ("mean", "none")
    assert g.summary["threshold_clipped"] is True  # all cosines are 1, clipped to 1 - 1e-12
    assert g.summary["components"] == 1 and g.summary["edges"] == 45
    assert a.summary["rule_fallback"] is True and a.summary["components"] == 1
    plain = build_graph(rand_unit(30), GraphRule("quantile", q=0.9))
    assert plain.summary["centring_fallback"] is False and plain.summary["graph_degenerate"] is False
    assert plain.summary["centring_applied"] == "mean"


def test_vectors_are_not_mutated():
    V = rand_unit(30)
    before = V.copy()
    build_graph(V, GraphRule("adaptive_cogmaps"))
    np.testing.assert_array_equal(V, before)


# ---- adaptive rule details --------------------------------------------------------------------


def test_adaptive_skips_quantiles_below_the_floor(monkeypatch):
    # every candidate below the floor except 0.94: the first acceptable one is chosen
    import quant_lab.graph.build as build_mod

    real = build_mod.quantile_threshold
    fake = {0.88: 0.5, 0.90: 0.6, 0.92: 0.64}
    monkeypatch.setattr(build_mod, "quantile_threshold", lambda C, q: fake.get(q, real(C, q)))
    g = build_graph(three_clusters(), GraphRule("adaptive_cogmaps"))
    assert g.summary["adaptive_quantile"] == 0.94
    assert g.threshold_used == pytest.approx(np.quantile(offdiag(g.C), 0.94))


def chain_and_pairs(delta=0.05, gap=3.5, seg=17, dim=16, seed=0):
    """Three arcs of 17 points (spacing delta) separated by gaps of 3.5 delta, plus two tight groups of 4.

    Uncentred, the 0.88 and 0.90 quantile thresholds are above the floor but link the arcs into one
    component of 51 / 59 > 85 %; at 0.92 the arcs separate (5 components of >= 2 nodes): accepted.
    """
    rng = np.random.default_rng(seed)
    angles = np.concatenate([np.arange(seg) * delta + s * (seg - 1 + gap) * delta for s in range(3)])
    arc = np.zeros((len(angles), dim))
    arc[:, 0], arc[:, 1] = np.cos(angles), np.sin(angles)
    groups = [np.eye(dim)[c] + 0.01 * rng.normal(size=(4, dim)) for c in (2, 3)]
    return np.vstack([arc, *groups])


def test_adaptive_skips_a_candidate_above_the_floor_that_fails_the_structure_test():
    V = chain_and_pairs()
    first = build_graph(V, GraphRule("quantile", q=0.88, centring="none")).summary
    assert first["threshold_used"] >= ADAPTIVE_FLOOR and first["giant_share"] > ADAPTIVE_MAX_SHARE
    g = build_graph(V, GraphRule("adaptive_cogmaps", centring="none"))
    assert g.summary["adaptive_quantile"] == 0.92 and g.summary["rule_fallback"] is False
    assert g.threshold_used == pytest.approx(np.quantile(offdiag(g.C), 0.92))
    assert g.summary["largest_component"] == 17 and g.summary["components"] == 5


def _blocks(*sizes):
    """Adjacency made of complete blocks of the given sizes (size 1 = isolate)."""
    n = sum(sizes)
    W = np.zeros((n, n))
    start = 0
    for size in sizes:
        W[start : start + size, start : start + size] = 0.9
        start += size
    np.fill_diagonal(W, 0.0)
    return W


@pytest.mark.parametrize(
    "sizes, ok",
    [
        ((2, 2, 2), True),
        ((2, 2, 1, 1, 1), False),  # isolates are components but do not count: only two of >= 2 nodes
        ((34, 2, 2, 2), True),  # 34 / 40 = 85 %: not above the limit
        ((35, 2, 2, 2), False),  # 35 / 41 > 85 %
        ((90, 5, 5), False),  # a giant component
    ],
)
def test_adaptive_acceptance_rule(sizes, ok):
    from quant_lab.graph.build import _meets_adaptive_rule

    assert _meets_adaptive_rule(_blocks(*sizes)) is ok


def test_adaptive_falls_back_when_no_candidate_meets_the_rule(monkeypatch):
    import quant_lab.graph.build as build_mod

    monkeypatch.setattr(build_mod, "_meets_adaptive_rule", lambda W: False)
    g = build_graph(three_clusters(), GraphRule("adaptive_cogmaps"))
    assert g.summary["rule_fallback"] is True and g.summary["adaptive_quantile"] is None
    # quantile 0.88 is above the floor here, so the fallback threshold is the quantile itself
    q88 = np.quantile(offdiag(g.C), 0.88)
    assert q88 > ADAPTIVE_FLOOR and g.threshold_used == pytest.approx(q88)


# ---- mutual_knn_rowwise -----------------------------------------------------------------------


def test_rowwise_matches_eigenmind_with_ties_and_duplicates():
    # quantised low-dimensional vectors with repeated rows: many exact cosine ties
    rng = np.random.default_rng(11)
    base = np.round(rng.normal(size=(15, 3)))
    base[np.all(base == 0, axis=1)] = 1.0
    V = np.vstack([base, base[:10], base[:5]])
    C = cos(normalize_embeddings(V))
    for k in (1, 3, 7):
        W = knn_graph(C, k, mutual=True)
        rows = mutual_knn_rowwise(C, k, range(len(C)))
        assert all(rows[i] == np.nonzero(W[i])[0].tolist() for i in range(len(C)))


def test_rowwise_drops_nonpositive_cosines_like_eigenmind():
    C = np.array([[1.0, -0.2, -0.3], [-0.2, 1.0, 0.4], [-0.3, 0.4, 1.0]])
    W = knn_graph(C, 2, mutual=True)
    rows = mutual_knn_rowwise(C, 2, [0, 1, 2])
    assert rows == {i: np.nonzero(W[i])[0].tolist() for i in range(3)} == {0: [], 1: [2], 2: [1]}


def test_rowwise_subset_of_rows():
    C = cos(rand_unit(50))
    rows = mutual_knn_rowwise(C, 4, [7, 3])
    assert set(rows) == {3, 7}


@pytest.mark.parametrize(
    "C, k, rows, code",
    [
        (np.eye(3), 3, [0], "knn_k_too_large"),
        (np.eye(3), True, [0], "bad_rule"),
        (np.eye(3), 1, ["a"], "bad_rows"),
        (np.eye(3), 1, [None], "bad_rows"),
        (np.eye(3), 1, [1.7], "bad_rows"),
        (np.eye(3), 1, [True], "bad_rows"),
        (np.eye(3), 1, 5, "bad_rows"),
        (np.eye(3), 0, [0], "bad_rule"),
        (np.ones((2, 3)), 1, [0], "bad_matrix"),
        (np.array([[1.0, np.nan], [np.nan, 1.0]]), 1, [0], "bad_matrix"),
        (np.eye(3), 1, [3], "bad_rows"),
        (np.eye(3), 1, [-1], "bad_rows"),
    ],
)
def test_rowwise_bad_inputs(C, k, rows, code):
    with pytest.raises(QuantLabError, match=rf"^\[{code}\]"):
        mutual_knn_rowwise(C, k, rows)


# ---- compare_rules ----------------------------------------------------------------------------


def test_compare_rules_rows_and_values():
    sets = [rand_unit(100, seed=1), three_clusters()]
    rules = [GraphRule("quantile", q=0.97), GraphRule("mutual_knn", k=5), GraphRule("adaptive_cogmaps")]
    df = compare_rules(sets, rules, rng=np.random.default_rng(0), B=5)
    assert isinstance(df, pd.DataFrame) and len(df) == 6
    assert list(df[["set_index", "rule_hash"]].itertuples(index=False, name=None)) == [
        (s, r.rule_hash) for s in range(2) for r in rules
    ]
    assert df["edge_jaccard"].between(0, 1).all()
    for (s, r), row in zip([(s, r) for s in range(2) for r in rules], df.itertuples(), strict=True):
        full = build_graph(sets[s], r).summary
        assert row.giant_share == full["largest_component"] / full["n"]
        assert row.isolates_share == full["isolates"] / full["n"]
        assert row.components_per_100 == 100 * full["components"] / full["n"]


def test_compare_rules_jaccard_is_one_for_a_rule_stable_under_subsampling():
    # fixed threshold, no centring: the subsample graph is exactly the restricted full graph
    df = compare_rules(
        [rand_unit(60)], [GraphRule("fixed", tau=0.4, centring="none")], rng=np.random.default_rng(1), B=4
    )
    assert df["edge_jaccard"].iloc[0] == 1.0 and df["jaccard_nan"].iloc[0] == 0


def test_compare_rules_edgeless_graphs_are_nan_not_perfectly_stable():
    df = compare_rules([rand_unit(40)], [GraphRule("fixed", tau=0.99)], rng=np.random.default_rng(1), B=4)
    assert np.isnan(df["edge_jaccard"].iloc[0]) and df["jaccard_nan"].iloc[0] == 4


def test_compare_rules_small_set_with_large_k_runs_through():
    # n = 12, k = 10: the full graph is built, every subsample of 10 nodes is skipped (edgeless)
    df = compare_rules([rand_unit(12)], [GraphRule("mutual_knn", k=10)], rng=np.random.default_rng(2), B=5)
    row = df.iloc[0]
    assert row["jaccard_nan"] + (row["edge_jaccard"] == 0.0) >= 1
    assert np.isnan(row["edge_jaccard"]) or row["edge_jaccard"] == 0.0


def test_compare_rules_reports_fallbacks():
    same = np.tile(np.array([1.0, 2.0, 3.0]), (20, 1))
    df = compare_rules(
        [same, rand_unit(60)],
        [GraphRule("quantile", q=0.9), GraphRule("adaptive_cogmaps")],
        rng=np.random.default_rng(4),
        B=3,
    )
    first = df[df["set_index"] == 0]
    assert (first["centring_applied"] == "none").all() and (first["subsample_centring_fallbacks"] == 3).all()
    second = df[df["set_index"] == 1]
    assert (second["centring_applied"] == "mean").all() and (
        second["subsample_centring_fallbacks"] == 0
    ).all()
    adaptive = df[(df.rule == "adaptive_cogmaps")]
    assert (adaptive["subsample_rule_fallbacks"] == 3).all()  # identical points and an isotropic sphere


def test_compare_rules_accepts_a_3d_array_of_sets():
    stack = np.stack([rand_unit(30, seed=1), rand_unit(30, seed=2)])
    df = compare_rules(stack, [GraphRule("quantile", q=0.9)], rng=np.random.default_rng(0), B=2)
    assert list(df["set_index"]) == [0, 1]


def test_compare_rules_is_reproducible_with_the_same_seed():
    args = ([rand_unit(80)], [GraphRule("quantile", q=0.95), GraphRule("mutual_knn", k=4)])
    a = compare_rules(*args, rng=np.random.default_rng(3), B=3)
    b = compare_rules(*args, rng=np.random.default_rng(3), B=3)
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vector_sets": []},
        {"vector_sets": 5},
        {"rules": GraphRule("quantile", q=0.9)},
        {"rules": []},
        {"rules": ["quantile"]},
        {"B": 0},
        {"B": 2.5},
        {"frac": 0.0},
        {"frac": 1.5},
        {"rng": 3},
    ],
)
def test_compare_rules_bad_args(kwargs):
    args = {
        "vector_sets": [rand_unit(30)],
        "rules": [GraphRule("quantile", q=0.9)],
        "rng": np.random.default_rng(0),
        "B": 2,
        "frac": 0.8,
        **kwargs,
    }
    vs, rules = args.pop("vector_sets"), args.pop("rules")
    with pytest.raises(QuantLabError, match=r"^\[bad_compare\]"):
        compare_rules(vs, rules, **args)
