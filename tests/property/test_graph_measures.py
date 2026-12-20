"""Node-free graph measures and their stability properties (spec §5.7, §5.7a)."""

from __future__ import annotations

import hashlib
import math
import re
import warnings
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from numpy.linalg import norm

from quant_lab.data.records import Document, EntityRef, KnownAt
from quant_lab.encode.cards import EncoderCard
from quant_lab.encode.store import EmbeddingSet
from quant_lab.errors import QuantLabError, QuantLabWarning
from quant_lab.graph.bridges import bridge_count, bridge_similarity
from quant_lab.graph.filtration import betti0_curve, betti0_distance, h0_heights
from quant_lab.graph.residual import graph_residual
from quant_lab.graph.spectral import laplacian_spectrum, normalized_laplacian, spectral_distance
from quant_lab.graph.subspace import subspace_novelty
from quant_lab.measures.base import bind_measure, compute, get_measure, list_measures, make_context
from quant_lab.pit.view import PointInTimeView
from quant_lab.sources.files import chunk_document
from quant_lab.sources.registry import Catalog

# internal document ids ("spec §5.7", "lesson L10") never belong in a public citation
INTERNAL_ID = re.compile(r"\bspec\b|§|\blesson\b", re.IGNORECASE)
FAST = settings(max_examples=40, deadline=2000)


def L(W):
    return normalized_laplacian(W)


def rand_unit(n, d=8, seed=0):
    V = np.random.default_rng(seed).normal(size=(n, d))
    return V / norm(V, axis=1, keepdims=True)


def cos(V):
    return V @ V.T


def path_graph(n):
    W = np.zeros((n, n))
    for i in range(n - 1):
        W[i, i + 1] = W[i + 1, i] = 1.0
    return W


def _sym(A):
    S = (A + A.T) / 2
    np.fill_diagonal(S, 0.0)
    return S


@st.composite
def perturbations(draw):
    """(W, dW): a complete weighted graph and a symmetric perturbation.

    Weights lie in [0.2, 1] and perturbations in [-0.1, 0.1], so W + dW keeps every edge (weights >= 0.1):
    no isolate is created or removed, both spectra are over the same node set and Weyl applies.
    """
    n = draw(st.integers(3, 12))
    A = draw(hnp.arrays(float, (n, n), elements=st.floats(0.2, 1.0)))
    D = draw(hnp.arrays(float, (n, n), elements=st.floats(-0.1, 0.1)))
    return _sym(A), _sym(D)


@st.composite
def cosine_perturbations(draw):
    n = draw(st.integers(3, 20))
    seed = draw(st.integers(0, 2**16))
    D = draw(hnp.arrays(float, (n, n), elements=st.floats(-0.2, 0.2)))
    return cos(rand_unit(n, 5, seed)), _sym(D)


# --- the brief's tests -----------------------------------------------------------------------------


@FAST
@given(perturbations())
def test_spectrum_is_1_lipschitz_in_laplacian_norm(Wd):  # Weyl
    W, dW = Wd
    assert (
        np.max(np.abs(laplacian_spectrum(W + dW) - laplacian_spectrum(W))) <= norm(L(W + dW) - L(W), 2) + 1e-9
    )


@FAST
@given(cosine_perturbations())
def test_h0_heights_move_at_most_sup_norm(Cd):
    C, dC = Cd
    assert np.max(np.abs(h0_heights(C + dC) - h0_heights(C))) <= np.max(np.abs(dC)) + 1e-9


def test_betti0_curve_monotone():
    c = betti0_curve(cos(rand_unit(200)))
    assert np.all(np.diff(c) >= 0)


def test_degenerate_graph_returns_nan_with_warning():
    with pytest.warns(QuantLabWarning, match="graph_degenerate"):
        assert np.isnan(
            spectral_distance(laplacian_spectrum(np.zeros((2, 2))), laplacian_spectrum(np.zeros((2, 2))))
        )


def test_residual_removes_neighbour_mean():
    assert graph_residual(np.array([1.0, 3.0, 5.0]), path_graph(3))[1] == pytest.approx(3 - (1 + 5) / 2)


# --- spectrum ------------------------------------------------------------------------------------


def test_spectrum_drops_isolates_and_is_ascending():
    W = np.zeros((5, 5))
    W[:3, :3] = path_graph(3)
    s = laplacian_spectrum(W)
    assert len(s) == 3
    assert np.all(np.diff(s) >= -1e-12)
    assert s[0] == pytest.approx(0.0, abs=1e-12)
    assert s == pytest.approx(laplacian_spectrum(path_graph(3)))


def test_spectrum_length_k_and_common_length_distance():
    W = _sym(np.random.default_rng(3).uniform(0.2, 1, size=(30, 30)))
    assert len(laplacian_spectrum(W)) == 20
    assert len(laplacian_spectrum(W, k=5)) == 5
    a, b = np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.5])
    assert spectral_distance(a, b) == 0.0
    assert spectral_distance(np.array([0.0, 1.0]), np.array([0.0, 0.0])) == pytest.approx(1.0)


def test_degenerate_spectrum_is_nan_array():
    with pytest.warns(QuantLabWarning, match="graph_degenerate"):
        s = laplacian_spectrum(np.zeros((4, 4)), k=6)
    assert s.shape == (6,) and np.isnan(s).all()


@pytest.mark.parametrize(
    "W", [np.ones((2, 3)), np.array([[0, 1.0], [0.0, 0]]), np.array([[0, -1.0], [-1, 0]]), [[np.nan]]]
)
def test_bad_adjacency_is_refused(W):
    with pytest.raises(QuantLabError, match="bad_matrix"):
        laplacian_spectrum(W)


# --- filtration and H0 ---------------------------------------------------------------------------


@FAST
@given(st.integers(3, 25), st.data())
def test_betti0_curve_monotone_on_heavily_tied_matrices(n, data):
    # few distinct values, so many pairs tie at the quantile thresholds
    A = data.draw(hnp.arrays(float, (n, n), elements=st.sampled_from([-0.5, 0.0, 0.5, 0.9])))
    C = np.triu(A, 1) + np.triu(A, 1).T
    np.fill_diagonal(C, 1.0)
    c = betti0_curve(C)
    assert np.all(np.diff(c) >= 0) and np.all((c > 0) & (c <= 1))


def test_betti0_curve_values_and_distance():
    c = betti0_curve(cos(rand_unit(50)), quantiles=(0.5, 0.9, 0.99))
    assert c.shape == (3,) and np.all((c > 0) & (c <= 1))
    assert betti0_distance(np.array([0.1, 0.5]), np.array([0.3, 0.2])) == pytest.approx(0.5)


def test_betti0_bad_quantiles_and_lengths_are_refused():
    with pytest.raises(QuantLabError, match="bad_params"):
        betti0_curve(cos(rand_unit(10)), quantiles=(0.9, 0.5))
    with pytest.raises(QuantLabError, match="bad_params"):
        betti0_distance(np.zeros(2), np.zeros(3))


def test_h0_heights_are_single_linkage_merges():
    # three points on a line of angles: merges at cos(10 deg) then cos(50 deg)
    a = np.deg2rad([0.0, 10.0, 60.0])
    V = np.column_stack((np.cos(a), np.sin(a)))
    h = h0_heights(cos(V))
    assert h == pytest.approx([np.cos(np.deg2rad(10)), np.cos(np.deg2rad(50))])


def test_h0_and_betti0_degenerate_are_nan():
    with pytest.warns(QuantLabWarning, match="graph_degenerate"):
        assert np.isnan(h0_heights(np.eye(2))).all()
    with pytest.warns(QuantLabWarning, match="graph_degenerate"):
        assert np.isnan(betti0_curve(np.eye(2))).all()


# --- subspace ------------------------------------------------------------------------------------


def test_subspace_novelty_inside_and_outside():
    prev = np.array([[1.0, 0, 0], [1.0, 0.1, 0], [1.0, -0.1, 0], [0.8, 0, 0]])  # top direction e1
    inside, gap = subspace_novelty(prev, np.array([[1.0, 0, 0]]), r=1)
    outside, _ = subspace_novelty(prev, np.array([[0.0, 0, 1.0]]), r=1)
    assert inside == pytest.approx(0.0, abs=1e-12) and outside == pytest.approx(1.0)
    assert gap > 0


@FAST
@given(st.integers(0, 2**16), st.integers(1, 3))
def test_subspace_novelty_lies_in_unit_interval(seed, r):
    rng = np.random.default_rng(seed)
    v, gap = subspace_novelty(rng.normal(size=(10, 5)), rng.normal(size=(4, 5)), r)
    assert 0 <= v <= 1 + 1e-12 and gap >= -1e-12


def test_subspace_degenerate_and_bad_r():
    with pytest.warns(QuantLabWarning, match="graph_degenerate"):
        v, g = subspace_novelty(np.ones((2, 3)), np.ones((1, 3)), r=1)
    assert math.isnan(v) and math.isnan(g)
    with pytest.raises(QuantLabError, match="bad_params"):
        subspace_novelty(np.ones((5, 3)), np.ones((1, 3)), r=3)


# --- residual ------------------------------------------------------------------------------------


def test_residual_is_nan_on_isolates_and_linear_in_x():
    W = np.zeros((4, 4))
    W[:3, :3] = path_graph(3)
    x, y = np.array([1.0, 2.0, 4.0, 7.0]), np.array([0.5, -1.0, 2.0, 3.0])
    r = graph_residual(x, W)
    assert np.isnan(r[3]) and not np.isnan(r[:3]).any()
    assert graph_residual(2 * x + y, W)[:3] == pytest.approx(2 * r[:3] + graph_residual(y, W)[:3])


def test_residual_degenerate_is_all_nan():
    with pytest.warns(QuantLabWarning, match="graph_degenerate"):
        assert np.isnan(graph_residual(np.ones(2), path_graph(2))).all()


# --- bridges -------------------------------------------------------------------------------------


def _angles(deg):
    a = np.deg2rad(deg)
    V = np.column_stack((np.cos(a), np.sin(a)))
    return V @ V.T


def test_bridge_similarity_worked_example():
    # components {0,1,2} and {3,4,5} at threshold 0.9; their closest pair is (2, 3) at 45 degrees
    C = _angles([0, 10, 20, 65, 75, 85])
    W = np.where(C > 0.9, C, 0.0)
    np.fill_diagonal(W, 0.0)
    assert bridge_similarity(C, W, [0], [5]) == pytest.approx(np.cos(np.deg2rad(45)))
    assert bridge_count(C, W, [0], [5]) == 1


def test_bridge_similarity_through_an_intermediate_component():
    # A -- X -- B: the merge height between A and B is the weaker of the two bridges
    C = _angles([0, 5, 40, 45, 80, 85])
    W = np.where(C > 0.99, C, 0.0)
    np.fill_diagonal(W, 0.0)
    assert bridge_similarity(C, W, [0, 1], [4, 5]) == pytest.approx(np.cos(np.deg2rad(35)))
    assert bridge_count(C, W, [0, 1], [4, 5]) == 0  # no single bridge joins them directly


def test_bridge_isolates_are_excluded():
    C = _angles([0, 10, 20, 65, 75, 85, 21])
    W = np.where(C > 0.9, C, 0.0)
    np.fill_diagonal(W, 0.0)
    W[6, :] = W[:, 6] = 0.0  # node 6 is an isolate although it is close to node 2
    assert math.isnan(bridge_similarity(C, W, [6], [3]))
    assert bridge_similarity(C, W, [6, 0], [3]) == pytest.approx(np.cos(np.deg2rad(45)))


def _brute_merge_height(C, nonisolated, A, B):
    """Single linkage on C restricted to the non-isolated nodes: the first merge joining A and B."""
    nodes = [int(i) for i in np.flatnonzero(nonisolated)]
    parent = {i: i for i in nodes}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    pairs = sorted(((C[i, j], i, j) for i in nodes for j in nodes if i < j), reverse=True)
    for c, i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
            group = {k for k in nodes if find(k) == find(i)}
            if group & set(A) and group & set(B):
                return c
    return math.nan


@FAST
@given(st.integers(0, 2**16), st.integers(8, 30), st.floats(0.3, 0.9))
def test_bridge_similarity_equals_single_linkage_merge_height(seed, n, tau):
    C = cos(rand_unit(n, 3, seed))
    W = np.where(C > tau, C, 0.0)
    np.fill_diagonal(W, 0.0)
    nonisolated = W.sum(axis=1) > 0
    idx = np.flatnonzero(nonisolated)
    if len(idx) < 4:
        return
    A, B = [int(idx[0])], [int(idx[-1])]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", QuantLabWarning)
        got = bridge_similarity(C, W, A, B)
    assert got == pytest.approx(_brute_merge_height(C, nonisolated, A, B))


@FAST
@given(st.integers(0, 2**16), st.integers(6, 25))
def test_bridge_similarity_moves_at_most_sup_norm_for_a_fixed_graph(seed, n):
    rng = np.random.default_rng(seed)
    C = cos(rand_unit(n, 3, seed))
    W = np.where(C > 0.7, C, 0.0)
    np.fill_diagonal(W, 0.0)
    idx = np.flatnonzero(W.sum(axis=1) > 0)
    if len(idx) < 4:
        return
    dC = _sym(rng.uniform(-0.05, 0.05, size=(n, n)))
    C2 = np.clip(C + dC, -1, 1)
    np.fill_diagonal(C2, 1.0)
    A, B = [int(idx[0])], [int(idx[-1])]
    v1, v2 = bridge_similarity(C, W, A, B), bridge_similarity(C2, W, A, B)
    assert abs(v2 - v1) <= np.max(np.abs(C2 - C)) + 1e-9


def test_bridge_degenerate_and_bad_members():
    with pytest.warns(QuantLabWarning, match="graph_degenerate"):
        assert math.isnan(bridge_similarity(np.eye(3), np.zeros((3, 3)), [0], [1]))
    C = _angles([0, 10, 20, 65, 75, 85])
    W = np.where(C > 0.9, C, 0.0)
    np.fill_diagonal(W, 0.0)
    for a, b in [([0], [0]), ([], [1]), ([9], [1]), ([True], [1])]:
        with pytest.raises(QuantLabError, match="bad_members"):
            bridge_similarity(C, W, a, b)


# --- registered measures -------------------------------------------------------------------------

DIM = 6
CARD = EncoderCard(
    model_id="test/encoder",
    revision="r1",
    dim=DIM,
    release_date=date(2020, 1, 1),
    release_source="test",
    training_cutoff=None,
    cutoff_source=None,
    licence="MIT",
)
NAMES = (
    "graph.spectral_distance",
    "graph.betti0_distance",
    "graph.h0_shock",
    "subspace.novelty",
    "graph.residual",
    "graph.bridge_similarity",
)
DAY0 = datetime(2025, 1, 1, 12, tzinfo=UTC)


class MemText:
    licence = "test"

    def __init__(self, docs):
        self.name = "text"
        self._docs = list(docs)

    def documents(self):
        return list(self._docs)

    def chunks(self, doc_ids=None):
        wanted = None if doc_ids is None else set(doc_ids)
        return [c for d in self._docs if wanted is None or d.doc_id in wanted for c in chunk_document(d)]

    def fingerprint(self):
        return []


class MemVectors:
    licence = "test"

    def __init__(self, chunks):
        self.name = "vec"
        self.encoder = CARD
        rows = np.array([_vec(c.chunk_id) for c in chunks]).reshape(len(chunks), DIM)
        self._set = EmbeddingSet(rows, [c.chunk_id for c in chunks], ["0" * 64] * len(chunks), CARD)

    def load(self):
        return self._set

    def fingerprint(self):
        return []


def _vec(key):
    return np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)).normal(size=DIM)


def _doc(entity, day, doc_type="report"):
    released = DAY0 + timedelta(days=day)
    text = f"{entity} {day} first.\n\n{entity} {day} second.\n\n{entity} {day} third."
    return Document(
        f"{entity}_{doc_type}_{day}",
        EntityRef("code", entity),
        doc_type,
        released,
        KnownAt(released, "published", "test"),
        {"text": text},
    )


def _catalog(n_entities=15, days=(0, 20, 40, 60, 80, 100, 120, 140)):
    docs = [_doc(f"E{e:02d}", d) for e in range(n_entities) for d in days]
    docs += [_doc("E00", 90, "memo")]  # another doc_type: never in a window
    text = MemText(docs)
    return Catalog({"text": text, "vec": MemVectors(text.chunks())})


CAT = _catalog()
ITEM = {"source": "text", "doc_id": "E00_report_100"}  # clock: day 100
ITEM_AT = DAY0 + timedelta(days=100)
BASE = {"text_source": "text", "vector_source": "vec", "part": "text", "window_days": 45, "scope": "all"}
PARAMS = {
    "graph.spectral_distance": {**BASE, "rule": {"rule": "quantile", "q": 0.9, "centring": "mean"}},
    "graph.betti0_distance": BASE,
    "graph.h0_shock": BASE,
    "subspace.novelty": {**BASE, "r": 2},
    "graph.residual": {k: v for k, v in BASE.items() if k != "scope"},
    "graph.bridge_similarity": {**BASE, "rule": {"rule": "quantile", "q": 0.9, "centring": "mean"}},
}


def test_internal_id_detector():
    assert INTERNAL_ID.search("see spec §5.7") and INTERNAL_ID.search("lesson L10")
    assert not INTERNAL_ID.search("Spectral Graph Theory")


def test_registered_graph_measures_and_their_info():
    for name in NAMES:
        info = get_measure(name).info
        assert info.requires_baseline == "novelty.embedding"
        assert info.encoder_based is True
        assert info.family == ("subspace" if name.startswith("subspace") else "graph")
        assert info.algebra and info.stability and info.references
        assert not any(INTERNAL_ID.search(r) for r in info.references)


@pytest.mark.parametrize("name", NAMES)
def test_value_does_not_depend_on_as_of_beyond_the_item(name):
    fn = bind_measure(name, ITEM, PARAMS[name])
    with warnings.catch_warnings():
        warnings.simplefilter("error", QuantLabWarning)  # the fixture is not degenerate
        values = [
            fn(PointInTimeView(CAT, t))
            for t in (ITEM_AT, ITEM_AT + timedelta(days=30), ITEM_AT + timedelta(days=400))
        ]
    assert not math.isnan(values[0])
    assert values[1] == values[0] and values[2] == values[0]


@pytest.mark.parametrize("name", NAMES)
def test_later_documents_do_not_change_the_value(name):
    early = _catalog(days=(0, 20, 40, 60, 80, 100))
    at = ITEM_AT + timedelta(days=400)
    assert bind_measure(name, ITEM, PARAMS[name])(PointInTimeView(early, at)) == bind_measure(
        name, ITEM, PARAMS[name]
    )(PointInTimeView(CAT, at))


@pytest.mark.parametrize("name", NAMES)
def test_vectors_are_substitutable(name):
    view = PointInTimeView(CAT, ITEM_AT)
    calls = []

    def lookup(ids):
        calls.append(len(ids))
        return np.array([_vec("x" + i) for i in ids])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", QuantLabWarning)
        v = compute(name, make_context(view, ITEM, PARAMS[name], vectors=lookup))
        base = compute(name, make_context(view, ITEM, PARAMS[name]))
    assert calls and math.isfinite(v) and v != base


@pytest.mark.parametrize("name", NAMES)
def test_degenerate_windows_return_nan_with_warning(name):
    small = _catalog(n_entities=1, days=(60, 100))
    view = PointInTimeView(small, ITEM_AT)
    with pytest.warns(QuantLabWarning, match="graph_degenerate"):
        assert math.isnan(compute(name, make_context(view, ITEM, PARAMS[name])))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "extra",
    [
        {"window_days": 0},
        {"window_days": "x"},
        {"scope": "planet"},
        {"rule": {"rule": "quantile", "q": 2.0}},
        {"rule": {"nope": 1}},
        {"unknown_param": 1},
    ],
)
def test_bad_params_are_refused(name, extra):
    # graph.residual takes no scope and subspace.novelty no rule: both are refused as unknown
    params = {**PARAMS[name], **extra}
    view = PointInTimeView(CAT, ITEM_AT)
    with pytest.raises(QuantLabError, match="bad_params"):
        compute(name, make_context(view, ITEM, params))


def test_window_days_is_required():
    view = PointInTimeView(CAT, ITEM_AT)
    params = {k: v for k, v in BASE.items() if k != "window_days"}
    with pytest.raises(QuantLabError, match="missing_param"):
        compute("graph.h0_shock", make_context(view, ITEM, params))


def test_entity_scope_uses_only_the_item_entity():
    view = PointInTimeView(CAT, ITEM_AT)
    with pytest.warns(QuantLabWarning, match="graph_degenerate"):
        # entity scope: two documents per window, too few nodes for a graph
        assert math.isnan(compute("graph.h0_shock", make_context(view, ITEM, {**BASE, "scope": "entity"})))


# --- fix round 1: diagnostics, degenerate default rules, comparison window ---------------------

NOVELTY_PARAMS = {"text_source": "text", "vector_source": "vec", "part": "text"}


SUBGRAPH_PARAMS = {
    **BASE,
    "window_days": 101,  # 75 old documents (225 chunks): a held-out pool of 45 chunks, as many as the new
    "anchors": {"theme": [_vec("anchor").tolist()]},
    "anchors_id": "theme",
}


def _params_for(name):
    if name == "graph.subgraph_movement":
        return SUBGRAPH_PARAMS
    return PARAMS.get(name, NOVELTY_PARAMS)


def test_every_registered_measure_gives_the_same_value_with_and_without_a_sink():
    names = [m.info.name for m in list_measures()]
    assert set(NAMES) <= set(names)
    view = PointInTimeView(CAT, ITEM_AT)
    for name in names:
        sink = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", QuantLabWarning)
            without = compute(name, make_context(view, ITEM, _params_for(name)))
            with_sink = compute(name, make_context(view, ITEM, _params_for(name), diagnostics=sink))
        assert with_sink == without or (math.isnan(with_sink) and math.isnan(without)), name


@pytest.mark.parametrize(
    "name, keys",
    [
        ("graph.spectral_distance", {"current_graph", "previous_graph"}),
        ("graph.betti0_distance", {"current_graph", "previous_graph"}),
        ("graph.h0_shock", {"current_graph", "previous_graph"}),
        ("subspace.novelty", {"eigengap", "nodes"}),
        ("graph.residual", {"current_graph", "nodes"}),
        ("graph.bridge_similarity", {"item_and_against_graph", "bridge_count", "set_sizes"}),
    ],
)
def test_measures_record_their_diagnostics(name, keys):
    import json

    sink = {}
    compute(name, make_context(PointInTimeView(CAT, ITEM_AT), ITEM, PARAMS[name], diagnostics=sink))
    assert set(sink) == keys
    json.dumps(sink, allow_nan=False)
    for key in keys & {"current_graph", "previous_graph", "item_and_against_graph"}:
        assert len(sink[key]["rule_hash"]) == 16
    if name == "graph.residual":
        assert sink["nodes"] == 15 and sink["current_graph"]["rule_hash"]
    if name == "graph.bridge_similarity":
        assert sink["set_sizes"] == {"item": 3, "against": 2 * 15 * 3}
        assert isinstance(sink["bridge_count"], int)


@pytest.mark.parametrize("n_entities", [3, 4, 5])
@pytest.mark.parametrize("name", ["graph.spectral_distance", "graph.residual"])
def test_small_windows_under_default_rules_are_degenerate(name, n_entities):
    # Default rules on real-sized windows (25 days: two documents per entity in the current window, one in
    # the previous): quantile 0.97 keeps at most a couple of edges among 3-10 nodes, and mutual k-NN with
    # k = 10 is skipped below 12 nodes. The graphs are built (>= 3 nodes) and found degenerate.
    params = {k: v for k, v in PARAMS[name].items() if k != "rule"} | {"window_days": 25}
    view = PointInTimeView(_catalog(n_entities=n_entities), ITEM_AT)
    sink = {}
    with pytest.warns(QuantLabWarning, match=r"\[graph_degenerate\].*non-isolated"):
        assert math.isnan(compute(name, make_context(view, ITEM, params, diagnostics=sink)))
    graphs = [v for k, v in sink.items() if k.endswith("_graph")]
    assert graphs and graphs[-1]["graph_degenerate"] is True
    if name == "graph.residual":
        assert sink["current_graph"]["rule_skipped"] is True


def test_bridge_comparison_window():
    view = PointInTimeView(CAT, ITEM_AT)
    params = PARAMS["graph.bridge_similarity"]
    sink = {}
    v_prev = compute("graph.bridge_similarity", make_context(view, ITEM, params))
    v_cur = compute(
        "graph.bridge_similarity",
        make_context(view, ITEM, {**params, "against": "current_before_item"}, diagnostics=sink),
    )
    assert math.isfinite(v_prev) and math.isfinite(v_cur) and v_prev != v_cur
    assert sink["set_sizes"]["item"] == 3
    with pytest.raises(QuantLabError, match="bad_params"):
        compute("graph.bridge_similarity", make_context(view, ITEM, {**params, "against": "next"}))


def test_bridge_current_before_item_excludes_documents_known_with_or_after_the_item():
    # current window (55, 100]: days 60 and 80 of the 15 entities, 3 chunks each; E01..E14 also publish on
    # day 100, the item's clock, so they are not "strictly before" the item
    view = PointInTimeView(CAT, ITEM_AT)
    params = {**PARAMS["graph.bridge_similarity"], "against": "current_before_item"}
    sink = {}
    compute("graph.bridge_similarity", make_context(view, ITEM, params, diagnostics=sink))
    assert sink["set_sizes"]["against"] == 15 * 2 * 3


def test_subspace_centring():
    view = PointInTimeView(CAT, ITEM_AT)
    params = PARAMS["subspace.novelty"]
    plain = compute("subspace.novelty", make_context(view, ITEM, params))
    assert compute("subspace.novelty", make_context(view, ITEM, {**params, "centring": "none"})) == plain
    centred = compute("subspace.novelty", make_context(view, ITEM, {**params, "centring": "mean"}))
    assert math.isfinite(centred) and centred != plain
    with pytest.raises(QuantLabError, match="bad_params"):
        compute("subspace.novelty", make_context(view, ITEM, {**params, "centring": "top"}))
