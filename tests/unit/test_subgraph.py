"""Thematic sub-graphs (seed and diffusion selectors, the >= 2-hop hidden channel) and the movement score."""

from __future__ import annotations

import hashlib
import json
import math
import re
import warnings
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from quant_lab.data.records import Document, EntityRef, KnownAt
from quant_lab.encode.cards import EncoderCard
from quant_lab.encode.store import EmbeddingSet
from quant_lab.errors import QuantLabError, QuantLabWarning
from quant_lab.graph.build import build_graph
from quant_lab.graph.rule import GraphRule
from quant_lab.graph.spectral import laplacian_spectrum, spectral_distance
from quant_lab.graph.subgraph import (
    MOVEMENT_THRESHOLD,
    diffusion_members,
    hidden_members,
    movement_details,
    movement_score,
    seed_members,
)
from quant_lab.measures.base import bind_measure, compute, get_measure, make_context
from quant_lab.pit.view import PointInTimeView
from quant_lab.sources.files import chunk_document
from quant_lab.sources.registry import Catalog


def path_graph(n):
    W = np.zeros((n, n))
    for i in range(n - 1):
        W[i, i + 1] = W[i + 1, i] = 1.0
    return W


# --- a deterministic fixture for the null test -------------------------------------------------
# POOL holds 230 unit vectors drawn once from a mixture of five topics. "New text that is resampled old
# text": for seed s, ``resample(POOL, 30, s)`` splits the pool at random into 200 old and 30 new nodes, so
# new and held-out old nodes come from the same finite pool and are exchangeable. (A fixed old set with
# fresh new draws is exchangeable only on average over old sets: one old set's quirks then bias the mean
# z by up to +-0.8, see the task report.)

DIM_NULL = 12
_CENTRES = np.random.default_rng(7).normal(size=(5, DIM_NULL))
_RULE = GraphRule(rule="mutual_knn", k=10, centring="mean")
_rng0 = np.random.default_rng(0)
POOL = _CENTRES[_rng0.integers(0, 5, size=230)] + 0.9 * _rng0.normal(size=(230, DIM_NULL))
POOL /= np.linalg.norm(POOL, axis=1, keepdims=True)
ANCHOR = _CENTRES[0] / np.linalg.norm(_CENTRES[0])


def resample(pool, size, seed):
    """(old ids, new ids): a random split of the pool's rows, ``size`` of them new."""
    perm = np.random.default_rng(500 + seed).permutation(len(pool))
    return perm[size:], perm[:size]


def SPEC(ids):
    """Spectrum (register length 20) of the diffusion sub-graph of the mutual 10-NN graph of ``ids``."""
    V = POOL[ids]
    W = build_graph(V, _RULE).W
    mem = diffusion_members(W, V @ ANCHOR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", QuantLabWarning)
        return laplacian_spectrum(W[np.ix_(mem, mem)])


# --- the brief's tests -------------------------------------------------------------------------


def test_diffusion_reaches_a_node_two_hops_from_seed():
    W = path_graph(6)
    a = np.array([1, 0, 0, 0, 0, 0.0])
    assert 2 in diffusion_members(W, a, q_seed=1 / 6, q_mem=0.5)


def test_hidden_members_exclude_seeds_and_their_neighbours():
    assert set(hidden_members(path_graph(6), np.array([0, 1, 2]), np.array([0]))) == {2}


@pytest.mark.slow
def test_movement_score_near_zero_when_new_text_is_old_text():
    z = [
        movement_score(*resample(POOL, 30, s), SPEC, spectral_distance, rng=np.random.default_rng(s))
        for s in range(30)
    ]
    assert np.isfinite(z).all()
    assert abs(np.mean(z)) < 0.5


# --- seed_members --------------------------------------------------------------------------------


def test_seed_is_top_q_by_relevance_ties_by_index():
    a = np.array([0.1, 0.9, 0.5, 0.9, 0.2, 0.0, 0.3, 0.4, 0.6, 0.7])
    assert seed_members(a, 0.2).tolist() == [1, 3]
    assert seed_members(a, 0.1).tolist() == [1]  # tie at 0.9: the lower index
    assert seed_members(a, 0.3).tolist() == [1, 3, 9]


def test_seed_count_is_not_inflated_by_float_noise():
    # 0.1 * 30 = 3.0000000000000004 in floating point: still three seeds
    assert len(seed_members(np.linspace(1, 2, 30), 0.1)) == 3


def test_seed_has_at_least_one_member_when_a_is_positive():
    a = np.zeros(50)
    a[17] = 0.3
    assert seed_members(a, 0.001).tolist() == [17]


def test_seed_is_empty_when_nothing_is_relevant_or_no_node():
    assert seed_members(np.zeros(5)).tolist() == []
    assert seed_members(-np.ones(5)).tolist() == []
    assert seed_members(np.array([])).tolist() == []
    assert diffusion_members(np.zeros((0, 0)), np.array([])).tolist() == []
    assert diffusion_members(path_graph(4), np.zeros(4)).tolist() == []


@pytest.mark.parametrize("q", [0, -0.1, 1.5, float("nan"), "x", True])
def test_bad_quantiles_are_refused(q):
    with pytest.raises(QuantLabError, match="bad_params"):
        seed_members(np.ones(4), q)
    with pytest.raises(QuantLabError, match="bad_params"):
        diffusion_members(path_graph(4), np.ones(4), q_mem=q)


def test_bad_relevance_and_shapes_are_refused():
    with pytest.raises(QuantLabError, match="bad_params"):
        seed_members(np.array([1.0, np.nan]))
    with pytest.raises(QuantLabError, match="bad_params"):
        seed_members(np.ones((2, 2)))
    with pytest.raises(QuantLabError, match="bad_matrix"):
        diffusion_members(path_graph(4), np.ones(5))
    with pytest.raises(QuantLabError, match="bad_params"):
        diffusion_members(path_graph(4), np.ones(4), alpha=1.5)
    with pytest.raises(QuantLabError, match="bad_params"):
        diffusion_members(path_graph(4), np.ones(4), T=-1)


# --- diffusion_members ---------------------------------------------------------------------------


def test_diffusion_matches_the_truncated_personalised_pagerank():
    rng = np.random.default_rng(3)
    A = rng.uniform(size=(12, 12))
    W = np.where(A + A.T > 1.2, A + A.T, 0.0)
    np.fill_diagonal(W, 0.0)
    a = rng.uniform(size=12)
    seed = seed_members(a, 0.25)
    s = np.zeros(12)
    s[seed] = 1 / len(seed)
    d = W.sum(1)
    P = W / np.sqrt(np.outer(d, d))
    h = sum(np.linalg.matrix_power(0.85 * P, t) @ s for t in range(11))
    expected = np.sort(np.lexsort((np.arange(12), -a, -h))[:6])
    assert diffusion_members(W, a, q_seed=0.25, q_mem=0.5).tolist() == expected.tolist()


def test_diffusion_matches_an_exact_reference_on_many_tie_heavy_graphs():
    # Unweighted small graphs with symmetric seeds give many exact ties in h; computed in another float
    # order (matrix powers), equal masses differ by ~1e-17. Both sides round h to 12 decimals.
    rng = np.random.default_rng(11)
    for _ in range(400):
        n = int(rng.integers(4, 11))
        U = np.triu(rng.uniform(size=(n, n)) < 0.4, 1)
        W = (U | U.T).astype(float)
        a = rng.integers(0, 3, size=n).astype(float)
        if not a.any():
            continue
        seed = seed_members(a, 0.3)
        s = np.zeros(n)
        s[seed] = 1 / len(seed)
        d = W.sum(1)
        inv = np.where(d > 0, 1 / np.sqrt(np.where(d > 0, d, 1)), 0)
        P = inv[:, None] * W * inv[None, :]
        h = sum(np.linalg.matrix_power(0.85 * P, t) @ s for t in range(11))
        h = np.round(np.where(d > 0, h, s), 12)
        m = math.ceil(0.5 * n - 1e-9)
        expected = np.sort(np.lexsort((np.arange(n), -a, -h))[:m])
        assert diffusion_members(W, a, q_seed=0.3, q_mem=0.5).tolist() == expected.tolist()


def test_a_non_seed_hub_can_outrank_a_leaf_seed():
    # star: hub 0, leaves 1-4 are the seeds; with as many members as seeds, the hub takes a seed's place
    W = np.zeros((5, 5))
    W[0, 1:] = W[1:, 0] = 1.0
    a = np.array([0.0, 1, 1, 1, 1])
    mem = diffusion_members(W, a, q_seed=0.8, q_mem=0.8)
    assert 0 in mem and len(mem) == 4 and set(seed_members(a, 0.8)) - set(mem)


def test_isolated_nodes_keep_their_seed_mass():
    W = np.zeros((5, 5))
    W[1:4, 1:4] = path_graph(3)  # node 0 and node 4 are isolates
    a = np.array([1.0, 0, 0, 0, 0.5])
    # node 0 is the only seed (isolated): h = s, so it is a member; the others have h = 0 and go by a
    assert diffusion_members(W, a, q_seed=0.2, q_mem=0.4).tolist() == [0, 4]


def test_diffusion_ties_break_by_relevance_then_index():
    W = np.zeros((4, 4))  # no edge: h = s, every non-seed has h = 0
    a = np.array([0.9, 0.1, 0.5, 0.5])
    assert diffusion_members(W, a, q_seed=0.25, q_mem=0.75).tolist() == [0, 2, 3]
    assert diffusion_members(W, a, q_seed=0.25, q_mem=0.5).tolist() == [0, 2]


def test_seed_and_members_are_deterministic_and_sorted():
    rng = np.random.default_rng(0)
    V = rng.normal(size=(40, 6))
    W = build_graph(V, _RULE).W
    a = rng.normal(size=40)
    m1, m2 = diffusion_members(W, a), diffusion_members(W, a)
    assert m1.tolist() == m2.tolist() == sorted(m1.tolist())
    assert len(m1) == 10 and set(seed_members(a)) <= set(m1)


# --- hidden_members ------------------------------------------------------------------------------


def test_hidden_members_count_unreachable_nodes_as_far():
    W = np.zeros((6, 6))
    W[:3, :3] = path_graph(3)  # 0-1-2, then 3, 4, 5 unreachable
    assert hidden_members(W, np.array([0, 1, 2, 4]), np.array([0])).tolist() == [2, 4]
    assert hidden_members(W, np.array([0, 1, 2, 4]), np.array([0]), min_hops=3).tolist() == [4]
    assert hidden_members(W, np.array([0, 1, 2, 4]), np.array([0]), min_hops=1).tolist() == [1, 2, 4]


def test_hidden_members_use_the_distance_to_the_nearest_seed():
    assert hidden_members(path_graph(7), np.arange(7), np.array([0, 6])).tolist() == [2, 3, 4]


def test_hidden_members_with_no_seed_are_every_member():
    assert hidden_members(path_graph(4), np.array([1, 3]), np.array([], int)).tolist() == [1, 3]


def test_hidden_members_bad_inputs():
    with pytest.raises(QuantLabError, match="bad_params"):
        hidden_members(path_graph(4), np.array([0]), np.array([0]), min_hops=0)
    with pytest.raises(QuantLabError, match="bad_members"):
        hidden_members(path_graph(4), np.array([7]), np.array([0]))
    with pytest.raises(QuantLabError, match="bad_members"):
        hidden_members(path_graph(4), np.array([1]), np.array([1.5]))


# --- movement_score ------------------------------------------------------------------------------


def _mean_summary(ids):
    return np.atleast_1d(np.mean(np.asarray(ids, float)))


def _abs_distance(x, y):
    return float(abs(x[0] - y[0]))


def test_movement_follows_the_held_out_construction():
    # Replay the draws: A_b = old[perm[:nb]], R_b = old[perm[nb:nb + len(new)]] (held out of A_b).
    old, new = np.arange(50), np.arange(100, 103)
    calls = []

    def summ(ids):
        calls.append(np.asarray(ids).copy())
        return _mean_summary(ids)

    d = movement_details(old, new, summ, _abs_distance, rng=np.random.default_rng(5), B=4, frac=0.8)
    rng = np.random.default_rng(5)
    real, null = [], []
    for b in range(4):
        perm = rng.permutation(50)
        A, R = old[perm[:40]], old[perm[40:43]]
        assert np.array_equal(calls[3 * b], A)
        assert np.array_equal(calls[3 * b + 1], np.concatenate([A, new]))
        assert np.array_equal(calls[3 * b + 2], np.concatenate([A, R]))
        assert not set(R) & set(A)
        real.append(_abs_distance(_mean_summary(A), _mean_summary(np.concatenate([A, new]))))
        null.append(_abs_distance(_mean_summary(A), _mean_summary(np.concatenate([A, R]))))
    z = (np.mean(real) - np.mean(null)) / np.std(null, ddof=1)
    assert d["z"] == pytest.approx(z)
    assert d["delta_real"] == pytest.approx(real) and d["delta_null"] == pytest.approx(null)
    assert d["base_size"] == 40 and d["held_out_pool"] == 10


def test_movement_is_large_when_new_text_moves_the_summary():
    old, new = np.arange(100), np.arange(1000, 1010)  # far-away ids move the mean much more
    z = movement_score(old, new, _mean_summary, _abs_distance, rng=np.random.default_rng(0))
    assert z > MOVEMENT_THRESHOLD == 1.645


def test_movement_is_skipped_when_the_held_out_pool_is_smaller_than_the_new_set():
    old, new = np.arange(20), np.arange(100, 105)  # pool 20 - 16 = 4 < 5
    with pytest.warns(QuantLabWarning, match=r"\[movement_skipped\]"):
        assert math.isnan(
            movement_score(old, new, _mean_summary, _abs_distance, rng=np.random.default_rng(0))
        )
    with pytest.warns(QuantLabWarning, match=r"\[movement_skipped\]"):
        assert math.isnan(
            movement_score(old, np.array([], int), _mean_summary, _abs_distance, rng=np.random.default_rng(0))
        )


def test_movement_min_base_skips_small_old_sets():
    with pytest.warns(QuantLabWarning, match=r"\[movement_skipped\].*min_base"):
        z = movement_score(
            np.arange(29),
            np.array([99]),
            _mean_summary,
            _abs_distance,
            rng=np.random.default_rng(0),
            min_base=30,
        )
    assert math.isnan(z)
    assert math.isfinite(
        movement_score(
            np.arange(30),
            np.array([99]),
            _mean_summary,
            _abs_distance,
            rng=np.random.default_rng(0),
            min_base=30,
        )
    )
    with pytest.raises(QuantLabError, match="bad_params"):
        movement_score(
            np.arange(30),
            np.array([99]),
            _mean_summary,
            _abs_distance,
            rng=np.random.default_rng(0),
            min_base=-1,
        )


def test_movement_null_sd_at_float_noise_is_degenerate():
    noise = iter(np.random.default_rng(0).normal(scale=1e-17, size=1000))

    def summ(ids):  # constant up to float noise: sd ~ 1e-17 must not give z ~ 1e16
        return np.array([next(noise)])

    with pytest.warns(QuantLabWarning, match=r"\[movement_degenerate\]"):
        assert math.isnan(
            movement_score(np.arange(30), np.array([99]), summ, _abs_distance, rng=np.random.default_rng(0))
        )


def test_movement_is_nan_with_a_warning_when_the_null_does_not_vary():
    with pytest.warns(QuantLabWarning, match=r"\[movement_degenerate\]"):
        z = movement_score(
            np.arange(30),
            np.array([99]),
            lambda ids: np.zeros(1),
            _abs_distance,
            rng=np.random.default_rng(0),
        )
    assert math.isnan(z)


def test_movement_uses_finite_draws_and_counts_the_others():
    calls = iter(range(10_000))

    def summ(ids):
        return np.array([np.nan]) if next(calls) % 7 == 0 else _mean_summary(ids)

    d = movement_details(
        np.arange(60), np.array([500]), summ, _abs_distance, rng=np.random.default_rng(1), B=10
    )
    assert d["nonfinite_real"] + d["nonfinite_null"] > 0
    assert math.isfinite(d["z"])


@pytest.mark.parametrize(
    "kw", [{"B": 1}, {"B": 2.5}, {"B": True}, {"frac": 0}, {"frac": 1}, {"frac": "x"}, {"rng": 3}]
)
def test_movement_bad_params(kw):
    args = {"rng": np.random.default_rng(0), **kw}
    with pytest.raises(QuantLabError, match="bad_params"):
        movement_score(np.arange(30), np.array([99]), _mean_summary, _abs_distance, **args)


def test_movement_refuses_shared_or_duplicated_ids():
    for old, new in [
        (np.arange(30), np.array([3])),
        (np.array([1, 1, 2] + list(range(5, 40))), np.array([99])),
    ]:
        with pytest.raises(QuantLabError, match="bad_ids"):
            movement_score(old, new, _mean_summary, _abs_distance, rng=np.random.default_rng(0))


# --- the registered measure ----------------------------------------------------------------------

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
DAY0 = datetime(2025, 1, 1, 12, tzinfo=UTC)
NAME = "graph.subgraph_movement"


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


def _vec(key):
    return np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)).normal(size=DIM)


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


def _catalog(n_entities=40, old_days=(40, 60, 80), new_extra=0, later=True, recent=()):
    docs = [_doc(f"E{e:02d}", d) for e in range(n_entities) for d in old_days]
    docs += [_doc(entity, day) for entity, day in recent]
    docs += [_doc("E00", 100)] + [_doc(f"E{e:02d}", 100) for e in range(1, 1 + new_extra)]
    docs += [_doc("E00", 90, "memo")]  # another doc_type: never a node
    if later:
        docs += [_doc(f"E{e:02d}", 130) for e in range(n_entities)]  # after the item: never a node
    text = MemText(docs)
    return Catalog({"text": text, "vec": MemVectors(text.chunks())})


CAT = _catalog()
ITEM = {"source": "text", "doc_id": "E00_report_100"}
ITEM_AT = DAY0 + timedelta(days=100)
ANCHORS = {"theme": [_vec("anchor-1").tolist(), _vec("anchor-2").tolist()], "other": [[1.0] * DIM]}
PARAMS = {
    "text_source": "text",
    "vector_source": "vec",
    "part": "text",
    "window_days": 45,
    "scope": "all",
    "anchors": ANCHORS,
    "anchors_id": "theme",
    "selector": "diffusion",
}


def _value(params=PARAMS, cat=CAT, at=ITEM_AT, **kw):
    return compute(NAME, make_context(PointInTimeView(cat, at), ITEM, params, **kw))


def test_measure_is_registered_with_its_info():
    info = get_measure(NAME).info
    assert info.requires_baseline == "graph.subgraph_movement[selector=seed]"
    assert info.family == "graph" and info.encoder_based is True
    assert info.algebra and info.stability and info.references
    internal = re.compile(r"\bspec\b|§|\blesson\b|\bpilot\b", re.IGNORECASE)
    assert not any(internal.search(r) for r in info.references)


def test_measure_value_is_finite_and_pinned_to_the_item_clock():
    fn = bind_measure(NAME, ITEM, PARAMS)
    values = [
        fn(PointInTimeView(CAT, t))
        for t in (ITEM_AT, ITEM_AT + timedelta(days=40), ITEM_AT + timedelta(days=400))
    ]
    assert math.isfinite(values[0])
    assert values[1] == values[0] and values[2] == values[0]
    early = _catalog(later=False)
    assert fn(PointInTimeView(early, ITEM_AT + timedelta(days=400))) == values[0]


def test_seed_and_diffusion_selectors_differ_and_seed_has_no_hidden_channel():
    sd, ss = {}, {}
    z_diff = _value(diagnostics=sd)
    z_seed = _value({**PARAMS, "selector": "seed"}, diagnostics=ss)
    assert math.isfinite(z_diff) and math.isfinite(z_seed) and z_diff != z_seed
    assert ss["hidden_members"] == 0 and ss["member_size"] == ss["seed_size"]
    assert sd["member_size"] > sd["seed_size"]
    assert 0 <= sd["hidden_share"] <= 1
    assert sd["hidden_members"] == round(sd["hidden_share"] * sd["member_size"])
    assert ss["beyond_seed_members"] == 0 and ss["beyond_seed_share"] == 0
    assert sd["beyond_seed_members"] == sd["member_size"] - sd["seed_size"]  # every seed is a member here


def test_measure_reports_a_non_empty_hidden_channel():
    for q_mem, at_least in ((0.25, 1), (0.4, 10)):
        sink = {}
        z = _value({**PARAMS, "q_mem": q_mem}, diagnostics=sink)
        assert math.isfinite(z)
        assert sink["hidden_members"] >= at_least
        assert sink["hidden_members"] <= sink["beyond_seed_members"] < sink["member_size"]
        assert sink["hidden_share"] == pytest.approx(sink["hidden_members"] / sink["member_size"])
        assert sink["beyond_seed_share"] == pytest.approx(sink["beyond_seed_members"] / sink["member_size"])


def test_measure_records_its_diagnostics_and_does_not_depend_on_them():
    sink = {}
    z = _value(diagnostics=sink)
    assert z == _value()
    assert {
        "event_graph",
        "nodes",
        "node_unit",
        "seed_size",
        "member_size",
        "beyond_seed_members",
        "beyond_seed_share",
        "hidden_members",
        "hidden_share",
        "anchors_authored_at",
        "movement",
    } <= set(sink)
    json.dumps(sink, allow_nan=False)
    # chunk nodes (default): 40 entities x 2 old days x 3 chunks, and the item's 3 chunks
    assert sink["node_unit"] == "chunk" and sink["nodes"] == {"old": 240, "new": 3}
    mv = sink["movement"]
    assert mv["z"] == pytest.approx(z) and len(mv["delta_real"]) == 10 and mv["base_size"] == 192
    assert mv["new_size"] == 3 and mv["held_out_pool"] == 48
    assert sink["anchors_authored_at"] is None
    assert len(sink["event_graph"]["rule_hash"]) == 16


def test_measure_uses_only_the_vector_lookup():
    calls = []

    def lookup(ids):
        calls.append(len(ids))
        return np.array([_vec("x" + i) for i in ids])

    v = _value(vectors=lookup)
    assert calls and math.isfinite(v) and v != _value()


def test_measure_seed_param_changes_draws_deterministically():
    assert _value({**PARAMS, "seed": 3}) == _value({**PARAMS, "seed": 3}) != _value()


def test_measure_skips_when_new_documents_outnumber_the_held_out_pool():
    cat = _catalog(n_entities=40, old_days=(80,), new_extra=10)  # 40 old, pool 8, 11 new
    with pytest.warns(QuantLabWarning, match=r"\[movement_skipped\]"):
        assert math.isnan(_value(cat=cat))


def test_document_nodes_are_one_per_document():
    sink = {}
    z = _value({**PARAMS, "node_unit": "document"}, diagnostics=sink)
    assert math.isfinite(z) and z != _value()
    assert sink["node_unit"] == "document" and sink["nodes"] == {"old": 80, "new": 1}
    assert sink["movement"]["base_size"] == 64


def test_multi_document_new_set_at_the_item_clock():
    cat = _catalog(new_extra=2)  # three documents released at the item's clock
    sink = {}
    z = _value(cat=cat, diagnostics=sink)
    assert math.isfinite(z)
    assert sink["nodes"] == {"old": 240, "new": 9} and sink["movement"]["new_size"] == 9
    real, null = sink["movement"]["delta_real"], sink["movement"]["delta_null"]
    assert sum(r != n for r, n in zip(real, null)) == len(real)  # the new set moves every draw differently


def test_new_days_widens_the_new_set_and_stays_pinned():
    cat = _catalog(recent=[("E01", 95), ("E02", 97)])
    s0, s1 = {}, {}
    z0 = _value(cat=cat, diagnostics=s0)
    z1 = _value({**PARAMS, "new_days": 10}, cat=cat, diagnostics=s1)
    assert s0["nodes"] == {"old": 246, "new": 3}  # new_days 0: the two recent documents are old
    assert s1["nodes"] == {"old": 240, "new": 9}  # new_days 10: they are new, and no longer old
    assert math.isfinite(z0) and math.isfinite(z1) and z0 != z1
    fn = bind_measure(NAME, ITEM, {**PARAMS, "new_days": 10})
    later = _catalog(recent=[("E01", 95), ("E02", 97), ("E03", 103)])
    assert (
        fn(PointInTimeView(later, ITEM_AT + timedelta(days=300))) == fn(PointInTimeView(cat, ITEM_AT)) == z1
    )


def test_anchors_authored_after_the_item_draw_a_warning():
    sink = {}
    before = {**PARAMS, "anchors_authored_at": ITEM_AT - timedelta(days=1)}
    with warnings.catch_warnings():
        warnings.simplefilter("error", QuantLabWarning)
        z = _value(before, diagnostics=sink)
    assert sink["anchors_authored_at"] == (ITEM_AT - timedelta(days=1)).isoformat()
    after = {**PARAMS, "anchors_authored_at": ITEM_AT + timedelta(seconds=1)}
    with pytest.warns(QuantLabWarning, match=r"\[anchor_after_item\]"):
        assert _value(after) == z  # disclosed, not altered


def test_anchors_authored_at_must_be_an_aware_datetime():
    with pytest.raises(QuantLabError, match="naive_datetime"):
        _value({**PARAMS, "anchors_authored_at": datetime(2025, 1, 1)})
    with pytest.raises(QuantLabError, match="bad_params"):
        _value({**PARAMS, "anchors_authored_at": "2025-01-01"})


def test_min_base_skips_small_old_sets():
    with pytest.warns(QuantLabWarning, match=r"\[movement_skipped\].*min_base"):
        assert math.isnan(_value({**PARAMS, "min_base": 241}))
    assert _value({**PARAMS, "min_base": 240}) == _value()


def test_measure_degenerate_window_is_nan_with_warning():
    cat = _catalog(n_entities=1, old_days=(80,))
    with pytest.warns(QuantLabWarning, match="graph_degenerate"):
        assert math.isnan(_value(cat=cat))


@pytest.mark.parametrize(
    "extra",
    [
        {"selector": "community"},
        {"anchors_id": "missing"},
        {"anchors_id": 3},
        {"anchors": [[1.0] * DIM]},
        {"anchors": {"theme": [[1.0] * (DIM + 1)]}},
        {"anchors": {"theme": [[0.0] * DIM]}},
        {"anchors": {"theme": [[1.0, 2.0], [3.0]]}},
        {"anchors": {"theme": []}},
        {"anchors": {"theme": [[float("nan")] * DIM]}},
        {"anchors": {"theme": [[1.0] * DIM, [-1.0] * DIM]}},  # zero centroid
        {"q_seed": 0},
        {"q_mem": 1.5},
        {"alpha": -0.1},
        {"T": -1},
        {"B": 1},
        {"frac": 1.0},
        {"node_unit": "sentence"},
        {"new_days": -1},
        {"new_days": 45},
        {"min_base": -1},
        {"seed": "x"},
        {"k": 0},
        {"window_days": 0},
        {"scope": "planet"},
        {"rule": {"rule": "quantile", "q": 2.0}},
        {"unknown_param": 1},
    ],
)
def test_bad_params_are_refused(extra):
    with pytest.raises(QuantLabError, match="bad_params"):
        _value({**PARAMS, **extra})


@pytest.mark.parametrize("drop", ["anchors", "anchors_id", "window_days"])
def test_missing_params(drop):
    with pytest.raises(QuantLabError, match="missing_param"):
        _value({k: v for k, v in PARAMS.items() if k != drop})


def test_q_seed_above_q_mem_is_refused():
    with pytest.raises(QuantLabError, match="bad_params"):
        _value({**PARAMS, "q_seed": 0.5, "q_mem": 0.25})
