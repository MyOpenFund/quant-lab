"""Measure registry and novelty baselines."""

import hashlib
import math
import re
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from fixtures import T0, fixture
from quant_lab.data.records import Document, EntityRef, Event, KnownAt
from quant_lab.encode.cards import EncoderCard
from quant_lab.encode.store import EmbeddingSet
from quant_lab.errors import LookAheadError, QuantLabError
from quant_lab.measures import base
from quant_lab.measures.base import (
    MeasureContext,
    MeasureInfo,
    bind_measure,
    compute,
    default_tokenizer,
    get_measure,
    list_measures,
    make_context,
    measure,
    record,
)
from quant_lab.pit.invariance import assert_truncation_invariant
from quant_lab.pit.view import PointInTimeView
from quant_lab.sources.files import FileDocuments, FileVectors, chunk_document
from quant_lab.sources.registry import Catalog

# internal document ids (a private section or lesson number) never belong in a public citation
INTERNAL_ID = re.compile(r"\bspec\b|§|\blesson\b", re.IGNORECASE)
DIM = 4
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
CAT_TEXT = Catalog(
    {
        "text": FileDocuments(fixture("docs_text.jsonl")),
        "vec": FileVectors(fixture("vectors_text/meta.json").parent),
    }
)
SOURCES = {"text_source": "text", "vector_source": "vec"}
ITEM = {"source": "text", "doc_id": "E1_report_4"}  # known 2025-06-26 15:00, before T0
NAMES = ("novelty.embedding", "novelty.terms", "novelty.tfidf")


def rng():
    return np.random.default_rng(1)


def measure_fn(name, item=ITEM, **params):
    """The measure for a fixed item, as a function of the view (what the invariance check runs)."""
    return bind_measure(name, item, {**SOURCES, "part": "text", **params})


# --- in-memory sources -------------------------------------------------------------------------


class MemText:
    licence = "test"

    def __init__(self, docs, name="text"):
        self.name = name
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

    def __init__(self, chunks, vector_of, name="vec"):
        self.name = name
        self.encoder = CARD
        rows = np.array([vector_of(c) for c in chunks], dtype=np.float64).reshape(len(chunks), DIM)
        self._set = EmbeddingSet(rows, [c.chunk_id for c in chunks], ["0" * 64] * len(chunks), CARD)

    def load(self):
        return self._set

    def fingerprint(self):
        return []


def doc(doc_id, text, day, entity="A", doc_type="report", known_days=0):
    released = datetime(2025, 1, 1, 12, tzinfo=UTC) + timedelta(days=day)
    parts = text if isinstance(text, dict) else {"text": text}
    return Document(
        doc_id,
        EntityRef("code", entity),
        doc_type,
        released,
        KnownAt(released + timedelta(days=known_days), "published", "test"),
        parts,
    )


def stable_seed(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def mem_catalog(docs, vector_of=None):
    text = MemText(docs)
    chunks = text.chunks()
    vector_of = vector_of or (lambda c: np.random.default_rng(stable_seed(c.chunk_id)).normal(size=DIM))
    return Catalog({"text": text, "vec": MemVectors(chunks, vector_of)})


AS_OF = datetime(2025, 12, 31, tzinfo=UTC)


def ctx_for(cat, item_id, as_of=AS_OF, **params):
    view = PointInTimeView(cat, as_of)
    return make_context(view, {"source": "text", "doc_id": item_id}, {**SOURCES, "part": "text", **params})


def ctx(vector_of):
    cat = mem_catalog([doc("A1", "one.\n\ntwo.", 0), doc("A2", "three.\n\nfour.", 30)], vector_of)
    return ctx_for(cat, "A2")


def same_vectors(chunk):
    return [1.0, 2.0, 0.5, -1.0] if chunk.index == 0 else [0.0, 1.0, 3.0, 1.0]


def ctx_texts(previous, current):
    return ctx_for(mem_catalog([doc("A1", previous, 0), doc("A2", current, 30)]), "A2")


# --- the brief's tests -------------------------------------------------------------------------


def test_embedding_novelty_identical_docs_is_zero():
    assert compute("novelty.embedding", ctx(same_vectors)) == pytest.approx(0.0, abs=1e-9)


def test_terms_novelty_disjoint_vocab_is_one():
    assert compute("novelty.terms", ctx_texts("alpha beta", "gamma delta")) == pytest.approx(1.0)


def test_full_sample_tfidf_fails_truncation_invariance():
    with pytest.raises(AssertionError):
        assert_truncation_invariant(
            measure_fn("novelty.tfidf", fit_scope="full_sample"), CAT_TEXT, T0, rng=rng()
        )
    assert_truncation_invariant(
        measure_fn("novelty.tfidf", fit_scope="point_in_time"), CAT_TEXT, T0, rng=rng()
    )


def test_every_registered_measure_declares_algebra_and_stability():
    assert all(m.info.algebra and m.info.stability for m in list_measures())


# --- registry ----------------------------------------------------------------------------------


def test_registered_baselines_and_their_info():
    infos = {m.info.name: m.info for m in list_measures()}
    assert set(NAMES) <= set(infos)
    assert infos["novelty.embedding"].encoder_based is True
    assert infos["novelty.terms"].encoder_based is False
    assert infos["novelty.tfidf"].encoder_based is False
    assert all(infos[n].family == "baseline" for n in NAMES)
    assert "full_sample" in infos["novelty.tfidf"].stability
    assert "look-ahead" in infos["novelty.tfidf"].stability
    assert get_measure("novelty.terms").info is infos["novelty.terms"]


def test_references_are_public_citations():
    for m in list_measures():
        assert not any(INTERNAL_ID.search(r) for r in m.info.references)


@pytest.mark.parametrize("value", [None, "0.5", True, [0.1]])
def test_compute_refuses_a_non_number(monkeypatch, value):
    monkeypatch.setattr(base, "_REGISTRY", dict(base._REGISTRY))

    @measure(MeasureInfo("test.bad_value", "custom", "a", "s", (), None, False))
    class BadValue:
        def compute(self, ctx):
            return value

    with pytest.raises(QuantLabError, match=r"^\[bad_measure_value\]"):
        compute("test.bad_value", None)


def test_compute_accepts_numpy_floats_and_nan(monkeypatch):
    monkeypatch.setattr(base, "_REGISTRY", dict(base._REGISTRY))

    @measure(MeasureInfo("test.np_value", "custom", "a", "s", (), None, False))
    class NpValue:
        def compute(self, ctx):
            return np.float32("nan")

    out = compute("test.np_value", None)
    assert type(out) is float and math.isnan(out)


def test_unknown_measure_is_refused():
    with pytest.raises(QuantLabError, match=r"^\[unknown_measure\]"):
        get_measure("novelty.nope")


def test_duplicate_measure_is_refused(monkeypatch):
    monkeypatch.setattr(base, "_REGISTRY", dict(base._REGISTRY))
    info = MeasureInfo("test.dummy", "custom", "x", "y", (), None, False)

    @measure(info)
    class Dummy:
        def compute(self, ctx):
            return 1.0

    assert get_measure("test.dummy").compute(None) == 1.0
    with pytest.raises(QuantLabError, match=r"^\[duplicate_measure\]"):

        @measure(MeasureInfo("test.dummy", "custom", "x", "y", (), None, False))
        class Again:
            def compute(self, ctx):
                return 2.0


@pytest.mark.parametrize(
    "kw",
    [
        {"family": "other"},
        {"algebra": ""},
        {"stability": " "},
        {"name": ""},
    ],
)
def test_bad_measure_info_is_refused(kw):
    fields = {
        "name": "test.x",
        "family": "custom",
        "algebra": "a",
        "stability": "s",
        "references": (),
        "requires_baseline": None,
        "encoder_based": False,
    }
    with pytest.raises(QuantLabError, match=r"^\[bad_measure_info\]"):
        MeasureInfo(**{**fields, **kw})


def test_measure_class_needs_compute(monkeypatch):
    monkeypatch.setattr(base, "_REGISTRY", dict(base._REGISTRY))
    with pytest.raises(QuantLabError, match=r"^\[bad_measure\]"):

        @measure(MeasureInfo("test.nocompute", "custom", "a", "s", (), None, False))
        class NoCompute:
            pass


# --- values ------------------------------------------------------------------------------------


def test_embedding_novelty_matches_a_hand_computation():
    view = PointInTimeView(CAT_TEXT, T0)
    got = compute("novelty.embedding", make_context(view, ITEM, {**SOURCES, "part": "text"}))
    es = CAT_TEXT.get("vec").load()
    index = {c: i for i, c in enumerate(es.chunk_ids)}
    src = CAT_TEXT.get("text")

    def mean_unit(doc_id):
        rows = np.array([es.vectors[index[c.chunk_id]] for c in src.chunks([doc_id])], dtype=np.float64)
        rows /= np.linalg.norm(rows, axis=1, keepdims=True)
        return rows.mean(axis=0)

    a, b = mean_unit("E1_report_4"), mean_unit("E1_report_3")
    expected = 1.0 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    assert got == pytest.approx(expected, abs=1e-6)
    assert 0.0 < got < 2.0


def test_terms_novelty_partial_overlap_value():
    got = compute("novelty.terms", ctx_texts("a b", "a a b"))
    assert got == pytest.approx(1.0 - 3.0 / (math.sqrt(5.0) * math.sqrt(2.0)))


@pytest.mark.parametrize("name", NAMES)
def test_identical_documents_give_zero(name):
    text = "growth rates demand.\n\nsupply outlook risk."
    cat = mem_catalog(
        [doc("A1", text, 0), doc("A2", text, 30), doc("B1", "other words here.", 10, "B")], same_vectors
    )
    assert compute(name, ctx_for(cat, "A2")) == pytest.approx(0.0, abs=1e-9)


def test_tfidf_point_in_time_value():
    # Corpus visible at as_of: A1, A2, B1 (all "report"). Smooth IDF: ln((1+N)/(1+df)) + 1.
    cat = mem_catalog(
        [doc("A1", "x y", 0), doc("A2", "x z", 30), doc("B1", "x", 10, "B"), doc("C1", "y y", 90, "C")]
    )
    got = compute("novelty.tfidf", ctx_for(cat, "A2", as_of=datetime(2025, 3, 1, tzinfo=UTC)))
    idf = {t: math.log(4 / (1 + df)) + 1 for t, df in {"x": 3, "y": 1, "z": 1}.items()}
    a = np.array([idf["x"], idf["y"], 0.0])  # A1
    b = np.array([idf["x"], 0.0, idf["z"]])  # A2
    assert got == pytest.approx(1.0 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_tfidf_idf_doc_type_all_uses_every_visible_document():
    docs = [doc("A1", "x y", 0), doc("A2", "x z", 30), doc("N1", "x x x", 5, "B", doc_type="note")]
    cat = mem_catalog(docs)
    same = compute("novelty.tfidf", ctx_for(cat, "A2"))
    every = compute("novelty.tfidf", ctx_for(cat, "A2", idf_doc_type="all"))
    assert same != pytest.approx(every)


# --- NaN, never raise, never 0 -----------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_no_reference_is_nan(name):
    view = PointInTimeView(CAT_TEXT, T0)
    item = {"source": "text", "doc_id": "E1_report_0"}  # the entity's first report
    assert math.isnan(compute(name, make_context(view, item, {**SOURCES, "part": "text"})))


@pytest.mark.parametrize("name", NAMES)
def test_part_with_no_chunks_is_nan(name):
    view = PointInTimeView(CAT_TEXT, T0)
    assert math.isnan(compute(name, make_context(view, ITEM, {**SOURCES, "part": "summary"})))


@pytest.mark.parametrize("name", NAMES)
def test_reference_without_the_part_is_nan(name):
    cat = mem_catalog([doc("A1", {"body": "a b."}, 0), doc("A2", {"summary": "c.", "body": "a b."}, 30)])
    assert math.isnan(compute(name, ctx_for(cat, "A2", part="summary")))
    assert not math.isnan(compute(name, ctx_for(cat, "A2", part="body")))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("part", [1, ["text"], b"text"])
def test_non_string_part_is_refused(name, part):
    view = PointInTimeView(CAT_TEXT, T0)
    with pytest.raises(QuantLabError, match=r"^\[bad_params\]"):
        compute(name, make_context(view, ITEM, {**SOURCES, "part": part}))


def test_part_none_uses_every_part():
    cat = mem_catalog([doc("A1", {"s": "a.", "b": "b."}, 0), doc("A2", {"s": "a.", "b": "c."}, 30)])
    assert compute("novelty.terms", ctx_for(cat, "A2", part=None)) == pytest.approx(0.5)


def test_empty_token_lists_are_nan():
    assert math.isnan(compute("novelty.terms", ctx_texts("...", "a b")))


# --- references --------------------------------------------------------------------------------


def test_previous_event_picks_latest_same_entity_same_type_before_the_item():
    docs = [
        doc("A1", "a", 0),
        doc("A2", "b", 20),
        doc("N1", "c", 25, doc_type="note"),
        doc("B1", "d", 28, entity="B"),
        doc("A3", "b", 30),
        doc("A4", "z", 40),
    ]
    cat = mem_catalog(docs)
    # A2 ("b") is the reference of A3 ("b"): novelty 0. A note, another entity or a later doc would not be.
    assert compute("novelty.terms", ctx_for(cat, "A3")) == pytest.approx(0.0)


def test_previous_event_uses_the_view_clock():
    # A2 is released before A3 but known only after it: under known_at it is not "before" A3.
    docs = [doc("A1", "a", 0), doc("A2", "b", 20, known_days=15), doc("A3", "b", 30)]
    cat = mem_catalog(docs)
    assert compute("novelty.terms", ctx_for(cat, "A3")) == pytest.approx(1.0)  # reference A1


def test_gap_reference_window_is_inclusive_and_picks_the_most_recent():
    docs = [doc("A0", "a", 0), doc("A1", "b", 10), doc("A2", "c", 20), doc("A3", "c", 30)]
    cat = mem_catalog(docs)

    def terms(lo, hi):
        return compute("novelty.terms", ctx_for(cat, "A3", reference={"same_entity_gap_days": [lo, hi]}))

    assert terms(10, 30) == pytest.approx(0.0)  # A2 at exactly 10 days
    assert terms(11, 30) == pytest.approx(1.0)  # A1 at 20 days ("b")
    assert terms(20, 20) == pytest.approx(1.0)  # A1 only
    assert math.isnan(terms(31, 400))


def test_late_known_reference_is_never_used():
    """late_E1_report is released before the item (2025-06-20) but known only on 2025-07-10."""
    params = {"reference": {"same_entity_gap_days": [0, 400]}}
    for name in NAMES:
        fn = measure_fn(name, **params)
        at_t0 = fn(PointInTimeView(CAT_TEXT, T0))
        assert at_t0 == fn(PointInTimeView(CAT_TEXT.truncated(T0), T0))
        assert not math.isnan(at_t0)
        # Still not used once it is visible: it was known after the item (the item's clock bounds it).
        later = datetime(2025, 7, 20, tzinfo=UTC)
        assert fn(PointInTimeView(CAT_TEXT, later)) == at_t0


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("reference", ["previous_event", {"same_entity_gap_days": [0, 400]}])
def test_value_does_not_depend_on_as_of_beyond_the_item(name, reference):
    fn = measure_fn(name, reference=reference)
    values = [
        fn(PointInTimeView(CAT_TEXT, t))
        for t in (T0, datetime(2025, 7, 20, tzinfo=UTC), datetime(2026, 6, 1, tzinfo=UTC))
    ]
    assert not math.isnan(values[0])
    assert values[1] == values[0] and values[2] == values[0]


def test_tfidf_full_sample_still_depends_on_the_future():
    fn = measure_fn("novelty.tfidf", fit_scope="full_sample")
    assert fn(PointInTimeView(CAT_TEXT, T0)) != fn(PointInTimeView(CAT_TEXT.truncated(T0), T0))


def test_tfidf_idf_corpus_stops_at_the_item_clock():
    early = [doc("A1", "x y", 0), doc("A2", "x z", 30), doc("B1", "x", 10, "B")]
    later = [*early, doc("C1", "z z w", 40, "C"), doc("C2", "y", 50, "C")]
    at = datetime(2025, 12, 31, tzinfo=UTC)
    v_early = compute("novelty.tfidf", ctx_for(mem_catalog(early), "A2", as_of=at))
    v_later = compute("novelty.tfidf", ctx_for(mem_catalog(later), "A2", as_of=at))
    assert v_early == v_later


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("reference", ["previous_event", {"same_entity_gap_days": [30, 200]}])
def test_point_in_time_measures_are_truncation_invariant(name, reference):
    assert_truncation_invariant(measure_fn(name, reference=reference), CAT_TEXT, T0, rng=rng())


@pytest.mark.parametrize(
    "params, code",
    [
        ({"reference": "next_event"}, "bad_params"),
        ({"reference": {"same_entity_gap_days": [10]}}, "bad_params"),
        ({"reference": {"same_entity_gap_days": [-1, 3]}}, "bad_params"),
        ({"reference": {"same_entity_gap_days": [5, 3]}}, "bad_params"),
        ({"reference": {"gap": [1, 3]}}, "bad_params"),
        ({"fit_scope": "everything"}, "bad_params"),
        ({"idf_doc_type": "some"}, "bad_params"),
        ({"unknown_param": 1}, "bad_params"),
    ],
)
def test_bad_params_are_refused(params, code):
    name = "novelty.tfidf"
    with pytest.raises(QuantLabError, match=rf"^\[{code}\]"):
        compute(name, ctx_for(mem_catalog([doc("A1", "a", 0), doc("A2", "b", 1)]), "A2", **params))


def test_fit_scope_is_only_for_tfidf():
    with pytest.raises(QuantLabError, match=r"^\[bad_params\]"):
        compute(
            "novelty.terms",
            ctx_for(mem_catalog([doc("A1", "a", 0), doc("A2", "b", 1)]), "A2", fit_scope="full_sample"),
        )


# --- items -------------------------------------------------------------------------------------


def test_event_item_uses_its_document():
    view = PointInTimeView(CAT_TEXT, T0)
    ev = Event("filing", "ev1", EntityRef("code", "E1"), T0, ("E1_report_4",))
    by_event = compute("novelty.terms", make_context(view, ev, {**SOURCES, "part": "text"}))
    by_dict = compute("novelty.terms", make_context(view, ITEM, {**SOURCES, "part": "text"}))
    assert by_event == by_dict


def test_event_with_several_documents_is_ambiguous():
    view = PointInTimeView(CAT_TEXT, T0)
    ev = Event("filing", "ev1", EntityRef("code", "E1"), T0, ("E1_report_4", "E1_report_3"))
    with pytest.raises(QuantLabError, match=r"^\[ambiguous_item\]"):
        compute("novelty.terms", make_context(view, ev, {**SOURCES, "part": "text"}))


def test_event_without_document_is_refused():
    view = PointInTimeView(CAT_TEXT, T0)
    ev = Event("filing", "ev1", EntityRef("code", "E1"), T0, ())
    with pytest.raises(QuantLabError, match=r"^\[no_item_document\]"):
        compute("novelty.terms", make_context(view, ev, {**SOURCES, "part": "text"}))


@pytest.mark.parametrize(
    "item, params, code",
    [
        ({"doc_id": "E1_report_4", "source": "other"}, SOURCES, "bad_item"),
        ({"source": "text"}, SOURCES, "bad_item"),
        ("E1_report_4", SOURCES, "bad_item"),
        ({"doc_id": "E1_report_4"}, {"vector_source": "vec"}, "missing_param"),
    ],
)
def test_bad_items_are_refused(item, params, code):
    view = PointInTimeView(CAT_TEXT, T0)
    with pytest.raises(QuantLabError, match=rf"^\[{code}\]"):
        compute("novelty.terms", make_context(view, item, {**params, "part": "text"}))


def test_dict_item_without_source_uses_text_source_param():
    view = PointInTimeView(CAT_TEXT, T0)
    a = compute("novelty.terms", make_context(view, {"doc_id": "E1_report_4"}, {**SOURCES, "part": "text"}))
    assert a == compute("novelty.terms", make_context(view, ITEM, {**SOURCES, "part": "text"}))


def test_item_not_yet_known_is_a_lookahead_error():
    view = PointInTimeView(CAT_TEXT, T0)
    item = {"source": "text", "doc_id": "E1_report_5"}
    with pytest.raises(LookAheadError):
        compute("novelty.terms", make_context(view, item, {**SOURCES, "part": "text"}))


# --- substitutable lookups ---------------------------------------------------------------------


def test_default_vector_lookup_goes_through_the_view():
    view = PointInTimeView(CAT_TEXT, T0)
    compute("novelty.embedding", make_context(view, ITEM, {**SOURCES, "part": "text"}))
    assert [r.method for r in view.access_log].count("vectors") >= 1


def test_default_vector_lookup_refuses_unserved_chunks():
    view = PointInTimeView(CAT_TEXT, T0)
    c = make_context(view, ITEM, {**SOURCES, "part": "text"})
    hidden = CAT_TEXT.get("text").chunks(["E1_report_5"])[0].chunk_id
    with pytest.raises(LookAheadError, match=r"^\[unserved_chunk\]"):
        c.vectors([hidden])


def test_vector_lookup_without_vector_source_is_refused_when_used():
    view = PointInTimeView(CAT_TEXT, T0)
    c = make_context(view, ITEM, {"text_source": "text", "part": "text"})
    assert compute("novelty.terms", c) == compute(
        "novelty.terms", make_context(view, ITEM, {**SOURCES, "part": "text"})
    )
    with pytest.raises(QuantLabError, match=r"^\[missing_param\]"):
        compute("novelty.embedding", c)


def test_vectors_are_substitutable():
    view = PointInTimeView(CAT_TEXT, T0)
    seen = []

    def constant(ids):
        seen.extend(ids)
        return np.ones((len(ids), 8), dtype=np.float32)

    c = make_context(view, ITEM, {**SOURCES, "part": "text"}, vectors=constant)
    assert compute("novelty.embedding", c) == pytest.approx(0.0, abs=1e-9)
    assert seen and "vectors" not in [r.method for r in view.access_log]


def test_tokens_are_substitutable():
    view = PointInTimeView(CAT_TEXT, T0)
    seen = []

    def tokens(text, chunk_id):
        seen.append(chunk_id)
        return ["same"]

    c = make_context(view, ITEM, {**SOURCES, "part": "text"}, tokens=tokens)
    assert compute("novelty.terms", c) == pytest.approx(0.0)
    assert compute("novelty.tfidf", c) == pytest.approx(0.0)
    assert seen and all(isinstance(cid, str) and cid for cid in seen)  # measures pass the chunk id


def test_context_is_a_plain_record():
    view = PointInTimeView(CAT_TEXT, T0)
    c = make_context(view, ITEM, {**SOURCES})
    assert isinstance(c, MeasureContext) and c.view is view and c.item == ITEM
    assert c.tokens is default_tokenizer


def test_default_tokenizer():
    assert default_tokenizer("Growth, été 2025! Re-rating_x") == [
        "growth",
        "été",
        "2025",
        "re",
        "rating",
        "x",
    ]
    assert default_tokenizer("") == []


# --- diagnostics sink ----------------------------------------------------------------------------


def test_record_is_a_no_op_without_a_sink():
    c = ctx(same_vectors)
    assert c.diagnostics is None
    record(c, "anything", object())  # not even checked: there is nowhere to write it


def test_record_writes_json_safe_values_and_refuses_others():
    sink = {}
    c = make_context(ctx(same_vectors).view, {"source": "text", "doc_id": "A2"}, SOURCES, diagnostics=sink)
    summary = {"n": 3, "share": 0.5, "hash": "ab", "flag": True, "none": None, "xs": [1, 2]}
    record(c, "summary", summary)
    record(c, "n", 1)
    record(c, "n", 2)
    assert sink == {"summary": summary, "n": 2}
    for key, value in [("x", float("nan")), ("x", np.int64(3)), ("x", object()), ("", 1), (3, 1)]:
        with pytest.raises(QuantLabError, match=r"^\[bad_diagnostic\]"):
            record(c, key, value)


@pytest.mark.parametrize("name", NAMES)
def test_baselines_give_the_same_value_with_and_without_a_sink(name):
    sink = {}
    fn_plain = bind_measure(name, ITEM, {**SOURCES, "part": "text"})
    fn_sink = bind_measure(name, ITEM, {**SOURCES, "part": "text"}, diagnostics=sink)
    view = PointInTimeView(CAT_TEXT, T0)
    assert fn_sink(view) == fn_plain(view)
