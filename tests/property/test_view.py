"""PointInTimeView and the truncation-invariance helper."""

from __future__ import annotations

import pickle
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fixtures import T0, fixture
from quant_lab.data.records import Document, EntityRef, KnownAt
from quant_lab.data.series import SeriesFrame
from quant_lab.encode.cards import EncoderCard
from quant_lab.encode.store import EmbeddingSet
from quant_lab.errors import LookAheadError, QuantLabError
from quant_lab.pit.invariance import assert_truncation_invariant, results_equal
from quant_lab.pit.view import AccessRecord, PointInTimeView
from quant_lab.sources.base import SnapshotInput, event_known_at
from quant_lab.sources.files import FileDocuments, FileEvents, FileSeries, FileVectors
from quant_lab.sources.registry import Catalog

SK = {"catalogue": "universe definition"}


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def _catalog() -> Catalog:
    docs = FileDocuments(fixture("docs.jsonl"))
    return Catalog(
        {
            "d": docs,
            "m": FileSeries(fixture("mixed.parquet"), system_knowledge=SK),
            "e": FileEvents(fixture("events.jsonl")),
            "de": FileEvents(None, from_documents=docs),
            "v": FileVectors(fixture("vectors/meta.json").parent),
        }
    )


CAT = _catalog()
cat_mixed = CAT


class LeakyDocuments:
    """A text source that ignores any as_of: it serves one document known after T0."""

    name = "leaky"
    licence = "MIT"

    def __init__(self) -> None:
        def doc(i: int, when: datetime) -> Document:
            return Document(
                f"x{i}", EntityRef("code", "E1"), "note", when, KnownAt(when, "published", "stamped")
            )

        self._docs = [doc(0, T0 - timedelta(days=1)), doc(1, T0 + timedelta(days=1))]

    def documents(self) -> list[Document]:
        return list(self._docs)

    def chunks(self, doc_ids=None):
        return []

    def fingerprint(self) -> list[SnapshotInput]:
        return [SnapshotInput("leaky", "0" * 64, len(self._docs), None)]


class MemoryVectors:
    """An in-memory vector source with a chosen encoder card."""

    def __init__(self, card: EncoderCard, chunk_ids: list[str]) -> None:
        self.name = "mem"
        self.licence = "MIT"
        self.encoder = card
        vecs = np.arange(len(chunk_ids) * card.dim, dtype=np.float64).reshape(len(chunk_ids), card.dim)
        self._set = EmbeddingSet(vecs, chunk_ids, ["0" * 64] * len(chunk_ids), card)

    def load(self) -> EmbeddingSet:
        return self._set

    def fingerprint(self) -> list[SnapshotInput]:
        return [SnapshotInput("mem", "0" * 64, len(self._set.chunk_ids), None)]


def _card(cutoff: date) -> EncoderCard:
    return EncoderCard(
        model_id="test/encoder",
        revision="r1",
        dim=4,
        release_date=max(cutoff, date(2024, 1, 1)),
        release_source="test",
        training_cutoff=cutoff,
        cutoff_source="test",
        licence="MIT",
    )


ids = ["c0", "c1"]


def cat_with_encoder(cutoff: date) -> Catalog:
    return Catalog({"v": MemoryVectors(_card(cutoff), ids)})


def full_sample_mean_of_all_rows(view: PointInTimeView) -> float:
    """Cheats: reads the raw catalog behind the view and averages every row, future ones included."""
    return float(view._catalog.get("m").series("level").df["value"].mean())


# --- brief tests ---------------------------------------------------------------------------------


def test_view_refilters_a_leaking_source():
    view = PointInTimeView(Catalog({"d": LeakyDocuments()}), as_of=T0)  # source ignores as_of
    assert all(d.known_at.at <= T0 for d in view.documents("d"))
    assert len(view.documents("d")) == 1


def test_strict_encoder_refuses_vectors_after_cutoff():
    with pytest.raises(LookAheadError):
        PointInTimeView(
            cat_with_encoder(cutoff=date(2023, 7, 1)), as_of=utc(2020, 1, 1), strict_encoder=True
        ).vectors("v", ids)


def test_system_knowledge_read_latest_and_disclosed():
    v = PointInTimeView(cat_mixed, as_of=utc(2015, 1, 1))
    v.series("m", "catalogue")
    assert v.ex_post_metadata == ["m:catalogue"]


@settings(deadline=None)
@given(st.integers(0, 50))
def test_truncation_invariance_holds_for_a_pure_function(seed):
    assert_truncation_invariant(lambda v: len(v.documents("d")), CAT, T0, rng=np.random.default_rng(seed))


def test_truncation_invariance_catches_full_sample_fit():
    with pytest.raises(AssertionError):
        assert_truncation_invariant(full_sample_mean_of_all_rows, CAT, T0, rng=np.random.default_rng(0))


# --- construction --------------------------------------------------------------------------------


def test_naive_as_of_refused():
    with pytest.raises(QuantLabError, match=r"^\[naive_datetime\]"):
        PointInTimeView(CAT, as_of=datetime(2025, 6, 30))


def test_as_of_converted_to_utc():
    from zoneinfo import ZoneInfo

    v = PointInTimeView(CAT, as_of=datetime(2025, 6, 30, 16, 0, tzinfo=ZoneInfo("America/New_York")))
    assert v.as_of == T0 and v.as_of.tzinfo is UTC


def test_bad_basis_refused():
    with pytest.raises(QuantLabError, match=r"^\[bad_basis\]"):
        PointInTimeView(CAT, as_of=T0, basis="event_time")


def test_wrong_source_kind_refused():
    v = PointInTimeView(CAT, as_of=T0)
    with pytest.raises(QuantLabError, match=r"^\[wrong_source_kind\]"):
        v.documents("m")
    with pytest.raises(QuantLabError, match=r"^\[wrong_source_kind\]"):
        v.series("d", "level")
    with pytest.raises(QuantLabError, match=r"^\[wrong_source_kind\]"):
        v.vectors("d", [])
    with pytest.raises(QuantLabError, match=r"^\[unknown_source\]"):
        v.events("nope", "meeting")


# --- documents and chunks ------------------------------------------------------------------------


def test_documents_filtered_on_known_at_and_doc_type():
    v = PointInTimeView(CAT, as_of=T0)
    all_docs = CAT.get("d").documents()
    got = v.documents("d")
    assert [d.doc_id for d in got] == [d.doc_id for d in all_docs if d.known_at.at <= T0]
    assert 0 < len(got) < len(all_docs)
    notes = v.documents("d", doc_type="note")
    assert notes and all(d.doc_type == "note" for d in notes)
    assert v.documents("d", doc_type="no_such_type") == []


def _between_clocks():
    """A document whose released_at <= as_of < known_at, and that as_of."""
    for d in CAT.get("d").documents():
        if d.known_at.at > d.released_at:
            return d, d.released_at + (d.known_at.at - d.released_at) / 2
    raise AssertionError("fixture has no document with released_at < known_at")


def test_released_at_basis_shows_released_but_not_yet_known_documents():
    doc, as_of = _between_clocks()
    assert doc.doc_id not in {d.doc_id for d in PointInTimeView(CAT, as_of=as_of).documents("d")}
    v = PointInTimeView(CAT, as_of=as_of, basis="released_at")
    assert doc.doc_id in {d.doc_id for d in v.documents("d")}
    assert v.chunks("d", [doc.doc_id])  # chunks follow the document under the same basis
    assert v.access_log[0].max_known_at <= as_of  # the clock used is released_at


def test_chunks_follow_document_visibility():
    v = PointInTimeView(CAT, as_of=T0)
    seen = [d.doc_id for d in v.documents("d")]
    chunks = v.chunks("d", seen)
    assert chunks and {c.doc_id for c in chunks} == set(seen)
    late = next(d.doc_id for d in CAT.get("d").documents() if d.known_at.at > T0)
    with pytest.raises(LookAheadError, match=r"^\[lookahead\]"):
        v.chunks("d", [seen[0], late])
    with pytest.raises(LookAheadError, match=r"^\[lookahead\]"):
        v.chunks("d", ["never_existed"])  # unknown and not-yet-known read the same: no leak
    with pytest.raises(QuantLabError, match=r"^\[bad_args\]"):
        v.chunks("d", seen[0])


def test_chunks_drop_rows_a_source_adds_for_other_documents():
    class Chatty:
        name, licence = "chatty", "MIT"

        def __init__(self):
            self.inner = CAT.get("d")

        def documents(self):
            return self.inner.documents()

        def chunks(self, doc_ids=None):
            return self.inner.chunks()  # ignores doc_ids, returns every chunk

        def fingerprint(self):
            return self.inner.fingerprint()

    v = PointInTimeView(Catalog({"d": Chatty()}), as_of=T0)
    first = v.documents("d")[0].doc_id
    assert {c.doc_id for c in v.chunks("d", [first])} == {first}


class TwoVersions:
    """A text source holding two documents under one id: one known before T0, a revision after."""

    name, licence = "two", "MIT"

    def __init__(self) -> None:
        def doc(when: datetime, text: str) -> Document:
            return Document(
                "X",
                EntityRef("code", "E1"),
                "note",
                when,
                KnownAt(when, "published", "stamped"),
                {"text": text},
            )

        self._docs = [doc(T0 - timedelta(days=1), "old words"), doc(T0 + timedelta(days=1), "future words")]

    def documents(self):
        return list(self._docs)

    def chunks(self, doc_ids=None):
        from quant_lab.sources.files import chunk_document

        return [c for d in self._docs if doc_ids is None or d.doc_id in doc_ids for c in chunk_document(d)]

    def fingerprint(self):
        return [SnapshotInput("two", "0" * 64, 2, None)]


def test_a_hidden_revision_under_a_visible_id_is_never_served():
    future = [c.chunk_id for c in TwoVersions().chunks() if "future" in c.text]
    es_card = _card(date(2020, 1, 1))
    cat = Catalog(
        {"d": TwoVersions(), "v": MemoryVectors(es_card, [c.chunk_id for c in TwoVersions().chunks()])}
    )
    v = PointInTimeView(cat, as_of=T0)
    with pytest.raises(QuantLabError, match=r"^\[duplicate_doc_id\]"):
        v.chunks("d", ["X"])
    with pytest.raises(QuantLabError, match=r"^\[duplicate_doc_id\]"):
        v.documents("d")
    with pytest.raises(LookAheadError, match=r"^\[unserved_chunk\]"):
        v.vectors("v", future)


# --- series ----------------------------------------------------------------------------------------


EARLY = CAT.get("m").series("level").df["known_at"].min().to_pydatetime() - timedelta(days=1)


def test_empty_observation_table_on_every_variant():
    v = PointInTimeView(CAT.truncated(EARLY), EARLY)
    f = v.series("m", "level")
    assert isinstance(f, SeriesFrame) and f.df.empty and v.access_log[-1].n_items == 0
    assert PointInTimeView(CAT, EARLY).series("m", "level").df.empty
    for seed in (0, 1):
        assert_truncation_invariant(
            lambda w: w.series("m", "level"), CAT, EARLY, rng=np.random.default_rng(seed)
        )


def test_unknown_series_reads_like_a_future_only_one():
    v = PointInTimeView(CAT, EARLY)
    assert results_equal(v.series("m", "no_such_series"), v.series("m", "level"))
    assert v.access_log[0] == AccessRecord("series", ("m", "no_such_series"), 0, None)
    assert_truncation_invariant(
        lambda w: (w.series("m", "no_such_series"), w.series("m", "level")),
        CAT,
        EARLY,
        rng=np.random.default_rng(0),
    )


def test_observation_series_keep_versions_known_at_as_of():
    v = PointInTimeView(CAT, as_of=T0)
    f = v.series("m", "level")
    full = CAT.get("m").series("level").df
    assert isinstance(f, SeriesFrame)
    assert len(f.df) == int((full["known_at"] <= pd.Timestamp(T0)).sum()) and len(f.df) < len(full)
    assert (f.df["known_at"] <= pd.Timestamp(T0)).all()
    assert len(f.asof(T0).df) <= len(f.df)
    assert v.ex_post_metadata == []


def test_system_knowledge_returned_whole_and_disclosed_once_in_first_access_order():
    other = FileSeries(fixture("catalogue.parquet"), system_knowledge=SK)
    v = PointInTimeView(Catalog({"m": CAT.get("m"), "k": other}), as_of=utc(2015, 1, 1))
    f = v.series("k", "catalogue")
    assert len(f.df) == len(other.series("catalogue").df)  # not filtered: read latest
    v.series("m", "catalogue")
    v.series("k", "catalogue")
    v.series("m", "level")
    assert v.ex_post_metadata == ["k:catalogue", "m:catalogue"]


# --- events ----------------------------------------------------------------------------------------


def test_events_filtered_on_event_known_at():
    v = PointInTimeView(CAT, as_of=T0)
    ev = v.events("e", "meeting")
    assert ev and all(event_known_at(e) <= T0 for e in ev)
    assert len(ev) < len(CAT.get("e").events("meeting"))
    derived = v.events("de", "report")
    expected = [e for e in CAT.get("de").events("report") if event_known_at(e) <= T0]
    assert derived == expected


def test_derived_event_hidden_until_its_document_is_known_even_on_released_basis():
    doc, as_of = _between_clocks()
    v = PointInTimeView(CAT, as_of=as_of, basis="released_at")
    assert doc.doc_id not in {e.event_id for e in v.events("de", doc.doc_type)}


def test_unknown_or_not_yet_visible_event_type_reads_empty():
    v = PointInTimeView(CAT, as_of=T0)
    assert v.events("e", "no_such_type") == []
    t = PointInTimeView(CAT.truncated(utc(2024, 1, 1)), as_of=utc(2024, 1, 1))
    assert t.events("e", "meeting") == []  # the truncated source raises unknown_event_type


# --- re-check --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda v: v.documents("d"),
        lambda v: v.series("m", "level"),
        lambda v: v.events("e", "meeting"),
    ],
    ids=["documents", "series", "events"],
)
def test_row_past_as_of_after_filtering_raises(monkeypatch, call):
    from quant_lab.pit._series_index import SeriesIndex

    monkeypatch.setattr(PointInTimeView, "_visible", lambda self, clocks: [True] * len(clocks))
    # series reads filter through the sorted index (phase 2): break that filter too
    monkeypatch.setattr(SeriesIndex, "visible", lambda self, as_of_ns: self.df.reset_index(drop=True))
    v = PointInTimeView(CAT, as_of=T0)
    with pytest.raises(LookAheadError, match=r"^\[lookahead\]"):
        call(v)
    assert v.access_log == []  # refused calls are not logged


def test_chunk_of_a_late_document_after_filtering_raises(monkeypatch):
    v = PointInTimeView(CAT, as_of=T0)
    late = next(d.doc_id for d in CAT.get("d").documents() if d.known_at.at > T0)
    monkeypatch.setattr(PointInTimeView, "_visible", lambda self, clocks: [True] * len(clocks))
    with pytest.raises(LookAheadError, match=r"^\[lookahead\]"):
        v.chunks("d", [late])


# --- vectors ---------------------------------------------------------------------------------------


def _served(v: PointInTimeView) -> list[str]:
    return [c.chunk_id for c in v.chunks("d", [d.doc_id for d in v.documents("d")])]


def test_vectors_only_for_served_chunks_in_requested_order():
    v = PointInTimeView(CAT, as_of=T0)
    es = CAT.get("v").load()
    unserved = next(
        c.chunk_id for c in CAT.get("d").chunks() if c.doc_id not in {d.doc_id for d in v.documents("d")}
    )
    with pytest.raises(LookAheadError, match=r"^\[unserved_chunk\]"):
        v.vectors("v", [unserved])
    served = _served(v)
    want = list(reversed(served[:3]))
    got = v.vectors("v", want)
    rows = [es.chunk_ids.index(c) for c in want]
    assert got.dtype == np.float32 and got.shape == (3, es.card.dim)
    np.testing.assert_array_equal(got, es.vectors[rows].astype(np.float32))
    assert v.vectors("v", []).shape == (0, es.card.dim)
    with pytest.raises(LookAheadError, match=r"^\[unserved_chunk\]"):
        v.vectors("v", [served[0], unserved])


def test_served_chunk_missing_from_vector_set_is_a_coded_error():
    mixed = FileDocuments(fixture("docs_mixed.jsonl"), exclusions=fixture("exclusions.yaml"))
    v = PointInTimeView(Catalog({"x": mixed, "v": CAT.get("v")}), as_of=utc(2030, 1, 1))
    served = [c.chunk_id for c in v.chunks("x", [d.doc_id for d in v.documents("x")])]
    with pytest.raises(QuantLabError, match=r"^\[unknown_chunk_id\]"):
        v.vectors("v", served[:1])


def test_strict_encoder_code_and_lenient_disclosure_once():
    cat = Catalog({"d": LeakyDocuments(), "v": MemoryVectors(_card(date(2023, 7, 1)), ids)})
    with pytest.raises(LookAheadError, match=r"^\[encoder_after_as_of\]"):
        PointInTimeView(cat, as_of=utc(2020, 1, 1), strict_encoder=True).vectors("v", [])
    v = PointInTimeView(cat, as_of=utc(2020, 1, 1))
    v.vectors("v", [])
    v.vectors("v", [])
    assert v.ex_post_metadata == ["v:encoder:test/encoder@2023-07-01"]
    after = PointInTimeView(cat, as_of=utc(2023, 7, 2), strict_encoder=True)
    assert after.vectors("v", []).shape == (0, 4) and after.ex_post_metadata == []


def test_encoder_cutoff_on_the_as_of_date_is_look_ahead():
    cat = Catalog({"v": MemoryVectors(_card(date(2023, 7, 1)), ids)})
    with pytest.raises(LookAheadError, match=r"^\[encoder_after_as_of\]"):
        PointInTimeView(cat, as_of=utc(2023, 7, 1), strict_encoder=True).vectors("v", [])
    v = PointInTimeView(cat, as_of=utc(2023, 7, 1))
    assert v.vectors("v", []).shape == (0, 4)
    assert v.ex_post_metadata == ["v:encoder:test/encoder@2023-07-01"]


# --- access log ------------------------------------------------------------------------------------


def test_access_log_one_record_per_successful_call():
    v = PointInTimeView(CAT, as_of=T0)
    docs = v.documents("d")
    served = v.chunks("d", [docs[0].doc_id])
    f = v.series("m", "level")
    ev = v.events("e", "meeting")
    v.vectors("v", [served[0].chunk_id])
    with pytest.raises(LookAheadError):
        v.vectors("v", ["nope"])
    log = v.access_log
    assert [r.method for r in log] == ["documents", "chunks", "series", "events", "vectors"]
    assert log[0] == AccessRecord("documents", ("d", None), len(docs), max(d.known_at.at for d in docs))
    assert log[1] == AccessRecord("chunks", ("d", (docs[0].doc_id,)), len(served), docs[0].known_at.at)
    assert log[2].n_items == len(f.df) and log[2].max_known_at == f.max_known_at()
    assert log[3].n_items == len(ev) and log[3].max_known_at == max(event_known_at(e) for e in ev)
    assert log[4] == AccessRecord("vectors", ("v", (served[0].chunk_id,)), 1, None)
    assert all(r.max_known_at is None or r.max_known_at <= T0 for r in log)
    v.access_log.clear()  # a copy: the view's own log is untouched
    assert len(v.access_log) == 5


def test_empty_result_logs_no_clock():
    v = PointInTimeView(CAT, as_of=utc(2000, 1, 1))
    assert v.documents("d") == []
    assert v.access_log == [AccessRecord("documents", ("d", None), 0, None)]


# --- truncation invariance -------------------------------------------------------------------------


def _pipeline(v: PointInTimeView) -> dict:
    docs = v.documents("d")
    chunks = v.chunks("d", [d.doc_id for d in docs])
    vecs = v.vectors("v", [c.chunk_id for c in chunks])
    level = v.series("m", "level").asof(v.as_of).df
    return {
        "n_docs": len(docs),
        "centroid": vecs.mean(axis=0),
        "level": level[["entity", "valid_date", "value"]]
        .sort_values(["entity", "valid_date"])
        .reset_index(drop=True),
        "events": [e.event_id for e in v.events("e", "meeting")]
        + [e.event_id for e in v.events("de", "note")],
        "nan": float("nan"),
    }


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_invariance_holds_for_a_full_pipeline(seed):
    assert_truncation_invariant(_pipeline, CAT, T0, rng=np.random.default_rng(seed))


def test_invariance_names_the_variant_that_differs():
    def peeks_at_rows(v):
        return len(v._catalog.get("m").series("level").df)

    with pytest.raises(AssertionError, match="truncated") as e:
        assert_truncation_invariant(peeks_at_rows, CAT, T0, rng=np.random.default_rng(0))
    assert "future" in str(e.value)

    def counts_future_docs_only(v):
        return len(v._catalog.get("d").documents())

    with pytest.raises(AssertionError, match="truncated"):
        assert_truncation_invariant(counts_future_docs_only, CAT, T0, rng=np.random.default_rng(0))


def test_invariance_compares_raised_errors():
    def always_unserved(v):
        return v.vectors("v", CAT.get("v").load().chunk_ids[:1])

    with pytest.raises(LookAheadError, match=r"^\[unserved_chunk\]"):
        assert_truncation_invariant(always_unserved, CAT, T0, rng=np.random.default_rng(0))

    def raises_only_on_full_catalog(v):
        if len(v._catalog.get("d").documents()) == len(CAT.get("d").documents()):
            raise QuantLabError("boom", "x")
        return 1

    with pytest.raises(AssertionError, match="truncated"):
        assert_truncation_invariant(raises_only_on_full_catalog, CAT, T0, rng=np.random.default_rng(0))


def test_invariance_compares_any_exception():
    def plain_error_on_full_catalog(v):
        if len(v._catalog.get("d").documents()) == len(CAT.get("d").documents()):
            raise ValueError("boom")
        return 1

    with pytest.raises(AssertionError, match="truncated"):
        assert_truncation_invariant(plain_error_on_full_catalog, CAT, T0, rng=np.random.default_rng(0))

    def different_types(v):
        n = len(v._catalog.get("d").documents())
        raise (ValueError if n == len(CAT.get("d").documents()) else KeyError)("x")

    with pytest.raises(AssertionError, match="truncated"):
        assert_truncation_invariant(different_types, CAT, T0, rng=np.random.default_rng(0))

    def always_key_error(v):
        raise KeyError("same")

    with pytest.raises(KeyError):
        assert_truncation_invariant(always_key_error, CAT, T0, rng=np.random.default_rng(0))


@pytest.mark.parametrize(
    ("a", "b", "equal"),
    [
        (float("nan"), float("nan"), True),
        (np.float32("nan"), float("nan"), True),
        (1.0, 1.0 + 1e-12, False),
        (np.array([1.0, np.nan]), np.array([1.0, np.nan]), True),
        (np.array([1.0, np.nan]), np.array([1.0, 2.0]), False),
        (np.array([1, 2]), np.array([1, 2, 3]), False),
        (np.array(["a", "b"]), np.array(["a", "b"]), True),
        (pd.DataFrame({"x": [1.0, np.nan]}), pd.DataFrame({"x": [1.0, np.nan]}), True),
        (pd.DataFrame({"x": [1.0, 2.0]}), pd.DataFrame({"x": [1.0, 3.0]}), False),
        (pd.Series([np.nan, 1.0]), pd.Series([np.nan, 1.0]), True),
        (pd.Series([1.0]), pd.DataFrame({"x": [1.0]}), False),
        ({"a": [np.nan, (1, np.array([2.0]))]}, {"a": [np.nan, (1, np.array([2.0]))]}, True),
        ({"a": 1}, {"b": 1}, False),
        ([1, 2], (1, 2), False),
        ([1, [2, np.nan]], [1, [2, np.nan]], True),
        ("x", "x", True),
        (None, None, True),
        (None, 0, False),
    ],
)
def test_results_equal(a, b, equal):
    assert results_equal(a, b) is equal


def test_results_equal_on_series_frames():
    f = CAT.get("m").series("level")
    assert results_equal(f, CAT.get("m").series("level"))
    assert not results_equal(f, f.asof(T0))


def test_invariance_needs_an_aware_t():
    with pytest.raises(QuantLabError, match=r"^\[naive_datetime\]"):
        assert_truncation_invariant(lambda v: 0, CAT, datetime(2025, 1, 1), rng=np.random.default_rng(0))


# --- error type ------------------------------------------------------------------------------------


def test_lookahead_error_with_its_own_code_pickles():
    e = pickle.loads(pickle.dumps(LookAheadError("m", code="unserved_chunk")))
    assert type(e) is LookAheadError and e.code == "unserved_chunk" and str(e) == "[unserved_chunk] m"


class TwoVersionDocuments(LeakyDocuments):
    """Two versions of document X: one known before T0, one after."""

    name = "two_versions"

    def __init__(self) -> None:
        def doc(when: datetime, text: str) -> Document:
            return Document(
                "X",
                EntityRef("code", "E1"),
                "note",
                when,
                KnownAt(when, "published", "stamped"),
                {"text": text},
            )

        self._docs = [doc(T0 - timedelta(days=1), "old words"), doc(T0 + timedelta(days=1), "future words")]

    def chunks(self, doc_ids=None):
        from quant_lab.sources.files import chunk_document

        return [c for d in self._docs if doc_ids is None or d.doc_id in doc_ids for c in chunk_document(d)]


def test_view_over_truncated_catalog_refuses_two_versions_of_a_document():
    cat = Catalog({"d": TwoVersionDocuments()})
    with pytest.raises(QuantLabError, match=r"^\[duplicate_doc_id\]"):
        PointInTimeView(cat.truncated(T0), T0).chunks("d", ["X"])


# --- a view at an earlier instant ------------------------------------------------------------------


def test_view_at_an_earlier_instant_sees_only_what_was_known_then():
    late = PointInTimeView(CAT, as_of=utc(2030, 1, 1))
    early = late.at(T0)
    assert early.as_of == T0 and early.basis == late.basis
    assert [d.doc_id for d in early.documents("d")] == [
        d.doc_id for d in PointInTimeView(CAT, T0).documents("d")
    ]
    assert len(early.documents("d")) < len(late.documents("d"))
    assert early.at(T0, basis="released_at").basis == "released_at"
    with pytest.raises(LookAheadError, match=r"^\[after_as_of\]"):
        early.at(T0 + timedelta(seconds=1))
    with pytest.raises(QuantLabError, match=r"^\[naive_datetime\]"):
        late.at(datetime(2020, 1, 1))


def test_view_at_shares_disclosures_but_not_served_chunks():
    cat = Catalog({"d": LeakyDocuments(), "v": MemoryVectors(_card(date(2023, 7, 1)), ids)})
    parent = PointInTimeView(cat, as_of=utc(2024, 1, 1))  # after the cutoff: nothing to disclose
    parent.vectors("v", [])
    assert parent.ex_post_metadata == []
    child = parent.at(utc(2020, 1, 1))  # before the cutoff: the encoder is later knowledge there
    child.vectors("v", [])
    assert parent.ex_post_metadata == ["v:encoder:test/encoder@2023-07-01"]
    assert len(parent.access_log) == 1 and len(child.access_log) == 1  # each view logs its own reads
    strict = PointInTimeView(cat, as_of=utc(2024, 1, 1), strict_encoder=True)
    with pytest.raises(LookAheadError, match=r"^\[encoder_after_as_of\]"):
        strict.at(utc(2020, 1, 1)).vectors("v", [])


def test_chunks_served_by_a_view_at_an_earlier_instant_do_not_unlock_the_parent():
    parent = PointInTimeView(CAT, as_of=utc(2030, 1, 1))
    child = parent.at(T0)
    doc = child.documents("d")[0]
    served = [c.chunk_id for c in child.chunks("d", [doc.doc_id])]
    assert served and child.vectors("v", served).shape[0] == len(served)
    with pytest.raises(LookAheadError, match=r"^\[unserved_chunk\]"):
        parent.vectors("v", served)
