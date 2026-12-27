"""Encoder cards, embedding sets and embedding."""

import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from quant_lab.data.records import Chunk
from quant_lab.encode.cards import EncoderCard
from quant_lab.encode.embed import SentenceTransformerEncoder, embed
from quant_lab.encode.store import EmbeddingSet, load_embedding_set, save_embedding_set
from quant_lab.errors import QuantLabError

DIM = 4


def card(**kw):
    base = {
        "model_id": "org/model",
        "revision": "rev1",
        "dim": DIM,
        "release_date": date(2023, 7, 1),
        "release_source": "model card",
        "training_cutoff": date(2023, 3, 1),
        "cutoff_source": "paper",
        "licence": "MIT",
        "prefixes": {"document": "passage: ", "query": "query: "},
    }
    base.update(kw)
    if base["training_cutoff"] is None and "cutoff_source" not in kw:
        base["cutoff_source"] = None
    return EncoderCard(**base)


class FakeEncoder:
    """Deterministic: each text maps to a vector seeded by its sha256."""

    device = "cpu"

    def __init__(self, dim=DIM):
        self.dim = dim
        self.seen: list[str] = []

    def encode(self, texts):
        self.seen.extend(texts)
        out = []
        for t in texts:
            seed = int(hashlib.sha256(t.encode()).hexdigest()[:8], 16)
            out.append(np.random.default_rng(seed).normal(size=self.dim) * 3.0)
        return np.array(out, dtype=np.float64).reshape(len(texts), self.dim)


def chunks(n=5):
    return [Chunk(f"c{i}", f"d{i // 2}", "text", i % 2, f"paragraph number {i}") for i in range(n)]


@pytest.fixture
def es():
    return embed(chunks(), card(), FakeEncoder())


# --- brief tests ---------------------------------------------------------------------------------


def test_effective_cutoff_falls_back_to_release_date():
    assert card(training_cutoff=None, release_date=date(2023, 7, 1)).effective_cutoff == date(2023, 7, 1)


def test_embedding_set_round_trip_and_tamper_detection(tmp_path, es):
    save_embedding_set(es, tmp_path)
    assert np.allclose(load_embedding_set(tmp_path).vectors, es.vectors)
    np.save(tmp_path / "vectors.npy", es.vectors * 2)
    with pytest.raises(QuantLabError, match=r"^\[embedding_mismatch\]"):
        load_embedding_set(tmp_path)


# --- cards ---------------------------------------------------------------------------------------


def test_effective_cutoff_uses_stated_cutoff():
    assert card().effective_cutoff == date(2023, 3, 1)


@pytest.mark.parametrize(
    "kw",
    [
        {"dim": 0},
        {"model_id": " "},
        {"revision": ""},
        {"release_source": ""},
        {"licence": ""},
        {"cutoff_source": None},  # stated cutoff without a source
        {"training_cutoff": None, "cutoff_source": "paper"},  # source without a cutoff
        {"training_cutoff": date(2023, 8, 1)},  # cutoff after release
        {"release_date": datetime(2023, 7, 1)},  # a datetime is not a date here
        {"prefixes": {"document": 3}},
    ],
)
def test_bad_cards_refused(kw):
    with pytest.raises(QuantLabError, match=r"^\[bad_card\]"):
        card(**kw)


def test_card_hash_stable_and_sensitive():
    a, b = card(), card()
    assert a == b and a.card_hash == b.card_hash and len(a.card_hash) == 64
    assert card(revision="rev2").card_hash != a.card_hash
    assert card(prefixes={}).card_hash != a.card_hash
    assert EncoderCard.from_dict(a.to_dict()) == a
    assert json.loads(json.dumps(a.to_dict())) == a.to_dict()


# --- embedding sets ------------------------------------------------------------------------------


def test_embedding_set_validates_alignment():
    v = np.eye(3, DIM, dtype=np.float32)
    with pytest.raises(QuantLabError, match=r"^\[bad_embedding_set\]"):
        EmbeddingSet(v, ["a", "b"], ["x"] * 3, card(), {})
    with pytest.raises(QuantLabError, match=r"^\[bad_embedding_set\]"):
        EmbeddingSet(v, ["a", "b", "c"], ["x"] * 2, card(), {})
    with pytest.raises(QuantLabError, match=r"^\[duplicate_chunk_id\]"):
        EmbeddingSet(v, ["a", "a", "c"], ["x"] * 3, card(), {})
    with pytest.raises(QuantLabError, match=r"^\[bad_embedding_set\]"):
        EmbeddingSet(np.eye(3, DIM + 1), ["a", "b", "c"], ["x"] * 3, card(), {})
    with pytest.raises(QuantLabError, match=r"^\[bad_embedding_set\]"):
        EmbeddingSet(np.ones(DIM), ["a"], ["x"], card(), {})


def test_save_normalises_to_float32_unit_norm(tmp_path):
    v = np.array([[3.0, 4.0, 0, 0], [0, 0, 0, 2.0]])
    save_embedding_set(EmbeddingSet(v, ["a", "b"], ["x", "y"], card(), {}), tmp_path)
    got = load_embedding_set(tmp_path)
    assert got.vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(got.vectors, axis=1), 1.0, atol=1e-6)
    assert np.allclose(got.vectors[0], [0.6, 0.8, 0, 0])
    assert got.chunk_ids == ["a", "b"] and got.text_sha256 == ["x", "y"] and got.card == card()


@pytest.mark.parametrize("bad", [0.0, np.nan])
def test_zero_or_nan_vectors_refused(tmp_path, bad):
    v = np.array([[1.0, 0, 0, 0], [bad, bad, bad, bad]])
    code = "zero_vector" if bad == 0.0 else "bad_vector"
    with pytest.raises(QuantLabError, match=rf"^\[{code}\]"):
        save_embedding_set(EmbeddingSet(v, ["a", "b"], ["x", "y"], card(), {}), tmp_path)


def test_meta_records_card_revision_prefix_device_dtype_hashes(tmp_path, es):
    save_embedding_set(es, tmp_path)
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert meta["card"] == card().to_dict() and meta["card_hash"] == card().card_hash
    assert meta["revision"] == "rev1" and meta["prefix"] == "passage: "
    assert meta["device"] == "cpu" and meta["dtype"] == "float32"
    assert set(meta["hashes"]) == {"vectors", "index", "card", "payload"}
    assert meta["rows"] == 5 and meta["dim"] == DIM
    assert str(tmp_path) not in (tmp_path / "meta.json").read_text(encoding="utf-8")
    assert load_embedding_set(tmp_path).meta == es.meta


def test_tampered_index_detected(tmp_path, es):
    save_embedding_set(es, tmp_path)
    idx = pd.read_parquet(tmp_path / "index.parquet")
    idx["chunk_id"] = list(reversed(idx["chunk_id"]))
    idx.to_parquet(tmp_path / "index.parquet", index=False)
    with pytest.raises(QuantLabError, match=r"^\[embedding_mismatch\]"):
        load_embedding_set(tmp_path)


def test_tampered_card_detected(tmp_path, es):
    save_embedding_set(es, tmp_path)
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    meta["card"]["training_cutoff"] = "2023-06-01"
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(QuantLabError, match=r"^\[embedding_mismatch\]"):
        load_embedding_set(tmp_path)


def test_missing_files_refused(tmp_path, es):
    with pytest.raises(QuantLabError, match=r"^\[embedding_not_found\]"):
        load_embedding_set(tmp_path)
    save_embedding_set(es, tmp_path)
    (tmp_path / "index.parquet").unlink()
    with pytest.raises(QuantLabError, match=r"^\[embedding_not_found\]"):
        load_embedding_set(tmp_path)


def test_loaded_vectors_are_read_only(tmp_path, es):
    save_embedding_set(es, tmp_path)
    with pytest.raises(ValueError):
        load_embedding_set(tmp_path).vectors[0, 0] = 1.0


def test_meta_must_be_json(tmp_path):
    v = np.eye(1, DIM)
    with pytest.raises(QuantLabError, match=r"^\[bad_meta\]"):
        save_embedding_set(EmbeddingSet(v, ["a"], ["x"], card(), {"when": object()}), tmp_path)


# --- embed ---------------------------------------------------------------------------------------


def test_embed_applies_prefix_and_hashes_original_text():
    enc = FakeEncoder()
    cs = chunks(3)
    out = embed(cs, card(), enc)
    assert enc.seen == [f"passage: {c.text}" for c in cs]
    assert out.chunk_ids == [c.chunk_id for c in cs]
    assert out.text_sha256 == [hashlib.sha256(c.text.encode("utf-8")).hexdigest() for c in cs]
    assert out.vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(out.vectors, axis=1), 1.0, atol=1e-6)
    assert out.meta["prefix"] == "passage: " and out.meta["device"] == "cpu"
    assert out.meta["prefix_role"] == "document"


def test_embed_query_role_and_missing_prefix():
    enc = FakeEncoder()
    embed(chunks(1), card(), enc, role="query")
    embed(chunks(1), card(prefixes={}), enc)
    assert enc.seen == ["query: paragraph number 0", "paragraph number 0"]


def test_embed_is_deterministic(es):
    again = embed(chunks(), card(), FakeEncoder())
    assert np.array_equal(again.vectors, es.vectors) and again.chunk_ids == es.chunk_ids


def test_embed_refuses_wrong_encoder_shape():
    with pytest.raises(QuantLabError, match=r"^\[encoder_mismatch\]"):
        embed(chunks(2), card(), FakeEncoder(dim=DIM + 1))


def test_embed_empty_input():
    enc = FakeEncoder()
    out = embed([], card(), enc)
    assert out.vectors.shape == (0, DIM) and out.chunk_ids == [] and enc.seen == []


@pytest.mark.slow
def test_embed_module_does_not_import_sentence_transformers():
    code = "import sys, quant_lab.encode.embed; assert 'sentence_transformers' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_sentence_transformer_encoder_needs_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(QuantLabError, match=r"^\[missing_extra\]"):
        SentenceTransformerEncoder(card())


def test_card_replace_keeps_validation():
    with pytest.raises(QuantLabError, match=r"^\[bad_card\]"):
        replace(card(), dim=-1)


# --- fix round 1 ---------------------------------------------------------------------------------


def _saved(tmp_path, es):
    save_embedding_set(es, tmp_path)
    return tmp_path


def _meta(d):
    return json.loads((d / "meta.json").read_text(encoding="utf-8"))


def _write_meta(d, meta):
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _assert_clean_mismatch(d, code="embedding_mismatch"):
    with pytest.raises(QuantLabError, match=rf"^\[{code}\]") as e:
        load_embedding_set(d)
    assert str(d.parent) not in str(e.value)  # no host path
    return str(e.value)


def test_truncated_vectors_file_is_a_coded_error(tmp_path, es):
    d = _saved(tmp_path, es)
    (d / "vectors.npy").write_bytes(b"")
    _assert_clean_mismatch(d)
    (d / "vectors.npy").write_bytes(b"\x93NUMPY\x01\x00")
    _assert_clean_mismatch(d)


def test_corrupt_index_is_a_coded_error_without_library_text(tmp_path, es):
    d = _saved(tmp_path, es)
    (d / "index.parquet").write_bytes(b"not parquet")
    msg = _assert_clean_mismatch(d)
    assert "Parquet input source" not in msg and "index.parquet" in msg


@pytest.mark.parametrize("hashes", [[], "x", None, 3])
def test_non_object_hashes_is_a_coded_error(tmp_path, es, hashes):
    d = _saved(tmp_path, es)
    meta = _meta(d)
    meta["hashes"] = hashes
    _write_meta(d, meta)
    _assert_clean_mismatch(d)


def test_corrupt_meta_json_is_a_coded_error(tmp_path, es):
    d = _saved(tmp_path, es)
    (d / "meta.json").write_text("{not json", encoding="utf-8")
    _assert_clean_mismatch(d)
    (d / "meta.json").write_text("[]", encoding="utf-8")
    _assert_clean_mismatch(d)


@pytest.mark.parametrize(
    "key, value",
    [
        ("revision", "rev9"),
        ("prefix", "other: "),
        ("device", "gpu"),
        ("dtype", "float64"),
        ("meta", {"prefix": "other: "}),
        ("extra", 1),
    ],
)
def test_any_meta_edit_is_detected(tmp_path, es, key, value):
    d = _saved(tmp_path, es)
    meta = _meta(d)
    meta[key] = value
    _write_meta(d, meta)
    _assert_clean_mismatch(d)


def test_tampered_text_hash_detected(tmp_path, es):
    d = _saved(tmp_path, es)
    idx = pd.read_parquet(d / "index.parquet")
    idx.loc[0, "text_sha256"] = "0" * 64
    idx.to_parquet(d / "index.parquet", index=False)
    _assert_clean_mismatch(d)


@pytest.mark.parametrize("fmt", [None, "quant-lab/embeddings/v0", 1])
def test_meta_format_id_required(tmp_path, es, fmt):
    d = _saved(tmp_path, es)
    assert _meta(d)["format"] == "quant-lab/embeddings/v1"
    meta = _meta(d)
    if fmt is None:
        del meta["format"]
    else:
        meta["format"] = fmt
    _write_meta(d, meta)
    _assert_clean_mismatch(d, code="bad_format")


def test_embedding_set_is_frozen(es):
    from dataclasses import FrozenInstanceError

    with pytest.raises(FrozenInstanceError):
        es.card = card(revision="other")
    with pytest.raises(FrozenInstanceError):
        es.chunk_ids = []


def test_embed_refuses_a_role_the_card_lacks():
    with pytest.raises(QuantLabError, match=r"^\[unknown_role\]"):
        embed(chunks(1), card(prefixes={"passage": "p: ", "query": "q: "}), FakeEncoder())
    with pytest.raises(QuantLabError, match=r"^\[unknown_role\]"):
        embed(chunks(1), card(), FakeEncoder(), role="qurey")
    enc = FakeEncoder()
    embed(chunks(1), card(prefixes={}), enc, role="anything")
    assert enc.seen == ["paragraph number 0"]
