"""Embedding sets and their on-disk format (spec §5.6).

A set is a directory of three files:

- ``vectors.npy``: float32, one unit-norm row per chunk;
- ``index.parquet``: columns ``chunk_id`` and ``text_sha256``, aligned with the rows;
- ``meta.json``: the encoder card and its hash, the revision, the prefix, the device, the dtype, the
  row count and dimension, the caller's ``meta``, and content hashes of the vectors, index and card.

The hashes are over contents (array bytes and shape; the index as canonical JSON), not file bytes, so
they do not depend on the writing library's version. ``load_embedding_set`` recomputes all three and
refuses any difference with ``[embedding_mismatch]``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from quant_lab.encode.cards import EncoderCard
from quant_lab.errors import QuantLabError

__all__ = [
    "INDEX_FILE",
    "META_FILE",
    "VECTORS_FILE",
    "EmbeddingSet",
    "load_embedding_set",
    "normalise",
    "save_embedding_set",
]

VECTORS_FILE = "vectors.npy"
INDEX_FILE = "index.parquet"
META_FILE = "meta.json"
DTYPE = "float32"
UNSPECIFIED = "unspecified"


@dataclass
class EmbeddingSet:
    """Vectors aligned row by row with ``chunk_ids`` and the sha256 of each chunk's text.

    Refused: a non-2-D array, a width other than ``card.dim`` or misaligned lists (``[bad_embedding_set]``),
    and repeated chunk ids (``[duplicate_chunk_id]``). Vectors are not normalised here; ``embed`` and
    ``save_embedding_set`` do it.
    """

    vectors: np.ndarray
    chunk_ids: list[str]
    text_sha256: list[str]
    card: EncoderCard
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        def bad(msg: str) -> QuantLabError:
            return QuantLabError("bad_embedding_set", msg)

        if not isinstance(self.vectors, np.ndarray) or self.vectors.ndim != 2:
            raise bad(f"vectors must be a 2-D array, got shape {np.shape(self.vectors)}")
        n, dim = self.vectors.shape
        if dim != self.card.dim:
            raise bad(f"vectors have width {dim}, the card says {self.card.dim}")
        self.chunk_ids = list(self.chunk_ids)
        self.text_sha256 = list(self.text_sha256)
        if len(self.chunk_ids) != n or len(self.text_sha256) != n:
            raise bad(f"{n} vectors, {len(self.chunk_ids)} chunk ids, {len(self.text_sha256)} text hashes")
        if len(set(self.chunk_ids)) != n:
            seen: set[str] = set()
            dup = sorted({c for c in self.chunk_ids if c in seen or seen.add(c)})
            raise QuantLabError("duplicate_chunk_id", f"chunk ids repeated: {dup[:5]}")


def normalise(vectors: np.ndarray) -> np.ndarray:
    """float32 rows of unit norm; a non-finite value → ``[bad_vector]``, a zero row → ``[zero_vector]``."""
    v = np.asarray(vectors, dtype=np.float64)
    if not np.all(np.isfinite(v)):
        rows = sorted({int(i) for i in np.argwhere(~np.isfinite(v))[:, 0]})
        raise QuantLabError("bad_vector", f"non-finite values in rows {rows[:5]}")
    norms = np.linalg.norm(v, axis=1) if v.size else np.zeros(len(v))
    zero = np.flatnonzero(norms == 0.0)
    if len(zero):
        raise QuantLabError("zero_vector", f"zero vectors in rows {zero[:5].tolist()}")
    if len(v) == 0:
        return v.astype(np.float32)
    return (v / norms[:, None]).astype(np.float32)


def _vectors_hash(v: np.ndarray) -> str:
    h = hashlib.sha256(f"{DTYPE}|{v.shape[0]}x{v.shape[1]}|".encode())
    h.update(np.ascontiguousarray(v, dtype="<f4").tobytes())
    return h.hexdigest()


def _index_hash(chunk_ids: list[str], text_sha256: list[str]) -> str:
    text = json.dumps([list(chunk_ids), list(text_sha256)], separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save_embedding_set(es: EmbeddingSet, directory: str | Path) -> None:
    """Write ``es`` to ``directory`` (created if needed), its vectors as float32 unit norm.

    ``es.meta`` must be JSON-serialisable (``[bad_meta]``); its ``prefix`` and ``device`` keys, when
    present, are copied to the top level of ``meta.json``.
    """
    d = Path(directory)
    vectors = normalise(es.vectors)
    try:
        user_meta = json.loads(json.dumps(es.meta, sort_keys=True))
    except (TypeError, ValueError) as e:
        raise QuantLabError("bad_meta", f"embedding set meta is not JSON-serialisable: {e}") from e
    meta = {
        "card": es.card.to_dict(),
        "card_hash": es.card.card_hash,
        "revision": es.card.revision,
        "prefix": user_meta.get("prefix", ""),
        "device": user_meta.get("device", UNSPECIFIED),
        "dtype": DTYPE,
        "rows": int(vectors.shape[0]),
        "dim": int(vectors.shape[1]),
        "hashes": {
            "vectors": _vectors_hash(vectors),
            "index": _index_hash(es.chunk_ids, es.text_sha256),
            "card": es.card.card_hash,
        },
        "meta": user_meta,
    }
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / VECTORS_FILE, vectors, allow_pickle=False)
    table = pa.table(
        {
            "chunk_id": pa.array(es.chunk_ids, type=pa.string()),
            "text_sha256": pa.array(es.text_sha256, type=pa.string()),
        }
    )
    pq.write_table(table, d / INDEX_FILE, compression="snappy")
    (d / META_FILE).write_text(
        json.dumps(meta, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )


def load_embedding_set(directory: str | Path) -> EmbeddingSet:
    """Read a set written by ``save_embedding_set``; the returned vectors are read-only.

    Missing files → ``[embedding_not_found]``; any difference between the stored hashes, row count or
    dimension and the files → ``[embedding_mismatch]``.
    """
    d = Path(directory)
    missing = [n for n in (VECTORS_FILE, INDEX_FILE, META_FILE) if not (d / n).is_file()]
    if missing:
        raise QuantLabError("embedding_not_found", f"embedding set {d.name!r} lacks {missing}")

    def mismatch(what: str) -> QuantLabError:
        return QuantLabError("embedding_mismatch", f"embedding set {d.name!r}: {what}")

    try:
        meta = json.loads((d / META_FILE).read_text(encoding="utf-8"))
        hashes = meta["hashes"]
        card = EncoderCard.from_dict(meta["card"])
    except (ValueError, KeyError, TypeError, QuantLabError) as e:
        raise mismatch(f"unreadable {META_FILE}: {e}") from e
    if card.card_hash != hashes.get("card") or card.card_hash != meta.get("card_hash"):
        raise mismatch("encoder card differs from its recorded hash")
    try:
        vectors = np.load(d / VECTORS_FILE, allow_pickle=False)
        index = pd.read_parquet(d / INDEX_FILE)
        chunk_ids = [str(x) for x in index["chunk_id"]]
        text_sha = [str(x) for x in index["text_sha256"]]
    except (ValueError, KeyError, OSError) as e:
        raise mismatch(f"unreadable vectors or index: {e}") from e
    if vectors.dtype != np.float32 or vectors.ndim != 2:
        raise mismatch(f"vectors are {vectors.dtype} with shape {vectors.shape}, expected 2-D {DTYPE}")
    if vectors.shape != (meta.get("rows"), meta.get("dim")) or len(chunk_ids) != vectors.shape[0]:
        raise mismatch(
            f"vectors {vectors.shape}, index {len(chunk_ids)} rows, meta {meta.get('rows')}x{meta.get('dim')}"
        )
    if _vectors_hash(vectors) != hashes.get("vectors"):
        raise mismatch("vectors differ from their recorded hash")
    if _index_hash(chunk_ids, text_sha) != hashes.get("index"):
        raise mismatch("index differs from its recorded hash")
    vectors.setflags(write=False)
    try:
        return EmbeddingSet(vectors, chunk_ids, text_sha, card, meta.get("meta", {}))
    except QuantLabError as e:
        raise mismatch(str(e)) from e
