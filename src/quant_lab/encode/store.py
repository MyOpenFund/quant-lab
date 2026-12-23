"""Embedding sets and their on-disk format.

A set is a directory of three files:

- ``vectors.npy``: float32, one unit-norm row per chunk;
- ``index.parquet``: columns ``chunk_id`` and ``text_sha256``, aligned with the rows;
- ``meta.json``: the format id ``quant-lab/embeddings/v1``, the encoder card and its hash, the revision, the
  prefix, the device, the dtype, the row count and dimension, the caller's ``meta``, and content hashes of
  the vectors, the index, the card and the rest of ``meta.json`` itself (``payload``).

The hashes are over contents (array bytes and shape; the index and the payload as canonical JSON), not
file bytes, so they do not depend on the writing library's version. ``load_embedding_set`` recomputes all
four and refuses any difference with ``[embedding_mismatch]``, so any edit of any file is caught.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from quant_lab.encode.cards import EncoderCard
from quant_lab.errors import QuantLabError

__all__ = [
    "FORMAT",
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
FORMAT = "quant-lab/embeddings/v1"
UNSPECIFIED = "unspecified"


@dataclass(frozen=True)
class EmbeddingSet:
    """Vectors aligned row by row with ``chunk_ids`` and the sha256 of each chunk's text.

    Refused: a non-2-D array, a width other than ``card.dim`` or misaligned lists (``[bad_embedding_set]``),
    and repeated chunk ids (``[duplicate_chunk_id]``). Frozen: fields cannot be reassigned after these
    checks. Vectors are not normalised here; ``embed`` and ``save_embedding_set`` do it.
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
        object.__setattr__(self, "chunk_ids", list(self.chunk_ids))
        object.__setattr__(self, "text_sha256", list(self.text_sha256))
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


def _payload_hash(meta: dict[str, Any]) -> str:
    """sha256 of the canonical JSON of ``meta.json`` without its ``hashes`` entry."""
    body = {k: v for k, v in meta.items() if k != "hashes"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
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
    meta: dict[str, Any] = {
        "format": FORMAT,
        "card": es.card.to_dict(),
        "card_hash": es.card.card_hash,
        "revision": es.card.revision,
        "prefix": user_meta.get("prefix", ""),
        "device": user_meta.get("device", UNSPECIFIED),
        "dtype": DTYPE,
        "rows": int(vectors.shape[0]),
        "dim": int(vectors.shape[1]),
        "meta": user_meta,
    }
    meta["hashes"] = {
        "vectors": _vectors_hash(vectors),
        "index": _index_hash(es.chunk_ids, es.text_sha256),
        "card": es.card.card_hash,
        "payload": _payload_hash(meta),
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


def load_embedding_set(directory: str | Path, *, files: Mapping[str, bytes] | None = None) -> EmbeddingSet:
    """Read a set written by ``save_embedding_set``; the returned vectors are read-only.

    ``files`` gives the three files' bytes already read (by name), for a caller that hashed them: the set is
    parsed from those bytes, never read again from the directory.

    Missing files → ``[embedding_not_found]``; a ``meta.json`` without format ``quant-lab/embeddings/v1``
    → ``[bad_format]``; an unreadable file or any difference between the stored hashes, row count or
    dimension and the files → ``[embedding_mismatch]``. Messages name files by basename and failures by
    exception type only (no library text, no host path).
    """
    d = Path(directory)
    names = (VECTORS_FILE, INDEX_FILE, META_FILE)
    missing = [n for n in names if (n not in files if files is not None else not (d / n).is_file())]
    if missing:
        raise QuantLabError("embedding_not_found", f"embedding set {d.name!r} lacks {missing}")

    def mismatch(what: str) -> QuantLabError:
        return QuantLabError("embedding_mismatch", f"embedding set {d.name!r}: {what}")

    def unreadable(name: str, e: BaseException) -> QuantLabError:
        return mismatch(f"unreadable {name} ({type(e).__name__})")

    def raw(name: str) -> io.BytesIO | Path:
        return io.BytesIO(files[name]) if files is not None else d / name

    try:
        meta = json.loads(
            files[META_FILE].decode("utf-8")
            if files is not None
            else (d / META_FILE).read_text(encoding="utf-8")
        )
    except Exception as e:
        raise unreadable(META_FILE, e) from e
    if not isinstance(meta, dict):
        raise mismatch(f"{META_FILE} is not a JSON object")
    if meta.get("format") != FORMAT:
        raise QuantLabError(
            "bad_format", f"embedding set {d.name!r}: format {meta.get('format')!r}, expected {FORMAT!r}"
        )
    hashes = meta.get("hashes")
    if not isinstance(hashes, dict):
        raise mismatch(f"{META_FILE} hashes is not an object")
    if _payload_hash(meta) != hashes.get("payload"):
        raise mismatch(f"{META_FILE} differs from its recorded hash")
    try:
        card = EncoderCard.from_dict(meta["card"])
    except Exception as e:
        raise unreadable(META_FILE, e) from e
    if card.card_hash != hashes.get("card") or card.card_hash != meta.get("card_hash"):
        raise mismatch("encoder card differs from its recorded hash")
    if meta.get("revision") != card.revision or meta.get("dtype") != DTYPE:
        raise mismatch(f"{META_FILE} revision or dtype disagrees with the card or {DTYPE}")
    try:
        vectors = np.load(raw(VECTORS_FILE), allow_pickle=False)
    except Exception as e:
        raise unreadable(VECTORS_FILE, e) from e
    try:
        index = pd.read_parquet(raw(INDEX_FILE))
        chunk_ids = [str(x) for x in index["chunk_id"]]
        text_sha = [str(x) for x in index["text_sha256"]]
    except Exception as e:
        raise unreadable(INDEX_FILE, e) from e
    if not isinstance(vectors, np.ndarray) or vectors.dtype != np.float32 or vectors.ndim != 2:
        raise mismatch(f"vectors are not a 2-D {DTYPE} array")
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
        raise mismatch(f"inconsistent set ({e.code})") from e
