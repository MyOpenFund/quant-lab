"""Text worlds for backtest tests: the synthetic panel example (filings, total return indexes, members) with
an in-memory vector source, small in-memory text sources, and a test measure that reads a number from its
document."""

from __future__ import annotations

import hashlib
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from backtest_world import close_at
from examples_util import materialise
from quant_lab.data.records import Document, EntityRef, KnownAt
from quant_lab.encode.cards import EncoderCard
from quant_lab.encode.store import EmbeddingSet
from quant_lab.sources.base import SnapshotInput
from quant_lab.sources.files import FileDocuments, FileSeries, chunk_document
from quant_lab.sources.registry import Catalog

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
ENTITIES = tuple(f"E{i:02d}" for i in range(1, 11))


def _vec(key: str) -> np.ndarray:
    return np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)).normal(size=DIM)


class MemText:
    """A text source over a list of documents (fingerprinted by their ids and clocks)."""

    licence = "test"

    def __init__(self, docs, name: str = "text") -> None:
        self.name = name
        self._docs = list(docs)

    def documents(self):
        return list(self._docs)

    def chunks(self, doc_ids=None):
        wanted = None if doc_ids is None else set(doc_ids)
        return [c for d in self._docs if wanted is None or d.doc_id in wanted for c in chunk_document(d)]

    def fingerprint(self):
        blob = "|".join(f"{d.doc_id}@{d.known_at.at.isoformat()}:{dict(d.parts or {})}" for d in self._docs)
        top = max((d.known_at.at for d in self._docs), default=None)
        return [
            SnapshotInput(f"{self.name}.mem", hashlib.sha256(blob.encode()).hexdigest(), len(self._docs), top)
        ]


class MemVectors:
    """Hash-seeded vectors for every chunk of a text source."""

    licence = "test"

    def __init__(self, text, name: str = "vec") -> None:
        self.name = name
        self.encoder = CARD
        chunks = text.chunks()
        rows = np.array([_vec(c.chunk_id) for c in chunks]).reshape(len(chunks), DIM)
        self._set = EmbeddingSet(rows, [c.chunk_id for c in chunks], ["0" * 64] * len(chunks), CARD)

    def load(self):
        return self._set

    def fingerprint(self):
        return [SnapshotInput(f"{self.name}.mem", "0" * 64, len(self._set.chunk_ids), None)]


def doc(entity: str, known: datetime, text: str, doc_id: str | None = None, released: datetime | None = None,
        doc_type: str = "filing", scheme: str = "code") -> Document:  # fmt: skip
    return Document(
        doc_id or f"{entity}@{known.isoformat()}",
        EntityRef(scheme, entity),
        doc_type,
        released or known,
        KnownAt(known, "published", "test"),
        {"text": text},
    )


def panel_data(tmp: Path) -> Path:
    """The panel example's data directory (generated with seed 7)."""
    return materialise("panel_synthetic", tmp) / "data"


def panel_catalog(data: Path, text=None) -> Catalog:
    """``text`` (the panel's filings by default), ``mkt`` (``tr`` and ``members``) and ``vec``."""
    text = text if text is not None else FileDocuments(data / "documents.jsonl", name="text")
    return Catalog(
        {"text": text, "mkt": FileSeries(data / "series.csv", name="mkt"), "vec": MemVectors(text)}
    )


def sheet(params: dict, start: str = "2023-03-01", end: str = "2023-06-30", **over):
    from quant_lab.backtest import parse_sheet

    d = {
        "schema": "quant-lab/strategy/v1",
        "id": "text-test",
        "label": "Text test",
        "question": "Does novelty predict returns?",
        "seed": 7,
        "period": {"start": start, "end": end, "as_of": "2025-06-30T00:00:00Z"},
        "sources": {
            "mkt": {"kind": "mem", "name": "mem", "config": {}},
            "text": {"kind": "mem", "name": "mem", "config": {}},
        },
        "instruments": {"idx": {"kind": "index", "source": "mkt", "currency": "USD", "level": "tr"}},
        "universe": {"members": {"source": "mkt", "series_id": "members"}},
        "schedule": {"weekly": "tue"},
        "signal": {"model": {"name": "measure_score", "version": "1", "params": params}},
        "portfolio": {"quantile": {"n": 3, "long": "top", "short": "bottom"}},
        "execution": {},
        "evaluation": {"lookahead_check": "off"},
    }
    d.update(over)
    return parse_sheet(d)


TERMS = {"measure": "novelty.terms", "measure_params": {"part": "text"}, "text_source": "text",
         "doc_type": "filing"}  # fmt: skip
AT = close_at(date(2023, 6, 6))  # a Tuesday close in the panel period
T0 = datetime(2023, 6, 6, 20, 0, tzinfo=UTC)  # the same instant, written out


def days(n: float) -> timedelta:
    return timedelta(days=n)


def register_doc_value(monkeypatch) -> str:
    """Register ``test.doc_value`` (the first word of the item's text as a float; ``nan`` gives NaN) in a
    copy of the measure registry; returns its name."""
    from quant_lab.measures import base as mbase

    monkeypatch.setattr(mbase, "_REGISTRY", dict(mbase._REGISTRY))

    @mbase.measure(mbase.MeasureInfo("test.doc_value", "custom", "the item's first word", "exact"))
    class DocValue:
        def compute(self, ctx):
            src, doc_id = ctx.params["text_source"], ctx.item["doc_id"]
            d = next(d for d in ctx.view.documents(src) if d.doc_id == doc_id)
            word = d.parts["text"].split()[0]
            return math.nan if word == "nan" else float(word)

    return "test.doc_value"
