"""Records: documents with two clocks (released, known), chunks and events."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from quant_lab.errors import QuantLabError
from quant_lab.pit.knownat import KnownAt, ensure_utc

__all__ = ["Chunk", "Document", "EntityRef", "Event", "KnownAt", "chunk_id_for"]


@dataclass(frozen=True, slots=True)
class EntityRef:
    scheme: str
    value: str


@dataclass(frozen=True, slots=True)
class Document:
    doc_id: str
    entity: EntityRef
    doc_type: str
    released_at: datetime
    known_at: KnownAt
    parts: Mapping[str, str] | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        released = ensure_utc(self.released_at, "released_at")
        object.__setattr__(self, "released_at", released)
        if self.known_at.at < released:
            raise QuantLabError(
                "released_after_known",
                f"document {self.doc_id!r}: released_at {released.isoformat()} is after "
                f"known_at {self.known_at.at.isoformat()}",
            )


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    doc_id: str
    part: str
    index: int
    text: str


def chunk_id_for(doc_id: str, part: str, index: int, text: str) -> str:
    """Stable chunk id: first 24 hex characters of a sha256 over length-prefixed fields."""
    h = hashlib.sha256()
    for item in (doc_id, part, str(index), text):
        data = item.encode("utf-8")
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    return h.hexdigest()[:24]


@dataclass(frozen=True, slots=True)
class Event:
    event_type: str
    event_id: str
    entity: EntityRef
    event_time: datetime
    doc_ids: tuple[str, ...] = ()
    attrs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "event_time", ensure_utc(self.event_time, "event_time"))
        object.__setattr__(self, "doc_ids", tuple(self.doc_ids))
