"""Source protocols. Every source has a name, a licence and a snapshot fingerprint."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from quant_lab.data.records import Chunk, Document, Event
from quant_lab.data.series import SeriesFrame
from quant_lab.errors import QuantLabError
from quant_lab.pit.knownat import ensure_utc

if TYPE_CHECKING:
    from quant_lab.encode.cards import EncoderCard
    from quant_lab.encode.store import EmbeddingSet

__all__ = [
    "EVENT_KNOWN_AT_ATTR",
    "EventSource",
    "ExitRow",
    "ExitSource",
    "MarketSource",
    "SnapshotInput",
    "Source",
    "TableRole",
    "TextSource",
    "VectorSource",
    "event_known_at",
    "source_inputs",
]

TableRole = Literal["observations", "system_knowledge"]
TABLE_ROLES = ("observations", "system_knowledge")

# An event may carry, under this attribute, the aware time its information became known (e.g. the
# known_at of the document it is derived from). File readers refuse it in raw event rows.
EVENT_KNOWN_AT_ATTR = "known_at"


def event_known_at(event: Event) -> datetime:
    """When an event is usable, in UTC: max(event_time, attrs["known_at"]), or event_time without the attr.

    A present attr must be an aware datetime: naive → ``[naive_datetime]``, any other type → ``[bad_attrs]``.
    """
    if EVENT_KNOWN_AT_ATTR not in event.attrs:
        return event.event_time
    known = event.attrs[EVENT_KNOWN_AT_ATTR]
    if not isinstance(known, datetime):
        raise QuantLabError(
            "bad_attrs",
            f"event {event.event_id!r}: attrs.{EVENT_KNOWN_AT_ATTR} must be an aware datetime, got {known!r}",
        )
    return max(event.event_time, ensure_utc(known, f"event {event.event_id!r} attrs.{EVENT_KNOWN_AT_ATTR}"))


@dataclass(frozen=True, slots=True)
class SnapshotInput:
    """One input of a snapshot: a file (or view) with its content hash, row count and latest known_at.

    ``roles`` lists, as sorted ``(table, role)`` pairs, the tables of the input's source whose role is not
    ``observations`` (``collect_inputs`` fills it from the source's ``table_roles()``): reading a table as
    system knowledge changes what a run may see, so it changes the data fingerprint.
    """

    name: str
    sha256: str
    rows: int
    max_known_at: datetime | None
    roles: tuple[tuple[str, str], ...] = ()


@runtime_checkable
class Source(Protocol):
    """``fingerprint()`` identifies the data the source serves. A file source hashes its bytes when it reads
    them and refuses with ``[source_changed]`` when the disk no longer holds them; it may also offer
    ``disk_fingerprint()``, the same inputs hashed from the disk as it stands (``verify_snapshot`` reads it)."""

    name: str
    licence: str

    def fingerprint(self) -> list[SnapshotInput]: ...


InputBasis = Literal["loaded", "disk", "read"]
INPUT_BASES = ("loaded", "disk", "read")


def source_inputs(src: Source, basis: InputBasis) -> list[SnapshotInput]:
    """A source's inputs on one basis: ``loaded`` is ``fingerprint()`` (the bytes read, the disk checked);
    ``disk`` is ``disk_fingerprint()`` (the files as they stand) and ``read`` is ``read_fingerprint()`` (the bytes
    read, unchecked) where the source offers them, else ``fingerprint()``."""
    if basis not in INPUT_BASES:
        raise QuantLabError("bad_option", f"basis must be one of {INPUT_BASES}, got {basis!r}")
    method = {"loaded": None, "disk": "disk_fingerprint", "read": "read_fingerprint"}[basis]
    get = getattr(src, method, None) if method else None
    return get() if callable(get) else src.fingerprint()


@runtime_checkable
class TextSource(Source, Protocol):
    def documents(self) -> list[Document]: ...

    def chunks(self, doc_ids: Sequence[str] | None = None) -> list[Chunk]: ...


@runtime_checkable
class VectorSource(Source, Protocol):
    """Vectors keyed by ``chunk_id``, made by the encoder its card describes."""

    encoder: EncoderCard

    def load(self) -> EmbeddingSet: ...


@runtime_checkable
class MarketSource(Source, Protocol):
    def series_ids(self) -> list[str]: ...

    def series(self, series_id: str) -> SeriesFrame: ...

    def table_roles(self) -> dict[str, TableRole]: ...

    def system_knowledge_reasons(self) -> dict[str, str]: ...


@runtime_checkable
class EventSource(Source, Protocol):
    def event_types(self) -> list[str]: ...

    def events(self, event_type: str) -> list[Event]: ...


@dataclass(frozen=True, slots=True)
class ExitRow:
    """Why one share (never a company) left the market: ``exit_day`` is the last session it traded, ``reason``
    ``takeover``, ``move`` (an exchange move: it went on trading), ``failure`` or ``unknown``; ``ret`` what a
    holder got after that day's price, as a decimal (None when not known); ``basis`` ``measured`` or ``assumed``;
    ``source`` where the row comes from."""

    entity: str
    exit_day: date
    reason: str
    ret: float | None
    basis: str
    source: str


@runtime_checkable
class ExitSource(Source, Protocol):
    """A table of exits: outcome data without a clock. The point-in-time view never serves it; the backtest reads
    it only to book an exit."""

    def exit_rows(self) -> tuple[ExitRow, ...]: ...
