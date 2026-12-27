"""The point-in-time view: the only door through which measures, studies and backtests read data.

A ``PointInTimeView`` serves what was known at ``as_of`` and nothing else:

- documents are filtered on the chosen ``basis`` (``known_at.at`` by default); chunks follow their
  document's visibility under the same basis;
- observation tables keep every version with ``known_at <= as_of`` (call ``.asof`` on the result for the
  latest version of each value);
- events are kept when ``event_known_at(e) <= as_of``;
- vectors are served only for chunk ids this view has already served through ``chunks()``.

Sources are not trusted: the view filters whatever a source returns, then re-checks every row it is about
to return. A row past ``as_of`` at that point is a bug and raises ``LookAheadError``.

Two kinds of reads use information from after ``as_of`` on purpose and are disclosed in
``ex_post_metadata`` (once each, in order of first access): system-knowledge tables, read latest without
the clock (``"<source>:<series_id>"``), and an encoder whose effective cutoff is on or after the UTC
date of ``as_of`` (``"<source>:encoder:<model_id>@<cutoff>"``; refused instead with ``strict_encoder=True``).

``access_log`` holds one ``AccessRecord`` per successful public call (a measure cache re-logs the reads
that computed a value it serves). ``table_role`` and ``encoder_card`` are metadata: nothing is read or logged.

``view.at(t)`` gives a view of the same catalog at an earlier instant (never a later one): the designs
compute each row's measures in a view at the row's own instant.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from quant_lab.data.records import Chunk, Document, Event
from quant_lab.data.series import REQUIRED as SERIES_COLUMNS
from quant_lab.data.series import SeriesFrame
from quant_lab.errors import LookAheadError, QuantLabError
from quant_lab.pit._series_index import SeriesIndex, to_ns
from quant_lab.pit.knownat import ensure_utc
from quant_lab.sources.base import EventSource, MarketSource, TextSource, VectorSource, event_known_at
from quant_lab.sources.registry import Catalog

if TYPE_CHECKING:
    from quant_lab.encode.cards import EncoderCard

__all__ = ["BASES", "AccessRecord", "Basis", "PointInTimeView"]

Basis = Literal["known_at", "released_at"]
BASES = ("known_at", "released_at")


@dataclass(frozen=True, slots=True)
class AccessRecord:
    """One successful read: method name, its arguments, how many items it returned and the largest clock
    among them (the clock the view filtered on; ``None`` for an empty result or for vectors)."""

    method: str
    args: tuple
    n_items: int
    max_known_at: datetime | None


_EMPTY: SeriesFrame | None = None


def _empty_series() -> SeriesFrame:
    """The one empty table every unknown or not-yet-visible series reads as (built once; frames are
    immutable and ``df`` returns a copy)."""
    global _EMPTY
    if _EMPTY is None:
        _EMPTY = SeriesFrame.from_frame(pd.DataFrame({c: [] for c in SERIES_COLUMNS}))
    return _EMPTY


def _ids(value: Any, what: str) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise QuantLabError("bad_args", f"{what} must be a sequence of ids, got {value!r}")
    return tuple(str(x) for x in value)


class PointInTimeView:
    """What a reader may know at ``as_of`` (aware; converted to UTC).

    ``basis`` chooses the clock for documents and their chunks: ``"known_at"`` (default) or
    ``"released_at"``. ``"released_at"`` is meant only for reading the text that describes an event at the
    event's own time (a document released before it was known); never use it to build signals. Series and
    events ignore ``basis``: they always use their known-at clocks.

    ``_catalog`` is the raw, unfiltered catalog. It is unsafe: anything read through it bypasses the
    point-in-time filter, and ``assert_truncation_invariant`` exists to catch such reads.
    """

    def __init__(
        self,
        catalog: Catalog,
        as_of: datetime,
        basis: Basis = "known_at",
        strict_encoder: bool = False,
    ) -> None:
        if basis not in BASES:
            raise QuantLabError("bad_basis", f"basis must be one of {BASES}, got {basis!r}")
        self._catalog = catalog
        self._as_of = ensure_utc(as_of, "as_of")
        self._basis: Basis = basis
        self._strict_encoder = bool(strict_encoder)
        self._log: list[AccessRecord] = []
        self._ex_post: list[str] = []
        self._served: set[str] = set()
        self._vector_index: dict[str, tuple[Any, dict[str, int]]] = {}
        self._series_cache: dict[tuple[str, str], tuple[Any, SeriesIndex]] = {}
        self._tracked = False
        self._tree: list[AccessRecord] = []  # own tree log when tracked
        self._sinks: list[
            list[AccessRecord]
        ] = []  # tree logs of this view (if tracked) and tracked ancestors

    # --- read-only state -------------------------------------------------------------------------

    @property
    def as_of(self) -> datetime:
        return self._as_of

    @property
    def basis(self) -> Basis:
        return self._basis

    @property
    def strict_encoder(self) -> bool:
        return self._strict_encoder

    @property
    def access_log(self) -> list[AccessRecord]:
        """A copy of the log: one record per successful public call, in call order."""
        return list(self._log)

    @property
    def tree_access_log(self) -> list[AccessRecord]:
        """For a tracked view (``at(..., track=True)``): its records and those of every view derived from
        it, in call order. An untracked view keeps no tree log (``[]``)."""
        return list(self._tree) if self._tracked else []

    @property
    def ex_post_metadata(self) -> list[str]:
        """A copy of the disclosures of information read from after ``as_of`` on purpose."""
        return list(self._ex_post)

    def at(self, t: datetime, basis: Basis | None = None, *, track: bool | None = None) -> PointInTimeView:
        """A view of the same catalog at an earlier instant ``t`` (aware; ``t <= as_of``).

        It keeps ``strict_encoder`` and, unless ``basis`` is given, the basis. Its disclosures
        (``ex_post_metadata``) are shared with this view, so a read at ``t`` that uses later knowledge is
        disclosed here too; its access log and the chunks it serves are its own. A ``t`` after ``as_of``
        is refused with ``LookAheadError`` ``[after_as_of]``: a view cannot see further than the view it
        comes from.

        ``track=True`` gives a child that also keeps a ``tree_access_log`` of its records and those of every
        view derived from it; ``None`` inherits this view's setting. Records always reach every tracked
        ancestor. The series index cache is shared by the whole view family.
        """
        t = ensure_utc(t, "t")
        if t > self._as_of:
            raise LookAheadError(
                f"a view at {t.isoformat()} is after this view's as_of {self._as_of.isoformat()}",
                code="after_as_of",
            )
        child = PointInTimeView(
            self._catalog, t, self._basis if basis is None else basis, self._strict_encoder
        )
        child._ex_post = self._ex_post
        child._vector_index = self._vector_index  # a cache keyed by source and embedding set
        child._series_cache = self._series_cache
        child._tracked = self._tracked if track is None else bool(track)
        child._sinks = list(self._sinks) + ([child._tree] if child._tracked else [])
        return child

    def table_role(self, source: str, series_id: str) -> str:
        """The role a market source declares for a table (``"observations"`` or ``"system_knowledge"``;
        ``"observations"`` for a table it does not list). Metadata only: no row is read or logged."""
        return self._source(source, MarketSource, "table_role").table_roles().get(series_id, "observations")

    def encoder_card(self, source: str) -> EncoderCard:
        """The encoder card of a vector source. Metadata only: no vector is read or logged, and nothing is
        disclosed (``vectors()`` discloses an encoder whose cutoff is not before ``as_of``)."""
        return self._source(source, VectorSource, "encoder_card").encoder

    # --- the measure cache's path (internal) -----------------------------------------------------

    def _cache_child(self) -> PointInTimeView:
        """A tracked child at this instant with a disclosure list of its own: what a cached computation in it
        reads and discloses can be stored, then merged here with ``_relog`` (on a miss and on a hit alike)."""
        child = self.at(self._as_of, track=True)
        child._ex_post = []
        return child

    def _system_read(self, r: AccessRecord) -> bool:
        """Whether a record reads a system-knowledge table (read latest, without the clock)."""
        if r.method not in ("series", "panel", "panel_first_known") or len(r.args) < 2:
            return False
        try:
            src = self._catalog.get(r.args[0])
        except QuantLabError:
            return False
        roles = getattr(src, "table_roles", None)
        return callable(roles) and roles().get(r.args[1]) == "system_knowledge"

    def _relog(self, records: Sequence[AccessRecord], disclosures: Sequence[str] = ()) -> None:
        """Log reads that a computation made in a view of the same catalog at the same instant, and merge its
        disclosures, as if made here: a measure cache that serves a stored value re-logs the reads that
        computed it, so the access logs (and the tree logs of tracked ancestors) are the same as on a
        computation. A record whose clock is after ``as_of`` is refused (``LookAheadError``
        ``[after_as_of]``), except a read of a system-knowledge table (read latest on purpose and disclosed).
        Re-logged chunk reads do not unlock ``vectors()``."""
        recs = tuple(records)
        for r in recs:
            if not isinstance(r, AccessRecord):
                raise QuantLabError("bad_args", f"_relog takes AccessRecords, got {type(r).__name__}")
            late = r.max_known_at is not None and not r.max_known_at <= self._as_of
            if late and not self._system_read(r):
                raise LookAheadError(
                    f"a {r.method} read with clock {r.max_known_at.isoformat()} is after as_of "
                    f"{self._as_of.isoformat()}",
                    code="after_as_of",
                )
        for x in disclosures:
            self._disclose(str(x))
        for r in recs:
            self._push(r)

    def _encoder_check(self, source: str, at: datetime) -> None:
        """What ``vectors()`` does about the encoder, judged at ``at`` instead of ``as_of``: refuse
        (``strict_encoder``) or disclose an encoder whose effective cutoff is on or after the UTC date of
        ``at``. A value computed at a decision for a document known at ``at`` is held to the document's
        clock, as one computed in the view at ``at``."""
        card = self._source(source, VectorSource, "vectors").encoder
        if card.effective_cutoff < ensure_utc(at, "at").date():
            return
        if self._strict_encoder:
            raise LookAheadError(
                f"{source}: encoder {card.model_id!r} has effective cutoff {card.effective_cutoff.isoformat()}, "
                f"not before the date of {at.isoformat()}",
                code="encoder_after_as_of",
            )
        self._disclose(f"{source}:encoder:{card.model_id}@{card.effective_cutoff.isoformat()}")

    # --- internals -------------------------------------------------------------------------------

    def _source(self, name: str, kind: type, method: str) -> Any:
        src = self._catalog.get(name)
        if not isinstance(src, kind):
            raise QuantLabError(
                "wrong_source_kind", f"{method}() needs a {kind.__name__}; {name!r} is a {type(src).__name__}"
            )
        return src

    def _visible(self, clocks: Sequence[datetime]) -> list[bool]:
        """The filter: which clocks are at or before ``as_of``."""
        return [c <= self._as_of for c in clocks]

    def _recheck(self, clocks: Sequence[datetime], what: str) -> None:
        """Defensive check on what is about to be returned; a late row here is a bug, never data."""
        late = [c for c in clocks if not c <= self._as_of]
        if late:
            raise LookAheadError(
                f"{what}: {len(late)} row(s) known after as_of {self._as_of.isoformat()} "
                f"(latest {max(late).isoformat()}) survived filtering"
            )

    def _disclose(self, item: str) -> None:
        if item not in self._ex_post:
            self._ex_post.append(item)

    def _record(self, method: str, args: tuple, n: int, clocks: Sequence[datetime]) -> None:
        top = max(clocks) if len(clocks) else None
        self._push(AccessRecord(method, args, n, top))

    def _push(self, rec: AccessRecord) -> None:
        if isinstance(rec.max_known_at, pd.Timestamp):
            rec = AccessRecord(rec.method, rec.args, rec.n_items, rec.max_known_at.to_pydatetime())
        self._log.append(rec)
        for sink in self._sinks:
            sink.append(rec)

    def _index(self, source: str, series_id: str, frame: SeriesFrame) -> SeriesIndex:
        cached = self._series_cache.get((source, series_id))
        if cached is None or cached[0] is not frame:
            cached = (frame, SeriesIndex(frame._df, frame.meta))
            self._series_cache[(source, series_id)] = cached
        return cached[1]

    def _doc_clock(self) -> Callable[[Document], datetime]:
        if self._basis == "released_at":
            return lambda d: d.released_at
        return lambda d: d.known_at.at

    def _visible_documents(self, source: str, method: str) -> list[Document]:
        src = self._source(source, TextSource, method)
        docs = src.documents()
        # Two versions under one doc_id would let chunks() serve a hidden version's text: refuse outright.
        ids = [d.doc_id for d in docs]
        if len(set(ids)) != len(ids):
            seen: set[str] = set()
            dup = sorted({i for i in ids if i in seen or seen.add(i)})
            raise QuantLabError(
                "duplicate_doc_id", f"{source}: document ids appear more than once: {dup[:5]}"
            )
        if self._basis == "released_at":
            clocks = [d.released_at for d in docs]
        else:
            clocks = [d.known_at.at for d in docs]
        return [d for d, ok in zip(docs, self._visible(clocks), strict=True) if ok]

    # --- public reads ----------------------------------------------------------------------------

    def documents(self, source: str, doc_type: str | None = None) -> list[Document]:
        """Documents visible at ``as_of`` under ``basis``, in source order, optionally of one ``doc_type``."""
        clock = self._doc_clock()
        out = self._visible_documents(source, "documents")
        if doc_type is not None:
            out = [d for d in out if d.doc_type == doc_type]
        clocks = [clock(d) for d in out]
        self._recheck(clocks, f"{source}: documents")
        self._record("documents", (source, doc_type), len(out), clocks)
        return out

    def chunks(self, source: str, doc_ids: Sequence[str]) -> list[Chunk]:
        """Chunks of the given documents, each of which must be visible under ``basis``.

        An id that is not visible raises ``LookAheadError`` whether the document is known later or not at
        all: telling the two apart would itself reveal the future. A source holding two documents under
        one id is refused (``[duplicate_doc_id]``), so a hidden later version is never served under a
        visible id. Chunks a source returns for documents not asked for are dropped. Served chunk ids
        unlock ``vectors()``.
        """
        wanted = _ids(doc_ids, "doc_ids")
        clock = self._doc_clock()
        asked = set(wanted)  # the visibility of the ids asked for is all this read needs
        visible = {d.doc_id: clock(d) for d in self._visible_documents(source, "chunks") if d.doc_id in asked}
        hidden = sorted(set(wanted) - set(visible))
        if hidden:
            raise LookAheadError(f"{source}: documents {hidden} are not visible at {self._as_of.isoformat()}")
        if not wanted:
            out: list[Chunk] = []
        else:
            out = [
                c
                for c in self._source(source, TextSource, "chunks").chunks(list(wanted))
                if c.doc_id in asked
            ]
        stray = sorted({c.doc_id for c in out} - set(visible))
        if stray:
            raise LookAheadError(f"{source}: chunks of documents {stray} survived filtering")
        clocks = [visible[c.doc_id] for c in out]
        self._recheck(clocks, f"{source}: chunks")
        self._served.update(c.chunk_id for c in out)
        self._record("chunks", (source, wanted), len(out), clocks)
        return out

    def series(self, source: str, series_id: str) -> SeriesFrame:
        """One table as a ``SeriesFrame``.

        Observation tables: every version with ``known_at <= as_of`` (use ``.asof`` for the latest).
        System-knowledge tables: returned whole, without the clock, and disclosed in ``ex_post_metadata``.

        A table with no visible row reads as the same empty ``SeriesFrame`` (required columns, no meta),
        and so does a series id the source does not know: a reader may not tell an unknown table from
        one whose rows all come after ``as_of``.
        """
        src = self._source(source, MarketSource, "series")
        role = src.table_roles().get(series_id)
        try:
            frame = src.series(series_id)
        except QuantLabError as e:
            if e.code != "unknown_series":
                raise
            self._record("series", (source, series_id), 0, [])
            return _empty_series()
        if role == "system_knowledge":
            self._disclose(f"{source}:{series_id}")
            df = frame.df
            self._record("series", (source, series_id), len(df), list(df["known_at"]))
            return frame
        kept = self._index(source, series_id, frame).visible(to_ns(self._as_of))
        top = kept["known_at"].max() if len(kept) else None
        if top is not None and not top <= self._as_of:
            self._recheck([top], f"{source}: series {series_id!r}")
        out = SeriesFrame._trusted(kept, meta=frame.meta) if len(kept) else _empty_series()
        self._push(AccessRecord("series", (source, series_id), len(kept), top))
        return out

    def series_since(self, source: str, series_id: str, after: datetime | None) -> SeriesFrame:
        """Rows of an observation table with ``after < known_at <= as_of`` (all visible rows when ``after`` is
        None), sorted by (known_at, valid_date, entity): the rows that became known in that window. A
        system-knowledge table has no stream and is refused (``[system_knowledge_stream]``)."""
        index, frame, args = self._stream_index(source, series_id, after)
        if index is None:
            self._push(AccessRecord("series_since", args, 0, None))
            return _empty_series()
        kept = index.since(None if after is None else to_ns(after), to_ns(self._as_of))
        top = kept["known_at"].max() if len(kept) else None
        if top is not None and not top <= self._as_of:
            self._recheck([top], f"{source}: series_since {series_id!r}")
        out = SeriesFrame._trusted(kept, meta=frame.meta) if len(kept) else _empty_series()
        self._push(AccessRecord("series_since", args, len(kept), top))
        return out

    def rows_since(
        self, source: str, series_id: str, after: datetime | None
    ) -> list[tuple[str, date, float, datetime, datetime]]:
        """The rows of ``series_since`` as (entity, valid_date, value, known_at, observed_at) tuples, in its order,
        with its refusals and its access record: the engine reads a few rows at each decision, where building a
        table costs far more than the rows. Clocks are cut to the microsecond."""
        index, _, args = self._stream_index(source, series_id, after)
        if index is None:
            self._push(AccessRecord("series_since", args, 0, None))
            return []
        as_of = to_ns(self._as_of)
        rows, top = index.rows(None if after is None else to_ns(after), as_of)
        if top is not None and top > as_of:
            self._recheck([pd.Timestamp(top, tz="UTC")], f"{source}: series_since {series_id!r}")
        self._push(AccessRecord("series_since", args, len(rows), rows[-1][3] if rows else None))
        return rows

    def _stream_index(
        self, source: str, series_id: str, after: datetime | None
    ) -> tuple[SeriesIndex | None, SeriesFrame | None, tuple]:
        """What a read of the rows known after ``after`` needs: the table's index and frame (``None`` for a series
        the source does not know) and the arguments its access record holds."""
        src = self._source(source, MarketSource, "series_since")
        if src.table_roles().get(series_id) == "system_knowledge":
            raise QuantLabError(
                "system_knowledge_stream",
                f"{source}:{series_id} is system knowledge (read latest with series()); it has no stream",
            )
        lo = None if after is None else ensure_utc(after, "after")
        args = (source, series_id, None if lo is None else lo.isoformat())
        try:
            frame = src.series(series_id)
        except QuantLabError as e:
            if e.code != "unknown_series":
                raise
            return None, None, args
        return self._index(source, series_id, frame), frame, args

    def panel(
        self,
        source: str,
        series_id: str,
        *,
        entities: Sequence[str] | None = None,
        start: date | None = None,
        end: date | None = None,
    ) -> pd.DataFrame:
        """The latest version known at ``as_of`` of each (entity, valid_date): index ``valid_date`` (sorted
        dates), columns ``entity`` (sorted), float values, NaN where a cell has no row. Only dates and
        entities with a visible row inside the filters appear. A system-knowledge table is read latest and
        disclosed, as in ``series``."""
        src = self._source(source, MarketSource, "panel")
        ents = None if entities is None else _ids(entities, "entities")
        args = (source, series_id, ents, start, end)
        try:
            frame = src.series(series_id)
        except QuantLabError as e:
            if e.code != "unknown_series":
                raise
            self._push(AccessRecord("panel", args, 0, None))
            return pd.DataFrame(
                index=pd.Index([], dtype=object, name="valid_date"), columns=pd.Index([], name="entity")
            )
        index = self._index(source, series_id, frame)
        if src.table_roles().get(series_id) == "system_knowledge":
            self._disclose(f"{source}:{series_id}")
            limit = int(index.known_sorted[-1]) if len(index.known_sorted) else to_ns(self._as_of)
        else:
            limit = to_ns(self._as_of)
        out, top_ns = index.panel(limit, None if ents is None else list(ents), start, end)
        top = None if top_ns is None else pd.Timestamp(top_ns, tz="UTC").to_pydatetime()
        self._push(AccessRecord("panel", args, int(out.notna().to_numpy().sum()), top))
        return out

    def panel_first_known(
        self,
        source: str,
        series_id: str,
        *,
        entities: Sequence[str] | None = None,
        start: date | None = None,
        end: date | None = None,
    ) -> pd.DataFrame:
        """The instant each cell of ``panel`` was first known (int64 ns since the epoch; ``np.iinfo("int64").max``
        where a cell has no row), among the rows known at ``as_of``: what a reader that met the rows one by one saw
        first. Logged as its own read (``panel_first_known``). A system-knowledge table is read latest and
        disclosed, as in ``panel``, its instants clamped to ``as_of`` (a later arrival is never revealed)."""
        src = self._source(source, MarketSource, "panel")
        ents = None if entities is None else _ids(entities, "entities")
        args = (source, series_id, ents, start, end)
        empty = pd.DataFrame(
            index=pd.Index([], dtype=object, name="valid_date"), columns=pd.Index([], name="entity")
        )
        try:
            frame = src.series(series_id)
        except QuantLabError as e:
            if e.code != "unknown_series":
                raise
            self._push(AccessRecord("panel_first_known", args, 0, None))
            return empty
        index = self._index(source, series_id, frame)
        now = to_ns(self._as_of)
        system = src.table_roles().get(series_id) == "system_knowledge"
        if system:
            self._disclose(f"{source}:{series_id}")
            limit = int(index.known_sorted[-1]) if len(index.known_sorted) else now
        else:
            limit = now
        out = index.first_known(limit, None if ents is None else list(ents), start, end)
        none = np.iinfo("int64").max
        arr = out.to_numpy(dtype=np.int64)
        if system and arr.size:
            arr = np.where(arr == none, none, np.minimum(arr, now))
            out = pd.DataFrame(arr, index=out.index, columns=out.columns)
        filled = arr != none
        top = pd.Timestamp(int(arr[filled].max()), tz="UTC").to_pydatetime() if filled.any() else None
        self._push(AccessRecord("panel_first_known", args, int(filled.sum()), top))
        return out

    def events(self, source: str, event_type: str) -> list[Event]:
        """Events of one type with ``event_known_at(e) <= as_of``, in source order.

        A type with no visible event reads as ``[]``, including a type the source does not know (a view
        of a truncated catalog cannot tell the two apart, and neither may a reader). A visible event may
        carry ``doc_ids`` of documents not yet visible; ``chunks()`` refuses those ids.
        """
        src = self._source(source, EventSource, "events")
        try:
            evs = src.events(event_type)
        except QuantLabError as e:
            if e.code != "unknown_event_type":
                raise
            evs = []
        out = [e for e, ok in zip(evs, self._visible([event_known_at(e) for e in evs]), strict=True) if ok]
        clocks = [event_known_at(e) for e in out]
        self._recheck(clocks, f"{source}: events {event_type!r}")
        self._record("events", (source, event_type), len(out), clocks)
        return out

    def vectors(self, source: str, chunk_ids: Sequence[str]) -> np.ndarray:
        """float32 rows for ``chunk_ids``, in that order, each a chunk id this view served via ``chunks()``.

        Refused: an id not served (``LookAheadError`` ``[unserved_chunk]``), a served id missing from the
        set (``[unknown_chunk_id]``), and, with ``strict_encoder``, an encoder whose effective cutoff is on
        or after the UTC date of ``as_of`` (``LookAheadError`` ``[encoder_after_as_of]``: a cutoff day may
        include that whole day); without it, that encoder is disclosed.
        """
        wanted = _ids(chunk_ids, "chunk_ids")
        src = self._source(source, VectorSource, "vectors")
        card = src.encoder
        ex_post = card.effective_cutoff >= self._as_of.date()
        if ex_post and self._strict_encoder:
            raise LookAheadError(
                f"{source}: encoder {card.model_id!r} has effective cutoff {card.effective_cutoff.isoformat()}, "
                f"not before the date of as_of {self._as_of.isoformat()}",
                code="encoder_after_as_of",
            )
        unserved = [c for c in wanted if c not in self._served]
        if unserved:
            raise LookAheadError(
                f"{source}: chunk ids {sorted(set(unserved))[:5]} were not served by this view's chunks()",
                code="unserved_chunk",
            )
        es = src.load()
        cached = self._vector_index.get(source)
        if cached is None or cached[0] is not es:
            cached = (es, {c: i for i, c in enumerate(es.chunk_ids)})
            self._vector_index[source] = cached
        index = cached[1]
        missing = [c for c in wanted if c not in index]
        if missing:
            raise QuantLabError("unknown_chunk_id", f"{source}: no vectors for chunk ids {missing[:5]}")
        rows = np.asarray(es.vectors, dtype=np.float32)[np.asarray([index[c] for c in wanted], dtype=np.intp)]
        if ex_post:
            self._disclose(f"{source}:encoder:{card.model_id}@{card.effective_cutoff.isoformat()}")
        self._record("vectors", (source, wanted), len(wanted), [])
        return rows
