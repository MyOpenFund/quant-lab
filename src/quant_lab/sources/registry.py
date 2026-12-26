"""Source registry and the catalog with its point-in-time views.

``Catalog.truncated(t)`` and ``Catalog.with_future_rows(t, rng)`` return wrapping views; the wrapped
sources are never changed. Both act on observations only: documents (by ``known_at``), observation
tables (by ``known_at``, every version kept) and events (by ``event_known_at``: ``event_time``, or the
later known_at of the document an event is derived from). System-knowledge tables
pass through untouched.

Vector sources also pass through both views unchanged. Vectors are a lookup keyed by ``chunk_id``, not
observations with a clock: point-in-time filtering happens through the chunk ids that the truncated text
source serves, so a point-in-time reader must look vectors up only by chunk ids it was served.

A table of exits has no clock: it is cut by its ``exit_day``, at a date the caller may give (``exits_before``).
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from importlib.metadata import entry_points
from typing import Any

import numpy as np
import pandas as pd

from quant_lab.data.records import Chunk, Document, EntityRef, Event, KnownAt
from quant_lab.data.series import SeriesFrame
from quant_lab.errors import LookAheadError, QuantLabError
from quant_lab.pit.knownat import ensure_utc
from quant_lab.sources.base import (
    EVENT_KNOWN_AT_ATTR,
    EventSource,
    ExitRow,
    ExitSource,
    MarketSource,
    SnapshotInput,
    TableRole,
    TextSource,
    VectorSource,
    event_known_at,
    source_inputs,
)
from quant_lab.sources.files import (
    FileDocuments,
    FileEvents,
    FileExits,
    FileSeries,
    FileVectors,
    chunk_document,
)

__all__ = ["ENTRY_POINT_GROUP", "Catalog", "get_source", "register_source"]

ENTRY_POINT_GROUP = "quant_lab.sources"
FUTURE_BASIS = "adversarial_future_row"
# Future rows land between 1 second and about 400 days after t.
_MAX_FUTURE_SECONDS = 400 * 86400
# Rows anchored on t [OURS]: for up to FUTURE_ANCHOR_ENTITIES entities visible at t (a sample when more), new
# versions of their last FUTURE_ANCHOR_DATES valid dates on or before t's date and one backfill of a free date
# in the FUTURE_BACKFILL_DAYS before it, known within FUTURE_ANCHOR_SECONDS after t.
FUTURE_ANCHOR_ENTITIES = 50
FUTURE_ANCHOR_DATES = 3
FUTURE_BACKFILL_DAYS = 10
FUTURE_ANCHOR_SECONDS = 7 * 86400

_REGISTRY: dict[str, Callable[..., Any]] = {}


def register_source(kind: str, name: str, factory: Callable[..., Any]) -> None:
    """Register ``factory`` under ``"<kind>.<name>"``; a later registration replaces an earlier one."""
    _REGISTRY[f"{kind}.{name}"] = factory


def get_source(kind: str, name: str, **config: Any) -> Any:
    """Build a source by name, from the registry or else from the ``quant_lab.sources`` entry points."""
    key = f"{kind}.{name}"
    factory = _REGISTRY.get(key)
    if factory is None:
        for ep in entry_points(group=ENTRY_POINT_GROUP):
            if ep.name == key:
                factory = ep.load()
                break
    if factory is None:
        raise QuantLabError("unknown_source", f"no source registered as {key!r}")
    return factory(**config)


register_source("files", "documents", FileDocuments)
register_source("files", "series", FileSeries)
register_source("files", "events", FileEvents)
register_source("files", "vectors", FileVectors)
register_source("files", "exits", FileExits)


# --- views ------------------------------------------------------------------------------------


def _view_input(
    label: str, t: datetime, rows: int, max_known_at: datetime | None, extra: str = ""
) -> SnapshotInput:
    sha = hashlib.sha256(f"{label}|{t.isoformat()}|{extra}".encode()).hexdigest()
    return SnapshotInput(f"{label}@{t.isoformat()}", sha, rows, max_known_at)


class _View:
    """A wrapper over a source: its inputs are the inner source's, then its own (``_own_inputs``), on each basis
    (``fingerprint``, ``disk_fingerprint``, ``read_fingerprint``: see ``sources.base.source_inputs``)."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.name = inner.name
        self.licence = inner.licence

    def _own_inputs(self) -> list[SnapshotInput]:
        return []

    def fingerprint(self) -> list[SnapshotInput]:
        return [*self._inner.fingerprint(), *self._own_inputs()]

    def disk_fingerprint(self) -> list[SnapshotInput]:
        return [*source_inputs(self._inner, "disk"), *self._own_inputs()]

    def read_fingerprint(self) -> list[SnapshotInput]:
        return [*source_inputs(self._inner, "read"), *self._own_inputs()]


def _unique_documents(src: TextSource, name: str) -> list[Document]:
    """The source's documents, refusing ids that appear more than once (a hidden later version would
    otherwise share its id, and its chunks, with a visible one)."""
    docs = src.documents()
    counts = Counter(d.doc_id for d in docs)
    dup = sorted(k for k, v in counts.items() if v > 1)
    if dup:
        raise QuantLabError("duplicate_doc_id", f"{name}: document ids appear more than once: {dup[:5]}")
    return docs


class _TruncatedText(_View):
    def __init__(self, inner: TextSource, t: datetime) -> None:
        super().__init__(inner)
        self._t = t

    def documents(self) -> list[Document]:
        return [d for d in _unique_documents(self._inner, self.name) if d.known_at.at <= self._t]

    def chunks(self, doc_ids: Sequence[str] | None = None) -> list[Chunk]:
        """Chunks of visible documents only; chunks the inner source returns for any other id are dropped."""
        kept = [d.doc_id for d in self.documents()]
        if doc_ids is None:
            wanted = kept
        else:
            late = sorted(set(doc_ids) - set(kept))
            if late:
                raise LookAheadError(f"{self.name}: documents {late} are not known at {self._t.isoformat()}")
            wanted = list(doc_ids)
        allowed = set(wanted)
        return [c for c in self._inner.chunks(wanted) if c.doc_id in allowed]

    def _own_inputs(self) -> list[SnapshotInput]:
        docs = self.documents()
        times = [d.known_at.at for d in docs]
        view = _view_input("truncated", self._t, len(docs), max(times) if times else None)
        return [view]


class _TruncatedMarket(_View):
    def __init__(self, inner: MarketSource, t: datetime) -> None:
        super().__init__(inner)
        self._t = t

    def series_ids(self) -> list[str]:
        return self._inner.series_ids()

    def table_roles(self) -> dict[str, TableRole]:
        return self._inner.table_roles()

    def system_knowledge_reasons(self) -> dict[str, str]:
        return self._inner.system_knowledge_reasons()

    def series(self, series_id: str) -> SeriesFrame:
        frame = self._inner.series(series_id)
        if self._inner.table_roles().get(series_id) == "system_knowledge":
            return frame
        memo = self.__dict__.setdefault("_memo", {})
        cached = memo.get(series_id)
        if cached is not None and cached[0] is frame:
            return cached[1]  # the same object each time, so a view family keeps its series index
        df = frame._df  # a subset of a normalised frame is normalised: no copy, no second pass
        out = SeriesFrame._trusted(
            df[df["known_at"] <= pd.Timestamp(self._t)].reset_index(drop=True), frame.meta
        )
        memo[series_id] = (frame, out)
        return out

    def _own_inputs(self) -> list[SnapshotInput]:
        rows, times = 0, []
        for sid in self.series_ids():
            f = self.series(sid)
            rows += len(f.df)
            if (m := f.max_known_at()) is not None:
                times.append(m)
        return [
            _view_input("truncated", self._t, rows, max(times) if times else None),
        ]


class _TruncatedEvents(_View):
    """Events usable at t: ``event_known_at(e) <= t`` (event_time, or later for document-derived events)."""

    def __init__(self, inner: EventSource, t: datetime) -> None:
        super().__init__(inner)
        self._t = t

    def _kept(self) -> dict[str, list[Event]]:
        out: dict[str, list[Event]] = {}
        for et in self._inner.event_types():
            evs = [e for e in self._inner.events(et) if event_known_at(e) <= self._t]
            if evs:
                out[et] = evs
        return out

    def event_types(self) -> list[str]:
        return sorted(self._kept())

    def events(self, event_type: str) -> list[Event]:
        kept = self._kept()
        if event_type not in kept:
            raise QuantLabError(
                "unknown_event_type",
                f"{self.name}: no event type {event_type!r} known at {self._t.isoformat()}",
            )
        return kept[event_type]

    def _own_inputs(self) -> list[SnapshotInput]:
        evs = [e for v in self._kept().values() for e in v]
        times = [event_known_at(e) for e in evs]
        view = _view_input("truncated", self._t, len(evs), max(times) if times else None)
        return [view]


def _future_times(
    t: datetime, rng: np.random.Generator, n: int, horizon: int = _MAX_FUTURE_SECONDS
) -> list[datetime]:
    """``n`` distinct times strictly after ``t``, within ``horizon`` seconds; the random microseconds keep them
    off round instants."""
    seconds = np.sort(rng.choice(horizon - 1, size=n, replace=False) + 1)
    micros = rng.integers(1, 1_000_000, size=n)
    return [t + timedelta(seconds=int(s), microseconds=int(m)) for s, m in zip(seconds, micros, strict=True)]


def _future_digest(items: Sequence[Any]) -> str:
    return hashlib.sha256(repr(items).encode()).hexdigest()


class _FutureText(_View):
    def __init__(self, inner: TextSource, t: datetime, rng: np.random.Generator, n: int) -> None:
        super().__init__(inner)
        self._t = t
        base = _unique_documents(inner, inner.name)
        taken = {d.doc_id for d in base}
        entities = sorted({d.entity for d in base}, key=lambda e: (e.scheme, e.value)) or [
            EntityRef("future", "x")
        ]
        types = sorted({d.doc_type for d in base}) or ["future"]
        self._future: list[Document] = []
        for i, when in enumerate(_future_times(t, rng, n)):
            doc_id = f"future_{i:04d}"
            while doc_id in taken:
                doc_id = "_" + doc_id
            words = " ".join(f"w{int(x)}" for x in rng.integers(0, 10_000, size=8))
            self._future.append(
                Document(
                    doc_id=doc_id,
                    entity=entities[int(rng.integers(len(entities)))],
                    doc_type=types[int(rng.integers(len(types)))],
                    released_at=when,
                    known_at=KnownAt(when, "published", FUTURE_BASIS),
                    parts={"text": words},
                    meta={"adversarial": True},
                )
            )
        self._future_ids = {d.doc_id for d in self._future}

    def documents(self) -> list[Document]:
        return [*self._inner.documents(), *self._future]

    def chunks(self, doc_ids: Sequence[str] | None = None) -> list[Chunk]:
        if doc_ids is None:
            return [*self._inner.chunks(), *(c for d in self._future for c in chunk_document(d))]
        inner_ids = [x for x in doc_ids if x not in self._future_ids]
        out = self._inner.chunks(inner_ids) if inner_ids else []
        wanted = set(doc_ids)
        return [*out, *(c for d in self._future if d.doc_id in wanted for c in chunk_document(d))]

    def _own_inputs(self) -> list[SnapshotInput]:
        view = _view_input(
            "future_rows",
            self._t,
            len(self._future),
            self._future[-1].known_at.at if self._future else None,
            _future_digest(self._future),
        )
        return [view]


def _future_keys(
    df: pd.DataFrame, t: datetime, rng: np.random.Generator, n: int
) -> tuple[list[str], list[Any]]:
    """Keys for ``n`` future rows: half re-version existing (entity, valid_date) keys, the rest are new
    valid dates (backfills before t and dates after the last one) for existing entities, and the last
    row always belongs to a new entity (universe look-ahead)."""
    keys = list(dict.fromkeys(zip(df["entity"], df["valid_date"], strict=True)))
    entities = sorted(set(df["entity"])) or ["future_entity"]
    taken = set(keys)
    new_entity = "future_entity"
    while new_entity in entities:
        new_entity = "_" + new_entity
    out: list[tuple[str, Any]] = []
    n_old = n // 2 if keys else 0
    for i in rng.integers(len(keys), size=n_old) if keys else []:
        out.append(keys[int(i)])
    anchor = max(df["valid_date"]) if len(df) else t.date()
    while len(out) < n - 1:
        ent = entities[int(rng.integers(len(entities)))]
        day = anchor + timedelta(days=int(rng.integers(-3650, 400)))
        if (ent, day) not in taken:
            taken.add((ent, day))
            out.append((ent, day))
    out.append((new_entity, anchor + timedelta(days=int(rng.integers(-3650, 400)))))
    return [k[0] for k in out], [k[1] for k in out]


def _anchored_keys(df: pd.DataFrame, t: datetime, rng: np.random.Generator) -> tuple[list[str], list[Any]]:
    """Keys of the rows anchored on ``t`` (see ``FUTURE_ANCHOR_ENTITIES``): re-versions of the last valid dates
    on or before ``t``'s date of each sampled entity visible at ``t``, and one recent backfill each."""
    day = t.date()
    vd = df["valid_date"]
    before = (vd <= day).to_numpy(dtype=bool)
    vis = df.loc[(df["known_at"] <= pd.Timestamp(t)).to_numpy(dtype=bool) & before, ["entity", "valid_date"]]
    if vis.empty:
        return [], []
    ents = sorted(set(vis["entity"]))
    if len(ents) > FUTURE_ANCHOR_ENTITIES:
        ents = sorted(str(x) for x in rng.choice(ents, size=FUTURE_ANCHOR_ENTITIES, replace=False))
    vis = vis[vis["entity"].isin(ents)].drop_duplicates().sort_values(["entity", "valid_date"], kind="stable")
    last = vis.groupby("entity", sort=True).tail(FUTURE_ANCHOR_DATES)
    out_e, out_d = [str(e) for e in last["entity"]], list(last["valid_date"])
    lo = day - timedelta(days=FUTURE_BACKFILL_DAYS)
    near = df.loc[before & (vd >= lo).to_numpy(dtype=bool), ["entity", "valid_date"]]
    taken = set(zip(near["entity"], near["valid_date"], strict=True))
    for e in ents:
        free = [
            x
            for x in (day - timedelta(days=i) for i in range(FUTURE_BACKFILL_DAYS + 1))
            if (e, x) not in taken
        ]
        if free:
            out_e.append(e)
            out_d.append(free[int(rng.integers(len(free)))])
    return out_e, out_d


class _FutureMarket(_View):
    def __init__(self, inner: MarketSource, t: datetime, rng: np.random.Generator, n: int) -> None:
        super().__init__(inner)
        self._t = t
        self._frames: dict[str, SeriesFrame] = {}
        self._rows: dict[str, pd.DataFrame] = {}
        roles = inner.table_roles()
        for sid in inner.series_ids():
            if roles.get(sid, "observations") != "observations":
                continue
            frame = inner.series(sid)
            df = frame.df
            entities, dates = _future_keys(df, t, rng, n)
            times = _future_times(t, rng, n)
            near_e, near_d = _anchored_keys(df, t, rng)
            if near_e:
                entities, dates = entities + near_e, dates + near_d
                times = times + _future_times(t, rng, len(near_e), FUTURE_ANCHOR_SECONDS)
            rows = pd.DataFrame(
                {
                    "series_id": sid,
                    "entity": entities,
                    "valid_date": dates,
                    "observed_at": times,
                    "known_at": times,
                    "known_at_kind": "published",
                    "known_at_basis": FUTURE_BASIS,
                    "value": rng.normal(0.0, 1e6, size=len(entities)),
                }
            )
            self._rows[sid] = rows
            # string columns go through object and back, so each is one contiguous array again: a column
            # concatenated in pieces makes every later row take much slower
            strings = {c: df[c].dtype for c in df.columns if isinstance(df[c].dtype, pd.StringDtype)}
            both = pd.concat([df.astype(dict.fromkeys(strings, object)), rows], ignore_index=True)
            self._frames[sid] = SeriesFrame.from_frame(both.astype(strings), meta=frame.meta)

    def series_ids(self) -> list[str]:
        return self._inner.series_ids()

    def table_roles(self) -> dict[str, TableRole]:
        return self._inner.table_roles()

    def system_knowledge_reasons(self) -> dict[str, str]:
        return self._inner.system_knowledge_reasons()

    def series(self, series_id: str) -> SeriesFrame:
        if series_id in self._frames:
            return self._frames[series_id]
        return self._inner.series(series_id)

    def _own_inputs(self) -> list[SnapshotInput]:
        # the inner fingerprint identifies the base rows: the digest covers the injected ones
        digest = _future_digest([(sid, r.to_csv(index=False)) for sid, r in sorted(self._rows.items())])
        times = [m for f in self._frames.values() if (m := f.max_known_at()) is not None]
        view = _view_input(
            "future_rows",
            self._t,
            sum(len(f.df) for f in self._frames.values()),
            max(times) if times else None,
            digest,
        )
        return [view]


class _FutureEvents(_View):
    def __init__(self, inner: EventSource, t: datetime, rng: np.random.Generator, n: int) -> None:
        super().__init__(inner)
        self._t = t
        self._future: dict[str, list[Event]] = {}
        for et in inner.event_types():
            base = inner.events(et)
            taken = {e.event_id for e in base}
            entities = sorted({e.entity for e in base}, key=lambda e: (e.scheme, e.value)) or [
                EntityRef("future", "x")
            ]
            evs = []
            for i, when in enumerate(_future_times(t, rng, n)):
                event_id = f"future_{i:04d}"
                while event_id in taken:
                    event_id = "_" + event_id
                # The first injected event happens at t but is known only later (a late-known event).
                event_time, attrs = (
                    (t, {"adversarial": True, EVENT_KNOWN_AT_ATTR: when})
                    if i == 0
                    else (
                        when,
                        {"adversarial": True},
                    )
                )
                evs.append(
                    Event(et, event_id, entities[int(rng.integers(len(entities)))], event_time, (), attrs)
                )
            self._future[et] = evs

    def event_types(self) -> list[str]:
        return self._inner.event_types()

    def events(self, event_type: str) -> list[Event]:
        return sorted(
            [*self._inner.events(event_type), *self._future.get(event_type, [])],
            key=lambda e: (e.event_time, e.event_id),
        )

    def _own_inputs(self) -> list[SnapshotInput]:
        evs = [e for et in sorted(self._future) for e in self._future[et]]
        times = [event_known_at(e) for e in evs]
        view = _view_input(
            "future_rows", self._t, len(evs), max(times) if times else None, _future_digest(evs)
        )
        return [view]


class _TruncatedExits(_View):
    """The rows whose exit day is before ``day``."""

    def __init__(self, inner: ExitSource, t: datetime, day: date) -> None:
        super().__init__(inner)
        self._t, self._day = t, day

    def exit_rows(self) -> tuple[ExitRow, ...]:
        return tuple(r for r in self._inner.exit_rows() if r.exit_day < self._day)

    def _own_inputs(self) -> list[SnapshotInput]:
        rows = self.exit_rows()
        return [_view_input("truncated", self._t, len(rows), None, self._day.isoformat())]


class _FutureExits(_View):
    """The rows whose exit day is on or after ``day`` get another reason and an extreme measured return. None is
    added: an added row could sit too close to a real one and refuse an honest run."""

    def __init__(self, inner: ExitSource, t: datetime, day: date, rng: np.random.Generator) -> None:
        super().__init__(inner)
        self._t = t
        self._rows = tuple(
            r
            if r.exit_day < day
            else replace(
                r,
                reason="failure" if r.reason == "takeover" else "takeover",
                ret=float(rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 0.95)),
                basis="measured",
                source=FUTURE_BASIS,
            )
            for r in inner.exit_rows()
        )

    def exit_rows(self) -> tuple[ExitRow, ...]:
        return self._rows

    def _own_inputs(self) -> list[SnapshotInput]:
        return [_view_input("future_rows", self._t, len(self._rows), None, _future_digest(self._rows))]


def _wrap(name: str, src: Any, text: Callable, market: Callable, events: Callable, exits: Callable) -> Any:
    if isinstance(src, TextSource):
        return text(src)
    if isinstance(src, MarketSource):
        return market(src)
    if isinstance(src, EventSource):
        return events(src)
    if isinstance(src, ExitSource):
        return exits(src)
    if isinstance(src, VectorSource):
        # A lookup keyed by chunk_id: point-in-time filtering happens through the chunk ids served by
        # the truncated text source, so the vectors themselves pass through unchanged.
        return src
    raise QuantLabError(
        "unsupported_source", f"source {name!r} has no point-in-time view yet ({type(src).__name__})"
    )


class Catalog:
    """Named sources. The views it returns wrap the sources; they never change them."""

    def __init__(self, sources: Mapping[str, object]) -> None:
        self._sources = dict(sources)

    def names(self) -> list[str]:
        return list(self._sources)

    def get(self, name: str) -> Any:
        if name not in self._sources:
            raise QuantLabError("unknown_source", f"catalog has no source {name!r}")
        return self._sources[name]

    def truncated(self, t: datetime, *, exits_before: date | None = None) -> Catalog:
        """View known at ``t``: observations with ``known_at`` after ``t`` removed (events: ``event_known_at``).

        Vector sources are returned unchanged: they are a lookup keyed by ``chunk_id``, and point-in-time
        filtering happens through the chunk ids the truncated text source serves; readers must look
        vectors up only by those served ids. A table of exits keeps the rows whose ``exit_day`` is before
        ``exits_before`` (default: ``t``'s UTC date; a caller with a calendar gives the last session closed at ``t``).
        """
        t = ensure_utc(t, "t")
        day = exits_before if exits_before is not None else t.astimezone(UTC).date()
        return Catalog(
            {
                n: _wrap(
                    n,
                    s,
                    lambda x: _TruncatedText(x, t),
                    lambda x: _TruncatedMarket(x, t),
                    lambda x: _TruncatedEvents(x, t),
                    lambda x: _TruncatedExits(x, t, day),
                )
                for n, s in self._sources.items()
            }
        )

    def with_future_rows(
        self,
        t: datetime,
        rng: np.random.Generator | int,
        n: int = 20,
        *,
        exits_before: date | None = None,
    ) -> Catalog:
        """View with ``n`` adversarial rows per observation table, each known strictly after ``t``.

        Each text source gets ``n`` new documents. Each observation table gets ``n`` rows with extreme
        values: half new versions of existing (entity, valid_date) keys, the rest new valid dates
        (backfills and later dates) for existing entities, the last one for a new entity. It also gets rows
        anchored on ``t``, with extreme values too: for each entity visible at ``t`` (at most
        ``FUTURE_ANCHOR_ENTITIES``, a sample when more), new versions of its last ``FUTURE_ANCHOR_DATES``
        valid dates on or before ``t``'s date and one backfill of a free date in the
        ``FUTURE_BACKFILL_DAYS`` before it, known within ``FUTURE_ANCHOR_SECONDS`` after ``t``. Each event type
        gets ``n`` new events, the first with ``event_time = t`` but ``attrs["known_at"]`` after ``t``.
        System-knowledge tables and vector sources (a lookup keyed by ``chunk_id``, filtered through the
        chunk ids the text sources serve) are untouched. In a table of exits, the rows from ``exits_before`` on
        (as in ``truncated``) get another reason and an extreme return; none is added.
        """
        t = ensure_utc(t, "t")
        day = exits_before if exits_before is not None else t.astimezone(UTC).date()
        if n < 1:
            raise QuantLabError("bad_config", f"n must be at least 1, got {n}")
        gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        return Catalog(
            {
                name: _wrap(
                    name,
                    s,
                    lambda x: _FutureText(x, t, gen, n),
                    lambda x: _FutureMarket(x, t, gen, n),
                    lambda x: _FutureEvents(x, t, gen, n),
                    lambda x: _FutureExits(x, t, day, gen),
                )
                for name, s in self._sources.items()
            }
        )
