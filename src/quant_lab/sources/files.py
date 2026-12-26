"""File sources: documents (JSONL), series (Parquet or CSV), events (JSONL or derived from documents),
vectors (an embedding-set directory) and exits (Parquet or CSV: why each share left the market).

Readers never drop a malformed row silently. Each row a reader refuses (naive time, ``released_at`` after
``known_at``, unknown ``date_precision``, missing field, duplicate id) is listed by ``problems()`` as
``"<code>: <file> <where>: <message>"``, and reads that would include it refuse with that code. The
shared contract suite reports ``problems()`` as contract failures.

Rows dropped on purpose (exclusion list, imprecise dates without opt-in) are counted by ``dropped()``.

Every file is read once: its bytes are hashed and parsed from the same bytes, so ``fingerprint()`` names the
data the source serves. ``fingerprint()`` first checks that the disk still holds those bytes and refuses with
``[source_changed]`` when it does not (a file edited after the source read it: rebuild the source);
``disk_fingerprint()`` hashes the disk as it stands, for ``verify_snapshot``.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from quant_lab.data.records import Chunk, Document, EntityRef, Event, KnownAt, chunk_id_for
from quant_lab.data.series import SeriesFrame
from quant_lab.encode.cards import EncoderCard
from quant_lab.encode.store import INDEX_FILE, META_FILE, VECTORS_FILE, EmbeddingSet, load_embedding_set
from quant_lab.errors import QuantLabError
from quant_lab.pit.knownat import ensure_utc
from quant_lab.sources.base import EVENT_KNOWN_AT_ATTR, ExitRow, SnapshotInput, TableRole

__all__ = [
    "DATE_PRECISIONS",
    "EXIT_BASES",
    "EXIT_REASONS",
    "FileDocuments",
    "FileEvents",
    "FileExits",
    "FileSeries",
    "FileVectors",
]

DATE_PRECISIONS = ("day", "month", "year", "undated", "placeholder")
DOC_FIELDS = ("doc_id", "entity", "doc_type", "released_at", "known_at", "known_at_kind", "known_at_basis")
EVENT_FIELDS = ("event_type", "event_id", "entity", "event_time")
EXIT_COLUMNS = ("entity", "exit_day", "reason", "return", "basis", "source")
EXIT_REASONS = ("takeover", "move", "failure", "unknown")
EXIT_BASES = ("measured", "assumed")
DEFAULT_LICENCE = "unspecified"
_PARAGRAPH = re.compile(r"\n\s*\n")


def _existing(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_file():
        raise QuantLabError("source_not_found", f"no file at {p.name!r}")
    return p


def _disk_bytes(path: Path) -> bytes:
    """The file's bytes now; ``[source_not_found]`` when it is gone (also when deleted while being read)."""
    try:
        return path.read_bytes()
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError) as e:
        raise QuantLabError(
            "source_not_found", f"no file at {path.name!r} (it was read once, it is gone now)"
        ) from e


def _sha256(path: Path) -> str:
    return hashlib.sha256(_disk_bytes(path)).hexdigest()


def _read_hashed(path: Path) -> tuple[bytes, str]:
    """The file's bytes and their sha256: the source parses these bytes, and its fingerprint is this hash."""
    data = path.read_bytes()
    return data, hashlib.sha256(data).hexdigest()


def _stat(path: Path) -> tuple[int, int] | None:
    """(size, modification time in ns) of a file, ``None`` when it is gone."""
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_size, st.st_mtime_ns


def _check_disk(path: Path, loaded: str) -> str:
    """``loaded`` when the disk still holds the bytes the source read, else ``[source_changed]`` (a file gone is
    ``[source_not_found]``)."""
    now = _sha256(path)
    if now != loaded:
        raise QuantLabError(
            "source_changed",
            f"{path.name} changed (sha256 {loaded[:12]} when read, {now[:12]} now) since the source read it: the run "
            "would not be the data it fingerprints; rebuild the catalog to read the file again",
        )
    return loaded


def _parse_time(value: Any, field: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError as e:
            raise QuantLabError("bad_datetime", f"{field}: cannot read {value!r}") from e
    if not isinstance(value, datetime):
        raise QuantLabError("bad_datetime", f"{field}: expected an ISO 8601 time, got {value!r}")
    return ensure_utc(value, field)


def _require(row: dict, fields: Sequence[str]) -> None:
    missing = [f for f in fields if row.get(f) in (None, "")]
    if missing:
        raise QuantLabError("missing_field", f"missing {missing}")


def _entity(value: Any) -> EntityRef:
    if not isinstance(value, dict) or not value.get("scheme") or not value.get("value"):
        raise QuantLabError("bad_entity", f"entity must be {{scheme, value}}, got {value!r}")
    return EntityRef(str(value["scheme"]), str(value["value"]))


def _text(data: bytes) -> str:
    """The file's text as ``Path.read_text`` reads it (UTF-8, universal newlines)."""
    return io.TextIOWrapper(io.BytesIO(data), encoding="utf-8").read()


def _read_jsonl(data: bytes) -> list[tuple[int, Any]]:
    """(line number, parsed row or the QuantLabError) for every non-blank line of the file's bytes."""
    rows: list[tuple[int, Any]] = []
    for n, line in enumerate(_text(data).splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as e:
            row = QuantLabError("bad_json", str(e))
        if not isinstance(row, dict | QuantLabError):
            row = QuantLabError("bad_json", "a row must be a JSON object")
        rows.append((n, row))
    return rows


def _problem(e: QuantLabError, where: str) -> str:
    return f"{e.code}: {where}: {e.message}"


def _refuse(problems: list[str], what: str) -> None:
    if problems:
        code = problems[0].split(":", 1)[0]
        raise QuantLabError(code, f"{what} has {len(problems)} refused row(s): " + "; ".join(problems))


def _max_time(times: Sequence[datetime]) -> datetime | None:
    return max(times) if times else None


class FileDocuments:
    """Documents from a JSONL file, one object per line.

    Fields: ``doc_id``, ``entity`` (``{scheme, value}``), ``doc_type``, ``released_at``, ``known_at``,
    ``known_at_kind``, ``known_at_basis``, ``text`` or ``parts`` (``{name: text}``), and optionally
    ``date_precision`` in ``DATE_PRECISIONS`` (``day`` when absent). Other fields go to ``meta``.

    Documents listed in ``exclusions`` (YAML list of ``{doc_id, reason, reference}``) are always dropped;
    documents whose ``date_precision`` is not ``day`` are dropped unless ``allow_imprecise``.
    """

    def __init__(
        self,
        path: str | Path,
        exclusions: str | Path | None = None,
        allow_imprecise: bool = False,
        *,
        name: str | None = None,
        licence: str = DEFAULT_LICENCE,
    ) -> None:
        self._path = _existing(path)
        self._exclusions_path = _existing(exclusions) if exclusions is not None else None
        self._exclusions_sha: str | None = None
        self._excluded = self._read_exclusions() if self._exclusions_path else {}
        self.allow_imprecise = allow_imprecise
        self.name = name or self._path.stem
        self.licence = licence
        self._docs: list[Document] = []
        self._problems: list[str] = []
        self._dropped = {"excluded": 0, "imprecise": 0}
        self._read()

    def _read_exclusions(self) -> dict[str, str]:
        assert self._exclusions_path is not None
        data, self._exclusions_sha = _read_hashed(self._exclusions_path)
        entries = yaml.safe_load(_text(data)) or []
        if not isinstance(entries, list):
            raise QuantLabError(
                "bad_exclusions", "the exclusion file must be a list of {doc_id, reason, reference}"
            )
        out: dict[str, str] = {}
        for i, e in enumerate(entries):
            if not isinstance(e, dict) or not str(e.get("doc_id") or "").strip():
                raise QuantLabError("bad_exclusions", f"entry {i} has no doc_id")
            if not str(e.get("reason") or "").strip():
                raise QuantLabError("bad_exclusions", f"entry {i} ({e['doc_id']!r}) has no reason")
            out[str(e["doc_id"])] = str(e["reason"])
        return out

    def _read(self) -> None:
        seen: set[str] = set()
        data, self._sha = _read_hashed(self._path)
        for n, row in _read_jsonl(data):
            where = f"{self._path.name} line {n}"
            if isinstance(row, QuantLabError):
                self._problems.append(_problem(row, where))
                continue
            if str(row.get("doc_id")) in self._excluded:
                self._dropped["excluded"] += 1
                continue
            try:
                precision = row.get("date_precision") or "day"
                if precision not in DATE_PRECISIONS:
                    raise QuantLabError(
                        "bad_date_precision",
                        f"date_precision must be one of {DATE_PRECISIONS}, got {precision!r}",
                    )
                doc = self._document(row, precision)
                if doc.doc_id in seen:
                    raise QuantLabError("duplicate_doc_id", f"doc_id {doc.doc_id!r} appears twice")
            except QuantLabError as e:
                self._problems.append(_problem(e, where))
                continue
            seen.add(doc.doc_id)
            if precision != "day" and not self.allow_imprecise:
                self._dropped["imprecise"] += 1
                continue
            self._docs.append(doc)

    @staticmethod
    def _document(row: dict, precision: str) -> Document:
        _require(row, DOC_FIELDS)
        if row.get("parts"):
            parts = row["parts"]
            if not isinstance(parts, dict) or not all(isinstance(v, str) for v in parts.values()):
                raise QuantLabError("bad_parts", "parts must map part names to text")
            parts = {str(k): v for k, v in parts.items()}
        elif isinstance(row.get("text"), str) and row["text"]:
            parts = {"text": row["text"]}
        else:
            raise QuantLabError("missing_field", "a document needs text or parts")
        known = KnownAt(
            _parse_time(row["known_at"], "known_at"), row["known_at_kind"], str(row["known_at_basis"])
        )
        meta = {k: v for k, v in row.items() if k not in (*DOC_FIELDS, "text", "parts", "date_precision")}
        meta["date_precision"] = precision
        return Document(
            doc_id=str(row["doc_id"]),
            entity=_entity(row["entity"]),
            doc_type=str(row["doc_type"]),
            released_at=_parse_time(row["released_at"], "released_at"),
            known_at=known,
            parts=parts,
            meta=meta,
        )

    def problems(self) -> list[str]:
        return list(self._problems)

    def dropped(self) -> dict[str, int]:
        return dict(self._dropped)

    def documents(self) -> list[Document]:
        _refuse(self._problems, self._path.name)
        return list(self._docs)

    def chunks(self, doc_ids: Sequence[str] | None = None) -> list[Chunk]:
        """One chunk per paragraph (blank-line separated) of each part, in document then part order."""
        docs = self.documents()
        if doc_ids is not None:
            wanted = set(doc_ids)
            unknown = sorted(wanted - {d.doc_id for d in docs})
            if unknown:
                raise QuantLabError("unknown_doc_id", f"{self.name}: no document {unknown}")
            docs = [d for d in docs if d.doc_id in wanted]
        return [c for d in docs for c in chunk_document(d)]

    def _inputs(self, sha: Any) -> list[SnapshotInput]:
        out = [
            SnapshotInput(
                self._path.name,
                sha(self._path, self._sha),
                len(self._docs),
                _max_time([d.known_at.at for d in self._docs]),
            )
        ]
        if self._exclusions_path is not None:
            out.append(
                SnapshotInput(
                    self._exclusions_path.name,
                    sha(self._exclusions_path, self._exclusions_sha),
                    len(self._excluded),
                    None,
                )
            )
        return out

    def fingerprint(self) -> list[SnapshotInput]:
        """The hashes of the bytes read; ``[source_changed]`` when the disk no longer holds them."""
        return self._inputs(_check_disk)

    def disk_fingerprint(self) -> list[SnapshotInput]:
        """``fingerprint()`` with the files hashed as they stand on disk."""
        return self._inputs(lambda p, _: _sha256(p))

    def read_fingerprint(self) -> list[SnapshotInput]:
        """``fingerprint()`` without the disk check: the hashes of the bytes read."""
        return self._inputs(lambda _, loaded: loaded)


def chunk_document(doc: Document) -> list[Chunk]:
    out: list[Chunk] = []
    for part, text in (doc.parts or {}).items():
        paras = [p.strip() for p in _PARAGRAPH.split(text) if p.strip()]
        out.extend(
            Chunk(chunk_id_for(doc.doc_id, part, i, p), doc.doc_id, part, i, p) for i, p in enumerate(paras)
        )
    return out


class FileSeries:
    """Series from a Parquet or CSV file holding the ``SeriesFrame`` columns; one table per ``series_id``.

    Every table is an ``observations`` table unless it is a key of ``system_knowledge`` (table -> reason
    it may be read latest without the clock; see docs/POINT_IN_TIME.md).
    """

    def __init__(
        self,
        path: str | Path,
        system_knowledge: dict[str, str] | None = None,
        *,
        name: str | None = None,
        licence: str = DEFAULT_LICENCE,
    ) -> None:
        self._path = _existing(path)
        self.name = name or self._path.stem
        self.licence = licence
        self._system_knowledge = dict(system_knowledge or {})
        self._frames: dict[str, SeriesFrame] = {}
        self._errors: dict[str, QuantLabError] = {}
        self._file_error: QuantLabError | None = None
        self._problems: list[str] = []
        self._rows = 0
        self._read()

    def _load(self) -> pd.DataFrame:
        suffix = self._path.suffix.lower()
        if suffix not in (".parquet", ".csv"):
            raise QuantLabError("bad_format", f"{self._path.name}: expected .parquet or .csv")
        data, self._sha = _read_hashed(self._path)
        if suffix == ".parquet":
            return pd.read_parquet(io.BytesIO(data))
        return pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)

    def _read(self) -> None:
        df = self._load()
        self._rows = len(df)
        if "series_id" not in df.columns:
            self._file_error = QuantLabError("missing_column", "no series_id column")
            self._problems.append(_problem(self._file_error, self._path.name))
            return
        blank = df["series_id"].isna() | (df["series_id"].astype(str).str.strip() == "")
        if blank.any():
            self._file_error = QuantLabError("missing_key", f"{int(blank.sum())} row(s) have no series_id")
            self._problems.append(_problem(self._file_error, self._path.name))
        for sid, group in df[~blank].groupby("series_id", sort=True):
            sid = str(sid)
            try:
                g = group.copy()
                for col in ("observed_at", "known_at"):
                    if col in g.columns:
                        g[col] = [_parse_time(v, col) if isinstance(v, str) else v for v in g[col]]
                self._frames[sid] = SeriesFrame.from_frame(g.reset_index(drop=True))
            except QuantLabError as e:
                self._errors[sid] = e
                self._problems.append(_problem(e, f"{self._path.name} series {sid!r}"))

    def problems(self) -> list[str]:
        return list(self._problems)

    def series_ids(self) -> list[str]:
        return sorted([*self._frames, *self._errors])

    def series(self, series_id: str) -> SeriesFrame:
        if self._file_error is not None:
            e = self._file_error
            raise QuantLabError(e.code, f"{self._path.name}: {e.message}")
        if series_id in self._errors:
            e = self._errors[series_id]
            raise QuantLabError(e.code, f"{self._path.name} series {series_id!r}: {e.message}")
        if series_id not in self._frames:
            raise QuantLabError("unknown_series", f"{self.name}: no series {series_id!r}")
        return self._frames[series_id]

    def table_roles(self) -> dict[str, TableRole]:
        return {
            sid: "system_knowledge" if sid in self._system_knowledge else "observations"
            for sid in self.series_ids()
        }

    def system_knowledge_reasons(self) -> dict[str, str]:
        return dict(self._system_knowledge)

    def _inputs(self, sha: str) -> list[SnapshotInput]:
        times = [t for f in self._frames.values() if (t := f.max_known_at()) is not None]
        return [SnapshotInput(self._path.name, sha, self._rows, _max_time(times))]

    def fingerprint(self) -> list[SnapshotInput]:
        """The hash of the bytes read; ``[source_changed]`` when the disk no longer holds them."""
        return self._inputs(_check_disk(self._path, self._sha))

    def disk_fingerprint(self) -> list[SnapshotInput]:
        """``fingerprint()`` with the file hashed as it stands on disk."""
        return self._inputs(_sha256(self._path))

    def read_fingerprint(self) -> list[SnapshotInput]:
        """``fingerprint()`` without the disk check: the hash of the bytes read."""
        return self._inputs(self._sha)


class FileEvents:
    """Events from a JSONL file, or derived from documents.

    JSONL fields: ``event_type``, ``event_id``, ``entity`` (``{scheme, value}``), ``event_time``, optional
    ``doc_ids`` (list) and ``attrs`` (object). Derived from documents: ``event_type`` = ``doc_type``,
    ``event_id`` = ``doc_id``, ``event_time`` = ``released_at``, ``doc_ids`` = ``(doc_id,)``, and
    ``attrs["known_at"]`` = the document's known_at, so a point-in-time view serves the event only once
    the document is known (``event_known_at``). Raw JSONL rows may not set ``attrs.known_at``.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        from_documents: FileDocuments | None = None,
        *,
        name: str | None = None,
        licence: str | None = None,
    ) -> None:
        if (path is None) == (from_documents is None):
            raise QuantLabError("bad_config", "FileEvents needs exactly one of path or from_documents")
        self._path = _existing(path) if path is not None else None
        self._docs = from_documents
        if from_documents is not None:
            self.name = name or f"{from_documents.name}_events"
            self.licence = licence or from_documents.licence
        else:
            assert self._path is not None
            self.name = name or self._path.stem
            self.licence = licence or DEFAULT_LICENCE
        self._events: list[Event] = []
        self._problems: list[str] = []
        self._sha = ""
        if self._path is not None:
            self._read()

    def _read(self) -> None:
        assert self._path is not None
        seen: set[tuple[str, str]] = set()
        data, self._sha = _read_hashed(self._path)
        for n, row in _read_jsonl(data):
            where = f"{self._path.name} line {n}"
            try:
                if isinstance(row, QuantLabError):
                    raise row
                _require(row, EVENT_FIELDS)
                attrs = row.get("attrs") or {}
                if not isinstance(attrs, dict):
                    raise QuantLabError("bad_attrs", "attrs must be an object")
                if EVENT_KNOWN_AT_ATTR in attrs:
                    raise QuantLabError("reserved_attr", f"attrs.{EVENT_KNOWN_AT_ATTR} is reserved")
                ev = Event(
                    event_type=str(row["event_type"]),
                    event_id=str(row["event_id"]),
                    entity=_entity(row["entity"]),
                    event_time=_parse_time(row["event_time"], "event_time"),
                    doc_ids=tuple(str(x) for x in row.get("doc_ids") or ()),
                    attrs=attrs,
                )
                key = (ev.event_type, ev.event_id)
                if key in seen:
                    raise QuantLabError("duplicate_event_id", f"event {key} appears twice")
            except QuantLabError as e:
                self._problems.append(_problem(e, where))
                continue
            seen.add(key)
            self._events.append(ev)

    def _all(self) -> list[Event]:
        if self._docs is not None:
            return [
                Event(
                    d.doc_type,
                    d.doc_id,
                    d.entity,
                    d.released_at,
                    (d.doc_id,),
                    {EVENT_KNOWN_AT_ATTR: d.known_at.at},
                )
                for d in self._docs.documents()
            ]
        _refuse(self._problems, self._path.name if self._path else self.name)
        return list(self._events)

    def problems(self) -> list[str]:
        return self._docs.problems() if self._docs is not None else list(self._problems)

    def event_types(self) -> list[str]:
        return sorted({e.event_type for e in self._all()})

    def events(self, event_type: str) -> list[Event]:
        out = [e for e in self._all() if e.event_type == event_type]
        if not out and event_type not in self.event_types():
            raise QuantLabError("unknown_event_type", f"{self.name}: no event type {event_type!r}")
        return sorted(out, key=lambda e: (e.event_time, e.event_id))

    def _inputs(self, sha: str) -> list[SnapshotInput]:
        assert self._path is not None
        return [
            SnapshotInput(
                self._path.name, sha, len(self._events), _max_time([e.event_time for e in self._events])
            )
        ]

    def fingerprint(self) -> list[SnapshotInput]:
        """The hash of the bytes read (the documents' for derived events); ``[source_changed]`` when the disk no
        longer holds them."""
        if self._docs is not None:
            return self._docs.fingerprint()
        assert self._path is not None
        return self._inputs(_check_disk(self._path, self._sha))

    def disk_fingerprint(self) -> list[SnapshotInput]:
        """``fingerprint()`` with the files hashed as they stand on disk."""
        if self._docs is not None:
            return self._docs.disk_fingerprint()
        assert self._path is not None
        return self._inputs(_sha256(self._path))

    def read_fingerprint(self) -> list[SnapshotInput]:
        """``fingerprint()`` without the disk check: the hashes of the bytes read."""
        if self._docs is not None:
            return self._docs.read_fingerprint()
        assert self._path is not None
        return self._inputs(self._sha)


class FileVectors:
    """Vectors from a directory written by ``save_embedding_set`` (``vectors.npy``, ``index.parquet``,
    ``meta.json`` with the encoder card).

    The set is read and its hashes checked when the source is built: a missing directory is refused with
    ``[source_not_found]``, a missing file or a hash difference with the ``load_embedding_set`` codes. A
    set is all-or-nothing (its hashes cover every row), so it has no per-row ``problems()``.
    ``load()`` returns the same set each time; its vectors are read-only. The three files are read once, hashed
    and parsed from those bytes: ``load()`` and ``fingerprint()`` refuse with ``[source_changed]`` once the disk
    no longer holds them.
    """

    def __init__(
        self, directory: str | Path, *, name: str | None = None, licence: str = DEFAULT_LICENCE
    ) -> None:
        self._dir = Path(directory)
        if not self._dir.is_dir():
            raise QuantLabError("source_not_found", f"no directory at {self._dir.name!r}")
        files: dict[str, bytes] = {}
        self._shas: dict[str, str] = {}
        self._stats: dict[str, tuple[int, int] | None] = {}
        for n in (INDEX_FILE, META_FILE, VECTORS_FILE):
            if (self._dir / n).is_file():
                self._stats[n] = _stat(self._dir / n)
                files[n], self._shas[n] = _read_hashed(self._dir / n)
        self._set = load_embedding_set(self._dir, files=files)
        del files
        self.name = name or self._dir.name
        self.licence = licence
        self.encoder: EncoderCard = self._set.card

    def load(self) -> EmbeddingSet:
        """The set read at construction; ``[source_changed]`` once the disk no longer holds its files. A view
        loads the set at every read, so ``load()`` checks each file's size and modification time and hashes it
        again only when they moved (a touched file with the same bytes keeps its new size and time: hashed once);
        ``fingerprint()`` hashes every file in full."""
        for n, st in self._stats.items():
            now = _stat(self._dir / n)
            if now != st:
                _check_disk(self._dir / n, self._shas[n])
                self._stats[n] = now
        return self._set

    def _inputs(self, sha: Any) -> list[SnapshotInput]:
        n_rows = len(self._set.chunk_ids)
        rows = {INDEX_FILE: n_rows, META_FILE: 1, VECTORS_FILE: n_rows}
        return [SnapshotInput(n, sha(self._dir / n, self._shas[n]), rows[n], None) for n in sorted(rows)]

    def fingerprint(self) -> list[SnapshotInput]:
        """One input per backing file (sorted by name), the hashes of the bytes read; vectors carry no known_at."""
        return self._inputs(_check_disk)

    def disk_fingerprint(self) -> list[SnapshotInput]:
        """``fingerprint()`` with the files hashed as they stand on disk."""
        return self._inputs(lambda p, _: _sha256(p))

    def read_fingerprint(self) -> list[SnapshotInput]:
        """``fingerprint()`` without the disk check: the hashes of the bytes read."""
        return self._inputs(lambda _, loaded: loaded)


def _blank(v: Any) -> bool:
    return v is None or v is pd.NaT or (isinstance(v, str) and not v.strip())


def _exit_row(row: dict[str, Any]) -> ExitRow:
    def bad(message: str) -> QuantLabError:
        return QuantLabError("bad_exit_row", message)

    for c in ("entity", "exit_day", "reason", "basis", "source"):
        if _blank(row[c]) or (isinstance(row[c], float) and math.isnan(row[c])):
            raise bad(f"no {c}")
    day = row["exit_day"]
    if isinstance(day, datetime):
        day = day.date()
    if not isinstance(day, date):
        try:
            day = date.fromisoformat(str(day).strip())
        except ValueError:
            raise bad(f"exit_day must be an ISO date (the last session traded), got {day!r}") from None
    reason, basis = str(row["reason"]).strip(), str(row["basis"]).strip()
    if reason not in EXIT_REASONS:
        raise bad(f"reason must be one of {EXIT_REASONS}, got {reason!r}")
    if basis not in EXIT_BASES:
        raise bad(f"basis must be one of {EXIT_BASES}, got {basis!r}")
    raw, ret = row["return"], None
    if not _blank(raw) and not (not isinstance(raw, str) and pd.isna(raw)):
        try:
            if isinstance(raw, str) and "_" in raw:
                raise ValueError(raw)
            ret = float(raw)
        except (TypeError, ValueError):
            raise bad(f"return must be a number, got {raw!r}") from None
        if not math.isfinite(ret):
            raise bad(f"return must be finite, got {raw!r}")
        if ret < -1.0:
            raise bad(f"return {ret:g} is below -1 (everything lost): write a decimal, not a percent")
    if reason == "move" and ret not in (None, 0.0):
        raise bad(f"a move is not an exit: its return is 0 or empty, got {ret:g}")
    if reason == "unknown" and basis == "measured":
        raise bad("unknown cannot be measured: a measured return has a reason, give it")
    if basis == "measured" and ret is None:
        raise bad("a measured row needs a return")
    return ExitRow(str(row["entity"]).strip(), day, reason, ret, basis, str(row["source"]).strip())


class FileExits:
    """Why each share left the market, from a Parquet or CSV file with the columns ``EXIT_COLUMNS``, one row per
    exit (``sources.base.ExitRow``). Refused rows are ``bad_exit_row`` and, for two rows of one entity on one day,
    ``duplicate_exit``. The table is outcome data without a clock: the point-in-time view never serves it."""

    def __init__(self, path: str | Path, *, name: str | None = None, licence: str = DEFAULT_LICENCE) -> None:
        self._path = _existing(path)
        self.name = name or self._path.stem
        self.licence = licence
        self._rows: tuple[ExitRow, ...] = ()
        self._problems: list[str] = []
        self._read()

    def _read(self) -> None:
        suffix = self._path.suffix.lower()
        if suffix not in (".parquet", ".csv"):
            raise QuantLabError("bad_format", f"{self._path.name}: expected .parquet or .csv")
        data, self._sha = _read_hashed(self._path)
        if suffix == ".parquet":
            df = pd.read_parquet(io.BytesIO(data))
            header, rows = list(df.columns), []
            if set(EXIT_COLUMNS) <= set(header):  # a Parquet row is numbered as if under a header line
                header = list(EXIT_COLUMNS)
                columns = [df[c].astype(object).tolist() for c in header]
                rows = list(enumerate(zip(*columns, strict=True), 2))
            self._n = len(df)
        else:
            reader = csv.reader(io.StringIO(_text(data).removeprefix("\ufeff"), newline=""))
            header = [c.strip() for c in next(reader, [])]
            rows = [(reader.line_num, v) for v in reader if v]
            self._n = len(rows)
        missing = [c for c in EXIT_COLUMNS if c not in header]
        if missing:
            e = QuantLabError("missing_column", f"no column {missing}")
            self._problems.append(_problem(e, self._path.name))
            return
        seen: dict[tuple[str, date], ExitRow] = {}
        for n, values in rows:
            try:
                if len(values) != len(header):
                    raise QuantLabError(
                        "bad_exit_row",
                        f"{len(values)} field(s) under a header of {len(header)}: quote a comma",
                    )
                r = _exit_row(dict(zip(header, values, strict=True)))
                if (r.entity, r.exit_day) in seen:
                    raise QuantLabError("duplicate_exit", f"{r.entity!r} leaves twice on {r.exit_day}")
            except QuantLabError as e:
                self._problems.append(_problem(e, f"{self._path.name} line {n}"))
                continue
            seen[(r.entity, r.exit_day)] = r
        self._rows = tuple(seen[k] for k in sorted(seen))

    def problems(self) -> list[str]:
        return list(self._problems)

    def exit_rows(self) -> tuple[ExitRow, ...]:
        """The rows, by entity then day."""
        _refuse(self._problems, self._path.name)
        return self._rows

    def _inputs(self, sha: str) -> list[SnapshotInput]:
        return [SnapshotInput(self._path.name, sha, self._n, None)]

    def fingerprint(self) -> list[SnapshotInput]:
        """The hash of the bytes read; ``[source_changed]`` when the disk no longer holds them."""
        return self._inputs(_check_disk(self._path, self._sha))

    def disk_fingerprint(self) -> list[SnapshotInput]:
        """``fingerprint()`` with the file hashed as it stands on disk."""
        return self._inputs(_sha256(self._path))

    def read_fingerprint(self) -> list[SnapshotInput]:
        """``fingerprint()`` without the disk check: the hash of the bytes read."""
        return self._inputs(self._sha)
