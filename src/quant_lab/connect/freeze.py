"""The frozen folder: its two files, what they hold, and the check that neither changed.

- ``prices.parquet``: the ``SeriesFrame`` columns. Series ``close`` (raw closes), ``dividends`` (cash per share
  held at the ex-date, after that day's split) and ``splits`` (new shares per old share), dated by session. These
  are the engine's ``price`` conventions with ``dividend_basis: post_split``.
- ``freeze.json``: the sheet blocks that read it, the coverage, the notes, the sha256 of ``prices.parquet`` and
  the sha256 of all of that. It holds no path of the machine and no reading time, so the same data gives the
  same hash.

``Frozen.sources`` names ``prices.parquet`` relative to the frozen folder: a sheet using it is written in that
folder, or its catalog is built with that folder as the base.

The engine refuses two actions of one kind landing on one session, and a dividend moved across a split.
``merged_actions`` settles both here: an action dated on a day without a session takes effect at the next
session, dividends of one session are summed and split factors multiplied.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar

__all__ = ["FREEZE_FILE", "PRICES_FILE", "CoverageRow", "Frozen", "load_frozen"]

FREEZE_SCHEMA = "quant-lab/frozen/v1"
FREEZE_FILE = "freeze.json"
PRICES_FILE = "prices.parquet"
EARLIER_FILE = "freeze.json.earlier"  # an earlier freeze.json, set aside while a new read is under way
SOURCE = "prices"  # the name of the source in the sheet
INSTRUMENT_CLASS = "asset"  # the name of the instrument class in the sheet

_TIME = pa.timestamp("us", tz="UTC")
_SCHEMA = pa.schema(
    [
        ("series_id", pa.string()),
        ("entity", pa.string()),
        ("valid_date", pa.date32()),
        ("observed_at", _TIME),
        ("known_at", _TIME),
        ("known_at_kind", pa.string()),
        ("known_at_basis", pa.string()),
        ("value", pa.float64()),
    ]
)


@dataclass(frozen=True)
class CoverageRow:
    """What was found for one instrument asked: ``entity`` is its name in the data (None when not found),
    ``origin`` where it comes from (``file``, ``store:<source codes>``, ``live:<source code>``),
    ``missing_sessions`` the sessions between ``first`` and ``last`` without a price, ``note`` the reason it is
    missing or what to know about it."""

    asked: str
    found: bool
    entity: str | None
    origin: str
    first: date | None
    last: date | None
    sessions: int
    missing_sessions: int
    note: str | None


@dataclass(frozen=True)
class Frozen:
    """A frozen folder: the sheet's ``sources`` and ``instruments`` blocks, the entities, the coverage and the
    notes to show. ``sha256`` identifies all of it, the prices included."""

    folder: Path
    sha256: str
    sources: dict
    instruments: dict
    entities: tuple[str, ...]
    coverage: tuple[CoverageRow, ...]
    notes: tuple[str, ...]


class Row(NamedTuple):
    """One value to freeze, dated by session."""

    series_id: str
    entity: str
    session: date
    known_at: datetime
    known_at_kind: str
    known_at_basis: str
    value: float


class Sessions:
    """A calendar's session lookups, one computation per date."""

    def __init__(self, calendar: str) -> None:
        self.calendar = TradingCalendar(calendar)
        self.name = calendar
        self._at: dict[date, date] = {}

    def at(self, d: date) -> date:
        """``d`` when it is a session, else the next session."""
        out = self._at.get(d)
        if out is None:
            out = self._at[d] = d if self.calendar.is_session(d) else self.calendar.next_session(d)
        return out

    def close(self, d: date) -> datetime:
        return self.calendar.close_utc(d)

    def missing(self, days: Iterable[date]) -> int:
        """The sessions between the first and the last of ``days`` (all sessions) that are not in it."""
        have = set(days)
        return len(self.calendar.sessions_in_range(min(have), max(have))) - len(have) if have else 0


def merged_actions(rows: Iterable[tuple[date, Row]], sessions: Sessions) -> list[Row]:
    """Action rows ``(ex-date, row)`` as one value per entity, series, session and instant.

    A dividend is per share held at its own ex-date: moved past a split dated between that date and the session,
    it is divided by the split factor, and known once the split is. Several actions of one kind on one session
    become versions, each the sum (dividends) or the product (splits) of those known by then."""
    groups: dict[tuple[str, date], list[tuple[date, Row]]] = {}
    for ex, r in rows:
        groups.setdefault((r.entity, sessions.at(ex)), []).append((ex, r))
    out: list[Row] = []
    for (_entity, session), group in groups.items():
        splits = [(ex, r) for ex, r in group if r.series_id == "splits"]
        for sid in ("dividends", "splits"):
            parts = []
            for ex, r in group:
                if r.series_id != sid:
                    continue
                if sid == "dividends":
                    later = [s for x, s in splits if x > ex]
                    if later:
                        r = r._replace(
                            value=r.value / math.prod(s.value for s in later),
                            known_at=max(r.known_at, *(s.known_at for s in later)),
                        )
                parts.append(r._replace(session=session))
            parts.sort(key=lambda r: r.known_at)
            for i, r in enumerate(parts):
                if i + 1 < len(parts) and parts[i + 1].known_at == r.known_at:
                    continue  # the last row of an instant carries the whole of it
                values = [p.value for p in parts[: i + 1]]
                out.append(r._replace(value=math.fsum(values) if sid == "dividends" else math.prod(values)))
    return out


def rows_table(rows: Iterable[Row], sessions: Sessions) -> pa.Table:
    """The rows as a ``prices.parquet`` table: observed at the session's close, or when known if that is earlier
    (an action is announced before its ex-date)."""
    rows = sorted(rows, key=lambda r: (r.series_id, r.entity, r.session, r.known_at))
    return pa.table(
        {
            "series_id": [r.series_id for r in rows],
            "entity": [r.entity for r in rows],
            "valid_date": [r.session for r in rows],
            "observed_at": [min(sessions.close(r.session), r.known_at) for r in rows],
            "known_at": [r.known_at for r in rows],
            "known_at_kind": [r.known_at_kind for r in rows],
            "known_at_basis": [r.known_at_basis for r in rows],
            "value": [r.value for r in rows],
        },
        schema=_SCHEMA,
    )


def _json_bytes(body: Mapping[str, Any]) -> bytes:
    return (json.dumps(body, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def parquet_bytes(table: pa.Table) -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    return sink.getvalue().to_pybytes()


def check_folder(out: str | Path) -> Path:
    """The folder of a new freeze; ``[bad_out_dir]`` when it is a file, or holds a ``prices.parquet`` no freeze
    wrote. It changes nothing there: a freeze refused before it saves anything leaves an earlier one whole."""
    folder = Path(out)
    if os.path.lexists(folder) and not folder.is_dir():
        raise QuantLabError("bad_out_dir", f"{folder.name!r} is a file: give a folder")
    ours = (folder / FREEZE_FILE).exists() or (folder / EARLIER_FILE).exists()
    if (folder / PRICES_FILE).exists() and not ours:
        raise QuantLabError(
            "bad_out_dir",
            f"the folder {folder.name!r} already holds a {PRICES_FILE} this command did not write: give another folder",
        )
    return folder


def set_earlier_aside(folder: Path) -> None:
    """Rename an earlier ``freeze.json`` once a new freeze has saved something: if it then stops, ``load_frozen``
    refuses the folder instead of giving the earlier data."""
    if (folder / FREEZE_FILE).exists():
        os.replace(folder / FREEZE_FILE, folder / EARLIER_FILE)


def write_frozen(
    folder: Path,
    table: pa.Table,
    *,
    calendar: str,
    currency: str,
    entities: Iterable[str],
    coverage: Iterable[CoverageRow],
    notes: Iterable[str],
) -> Frozen:
    """Write both files (``freeze.json`` first: a stop between the two leaves a folder ``load_frozen`` refuses)
    and return what they hold."""
    data = parquet_bytes(table)
    held = set(table["series_id"].to_pylist())
    block: dict[str, Any] = {"kind": "price", "source": SOURCE, "currency": currency, "close": "close"}
    if "dividends" in held:
        block |= {"dividends": "dividends", "dividend_basis": "post_split"}
    if "splits" in held:
        block["splits"] = "splits"
    body = {
        "schema": FREEZE_SCHEMA,
        "calendar": calendar,
        "sources": {SOURCE: {"kind": "files", "name": "series", "config": {"path": PRICES_FILE}}},
        "instruments": {INSTRUMENT_CLASS: block},
        "entities": list(entities),
        "coverage": [
            asdict(c) | {k: v.isoformat() if (v := getattr(c, k)) else None for k in ("first", "last")}
            for c in coverage
        ],
        "notes": list(notes),
        "files": {PRICES_FILE: {"sha256": _sha(data), "rows": table.num_rows}},
    }
    body["sha256"] = _sha(_json_bytes(body))
    folder.mkdir(parents=True, exist_ok=True)
    write_atomic(folder / FREEZE_FILE, _json_bytes(body))
    write_atomic(folder / PRICES_FILE, data)
    (folder / EARLIER_FILE).unlink(missing_ok=True)
    return _frozen(folder, body)


def _frozen(folder: Path, body: Mapping[str, Any]) -> Frozen:
    def day(v: str | None) -> date | None:
        return None if v is None else date.fromisoformat(v)

    return Frozen(
        folder=folder,
        sha256=body["sha256"],
        sources=body["sources"],
        instruments=body["instruments"],
        entities=tuple(body["entities"]),
        coverage=tuple(
            CoverageRow(**(c | {"first": day(c["first"]), "last": day(c["last"])})) for c in body["coverage"]
        ),
        notes=tuple(body["notes"]),
    )


def load_frozen(folder: str | Path) -> Frozen:
    """The ``Frozen`` a folder holds. ``[not_frozen]`` when it is not one; ``[frozen_changed]`` when a byte of
    ``freeze.json`` or ``prices.parquet`` moved since it was written, or one of them is missing."""
    folder = Path(folder)
    try:
        raw = (folder / FREEZE_FILE).read_bytes()
    except OSError:
        raise QuantLabError("not_frozen", f"the folder {folder.name!r} holds no {FREEZE_FILE}") from None

    def changed(what: str) -> QuantLabError:
        return QuantLabError("frozen_changed", f"{what} since the data was frozen: freeze it again")

    try:
        body = json.loads(raw)
        stated = body["sha256"]
        content = {k: v for k, v in body.items() if k != "sha256"}
        ok = (
            body["schema"] == FREEZE_SCHEMA
            and _json_bytes(body) == raw
            and _sha(_json_bytes(content)) == stated
        )
        expected = body["files"][PRICES_FILE]["sha256"]
    except (ValueError, KeyError, TypeError):
        ok = False
    if not ok:
        raise changed(f"{FREEZE_FILE} changed")
    try:
        data = (folder / PRICES_FILE).read_bytes()
    except OSError:
        raise changed(f"{PRICES_FILE} is missing or cannot be read") from None
    if _sha(data) != expected:
        raise changed(f"{PRICES_FILE} changed")
    return _frozen(folder, body)


def plural(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def as_day(value: Any, what: str) -> date | None:
    """``start`` or ``end`` as a plain date."""
    if value is None or (isinstance(value, date) and not isinstance(value, datetime)):
        return value
    raise QuantLabError("bad_period", f"{what} must be a date, got {type(value).__name__}")


def check_period(start: date | None, end: date | None) -> None:
    if start is not None and end is not None and start > end:
        raise QuantLabError("bad_period", f"start {start} is after end {end}")


def as_names(instruments: Any) -> list[str]:
    """Instruments asked, stripped, each once, in order."""
    given = [instruments] if isinstance(instruments, str) else list(instruments)
    if not all(isinstance(i, str) and i.strip() for i in given):
        raise QuantLabError("bad_instruments", "every instrument must be a name, not empty")
    names = list(dict.fromkeys(i.strip() for i in given))
    if not names:
        raise QuantLabError("bad_instruments", "name at least one instrument")
    return names


def utc_now() -> datetime:
    return pd.Timestamp.now(tz="UTC").to_pydatetime()
