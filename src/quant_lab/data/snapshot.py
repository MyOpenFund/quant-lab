"""Data snapshots: a manifest of every input a catalog reads, to pin and re-check a run.

Each input is named ``"<catalog source name>/<input name>"``; input names are file names or view labels,
never paths, so a manifest carries no host path. ``snapshot_id`` is the sha256 of the canonical JSON of
the sorted inputs, so the same data gives the same id whenever it is taken.

An input carries the roles of its source's tables other than ``observations`` (``SnapshotInput.roles``), so a
catalog that reads a table as system knowledge has another id than one that reads it on the clock. A manifest
writes ``roles`` only when there are some: an input without them keeps the id it had before roles were recorded.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from quant_lab.errors import QuantLabError
from quant_lab.pit.knownat import ensure_utc
from quant_lab.sources.base import INPUT_BASES, InputBasis, SnapshotInput, source_inputs

__all__ = [
    "FORMAT",
    "MANIFEST_FILE",
    "DataSnapshot",
    "catalog_fingerprint",
    "collect_inputs",
    "create_snapshot",
    "input_dict",
    "inputs_snapshot_id",
    "read_snapshot",
    "verify_snapshot",
]

MANIFEST_FILE = "manifest.json"
FORMAT = "quant-lab/snapshot/v1"


@dataclass(frozen=True)
class DataSnapshot:
    snapshot_id: str
    created_at: datetime
    inputs: list[SnapshotInput]

    def __post_init__(self) -> None:
        object.__setattr__(self, "created_at", ensure_utc(self.created_at, "snapshot created_at"))
        object.__setattr__(self, "inputs", list(self.inputs))


def input_dict(i: SnapshotInput) -> dict[str, Any]:
    """One input as the manifest writes it (name, sha256, rows, latest known-at in UTC, and ``roles`` as
    ``[[table, role], ...]`` only when non-empty)."""
    out: dict[str, Any] = {
        "name": i.name,
        "sha256": i.sha256,
        "rows": i.rows,
        "max_known_at": i.max_known_at.astimezone(UTC).isoformat() if i.max_known_at else None,
    }
    if i.roles:
        out["roles"] = [[t, r] for t, r in i.roles]
    return out


def _input_from(d: dict[str, Any]) -> SnapshotInput:
    known = d["max_known_at"]
    return SnapshotInput(
        d["name"],
        d["sha256"],
        int(d["rows"]),
        ensure_utc(datetime.fromisoformat(known), f"input {d['name']!r} max_known_at") if known else None,
        tuple((str(t), str(r)) for t, r in d.get("roles", ())),
    )


def _is_absolute(name: str) -> bool:
    return PurePosixPath(name).is_absolute() or PureWindowsPath(name).is_absolute() or name.startswith("~")


def _roles(src: Any) -> tuple[tuple[str, str], ...]:
    """The source's tables whose role is not ``observations``, as sorted ``(table, role)`` pairs (none for a
    source without ``table_roles()``)."""
    get = getattr(src, "table_roles", None)
    if not callable(get):
        return ()
    return tuple(sorted((str(t), str(r)) for t, r in get().items() if r != "observations"))


def collect_inputs(catalog: Any, *, basis: InputBasis = "loaded") -> list[SnapshotInput]:
    """Every input of every catalog source, qualified by source name and sorted by name, each with its source's
    table roles.

    ``basis="loaded"`` (a run) takes each source's ``fingerprint()``: the hash of the bytes it read, refused with
    ``[source_changed]`` by a file source whose disk differs. ``basis="disk"`` (``verify_snapshot``) takes
    ``disk_fingerprint()`` where a source has one, the files as they stand; ``basis="read"`` takes
    ``read_fingerprint()``, the bytes read without the disk check; other sources give ``fingerprint()``
    (``sources.base.source_inputs``).
    """
    if basis not in INPUT_BASES:
        raise QuantLabError("bad_option", f"basis must be one of {INPUT_BASES}, got {basis!r}")
    out: dict[str, SnapshotInput] = {}
    for source_name in catalog.names():
        src = catalog.get(source_name)
        roles = _roles(src)
        for i in source_inputs(src, basis):
            if _is_absolute(i.name):
                raise QuantLabError(
                    "absolute_path", f"source {source_name!r} names an input by an absolute path"
                )
            name = f"{source_name}/{i.name}"
            if name in out:
                raise QuantLabError("duplicate_input", f"input {name!r} appears twice")
            known = ensure_utc(i.max_known_at, f"input {name!r} max_known_at") if i.max_known_at else None
            out[name] = SnapshotInput(name, i.sha256, i.rows, known, roles)
    return [out[n] for n in sorted(out)]


def inputs_snapshot_id(inputs: list[SnapshotInput]) -> str:
    """The snapshot id of ``inputs`` (as ``collect_inputs`` returns them): the sha256 of their canonical JSON."""
    text = json.dumps([input_dict(i) for i in inputs], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def catalog_fingerprint(catalog: Any) -> str:
    """The snapshot id of the catalog's inputs, without writing a manifest (a run records it)."""
    return inputs_snapshot_id(collect_inputs(catalog))


def create_snapshot(catalog: Any, out_dir: str | Path) -> DataSnapshot:
    """Fingerprint every source of ``catalog`` and write ``out_dir/manifest.json``."""
    inputs = collect_inputs(catalog)
    snap = DataSnapshot(inputs_snapshot_id(inputs), datetime.now(UTC), inputs)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    body = {
        "format": FORMAT,
        "snapshot_id": snap.snapshot_id,
        "created_at": snap.created_at.isoformat(),
        "inputs": [input_dict(i) for i in snap.inputs],
    }
    (out / MANIFEST_FILE).write_text(
        json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return snap


def read_snapshot(out_dir: str | Path) -> DataSnapshot:
    """Read ``manifest.json`` back.

    A format other than ``quant-lab/snapshot/v1`` → ``[bad_format]``; an id that does not match the inputs
    → ``[snapshot_mismatch]``.
    """
    path = Path(out_dir) / MANIFEST_FILE
    if not path.is_file():
        raise QuantLabError("snapshot_not_found", f"no {MANIFEST_FILE} in {Path(out_dir).name!r}")
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(body, dict) or body.get("format") != FORMAT:
            got = body.get("format") if isinstance(body, dict) else None
            raise QuantLabError("bad_format", f"{MANIFEST_FILE} format {got!r}, expected {FORMAT!r}")
        inputs = [_input_from(d) for d in body["inputs"]]
        snap = DataSnapshot(body["snapshot_id"], datetime.fromisoformat(body["created_at"]), inputs)
    except QuantLabError:
        raise
    except Exception as e:
        raise QuantLabError("bad_snapshot", f"cannot read {MANIFEST_FILE} ({type(e).__name__})") from e
    if inputs_snapshot_id(snap.inputs) != snap.snapshot_id:
        raise QuantLabError("snapshot_mismatch", "manifest inputs do not match its snapshot_id")
    return snap


def verify_snapshot(snapshot: DataSnapshot, catalog: Any) -> None:
    """Refuse with ``[snapshot_mismatch]`` unless ``catalog``'s inputs are exactly the snapshot's.

    The catalog's files are hashed as they stand on disk (``collect_inputs(basis="disk")``), so a file changed
    since the catalog read it is a changed input here, not ``[source_changed]``; and an input whose bytes the
    catalog read differ from the disk's (``basis="read"``) is refused too, even when the disk matches the snapshot:
    the catalog serves other data (rebuild it). The message names the changed, missing (in the snapshot, not the
    catalog), added and stale inputs.
    """
    then = {i.name: i for i in snapshot.inputs}
    now = {i.name: i for i in collect_inputs(catalog, basis="disk")}
    read = {i.name: i for i in collect_inputs(catalog, basis="read")}
    changed = sorted(n for n in then.keys() & now.keys() if then[n] != now[n])
    missing = sorted(then.keys() - now.keys())
    added = sorted(now.keys() - then.keys())
    stale = sorted(n for n in now.keys() & read.keys() if now[n].sha256 != read[n].sha256)
    if changed or missing or added or stale:
        tail = f"; the catalog read other bytes than the disk holds for {stale}: rebuild it" if stale else ""
        raise QuantLabError(
            "snapshot_mismatch",
            f"snapshot {snapshot.snapshot_id[:12]}: changed {changed}, missing {missing}, added {added}{tail}",
        )
