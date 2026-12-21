"""Data snapshots: a manifest of every input a catalog reads, to pin and re-check a run.

Each input is named ``"<catalog source name>/<input name>"``; input names are file names or view labels,
never paths, so a manifest carries no host path. ``snapshot_id`` is the sha256 of the canonical JSON of
the sorted inputs, so the same data gives the same id whenever it is taken.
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
from quant_lab.sources.base import SnapshotInput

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
    """One input as the manifest writes it (name, sha256, rows, latest known-at in UTC)."""
    return {
        "name": i.name,
        "sha256": i.sha256,
        "rows": i.rows,
        "max_known_at": i.max_known_at.astimezone(UTC).isoformat() if i.max_known_at else None,
    }


def _input_from(d: dict[str, Any]) -> SnapshotInput:
    known = d["max_known_at"]
    return SnapshotInput(
        d["name"],
        d["sha256"],
        int(d["rows"]),
        ensure_utc(datetime.fromisoformat(known), f"input {d['name']!r} max_known_at") if known else None,
    )


def _is_absolute(name: str) -> bool:
    return PurePosixPath(name).is_absolute() or PureWindowsPath(name).is_absolute() or name.startswith("~")


def collect_inputs(catalog: Any) -> list[SnapshotInput]:
    """Every input of every catalog source, qualified by source name and sorted by name."""
    out: dict[str, SnapshotInput] = {}
    for source_name in catalog.names():
        for i in catalog.get(source_name).fingerprint():
            if _is_absolute(i.name):
                raise QuantLabError(
                    "absolute_path", f"source {source_name!r} names an input by an absolute path"
                )
            name = f"{source_name}/{i.name}"
            if name in out:
                raise QuantLabError("duplicate_input", f"input {name!r} appears twice")
            known = ensure_utc(i.max_known_at, f"input {name!r} max_known_at") if i.max_known_at else None
            out[name] = SnapshotInput(name, i.sha256, i.rows, known)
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

    The message names the changed, missing (in the snapshot, not the catalog) and added inputs.
    """
    then = {i.name: i for i in snapshot.inputs}
    now = {i.name: i for i in collect_inputs(catalog)}
    changed = sorted(n for n in then.keys() & now.keys() if then[n] != now[n])
    missing = sorted(then.keys() - now.keys())
    added = sorted(now.keys() - then.keys())
    if changed or missing or added:
        raise QuantLabError(
            "snapshot_mismatch",
            f"snapshot {snapshot.snapshot_id[:12]}: changed {changed}, missing {missing}, added {added}",
        )
