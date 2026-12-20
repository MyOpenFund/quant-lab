"""A gated confirmatory run: the gate, then the study, then the gate's record in the result.

``run_confirmatory(prereg_path, catalog, out_dir, *, snapshot, dryrun_path, null_draws, allow_unpushed=False,
workers=1, repo_dir=None) -> Result``:

1. ``check_gate`` (every refusal propagates with its code; nothing is run or written before it passes).
   ``repo_dir`` defaults to the pre-registration's folder;
2. the dry-run file and the pre-registration are re-read: the file's sha256 must still be the gate's
   ``dryrun_hash`` and the pre-registration's analysis hash the gate's ``prereg_hash``
   (``[gate_stale]`` otherwise: a file changed after the gate);
3. ``run_study`` on the pre-registration's study with the pre-registration's decision rule
   (``Prereg.study_for_run``), labelled with the gate's label, into ``out_dir``, with the gate's record:
   ``Result.prereg`` (the ``GateResult`` fields, with the limits sentence) and ``Result.dryrun_ref`` (the
   dry run's path relative to the work tree, sha256, commit sha and time, verdict, analysis and
   pre-registration hashes, criteria, seed and failing list). ``run_study`` refuses a run whose snapshot
   is not the gate's (``[snapshot_mismatch]``) before writing anything, and writes ``result.json`` with
   the record attached.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from quant_lab.data.snapshot import DataSnapshot
from quant_lab.errors import QuantLabError
from quant_lab.study.gate import check_gate
from quant_lab.study.prereg import load_prereg
from quant_lab.study.result import Result
from quant_lab.study.runner import run_study

__all__ = ["run_confirmatory"]

_DRYRUN_KEYS = (
    "verdict",
    "analysis_hash",
    "prereg_hash",
    "decision_rule",
    "criteria",
    "seed",
    "expected_n",
    "failing",
    "snapshot_id",
    "created_at",
)


def run_confirmatory(
    prereg_path: str | Path,
    catalog: Any,
    out_dir: str | Path,
    *,
    snapshot: DataSnapshot,
    dryrun_path: str | Path,
    null_draws: int,
    allow_unpushed: bool = False,
    workers: int = 1,
    repo_dir: str | Path | None = None,
) -> Result:
    """Gate, run and record; see the module documentation."""
    prereg_path = Path(prereg_path)
    gate = check_gate(
        prereg_path,
        snapshot,
        repo_dir if repo_dir is not None else prereg_path.parent,
        dryrun_path,
        catalog,
        allow_unpushed=allow_unpushed,
        null_draws=null_draws,
    )
    raw = Path(dryrun_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != gate.dryrun_hash:
        raise QuantLabError("gate_stale", "the dry-run file changed after the gate checked it")
    prereg = load_prereg(prereg_path)
    if prereg.analysis_hash != gate.prereg_hash:
        raise QuantLabError("gate_stale", "the pre-registration changed after the gate checked it")
    body = json.loads(raw.decode("utf-8"))
    record = {
        "prereg": gate.to_dict(),
        "dryrun_ref": {
            "path": gate.dryrun_path,
            "sha256": gate.dryrun_hash,
            "commit_sha": gate.dryrun_commit_sha,
            "commit_time": gate.dryrun_commit_time.isoformat(),
            **{k: body.get(k) for k in _DRYRUN_KEYS},
        },
    }
    result = run_study(
        prereg.study_for_run(),
        catalog,
        Path(out_dir),
        label=gate.label,
        null_draws=null_draws,
        workers=workers,
        gate=record,
    )
    return result
