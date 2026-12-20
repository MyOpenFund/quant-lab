"""A gated confirmatory run: the gate, then the study, then the gate's record in the result.

``run_confirmatory(prereg_path, catalog, out_dir, *, snapshot, dryrun_path, null_draws, allow_unpushed=False,
workers=1, repo_dir=None) -> Result``:

1. ``check_gate`` (every refusal propagates with its code; nothing is run or written before it passes).
   ``repo_dir`` defaults to the pre-registration's folder;
2. ``run_study`` on the pre-registration's study with the pre-registration's decision rule
   (``Prereg.study_for_run``), labelled with the gate's label (``confirmatory``, ``confirmatory-local``
   or ``prospective``), into ``out_dir``;
3. the run's own snapshot must be the gate's (``[snapshot_mismatch]`` otherwise: the data changed
   between the gate and the run; ``result.json`` is then removed, so no confirmatory result exists);
4. the result records the gate (``Result.prereg``: the ``GateResult`` fields, with the limits sentence)
   and the dry run (``Result.dryrun_ref``: its path relative to the work tree, sha256, verdict, analysis
   and pre-registration hashes, criteria, seed and failing list), and ``result.json`` is rewritten.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from quant_lab.data.snapshot import DataSnapshot
from quant_lab.errors import QuantLabError
from quant_lab.study.gate import check_gate
from quant_lab.study.prereg import load_prereg
from quant_lab.study.result import Result
from quant_lab.study.runner import RESULT_FILE, run_study

__all__ = ["run_confirmatory"]

_DRYRUN_KEYS = ("verdict", "analysis_hash", "prereg_hash", "decision_rule", "criteria", "seed", "expected_n",
                "failing", "snapshot_id", "created_at")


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
    prereg = load_prereg(prereg_path)
    out = Path(out_dir)
    result = run_study(prereg.study_for_run(), catalog, out, label=gate.label, null_draws=null_draws,
                       workers=workers)
    path = out / RESULT_FILE
    if result.snapshot["snapshot_id"] != gate.snapshot_id:
        path.unlink(missing_ok=True)
        raise QuantLabError(
            "snapshot_mismatch",
            f"the run read snapshot {result.snapshot['snapshot_id'][:12]}, the gate checked {gate.snapshot_id[:12]}: "
            "the data changed between the gate and the run",
        )
    body = json.loads(Path(dryrun_path).read_text(encoding="utf-8"))
    result.prereg = gate.to_dict()
    result.dryrun_ref = {"path": gate.dryrun_path, "sha256": gate.dryrun_hash,
                         **{k: body.get(k) for k in _DRYRUN_KEYS}}
    path.write_text(result.model_dump_json(by_alias=True, indent=2) + "\n", encoding="utf-8")
    return result
