"""The confirmatory gate: what must be true before a run may be labelled
``confirmatory``, ``confirmatory-local`` or ``prospective``.

``check_gate(prereg_path, snapshot, repo_dir, dryrun_path, catalog, *, allow_unpushed=False, null_draws)
-> GateResult``. ``catalog`` is the catalog the run will read: the snapshot is verified against it and
the prospective arm's events are read from it. Every check reads git through ``git`` subprocesses in
``repo_dir`` (nothing is fetched: "pushed" means contained in a remote-tracking branch as of the last
fetch or push); time stamps written in files are never read. The checks, in this order, each refusing
with a ``QuantLabError`` of that code:

1. ``not_committed``: ``repo_dir`` is not a git work tree, or the pre-registration file or the study file
   it names is outside it or touched by no commit (each file is checked on its own, so an ignored,
   never-committed study is refused);
2. ``uncommitted_changes``: the pre-registration or its study differs from what ``HEAD`` holds: ``git
   status`` reports a change, or the file's ``git hash-object`` is not the blob ``git rev-parse
   HEAD:<path>`` (this also catches edits hidden by ``--assume-unchanged`` or ``--skip-worktree``, and a
   deleted file). Scope: those two files only; the rest of the tree may be dirty;
3. ``not_pushed``: the **registration commit** is in no remote-tracking branch. The registration commit
   is the latest commit touching the pre-registration file or its study file (the study is part of the
   registration: a study edited after the pre-registration moves the registration time). With
   ``allow_unpushed=True`` the run is labelled ``confirmatory-local`` instead of refused;
4. ``prereg_after_snapshot``: the registration commit's **committer date** is not strictly before
   ``snapshot.created_at``;
5. ``snapshot_mismatch``: ``verify_snapshot(snapshot, catalog)`` fails;
6. ``dryrun_missing``: no file at ``dryrun_path``; ``dryrun_uncommitted`` (extra): the dry-run file is
   outside the work tree, never committed, or differs from ``HEAD`` (same blob check as 2: the dry run must
   be committed as it was made); ``dryrun_after_registration`` (extra): the dry run's last commit has a
   later committer date than the registration commit (the same commit, or an earlier one, is accepted);
   ``not_pushed`` again when the dry run's last commit is in no
   remote-tracking branch (``allow_unpushed``: the label becomes ``confirmatory-local``); ``bad_dryrun``
   (extra): it is not a ``quant-lab/dryrun/v1`` file, or a recorded criterion is not a finite number;
7. ``dryrun_suspect``: its verdict is not ``clean``;
8. ``dryrun_hash_mismatch``: its ``analysis_hash`` is not the analysis hash of the study the
   pre-registration names, its ``prereg_hash`` is not the pre-registration's analysis hash (a dry run made
   with ``dry_run_prereg`` on this pre-registration), or its ``decision_rule`` is not the
   pre-registration's: the dry run was made on another analysis;
   ``dryrun_weakened``: a criterion is weaker than ``DEFAULT_CRITERIA`` (fewer null draws or look-ahead
   instants, a smaller placebo alpha, a larger size tolerance or location z), its ``expected_n`` is not the
   pre-registration's ``power.expected_n``, or its ``seed`` is not the study's (a suspect verdict cannot be
   re-rolled with another seed);
9. ``null_too_small``: ``null_draws`` below ``MIN_CONFIRMATORY_NULL_DRAWS`` (200);
10. ``prospective_violation``: the prospective arm is enabled and an event of the sample (the design's
    events visible at the study's ``as_of``, filtered by the sample rule, as the run reads them) has an
    ``event_known_at`` not strictly after the registration commit time, or the sample holds no event;
11. researcher look-ahead: every measure column whose registered measure takes
    hand-written anchors (a ``PARAMS`` set naming ``anchors`` or ``anchors_authored_at``, such as the
    sub-graph movement measure) must set ``anchors_authored_at`` (``anchor_date_missing``), timezone-aware
    (``naive_datetime``), not after the registration commit time (``anchor_after_prereg``). The dates are
    recorded in ``GateResult.anchors``.

Earlier, ``bad_prereg``, ``bad_study`` and ``decision_rule_conflict`` come from loading the files.

The label is ``prospective`` when the arm is enabled, passed and everything is pushed; else
``confirmatory``, or ``confirmatory-local`` for an unpushed registration or dry-run commit allowed by
``allow_unpushed`` (an unpushed prospective arm is ``confirmatory-local``: only a pushed commit makes the
ordering checkable by others). Git runs with every ``GIT_*`` variable removed from its environment, so
the gate cannot be pointed at another repository or index. ``GateResult`` records the
registration commit's sha and committer time, the dry run's commit sha and committer time, the remote
branch, the snapshot id, the snapshot id the dry run read (``dryrun_snapshot_id``; a different one is
warned, ``[dryrun_other_snapshot]``: the data changed after the dry run), the dry run's file hash and
the limits sentence (``LIMITS``) that every confirmatory report prints: the gate proves ordering, not
ignorance. Paths in it are relative to the
work tree (POSIX).

**Intended workflow.** Write the study and the pre-registration, run ``dry_run_prereg``, commit
``study.yaml``, ``prereg.yaml`` and ``dryrun.json`` together and push, then take the data snapshot, then
run. What the gate then proves: dry-run commit time <= registration commit time < snapshot creation time,
all three files unchanged since, and the dry run bound to this analysis.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import warnings
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from quant_lab.data.snapshot import DataSnapshot, verify_snapshot
from quant_lab.errors import QuantLabError, QuantLabWarning
from quant_lab.measures import get_measure
from quant_lab.pit.view import PointInTimeView
from quant_lab.sources.base import event_known_at
from quant_lab.study._build import effective_params
from quant_lab.study.dryrun import DEFAULT_CRITERIA, DRYRUN_SCHEMA
from quant_lab.study.prereg import Prereg, read_prereg, study_path
from quant_lab.study.runner import select_events
from quant_lab.study.spec import StudySpec, analysis_hash, load_study
from quant_lab.study.validate import MIN_CONFIRMATORY_NULL_DRAWS

__all__ = ["ANCHOR_PARAMS", "LIMITS", "GateResult", "check_gate"]

LIMITS = "the gate proves ordering, not ignorance; only prospective arms are unforgeable"
ANCHOR_PARAMS = ("anchors", "anchors_authored_at")
"""A measure whose ``PARAMS`` names one of these takes hand-written anchors (researcher look-ahead)."""


@dataclass(frozen=True)
class GateResult:
    label: Literal["confirmatory", "confirmatory-local", "prospective"]
    prereg_hash: str
    study_hash: str
    prereg_path: str
    study_paths: list[str]
    commit_sha: str
    commit_time: datetime
    remote_branch: str | None
    snapshot_id: str
    snapshot_created_at: datetime
    dryrun_path: str
    dryrun_hash: str
    dryrun_commit_sha: str
    dryrun_commit_time: datetime
    null_draws: int
    dryrun_snapshot_id: str | None = None
    prospective: dict[str, Any] = field(default_factory=dict)
    anchors: list[dict[str, Any]] = field(default_factory=list)
    limits: str = LIMITS

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["commit_time"] = self.commit_time.isoformat()
        d["snapshot_created_at"] = self.snapshot_created_at.isoformat()
        d["dryrun_commit_time"] = self.dryrun_commit_time.isoformat()
        return d

    def __str__(self) -> str:
        where = self.remote_branch or "not pushed"
        return (
            f"gate: {self.label}; registration commit {self.commit_sha[:12]} at {self.commit_time.isoformat()} "
            f"({where}); snapshot {self.snapshot_id[:12]}; dry run {self.dryrun_hash[:12]}. Limits: {self.limits}."
        )


# --- git -----------------------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update({"GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C"})
    try:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, env=env, check=False
        )
    except FileNotFoundError:
        raise QuantLabError("git_unavailable", "the gate needs the git executable") from None


def _top(repo_dir: Path) -> Path:
    r = _git(repo_dir, "rev-parse", "--show-toplevel")
    if r.returncode != 0 or not r.stdout.strip():
        raise QuantLabError("not_committed", f"{Path(repo_dir).name!r} is not a git work tree")
    return Path(r.stdout.strip()).resolve()


def _relative(top: Path, path: Path) -> str | None:
    try:
        return Path(os.path.abspath(path)).resolve().relative_to(top).as_posix()
    except ValueError:
        return None


def _last_commit(top: Path, rels: list[str]) -> tuple[str, datetime] | None:
    r = _git(top, "log", "-1", "--format=%H %ct", "--", *rels)
    if r.returncode != 0 or not r.stdout.strip():
        return None
    sha, ct = r.stdout.split()
    return sha, datetime.fromtimestamp(int(ct), UTC)


def _status(top: Path, rels: list[str]) -> list[str]:
    r = _git(top, "status", "--porcelain=v1", "--untracked-files=all", "--", *rels)
    if r.returncode != 0:
        raise QuantLabError("git_failed", f"git status failed: {r.stderr.strip()[:200]}")
    return [line for line in r.stdout.splitlines() if line.strip()]


def _differs_from_head(top: Path, rel: str) -> bool:
    """True when the work-tree file is missing, changed per ``git status``, or not the ``HEAD`` blob."""
    if _status(top, [rel]):
        return True
    if not (top / rel).is_file():
        return True
    head = _git(top, "rev-parse", "--verify", "--quiet", f"HEAD:{rel}")
    here = _git(top, "hash-object", "--", rel)
    if head.returncode != 0 or here.returncode != 0:
        return True
    return head.stdout.strip() != here.stdout.strip()


def _remote_branch(top: Path, sha: str) -> str | None:
    r = _git(top, "branch", "-r", "--contains", sha, "--format=%(refname:short)")
    if r.returncode != 0:
        return None
    names = sorted(n.strip() for n in r.stdout.splitlines() if n.strip() and not n.strip().endswith("/HEAD"))
    return names[0] if names else None


# --- checks --------------------------------------------------------------------------------------


def _check_dryrun(
    top: Path, path: Path, spec: StudySpec, prereg: Prereg, allow_unpushed: bool, registered_at: datetime
) -> tuple[str, str, str | None, str, datetime, str | None]:
    if not path.is_file():
        raise QuantLabError("dryrun_missing", f"no dry-run file {path.name!r}: run the dry run and commit it")
    rel = _relative(top, path)
    last = _last_commit(top, [rel]) if rel is not None else None
    if rel is None or last is None or _differs_from_head(top, rel):
        raise QuantLabError(
            "dryrun_uncommitted",
            f"the dry-run file {path.name!r} must be committed, unchanged, in the work tree",
        )
    if last[1] > registered_at:
        raise QuantLabError(
            "dryrun_after_registration",
            f"the dry run's commit {last[0][:12]} ({last[1].isoformat()}) is later than the registration commit "
            f"({registered_at.isoformat()}): commit the study, the pre-registration and dryrun.json together",
        )
    branch = _remote_branch(top, last[0])
    if branch is None and not allow_unpushed:
        raise QuantLabError(
            "not_pushed", f"the dry run's commit {last[0][:12]} is in no remote-tracking branch"
        )
    raw = path.read_bytes()
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise QuantLabError("bad_dryrun", f"{path.name!r} is not JSON") from None
    if not isinstance(body, dict) or body.get("schema") != DRYRUN_SCHEMA:
        raise QuantLabError("bad_dryrun", f"{path.name!r} is not a {DRYRUN_SCHEMA} file")
    if body.get("verdict") != "clean":
        raise QuantLabError(
            "dryrun_suspect",
            f"the dry run is {body.get('verdict')!r} ({body.get('failing')}): amend the study (a new file and "
            "hash) and dry-run it again",
        )
    want = analysis_hash(spec)
    if body.get("analysis_hash") != want:
        raise QuantLabError(
            "dryrun_hash_mismatch",
            f"the dry run was made on analysis {str(body.get('analysis_hash'))[:12]}, the study registered is "
            f"{want[:12]}",
        )
    if body.get("prereg_hash") != prereg.analysis_hash:
        raise QuantLabError(
            "dryrun_hash_mismatch",
            f"the dry run records pre-registration {str(body.get('prereg_hash'))[:12]}, this one is "
            f"{prereg.analysis_hash[:12]} (dry-run it with dry_run_prereg)",
        )
    rule = prereg.decision_rule.model_dump(mode="json")
    if body.get("decision_rule") != rule:
        raise QuantLabError(
            "dryrun_hash_mismatch",
            f"the dry run ran the decision rule {body.get('decision_rule')}, the pre-registration's is {rule}",
        )
    weak = _weakened(body, spec, prereg)
    if weak:
        raise QuantLabError("dryrun_weakened", "the dry run is weaker than the defaults: " + "; ".join(weak))
    snap = body.get("snapshot_id")
    return (
        rel,
        hashlib.sha256(raw).hexdigest(),
        branch,
        last[0],
        last[1],
        snap if isinstance(snap, str) else None,
    )


_AT_LEAST = ("null_draws", "lookahead_instants", "placebo_alpha")
_AT_MOST = ("n_tolerance", "z_location")


def _weakened(body: dict[str, Any], spec: StudySpec, prereg: Prereg) -> list[str]:
    crit = body.get("criteria")
    crit = crit if isinstance(crit, dict) else {}
    out = []
    for name in (*_AT_LEAST, *_AT_MOST):
        v, default = crit.get(name), DEFAULT_CRITERIA[name]
        if isinstance(v, bool) or not isinstance(v, int | float):
            out.append(f"{name} not recorded")
        elif not math.isfinite(v):
            raise QuantLabError("bad_dryrun", f"criterion {name} is not a finite number: {v!r}")
        elif (name in _AT_LEAST and v < default) or (name in _AT_MOST and v > default):
            out.append(f"{name} {v} (default {default})")
    if body.get("expected_n") != prereg.power.expected_n:
        out.append(f"expected_n {body.get('expected_n')} is not the registered {prereg.power.expected_n}")
    if body.get("seed") != spec.seed:
        out.append(f"seed {body.get('seed')} is not the study's {spec.seed}")
    return out


def _check_prospective(spec: StudySpec, catalog: Any, at: datetime) -> dict[str, Any]:
    _, kept, _ = select_events(spec, PointInTimeView(catalog, spec.as_of))
    if not kept:
        raise QuantLabError("prospective_violation", "the prospective arm's sample holds no event")
    known = [(e.event_id, event_known_at(e)) for e in kept]
    early = [eid for eid, k in known if k <= at]
    if early:
        raise QuantLabError(
            "prospective_violation",
            f"{len(early)} of {len(known)} events were known at or before the registration commit "
            f"({at.isoformat()}), e.g. {early[:5]}",
        )
    return {"enabled": True, "n_events": len(known), "first_known_at": min(k for _, k in known).isoformat()}


def _as_datetime(v: Any, column: str) -> datetime:
    if isinstance(v, str):
        try:
            v = datetime.fromisoformat(v)
        except ValueError:
            raise QuantLabError(
                "anchor_date_missing",
                f"measure column {column!r}: anchors_authored_at {v!r} is not a date-time",
            ) from None
    if not isinstance(v, datetime):
        raise QuantLabError(
            "anchor_date_missing", f"measure column {column!r}: anchors_authored_at {v!r} is not a date-time"
        )
    if v.tzinfo is None or v.utcoffset() is None:
        raise QuantLabError(
            "naive_datetime", f"measure column {column!r}: anchors_authored_at must be timezone-aware"
        )
    return v.astimezone(UTC)


def _check_anchors(spec: StudySpec, at: datetime) -> list[dict[str, Any]]:
    out = []
    for col, entry in spec.measures.items():
        params = getattr(get_measure(entry.measure), "PARAMS", None) or ()
        if not any(p in params for p in ANCHOR_PARAMS):
            continue
        v = effective_params(spec, col).get("anchors_authored_at")
        if v is None:
            raise QuantLabError(
                "anchor_date_missing",
                f"measure column {col!r} takes hand-written anchors: a confirmatory run needs their "
                "anchors_authored_at",
            )
        when = _as_datetime(v, col)
        if when > at:
            raise QuantLabError(
                "anchor_after_prereg",
                f"measure column {col!r}: anchors written at {when.isoformat()}, after the registration commit "
                f"({at.isoformat()})",
            )
        out.append({"column": col, "anchors_authored_at": when.isoformat()})
    return out


def check_gate(
    prereg_path: str | Path,
    snapshot: DataSnapshot,
    repo_dir: str | Path,
    dryrun_path: str | Path,
    catalog: Any,
    *,
    allow_unpushed: bool = False,
    null_draws: int,
) -> GateResult:
    """Check the gate; see the module documentation."""
    if not isinstance(snapshot, DataSnapshot):
        raise QuantLabError(
            "invalid_parameter", f"snapshot must be a DataSnapshot, got {type(snapshot).__name__}"
        )
    if isinstance(null_draws, bool) or not isinstance(null_draws, int):
        raise QuantLabError("invalid_parameter", f"null_draws must be an int, got {null_draws!r}")
    top = _top(Path(repo_dir))
    prereg_file = Path(prereg_path)
    prereg_rel = _relative(top, prereg_file)
    if prereg_rel is None:
        raise QuantLabError(
            "not_committed", f"the pre-registration {prereg_file.name!r} is outside the work tree"
        )
    if not prereg_file.is_file() or _last_commit(top, [prereg_rel]) is None:
        raise QuantLabError("not_committed", f"no commit touches the pre-registration {prereg_rel!r}")
    prereg = read_prereg(prereg_file)
    study_file = study_path(prereg_file, prereg)
    study_rel = _relative(top, study_file)
    if study_rel is None:
        raise QuantLabError("not_committed", f"the study {prereg.study!r} is outside the work tree")
    if _last_commit(top, [study_rel]) is None:
        raise QuantLabError("not_committed", f"no commit touches the study {study_rel!r}")
    rels = [prereg_rel, study_rel]
    changed = [rel for rel in rels if _differs_from_head(top, rel)]
    if changed:
        raise QuantLabError("uncommitted_changes", f"differs from the committed version (HEAD): {changed}")
    prereg = prereg.bind(load_study(study_file))
    spec = prereg.study_spec
    last = _last_commit(top, rels)
    assert last is not None  # the pre-registration has a commit
    sha, at = last
    branch = _remote_branch(top, sha)
    if branch is None and not allow_unpushed:
        raise QuantLabError(
            "not_pushed",
            f"the registration commit {sha[:12]} is in no remote-tracking branch (push it, or allow_unpushed "
            "for a confirmatory-local run)",
        )
    created = snapshot.created_at
    if not at < created:
        raise QuantLabError(
            "prereg_after_snapshot",
            f"the registration commit ({at.isoformat()}) is not before the data snapshot ({created.isoformat()})",
        )
    verify_snapshot(snapshot, catalog)
    dry_rel, dry_hash, dry_branch, dry_sha, dry_at, dry_snapshot = _check_dryrun(
        top, Path(dryrun_path), spec, prereg, allow_unpushed, at
    )
    if dry_snapshot != snapshot.snapshot_id:
        warnings.warn(
            QuantLabWarning(
                f"[dryrun_other_snapshot] the dry run read snapshot {str(dry_snapshot)[:12]}, the run reads "
                f"{snapshot.snapshot_id[:12]}: the data changed between the dry run and the snapshot"
            ),
            stacklevel=2,
        )
    if null_draws < MIN_CONFIRMATORY_NULL_DRAWS:
        raise QuantLabError(
            "null_too_small",
            f"a confirmatory run needs at least {MIN_CONFIRMATORY_NULL_DRAWS} random-text null draws, got {null_draws}",
        )
    prospective = {"enabled": False}
    if prereg.prospective.enabled:
        prospective = _check_prospective(spec, catalog, at)
    anchors = _check_anchors(spec, at)
    pushed = branch is not None and dry_branch is not None
    label: Literal["confirmatory", "confirmatory-local", "prospective"]
    if not pushed:
        label = "confirmatory-local"
    else:
        label = "prospective" if prereg.prospective.enabled else "confirmatory"
    return GateResult(
        label=label,
        prereg_hash=prereg.analysis_hash,
        study_hash=analysis_hash(spec),
        prereg_path=prereg_rel,
        study_paths=[study_rel],
        commit_sha=sha,
        commit_time=at,
        remote_branch=branch,
        snapshot_id=snapshot.snapshot_id,
        snapshot_created_at=created,
        dryrun_path=dry_rel,
        dryrun_hash=dry_hash,
        dryrun_commit_sha=dry_sha,
        dryrun_commit_time=dry_at,
        null_draws=null_draws,
        dryrun_snapshot_id=dry_snapshot,
        prospective=prospective,
        anchors=anchors,
    )
