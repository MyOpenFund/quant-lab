"""The confirmatory gate (spec §5.10, §5.6 item 5): what must be true before a run may be labelled
``confirmatory``, ``confirmatory-local`` or ``prospective``.

``check_gate(prereg_path, snapshot, repo_dir, dryrun_path, catalog, *, allow_unpushed=False, null_draws)
-> GateResult``. ``catalog`` is the catalog the run will read: the snapshot is verified against it and
the prospective arm's events are read from it. Every check reads git through ``git`` subprocesses in
``repo_dir`` (nothing is fetched: "pushed" means contained in a remote-tracking branch as of the last
fetch or push); time stamps written in files are never read. The checks, in this order, each refusing
with a ``QuantLabError`` of that code:

1. ``not_committed``: ``repo_dir`` is not a git work tree, the pre-registration file is outside it, or no
   commit touches the file;
2. ``uncommitted_changes``: ``git status`` reports a change (modified, staged, deleted or untracked) on
   the pre-registration file or the study file it names. Scope: those two files only; the rest of the
   tree may be dirty;
3. ``not_pushed``: the **registration commit** is in no remote-tracking branch. The registration commit
   is the latest commit touching the pre-registration file or its study file (the study is part of the
   registration: a study edited after the pre-registration moves the registration time). With
   ``allow_unpushed=True`` the run is labelled ``confirmatory-local`` instead of refused;
4. ``prereg_after_snapshot``: the registration commit's **committer date** is not strictly before
   ``snapshot.created_at``;
5. ``snapshot_mismatch``: ``verify_snapshot(snapshot, catalog)`` fails;
6. ``dryrun_missing``: no file at ``dryrun_path``; ``dryrun_uncommitted`` (extra): the dry-run file is
   outside the work tree, never committed, or has uncommitted changes (the spec asks for a committed dry
   run); ``bad_dryrun`` (extra): it is not a ``quant-lab/dryrun/v1`` file;
7. ``dryrun_suspect``: its verdict is not ``clean``;
8. ``dryrun_hash_mismatch``: its ``analysis_hash`` is not the analysis hash of the study the
   pre-registration names, or its ``decision_rule`` is not the pre-registration's (the dry run was made
   on another analysis);
9. ``null_too_small``: ``null_draws`` below ``MIN_CONFIRMATORY_NULL_DRAWS`` (200);
10. ``prospective_violation``: the prospective arm is enabled and an event of the sample (the design's
    events visible at the study's ``as_of``, filtered by the sample rule, as the run reads them) has an
    ``event_known_at`` not strictly after the registration commit time, or the sample holds no event;
11. researcher look-ahead (spec §5.6 item 5): every measure column whose registered measure takes
    hand-written anchors (a ``PARAMS`` set naming ``anchors`` or ``anchors_authored_at``, such as the
    sub-graph movement measure) must set ``anchors_authored_at`` (``anchor_date_missing``), timezone-aware
    (``naive_datetime``), not after the registration commit time (``anchor_after_prereg``). The dates are
    recorded in ``GateResult.anchors``.

Earlier, ``bad_prereg``, ``bad_study`` and ``decision_rule_conflict`` come from loading the files.

The label is ``prospective`` when the arm is enabled (and passed), else ``confirmatory``, or
``confirmatory-local`` for an unpushed commit allowed by ``allow_unpushed``. ``GateResult`` records the
commit sha and committer time, the remote branch, the snapshot id, the dry run's file hash and the limits
sentence (``LIMITS``) that every confirmatory report prints: the gate proves ordering, not ignorance.
Paths in it are relative to the work tree (POSIX).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from quant_lab.data.snapshot import DataSnapshot, verify_snapshot
from quant_lab.errors import QuantLabError
from quant_lab.measures import get_measure
from quant_lab.pit.view import PointInTimeView
from quant_lab.sources.base import event_known_at
from quant_lab.study._build import effective_params
from quant_lab.study.dryrun import DRYRUN_SCHEMA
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
    null_draws: int
    prospective: dict[str, Any] = field(default_factory=dict)
    anchors: list[dict[str, Any]] = field(default_factory=list)
    limits: str = LIMITS

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["commit_time"] = self.commit_time.isoformat()
        d["snapshot_created_at"] = self.snapshot_created_at.isoformat()
        return d

    def __str__(self) -> str:
        where = self.remote_branch or "not pushed"
        return (
            f"gate: {self.label}; registration commit {self.commit_sha[:12]} at {self.commit_time.isoformat()} "
            f"({where}); snapshot {self.snapshot_id[:12]}; dry run {self.dryrun_hash[:12]}. Limits: {self.limits}."
        )


# --- git -----------------------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C"}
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


def _remote_branch(top: Path, sha: str) -> str | None:
    r = _git(top, "branch", "-r", "--contains", sha, "--format=%(refname:short)")
    if r.returncode != 0:
        return None
    names = sorted(n.strip() for n in r.stdout.splitlines() if n.strip() and not n.strip().endswith("/HEAD"))
    return names[0] if names else None


# --- checks --------------------------------------------------------------------------------------


def _check_dryrun(top: Path, path: Path, spec: StudySpec, prereg: Prereg) -> tuple[str, str]:
    if not path.is_file():
        raise QuantLabError("dryrun_missing", f"no dry-run file {path.name!r}: run the dry run and commit it")
    rel = _relative(top, path)
    if rel is None or _last_commit(top, [rel]) is None or _status(top, [rel]):
        raise QuantLabError(
            "dryrun_uncommitted", f"the dry-run file {path.name!r} must be committed, unchanged, in the work tree"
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
    rule = prereg.decision_rule.model_dump(mode="json")
    if body.get("decision_rule") != rule:
        raise QuantLabError(
            "dryrun_hash_mismatch",
            f"the dry run ran the decision rule {body.get('decision_rule')}, the pre-registration's is {rule}",
        )
    return rel, hashlib.sha256(raw).hexdigest()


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
                "anchor_date_missing", f"measure column {column!r}: anchors_authored_at {v!r} is not a date-time"
            ) from None
    if not isinstance(v, datetime):
        raise QuantLabError(
            "anchor_date_missing", f"measure column {column!r}: anchors_authored_at {v!r} is not a date-time"
        )
    if v.tzinfo is None or v.utcoffset() is None:
        raise QuantLabError("naive_datetime", f"measure column {column!r}: anchors_authored_at must be timezone-aware")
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
        raise QuantLabError("invalid_parameter", f"snapshot must be a DataSnapshot, got {type(snapshot).__name__}")
    if isinstance(null_draws, bool) or not isinstance(null_draws, int):
        raise QuantLabError("invalid_parameter", f"null_draws must be an int, got {null_draws!r}")
    top = _top(Path(repo_dir))
    prereg_file = Path(prereg_path)
    prereg_rel = _relative(top, prereg_file)
    if prereg_rel is None:
        raise QuantLabError("not_committed", f"the pre-registration {prereg_file.name!r} is outside the work tree")
    if not prereg_file.is_file() or _last_commit(top, [prereg_rel]) is None:
        raise QuantLabError("not_committed", f"no commit touches the pre-registration {prereg_rel!r}")
    prereg = read_prereg(prereg_file)
    study_file = study_path(prereg_file, prereg)
    study_rel = _relative(top, study_file)
    if study_rel is None:
        raise QuantLabError("not_committed", f"the study {prereg.study!r} is outside the work tree")
    rels = [prereg_rel, study_rel]
    changes = _status(top, rels)
    if changes:
        raise QuantLabError(
            "uncommitted_changes", f"the pre-registration or its study has uncommitted changes: {changes}"
        )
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
    dry_rel, dry_hash = _check_dryrun(top, Path(dryrun_path), spec, prereg)
    if null_draws < MIN_CONFIRMATORY_NULL_DRAWS:
        raise QuantLabError(
            "null_too_small",
            f"a confirmatory run needs at least {MIN_CONFIRMATORY_NULL_DRAWS} random-text null draws, got {null_draws}",
        )
    prospective = {"enabled": False}
    if prereg.prospective.enabled:
        prospective = _check_prospective(spec, catalog, at)
    anchors = _check_anchors(spec, at)
    if prereg.prospective.enabled:
        label: Literal["confirmatory", "confirmatory-local", "prospective"] = "prospective"
    else:
        label = "confirmatory" if branch is not None else "confirmatory-local"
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
        null_draws=null_draws,
        prospective=prospective,
        anchors=anchors,
    )
