"""Dry run, pre-registration and the confirmatory gate.

Git is exercised on a scratch repository under ``tmp_path`` with a local bare remote; author, committer
and dates come only from the environment of each git subprocess (never ``git config`` on any repository).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import os
import subprocess
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
import yaml

from quant_lab.data.records import Document, EntityRef, Event, KnownAt
from quant_lab.data.series import SeriesFrame
from quant_lab.data.snapshot import create_snapshot
from quant_lab.encode.cards import EncoderCard
from quant_lab.encode.store import EmbeddingSet
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.sources.base import SnapshotInput
from quant_lab.sources.files import chunk_document
from quant_lab.sources.registry import Catalog
from quant_lab.study.dryrun import DRYRUN_FILE, dry_run, dry_run_prereg
from quant_lab.study.gate import LIMITS, check_gate
from quant_lab.study.prereg import Prereg, load_prereg
from quant_lab.study.spec import StudySpec, analysis_hash

NY = ZoneInfo("America/New_York")
CAL = TradingCalendar("XNYS")
SESSIONS = CAL.sessions_in_range(date(2023, 6, 1), date(2025, 12, 31))
COMMON = ["growth", "rates", "demand", "supply", "outlook", "risk"]


# --- in-memory sources ---------------------------------------------------------------------------


class MemText:
    licence = "CC0-test"

    def __init__(self, docs, name="text"):
        self.name = name
        self._docs = list(docs)

    def documents(self):
        return list(self._docs)

    def chunks(self, doc_ids=None):
        wanted = None if doc_ids is None else set(doc_ids)
        return [c for d in self._docs if wanted is None or d.doc_id in wanted for c in chunk_document(d)]

    def fingerprint(self):
        return []


class MemSeries:
    licence = "ODbL-test"

    def __init__(self, frames, name="mkt", fingerprint=()):
        self.name = name
        self._frames = dict(frames)
        self._fp = list(fingerprint)

    def series_ids(self):
        return sorted(self._frames)

    def series(self, series_id):
        return SeriesFrame.from_frame(self._frames[series_id])

    def table_roles(self):
        return {s: "observations" for s in self._frames}

    def system_knowledge_reasons(self):
        return {}

    def fingerprint(self):
        return list(self._fp)


class MemVectors:
    licence = "MIT-test"

    def __init__(self, docs, name="vec"):
        self.name = name
        self.encoder = EncoderCard(
            model_id="test/encoder",
            revision="r1",
            dim=4,
            release_date=date(2023, 1, 1),
            release_source="test",
            training_cutoff=None,
            cutoff_source=None,
            licence="MIT",
        )
        chunks = [c for d in docs for c in chunk_document(d)]
        rows = np.random.default_rng(3).standard_normal((len(chunks), 4))
        self._set = EmbeddingSet(rows, [c.chunk_id for c in chunks], ["0" * 64] * len(chunks), self.encoder)

    def load(self):
        return self._set

    def fingerprint(self):
        return []


class MemEvents:
    licence = "CC0-test"

    def __init__(self, events, name="ev"):
        self.name = name
        self._events = list(events)

    def event_types(self):
        return sorted({e.event_type for e in self._events})

    def events(self, event_type):
        out = [e for e in self._events if e.event_type == event_type]
        if not out:
            raise QuantLabError("unknown_event_type", event_type)
        return out

    def fingerprint(self):
        return []


def _word(i: int) -> str:
    return "kw" + chr(97 + i // 26) + chr(97 + i % 26)


def planted_catalog(n=30, follow_ups=5, fingerprint=()):
    """Notes 8 to 14 sessions apart from 2024-01-02 (irregular, so the placebo's exclusion of shifted days
    near another note leaves most rows at every shift); each carries a word of its own. Half the notes move
    the series by a level jump on their session; each of those has ``follow_ups`` later notes (known in
    2026, after the study's ``as_of``) repeating its word. A full-sample IDF reads those later notes and
    so the size of the move; a point-in-time IDF does not."""
    rng = np.random.default_rng(5)
    start = SESSIONS.index(date(2024, 1, 2))
    pos = start + np.concatenate([[0], np.cumsum(rng.integers(8, 15, n - 1))])
    days = [SESSIONS[int(k)] for k in pos]
    big = rng.permutation([True] * (n // 2) + [False] * (n - n // 2))
    docs, events = [], []
    later = datetime(2026, 3, 2, 12, 0, tzinfo=UTC)
    for i, d in enumerate(days):
        t = datetime.combine(d, time(14, 0), tzinfo=NY)
        body = " ".join(COMMON) + f" {_word(i)}."  # shared text and a word of its own
        doc = Document(
            f"d{i}",
            EntityRef("code", "A"),
            "note",
            t - timedelta(hours=2),
            KnownAt(t - timedelta(hours=1), "published", "test"),
            {"text": body},
        )
        docs.append(doc)
        events.append(Event("note", f"e{i}", EntityRef("code", "A"), t, (doc.doc_id,), {}))
        if big[i]:
            for j in range(follow_ups):
                k = later + timedelta(days=i * follow_ups + j)
                docs.append(
                    Document(
                        f"f{i}_{j}",
                        EntityRef("code", "A"),
                        "note",
                        k,
                        KnownAt(k, "published", "test"),
                        {"text": f"{_word(i)} {_word(i)} update."},
                    )
                )
    values = 4.0 + np.cumsum(rng.normal(0.0, 0.01, len(SESSIONS)))
    for i, d in enumerate(days):
        if big[i]:
            values[SESSIONS.index(d) :] += 0.5 * rng.choice([-1.0, 1.0])
    rows = []
    for d, v in zip(SESSIONS, values, strict=True):
        observed = datetime.combine(d, time(16, 0), tzinfo=NY)
        rows.append(
            {
                "series_id": "y",
                "entity": "Y",
                "valid_date": d,
                "observed_at": observed,
                "known_at": observed + timedelta(hours=1),
                "known_at_kind": "published",
                "known_at_basis": "test",
                "value": float(v),
            }
        )
    return Catalog(
        {
            "text": MemText(docs),
            "vec": MemVectors(docs),
            "mkt": MemSeries({"y": pd.DataFrame(rows)}, fingerprint=fingerprint),
            "ev": MemEvents(events),
        }
    )


CAT = planted_catalog()
TFIDF = {"text_source": "text", "part": "text"}


def study_dict(fit_scope="point_in_time", **over) -> dict:
    base = {
        "schema": "quant-lab/study/v1",
        "id": "planted",
        "label": "Planted study",
        "question": "Does a more novel note move the series more?",
        "seed": 7,
        "as_of": "2025-12-31T00:00:00Z",
        "sources": {
            "text": {"kind": "memory", "name": "text"},
            "mkt": {"kind": "memory", "name": "series"},
            "ev": {"kind": "memory", "name": "events"},
        },
        "design": {
            "type": "event",
            "event_source": "ev",
            "event_type": "note",
            "align": "close_to_close",
            "non_trading_day": "next",
            "sample": {"start": "2024-01-01", "end": "2025-12-31"},
        },
        "measures": {"tf": {"measure": "novelty.tfidf", "params": {**TFIDF, "fit_scope": fit_scope}}},
        "targets": {"move": {"source": "mkt", "series_id": "y", "entity": "Y", "fn": {"name": "abs_change"}}},
        "tests": [
            {
                "id": "t_tf",
                "measure": "tf",
                "target": "move",
                "method": "partial_spearman",
                "direction": "positive",
                "effect": 0.3,
                "primary": True,
            }
        ],
        "families": {"main": {"tests": ["t_tf"]}},
    }
    out = copy.deepcopy(base)
    out.update(copy.deepcopy(over))
    return out


def clean_study() -> StudySpec:
    return StudySpec.model_validate(study_dict())


def study_with_full_sample_tfidf() -> StudySpec:
    return StudySpec.model_validate(study_dict("full_sample"))


def study_with_sample_drift() -> StudySpec:
    d = study_dict()
    d["design"]["sample"] = {"start": "2022-01-01", "end": "2025-12-31"}  # executed: 2024 and 2025 only
    return StudySpec.model_validate(d)


DRAWS = 30  # dry-run null draws in the dry-run tests (default 200); the gate's fixture uses the default


# --- dry run -------------------------------------------------------------------------------------


@pytest.mark.slow
def test_dry_run_flags_planted_full_sample_tfidf(tmp_path):
    r = dry_run(study_with_full_sample_tfidf(), CAT, tmp_path, null_draws=DRAWS)
    assert r.verdict == "suspect"
    assert any(f.startswith("measure tf: look_ahead (changes when rows known after ") for f in r.failing)
    instants = [x for x in r.lookahead if x["check"] == "truncation"]
    assert {x["outcome"] for x in instants} == {"look_ahead"} and len(instants) == 3
    assert [x["outcome"] for x in r.lookahead if x["check"] == "item_visibility"] == ["visible"]


def test_dry_run_flags_planted_sample_drift(tmp_path):  # executed years differ from the registered ones
    r = dry_run(study_with_sample_drift(), CAT, tmp_path, null_draws=DRAWS)
    assert r.verdict == "suspect"
    assert any(f.startswith("sample:") for f in r.failing)
    body = json.loads((tmp_path / DRYRUN_FILE).read_text(encoding="utf-8"))
    s = body["sample"]
    assert s["registered"]["years"] == [2022, 2023, 2024, 2025]
    assert s["executed"]["years"] == [2024, 2025]
    assert s["drift"] is True


@pytest.fixture(scope="module")
def clean_dry(tmp_path_factory):
    """A real dry run of the clean study through its pre-registration, with the default criteria."""
    out = tmp_path_factory.mktemp("dry")
    prereg = load_prereg(write_pair(out / "registration"))
    return dry_run_prereg(prereg, CAT, out), out


@pytest.mark.slow
def test_dry_run_clean_writes_dryrun_json(clean_dry):
    r, out = clean_dry
    assert r.verdict == "clean" and r.failing == []
    assert r.analysis_hash == analysis_hash(clean_study())
    body = json.loads((out / DRYRUN_FILE).read_text(encoding="utf-8"))
    assert body["schema"] == "quant-lab/dryrun/v1"
    assert body["analysis_hash"] == r.analysis_hash and body["verdict"] == "clean" and body["seed"] == 7
    assert body["prereg_hash"] == load_prereg(out / "registration" / "prereg.yaml").analysis_hash
    assert body["expected_n"] == 30
    assert body["criteria"] == {
        "null_draws": 200,
        "placebo_alpha": 0.05,
        "n_tolerance": 0.10,
        "z_location": 3.29,
        "lookahead_instants": 3,
    }
    assert body["failing"] == [] and set(body["statistics"]) == {"t_tf"}
    st = body["statistics"]["t_tf"]
    assert {
        "estimate",
        "p_analytic",
        "p_null",
        "p_fl",
        "p_placebo",
        "passes_rule",
        "placebo_misbehaves",
        "null_location",
        "null_off_centre",
    } <= set(st)
    assert {x["outcome"] for x in body["lookahead"] if x["check"] == "truncation"} == {"invariant"}
    assert [x["outcome"] for x in body["lookahead"] if x["check"] == "item_visibility"] == ["visible"]
    text = (out / DRYRUN_FILE).read_text(encoding="utf-8")
    assert str(out) not in text and "/tmp" not in text and "/home/" not in text


def test_dry_run_observed_is_random_text_and_keyed_by_seed(tmp_path):
    from quant_lab.study.runner import run_study

    real = (
        run_study(clean_study(), CAT, tmp_path / "real", label="exploratory", null_draws=5).tests[0].estimate
    )
    a = dry_run(clean_study(), CAT, tmp_path / "a", seed=1, null_draws=5)
    b = dry_run(clean_study(), CAT, tmp_path / "b", seed=1, null_draws=5)
    c = dry_run(clean_study(), CAT, tmp_path / "c", seed=2, null_draws=5)
    d = dry_run(clean_study(), CAT, tmp_path / "d", null_draws=5)
    assert a.statistics == b.statistics
    assert a.statistics["t_tf"]["observed_draw_seed"] == 1 and c.statistics["t_tf"]["observed_draw_seed"] == 2
    assert d.seed == 7  # the study's seed by default
    # a term measure on random text: the estimate changes with the seed and differs from the real one
    assert len({real, a.statistics["t_tf"]["estimate"], c.statistics["t_tf"]["estimate"]}) == 3


def test_dry_run_replaces_vectors_by_random_ones(tmp_path):
    from quant_lab.study.runner import run_study

    d = study_dict()
    d["sources"]["vec"] = {"kind": "memory", "name": "vectors"}
    d["measures"]["emb"] = {"measure": "novelty.embedding", "params": {**TFIDF, "vector_source": "vec"}}
    d["tests"].append(
        {
            "id": "t_emb",
            "measure": "emb",
            "target": "move",
            "method": "partial_spearman",
            "direction": "positive",
        }
    )
    spec = StudySpec.model_validate(d)
    real = run_study(spec, CAT, tmp_path / "real", label="exploratory", null_draws=5).tests[1].estimate
    one = dry_run(spec, CAT, tmp_path / "one", seed=1, null_draws=5).statistics["t_emb"]["estimate"]
    two = dry_run(spec, CAT, tmp_path / "two", seed=2, null_draws=5).statistics["t_emb"]["estimate"]
    assert len({real, one, two}) == 3


def test_dry_run_n_drift_against_expected_n(tmp_path):
    r = dry_run(clean_study(), CAT, tmp_path, seed=1, null_draws=5, expected_n=200)
    assert r.verdict == "suspect" and any("sample_drift" in f for f in r.failing)
    body = json.loads((tmp_path / DRYRUN_FILE).read_text(encoding="utf-8"))
    assert body["sample"]["registered"]["expected_n"] == 200
    assert body["sample"]["executed"]["n_rows"] < 200


def test_dry_run_n_within_tolerance_is_not_drift(tmp_path):
    n = json.loads(json.dumps(dry_run(clean_study(), CAT, tmp_path / "a", seed=1, null_draws=5).sample))
    rows = n["executed"]["n_rows"]
    r = dry_run(clean_study(), CAT, tmp_path / "b", seed=1, null_draws=5, expected_n=rows + 1)
    assert r.sample["drift"] is False


# --- pre-registration ----------------------------------------------------------------------------


def prereg_dict(study="study.yaml", prospective=False, **over) -> dict:
    d = {
        "schema": "quant-lab/prereg/v1",
        "study": study,
        "decision_rule": {"analytic_alpha": 0.05, "null_alpha": 0.05, "bh_q": 0.10},
        "power": {"assumed_effect": 0.3, "expected_n": 30},
        "prospective": {"enabled": prospective},
    }
    d.update(over)
    return d


def write_pair(folder: Path, study: dict | None = None, prereg: dict | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "study.yaml").write_text(yaml.safe_dump(study or study_dict()), encoding="utf-8")
    path = folder / "prereg.yaml"
    path.write_text(yaml.safe_dump(prereg or prereg_dict()), encoding="utf-8")
    return path


def test_prereg_hash_covers_study_rule_power_and_prospective(tmp_path):
    base = load_prereg(write_pair(tmp_path / "a")).analysis_hash
    assert len(base) == 64
    assert load_prereg(write_pair(tmp_path / "b")).analysis_hash == base
    renamed = study_dict(id="other", label="Other", question="Another?")
    assert load_prereg(write_pair(tmp_path / "c", study=renamed)).analysis_hash == base
    assert load_prereg(write_pair(tmp_path / "d", study=study_dict(seed=8))).analysis_hash != base
    p = prereg_dict(power={"assumed_effect": 0.2, "expected_n": 30})
    assert load_prereg(write_pair(tmp_path / "e", prereg=p)).analysis_hash != base
    assert load_prereg(write_pair(tmp_path / "f", prereg=prereg_dict(prospective=True))).analysis_hash != base
    p = prereg_dict(decision_rule={"analytic_alpha": 0.01, "null_alpha": 0.05, "bh_q": 0.10})
    assert load_prereg(write_pair(tmp_path / "g", prereg=p)).analysis_hash != base


def test_prereg_schema_and_unknown_keys(tmp_path):
    with pytest.raises(QuantLabError, match=r"^\[bad_prereg\]"):
        load_prereg(write_pair(tmp_path / "a", prereg={**prereg_dict(), "typo": 1}))
    with pytest.raises(QuantLabError, match=r"^\[bad_prereg\]"):
        load_prereg(write_pair(tmp_path / "b", prereg={**prereg_dict(), "schema": "quant-lab/prereg/v0"}))
    with pytest.raises(QuantLabError, match=r"^\[bad_prereg\]"):
        load_prereg(write_pair(tmp_path / "c", prereg=prereg_dict(study="/abs/study.yaml")))
    p = Prereg.model_validate(prereg_dict())
    assert p.schema_ == "quant-lab/prereg/v1"
    with pytest.raises(QuantLabError, match=r"^\[prereg_unbound\]"):
        _ = p.analysis_hash


def test_decision_rule_conflict_and_which_rule_runs(tmp_path):
    own = study_dict(decision_rule={"analytic_alpha": 0.01, "null_alpha": 0.05, "bh_q": 0.10})
    with pytest.raises(QuantLabError, match=r"^\[decision_rule_conflict\]"):
        load_prereg(write_pair(tmp_path / "a", study=own))
    same = study_dict(decision_rule={"analytic_alpha": 0.05, "null_alpha": 0.05, "bh_q": 0.10})
    load_prereg(write_pair(tmp_path / "b", study=same))
    p = prereg_dict(decision_rule={"analytic_alpha": 0.01, "null_alpha": 0.01, "bh_q": 0.05})
    pr = load_prereg(write_pair(tmp_path / "c", prereg=p))  # the study declares none: the prereg's runs
    assert pr.study_for_run().decision_rule.analytic_alpha == 0.01


# --- gate: a scratch git repository --------------------------------------------------------------

T_COMMIT = datetime(2026, 1, 10, 12, 0, tzinfo=UTC)
T_EARLY = datetime(2023, 12, 1, 12, 0, tzinfo=UTC)  # before every event: a prospective registration


def _env(home: Path, when: datetime | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        {
            "HOME": str(home),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "Test Author",
            "GIT_AUTHOR_EMAIL": "author@example.invalid",
            "GIT_COMMITTER_NAME": "Test Author",
            "GIT_COMMITTER_EMAIL": "author@example.invalid",
        }
    )
    if when is not None:
        stamp = when.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S+0000")
        env["GIT_AUTHOR_DATE"] = env["GIT_COMMITTER_DATE"] = stamp
    return env


@dataclasses.dataclass
class Repo:
    root: Path
    work: Path
    remote: Path
    prereg: Path
    dryrun: Path
    catalog: Catalog
    snapshot_at: datetime
    commit_at: datetime = T_COMMIT

    def git(self, *args: str, when: datetime | None = None) -> str:
        out = subprocess.run(
            ["git", "-C", str(self.work), *args],
            env=_env(self.root, when),
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout

    def commit(self, *paths: str, message: str = "change", when: datetime | None = None) -> None:
        self.git("add", *paths)
        self.git("commit", "-q", "-m", message, when=when or self.commit_at)

    def push(self) -> None:
        self.git("push", "-q", "origin", "main")

    def write_dryrun(self, **changes) -> None:
        body = json.loads(self.dryrun.read_text(encoding="utf-8"))
        body.update(changes)
        self.dryrun.write_text(json.dumps(body, indent=2), encoding="utf-8")
        self.commit("dryrun.json", message="dry run")
        self.push()


def make_repo(
    tmp_path: Path,
    clean_dry,
    *,
    study: dict | None = None,
    prospective=False,
    commit_at=T_COMMIT,
    catalog=CAT,
    ignore_study=False,
) -> Repo:
    _, dry_dir = clean_dry
    root = tmp_path
    work, remote = root / "work", root / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], env=_env(root), check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(work)], env=_env(root), check=True)
    repo = Repo(
        root,
        work,
        remote,
        work / "prereg.yaml",
        work / "dryrun.json",
        catalog,
        snapshot_at=commit_at + timedelta(days=1),
        commit_at=commit_at,
    )
    repo.git("remote", "add", "origin", str(remote))
    write_pair(work, study=study, prereg=prereg_dict(prospective=prospective))
    body = json.loads((dry_dir / DRYRUN_FILE).read_text(encoding="utf-8"))
    # the fixture's dry run stands for this registration's (same study rows; hashes of this prereg)
    registered = load_prereg(repo.prereg)
    body["analysis_hash"] = analysis_hash(registered.study_spec)
    body["prereg_hash"] = registered.analysis_hash
    repo.dryrun.write_text(json.dumps(body, indent=2), encoding="utf-8")
    if ignore_study:
        (work / ".gitignore").write_text("study.yaml\n", encoding="utf-8")
        repo.commit(".gitignore", "prereg.yaml", "dryrun.json", message="register without the study")
    else:
        repo.commit("study.yaml", "prereg.yaml", "dryrun.json", message="register")
    repo.push()
    return repo


@pytest.fixture
def tmp_git_repo(tmp_path, clean_dry):
    return make_repo(tmp_path, clean_dry)


def snapshot_for(repo: Repo):
    snap = create_snapshot(repo.catalog, repo.root / "snap")
    return dataclasses.replace(snap, created_at=repo.snapshot_at)


def gate_args(repo: Repo):
    return repo.prereg, snapshot_for(repo), repo.work, repo.dryrun, repo.catalog


def ok_args(repo: Repo, events_after_commit: bool = False):
    if events_after_commit:
        root = repo.root / "prospective"
        root.mkdir()
        repo = make_repo(root, (None, repo.dryrun.parent), prospective=True, commit_at=T_EARLY)
    return gate_args(repo)


def uncommitted_prereg(repo: Repo) -> None:
    other = repo.work / "prereg2.yaml"
    other.write_text(repo.prereg.read_text(encoding="utf-8"), encoding="utf-8")
    repo.prereg = other


def dirty_tree(repo: Repo) -> None:
    with (repo.work / "study.yaml").open("a", encoding="utf-8") as fh:
        fh.write("# an edit after the commit\n")


def unpushed(repo: Repo) -> None:
    with repo.prereg.open("a", encoding="utf-8") as fh:
        fh.write("description: amended\n")
    repo.commit("prereg.yaml", message="amend")


def commit_after_snapshot(repo: Repo) -> None:
    repo.snapshot_at = repo.commit_at - timedelta(days=1)


def no_dryrun(repo: Repo) -> None:
    repo.dryrun = repo.work / "missing-dryrun.json"


def dryrun_other_hash(repo: Repo) -> None:
    repo.write_dryrun(analysis_hash="0" * 64)


def suspect_dryrun(repo: Repo) -> None:
    repo.write_dryrun(verdict="suspect", failing=["t_tf: planted"])


@pytest.mark.slow
@pytest.mark.parametrize(
    "setup, code",
    [
        (uncommitted_prereg, "not_committed"),
        (dirty_tree, "uncommitted_changes"),
        (unpushed, "not_pushed"),
        (commit_after_snapshot, "prereg_after_snapshot"),
        (no_dryrun, "dryrun_missing"),
        (dryrun_other_hash, "dryrun_hash_mismatch"),
        (suspect_dryrun, "dryrun_suspect"),
    ],
)
def test_gate_refusals(tmp_git_repo, setup, code):
    setup(tmp_git_repo)
    with pytest.raises(QuantLabError, match=rf"^\[{code}\]"):
        check_gate(*gate_args(tmp_git_repo), null_draws=200)


@pytest.mark.slow
def test_gate_refuses_small_null(tmp_git_repo):
    with pytest.raises(QuantLabError, match=r"^\[null_too_small\]"):
        check_gate(*ok_args(tmp_git_repo), null_draws=199)


def test_prospective_label_when_all_events_after_commit(tmp_git_repo):
    assert check_gate(*ok_args(tmp_git_repo, events_after_commit=True), null_draws=200).label == "prospective"


# --- gate: further behaviour ----------------------------------------------------------------------


def test_gate_confirmatory_result_fields(tmp_git_repo):
    r = check_gate(*gate_args(tmp_git_repo), null_draws=200)
    assert r.label == "confirmatory"
    sha = tmp_git_repo.git("rev-parse", "HEAD").strip()
    assert r.commit_sha == sha
    assert r.commit_time == T_COMMIT
    assert r.remote_branch == "origin/main"
    assert r.snapshot_id == snapshot_for(tmp_git_repo).snapshot_id
    assert len(r.dryrun_hash) == 64
    assert (
        r.limits == LIMITS == "the gate proves ordering, not ignorance; only prospective arms are unforgeable"
    )
    assert LIMITS in str(r)
    d = r.to_dict()
    assert d["prereg_path"] == "prereg.yaml" and d["study_paths"] == ["study.yaml"]
    assert str(tmp_git_repo.root) not in json.dumps(d)


def test_gate_allow_unpushed_labels_confirmatory_local(tmp_git_repo):
    unpushed(tmp_git_repo)
    r = check_gate(*gate_args(tmp_git_repo), null_draws=200, allow_unpushed=True)
    assert r.label == "confirmatory-local" and r.remote_branch is None


def test_gate_commit_time_is_the_committer_date_not_prose(tmp_git_repo):
    with tmp_git_repo.prereg.open("a", encoding="utf-8") as fh:
        fh.write("description: registered on 2020-01-01\n")
    later = T_COMMIT + timedelta(hours=3)
    tmp_git_repo.commit("prereg.yaml", message="note", when=later)
    tmp_git_repo.push()
    assert check_gate(*gate_args(tmp_git_repo), null_draws=200).commit_time == later


def test_gate_commit_equal_to_snapshot_time_is_refused(tmp_git_repo):
    tmp_git_repo.snapshot_at = tmp_git_repo.commit_at
    with pytest.raises(QuantLabError, match=r"^\[prereg_after_snapshot\]"):
        check_gate(*gate_args(tmp_git_repo), null_draws=200)


def test_gate_snapshot_mismatch(tmp_git_repo):
    snap = snapshot_for(tmp_git_repo)
    changed = planted_catalog(fingerprint=[SnapshotInput("y.parquet", "a" * 64, 10, None)])
    with pytest.raises(QuantLabError, match=r"^\[snapshot_mismatch\]"):
        check_gate(tmp_git_repo.prereg, snap, tmp_git_repo.work, tmp_git_repo.dryrun, changed, null_draws=200)


def test_gate_uncommitted_study_file(tmp_git_repo):
    (tmp_git_repo.work / "study.yaml").unlink()
    with pytest.raises(QuantLabError, match=r"^\[uncommitted_changes\]"):
        check_gate(*gate_args(tmp_git_repo), null_draws=200)


def test_gate_dryrun_must_be_committed(tmp_git_repo):
    tmp_git_repo.dryrun.write_text(tmp_git_repo.dryrun.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(QuantLabError, match=r"^\[dryrun_uncommitted\]"):
        check_gate(*gate_args(tmp_git_repo), null_draws=200)


def test_gate_dryrun_under_another_decision_rule(tmp_git_repo):
    tmp_git_repo.write_dryrun(decision_rule={"analytic_alpha": 0.1, "null_alpha": 0.05, "bh_q": 0.10})
    with pytest.raises(QuantLabError, match=r"^\[dryrun_hash_mismatch\]"):
        check_gate(*gate_args(tmp_git_repo), null_draws=200)


def test_gate_refusal_order_first_failure_wins(tmp_git_repo):
    commit_after_snapshot(tmp_git_repo)
    suspect_dryrun(tmp_git_repo)  # commits at T_COMMIT, still after the snapshot
    with pytest.raises(QuantLabError, match=r"^\[prereg_after_snapshot\]"):
        check_gate(*gate_args(tmp_git_repo), null_draws=10)


def test_gate_prospective_violation(tmp_path, clean_dry):
    repo = make_repo(tmp_path, clean_dry, prospective=True)  # committed in 2026, events in 2024
    with pytest.raises(QuantLabError, match=r"^\[prospective_violation\]"):
        check_gate(*gate_args(repo), null_draws=200)


ANCHOR_MEASURE = {
    "measure": "graph.subgraph_movement",
    "params": {
        "text_source": "text",
        "vector_source": "vec",
        "window_days": 90,
        "anchors": {"theme": [[1.0, 0.0, 0.0, 0.0]]},
        "anchors_id": "theme",
    },
}


def anchor_study(authored_at: str | None) -> dict:
    d = study_dict()
    m = copy.deepcopy(ANCHOR_MEASURE)
    if authored_at is not None:
        m["params"]["anchors_authored_at"] = authored_at
    d["measures"]["sub"] = m
    return d


@pytest.mark.parametrize(
    "authored_at, code", [(None, "anchor_date_missing"), ("2026-02-01T00:00:00Z", "anchor_after_prereg")]
)
def test_gate_researcher_look_ahead(tmp_path, clean_dry, authored_at, code):
    repo = make_repo(tmp_path, clean_dry, study=anchor_study(authored_at))
    with pytest.raises(QuantLabError, match=rf"^\[{code}\]"):
        check_gate(*gate_args(repo), null_draws=200)


def test_gate_records_anchor_dates(tmp_path, clean_dry):
    repo = make_repo(tmp_path, clean_dry, study=anchor_study("2025-06-01T00:00:00Z"))
    r = check_gate(*gate_args(repo), null_draws=200)
    assert r.anchors == [{"column": "sub", "anchors_authored_at": "2025-06-01T00:00:00+00:00"}]


# --- fix round 1: blob-checked files, bound dry run, pushed prospective arm, git environment --------


def test_gate_refuses_an_ignored_never_committed_study(tmp_path, clean_dry):
    repo = make_repo(tmp_path / "a", clean_dry, ignore_study=True)
    assert repo.git("status", "--porcelain") == ""  # git status sees nothing
    with pytest.raises(QuantLabError, match=r"^\[not_committed\]"):
        check_gate(*gate_args(repo), null_draws=200)


def test_gate_refuses_a_study_untracked_after_its_commit(tmp_path, clean_dry):
    repo = make_repo(tmp_path, clean_dry)
    repo.git("rm", "-q", "--cached", "study.yaml")
    (repo.work / ".gitignore").write_text("study.yaml\n", encoding="utf-8")
    repo.commit(".gitignore", message="ignore the study")
    repo.push()
    assert repo.git("status", "--porcelain", "--", "study.yaml") == ""  # git status sees nothing
    with pytest.raises(QuantLabError, match=r"^\[uncommitted_changes\]"):
        check_gate(*gate_args(repo), null_draws=200)


@pytest.mark.parametrize("flag", ["--assume-unchanged", "--skip-worktree"])
def test_gate_sees_edits_hidden_from_git_status(tmp_git_repo, flag):
    tmp_git_repo.git("update-index", flag, "study.yaml")
    dirty_tree(tmp_git_repo)
    assert tmp_git_repo.git("status", "--porcelain") == ""
    with pytest.raises(QuantLabError, match=r"^\[uncommitted_changes\]"):
        check_gate(*gate_args(tmp_git_repo), null_draws=200)


def test_gate_dryrun_edit_hidden_from_git_status(tmp_git_repo):
    tmp_git_repo.git("update-index", "--assume-unchanged", "dryrun.json")
    body = json.loads(tmp_git_repo.dryrun.read_text(encoding="utf-8"))
    body["verdict"] = "clean"
    body["created_at"] = "edited"
    tmp_git_repo.dryrun.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(QuantLabError, match=r"^\[dryrun_uncommitted\]"):
        check_gate(*gate_args(tmp_git_repo), null_draws=200)


@pytest.mark.parametrize(
    "change",
    [
        {
            "criteria": {
                "null_draws": 200,
                "placebo_alpha": 1e-6,
                "n_tolerance": 0.10,
                "z_location": 3.29,
                "lookahead_instants": 3,
            }
        },
        {
            "criteria": {
                "null_draws": 50,
                "placebo_alpha": 0.05,
                "n_tolerance": 0.10,
                "z_location": 3.29,
                "lookahead_instants": 3,
            }
        },
        {
            "criteria": {
                "null_draws": 200,
                "placebo_alpha": 0.05,
                "n_tolerance": 0.5,
                "z_location": 3.29,
                "lookahead_instants": 3,
            }
        },
        {
            "criteria": {
                "null_draws": 200,
                "placebo_alpha": 0.05,
                "n_tolerance": 0.10,
                "z_location": 10.0,
                "lookahead_instants": 3,
            }
        },
        {
            "criteria": {
                "null_draws": 200,
                "placebo_alpha": 0.05,
                "n_tolerance": 0.10,
                "z_location": 3.29,
                "lookahead_instants": 0,
            }
        },
        {"criteria": None},
        {"expected_n": 31},
        {"seed": 8},
    ],
)
def test_gate_refuses_a_weakened_dry_run(tmp_git_repo, change):
    tmp_git_repo.write_dryrun(**change)
    with pytest.raises(QuantLabError, match=r"^\[dryrun_weakened\]"):
        check_gate(*gate_args(tmp_git_repo), null_draws=200)


def test_gate_accepts_stricter_criteria(tmp_git_repo):
    tmp_git_repo.write_dryrun(
        criteria={
            "null_draws": 500,
            "placebo_alpha": 0.10,
            "n_tolerance": 0.05,
            "z_location": 2.0,
            "lookahead_instants": 5,
        }
    )
    assert check_gate(*gate_args(tmp_git_repo), null_draws=200).label == "confirmatory"


def test_gate_dry_run_must_name_this_prereg(tmp_git_repo):
    tmp_git_repo.write_dryrun(prereg_hash=None)
    with pytest.raises(QuantLabError, match=r"^\[dryrun_hash_mismatch\]"):
        check_gate(*gate_args(tmp_git_repo), null_draws=200)


@pytest.mark.slow
def test_leaky_dry_run_with_weakened_criteria_cannot_pass_the_gate(tmp_path):
    """The reviewer's case: a leaky study dry-run with a tiny placebo alpha (and look-ahead off) comes out
    clean, but the gate refuses it."""
    r = dry_run(
        study_with_full_sample_tfidf(),
        CAT,
        tmp_path / "dry",
        null_draws=5,
        placebo_alpha=1e-6,
        lookahead_instants=0,
    )
    # With look-ahead off the dry run has no look-ahead evidence: suspect, whatever the other legs say.
    assert r.verdict == "suspect" and r.failing == [
        "measure tf: lookahead_untested (no truncation check could be made at any instant)"
    ]
    repo = make_repo(tmp_path / "repo", (None, tmp_path / "dry"), study=study_dict("full_sample"))
    with pytest.raises(QuantLabError, match=r"^\[dryrun_suspect\]"):
        check_gate(*gate_args(repo), null_draws=200)


def test_prospective_arm_unpushed_is_confirmatory_local(tmp_git_repo):
    _, snap, work, dry, cat = ok_args(tmp_git_repo, events_after_commit=True)
    repo_root = work
    with (repo_root / "prereg.yaml").open("a", encoding="utf-8") as fh:
        fh.write("description: local amendment\n")
    env = _env(tmp_git_repo.root, T_EARLY + timedelta(hours=1))
    subprocess.run(["git", "-C", str(work), "commit", "-q", "-am", "amend"], env=env, check=True)
    # the amendment does not change the analysis: refresh nothing else
    r = check_gate(work / "prereg.yaml", snap, work, dry, cat, null_draws=200, allow_unpushed=True)
    assert r.label == "confirmatory-local"
    with pytest.raises(QuantLabError, match=r"^\[not_pushed\]"):
        check_gate(work / "prereg.yaml", snap, work, dry, cat, null_draws=200)


def test_gate_unpushed_dry_run(tmp_git_repo):
    body = json.loads(tmp_git_repo.dryrun.read_text(encoding="utf-8"))
    body["created_at"] = "again"
    tmp_git_repo.dryrun.write_text(json.dumps(body), encoding="utf-8")
    tmp_git_repo.commit("dryrun.json", message="dry run again")
    with pytest.raises(QuantLabError, match=r"^\[not_pushed\]"):
        check_gate(*gate_args(tmp_git_repo), null_draws=200)
    assert (
        check_gate(*gate_args(tmp_git_repo), null_draws=200, allow_unpushed=True).label
        == "confirmatory-local"
    )


def test_gate_ignores_a_forged_author_date(tmp_git_repo):
    """Only the author date is back-dated; the committer date (what the gate reads) is honest."""
    with tmp_git_repo.prereg.open("a", encoding="utf-8") as fh:
        fh.write("description: amended\n")
    honest = T_COMMIT + timedelta(days=3)
    tmp_git_repo.git("add", "prereg.yaml")
    env = _env(tmp_git_repo.root, honest)
    env["GIT_AUTHOR_DATE"] = "2020-01-01T00:00:00+0000"
    subprocess.run(
        ["git", "-C", str(tmp_git_repo.work), "commit", "-q", "-m", "back-dated"], env=env, check=True
    )
    tmp_git_repo.push()
    # snapshot at T_COMMIT + 1 day: after the forged author date, before the honest committer date
    with pytest.raises(QuantLabError, match=r"^\[prereg_after_snapshot\]"):
        check_gate(*gate_args(tmp_git_repo), null_draws=200)
    tmp_git_repo.snapshot_at = honest + timedelta(days=1)
    assert check_gate(*gate_args(tmp_git_repo), null_draws=200).commit_time == honest


def test_gate_cannot_be_pointed_at_another_repository(tmp_git_repo, tmp_path, monkeypatch):
    other = tmp_path / "other"
    subprocess.run(["git", "init", "-q", "-b", "main", str(other)], env=_env(tmp_path), check=True)
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    r = check_gate(*gate_args(tmp_git_repo), null_draws=200)
    assert r.commit_sha == tmp_git_repo.git("rev-parse", "HEAD").strip()


# --- fix round 2: look-ahead against the study's as_of view ----------------------------------------


def _within_view_fit(ctx, source, item, ref, doc_type, scope):
    """A planted leak: IDF over every document the view shows, not clamped to the item's clock."""
    from collections import Counter

    from quant_lab.measures.novelty import _part_chunks

    docs = [d for d in ctx.view.documents(source, doc_type)]
    chunks = ctx.view.chunks(source, [d.doc_id for d in docs]) if docs else []
    by_doc: dict[str, set[str]] = {}
    for c in _part_chunks(chunks, ctx.params.get("part")):
        by_doc.setdefault(c.doc_id, set()).update(ctx.tokens(c.text, c.chunk_id))
    sets = [x for x in by_doc.values() if x]
    df: Counter = Counter()
    for x in sets:
        df.update(x)
    return len(sets), df


def test_dry_run_flags_a_within_view_fit(tmp_path, monkeypatch):
    from quant_lab.measures.novelty import TfidfNovelty

    monkeypatch.setattr(TfidfNovelty, "_document_frequencies", staticmethod(_within_view_fit))
    r = dry_run(clean_study(), CAT, tmp_path, null_draws=5)
    assert r.verdict == "suspect"
    assert any(f.startswith("measure tf: look_ahead") for f in r.failing)
    assert any("as_of view" in x.get("detail", "") for x in r.lookahead)
    # The failing line names what happened: the value differs from the as_of view's, nothing was injected.
    assert any(
        f.startswith("measure tf: look_ahead (its value at ") and f.endswith("in the as_of view)")
        for f in r.failing
    )
    assert not any("removed or injected" in f for f in r.failing)


def test_honest_tfidf_equal_at_the_item_time_and_at_as_of():
    from quant_lab.measures import bind_measure
    from quant_lab.pit.view import PointInTimeView
    from quant_lab.sources.base import event_known_at

    as_of = datetime(2025, 12, 31, tzinfo=UTC)
    events = PointInTimeView(CAT, as_of).events("ev", "note")
    for e in events:
        fn = bind_measure("novelty.tfidf", e, TFIDF)
        a, b = fn(PointInTimeView(CAT, event_known_at(e))), fn(PointInTimeView(CAT, as_of))
        assert (np.isnan(a) and np.isnan(b)) or a == b


def test_dry_run_warns_when_a_measure_is_never_testable(tmp_path, monkeypatch):
    import quant_lab.study.dryrun as dryrun_module

    def refuses(fn, catalog, t, *, rng, n_inject=20):
        raise QuantLabError("planted_refusal", "the measure refuses every truncated catalog")

    monkeypatch.setattr(dryrun_module, "assert_truncation_invariant", refuses)
    r = dry_run(clean_study(), CAT, tmp_path, null_draws=5)
    body = json.loads((tmp_path / DRYRUN_FILE).read_text(encoding="utf-8"))
    assert {x["outcome"] for x in body["lookahead"] if x["check"] == "truncation"} == {"not_testable"}
    assert [w["code"] for w in body["warnings"] if w["code"] == "lookahead_untested"] == [
        "lookahead_untested"
    ]
    # No look-ahead evidence is not a clean bill of health.
    assert r.verdict == "suspect" and body["verdict"] == "suspect"
    assert any(f.startswith("measure tf: lookahead_untested (") for f in r.failing)


def test_gate_refuses_non_finite_criteria(tmp_git_repo):
    body = json.loads(tmp_git_repo.dryrun.read_text(encoding="utf-8"))
    body["criteria"]["z_location"] = float("inf")
    tmp_git_repo.dryrun.write_text(json.dumps(body), encoding="utf-8")  # writes Infinity
    tmp_git_repo.commit("dryrun.json", message="hand edit")
    tmp_git_repo.push()
    with pytest.raises(QuantLabError, match=r"^\[bad_dryrun\]"):
        check_gate(*gate_args(tmp_git_repo), null_draws=200)


# --- fix round 1: the dry run's commit is ordered against the registration ----------------------------


def test_gate_records_the_dry_run_commit(tmp_git_repo):
    r = check_gate(*gate_args(tmp_git_repo), null_draws=200)
    assert r.dryrun_commit_sha == tmp_git_repo.git("rev-parse", "HEAD").strip()
    assert r.dryrun_commit_time == T_COMMIT and r.dryrun_commit_time <= r.commit_time
    assert r.to_dict()["dryrun_commit_time"] == T_COMMIT.isoformat()


def test_gate_refuses_a_dry_run_committed_after_the_registration(tmp_git_repo):
    body = json.loads(tmp_git_repo.dryrun.read_text(encoding="utf-8"))
    body["note"] = "recommitted later"
    tmp_git_repo.dryrun.write_text(json.dumps(body, indent=2), encoding="utf-8")
    tmp_git_repo.commit("dryrun.json", message="late dry run", when=T_COMMIT + timedelta(hours=1))
    tmp_git_repo.push()
    with pytest.raises(QuantLabError, match=r"^\[dryrun_after_registration\]"):
        check_gate(*gate_args(tmp_git_repo), null_draws=200)


def test_gate_accepts_a_dry_run_committed_before_the_registration(tmp_git_repo):
    with tmp_git_repo.prereg.open("a", encoding="utf-8") as fh:
        fh.write("description: prose edited later\n")  # prose: the analysis hash is unchanged
    tmp_git_repo.commit("prereg.yaml", message="prose", when=T_COMMIT + timedelta(hours=2))
    tmp_git_repo.push()
    r = check_gate(*gate_args(tmp_git_repo), null_draws=200)
    assert r.dryrun_commit_time < r.commit_time


# --- fix round 1: only a gated run is confirmatory ----------------------------------------------------


def test_run_study_refuses_a_confirmatory_label_without_the_gate(tmp_path):
    from quant_lab.study.runner import run_study

    for label in ("confirmatory", "confirmatory-local", "prospective"):
        with pytest.raises(QuantLabError, match=r"^\[ungated_confirmatory\]"):
            run_study(clean_study(), CAT, tmp_path / label, label=label, null_draws=200)
        assert not (tmp_path / label / "result.json").exists()


@pytest.mark.slow
def test_run_confirmatory_refuses_a_snapshot_other_than_the_gates(tmp_git_repo, tmp_path, monkeypatch):
    from quant_lab.study import confirm

    real = check_gate(*gate_args(tmp_git_repo), null_draws=200)
    monkeypatch.setattr(
        confirm, "check_gate", lambda *a, **k: dataclasses.replace(real, snapshot_id="0" * 64)
    )
    out = tmp_path / "run"
    with pytest.raises(QuantLabError, match=r"^\[snapshot_mismatch\]"):
        confirm.run_confirmatory(
            tmp_git_repo.prereg,
            CAT,
            out,
            snapshot=snapshot_for(tmp_git_repo),
            dryrun_path=tmp_git_repo.dryrun,
            null_draws=200,
        )
    assert not (out / "result.json").exists()


@pytest.mark.slow
@pytest.mark.parametrize("field", ["dryrun_hash", "prereg_hash"])
def test_run_confirmatory_refuses_files_changed_after_the_gate(tmp_git_repo, tmp_path, monkeypatch, field):
    from quant_lab.study import confirm

    real = check_gate(*gate_args(tmp_git_repo), null_draws=200)
    monkeypatch.setattr(confirm, "check_gate", lambda *a, **k: dataclasses.replace(real, **{field: "f" * 64}))
    with pytest.raises(QuantLabError, match=r"^\[gate_stale\]"):
        confirm.run_confirmatory(
            tmp_git_repo.prereg,
            CAT,
            tmp_path / "run",
            snapshot=snapshot_for(tmp_git_repo),
            dryrun_path=tmp_git_repo.dryrun,
            null_draws=200,
        )
    assert not (tmp_path / "run").exists()


# --- final review: an item document known after its row's instant ----------------------------------


def late_catalog(delay: timedelta, every: int = 1) -> Catalog:
    """The planted catalog with every ``every``-th note's document known ``delay`` after its event."""
    from dataclasses import replace

    text = CAT.get("text")
    late = {f"d{i}" for i in range(0, 30, every)}
    docs = [
        replace(d, known_at=KnownAt(d.known_at.at + delay, d.known_at.kind, d.known_at.basis))
        if d.doc_id in late
        else d
        for d in text.documents()
    ]
    return Catalog({"text": MemText(docs), "vec": CAT.get("vec"), "mkt": CAT.get("mkt"), "ev": CAT.get("ev")})


def test_dry_run_counts_an_item_unknown_at_its_instant_as_look_ahead(tmp_path):
    r = dry_run(clean_study(), late_catalog(timedelta(days=5)), tmp_path, null_draws=5)
    assert r.verdict == "suspect"
    instants = [x for x in r.lookahead if x["check"] == "truncation"]
    assert len(instants) == 3 and {x["outcome"] for x in instants} == {"look_ahead"}
    assert all("[lookahead]" in x["detail"] for x in instants)
    (vis,) = [x for x in r.lookahead if x["check"] == "item_visibility"]
    assert vis["outcome"] == "look_ahead" and vis["n_checked"] == 30 and vis["n_not_known"] == 30
    assert any(f.startswith("measure tf: look_ahead (") and "not known at" in f for f in r.failing)


def test_one_invariant_instant_is_look_ahead_evidence(tmp_path, monkeypatch):
    import quant_lab.study.dryrun as dryrun_module

    honest = dryrun_module.assert_truncation_invariant
    calls = []

    def first_only(fn, catalog, t, *, rng, n_inject=20):
        calls.append(t)
        if len(calls) > 1:
            raise QuantLabError("planted_refusal", "not testable after the first instant")
        return honest(fn, catalog, t, rng=rng, n_inject=n_inject)

    monkeypatch.setattr(dryrun_module, "assert_truncation_invariant", first_only)
    r = dry_run(clean_study(), CAT, tmp_path, null_draws=5)
    outcomes = [x["outcome"] for x in r.lookahead if x["check"] == "truncation"]
    assert outcomes == ["invariant", "not_testable", "not_testable"]
    assert r.verdict == "clean"


def test_dry_run_checks_item_visibility_for_every_kept_event(tmp_path):
    # Only d1 is late: the three evenly spread instants miss it, the visibility check does not.
    from dataclasses import replace

    text = CAT.get("text")
    docs = [
        replace(d, known_at=KnownAt(d.known_at.at + timedelta(days=5), "published", "test"))
        if d.doc_id == "d1"
        else d
        for d in text.documents()
    ]
    cat = Catalog({"text": MemText(docs), "vec": CAT.get("vec"), "mkt": CAT.get("mkt"), "ev": CAT.get("ev")})
    r = dry_run(clean_study(), cat, tmp_path, null_draws=5)
    assert {x["outcome"] for x in r.lookahead if x["check"] == "truncation"} == {"invariant"}
    (vis,) = [x for x in r.lookahead if x["check"] == "item_visibility"]
    assert vis["event_ids"] == ["e1"] and vis["n_not_known"] == 1
    assert r.verdict == "suspect"


# --- final review: the dry run's snapshot next to the run's ----------------------------------------


def test_gate_records_the_dry_runs_snapshot(tmp_git_repo):
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("error")  # the same data: no warning
        g = check_gate(*gate_args(tmp_git_repo), null_draws=200)
    assert g.dryrun_snapshot_id == g.snapshot_id
    assert g.to_dict()["dryrun_snapshot_id"] == g.snapshot_id
    tmp_git_repo.write_dryrun(snapshot_id="f" * 64)
    with pytest.warns(UserWarning, match=r"^\[dryrun_other_snapshot\]"):
        g = check_gate(*gate_args(tmp_git_repo), null_draws=200)
    assert g.dryrun_snapshot_id == "f" * 64 != g.snapshot_id


@pytest.mark.slow
def test_run_warns_when_the_dry_run_read_other_data(tmp_path):
    from quant_lab.study.runner import run_study

    snap = create_snapshot(CAT, tmp_path / "snap").snapshot_id
    for dry_snap, warned in ((snap, False), ("f" * 64, True)):
        gate = {
            "prereg": {"label": "confirmatory", "snapshot_id": snap},
            "dryrun_ref": {"snapshot_id": dry_snap},
        }
        r = run_study(
            clean_study(), CAT, tmp_path / dry_snap[:4], label="confirmatory", null_draws=200, gate=gate
        )
        codes = [w.code for w in r.warnings]
        assert ("dryrun_other_snapshot" in codes) is warned
