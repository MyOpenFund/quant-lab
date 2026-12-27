"""Study spec, validator, runner and result schema."""

from __future__ import annotations

import copy
import json
import math
import re
import socket
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from quant_lab.data.records import Document, EntityRef, Event, KnownAt
from quant_lab.data.series import SeriesFrame
from quant_lab.encode.cards import EncoderCard
from quant_lab.encode.store import EmbeddingSet
from quant_lab.errors import QuantLabError
from quant_lab.graph import REFERENCE_SELECTORS
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.sources.files import chunk_document
from quant_lab.sources.registry import Catalog
from quant_lab.study.result import Result
from quant_lab.study.runner import run_study
from quant_lab.study.spec import StudySpec, analysis_hash, load_study
from quant_lab.study.validate import Problem, validate_study

NY = ZoneInfo("America/New_York")
CAL = TradingCalendar("XNYS")
DIM = 4
WORDS = [
    "growth",
    "inflation",
    "rates",
    "demand",
    "supply",
    "outlook",
    "risk",
    "guidance",
    "margin",
    "cost",
    "price",
    "volume",
    "credit",
    "policy",
    "forecast",
    "revenue",
    "capacity",
    "orders",
    "labour",
    "energy",
]
SERIES_SESSIONS = CAL.sessions_in_range(date(2023, 6, 1), date(2025, 6, 30))
AS_OF = datetime(2025, 12, 31, tzinfo=UTC)


# --- in-memory sources -------------------------------------------------------------------------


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


class MemVectors:
    licence = "MIT-test"

    def __init__(self, docs, card, name="vec", seed=3):
        self.name = name
        self.encoder = card
        chunks = [c for d in docs for c in chunk_document(d)]
        rng = np.random.default_rng(seed)
        rows = rng.standard_normal((len(chunks), card.dim))
        self._set = EmbeddingSet(rows, [c.chunk_id for c in chunks], ["0" * 64] * len(chunks), card)

    def load(self):
        return self._set

    def fingerprint(self):
        return []


class MemSeries:
    licence = "ODbL-test"

    def __init__(self, frames, roles=None, name="mkt"):
        self.name = name
        self._frames = dict(frames)
        self._roles = dict(roles or {})

    def series_ids(self):
        return sorted(self._frames)

    def series(self, series_id):
        if series_id not in self._frames:
            raise QuantLabError("unknown_series", series_id)
        return SeriesFrame.from_frame(self._frames[series_id])

    def table_roles(self):
        return {s: self._roles.get(s, "observations") for s in self._frames}

    def system_knowledge_reasons(self):
        return {s: "test" for s, r in self._roles.items() if r == "system_knowledge"}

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


def card(cutoff: date) -> EncoderCard:
    return EncoderCard(
        model_id="test/encoder",
        revision="r1",
        dim=DIM,
        release_date=cutoff,
        release_source="test",
        training_cutoff=None,
        cutoff_source=None,
        licence="MIT",
    )


def text(rng) -> str:
    return "\n\n".join(" ".join(rng.choice(WORDS, size=int(rng.integers(6, 12)))) + "." for _ in range(2))


def daily_frame(series_id, entity, values, sessions):
    rows = []
    for d, v in zip(sessions, values, strict=True):
        observed = datetime.combine(d, time(16, 0), tzinfo=NY)
        rows.append(
            {
                "series_id": series_id,
                "entity": entity,
                "valid_date": d,
                "observed_at": observed,
                "known_at": observed + timedelta(hours=1),
                "known_at_kind": "published",
                "known_at_basis": "test",
                "value": float(v),
            }
        )
    return pd.DataFrame(rows)


def event_catalog(n_events=50, n_post=19, step=4, late_on_cutoff=False):
    """Events every ``step`` sessions from 2024-01-02; the encoder's cutoff leaves ``n_post`` after it.

    ``late_on_cutoff``: the event on the cutoff's date is at 20:30 New York, already the next day in UTC."""
    rng = np.random.default_rng(11)
    start = SERIES_SESSIONS.index(date(2024, 1, 2))
    days = [SERIES_SESSIONS[start + step * i] for i in range(n_events)]
    docs, events = [], []
    for i, d in enumerate(days):
        late = late_on_cutoff and i == n_events - n_post - 1
        t = datetime.combine(d, time(20, 30) if late else time(14, 0), tzinfo=NY)
        doc = Document(
            f"d{i}",
            EntityRef("code", "A"),
            "note",
            t - timedelta(hours=2),
            KnownAt(t - timedelta(hours=1), "published", "test"),
            {"text": text(rng)},
        )
        docs.append(doc)
        events.append(Event("note", f"e{i}", EntityRef("code", "A"), t, (doc.doc_id,), {"x": float(i)}))
    cutoff = days[n_events - n_post - 1]
    values = 4.0 + np.cumsum(rng.normal(0.0, 0.01, len(SERIES_SESSIONS)))
    cat = Catalog(
        {
            "text": MemText(docs),
            "vec": MemVectors(docs, card(cutoff)),
            "mkt": MemSeries({"y": daily_frame("y", "Y", values, SERIES_SESSIONS)}),
            "ev": MemEvents(events),
        }
    )
    return cat, cutoff


CAT, CUTOFF = event_catalog()

NOVELTY = {"text_source": "text", "vector_source": "vec", "part": "text"}


def event_study(**over):
    base = {
        "schema": "quant-lab/study/v1",
        "id": "synthetic-event",
        "label": "Synthetic event study",
        "question": "Does a new note move the series more when its text is more novel?",
        "seed": 7,
        "as_of": "2025-12-31T00:00:00Z",
        "sources": {
            "text": {"kind": "memory", "name": "text"},
            "vec": {"kind": "memory", "name": "vectors"},
            "mkt": {"kind": "memory", "name": "series"},
            "ev": {"kind": "memory", "name": "events"},
        },
        "design": {
            "type": "event",
            "event_source": "ev",
            "event_type": "note",
            "align": "close_to_close",
            "non_trading_day": "next",
        },
        "embedding_set": {"source": "vec"},
        "measures": {
            "emb": {"measure": "novelty.embedding", "params": dict(NOVELTY)},
            "terms": {"measure": "novelty.terms", "params": dict(NOVELTY)},
        },
        "targets": {"move": {"source": "mkt", "series_id": "y", "entity": "Y", "fn": {"name": "abs_change"}}},
        "controls": {},
        "tests": [
            {
                "id": "t_emb",
                "measure": "emb",
                "target": "move",
                "method": "partial_spearman",
                "direction": "positive",
                "effect": 0.3,
                "primary": True,
            },
            {
                "id": "t_terms",
                "measure": "terms",
                "target": "move",
                "method": "partial_spearman",
                "direction": "positive",
                "effect": 0.3,
            },
        ],
        "families": {"main": {"tests": ["t_emb", "t_terms"]}},
    }
    out = copy.deepcopy(base)
    out.update(copy.deepcopy(over))
    return out


STUDY = StudySpec.model_validate(event_study())
STUDY_WITH_19_POST_CUTOFF = STUDY  # the catalog's encoder cutoff leaves 19 events after it


def codes(problems: list[Problem]) -> set[str]:
    return {p.code for p in problems}


def strip(result: Result, *keys: str) -> dict:
    d = json.loads(result.model_dump_json(by_alias=True))
    for k in keys:
        d.pop(k, None)
    return d


def study_with(**over) -> StudySpec:
    return StudySpec.model_validate(event_study(**over))


GRAPH_PARAMS = {**NOVELTY, "window_days": 90}
graph_test_without_novelty_control = {
    "measures": {
        "spec": {"measure": "graph.spectral_distance", "params": GRAPH_PARAMS},
        "emb": {"measure": "novelty.embedding", "params": dict(NOVELTY)},
        "terms": {"measure": "novelty.terms", "params": dict(NOVELTY)},
    },
    "tests": [
        {
            "id": "t_graph",
            "measure": "spec",
            "target": "move",
            "method": "partial_spearman",
            "direction": "positive",
        },
        {
            "id": "t_terms",
            "measure": "terms",
            "target": "move",
            "method": "partial_spearman",
            "direction": "positive",
        },
    ],
    "families": {"main": {"tests": ["t_graph", "t_terms"]}},
}
embedding_only = {
    "tests": [
        {
            "id": "t_emb",
            "measure": "emb",
            "target": "move",
            "method": "partial_spearman",
            "direction": "positive",
        },
    ],
    "families": {"main": {"tests": ["t_emb"]}},
}


# --- brief tests -------------------------------------------------------------------------------


MIN_STUDY = event_study()


def test_unknown_key_refused():
    with pytest.raises(ValidationError):
        StudySpec.model_validate({**MIN_STUDY, "typo_key": 1})


def test_graph_measure_without_baseline_is_a_problem():
    assert "baseline_missing" in codes(
        validate_study(study_with(**graph_test_without_novelty_control), label="exploratory")
    )


def test_embedding_test_without_encoder_free_sibling_is_a_problem():
    assert "encoder_free_missing" in codes(validate_study(study_with(**embedding_only), label="exploratory"))


def test_encoder_split_present_and_no_inference_below_20_post_cutoff(tmp_path):
    r = run_study(STUDY_WITH_19_POST_CUTOFF, CAT, tmp_path, label="exploratory", null_draws=10)
    s = r.tests[0].encoder_split
    assert s.post.n == 19 and s.post.p is None


def test_result_has_no_absolute_paths(tmp_path):
    text = run_study(STUDY, CAT, tmp_path, label="exploratory", null_draws=10).model_dump_json()
    assert "/home/" not in text
    assert str(tmp_path) not in text and "/tmp" not in text
    assert socket.gethostname() not in text


def test_double_run_identical_except_run_id(tmp_path):
    a, b = (run_study(STUDY, CAT, tmp_path / d, label="exploratory", null_draws=20) for d in ("a", "b"))
    assert strip(a, "run_id", "created_at") == strip(b, "run_id", "created_at")
    assert a.run_id != b.run_id


# --- spec --------------------------------------------------------------------------------------


def test_unknown_nested_keys_refused():
    bad = event_study()
    bad["tests"][0]["tpyo"] = 1
    with pytest.raises(ValidationError):
        StudySpec.model_validate(bad)
    bad = event_study()
    bad["design"]["sample"] = {"start": "2024-01-01", "extra": 1}
    with pytest.raises(ValidationError):
        StudySpec.model_validate(bad)


def test_wrong_schema_and_cross_references_refused():
    with pytest.raises(ValidationError):
        StudySpec.model_validate({**MIN_STUDY, "schema": "quant-lab/study/v0"})
    bad = event_study()
    bad["tests"][0]["measure"] = "nope"
    with pytest.raises(ValidationError, match="nope"):
        StudySpec.model_validate(bad)
    bad = event_study(families={"main": {"tests": ["t_emb", "ghost"]}})
    with pytest.raises(ValidationError, match="ghost"):
        StudySpec.model_validate(bad)
    bad = event_study()
    bad["tests"][0]["method"] = "fama_macbeth"  # a panel method in an event design
    with pytest.raises(ValidationError, match="fama_macbeth"):
        StudySpec.model_validate(bad)
    bad = event_study()
    bad["measures"]["emb"]["measure"] = "not.registered"
    with pytest.raises(ValidationError, match="not.registered"):
        StudySpec.model_validate(bad)


def test_load_study_reads_yaml_and_resolves_env_in_source_config(tmp_path, monkeypatch):
    import yaml

    raw = event_study()
    raw["sources"]["text"] = {
        "kind": "files",
        "name": "documents",
        "config": {"path": "${QL_DATA}/docs.jsonl"},
    }
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    monkeypatch.setenv("QL_DATA", "/somewhere/data")
    spec = load_study(path)
    assert spec.sources["text"].config["path"] == "/somewhere/data/docs.jsonl"
    # the host path never reaches the analysis hash
    monkeypatch.setenv("QL_DATA", "/elsewhere")
    assert analysis_hash(load_study(path)) == analysis_hash(spec)
    monkeypatch.delenv("QL_DATA")
    with pytest.raises(QuantLabError, match=r"^\[missing_env\]"):
        load_study(path)
    monkeypatch.setenv("QL_DATA", "/somewhere/data")
    raw["typo_key"] = 1
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(QuantLabError, match=r"^\[bad_study\]"):
        load_study(path)


def test_analysis_hash_covers_the_analysis_not_the_prose():
    h = analysis_hash(STUDY)
    assert len(h) == 64
    renamed = study_with(id="other", label="Other label", question="Another question?", description="prose")
    assert analysis_hash(renamed) == h
    tests = copy.deepcopy(event_study()["tests"])
    tests[0]["description"] = "a free-text note"
    assert analysis_hash(study_with(tests=tests)) == h
    tests[0]["method"] = "ols_hac"
    assert analysis_hash(study_with(tests=tests)) != h
    assert analysis_hash(study_with(seed=8)) != h


# --- validator ---------------------------------------------------------------------------------


def test_allow_no_baseline_needs_a_reason():
    spec = study_with(**graph_test_without_novelty_control, allow_no_baseline={"t_graph": "pilot read only"})
    assert "baseline_missing" not in codes(validate_study(spec, label="exploratory"))
    with pytest.raises(ValidationError):
        study_with(**graph_test_without_novelty_control, allow_no_baseline={"t_graph": " "})


def test_graph_measure_with_its_baseline_control_passes():
    over = copy.deepcopy(graph_test_without_novelty_control)
    over["tests"][0]["controls"] = ["emb"]
    assert "baseline_missing" not in codes(validate_study(study_with(**over), label="exploratory"))


def test_encoder_free_sibling_must_share_the_target():
    over = copy.deepcopy(embedding_only)
    over["targets"] = {
        "move": {"source": "mkt", "series_id": "y", "entity": "Y", "fn": {"name": "abs_change"}},
        "other": {
            "source": "mkt",
            "series_id": "y",
            "entity": "Y",
            "fn": {"name": "fwd_mean_abs", "args": [5]},
        },
    }
    over["tests"].append(
        {
            "id": "t_terms",
            "measure": "terms",
            "target": "other",
            "method": "partial_spearman",
            "direction": "positive",
        }
    )
    assert "encoder_free_missing" in codes(validate_study(study_with(**over), label="exploratory"))
    over["tests"][1]["target"] = "move"
    assert "encoder_free_missing" not in codes(validate_study(study_with(**over), label="exploratory"))


def test_full_sample_tfidf_is_not_an_encoder_free_sibling():
    over = copy.deepcopy(embedding_only)
    over["measures"] = {
        "emb": {"measure": "novelty.embedding", "params": dict(NOVELTY)},
        "tf": {"measure": "novelty.tfidf", "params": {**NOVELTY, "fit_scope": "full_sample"}},
    }
    over["tests"].append(
        {
            "id": "t_tf",
            "measure": "tf",
            "target": "move",
            "method": "partial_spearman",
            "direction": "positive",
        }
    )
    assert "encoder_free_missing" in codes(validate_study(study_with(**over), label="exploratory"))
    over["measures"]["tf"]["params"]["fit_scope"] = "point_in_time"
    assert "encoder_free_missing" not in codes(validate_study(study_with(**over), label="exploratory"))


def test_prior_control_missing_unless_controlled_or_reasoned():
    tl = {"priors": {"note": ["flash"]}}
    assert "prior_control_missing" in codes(validate_study(study_with(timeline=tl), label="exploratory"))
    reasoned = {**tl, "reason": "the flash estimate is not public in this sample"}
    assert "prior_control_missing" not in codes(
        validate_study(study_with(timeline=reasoned), label="exploratory")
    )
    controls = {
        "prior": {
            "type": "prior_event",
            "source": "ev",
            "prior_type": "flash",
            "target": {"source": "mkt", "series_id": "y", "entity": "Y", "fn": {"name": "abs_change"}},
        }
    }
    spec = study_with(timeline=tl, controls=controls)  # declared, but no test uses it
    assert "prior_control_missing" in codes(validate_study(spec, label="exploratory"))
    tests = copy.deepcopy(event_study()["tests"])
    for t in tests:
        t["controls"] = ["prior"]
    spec = study_with(timeline=tl, controls=controls, tests=tests)
    assert "prior_control_missing" not in codes(validate_study(spec, label="exploratory"))


def selection_study(siblings: tuple[str, ...], same_column: bool = False):
    tests = copy.deepcopy(event_study()["tests"])
    tests[0]["selection"] = True
    measures = copy.deepcopy(event_study()["measures"])
    for name in siblings:
        col = "emb" if same_column else f"emb_{name}"
        if not same_column:
            measures[col] = {"measure": "novelty.embedding", "params": {**NOVELTY, "selector": name}}
        tests.append(
            {
                "id": f"t_{name}",
                "measure": col,
                "target": "move",
                "method": "partial_spearman",
                "direction": "positive",
                "reference_selector": name,
                "sibling_of": "t_emb",
            }
        )
    return study_with(tests=tests, measures=measures)


def test_selection_measure_needs_every_reference_selector_sibling():
    got = validate_study(selection_study(REFERENCE_SELECTORS[:3]), label="exploratory")
    missing = [p for p in got if p.code == "reference_selector_missing"]
    assert (
        len(missing) == 1
        and "kdpp_greedy" not in missing[0].message
        and "farthest_first" in missing[0].message
    )
    assert "reference_selector_missing" not in codes(
        validate_study(selection_study(REFERENCE_SELECTORS), label="exploratory")
    )
    # five labels on one column compute the same thing five times: refused
    same = validate_study(selection_study(REFERENCE_SELECTORS, same_column=True), label="exploratory")
    msgs = [p.message for p in same if p.code == "reference_selector_missing"]
    assert len(msgs) == 1 and all(f"'{n}'" in msgs[0] for n in REFERENCE_SELECTORS)
    bad = selection_study(REFERENCE_SELECTORS).model_dump(by_alias=True, mode="json")
    bad["measures"]["emb_mmr"]["params"]["selector"] = "farthest_first"  # label and computation disagree
    got = validate_study(StudySpec.model_validate(bad), label="exploratory")
    assert any(p.code == "reference_selector_missing" and "'mmr'" in p.message for p in got)


def audit_study(stability):
    over = copy.deepcopy(graph_test_without_novelty_control)
    over["tests"][0]["controls"] = ["emb"]
    if stability is not None:
        over["measures"]["spec"]["stability"] = stability
    return study_with(**over)


def test_measure_audit_only_below_the_floor_or_unmeasured():
    assert "measure_audit_only" in codes(validate_study(audit_study(None), label="exploratory"))
    low = {"value": 0.41, "source": "bootstrap of chunks, scale check"}
    assert "measure_audit_only" in codes(validate_study(audit_study(low), label="exploratory"))
    ok = {"value": 0.78, "source": "bootstrap of themes, scale check"}
    assert "measure_audit_only" not in codes(validate_study(audit_study(ok), label="exploratory"))
    with pytest.raises(ValidationError):
        audit_study({"value": 0.8})  # a measured stability states its source


def test_null_too_small_for_every_confirmatory_label():
    ok = {"value": 0.78, "source": "bootstrap"}
    spec = audit_study(ok)
    for label in ("confirmatory", "confirmatory-local", "prospective"):
        assert "null_too_small" in codes(validate_study(spec, label=label, null_draws=199))
        assert "null_too_small" in codes(validate_study(STUDY, label=label, null_draws=10))  # baselines too
        assert "null_too_small" not in codes(validate_study(STUDY, label=label, null_draws=200))
    assert "null_too_small" not in codes(validate_study(spec, label="exploratory", null_draws=10))


def test_validator_refuses_an_unknown_label():
    with pytest.raises(QuantLabError, match=r"^\[bad_label\]"):
        validate_study(STUDY, label="final")


def test_confirmatory_run_with_a_problem_raises_a_coded_error(tmp_path):
    with pytest.raises(QuantLabError, match=r"^\[encoder_free_missing\]"):
        run_study(study_with(**embedding_only), CAT, tmp_path, label="confirmatory", null_draws=10)


def test_exploratory_run_records_problems_as_warnings(tmp_path):
    r = run_study(study_with(**embedding_only), CAT, tmp_path, label="exploratory", null_draws=10)
    found = [w for w in r.warnings if w.code == "encoder_free_missing"]
    assert found and found[0].origin == "validator"


# --- runner and result ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    return run_study(STUDY, CAT, tmp_path_factory.mktemp("run"), label="exploratory", null_draws=20)


def test_result_schema_and_disclosures(result, tmp_path):
    d = json.loads(result.model_dump_json(by_alias=True))
    assert d["schema"] == "quant-lab/result/v1" and d["label"] == "exploratory"
    assert d["study"]["id"] == "synthetic-event" and d["study"]["analysis_hash"] == analysis_hash(STUDY)
    assert d["prereg"] is None and d["dryrun_ref"] is None
    assert set(d["environment"]["packages"]) >= {"numpy", "eigenmind", "myopenfund-quant-lab"}
    assert d["environment"]["python"].count(".") == 2
    assert d["licences"] == {"ev": "CC0-test", "mkt": "ODbL-test", "text": "CC0-test", "vec": "MIT-test"}
    assert d["encoders"][0]["card"]["model_id"] == "test/encoder"
    assert d["encoders"][0]["effective_cutoff"] == CUTOFF.isoformat()
    assert d["encoders"][0]["cutoff_basis"] == "release_date"
    design = d["design"]
    assert design["dropped"]["measure_nan"] == 1  # the first note has no previous note
    assert design["meta"]["target_vintage"] and design["n_rows"] == 49
    assert design["sample"]["n_events_in_sample"] == 50
    assert "diagnostics" not in design
    t = {x["test_id"]: x for x in d["tests"]}
    emb = t["t_emb"]
    assert emb["null_draws"] == 20 and emb["null"]["n_nan"] == 0
    p = emb["p_null"]
    assert emb["null_mc_se"] == pytest.approx(math.sqrt(p * (1 - p) / 20))
    assert emb["freedman_lane"]["n_draws"] == 500 and 0 < emb["p_fl"] <= 1
    assert emb["placebo"]["min_abs"] == 6 and 0 < emb["p_placebo"] <= 1
    assert emb["verdict"]["family"] == "main" and emb["verdict"]["reason"] in {
        None,
        "wrong_direction",
        "analytic",
        "null",
        "bh",
        "missing_p",
        "missing_estimate",
    }
    assert t["t_terms"]["encoder_split"] is None  # encoder-free
    assert d["seeds"]["root"] == 7 and set(d["seeds"]["tests"]) == {"t_emb", "t_terms"}
    assert d["seeds"]["tests"]["t_emb"]["null"] != d["seeds"]["tests"]["t_terms"]["null"]
    assert d["plain"]["answer"] in {"yes", "no", "not enough data"}
    assert d["plain"]["question"] == STUDY.question
    assert d["plain"]["does_not_show"]
    assert "test/encoder" in d["disclosure"] and CUTOFF.isoformat() in d["disclosure"]


def test_plain_box_is_not_enough_data_when_the_primary_lacks_post_cutoff_events(result):
    # t_emb is primary and encoder-based with 19 post-cutoff events (< 20): its split has no inference
    assert result.plain.answer == "not enough data"
    assert any("20" in s for s in result.plain.does_not_show)


def test_power_and_split_details(result):
    s = result.tests[0].encoder_split
    assert s.pre.n == 30 and s.unit == "events" and s.min_post == 20
    assert s.share_pre == pytest.approx(30 / 49)
    assert s.post.power is not None and s.post.power < 0.5
    assert any(w.code == "low_power" for w in result.warnings)


def test_null_checkpoints_live_under_out_dir_and_carry_the_identity(tmp_path):
    run_study(STUDY, CAT, tmp_path, label="exploratory", null_draws=10)
    files = sorted((tmp_path / "null").glob("*.jsonl"))
    assert [f.name for f in files] == ["t_emb.jsonl", "t_terms.jsonl"]
    head = json.loads(files[0].read_text().splitlines()[0])
    assert analysis_hash(STUDY) in head["identity"]
    assert (tmp_path / "result.json").is_file()
    stored = json.loads((tmp_path / "result.json").read_text())
    assert stored["schema"] == "quant-lab/result/v1"


def test_run_is_reproducible_across_workers(tmp_path):
    a = run_study(STUDY, CAT, tmp_path / "a", label="exploratory", null_draws=10)
    b = run_study(STUDY, CAT, tmp_path / "b", label="exploratory", null_draws=10, workers=2)
    assert strip(a, "run_id", "created_at") == strip(b, "run_id", "created_at")


def test_enough_post_cutoff_events_give_inference(tmp_path):
    cat, _ = event_catalog(n_events=50, n_post=25)
    r = run_study(STUDY, cat, tmp_path, label="exploratory", null_draws=10)
    s = r.tests[0].encoder_split
    assert s.post.n == 25 and s.post.p is not None and s.post.estimate is not None


def test_sample_rule_filters_events(tmp_path):
    design = {**event_study()["design"], "sample": {"start": "2024-03-01"}}
    r = run_study(study_with(design=design), CAT, tmp_path, label="exploratory", null_draws=10)
    first = r.design["sample"]["first_event"]
    assert first >= "2024-03-01" and r.design["sample"]["n_events_in_sample"] < 50


# --- panel ---------------------------------------------------------------------------------------


def panel_catalog(cutoff=date(2023, 8, 10)):
    rng = np.random.default_rng(5)
    sessions = CAL.sessions_in_range(date(2023, 1, 3), date(2025, 6, 30))
    entities = [f"F{i}" for i in range(6)]
    frames, members, docs, events = [], [], [], []
    for e in entities:
        tr = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(sessions))))
        frames.append(daily_frame("tr", e, tr, sessions))
        known = datetime(2023, 1, 1, tzinfo=UTC)
        members.append(
            {
                "series_id": "members",
                "entity": e,
                "valid_date": date(2023, 1, 1),
                "observed_at": known,
                "known_at": known,
                "known_at_kind": "published",
                "known_at_basis": "test",
                "value": 1.0,
            }
        )
        for m in range(18):
            day = date(2023, 6, 1) + timedelta(days=30 * m + int(rng.integers(0, 5)))
            t = datetime.combine(day, time(10, 0), tzinfo=NY)
            doc = Document(
                f"{e}_{m}",
                EntityRef("code", e),
                "filing",
                t,
                KnownAt(t, "published", "test"),
                {"text": text(rng)},
            )
            docs.append(doc)
            events.append(Event("filing", f"{e}_{m}", EntityRef("code", e), t, (doc.doc_id,), {}))
    cat = Catalog(
        {
            "text": MemText(docs),
            "vec": MemVectors(docs, card(cutoff)),
            "mkt": MemSeries({"tr": pd.concat(frames), "members": pd.DataFrame(members)}),
            "ev": MemEvents(events),
        }
    )
    return cat


def panel_study(**over):
    base = event_study(
        id="synthetic-panel",
        design={
            "type": "panel",
            "event_source": "ev",
            "event_type": "filing",
            "windows": {"fwd": [2, 22]},
            "period": "month",
            "min_entities": 4,
            "universe": "members",
        },
        targets={"tr": {"source": "mkt", "series_id": "tr"}},
        tests=[
            {
                "id": "t_emb",
                "measure": "emb",
                "target": "fwd",
                "method": "fama_macbeth",
                "direction": "positive",
                "primary": True,
            },
            {
                "id": "t_terms",
                "measure": "terms",
                "target": "fwd",
                "method": "fama_macbeth",
                "direction": "positive",
            },
            {
                "id": "t_sort",
                "measure": "terms",
                "target": "fwd",
                "method": "quantile_sorts",
                "quantiles": 2,
                "overlapping": False,
                "direction": "positive",
            },
        ],
        families={"main": {"tests": ["t_emb", "t_terms"]}},
    )
    base.update(over)
    return StudySpec.model_validate(base)


def test_panel_study_runs_fama_macbeth_sorts_and_the_period_split(tmp_path):
    r = run_study(panel_study(), panel_catalog(), tmp_path, label="exploratory", null_draws=10)
    t = {x.test_id: x for x in r.tests}
    fm = t["t_emb"]
    assert fm.method == "fama_macbeth" and fm.lrv == "ewc" and fm.analytic_p_oversized is False
    assert fm.p_placebo is None and fm.placebo is None  # date-shift placebos belong to event designs
    assert fm.freedman_lane is not None and fm.freedman_lane["n_draws"] == 500
    s = fm.encoder_split
    assert s.unit == "periods" and s.min_post == 12 and s.post.n >= 12 and s.post.p is not None
    assert t["t_sort"].analytic["t_overstated"] is False
    assert r.design["meta"]["design"] == "panel" and r.design["n_members"]["max"] == 6
    assert "benchmark_truncated" in r.design["meta"]
    assert "t_sort" not in {v.test_id for v in r.families["main"]}


def test_panel_study_refuses_event_methods():
    bad = panel_study().model_dump(by_alias=True, mode="json")
    bad["tests"][0]["method"] = "partial_spearman"
    with pytest.raises(ValidationError, match="partial_spearman"):
        StudySpec.model_validate(bad)


# --- diagnostics disclosures, other estimators ------------------------------------------------------


@pytest.fixture
def diag_measure(monkeypatch):
    import warnings as _warnings

    from quant_lab.errors import QuantLabWarning
    from quant_lab.measures import base
    from quant_lab.measures.base import MeasureInfo, measure, record

    monkeypatch.setattr(base, "_REGISTRY", dict(base._REGISTRY))

    @measure(MeasureInfo("test.study_diag", "custom", "attrs['x'] of the item", "exact"))
    class DiagMeasure:
        PARAMS = frozenset({"rule"})

        def compute(self, ctx):
            record(ctx, "current_graph", {"rule_hash": "r" + str(ctx.params["rule"]["k"]), "eigengap": 0.5})
            record(ctx, "anchors_authored_at", "2024-01-01T00:00:00+00:00")
            record(ctx, "reference_selection", {"selector": "kdpp_greedy", "native": 3, "completed": 1})
            _warnings.warn(QuantLabWarning("[selector_completed] 1 index completed"), stacklevel=2)
            return float(ctx.item.attrs["x"]) % 7.0 - 3.0


def test_diagnostics_reach_graph_summaries_anchors_and_selector_records(tmp_path, diag_measure):
    spec = study_with(
        graph_rule={"rule": "mutual_knn", "k": 5},
        targets={
            "move": {"source": "mkt", "series_id": "y", "entity": "Y", "fn": {"name": "abs_change"}},
            "chg": {"source": "mkt", "series_id": "y", "entity": "Y", "fn": {"name": "signed_change"}},
        },
        measures={
            "d": {"measure": "test.study_diag"},
            "terms": {"measure": "novelty.terms", "params": dict(NOVELTY)},
        },
        tests=[
            {"id": "t_d", "measure": "d", "target": "move", "method": "ols_hac", "direction": "positive"},
            {
                "id": "t_pt",
                "measure": "d",
                "target": "chg",
                "method": "pesaran_timmermann",
                "direction": "positive",
            },
        ],
        families={"main": {"tests": ["t_d", "t_pt"]}},
        embedding_set=None,
    )
    r = run_study(spec, CAT, tmp_path, label="exploratory", null_draws=10)
    assert r.graph["rule_hash"] and r.measures["d"]["params"]["rule"] == {"rule": "mutual_knn", "k": 5}
    g = r.graph_summaries["d"]
    assert g["n_items"] == 49 and g["rule_hashes"] == ["r5"]
    assert r.anchors_authored_at == {"d": ["2024-01-01T00:00:00+00:00"]}
    assert r.selector_completions[0] == {
        "measure": "d",
        "item": "e1",
        "selector": "kdpp_greedy",
        "native": 3,
        "completed": 1,
    }
    assert any("warning" in c for c in r.selector_completions)
    t = {x.test_id: x for x in r.tests}
    assert t["t_d"].lags_used is not None and t["t_d"].p_dist == "t" and t["t_d"].p_fl is not None
    assert t["t_pt"].freedman_lane["reason"] == "not_applicable" and t["t_pt"].p_fl is None
    assert t["t_pt"].estimate is not None and t["t_pt"].p_placebo is not None
    assert t["t_d"].encoder_split is None and r.disclosure.startswith("No test uses an encoder")
    assert r.plain.answer in {"yes", "no"}


def test_system_knowledge_tables_are_disclosed(tmp_path):
    cat = panel_catalog()
    mkt = cat.get("mkt")
    cat = Catalog(
        {
            **{n: cat.get(n) for n in cat.names()},
            "mkt": MemSeries(mkt._frames, roles={"members": "system_knowledge"}),
        }
    )
    r = run_study(panel_study(), cat, tmp_path, label="exploratory", null_draws=10)
    # The universe table, then the encoder: rows before its cutoff read their vectors in a view at the
    # row's instant, where the encoder is later knowledge.
    assert r.ex_post_metadata[0] == "mkt:members" and r.design["ex_post_metadata"] == r.ex_post_metadata
    assert r.ex_post_metadata[1:] == ["vec:encoder:test/encoder@2023-08-10"]
    assert any("mkt:members" in s for s in r.plain.does_not_show)


# --- fix round 1 ---------------------------------------------------------------------------------


def test_methods_without_controls_refuse_them_so_the_baseline_rule_applies():
    tests = copy.deepcopy(event_study()["tests"])
    tests[0].update(method="pesaran_timmermann", controls=["terms"])
    with pytest.raises(ValidationError, match="takes no controls"):
        study_with(tests=tests)
    over = copy.deepcopy(graph_test_without_novelty_control)
    over["tests"][0].update(method="pesaran_timmermann")
    assert "baseline_missing" in codes(validate_study(study_with(**over), label="exploratory"))
    ok = study_with(**over, allow_no_baseline={"t_graph": "directional read only"})
    assert "baseline_missing" not in codes(validate_study(ok, label="exploratory"))
    bad = panel_study().model_dump(by_alias=True, mode="json")
    bad["tests"][2]["controls"] = ["emb"]
    with pytest.raises(ValidationError, match="takes no controls"):
        StudySpec.model_validate(bad)


def test_a_primary_test_must_be_in_a_family():
    tests = copy.deepcopy(event_study()["tests"])
    with pytest.raises(ValidationError, match="primary but in no family"):
        study_with(tests=tests, families={"main": {"tests": ["t_terms"]}})


def test_no_decision_is_not_enough_data_never_no(tmp_path):
    tests = copy.deepcopy(event_study()["tests"])
    tests[0]["primary"] = False
    r = run_study(study_with(tests=tests, families={}), CAT, tmp_path, label="exploratory", null_draws=10)
    assert all(t.verdict is None for t in r.tests)
    assert r.plain.answer == "not enough data" and "no decision" in r.plain.confidence


def decided(result, supported, power):
    from quant_lab.study.result import VerdictRecord

    r = result.model_copy(deep=True)
    for t in r.tests:
        t.encoder_split = None
        t.power = power
        t.null = {**t.null, "n_draws": 500, "n_nan": 0}  # the draws the callers pass to plain_box
        t.verdict = VerdictRecord(
            family="main",
            test_id=t.test_id,
            supported=supported,
            p_max=0.01,
            bh=supported,
            reason=None if supported else "analytic",
        )
    return r


def test_confidence_needs_computed_power(result):
    from quant_lab.study.runner import plain_box

    box = plain_box(STUDY, decided(result, True, None), "confirmatory", 500)
    assert box.answer == "yes" and box.confidence.startswith("moderate")
    assert any("Power was not computed" in s and "absence of an effect" in s for s in box.does_not_show)
    assert plain_box(STUDY, _yes(result), "confirmatory", 500).confidence.startswith("high")  # placebo quiet
    no = plain_box(STUDY, decided(result, False, None), "confirmatory", 500)
    assert no.answer == "no" and no.confidence.startswith("low") and "power was not computed" in no.confidence
    assert plain_box(STUDY, decided(result, False, 0.9), "confirmatory", 500).confidence.startswith(
        "moderate"
    )


def test_power_not_computed_is_warned_for_primary_tests(tmp_path):
    tests = copy.deepcopy(event_study()["tests"])
    del tests[0]["effect"]
    r = run_study(study_with(tests=tests), CAT, tmp_path, label="exploratory", null_draws=10)
    found = [w for w in r.warnings if w.code == "power_not_computed"]
    assert len(found) == 1 and "t_emb" in found[0].message


def test_statistic_labels(result):
    t = {x.test_id: x for x in result.tests}
    assert t["t_emb"].estimate_statistic == "partial_spearman_rho"
    assert t["t_emb"].p_fl_statistic == "rank_coefficient"


@pytest.fixture
def nan_measure(monkeypatch):
    import warnings as _warnings

    from quant_lab.measures import base
    from quant_lab.measures.base import MeasureInfo, measure

    monkeypatch.setattr(base, "_REGISTRY", dict(base._REGISTRY))

    @measure(MeasureInfo("test.study_nan", "custom", "NaN on every fifth event", "exact"))
    class NanMeasure:
        def compute(self, ctx):
            _warnings.warn("reading /home/someone/data/file.bin was slow", RuntimeWarning, stacklevel=2)
            x = float(ctx.item.attrs["x"])
            return float("nan") if x % 5 == 0 else x


def test_drops_are_attributed_to_columns_and_their_cost_is_warned(tmp_path, nan_measure):
    measures = {**copy.deepcopy(event_study()["measures"]), "n": {"measure": "test.study_nan"}}
    tests = [
        *copy.deepcopy(event_study()["tests"]),
        {
            "id": "t_n",
            "measure": "n",
            "target": "move",
            "method": "partial_spearman",
            "direction": "positive",
        },
    ]
    r = run_study(
        study_with(measures=measures, tests=tests), CAT, tmp_path, label="exploratory", null_draws=10
    )
    by_col = r.design["dropped_by_column"]
    assert by_col["emb"] == ["e0"] and by_col["terms"] == ["e0"]
    assert by_col["n"] == [f"e{i}" for i in range(0, 50, 5)]  # e0 counted under all three
    t = {x.test_id: x for x in r.tests}
    assert t["t_terms"].column_cost == {"n": 9} and t["t_n"].column_cost == {}
    assert any(w.code == "column_cost" and "t_terms" in w.message for w in r.warnings)
    py = [w for w in r.warnings if w.code == "python_warning"]
    assert py and py[0].message.startswith("RuntimeWarning: ") and "/home" not in py[0].message
    assert "<path>" in py[0].message


def test_unresolved_encoder_is_refused_or_disclosed(tmp_path, monkeypatch):
    from quant_lab.measures import base
    from quant_lab.measures.base import MeasureInfo, measure

    monkeypatch.setattr(base, "_REGISTRY", dict(base._REGISTRY))

    @measure(MeasureInfo("test.study_enc", "custom", "attrs['x']", "exact", encoder_based=True))
    class EncMeasure:  # encoder-based, but its vectors come from nowhere the study can date
        def compute(self, ctx):
            return float(ctx.item.attrs["x"])

    measures = copy.deepcopy(event_study()["measures"])
    measures["emb"] = {"measure": "test.study_enc"}
    spec = study_with(measures=measures, embedding_set=None)
    assert "encoder_unresolved" in codes(validate_study(spec, label="exploratory"))
    with pytest.raises(QuantLabError, match="encoder_unresolved"):
        run_study(spec, CAT, tmp_path / "c", label="confirmatory", null_draws=200)
    r = run_study(spec, CAT, tmp_path / "e", label="exploratory", null_draws=10)
    assert r.tests[0].encoder_split is None
    assert "no encoder split" in r.disclosure and not r.disclosure.startswith("No test uses")


def test_cutoff_compares_the_calendar_local_date(tmp_path):
    cat, _ = event_catalog(late_on_cutoff=True)  # the cutoff-day event is the next day in UTC
    s = run_study(STUDY, cat, tmp_path, label="exploratory", null_draws=10).tests[0].encoder_split
    assert s.pre.n == 30 and s.post.n == 19


def test_post_cutoff_boundary_20_events(tmp_path):
    cat, _ = event_catalog(n_post=20)
    s = run_study(STUDY, cat, tmp_path, label="exploratory", null_draws=10).tests[0].encoder_split
    assert s.post.n == 20 and s.post.inference and s.post.p is not None


def test_post_cutoff_boundary_11_and_12_periods(tmp_path):
    seen = {}
    for month in range(7, 13):
        cat = panel_catalog(cutoff=date(2023, month, 28))
        s = run_study(panel_study(), cat, tmp_path / str(month), label="exploratory", null_draws=1)
        seen[s.tests[0].encoder_split.post.n] = s.tests[0].encoder_split.post
    assert seen[11].p is None and not seen[11].inference
    assert seen[12].p is not None and seen[12].inference


def test_placebo_needs_trim_to_cover_the_shifts(tmp_path):
    design = {**event_study()["design"], "trim": [60, 61]}
    with pytest.raises(QuantLabError, match=r"^\[placebo_out_of_trim\]"):
        run_study(study_with(design=design), CAT, tmp_path, label="exploratory", null_draws=10)
    off = study_with(design=design, robustness={"placebo": {"enabled": False}})
    r = run_study(off, CAT, tmp_path / "off", label="exploratory", null_draws=10)
    assert r.tests[0].placebo is None


def test_default_trim_is_derived_from_the_placebo_and_recorded(result):
    meta = result.design["meta"]
    assert meta["trim_derived"] is True and meta["trim"] == [61, 60] and meta["max_shift"] == 60


# --- final review: a test decided in several families ----------------------------------------------


def test_a_test_in_two_families_is_supported_only_if_supported_in_both(tmp_path, monkeypatch):
    import quant_lab.study.runner as runner_module
    from quant_lab.report import render_report
    from quant_lab.stats.decision import Verdict

    def by_family_size(outcomes, rule):  # supported in a family of one, not in a family of two
        return [
            Verdict(
                o.test_id, len(outcomes) == 1, 0.01, len(outcomes) == 1, None if len(outcomes) == 1 else "bh"
            )
            for o in outcomes
        ]

    monkeypatch.setattr(runner_module, "decide", by_family_size)
    tests = copy.deepcopy(event_study()["tests"])
    tests[0]["primary"], tests[1]["primary"] = False, True
    spec = study_with(
        tests=tests, families={"solo": {"tests": ["t_terms"]}, "main": {"tests": ["t_emb", "t_terms"]}}
    )
    r = run_study(spec, CAT, tmp_path, label="exploratory", null_draws=10)
    t = next(x for x in r.tests if x.test_id == "t_terms")
    assert [(v.family, v.supported) for v in t.verdicts] == [("solo", True), ("main", False)]
    assert t.verdict.supported is False and t.verdict.family == "main"  # the family that refuses it decides
    assert "1 of 1" not in r.plain.confidence and r.plain.answer != "yes"
    md = render_report(r)
    assert "False (solo: True; main: False)" in md.split("## Results", 1)[1].split("## Robustness", 1)[0]

    # Supported in both: supported.
    monkeypatch.setattr(
        runner_module,
        "decide",
        lambda outcomes, rule: [Verdict(o.test_id, True, 0.01, True, None) for o in outcomes],
    )
    r = run_study(spec, CAT, tmp_path / "both", label="exploratory", null_draws=10)
    t = next(x for x in r.tests if x.test_id == "t_terms")
    assert t.verdict.supported is True and t.verdict.family == "solo"


# --- final review: the null's size is its usable draws ---------------------------------------------


@pytest.fixture
def half_nan_null(monkeypatch):
    """The random-text null with its first 150 draws missing (NaN), as a fragile measure would give."""
    import quant_lab.study.runner as runner_module
    from quant_lab.stats.random_null import NullResult

    real = runner_module.random_text_null

    def wrapped(*args, **kwargs):
        res = real(*args, **kwargs)
        values = res.values.copy()
        values[: min(150, values.size)] = np.nan
        return NullResult(values, res.seed)

    monkeypatch.setattr(runner_module, "random_text_null", wrapped)


@pytest.mark.slow
def test_confirmatory_run_needs_200_usable_null_draws(tmp_path, half_nan_null):
    spec = study_with(
        families={"main": {"tests": ["t_terms"]}}, tests=[{**event_study()["tests"][1], "primary": True}]
    )
    gate = {"prereg": {"label": "confirmatory", "snapshot_id": "0" * 64}, "dryrun_ref": {}}
    with pytest.raises(QuantLabError, match=r"^\[null_too_small\].*50 usable draws"):
        run_study(spec, CAT, tmp_path / "c", label="confirmatory", null_draws=200, gate=gate)
    assert not (tmp_path / "c" / "result.json").exists()


@pytest.mark.slow
def test_exploratory_box_and_confidence_use_usable_null_draws(tmp_path, half_nan_null):
    spec = study_with(
        families={"main": {"tests": ["t_terms"]}}, tests=[{**event_study()["tests"][1], "primary": True}]
    )
    r = run_study(spec, CAT, tmp_path, label="exploratory", null_draws=200)
    t = r.tests[0]
    assert t.null["n_draws"] == 200 and t.null["n_nan"] == 150
    assert any("50 usable draws" in s for s in r.plain.does_not_show)
    assert "of 50 runs on random text" in r.plain.confidence
    assert [w.code for w in r.warnings if w.code == "null_too_small"] == ["null_too_small"]
    assert not r.plain.confidence.startswith("high")


# --- final review: the row's own series ending is disclosed ----------------------------------------


def test_panel_study_declares_own_series_ended_and_the_box_discloses_it(tmp_path):
    from quant_lab.study._build import build_design
    from quant_lab.study.runner import plain_box

    spec = panel_study()
    assert build_design(spec).own_series_ended == "drop"
    d = json.loads(spec.model_dump_json(by_alias=True))
    d["design"]["own_series_ended"] = "to_cash"
    assert build_design(StudySpec.model_validate(d)).own_series_ended == "to_cash"
    r = run_study(spec, panel_catalog(), tmp_path, label="exploratory", null_draws=10)
    r.design["dropped"]["series_ended"] = 3
    box = plain_box(spec, r, "exploratory", 10)
    assert any(
        s.startswith("3 rows were left out because the entity's own price series ended") and "survived" in s
        for s in box.does_not_show
    )
    r.design["dropped"].pop("series_ended")
    r.design["meta"]["own_series_to_cash"] = ["x", "y"]
    box = plain_box(spec, r, "exploratory", 10)
    assert any(s.startswith("For 2 rows the entity's own price series ended") for s in box.does_not_show)


# --- final review: a panel window that straddles the decision ---------------------------------------


@pytest.mark.parametrize(
    "window, straddles",
    [([0, 5], True), ([-3, 2], True), ([-5, 0], True), ([1, 5], False), ([-5, -1], False), ([2, 22], False)],
)
def test_panel_window_straddling_the_decision_is_a_problem(window, straddles):
    d = json.loads(panel_study().model_dump_json(by_alias=True))
    d["design"]["windows"] = {"fwd": window, "unused": [0, 3]}  # an untested window is not a problem
    spec = StudySpec.model_validate(d)
    problems = [p for p in validate_study(spec, label="exploratory") if p.code == "window_straddles_decision"]
    assert len(problems) == (3 if straddles else 0)  # one per test on the window
    if straddles:
        assert "fwd" in problems[0].message and "unused" not in problems[0].message


def test_confirmatory_run_refuses_a_straddling_window(tmp_path):
    d = json.loads(panel_study().model_dump_json(by_alias=True))
    d["design"]["windows"] = {"fwd": [0, 22]}
    with pytest.raises(QuantLabError, match=r"^\[window_straddles_decision\]"):
        run_study(
            StudySpec.model_validate(d), panel_catalog(), tmp_path, label="confirmatory", null_draws=200
        )


# --- final review: a plain "yes" against contradicting robustness legs -------------------------------


def _yes(result):
    """A high-confidence "yes": every test supported, power 0.9, 500 usable draws, placebo quiet."""
    r = decided(result, True, 0.9)
    for t in r.tests:
        t.p_placebo = 0.001
    return r


def _split(estimate, p, inference=True):
    from quant_lab.study.result import EncoderSplit, SplitSide

    side = SplitSide(n=40, n_rows=40, estimate=estimate, p=p if inference else None, inference=inference)
    return EncoderSplit(
        encoder="test/encoder",
        source="vec",
        cutoff="2024-01-01",
        cutoff_basis="release_date",
        unit="events",
        min_post=20,
        share_pre=0.5,
        pre=side,
        post=side,
        notes=[],
    )


def test_quiet_robustness_legs_keep_a_high_yes(result):
    from quant_lab.study.runner import plain_box

    r = _yes(result)
    r.tests[0].encoder_split = _split(0.4, 0.001)
    box = plain_box(STUDY, r, "confirmatory", 500)
    assert box.answer == "yes" and box.confidence.startswith("high")


@pytest.mark.parametrize("leg", ["placebo", "post_null", "post_sign", "sibling"])
def test_a_contradicting_robustness_leg_caps_a_yes_at_moderate(result, leg):
    from quant_lab.study.runner import plain_box

    r = _yes(result)
    t_emb = next(t for t in r.tests if t.test_id == "t_emb")  # the primary test
    t_emb.encoder_split = _split(0.4, 0.001)
    if leg == "placebo":
        t_emb.p_placebo = 0.3
        want = "shifted dates"
    elif leg == "post_null":
        t_emb.encoder_split = _split(0.4, 0.3)
        want = "After the encoder's cutoff"
    elif leg == "post_sign":
        t_emb.encoder_split = _split(-0.2, 0.01)
        want = "After the encoder's cutoff"
    else:
        sibling = next(t for t in r.tests if t.test_id == "t_terms")
        sibling.verdict = sibling.verdict.model_copy(update={"supported": False, "reason": "null"})
        want = "without the encoder"
    box = plain_box(STUDY, r, "confirmatory", 500)
    assert box.answer == "yes"  # the decision rule is unchanged
    assert box.confidence.startswith("moderate")
    assert any(want in s and "t_emb" in s for s in box.does_not_show)


# --- final review: ols_hac's analytic p on few rows -----------------------------------------------


def test_ols_hac_uses_t_and_flags_an_oversized_analytic_p_below_60_rows(tmp_path):
    tests = copy.deepcopy(event_study()["tests"])
    tests[1]["method"] = "ols_hac"
    tests[1]["primary"] = True  # the plain box speaks of primary tests
    r = run_study(study_with(tests=tests), CAT, tmp_path / "ewc", label="exploratory", null_draws=5)
    t = next(x for x in r.tests if x.test_id == "t_terms")
    assert (
        t.n < 60 and t.lrv == "ewc" and t.analytic_p_oversized is True and t.p_dist == "t"
    )  # OLS slopes: flagged
    tests[1]["lrv"] = "nw_legacy"  # the legacy Newey-West method keeps its oversized flag
    r = run_study(study_with(tests=tests), CAT, tmp_path, label="exploratory", null_draws=5)
    t = next(x for x in r.tests if x.test_id == "t_terms")
    assert t.n < 60 and t.analytic_p_oversized is True and t.p_dist == "t"
    from quant_lab.report import render_report

    md = render_report(r)  # the report names the method, never a project phase
    assert "Newey–West (legacy)" in md and "a legacy Newey–West t" in md
    assert not re.search(r"\bphase[ _-]?\d", md, re.IGNORECASE)
    tests[1]["p_dist"] = "normal"  # a declared choice is kept
    r = run_study(study_with(tests=tests), CAT, tmp_path / "normal", label="exploratory", null_draws=5)
    t = next(x for x in r.tests if x.test_id == "t_terms")
    assert t.p_dist == "normal" and t.analytic_p_oversized is True
    assert any("rests on" in s and "events" in s and "t_terms" in s for s in r.plain.does_not_show)


# ---------------------------------------------------------------- long-run variance choice


def _with_test_override(**over):
    d = panel_study().model_dump(mode="json", by_alias=True)
    d["tests"][0].update(over)
    return d


def test_nw_lags_requires_nw_legacy():
    with pytest.raises(ValidationError, match="nw_lags applies only to lrv: nw_legacy"):
        StudySpec.model_validate(_with_test_override(nw_lags=6))
    with pytest.raises(ValidationError, match="p_dist applies only to lrv: nw_legacy"):
        StudySpec.model_validate(_with_test_override(p_dist="normal"))
    ok = StudySpec.model_validate(_with_test_override(nw_lags=6, lrv="nw_legacy"))
    assert ok.tests[0].lrv == "nw_legacy"


def test_lrv_refused_on_methods_without_a_long_run_variance():
    d = panel_study().model_dump(mode="json", by_alias=True)
    d["tests"][0].update(method="partial_spearman", lrv="nw")
    with pytest.raises(ValidationError, match="lrv applies only to"):
        StudySpec.model_validate(d)


def test_result_records_lrv(tmp_path):
    r = run_study(panel_study(), panel_catalog(), tmp_path, label="exploratory", null_draws=10)
    for t in r.tests:
        assert t.lrv == "ewc" and t.analytic_p_oversized is False
        assert t.df == t.analytic["nu"]


def test_report_names_the_long_run_variance_and_its_references(tmp_path):
    from quant_lab.report import render_report

    r = run_study(panel_study(), panel_catalog(), tmp_path, label="exploratory", null_draws=10)
    md = render_report(r)
    method = md.split("## Method", 1)[1].split("## Results", 1)[0]
    assert "EWC" in method and "t(ν)" in method and "Lazarus" in md and "Müller" in md
    assert "Newey, W. K. and West" not in md  # no Newey–West test in this study
    assert "analytic_p_oversized" not in md


def test_ewc_ols_slope_is_flagged_on_short_samples(tmp_path):
    from quant_lab.report import render_report

    tests = copy.deepcopy(event_study()["tests"])
    tests[1]["method"] = "ols_hac"
    tests[1]["primary"] = True
    r = run_study(study_with(tests=tests), CAT, tmp_path, label="exploratory", null_draws=5)
    t = next(x for x in r.tests if x.test_id == "t_terms")
    assert t.lrv == "ewc" and t.n < 60 and t.analytic_p_oversized is True
    md = render_report(r)
    assert "OLS slope" in md.split("## Limitations", 1)[1].split("## Disclosure", 1)[0]


def test_failed_ols_hac_still_records_its_lrv(tmp_path, monkeypatch):
    from quant_lab.report import render_report
    from quant_lab.study import runner as runner_module

    def singular(*a, **k):
        raise QuantLabError("singular_design", "forced")

    monkeypatch.setattr(runner_module, "ols_hac", singular)
    tests = copy.deepcopy(event_study()["tests"])
    tests[1]["method"] = "ols_hac"
    r = run_study(study_with(tests=tests), CAT, tmp_path, label="exploratory", null_draws=5)
    t = next(x for x in r.tests if x.test_id == "t_terms")
    assert t.lrv == "ewc"
    assert "Newey–West (legacy)" not in render_report(r)


def test_report_marks_a_clipped_p(tmp_path):
    from quant_lab.report import render_report

    r = run_study(panel_study(), panel_catalog(), tmp_path, label="exploratory", null_draws=10)
    tests = [
        t.model_copy(update={"p_bound": True, "p_analytic": 0.001}) if t.test_id == "t_emb" else t
        for t in r.tests
    ]
    md = render_report(r.model_copy(update={"tests": tests}))
    assert "≤ 0.001" in md.split("## Results", 1)[1].split("## Robustness", 1)[0]
