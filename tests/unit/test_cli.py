"""The ``quant-lab`` command: subcommands, outputs and exit codes (0 ok, 1 error or refusal, 3 degraded data).

The end-to-end runs of the examples (dry run, commit, snapshot, gated run, report) are in
``tests/golden/test_report.py``; here every subcommand is exercised on its own, on the event example's
generated data.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from examples_util import materialise
from quant_lab.cli import EXIT_DEGRADED, EXIT_ERROR, EXIT_OK, main
from quant_lab.data.snapshot import MANIFEST_FILE
from quant_lab.encode.store import load_embedding_set
from quant_lab.stats import n_required, power_at
from quant_lab.study import load_prereg, load_result


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    return materialise("event_synthetic", tmp_path_factory.mktemp("event"))


@pytest.fixture
def example(generated, tmp_path):
    dest = tmp_path / "event"
    shutil.copytree(generated, dest)
    return dest


def run(argv, capsys):
    code = main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def edit_study(folder: Path, **changes) -> Path:
    path = folder / "study.yaml"
    body = yaml.safe_load(path.read_text(encoding="utf-8"))
    body.update(changes)
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    return path


# --- exit codes and usage ---------------------------------------------------------------------------


def test_exit_code_constants():
    assert (EXIT_OK, EXIT_ERROR, EXIT_DEGRADED) == (0, 1, 3)


def test_usage_errors_exit_1_not_2(capsys):
    assert run([], capsys)[0] == EXIT_ERROR
    code, _, err = run(["no-such-command"], capsys)
    assert code == EXIT_ERROR and "[usage]" in err


def test_coded_error_goes_to_stderr_with_exit_1(tmp_path, capsys):
    code, out, err = run(["prereg", "hash", tmp_path / "missing.yaml"], capsys)
    assert code == EXIT_ERROR and out == "" and err.startswith("quant-lab: [bad_prereg]")


# --- schema, prereg hash, power -------------------------------------------------------------------


def test_schema_prints_the_json_schemas(capsys):
    code, out, _ = run(["schema"], capsys)
    body = json.loads(out)
    study_schemas = {"quant-lab/study/v1", "quant-lab/prereg/v1", "quant-lab/result/v1"}
    strategy = {"quant-lab/strategy/v1", "quant-lab/backtest-result/v1", "quant-lab/journal/v1"}
    assert code == 0 and set(body) == study_schemas | strategy  # the bare command prints every schema
    assert all("properties" in s for s in body.values())
    assert all(s["$id"] == name for name, s in body.items())  # each schema names itself
    code, out, _ = run(["schema", "result"], capsys)
    assert code == 0 and "tests" in json.loads(out)["properties"]
    assert json.loads(out)["$id"] == "quant-lab/result/v1"


def test_prereg_hash(example, capsys):
    code, out, _ = run(["prereg", "hash", example / "prereg.yaml"], capsys)
    assert code == 0 and out.strip() == load_prereg(example / "prereg.yaml").analysis_hash


def test_power_at_and_n_required(capsys):
    code, out, _ = run(["power", "--effect", "0.2", "--n", "150"], capsys)
    assert code == 0 and json.loads(out)["power"] == pytest.approx(power_at(150, 0.2))
    code, out, _ = run(["power", "--effect", "0.2", "--target", "0.8"], capsys)
    assert code == 0 and json.loads(out)["n_required"] == n_required(0.2)


def test_power_of_a_prereg(example, capsys):
    code, out, _ = run(["power", "--prereg", example / "prereg.yaml"], capsys)
    body = json.loads(out)
    assert code == 0 and body["n"] == 59 and body["effect"] == 0.3
    assert body["power"] == pytest.approx(power_at(59, 0.3))


# --- sources and snapshots ------------------------------------------------------------------------


def test_sources_check_ok(example, capsys):
    code, out, _ = run(["sources", "check", example / "study.yaml"], capsys)
    body = json.loads(out)
    assert code == 0 and set(body) == {"text", "vec", "mkt", "ev"}
    assert all(s["problems"] == [] for s in body.values())
    assert body["ev"]["events"] == 60 and body["text"]["documents"] == 60


def test_sources_check_reports_a_bad_row(example, capsys):
    docs = example / "data" / "documents.jsonl"
    lines = docs.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[3])
    row["known_at"] = "2023-03-01T10:00:00"  # naive
    lines[3] = json.dumps(row)
    docs.write_text("\n".join(lines) + "\n", encoding="utf-8")
    code, out, err = run(["sources", "check", example / "study.yaml"], capsys)
    assert code == EXIT_ERROR and "naive_datetime" in json.loads(out)["text"]["problems"][0]
    assert "[sources_invalid]" in err


def test_snapshot_create_and_verify(example, capsys):
    code, out, _ = run(["snapshot", "create", example / "study.yaml"], capsys)
    assert code == 0 and (example / "snapshot" / MANIFEST_FILE).is_file()
    manifest = json.loads((example / "snapshot" / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert out.strip().endswith(manifest["snapshot_id"]) and str(example) not in json.dumps(manifest)
    assert run(["snapshot", "verify", example / "study.yaml"], capsys)[0] == 0
    with (example / "data" / "series.csv").open("a", encoding="utf-8") as fh:
        fh.write("y,Y,2026-01-02,2026-01-02T21:00:00Z,2026-01-02T22:00:00Z,published,synthetic,4.0\n")
    code, _, err = run(["snapshot", "verify", example / "study.yaml"], capsys)
    assert code == EXIT_ERROR and "[snapshot_mismatch]" in err


# --- runs ------------------------------------------------------------------------------------------


def test_run_exploratory_writes_a_result(example, capsys):
    code, out, _ = run(["run", example / "study.yaml", "--draws", "20"], capsys)
    path = Path(out.strip())
    assert code == EXIT_OK and path == example / "runs" / "exploratory" / "result.json"
    r = load_result(path)
    assert r.label == "exploratory" and {t.test_id for t in r.tests} == {"t_emb", "t_terms"}
    assert r.tests[0].null_draws == 20


def test_run_with_degraded_data_exits_3(example, capsys):
    # an inference minimum above the sample: the primary embedding test has no post-cutoff inference
    edit_study(example, robustness={"encoder_split": {"min_post_events": 100}})
    code, out, err = run(["run", example / "study.yaml", "--draws", "5"], capsys)
    assert code == EXIT_DEGRADED and "[degraded_data]" in err
    assert load_result(Path(out.strip())).plain.answer == "not enough data"


def test_run_confirmatory_needs_a_prereg(example, capsys):
    code, _, err = run(["run", example / "study.yaml", "--confirmatory"], capsys)
    assert code == EXIT_ERROR and "[bad_prereg]" in err


def test_null_prints_the_random_text_null_and_resumes(example, capsys):
    code, out, _ = run(["null", example / "study.yaml", "--draws", "8"], capsys)
    body = json.loads(out)
    assert code == 0 and set(body) == {"t_emb", "t_terms"}
    assert body["t_emb"]["null_draws"] == 8 and body["t_emb"]["p_null"] is not None
    assert (example / "runs" / "null" / "null" / "t_emb.jsonl").is_file()
    code, again, _ = run(["null", example / "study.yaml", "--draws", "8"], capsys)
    assert code == 0 and json.loads(again) == body


def test_dryrun_suspect_exits_1(example, capsys):
    edit_study(
        example,
        design={
            **yaml.safe_load((example / "study.yaml").read_text())["design"],
            "sample": {"start": "2021-01-01", "end": "2025-12-31"},
        },
    )
    code, _out, err = run(["dryrun", example / "study.yaml", "--draws", "10"], capsys)
    assert code == EXIT_ERROR and "[dryrun_suspect]" in err and "sample_drift" in err
    assert (example / "dryrun" / "dryrun.json").is_file()


# --- reports ---------------------------------------------------------------------------------------


def test_report_and_report_lint(example, capsys):
    run(["run", example / "study.yaml", "--draws", "10"], capsys)
    result = example / "runs" / "exploratory" / "result.json"
    code, out, _ = run(["report", result, "--narrative", example / "narrative.md"], capsys)
    assert code == 0 and Path(out.strip()) == result.parent / "report.md"
    assert (
        (result.parent / "report.md")
        .read_text(encoding="utf-8")
        .splitlines()[2]
        .startswith("> **In plain words:**")
    )
    assert run(["report", "lint", example / "narrative.md"], capsys)[0] == 0
    bad = example / "bad.md"
    bad.write_text("## Results\n\nrho was 0.21 here.\n", encoding="utf-8")
    code, out, err = run(["report", "lint", bad], capsys)
    assert code == EXIT_ERROR and "0.21" in out and "[lint_failed]" in err
    plain = example / "plain.md"
    plain.write_text("We used Freedman-Lane.\n", encoding="utf-8")
    assert run(["report", "lint", plain], capsys)[0] == 0
    assert run(["report", "lint", plain, "--plain"], capsys)[0] == EXIT_ERROR


# --- graph rules and embeddings ---------------------------------------------------------------------


def test_graph_rule_compare_aggregates_over_vector_sets(tmp_path, capsys):
    rng = np.random.default_rng(0)
    paths = []
    for i in range(2):
        p = tmp_path / f"set{i}.npy"
        np.save(p, rng.standard_normal((30, 6)))
        paths.append(p)
    code, out, _ = run(
        [
            "graph-rule",
            "compare",
            *paths,
            "--rule",
            '{"rule": "quantile", "q": 0.9}',
            "--rule",
            '{"rule": "mutual_knn", "k": 3}',
            "--draws",
            "4",
            "--seed",
            "1",
        ],
        capsys,
    )
    body = json.loads(out)
    assert code == 0 and len(body["rows"]) == 4 and len(body["by_rule"]) == 2
    agg = {r["rule"]: r for r in body["by_rule"]}
    assert agg["quantile"]["n_sets"] == 2 and "edge_jaccard_median" in agg["quantile"]
    vals = [r["edge_jaccard"] for r in body["rows"] if r["rule"] == "quantile"]
    assert agg["quantile"]["edge_jaccard_median"] == pytest.approx(float(np.median(vals)))


def test_graph_rule_compare_refuses_a_bad_rule(tmp_path, capsys):
    p = tmp_path / "v.npy"
    np.save(p, np.ones((5, 3)))
    code, _, err = run(["graph-rule", "compare", p, "--rule", '{"rule": "nope"}'], capsys)
    assert code == EXIT_ERROR and "[bad_rule]" in err


@pytest.mark.skipif(
    importlib.util.find_spec("sentence_transformers") is not None, reason="the [embed] extra is installed"
)
def test_embed_needs_the_extra(example, tmp_path, capsys):
    card = tmp_path / "card.yaml"
    card.write_text(yaml.safe_dump(load_embedding_set(example / "data" / "vectors").card.to_dict()))
    code, _, err = run(
        ["embed", example / "study.yaml", "--source", "text", "--card", card, "--out", tmp_path / "vec"],
        capsys,
    )
    assert code == EXIT_ERROR and "[missing_extra]" in err


def test_embed_with_an_encoder(example, tmp_path, capsys, monkeypatch):
    from quant_lab import cli

    class Fake:
        def __init__(self, card, device="cpu", batch_size=32):
            self.card = card

        def encode(self, texts):
            return np.array([[1.0 + len(t), 1.0] + [0.0] * (self.card.dim - 2) for t in texts])

    monkeypatch.setattr(cli, "SentenceTransformerEncoder", Fake)
    card = tmp_path / "card.yaml"
    card.write_text(yaml.safe_dump(load_embedding_set(example / "data" / "vectors").card.to_dict()))
    code, _out, _ = run(
        ["embed", example / "study.yaml", "--source", "text", "--card", card, "--out", tmp_path / "vec"],
        capsys,
    )
    es = load_embedding_set(tmp_path / "vec")
    assert code == 0 and len(es.chunk_ids) == 120 and es.card.model_id == "example/synthetic-encoder"


def test_help_lists_the_commands_without_internal_parsers(capsys):
    code, out, _ = run(["--help"], capsys)
    assert code == 0 and "report" in out and "report-lint" not in out and "SUPPRESS" not in out
    code, out, _ = run(["report", "lint", "--help"], capsys)
    assert code == 0 and "quant-lab report lint" in out


def test_null_of_a_prereg_runs_the_registered_rule(example, capsys):
    path = example / "prereg.yaml"
    body = yaml.safe_load(path.read_text(encoding="utf-8"))
    body["decision_rule"] = {"analytic_alpha": 0.01, "null_alpha": 0.05, "bh_q": 0.10}
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    code, _, _ = run(["null", path, "--draws", "5"], capsys)
    r = load_result(example / "runs" / "null" / "result.json")
    assert code == 0 and r.study["decision_rule"]["analytic_alpha"] == 0.01


# --- the guide for language-model clients -------------------------------------------------------------------


def _guide_text(name: str = "for_llm_clients.md") -> str:
    from importlib.resources import files

    return files("quant_lab").joinpath("guides", name).read_text(encoding="utf-8")


def test_cli_guide(capsys):
    code, out, err = run(["guide"], capsys)
    assert code == EXIT_OK and err == ""
    assert out == _guide_text()


@pytest.mark.parametrize(
    ("topic", "name"), [("idea", "from_idea_to_test.md"), ("results", "for_llm_clients.md")]
)
def test_cli_guide_topic(topic, name, capsys):
    code, out, err = run(["guide", "--topic", topic], capsys)
    assert code == EXIT_OK and err == ""
    assert out == _guide_text(name)


def test_cli_guide_unknown_topic(capsys):
    code, out, err = run(["guide", "--topic", "ideas"], capsys)
    assert code != EXIT_OK and out == "" and "idea" in err and "results" in err


def test_results_guide_sends_to_the_idea_guide():
    text = _guide_text()
    assert "(from_idea_to_test.md)" in text and "quant-lab guide --topic idea" in text


def test_guide_content():
    import re

    from quant_lab.report.lint import lint_markdown

    text = _guide_text()
    assert len(text.splitlines()) <= 100
    for name in ("conclusion", "plain.gain_text", "plain.conclusion_text", "can_conclude", "conclusion.next",
                 "conclusion.why", "conclusion_now"):  # fmt: skip
        assert f"`{name}`" in text, name
    low = text.lower()
    assert "repeat the engine's sentences" in low
    assert "counts as a new try" in low
    assert "cannot conclude" in low and "is an answer, not a failure" in low
    assert "quant-lab backtest validate" in text and "quant-lab backtest show" in text
    assert lint_markdown(text) == []
    private = r"spec §|\bplan\b|\btask[ -]\d|chantier|\bphase \d"
    assert re.findall(private, low) == []
    # performance is a compounded return, a tested figure an annual Sharpe ratio: no average in the guide
    assert re.findall(r"\b(?:mean|average|arithmetic)\b", low) == []
