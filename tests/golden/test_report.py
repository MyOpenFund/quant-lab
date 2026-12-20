"""Academic reports, the narrative lint, the documentation and the examples end to end.

The golden results under ``golden/data`` were produced by running each example through the gated
confirmatory path (``make_golden.py``); the expected reports under ``golden/expected`` are compared in
full, with only ``run_id`` and ``created_at`` normalised.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest

from examples_util import ROOT, ScratchRepo, materialise
from quant_lab.cli import main as cli_main
from quant_lab.errors import QuantLabError
from quant_lab.measures import list_measures
from quant_lab.report import (
    JARGON,
    lint_markdown,
    lint_narrative,
    methods_markdown,
    render_report,
    write_report,
)
from quant_lab.study import LIMITS, load_result
from quant_lab.study.result import Result, WarningRecord

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
EXPECTED = HERE / "expected"
GOLDEN_RESULT = DATA / "event_synthetic.result.json"
EXAMPLES = ("event_synthetic", "panel_synthetic")
SECTIONS = ["Abstract", "Data", "Method", "Results", "Robustness", "Limitations", "Disclosure",
            "Reproducibility", "References"]


def normalise(md: str, result: Result) -> str:
    return md.replace(result.run_id, "<run_id>").replace(result.created_at, "<created_at>")


def golden(example: str) -> Result:
    return load_result(DATA / f"{example}.result.json")


def section(md: str, name: str) -> str:
    m = re.search(rf"^## {name}\n(.*?)(?=^## |\Z)", md, re.DOTALL | re.MULTILINE)
    assert m, f"no section {name}"
    return m.group(1)


def plain_box(md: str) -> list[str]:
    lines = md.splitlines()
    box = []
    for line in lines[2:]:
        if not line.startswith(">"):
            break
        box.append(line)
    return box


# --- the brief's tests -----------------------------------------------------------------------------


def test_report_starts_with_plain_box_and_matches_golden(tmp_path):
    result = load_result(GOLDEN_RESULT)
    md = write_report(result, None, tmp_path).read_text(encoding="utf-8")
    assert md.splitlines()[2].startswith("> **In plain words:**")
    expected = (EXPECTED / "event_synthetic.md").read_text(encoding="utf-8")
    assert normalise(md, result) == normalise(expected, result)


@pytest.mark.parametrize("example", EXAMPLES)
def test_golden_reports_with_and_without_narrative(example, tmp_path):
    result = golden(example)
    md = write_report(result, None, tmp_path / "plain").read_text(encoding="utf-8")
    assert normalise(md, result) == normalise((EXPECTED / f"{example}.md").read_text(encoding="utf-8"), result)
    narrative = ROOT / "examples" / example / "narrative.md"
    md = write_report(result, narrative, tmp_path / "narr").read_text(encoding="utf-8")
    want = (EXPECTED / f"{example}.narrative.md").read_text(encoding="utf-8")
    assert normalise(md, result) == normalise(want, result)


def test_lint_flags_hand_typed_decimal_and_jargon():
    assert lint_narrative("rho was 0.21", plain_section=True)
    assert lint_narrative("We used Freedman–Lane.", plain_section=True)


# --- lint ------------------------------------------------------------------------------------------


def test_lint_messages_name_the_line_and_the_offence():
    issues = lint_narrative("first line\nrho was 0.21 and .5 too")
    assert len(issues) == 2 and all(i.startswith("line 2:") for i in issues)
    assert "'0.21'" in issues[0] and "'.5'" in issues[1]


def test_lint_allows_placeholders_integers_code_and_versions():
    text = (
        "We ran {{ tests.t.null_draws }} draws on {{ tests.t.estimate | num }}, 200 runs in 2024.\n"
        "Install `pip install x==0.2.0` or version 0.2.0 of it.\n"
        "```\nrho = 0.21\n```\n"
    )
    assert lint_narrative(text) == []


@pytest.mark.parametrize("word", ["Freedman–Lane", "Freedman-Lane", "freedman lane", "Newey–West",
                                  "Benjamini-Hochberg", "bitemporal", "eigengap", "Fama–MacBeth"])
def test_jargon_in_plain_sections_only(word):
    assert lint_narrative(f"We used {word} here.", plain_section=True)
    assert lint_narrative(f"We used {word} here.") == []


def test_jargon_list_covers_the_required_words():
    names = {j.replace("–", "-").lower() for j in JARGON}
    assert {"freedman-lane", "bitemporal", "newey-west", "benjamini-hochberg", "eigengap"} <= names


def test_lint_markdown_lints_plain_parts_for_jargon():
    text = (
        "## Plain summary\n\nWe used Newey–West.\n\n## Method\n\nWe used Newey–West.\n\n"
        "<!-- plain:start -->\nAn eigengap.\n<!-- plain:end -->\nAn eigengap.\n"
    )
    issues = lint_markdown(text)
    assert len(issues) == 2 and any("line 3:" in i for i in issues) and any("line 10:" in i for i in issues)


def test_readme_plain_section_passes_lint():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    plain = re.search(r"<!-- plain:start -->(.*?)<!-- plain:end -->", readme, re.DOTALL)
    assert plain and len(plain.group(1).split()) > 150
    assert lint_narrative(plain.group(1), plain_section=True) == []
    assert lint_markdown(readme) == []
    for rule in ("before looking", "future", "random text", "luck", "simple"):
        assert rule in plain.group(1).lower()


@pytest.mark.parametrize("example", EXAMPLES)
def test_generated_plain_box_is_free_of_jargon(example):
    box = "\n".join(plain_box(render_report(golden(example))))
    assert box and not [i for i in lint_narrative(box, plain_section=True) if "jargon" in i]


# --- narrative -------------------------------------------------------------------------------------


def test_narrative_numbers_come_from_placeholders(tmp_path):
    r = golden("event_synthetic")
    n = tmp_path / "n.md"
    n.write_text("## Results\n\nThe estimate is {{ tests.t_emb.estimate | num }}.\n", encoding="utf-8")
    md = write_report(r, n, tmp_path).read_text(encoding="utf-8")
    assert f"The estimate is {r.tests[0].estimate:.4g}." in section(md, "Results")


def test_narrative_with_a_hand_typed_decimal_is_refused(tmp_path):
    n = tmp_path / "n.md"
    n.write_text("## Results\n\nThe estimate is 0.58.\n", encoding="utf-8")
    with pytest.raises(QuantLabError, match=r"^\[narrative_lint\]"):
        write_report(golden("event_synthetic"), n, tmp_path)


def test_narrative_unknown_placeholder_or_section_is_refused():
    with pytest.raises(QuantLabError, match=r"^\[bad_placeholder\]"):
        render_report(golden("event_synthetic"), "## Results\n\n{{ tests.nope.estimate }}\n")
    with pytest.raises(QuantLabError, match=r"^\[bad_narrative\]"):
        render_report(golden("event_synthetic"), "## Conclusion\n\nText.\n")


def test_narrative_cannot_reach_python_internals():
    with pytest.raises(QuantLabError, match=r"^\[bad_placeholder\]"):
        render_report(golden("event_synthetic"), "## Results\n\n{{ ''.__class__.__mro__ }}\n")


# --- structure and content ---------------------------------------------------------------------------


@pytest.mark.parametrize("example", EXAMPLES)
def test_sections_in_order_and_title_with_label(example):
    r = golden(example)
    md = render_report(r)
    heads = [line[3:] for line in md.splitlines() if line.startswith("## ")]
    assert heads == SECTIONS
    title = [line for line in md.splitlines() if line.startswith("# ")]
    assert len(title) == 1 and f"`{r.label}`" in title[0] and r.study["label"] in title[0]
    assert md.index("> **In plain words:**") < md.index(title[0])


def test_report_is_a_pure_function_of_the_result():
    r = golden("event_synthetic")
    assert render_report(r) == render_report(load_result(GOLDEN_RESULT))


def test_statistic_labels_are_shown():
    md = render_report(golden("panel_synthetic"))
    results = section(md, "Results")
    assert "mean_period_slope" in results and "rank_coefficient" in results
    assert "partial_spearman_rho" in section(render_report(golden("event_synthetic")), "Results")


def test_post_cutoff_estimate_below_minimum_is_never_next_to_a_p_column():
    r = golden("event_synthetic")
    t = r.tests[0]
    post = t.encoder_split.post.model_copy(update={"n": 5, "n_rows": 5, "estimate": 0.987654, "p": None,
                                                   "inference": False})
    split = t.encoder_split.model_copy(update={"post": post})
    tests = [t.model_copy(update={"encoder_split": split}), *r.tests[1:]]
    md = render_report(r.model_copy(update={"tests": tests}))
    assert "0.9877" in md  # disclosed in prose ...
    assert not [line for line in md.splitlines() if line.startswith("|") and "0.9877" in line]  # ... not in a table


def test_limitations_come_from_warnings_and_power():
    r = golden("panel_synthetic")
    extra = [
        WarningRecord(code="column_cost", message="[column_cost] test 't_fwd': columns removed rows", count=1,
                      origin="run"),
        WarningRecord(code="lookahead_untested", message="measure 'terms': not testable", count=1, origin="run"),
        WarningRecord(code="python_warning", message="RuntimeWarning: overflow", count=2, origin="run"),
        WarningRecord(code="baseline_missing", message="test 't_x': no baseline", count=1, origin="validator"),
    ]
    md = render_report(r.model_copy(update={"warnings": [*r.warnings, *extra]}))
    lim = section(md, "Limitations")
    for code in ("power_not_computed", "column_cost", "lookahead_untested", "python_warning", "baseline_missing",
                 "analytic_p_oversized"):
        assert code in lim, code
    assert "15 periods" in lim and "60" in lim  # the oversized analytic p: periods and the threshold
    assert "RuntimeWarning: overflow (2 times)" in lim


def test_disclosure_of_a_confirmatory_run():
    r = golden("event_synthetic")
    assert r.label == "confirmatory" and r.prereg is not None
    d = section(render_report(r), "Disclosure")
    assert LIMITS in d
    assert "Not investment advice" in d and "CC0-1.0 (synthetic)" in d
    assert "example/synthetic-encoder" in d and "hand-written anchors" in d
    assert "read with later knowledge" in d


def test_disclosure_of_an_exploratory_run_has_no_gate_sentence():
    r = golden("event_synthetic").model_copy(update={"label": "exploratory", "prereg": None, "dryrun_ref": None})
    md = render_report(r)
    assert LIMITS not in md.lower() and "not pre-registered" in section(md, "Limitations")
    assert "Not investment advice" in section(md, "Disclosure")


def test_graph_summaries_over_time_are_tabulated():
    r = golden("event_synthetic")
    items = {f"ev_{i:03d}": {"graph_summary": {"nodes": 10 + i, "components": 1 + i % 3, "rule_hash": "ab" * 8},
                             "eigengap": 0.1 * i} for i in range(5)}
    gs = {"emb": {"n_items": 5, "rule_hashes": ["ab" * 8], "items": items}}
    method = section(render_report(r.model_copy(update={"graph_summaries": gs})), "Method")
    assert "graph_summary.nodes" in method and "eigengap" in method and "abababababababab" in method
    row = next(line for line in method.splitlines() if line.startswith("| graph_summary.nodes"))
    assert "10" in row and "12" in row and "14" in row  # first / median / last


def test_reproducibility_names_commit_snapshot_and_command():
    r = golden("event_synthetic")
    rep = section(render_report(r), "Reproducibility")
    assert r.prereg["commit_sha"] in rep and r.snapshot["snapshot_id"] in rep
    assert "quant-lab run prereg.yaml --confirmatory --draws 200" in rep


# --- documentation ---------------------------------------------------------------------------------


def test_methods_doc_is_in_sync_with_the_registry():
    doc = (ROOT / "docs" / "METHODS.md").read_text(encoding="utf-8")
    assert methods_markdown() in doc
    for m in list_measures():
        assert f"`{m.info.name}`" in doc and m.info.algebra in doc and m.info.stability in doc


def test_docs_exist_and_name_no_private_document():
    for name in ("PUBLIC_API.md", "METHODS.md", "POINT_IN_TIME.md", "INFERENCE.md"):
        text = (ROOT / "docs" / name).read_text(encoding="utf-8")
        assert not re.search(r"spec §|\blesson L\d", text), name


# --- end to end ------------------------------------------------------------------------------------

REGISTERED_AT = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)


def cli(args) -> int:
    return cli_main([str(a) for a in args])


@pytest.fixture
def tmp_git_repo(tmp_path):
    return ScratchRepo(tmp_path)


def gated_run(example: str, repo: ScratchRepo) -> Path:
    folder = materialise(example, repo.work / example)
    assert cli(["sources", "check", folder / "study.yaml"]) == 0
    assert cli(["dryrun", folder / "prereg.yaml"]) == 0
    assert json.loads((folder / "dryrun" / "dryrun.json").read_text(encoding="utf-8"))["verdict"] == "clean"
    rel = f"{example}/"
    repo.commit_and_push(rel + "study.yaml", rel + "prereg.yaml", rel + "dryrun/dryrun.json", when=REGISTERED_AT)
    assert cli(["snapshot", "create", folder / "prereg.yaml"]) == 0
    assert cli(["prereg", "check", folder / "prereg.yaml"]) == 0
    assert cli(["run", folder / "prereg.yaml", "--confirmatory"]) == 0
    return folder


@pytest.mark.slow
@pytest.mark.parametrize("example", EXAMPLES)
def test_example_runs_end_to_end(example, tmp_git_repo):
    folder = gated_run(example, tmp_git_repo)
    result_path = folder / "runs" / "confirmatory" / "result.json"
    r = load_result(result_path)
    assert r.label == "confirmatory" and r.prereg["commit_time"] == REGISTERED_AT.isoformat()
    assert r.dryrun_ref["verdict"] == "clean"
    primary = [t for t in r.tests if t.primary]
    assert primary and all(t.verdict.supported for t in primary)  # the planted effect is found
    assert r.plain.answer == "yes"
    assert cli(["report", result_path, "--narrative", folder / "narrative.md"]) == 0
    md = (result_path.parent / "report.md").read_text(encoding="utf-8")
    assert md.splitlines()[2].startswith("> **In plain words:**")
    want = (EXPECTED / f"{example}.md").read_text(encoding="utf-8")
    assert plain_box(md) == plain_box(want)  # the golden plain box
    text = result_path.read_text(encoding="utf-8")
    assert str(tmp_git_repo.root) not in text and str(tmp_git_repo.root) not in md


@pytest.mark.slow
def test_gate_refusal_exit_code_is_1(tmp_git_repo, capsys):
    folder = materialise("event_synthetic", tmp_git_repo.work / "event_synthetic")
    assert cli(["dryrun", folder / "prereg.yaml", "--draws", "200"]) == 0
    rel = "event_synthetic/"
    tmp_git_repo.commit_and_push(rel + "study.yaml", rel + "prereg.yaml", rel + "dryrun/dryrun.json",
                                 when=REGISTERED_AT)
    assert cli(["snapshot", "create", folder / "study.yaml"]) == 0
    capsys.readouterr()
    with (folder / "prereg.yaml").open("a", encoding="utf-8") as fh:  # a dirty pre-registration
        fh.write("# edited after the commit\n")
    assert cli(["run", folder / "prereg.yaml", "--confirmatory"]) == 1
    assert "[uncommitted_changes]" in capsys.readouterr().err
    assert not (folder / "runs" / "confirmatory" / "result.json").exists()


def test_make_golden_script_exists():
    assert (HERE / "make_golden.py").is_file()


def test_tmp_copy_helper_copies_only_the_example_files(tmp_path):
    folder = materialise("event_synthetic", tmp_path / "x")
    assert sorted(p.name for p in folder.iterdir()) == ["data", "generate.py", "narrative.md", "prereg.yaml",
                                                        "study.yaml"]
    shutil.rmtree(folder)
