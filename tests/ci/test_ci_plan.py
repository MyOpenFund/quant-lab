"""The CI plan job's mode resolver (.github/scripts/ci_plan.py): which tests a run starts."""

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "ci_plan.py"


def _load():
    spec = importlib.util.spec_from_file_location("ci_plan", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plan = _load()


@pytest.mark.parametrize(
    "path,expected",
    [
        ("README.md", True),
        ("CHANGELOG.md", True),
        ("docs/guide.md", True),
        ("docs/fig.png", True),
        ("examples/notes/how.md", True),
        ("src/quant_lab/guides/for_llm_clients.md", False),
        ("tests/fixtures/a.md", False),
        ("src/quant_lab/cli.py", False),
        ("pyproject.toml", False),
        ("README.md.orig", False),
    ],
)
def test_is_docs_path(path, expected):
    assert plan.is_docs_path(path) is expected


def test_draft_code_is_fast():
    assert plan.resolve_mode("pull_request", True, ["src/x.py"], None) == "fast"


def test_docs_only_is_docs_draft_or_ready():
    assert plan.resolve_mode("pull_request", True, ["README.md", "docs/a.yaml"], None) == "docs"
    assert plan.resolve_mode("pull_request", False, ["README.md"], None) == "docs"


def test_whole_pr_diff_decides():
    assert plan.resolve_mode("pull_request", False, ["src/x.py", "README.md"], None) == "full"


def test_packaged_markdown_is_code():
    assert plan.resolve_mode("pull_request", True, ["src/p/skills/a/SKILL.md"], None) == "fast"


def test_unknown_diff_is_code():
    assert plan.resolve_mode("pull_request", True, [], None) == "fast"
    assert plan.resolve_mode("pull_request", False, None, None) == "full"


@pytest.mark.parametrize("event", ["push", "workflow_dispatch", "schedule", "merge_group", "something_new"])
def test_other_events_are_full(event):
    assert plan.resolve_mode(event, None, None, None) == "full"


def test_called_from_release_is_full():
    assert plan.resolve_mode("push", None, None, "full") == "full"


def test_input_mode_wins():
    assert plan.resolve_mode("pull_request", True, ["src/x.py"], "full") == "full"


def test_empty_input_mode_is_ignored():
    assert plan.resolve_mode("pull_request", True, ["src/x.py"], "") == "fast"


def test_bad_input_mode():
    with pytest.raises(ValueError):
        plan.resolve_mode("push", None, None, "fastest")


def _run_cli(tmp_path, monkeypatch, event_name, event, changed, input_mode=""):
    event_file = tmp_path / "event.json"
    event_file.write_text(json.dumps(event), encoding="utf-8")
    output = tmp_path / "output"
    output.write_text("", encoding="utf-8")
    monkeypatch.setenv("GITHUB_EVENT_NAME", event_name)
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_file))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("INPUT_MODE", input_mode)
    monkeypatch.setattr(plan, "changed_files", lambda: changed)
    code = plan.main(["--full-pythons", '["3.11","3.12","3.13"]'])
    return code, output.read_text(encoding="utf-8").splitlines()


def test_cli_writes_fast_outputs(tmp_path, monkeypatch):
    code, lines = _run_cli(
        tmp_path, monkeypatch, "pull_request", {"pull_request": {"draft": True}}, ["src/x.py"]
    )
    assert code == 0
    assert lines == ["mode=fast", 'pythons=["3.13"]']


def test_cli_writes_full_outputs(tmp_path, monkeypatch):
    code, lines = _run_cli(tmp_path, monkeypatch, "push", {}, None)
    assert code == 0
    assert lines == ["mode=full", 'pythons=["3.11", "3.12", "3.13"]']


def test_cli_fails_on_bad_input(tmp_path, monkeypatch, capsys):
    code, lines = _run_cli(tmp_path, monkeypatch, "push", {}, None, input_mode="fastest")
    assert code == 1
    assert lines == []
    assert "fastest" in capsys.readouterr().err
