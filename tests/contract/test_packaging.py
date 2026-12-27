"""What the package declares and ships, and the page PyPI shows. CI's `package` job builds the distributions, checks
their contents and runs the README's quick start from a fresh install; these tests need no build."""

from __future__ import annotations

import ast
import os
import re
import runpy
import shutil
import subprocess
import sys
import tomllib
import types
from pathlib import Path

import pytest
import yaml

import quant_lab

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "quant_lab"
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
README = (ROOT / "README.md").read_text(encoding="utf-8")
WORKFLOWS = ROOT / ".github" / "workflows"
DISTRIBUTIONS = {
    "yaml": "pyyaml",
    "pydantic_core": "pydantic",
    "market_data": "myopenfund-market-data",
    "open_data_store": "myopenfund-open-data-store",
}
"""Import name -> declared distribution, where they differ (pydantic brings pydantic_core, at its exact version)."""


def _name(requirement: str) -> str:
    return re.split(r"[\s\[<>=!@;~]", requirement, maxsplit=1)[0].lower().replace("_", "-")


def test_the_version_is_written_once():
    assert "version" in PROJECT["project"]["dynamic"] and "version" not in PROJECT["project"]
    assert PROJECT["tool"]["hatch"]["version"]["path"] == "src/quant_lab/__init__.py"
    assert re.fullmatch(r"\d+\.\d+\.\d+", quant_lab.__version__)


def test_every_third_party_import_is_a_declared_dependency():
    declared = {_name(d) for d in PROJECT["project"]["dependencies"]}
    extras = PROJECT["project"]["optional-dependencies"]
    optional = {_name(d) for extra in ("embed", "market") for d in extras[extra]}
    imported = set()
    for path in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.add(node.module.split(".")[0])
    third_party = imported - set(sys.stdlib_module_names) - {"quant_lab"}
    names = {DISTRIBUTIONS.get(n, n).lower().replace("_", "-") for n in third_party}
    assert names - declared == optional


def test_every_declared_dependency_is_imported():
    """A package nobody imports only costs users: its size, and its version range beside their other packages."""
    modules = {v.replace("_", "-"): k for k, v in DISTRIBUTIONS.items() if v != "pydantic"}
    source = "\n".join(p.read_text(encoding="utf-8") for p in sorted(SRC.rglob("*.py")))
    unused = []
    for name in map(_name, PROJECT["project"]["dependencies"]):
        module = modules.get(name, name).replace("-", "_")
        if not re.search(rf"^\s*(?:import|from) {module}\b", source, re.MULTILINE):
            unused.append(name)
    assert unused == []


def test_the_wheel_takes_every_file_of_the_examples():
    """The build hook picks the files by suffix: a new kind of file must be added there."""
    source = (ROOT / "hatch_build.py").read_text(encoding="utf-8")
    suffixes = ast.literal_eval(re.search(r"^SUFFIXES = (.+)$", source, re.MULTILINE).group(1))
    files = [p for p in (ROOT / "examples").glob("*/*") if p.is_file()]
    assert len({p.parent for p in files}) == 6
    assert {p.suffix for p in files} == suffixes


@pytest.mark.parametrize("version, shipped", [("standard", True), ("editable", False)])
def test_the_examples_go_to_the_real_wheel_only(monkeypatch, version, shipped):
    """In an editable install they would change the ``model_code_version`` a checkout records."""
    module = types.ModuleType("hatchling.builders.hooks.plugin.interface")
    module.BuildHookInterface = object
    for name in (
        "hatchling",
        "hatchling.builders",
        "hatchling.builders.hooks",
        "hatchling.builders.hooks.plugin",
    ):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    hook = runpy.run_path(str(ROOT / "hatch_build.py"))["ExamplesHook"]()
    hook.root = str(ROOT)
    data = {"force_include": {}}
    hook.initialize(version, data)
    assert ("quant_lab/examples/text_novelty/generate.py" in data["force_include"].values()) is shipped


def test_every_readme_link_works_outside_the_repository():
    links = re.findall(r"\]\(([^)]+)\)", README)
    assert links and [x for x in links if not x.startswith("https://")] == []
    blob = "https://github.com/MyOpenFund/quant-lab/blob/main/"
    for link in links:
        if link.startswith(blob):
            assert (ROOT / link.removeprefix(blob).split("#")[0]).is_file(), link


def test_the_quick_start_check_runs_the_readme_blocks():
    check = runpy.run_path(str(ROOT / "scripts" / "readme_quick_start.py"), run_name="check")
    copy, *others = check["blocks"](README)
    assert "copytree" in copy and len(others) == 3
    assert all(b.startswith("cd quant-lab-examples/") for b in others)
    # every command of the section is in a block the check runs
    section = README[README.index("## Quick start") : README.index("## Write an idea")]
    kinds = re.findall(r"^```(\w*)$", section, re.MULTILINE)[::2]
    assert kinds.count("bash") == 1 + len(others) and set(kinds) == {"bash", "yaml", "text"}
    shown = re.findall(r"^```(?:yaml|text)\n(.*?)^```$", section, re.DOTALL | re.MULTILINE)
    assert not any(
        line.startswith(("quant-lab ", "python ", "pip ")) for x in shown for line in x.splitlines()
    )


def test_the_readme_shows_the_idea_it_runs():
    draft = (ROOT / "examples" / "first_idea" / "idea.yaml").read_text(encoding="utf-8")
    assert "".join(x for x in draft.splitlines(keepends=True) if not x.startswith("#")) in README


def test_the_readme_shows_the_recap_of_its_idea(tmp_path, monkeypatch, capsys):
    """Each line of the recap shown is a line of the real one, and the answer reads as the engine words it."""
    from quant_lab.backtest.conclusion import BEAT_QUESTION, MONEY_QUESTION
    from quant_lab.cli import main

    folder = tmp_path / "first_idea"
    shutil.copytree(ROOT / "examples" / "first_idea", folder, ignore=shutil.ignore_patterns("data", "frozen"))
    monkeypatch.chdir(folder)
    monkeypatch.setenv("QUANT_LAB_LEDGER", str(tmp_path / "ledger"))
    runpy.run_path("generate.py", run_name="example_generate")["generate"](folder / "data")
    assert main(["data", "freeze", "--file", "data/prices.csv", "--out", "frozen"]) == 0
    capsys.readouterr()
    assert main(["backtest", "recap", "idea.yaml", "--data", "frozen"]) == 0
    real = {x.strip("*") for x in capsys.readouterr().out.splitlines()}
    shown, answer = re.findall(r"^```text\n(.*?)^```$", README, re.DOTALL | re.MULTILINE)[:2]
    assert [x for x in shown.splitlines() if x not in real] == []
    for question in (BEAT_QUESTION.format(words="INDEX"), MONEY_QUESTION, "Can we conclude?"):
        assert f"**{question}**" in answer


@pytest.mark.parametrize(
    "text, found",
    [  # cut in two: the check also reads this file, in the source distribution
        (b"/home/" + b"marc/data", True),
        (b"/Users/" + b"marc/x", True),
        (b"/volume" + b"1/data", True),
        (b"host.tail1234.ts" + b".net", True),
        (b"100.101" + b".2.3", True),
        (b"/home/someone/models", False),
        (b"100.0.0.1 and version 100.5", False),
    ],
)
def test_the_contents_check_sees_private_places(text, found):
    check = runpy.run_path(str(ROOT / "scripts" / "check_distributions.py"), run_name="check")
    assert bool(check["private"]({"x": text})) is found


@pytest.mark.parametrize("heading, ok", [("(2026-12-27)", True), ("(unreleased)", False), ("", False)])
def test_a_release_needs_a_dated_changelog_heading(tmp_path, heading, ok):
    build = yaml.safe_load((WORKFLOWS / "release.yml").read_text(encoding="utf-8"))["jobs"]["build"]
    run = next(s["run"] for s in build["steps"] if s.get("name", "").startswith("Changelog check"))
    python = tmp_path / "smoke" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\necho 1.2.3\n", encoding="utf-8")
    python.chmod(0o755)
    (tmp_path / "CHANGELOG.md").write_text(f"# Changelog\n\n## 1.2.3 {heading}\n\n## 1x2.3 (2026-01-01)\n")
    done = subprocess.run(
        ["bash", "-e", "-c", run], cwd=tmp_path, env={**os.environ, "RUNNER_TEMP": str(tmp_path)}, check=False
    )
    assert (done.returncode == 0) is ok


def test_the_release_and_ci_build_run_the_same_guards():
    guards = (
        "check-no-direct-references.sh pyproject.toml",
        "check-no-direct-references.sh --wheel",
        "twine check --strict",
        "check_distributions.py dist",
        "readme_quick_start.py --python",
    )
    for name in ("ci.yml", "release.yml"):
        text = (WORKFLOWS / name).read_text(encoding="utf-8")
        assert [g for g in guards if g not in text] == [], name
    build = yaml.safe_load((WORKFLOWS / "release.yml").read_text(encoding="utf-8"))["jobs"]["build"]
    runs = [s.get("run", s.get("uses", "")) for s in build["steps"]]
    upload = next(i for i, r in enumerate(runs) if r.startswith("actions/upload-artifact@"))
    for guard in guards:
        assert next(i for i, r in enumerate(runs) if guard in r) < upload, guard


def test_workflow_actions_are_pinned_by_sha():
    for path in sorted(WORKFLOWS.glob("*.yml")):
        uses = re.findall(r"uses:\s*(\S+)", path.read_text(encoding="utf-8"))
        assert uses, path.name
        for ref in uses:
            assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", ref), (path.name, ref)
