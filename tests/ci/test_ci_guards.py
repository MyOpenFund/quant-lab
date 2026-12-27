"""The CI guards plugin (tests/ci_guards.py): the docs-marker guard and the slow-test report.

Each test runs pytest in a subprocess: the docs guard installs an audit hook, which cannot be
removed from a process once added.
"""

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

_TESTS = Path(__file__).resolve().parents[1]
_PLUGIN = _TESTS / "ci_guards.py"
_PLAN = _TESTS.parent / ".github" / "scripts" / "ci_plan.py"
_ENV = ("CI_CHECK_DOCS_MARKER", "CI_SLOW_REPORT", "CI_SLOW_THRESHOLD_S", "CI_SLOW_WARN_FACTOR")
_DOCS_MSG = "test reads docs file README.md without the docs marker"
_WARNING = "::warning title=Unmarked slow test::"


@pytest.fixture
def project(pytester, monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    shutil.copy(_PLUGIN, pytester.path / "ci_guards.py")
    (pytester.path / "README.md").write_text("# readme\n", encoding="utf-8")
    pytester.makeini("[pytest]\nmarkers =\n    docs: reads docs\n    slow: slow\n")
    monkeypatch.setenv("PYTHONPATH", str(pytester.path))
    return pytester


def _run(pytester, *args):
    return pytester.runpytest_subprocess("-p", "ci_guards", "-p", "no:cacheprovider", *args)


_READ = """
import pytest
from pathlib import Path

def test_reads():
    Path("README.md").read_text()
"""


def test_unmarked_docs_read_fails(project, monkeypatch):
    monkeypatch.setenv("CI_CHECK_DOCS_MARKER", "1")
    project.makepyfile(_READ)
    result = _run(project)
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines([f"*{_DOCS_MSG}*"])


def test_marked_docs_read_passes(project, monkeypatch):
    monkeypatch.setenv("CI_CHECK_DOCS_MARKER", "1")
    project.makepyfile(_READ.replace("def test_reads", "@pytest.mark.docs\ndef test_reads"))
    _run(project).assert_outcomes(passed=1)


def test_guard_off_by_default(project):
    project.makepyfile(_READ)
    _run(project).assert_outcomes(passed=1)


def test_src_and_tests_markdown_is_not_docs(project, monkeypatch):
    monkeypatch.setenv("CI_CHECK_DOCS_MARKER", "1")
    for rel in ("src/pkg/x.md", "tests/fixtures/a.md"):
        (project.path / rel).parent.mkdir(parents=True, exist_ok=True)
        (project.path / rel).write_text("x", encoding="utf-8")
    project.makepyfile(
        "from pathlib import Path\n"
        "def test_reads():\n"
        "    Path('src/pkg/x.md').read_text()\n"
        "    Path('tests/fixtures/a.md').read_text()\n"
    )
    _run(project).assert_outcomes(passed=1)


def test_docs_dir_counts(project, monkeypatch):
    monkeypatch.setenv("CI_CHECK_DOCS_MARKER", "1")
    (project.path / "docs").mkdir()
    (project.path / "docs" / "table.csv").write_text("a,b\n", encoding="utf-8")
    project.makepyfile(
        "from pathlib import Path\ndef test_reads():\n    Path('docs/table.csv').read_text()\n"
    )
    result = _run(project)
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*test reads docs file docs/table.csv without the docs marker*"])


def test_writing_a_markdown_file_is_not_a_read(project, monkeypatch):
    monkeypatch.setenv("CI_CHECK_DOCS_MARKER", "1")
    project.makepyfile("from pathlib import Path\ndef test_writes():\n    Path('NOTES.md').write_text('x')\n")
    _run(project).assert_outcomes(passed=1)


def test_function_fixture_read_counts(project, monkeypatch):
    monkeypatch.setenv("CI_CHECK_DOCS_MARKER", "1")
    project.makepyfile(
        "import pytest\nfrom pathlib import Path\n"
        "@pytest.fixture\n"
        "def readme():\n"
        "    return Path('README.md').read_text()\n"
        "def test_uses(readme):\n"
        "    assert readme\n"
    )
    result = _run(project)
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines([f"*{_DOCS_MSG}*"])


def test_session_fixture_read_is_ignored(project, monkeypatch):
    monkeypatch.setenv("CI_CHECK_DOCS_MARKER", "1")
    project.makepyfile(
        "import pytest\nfrom pathlib import Path\n"
        "@pytest.fixture(scope='session')\n"
        "def readme():\n"
        "    return Path('README.md').read_text()\n"
        "def test_uses(readme):\n"
        "    assert readme\n"
    )
    _run(project).assert_outcomes(passed=1)


@pytest.mark.slow
def test_works_under_xdist(project, monkeypatch):
    pytest.importorskip("xdist")
    monkeypatch.setenv("CI_CHECK_DOCS_MARKER", "1")
    project.makepyfile(
        "import pytest\nfrom pathlib import Path\n"
        "def test_unmarked():\n"
        "    Path('README.md').read_text()\n"
        "@pytest.mark.docs\n"
        "def test_marked():\n"
        "    Path('README.md').read_text()\n"
    )
    result = _run(project, "-n", "2")
    result.assert_outcomes(failed=1, passed=1)
    result.stdout.fnmatch_lines([f"*{_DOCS_MSG}*"])


_SLOW = """
import time
import pytest

def test_unmarked_slow():
    time.sleep(0.2)

@pytest.mark.slow
def test_marked_slow():
    time.sleep(0.2)

def test_quick():
    pass
"""


@pytest.mark.parametrize("extra", [(), ("-n", "2")], ids=["serial", "xdist"])
def test_slow_warning(project, monkeypatch, extra):
    if extra:
        pytest.importorskip("xdist")
    monkeypatch.setenv("CI_SLOW_REPORT", "1")
    monkeypatch.setenv("CI_SLOW_THRESHOLD_S", "0.05")
    project.makepyfile(_SLOW)
    result = _run(project, *extra)
    result.assert_outcomes(passed=3)
    warnings = [line for line in result.outlines if line.startswith(_WARNING)]
    assert len(warnings) == 1
    assert "test_unmarked_slow" in warnings[0]
    assert "mark it slow" in warnings[0]


def test_slow_report_off_by_default(project):
    project.makepyfile(_SLOW)
    result = _run(project)
    assert not [line for line in result.outlines if line.startswith(_WARNING)]


def test_same_docs_rule_as_the_plan_job():
    """The guard and the CI plan job must agree on what documentation is."""
    sys.path.insert(0, str(_TESTS))
    try:
        guards = importlib.util.module_from_spec(importlib.util.spec_from_file_location("g", _PLUGIN))
        guards.__spec__.loader.exec_module(guards)
    finally:
        sys.path.remove(str(_TESTS))
    plan = importlib.util.module_from_spec(importlib.util.spec_from_file_location("p", _PLAN))
    plan.__spec__.loader.exec_module(plan)
    paths = [
        "README.md",
        "docs/a.png",
        "src/x/README.md",
        "tests/f/a.md",
        "a/b/c.md",
        "setup.py",
        "x.mdx",
    ]
    assert [guards.is_docs_path(p) for p in paths] == [plan.is_docs_path(p) for p in paths]
