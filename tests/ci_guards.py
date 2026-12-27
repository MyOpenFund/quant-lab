"""CI guards that keep the ``docs`` and ``slow`` markers honest. Both are off unless CI turns them on.

- ``CI_CHECK_DOCS_MARKER=1``: a test that reads documentation (a file under ``docs/``, or Markdown outside
  ``src/`` and ``tests/``) during its call or a function-scoped fixture, without the ``docs`` marker, fails.
  CI runs only the ``docs`` tests on a docs-only change, so an unmarked reader would be skipped there.
  Reads in a subprocess or in a session-, package-, module- or class-scoped fixture are not seen: those
  tests are marked by hand.
- ``CI_SLOW_REPORT=1``: at the end of the run, one GitHub warning per test without the ``slow`` marker that
  took longer than ``CI_SLOW_THRESHOLD_S`` (default 2.0) × ``CI_SLOW_WARN_FACTOR`` (default 2.5) seconds,
  setup and teardown included. A warning only: a slow unmarked test costs time on drafts, not correctness.

Works under pytest-xdist: the docs guard runs in each worker, the report on the controller.
"""

import os
import sys
from collections import defaultdict

import pytest

_SKIPPED_DIRS = ("build", "dist", "node_modules")

_state = {"root": None, "active": None, "reads": defaultdict(set)}


def is_docs_path(path: str) -> bool:
    """The same rule as .github/scripts/ci_plan.py (a test checks they agree)."""
    if path.startswith("docs/"):
        return True
    if path.startswith(("src/", "tests/")):
        return False
    return path.endswith(".md")


def _is_read(mode, flags) -> bool:
    if isinstance(mode, str):
        return not any(c in mode for c in "wax+")
    return isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR) == 0


def _audit(event, args):
    nodeid = _state["active"]
    if nodeid is None or event != "open" or not args:
        return
    path = args[0]
    if isinstance(path, int) or not _is_read(
        args[1] if len(args) > 1 else None, args[2] if len(args) > 2 else None
    ):
        return
    try:
        rel = os.path.relpath(os.path.abspath(os.fsdecode(path)), _state["root"]).replace(os.sep, "/")
    except (TypeError, ValueError):
        return
    first = rel.split("/", 1)[0]
    if rel.startswith("..") or first.startswith(".") or first in _SKIPPED_DIRS or "site-packages" in rel:
        return
    if is_docs_path(rel):
        _state["reads"][nodeid].add(rel)


def _docs_guard_on(config) -> bool:
    return os.environ.get("CI_CHECK_DOCS_MARKER") == "1"


def pytest_configure(config):
    if _docs_guard_on(config) and _state["root"] is None:
        _state["root"] = str(config.rootpath)
        sys.addaudithook(_audit)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_setup(item):
    _state["active"] = item.nodeid if _state["root"] else None
    try:
        yield
    finally:
        _state["active"] = None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    _state["active"] = item.nodeid if _state["root"] else None
    try:
        yield
    finally:
        _state["active"] = None


@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef, request):
    saved = _state["active"]
    if fixturedef.scope != "function":
        _state["active"] = None
    try:
        yield
    finally:
        _state["active"] = saved


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when != "call" or report.skipped:
        return
    reads = _state["reads"].pop(item.nodeid, None)
    if reads and item.get_closest_marker("docs") is None:
        report.outcome = "failed"
        report.longrepr = "\n".join(
            f"test reads docs file {rel} without the docs marker" for rel in sorted(reads)
        )


class _SlowReport:
    def __init__(self, threshold: float, factor: float):
        self.limit = threshold * factor
        self.threshold = threshold
        self.durations = defaultdict(float)
        self.marked = set()

    def pytest_runtest_logreport(self, report):
        self.durations[report.nodeid] += report.duration
        if "slow" in report.keywords:
            self.marked.add(report.nodeid)

    @pytest.hookimpl(trylast=True)
    def pytest_terminal_summary(self, terminalreporter):
        for nodeid, seconds in sorted(self.durations.items()):
            if nodeid not in self.marked and seconds > self.limit:
                terminalreporter.write_line(
                    f"::warning title=Unmarked slow test::{nodeid} took {seconds:.1f} s "
                    f"(threshold {self.threshold:g} s): mark it slow"
                )


@pytest.hookimpl(trylast=True)
def pytest_sessionstart(session):
    config = session.config
    if os.environ.get("CI_SLOW_REPORT") != "1" or hasattr(config, "workerinput"):
        return
    threshold = float(os.environ.get("CI_SLOW_THRESHOLD_S", "2.0"))
    factor = float(os.environ.get("CI_SLOW_WARN_FACTOR", "2.5"))
    config.pluginmanager.register(_SlowReport(threshold, factor), "ci_slow_report")
