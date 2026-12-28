"""Every release after ``search.LAST_VERSION_WITHOUT_COUNT`` writes a draw file for each recorded run, and a missing
file is judged by the release a ledger entry names: that constant must stay the last release without the count, below any
release that follows it."""

import re
from pathlib import Path

import pytest

import quant_lab
from quant_lab.backtest.search import LAST_VERSION_WITHOUT_COUNT

CHANGELOG = Path(__file__).resolve().parents[2] / "CHANGELOG.md"
WITHOUT_COUNT = (0, 1, 1)
"""The last release on PyPI before the count was written: a fact, not a setting."""


def _number(version: str) -> tuple[int, ...]:
    return tuple(map(int, version.split(".")))


def _problem(changelog: str, version: str, last: str) -> str | None:
    """Why this changelog, package version and constant cannot be released together, or None."""
    released = [
        _number(v) for v in re.findall(r"^## (\d+\.\d+\.\d+) \(\d{4}-\d\d-\d\d\)", changelog, re.MULTILINE)
    ]
    if _number(last) != WITHOUT_COUNT:
        return "LAST_VERSION_WITHOUT_COUNT is a past release and never changes"
    if released[0] > WITHOUT_COUNT and _number(version) <= _number(last):
        return (
            "the changelog has a later release: the package version must be above LAST_VERSION_WITHOUT_COUNT"
        )
    return None


def test_the_release_is_above_the_last_version_without_a_count():
    text = CHANGELOG.read_text(encoding="utf-8")
    assert _problem(text, quant_lab.__version__, LAST_VERSION_WITHOUT_COUNT) is None


@pytest.mark.parametrize(
    "top,version,last,ok",
    [
        ("## Unreleased\n\n", "0.1.1", "0.1.1", True),
        ("## 0.1.2 (2027-01-04)\n\n", "0.1.2", "0.1.1", True),
        ("## 0.1.2 (2027-01-04)\n\n", "0.1.1", "0.1.1", False),
        ("## 0.1.2 (2027-01-04)\n\n", "0.1.2", "0.1.2", False),
    ],
)
def test_the_guard_finds_a_wrong_release(top, version, last, ok):
    text = f"# Changelog\n\n{top}## 0.1.1 (2026-12-27)\n"
    assert (_problem(text, version, last) is None) == ok
