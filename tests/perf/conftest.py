"""Opt-in timing tests: run with QUANT_LAB_PERF=1 (never in CI)."""

from __future__ import annotations

import os

import pytest


def pytest_collection_modifyitems(config, items):
    if os.environ.get("QUANT_LAB_PERF") == "1":
        return
    skip = pytest.mark.skip(reason="timing test: set QUANT_LAB_PERF=1")
    here = __file__.rsplit("/", 1)[0]
    for item in items:
        if str(item.path).startswith(here):
            item.add_marker(skip)
