"""Full-size calibrations (marker ``calibration``) are opt-in: run them with QUANT_LAB_CALIBRATION=1.

Their reduced copies (same code path, fixed seed, fewer replications, wider bounds) carry ``slow`` and run in
CI.
"""

from __future__ import annotations

import os

import pytest


def pytest_collection_modifyitems(config, items):
    if os.environ.get("QUANT_LAB_CALIBRATION") == "1":
        return
    skip = pytest.mark.skip(reason="full-size calibration: set QUANT_LAB_CALIBRATION=1")
    for item in items:
        if item.get_closest_marker("calibration") is not None:
            item.add_marker(skip)
