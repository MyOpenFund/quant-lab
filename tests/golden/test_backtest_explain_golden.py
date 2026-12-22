"""Golden tests of ``explain``: the price example, the text sheet, and the alpha, ``less`` and one-entity
``signal_link`` variants. Regenerate after a deliberate wording change with
``QUANT_LAB_REGEN_GOLDEN=1 pytest tests/golden/test_backtest_explain_golden.py`` and review the diff."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from explain_sheets import example_sheet
from quant_lab.backtest import explain_sheet

EXPECTED = Path(__file__).parent / "expected"
CASES = ["price", "text", "alpha", "less", "one_entity"]


@pytest.mark.parametrize("name", CASES)
def test_explain_golden(name):
    text = explain_sheet(example_sheet(name)).text
    path = EXPECTED / f"explain_{name}.txt"
    if os.environ.get("QUANT_LAB_REGEN_GOLDEN") == "1":
        path.write_text(text, encoding="utf-8")
    assert text == path.read_text(encoding="utf-8")
