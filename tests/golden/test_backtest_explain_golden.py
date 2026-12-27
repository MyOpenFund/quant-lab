"""Golden tests of ``explain``: the price example, the text sheet, and the alpha, ``less`` one-entity
``signal_link`` variants, and two formula examples. Regenerate after a deliberate wording change with
``QUANT_LAB_REGEN_GOLDEN=1 pytest tests/golden/test_backtest_explain_golden.py`` and review the diff."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from explain_sheets import example_sheet
from quant_lab.backtest import explain_sheet, load_sheet

EXPECTED = Path(__file__).parent / "expected"
CASES = ["price", "text", "alpha", "less", "one_entity"]
RULES = Path(__file__).resolve().parents[2] / "examples" / "rules"


@pytest.mark.parametrize("name", CASES)
def test_explain_golden(name):
    _matches(name, explain_sheet(example_sheet(name)).text)


@pytest.mark.parametrize("name", ["reversal", "strongest"])
def test_explain_golden_of_a_formula(name):
    _matches(f"rule_{name}", explain_sheet(load_sheet(RULES / f"{name}.yaml")).text)


def _matches(name, text):
    path = EXPECTED / f"explain_{name}.txt"
    if os.environ.get("QUANT_LAB_REGEN_GOLDEN") == "1":
        path.write_text(text, encoding="utf-8")
    assert text == path.read_text(encoding="utf-8")
