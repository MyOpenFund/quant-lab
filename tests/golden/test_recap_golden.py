"""Golden recaps of the six ideas of ``examples/rules``, one per family, on synthetic prices. Regenerate after a deliberate change with
``QUANT_LAB_REGEN_GOLDEN=1 pytest tests/golden/test_recap_golden.py`` and review the diff."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from brief_world import EXAMPLES, NAMES, example_draft, freeze, rule
from quant_lab.brief import complete, recap

EXPECTED = Path(__file__).parent / "expected"
IDEAS = sorted(p.stem for p in EXAMPLES.glob("*.yaml"))
SAID = {
    "reversal": {"decided": {"signal.model.params.define.middle": "default"}},
    "highs": {"reason": "People are slow to believe a rise.", "asked_for": ["cagr", "max_drawdown"]},
}


RANKINGS = {
    "quantile": {"quantile": {"n": 2}},
    "quantile_both": {"quantile": {"n": 2, "short": "bottom"}},
    "rank": {"rank": {}},
    "rank_both": {"rank": {}, "long_only": False},
    "score": {"score": {}},
    "score_both": {"score": {}, "long_only": False},
}
"""How a ranking is held, buying only and both ways."""


@pytest.mark.parametrize("how", RANKINGS)
def test_ranking_golden(how, tmp_path):
    """The sentence and the row of positions of each."""
    frozen = freeze(tmp_path, NAMES)
    r = recap(
        complete(rule(RANKINGS[how], score="change(close, 63)"), frozen, idea_id=how), frozen, ledger=False
    )
    held = next(x for x in r.rows if x.what == "Positions")
    _compare(f"recap_ranking_{how}.txt", f"{r.sentence}\n{held.choice}\n{held.by}\n")


@pytest.mark.parametrize("idea", IDEAS)
def test_recap_golden(idea, tmp_path):
    frozen = freeze(tmp_path, NAMES if idea == "strongest" else ("AAA",))
    sheet = complete(example_draft(idea) | {"brief": SAID.get(idea, {})}, frozen, idea_id=idea)
    text = recap(sheet, frozen, ledger=tmp_path / "ledger").to_markdown()
    _compare(f"recap_{idea}.md", text)


def _compare(name, text):
    path = EXPECTED / name
    if os.environ.get("QUANT_LAB_REGEN_GOLDEN") == "1":
        path.write_text(text, encoding="utf-8")
    assert text == path.read_text(encoding="utf-8")
