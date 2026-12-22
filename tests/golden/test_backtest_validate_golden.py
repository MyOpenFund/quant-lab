"""Golden ``validate_sheet`` outputs: a bare sheet, the price example with its data, a text sheet and a
confirmatory sheet with problems. Each ``to_dict()`` must equal its file in ``expected/``; regenerate them only
with ``python tests/golden/make_golden.py --backtest``, then review the diff."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest

from backtest_world import World, sheet_dict
from examples_util import materialise
from quant_lab.backtest import validate_sheet
from text_world import TERMS

EXPECTED = Path(__file__).resolve().parent / "expected"


def _bare() -> dict:
    return validate_sheet(sheet_dict()).to_dict()


def _price_example() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        folder = materialise("price_momentum", Path(tmp) / "price")
        return validate_sheet(folder / "strategy.yaml").to_dict()


def _text() -> dict:
    d = sheet_dict(
        signal={"model": {"name": "measure_score", "version": "1", "params": dict(TERMS)}},
        universe={"members": {"source": "mkt", "series_id": "members"}},
        evaluation={"nulls": {"draws": 50, "random_text": "auto"}},
    )
    d["sources"]["text"] = {"kind": "files", "name": "documents", "config": {"path": "documents.jsonl"}}
    return validate_sheet(d).to_dict()


def _confirmatory() -> dict:
    w = World(("A", "B", "C"), date(2024, 1, 2), date(2024, 6, 28))
    for d in (date(2024, 1, 2), date(2024, 3, 1), date(2024, 6, 28)):
        for e in ("A", "B", "C", "SPX"):
            w.price(e, d, 100.0)
    s = sheet_dict(
        period={"start": "2024-01-02", "end": "2024-06-28", "as_of": "2030-01-01T00:00:00Z"},
        hypothesis={"quantity": "alpha", "direction": "greater",
                    "benchmark": {"instrument": "stock", "entity": "NDX"}},
        evaluation={"nulls": {"draws": 50}, "lookahead_check": "off"},
    )  # fmt: skip
    s["sources"] = {"mkt": {"kind": "mem", "name": "mem", "config": {}}}
    s["universe"]["delisting"] = {"delisting_return": {"long": 0.05}}
    return validate_sheet(s, catalog=w.catalog(), confirmatory=True).to_dict()


CASES: dict[str, Callable[[], dict]] = {
    "bare": _bare,
    "price_example": _price_example,
    "text": _text,
    "confirmatory": _confirmatory,
}


def render(out: dict) -> str:
    return json.dumps(out, indent=2, sort_keys=False, ensure_ascii=False) + "\n"


@pytest.mark.parametrize("name", list(CASES))
def test_validate_golden(name):
    expected = (EXPECTED / f"validate_{name}.json").read_text(encoding="utf-8")
    assert render(CASES[name]()) == expected
