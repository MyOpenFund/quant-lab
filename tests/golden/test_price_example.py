"""The price momentum example end to end: its generator is deterministic, and the backtest finds the planted
drift with the look-ahead test passed, books the delisting, the late print and the correction, and writes a
journal that checks.

The CLI path (``backtest run`` / ``status`` / ``journal check``) on this example is in the CLI tests.
"""

from __future__ import annotations

import hashlib
import runpy
from pathlib import Path

import pytest

from examples_util import EXAMPLES, materialise
from quant_lab.backtest import (
    RunOptions,
    build_sheet_catalog,
    check_journal,
    check_journal_lines,
    journal_genesis,
    load_sheet,
    run_backtest,
)

EXAMPLE = "price_momentum"


def _digest(folder: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}


def test_generator_is_deterministic(tmp_path):
    module = runpy.run_path(str(EXAMPLES / EXAMPLE / "generate.py"), run_name="example_generate")
    generate = module["generate"]
    generate(tmp_path / "a")
    generate(tmp_path / "b")
    assert _digest(tmp_path / "a") == _digest(tmp_path / "b") != {}


def test_materialise_copies_every_file_but_data(tmp_path):
    folder = materialise(EXAMPLE, tmp_path / "x")
    tracked = {p.name for p in (EXAMPLES / EXAMPLE).iterdir() if p.name not in ("data", "__pycache__")}
    assert {p.name for p in folder.iterdir()} == tracked | {"data"}
    assert (folder / "data" / "series.csv").is_file()


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    folder = materialise(EXAMPLE, tmp_path_factory.mktemp("price"))
    sheet = load_sheet(folder / "strategy.yaml")
    catalog = build_sheet_catalog(sheet, folder)
    out = folder / "runs" / "price_momentum"
    res = run_backtest(sheet, catalog, options=RunOptions(lookahead=True, out_dir=out))
    return res, folder, out


@pytest.mark.slow
def test_price_example_end_to_end(run):
    r, folder, out = run
    assert r.lookahead.status == "passed"
    excess = r.equity["attribution_return"] - r.equity["cash_return"]
    assert excess.mean() > 0
    assert r.counters["delistings"] == 1
    assert r.counters["late_prints"] >= 1
    assert r.counters["corrections_booked"] >= 1
    assert "delisting_return_used" in {d.code for d in r.disclosures}
    lines = r.journal
    check = check_journal_lines(
        lines, last_hash=lines[-1].hash, genesis=journal_genesis(r.sheet_hash, r.data_fingerprint)
    )
    assert check.ok
    result = r.result
    assert result.inference.excess_return is not None and result.inference.excess_return.mean > 0
    assert result.diagnostics.corrections_booked >= 1 and result.lookahead_test["status"] == "passed"
    assert check_journal(out).ok
    with_data = check_journal(out, sheet_path=folder / "strategy.yaml", with_data=True)
    assert with_data.ok, {k: v.detail for k, v in with_data.checks.items() if not v.ok}
    assert {"growths_rederived", "fills_rederived", "max_known_at_le_decision"} <= set(with_data.checks)
