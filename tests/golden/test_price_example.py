"""The price momentum example end to end: its generator is deterministic, and the backtest finds the planted
drift with the look-ahead test passed, books the delisting, the late print and the correction, and writes a
journal that checks. The run follows the sheet's dry run in one search ledger: the dry run's real run and the
run are the ledger's two runs of one variant, so Šidák corrects over one trial and the PSR is shown beside it;
the relabelling null runs its 200 draws, the minimum detectable effect is positive and the equal-weight baseline is reported, with no verdict
(every run is exploratory). The null's rejection of the planted drift (its gross p < 0.05) is an expected failure
on seed 7 for now: the planted momentum is weak.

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
    dry_run_sheet,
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
    ledger = folder / "ledger"
    dry = dry_run_sheet(sheet, catalog, folder / "dry", sheet_path=folder / "strategy.yaml", ledger=ledger)
    res = run_backtest(sheet, catalog, options=RunOptions(lookahead=True, out_dir=out, ledger=ledger))
    return res, folder, out, dry


@pytest.mark.slow
def test_price_example_end_to_end(run):
    r, folder, out, _ = run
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


@pytest.mark.slow
def test_price_example_end_to_end_with_honesty(run):
    r, _, _, dry = run
    assert dry.ledger["recorded"] and dry.ledger["kind_of_run"] == "dryrun"
    result = r.result
    assert result.hypothesis["quantity"] == "excess_return" and result.hypothesis["direction"] == "greater"
    assert result.search["correction"] == "sidak" and result.search["dsr"]["label"] == "psr"
    assert result.search["counts"]["ledger_runs"] == 2  # the dry run's real run, then the run
    main = result.nulls["main"]
    assert main["kind"] == "relabel" and main["status"] == "done" and main["draws"] == 200
    assert main["n_used"] == 200 and 0 < main["p"] <= 1
    assert result.mde["excess_return"]["value"] > 0
    assert [b["name"] for b in result.baselines] == ["equal_weight"]
    assert result.decision["verdict"] is None


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="planted momentum weak (seed 7: the relabelling null p, on gross returns, 0.0746; on net returns 0.0896; "
    "PSR 0.79); strengthening DRIFT is pending the owner's choice (grid recorded)",
)
def test_price_example_relabelling_null_rejects_the_planted_drift(run):
    assert run[0].result.nulls["main"]["p"] < 0.05
