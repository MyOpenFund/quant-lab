"""The price momentum example end to end, on ten years (2010-2019): its generator is deterministic, and the backtest
finds the planted drift with the look-ahead test passed, books the delisting, the late print and the correction, and
writes a journal that checks. In one search ledger, in a pinned order: the sheet's dry run, the run, then the costly
sheet (``strategy_costly.yaml``, the same data at 55 bp a trade, above the run's break-even). The run is the
family's one variant (the dry run's real run is the same variant): Šidák corrects over one trial and the PSR is
shown beside it. The relabelling null (200 draws, compared on gross returns) and the Šidák p both find the drift;
the costly sheet keeps it before costs (its own gross null) and loses it after them (its corrected net p). The band
of the example's pass rule (net Sharpe 0.75-1.25, break-even 30-45 bp) is kept as a regression.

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
    """``(run, folder, run directory, dry run, costly run)``, all in one ledger: dry run, run, costly."""
    folder = materialise(EXAMPLE, tmp_path_factory.mktemp("price"))
    sheet = load_sheet(folder / "strategy.yaml")
    catalog = build_sheet_catalog(sheet, folder)
    out = folder / "runs" / "price_momentum"
    ledger = folder / "ledger"
    dry = dry_run_sheet(sheet, catalog, folder / "dry", sheet_path=folder / "strategy.yaml", ledger=ledger)
    res = run_backtest(sheet, catalog, options=RunOptions(lookahead=True, out_dir=out, ledger=ledger))
    costly_sheet = load_sheet(folder / "strategy_costly.yaml")
    costly = run_backtest(costly_sheet, build_sheet_catalog(costly_sheet, folder),
                          options=RunOptions(lookahead=False, ledger=ledger))  # fmt: skip
    return res, folder, out, dry, costly


@pytest.mark.slow
def test_price_example_end_to_end(run):
    r, folder, out, _, _ = run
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
    r, _, _, dry, _ = run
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
def test_price_example_detects_the_drift_gross_and_net(run):
    e = run[0].evaluation
    assert e.nulls.main.compared_on == "gross" and e.nulls.main.p < 0.01
    assert e.decision["correction"] == "sidak" and e.decision["analytic_p_corrected"] < 0.01
    assert e.decision["analytic_leg"] == "registered" and e.search.counts.family_variants == 1
    assert e.decision["degraded_reasons"] == []


@pytest.mark.slow
def test_costly_variant_is_significant_gross_not_net(run):
    e = run[4].evaluation
    assert e.nulls.main.compared_on == "gross" and e.nulls.main.p < 0.01
    assert e.decision["analytic_p_corrected"] > 0.05 and e.costs["net_at"]["2x"]["mean"] < 0
    assert e.search.counts.family_variants == 2


@pytest.mark.slow
def test_price_example_band_holds(run):  # the example's pass rule, kept as a regression
    r = run[0]
    assert 0.75 <= r.result.metrics["sharpe_lo"] <= 1.25
    assert 30.0 <= r.evaluation.costs["break_even_bp"] <= 45.0


@pytest.mark.slow
def test_price_example_construction(run):
    r = run[0]
    assert (
        r.counters["delistings"] == 1
        and r.counters["late_prints"] >= 1
        and r.counters["corrections_booked"] >= 1
    )
    assert r.counters.get("orders_carried", 0) == 0 and len(r.decision_lines[0]["universe"]) >= 25
    assert (r.decision_lines[0]["session"][:4], r.decision_lines[-1]["session"][:4]) == ("2010", "2019")
