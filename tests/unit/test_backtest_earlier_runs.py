"""A run directory written by an earlier version (tests/fixtures/rundir_7beb545): its sheet is recognised under
the hash it was written with, and the check says what it can and cannot check."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from quant_lab.backtest.journal import check_journal
from quant_lab.backtest.sheet import earlier_sheet_hash, load_sheet, sheet_hash
from quant_lab.errors import QuantLabError

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "rundir_7beb545"
RECORDED = "ee88d911ee43d401ea65900559511f69f155b6eef78defd491df8fb72c9455d7"


@pytest.fixture
def rundir(tmp_path):
    shutil.copytree(FIXTURE, tmp_path / "x")
    return tmp_path / "x"


def test_the_earlier_hash_of_a_7beb545_sheet_is_the_recorded_one(rundir):
    sheet = load_sheet(rundir / "data" / "sheet.yaml")
    assert sheet_hash(sheet) != RECORDED and earlier_sheet_hash(sheet) == RECORDED


def test_a_sheet_using_a_field_of_this_version_has_no_earlier_hash(rundir):
    import yaml

    p = rundir / "data" / "sheet.yaml"
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    d["execution"] = {**d.get("execution", {}), "unfilled": "cancel"}
    p.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    assert earlier_sheet_hash(load_sheet(p)) is None


def test_the_check_without_data_binds_the_earlier_sheet(rundir):
    c = check_journal(rundir / "run")
    assert c.ok and c.checks["sheet_bound"].ok


def test_the_check_with_data_says_the_run_is_of_an_earlier_version(rundir):
    with pytest.raises(QuantLabError, match=r"^\[earlier_version\].*revision 1.*with that version"):
        check_journal(rundir / "run", sheet_path=rundir / "data" / "sheet.yaml", with_data=True)


def test_another_sheet_still_mismatches(rundir):
    import yaml

    p = rundir / "data" / "sheet.yaml"
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    d["seed"] = 99
    p.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    with pytest.raises(QuantLabError, match=r"^\[sheet_mismatch\]"):
        check_journal(rundir / "run", sheet_path=p, with_data=True)


@pytest.mark.parametrize(
    "edit",
    [
        ("schedule", "time", "close"),
        ("execution", "unfilled", "carry_closed"),
        ("schedule", "close_margin", 0),
    ],
)
def test_a_sheet_that_writes_close_or_a_new_field_at_its_default_is_not_the_earlier_version(rundir, edit):
    """That version had neither ``close`` nor these fields: writing them, even at today's default, is a sheet
    of this version."""
    import yaml

    p = rundir / "data" / "sheet.yaml"
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    block, key, value = edit
    d.setdefault(block, {})
    d[block] = {**d[block], key: value}
    p.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    assert earlier_sheet_hash(load_sheet(p)) is None
