"""The ``quant-lab backtest`` commands: ``run``, ``status`` and ``journal check``, their JSON and exit codes.

They run on a shortened copy of the price momentum example: its data from 2017-09 on (the momentum look-back
still fills before the first decision) and a period of 2018-05-01 to 2018-07-15, which holds the correction and
the delisting. The full example is run by ``tests/golden/test_price_example.py``.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import shutil
from datetime import timedelta
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel

from examples_util import materialise
from quant_lab.backtest import RUN_FILES, ModelInfo, Prediction, model
from quant_lab.backtest.jobs import read_status, scrub_paths, write_status
from quant_lab.cli import EXIT_ERROR, EXIT_OK, main
from quant_lab.pit.view import PointInTimeView

SHEET_ID = "price-momentum"
DATA_FROM = "2017-09-01"  # close, dividend and split rows before this are dropped; members and rate are kept
PERIOD = {"start": "2018-05-01", "end": "2018-07-15", "as_of": "2018-07-16T23:00:00Z"}


class _NoParams(BaseModel):
    pass


@model
class _CliPeek:
    """Scores each entity by its last close known 30 days after the decision: the look-ahead test catches it."""

    info = ModelInfo("cli_peek", "1", _NoParams, 0, 0, ("prices",))

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return "f"

    def predict(self, ctx):
        later = PointInTimeView(ctx.view._catalog, ctx.at + timedelta(days=30))
        df = later.series("mkt", "close").df.sort_values(["valid_date", "known_at"])
        last = df.groupby("entity")["value"].last()
        return Prediction({e: float(last.get(e, 0.0)) for e in ctx.universe})


@model
class _CliNoScore:
    """Scores nothing (NaN everywhere): no tested decision is informative, so the look-ahead test is vacuous."""

    info = ModelInfo("cli_no_score", "1", _NoParams, 0, 0, ("prices",))

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return "f"

    def predict(self, ctx):
        return Prediction({e: float("nan") for e in ctx.universe})


@model
class _CliRaises:
    """Raises an unexpected error naming an absolute path."""

    info = ModelInfo("cli_raises", "1", _NoParams, 0, 0, ("prices",))

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return "f"

    def predict(self, ctx):
        raise RuntimeError("boom in /home/someone/models/raises.py")


@model
class _CliRaisesCoded:
    """Refuses with a coded error naming an absolute path."""

    info = ModelInfo("cli_raises_coded", "1", _NoParams, 0, 0, ("prices",))

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return "f"

    def predict(self, ctx):
        from quant_lab.errors import QuantLabError

        raise QuantLabError("model_refused", "cannot read /home/someone/models/weights.bin")


def cli(argv) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main([str(a) for a in argv])
    return code, out.getvalue(), err.getvalue()


def edit_sheet(folder: Path, name: str, **changes) -> Path:
    body = yaml.safe_load((folder / "strategy.yaml").read_text(encoding="utf-8"))
    body.update(changes)
    path = folder / name
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return path


def assert_clean_json(text: str, *roots: Path) -> dict:
    body = json.loads(text)
    for root in roots:
        assert str(root) not in text
    assert scrub_paths(text) == text, text
    return body


@pytest.fixture(scope="module")
def folder(tmp_path_factory) -> Path:
    """The shortened example: generated data cut before ``DATA_FROM`` and ``strategy.yaml`` on ``PERIOD``."""
    dest = materialise("price_momentum", tmp_path_factory.mktemp("cli_price"))
    path = dest / "data" / "series.csv"
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    keep = [rows[0]] + [r for r in rows[1:] if r[0] in ("members", "rate") or r[2] >= DATA_FROM]
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(keep)
    edit_sheet(dest, "strategy.yaml", period=PERIOD)
    return dest


@pytest.fixture(scope="module")
def ran(folder, tmp_path_factory):
    """One run with the look-ahead test into an explicit ``--out``: (exit code, stdout, stderr, run dir)."""
    out = tmp_path_factory.mktemp("cli_runs") / "run"
    code, stdout, stderr = cli(["backtest", "run", folder / "strategy.yaml", "--out", out, "--json"])
    return code, stdout, stderr, out


@pytest.fixture
def run_copy(ran, tmp_path) -> Path:
    dest = tmp_path / "run"
    shutil.copytree(ran[3], dest)
    return dest


# --- run ----------------------------------------------------------------------------------------------------


def test_backtest_run_writes_the_run_dir(ran, folder):
    code, stdout, stderr, out = ran
    assert code == EXIT_OK, stderr
    body = assert_clean_json(stdout, folder, out)
    assert body["lookahead"] == "passed"
    assert body["state"] == "completed"
    assert body["run_dir"] == out.name
    assert body["files"] == list(RUN_FILES)
    assert body["journal"]["ok"] and body["journal"]["lines"] == body["decisions"] > 0
    assert body["answer"] == "indication, not a test" and body["sheet"]["id"] == SHEET_ID
    assert {p.name for p in out.iterdir()} >= set(RUN_FILES)
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert (
        body["run_id"] == result["run_id"] and body["journal"]["last_hash"] == result["journal"]["last_hash"]
    )
    assert "delisting_return_used" in body["disclosures"]


def test_backtest_run_no_lookahead(folder, tmp_path):
    code, stdout, stderr = cli(
        ["backtest", "run", folder / "strategy.yaml", "--out", tmp_path / "r", "--no-lookahead"]
    )
    assert code == EXIT_OK, stderr
    body = assert_clean_json(stdout, folder, tmp_path)
    assert body["lookahead"] == "not_run"
    result = json.loads((tmp_path / "r" / "result.json").read_text(encoding="utf-8"))
    assert result["lookahead_test"]["status"] == "not_run"


def test_backtest_run_default_out_is_next_to_the_sheet(folder, tmp_path):
    dest = tmp_path / "ex"
    shutil.copytree(folder, dest, ignore=shutil.ignore_patterns("runs"))
    code, stdout, stderr = cli(["backtest", "run", dest / "strategy.yaml", "--no-lookahead"])
    assert code == EXIT_OK, stderr
    body = assert_clean_json(stdout, dest)
    assert body["run_dir"] == f"runs/backtest/{SHEET_ID}"
    assert (dest / "runs" / "backtest" / SHEET_ID / "result.json").is_file()


def test_lookahead_failure_exits_1_after_writing(folder, tmp_path):
    peek = edit_sheet(
        folder, "peek.yaml", signal={"model": {"name": "cli_peek", "version": "1", "params": {}}}
    )
    out = tmp_path / "peek"
    code, stdout, stderr = cli(["backtest", "run", peek, "--out", out])
    assert code == EXIT_ERROR
    assert "[lookahead_failed]" in stderr
    assert (out / "result.json").exists() and (out / "journal.jsonl").exists()
    body = assert_clean_json(stdout, folder, tmp_path)
    assert body["lookahead"] == "failed" and body["state"] == "completed"
    assert json.loads((out / "status.json").read_text(encoding="utf-8"))["state"] == "completed"


def test_a_written_journal_that_fails_its_check_exits_1_after_writing(folder, tmp_path, monkeypatch):
    from quant_lab.backtest import journal

    real = journal.write_journal

    def tampered(lines, path):  # one byte of the last hash, after the result bound it
        real(lines, path)
        text = Path(path).read_text(encoding="utf-8").splitlines()
        line = json.loads(text[-1])
        line["hash"] = ("0" if line["hash"][0] != "0" else "1") + line["hash"][1:]
        text[-1] = json.dumps(line, sort_keys=True, separators=(",", ":"))
        Path(path).write_text("\n".join(text) + "\n", encoding="utf-8")

    monkeypatch.setattr(journal, "write_journal", tampered)
    out = tmp_path / "t"
    code, stdout, stderr = cli(["backtest", "run", folder / "strategy.yaml", "--out", out, "--no-lookahead"])
    assert code == EXIT_ERROR and "[journal_check_failed]" in stderr
    body = assert_clean_json(stdout, folder, tmp_path)
    assert body["state"] == "completed" and not body["journal"]["ok"] and body["journal"]["failed"]


def test_a_coded_error_naming_a_path_is_scrubbed_in_the_json(folder, tmp_path, monkeypatch):
    import quant_lab.cli as cli_mod
    from quant_lab.errors import QuantLabError

    def boom(sheet, base):
        raise QuantLabError("missing_file", f"no data at {tmp_path / 'data' / 'series.csv'}")

    monkeypatch.setattr(cli_mod, "build_sheet_catalog", boom)
    code, stdout, stderr = cli(["backtest", "run", folder / "strategy.yaml", "--out", tmp_path / "o"])
    assert code == EXIT_ERROR and stdout == ""
    err = assert_clean_json(stderr.split("\n", 1)[1], tmp_path)
    assert err["message"] == "no data at <path>"


def test_vacuous_lookahead_exits_0_with_a_warning(folder, tmp_path):
    sheet = edit_sheet(
        folder, "no_score.yaml", signal={"model": {"name": "cli_no_score", "version": "1", "params": {}}}
    )
    code, stdout, stderr = cli(["backtest", "run", sheet, "--out", tmp_path / "v"])
    assert code == EXIT_OK, stderr
    assert "warning [lookahead_vacuous]" in stderr
    body = assert_clean_json(stdout, folder, tmp_path)
    assert body["lookahead"] == "vacuous" and "lookahead_vacuous" in body["disclosures"]


def test_sheet_error_exits_1_with_its_problems_as_json(folder, tmp_path):
    bad = edit_sheet(folder, "bad.yaml", schedule={"weekly": "someday"}, typo_block={})
    code, stdout, stderr = cli(["backtest", "run", bad, "--out", tmp_path / "x"])
    assert code == EXIT_ERROR and stdout == ""
    first, rest = stderr.split("\n", 1)
    assert first.startswith("quant-lab: [bad_sheet]")
    err = assert_clean_json(rest, folder, tmp_path)
    assert err["code"] == "bad_sheet"
    paths = {p["path"] for p in err["problems"]}
    assert paths and all({"path", "code", "message", "fix"} <= set(p) for p in err["problems"])
    assert any(p.startswith("schedule") for p in paths) or any("typo_block" in p for p in paths)
    st = read_status(tmp_path / "x")  # the out dir is known: it gets a failed status
    assert st["state"] == "failed" and st["error"].startswith("[bad_sheet]")
    assert sorted(p.name for p in (tmp_path / "x").iterdir()) == ["status.json"]


def test_sheet_error_without_out_writes_nothing(folder, tmp_path):
    dest = tmp_path / "ex"
    shutil.copytree(folder, dest, ignore=shutil.ignore_patterns("runs"))
    bad = edit_sheet(dest, "strategy.yaml", schedule={"weekly": "someday"})
    code, _, stderr = cli(["backtest", "run", bad])
    assert code == EXIT_ERROR and "[bad_sheet]" in stderr
    assert not (dest / "runs").exists()


def test_an_unexpected_error_is_run_failed_and_a_failed_run_leaves_no_old_files(run_copy, folder):
    raises = edit_sheet(
        folder, "raises.yaml", signal={"model": {"name": "cli_raises", "version": "1", "params": {}}}
    )
    code, stdout, stderr = cli(["backtest", "run", raises, "--out", run_copy, "--no-lookahead"])
    assert code == EXIT_ERROR and stdout == ""
    first, rest = stderr.split("\n", 1)
    assert first.startswith("quant-lab: [run_failed] RuntimeError: boom in <path>")
    err = assert_clean_json(rest, folder, run_copy)
    assert err["code"] == "run_failed" and "/home/" not in stderr
    assert sorted(p.name for p in run_copy.iterdir()) == ["status.json"]  # the completed run's files are gone
    code, stdout, stderr = cli(["backtest", "status", run_copy])
    assert code == EXIT_OK and json.loads(stdout)["state"] == "failed"
    code, stdout, stderr = cli(["backtest", "journal", "check", run_copy])
    assert code == EXIT_ERROR and stderr.startswith("quant-lab: [run_not_completed]")


def test_journal_check_refuses_a_running_run(run_copy):
    write_status(run_copy, "running", "decisions", 1, 9)
    code, _, stderr = cli(["backtest", "journal", "check", run_copy])
    assert code == EXIT_ERROR and stderr.startswith("quant-lab: [run_not_completed]")


def test_out_on_a_file_is_a_coded_error(folder, tmp_path):
    f = tmp_path / "file"
    f.write_text("x", encoding="utf-8")
    code, stdout, stderr = cli(["backtest", "run", folder / "strategy.yaml", "--out", f, "--no-lookahead"])
    assert code == EXIT_ERROR and stdout == ""
    assert stderr.startswith("quant-lab: [bad_out_dir]")
    assert json.loads(stderr.split("\n", 1)[1])["code"] == "bad_out_dir"
    assert f.read_text(encoding="utf-8") == "x"


def test_an_error_before_the_run_writes_a_failed_status_in_the_out_dir(run_copy, folder, tmp_path):
    """Missing data (an error before the run starts): the known out dir gets a ``failed`` status and loses the
    earlier run's files; the JSON error names no absolute path."""
    dest = tmp_path / "nodata"
    shutil.copytree(folder, dest, ignore=shutil.ignore_patterns("runs", "data"))
    code, stdout, stderr = cli(["backtest", "run", dest / "strategy.yaml", "--out", run_copy])
    assert code == EXIT_ERROR and stdout == ""
    first, rest = stderr.split("\n", 1)
    assert first.startswith("quant-lab: [")
    err = assert_clean_json(rest, dest, run_copy, tmp_path)
    st = read_status(run_copy)
    assert st["state"] == "failed" and st["error"].startswith(f"[{err['code']}]")
    assert sorted(p.name for p in run_copy.iterdir()) == ["status.json"]
    assert str(tmp_path) not in (run_copy / "status.json").read_text(encoding="utf-8")


@pytest.mark.parametrize("how", ["model_raises", "sheet_typo"])
def test_a_run_into_the_sheet_folder_never_deletes_the_input_sheet(folder, tmp_path, monkeypatch, how):
    dest = tmp_path / "proj"
    shutil.copytree(folder, dest, ignore=shutil.ignore_patterns("runs"))
    body = yaml.safe_load((dest / "strategy.yaml").read_text(encoding="utf-8"))
    if how == "model_raises":
        body["signal"] = {"model": {"name": "cli_raises", "version": "1", "params": {}}}
    else:
        body["scheduel"] = body.pop("schedule")
    text = yaml.safe_dump(body, sort_keys=False)
    (dest / "sheet.yaml").write_text(text, encoding="utf-8")
    monkeypatch.chdir(dest)
    code, stdout, stderr = cli(["backtest", "run", "sheet.yaml", "--out", ".", "--no-lookahead"])
    assert code == EXIT_ERROR and stdout == "" and stderr.startswith("quant-lab: [bad_out_dir]")
    assert (dest / "sheet.yaml").read_text(encoding="utf-8") == text
    assert not (dest / "status.json").exists()


def test_a_rerun_from_the_run_dirs_own_sheet_into_it_is_refused(run_copy):
    before = {p.name: p.read_bytes() for p in run_copy.iterdir()}
    code, _, stderr = cli(["backtest", "run", run_copy / "sheet.yaml", "--out", run_copy, "--no-lookahead"])
    assert code == EXIT_ERROR and stderr.startswith("quant-lab: [bad_out_dir]")
    assert {p.name: p.read_bytes() for p in run_copy.iterdir()} == before


def test_a_model_error_naming_a_path_leaves_no_path_on_stderr(folder, tmp_path):
    coded = edit_sheet(
        folder, "coded.yaml", signal={"model": {"name": "cli_raises_coded", "version": "1", "params": {}}}
    )
    code, stdout, stderr = cli(["backtest", "run", coded, "--out", tmp_path / "c", "--no-lookahead"])
    assert code == EXIT_ERROR and stdout == ""
    assert stderr.startswith("quant-lab: [model_refused] cannot read <path>")
    assert "/home/" not in stderr and str(tmp_path) not in stderr
    assert json.loads(stderr.split("\n", 1)[1])["code"] == "model_refused"


# --- status -------------------------------------------------------------------------------------------------


def test_backtest_status(ran, folder):
    out = ran[3]
    code, stdout, stderr = cli(["backtest", "status", out, "--json"])
    assert code == EXIT_OK, stderr
    body = assert_clean_json(stdout, folder, out)
    assert body["state"] == "completed" and body["phase"] == "done"
    assert body["schema"] == "quant-lab/backtest-status/v1"


def test_backtest_status_missing_dir_is_a_coded_error(tmp_path):
    code, stdout, stderr = cli(["backtest", "status", tmp_path / "nowhere"])
    assert code == EXIT_ERROR and stdout == ""
    assert stderr.startswith("quant-lab: [bad_status]")
    assert json.loads(stderr.split("\n", 1)[1])["code"] == "bad_status"


# --- journal check ------------------------------------------------------------------------------------------


def test_journal_check_ok_and_tampered(run_copy, folder):
    code, stdout, stderr = cli(["backtest", "journal", "check", run_copy, "--json"])
    assert code == EXIT_OK, stderr
    body = assert_clean_json(stdout, folder, run_copy)
    assert body["ok"] and body["with_data"] is False and body["failed"] == []
    path = run_copy / "journal.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    line = json.loads(lines[1])
    line["hash"] = ("0" if line["hash"][0] != "0" else "1") + line["hash"][1:]  # one byte of a hash
    lines[1] = json.dumps(line, sort_keys=True, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    code, stdout, stderr = cli(["backtest", "journal", "check", run_copy])
    assert code == EXIT_ERROR and "[journal_check_failed]" in stderr
    body = assert_clean_json(stdout, folder, run_copy)
    assert not body["ok"] and body["failed"]


def test_journal_check_truncated_journal_fails(run_copy, folder):
    path = run_copy / "journal.jsonl"
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text[: len(text) - len(text.splitlines()[-1]) // 2 - 1], encoding="utf-8"
    )  # last line cut
    code, stdout, stderr = cli(["backtest", "journal", "check", run_copy])
    assert code == EXIT_ERROR and "[journal_check_failed]" in stderr
    body = assert_clean_json(stdout, folder, run_copy)
    assert body["ok"] is False and body["failed"] == ["readable"]


def test_journal_check_with_data(ran, folder):
    out = ran[3]
    argv = ["backtest", "journal", "check", out, "--with-data", "--sheet"]
    code, stdout, stderr = cli([*argv, folder / "strategy.yaml"])
    assert code == EXIT_OK, stderr
    body = assert_clean_json(stdout, folder, out)
    assert body["ok"] and body["with_data"] is True
    assert {"growths_rederived", "fills_rederived", "max_known_at_le_decision"} <= set(body["checks"])
    changed = edit_sheet(
        folder, "changed.yaml", portfolio={"quantile": {"n": 3, "long": "top", "short": "bottom"}}
    )
    code, stdout, stderr = cli([*argv, changed])
    assert code == EXIT_ERROR and "[sheet_mismatch]" in stderr


def test_journal_check_sheet_needs_with_data(ran, folder):
    code, _, stderr = cli(["backtest", "journal", "check", ran[3], "--sheet", folder / "strategy.yaml"])
    assert code == EXIT_ERROR and "[usage]" in stderr
