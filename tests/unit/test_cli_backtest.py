"""The ``quant-lab backtest`` commands (``run`` with ``--ledger`` and ``--workers``, ``status``, ``journal check``,
``validate``, ``explain``) and ``schema strategy``: their JSON and exit codes (3 when the data cannot answer).

They run on a shortened copy of the price momentum example: its data from 2017-09 on (the momentum look-back
still fills before the first decision) and a period of 2018-05-01 to 2018-07-15, which holds the correction and
the delisting. The full example is run by ``tests/golden/test_price_example.py``; ``validate`` and ``explain`` read the full price
example and the text example.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import re
import shutil
from datetime import timedelta
from pathlib import Path

import jsonschema
import pytest
import yaml
from pydantic import BaseModel

from examples_util import materialise
from quant_lab.backtest import (
    RUN_FILES,
    ModelInfo,
    Prediction,
    SearchLedger,
    load_sheet,
    model,
    search_counts,
)
from quant_lab.backtest.jobs import read_status, scrub_paths, write_status
from quant_lab.cli import EXIT_DEGRADED, EXIT_ERROR, EXIT_OK, main
from quant_lab.pit.view import PointInTimeView

SHEET_ID = "price-momentum"
DATA_FROM = "2017-09-01"  # close, dividend and split rows before this are dropped; members and rate are kept
PERIOD = {"start": "2018-05-01", "end": "2018-07-15", "as_of": "2018-07-16T23:00:00Z"}
CLI_NULL_DRAWS = 20  # the minimum: the shipped example's 200 draws stay in its golden test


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
    """The shortened example: generated data cut before ``DATA_FROM`` and ``strategy.yaml`` on ``PERIOD``, with
    ``CLI_NULL_DRAWS`` null draws (the command line's paths, not the example's 200 draws, are tested here)."""
    dest = materialise("price_momentum", tmp_path_factory.mktemp("cli_price"))
    path = dest / "data" / "series.csv"
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    keep = [rows[0]] + [r for r in rows[1:] if r[0] in ("members", "rate") or r[2] >= DATA_FROM]
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(keep)
    body = yaml.safe_load((dest / "strategy.yaml").read_text(encoding="utf-8"))
    evaluation = {**body["evaluation"], "nulls": {**body["evaluation"]["nulls"], "draws": CLI_NULL_DRAWS}}
    edit_sheet(dest, "strategy.yaml", period=PERIOD, evaluation=evaluation)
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


@pytest.mark.slow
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


@pytest.mark.slow
def test_backtest_run_no_lookahead(folder, tmp_path):
    code, stdout, stderr = cli(
        ["backtest", "run", folder / "strategy.yaml", "--out", tmp_path / "r", "--no-lookahead"]
    )
    assert code == EXIT_OK, stderr
    body = assert_clean_json(stdout, folder, tmp_path)
    assert body["lookahead"] == "not_run"
    result = json.loads((tmp_path / "r" / "result.json").read_text(encoding="utf-8"))
    assert result["lookahead_test"]["status"] == "not_run"


@pytest.mark.slow
def test_backtest_run_default_out_is_next_to_the_sheet(folder, tmp_path):
    dest = tmp_path / "ex"
    shutil.copytree(folder, dest, ignore=shutil.ignore_patterns("runs"))
    code, stdout, stderr = cli(["backtest", "run", dest / "strategy.yaml", "--no-lookahead"])
    assert code == EXIT_OK, stderr
    body = assert_clean_json(stdout, dest)
    assert body["run_dir"] == f"runs/backtest/{SHEET_ID}"
    assert (dest / "runs" / "backtest" / SHEET_ID / "result.json").is_file()


@pytest.mark.docs
@pytest.mark.slow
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
    # rule 4 of the daily review of 2026-12-24: the answer says the model read ahead, before any figure
    c = body["conclusion"]
    assert c["status"] == "cannot_answer"
    assert c["gain"].startswith("The look-ahead test failed: the model read data from after its decisions")
    assert c["text"].startswith("Cannot answer: the model read data from after its decisions")
    stored = json.loads((out / "result.json").read_text(encoding="utf-8"))["conclusion"]
    assert stored["case"] == "lookahead_failed" and stored["gain"]["gains"] is None


@pytest.mark.slow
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
    assert body["conclusion"]["status"] == "cannot_answer" and "journal" in body["conclusion"]["text"]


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


@pytest.mark.slow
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
    left = sorted(p.name for p in run_copy.iterdir())
    assert left == ["nulls", "status.json"]  # the completed run's files are gone; its null checkpoints stay
    code, stdout, stderr = cli(["backtest", "status", run_copy])
    assert code == EXIT_ERROR and json.loads(stdout)["state"] == "failed"  # a failed run exits 1
    code, stdout, stderr = cli(["backtest", "journal", "check", run_copy])
    assert code == EXIT_ERROR and stderr.startswith("quant-lab: [run_not_completed]")


@pytest.mark.slow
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
    assert sorted(p.name for p in run_copy.iterdir()) == ["nulls", "status.json"]  # null checkpoints stay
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


def _files(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_a_rerun_from_the_run_dirs_own_sheet_into_it_is_refused(run_copy):
    before = _files(run_copy)
    code, _, stderr = cli(["backtest", "run", run_copy / "sheet.yaml", "--out", run_copy, "--no-lookahead"])
    assert code == EXIT_ERROR and stderr.startswith("quant-lab: [bad_out_dir]")
    assert _files(run_copy) == before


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


def test_a_killed_run_reads_as_interrupted(tmp_path):
    """A ``running`` status whose run lock nobody holds (the process was killed) reads as failed."""
    pytest.importorskip("fcntl")
    from quant_lab.backtest import write_status
    from quant_lab.backtest.jobs import run_lock

    d = tmp_path / "run"
    d.mkdir()
    write_status(d, "running", "nulls", 7, 20)
    (d / ".run.lock").write_text("")  # left by the killed process, its flock gone with it
    code, stdout, _ = cli(["backtest", "status", d])
    body = json.loads(stdout)
    assert code == EXIT_ERROR and body["state"] == "failed" and body["written_state"] == "running"
    assert body["error"].startswith("interrupted") and body["phase"] == "nulls" and body["done"] == 7
    with run_lock(d):  # a live run holds the lock: running stays running
        write_status(d, "running", "nulls", 8, 20)
        code, stdout, _ = cli(["backtest", "status", d])
        body = json.loads(stdout)
    assert code == EXIT_OK and body["state"] == "running" and "written_state" not in body


@pytest.mark.parametrize(
    ("state", "phase", "error", "code"),
    [("completed", "done", None, EXIT_OK), ("failed", "decisions", "X: y", EXIT_ERROR)],
)
def test_status_exit_code_follows_the_observed_state(tmp_path, state, phase, error, code):
    """``backtest status`` exits 1 on a failed run (its status JSON still on stdout), 0 otherwise."""
    from quant_lab.backtest import write_status

    write_status(tmp_path, state, phase, 1, 1, error)
    got, stdout, stderr = cli(["backtest", "status", tmp_path])
    body = json.loads(stdout)
    assert got == code and body["state"] == state and stderr == ""
    assert body["error"] == error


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


# --- run --ledger --------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_cli_ledger_off_exits_3(folder, tmp_path):
    code, stdout, stderr = cli(["backtest", "run", folder / "strategy.yaml", "--out", tmp_path / "r",
                                "--no-lookahead", "--ledger", "off"])  # fmt: skip
    assert code == EXIT_DEGRADED, stderr
    assert "quant-lab: [not_recorded] " in stderr and "[degraded_data]" not in stderr
    assert json.loads(stdout)["degraded_reasons"] == ["not_recorded"]


@pytest.mark.slow
def test_degraded_ok_turns_not_recorded_into_a_warning(folder, tmp_path):
    code, _, stderr = cli(["backtest", "run", folder / "strategy.yaml", "--out", tmp_path / "r", "--no-lookahead",
                           "--ledger", "off", "--degraded-ok"])  # fmt: skip
    assert code == EXIT_OK, stderr
    assert "quant-lab: warning [not_recorded] " in stderr


@pytest.mark.slow
def test_run_ledger_off_records_nothing(folder, tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    monkeypatch.setenv("QUANT_LAB_LEDGER", str(shared))
    code, stdout, stderr = cli(
        [
            "backtest",
            "run",
            folder / "strategy.yaml",
            "--out",
            tmp_path / "r",
            "--no-lookahead",
            "--ledger",
            "off",
        ]
    )
    assert code == EXIT_DEGRADED, stderr  # an unrecorded run is never attainable
    body = assert_clean_json(stdout, folder, tmp_path)
    assert "not_recorded" in body["disclosures"]
    assert body["ledger"] == {
        "dir": "off",
        "recorded": False,
        "run_id": None,
        "route": None,
        "prefix_hash": None,
    }
    result = json.loads((tmp_path / "r" / "result.json").read_text(encoding="utf-8"))
    assert "not_recorded" in {d["code"] for d in result["disclosures"]}
    assert SearchLedger(shared).entries() == []


@pytest.mark.slow
def test_run_records_in_the_given_ledger(folder, tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    monkeypatch.setenv("QUANT_LAB_LEDGER", str(shared))
    own = tmp_path / "L"
    code, stdout, stderr = cli(
        [
            "backtest",
            "run",
            folder / "strategy.yaml",
            "--out",
            tmp_path / "r",
            "--no-lookahead",
            "--ledger",
            own,
        ]
    )
    assert code == EXIT_OK, stderr
    body = assert_clean_json(stdout, folder, tmp_path)
    entries = SearchLedger(own).entries()
    assert search_counts(entries, load_sheet(folder / "strategy.yaml")).ledger_runs == 1
    assert body["ledger"]["recorded"] and body["ledger"]["prefix_hash"] == entries[-1].hash
    assert body["ledger"]["dir"] == "L"  # outside the sheet folder: its name only
    assert "ledger_not_default" in body["disclosures"] and "not_recorded" not in body["disclosures"]
    assert SearchLedger(shared).entries() == []


@pytest.mark.slow
def test_run_default_ledger_is_the_shared_one(folder, tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    monkeypatch.setenv("QUANT_LAB_LEDGER", str(shared))
    code, stdout, stderr = cli(
        ["backtest", "run", folder / "strategy.yaml", "--out", tmp_path / "r", "--no-lookahead"]
    )
    assert code == EXIT_OK, stderr
    body = assert_clean_json(stdout, folder, tmp_path)
    assert body["ledger"]["dir"] == "environment" and body["ledger"]["recorded"]
    assert body["ledger"]["route"] == "environment" and body["ledger"]["run_id"] != body["run_id"]
    assert body["ledger"]["run_id"] == SearchLedger(shared).entries()[0].run_id
    assert len([e for e in SearchLedger(shared).entries() if e.kind == "start"]) == 1


# --- schema strategy -----------------------------------------------------------------------------------------

STRATEGY_NAMES = {"quant-lab/strategy/v1", "quant-lab/backtest-result/v1", "quant-lab/journal/v1"}


def _descriptions(node) -> int:
    if isinstance(node, dict):
        return int(isinstance(node.get("description"), str)) + sum(_descriptions(v) for v in node.values())
    if isinstance(node, list):
        return sum(_descriptions(v) for v in node)
    return 0


def test_schema_strategy_prints_the_three_valid_schemas():
    code, stdout, stderr = cli(["schema", "strategy"])
    assert code == EXIT_OK and stderr == ""
    body = json.loads(
        stdout
    )  # "#/$defs/..." references look like paths to scrub_paths: check the roots instead
    assert str(Path.home()) not in stdout and str(Path(__file__).resolve().parents[2]) not in stdout
    assert set(body) == STRATEGY_NAMES
    for name, schema in body.items():
        assert schema["$id"] == name
        jsonschema.Draft202012Validator.check_schema(schema)
    sheet = body["quant-lab/strategy/v1"]
    assert _descriptions(sheet) >= 20 and "examples" in json.dumps(sheet)


def test_bare_schema_prints_every_schema():
    code, stdout, _ = cli(["schema"])
    assert code == EXIT_OK
    body = json.loads(stdout)
    assert set(body) == STRATEGY_NAMES | {"quant-lab/study/v1", "quant-lab/prereg/v1", "quant-lab/result/v1"}


def test_a_sheet_validates_against_its_schema(price_example):
    _, stdout, _ = cli(["schema", "strategy"])
    schema = json.loads(stdout)["quant-lab/strategy/v1"]
    sheet = yaml.safe_load((price_example / "strategy.yaml").read_text(encoding="utf-8"))
    jsonschema.validate(sheet, schema)


# --- validate and explain ------------------------------------------------------------------------------------

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "expected"


@pytest.fixture(scope="module")
def price_example(tmp_path_factory) -> Path:
    return materialise("price_momentum", tmp_path_factory.mktemp("cli_price_full"))


@pytest.fixture(scope="module")
def text_example(tmp_path_factory) -> Path:
    return materialise("text_novelty", tmp_path_factory.mktemp("cli_text"))


def test_validate_prints_the_validation_and_exits_0_without_errors(price_example):
    code, stdout, stderr = cli(
        ["backtest", "validate", price_example / "strategy.yaml", "--ledger", "off", "--json"]
    )
    assert code == EXIT_OK and stderr == ""
    body = assert_clean_json(stdout, price_example)
    assert body == json.loads((GOLDEN / "validate_price_example.json").read_text(encoding="utf-8"))
    assert body["ok"] and not body["errors"] and body["checked_catalog"]
    assert body["questions"] == []  # the example writes out the defaults that close them


def test_validate_the_text_example(text_example):
    code, stdout, stderr = cli(["backtest", "validate", text_example / "strategy.yaml"])
    assert code == EXIT_OK, stderr
    body = assert_clean_json(stdout, text_example)
    assert body["ok"] and body["checked_catalog"] and body["questions"]
    q = body["questions"][0]
    assert set(q) == {"id", "field", "question", "why", "options", "default", "default_consequence"}
    assert all(set(o) == {"value", "consequence"} for o in q["options"])
    assert set(body) == {
        "ok",
        "confirmatory",
        "checked_catalog",
        "checked",
        "errors",
        "warnings",
        "questions",
        "can_conclude",
    }


@pytest.mark.slow
def test_validate_cli_ledger_off(price_example, tmp_path, monkeypatch):
    sheet = price_example / "strategy.yaml"
    code, stdout, stderr = cli(["backtest", "validate", sheet, "--ledger", "off", "--json"])
    assert code == EXIT_OK, stderr
    cc = json.loads(stdout)["can_conclude"]
    assert cc["tries"] == 1 and cc["tries_source"] == "no_ledger"
    led = tmp_path / "led"
    for seed in (101, 102):
        SearchLedger(led).start(load_sheet(sheet).model_copy(update={"seed": seed}), data_fingerprint="fp",
                                model_code_version={})  # fmt: skip
    monkeypatch.setenv("QUANT_LAB_LEDGER", str(led))
    cc = json.loads(cli(["backtest", "validate", sheet])[1])[
        "can_conclude"
    ]  # the default reads the environment
    assert cc["tries"] == 3 and cc["tries_source"] == "ledger"
    cc = json.loads(cli(["backtest", "validate", sheet, "--ledger", tmp_path / "other"])[1])["can_conclude"]
    assert cc["tries"] == 1 and cc["tries_source"] == "ledger"


def test_validate_with_errors_prints_the_json_then_exits_1(price_example):
    bad = edit_sheet(
        price_example, "bad_model.yaml", signal={"model": {"name": "no_such_model", "version": "1"}}
    )
    code, stdout, stderr = cli(["backtest", "validate", bad])
    assert code == EXIT_ERROR
    body = assert_clean_json(stdout, price_example)
    assert not body["ok"] and "unknown_model" in {e["code"] for e in body["errors"]}
    assert all(set(e) == {"path", "code", "message", "fix"} for e in body["errors"])
    first, rest = stderr.split("\n", 1)
    assert first.startswith("quant-lab: [sheet_invalid]") and "unknown_model" in first
    assert assert_clean_json(rest, price_example)["code"] == "sheet_invalid"


def test_validate_an_unparseable_sheet_lists_its_problems(price_example):
    bad = edit_sheet(price_example, "bad_schedule.yaml", schedule={"weekly": "someday"}, typo_block={})
    code, stdout, stderr = cli(["backtest", "validate", bad])
    assert code == EXIT_ERROR and "[sheet_invalid]" in stderr
    body = assert_clean_json(stdout, price_example)
    assert not body["ok"] and body["errors"] and not body["checked_catalog"]


@pytest.mark.slow
def test_validate_confirmatory_adds_the_confirmatory_errors(price_example):
    code, stdout, stderr = cli(["backtest", "validate", price_example / "strategy.yaml", "--confirmatory"])
    assert code == EXIT_OK, stderr  # the example has a hypothesis, a cash rate, costs and null draws
    assert json.loads(stdout)["confirmatory"]
    body = yaml.safe_load((price_example / "strategy.yaml").read_text(encoding="utf-8"))
    del body["hypothesis"]
    path = price_example / "no_hypothesis.yaml"
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    code, stdout, stderr = cli(["backtest", "validate", path, "--confirmatory"])
    assert code == EXIT_ERROR and "[sheet_invalid]" in stderr
    body = assert_clean_json(stdout, price_example)
    assert body["confirmatory"] and "hypothesis_required" in {e["code"] for e in body["errors"]}


def test_validate_a_missing_sheet_is_a_coded_error(tmp_path):
    code, stdout, stderr = cli(["backtest", "validate", tmp_path / "nope.yaml"])
    assert code == EXIT_ERROR and "[sheet_invalid]" in stderr
    assert str(tmp_path) not in stdout + stderr and scrub_paths(stderr) == stderr


def test_explain_prints_the_explanation_as_json(price_example):
    code, stdout, stderr = cli(["backtest", "explain", price_example / "strategy.yaml", "--json"])
    assert code == EXIT_OK and stderr == ""
    body = assert_clean_json(stdout, price_example)
    assert set(body) == {"sheet", "text", "sections", "defaults_applied", "hypothesis_sentence"}
    assert body["text"] == (GOLDEN / "explain_price.txt").read_text(encoding="utf-8")
    assert body["sheet"] == {"id": SHEET_ID, "sheet_hash": body["sheet"]["sheet_hash"]}
    assert len(body["sheet"]["sheet_hash"]) == 64
    assert all(set(s) == {"block", "sentences"} for s in body["sections"])


def test_explain_text_prints_the_golden_text(price_example):
    code, stdout, stderr = cli(["backtest", "explain", price_example / "strategy.yaml", "--text"])
    assert code == EXIT_OK and stderr == ""
    assert stdout == (GOLDEN / "explain_price.txt").read_text(encoding="utf-8")


@pytest.mark.slow
def test_explain_with_data_states_the_mean_cash_rate(price_example):
    sheet = price_example / "strategy.yaml"
    code, stdout, stderr = cli(["backtest", "explain", sheet, "--text", "--with-data"])
    assert code == EXIT_OK, stderr
    golden = (GOLDEN / "explain_price.txt").read_text(encoding="utf-8").splitlines()
    got = stdout.splitlines()
    (changed,) = [i for i, (a, b) in enumerate(zip(golden, got, strict=True)) if a != b]
    assert "not read" in golden[changed] and re.search(
        r"Cash earns \d+\.\d\d % a year on average", got[changed]
    )
    v = json.loads(cli(["backtest", "validate", sheet])[1])
    assert v["checked"]["cash_rate"][0].upper() + v["checked"]["cash_rate"][1:] + "." == got[changed]


def test_explain_the_text_example(text_example):
    code, stdout, stderr = cli(["backtest", "explain", text_example / "strategy.yaml"])
    assert code == EXIT_OK, stderr
    body = assert_clean_json(stdout, text_example)
    assert body["sheet"]["id"] == "text-novelty" and body["text"].endswith("\n")


def test_explain_a_bad_sheet_exits_1_with_its_problems(price_example):
    bad = edit_sheet(price_example, "bad_explain.yaml", schedule={"weekly": "someday"})
    code, stdout, stderr = cli(["backtest", "explain", bad])
    assert code == EXIT_ERROR and stdout == ""
    first, rest = stderr.split("\n", 1)
    assert first.startswith("quant-lab: [bad_sheet]")
    assert assert_clean_json(rest, price_example)["problems"]


# --- workers and exit code 3 --------------------------------------------------------------------------------


def _spy_run_backtest(monkeypatch) -> list:
    """Wrap ``cli.run_backtest`` to record the ``RunOptions`` each run gets."""
    import quant_lab.cli as cli_mod

    seen: list = []
    real = cli_mod.run_backtest

    def spy(sheet, catalog, *, options=None, **kw):
        seen.append(options)
        return real(sheet, catalog, options=options, **kw)

    monkeypatch.setattr(cli_mod, "run_backtest", spy)
    return seen


@pytest.mark.slow
@pytest.mark.parametrize(("cpus", "expected"), [(2, 2), (16, 4), (None, 1)])
def test_run_workers_default_is_min_of_4_and_the_cpu_count(folder, tmp_path, monkeypatch, cpus, expected):
    seen = _spy_run_backtest(monkeypatch)
    monkeypatch.setattr("os.cpu_count", lambda: cpus)
    sheet = folder / "strategy.yaml"
    code, stdout, stderr = cli(["backtest", "run", sheet, "--out", tmp_path / "r", "--no-lookahead"])
    assert code == EXIT_OK, stderr
    assert [o.workers for o in seen] == [expected]
    assert json.loads(stdout)["workers"] == expected


@pytest.mark.slow
def test_run_workers_is_passed_to_the_run_options(folder, tmp_path, monkeypatch):
    seen = _spy_run_backtest(monkeypatch)
    sheet = folder / "strategy.yaml"
    argv = [
        "backtest",
        "run",
        sheet,
        "--out",
        tmp_path / "r",
        "--no-lookahead",
        "--workers",
        "3",
    ]
    code, _, stderr = cli(argv)
    assert code == EXIT_OK, stderr
    assert [o.workers for o in seen] == [3]


@pytest.mark.parametrize("bad", ["0", "-1", "two"])
def test_run_workers_below_1_is_a_usage_error(folder, tmp_path, bad):
    out = tmp_path / "r"
    code, stdout, stderr = cli(["backtest", "run", folder / "strategy.yaml", "--out", out, "--workers", bad])
    assert code == EXIT_ERROR and stdout == ""
    assert "[usage]" in stderr and "--workers" in stderr
    assert not out.exists()


def test_not_enough_data_exits_3_after_writing(folder, tmp_path):
    """A hypothesis on the shortened period: eleven weekly decisions, fewer than the twenty inference needs."""
    short = edit_sheet(folder, "short.yaml", hypothesis={"quantity": "signal_link", "direction": "greater"})
    out = tmp_path / "short"
    code, stdout, stderr = cli(["backtest", "run", short, "--out", out, "--no-lookahead", "--ledger", "off"])
    assert code == EXIT_DEGRADED, stderr
    body = assert_clean_json(stdout, folder, tmp_path)
    assert body["not_enough_data"] == ["too_few_observations"] and body["state"] == "completed"
    assert {p.name for p in out.iterdir()} >= set(RUN_FILES)
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["decision"]["not_enough_data"] == ["too_few_observations"]
    assert result["label"] == "exploratory"
    assert stderr.startswith("quant-lab: [degraded_data] ")
    assert "too_few_observations" in stderr
    assert scrub_paths(stderr) == stderr


def test_a_run_without_hypothesis_is_not_degraded(ran):
    code, stdout, stderr, _ = ran
    assert code == EXIT_OK and "degraded_data" not in stderr
    assert json.loads(stdout)["not_enough_data"] == []


def test_a_failed_lookahead_outranks_not_enough_data(folder, tmp_path):
    peek = edit_sheet(
        folder,
        "peek_short.yaml",
        signal={"model": {"name": "cli_peek", "version": "1", "params": {}}},
        hypothesis={"quantity": "signal_link", "direction": "greater"},
    )
    code, _, stderr = cli(["backtest", "run", peek, "--out", tmp_path / "p", "--ledger", "off"])
    assert code == EXIT_ERROR and "[lookahead_failed]" in stderr


def test_validate_accepts_json(price_example):
    code, stdout, stderr = cli(["backtest", "validate", price_example / "strategy.yaml", "--json"])
    assert code == EXIT_OK, stderr
    assert "questions" in json.loads(stdout)


# --- dryrun -------------------------------------------------------------------------------------------------


@pytest.fixture
def small_dryrun(monkeypatch):
    """The dry run's own null draws cut to 20 (the CLI takes the default criteria otherwise)."""
    from quant_lab.backtest import dryrun

    monkeypatch.setattr(dryrun, "DRYRUN_NULL_DRAWS", 20)


@pytest.mark.slow
def test_dryrun_writes_and_exits_0(folder, tmp_path, small_dryrun):
    out = tmp_path / "dry"
    code, stdout, stderr = cli(["backtest", "dryrun", folder / "strategy.yaml", "--out", out, "--workers", "1",
                                "--json"])  # fmt: skip
    assert code == EXIT_OK, stderr
    body = assert_clean_json(stdout, folder, tmp_path)
    assert (out / "dryrun.json").exists() and (out / "run" / "result.json").exists()
    on_disk = json.loads((out / "dryrun.json").read_text(encoding="utf-8"))
    assert body["verdict"] == on_disk["verdict"] == "clean" and body["failing"] == []
    assert body["dir"] == _shown_rel(out, folder) and body["workers"] == 1
    assert body["legs"] == {k: v["status"] for k, v in on_disk["legs"].items()}
    assert body["ledger"]["recorded"] is True and body["not_enough_data"] == []


def _shown_rel(out: Path, base: Path) -> str:
    try:
        return out.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return out.name


@pytest.mark.slow
def test_dryrun_default_out_is_next_to_the_sheet(folder, tmp_path, small_dryrun):
    dest = tmp_path / "copy"
    shutil.copytree(folder, dest)
    code, stdout, stderr = cli(["backtest", "dryrun", dest / "strategy.yaml", "--workers", "1"])
    assert code == EXIT_OK, stderr
    sheet_id = yaml.safe_load((dest / "strategy.yaml").read_text(encoding="utf-8"))["id"]
    assert (dest / "runs" / "dryrun" / sheet_id / "dryrun.json").exists()
    assert json.loads(stdout)["dir"] == f"runs/dryrun/{sheet_id}"


@pytest.mark.slow
def test_dryrun_suspect_exits_1_after_writing(folder, tmp_path, small_dryrun):
    """A model that peeks 30 days ahead: the dry run's look-ahead leg fails, the verdict is suspect."""
    peek = edit_sheet(
        folder, "peek_dry.yaml", signal={"model": {"name": "cli_peek", "version": "1", "params": {}}}
    )
    out = tmp_path / "dry"
    code, stdout, stderr = cli(["backtest", "dryrun", peek, "--out", out, "--workers", "1"])
    assert code == EXIT_ERROR
    assert "[dryrun_suspect]" in stderr and "lookahead: failed" in stderr and scrub_paths(stderr) == stderr
    assert json.loads((out / "dryrun.json").read_text(encoding="utf-8"))["verdict"] == "suspect"
    assert assert_clean_json(stdout, folder, tmp_path)["verdict"] == "suspect"


@pytest.mark.slow
def test_dryrun_on_data_that_cannot_answer_exits_3(folder, tmp_path, small_dryrun):
    short = edit_sheet(
        folder, "short_dry.yaml", hypothesis={"quantity": "signal_link", "direction": "greater"}
    )
    out = tmp_path / "dry"
    code, stdout, stderr = cli(["backtest", "dryrun", short, "--out", out, "--workers", "1"])
    assert code == EXIT_DEGRADED, stderr
    body = assert_clean_json(stdout, folder, tmp_path)
    assert body["verdict"] == "clean" and body["not_enough_data"] == ["too_few_observations"]
    assert stderr.startswith("quant-lab: [degraded_data] ") and (out / "dryrun.json").exists()


@pytest.mark.parametrize("bad", ["0", "two"])
def test_dryrun_workers_below_1_is_a_usage_error(folder, tmp_path, bad):
    code, stdout, stderr = cli(["backtest", "dryrun", folder / "strategy.yaml", "--out", tmp_path / "d", "--workers",
                                bad])  # fmt: skip
    assert code == EXIT_ERROR and stdout == "" and "[usage]" in stderr


@pytest.mark.parametrize(("arg", "expected"), [("off", False), ("L", "L")])
def test_dryrun_ledger_reaches_the_dry_run(folder, tmp_path, monkeypatch, arg, expected):
    from quant_lab import cli as cli_mod
    from quant_lab.errors import QuantLabError

    seen = {}

    def spy(*a, **k):
        seen.update(k)
        raise QuantLabError("bad_option", "stopped by the test")

    monkeypatch.setattr(cli_mod, "dry_run_sheet", spy)
    ledger = arg if arg == "off" else tmp_path / arg
    code, _, stderr = cli(["backtest", "dryrun", folder / "strategy.yaml", "--out", tmp_path / "d", "--workers", "1",
                           "--ledger", ledger])  # fmt: skip
    assert code == EXIT_ERROR and "stopped by the test" in stderr
    assert seen["ledger"] == (False if expected is False else tmp_path / "L")


# --- bankruptcy ---------------------------------------------------------------------------------------------


def test_cli_bankrupt_exits_3(tmp_path):
    from backtest_world import levered_crash_world

    sheet = levered_crash_world().write(tmp_path / "crash")
    out = tmp_path / "run"
    code, stdout, stderr = cli(["backtest", "run", sheet, "--out", out])
    assert code == EXIT_DEGRADED, stderr
    assert "quant-lab: [bankrupt] " in stderr and "[degraded_data]" not in stderr
    assert scrub_paths(stderr) == stderr
    body = assert_clean_json(stdout, tmp_path)
    assert body["degraded_reasons"] == ["bankrupt"] and body["not_enough_data"] == []
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["decision"]["degraded_reasons"] == ["bankrupt"]


def test_cli_bankrupt_and_too_few_print_both_lines(tmp_path):
    from backtest_world import levered_crash_world

    sheet = levered_crash_world(crash_row=5).write(tmp_path / "crash")
    code, _, stderr = cli(["backtest", "run", sheet, "--out", tmp_path / "run", "--ledger", "off"])
    assert code == EXIT_DEGRADED
    assert "quant-lab: [degraded_data] " in stderr and "quant-lab: [bankrupt] " in stderr


def test_cli_ruin_flag_alone_exits_0(tmp_path):
    from backtest_world import levered_crash_world

    sheet = levered_crash_world(gross=1.0, crash=-0.95, ruin_level=0.9).write(tmp_path / "ruin")
    code, stdout, stderr = cli(["backtest", "run", sheet, "--out", tmp_path / "run"])
    assert code == EXIT_OK, stderr
    assert json.loads(stdout)["degraded_reasons"] == []


def test_degraded_reasons_of_an_older_decision():
    from quant_lab.cli import _degraded_reasons

    assert _degraded_reasons({"not_enough_data": ["too_few_observations"]}) == ["too_few_observations"]
    assert _degraded_reasons({"not_enough_data": [], "degraded_reasons": ["bankrupt"]}) == ["bankrupt"]
    assert _degraded_reasons(None) == []


@pytest.mark.slow
def test_dryrun_bankrupt_exits_3(tmp_path):
    from backtest_world import levered_crash_world

    sheet = levered_crash_world().write(tmp_path / "crash")
    out = tmp_path / "dry"
    code, stdout, stderr = cli(["backtest", "dryrun", sheet, "--out", out, "--workers", "1"])
    assert code == EXIT_DEGRADED, stderr
    body = assert_clean_json(stdout, tmp_path)
    assert body["verdict"] == "clean" and body["degraded_reasons"] == ["bankrupt"]
    assert "quant-lab: [bankrupt] " in stderr and (out / "dryrun.json").exists()


def test_backtest_run_null_estimate_is_opt_in_and_not_written(folder, tmp_path):
    body = yaml.safe_load((folder / "strategy.yaml").read_text(encoding="utf-8"))
    nulls = {k: v for k, v in body["evaluation"]["nulls"].items() if k != "draws"}
    sheet = edit_sheet(folder, "no_draws.yaml", evaluation={**body["evaluation"], "nulls": nulls})
    code, stdout, stderr = cli(["backtest", "run", sheet, "--out", tmp_path / "e", "--no-lookahead",
                                "--null-estimate", "--workers", "2", "--json"])  # fmt: skip
    assert code in (EXIT_OK, EXIT_DEGRADED), stderr
    e = assert_clean_json(stdout, folder, tmp_path)["null_estimate"]
    assert e["status"] == "timed" and e["workers"] == 2 and e["seconds"] > 0.0
    assert e["seconds"] == pytest.approx(e["seconds_per_draw"] * e["draws"] / 2)
    assert "null_estimate" not in (tmp_path / "e" / "result.json").read_text(encoding="utf-8")
    code, stdout, _ = cli(["backtest", "run", sheet, "--out", tmp_path / "f", "--no-lookahead", "--json"])
    assert "null_estimate" not in json.loads(stdout)


# --- the result's blocks, the plain box and --degraded-ok ---------------------------------------------------


def test_result_json_carries_the_evaluation_blocks(ran):
    result = json.loads((ran[3] / "result.json").read_text(encoding="utf-8"))
    for key in ("comparisons", "costs", "exposure", "net_leg"):
        assert key in result, key
    assert "null_estimate" not in json.dumps(result)
    assert set(result["comparisons"]) == {"cash", "equal_weight", "benchmark", "alpha"}
    assert all(v["direction"] == "greater" for v in result["costs"]["net_at"].values())
    assert {"target_mean", "realised"} <= set(result["exposure"])
    assert result["nulls"]["main"]["compared_on"] == "gross" and "p_net" in result["nulls"]["main"]
    assert result["search"]["corrected_p_leg"] == "registered"
    assert {"merged_identical", "min_common"} <= set(result["search"]["trials"])
    assert result["decision"]["analytic_leg"] == "registered" and result["decision"]["degraded_reasons"] == []


def test_plain_box_costs_and_null_text(ran):
    from quant_lab.backtest.costs import costs_text
    from quant_lab.backtest.nulls import NULL_PLAIN_TEXT

    result = json.loads((ran[3] / "result.json").read_text(encoding="utf-8"))
    plain = result["plain"]
    assert plain["costs_text"] == costs_text(result["costs"]) and "break-even cost" in plain["costs_text"]
    assert NULL_PLAIN_TEXT["relabel"] in plain["null_text"]
    assert "compared on gross returns (before costs); net p " in plain["null_text"]
    assert re.search(r"about -?\d+\.\d\d% a year", plain["mde_text"]), plain["mde_text"]
    assert "Sidak" not in plain["confidence"]


def test_summary_prints_both_counts_and_the_break_even(ran):
    body = json.loads(ran[1])
    assert set(body["search"]) == {"recorded", "ledger_variants", "family", "family_variants", "n_eff"}
    assert body["search"]["recorded"] is True
    assert body["search"]["family"] == "price-momentum" and body["search"]["family_variants"] >= 1
    assert isinstance(body["costs"]["break_even_bp"], float) and isinstance(
        body["costs"]["loses_before_costs"], bool
    )


def test_summary_search_tells_the_whole_ledger_from_no_ledger():
    from quant_lab.cli import _search_summary

    assert _search_summary(None) == {"recorded": False, "ledger_variants": None, "family": None,
                                     "family_variants": None, "n_eff": None}  # fmt: skip
    whole = _search_summary({"counts": {"ledger_variants": 3, "family": None, "family_variants": 3},
                             "trials": {"n_eff": 2.5}})  # fmt: skip
    assert whole == {
        "recorded": True,
        "ledger_variants": 3,
        "family": "*",
        "family_variants": 3,
        "n_eff": 2.5,
    }


def test_degraded_ok_exits_0_and_warns(tmp_path):
    from backtest_world import levered_crash_world

    sheet = levered_crash_world().write(tmp_path / "crash")
    out = tmp_path / "run"
    code, stdout, stderr = cli(["backtest", "run", sheet, "--out", out, "--degraded-ok"])
    assert code == EXIT_OK, stderr
    assert "quant-lab: warning [bankrupt] " in stderr and "quant-lab: [bankrupt]" not in stderr
    assert json.loads(stdout)["degraded_reasons"] == ["bankrupt"]
    plain = json.loads((out / "result.json").read_text(encoding="utf-8"))["plain"]
    assert "bankrupt on 2024-" in plain["confidence"] and plain["confidence"].endswith(
        "; the run cannot answer"
    )
    assert plain["confidence"].count("bankrupt") == 1


@pytest.mark.slow
def test_degraded_ok_does_not_hide_a_failed_lookahead(folder, tmp_path):
    peek = edit_sheet(
        folder,
        "peek_ok.yaml",
        signal={"model": {"name": "cli_peek", "version": "1", "params": {}}},
        hypothesis={"quantity": "signal_link", "direction": "greater"},
    )
    code, _, stderr = cli(
        ["backtest", "run", peek, "--out", tmp_path / "p", "--ledger", "off", "--degraded-ok"]
    )
    assert code == EXIT_ERROR and "[lookahead_failed]" in stderr


@pytest.mark.slow
def test_dryrun_degraded_ok(folder, tmp_path, small_dryrun):
    short = edit_sheet(
        folder, "short_ok.yaml", hypothesis={"quantity": "signal_link", "direction": "greater"}
    )
    code, stdout, stderr = cli(["backtest", "dryrun", short, "--out", tmp_path / "dry", "--workers", "1",
                                "--degraded-ok"])  # fmt: skip
    assert code == EXIT_OK, stderr
    assert stderr.startswith("quant-lab: warning [degraded_data] ")
    assert json.loads(stdout)["degraded_reasons"] == ["too_few_observations"]


def test_a_bankrupt_reference_has_its_own_line(capsys):
    from quant_lab import cli

    d = {"degraded_reasons": ["net_leg_reference_bankrupt"], "not_enough_data": []}
    code = cli._report_degraded(d, "the result's decision", {"reference_bankrupt": "2024-01-31"})
    err = capsys.readouterr().err
    assert code == cli.EXIT_DEGRADED
    assert (
        "[reference_bankrupt] the matched reference went bankrupt on 2024-01-31: the net leg cannot judge"
        in err
    )
    assert "[degraded_data]" not in err


def test_degraded_lines_follow_the_reasons_order(capsys):
    import importlib

    from quant_lab import cli

    ev = importlib.import_module("quant_lab.backtest.evaluate")
    assert cli.REFERENCE_BANKRUPT_REASON == ev.REFERENCE_BANKRUPT_REASON
    assert cli.EXPOSURE_CLAMPED_REASON == ev.EXPOSURE_CLAMPED_REASON
    assert cli.NOT_RECORDED_REASON == ev.NOT_RECORDED_REASON
    d = {"degraded_reasons": ["too_few_observations", "bankrupt", "net_leg_reference_bankrupt",
                              "net_leg_exposure_clamped", "not_recorded"],
         "bankrupt": {"session": "2024-02-01", "mode": "stop"}}  # fmt: skip
    cli._report_degraded(
        d, "the result's decision", {"reference_bankrupt": "2024-01-31", "exposure_raw": 12.0}
    )
    lines = capsys.readouterr().err.splitlines()
    tags = [ln.split("]")[0].split("[")[-1] for ln in lines]
    assert tags == ["degraded_data", "bankrupt", "reference_bankrupt", "exposure_clamped", "not_recorded"]
    assert "not_recorded" not in lines[0]
    assert "net_leg_reference_bankrupt" not in lines[0] and "net_leg_exposure_clamped" not in lines[0]
    assert "12" in lines[3]


def test_a_run_whose_matched_book_goes_bankrupt_exits_3(tmp_path):
    """B rises a little, A is flat then falls 80 %: the 3x momentum book holds B only, the matched equal-weight
    book at 3x holds 1.5x of A and goes bankrupt; the run exits 3 with its own line."""
    from datetime import date

    from backtest_world import CrashWorld
    from quant_lab.pit.calendar import TradingCalendar

    days = TradingCalendar("XNYS").sessions_in_range(date(2024, 1, 2), date(2024, 6, 28))
    w = CrashWorld(days, signal={"model": {"name": "momentum", "version": "1", "params": {"lookback": 5, "skip": 0}}},
                   portfolio={"top_k": {"k": 1}, "long_only": True, "gross": 3.0}, schedule={"daily": True},
                   evaluation={"lookahead_check": "off"},
                   hypothesis={"quantity": "excess_return", "direction": "greater"})  # fmt: skip
    w.entities = ("A", "B")
    pa = 100.0
    for i, d in enumerate(days):
        pa *= 0.2 if i == 60 else 1.0
        w.price("A", d, pa)
        w.price("B", d, 100.0 * 1.0005**i)
    sheet = w.write(tmp_path / "w")
    code, _, stderr = cli(["backtest", "run", sheet, "--out", tmp_path / "run", "--ledger", "off"])
    assert code == 3, stderr
    assert "[reference_bankrupt] the matched reference went bankrupt on" in stderr
    result = json.loads((tmp_path / "run" / "result.json").read_text(encoding="utf-8"))
    on = result["net_leg"]["reference_bankrupt"]
    assert f"; the reference went bankrupt on {on}: the net leg cannot judge" in result["plain"]["confidence"]
    assert (
        "cannot answer" in result["plain"]["confidence"] and "net_leg_" not in result["plain"]["confidence"]
    )


def test_degraded_ok_turns_every_line_into_a_warning(capsys):
    from quant_lab import cli

    d = {"degraded_reasons": ["too_few_observations", "bankrupt", "net_leg_reference_bankrupt",
                              "net_leg_exposure_clamped", "not_recorded"],
         "bankrupt": {"session": "2024-02-01", "mode": "stop"}}  # fmt: skip
    code = cli._report_degraded(
        d,
        "the result's decision",
        {"reference_bankrupt": "2024-01-31", "exposure_raw": 12.0},
        degraded_ok=True,
    )
    lines = capsys.readouterr().err.splitlines()
    assert code == cli.EXIT_OK
    assert [ln.split("]")[0] for ln in lines] == [
        f"quant-lab: warning [{c}"
        for c in ("degraded_data", "bankrupt", "reference_bankrupt", "exposure_clamped", "not_recorded")
    ]


# --- show -------------------------------------------------------------------------------------------------------


def test_cli_show(tmp_path):
    from ledger_game import LedgerGame

    g = LedgerGame(tmp_path)
    code, stdout, stderr = cli(["backtest", "show", g.dirs[0], "--ledger", g.ledger])
    assert code == EXIT_OK, stderr
    out = assert_clean_json(stdout, tmp_path)
    assert out["since"]["runs_after"] == 19 and out["since"]["status"] == "runs_after"
    assert (
        out["plain"].split(". ", 1)[1].startswith("Šidák p on today's count")
        and out["decision"]["correction"] == "sidak"
    )
    assert (
        "runs_recorded_after" in {n["code"] for n in out["notices"]}
        and out["run_id"] == g.first.result.run_id
    )
    code, stdout, _ = cli(["backtest", "show", g.dirs[0], "--ledger", "off"])
    assert code == EXIT_OK and json.loads(stdout)["since"]["status"] == "not_checked"


@pytest.mark.slow
def test_cli_show_reads_the_default_ledger(tmp_path, monkeypatch):
    from ledger_game import LedgerGame

    g = LedgerGame(tmp_path, between=1)
    monkeypatch.setenv("QUANT_LAB_LEDGER", str(g.ledger))
    code, stdout, stderr = cli(["backtest", "show", g.dirs[-1]])
    assert code == EXIT_OK, stderr
    assert json.loads(stdout)["since"]["status"] == "current"


def test_cli_show_on_a_failed_dir_exits_1(tmp_path):
    write_status(tmp_path / "f", "failed", "decisions", 0, 1, error="boom")
    code, stdout, stderr = cli(["backtest", "show", tmp_path / "f"])
    assert code == EXIT_ERROR and "[run_not_completed]" in stderr and stdout == ""
    code, _, stderr = cli(["backtest", "show", tmp_path / "missing"])
    assert code == EXIT_ERROR and "[bad_result]" in stderr and str(tmp_path) not in stderr


def test_cli_show_a_7beb545_run_directory(tmp_path):
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    run, led = tmp_path / "run", tmp_path / "ledger"
    shutil.copytree(fixtures / "run_7beb545", run)
    shutil.copytree(fixtures / "ledger_7beb545", led, ignore=shutil.ignore_patterns("README"))
    code, stdout, stderr = cli(["backtest", "show", run, "--ledger", led])
    assert code == EXIT_OK, stderr
    out = assert_clean_json(stdout, tmp_path)
    assert out["since"]["status"] == "current" and out["decision"]["correction"] == "dsr"
    assert "run_matched_by_content" in {n["code"] for n in out["notices"]}


@pytest.mark.parametrize(
    ("model", "params", "hash_null", "note"),
    [
        ("nope", {"x": 1}, False, "hash provisional: model 'nope' version '1' not installed"),
        ("momentum", {"lookback": 0}, True, "[bad_model_params]"),
    ],
)
def test_explain_json_with_a_model_not_installed_or_refused_params(tmp_path, model, params, hash_null, note):
    import json as _json

    from backtest_world import sheet_dict

    d = sheet_dict(signal={"model": {"name": model, "version": "1", "params": params}})
    path = tmp_path / "strategy.yaml"
    path.write_text(_json.dumps(d), encoding="utf-8")
    code, stdout, _ = cli(["backtest", "explain", path, "--json"])
    body = _json.loads(stdout)
    assert code == EXIT_OK
    assert (body["sheet"]["sheet_hash"] is None) == hash_null
    assert body["sheet"]["sheet_hash_note"].startswith(note)


def test_validate_with_errors_lists_them_in_the_stderr_object(price_example):
    bad = edit_sheet(
        price_example, "bad_model2.yaml", signal={"model": {"name": "no_such_model", "version": "1"}}
    )
    _, _, stderr = cli(["backtest", "validate", bad])
    body = assert_clean_json(stderr.split("\n", 1)[1], price_example)
    assert body["problems"] and "unknown_model" in {p["code"] for p in body["problems"]}


def test_cli_show_json(tmp_path):
    from ledger_game import LedgerGame

    g = LedgerGame(tmp_path, between=1)
    code, stdout, stderr = cli(["backtest", "show", g.dirs[0], "--ledger", g.ledger, "--json"])
    assert code == EXIT_OK, stderr
    out = assert_clean_json(stdout, tmp_path)
    assert out["conclusion"]["status"] == g.first.result.conclusion["status"]
    assert out["conclusion_now"]["numbers"]["tries"] == 3  # the run, the noise variant and the last run
    code, stdout, _ = cli(["backtest", "show", g.dirs[0], "--ledger", "off", "--json"])
    assert code == EXIT_OK and json.loads(stdout)["conclusion_now"] is None


@pytest.mark.slow
def test_cli_run_summary_conclusion(ran):
    from quant_lab.backtest import CONCLUSION_STATUSES

    _code, stdout, _stderr, out = ran
    body = json.loads(stdout)
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    c = body["conclusion"]
    assert set(c) == {"label", "status", "gain", "text"}
    assert c["status"] in CONCLUSION_STATUSES and c["label"] == "exploratory"
    assert c["gain"] == result["plain"]["gain_text"] and c["text"] == result["plain"]["conclusion_text"]
    assert c["status"] == result["conclusion"]["status"]
