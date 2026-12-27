"""``quant-lab data freeze``: the JSON it prints and its exit codes."""

from __future__ import annotations

import json
from datetime import date

import pytest

from quant_lab import cli
from quant_lab.connect import load_frozen

GOOD = "Date,Dernier\n2024-01-02,100\n2024-01-03,101.5\n"


def run(argv, capsys):
    code = cli.main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


@pytest.fixture
def mine(tmp_path):
    p = tmp_path / "mine.csv"
    p.write_text(GOOD, encoding="utf-8")
    return p


def test_freeze_a_file(tmp_path, mine, capsys):
    out_dir = tmp_path / "out"
    argv = [
        "data",
        "freeze",
        "--file",
        mine,
        "--out",
        out_dir,
        "--instruments",
        "SPY",
        "--columns",
        "close=Dernier",
    ]
    code, out, err = run([*argv, "--start", "2024-01-03"], capsys)
    body = json.loads(out)
    assert code == 0 and err == ""
    (c,) = body["coverage"]
    assert (c["asked"], c["found"], c["first"], c["sessions"]) == ("SPY", True, "2024-01-03", 1)
    assert body["sha256"] == load_frozen(out_dir).sha256 and body["entities"] == ["SPY"]
    assert str(tmp_path) not in out


def test_exit_3_with_one_missing_and_1_on_a_refusal(tmp_path, mine, capsys):
    text = "date,close,instrument\n2024-01-02,1,AAA\n"
    mine.write_text(text, encoding="utf-8")
    argv = ["data", "freeze", "--file", mine, "--out", tmp_path / "out"]
    code, out, _ = run([*argv, "--instruments", "AAA,ZZZ"], capsys)
    assert code == 3 and [c["found"] for c in json.loads(out)["coverage"]] == [True, False]
    mine.write_text(text.replace("2024-01-02", "02/01/2024"), encoding="utf-8")
    code, out, err = run(argv, capsys)
    assert code == 1 and out == ""
    assert err.startswith("quant-lab: [bad_price_file] mine.csv line 2: date '02/01/2024'")
    assert json.loads(err.split("\n", 1)[1])["code"] == "bad_price_file"


def test_trust_splits(tmp_path, mine, capsys):
    mine.write_text("date,close,split\n2024-01-02,100,\n2024-01-03,100,2\n", encoding="utf-8")
    argv = ["data", "freeze", "--file", mine, "--out", tmp_path / "out", "--instruments", "SPY"]
    code, _, err = run(argv, capsys)
    assert code == 1 and "--trust-splits" in err
    assert run([*argv, "--trust-splits"], capsys)[0] == 0


def test_freeze_from_market_data(tmp_path, capsys, monkeypatch, mine):
    from quant_lab.connect import freeze_file

    calls = []

    def fake(instruments, start, end, out, *, mode, progress):
        calls.append((instruments, start, end, mode))
        progress(1, 1)
        return freeze_file(mine, out, instruments=instruments[0], columns={"close": "Dernier"})

    monkeypatch.setattr(cli, "freeze_market", fake)
    argv = ["data", "freeze", "--out", tmp_path / "out", "--start", "2024-01-02", "--end", "2024-01-03"]
    code, out, err = run([*argv, "--instruments", "SPY, QQQ"], capsys)
    assert code == 0 and json.loads(out)["entities"] == ["SPY"] and "1/1 read" in err
    assert calls == [(["SPY", "QQQ"], date(2024, 1, 2), date(2024, 1, 3), "auto")]
    many = ",".join(f"T{i}" for i in range(120))
    _, _, err = run([*argv, "--instruments", many, "--mode", "live"], capsys)
    assert "[slow_live_read] 50 of 120 instruments fit in the first hour" in err and "120 minutes" in err


@pytest.mark.parametrize(
    ("argv", "says"),
    [
        ([], "--file or --instruments"),
        (["--instruments", "SPY"], "needs --start and --end"),
        (
            ["--instruments", "SPY", "--start", "2024-01-02", "--end", "2024-01-03", "--columns", "close=x"],
            "--file",
        ),
        (
            ["--instruments", "SPY", "--start", "2024-01-02", "--end", "2024-01-03", "--trust-splits"],
            "--file",
        ),
        (["--file", "x.csv", "--mode", "live"], "--mode"),
        (["--file", "x.csv", "--start", "03/04/2024"], "is not a day"),
        (["--file", "x.csv", "--columns", "close"], "name=column"),
    ],
)
def test_usage(tmp_path, capsys, argv, says):
    code, out, err = run(["data", "freeze", "--out", tmp_path / "out", *argv], capsys)
    assert code == 1 and out == "" and "[usage]" in err and says in err
