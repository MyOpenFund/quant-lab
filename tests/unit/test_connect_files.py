"""A person's own price file: what is read, what is refused, and that the frozen folder does not move."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from backtest_world import close_at
from frozen_world import engine_total_return, frozen_sheet
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.connect import files as files_mod
from quant_lab.connect import freeze_file, load_frozen
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.study.catalog import build_sources

GOOD = "date,close\n2024-01-02,100\n2024-01-03,101.5\n2024-01-04,99\n"


def write(tmp_path: Path, text: str, name: str = "mine.csv") -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def freeze(tmp_path: Path, text: str, **kw):
    kw.setdefault("instruments", ["SPY"])
    return freeze_file(write(tmp_path, text), tmp_path / "out", **kw)


def rows(frozen) -> pd.DataFrame:
    return pd.read_parquet(frozen.folder / "prices.parquet")


def refusal(tmp_path: Path, text: str, **kw) -> str:
    with pytest.raises(QuantLabError) as e:
        freeze(tmp_path, text, **kw)
    assert e.value.code == "bad_price_file"
    assert str(tmp_path) not in str(e.value)
    assert not (tmp_path / "out").exists()
    return e.value.message


# --- what is written ---------------------------------------------------------------------------------


def test_a_plain_file(tmp_path):
    f = freeze(tmp_path, GOOD)
    df = rows(f)
    assert set(df["series_id"]) == {"close"} and df["value"].tolist() == [100.0, 101.5, 99.0]
    assert df["known_at"].tolist() == [close_at(date(2024, 1, d)) for d in (2, 3, 4)]
    assert (df["observed_at"] == df["known_at"]).all()
    assert set(df["known_at_basis"]) == {"file_close_rule"}
    (c,) = f.coverage
    assert (c.asked, c.found, c.entity, c.origin) == ("SPY", True, "SPY", "file")
    assert (c.first, c.last, c.sessions, c.missing_sessions) == (date(2024, 1, 2), date(2024, 1, 4), 3, 0)
    assert f.entities == ("SPY",)
    assert f.instruments == {
        "asset": {"kind": "price", "source": "prices", "currency": "USD", "close": "close"}
    }
    assert any("each counts from that day's close" in n for n in f.notes)
    assert (
        "dividends are not in the file: returns leave them out unless the prices are already adjusted"
        in f.notes
    )


def test_the_path_of_the_file_is_never_written(tmp_path):
    f = freeze(tmp_path, GOOD)
    text = (f.folder / "freeze.json").read_text(encoding="utf-8")
    assert "mine.csv" not in text and str(tmp_path) not in text
    assert f.sources["prices"]["config"] == {"path": "prices.parquet"}


def test_columns_are_mapped_and_matched_whatever_their_case(tmp_path):
    text = "Date,Dernier,Volume,Instrument\n2024-01-02,10,5,AAA\n2024-01-02,20,5,BBB\n2024-01-03,11,5,AAA\n"
    f = freeze(tmp_path, text, columns={"close": "Dernier"}, instruments=None)
    assert f.entities == ("AAA", "BBB")
    assert [c.sessions for c in f.coverage] == [2, 1]
    assert "columns of the file not used: 'Volume'" in f.notes


def test_asked_instruments_only_and_a_missing_one_is_said(tmp_path):
    text = "date,close,instrument\n2024-01-02,10,AAA\n2024-01-02,not read,BBB\n"
    f = freeze(tmp_path, text, instruments=["AAA", "ZZZ"])
    assert f.entities == ("AAA",)
    assert [(c.asked, c.found) for c in f.coverage] == [("AAA", True), ("ZZZ", False)]
    assert f.coverage[1].note == "not in the file, which holds 'AAA', 'BBB'"


def test_period_and_missing_sessions(tmp_path):
    text = "date,close\n2024-01-02,1\n2024-01-03,2\n2024-01-08,3\n2024-01-09,4\n"
    f = freeze(tmp_path, text, start=date(2024, 1, 3), end=date(2024, 1, 8))
    (c,) = f.coverage
    assert (c.first, c.last, c.sessions, c.missing_sessions) == (date(2024, 1, 3), date(2024, 1, 8), 2, 2)
    f = freeze(tmp_path, text, start=date(2024, 2, 1))
    assert not f.coverage[0].found and f.entities == ()
    assert "the file goes from 2024-01-02 to 2024-01-09" in f.coverage[0].note
    with pytest.raises(QuantLabError, match="bad_period"):
        freeze(tmp_path, text, start=date(2024, 2, 1), end=date(2024, 1, 1))


def test_weekend_prices_are_dropped_and_counted_and_the_run_accepts_the_folder(tmp_path):
    days = pd.date_range("2023-01-02", "2024-03-29", freq="D")
    text = "date,close\n" + "".join(f"{d.date()},{100 + i % 7}\n" for i, d in enumerate(days))
    f = freeze(tmp_path, text)
    sessions = TradingCalendar("XNYS").sessions_in_range(days[0].date(), days[-1].date())
    assert f.coverage[0].sessions == len(sessions) and f.coverage[0].missing_sessions == 0
    note = next(n for n in f.notes if "not XNYS sessions" in n)
    assert note.startswith(f"{len(days) - len(sessions)} prices dropped")
    sheet = frozen_sheet(f, date(2024, 1, 2), date(2024, 2, 27), model_params={"lookback": 20, "skip": 0},
                         portfolio={"threshold": {"long_above": 0.0}})  # fmt: skip
    r = run_backtest(
        sheet, build_sources(sheet.sources, f.folder), options=RunOptions(lookahead="off", ledger=False)
    )
    assert r.result is not None


def test_dividends_and_splits_as_the_engine_counts_them(tmp_path):
    text = (
        "date,close,dividend,split\n2024-01-02,100,0,0\n2024-01-03,102,,1\n2024-01-04,50,0.5,2\n"
        "2024-01-05,51,0.25,\n"
    )
    f = freeze(tmp_path, text)
    level = engine_total_return(f, "SPY", date(2024, 1, 2), date(2024, 1, 5))
    # 2 shares after the split, 0.50 each that day; then 0.25 on 50
    assert level.tolist() == pytest.approx([1.0, 1.02, 1.02 * (2 * 50 + 2 * 0.5) / 102,
                                            1.02 * 101 / 102 * 51.25 / 50], rel=1e-12)  # fmt: skip
    assert f.instruments["asset"]["dividend_basis"] == "post_split"


def test_weekend_actions_count_at_the_next_session(tmp_path):
    # a dividend on Saturday, before Monday's split: 1.0 on an old share is 0.5 on a new one; two dividends add up
    text = "date,close,dividend,split\n2024-01-05,100,,\n2024-01-06,100,1.0,\n2024-01-08,50,0.2,2\n2024-01-09,50,,\n"
    f = freeze(tmp_path, text)
    df = rows(f).set_index("series_id")
    assert df.loc["dividends", "valid_date"] == date(2024, 1, 8)
    assert df.loc["dividends", "value"] == pytest.approx(0.7)
    level = engine_total_return(f, "SPY", date(2024, 1, 5), date(2024, 1, 9))
    assert level.tolist() == pytest.approx([1.0, (100 + 1.0 + 0.4) / 100, (100 + 1.0 + 0.4) / 100])
    assert any("counted at the next session" in n for n in f.notes)


def test_known_at_of_the_file_is_kept(tmp_path):
    text = "date,close,known_at\n2024-01-02,1,2024-01-02T23:30:00+01:00\n2024-01-03,2,2024-01-04T09:00:00Z\n"
    f = freeze(tmp_path, text)
    df = rows(f)
    assert df["known_at"].tolist() == [pd.Timestamp("2024-01-02T22:30Z"), pd.Timestamp("2024-01-04T09:00Z")]
    assert df["observed_at"].tolist() == [close_at(date(2024, 1, 2)), close_at(date(2024, 1, 3))]
    assert not any("each counts from" in n for n in f.notes)


def test_parquet_reads_like_csv(tmp_path):
    p = tmp_path / "mine.parquet"
    idx = pd.DatetimeIndex(["2024-01-02", "2024-01-03"], tz="America/New_York", name="Date")
    pd.DataFrame({"Close": [1.5, 2.5], "Dividend": [0.0, float("nan")]}, index=idx).to_parquet(p)
    f = freeze_file(p, tmp_path / "out", instruments="SPY")
    assert rows(f)["value"].tolist() == [1.5, 2.5]
    pd.DataFrame({"date": [20240102], "close": [1.0]}).to_parquet(p)
    with pytest.raises(QuantLabError, match=r"mine.parquet row 1: date '20240102'"):
        freeze_file(p, tmp_path / "out", instruments="SPY")
    pd.DataFrame({"date": [datetime(2024, 1, 2, 15, 30)], "close": [1.0]}).to_parquet(p)
    with pytest.raises(QuantLabError, match="holds a time"):
        freeze_file(p, tmp_path / "out", instruments="SPY")


def test_an_unfinished_session_and_a_future_date(tmp_path, monkeypatch):
    noon = close_at(date(2024, 1, 4)) - timedelta(hours=4)
    monkeypatch.setattr(files_mod, "utc_now", lambda: noon)
    f = freeze(tmp_path, GOOD)
    assert f.coverage[0].last == date(2024, 1, 3)
    assert "1 price dropped: that session has not closed yet" in f.notes
    monkeypatch.setattr(files_mod, "utc_now", lambda: noon - timedelta(days=1))
    with pytest.raises(QuantLabError, match=r"line 4: date 2024-01-04 is in the future"):
        freeze(tmp_path, GOOD)


def test_a_file_older_than_the_calendar(tmp_path):
    f = freeze(tmp_path, "date,close\n1975-01-02,1\n1980-01-02,2\n")
    assert f.coverage[0].first == date(1980, 1, 2)
    assert any(n.startswith("1 price dropped: before 1980-01-02") for n in f.notes)


def test_a_known_at_after_the_close_is_counted(tmp_path):
    text = "date,close,known_at\n2024-01-02,1,2024-01-02T21:00:00Z\n2024-01-03,2,2024-02-01T09:00:00Z\n"
    notes = freeze(tmp_path, text).notes
    assert "1 price known only after that day's close, as the file says: it counts from then" in notes


def test_a_dividend_or_split_column_says_what_the_closes_must_be(tmp_path):
    said = "dividends and splits are applied to the closes as written, which must be as traded, not adjusted"
    assert said in freeze(tmp_path, "date,close,dividend\n2024-01-02,1,\n").notes
    assert said in freeze(tmp_path, "date,close,split\n2024-01-02,1,\n").notes
    assert said not in freeze(tmp_path, GOOD).notes


def split_file(before: float, after: float, split: float) -> str:
    return f"date,close,split\n2024-01-02,{before},\n2024-01-03,{after},{split}\n2024-01-04,{after},\n"


@pytest.mark.parametrize(
    ("before", "after", "split"),
    [(100, 50, 2), (100, 40, 2), (10, 100, 0.1), (100, 66, 1.5), (100, 98, 1.02)],
)
def test_splits_that_fit_the_closes(tmp_path, before, after, split):
    f = freeze(tmp_path, split_file(before, after, split))
    assert "splits" in f.instruments["asset"] and not any("once the split is counted" in n for n in f.notes)


@pytest.mark.parametrize(
    ("split", "day"),
    [(0.5, -0.30), (0.6, -0.27), (0.1, -0.70), (1.51, 0.26), (2, 0.45), (2, 0.30), (3, 0.5), (1.5, 0.48)],
)
def test_a_hard_day_with_a_split_passes_with_a_note(tmp_path, split, day):
    f = freeze(tmp_path, split_file(100, round(100 / split * (1 + day), 4), split))
    assert "splits" in f.instruments["asset"]
    (note,) = [n for n in f.notes if "once the split is counted" in n]
    assert f"'SPY', split {split:g} on 2024-01-03: {day:+.0%}" in note


@pytest.mark.parametrize(
    ("before", "after", "split", "says"),
    [
        (100, 101, 2, "already adjusted"),
        (100, 109, 2, "already adjusted"),
        (100, 98, 0.1, "already adjusted"),
        (100, 50, 0.5, "new shares for one old share (2,"),
        (100, 46, 0.5, "new shares for one old share (2,"),
        (100, 1000, 10, "new shares for one old share (0.1,"),
    ],
)
def test_a_split_the_closes_deny_is_refused_unless_trusted(tmp_path, before, after, split, says):
    text = split_file(before, after, split)
    message = refusal(tmp_path, text)
    assert message.startswith("mine.csv line 3: split") and says in message and "split column" in message
    assert "trust_splits" in message and "--trust-splits" in message
    f = freeze(tmp_path, text, trust_splits=True)
    assert "splits" in f.instruments["asset"] and any("once the split is counted" in n for n in f.notes)


def test_only_adjacent_sessions_deny_a_split(tmp_path):
    text = "date,close,split\n2024-01-05,100,\n2024-01-06,100,2\n{},101,\n"  # a Saturday
    with pytest.raises(QuantLabError, match="bad_price_file.*line 3"):
        freeze(tmp_path, text.format("2024-01-08"))
    f = freeze(tmp_path, text.format("2024-01-09"))  # no price on Monday: the price had time to double
    assert "splits" in f.instruments["asset"] and any("once the split is counted" in n for n in f.notes)


# --- what is refused ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "says"),
    [
        ("date,close\n2024-01-02,1\n03/04/2024,2\n", ["line 3", "'03/04/2024'", "year-month-day"]),
        ("date,close\n20240102,1\n", ["line 2", "year-month-day"]),
        ("date,close\n2024-02-30,1\n", ["line 2", "not a day of the calendar"]),
        ("date,close\n2024-01-02 15:30:00,1\n", ["line 2", "year-month-day"]),
        ('date,close\n2024-01-02,"12,5"\n', ["line 2", "'12,5'", "1234.5"]),
        ("date,close\n2024-01-02,12,5\n", ["line 2", "decimal comma", "12.5"]),
        ('date,close\n2024-01-02,"1,234.5"\n', ["line 2", "thousands"]),
        ("date;close\n2024-01-02;12,5\n", ["line 1", "';'", "commas"]),
        ("date;close;note, free\n2024-01-02;12,5;x\n", ["line 1", "';'"]),
        ("date\tclose\n2024-01-02\t12\n", ["line 1", "tabs"]),
        ("date,close\n2024-01-02,nan\n", ["line 2", "'nan'"]),
        ("date,close\n2024-01-02,1e999\n", ["line 2", "finite"]),
        ("date,close\n2024-01-02,0\n", ["line 2", "not above 0"]),
        ("date,close\n2024-01-02,-3\n", ["line 2", "not above 0"]),
        ("date,close\n2024-01-02,\n", ["line 2", "close is missing"]),
        ("date,close\n2024-01-02\n", ["line 2", "missing"]),
        ("date,close\n2024-01-02,1\n\n2024-01-02,1\n", ["line 4", "second row", "line 2"]),
        ("date,close,known_at\n2024-01-02,1,2024-01-02T21:00:00\n", ["line 2", "no time zone"]),
        ("date,close,known_at\n2024-01-02,1,yesterday\n", ["line 2", "'yesterday'"]),
        ("date,close,known_at\n2024-01-02,1,\n", ["line 2", "known_at is missing"]),
        (
            "date,close,known_at\n2024-01-05,1,2024-01-02T21:00:00Z\n",
            ["line 2", "before the day of the price"],
        ),
        ("date,close,known_at\n2024-01-05,1,2999-01-02T21:00:00Z\n", ["line 2", "in the future"]),
        ("date,close,currency\n2024-01-02,1,USD\n2024-01-03,1,EUR\n", ["line 3", "'USD'", "'EUR'"]),
        ("date,close,split\n2024-01-02,1,2:1\n", ["line 2", "2 for a 2-for-1"]),
        ("date,close,dividend\n2024-01-02,1,-1\n", ["line 2", "below 0"]),
        ("date,price\n2024-01-02,1\n", ["'close'", "'price'", "columns="]),
        ("date,close,Close\n2024-01-02,1,2\n", []),
        ("", ["empty"]),
        ("date,close,instrument\n", ["the file holds no row"]),
    ],
)
def test_refused_with_the_line_the_value_and_what_to_write(tmp_path, text, says):
    if not says:  # an exact name wins over one that differs by its case
        assert rows(freeze(tmp_path, text))["value"].tolist() == [1.0]
        return
    message = refusal(tmp_path, text)
    assert message.startswith("mine.csv")
    for s in says:
        assert s in message


def test_refusals_of_the_call(tmp_path):
    assert "no column 'instrument'" in refusal(tmp_path, GOOD, instruments=None)
    assert "no column 'Last'" in refusal(tmp_path, GOOD, columns={"close": "Last"})
    with pytest.raises(QuantLabError, match="bad_columns"):
        freeze(tmp_path, GOOD, columns={"price": "close"})
    with pytest.raises(QuantLabError, match="bad_price_file.*CSV UTF-8"):
        p = tmp_path / "latin.csv"
        p.write_bytes("date,close,société\n".encode("latin-1"))
        freeze_file(p, tmp_path / "out", instruments="SPY")
    with pytest.raises(QuantLabError, match="bad_price_file.*cannot be read"):
        freeze_file(tmp_path / "none.csv", tmp_path / "out", instruments="SPY")


def test_a_file_of_the_person_is_never_overwritten(tmp_path):
    p = tmp_path / "prices.parquet"
    pd.DataFrame({"date": ["2024-01-02"], "close": [1.0]}).to_parquet(p)
    before = p.read_bytes()
    with pytest.raises(QuantLabError, match="bad_out_dir"):
        freeze_file(p, tmp_path, instruments="SPY")
    assert p.read_bytes() == before and not (tmp_path / "freeze.json").exists()
    with pytest.raises(QuantLabError, match="bad_out_dir"):
        freeze_file(p, p, instruments="SPY")


# --- the frozen folder -------------------------------------------------------------------------------


def test_load_frozen_gives_back_the_same_and_the_hash_follows_the_data(tmp_path):
    f = freeze(tmp_path, GOOD)
    assert load_frozen(f.folder) == f
    assert freeze(tmp_path, GOOD).sha256 == f.sha256
    assert freeze(tmp_path, GOOD.replace("101.5", "101.6")).sha256 != f.sha256


def test_a_refused_freeze_leaves_the_earlier_one(tmp_path):
    f = freeze(tmp_path, GOOD)
    good = f.folder.parent / "mine.csv"
    bad = write(tmp_path, GOOD.replace("99", "9,9"), "bad.csv")
    for call in (
        lambda: freeze_file(tmp_path / "typo.csv", f.folder, instruments="SPY"),
        lambda: freeze_file(bad, f.folder, instruments="SPY"),
        lambda: freeze_file(good, f.folder, instruments="SPY", calendar="NOPE"),
        lambda: freeze_file(good, f.folder, instruments="SPY", start=date(2024, 2, 1), end=date(2024, 1, 1)),
        lambda: freeze_file(f.folder / "prices.parquet", f.folder, instruments="SPY"),
    ):
        with pytest.raises(QuantLabError):
            call()
        assert load_frozen(f.folder) == f
        assert sorted(p.name for p in f.folder.iterdir()) == ["freeze.json", "prices.parquet"]


@pytest.mark.parametrize("name", ["prices.parquet", "freeze.json"])
def test_load_frozen_refuses_any_moved_byte(tmp_path, name):
    f = freeze(tmp_path, GOOD)
    p = f.folder / name
    data = p.read_bytes()
    for at in (0, len(data) // 2, len(data) - 1):
        p.write_bytes(data[:at] + bytes([data[at] ^ 1]) + data[at + 1 :])
        with pytest.raises(QuantLabError, match="frozen_changed"):
            load_frozen(f.folder)
    p.write_bytes(data + b" ")
    with pytest.raises(QuantLabError, match="frozen_changed"):
        load_frozen(f.folder)
    p.write_bytes(data)
    assert load_frozen(f.folder) == f


def test_load_frozen_refuses_an_edited_and_a_partial_folder(tmp_path):
    f = freeze(tmp_path, GOOD)
    p = f.folder / "freeze.json"
    body = json.loads(p.read_text(encoding="utf-8"))
    body["entities"] = ["QQQ"]
    p.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(QuantLabError, match="frozen_changed"):
        load_frozen(f.folder)
    f = freeze(tmp_path, GOOD)
    (f.folder / "prices.parquet").unlink()
    with pytest.raises(QuantLabError, match="frozen_changed"):
        load_frozen(f.folder)
    with pytest.raises(QuantLabError, match="not_frozen"):
        load_frozen(tmp_path / "nowhere")


def test_files_need_no_market_data(tmp_path):
    write(tmp_path, GOOD)
    code = (
        "import sys; sys.modules['market_data'] = None; sys.modules['open_data_store'] = None\n"
        "import quant_lab, quant_lab.cli\n"
        "from quant_lab.connect import freeze_file, live_estimate, freeze_market\n"
        "print(freeze_file('mine.csv', 'out', instruments='SPY').entities, live_estimate(40).fits_now)\n"
        "import datetime as d\n"
        "try: freeze_market(['SPY'], d.date(2024,1,2), d.date(2024,1,3), 'm')\n"
        "except quant_lab.QuantLabError as e: print(e.code)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert out.stdout.split("\n")[:2] == ["('SPY',) 40", "missing_extra"]
