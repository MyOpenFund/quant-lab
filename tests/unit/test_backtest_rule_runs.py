"""Six families of ideas written as formulas (``examples/rules``), run end to end: each trades, passes the look-ahead
test and the journal check with data, and holds what the raw prices say, worked out here without the engine's
reader, bricks or replay."""

from __future__ import annotations

import csv
import itertools
import statistics
from datetime import date
from functools import cache

import numpy as np
import pytest

from examples_util import materialise
from explain_sheets import example_sheet
from quant_lab.backtest import check_journal, load_sheet, run_backtest
from quant_lab.backtest.engine import RunOptions
from quant_lab.backtest.explain import explain_sheet, rule_sentences
from quant_lab.backtest.sheet import ScheduleSpec, build_sheet_catalog

FAMILIES = ("trend", "reversal", "dips", "highs", "rsi", "strongest")


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return materialise("rules", tmp_path_factory.mktemp("rules"))


@pytest.fixture(scope="module")
def run_of(folder):
    @cache
    def run(name):
        sheet = load_sheet(folder / f"{name}.yaml")
        out = folder / "runs" / name
        return run_backtest(
            sheet, build_sheet_catalog(sheet, folder), options=RunOptions(ledger=False, out_dir=out)
        )

    return run


# --- the same rules, from the raw file


def levels(path) -> dict[str, dict[date, float]]:
    """Each name's wealth from one share, dividends put back in: the split multiplies the shares."""
    rows: dict[tuple, float] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            rows[r["series_id"], r["entity"], date.fromisoformat(r["valid_date"])] = float(r["value"])
    out: dict[str, dict[date, float]] = {}
    before: dict[str, float] = {}
    for (sid, e, d), p in sorted(rows.items(), key=lambda x: x[0][2]):
        if sid != "close":
            continue
        shares = rows.get(("splits", e, d), 1.0)
        worth = shares * (p + rows.get(("dividends", e, d), 0.0))
        wealth = out.setdefault(e, {})
        wealth[d] = list(wealth.values())[-1] * worth / before[e] if wealth else 1.0
        before[e] = p
    return out


def average(x, t, n):
    return statistics.fmean(x[t - n + 1 : t + 1])


def stdev(x, t, n):
    return statistics.stdev(x[t - n + 1 : t + 1])


def rsi(x, t, n):
    moves = [x[i] - x[i - 1] for i in range(t - 5 * n + 1, t + 1)]
    up, down = (statistics.fmean(max(s * m, 0.0) for m in moves[:n]) for s in (1, -1))
    for m in moves[n:]:
        up, down = (up * (n - 1) + max(m, 0.0)) / n, (down * (n - 1) + max(-m, 0.0)) / n
    return 100 * up / (up + down)


# (buy, sell or leave to -1, leave to 0) on day t, and the sessions a signal lasts (0: its own day)
SIGNALS = {
    "trend": (lambda x, t: (average(x, t, 10) > average(x, t, 40), average(x, t, 10) < average(x, t, 40), False), 0),
    "reversal": (
        lambda x, t: (
            x[t] < average(x, t, 20) - 2 * stdev(x, t, 20), x[t] > average(x, t, 20) + 2 * stdev(x, t, 20), False,
        ), 126,
    ),
    "dips": (lambda x, t: (x[t] > average(x, t, 50) and rsi(x, t, 2) < 20, False, rsi(x, t, 2) > 70), 20),
    "highs": (lambda x, t: (x[t] >= max(x[t - 251 : t + 1]), False, False), 20),
    "rsi": (
        lambda x, t: (
            rsi(x, t - 1, 7) <= 40 < rsi(x, t, 7), rsi(x, t - 1, 7) >= 60 > rsi(x, t, 7), False,
        ), 30,
    ),
}  # fmt: skip


def position(name, x, t) -> int:
    says, lasts = SIGNALS[name]
    held = 0
    for day in range(t - lasts, t + 1):
        buy, sell, leave = says(x, day)
        held = 1 if buy else -1 if sell else 0 if leave else held
    return held


# --- the checks


@pytest.mark.slow
@pytest.mark.parametrize("name", FAMILIES)
def test_the_family_trades_and_is_sound(name, run_of, folder):
    res = run_of(name)
    assert res.lookahead.status == "passed"
    check = check_journal(folder / "runs" / name, sheet_path=folder / f"{name}.yaml", with_data=True)
    assert check.ok, check
    changes = [t.weights for t in res.targets.values()]
    assert sum(a != b for a, b in itertools.pairwise(changes)) >= 2
    assert sum(len(r.trades) for r in res.intervals) >= 2
    assert not {"rule_unknown", "rule_both_sides"} & {d.code for d in res.disclosures}


@pytest.mark.slow
@pytest.mark.parametrize("name", [f for f in FAMILIES if f != "strongest"])
def test_one_fund_is_held_as_the_prices_say(name, run_of, folder):
    res = run_of(name)
    wealth = levels(folder / "data" / "index.csv")["IDX"]
    days, x = list(wealth), list(wealth.values())
    want = [position(name, x, days.index(date.fromisoformat(d["session"]))) for d in res.decision_lines]
    got = [res.targets[d["decision"]].weights.get("IDX", 0.0) for d in res.decision_lines]
    assert got == want
    # filled at the next close, so held at the next decision, whole: +1 or -1 but for one day's move
    held = [d["held"].get("IDX", 0.0) for d in res.decision_lines[1:]]
    assert np.abs(np.array(held) - want[:-1]).max() < 0.05
    assert {1, -1} <= set(want) if name in ("trend", "reversal", "rsi") else {0, 1} == set(want)


@pytest.mark.slow
def test_the_three_strongest_are_held(run_of, folder):
    res = run_of("strongest")
    wealth = levels(folder / "data" / "etfs.csv")
    days = list(wealth["E01"])
    for d in res.decision_lines:
        t = days.index(date.fromisoformat(d["session"]))
        rose = {e: list(w.values())[t] / list(w.values())[t - 63] for e, w in wealth.items()}
        best = sorted(rose, key=rose.get)[-3:]
        assert res.targets[d["decision"]].weights == pytest.approx(dict.fromkeys(best, 1 / 3))


# --- plain words

BOLLINGER = (
    "Buy when the price is below its 20-day average minus 2 times its 20-day standard deviation. Sell short when the "
    "price is above its 20-day average plus 2 times its 20-day standard deviation. Keep the position until the "
    "opposite signal, 126 sessions at most after the last signal."
)


def words(name, folder, **params) -> str:
    sheet = load_sheet(folder / f"{name}.yaml")
    model = sheet.signal.model.model_copy(update={"params": {**sheet.signal.model.params, **params}})
    return " ".join(
        rule_sentences(sheet.model_copy(update={"signal": sheet.signal.model_copy(update={"model": model})}))
    )


def test_the_bollinger_sheet_in_plain_words(folder):
    assert words("reversal", folder) == BOLLINGER
    said = explain_sheet(load_sheet(folder / "reversal.yaml")).text.replace("\n", " ")
    assert BOLLINGER in said


def test_how_long_a_position_lasts(folder):
    leave = {"exit_when": "close > average(close, 5)"}
    assert words("reversal", folder, **leave).endswith(
        "On a day when neither the buy nor the sell condition is true, leave the position when the price is above its "
        "5-day average. Keep the position until then, or until the opposite signal, 126 sessions at most after the "
        "last signal."
    )
    assert words("dips", folder).endswith(
        "On a day when the buy condition is not true, leave the position when the 2-day RSI of the price is above 70. "
        "Keep the position until then, 20 sessions at most after the last signal."
    )
    assert words("highs", folder).endswith("Keep the position 20 sessions at most after the last signal.")
    assert words("highs", folder, hold_max=1).endswith(
        "Keep the position 1 session at most after the last signal."
    )
    assert words("trend", folder).endswith(
        "Hold a position only while its condition is true at the decision. A day when neither side is true and one "
        "cannot be computed gives no position."
    )
    assert words("strongest", folder).startswith("Each name's score is the 63-day change of the price.")


@pytest.mark.parametrize("schedule", [{"weekly": "tue"}, {"monthly": "last"}])
def test_days_between_decisions_are_said_to_be_read(folder, schedule):
    between = (
        "The days between two decisions are read too: a signal on one of them counts at the next decision."
    )

    def said(name):
        sheet = load_sheet(folder / f"{name}.yaml")
        return rule_sentences(sheet.model_copy(update={"schedule": ScheduleSpec(**schedule)}))

    assert said("reversal")[-1] == between
    assert between not in said("trend") and between not in said("strongest")
    assert between not in words("reversal", folder)  # daily: no day between


def test_a_short_signal_goes_to_cash_when_long_only(folder):
    sheet = load_sheet(folder / "reversal.yaml")
    flat = sheet.model_copy(update={"portfolio": sheet.portfolio.model_copy(update={"long_only": True})})
    said = " ".join(rule_sentences(flat))
    assert "Go to cash when the price is above" in said and "short" not in said


def test_no_sentence_for_another_model_or_refused_params(folder):
    assert words("reversal", folder, long_when="open > 1") == ""
    assert rule_sentences(example_sheet("price")) == ()
