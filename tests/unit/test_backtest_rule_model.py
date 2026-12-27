"""The ``rule`` model: its parameters in one form, the replay day by day, and what a run says of it."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pytest

from backtest_world import World, close_at
from quant_lab.backtest.engine import run_backtest
from quant_lab.backtest.instruments import InstrumentBook
from quant_lab.backtest.models import InputServices, build_model, make_context
from quant_lab.backtest.models.base import params_dump
from quant_lab.backtest.rules import MAX_DEFINITIONS
from quant_lab.backtest.sheet import sheet_hash, variant_hash
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView

DAYS = TradingCalendar("XNYS").sessions_in_range(date(2024, 1, 2), date(2024, 12, 31))
BANDS = {
    "define": {"middle": "average(close, 20)", "width": "2 * stdev(close, 20)"},
    "long_when": "close < middle - width",
    "short_when": "close > middle + width",
    "hold": "until_opposite",
}
# +20 % in a day: long; -20 %: short; a 5 % rise: leave
MOVES = {"long_when": "change(close, 1) > 0.15", "short_when": "change(close, 1) < -0.15"}
KEEP = {**MOVES, "hold": "until_opposite", "hold_max": 10}
LEAVE = {**KEEP, "exit_when": "change(close, 1) > 0.04 and change(close, 1) < 0.06"}


def world(**moves) -> World:
    """One name per keyword, its daily moves after a first price of 100; None is a day without a price."""
    w = World(tuple(moves))
    for e, steps in moves.items():
        p = 100.0
        w.price(e, DAYS[0], p)
        for d, m in zip(DAYS[1:], steps, strict=False):
            if m is not None:
                p *= 1 + m
                w.price(e, d, p)
    return w


def predict(w: World, params: dict, at: int):
    book = InstrumentBook.from_sheet(w.sheet())
    t = close_at(DAYS[at])
    view = PointInTimeView(w.catalog(), t)
    ctx = make_context(view, t, w.entities, book, np.random.default_rng(0), InputServices())
    return build_model("rule", "1", params).predict(ctx)


def state(params, *moves) -> float:
    """The score after those moves, decided on the last day."""
    return predict(world(A=moves), params, len(moves)).scores["A"]


# --- the parameters


@pytest.mark.parametrize(
    ("params", "says"),
    [
        ({}, "either"),
        ({**MOVES, "score": "change(close, 5)"}, "either"),
        ({"exit_when": "close > 0", "hold": "until_opposite"}, "either"),
        ({"score": "change(close, 5)", "hold": "until_opposite"}, "not with score"),
        ({"score": "change(close, 5)", "exit_when": "close > 0"}, "not with score"),
        ({**MOVES, "exit_when": "close > 0"}, "exit_when needs hold: until_opposite"),
        ({**MOVES, "hold_max": 50}, "hold_max is read only"),
        ({**KEEP, "hold_max": 0}, "hold_max"),
        ({**KEEP, "hold_max": 1261}, "hold_max"),
        ({**MOVES, "hold": "forever"}, "hold"),
        ({**MOVES, "stop": 1}, "stop"),
        ({"score": "average(close, 5)"}, "score: [bad_rule] a score is a number, not a level"),
        ({"score": "close > 0"}, "score: [bad_rule] a score is a number, not a condition"),
        ({"long_when": "close"}, "long_when: [bad_rule] this is a level"),
        ({"short_when": "rsi(14)"}, "short_when: [bad_rule] this is a number"),
        ({"long_when": "1 > 0"}, "long_when: [bad_rule] this reads no price"),
        ({"score": "average(2, 5)"}, "score: [bad_rule] this reads no price"),
        ({"long_when": "avrage(close, 5) > close"}, "long_when: [bad_rule] at character 1, 'avrage'"),
        ({"long_when": "close > 0", "define": {"average": "close"}}, "'average': a name is letters"),
        ({"long_when": "close > 0", "define": {"a b": "close"}}, "'a b': a name is letters"),
        ({"long_when": "a > 0", "define": {"a": "a + close"}}, "lead back to themselves: a"),
        (
            {"long_when": "a > 0", "define": {"a": "b", "b": "c", "c": "a", "d": "close"}},
            "lead back to themselves: a, b, c",
        ),
        ({"long_when": "close > 0", "define": {"a": "close <"}}, "define.a: [bad_rule]"),
        (
            {"long_when": "close > 0", "define": {f"a{i}": "close" for i in range(MAX_DEFINITIONS + 1)}},
            "at most 50 names",
        ),
    ],
)
def test_refused_parameters(params, says):
    with pytest.raises(QuantLabError, match="bad_model_params") as e:
        build_model("rule", "1", params)
    assert says in str(e.value)


def test_the_parameters_are_written_in_one_form():
    got = params_dump("rule", "1", BANDS)
    assert got == {
        "define": {},
        "long_when": "close < average(close, 20) - 2 * stdev(close, 20)",
        "short_when": "close > average(close, 20) + 2 * stdev(close, 20)",
        "exit_when": None,
        "score": None,
        "hold": "until_opposite",
        "hold_max": 126,
    }
    assert params_dump("rule", "1", got) == got
    ranked = params_dump("rule", "1", {"score": "change( close,126.0 )"})
    assert ranked["score"] == "change(close, 126)" and params_dump("rule", "1", ranked) == ranked


def test_definitions_come_in_any_order_and_may_name_a_window():
    params = {"define": {"low": "mid - close * 0 / 1", "mid": "average(close, n)", "n": "1e1", "e1": "5"},
              "long_when": "close < low"}  # fmt: skip
    assert params_dump("rule", "1", params)["long_when"] == "close < average(close, 10) - close * 0 / 1"


def test_spelling_and_names_make_no_other_variant():
    w = world(A=[0.0])
    names = {"define": {"b": "average(close,20.0)"}, "hold": "until_opposite", "hold_max": 126,
             "long_when": "close<b-(2.0*stdev( close, 20 ))", "short_when": "(close)>b+2*stdev(close,20)"}  # fmt: skip
    other = {**BANDS, "define": {**BANDS["define"], "middle": "average(close, 21)"}}
    sheets = [
        w.sheet(signal={"model": {"name": "rule", "version": "1", "params": p}}, portfolio={"slots": {}})
        for p in (BANDS, names, other)
    ]
    for h in (sheet_hash, variant_hash):
        a, b, c = map(h, sheets)
        assert a == b != c


@pytest.mark.parametrize(
    ("params", "sessions"),
    [
        (BANDS, 20 + 126),
        ({**BANDS, "hold": "none"}, 20),
        (KEEP, 2 + 10),
        ({**KEEP, "exit_when": "rsi(14) > 50"}, 71 + 10),
        ({"score": "change(close, 126)"}, 127),
    ],
)
def test_the_declared_lookback(params, sessions):
    assert build_model("rule", "1", params).info.lookback == sessions


# --- one row of the table each

UP, DOWN, REST, OUT = 0.2, -0.2, 0.0, 0.05


@pytest.mark.parametrize(
    ("params", "moves", "want"),
    [
        (KEEP, [REST, REST], 0),
        (KEEP, [UP], 1),
        (KEEP, [DOWN], -1),
        (KEEP, [UP, REST, REST], 1),
        (KEEP, [DOWN, REST], -1),
        (KEEP, [UP, DOWN], -1),
        (KEEP, [DOWN, UP, REST], 1),
        (LEAVE, [UP, OUT], 0),
        (LEAVE, [UP, OUT, REST], 0),
        (LEAVE, [UP, OUT, DOWN, REST], -1),
        (LEAVE, [DOWN, OUT], 0),
        (LEAVE, [OUT, UP], 1),
        (MOVES, [UP], 1),
        (MOVES, [UP, REST], 0),
        (MOVES, [DOWN], -1),
        (MOVES, [REST], 0),
        # a day without a price, and the day after it (its change reads the missing one)
        (KEEP, [UP, None], 1),
        (KEEP, [UP, None, REST], 1),
        (KEEP, [DOWN, REST, None, None, REST, REST], -1),
        (LEAVE, [UP, None, REST, OUT], 0),
        (MOVES, [UP, None], math.nan),
        (MOVES, [UP, None, REST], math.nan),
        (MOVES, [UP, None, REST, REST], 0),
        (KEEP, [None, None], math.nan),  # no day could be computed
        (KEEP, [None, None, REST, REST], 0),
    ],
)
def test_what_a_day_says(params, moves, want):
    assert state(params, *moves) == pytest.approx(want, nan_ok=True)


def test_both_sides_true_is_flat_and_listed():
    both = {"long_when": "change(close, 1) > 0.15", "short_when": "change(close, 1) > 0.1",
            "hold": "until_opposite", "hold_max": 10}  # fmt: skip
    w = world(A=[0.12, UP], B=[0.12, 0.12], C=[REST, REST])
    p = predict(w, both, 2)
    assert dict(p.scores) == {"A": 0.0, "B": -1.0, "C": 0.0}  # A was short, and both sides end it
    assert p.meta == {"both_sides": ["A"], "unknown": []}
    w = world(A=[0.12, UP, REST])
    p = predict(w, both, 3)
    assert p.scores["A"] == 0.0 and p.meta["both_sides"] == []  # listed on its own day only
    p = predict(world(A=[UP]), {**both, "hold": "none", "hold_max": 126}, 1)
    assert p.scores["A"] == 0.0 and p.meta["both_sides"] == ["A"]


def test_a_known_side_speaks_beside_an_unknown_one():
    params = {"long_when": "change(close, 1) > 0.15", "short_when": "close < lowest(close, 200)"}
    p = predict(world(A=[UP], B=[REST]), params, 1)
    assert p.scores["A"] == 1.0 and math.isnan(p.scores["B"])
    assert p.meta["unknown"] == ["A", "B"]


def test_unknown_names_are_listed_while_a_position_is_kept():
    w = world(A=[UP, None], B=[UP, REST])
    p = predict(w, KEEP, 2)
    assert dict(p.scores) == {"A": 1.0, "B": 1.0} and p.meta["unknown"] == ["A"]
    p = predict(w, {"score": "change(close, 1)"}, 2)
    assert math.isnan(p.scores["A"]) and p.scores["B"] == pytest.approx(0.0)
    assert p.meta["unknown"] == ["A"]


def test_a_price_not_known_yet_at_the_decision_is_unknown():
    w = world(A=[UP])
    w.price("A", DAYS[2], 120.0, known=close_at(DAYS[3]))
    p = predict(w, KEEP, 2)
    assert p.scores["A"] == 1.0 and p.meta["unknown"] == ["A"]


@pytest.mark.parametrize("hold_max", [1, 5, 10])
def test_a_signal_lasts_hold_max_sessions(hold_max):
    params = {**KEEP, "hold_max": hold_max}
    lead = [REST] * 20
    assert state(params, *lead, UP, *[REST] * hold_max) == 1
    assert state(params, *lead, UP, *[REST] * (hold_max + 1)) == 0
    assert state(params, *lead, UP, UP, *[REST] * hold_max) == 1  # the newest signal counts


def test_the_replay_is_the_day_by_day_state():
    """Against the state kept one day at a time, on random moves with missing prices."""
    rng = np.random.default_rng(5)
    moves = [
        None if rng.random() < 0.1 else float(rng.choice([UP, DOWN, REST, OUT], p=[0.1, 0.1, 0.6, 0.2]))
        for _ in range(60)
    ]
    w = world(A=moves)
    for at in range(12, 61, 3):
        held = 0.0
        for i in range(at - 10, at + 1):
            m = moves[i - 1]
            if m is None or (i > 1 and moves[i - 2] is None):
                continue
            held = {UP: 1.0, DOWN: -1.0, OUT: 0.0}.get(m, held)
        assert predict(w, LEAVE, at).scores["A"] == held, at


def test_no_session_before_the_calendar():
    w = World(("A",))
    w.price("A", DAYS[0], 100.0)
    book = InstrumentBook.from_sheet(w.sheet())
    t = close_at(date(1979, 6, 1))
    ctx = make_context(PointInTimeView(w.catalog(), t), t, ("A",), book, np.random.default_rng(0),
                       InputServices())  # fmt: skip
    p = build_model("rule", "1", KEEP).predict(ctx)
    assert math.isnan(p.scores["A"]) and p.meta["unknown"] == ["A"]


# --- a run


def run(w, params, **over):
    d = {
        "signal": {"model": {"name": "rule", "version": "1", "params": params}},
        "portfolio": {"score": {}, "long_only": True},
        "schedule": {"weekly": "tue"},
        "evaluation": {"lookahead_check": "on"},
        **over,
    }
    return run_backtest(w.sheet(**d), w.catalog())


def test_weekly_decisions_see_a_touch_of_mid_week():
    moves = [REST] * 30
    thursday = next(i for i, d in enumerate(DAYS) if i > 5 and d.weekday() == 3)
    moves[thursday - 1] = UP
    w = world(A=moves)
    w.end = DAYS[30]
    res = run(w, KEEP)
    held = {line["session"]: res.predictions[line["decision"]].scores["A"] for line in res.decision_lines}
    before = [v for d, v in held.items() if d < DAYS[thursday].isoformat()]
    after = [v for d, v in held.items() if d > DAYS[thursday].isoformat()]
    assert math.isnan(before[0]) and set(before[1:]) == {0.0}  # the first day has no day before
    assert after[0] == 1.0
    assert res.lookahead.status == "passed"
    assert res.counters["rule_unknown"] == 1
    assert "rule_both_sides" not in res.counters
    assert "rule_both_sides" not in {x.code for x in res.disclosures}


def test_a_run_counts_both_sides_and_unknown():
    moves = {"A": [REST] * 30, "B": [REST] * 30}
    tuesdays = [i for i, d in enumerate(DAYS[:31]) if d.weekday() == 1 and i > 0]
    moves["A"][tuesdays[1] - 1] = None  # the decision's day, and not the next decision's
    moves["B"][tuesdays[2] - 1] = UP
    w = world(**moves)
    w.end = DAYS[30]
    params = {"long_when": "change(close, 1) > 0.15", "short_when": "change(close, 1) > 0.1",
              "hold": "until_opposite", "hold_max": 10}  # fmt: skip
    res = run(w, params)
    said = {x.code: x for x in res.disclosures}
    first = sum(DAYS[0].isoformat() == line["session"] for line in res.decision_lines) * 2  # no day before
    assert said["rule_both_sides"].count == res.counters["rule_both_sides"] == 1
    assert "1 name(s) (B)" in said["rule_both_sides"].message
    assert said["rule_unknown"].count == res.counters["rule_unknown"] == 1 + first
    assert "a price missing" in said["rule_unknown"].message and "A" in said["rule_unknown"].message
    assert res.lookahead.status == "passed"


def test_slots_hold_one_name_whole_and_the_run_checks_out():
    """Long then short on one name: held near +1 and -1, look-ahead passed, the journal re-derived."""
    from quant_lab.backtest.journal import check_journal_lines

    moves = [REST] * 60
    moves[9], moves[29] = UP, DOWN
    w = world(A=moves)
    w.end = DAYS[60]
    res = run(w, {**KEEP, "hold_max": 40}, portfolio={"slots": {}}, schedule={"daily": True})
    held = [t.weights.get("A", 0.0) for t in res.targets.values()]
    assert set(held[:10]) == {0.0} and set(held[10:30]) == {1.0} and set(held[30:]) == {-1.0}
    assert res.lookahead.status == "passed"
    assert check_journal_lines(res.journal).ok


def test_slots_through_the_baselines_and_the_plain_words():
    from quant_lab.backtest.evaluate import declared_exposure, required_baselines
    from quant_lab.backtest.explain import explain_sheet

    w = world(A=[REST])
    model = {"model": {"name": "rule", "version": "1", "params": KEEP}}
    both = w.sheet(signal=model, portfolio={"slots": {}})
    long_ = w.sheet(signal=model, portfolio={"slots": {}, "long_only": True})
    assert (declared_exposure(both), declared_exposure(long_)) == (0.0, 1.0)
    assert required_baselines(both) == ()
    text = explain_sheet(both).text
    portfolio = text[text.index("\nPortfolio") : text.index("\nExecution")]
    assert "equal slot" in portfolio and "leg" not in portfolio and "volatility" not in portfolio
    assert "Short positions are held where the score is negative" in portfolio
    assert "Long only" in explain_sheet(long_).text


def test_slots_under_the_relabelling_null():
    """Shuffled scores stay slots: the null reruns the construction on the same universes."""
    from quant_lab.backtest.nulls import run_null

    rng = np.random.default_rng(2)
    w = world(**{e: [float(m) for m in rng.choice([UP, DOWN, REST], 40)] for e in "ABCDEFGH"})
    w.end = DAYS[40]
    d = {"model": {"name": "rule", "version": "1", "params": KEEP}}
    sheet = w.sheet(signal=d, portfolio={"slots": {}}, evaluation={"lookahead_check": "off"},
                    hypothesis={"quantity": "excess_return", "direction": "greater"})  # fmt: skip
    rep = run_null(sheet, w.catalog(), run_backtest(sheet, w.catalog()), kind="relabel", draws=2)
    assert "timing_not_tested" in {x.code for x in rep.disclosures}


@pytest.mark.parametrize(
    ("meta", "counted"),
    [
        ({"both_sides": [], "unknown": ["A", 3, "Z"]}, 1),  # another model that keeps the lists: members only
        ({"both_sides": True, "unknown": "A"}, None),
        ({"unknown": ["A"]}, None),
    ],
)
def test_the_lists_are_read_from_meta_whatever_the_model(monkeypatch, meta, counted):
    from pydantic import BaseModel

    from quant_lab.backtest.models import ModelInfo, Prediction, model
    from quant_lab.backtest.models import base as base_mod

    monkeypatch.setattr(base_mod, "_REGISTRY", {k: dict(v) for k, v in base_mod._REGISTRY.items()})

    class NoParams(BaseModel):
        pass

    @model
    class Lister:
        info = ModelInfo("lister", "1", NoParams, 0, 0, ("prices",))

        def __init__(self, params):
            pass

        def fit(self, ctx, labels):
            return ""

        def predict(self, ctx):
            return Prediction(dict.fromkeys(ctx.universe, 1.0), meta=meta)

    w = world(A=[REST] * 3)
    w.end = DAYS[3]
    res = run(w, {}, signal={"model": {"name": "lister", "version": "1", "params": {}}}, schedule={"daily": True},
              evaluation={"lookahead_check": "off"})  # fmt: skip
    said = {d.code: d.count for d in res.disclosures}
    assert said.get("rule_unknown") == (counted and counted * len(res.decision_lines))
    assert "rule_both_sides" not in said
