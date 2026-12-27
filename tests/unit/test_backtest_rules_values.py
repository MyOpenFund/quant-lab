"""The values of the bricks: by hand on 12 sessions, missing prices, ties, and nothing but a day's own past."""

from __future__ import annotations

import itertools
import math
import time

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quant_lab.backtest import rules
from quant_lab.backtest.rules import RSI_WARMUP, TIE_TOL, evaluate, lookback, parse_rule, sessions_read

X = math.nan
CLOSE = [10, 11, 12, 11, 10, 9, 10, 12, 14, 13, 12, 12]


def table(*columns):
    level = np.array(columns, dtype=float).T
    return level, np.isfinite(level)


def value(text, closes=CLOSE, printed=None):
    level, seen = table(closes)
    if printed is not None:
        seen = np.array(printed, dtype=bool)[:, None]
    return evaluate(parse_rule(text), level, seen)[:, 0].tolist()


def same(got, want):
    assert got == pytest.approx(want, rel=1e-12, abs=1e-12, nan_ok=True)


SQ = math.sqrt


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("close", CLOSE),
        ("2.5", [2.5] * 12),
        ("-close", [-c for c in CLOSE]),
        ("close + close - close * 3 / 2", [c / 2 for c in CLOSE]),
        ("close / 2", [c / 2 for c in CLOSE]),
        ("average(close, 3)", [X, X, 11, 34 / 3, 11, 10, 29 / 3, 31 / 3, 12, 13, 13, 37 / 3]),
        ("average(close, 1)", CLOSE),
        ("average(close, 12)", [X] * 11 + [136 / 12]),
        ("average(close, 13)", [X] * 12),
        # deviations from the mean: 10 11 12 -> -1 0 1; 11 12 11 -> -1/3 2/3 -1/3; 9 10 12 -> -4/3 -1/3 5/3
        (
            "stdev(close, 3)",
            [X, X, 1, SQ(1 / 3), 1, 1, SQ(1 / 3), SQ(7 / 3), 2, 1, 1, SQ(1 / 3)],
        ),
        ("stdev(close, 2)", [X] + [abs(b - a) / SQ(2) for a, b in itertools.pairwise(CLOSE)]),
        ("highest(close, 3)", [X, X, 12, 12, 12, 11, 10, 12, 14, 14, 14, 13]),
        ("lowest(close, 3)", [X, X, 10, 11, 10, 9, 9, 9, 10, 12, 12, 12]),
        ("highest(close, 5)", [X, X, X, X, 12, 12, 12, 12, 14, 14, 14, 14]),
        (
            "change(close, 2)",
            [X, X, 0.2, 0, 10 / 12 - 1, 9 / 11 - 1, 0, 12 / 9 - 1, 0.4, 13 / 12 - 1, 12 / 14 - 1, 12 / 13 - 1],
        ),
        ("previous(close, 2)", [X, X, 10, 11, 12, 11, 10, 9, 10, 12, 14, 13]),
        ("previous(close, 12)", [X] * 12),
        ("average(previous(close, 1), 2)", [X, X, 10.5, 11.5, 11.5, 10.5, 9.5, 9.5, 11, 13, 13.5, 12.5]),
        ("abs(close - 1.1 * close)", [c * 0.1 for c in CLOSE]),
        (
            "min(close, average(close, 3))",
            [X, X, 11, 11, 10, 9, 29 / 3, 31 / 3, 12, 13, 12, 12],
        ),
        (
            "max(close, previous(close, 1), lowest(close, 2))",
            [X, 11, 12, 12, 11, 10, 10, 12, 14, 14, 13, 12],
        ),
        ("close < 11 * close / 11", [0] * 12),
        ("close > average(close, 3)", [X, X, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0]),
        ("close < average(close, 3)", [X, X, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1]),
        ("close >= average(close, 3)", [X, X, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0]),
        ("close <= average(close, 3)", [X, X, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1]),
        ("close > 0", [1] * 12),
        ("0 >= close - previous(close, 1)", [X, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1]),
        ("not close > average(close, 3)", [X, X, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1]),
        ("close > previous(close, 1) and close > previous(close, 2)", [X, X, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0]),
        ("close > previous(close, 1) or close > previous(close, 2)", [X, X, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0]),
        ("previous(close > previous(close, 1), 1)", [X, X, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0]),
        # above its 3-day average on days 2, 6, 7, 8: the crossings are where the day before was not
        ("crosses_above(close, average(close, 3))", [X, X, X, 0, 0, 0, 1, 0, 0, 0, 0, 0]),
        # below it on days 3, 4, 5, 10, 11
        ("crosses_below(close, average(close, 3))", [X, X, X, 1, 0, 0, 0, 0, 0, 0, 1, 0]),
        ("crosses_above(close - average(close, 3), 0)", [X, X, X, 0, 0, 0, 1, 0, 0, 0, 0, 0]),
    ],
)  # fmt: skip
def test_by_hand(text, want):
    same(value(text), want)


def test_a_crossing_counts_from_equality():
    assert value("crosses_above(close, previous(close, 1))", [5, 5, 6, 6, 7])[2:] == [1, 0, 1]
    assert value("crosses_below(close, previous(close, 1))", [5, 5, 4, 4, 3])[2:] == [1, 0, 1]


def test_volatility_is_the_yearly_deviation_of_daily_returns():
    closes = [100, 110, 99, 99, 108.9]  # returns 0.1, -0.1, 0, 0.1
    got = value("volatility(3)", closes)
    same(got[:3], [X, X, X])
    # 0.1 -0.1 0: mean 0, squares 0.02 over 2; -0.1 0 0.1: the same
    same(got[3:], [0.1 * SQ(252), 0.1 * SQ(252)])
    same(got, [v * SQ(252) for v in value("stdev(change(close, 1), 3)", closes)])


def test_rsi_by_hand():
    # n = 2: ten changes, the first two averaged, then mean = (mean + change) / 2, worked in fractions
    changes = [1, 1, -1, -1, -1, 1, 2, 2, -1, -1, 0]
    assert np.diff(CLOSE).tolist() == changes
    up, down = 1.0, 0.0  # days 1 and 2
    for up_day, down_day in [(0, 1), (0, 1), (0, 1), (1, 0), (2, 0), (2, 0), (0, 1), (0, 1)]:
        up, down = (up + up_day) / 2, (down + down_day) / 2
    assert (up, down) == (105 / 256, 199 / 256)  # up: 1 .5 .25 .125 .5625 1.28125 1.640625 .8203125 .41015625
    got = value("rsi(2)")
    same(got[:10], [X] * 10)
    assert got[10] == pytest.approx(100 * 105 / 304)
    # the window moves by one: seeded by days 2 and 3, 1 and -1
    up, down = 0.5, 0.5
    for up_day, down_day in [(0, 1), (0, 1), (1, 0), (2, 0), (2, 0), (0, 1), (0, 1), (0, 0)]:
        up, down = (up + up_day) / 2, (down + down_day) / 2
    assert got[11] == pytest.approx(100 * up / (up + down))


def test_rsi_at_its_ends():
    n = RSI_WARMUP * 2 + 1
    assert value("rsi(2)", [100 + i for i in range(n)])[-1] == 100.0
    assert value("rsi(2)", [100 - i for i in range(n)])[-1] == 0.0
    assert value("rsi(2)", [100] * n)[-1] == 50.0
    noise = [100 * (1 + (i % 2) * 1e-14) for i in range(n)]  # the same price, up to the last digits
    assert value("rsi(2)", noise)[-1] == 50.0


# --- what cannot be computed


def test_a_session_without_a_price_is_unknown_even_if_the_level_is_carried():
    printed = [True] * 12
    printed[5] = False
    same(value("close", printed=printed), [10, 11, 12, 11, 10, X, 10, 12, 14, 13, 12, 12])
    got = value("average(close, 3)", printed=printed)
    assert [i for i, v in enumerate(got) if math.isnan(v)] == [0, 1, 5, 6, 7]
    for text, missing in {
        "stdev(close, 3)": [0, 1, 5, 6, 7],
        "highest(close, 3)": [0, 1, 5, 6, 7],
        "lowest(close, 3)": [0, 1, 5, 6, 7],
        "change(close, 3)": [0, 1, 2, 5, 8],
        "previous(close, 3)": [0, 1, 2, 8],
        "volatility(2)": [0, 1, 5, 6, 7],
        "crosses_above(close, 2 * close)": [0, 5, 6],
        "close > 0 and close < 0": [5],
        "close > 0 or close < 0": [5],
        "not close > 0": [5],
        "max(close, 2 * close)": [5],
        "rsi(1)": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    }.items():
        got = value(text, printed=printed)
        assert [i for i, v in enumerate(got) if math.isnan(v)] == missing, text


def test_an_unknown_part_makes_the_condition_unknown():
    # day 0 has no day before: false and unknown, true or unknown are unknown too
    assert math.isnan(value("close < 0 and close > previous(close, 1)")[0])
    assert math.isnan(value("close > 0 or close > previous(close, 1)")[0])


def test_a_division_by_nothing_is_unknown():
    same(value("close / (close - previous(close, 1))", [5, 5, 6]), [X, X, 6])
    same(value("(close - average(close, 3)) / stdev(close, 3)", [7, 7, 7, 8]), [X, X, X, 2 / 3 / SQ(1 / 3)])
    same(value("change(close - previous(close, 1), 1)", [5, 5, 6, 8]), [X, X, X, 1])
    same(value("change(close, 1)", [0, 5]), [X, X])
    same(value("change(close, 1) / 0.00000000001", [4, 5]), [X, 0.25e11])  # a typed number is meant
    same(value("close * 1e308 * 1e308 > close"), [X] * 12)  # an overflow


def test_small_numbers_are_not_equal():
    """Squares of daily returns are near 1e-8: a wide floor would call them all equal."""
    closes = [100, 100.01, 100.02, 100.05]  # returns 1e-4, 1e-4, 3e-4
    square = "change(close, 1) * change(close, 1)"
    same(value(f"{square} > 0", closes), [X, 1, 1, 1])
    assert value(f"{square} > 2 * previous({square}, 1)", closes)[3] == 1
    assert value(f"previous({square}, 1) / ({square})", closes)[3] == pytest.approx(1 / 9, rel=1e-3)
    assert value(f"stdev({square}, 2)", closes)[3] > 0


@pytest.mark.parametrize("typed", ["0.0000000000001", "-0.0000000000001", "(1 / 10000000000000)"])
def test_a_typed_divisor_is_meant_however_small(typed):
    sign = -1 if typed.startswith("-") else 1
    assert value(f"rsi(1) / {typed}", CLOSE)[8] == pytest.approx(sign * 1e15)


def test_a_large_table_stays_quick():
    """Ten seconds is far above what it takes (under a second alone); one pass a day of the window took minutes."""
    level = np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, (3000, 300)), axis=0))
    start = time.perf_counter()
    text = "stdev(close, 1260) > stdev(previous(close, 1), 1260) and rsi(503) > 50"
    got = evaluate(parse_rule(text), level, np.ones(level.shape, dtype=bool))
    assert np.isfinite(got[2520:]).all() and np.isnan(got[:2515]).all()
    assert time.perf_counter() - start < 10


def test_pieces_are_let_go_once_read():
    text = " and ".join(
        [f"close > average(close, {n})" for n in range(2, 50)] + ["close > average(close, 2)"]
    )
    node = parse_rule(text)
    level, _ = table(CLOSE)
    values = rules._Values(level, node)
    most = 0
    compute = values.compute

    def watched(x):
        nonlocal most
        most = max(most, len(values.done))
        return compute(x)

    values.compute = watched
    values.of(node)
    assert not values.done and most <= 3  # close, and the first comparison, read again at the end


@pytest.mark.parametrize("n", [2, 3, 7, 13, 64, 100])
def test_long_windows_against_numpy(n):
    x = 100 * np.exp(np.cumsum(np.random.default_rng(n).normal(0, 0.02, 140)))
    want = {
        "average": np.mean,
        "stdev": lambda w: np.std(w, ddof=1),
        "highest": np.max,
        "lowest": np.min,
    }
    for name, f in want.items():
        got = value(f"{name}(close, {n})", x)
        assert got[n - 1 :] == pytest.approx([f(x[i - n + 1 : i + 1]) for i in range(n - 1, 140)], rel=1e-11)
        assert np.isnan(got[: n - 1]).all()


@pytest.mark.parametrize("n", [1, 2, 3, 14, 20])
def test_rsi_against_wilder_day_by_day(n):
    x = 100 * np.exp(np.cumsum(np.random.default_rng(n).normal(0, 0.02, 140)))
    moves = np.diff(x)
    got = value(f"rsi({n})", x)
    for t in range(5 * n, 140):
        last = moves[t - 5 * n : t]
        up, down = np.maximum(last[:n], 0).mean(), np.maximum(-last[:n], 0).mean()
        for m in last[n:]:
            up, down = (up * (n - 1) + max(m, 0)) / n, (down * (n - 1) + max(-m, 0)) / n
        assert got[t] == pytest.approx(100 * up / (up + down), rel=1e-10)


def test_infinite_or_missing_levels_are_unknown():
    level = np.array([[1.0], [math.inf], [math.nan], [2.0]])
    got = evaluate(parse_rule("close > 0"), level, np.ones((4, 1), dtype=bool))
    same(got[:, 0].tolist(), [1, X, X, 1])


@pytest.mark.parametrize(("raw", "sign"), [([94, 108, 92, 94], 1), ([102, 96, 93, 102], -1)])
def test_equal_prices_stay_equal_through_a_product_of_growths(raw, sign):
    level = [1.0]
    for a, b in itertools.pairwise(raw):
        level.append(level[-1] * (b / a))
    assert (level[3] - level[0]) * sign > 0  # the same price, another last digit
    level.append(level[3] * 1.01)
    for text, want in {
        "close > previous(close, 3)": 0,
        "close < previous(close, 3)": 0,
        "close >= previous(close, 3)": 1,
        "close <= previous(close, 3)": 1,
        "change(close, 3) > 0": 0,
        "change(close, 3) < 0": 0,
        "close - previous(close, 3) > 0": 0,
        "close - previous(close, 3) < 0": 0,
    }.items():
        assert value(text, level)[3] == want, text
    assert math.isnan(value("close / (close - previous(close, 3))", level)[3])
    assert value("close > previous(close, 1)", [1.0, 1.0 + 100 * TIE_TOL])[1] == 1


def test_a_flat_price_has_no_spread():
    flat = [0.1 * 3] * 30
    assert value("stdev(close, 20)", flat)[-1] == 0.0
    assert value("volatility(20)", flat)[-1] == 0.0
    assert value("close < average(close, 20) - 2 * stdev(close, 20)", flat)[-1] == 0.0


# --- the table


def test_names_do_not_mix_and_the_inputs_are_kept():
    a, b = CLOSE, [c * c for c in CLOSE]
    level, printed = table(a, b, [X] * 12)
    before = level.copy()
    for text in ("close", "average(close, 3)", "rsi(2)", "volatility(3)", "close > previous(close, 1)", "3"):
        got = evaluate(parse_rule(text), level, printed)
        assert got.shape == level.shape and got.dtype == float
        for j, column in enumerate((a, b)):
            assert got[:, j].tolist() == pytest.approx(value(text, column), nan_ok=True)
        got[:] = -1.0  # the caller's own copy
    assert np.array_equal(level, before, equal_nan=True)
    assert np.isnan(evaluate(parse_rule("close > 0"), level, printed)[:, 2]).all()


@pytest.mark.parametrize("shape", [(0, 0), (0, 2), (3, 0), (1, 1)])
def test_small_tables(shape):
    level, printed = np.ones(shape), np.ones(shape, dtype=bool)
    for text in ("average(close, 5)", "stdev(close, 5)", "rsi(3)", "volatility(4)", "highest(close, 9)",
                 "previous(close, 2)", "change(close, 1)", "crosses_above(close, 0)"):  # fmt: skip
        got = evaluate(parse_rule(text), level, printed)
        assert got.shape == shape and np.isnan(got).all()


def test_a_table_that_does_not_fit_is_refused():
    node = parse_rule("close")
    with pytest.raises(ValueError, match="alike"):
        evaluate(node, np.ones((3, 2)), np.ones((3, 1), dtype=bool))
    with pytest.raises(ValueError, match="alike"):
        evaluate(node, np.ones(3), np.ones(3, dtype=bool))


# --- only the past, only the look-back, any constant

FORMULAS = [
    "close",
    "average(close, 4)",
    "stdev(close, 4)",
    "highest(close, 5)",
    "lowest(close, 3)",
    "change(close, 3)",
    "previous(close, 2)",
    "volatility(4)",
    "rsi(2)",
    "abs(close - average(close, 3))",
    "min(close, previous(close, 1)) / max(close, previous(close, 4))",
    "(close - average(close, 5)) / stdev(close, 5)",
    "change(close - average(close, 3), 1)",
    "close < average(close, 4) - 1 * stdev(close, 4)",
    "crosses_above(close, average(close, 3))",
    "crosses_below(average(close, 2), average(close, 5))",
    "close >= highest(close, 5) and not rsi(1) < 60",
    "previous(close > average(close, 3), 2) or volatility(3) > 0.5",
    "average(rsi(1), 3) > 50",
]
LEVELS = {"close", "average(close, 4)", "stdev(close, 4)", "highest(close, 5)", "lowest(close, 3)",
          "previous(close, 2)", "abs(close - average(close, 3))"}  # fmt: skip

# few distinct prices, so flat stretches and ties are common; None is a session without a price
prices = st.lists(st.sampled_from([90.0, 97.3, 100.0, 100.1, 103.0, 120.0, None]), min_size=1, max_size=40)


def levels(raw):
    """What the market reader gives: the level carried over a session without a price, and the mask."""
    out, last = [], X
    for p in raw:
        last = p if p is not None else last
        out.append(last)
    return np.array(out)[:, None], np.array([p is not None for p in raw])[:, None]


@pytest.mark.parametrize("text", FORMULAS)
@settings(max_examples=60, deadline=None)
@given(prices, prices)
def test_nothing_later_changes_a_value(text, raw, later):
    node = parse_rule(text)
    alone = evaluate(node, *levels(raw))
    longer = evaluate(node, *levels(raw + later))
    assert np.array_equal(alone, longer[: len(raw)], equal_nan=True)  # to the last bit


@pytest.mark.parametrize("text", FORMULAS)
@settings(max_examples=60, deadline=None)
@given(prices)
def test_a_value_reads_its_lookback_and_nothing_before(text, raw):
    node = parse_rule(text)
    level, printed = levels(raw)
    n = lookback(node)
    full = evaluate(node, level, printed)
    for t in range(n - 1, len(raw)):
        window = slice(t - n + 1, t + 1)
        assert np.array_equal(evaluate(node, level[window], printed[window])[-1], full[t], equal_nan=True)
    assert np.isnan(full[: n - 1]).all()


@pytest.mark.parametrize("text", FORMULAS)
@settings(max_examples=60, deadline=None)
@given(prices, st.floats(1e-6, 1e6))
def test_a_constant_on_the_levels_changes_no_ratio_and_no_condition(text, raw, c):
    node = parse_rule(text)
    level, printed = levels(raw)
    one, other = evaluate(node, level, printed), evaluate(node, level * c, printed)
    want = one * c if text in LEVELS else one
    assert np.array_equal(np.isnan(one), np.isnan(other))
    assert other[:, 0].tolist() == pytest.approx(want[:, 0].tolist(), rel=1e-9, abs=1e-9 * c, nan_ok=True)


@pytest.mark.parametrize(
    ("text", "read"),
    [
        ("close", {0}),
        ("previous(close, 1) > previous(close, 3)", {1, 3}),
        ("average(close, 4)", {0, 1, 2, 3}),
        ("average(previous(close, 2), 3)", {2, 3, 4}),
        ("change(close, 5)", {0, 5}),
        ("volatility(3)", {0, 1, 2, 3}),
        ("crosses_above(close, previous(close, 2))", {0, 1, 2, 3}),
        ("rsi(2)", set(range(11))),
        ("min(close, highest(close, 2)) > 0", {0, 1}),
        ("2", set()),
    ],
)
def test_the_sessions_a_value_reads(text, read):
    """Exactly those: without a price on one of them the value is unknown, and no other day matters."""
    node = parse_rule(text)
    assert sessions_read(node) == read
    n = lookback(node) + 3
    level = 100.0 + np.cumsum(np.random.default_rng(5).normal(size=(n, 1)), axis=0)
    for back in range(n):
        printed = np.ones((n, 1), dtype=bool)
        printed[n - 1 - back] = False
        assert np.isnan(evaluate(node, level, printed)[-1, 0]) == (back in read), back
