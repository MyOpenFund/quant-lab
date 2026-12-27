"""The formula reader: what it reads, what it refuses and where, the canonical text, look-backs, units, words."""

from __future__ import annotations

import ast
import builtins
import pickle
import warnings
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quant_lab.backtest import rules
from quant_lab.backtest.rules import (
    MAX_BRACKETS,
    MAX_CHARS,
    MAX_LOOKBACK,
    MAX_NODES,
    MAX_WINDOW,
    RuleError,
    canonical,
    describe,
    lookback,
    parse_rule,
    unit,
)

LOWER = "close < average(close, 20) - 2 * stdev(close, 20)"


def refused(text, names=None) -> RuleError:
    with pytest.raises(RuleError) as e:
        parse_rule(text, names)
    assert str(e.value).startswith("[bad_rule] ")
    assert e.value.hint
    return e.value


# --- refusals


@pytest.mark.parametrize(
    ("text", "position", "word", "hint"),
    [
        ("__import__('os')", 0, "__import__", "bricks"),
        ("close.real", 5, ".", "not part of a formula"),
        ("close[0]", 5, "[", "previous(close, 1)"),
        ("lambda: 1", 0, "lambda", "bricks"),
        ("open", 0, "open", "close"),
        ("True", 0, "True", "bricks"),
        ("None", 0, "None", "bricks"),
        ("close > 1e999", 8, "1e999", "too large"),
        ("rsi(14) > 1e-999", 10, "1e-999", "too small"),
        ("average(close, -5)", 15, "-5", "whole number from 1 to 1260"),
        ("average(close, 2.5)", 15, "2.5", "whole number from 1 to 1260"),
        ("average(close, 0)", 15, "0", "whole number from 1 to 1260"),
        ("average(close, 1261)", 15, "1261", "whole number from 1 to 1260"),
        ("previous(close, -1)", 16, "-1", "whole number from 1 to 1260"),
        ("average(close, close)", 15, "close", "whole number from 1 to 1260"),
        ("stdev(close, 1)", 13, "1", "whole number from 2 to 1260"),
        ("volatility(1)", 11, "1", "whole number from 2 to 1260"),
        ("close < 400", 8, "400", "close is a level, not a price in dollars"),
        ("400 > close", 0, "400", "close is a level, not a price in dollars"),
        ("avrage(close, 20)", 0, "avrage", "average"),
        ("Close > 0", 0, "Close", "close"),
        ("close > 0 AND close > 0", 10, "AND", "and"),
        ("", 0, None, "empty"),
        ("  \n ", 0, None, "empty"),
        ("(" * 300 + "close" + ")" * 300, MAX_BRACKETS, "(", "brackets"),
        ("(close", 0, "(", "never closed"),
        ("close)", 5, ")", "never opened"),
        ("close >", 7, None, "ends too early"),
        ("close close", 6, "close", "operator"),
        ("average(close 20)", 14, "20", "operator"),
        ("average(close; 20)", 13, ";", "not part of a formula"),
        ("close > 0 # note", 10, "#", "not part of a formula"),
        ("close == 0", 6, "==", ">="),
        ("close != 0", 6, "!=", "> or <"),
        ("close ** 2", 6, "**", "multiply"),
        ("close // 2", 6, "//", "/"),
        ("  (x := 1)", 3, "x", "bricks"),
        ("average(x=close)", 8, "x", "bricks"),
        ("close = 0", 6, "=", ">="),
        ("average(*close)", 8, "*", "value is missing"),
        ("average(**close)", 8, "**", "multiply"),
        ("average", 0, "average", "average(x, n)"),
        ("average(close)", 0, "average", "average(x, n)"),
        ("average(close, 5, 5)", 0, "average", "average(x, n)"),
        ("rsi(close, 14)", 0, "rsi", "rsi(n)"),
        ("volatility()", 0, "volatility", "volatility(n)"),
        ("min(close)", 0, "min", "min(a, b)"),
        ("abs(close, close)", 0, "abs", "abs(x)"),
        ("close(1)", 0, "close", "without brackets"),
        ("2(close)", 1, "(", "operator"),
        ("average(close, 5)(3)", 17, "(", "operator"),
        ("(close, 20)", 6, ",", "comma"),
        ("close, 20", 5, ",", "comma"),
        ("()", 1, ")", "value is missing"),
        ("average(close, 5,)", 17, ")", "value is missing"),
        ("rsi(504) > 50", 0, None, "2,521 sessions back, at most 2,520"),
        ("average(average(close, 1260), 1262)", 30, "1262", "whole number from 1 to 1260"),
        ("previous(previous(close, 1260), 1260)", 0, None, "2,521 sessions back"),
        ("close > < 0", 8, "<", "value is missing"),
        ("close < not close", 8, "not", "cannot be read"),
        ("1 if close > 0 else 2", 2, "if", "bricks"),
        ("0 < rsi(14) < 30", 0, "0 < rsi(14) < 30", "and"),
        ("2close", 0, "2close", "number"),
        ("1_000 < rsi(14)", 0, "1_000", "number"),
        ("0x10 < rsi(14)", 0, "0x10", "number"),
        ("1j", 0, "1j", "number"),
        ("rsi(14) > 007", 10, "007", "number"),
        ("rsi(14) > 1.2.3", 13, ".3", "operator"),
        ("rsi(14) > 0,5", 11, ",", "decimals use a point"),
        ("rsi(14) / 0 > 1", 10, "0", "zero"),
        ("close > 0 \x00", 10, "\x00", "not part of a formula"),
        ("close\\\n> 0", 5, "\\", "not part of a formula"),
        ("\uff43lose > 0", 0, "\uff43", "not part of a formula"),  # a full-width c, which Python reads as c
        ("close > \u0660", 8, "\u0660", "not part of a formula"),  # an Arabic digit
        ("close\u00a0> 0", 5, "\u00a0", "not part of a formula"),
        ("cl\u200bose > 0", 0, "cl", "bricks"),
    ],
)  # fmt: skip
def test_a_refused_text_says_where_what_and_what_to_write(text, position, word, hint):
    e = refused(text)
    assert (e.position, e.word) == (position, word)
    assert hint in e.hint


@pytest.mark.parametrize(
    ("text", "word"),
    [
        ("close + 1", "1"),
        ("1 - close", "1"),
        ("close + rsi(14)", "rsi(14)"),
        ("close > change(close, 5)", "change(close, 5)"),
        ("max(close, 20)", "20"),
        ("min(close, average(close, 5), 0)", "0"),
        ("crosses_above(close, 5)", "5"),
        ("average(close, 5) > 2 * 3", "2 * 3"),
        ("close - 0", "0"),
    ],
)
def test_a_level_never_meets_a_plain_number(text, word):
    e = refused(text)
    assert e.word == word
    assert "close is a level, not a price in dollars" in e.hint


@pytest.mark.parametrize(
    "text",
    [
        "close * close",
        "average(close, 5) * stdev(close, 5)",
        "1 / close",
        "rsi(14) / close",
        "(close > 0) + 1",
        "-(close > 0)",
        "abs(close > 0)",
        "average(close > 0, 5)",
        "change(close > 0, 5)",
        "(close > 0) > (close > 0)",
        "min(close > 0, close > 0)",
        "crosses_above(close > 0, close > 0)",
        "close and close",
        "not close",
        "close > 0 or 1",
    ],
)
def test_an_operation_without_a_meaning_is_refused(text):
    refused(text)


def test_max_of_a_level_and_a_window_offers_the_window_brick():
    assert "highest(x, n)" in refused("max(close, 20)").hint
    assert "lowest(x, n)" in refused("min(close, 20)").hint


@pytest.mark.parametrize("value", [None, 3, True, b"close > 0", ["close"]])
def test_a_text_is_needed(value):
    assert refused(value).position == 0


def test_too_long_or_too_many_pieces():
    assert "2,000" in refused("close > 0" + " " * MAX_CHARS).hint
    assert parse_rule("close > 0" + " " * (MAX_CHARS - 9))
    ones = "+".join(["1"] * 100)  # 100 numbers and 99 additions
    assert parse_rule(ones)
    assert "200" in refused(ones + "+1").hint
    assert "200" in refused("-" * 1500 + "1").hint
    assert "200" in refused("+" * 1500 + "1").hint
    refused("not " * 499 + "1")


def test_definitions_cannot_blow_a_formula_up():
    names = {"a": parse_rule("close + close")}
    for _ in range(5):
        names["a"] = parse_rule("a + a", names)  # doubles each time: 191 pieces after the fifth
    assert "200" in refused("a + a", names).hint
    long = {"x": parse_rule("+".join(["0.1234567890123456"] * 95))}
    assert "2,000" in refused("x + 0.1234567890123456", long).hint
    deep = {"x": parse_rule("abs(" * 40 + "close" + ")" * 40)}
    assert "brackets" in refused("abs(" * 20 + "x" + ")" * 20, deep).hint


def test_python_running_out_of_room_is_a_refusal(monkeypatch):
    for error in (RecursionError, MemoryError, ValueError, OverflowError):

        def boom(*a, error=error, **k):
            raise error("no")

        monkeypatch.setattr(rules.ast, "parse", boom)
        refused("close > 0")


def test_nothing_is_compiled_evaluated_or_imported(monkeypatch):
    real = builtins.compile

    def only_tree(source, filename, mode, flags=0, *a, **k):
        assert flags & ast.PyCF_ONLY_AST
        return real(source, filename, mode, flags, *a, **k)

    def never(*a, **k):
        raise AssertionError("ran something")

    monkeypatch.setattr(builtins, "compile", only_tree)
    monkeypatch.setattr(builtins, "eval", never)
    monkeypatch.setattr(builtins, "exec", never)
    assert parse_rule(LOWER)
    refused("__import__('os').system('true')")
    monkeypatch.undo()
    tree = ast.parse(Path(rules.__file__).read_text(encoding="utf-8"))
    called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert not called & {"eval", "exec", "compile", "__import__", "getattr", "globals", "vars"}


def test_a_long_word_is_cut_in_the_message():
    e = refused("a" * 1500)
    assert len(e.word) == 1500 and len(str(e)) < 600


def test_the_error_travels_between_processes():
    e = refused("close < 400")
    back = pickle.loads(pickle.dumps(e))
    assert (str(back), back.position, back.word, back.hint) == (str(e), e.position, e.word, e.hint)
    assert "character 9" in str(e)


def test_reading_gives_no_python_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        refused("1if close > 0 else 2")
        refused("1(2)")


# --- names


def test_a_name_stands_for_its_formula():
    names = {"middle": parse_rule("average(close, 20)"), "width": parse_rule("2 * stdev(close, 20)")}
    assert parse_rule("close < middle - width", names) == parse_rule(LOWER)
    assert canonical(parse_rule("middle * 2 - (width - middle)", names)) == (
        "average(close, 20) * 2 - (2 * stdev(close, 20) - average(close, 20))"
    )
    assert canonical(parse_rule("average(close, n)", {"n": parse_rule("20")})) == "average(close, 20)"
    e = refused("middle(close, 20)", names)
    assert e.word == "middle" and "without brackets" in e.hint
    assert "middle" in refused("midle > 0", names).hint
    assert refused("average(close, middle)", names).word == "middle"


@pytest.mark.parametrize("name", ["average", "close", "and", "2x", "a b", "", "\u00e9t\u00e9", "lambda"])
def test_a_name_that_cannot_be_used(name):
    refused("close > 0", {name: parse_rule("close")})


# --- canonical text


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("2*stdev( close,20 )", "2 * stdev(close, 20)"),
        ("(2.0 * stdev(close, 20))", "2 * stdev(close, 20)"),
        ("2e0*\n  stdev(close,20.0)", "2 * stdev(close, 20)"),
        ("rsi(14)<.5", "rsi(14) < 0.5"),
        ("rsi(14) < 1e22", "rsi(14) < 1e+22"),
        ("rsi(14) < 1e-7", "rsi(14) < 1e-07"),
        ("(close + close) + close", "close + close + close"),
        ("close + (close + close)", "close + (close + close)"),
        ("close - (close - close)", "close - (close - close)"),
        ("(close * 2) / 3", "close * 2 / 3"),
        ("close / (2 * 3)", "close / (2 * 3)"),
        ("(close + close) * 2", "(close + close) * 2"),
        ("-(close + close)", "-(close + close)"),
        ("(-close) * 2 > 0", "-close * 2 > 0"),
        ("+close > - -close", "close > --close"),
        ("close>0 and(close>0 and close>0)", "close > 0 and close > 0 and close > 0"),
        ("(close>0 or close>0)and not(close>0)", "(close > 0 or close > 0) and not close > 0"),
        ("(close>0 and close>0)or close>0", "close > 0 and close > 0 or close > 0"),
        ("not(close>0 and close>0)", "not (close > 0 and close > 0)"),
        ("max(close,average(close,5),close)", "max(close, average(close, 5), close)"),
    ],
)
def test_canonical(text, want):
    assert canonical(parse_rule(text)) == want
    assert canonical(parse_rule(want)) == want
    assert parse_rule(want) == parse_rule(text)


windows = st.integers(2, 30)
numbers = st.one_of(
    st.sampled_from(["0.5", "2", "3.0", "1e-3"]), st.floats(1e-3, 1e6, allow_nan=False).map(repr)
)
levels = st.recursive(
    st.just("close"),
    lambda x: st.one_of(
        st.tuples(x, st.sampled_from("+-"), x).map(lambda t: f"({t[0]}){t[1]}({t[2]})"),
        st.tuples(numbers, x).map(lambda t: f"{t[0]}*({t[1]})"),
        st.tuples(x, numbers).map(lambda t: f"({t[0]})/{t[1]}"),
        st.tuples(st.sampled_from(["average", "stdev", "highest", "lowest", "previous"]), x, windows).map(
            lambda t: f"{t[0]}({t[1]},{t[2]})"
        ),
        st.tuples(st.sampled_from(["min", "max"]), x, x).map(lambda t: f"{t[0]}({t[1]},{t[2]})"),
        x.map(lambda t: f"abs(-({t}))"),
    ),
    max_leaves=5,
)
conditions = st.recursive(
    st.one_of(
        st.tuples(levels, st.sampled_from(["<", "<=", ">", ">="]), levels).map("".join),
        st.tuples(st.sampled_from(["crosses_above", "crosses_below"]), levels, levels).map(
            lambda t: f"{t[0]}({t[1]},{t[2]})"
        ),
        st.tuples(levels, st.sampled_from(["<", ">"])).map(lambda t: f"{t[0]}{t[1]}0"),
        st.tuples(levels, windows, numbers).map(lambda t: f"change({t[0]},{t[1]})>{t[2]}"),
    ),
    lambda x: st.one_of(
        st.tuples(x, st.sampled_from([" and ", " or "]), x).map(lambda t: f"({t[0]}){t[1]}({t[2]})"),
        x.map(lambda t: f"not ({t})"),
        st.tuples(x, windows).map(lambda t: f"previous({t[0]},{t[1]})"),
    ),
    max_leaves=3,
)


@settings(max_examples=150, deadline=None)
@given(conditions)
def test_the_canonical_text_reads_back_as_itself(text):
    try:
        node = parse_rule(text)
    except RuleError as e:  # only the size may be refused
        assert "200" in e.hint or "2,000" in e.hint
        return
    again = parse_rule(canonical(node))
    assert again == node and canonical(again) == canonical(node)
    assert unit(node) == "condition" and lookback(node) >= 1 and describe(node)


@settings(max_examples=300, deadline=None)
@given(
    st.one_of(
        st.text(max_size=60),
        st.lists(
            st.sampled_from(
                ["close", "average", "rsi", "(", ")", ",", "20", "0", "1e9", "-", "*", "<", ">=", "and", "not",
                 " ", "\n", ".", "[", "'", "lambda", ":", "=", "min", "\\", "#", "{", "\u00e9"]
            ), max_size=20,
        ).map(" ".join),
    )
)  # fmt: skip
def test_any_text_is_read_or_refused_never_anything_else(text):
    try:
        node = parse_rule(text)
    except RuleError as e:
        assert 0 <= e.position <= len(text)
        assert e.word is None or text.find(e.word) >= 0
    else:
        assert parse_rule(canonical(node)) == node


# --- look-back and unit


@pytest.mark.parametrize(
    ("text", "sessions", "kind"),
    [
        ("5", 1, "number"),
        ("close", 1, "level"),
        ("average(close, 20)", 20, "level"),
        ("stdev(close, 20)", 20, "level"),
        ("highest(close, 252)", 252, "level"),
        ("lowest(close, 1)", 1, "level"),
        ("change(close, 5)", 6, "number"),
        ("previous(close, 3)", 4, "level"),
        ("average(previous(close, 1), 20)", 21, "level"),
        ("previous(average(close, 20), 1)", 21, "level"),
        ("crosses_above(close, average(close, 20))", 21, "condition"),
        ("crosses_below(average(close, 50), average(close, 200))", 201, "condition"),
        ("previous(close > average(close, 20), 1)", 21, "condition"),
        ("volatility(20)", 21, "number"),
        ("rsi(14)", 71, "number"),
        ("average(rsi(14), 3)", 73, "number"),
        ("stdev(change(close, 1), 20)", 21, "number"),
        ("max(average(close, 5), lowest(close, 9))", 9, "level"),
        ("abs(close - previous(close, 1))", 2, "level"),
        ("close / average(close, 200) - 1", 200, "number"),
        ("close * (1 + volatility(20)) / 2", 21, "level"),
        ("(1 + volatility(20)) * close", 21, "level"),
        ("close > 0 and not rsi(14) > 70", 71, "condition"),
        ("close - average(close, 20) >= 0.0", 20, "condition"),
        ("0 < close", 1, "condition"),
        ("crosses_above(close - average(close, 20), 0)", 21, "condition"),
        ("rsi(14) > 0", 71, "condition"),
        (f"average(close, {MAX_WINDOW})", 1260, "level"),
        ("previous(previous(close, 1260), 1259)", MAX_LOOKBACK, "level"),
    ],
)
def test_lookback_and_unit(text, sessions, kind):
    node = parse_rule(text)
    assert (lookback(node), unit(node)) == (sessions, kind)


# --- plain words


@pytest.mark.parametrize(
    ("text", "words"),
    [
        (LOWER, "the price is below its 20-day average minus 2 times its 20-day standard deviation"),
        ("close", "the price"),
        ("average(close, 20)", "the 20-day average of the price"),
        ("stdev(close, 20)", "the 20-day standard deviation of the price"),
        ("close >= highest(close, 252)", "the price is at or above its 252-day high"),
        ("close <= 1.05 * lowest(close, 10)", "the price is at or below 1.05 times its 10-day low"),
        ("change(close, 5)", "the 5-day change of the price"),
        ("change(close, 1) < -0.03", "the 1-day change of the price is below -3 %"),
        ("0.07 <= change(close, 5)", "7 % is at or below the 5-day change of the price"),
        ("volatility(20) > 0.255", "the 20-day annualised volatility of the price is above 25.5 %"),
        ("rsi(14) < 30", "the 14-day RSI of the price is below 30"),
        ("close > previous(close, 1)", "the price is above the price 1 day earlier"),
        ("close > previous(highest(close, 20), 5)", "the price is above its 20-day high 5 days earlier"),
        (
            "previous(close - average(close, 5), 2)",
            "(the price minus its 5-day average) 2 days earlier",
        ),
        ("previous(rsi(14) < 30, 1)", "(the 14-day RSI of the price is below 30) 1 day earlier"),
        ("crosses_above(close, average(close, 20))", "the price crosses above its 20-day average"),
        (
            "crosses_below(average(close, 50), average(close, 200))",
            "the 50-day average of the price crosses below the 200-day average of the price",
        ),
        (
            "average(close - previous(close, 1), 5)",
            "the 5-day average of (the price minus the price 1 day earlier)",
        ),
        ("average(rsi(14), 3)", "the 3-day average of (the 14-day RSI of the price)"),
        ("abs(change(close, 1))", "the size of (the 1-day change of the price)"),
        (
            "min(close, average(close, 5), lowest(close, 9))",
            "the smallest of (the price, its 5-day average, its 9-day low)",
        ),
        (
            "rsi(14) > 70 and average(close, 20) > average(close, 50)",
            (
                "the 14-day RSI of the price is above 70, and the 20-day average of the price is above the 50-day "
                "average of the price"
            ),
        ),
        (
            "change(close, 20) > 0 and stdev(close, 20) > previous(stdev(close, 20), 1)",
            (
                "the 20-day change of the price is above 0, and the 20-day standard deviation of the price is "
                "above the 20-day standard deviation of the price 1 day earlier"
            ),
        ),
        (
            "close > average(close, 5) and close > average(close, 9)",
            "the price is above its 5-day average, and the price is above its 9-day average",
        ),
        (
            "average(close - previous(close, 1), 5) > average(close, 20)",
            (
                "the 5-day average of (the price minus the price 1 day earlier) is above the 20-day average of "
                "the price"
            ),
        ),
        (
            "previous(close, 1) > average(close, 20)",
            "the price 1 day earlier is above the 20-day average of the price",
        ),
        (
            "close > (average(close, 5) + average(close, 9)) / 2",
            "the price is above (its 5-day average plus its 9-day average) divided by 2",
        ),
        (
            "max(close, 2 * close) > average(close, 9)",
            "the largest of (the price, 2 times the price) is above the 9-day average of the price",
        ),
        (
            "change(close, 5) > max(0.02, volatility(20))",
            (
                "the 5-day change of the price is above the largest of (2 %, the 20-day annualised volatility of the "
                "price)"
            ),
        ),
        (
            "min(change(close, 5), 0.05) > -0.1",
            "the smallest of (the 5-day change of the price, 5 %) is above -10 %",
        ),
        (
            "max(0.02, 0.03) < abs(change(close, 1))",
            "the largest of (2 %, 3 %) is below the size of (the 1-day change of the price)",
        ),
        ("crosses_above(change(close, 20), 0.05)", "the 20-day change of the price crosses above 5 %"),
        (
            "average(volatility(5), 3) > 0.2",
            "the 3-day average of (the 5-day annualised volatility of the price) is above 20 %",
        ),
        ("max(rsi(2), 0.05) > 0.5", "the largest of (the 2-day RSI of the price, 0.05) is above 0.5"),
        ("rsi(14) < 30.123456789", "the 14-day RSI of the price is below about 30.1235"),
        ("change(close, 1) > 0.0123456789", "the 1-day change of the price is above about 1.23457 %"),
        ("rsi(14) * 1234567 > 0", "the 14-day RSI of the price times 1234567 is above 0"),
        ("max(rsi(2), 5)", "the largest of (the 2-day RSI of the price, 5)"),
        ("close / average(close, 200) - 1", "the price divided by its 200-day average minus 1"),
        ("(close + close) / 2", "(the price plus the price) divided by 2"),
        ("-close", "minus the price"),
        ("-(close + close)", "minus (the price plus the price)"),
        (
            "close > average(close, 200) and (rsi(2) < 10 or not rsi(14) > 70)",
            (
                "the price is above its 200-day average, and (the 2-day RSI of the price is below 10, "
                "or it is not true that (the 14-day RSI of the price is above 70))"
            ),
        ),
        ("close > 0 or close < 0", "the price is above 0, or the price is below 0"),
    ],
)
def test_plain_words(text, words):
    assert describe(parse_rule(text)) == words


def test_the_limits():
    assert (MAX_CHARS, MAX_NODES, MAX_WINDOW, MAX_BRACKETS, MAX_LOOKBACK) == (2000, 200, 1260, 50, 2520)
