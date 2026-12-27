"""Signals written as formulas: read, checked, computed and said in plain words; the text is never run.

``parse_rule(text, names)`` reads one formula into a tree of the nodes below. The text goes through two
readers: a scan that knows every allowed word and sign (anything else stops there, with its place), then
Python's own grammar for the shape (``ast.parse``, which builds a tree and runs nothing), whose nodes are
translated one kind at a time, any other kind being refused. ``names`` are formulas already read; each is put in
the place of its name, so the tree, its limits and its canonical text never depend on names. A refusal is a
``RuleError``: ``position`` (from 0), ``word`` and ``hint`` (what to write instead).

**The bricks.** ``close`` is the total-return level. Over the last ``n`` sessions, today included:
``average(x, n)``, ``stdev(x, n)`` (ddof 1), ``highest(x, n)``, ``lowest(x, n)``, ``change(x, n)`` (today over
``n`` sessions ago, minus 1), ``volatility(n)`` (the standard deviation of the ``n`` daily returns, a year) and
``rsi(n)`` (Wilder). ``previous(x, n)`` is ``x`` as it was ``n`` sessions ago; no brick reads a later session.
``crosses_above(a, b)`` is true on the day ``a`` is above ``b`` and was not the day before. Then ``+ - * /``,
``< <= > >=``, ``and or not``, ``abs``, ``min``, ``max``, numbers and brackets.

**Units.** A formula is a *level*, a *number* or a *condition*. The level is rebased in every window, so only
what stays the same when all the levels are multiplied by one constant has a meaning: a level never meets a
number in a sum, a comparison, ``min`` or ``max`` (``close < 400``), but for a comparison with the literal 0, and
two levels are divided, not multiplied.

**Values** (``evaluate``): sessions x names, a condition as 1.0 or 0.0. NaN is "cannot be computed": a session
without a price, a window that holds one or reaches before the first session, a division by zero. It spreads
through every operation, ``and`` and ``or`` included, so an unknown part never gives an answer. Each value is
computed from its own last ``lookback(node)`` sessions alone, in the same order whatever was read before them, so it
does not depend on how much history the caller read nor on any later session.

**Ties.** The level is a product of growths, so two equal prices can differ in the last digits. Two values closer than
``TIE_TOL`` times their size (for levels, at least the highest level of the comparison's look-back), or two numbers
closer than ``TIE_FLOOR``, are equal: ``>`` is false and ``>=`` true, a standard deviation or a computed divisor that
small is 0. A divisor that reads no price is what was typed, however small.

**One formula, one text.** ``canonical`` settles spaces, brackets that change nothing and the way numbers are
written, not algebra: ``a < b`` and ``b > a``, or ``2 * x`` and ``x * 2``, are two formulas, and two tries.
"""

from __future__ import annotations

import ast
import difflib
import keyword
import math
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

import numpy as np

from quant_lab.backtest.metrics import PERIODS_PER_YEAR

__all__ = [
    "BRICKS",
    "MAX_BRACKETS",
    "MAX_CHARS",
    "MAX_DEFINITIONS",
    "MAX_LOOKBACK",
    "MAX_NODES",
    "MAX_WINDOW",
    "RSI_WARMUP",
    "TIE_FLOOR",
    "TIE_TOL",
    "Binary",
    "Boolean",
    "Call",
    "Close",
    "Compare",
    "Negative",
    "Node",
    "Not",
    "Number",
    "RuleError",
    "canonical",
    "describe",
    "evaluate",
    "lookback",
    "parse_rule",
    "read_definitions",
    "reads_price",
    "sessions_read",
    "unit",
]

# The longest formula, in characters, as typed and once its names are written out.
MAX_CHARS = 2000
# The most pieces (numbers, bricks, operators) in a formula, names written out.
MAX_NODES = 200
# The longest window, in sessions (five years).
MAX_WINDOW = 1260
# The most sessions one value may read, windows inside windows added up [OURS: ten years; nested windows would
# otherwise ask for more history than any market has, and for hours of work].
MAX_LOOKBACK = 2 * MAX_WINDOW
# The deepest brackets [OURS: Python's grammar gives up between about 100 and 200 by version; a fixed bound far
# below reads the same formulas everywhere].
MAX_BRACKETS = 50
# The most formulas named in one rule [OURS: far above any readable rule, so a hostile sheet stays cheap to refuse].
MAX_DEFINITIONS = 50
# ``rsi(n)`` smooths exactly the last RSI_WARMUP * n changes, the first n of them averaged as the seed [OURS:
# Wilder's smoothing never forgets, so without a bound the value would depend on how much history was read; at 5
# the seed weighs about 2 % of the value].
RSI_WARMUP = 5
# Two values closer than this share of their size are equal (see the module docstring) [OURS: a level product of
# thousands of growths carries an error near 1e-13; prices differ by 1e-6 or more].
TIE_TOL = 1e-9
# Two plain numbers closer than this are equal whatever their size, so that a change of 0 is 0 [OURS: above the
# error of a level product, far below the square of a small daily return, about 1e-8].
TIE_FLOOR = 1e-12
# A refused word is cut to this many characters in the message [OURS: enough to find it in the text].
WORD_SHOWN = 40

Unit = Literal["level", "number", "condition"]


class RuleError(ValueError):
    """``[bad_rule]``: a formula refused, with the place (from 0), the word there and what to write instead."""

    code = "bad_rule"

    def __init__(self, position: int, word: str | None, hint: str) -> None:
        self.position, self.word, self.hint = position, word, hint
        shown = "" if word is None else word if len(word) <= WORD_SHOWN else word[: WORD_SHOWN - 3] + "..."
        where = f"at character {position + 1}" + (f", {shown!r}" if word is not None else "")
        super().__init__(f"[{self.code}] {where}: {hint}")

    def __reduce__(self):
        return (type(self), (self.position, self.word, self.hint))


# --- the tree


@dataclass(frozen=True, slots=True)
class Node:
    """One piece of a formula; equal trees are the same formula."""


@dataclass(frozen=True, slots=True)
class Number(Node):
    value: float


@dataclass(frozen=True, slots=True)
class Close(Node):
    """The total-return level."""


@dataclass(frozen=True, slots=True)
class Negative(Node):
    x: Node


@dataclass(frozen=True, slots=True)
class Binary(Node):
    op: str  # + - * /
    a: Node
    b: Node


@dataclass(frozen=True, slots=True)
class Compare(Node):
    op: str  # < <= > >=
    a: Node
    b: Node


@dataclass(frozen=True, slots=True)
class Not(Node):
    x: Node


@dataclass(frozen=True, slots=True)
class Boolean(Node):
    op: str  # and, or
    items: tuple[Node, ...]  # two or more, none a Boolean of the same op


@dataclass(frozen=True, slots=True)
class Call(Node):
    """A brick written with brackets; ``n`` its window, None for a brick without one."""

    name: str
    args: tuple[Node, ...]
    n: int | None = None


@dataclass(frozen=True, slots=True)
class _Brick:
    usage: str
    args: int  # formulas before the window; for min and max, at least that many
    min_window: int | None  # None: no window
    many: bool = False


_BRICKS: dict[str, _Brick] = {
    "average": _Brick("average(x, n)", 1, 1),
    "stdev": _Brick("stdev(x, n)", 1, 2),  # ddof 1: one value has no standard deviation
    "highest": _Brick("highest(x, n)", 1, 1),
    "lowest": _Brick("lowest(x, n)", 1, 1),
    "change": _Brick("change(x, n)", 1, 1),
    "volatility": _Brick("volatility(n)", 0, 2),
    "rsi": _Brick("rsi(n)", 0, 1),
    "previous": _Brick("previous(x, n)", 1, 1),
    "crosses_above": _Brick("crosses_above(a, b)", 2, None),
    "crosses_below": _Brick("crosses_below(a, b)", 2, None),
    "abs": _Brick("abs(x)", 1, None),
    "min": _Brick("min(a, b)", 2, None, many=True),
    "max": _Brick("max(a, b)", 2, None, many=True),
}
BRICKS: tuple[str, ...] = ("close", *_BRICKS)
"""Every word a formula may use beside ``and``, ``or``, ``not`` and its own names."""

_CROSSES = ("crosses_above", "crosses_below")
_WORDS = ("and", "or", "not")
# Words people try, and what says the same here.
_ALIASES = {
    "open": "only close is available", "high": "only close is available: highest(close, n) is its highest",
    "low": "only close is available: lowest(close, n) is its lowest", "volume": "only close is available",
    "price": "write close", "sma": "write average(x, n)", "ma": "write average(x, n)",
    "mean": "write average(x, n)", "std": "write stdev(x, n)", "returns": "write change(close, 1)",
    "lag": "write previous(x, n)", "shift": "write previous(x, n)",
}  # fmt: skip
_LEVEL_HINT = (
    "close is a level, not a price in dollars: it is rebased in every window, so a fixed number means nothing "
    "beside it; use another level such as average(close, 20), or a ratio such as close / average(close, 20)"
)


# --- the scan: every word and sign, before Python's grammar sees the text

_SPACES = str.maketrans("\t\r\n", "   ")
_TOKEN = re.compile(
    r"(?P<number>(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)"
    r"|(?P<word>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<sign>\*\*|//|==|!=|<>|<=|>=|:=|[-+*/<>=(),])"
)
_STUCK = re.compile(r"[A-Za-z0-9_]*")
_USED = re.compile(r"(?<![A-Za-z0-9_.])[A-Za-z_][A-Za-z0-9_]*")  # the words of a text, not the e of 1e5
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NO_SIGN = {
    "**": "there is no power: multiply the value by itself",
    "//": "write / to divide",
    "==": "write >= or <=: two prices are hardly ever equal",
    "!=": "write > or <: two prices are hardly ever equal",
    "<>": "write > or <: two prices are hardly ever equal",
    "=": "write >= or <= to compare",
    ":=": "write >= or <= to compare",
}


def _unknown(word: str, names: Mapping[str, Node]) -> str:
    known = [*BRICKS, *_WORDS, *names]
    if word.lower() in _ALIASES:
        return _ALIASES[word.lower()]
    close = difflib.get_close_matches(word.lower()[:WORD_SHOWN], known, n=1)
    if close:
        return f"unknown word; did you mean {close[0]}?"
    return "unknown word; the bricks are " + ", ".join(BRICKS)


def _scan(text: str, names: Mapping[str, Node]) -> None:
    """Refuse any word, sign or order of words that no formula has. ``text`` keeps its positions."""
    opened: list[tuple[int, bool]] = []  # the place of each open bracket, and whether it is a brick's
    want = True  # a value is expected next
    before = ""  # the piece just before
    i = 0
    while i < len(text):
        if text[i] == " ":
            i += 1
            continue
        m = _TOKEN.match(text, i)
        if m is None:
            hint = f"{text[i]!r} is not part of a formula"
            raise RuleError(i, text[i], hint + ("; write previous(close, 1)" if text[i] == "[" else ""))
        word, kind = m.group(), m.lastgroup
        if kind == "number":
            stuck = _STUCK.match(text, m.end()).group()
            if stuck or re.fullmatch(r"0[0-9]+", word):
                raise RuleError(i, word + stuck, "not a number; write it as 1000, 0.5 or 1e-3")
            value = float(word)
            if not math.isfinite(value):
                raise RuleError(i, word, "the number is too large")
            if value == 0.0 and re.search(r"[1-9]", re.split("[eE]", word)[0]):
                raise RuleError(i, word, "the number is too small")
        elif kind == "word" and word not in BRICKS and word not in _WORDS and word not in names:
            raise RuleError(i, word, _unknown(word, names))
        elif kind == "sign" and word in _NO_SIGN:
            raise RuleError(i, word, _NO_SIGN[word])

        value_first = kind == "number" or (kind == "word" and word not in ("and", "or"))
        if word == "(":
            call = _NAME.fullmatch(before) is not None and before not in _WORDS
            if not want and not call:
                raise RuleError(i, word, "an operator is missing before it, such as * or and")
            opened.append((i, call))
            if len(opened) > MAX_BRACKETS:
                raise RuleError(i, word, f"at most {MAX_BRACKETS} brackets inside one another")
            want = True
        elif word == ")":
            if not opened:
                raise RuleError(i, word, "this bracket was never opened")
            if want and not (opened[-1][1] and before == "("):
                raise RuleError(i, word, "a value is missing before it")
            opened.pop()
            want = False
        elif value_first:
            if not want:
                raise RuleError(i, word, "an operator is missing before it, such as * or and")
            want = word == "not"
        elif word in "+-" and want:
            pass
        else:
            if want:
                raise RuleError(i, word, "a value is missing before it")
            if word == "," and not (opened and opened[-1][1]):
                raise RuleError(i, word, "a comma only separates the values of a brick; decimals use a point")
            want = True
        before = word
        i = m.end()
    if opened:
        raise RuleError(opened[-1][0], "(", "this bracket is never closed")
    if want:
        raise RuleError(len(text), None, "the formula ends too early: a value is missing")


# --- from Python's tree to ours

_BINARY = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
_COMPARE = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}


class _Reader:
    """Translates the allowed nodes and checks their units; each check names the piece at fault."""

    def __init__(self, text: str, names: Mapping[str, Node]) -> None:
        self.text, self.names, self.count = text, names, 0

    def fail(self, at: ast.expr, hint: str, word: str | None = None) -> RuleError:
        i = at.col_offset
        return RuleError(i, word if word is not None else self.text[i : at.end_col_offset], hint)

    def add(self, at: ast.expr, k: int = 1) -> None:
        self.count += k
        if self.count > MAX_NODES:
            raise self.fail(at, f"the formula is too long: at most {MAX_NODES} pieces, names written out")

    def read(self, at: ast.expr) -> Node:
        if isinstance(at, ast.Name) and at.id in self.names:
            node = self.names[at.id]
            self.add(at, _size(node))
            return node
        self.add(at)
        if isinstance(at, ast.Constant) and type(at.value) in (int, float):
            return Number(float(at.value))
        if isinstance(at, ast.Name):
            if at.id == "close":
                return Close()
            if at.id in _BRICKS:
                raise self.fail(at, f"write {_BRICKS[at.id].usage}")
        if isinstance(at, ast.UnaryOp):
            return self.unary(at)
        if isinstance(at, ast.BinOp) and type(at.op) in _BINARY:
            return self.binary(at)
        if isinstance(at, ast.Compare) and all(type(o) in _COMPARE for o in at.ops):
            if len(at.ops) > 1:
                raise self.fail(at, "compare two values at a time: write a < b and b < c")
            a, b = self.read(at.left), self.read(at.comparators[0])
            self.alike(at.left, a, at.comparators[0], b, zero=True)
            return Compare(_COMPARE[type(at.ops[0])], a, b)
        if isinstance(at, ast.BoolOp):
            return self.boolean(at)
        if isinstance(at, ast.Call) and isinstance(at.func, ast.Name) and not at.keywords:
            return self.call(at, at.func.id)
        raise self.fail(at, "this is not part of a formula")

    def value(self, at: ast.expr) -> Node:
        """A level or a number."""
        node = self.read(at)
        if unit(node) == "condition":
            raise self.fail(at, "this is true or false, and a level or a number is needed here")
        return node

    def condition(self, at: ast.expr) -> Node:
        node = self.read(at)
        if unit(node) != "condition":
            raise self.fail(at, "a condition is needed here, such as close > average(close, 20)")
        return node

    def alike(self, at_a: ast.expr, a: Node, at_b: ast.expr, b: Node, *, zero: bool, extra: str = "") -> None:
        """Two levels or two numbers; with ``zero``, the literal 0 stands beside a level too."""
        for at, node in ((at_a, a), (at_b, b)):
            if unit(node) == "condition":
                raise self.fail(at, "this is true or false, and a level or a number is needed here")
        if unit(a) == unit(b) or (zero and (_is_zero(a) or _is_zero(b))):
            return
        raise self.fail(at_a if unit(a) == "number" else at_b, _LEVEL_HINT + extra)

    def unary(self, at: ast.UnaryOp) -> Node:
        if isinstance(at.op, ast.Not):
            return Not(self.condition(at.operand))
        if isinstance(at.op, ast.USub):
            return Negative(self.value(at.operand))
        if isinstance(at.op, ast.UAdd):
            return self.value(at.operand)
        raise self.fail(at, "this is not part of a formula")

    def binary(self, at: ast.BinOp) -> Node:
        op = _BINARY[type(at.op)]
        a, b = self.value(at.left), self.value(at.right)
        if op in "+-":
            self.alike(at.left, a, at.right, b, zero=False)
        elif op == "*" and unit(a) == unit(b) == "level":
            raise self.fail(at, "a level times a level means nothing: divide one by the other")
        elif op == "/":
            if unit(a) == "number" and unit(b) == "level":
                raise self.fail(at, "a number divided by a level means nothing: " + _LEVEL_HINT)
            if _is_zero(b):
                raise self.fail(at.right, "a division by zero")
        return Binary(op, a, b)

    def boolean(self, at: ast.BoolOp) -> Node:
        op = "and" if isinstance(at.op, ast.And) else "or"
        items: list[Node] = []
        for v in at.values:
            node = self.condition(v)
            items.extend(node.items if isinstance(node, Boolean) and node.op == op else (node,))
        return Boolean(op, tuple(items))

    def call(self, at: ast.Call, name: str) -> Node:
        brick = _BRICKS.get(name)
        if brick is None:
            raise self.fail(at, f"write {name} without brackets", name)
        given, wanted = len(at.args), brick.args + (brick.min_window is not None)
        if given < wanted or (given > wanted and not brick.many):
            raise self.fail(at, f"write {brick.usage}", name)
        if brick.min_window is not None:
            *formulas, last = at.args
            n = self.window(last, brick.min_window)
        else:
            formulas, n = at.args, None
        # ``previous`` also looks back at a condition; the others need a level or a number
        args = tuple(self.read(x) if name == "previous" else self.value(x) for x in formulas)
        if len(args) > 1:
            extra = {"min": "; lowest(x, n) reads the last n sessions",
                     "max": "; highest(x, n) reads the last n sessions"}.get(name, "")  # fmt: skip
            level = next((i for i, x in enumerate(args) if unit(x) == "level"), 0)
            for i, x in enumerate(args):
                self.alike(formulas[level], args[level], formulas[i], x, zero=name in _CROSSES, extra=extra)
        return Call(name, args, n)

    def window(self, at: ast.expr, least: int) -> int:
        node = self.names.get(at.id) if isinstance(at, ast.Name) else None
        value = node.value if isinstance(node, Number) else at.value if isinstance(at, ast.Constant) else None
        if type(value) not in (int, float) or value != int(value) or not least <= value <= MAX_WINDOW:
            raise self.fail(at, f"the window is a whole number from {least} to {MAX_WINDOW} sessions")
        return int(value)


def _check_name(name: str) -> None:
    ok = isinstance(name, str) and _NAME.fullmatch(name) and not keyword.iskeyword(name)
    if not ok or name in BRICKS:
        raise RuleError(0, str(name), "a name is letters, digits and _, and not a word formulas already use")


def parse_rule(text: str, names: Mapping[str, Node] | None = None) -> Node:
    """The tree of one formula, or a ``RuleError``. ``names``: formulas already read, by the name that stands for
    them in ``text``; a name is letters, digits and ``_``, and no brick."""
    names = dict(names or {})
    if not isinstance(text, str):
        raise RuleError(0, None, "a formula is a text, such as close > average(close, 20)")
    for name in names:
        _check_name(name)
    if len(text) > MAX_CHARS:
        raise RuleError(MAX_CHARS, None, f"the formula is too long: at most {MAX_CHARS:,} characters")
    flat = text.translate(_SPACES)
    body = flat.strip(" ")
    if not body:
        raise RuleError(0, None, "the formula is empty")
    _scan(flat, names)
    # after the scan the text is plain ASCII on one line, so a column is a position; the spaces in front go, since
    # Python's grammar calls them an indent
    start = len(flat) - len(flat.lstrip(" "))
    try:
        tree = ast.parse(body, mode="eval")
        node = _Reader(body, names).read(tree.body)
    except RuleError as e:
        raise RuleError(e.position + start, e.word, e.hint) from None
    except SyntaxError as e:
        at = min(max((e.offset or 1) - 1, 0), len(body))
        found = _TOKEN.match(body, at)
        raise RuleError(
            at + start, found.group() if found else None, "the formula cannot be read here"
        ) from None
    except (RecursionError, MemoryError, ValueError, OverflowError):
        raise RuleError(0, None, f"the formula is too long: at most {MAX_NODES} pieces") from None
    if (sessions := lookback(node)) > MAX_LOOKBACK:
        hint = f"the formula reads {sessions:,} sessions back, at most {MAX_LOOKBACK:,}: use shorter windows"
        raise RuleError(0, None, hint)
    written = canonical(node)
    if len(written) > MAX_CHARS:
        hint = f"the formula is too long once written out: at most {MAX_CHARS:,} characters"
        raise RuleError(0, None, hint)
    depth = deepest = 0
    for c in written:
        depth += (c == "(") - (c == ")")
        deepest = max(deepest, depth)
    if deepest > MAX_BRACKETS:
        hint = f"at most {MAX_BRACKETS} brackets inside one another, names written out"
        raise RuleError(0, None, hint)
    return node


def read_definitions(texts: Mapping[str, str]) -> dict[str, Node]:
    """Formulas that name one another, in any order: the ``names`` of ``parse_rule``. A name formulas already use, or
    names that lead back to themselves, are refused; the message starts with the name."""
    if len(texts) > MAX_DEFINITIONS:
        raise ValueError(f"define: [bad_rule] at most {MAX_DEFINITIONS} names")
    needs: dict[str, set[str]] = {}
    for name, text in texts.items():
        try:
            _check_name(name)
        except RuleError as e:
            raise ValueError(f"define: {e}") from None
        needs[name] = {w for w in _USED.findall(text) if w in texts}
    read: dict[str, Node] = {}
    while needs:
        ready = [name for name, used in needs.items() if used <= read.keys()]
        if not ready:
            raise ValueError(f"define: [bad_rule] these names lead back to themselves: {', '.join(needs)}")
        for name in ready:
            del needs[name]
            try:
                read[name] = parse_rule(texts[name], read)
            except RuleError as e:
                raise ValueError(f"define.{name}: {e}") from None
    return read


# --- what a tree says of itself


def _parts(node: Node) -> tuple[Node, ...]:
    if isinstance(node, (Negative, Not)):
        return (node.x,)
    if isinstance(node, (Binary, Compare)):
        return (node.a, node.b)
    if isinstance(node, Boolean):
        return node.items
    if isinstance(node, Call):
        return node.args
    return ()


def _size(node: Node) -> int:
    return 1 + sum(_size(x) for x in _parts(node))


def _is_zero(node: Node) -> bool:
    return isinstance(node, Number) and node.value == 0.0


def reads_price(node: Node) -> bool:
    """Whether the formula depends on the price at all; ``1 > 0`` does not."""
    if isinstance(node, Close) or (isinstance(node, Call) and not node.args):
        return True
    return any(reads_price(x) for x in _parts(node))


def unit(node: Node) -> Unit:
    """What the formula is: a *level* (moves with the rebased price), a *number* or a *condition*."""
    if isinstance(node, (Compare, Not, Boolean)):
        return "condition"
    if isinstance(node, Close):
        return "level"
    if isinstance(node, Number):
        return "number"
    if isinstance(node, Negative):
        return unit(node.x)
    if isinstance(node, Binary):
        a, b = unit(node.a), unit(node.b)
        if node.op == "/":
            return "level" if (a, b) == ("level", "number") else "number"
        return "level" if "level" in (a, b) else "number"
    if node.name in _CROSSES:
        return "condition"
    return "number" if node.name in ("change", "volatility", "rsi") else unit(node.args[0])


def lookback(node: Node) -> int:
    """The sessions the value at a day reads, that day included (at least 1)."""
    inner = max((lookback(x) for x in _parts(node)), default=1)
    if not isinstance(node, Call):
        return inner
    if node.name in _CROSSES:
        return inner + 1
    if node.n is None:
        return inner
    if node.name == "volatility":
        return node.n + 1
    if node.name == "rsi":
        return RSI_WARMUP * node.n + 1
    return inner + (node.n if node.name in ("change", "previous") else node.n - 1)


def sessions_read(node: Node) -> frozenset[int]:
    """The sessions the value at a day reads a price of, as days back (0: that day). Without a price on one of them the
    value is unknown (NaN); a price missing on any other day changes nothing."""
    if isinstance(node, Close):
        return frozenset({0})
    inner = frozenset().union(*(sessions_read(x) for x in _parts(node)))
    if not isinstance(node, Call):
        return inner
    if node.name in _CROSSES:
        back = (0, 1)
    elif node.n is None:
        return inner
    elif node.name == "volatility":
        return frozenset(range(node.n + 1))
    elif node.name == "rsi":
        return frozenset(range(RSI_WARMUP * node.n + 1))
    elif node.name == "previous":
        back = (node.n,)
    elif node.name == "change":
        back = (0, node.n)
    else:
        back = range(node.n)
    return frozenset(i + k for i in inner for k in back)


def _figure(value: float) -> str:
    """The shortest text that reads back as the same number; 2 and 2.0 are both ``2``."""
    return str(int(value)) if value.is_integer() and abs(value) < 1e15 else repr(value)


def _binds(node: Node) -> int:
    """How tightly a piece holds together: brackets go around one that holds less than its place asks."""
    if isinstance(node, Boolean):
        return 1 if node.op == "or" else 2
    if isinstance(node, Not):
        return 3
    if isinstance(node, Compare):
        return 4
    if isinstance(node, Binary):
        return 5 if node.op in "+-" else 6
    return 7 if isinstance(node, Negative) else 8


def canonical(node: Node) -> str:
    """The one text of a formula: single spaces, the fewest brackets, the shortest numbers. Reading it gives
    ``node`` back."""

    def at_least(x: Node, level: int) -> str:
        return canonical(x) if _binds(x) >= level else f"({canonical(x)})"

    if isinstance(node, Number):
        return _figure(node.value)
    if isinstance(node, Close):
        return "close"
    if isinstance(node, Negative):
        return "-" + at_least(node.x, 7)
    if isinstance(node, Not):
        return "not " + at_least(node.x, 3)
    if isinstance(node, Binary):
        here = _binds(node)
        return f"{at_least(node.a, here)} {node.op} {at_least(node.b, here + 1)}"
    if isinstance(node, Compare):
        return f"{at_least(node.a, 5)} {node.op} {at_least(node.b, 5)}"
    if isinstance(node, Boolean):
        return f" {node.op} ".join([at_least(x, _binds(node) + 1) for x in node.items])
    inside = [canonical(x) for x in node.args]
    return f"{node.name}({', '.join(inside if node.n is None else [*inside, str(node.n)])})"


# --- plain words

_SAID = {"+": "plus", "-": "minus", "*": "times", "/": "divided by"}
_COMPARED = {"<": "is below", "<=": "is at or below", ">": "is above", ">=": "is at or above"}
_WINDOWED = {
    "average": "{n}-day average",
    "stdev": "{n}-day standard deviation",
    "highest": "{n}-day high",
    "lowest": "{n}-day low",
    "change": "{n}-day change",
    "volatility": "{n}-day annualised volatility",
    "rsi": "{n}-day RSI",
}


def describe(node: Node) -> str:
    """The formula in plain English, made from the tree alone. "its" stands for the price only after "the price" on
    its own, in the same condition and the same brackets; brackets show the grouping wherever words alone would
    leave a doubt."""
    return _Words().say(node)


class _Words:
    def __init__(self) -> None:
        self.named = False  # "the price" was said on its own, so "its" can only mean the price

    def apart(self, node: Node) -> str:
        """What is said inside is forgotten outside."""
        named = self.named
        said = self.say(node)
        self.named = named
        return said

    def group(self, node: Node) -> str:
        """In brackets, unless it is a single thing."""
        alone = isinstance(node, (Number, Close)) or _signed(node) is not None
        return self.say(node) if alone else f"({self.apart(node)})"

    def of_price(self, what: str) -> str:
        return f"its {what}" if self.named else f"the {what} of the price"

    def say(self, node: Node) -> str:
        if (value := _signed(node)) is not None:
            return _rounded(value)
        if isinstance(node, Close):
            self.named = True
            return "the price"
        if isinstance(node, Negative):
            return f"minus {self.group(node.x)}"
        if isinstance(node, Not):
            return f"it is not true that ({self.apart(node.x)})"
        if isinstance(node, Binary):
            here = _binds(node)
            a = self.operand(node.a, here)
            return f"{a} {_SAID[node.op]} {self.operand(node.b, here + 1)}"
        if isinstance(node, Compare):
            share = _is_share(node.a) or _is_share(node.b)
            a = self.side(node.a, share)
            return f"{a} {_COMPARED[node.op]} {self.side(node.b, share)}"
        if isinstance(node, Boolean):
            said = []
            for x in node.items:
                self.named = False
                said.append(self.group(x) if isinstance(x, Boolean) else self.say(x))
            return f", {node.op} ".join(said)
        return self.call(node)

    def operand(self, node: Node, level: int) -> str:
        """One side of a sum or a product, in brackets when it holds together less than its place asks."""
        alone = _signed(node) is not None or (_binds(node) >= level and not isinstance(node, Negative))
        return self.say(node) if alone else f"({self.apart(node)})"

    def side(self, node: Node, share: bool) -> str:
        """One of the values set side by side; with ``share`` (a change or a volatility is among them), a fixed
        number is a percentage, inside ``min`` and ``max`` too."""
        value = _signed(node)
        if value and share:
            return f"{_rounded(float(Decimal(repr(value)) * 100))} %"
        if isinstance(node, Call) and node.name in ("min", "max"):
            return self.extreme(node, share)
        return self.say(node)

    def extreme(self, node: Call, share: bool) -> str:
        most = "smallest" if node.name == "min" else "largest"
        named = self.named
        said = ", ".join([self.side(x, share) for x in node.args])
        self.named = named
        return f"the {most} of ({said})"

    def call(self, node: Call) -> str:
        if node.name in _CROSSES:
            share = _is_share(node.args[0]) or _is_share(node.args[1])
            a = self.side(node.args[0], share)
            return f"{a} {node.name.replace('_', ' ')} {self.side(node.args[1], share)}"
        if node.name in ("min", "max"):
            return self.extreme(node, _is_share(node))
        if node.name == "abs":
            return f"the size of {self.group(node.args[0])}"
        if node.name == "previous":
            x = node.args[0]
            days = f"{node.n} day{'' if node.n == 1 else 's'} earlier"
            of_price = (
                isinstance(x, Call) and x.name in _WINDOWED and all(isinstance(a, Close) for a in x.args)
            )
            named = self.named
            said = self.say(x) if of_price else self.group(x)
            self.named = named  # "the price 1 day earlier" is not the price
            return f"{said} {days}"
        what = _WINDOWED[node.name].format(n=node.n)
        if not node.args or isinstance(node.args[0], Close):
            return self.of_price(what)
        return f"the {what} of {self.group(node.args[0])}"


def _is_share(node: Node) -> bool:
    """Whether the value reads as a percentage: a change, a volatility, or what keeps the kind of one."""
    if isinstance(node, Negative):
        return _is_share(node.x)
    if not isinstance(node, Call) or node.name in _CROSSES:
        return False
    return node.name in ("change", "volatility") or any(_is_share(x) for x in node.args)


def _rounded(value: float) -> str:
    """A number to read: 6 digits, with "about" when that is not all of it; whole numbers whole."""
    if value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    short = f"{value:.6g}"
    return short if float(short) == value else f"about {short}"


def _signed(node: Node) -> float | None:
    """The value of a number, or of minus a number."""
    if isinstance(node, Negative) and isinstance(node.x, Number):
        return -node.x.value
    return node.value if isinstance(node, Number) else None


# --- values


def evaluate(node: Node, level: np.ndarray, printed: np.ndarray) -> np.ndarray:
    """The formula at every session (rows, oldest first, consecutive) of every name (columns), as floats.

    ``level`` and ``printed`` are what ``MarketReader.total_return_printed`` gives: the total-return level, carried
    over a session without a price, and whether the session had one. See the module docstring for NaN and ties.
    """
    level = np.asarray(level, dtype=float)
    printed = np.asarray(printed, dtype=bool)
    if level.ndim != 2 or level.shape != printed.shape:
        raise ValueError(
            f"level and printed are sessions x names, alike; got {level.shape} and {printed.shape}"
        )
    with np.errstate(all="ignore"):
        return _Values(np.where(printed & np.isfinite(level), level, np.nan), node).of(node).copy()


def _lag(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(x, np.nan)
    if k < len(x):
        out[k:] = x[: len(x) - k]
    return out


def _fold(first: tuple[np.ndarray, ...], n: int, join) -> tuple[np.ndarray, ...]:
    """What each session's last ``n`` rows give together, from what each row gives alone (``first``).

    ``join(old, new, n_old, n_new)`` puts two neighbouring stretches together. Stretches of 1, 2, 4... rows are
    built from two halves, and the ones ``n`` is made of are joined, newest first: about ``2 log2(n)`` joins
    instead of ``n``. The joins depend on ``n`` alone, so a window gives the same bits wherever the table starts,
    unlike a running sum, whose rounding carries what came before the window."""
    block, width = first, 1
    done, size = None, 0
    while True:
        if n & width:
            done = block if done is None else join(tuple(_lag(x, size) for x in block), done, width, size)
            size += width
        if size == n:
            return done
        block = join(tuple(_lag(x, width) for x in block), block, width, width)
        width *= 2


def _over(x: np.ndarray, n: int, better: np.ufunc) -> np.ndarray:
    """``better`` (a maximum or a minimum) over each session's last ``n`` rows."""
    return _fold((x,), n, lambda old, new, *_: (better(old[0], new[0]),))[0]


def _total(x: np.ndarray, n: int) -> np.ndarray:
    return _fold((x,), n, lambda old, new, *_: (old[0] + new[0],))[0]


def _join_spread(old, new, n_old: int, n_new: int):
    """Means and sums of squared deviations of two stretches, put together (Chan, Golub and LeVeque 1983)."""
    gap = new[0] - old[0]
    n = n_old + n_new
    return old[0] + gap * (n_new / n), old[1] + new[1] + gap * gap * (n_old * n_new / n)


def _readers(node: Node) -> Counter:
    """How many times each distinct piece is read when each distinct piece is computed once."""
    reads, seen, todo = Counter([node]), {node}, [node]
    while todo:
        for part in _parts(todo.pop()):
            reads[part] += 1
            if part not in seen:
                seen.add(part)
                todo.append(part)
    return reads


class _Values:
    """The values of one formula's pieces on one table of levels: each distinct piece is computed once, and let go
    once the last piece that reads it has. Every method reads each part of its node exactly once."""

    def __init__(self, close: np.ndarray, node: Node) -> None:
        self.close = close
        self.left = _readers(node)
        self.done: dict[Node, np.ndarray] = {}

    def of(self, node: Node) -> np.ndarray:
        out = self.done.pop(node, None)
        if out is None:
            out = self.compute(node)
            out = np.where(np.isfinite(out), out, np.nan)  # an overflow is unknown too
        self.left[node] -= 1
        if self.left[node]:
            self.done[node] = out
        return out

    def tie(self, node_unit: Unit, sessions: int, *values: np.ndarray) -> np.ndarray:
        """How close two values are when they are equal (see the module docstring)."""
        if node_unit == "level":
            least = TIE_TOL * _over(np.abs(self.close), sessions, np.fmax)
        else:
            least = np.float64(TIE_FLOOR)
        for v in values:
            least = np.maximum(least, TIE_TOL * np.abs(v))
        return least

    def above(self, a: Node, b: Node, *, or_equal: bool = False) -> np.ndarray:
        x, y = self.of(a), self.of(b)
        kind: Unit = "level" if "level" in (unit(a), unit(b)) else "number"
        tie = self.tie(kind, max(lookback(a), lookback(b)), x, y)
        hit = x - y >= -tie if or_equal else x - y > tie
        return np.where(np.isnan(x) | np.isnan(y), np.nan, hit)

    def divided(self, x: np.ndarray, y: np.ndarray, tie: np.ndarray | float) -> np.ndarray:
        return np.where(np.abs(y) > tie, x / y, np.nan)

    def spread(self, x: np.ndarray, n: int, node_unit: Unit, sessions: int) -> np.ndarray:
        """The standard deviation (ddof 1) of each session's last ``n`` rows."""
        squares = _fold((x, np.where(np.isnan(x), np.nan, 0.0)), n, _join_spread)[1]
        out = np.sqrt(squares / (n - 1))
        return np.where(out <= self.tie(node_unit, sessions), 0.0, out)

    def joined(self, nodes: tuple[Node, ...], join: np.ufunc) -> np.ndarray:
        """``join`` is np.minimum or np.maximum: NaN as soon as one side is NaN."""
        out = self.of(nodes[0])
        for x in nodes[1:]:
            out = join(out, self.of(x))
        return out

    def compute(self, node: Node) -> np.ndarray:
        if isinstance(node, Number):
            return np.full_like(self.close, node.value)
        if isinstance(node, Close):
            return self.close
        if isinstance(node, Negative):
            return -self.of(node.x)
        if isinstance(node, Not):
            return 1.0 - self.of(node.x)
        if isinstance(node, Compare):
            a, b = (node.a, node.b) if node.op in (">", ">=") else (node.b, node.a)
            return self.above(a, b, or_equal=node.op in (">=", "<="))
        if isinstance(node, Boolean):
            return self.joined(node.items, np.minimum if node.op == "and" else np.maximum)
        if isinstance(node, Binary):
            a, b = self.of(node.a), self.of(node.b)
            if node.op == "/":
                # a divisor that reads no price was typed in, and is meant however small
                tie = self.tie(unit(node.b), lookback(node.b)) if reads_price(node.b) else 0.0
                return self.divided(a, b, tie)
            return a + b if node.op == "+" else a - b if node.op == "-" else a * b
        return self.call(node)

    def call(self, node: Call) -> np.ndarray:
        name, n = node.name, node.n
        if name in _CROSSES:
            a, b = node.args if name == "crosses_above" else node.args[::-1]
            today = self.above(a, b)
            before = _lag(today, 1)
            return np.where(np.isnan(today) | np.isnan(before), np.nan, (today == 1.0) & (before == 0.0))
        if name in ("min", "max"):
            return self.joined(node.args, np.minimum if name == "min" else np.maximum)
        if name == "volatility":
            daily = self.change(self.close, 1, "level", 2)
            return self.spread(daily, n, "number", 1) * math.sqrt(PERIODS_PER_YEAR)
        if name == "rsi":
            return self.rsi(n)
        x = self.of(node.args[0])
        if name == "abs":
            return np.abs(x)
        if name == "average":
            return _total(x, n) / n
        if name == "stdev":
            return self.spread(x, n, unit(node.args[0]), lookback(node))
        if name in ("highest", "lowest"):
            return _over(x, n, np.maximum if name == "highest" else np.minimum)
        if name == "previous":
            return _lag(x, n)
        return self.change(x, n, unit(node.args[0]), lookback(node))

    def change(self, x: np.ndarray, n: int, node_unit: Unit, sessions: int) -> np.ndarray:
        return self.divided(x, _lag(x, n), self.tie(node_unit, sessions)) - 1.0

    def rsi(self, n: int) -> np.ndarray:
        """Wilder's index on the last ``RSI_WARMUP * n`` changes: the first ``n`` averaged, then each change
        entering with weight 1/n. No fall gives 100, no move at all 50."""
        before = _lag(self.close, 1)
        moves = self.close - before
        moves = np.where(np.abs(moves) <= self.tie("level", 2), 0.0, moves)
        moves = np.where(np.isnan(self.close) | np.isnan(before), np.nan, moves)
        kept, later = 1.0 - 1.0 / n, (RSI_WARMUP - 1) * n

        def smooth(one_way: np.ndarray) -> np.ndarray:
            # each day keeps ``kept`` of the mean before it, so a stretch weighs on by kept ** (days since)
            entered = _fold((one_way,), later, lambda old, new, _, k: (kept**k * old[0] + new[0],))[0] / n
            return kept**later * _lag(_total(one_way, n) / n, later) + entered

        up, down = smooth(np.maximum(moves, 0.0)), smooth(np.maximum(-moves, 0.0))
        return np.where(up + down == 0.0, 50.0, 100.0 * (up / (up + down)))
