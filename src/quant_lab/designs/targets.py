"""Targets: pure functions of a sessions-indexed series and a row index (spec §5.8).

A target is called as ``target(s, i)``: ``s`` holds one value per trading session, in session order
(a ``pandas.Series`` or a 1-D array; a missing session is NaN), and ``i`` is the position of the
design's row in it (the post-event session of an event, the first actionable session of a document).

Every target declares its ``span = (lo, hi)``: the positions ``i + lo .. i + hi`` it reads. A row whose
span leaves the series returns NaN, never an exception and never zero; a NaN inside the span propagates
to NaN. The designs tell the two apart from the span (``edge``) and the value (``missing_target``).

Built-in targets (changes are differences of the series' values; take the log of a price or total
return index first to get log returns):

- ``abs_change``: ``|s[i] - s[i-1]|`` in the series' unit; span ``(-1, 0)``;
- ``signed_change``: ``(s[i] - s[i-1]) * 10_000``, in basis points of a series quoted as a decimal
  fraction (0.0425 for 4.25 %); for a series quoted in percent use ``signed_change.with_scale(100)``;
  span ``(-1, 0)``;
- ``fwd_mean_abs(h)``: mean of ``|s[i+k] - s[i+k-1]|`` for ``k = 1..h`` (the ``h`` session changes
  after the row); span ``(0, h)``;
- ``trailing_mean_abs(n)``: mean of ``|s[i-k] - s[i-k-1]|`` for ``k = 1..n`` (the ``n`` session changes
  that end on the session before the row); span ``(-n-1, -1)``, so it never reads the row itself;
- ``window_change(a, b)``: ``s[i+b] - s[i+a-1]``, the change accrued over sessions ``a..b`` after the
  row, both inclusive (``(1, 5)``: the five sessions after the row; ``(0, 0)``: the row's own change);
  span ``(a-1, b)``. It reads only the two endpoints, so a missing session strictly inside the window
  does not void it (a level or total return index carries the change across the gap).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from quant_lab.errors import QuantLabError

__all__ = [
    "BASIS_POINTS",
    "Target",
    "abs_change",
    "fwd_mean_abs",
    "signed_change",
    "trailing_mean_abs",
    "window_change",
]

BASIS_POINTS = 10_000.0
"""Basis points per unit of a series quoted as a decimal fraction."""

NAN = float("nan")


def _bad(msg: str) -> QuantLabError:
    return QuantLabError("bad_target", msg)


def _int(value: Any, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise _bad(f"{name} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise _bad(f"{name} must be >= {minimum}, got {value!r}")
    return int(value)


@dataclass(frozen=True, slots=True)
class Target:
    """A named target: ``fn(values, i)`` reads only ``values[i + lo .. i + hi]`` for ``span = (lo, hi)``.

    ``fn`` receives a float array and an index whose span is known to be inside it; ``scale`` multiplies
    its result. ``target(s, i)`` returns NaN when the span leaves ``s``.
    """

    name: str
    span: tuple[int, int]
    fn: Callable[[np.ndarray, int], float]
    scale: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise _bad(f"a target needs a non-empty name, got {self.name!r}")
        span = tuple(self.span)
        if len(span) != 2:
            raise _bad(f"span must be (lo, hi), got {self.span!r}")
        lo, hi = _int(span[0], "span lo"), _int(span[1], "span hi")
        if lo > hi:
            raise _bad(f"span lo must be <= hi, got {self.span!r}")
        object.__setattr__(self, "span", (lo, hi))
        if not callable(self.fn):
            raise _bad(f"target {self.name!r}: fn must be callable")
        if (
            not isinstance(self.scale, int | float)
            or isinstance(self.scale, bool)
            or not math.isfinite(self.scale)
        ):
            raise _bad(f"target {self.name!r}: scale must be a finite number, got {self.scale!r}")

    def in_range(self, n: int, i: int) -> bool:
        """True when positions ``i + lo .. i + hi`` all exist in a series of length ``n``."""
        lo, hi = self.span
        return 0 <= i + lo and i + hi < n

    def with_scale(self, scale: float) -> Target:
        """The same target with its result multiplied by ``scale`` instead."""
        return replace(self, scale=float(scale))

    def __call__(self, s: Any, i: int) -> float:
        values = np.asarray(s, dtype=float)
        if values.ndim != 1:
            raise _bad(f"target {self.name!r}: the series must be 1-D, got shape {values.shape}")
        i = _int(i, "row index")
        if not self.in_range(len(values), i):
            return NAN
        out = float(self.fn(values, i))
        return out * self.scale if math.isfinite(out) else NAN


def _abs_change(v: np.ndarray, i: int) -> float:
    return abs(v[i] - v[i - 1])


def _signed_change(v: np.ndarray, i: int) -> float:
    return v[i] - v[i - 1]


abs_change = Target("abs_change", (-1, 0), _abs_change)
signed_change = Target("signed_change", (-1, 0), _signed_change, scale=BASIS_POINTS)


def fwd_mean_abs(h: int) -> Target:
    """Mean absolute session change over the ``h`` sessions after the row."""
    h = _int(h, "h", 1)

    def fn(v: np.ndarray, i: int) -> float:
        return float(np.mean(np.abs(np.diff(v[i : i + h + 1]))))

    return Target(f"fwd_mean_abs({h})", (0, h), fn)


def trailing_mean_abs(n: int) -> Target:
    """Mean absolute session change over the ``n`` changes ending on the session before the row."""
    n = _int(n, "n", 1)

    def fn(v: np.ndarray, i: int) -> float:
        return float(np.mean(np.abs(np.diff(v[i - n - 1 : i]))))

    return Target(f"trailing_mean_abs({n})", (-n - 1, -1), fn)


def window_change(a: int, b: int) -> Target:
    """Change accrued over sessions ``a..b`` after the row (inclusive): ``s[i+b] - s[i+a-1]``."""
    a, b = _int(a, "a"), _int(b, "b")
    if a > b:
        raise _bad(f"window_change needs a <= b, got ({a}, {b})")

    def fn(v: np.ndarray, i: int) -> float:
        return v[i + b] - v[i + a - 1]

    return Target(f"window_change({a},{b})", (a - 1, b), fn)
