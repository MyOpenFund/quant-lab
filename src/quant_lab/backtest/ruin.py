"""Bankruptcy and ruin on the attribution curve, and the floor of the equity frame.

The **bankruptcy session** ``b`` of a run is the first row of its equity frame whose attribution equity is at or
below zero (``bankruptcy_row``). Under ``evaluation.on_bankrupt: stop`` the engine floors the frame there
(``floor_equity``): from ``b`` the attribution equity is 0, the attribution return is -1 at ``b`` (the fall to
zero) and 0 after; the booking curve, the cash returns and the exposures keep their booked values. Under
``continue`` the frame keeps the booked path. Both modes record a ``Bankruptcy`` (``BacktestResult.bankruptcy``).

The **ruin flag** (``evaluation.ruin_level`` in [0, 1), 0 off) is the first row whose attribution equity is at
or below ``(1 - ruin_level)`` times its running peak, the peak starting at the initial equity (``ruin_row``). A
flag only: no floor, no degradation.

Every function here reads arrays or a frame and returns new ones: no state.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd

__all__ = ["Bankruptcy", "Ruin", "bankruptcy_of", "bankruptcy_row", "floor_equity", "ruin_of", "ruin_row"]


@dataclass(frozen=True)
class Bankruptcy:
    """The bankruptcy of a run: its row and session in the equity frame, the mode it was handled in, and the
    raw (unfloored) final and minimum attribution equity."""

    row: int
    session: date
    mode: Literal["stop", "continue"]
    raw_final_attribution: float
    raw_min_attribution: float


@dataclass(frozen=True)
class Ruin:
    """The first session at or below ``(1 - level)`` of the running peak: its row, session and drawdown
    (``E / peak - 1``)."""

    row: int
    session: date
    drawdown: float
    level: float


def bankruptcy_row(attribution: np.ndarray) -> int | None:
    """The first row whose attribution equity is at or below zero (``None`` when there is none)."""
    a = np.asarray(attribution, dtype=float)
    hit = np.flatnonzero(a <= 0.0)
    return int(hit[0]) if hit.size else None


def ruin_row(attribution: np.ndarray, initial: float, level: float) -> int | None:
    """The first row ``s`` with ``E_s <= (1 - level) * max(initial, max_{u <= s} E_u)``; ``None`` when
    ``level`` is 0 (the flag is off) or no row reaches it."""
    if float(level) == 0.0:
        return None
    a = np.asarray(attribution, dtype=float)
    if not a.size:
        return None
    peak = np.maximum.accumulate(np.concatenate([[float(initial)], a]))[1:]
    hit = np.flatnonzero(a <= (1.0 - float(level)) * peak)
    return int(hit[0]) if hit.size else None


def floor_equity(eq: pd.DataFrame, row: int) -> pd.DataFrame:
    """A copy of the equity frame ``eq`` floored at ``row``: ``attribution[row:] = 0``,
    ``attribution_return[row] = -1`` and ``attribution_return[row + 1:] = 0``; every other column untouched."""
    out = eq.copy()
    lv = out["attribution"].to_numpy(dtype=float).copy()
    r = out["attribution_return"].to_numpy(dtype=float).copy()
    lv[row:] = 0.0
    r[row] = -1.0
    r[row + 1 :] = 0.0
    out["attribution"] = lv
    out["attribution_return"] = r
    return out


def bankruptcy_of(eq: pd.DataFrame, mode: Literal["stop", "continue"]) -> Bankruptcy | None:
    """The ``Bankruptcy`` of the (unfloored) equity frame ``eq``, or ``None``."""
    if eq is None or not len(eq):
        return None
    lv = eq["attribution"].to_numpy(dtype=float)
    b = bankruptcy_row(lv)
    if b is None:
        return None
    return Bankruptcy(b, eq["session"].iloc[b], mode, float(lv[-1]), float(np.min(lv)))


def ruin_of(eq: pd.DataFrame, initial: float, level: float) -> Ruin | None:
    """The ``Ruin`` flag of the (unfloored) equity frame ``eq``, or ``None``."""
    if eq is None or not len(eq):
        return None
    lv = eq["attribution"].to_numpy(dtype=float)
    s = ruin_row(lv, initial, level)
    if s is None:
        return None
    peak = max(float(initial), float(np.max(lv[: s + 1])))
    return Ruin(s, eq["session"].iloc[s], float(lv[s] / peak - 1.0), float(level))
