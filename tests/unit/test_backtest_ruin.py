"""Bankruptcy and ruin rows, and the floor of the equity frame (pure functions of arrays)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from quant_lab.backtest.ruin import (
    Bankruptcy,
    Ruin,
    bankruptcy_of,
    bankruptcy_row,
    floor_equity,
    ruin_of,
    ruin_row,
)


def frame(attribution, initial=1.0):
    lv = np.asarray(attribution, dtype=float)
    prev = np.concatenate([[initial], lv[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(prev != 0, lv / prev - 1.0, np.nan)
    n = lv.size
    return pd.DataFrame({
        "session": [date(2024, 1, 2) + timedelta(days=i) for i in range(n)],
        "booking": np.linspace(1.0, 0.5, n), "attribution": lv, "attribution_return": r,
        "cash_return": np.full(n, 1e-4), "gross_exposure": np.full(n, 3.0), "net_exposure": np.full(n, 3.0),
    })  # fmt: skip


def test_bankruptcy_row_and_floor():
    eq = frame([1.0, 1.1, -0.2, -0.3, 0.4])
    b = bankruptcy_row(eq["attribution"].to_numpy())
    f = floor_equity(eq, b)
    assert b == 2 and f["attribution"].tolist()[2:] == [0.0, 0.0, 0.0]
    assert f["attribution"].tolist()[:2] == [1.0, 1.1]
    assert f["attribution_return"].tolist()[2:] == [-1.0, 0.0, 0.0]
    assert f["attribution_return"].tolist()[:2] == eq["attribution_return"].tolist()[:2]
    for c in ("session", "booking", "cash_return", "gross_exposure", "net_exposure"):
        assert f[c].equals(eq[c])
    assert eq["attribution"].tolist()[2] == -0.2  # a copy: the input is untouched


def test_bankrupt_exactly_zero():  # the return after an exact zero was NaN before the floor
    eq = frame([1.0, 0.0, 0.5])
    assert bankruptcy_row(eq["attribution"].to_numpy()) == 1
    f = floor_equity(eq, 1)
    assert f["attribution_return"].tolist()[1:] == [-1.0, 0.0]
    assert f["attribution"].tolist()[1:] == [0.0, 0.0]


def test_bankrupt_on_last_row():
    assert bankruptcy_row(np.array([1.0, 1.2, -0.1])) == 2
    f = floor_equity(frame([1.0, 1.2, -0.1]), 2)
    assert f["attribution"].tolist() == [1.0, 1.2, 0.0] and f["attribution_return"].iloc[-1] == -1.0


def test_bankrupt_on_the_first_row():
    eq = frame([-0.5, -0.4, 0.1])
    assert bankruptcy_row(eq["attribution"].to_numpy()) == 0
    f = floor_equity(eq, 0)
    assert f["attribution"].tolist() == [0.0, 0.0, 0.0] and f["attribution_return"].tolist() == [
        -1.0,
        0.0,
        0.0,
    ]


def test_never_bankrupt():
    assert bankruptcy_row(np.array([1.0, 0.01, 2.0])) is None
    assert bankruptcy_row(np.zeros(0)) is None


def test_ruin_row_off_and_on():
    x = np.array([1.0, 1.5, 0.2, 0.1])
    assert ruin_row(x, 1.0, 0.0) is None and ruin_row(x, 1.0, 0.9) == 3  # 0.15 threshold: row 2 (0.2) no
    assert ruin_row(np.array([0.5]), 1.0, 0.5) == 0  # the running peak starts at the initial equity
    assert ruin_row(np.array([0.51]), 1.0, 0.5) is None


def test_records():
    eq = frame([1.0, 1.5, -0.2, 0.3])
    b = bankruptcy_of(eq, "stop")
    assert b == Bankruptcy(2, eq["session"].iloc[2], "stop", 0.3, -0.2)
    assert bankruptcy_of(frame([1.0, 1.1]), "continue") is None
    r = ruin_of(eq, 1.0, 0.5)
    assert r == Ruin(2, eq["session"].iloc[2], pytest.approx(-0.2 / 1.5 - 1.0), 0.5)
    assert ruin_of(eq, 1.0, 0.0) is None
