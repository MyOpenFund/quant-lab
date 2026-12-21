"""Public model contract suite on the built-ins (plan 2b-1, Task 8)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from backtest_world import World, close_at
from quant_lab.backtest.instruments import InstrumentBook
from quant_lab.backtest.models.contract import check_model
from quant_lab.pit.calendar import TradingCalendar

DAYS = TradingCalendar("XNYS").sessions_in_range(date(2023, 1, 3), date(2023, 12, 29))


@pytest.mark.parametrize("name", ["constant", "momentum", "moving_average"])
def test_builtin_contract(name):
    w = World(("A", "B"))
    rng = np.random.default_rng(3)
    for d in DAYS:
        w.price("A", d, 100 * float(np.exp(rng.normal(0, 0.01)))).price(
            "B", d, 50 * float(np.exp(rng.normal(0, 0.01)))
        )
    book = InstrumentBook.from_sheet(w.sheet())
    instants = [close_at(DAYS[i]) for i in (210, 230, 249)]
    check_model(
        name, "1", {}, w.catalog(), book, instants=instants, universe=("A", "B"), rng=np.random.default_rng(0)
    )
