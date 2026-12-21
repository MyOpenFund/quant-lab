"""Opt-in timing of the price built-ins through the market reader (QUANT_LAB_PERF=1)."""

from __future__ import annotations

import time
from datetime import date

import numpy as np
import pandas as pd
import pytest

from backtest_world import World
from quant_lab.backtest.instruments import InstrumentBook
from quant_lab.backtest.models import InputServices, build_model, make_context
from quant_lab.data.series import SeriesFrame
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView
from quant_lab.sources.registry import Catalog

pytestmark = pytest.mark.perf

N_ENTITIES, N_DECISIONS, BUDGET_S = 500, 1040, 0.025


class _Mkt:
    name, licence = "mkt", "synthetic"

    def __init__(self, frames: dict[str, SeriesFrame]):
        self._f = frames

    def fingerprint(self):
        return []

    def series_ids(self):
        return sorted(self._f)

    def series(self, sid):
        return self._f[sid]

    def table_roles(self):
        return {}

    def system_knowledge_reasons(self):
        return {}


def _frame(sid, ents, dates, closes, values) -> SeriesFrame:
    df = pd.DataFrame(
        {
            "series_id": sid,
            "entity": ents,
            "valid_date": dates,
            "observed_at": closes,
            "known_at": closes,
            "known_at_kind": "published",
            "known_at_basis": "perf",
            "value": values,
        }
    )
    return SeriesFrame.from_frame(df)


def _world(cal: TradingCalendar, sessions: list[date]):
    rng = np.random.default_rng(0)
    names = [f"E{i:03d}" for i in range(N_ENTITIES)]
    closes = pd.to_datetime([cal.close_utc(d) for d in sessions], utc=True)
    n = len(sessions)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, N_ENTITIES)), axis=0))
    keep = rng.random((n, N_ENTITIES)) > 0.02  # 2 % of prints missing
    ii, jj = np.nonzero(keep)
    frames = {"close": _frame("close", np.array(names)[jj], np.array(sessions, dtype=object)[ii], closes[ii],
                              px[ii, jj])}  # fmt: skip
    for sid, p, v in (("splits", 0.001, 2.0), ("dividends", 0.004, 0.5)):
        ii, jj = np.nonzero(rng.random((n, N_ENTITIES)) < p)
        frames[sid] = _frame(sid, np.array(names)[jj], np.array(sessions, dtype=object)[ii], closes[ii],
                             np.full(len(ii), v))  # fmt: skip
    return names, Catalog({"mkt": _Mkt(frames)})


@pytest.mark.parametrize(
    "name, params",
    [("momentum", {"lookback": 252, "skip": 21}), ("moving_average", {"fast": 50, "slow": 200})],
)
def test_price_builtins_500_entities_1040_decisions(name, params):
    cal = TradingCalendar("XNYS")
    sessions = cal.sessions_in_range(date(2018, 1, 2), date(2023, 12, 29))[-(N_DECISIONS + 300) :]
    names, cat = _world(cal, sessions)
    book = InstrumentBook.from_sheet(World(tuple(names)).sheet())
    root = PointInTimeView(cat, cal.close_utc(sessions[-1]))
    m = build_model(name, "1", params)
    times = []
    for d in sessions[-N_DECISIONS:]:
        at = cal.close_utc(d)
        t0 = time.perf_counter()
        ctx = make_context(root.at(at), at, names, book, np.random.default_rng(0), InputServices())
        scores = m.predict(ctx).scores
        times.append(time.perf_counter() - t0)
    assert np.isfinite(list(scores.values())).mean() > 0.9
    mean = float(np.mean(times))
    print(f"\n{name}: {N_ENTITIES} entities x {N_DECISIONS} decisions, {1000 * mean:.1f} ms per decision")
    assert mean < BUDGET_S
