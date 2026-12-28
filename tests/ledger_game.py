"""A family of runs in a search ledger of its own, read later (``result.read_result``, ``backtest show``).

``LedgerGame(root)``: a market-neutral momentum book on six names (``game_world``, ``game_sheet``) in the family
``game``; a real run (``first``, its run directory ``dirs[0]``), ``between`` variants recorded after it with noise
statistic series (``record_noise``: their dates do not overlap the runs', so no pair measures a correlation and each
counts as an independent trial; with ``correlated``, the first run's own series plus noise on its dates), then a
real run of another seed (``last``, ``dirs[1]``). ``run(seed)`` adds a real
run and its directory; ``run_other_family(n)`` records ``n`` noise variants in the family ``other``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_world import World
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.backtest.search import SearchLedger
from quant_lab.pit.calendar import TradingCalendar

CAL = TradingCalendar("XNYS")
HIST = CAL.sessions_in_range(date(2023, 11, 1), date(2023, 12, 29))
DAYS = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 12, 31))
NAMES = tuple(f"E{i:02d}" for i in range(6))
NOISE_DATES = tuple(pd.bdate_range("2010-01-01", periods=600).date)


@dataclass(frozen=True)
class _Stat:
    quantity: str
    frequency: str
    dates: tuple
    values: np.ndarray


def game_world(seed: int = 1, price_factor: float = 1.0) -> World:
    """``NAMES`` with random daily returns (a small drift), two months of history first. ``price_factor``
    multiplies the first name's price on one day."""
    rng = np.random.default_rng([seed, 10])
    w = World(NAMES, start=DAYS[0], end=DAYS[-1])
    days = HIST + DAYS
    p = 100.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.012, (len(days), len(NAMES))), axis=0)
    for i, d in enumerate(days):
        for j, e in enumerate(NAMES):
            w.price(e, d, float(p[i, j]) * (price_factor if (i, j) == (len(HIST) + 100, 0) else 1.0))
    return w


def game_sheet(w: World, seed: int, family: str = "game", **over):
    d = {
        "universe": {"static": {"entities": list(NAMES)}},
        "signal": {"model": {"name": "momentum", "version": "1", "params": {"lookback": 20, "skip": 0}}},
        "portfolio": {"quantile": {"n": 3, "long": "top", "short": "bottom"}},
        "cash": {"financing_spread_bp": 0.0},
        "evaluation": {"lookahead_check": "off"},
        "hypothesis": {"quantity": "excess_return", "direction": "greater"},
        "seed": seed,
        "family": family,
    }
    d.update(over)
    return w.sheet(**d)


def noise(seed: int, n: int = 250) -> np.ndarray:
    return np.random.default_rng([seed, 41]).normal(0.0, 0.01, n)


def record_noise(book: SearchLedger, sheet, values, dates=None) -> str:
    """A start and a completion of ``sheet`` with the statistic series ``values`` on ``dates`` (default
    ``NOISE_DATES``)."""
    rid = book.start(sheet, data_fingerprint="fp", model_code_version={"source_sha256": "x"})
    v = np.asarray(values, dtype=float)
    dates = tuple(NOISE_DATES[: v.size] if dates is None else dates)
    book.complete(
        rid, returns=pd.Series(v, index=list(dates)), statistic=_Stat("excess_return", "session", dates, v)
    )
    return rid


@dataclass
class LedgerGame:
    root: Path
    between: int = 18
    correlated: bool = False
    dirs: list[Path] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.ledger = self.root / "ledger"
        self.w = game_world()
        self.cat = self.w.catalog()
        self.first = self.run(0)
        book = SearchLedger(self.ledger)
        if self.correlated:  # the first run's own statistic series plus noise, on its dates
            from quant_lab.backtest.search import series_file_of

            df = pd.read_parquet(self.ledger / series_file_of(self.first.ledger["run_id"]))
            df = df[np.isfinite(df["statistic"])]
            dates = [datetime.fromisoformat(x) for x in df["date"]]
            base = df["statistic"].to_numpy(dtype=float)
        for k in range(1, self.between + 1):
            if self.correlated:
                record_noise(
                    book, game_sheet(self.w, 100 + k), base + 50 * base.std() * noise(k, base.size), dates
                )
            else:
                record_noise(book, game_sheet(self.w, 100 + k), noise(k))
        self.last = self.run(self.between + 1)

    def run(self, seed: int):
        out = self.root / f"run{len(self.dirs)}"
        r = run_backtest(
            game_sheet(self.w, seed), self.cat, options=RunOptions(ledger=self.ledger, out_dir=out)
        )
        self.dirs.append(out)
        return r

    def run_other_family(self, n: int) -> None:
        book = SearchLedger(self.ledger)
        for k in range(n):
            record_noise(book, game_sheet(self.w, 500 + k, family="other"), noise(500 + k))
