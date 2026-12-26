"""Worlds whose judged series has a known annual Sharpe ratio, for the conclusion's end-to-end tests.

``edge_world``: ``backtest_world.index_book_world`` with ten names, the first five held long at gross 1 with a
selection edge, so the net leg judges the book against the matched equal-weight book held at the same exposure.
The judged series is half the gap between the held names' mean noise and the others' plus half the edge: its
standard deviation is ``idio x sqrt(0.1)`` and its mean ``selection / 2`` a year, so ``idio`` and ``selection`` are
set for the stated volatility and Sharpe ratio (the market cancels but for the weights' drift within a week).

``hold_world``: one name bought and held (its excess return judged on the plain leg, the net leg set against
cash), the market's drift and volatility set for the stated Sharpe ratio.

Each returns ``(world, sheet)``; ``run(world, sheet)`` is the real run, recorded in the test's search ledger.
"""

from __future__ import annotations

import math

from backtest_world import IndexBookWorld, index_book_world

N_NAMES = 10
JUDGED_SHARE = math.sqrt(0.1)
"""The judged series' standard deviation over one name's noise: ``sqrt(0.25 x (1/5 + 1/5))``."""

MARKET_VOL = 0.05


def _start(years: int) -> int:
    """2010, or early enough for ``years`` to end within the calendar (2028)."""
    return min(2010, 2027 - years)


def _evaluation(draws: int | None, useful_gain: float | None, **over) -> dict:
    ev: dict = {}
    if draws is not None:
        ev["nulls"] = {"draws": int(draws)}
    if useful_gain is not None:
        ev["useful_gain"] = float(useful_gain)
    ev.update(over)
    return ev


def edge_world(sharpe_annual: float, years: int, *, vol_annual: float, cost_bp: float = 0.0, seed: int,
               draws: int | None = None, useful_gain: float | None = None, family: str | None = None,
               evaluation: dict | None = None):  # fmt: skip
    """The world and its sheet (see the module docstring): the judged series moves ``vol_annual`` a year and
    gains ``sharpe_annual x vol_annual`` a year over the matched book."""
    w = index_book_world(
        gross=1.0, years=years, drift_annual=0.0, selection_annual=2.0 * sharpe_annual * vol_annual,
        cost_bp=cost_bp, n_names=N_NAMES, vol_annual=MARKET_VOL, idio_annual=vol_annual / JUDGED_SHARE,
        seed=seed, start_year=_start(years), n_long=N_NAMES // 2,
    )  # fmt: skip
    over = {} if family is None else {"family": family}
    s = w.sheet(evaluation=_evaluation(draws, useful_gain, **(evaluation or {})), **over)
    return w, s


def hold_world(sharpe_annual: float, years: int, *, vol_annual: float = 0.15, seed: int, draws: int | None = None,
               useful_gain: float | None = None, evaluation: dict | None = None):  # fmt: skip
    """One name held long: its excess return (no cash rate) has the annual Sharpe ``sharpe_annual``; the net leg is
    set against cash, so the plain leg judges, corrected over the family's variants."""
    w = index_book_world(gross=1.0, years=years, drift_annual=sharpe_annual * vol_annual, n_names=1,
                         vol_annual=vol_annual, seed=seed, start_year=_start(years))  # fmt: skip
    ev = _evaluation(draws, useful_gain, net_leg={"against": "cash"}, **(evaluation or {}))
    return w, w.sheet(evaluation=ev)


def run(w: IndexBookWorld, sheet, ledger=None, **options):
    """The real run of ``sheet``, recorded in the search ledger ``ledger`` (default ``QUANT_LAB_LEDGER``, a fresh
    one per test)."""
    return w.real(sheet, ledger=ledger, **options)
