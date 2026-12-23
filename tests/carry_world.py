"""Worlds where prices are published after the decision that should fill on them (carried orders).

``delayed_world`` is XNYS, priced every session, with each close known ``minutes`` after it (all of them, or a
seeded share); ``delayed_sheet`` decides daily at an explicit 16:00 with the cutoff at 16:00, so a close known a
minute late reaches the engine after the next decision. ``restricted_world`` builds the worlds on which
``unfilled: cancel`` is compared with the booking of quant-lab ``7beb545`` (``tests/fixtures/runs_7beb545``):
no correction, no corporate action off a session, no name that prints again after a long gap. The builders use
only the ``World`` API of ``tests/backtest_world.py`` as it stood at ``7beb545``, so the fixture can be rebuilt
there.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from backtest_world import World
from quant_lab.pit.calendar import TradingCalendar

CAL = TradingCalendar("XNYS")


def delayed_world(minutes: int = 1, names=("A", "B", "C"), start=date(2024, 1, 2), end=date(2024, 6, 28),
                  share: float = 1.0, stop: dict | None = None, seed: int = 0, history: int = 30) -> World:  # fmt: skip
    """``names`` on XNYS from ``history`` sessions before ``start`` to ``end``, a seeded random walk each; every
    close of the period known ``minutes`` after its close (a seeded ``share`` of them; the history on time),
    observed at the close. ``stop`` maps a name to the last session it prints."""
    rng = np.random.default_rng(seed)
    first = CAL.sessions_in_range(start - timedelta(days=3 * history), start)
    days = (
        first[-history - 1 : -1] + CAL.sessions_in_range(start, end)
        if history
        else CAL.sessions_in_range(start, end)
    )
    w = World(tuple(names), start=start, end=end)
    stop = stop or {}
    for e in names:
        p = 100.0
        for d in days:
            p *= float(np.exp(rng.normal(0.0003, 0.01)))
            late = d >= start and rng.random() < share
            if e in stop and d > stop[e]:
                continue
            c = CAL.close_utc(d)
            w.price(e, d, p, known=c + timedelta(minutes=minutes) if late else c, observed=c)
    return w


def delayed_sheet(w: World, **over):
    """Daily at an explicit 16:00, cutoff 16:00, the ``constant`` model long only on every name."""
    d = {
        "signal": {"model": {"name": "constant", "version": "1", "params": {}}},
        "portfolio": {"score": {}, "long_only": True},
        "schedule": {"daily": True, "time": "16:00"},
        "execution": {"availability": {"cutoff_local": "16:00"}},
        "evaluation": {"lookahead_check": "off"},
    }
    execution = over.pop("execution", None)
    if execution:
        d["execution"] = {**d["execution"], **execution}
    d.update(over)
    return w.sheet(**d)


RESTRICTED = ("weekly_messy", "daily_delayed")


def restricted_world(kind: str) -> tuple[World, dict]:
    """A world and its sheet blocks (without ``execution.unfilled``) on which ``7beb545`` fills:

    - ``weekly_messy``: six names, momentum long-short with costs, weekly on Wednesday; closes late by a minute
      to five sessions, dividends and splits on sessions (some known late), a name whose prices stop for good
      (delisted), a cash rate;
    - ``daily_delayed``: three names, constant long only, daily at 16:00; a third of the closes known a minute
      late, so ``7beb545`` cancels those orders unfilled.
    """
    if kind == "daily_delayed":
        w = delayed_world(minutes=1, share=1 / 3, end=date(2024, 4, 30), seed=3)
        blocks = {
            "signal": {"model": {"name": "constant", "version": "1", "params": {}}},
            "portfolio": {"score": {}, "long_only": True},
            "schedule": {"daily": True, "time": "16:00"},
            "execution": {"availability": {"cutoff_local": "16:00"}},
            "evaluation": {"lookahead_check": "off"},
        }
        return w, blocks
    if kind != "weekly_messy":
        raise ValueError(kind)
    rng = np.random.default_rng(11)
    names = tuple(f"E{i}" for i in range(6))
    hist = CAL.sessions_in_range(date(2023, 10, 2), date(2024, 4, 30))
    w = World(names, start=date(2024, 1, 2), end=date(2024, 4, 26))
    for k, e in enumerate(names):
        p = 100.0
        for i, d in enumerate(hist):
            if k == 0 and d > date(2024, 2, 20):  # E0 stops for good: stale, delisted, never resumes
                break
            p *= float(np.exp(rng.normal(0.0005, 0.02)))
            c = CAL.close_utc(d)
            u = rng.random()
            if u < 0.08:  # a minute late: after a decision taken at the close
                known = c + timedelta(minutes=1)
            elif u < 0.12:  # one to five sessions late
                known = CAL.close_utc(hist[min(i + int(rng.integers(1, 6)), len(hist) - 1)])
            else:
                known = c
            raw = p
            if k == 1 and d >= date(2024, 2, 7):  # a 2-for-1 split on a session
                raw = p / 2.0
            w.price(e, d, raw, known=known, observed=c)
            if rng.random() < 0.03:  # a dividend on its ex-date, known then or a session later
                w.dividend(
                    e,
                    d,
                    0.4,
                    known=c if rng.random() < 0.5 else CAL.close_utc(hist[min(i + 1, len(hist) - 1)]),
                )
        if k == 1:
            w.split(e, date(2024, 2, 7), 2.0, known=CAL.close_utc(date(2024, 2, 6)))
    for d in hist:
        w.rate(d, 4.0 + float(rng.normal(0, 0.1)), known=CAL.close_utc(d))
    blocks = {
        "kinds": {
            "stock": {
                "kind": "price", "source": "mkt", "currency": "USD", "close": "close", "dividends": "dividends",
                "splits": "splits", "cost_bp": 10.0,
            }
        },
        "signal": {"model": {"name": "momentum", "version": "1", "params": {"lookback": 10, "skip": 1}}},
        "portfolio": {"quantile": {"n": 3, "long": "top", "short": "bottom"}},
        "schedule": {"weekly": "wed", "time": "16:00"},
        "execution": {"availability": {"cutoff_local": "16:00"}},
        "cash": {"rate": {"source": "mkt", "series_id": "rate"}},
        "evaluation": {"lookahead_check": "off"},
    }  # fmt: skip
    return w, blocks
