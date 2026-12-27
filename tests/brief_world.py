"""Frozen prices and drafts for the recap's tests: six ideas of six families, on a synthetic file."""

from __future__ import annotations

import csv
import math
import random
from datetime import date
from pathlib import Path

import yaml

from quant_lab.connect import Frozen, freeze_file
from quant_lab.pit.calendar import TradingCalendar

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "rules"
NAMES = ("AAA", "BBB", "CCC", "DDD")


def prices(path: Path, names=("AAA",), start=date(2014, 1, 2), end=date(2017, 12, 29), *, seed=7, late=None,
           first=None, last=None, skip=()) -> Path:  # fmt: skip
    """A CSV of random-walk closes. ``late``: minutes after the close each price is known; ``first`` and ``last``:
    a name's own first and last day; ``skip``: ``(name, day)`` left out."""
    cal = TradingCalendar("XNYS")
    rng = random.Random(seed)
    rows = []
    for name in names:
        x = 100.0
        for d in cal.sessions_in_range(start, end):
            x *= math.exp(rng.gauss(0.0004, 0.011))
            if d < (first or {}).get(name, d) or d > (last or {}).get(name, d) or (name, d) in skip:
                continue
            row = {"date": d.isoformat(), "instrument": name, "close": f"{x:.4f}"}
            if late is not None:
                row["known_at"] = (cal.close_utc(d).timestamp(), late)
            rows.append(row)
    if late is not None:
        from datetime import UTC, datetime

        for r in rows:
            at, minutes = r["known_at"]
            r["known_at"] = datetime.fromtimestamp(at + 60 * minutes, UTC).isoformat()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def freeze(folder: Path, names=("AAA",), *, asked=None, **kw) -> Frozen:
    return freeze_file(prices(folder / "own.csv", names, **kw), folder / "data", instruments=asked)


def rule(portfolio=None, **params) -> dict:
    out = {"signal": {"model": {"name": "rule", "version": "1", "params": params}}}
    return out | ({} if portfolio is None else {"portfolio": portfolio})


IDEAS: dict[str, dict] = {
    "trend": rule(long_when="average(close, 50) > average(close, 200)"),
    "reversal": rule(
        define={"middle": "average(close, 20)", "width": "2 * stdev(close, 20)"},
        long_when="close < middle - width", short_when="close > middle + width", hold="until_opposite",
    ) | {"brief": {"asked_for": ["cagr", "volatility"],
                   "decided": {"signal.model.params.define.middle": "default"}}},
    "dips": rule(long_when="close > average(close, 200) and rsi(5) < 30",
                 exit_when="close > average(close, 10)", hold="until_opposite"),
    "highs": rule(long_when="close >= highest(close, 252)", exit_when="close <= lowest(close, 63)",
                  hold="until_opposite")
    | {"brief": {"reason": "People are slow to believe a rise."}},
    "rsi": rule(long_when="rsi(14) < 30", short_when="rsi(14) > 70", hold="until_opposite", hold_max=60)
    | {"instruments": {"asset": {"cost_bp": 10}}, "schedule": {"weekly": "fri"}},
    "strongest": rule({"top_k": {"k": 2}}, score="change(close, 126)") | {"schedule": {"monthly": "last"}},
}  # fmt: skip
"""The drafts a client would write, by idea."""


def idea_names(idea: str) -> tuple[str, ...]:
    return NAMES if idea == "strongest" else ("AAA",)


def example_draft(name: str) -> dict:
    """What a client would write to get the example sheet of ``examples/rules``: its signal, how it holds, and when."""
    raw = yaml.safe_load((EXAMPLES / f"{name}.yaml").read_text(encoding="utf-8"))
    return {k: raw[k] for k in ("signal", "portfolio", "schedule")}
