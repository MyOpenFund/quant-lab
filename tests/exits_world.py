"""Worlds for the table of exits: a flat price market in which shares leave, and a run directory for the check."""

from __future__ import annotations

import hashlib
import json
from datetime import date

from backtest_world import World
from quant_lab.backtest import parse_sheet
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.data.snapshot import SnapshotInput
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.sources.base import ExitRow
from quant_lab.sources.registry import Catalog

CAL = TradingCalendar("XNYS")
DAYS = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 3, 28))
LAST = DAYS[20]  # B's last print in most worlds (2024-01-31)
BOOKED = DAYS[26]  # the close that books its exit: stale_sessions (5) + 1 sessions later


class MemExits:
    """A table of exits over ``ExitRow``s."""

    name, licence = "exits", "CC0-1.0 (synthetic)"

    def __init__(self, rows):
        self._rows = tuple(rows)

    def exit_rows(self):
        return self._rows

    def fingerprint(self):
        sha = hashlib.sha256(repr(self._rows).encode()).hexdigest()
        return [SnapshotInput("exits.mem", sha, len(self._rows), None)]


def row(entity="B", day=LAST, reason="takeover", ret=0.02, basis="measured", source="test"):
    return ExitRow(entity, day, reason, ret, basis, source)


def market(gone=None, names=("A", "B"), days=DAYS, price=lambda e, i: 100.0) -> World:
    """``names`` printing ``price(e, i)`` at every session, but for the sessions ``gone[e]`` refuses (a predicate on
    the session's index)."""
    gone = {"B": lambda i: i > 20} if gone is None else gone
    w = World(names, start=days[0], end=days[-1])
    for e in names:
        for i, d in enumerate(days):
            if not (e in gone and gone[e](i)):
                w.price(e, d, price(e, i))
    return w


def sheet(w: World, table: bool = True, exits: dict | None = None, **over):
    """The constant long-only book, decided once a week; ``portfolio`` and the others through ``over``."""
    d = {
        "signal": {"model": {"name": "constant", "version": "1", "params": {}}},
        "portfolio": {"score": {}, "long_only": True},
        "schedule": {"weekly": "tue"},
        "evaluation": {"lookahead_check": "off"},
        "cash": {"short_borrow_bp": 0.0, "financing_spread_bp": 0.0},
        **over,
    }
    s = w.sheet(**d).model_dump(mode="json", by_alias=True, exclude_unset=True)
    printed = {r["series_id"] for r in w.rows}
    for c in s["instruments"].values():  # only the series the world has
        for k in ("dividends", "splits"):
            if c.get(k) not in printed:
                c.pop(k, None)
    if table:
        s["sources"]["exits"] = {"kind": "files", "name": "exits", "config": {}}
        s["universe"].setdefault("delisting", {})["exits"] = {"source": "exits", **(exits or {})}
    return parse_sheet(s)


def catalog(w: World, rows) -> Catalog:
    base = w.catalog()
    return Catalog({**{n: base.get(n) for n in base.names()}, "exits": MemExits(rows)})


def run(w: World, *rows, options=None, exits=None, **over):
    """A run under the table ``rows`` (unrecorded, without its statistic, unless ``options`` say otherwise)."""
    options = options or RunOptions(ledger=False, statistic=False)
    return run_backtest(sheet(w, exits=exits, **over), catalog(w, rows), options=options)


def write_sheet(w: World, rows, folder, **over):
    """``strategy.yaml``, ``series.csv`` and ``exits.csv`` in ``folder``: a sheet the journal check can rebuild."""
    folder.mkdir(parents=True, exist_ok=True)
    w.write_csv(folder / "series.csv")
    lines = ["entity,exit_day,reason,return,basis,source"]
    lines += [
        f"{r.entity},{r.exit_day},{r.reason},{'' if r.ret is None else r.ret},{r.basis},{r.source}"
        for r in rows
    ]
    (folder / "exits.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    d = sheet(w, **over).model_dump(mode="json", by_alias=True, exclude_unset=True)
    d["sources"]["mkt"] = {"kind": "files", "name": "series", "config": {"path": "series.csv"}}
    d["sources"]["exits"] = {"kind": "files", "name": "exits", "config": {"path": "exits.csv"}}
    path = folder / "strategy.yaml"
    path.write_text(json.dumps(d), encoding="utf-8")
    return path
