"""Reads a frozen folder the way a run does, for the tests of ``quant_lab.connect``."""

from __future__ import annotations

from datetime import UTC, date, datetime, time

import pandas as pd

from backtest_world import sheet_dict
from quant_lab.backtest.instruments import InstrumentBook, MarkTracker, NewMark
from quant_lab.backtest.market import MarketReader
from quant_lab.backtest.sheet import parse_sheet
from quant_lab.connect import Frozen
from quant_lab.pit.view import PointInTimeView
from quant_lab.study.catalog import build_sources


def frozen_sheet(frozen: Frozen, start: date, end: date, **over):
    """A sheet that reads the frozen folder: its blocks, unchanged."""
    return parse_sheet(
        sheet_dict(
            period={"start": start.isoformat(), "end": end.isoformat(), "as_of": "2025-01-31T00:00:00Z"},
            sources=frozen.sources,
            instruments=frozen.instruments,
            universe={"static": {"entities": list(frozen.entities)}},
            **over,
        )
    )


def engine_total_return(frozen: Frozen, entity: str, start: date, end: date, root=None) -> pd.Series:
    """The entity's total return, 1.0 at its first price, as the engine's two readers compute it: the models'
    ``MarketReader``, checked against the growths ``MarkTracker`` books on arrival when no print comes late.
    ``root``: the instant read at (default: the end of the last day)."""
    sheet = frozen_sheet(frozen, start, end)
    book = InstrumentBook.from_sheet(sheet)
    root = root or datetime.combine(end, time(23, 59), UTC)
    view = PointInTimeView(build_sources(sheet.sources, frozen.folder), root)
    book.check_inputs(view)
    n = len(book.calendar.sessions_in_range(start, root.date()))
    level = MarketReader(view, book, book.calendar).total_return([entity], n)[entity].dropna()
    level = level[level.index <= end] / level.iloc[0]
    booked, tracker = 1.0, MarkTracker(book)
    for ev in tracker.advance(view, None, end):
        if isinstance(ev, NewMark) and ev.entity == entity:
            booked *= ev.growth
            assert abs(booked - level[ev.session]) < 1e-12
    assert booked != 1.0
    return level
