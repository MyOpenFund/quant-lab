"""quant-lab backtest engine (phase 2): strategy sheets, the decision-date engine, journals and results.

Public names live here; ``quant_lab`` does not re-export them. See docs/BACKTEST.md.
"""

from __future__ import annotations

from quant_lab.backtest.sheet import (
    STRATEGY_SCHEMA,
    SheetError,
    SheetProblem,
    StrategySheet,
    booking_hash,
    build_sheet_catalog,
    canonical_sheet,
    load_sheet,
    parse_sheet,
    sheet_hash,
)

__all__ = [
    "STRATEGY_SCHEMA",
    "SheetError",
    "SheetProblem",
    "StrategySheet",
    "booking_hash",
    "build_sheet_catalog",
    "canonical_sheet",
    "load_sheet",
    "parse_sheet",
    "sheet_hash",
]
