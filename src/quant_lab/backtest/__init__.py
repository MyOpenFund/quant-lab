"""quant-lab backtest engine (phase 2): strategy sheets, the decision-date engine, journals and results.

Public names live here; ``quant_lab`` does not re-export them. See docs/BACKTEST.md.
"""

from __future__ import annotations

from quant_lab.backtest.accounting import PortfolioState
from quant_lab.backtest.market import MarketReader
from quant_lab.backtest.models import (
    DecisionContext,
    InputServices,
    LabelSet,
    Model,
    ModelCard,
    ModelInfo,
    Prediction,
    build_model,
    list_models,
    make_context,
    model,
    model_code_version,
    validate_prediction,
)
from quant_lab.backtest.models.contract import check_model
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
    "DecisionContext",
    "InputServices",
    "LabelSet",
    "MarketReader",
    "Model",
    "ModelCard",
    "ModelInfo",
    "PortfolioState",
    "Prediction",
    "SheetError",
    "SheetProblem",
    "StrategySheet",
    "booking_hash",
    "build_model",
    "build_sheet_catalog",
    "canonical_sheet",
    "check_model",
    "list_models",
    "load_sheet",
    "make_context",
    "model",
    "model_code_version",
    "parse_sheet",
    "sheet_hash",
    "validate_prediction",
]
