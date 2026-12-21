"""quant-lab backtest engine (phase 2): strategy sheets, the decision-date engine, journals and results.

Public names live here; ``quant_lab`` does not re-export them. See docs/BACKTEST.md.
"""

from __future__ import annotations

from quant_lab.backtest.accounting import PortfolioState
from quant_lab.backtest.cache import MeasureCache, MeasureKey
from quant_lab.backtest.engine import BacktestResult, PreparedRun, RunOptions, run_backtest
from quant_lab.backtest.inference import (
    BenchmarkSessions,
    benchmark_run,
    benchmark_session_flags,
    benchmark_sheet,
)
from quant_lab.backtest.jobs import RUN_FILES, STATUS_SCHEMA, read_status, write_status
from quant_lab.backtest.journal import (
    JOURNAL_SCHEMA,
    CheckItem,
    JournalCheck,
    JournalLine,
    check_journal,
    check_journal_lines,
    journal_genesis,
    line_hash,
    read_journal,
    write_journal,
)
from quant_lab.backtest.lookahead import LookaheadFailure, LookaheadReport, lookahead_test, stratified_cuts
from quant_lab.backtest.market import MarketReader
from quant_lab.backtest.metrics import performance_metrics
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
from quant_lab.backtest.reference import ReferenceFill, reference_fill, reference_growths
from quant_lab.backtest.result import STRATEGY_RESULT_SCHEMA, StrategyResult, load_strategy_result
from quant_lab.backtest.search import (
    LEDGER_SCHEMA,
    LedgerCheck,
    LedgerEntry,
    SearchCounts,
    SearchLedger,
    TrialSet,
    check_ledger,
    effective_trials,
    ledger_prefix,
    resolve_ledger,
    search_counts,
)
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
    "JOURNAL_SCHEMA",
    "LEDGER_SCHEMA",
    "RUN_FILES",
    "STATUS_SCHEMA",
    "STRATEGY_RESULT_SCHEMA",
    "STRATEGY_SCHEMA",
    "BacktestResult",
    "BenchmarkSessions",
    "CheckItem",
    "DecisionContext",
    "InputServices",
    "JournalCheck",
    "JournalLine",
    "LabelSet",
    "LedgerCheck",
    "LedgerEntry",
    "LookaheadFailure",
    "LookaheadReport",
    "MarketReader",
    "MeasureCache",
    "MeasureKey",
    "Model",
    "ModelCard",
    "ModelInfo",
    "PortfolioState",
    "Prediction",
    "PreparedRun",
    "ReferenceFill",
    "RunOptions",
    "SearchCounts",
    "SearchLedger",
    "SheetError",
    "SheetProblem",
    "StrategyResult",
    "StrategySheet",
    "TrialSet",
    "benchmark_run",
    "benchmark_session_flags",
    "benchmark_sheet",
    "booking_hash",
    "build_model",
    "build_sheet_catalog",
    "canonical_sheet",
    "check_journal",
    "check_journal_lines",
    "check_ledger",
    "check_model",
    "effective_trials",
    "journal_genesis",
    "ledger_prefix",
    "line_hash",
    "list_models",
    "load_sheet",
    "load_strategy_result",
    "lookahead_test",
    "make_context",
    "model",
    "model_code_version",
    "parse_sheet",
    "performance_metrics",
    "read_journal",
    "read_status",
    "reference_fill",
    "reference_growths",
    "resolve_ledger",
    "run_backtest",
    "search_counts",
    "sheet_hash",
    "stratified_cuts",
    "validate_prediction",
    "write_journal",
    "write_status",
]
