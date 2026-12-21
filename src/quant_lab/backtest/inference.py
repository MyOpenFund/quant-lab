"""Inference on a run: the benchmark run.

``benchmark_sheet(sheet)`` derives the sheet that holds the benchmark (``hypothesis.benchmark``, else
``evaluation.benchmark``): its instrument class alone, restricted to the benchmark entity (``entities``) at zero
cost; a static universe of that entity selected at ``period.start``; the ``constant`` model, the ``score`` rule,
long only at gross 1; no hypothesis and no look-ahead test. Period, sources, schedule, cash, execution, seed and
the delisting policy are the sheet's own.

``benchmark_run(sheet, catalog)`` runs it through the engine, so the benchmark is booked as the strategy is:
first release (a late print or a correction is booked when it becomes known, never back-filled), the sheet's
cash, the same fills. It refuses ``[benchmark_absent]`` when the benchmark entity has no row visible at
``period.as_of`` (or its class excludes it), and ``[benchmark_delisted]`` when the run books a delisting: a print
gap reaching the sheet's staleness rule would book the delisting return as a benchmark loss. Sessions of the
period after the benchmark's first booked print that were never booked as a print of their own (a gap, or a
print first released after the next one) are counted in ``counters["benchmark_stale_sessions"]`` and, when
there are any, disclosed (``benchmark_stale_sessions``): there the benchmark earns 0 and the next print carries
the move. The benchmark run is an internal rerun: no look-ahead test, nothing written.
"""

from __future__ import annotations

from datetime import date, datetime, time

from quant_lab.backtest.engine import BacktestResult, CloseEnd, PreparedRun, RunOptions, run_backtest
from quant_lab.backtest.instruments import Disclosure, FirstMark, MarkBatch, NewMark
from quant_lab.backtest.sheet import (
    BenchmarkRef,
    EvaluationSpec,
    ModelRef,
    PortfolioSpec,
    SignalSpec,
    StaticUniverse,
    StrategySheet,
    UniverseSpec,
    _Empty,
    sheet_hash,
)
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView

__all__ = ["BENCHMARK_MODEL", "benchmark_run", "benchmark_sheet"]

BENCHMARK_MODEL = ("constant", "1")
"""The benchmark run's model (name, version): every member scores 1, so the score rule holds it at gross 1."""


def _benchmark_ref(sheet: StrategySheet) -> BenchmarkRef:
    h = sheet.hypothesis
    b = (h.benchmark if h is not None else None) or sheet.evaluation.benchmark
    if b is None:
        raise QuantLabError(
            "benchmark_missing",
            "the sheet names no benchmark: set hypothesis.benchmark (alpha, active_return) or evaluation.benchmark",
        )
    if b.instrument not in sheet.instruments:
        raise QuantLabError(
            "unknown_instrument", f"benchmark class {b.instrument!r} is not a declared instrument class"
        )
    return b


def _start_instant(sheet: StrategySheet) -> datetime:
    """Midnight of ``period.start`` on the schedule's calendar: a list selected then is not survivorship-biased."""
    return datetime.combine(sheet.period.start, time(0, 0), TradingCalendar(sheet.schedule.calendar).tz)


def benchmark_sheet(sheet: StrategySheet, *, selected_at: datetime | None = None) -> StrategySheet:
    """The derived sheet of the benchmark run (see the module docstring); ``selected_at`` defaults to midnight of
    ``period.start`` on the schedule's calendar."""
    b = _benchmark_ref(sheet)
    cls = sheet.instruments[b.instrument]
    if cls.entities is not None and b.entity not in cls.entities:
        raise QuantLabError(
            "benchmark_absent",
            f"class {b.instrument!r} lists its entities and {b.entity!r} is not among them: add it, or name the "
            "class that holds the benchmark",
        )
    model, version = BENCHMARK_MODEL
    return sheet.model_copy(
        update={
            "id": f"{sheet.id}.benchmark",
            "label": f"benchmark {b.instrument}:{b.entity}",
            "question": "What did the benchmark return, booked as the strategy is?",
            "description": None,
            "instruments": {b.instrument: cls.model_copy(update={"entities": [b.entity], "cost_bp": 0.0})},
            "universe": UniverseSpec(
                static=StaticUniverse(entities=[b.entity], selected_at=selected_at or _start_instant(sheet)),
                min_size=1,
                delisting=sheet.universe.delisting,
            ),
            "signal": SignalSpec(model=ModelRef(name=model, version=version)),
            "portfolio": PortfolioSpec(score=_Empty(), long_only=True, gross=1.0),
            "hypothesis": None,
            "evaluation": EvaluationSpec(lookahead_check="off"),
        }
    )


def _first_known(sheet: StrategySheet, catalog, b: BenchmarkRef) -> datetime:
    """The first ``known_at`` of the benchmark's prices visible at ``period.as_of`` (``[benchmark_absent]``)."""
    cls = sheet.instruments[b.instrument]
    sid = {"price": "close", "index": "level", "return": "returns"}[cls.kind]
    try:
        df = PointInTimeView(catalog, sheet.period.as_of).series(cls.source, getattr(cls, sid)).df
    except QuantLabError as e:
        if e.code not in ("unknown_series", "unknown_source"):
            raise
        df = None
    rows = df[df["entity"] == b.entity] if df is not None and len(df) else None
    if rows is None or not len(rows):
        raise QuantLabError(
            "benchmark_absent",
            f"benchmark {b.entity!r} has no {sid} row in {cls.source}:{getattr(cls, sid)} known at period.as_of "
            f"({sheet.period.as_of.isoformat()}): check the entity id and the class",
        )
    return rows["known_at"].min().to_pydatetime()


def _stale_sessions(prepared: PreparedRun, entity: str) -> int:
    """Sessions of the period after the entity's first booked print that were never booked as a print."""
    booked: set[date] = set()
    closes: list[date] = []
    for items in (*prepared.intervals, prepared.final):
        for it in items:
            kind = type(it)
            if kind is MarkBatch:
                j = it.index.get(entity)
                if j is not None:
                    booked.add(it.sessions[j])
            elif kind is FirstMark or kind is NewMark:
                if it.entity == entity:
                    booked.add(it.session)
            elif kind is CloseEnd:
                closes.append(it.session)
    if not booked:
        return 0
    first = min(booked)
    return sum(1 for s in closes if s > first and s not in booked)


def benchmark_run(sheet: StrategySheet, catalog, real: BacktestResult | None = None) -> BacktestResult:
    """The benchmark's engine run (see the module docstring). With ``real``, the strategy run of ``sheet`` it
    serves: a run of another sheet is ``[bad_option]``, on other data ``[data_mismatch]``."""
    b = _benchmark_ref(sheet)
    if real is not None and real.sheet_hash != sheet_hash(sheet):
        raise QuantLabError("bad_option", "the real run given is a run of another sheet")
    first = _first_known(sheet, catalog, b)
    start = _start_instant(sheet)
    # a list cannot name the benchmark before its first known price: then it is selected at that price
    # (and the engine discloses survivorship_static)
    bs = benchmark_sheet(sheet, selected_at=max(start, first))
    res = run_backtest(bs, catalog, options=RunOptions(lookahead=False))
    if real is not None and real.data_fingerprint != res.data_fingerprint:
        raise QuantLabError("data_mismatch", "the real run was booked on other data than this catalog's")
    if res.counters.get("delistings"):
        policy = sheet.universe.delisting
        raise QuantLabError(
            "benchmark_delisted",
            f"benchmark {b.entity!r} went without a print until {policy.stale_sessions} sessions lay between its "
            f"last print and a close: the run would book the delisting return ({policy.delisting_return.long}) as "
            "a benchmark loss; complete the benchmark's prices, or choose another benchmark",
        )
    n = _stale_sessions(res.prepared, b.entity)
    res.counters["benchmark_stale_sessions"] = n
    if n:
        res.disclosures.append(
            Disclosure(
                "benchmark_stale_sessions",
                f"{n} session(s) of the period without a booked benchmark print: the benchmark earned 0 there and "
                "the next print carried the move",
                n,
            )
        )
    return res
