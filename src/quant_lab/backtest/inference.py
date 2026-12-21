"""Inference on a run: the benchmark run.

``benchmark_sheet(sheet, catalog=None)`` derives the sheet that holds the benchmark (``hypothesis.benchmark``,
else ``evaluation.benchmark``): its instrument class alone, restricted to the benchmark entity (``entities``) at
zero cost; a static universe of that entity selected at ``period.start`` (with ``catalog``, at the benchmark's
first price known at ``period.as_of`` when that is later); the ``constant`` model, the ``score`` rule, long only
at gross 1; no hypothesis and no look-ahead test. Period, sources, schedule, cash, execution, seed and the
delisting policy are the sheet's own. The benchmark run's ``result_inputs["sheet"]`` is the sheet it ran.

``benchmark_run(sheet, catalog)`` runs it through the engine, so the benchmark is booked as the strategy is:
first release (a late print or a correction is booked when it becomes known, never back-filled), the sheet's
cash, the same fills. It refuses:

- ``[benchmark_absent]``: no price row of the benchmark entity visible at ``period.as_of`` (or its class
  excludes it);
- ``[benchmark_delisted]``: the run booked a delisting (a print gap reaching the staleness rule while held would
  book the delisting return as a benchmark loss);
- ``[benchmark_never_held]``: no order of the run filled;
- ``[benchmark_return_gap]``: a ``return`` class benchmark with a session never booked (a return never received
  is a move lost, not delayed).

``benchmark_session_flags(res)`` gives the sessions behind the counters: the stale sessions (sessions of the
period after the benchmark's first booked print never booked as a print of their own, or, for a ``return``
class, by a late return), the catch-up sessions (a ``price`` or ``index`` print right after stale sessions: its
growth carries their move), the first fill and the uninvested sessions (the period's sessions up to and
including the first fill). ``counters["benchmark_stale_sessions"]`` and ``counters["benchmark_uninvested_sessions"]``
count them; stale sessions are disclosed (``benchmark_stale_sessions``), and uninvested sessions beyond the
unavoidable stretch (to the first session an order of decision 0 can fill) are disclosed
(``benchmark_held_late``). The benchmark run is an internal rerun: no look-ahead test, nothing written.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time

from quant_lab.backtest.engine import BacktestResult, CloseEnd, PreparedRun, RunOptions, run_backtest
from quant_lab.backtest.instruments import Disclosure, FirstMark, MarkBatch, NewMark, SegmentDelta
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
from quant_lab.data.snapshot import catalog_fingerprint
from quant_lab.errors import QuantLabError
from quant_lab.pit.availability import AvailabilityRule
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView

__all__ = [
    "BENCHMARK_MODEL",
    "BenchmarkSessions",
    "benchmark_run",
    "benchmark_session_flags",
    "benchmark_sheet",
]

BENCHMARK_MODEL = ("constant", "1")
"""The benchmark run's model (name, version): every member scores 1, so the score rule holds it at gross 1."""

_VALUE_ROLE = {"price": "close", "index": "level", "return": "returns"}


@dataclass(frozen=True)
class BenchmarkSessions:
    """The benchmark run's sessions (see the module docstring), each tuple in session order."""

    stale: tuple[date, ...]
    catch_up: tuple[date, ...]
    first_fill: date | None
    uninvested: tuple[date, ...]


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


def benchmark_sheet(sheet: StrategySheet, catalog=None) -> StrategySheet:
    """The derived sheet of the benchmark run (see the module docstring). Without ``catalog`` the universe is
    selected at midnight of ``period.start``; with it, at the benchmark's first price known at ``period.as_of``
    when that is later (``[benchmark_absent]`` without one), as ``benchmark_run`` runs it."""
    b = _benchmark_ref(sheet)
    cls = sheet.instruments[b.instrument]
    if cls.entities is not None and b.entity not in cls.entities:
        raise QuantLabError(
            "benchmark_absent",
            f"class {b.instrument!r} lists its entities and {b.entity!r} is not among them: add it, or name the "
            "class that holds the benchmark",
        )
    selected_at = _start_instant(sheet)
    if catalog is not None:
        # a list cannot name the benchmark before its first known price: it is selected then (the engine
        # discloses survivorship_static)
        selected_at = max(selected_at, _first_known(sheet, catalog, b))
    model, version = BENCHMARK_MODEL
    return sheet.model_copy(
        update={
            "id": f"{sheet.id}.benchmark",
            "label": f"benchmark {b.instrument}:{b.entity}",
            "question": "What did the benchmark return, booked as the strategy is?",
            "description": None,
            "instruments": {b.instrument: cls.model_copy(update={"entities": [b.entity], "cost_bp": 0.0})},
            "universe": UniverseSpec(
                static=StaticUniverse(entities=[b.entity], selected_at=selected_at),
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
    role = _VALUE_ROLE[cls.kind]
    sid = getattr(cls, role)
    try:
        df = PointInTimeView(catalog, sheet.period.as_of).series(cls.source, sid).df
    except QuantLabError as e:
        if e.code not in ("unknown_series", "unknown_source"):
            raise
        df = None
    rows = df[df["entity"] == b.entity] if df is not None and len(df) else None
    if rows is None or not len(rows):
        raise QuantLabError(
            "benchmark_absent",
            f"benchmark {b.entity!r} has no {role} row in {cls.source}:{sid} known at period.as_of "
            f"({sheet.period.as_of.isoformat()}): check the entity id and the class",
        )
    return rows["known_at"].min().to_pydatetime()


def _stream_sessions(prepared: PreparedRun, entity: str, kind: str) -> tuple[set[date], list[date]]:
    """The sessions booked for ``entity`` (a print, or for returns a late return) and the period's closes."""
    booked: set[date] = set()
    closes: list[date] = []
    for items in (*prepared.intervals, prepared.final):
        for it in items:
            t = type(it)
            if t is MarkBatch:
                j = it.index.get(entity)
                if j is not None:
                    booked.add(it.sessions[j])
            elif t is FirstMark or t is NewMark:
                if it.entity == entity:
                    booked.add(it.session)
            elif t is SegmentDelta:
                if kind == "return" and it.entity == entity and it.cause == "late_return":
                    booked.add(it.session)
            elif t is CloseEnd:
                closes.append(it.session)
    return booked, closes


def benchmark_session_flags(res: BacktestResult) -> BenchmarkSessions:
    """The stale, catch-up and uninvested sessions and the first fill of a benchmark run (``benchmark_run``)."""
    sheet = res.result_inputs["sheet"]
    (entity,) = sheet.universe.static.entities
    (cls,) = sheet.instruments.values()
    booked, closes = _stream_sessions(res.prepared, entity, cls.kind)
    stale: list[date] = []
    catch_up: list[date] = []
    if booked:
        first = min(booked)
        prev_stale = False
        for s in closes:
            if s <= first:
                continue
            is_stale = s not in booked
            if is_stale:
                stale.append(s)
            elif prev_stale and cls.kind != "return":
                catch_up.append(s)
            prev_stale = is_stale
    first_fill = next((t.session for rec in res.intervals for t in rec.trades), None)
    uninvested = tuple(s for s in closes if first_fill is None or s <= first_fill)
    return BenchmarkSessions(tuple(stale), tuple(catch_up), first_fill, uninvested)


_STALE_TEXT = {
    "price": "the benchmark earned 0 there and the next close (with the actions in between) carried the move",
    "index": "the benchmark earned 0 there and the next level carried the move",
}


def benchmark_run(sheet: StrategySheet, catalog, real: BacktestResult | None = None) -> BacktestResult:
    """The benchmark's engine run (see the module docstring). With ``real``, the strategy run of ``sheet`` it
    serves: a run of another sheet, or a partial run, is ``[bad_option]``; on other data ``[data_mismatch]``."""
    b = _benchmark_ref(sheet)
    if real is not None:
        if real.sheet_hash != sheet_hash(sheet):
            raise QuantLabError("bad_option", "the real run given is a run of another sheet")
        if real.prepared is None or not real.prepared.complete or real.root_as_of != sheet.period.as_of:
            raise QuantLabError(
                "bad_option",
                "the real run given stops before period.as_of: the benchmark serves a complete run",
            )
        if real.data_fingerprint != catalog_fingerprint(catalog):
            raise QuantLabError("data_mismatch", "the real run was booked on other data than this catalog's")
    bs = benchmark_sheet(sheet, catalog)
    res = run_backtest(bs, catalog, options=RunOptions(lookahead=False, ledger=False))
    policy = sheet.universe.delisting
    if res.counters.get("delistings"):
        raise QuantLabError(
            "benchmark_delisted",
            f"benchmark {b.entity!r} went without a booked print until {policy.stale_sessions} sessions lay between "
            f"its last print and a close: the run would book the delisting return ({policy.delisting_return.long}) "
            "as a benchmark loss; complete the benchmark's prices, or choose another benchmark",
        )
    flags = benchmark_session_flags(res)
    if flags.first_fill is None:
        raise QuantLabError(
            "benchmark_never_held",
            f"no order on benchmark {b.entity!r} filled in the period: it has no tradable price at a decision "
            "with a print after it; check its dates against the period",
        )
    kind = bs.instruments[b.instrument].kind
    n = len(flags.stale)
    if kind == "return" and n:
        raise QuantLabError(
            "benchmark_return_gap",
            f"benchmark {b.entity!r} (a return class) has {n} session(s) without a return, first "
            f"{flags.stale[0].isoformat()}: a return never received is a move lost, so its total return would be "
            "wrong; complete its returns, or choose a price or index benchmark",
        )
    res.counters["benchmark_stale_sessions"] = n
    if n:
        res.disclosures.append(
            Disclosure(
                "benchmark_stale_sessions",
                f"{n} session(s) of the period without a booked benchmark print: {_STALE_TEXT[kind]}",
                n,
            )
        )
    u = len(flags.uninvested)
    res.counters["benchmark_uninvested_sessions"] = u
    hh, mm = (int(x) for x in bs.execution.availability.cutoff_local.split(":"))
    avail = AvailabilityRule(bs.schedule.calendar, time(hh, mm), bs.execution.availability.lag_sessions)
    earliest = avail.first_tradable_session(res.decisions[0].at)
    unavoidable = sum(1 for s in flags.uninvested if s <= earliest)
    if u > unavoidable:
        res.disclosures.append(
            Disclosure(
                "benchmark_held_late",
                f"the benchmark was first held at the close of {flags.first_fill.isoformat()}: {u} session(s) of the "
                f"period uninvested, {u - unavoidable} more than an order of the first decision needs",
                u,
            )
        )
    return res
