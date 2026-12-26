"""Inference on a run: the benchmark run, the registered statistic series and its analytic inference.

``benchmark_sheet(sheet, catalog=None)`` derives the sheet that holds the benchmark (``hypothesis.benchmark``,
else ``evaluation.benchmark``): its instrument class alone, restricted to the benchmark entity (``entities``) at
zero cost; a static universe of that entity selected at ``period.start`` (with ``catalog``, at the benchmark's
first price known at ``period.as_of`` when that is later); the ``constant`` model, the ``score`` rule, long only
at gross 1; no hypothesis and no look-ahead test. Period, sources, schedule, cash, execution, seed and the
delisting policy are the sheet's own. The benchmark run's ``result_inputs["sheet"]`` is the sheet it ran.

``benchmark_run(sheet, catalog)`` runs it through the engine, so the benchmark is booked as the strategy is:
first release (a late print is booked when it becomes known, never back-filled; a correction is attributed to the
session it corrects, as the strategy's), the sheet's cash, the same fills. It refuses:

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

``statistic_series(sheet, real, *, benchmark)`` gives the series whose mean is the registered quantity (excess
return, Dimson alpha residual, active return, per-decision rank IC, or on one entity the Amihud-Hurvich z
series), read from ``booked_entity_returns`` and ``next_period_returns`` (the run's booked growths: first release, a
correction placed on the session it corrects) and, for the benchmark quantities, from the paired observations of ``_benchmark_pairs``.
``registered_inference`` gives its analytic leg and ``benchmark_risk`` the beta and correlation to the
benchmark. See docs/INFERENCE.md (the registered statistic of a backtest) and docs/BACKTEST.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, time
from itertools import pairwise
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from scipy.stats import t as student_t

from quant_lab.backtest.engine import BacktestResult, CloseEnd, PreparedRun, RunOptions, run_backtest
from quant_lab.backtest.instruments import (
    Disclosure,
    FirstMark,
    MarkBatch,
    MarkCorrection,
    NewMark,
    OlderCorrection,
    SegmentDelta,
)
from quant_lab.backtest.schedule import availability_rule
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
    verified_sheet_hash,
)
from quant_lab.data.snapshot import catalog_fingerprint
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView
from quant_lab.stats.hac import ewc_lrv, ewc_nu, hac_mean, ols_hac
from quant_lab.stats.predictive import ah_statistic_series, amihud_hurvich

__all__ = [
    "AH_PERSISTENT_RHO",
    "BENCHMARK_MODEL",
    "IC_MIN_NAMES",
    "INFERENCE_MIN_N",
    "NO_HYPOTHESIS",
    "BenchmarkSessions",
    "RegisteredInference",
    "StatisticSeries",
    "benchmark_risk",
    "benchmark_run",
    "benchmark_session_flags",
    "benchmark_sheet",
    "booked_entity_returns",
    "next_period_returns",
    "registered_inference",
    "series_disclosures",
    "statistic_series",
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
        if real.sheet_hash != verified_sheet_hash(sheet):
            raise QuantLabError("bad_option", "the real run given is a run of another sheet")
        if real.prepared is None or not real.prepared.complete or real.root_as_of != sheet.period.as_of:
            raise QuantLabError(
                "bad_option",
                "the real run given stops before period.as_of: the benchmark serves a complete run",
            )
        if real.data_fingerprint != catalog_fingerprint(catalog):
            raise QuantLabError("data_mismatch", "the real run was booked on other data than this catalog's")
    bs = benchmark_sheet(sheet, catalog)
    res = run_backtest(bs, catalog, options=RunOptions(lookahead=False, ledger=False, statistic=False))
    policy = sheet.universe.delisting
    if res.counters.get("delistings"):
        raise QuantLabError(
            "benchmark_delisted",
            f"benchmark {b.entity!r} went without a booked print until {policy.stale_sessions} sessions lay between "
            f"its last print and a close: the run would book an exit's return ({policy.delisting_return.long} without a "
            "table of exits) as the benchmark's; complete the benchmark's prices, or choose another benchmark",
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
    if res.counters.get("fills_repriced"):  # reaches the strategy's result with the other benchmark_ codes
        res.disclosures.append(
            Disclosure(
                "benchmark_fills_repriced",
                f"{res.counters['fills_repriced']} benchmark fill(s) re-priced at a corrected print at constant units",
                res.counters["fills_repriced"],
            )
        )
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
    avail = availability_rule(bs)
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


# --- the registered statistic series --------------------------------------------------------------------------

IC_MIN_NAMES = 3
"""A decision whose rank IC has fewer names with a finite score and a finite next-period return is dropped
(``ic_too_few_names``) [OURS]."""

ALPHA_MATCH_TOL = 1e-10
"""``registered_inference`` refuses an alpha series whose mean is further from the recomputed Dimson alpha than
this (relative to ``max(1, |alpha|)``), and a one-entity ``signal_link`` series with a value further from the
recomputed one than this (absolute plus relative) [OURS: rounding only]."""

INFERENCE_MIN_N = 20
"""A registered statistic series with fewer observations gives ``not_enough_data`` (no t, no p) [OURS: as
``stats.predictive.AH_MIN_N``]; the deflated Sharpe ratio's caller reads the same gate."""

NO_HYPOTHESIS = ("excess_return", "greater", 0.0)
"""The quantity, direction and threshold of a run without a hypothesis [OURS: the excess return, as the
deflated Sharpe ratio reads it]."""

AH_PERSISTENT_RHO = 0.95
"""The one-sided Amihud-Hurvich test discloses ``ah_one_sided_oversized_near_unit_root`` only when the score is
this persistent or more (``rho_c``, the bias-corrected autoregression of the score; an unknown ``rho_c`` discloses)
[OURS]: below it the test's size is near its level."""

AH_ONE_SIDED_TEXT = (
    f"one-sided Amihud-Hurvich test on a very persistent score (rho_c at or above {AH_PERSISTENT_RHO:g}): near a "
    "unit root its rate in the direction of the bias is above its level (about 8 % of tested worlds at 5 % with "
    "260 decisions, 6.4 % with 520, on Stambaugh's fixture rho 0.99, innovation correlation -0.9), and about a "
    "quarter of such worlds give not enough data at 260; the decision also needs the time shift's null below the "
    "level, and the two together reject about 5 % of such worlds at 260"
)


@dataclass(frozen=True, eq=False)
class StatisticSeries:
    """The series whose mean is the registered quantity. ``dates`` are aware UTC instants: a session's close
    (``frequency="session"``) or a decision's instant (``"decision"``). A date labels the observation; it is not
    when the value became known (a decision's IC needs the returns up to the next fill, and a session's return
    may include entries booked later). ``dropped`` counts what was left out
    (never filled), only the nonzero counts; ``meta`` holds the context (``one_entity`` for ``signal_link``,
    ``no_cash_rate``, Dimson betas)."""

    quantity: str
    frequency: Literal["session", "decision"]
    dates: tuple[datetime, ...]
    values: np.ndarray
    benchmark: str | None = None
    dropped: dict[str, int] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"date": list(self.dates), "value": np.asarray(self.values, dtype=float)})


@dataclass(frozen=True)
class RegisteredInference:
    """The analytic leg of the registered quantity. ``p_one_sided`` is in the registered direction
    (``greater``: ``1 - F(t)``, ``less``: ``F(t)``, ``two_sided``: the two-sided p); ``F`` is Student's t with
    ``nu`` degrees of freedom (EWC), or the standard normal when ``nu`` is ``None`` (Amihud-Hurvich).
    ``t`` is on ``estimate - threshold``. ``reason`` is ``None`` or why there is no t (``not_enough_data``,
    ``zero_variance``, ``degenerate_lrv``, ``series_hole``, ``singular_design``)."""

    quantity: str
    direction: str
    threshold: float
    estimate: float
    se: float
    t: float
    nu: int | None
    p_one_sided: float
    p_two_sided: float
    n: int
    method: Literal["ewc_mean", "dimson_ewc", "amihud_hurvich"]
    reason: str | None
    extra: dict[str, Any] = field(default_factory=dict)
    disclosures: tuple[Disclosure, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        from quant_lab.stats._common import json_safe

        d = {f: getattr(self, f) for f in (
            "quantity", "direction", "threshold", "estimate", "se", "t", "nu", "p_one_sided", "p_two_sided", "n",
            "method", "reason", "extra")}  # fmt: skip
        d["disclosures"] = [
            {"code": x.code, "message": x.message, "count": x.count} for x in self.disclosures
        ]
        return json_safe(d)


def _run_sheet(real: BacktestResult) -> StrategySheet:
    return real.result_inputs["sheet"]


def _calendar(real: BacktestResult, calendar) -> TradingCalendar:
    if calendar is not None:
        return calendar
    cal = real.result_inputs.get("calendar")
    return cal if cal is not None else TradingCalendar(_run_sheet(real).schedule.calendar)


def _hypothesis(sheet: StrategySheet) -> tuple[str, str, float]:
    h = sheet.hypothesis
    if h is None:
        return NO_HYPOTHESIS
    return h.quantity, h.direction, float(h.threshold)


_NO_PREV = np.iinfo(np.int64).max


def _day(d: date) -> int:
    return int(np.datetime64(d, "D").astype(np.int64))


def _date(day: int) -> date:
    return np.datetime64(int(day), "D").astype(date)


def _factor_rows(prepared: PreparedRun):
    """Per booked event, in stream order: entity, the session it is placed on (as the attribution curve places
    its P&L), the session from which it scales the entity's level, its growth factor and, for a mark's growth,
    the day number of the session it grows from (``_NO_PREV`` otherwise); a ``SegmentDelta`` carries its segment and delta instead,
    resolved by ``_resolve_deltas``."""
    ents: list[str] = []
    place: list[date] = []
    eff: list[date] = []
    fac: list[float] = []
    prev: list[int] = []  # day numbers, _NO_PREV for a factor that is not a mark's growth
    known: list[datetime | None] = []  # a mark's known_at, None for other factors
    firsts: dict[str, tuple[date, datetime]] = {}  # the first marks (no growth): session and known_at
    deltas: list[tuple[int, SegmentDelta]] = []
    lives: dict[
        str, list[tuple[date, datetime, int]]
    ] = {}  # each first mark: session, known_at, factor rows before
    for items in (*prepared.intervals, prepared.final):
        for it in items:
            t = type(it)
            if t is MarkBatch:
                ents.extend(it.entities)
                place.extend(it.sessions)
                eff.extend(it.sessions)
                fac.extend(it.growth.tolist())
                ud = np.array([_day(q) for q in it.prev_sessions], dtype=np.int64)
                prev.extend(ud[it.prev_inverse].tolist())
                known.extend(it.known)
            elif t is NewMark:
                ents.append(it.entity)
                place.append(it.session)
                eff.append(it.session)
                fac.append(it.growth)
                prev.append(_day(it.prev_session))
                known.append(it.known_at)
            elif t is MarkCorrection:
                ents.append(it.entity)
                place.append(it.session)
                eff.append(it.session)
                fac.append(it.ratio)
                prev.append(_NO_PREV)
                known.append(None)
            elif t is OlderCorrection and it.ratio is not None:
                # the move goes back to the corrected session, from the session that carried it (as the ledger)
                for at, f in ((it.session, it.ratio), (it.carried_to, it.after / it.ratio)):
                    ents.append(it.entity)
                    place.append(at)
                    eff.append(at)
                    fac.append(f)
                    prev.append(_NO_PREV)
                    known.append(None)
            elif t is SegmentDelta:
                deltas.append((len(fac), it))
                ents.append(it.entity)
                place.append(it.session)
                eff.append(it.end_session)
                fac.append(math.nan)  # resolved below
                prev.append(_NO_PREV)
                known.append(None)
            elif t is FirstMark:  # the latest one: a reused id restarts the name (see ``_booked``)
                firsts[it.entity] = (it.session, it.known_at)
                lives.setdefault(it.entity, []).append((it.session, it.known_at, len(fac)))
    return ents, place, eff, fac, prev, known, firsts, deltas, lives


def _resolve_deltas(ents, eff, fac, deltas) -> None:
    """A late action or a late return scales the entity's level from its segment's end by
    ``k = 1 + delta / (L(b) / L(a))``, as the ledger does, with ``L(b) / L(a)`` the product of the factors
    booked before it whose level session lies in ``(a, b]``."""
    if not deltas:
        return
    by_entity: dict[str, list[int]] = {}
    for i, e in enumerate(ents):
        by_entity.setdefault(e, []).append(i)
    for j, ev in deltas:
        g = 1.0
        for i in by_entity[ev.entity]:
            if i >= j:
                break
            if ev.start_session < eff[i] <= ev.end_session:
                g *= fac[i]
        fac[j] = 1.0 + ev.delta / g


@dataclass(frozen=True)
class _Booked:
    sessions: list[date]
    names: list[str]
    growth: np.ndarray  # sessions x names, the product of the factors placed there (NaN where none)
    prev: np.ndarray  # sessions x names, the earliest session a mark's growth placed there grows from (day)
    last_print: np.ndarray  # per name, the last session a mark was booked for (day; _NO_PREV when none)
    delisted: (
        np.ndarray
    )  # per name, the close at which the policy delists it for good (day; _NO_PREV when not)
    # per name code, the earlier lives of a reused id: (exit close day or _NO_PREV, the next life's first mark day,
    # the life's last print day)
    restarts: dict[int, list[tuple[int, int, int]]] = field(default_factory=dict)


def _final_delistings(last_print, last_known, sessions, sheet: StrategySheet, cal: TradingCalendar):
    """Per name, the close at which the delisting policy flags its final mark stale (prints never resume after
    it; held or not), as a day number; ``_NO_PREV`` when that never happens in the run. The engine's stale check
    runs at each close of the period on the marks booked by then: the final mark is stale at the first such
    close at or after its ``known_at`` with at least ``stale_sessions`` sessions strictly between."""
    from quant_lab.backtest.universe import DelistingPolicy

    out = np.full(last_print.shape, _NO_PREV, dtype=np.int64)
    if not len(sessions):
        return out
    n = DelistingPolicy.from_sheet(sheet).stale_sessions
    cal_days = cal.session_days().astype("datetime64[D]").astype(np.int64)
    p_days = np.array([_day(x) for x in sessions], dtype=np.int64)
    p_close = np.array([cal.close_utc(x).timestamp() for x in sessions], dtype=float)
    for j in np.flatnonzero(last_print != _NO_PREV).tolist():
        k = int(np.searchsorted(cal_days, last_print[j], side="left")) + n + 1
        if k >= len(cal_days):
            continue
        i = max(int(np.searchsorted(p_days, cal_days[k], side="left")),
                int(np.searchsorted(p_close, last_known[j], side="left")))  # fmt: skip
        if i < len(p_days):
            out[j] = p_days[i]
    return out


def _booked(real: BacktestResult, calendar: TradingCalendar) -> _Booked:
    sessions = list(real.equity["session"]) if real.equity is not None else []
    ents, place, eff, fac, prev, known, firsts, deltas, lives = _factor_rows(real.prepared)
    _resolve_deltas(ents, eff, fac, deltas)
    names = sorted(set(ents) | set(firsts))
    col = {e: j for j, e in enumerate(names)}
    row = {s: i for i, s in enumerate(sessions)}
    out = np.ones((len(sessions), len(names)))
    hit = np.zeros(out.shape, dtype=bool)
    pv = np.full(out.shape, _NO_PREV, dtype=np.int64)
    ri = np.fromiter((row.get(s, -1) for s in place), dtype=np.intp, count=len(place))
    ci = np.fromiter((col[e] for e in ents), dtype=np.intp, count=len(ents))
    pdays = np.asarray(prev, dtype=np.int64)
    ok = ri >= 0
    if ok.any():
        np.multiply.at(out, (ri[ok], ci[ok]), np.asarray(fac, dtype=float)[ok])
        hit[ri[ok], ci[ok]] = True
        np.minimum.at(pv, (ri[ok], ci[ok]), pdays[ok])
    out[~hit] = np.nan
    # each name's final mark: its last mark row in stream order (marks come in session order), else its first mark
    last = np.full(len(names), _NO_PREV, dtype=np.int64)
    last_known = np.full(len(names), np.inf)
    for e, (d, k) in firsts.items():
        last[col[e]], last_known[col[e]] = _day(d), k.timestamp()
    rows = np.flatnonzero(pdays != _NO_PREV)
    if rows.size:
        rev = rows[::-1]
        codes, at = np.unique(ci[rev], return_index=True)
        for c, r in zip(codes.tolist(), rev[at].tolist(), strict=True):
            if (
                r >= lives.get(names[c], [(None, None, 0)])[-1][2]
            ):  # a mark of the last life (a restart's first mark stands otherwise)
                last[c], last_known[c] = _day(place[r]), known[r].timestamp()
    sheet = _run_sheet(real)
    delisted = _final_delistings(last, last_known, sessions, sheet, calendar)
    # a reused id: each life but the last ends in its own exit, at the close where its last mark goes stale
    restarts: dict[int, list[tuple[int, int, int]]] = {}
    for e, firsts_e in lives.items():
        for (s0, k0, _), (s1, _, n1) in pairwise(firsts_e):
            mine = [r for r in rows.tolist() if r < n1 and ents[r] == e]
            lp, lk = (
                (_day(place[mine[-1]]), known[mine[-1]].timestamp()) if mine else (_day(s0), k0.timestamp())
            )
            x = _final_delistings(np.array([lp]), np.array([lk]), sessions, sheet, calendar)[0]
            restarts.setdefault(col[e], []).append((int(x), _day(s1), int(lp)))
    return _Booked(sessions, names, out, pv, last, delisted, restarts)


def booked_entity_returns(real: BacktestResult, calendar=None) -> pd.DataFrame:
    """Sessions (the run's equity sessions) x entities: the product of every growth booked for the entity and
    placed on that session, minus 1. Growths are the run's first-release ones: ``NewMark`` and ``MarkBatch``
    growths on their session, mark corrections on the corrected mark's session, late actions and late returns
    (``SegmentDelta``) on their own session as the factor ``1 + delta / (L(b) / L(a))`` of their segment, as
    the attribution curve places their P&L. A revision of an older session (``OlderCorrection``) is the factor
    ``ratio`` on its session and ``after / ratio`` on the session that carried it, as the attribution moves it; a late
    first print (``LatePrint``) is never booked, so never here. NaN where nothing is booked. An entity's
    factors are booked whether or not the run held it; a delisting return is a position's exit, not a growth,
    and is not here (``next_period_returns`` applies it). The sessions are the run's own."""
    bk = _booked(real, _calendar(real, calendar))
    return pd.DataFrame(bk.growth - 1.0, index=pd.Index(bk.sessions, dtype=object, name="session"),
                        columns=bk.names)  # fmt: skip


def _fill_sessions(real: BacktestResult, calendar: TradingCalendar) -> list[date]:
    sheet = _run_sheet(real)
    avail = availability_rule(sheet)
    return [avail.first_tradable_session(d.at) for d in real.decisions]


def _exit_policy(real: BacktestResult):
    """The policy the run booked its exits with."""
    from quant_lab.backtest.universe import DelistingPolicy

    policy = real.result_inputs.get("policy")
    if policy is None:
        sheet = _run_sheet(real)
        if sheet.universe.delisting.exits is not None:
            raise QuantLabError(
                "exit_policy_missing",
                "the sheet declares a table of exits and the result does not carry the policy that read it: use the "
                "result of run_backtest",
            )
        policy = DelistingPolicy.from_sheet(sheet)
    return policy


def _long_exits(policy, names: list[str], last_print: np.ndarray) -> np.ndarray:
    """Per name, 1 + the return a long position books when it leaves after its last print."""
    out = np.full(len(names), 1.0 + policy.return_long)
    if policy.table is not None:
        for j in np.flatnonzero(last_print != _NO_PREV).tolist():
            if names[j] in policy.table.entities:
                out[j] = 1.0 + policy.exit_for(names[j], _date(last_print[j]), 1.0).ret
    return out


@dataclass(frozen=True)
class _Windows:
    returns: np.ndarray  # decisions x names
    names: list[str]
    spans_fill: np.ndarray  # bool: a growth from before f_d left out of the window
    delisted: np.ndarray  # bool: the window ends in the policy's delisting return
    partial: np.ndarray  # bool: prints stop inside the window, no delisting in the run: NaN
    after: np.ndarray  # bool: the name was delisted at or before f_d: NaN


def _windows(real: BacktestResult, calendar: TradingCalendar) -> _Windows:
    bk = _booked(real, calendar)
    policy = _exit_policy(real)
    xr = _long_exits(policy, bk.names, bk.last_print)
    sessions = np.array(bk.sessions, dtype=object)
    f = _fill_sessions(real, calendar)
    shape = (len(f), len(bk.names))
    out = np.full(shape, np.nan)
    spans, dl, partial, after = (np.zeros(shape, bool) for _ in range(4))
    for k, fd in enumerate(f):
        lo = int(np.searchsorted(sessions, fd, side="right"))
        last_day = _day(sessions[-1]) if len(sessions) else _day(fd)
        if k + 1 < len(f):
            hi = int(np.searchsorted(sessions, f[k + 1], side="right"))
            end = min(_day(f[k + 1]), last_day)  # a next fill after the period: the window ends with it
        else:
            hi = len(sessions)
            end = last_day
        g = bk.growth[lo:hi].copy() if hi > lo else np.full((0, shape[1]), np.nan)
        # a mark's growth from before the fill: the holding never earned it
        across = bk.prev[lo:hi] < _day(fd)
        spans[k] = across.any(axis=0)
        g[across] = np.nan
        seen = ~np.isnan(g).all(axis=0)
        base = np.ones(shape[1])
        base[seen] = np.nanprod(g[:, seen], axis=0)
        out[k, seen] = base[seen] - 1.0
        start = _day(fd)
        # the exit is booked once, in the window whose interval holds the delisting close; an earlier window in
        # which prints stop keeps its booked growths; a later one has no return
        gone_here = (bk.delisted > start) & (bk.delisted <= end)
        out[k, gone_here] = base[gone_here] * xr[gone_here] - 1.0
        dl[k] = gone_here
        after[k] = bk.delisted <= start
        out[k, after[k]] = np.nan
        partial[k] = (bk.last_print < end) & (bk.delisted == _NO_PREV)
        out[k, partial[k]] = np.nan
        for (
            j,
            lives_j,
        ) in bk.restarts.items():  # an earlier life: its exit, then NaN up to the next first mark
            for x, first, lp in lives_j:
                if x != _NO_PREV and start < x <= end:
                    xl = 1.0 + policy.exit_for(bk.names[j], _date(lp), 1.0).ret
                    out[k, j] = base[j] * xl - 1.0 if seen[j] else xl - 1.0
                    dl[k, j], partial[k, j] = True, False
                elif x != _NO_PREV and x <= start < first:
                    out[k, j] = np.nan
                    after[k, j] = True
    return _Windows(out, bk.names, spans, dl, partial, after)


def next_period_returns(real: BacktestResult, calendar=None) -> pd.DataFrame:
    """Decisions (their index) x entities: the compounded booked return (``booked_entity_returns``) over the
    sessions after decision d's first tradable session ``f_d`` (where its orders fill, at the close) up to and
    including ``f_{d+1}``; the last decision runs to the run's last session. A name's window starts at its first
    print on or after ``f_d``, as a fill does: a mark's growth from a session before ``f_d`` (a name stale at
    the fill) is left out (``attrs["return_spans_fill"]``). The return of a long's exit
    (``DelistingPolicy.exit_for``: the declared table's, else the policy's long return) is booked once
    per name, as the strategy books it: in the window whose interval holds the delisting close, compounded with
    what was booked there (``attrs["delisted"]``). An earlier window in which the prints stop keeps its booked
    growths; a later window is NaN (``attrs["after_delisting"]``). A name whose prints stop with no delisting in
    the run is NaN (``attrs["partial_window"]``). NaN where nothing is booked."""
    w = _windows(real, _calendar(real, calendar))
    idx = pd.Index([d.index for d in real.decisions], name="decision")
    df = pd.DataFrame(w.returns, index=idx, columns=list(w.names))
    df.attrs.update(return_spans_fill=int(w.spans_fill.sum()), delisted=int(w.delisted.sum()),
                    partial_window=int(w.partial.sum()), after_delisting=int(w.after.sum()))  # fmt: skip
    return df


def _benchmark_name(sheet: StrategySheet) -> str | None:
    h = sheet.hypothesis
    b = (h.benchmark if h is not None else None) or sheet.evaluation.benchmark
    return None if b is None else f"{b.instrument}:{b.entity}"


def _need_benchmark(benchmark: BacktestResult | None, quantity: str) -> BacktestResult:
    if benchmark is None:
        raise QuantLabError(
            "benchmark_missing",
            f"{quantity} needs the benchmark run (benchmark_run(sheet, catalog, real=...), or the run's own "
            "BacktestResult.benchmark)",
        )
    return benchmark


@dataclass(frozen=True)
class _Pairs:
    """Strategy and benchmark returns on common observations (see ``_benchmark_pairs``)."""

    sessions: list[date]
    y: np.ndarray  # strategy attribution return
    y_cash: np.ndarray
    x: np.ndarray  # benchmark attribution return
    x_cash: np.ndarray
    dropped: dict[str, int]
    merged: int
    benchmark_bankrupt: date | None = None  # the benchmark's bankruptcy session when it came first


def _benchmark_pairs(real: BacktestResult, benchmark: BacktestResult) -> _Pairs:
    """The strategy's and the benchmark's returns on common sessions. The benchmark's uninvested sessions (up
    to and including its first fill) are dropped (``benchmark_uninvested``); its stale sessions (no booked
    print: it earned 0 there) are merged into the catch-up session after them, whose growth carries their
    move, with the strategy's return compounded over the same sessions [OURS], so both sides of an observation
    cover the same stretch (``benchmark_missing`` counts the sessions without an observation of their own;
    stale sessions at the end, with no catch-up, are dropped). Sessions of one run missing in the other are
    dropped (``benchmark_session_absent``). The strategy keeps its sessions up to its own bankruptcy session under
    ``on_bankrupt: stop``; a benchmark bankrupt first or on that session, in either mode, ends the pairs strictly
    before its bankruptcy session (``after_bankruptcy`` counts what leaves; ``benchmark_bankrupt`` when it went
    first)."""
    flags = benchmark_session_flags(benchmark)
    a = real.equity.set_index("session")
    b = benchmark.equity.set_index("session")
    common = [s for s in a.index if s in b.index]
    dropped: dict[str, int] = {}
    absent = len(a) + len(b) - 2 * len(common)
    if absent:
        dropped["benchmark_session_absent"] = absent
    rs = real.bankruptcy.session if bankruptcy_cut(real) is not None else None
    bk = getattr(benchmark, "bankruptcy", None)
    bs = None if bk is None else bk.session
    bench_first = None
    if rs is not None or bs is not None:
        # the strategy keeps its own bankruptcy session (floored there, under stop); a benchmark that goes bankrupt
        # first or on that session, in either mode, ends the pairs strictly before it: its fall to zero is not an
        # observation of the strategy against it (one rule with the net leg's reference)
        if bs is not None and (rs is None or bs <= rs):
            keep = [s for s in common if s < bs]
        else:
            keep = [s for s in common if s <= rs]
        if len(keep) < len(common):
            dropped["after_bankruptcy"] = len(common) - len(keep)
        common = keep
        own = real.bankruptcy.session if getattr(real, "bankruptcy", None) is not None else None
        if bs is not None and (own is None or bs < own):  # before the strategy's bankruptcy, in any mode
            bench_first = bs
    uninvested = set(flags.uninvested)
    stale = set(flags.stale)
    cols = ("attribution_return", "cash_return")
    r = np.column_stack([a.loc[common, list(cols)].to_numpy(dtype=float),
                         b.loc[common, list(cols)].to_numpy(dtype=float)])  # fmt: skip
    out_s: list[date] = []
    rows: list[np.ndarray] = []
    start: int | None = None  # the first stale session waiting for its catch-up
    n_uninv = n_missing = merged = 0
    for i, s in enumerate(common):
        if s in uninvested:
            n_uninv += 1
            continue
        if s in stale:
            start = i if start is None else start
            continue
        lo = i if start is None else start
        n_missing += i - lo
        merged += i - lo
        start = None
        out_s.append(s)
        rows.append((1.0 + r[lo : i + 1]).prod(axis=0) - 1.0 if i > lo else r[i])
    if start is not None:
        n_missing += len(common) - start
    if n_missing:
        dropped["benchmark_missing"] = n_missing
    if n_uninv:
        dropped["benchmark_uninvested"] = n_uninv
    m = np.vstack(rows) if rows else np.zeros((0, 4))
    return _Pairs(out_s, m[:, 0], m[:, 1], m[:, 2], m[:, 3], dropped, merged, bench_first)


def _alpha_design(real: BacktestResult, benchmark: BacktestResult) -> tuple[np.ndarray, np.ndarray]:
    """The strategy's and the benchmark's excess returns on the paired observations (``_benchmark_pairs``)."""
    p = _benchmark_pairs(real, benchmark)
    return p.y - p.y_cash, p.x - p.x_cash


def _dimson(y: np.ndarray, x: np.ndarray) -> np.ndarray | None:
    """OLS of ``y_t`` on ``(1, x_t, x_{t-1})`` (rows from the second observation): ``[alpha, beta0, beta1]``,
    or ``None`` with fewer than 4 rows or a singular design."""
    if y.size < 5:
        return None
    X = np.column_stack([np.ones(y.size - 1), x[1:], x[:-1]])
    if np.linalg.matrix_rank(X) < 3:
        return None
    return np.linalg.lstsq(X, y[1:], rcond=None)[0]


def _closes(cal: TradingCalendar, sessions) -> tuple[datetime, ...]:
    return tuple(cal.close_utc(s) for s in sessions)


def bankruptcy_cut(real: BacktestResult) -> int | None:
    """The equity row the statistics stop at: the bankruptcy row under ``on_bankrupt: stop``
    (``real.bankruptcy``), else ``None`` (no cut)."""
    bk = getattr(real, "bankruptcy", None)
    return bk.row if bk is not None and bk.mode == "stop" else None


def bankruptcy_close(real: BacktestResult) -> datetime | None:
    """The close of the bankruptcy session under ``on_bankrupt: stop`` (``bankruptcy_cut``): a decision series
    keeps the decisions at or before it."""
    if bankruptcy_cut(real) is None:
        return None
    return _calendar(real, None).close_utc(real.bankruptcy.session)


def _universe_entities(real: BacktestResult) -> set[str]:
    return {e for dl in real.decision_lines for e in dl["universe"]}


@dataclass(frozen=True)
class _OneEntity:
    """The one entity's next-period returns and window masks per decision (``_windows``' column; NaN and False
    when the entity has no booked column)."""

    returns: np.ndarray
    spans_fill: np.ndarray | None
    partial: np.ndarray | None
    after: np.ndarray | None
    delisted: np.ndarray | None


def _one_entity_inputs(real: BacktestResult, cal: TradingCalendar) -> tuple[str, _OneEntity]:
    (entity,) = _universe_entities(real)
    w = _windows(real, cal)
    j = w.names.index(entity) if entity in w.names else None
    if j is None:
        return entity, _OneEntity(np.full(len(real.decisions), np.nan), None, None, None, None)
    return entity, _OneEntity(w.returns[:, j], w.spans_fill[:, j], w.partial[:, j], w.after[:, j],
                              w.delisted[:, j])  # fmt: skip


def _one_entity_scores(real: BacktestResult, entity: str) -> np.ndarray:
    x = np.full(len(real.decisions), np.nan)
    for d in range(x.size):
        p = real.predictions.get(d)
        if p is not None and entity in p.scores:
            x[d] = float(p.scores[entity])
    return x


def _one_entity_stretch(x: np.ndarray, oe: _OneEntity):
    """``x_0..x_n`` and ``y_1..y_n`` on the contiguous stretch of scored decisions of the score path ``x`` (one
    value per decision); see ``_one_entity_xy``."""
    D = x.size
    scored = np.flatnonzero(np.isfinite(x))
    dropped: dict[str, int] = {}
    meta: dict[str, Any] = {}
    if scored.size < 2:
        if D - scored.size:
            dropped["score_missing"] = int(D - scored.size)
        return np.zeros(0), np.zeros(0), 0, dropped, meta, "not_enough_data"
    k0, k1 = int(scored[0]), int(scored[-1])
    if D - (k1 - k0 + 1):
        dropped["score_missing"] = int(D - (k1 - k0 + 1))
    xs, ys = x[k0 : k1 + 1], oe.returns[k0:k1]
    if oe.spans_fill is not None:
        for code, mask in (("return_spans_fill", oe.spans_fill), ("ic_partial_window", oe.partial),
                           ("ic_after_delisting", oe.after)):  # fmt: skip
            n = int(mask[k0:k1].sum())
            if n:
                dropped[code] = n
        meta["ic_delisted_names"] = int(oe.delisted[k0:k1].sum())
    if np.isnan(xs).any() or np.isnan(ys).any():
        return xs, ys, k0, dropped, meta, "series_hole"
    return xs, ys, k0, dropped, meta, None


def _one_entity_xy(real: BacktestResult, cal: TradingCalendar):
    """The one entity's scores ``x_0..x_n`` and returns ``y_1..y_n`` (``y_t`` the return over the period after
    decision ``t - 1``, as ``next_period_returns`` gives it) on the contiguous stretch of scored decisions; the
    last decision's return has no next score and is not used. Returns ``(x, y, first decision, dropped, meta,
    reason)``; a hole inside the stretch (an unscored decision, or a window without a return) is
    ``series_hole`` (a time series is never compacted)."""
    entity, oe = _one_entity_inputs(real, cal)
    x = _one_entity_scores(real, entity)
    n = live_decisions(real)
    if n == x.size:
        return _one_entity_stretch(x, oe)
    cut = _OneEntity(*(None if a is None else a[:n] for a in (oe.returns, oe.spans_fill, oe.partial, oe.after,
                                                              oe.delisted)))  # fmt: skip
    xs, ys, k0, dropped, meta, reason = _one_entity_stretch(x[:n], cut)
    return xs, ys, k0, {**dropped, "after_bankruptcy": int(x.size - n)}, meta, reason


def metrics_cut(real: BacktestResult) -> tuple[pd.DataFrame, int]:
    """What ``performance_metrics`` reads of a run: its equity rows up to and including the bankruptcy row under
    ``on_bankrupt: stop`` (``bankruptcy_cut``; every row otherwise), and ``n``, how many of its decisions (from the
    first) enter the turnover and how many of its intervals (``BacktestResult.intervals``, decision ``i`` to
    ``i + 1``) enter the cash legs: under ``stop``, the decisions strictly before the bankruptcy session's close
    [OURS: a decision at that close trades after the fall to zero], whose intervals end with the one holding that
    close (at the schedule's grain: a weekly schedule's last interval may book a few sessions after it)."""
    b = bankruptcy_cut(real)
    if b is None:
        return real.equity, len(real.decisions)
    cut = bankruptcy_close(real)
    return real.equity.iloc[: b + 1], sum(1 for d in real.decisions if d.at < cut)


def live_decisions(real: BacktestResult) -> int:
    """How many decisions (from the first) a decision series keeps: those at or before the close of the
    bankruptcy session under ``on_bankrupt: stop`` (``bankruptcy_close``), else all."""
    cut = bankruptcy_close(real)
    if cut is None:
        return len(real.decisions)
    return sum(1 for d in real.decisions if d.at <= cut)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = rankdata(a, method="average"), rankdata(b, method="average")
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = math.sqrt(float(ra @ ra) * float(rb @ rb))
    return float(ra @ rb) / den if den > 0.0 else math.nan


def _ic_series(sheet: StrategySheet, real: BacktestResult, cal: TradingCalendar) -> StatisticSeries:
    w = _windows(real, cal)
    cols = {e: j for j, e in enumerate(w.names)}
    Rv = w.returns
    dates, values = [], []
    dropped: dict[str, int] = {}
    score_missing = return_missing = delisted = 0
    skipped = {dl["decision"] for dl in real.decision_lines if dl["skipped"]}

    def drop(code: str) -> None:
        dropped[code] = dropped.get(code, 0) + 1

    last = len(real.decisions) - 1
    cut = bankruptcy_close(real)
    for k, d in enumerate(real.decisions):
        if cut is not None and d.at > cut:
            drop("after_bankruptcy")
            continue
        if k == last:  # its window ends with the run, not at a next fill: a truncated period
            drop("ic_last_window")
            continue
        if d.index in skipped:
            drop("decision_skipped")
            continue
        p = real.predictions.get(d.index)
        sc, rt = [], []
        for e, v in p.scores.items() if p is not None else ():
            if not math.isfinite(v):
                score_missing += 1
                continue
            j = cols.get(e)
            if j is not None and w.spans_fill[k, j]:
                drop("return_spans_fill")
            if j is not None and w.after[k, j]:
                drop("ic_after_delisting")
                continue
            if j is not None and w.partial[k, j]:
                drop("ic_partial_window")
                continue
            r = Rv[k, j] if j is not None else math.nan
            if not math.isfinite(r):
                return_missing += 1
                continue
            delisted += int(w.delisted[k, j])
            sc.append(v)
            rt.append(r)
        if len(sc) < IC_MIN_NAMES:
            drop("ic_too_few_names")
            continue
        ic = _spearman(np.asarray(sc), np.asarray(rt))
        if math.isnan(ic):
            drop("ic_constant")
            continue
        dates.append(d.at)
        values.append(ic)
    meta = {"one_entity": False, "score_missing_names": score_missing, "return_missing_names": return_missing,
            "ic_delisted_names": delisted}  # fmt: skip
    return StatisticSeries("signal_link", "decision", tuple(dates), np.asarray(values, dtype=float), None,
                           dropped, meta)  # fmt: skip


def statistic_series(
    sheet: StrategySheet, real: BacktestResult, *, benchmark: BacktestResult | None
) -> StatisticSeries:
    """The registered quantity's series (see docs/INFERENCE.md):

    - ``excess_return`` (and a run without a hypothesis): ``attribution_return - cash_return`` per session
      (raw returns without a cash rate: ``meta["no_cash_rate"]``);
    - ``alpha``: the Dimson residual ``u = y - b0 x - b1 x_lag`` with the intercept kept, so ``mean(u)`` is the
      Dimson alpha, on the paired observations (``_benchmark_pairs``) from the second one
      (``alpha_first_lag``);
    - ``active_return``: the strategy's minus the benchmark's attribution return on the paired observations;
    - ``signal_link`` on several entities: the per-decision rank IC (Spearman, average ranks for ties) of the
      scores and ``next_period_returns`` over the names with both finite; fewer than ``IC_MIN_NAMES`` names
      (``ic_too_few_names``), all scores or returns tied (``ic_constant``) and skipped decisions
      (``decision_skipped``) are dropped;
    - ``signal_link`` on one entity: ``stats.predictive.ah_statistic_series`` on the scores and the
      next-period returns (mean = the Amihud-Hurvich slope), dated at the decision that scored.

    ``alpha`` and ``active_return`` need ``benchmark`` (``[benchmark_missing]``)."""
    quantity, _, _ = _hypothesis(sheet)
    cal = _calendar(real, None)
    bname = _benchmark_name(sheet)
    if quantity == "excess_return":
        eq = real.equity
        values = eq["attribution_return"].to_numpy(dtype=float) - eq["cash_return"].to_numpy(dtype=float)
        sessions = list(eq["session"])
        dropped0: dict[str, int] = {}
        b = bankruptcy_cut(real)
        if b is not None and b + 1 < len(sessions):
            dropped0["after_bankruptcy"] = len(sessions) - (b + 1)
            values, sessions = values[: b + 1], sessions[: b + 1]
        return StatisticSeries(quantity, "session", _closes(cal, sessions), values, bname, dropped0,
                               {"no_cash_rate": sheet.cash.rate is None})  # fmt: skip
    if quantity in ("alpha", "active_return"):
        p = _benchmark_pairs(real, _need_benchmark(benchmark, quantity))
        meta: dict[str, Any] = {"benchmark_merged_sessions": p.merged}
        if p.benchmark_bankrupt is not None:
            meta["benchmark_bankrupt"] = p.benchmark_bankrupt.isoformat()
        dropped = dict(p.dropped)
        if quantity == "active_return":
            return StatisticSeries(
                quantity, "session", _closes(cal, p.sessions), p.y - p.x, bname, dropped, meta
            )
        y, x = p.y - p.y_cash, p.x - p.x_cash
        b = _dimson(y, x)
        if y.size:
            dropped["alpha_first_lag"] = 1
        if b is None:
            meta["reason"] = "not_enough_data"
            return StatisticSeries(quantity, "session", (), np.zeros(0), bname, dropped, meta)
        u = y[1:] - b[1] * x[1:] - b[2] * x[:-1]
        meta.update(beta0=float(b[1]), beta1=float(b[2]))
        return StatisticSeries(quantity, "session", _closes(cal, p.sessions[1:]), u, bname, dropped, meta)
    if len(_universe_entities(real)) == 1:
        out = _one_entity_series(real, _one_entity_xy(real, cal))
    else:
        out = _ic_series(sheet, real, cal)
    if _exit_policy(real).table is not None:
        out.meta["exit_table"] = True
    return out


def _one_entity_series(real: BacktestResult, xy) -> StatisticSeries:
    """The one-entity ``signal_link`` series of ``statistic_series`` from ``_one_entity_xy``'s result ``xy``."""
    x, y, k0, dropped, extra_meta, reason = xy
    meta = {"one_entity": True, **extra_meta}
    if reason is None and y.size < INFERENCE_MIN_N:
        reason = "not_enough_data"
    if reason is not None:
        meta["reason"] = reason
        return StatisticSeries("signal_link", "decision", (), np.zeros(0), None, dropped, meta)
    z = ah_statistic_series(y, x)
    if np.isnan(z).all():
        meta["reason"] = "zero_variance"
        return StatisticSeries("signal_link", "decision", (), np.zeros(0), None, dropped, meta)
    dates = tuple(d.at for d in real.decisions[k0 : k0 + y.size])
    return StatisticSeries("signal_link", "decision", dates, z, None, dropped, meta)


def series_disclosures(series: StatisticSeries) -> tuple[Disclosure, ...]:
    """What a statistic series discloses: ``benchmark_bankrupt`` when the benchmark went bankrupt before the
    strategy (the pairs stop at its bankruptcy session), ``ic_delisting_return`` when a scored name's next-period
    return ends in the delisting policy's return."""
    out: tuple[Disclosure, ...] = ()
    bb = series.meta.get("benchmark_bankrupt")
    if bb is not None:
        out = (Disclosure("benchmark_bankrupt", f"the benchmark went bankrupt on {bb}, before the strategy: the "
                          "paired series stops there (a disclosure, not a degraded reason)"),)  # fmt: skip
    n = int(series.meta.get("ic_delisted_names", 0) or 0)
    if not n:
        return out
    what = "the delisting policy's long return"
    if series.meta.get("exit_table"):
        what = "the return of a long's exit, the table's or the sheet's assumption for it"
    return out + (
        Disclosure(
            "ic_delisting_return",
            f"{n} scored name-period(s) of the signal link end in {what} (the name "
            "stopped printing and was delisted): the return is that exit, compounded with what was booked before",
            n,
        ),
    )


def _p_values(t: float, nu: int | None, direction: str) -> tuple[float, float]:
    if math.isnan(t):
        return math.nan, math.nan
    dist = norm if nu is None else student_t(nu)
    two = float(2.0 * dist.sf(abs(t)))
    if direction == "greater":
        return float(dist.sf(t)), two
    if direction == "less":
        return float(dist.cdf(t)), two
    return two, two


def _inference(quantity, direction, threshold, estimate, se, nu, n, method, reason, extra, disclosures=()):
    t = (estimate - threshold) / se if reason is None and se > 0.0 else math.nan
    if reason is None and math.isnan(t):
        reason = "zero_variance"
    p1, p2 = _p_values(t, nu, direction)
    return RegisteredInference(quantity, direction, threshold, float(estimate), float(se) if reason is None
                               else math.nan, t, nu, p1, p2, int(n), method, reason, extra,
                               tuple(disclosures))  # fmt: skip


def _ah_leg(sheet: StrategySheet, x: np.ndarray, y: np.ndarray, hole: str | None, disclosures=()):
    """The one-entity ``signal_link`` leg of ``registered_inference`` on the stretch ``x``, ``y``
    (``_one_entity_stretch``; ``hole`` its reason)."""
    quantity, direction, threshold = _hypothesis(sheet)
    disc = list(disclosures)
    oversized = Disclosure("ah_one_sided_oversized_near_unit_root", AH_ONE_SIDED_TEXT)
    se_method = sheet.evaluation.predictive_se
    extra: dict[str, Any] = {"se_method": se_method}
    if hole is not None:
        if direction != "two_sided":  # no rho_c measured: disclosed
            disc.append(oversized)
        return _inference(quantity, direction, threshold, math.nan, math.nan, None, y.size, "amihud_hurvich",
                          hole, extra, disc)  # fmt: skip
    ah = amihud_hurvich(y, x, se=se_method)
    rho_c = float(ah.rho_c) if ah.rho_c is not None else math.nan
    if direction != "two_sided" and not (math.isfinite(rho_c) and rho_c < AH_PERSISTENT_RHO):
        disc.append(oversized)
    extra.update(rho_c=ah.rho_c, phi=ah.phi, beta_ols=ah.beta_ols, rho_hat=ah.rho_hat,
                 assumptions=list(ah.assumptions), ah_reason=ah.reason)  # fmt: skip
    reason = {"too_few_observations": "not_enough_data"}.get(ah.reason, ah.reason)
    if ah.n < INFERENCE_MIN_N:
        reason = "not_enough_data"
    return _inference(quantity, direction, threshold, ah.beta_c, ah.se, None, ah.n, "amihud_hurvich", reason,
                      extra, disc)  # fmt: skip


def _check_one_entity_series(series: StatisticSeries, expected: StatisticSeries) -> None:
    """``[bad_option]`` unless ``series`` is the one-entity ``signal_link`` series recomputed from the run."""
    v, z = np.asarray(series.values, dtype=float), np.asarray(expected.values, dtype=float)
    if not series.meta.get("one_entity"):
        what = "it is a series of several entities, the run holds one"
    elif v.size != z.size:
        what = f"it has {v.size} values, the recomputed series {z.size}"
    elif tuple(series.dates) != expected.dates:
        what = "its dates differ from the recomputed series'"
    elif not np.allclose(v, z, rtol=ALPHA_MATCH_TOL, atol=ALPHA_MATCH_TOL, equal_nan=True):
        what = "its values differ from the recomputed series'"
    else:
        return
    raise QuantLabError(
        "bad_option",
        f"the signal_link series does not match this one-entity run ({what}): pass the series "
        "statistic_series gave for the run",
    )


def registered_inference(
    sheet: StrategySheet,
    real: BacktestResult,
    series: StatisticSeries,
    *,
    benchmark: BacktestResult | None = None,
) -> RegisteredInference:
    """The analytic leg of the registered quantity (see docs/INFERENCE.md):

    - ``excess_return``, ``active_return`` and the multi-entity ``signal_link``: the EWC t of the series' mean
      (``hac_mean``), on ``values - threshold``, referred to t(nu) (``ewc_mean``);
    - ``alpha``: ``ols_hac(y, [1, x, x_lag], lrv="ewc")`` on the strategy's and the benchmark's excess returns
      (the restricted Dimson form, one lag), t on ``alpha - threshold`` (``dimson_ewc``); ``extra``
      ``beta0``, ``beta1``, ``beta_sum``, ``raw_active_mean``; ``benchmark`` defaults to ``real.benchmark``;
    - the one-entity ``signal_link``: ``amihud_hurvich(y, x, se=evaluation.predictive_se)`` with t on
      ``beta_c - threshold`` referred to N(0, 1) (``amihud_hurvich``); ``extra`` ``rho_c``, ``phi``,
      ``beta_ols``, ``rho_hat``, ``se_method``, ``assumptions``, ``ah_reason``. A one-sided test discloses
      ``ah_one_sided_oversized_near_unit_root`` when ``rho_c`` is at least ``AH_PERSISTENT_RHO`` (or unknown).

    Fewer than ``INFERENCE_MIN_N`` observations (pairs for Amihud-Hurvich) give ``not_enough_data``: the
    estimate is kept, ``se``, ``t`` and the p values are NaN."""
    quantity, direction, threshold = _hypothesis(sheet)
    if series.quantity != quantity:
        raise QuantLabError(
            "bad_option", f"the series is of {series.quantity!r}, the sheet registers {quantity!r}"
        )
    if quantity == "alpha":
        bench = _need_benchmark(
            benchmark if benchmark is not None else getattr(real, "benchmark", None), quantity
        )
        p = _benchmark_pairs(real, bench)
        y, x = p.y - p.y_cash, p.x - p.x_cash
        n = max(y.size - 1, 0)
        extra: dict[str, Any] = {"raw_active_mean": float(np.mean(p.y - p.x)) if p.y.size else math.nan}
        b = _dimson(y, x)
        if b is None:
            return _inference(quantity, direction, threshold, math.nan, math.nan, None, n, "dimson_ewc",
                              "not_enough_data" if n < INFERENCE_MIN_N else "singular_design", extra)  # fmt: skip
        extra.update(beta0=float(b[1]), beta1=float(b[2]), beta_sum=float(b[1] + b[2]))
        v = np.asarray(series.values, dtype=float)
        if (series.benchmark != _benchmark_name(sheet) or v.size != n
                or not abs(float(v.mean()) - float(b[0])) <= ALPHA_MATCH_TOL * max(1.0, abs(float(b[0])))):  # fmt: skip
            raise QuantLabError(
                "bad_option",
                "the alpha series does not match this run and benchmark (its benchmark, length or mean differs "
                "from the recomputed Dimson regression): pass the series statistic_series gave for them",
            )
        if n < INFERENCE_MIN_N:
            return _inference(quantity, direction, threshold, b[0], math.nan, None, n, "dimson_ewc",
                              "not_enough_data", extra)  # fmt: skip
        r = ols_hac(y[1:], np.column_stack([np.ones(n), x[1:], x[:-1]]), lrv="ewc")
        se = float(r.bse[0])
        reason = None if math.isfinite(se) else "degenerate_lrv"
        return _inference(quantity, direction, threshold, float(r.params[0]), se, r.nu, n, "dimson_ewc", reason,
                          extra)  # fmt: skip
    one = series.meta.get("one_entity") or (real is not None and len(_universe_entities(real)) == 1)
    if quantity == "signal_link" and one:
        xy = _one_entity_xy(real, _calendar(real, None))
        _check_one_entity_series(series, _one_entity_series(real, xy))
        x, y, _, _, _, hole = xy
        return _ah_leg(sheet, x, y, hole, series_disclosures(series))
    v = np.asarray(series.values, dtype=float)
    n = int(v.size)
    estimate = float(v.mean()) if n else math.nan
    disc = series_disclosures(series)
    if n < INFERENCE_MIN_N:
        return _inference(quantity, direction, threshold, estimate, math.nan, ewc_nu(n) if n else None, n,
                          "ewc_mean", "not_enough_data", {}, disc)  # fmt: skip
    if np.isnan(v).any():  # a time series is never compacted: a hole leaves no t (not a zero variance)
        return _inference(quantity, direction, threshold, math.nan, math.nan, None, n, "ewc_mean", "series_hole",
                          {}, disc)  # fmt: skip
    m = hac_mean(v - threshold)
    if m.reason is not None:
        return _inference(quantity, direction, threshold, estimate, math.nan, m.nu, n, "ewc_mean", m.reason, {},
                          disc)  # fmt: skip
    se = math.sqrt(ewc_lrv(v - v.mean(), m.nu) / n)
    return _inference(quantity, direction, threshold, estimate, se, m.nu, n, "ewc_mean", None, {}, disc)


def benchmark_risk(real: BacktestResult, benchmark: BacktestResult) -> dict[str, Any]:
    """Beta and correlation to the benchmark on the paired observations
    (``_benchmark_pairs``): ``correlation`` the Pearson correlation of the strategy's and the benchmark's
    attribution returns, ``beta_plain`` the OLS slope of the strategy's excess return on the benchmark's,
    ``beta_dimson`` the Dimson sum ``b0 + b1``, ``n`` the observations; NaN where undefined."""
    p = _benchmark_pairs(real, benchmark)
    y, x = p.y - p.y_cash, p.x - p.x_cash
    n = int(p.y.size)
    corr = beta = math.nan
    if n >= 3:
        dy, dx = p.y - p.y.mean(), p.x - p.x.mean()
        den = math.sqrt(float(dy @ dy) * float(dx @ dx))
        corr = float(dy @ dx) / den if den > 0.0 else math.nan
        ex = x - x.mean()
        beta = float(ex @ (y - y.mean())) / float(ex @ ex) if float(ex @ ex) > 0.0 else math.nan
    b = _dimson(y, x)
    return {
        "beta_dimson": float(b[1] + b[2]) if b is not None else math.nan,
        "beta_plain": beta,
        "correlation": corr,
        "n": n,
    }
