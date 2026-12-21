"""The decision-date engine: book what became known, decide, fill.

For each decision ``d`` (instant ``t_d``) the engine books every instant in ``(t_{d-1}, t_d]`` through the
root view: at a session close it first accrues cash on the balances carried into the close (the rate read as
known then), then applies that instant's data events (marks, corrections, late entries) to the ledger and lets
the executor fill pending orders on new marks, then runs the stale check (delisting and cancelling) and
samples the booking curve. At ``t_d`` it opens a tracked view, cancels unfilled orders, forms the universe
(members with a mark, not delisted), fits when due, predicts (or replays a prediction), builds the target and
places orders sized ``w E(t_d) / L_e - u_e``. After the last decision, booking continues to ``period.as_of`` for
the sessions of the period: rows dated after its last session are never read, so a correction or a late print
of the period's sessions known after ``period.end`` is classified against in-period marks and booked. The booking
curve ends with a point at ``period.as_of`` (the last row of the equity frame books it), so what became known
after the last close shows in the final equity. Every per-run structure is built from rows the root view can see.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant_lab.backtest.accounting import CashTerms, IntervalRecord, Ledger
from quant_lab.backtest.execution import Order, get_executor
from quant_lab.backtest.instruments import Disclosure, InstrumentBook, MarkTracker, NewMark
from quant_lab.backtest.models import (
    InputServices,
    LabelSet,
    Prediction,
    build_model,
    make_context,
    validate_prediction,
)
from quant_lab.backtest.portfolio import Target, build_constructor
from quant_lab.backtest.schedule import decision_schedule
from quant_lab.backtest.sheet import booking_hash, sheet_hash
from quant_lab.backtest.universe import DelistingPolicy, UniverseRule, members_hash
from quant_lab.data.snapshot import catalog_fingerprint
from quant_lab.errors import QuantLabError
from quant_lab.pit.availability import AvailabilityRule
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView

__all__ = ["DECISION_STREAM", "DUST_UNITS", "INJECTION_STREAM", "LOOKAHEAD_STREAM", "BacktestResult", "CloseInstant",
           "PreparedRun", "RunOptions", "run_backtest"]  # fmt: skip

# Orders below this many units are not placed [OURS: rebalancing a position already at its target leaves float
# dust of about 1e-17 units, which is no trade].
DUST_UNITS = 1e-15

DECISION_STREAM = 0
LOOKAHEAD_STREAM = 1
INJECTION_STREAM = 2


@dataclass(frozen=True)
class CloseInstant:
    """A session close inside a booking interval (accrual, stale check and curve sample happen there)."""

    session: date
    at: datetime


@dataclass(frozen=True)
class CloseEnd:
    """After a close's own events: the stale check and the curve sample."""

    session: date
    at: datetime


@dataclass(frozen=True)
class PreparedRun:
    """The event stream of a run, per booking window, and what reading it left behind: the per-decision
    universes, the entity classes assigned in each window (in known order) and the tracker counts of each
    window. Windows ``0..n-1`` end at the decisions; the last entry of ``classes`` and ``counts`` belongs to
    ``final`` (the booking after the last decision) when ``complete``."""

    data_fingerprint: str
    booking_hash: str
    intervals: tuple[tuple, ...]
    universes: tuple[tuple[str, ...], ...]
    final: tuple = ()
    classes: tuple[tuple[tuple[str, str], ...], ...] = ()
    counts: tuple[tuple[tuple[str, int], ...], ...] = ()
    complete: bool = True


@dataclass(frozen=True)
class RunOptions:
    out_dir: Path | None = None
    lookahead: bool | None = None
    inputs: InputServices | None = None
    measure_cache: bool = True
    replay: Mapping[int, Prediction] | None = None
    prepared: PreparedRun | None = None
    stop_after: int | None = None
    progress: Callable[[int, int], None] | None = None


@dataclass
class BacktestResult:
    sheet_hash: str
    data_fingerprint: str
    decisions: tuple
    root_as_of: datetime
    intervals: list[IntervalRecord] = field(default_factory=list)
    decision_lines: list[dict] = field(default_factory=list)
    predictions: dict[int, Prediction] = field(default_factory=dict)
    targets: dict[int, Target] = field(default_factory=dict)
    decision_equity: dict[int, float] = field(default_factory=dict)
    fits: dict[int, str] = field(default_factory=dict)
    booking_curve: list[tuple[datetime, float]] = field(default_factory=list)
    equity: pd.DataFrame | None = None
    counters: dict[str, int] = field(default_factory=dict)
    disclosures: list[Disclosure] = field(default_factory=list)
    ex_post_metadata: list[str] = field(default_factory=list)
    cache_stats: dict[str, Any] = field(default_factory=dict)
    prepared: PreparedRun | None = None
    journal: Any = None
    lookahead: Any = None
    result: Any = None


def _rate_reader(sheet, root):
    spec = sheet.cash.rate
    if spec is None:
        return lambda at, session: None

    def read(at: datetime, session: date) -> float | None:
        p = root.at(at).panel(spec.source, spec.series_id, end=session)
        if p.empty:
            return None
        col = spec.entity if spec.entity is not None else p.columns[0]
        if col not in p.columns:
            return None
        s = p[col].dropna()
        return float(s.iloc[-1]) if len(s) else None

    return read


def _stream(
    tracker: MarkTracker,
    root,
    cal: TradingCalendar,
    lo: datetime | None,
    hi: datetime,
    start: date,
    end: date,
) -> tuple:
    """The data events known in ``(lo, hi]`` and the session closes in it (from ``start``), in instant order."""
    events = tracker.advance(root.at(hi), lo, until=end)
    begin = max(lo.date(), start) if lo is not None else start
    stop = min(hi.date(), end)  # closes only inside the period (and the calendar)
    first = cal.sessions_in_range(begin, stop) if begin <= stop else []
    closes = []
    for s in first:
        c = cal.close_utc(s)
        if (lo is None or c > lo) and c <= hi:
            closes.append(CloseInstant(s, c))
    items: list[tuple[datetime, int, Any]] = [(c.at, 0, c) for c in closes]
    items += [(c.at, 2, CloseEnd(c.session, c.at)) for c in closes]
    items += [(ev.known_at, 1, ev) for ev in events]
    items.sort(key=lambda x: (x[0], x[1]))
    return tuple(x[2] for x in items)


def run_backtest(sheet, catalog, *, options: RunOptions | None = None) -> BacktestResult:
    opts = options or RunOptions()
    decisions = decision_schedule(sheet)
    if opts.stop_after is not None:
        if not 0 <= opts.stop_after < len(decisions):
            raise QuantLabError("bad_option", f"stop_after must be a decision index below {len(decisions)}")
        decisions_run = decisions[: opts.stop_after + 1]
        root_at = decisions_run[-1].at
    else:
        decisions_run = decisions
        root_at = sheet.period.as_of
    root = PointInTimeView(catalog, root_at)
    book = InstrumentBook.from_sheet(sheet)
    book.check_inputs(root)
    rule = UniverseRule.from_sheet(sheet, book, root)
    fingerprint = catalog_fingerprint(catalog)
    bhash = booking_hash(sheet)
    prepared = opts.prepared
    if prepared is not None and (prepared.data_fingerprint != fingerprint or prepared.booking_hash != bhash):
        raise QuantLabError(
            "prepared_mismatch", "the prepared run was built on other data or another booking (period, instruments, "
            "universe, schedule, execution): rerun without prepared",
        )  # fmt: skip
    if prepared is not None and (
        len(prepared.intervals) < len(decisions_run) or (opts.stop_after is None and not prepared.complete)
    ):
        raise QuantLabError(
            "prepared_mismatch", f"the prepared run stops after decision {len(prepared.intervals) - 1}: it cannot "
            "book a longer run; rerun without prepared",
        )  # fmt: skip
    cal = TradingCalendar(sheet.schedule.calendar)
    hh, mm = (int(x) for x in sheet.execution.availability.cutoff_local.split(":"))
    avail = AvailabilityRule(sheet.schedule.calendar, time(hh, mm), sheet.execution.availability.lag_sessions)
    tracker = MarkTracker(book)
    ledger = Ledger(sheet.cash.initial_equity, CashTerms.from_sheet(sheet))
    executor = get_executor(sheet.execution.executor, avail, book)
    policy = DelistingPolicy.from_sheet(sheet)
    mdl = build_model(sheet.signal.model.name, sheet.signal.model.version, sheet.signal.model.params)
    constructor = build_constructor(sheet.portfolio)
    inputs = opts.inputs or InputServices()
    rate = _rate_reader(sheet, root)
    counters: Counter = Counter()
    res = BacktestResult(sheet_hash(sheet), fingerprint, decisions_run, root_at)
    exposures: list[tuple[date, float, float]] = []
    cash_returns: list[float] = []
    last_accrued: list[date | None] = [None]
    interval_trades: list = []
    stream_out: list[tuple] = []
    universes: list[tuple[str, ...]] = []
    end_session = cal.sessions_in_range(sheet.period.start, sheet.period.end)[-1]

    def book_stream(items) -> None:
        for it in items:
            if isinstance(it, CloseInstant):
                prev = last_accrued[0]
                days = (it.session - prev).days if prev is not None else 0
                r = rate(it.at, it.session)
                ledger.accrue(it.session, it.at, days, r)
                last_accrued[0] = it.session
                per_year = 0.0 if r is None else (r / 100.0 if ledger.terms.units == "percent" else r)
                cash_returns.append(per_year * days / 365.0)
                continue
            if isinstance(it, CloseEnd):
                for e in ledger.entities:
                    m = ledger.mark(e)
                    if m is not None and m < it.session and policy.is_stale(cal, m, it.session):
                        if ledger.value(e) != 0.0:
                            ledger.delist(e, it.at, it.session, policy)
                        if e in executor.pending():
                            executor.cancel(e, "stale", it.at)
                ledger.sample(it.at)
                gross = sum(abs(v) for v in ledger.state(it.at).values.values())
                net = sum(ledger.state(it.at).values.values())
                exposures.append((it.session, gross, net))
                continue
            ledger.apply(it)
            if isinstance(it, NewMark):
                tr = executor.on_mark(it, ledger)
                if tr is not None:
                    interval_trades.append(tr)

    window_classes: list[tuple[tuple[str, str], ...]] = []
    window_counts: list[tuple[tuple[str, int], ...]] = []
    tracker_counts: Counter = Counter()

    def read_window(k: int, lo: datetime | None, hi: datetime) -> tuple:
        """The items of booking window ``k`` (from the prepared run, or read and classified now), with the
        window's class assignments and tracker counts applied."""
        if prepared is not None:
            items = prepared.intervals[k] if k < len(prepared.intervals) else prepared.final
            book.restore(prepared.classes[k])
            tracker_counts.update(dict(prepared.counts[k]))
            return items
        n_known, before = len(book.assignments()), Counter(tracker.counts)
        items = _stream(tracker, root, cal, lo, hi, sheet.period.start, end_session)
        window_classes.append(book.assignments()[n_known:])
        delta = Counter(tracker.counts)
        delta.subtract(before)
        window_counts.append(tuple(sorted((c, v) for c, v in delta.items() if v)))
        tracker_counts.update(dict(window_counts[-1]))
        return items

    prev_t: datetime | None = None
    n = len(decisions_run)
    for d in decisions_run:
        items = read_window(d.index, prev_t, d.at)
        if prepared is None:
            stream_out.append(items)
        book_stream(items)
        rec = ledger.take_interval()  # the interval of decision d-1 (before decision 0: history, dropped)
        if d.index > 0:
            rec.trades = list(interval_trades)
            res.intervals.append(rec)
        interval_trades.clear()
        ledger.check_identity()
        v = root.at(d.at, track=True)  # unfilled orders are cancelled and counted when new orders are placed
        if prepared is not None:
            members = prepared.universes[d.index]
        else:
            members = rule.members(v, d.session)
            universes.append(members)

        def tradable(e: str, s: date = d.session) -> bool:  # a mark, not delisted, not stale at s
            m = ledger.mark(e)
            return m is not None and not ledger.is_delisted(e) and not policy.is_stale(cal, m, s)

        priced = [e for e in members if tradable(e)]
        counters["never_priced"] += sum(1 for e in members if ledger.mark(e) is None)
        universe = tuple(sorted(priced))
        equity = ledger.equity
        res.decision_equity[d.index] = equity
        skipped = None
        rng = np.random.default_rng([sheet.seed, DECISION_STREAM, d.index])
        ctx = make_context(v, d.at, universe, book, rng, inputs, state=ledger.state(d.at))
        every = sheet.signal.refit.every if sheet.signal.refit != "never" else None
        if d.index == 0 or (every is not None and d.index % every == 0):
            res.fits[d.index] = mdl.fit(ctx, LabelSet.empty(d.at))
        if equity <= 0:
            skipped, target = "equity_depleted", Target.all_cash()
            pred = Prediction({})
        elif len(universe) < sheet.universe.min_size:
            skipped, target, pred = "universe_too_small", None, Prediction({})
        else:
            if opts.replay is not None:
                if d.index not in opts.replay:
                    raise QuantLabError(
                        "bad_replay",
                        f"the replay has no prediction for decision {d.index} ({d.at.isoformat()})",
                    )
                pred = opts.replay[d.index]
            else:
                pred = mdl.predict(ctx)
            pred = validate_prediction(pred, universe)
            target = constructor.construct(ctx, pred)
        res.predictions[d.index] = pred
        fs = avail.first_tradable_session(d.at)
        orders: list[Order] = []
        if target is not None:
            res.targets[d.index] = target
            names = set(target.weights) | {e for e in ledger.entities if ledger.value(e) != 0.0}
            for e in sorted(names):
                if not tradable(e):
                    continue
                want = target.weights.get(e, 0.0) * max(equity, 0.0) / ledger.level(e)
                units = want - ledger.units(e)
                if abs(units) > DUST_UNITS:
                    orders.append(Order(d.index, e, units, d.at, fs))
        executor.place(orders, d.at)  # a skipped decision places nothing and cancels what is pending
        if skipped:
            counters[f"skipped_{skipped}"] += 1
        res.decision_lines.append(
            {
                "decision": d.index,
                "at": d.at.isoformat(),
                "session": d.session.isoformat(),
                "universe_n": len(universe),
                "universe_hash": members_hash(universe),
                "skipped": skipped,
                "equity": equity,
                "orders": len(orders),
                "tree_log": v.tree_access_log,
            }
        )
        if opts.progress is not None:
            opts.progress(d.index + 1, n)
        prev_t = d.at
    # booking after the last decision, for the sessions of the period
    if opts.stop_after is None:
        items = read_window(len(decisions_run), prev_t, root_at)
        book_stream(items)
        final_items = items
        if not ledger.booking_curve or ledger.booking_curve[-1][0] < root_at:
            ledger.sample(root_at)  # what became known after the last close (late entries for the period)
    else:
        final_items = ()
    rec = ledger.take_interval()
    rec.trades = list(interval_trades)
    res.intervals.append(rec)
    ledger.check_identity()

    res.booking_curve = list(ledger.booking_curve)
    res.equity = _equity_frame(ledger, exposures, cash_returns, sheet.cash.initial_equity)
    for src in (tracker_counts, ledger.counters, executor.counters):
        counters.update(src)
    res.counters = dict(counters)
    disc = list(book.disclosures) + list(rule.disclosures)
    if counters.get("delistings"):
        disc.append(Disclosure("delisting_return_used", f"{counters['delistings']} delisting(s) closed at the "
                               f"declared exit return (long {policy.return_long}, short {policy.return_short})",
                               counters["delistings"]))  # fmt: skip
    if all(c.cost_bp in (None, 0.0) for c in sheet.instruments.values()):
        disc.append(Disclosure("no_costs", "no transaction costs declared: results are gross of costs"))
    if counters.get("cash_rate_missing_days"):
        disc.append(Disclosure("cash_rate_missing", f"{counters['cash_rate_missing_days']} day(s) without a known "
                               "cash rate earned nothing", counters["cash_rate_missing_days"]))  # fmt: skip
    if counters.get("skipped_equity_depleted"):
        disc.append(Disclosure("equity_depleted", f"{counters['skipped_equity_depleted']} decision(s) skipped with "
                               "equity at or below zero: the book was sent to cash", counters["skipped_equity_depleted"]))  # fmt: skip
    if counters.get("skipped_universe_too_small"):
        disc.append(Disclosure("universe_too_small", f"{counters['skipped_universe_too_small']} decision(s) skipped "
                               f"with fewer than {sheet.universe.min_size} tradable name(s): holdings kept",
                               counters["skipped_universe_too_small"]))  # fmt: skip
    res.disclosures = disc
    res.ex_post_metadata = root.ex_post_metadata
    res.prepared = prepared or PreparedRun(
        fingerprint, bhash, tuple(stream_out), tuple(universes), tuple(final_items), tuple(window_classes),
        tuple(window_counts), complete=opts.stop_after is None,
    )  # fmt: skip
    return res


def _equity_frame(ledger: Ledger, exposures, cash_returns, initial: float) -> pd.DataFrame:
    if not exposures:
        return pd.DataFrame(columns=["session", "booking", "attribution", "attribution_return", "cash_return",
                                     "gross_exposure", "net_exposure"])  # fmt: skip
    sessions = [s for s, _, _ in exposures]
    booking = np.array([e for _, e in ledger.booking_curve[: len(sessions)]], dtype=float)
    booking[-1] = ledger.booking_curve[-1][1]  # the last row books what became known up to the root's instant
    keys = sorted(ledger.attribution)
    cum = np.cumsum([ledger.attribution[k] for k in keys]) if keys else np.zeros(0)
    pos = np.searchsorted(np.array(keys, dtype=object), np.array(sessions, dtype=object), side="right")
    lv = initial + np.where(pos > 0, cum[np.maximum(pos - 1, 0)] if len(cum) else 0.0, 0.0)
    # entries attributed after the last sampled session (late entries for the last sessions) join the last row
    if len(cum):
        lv[-1] = initial + cum[-1]
    prev = np.concatenate([[initial], lv[:-1]])
    df = pd.DataFrame(
        {
            "session": sessions,
            "booking": booking,
            "attribution": lv,
            "attribution_return": lv / prev - 1.0,
            "cash_return": np.asarray(cash_returns[: len(sessions)], dtype=float),
            "gross_exposure": [g for _, g, _ in exposures],
            "net_exposure": [x for _, _, x in exposures],
        }
    )
    return df
