"""The decision-date engine: book what became known, decide, fill.

For each decision ``d`` (instant ``t_d``) the engine books every instant in ``(t_{d-1}, t_d]`` through the
root view: at a session close it first accrues cash on the balances carried into the close (the rate read as
known then), then applies that instant's data events (marks, corrections, late entries) to the ledger and lets
the executor fill pending orders on new marks, then runs the stale check (delisting and cancelling) and
samples the booking curve. At ``t_d`` it settles the pending orders (``execution.unfilled``: an order whose
session has closed is carried, the others are cancelled unfilled), opens a tracked view, forms the universe
(members with a mark, not delisted), fits when due, predicts (or replays a prediction), builds the target and
places orders sized ``w E(t_d) / L_e - u_e - c_e`` (``c_e`` the units of the entity's carried orders) over the
target's names, the held names and the names with a carried order. After the last decision, booking continues
to ``period.as_of`` for the sessions of the period: rows dated after its last session are never read, so a
correction or a late print of the period's sessions known after ``period.end`` is classified against in-period
marks and booked. The booking curve ends with a point at ``period.as_of`` (the last row of the equity frame books it), so what became known
after the last close shows in the final equity. Every per-run structure is built from rows the root view can see.

The universe is a booking read: the engine reads members in an untracked view at ``t_d`` (in a fresh run and
in a prepared rerun alike), so it never shows in the decision's reads, which are the model's. The ledger
identity is checked at every session close and at every decision.

A run holds one BLAS thread (``one_blas_thread``) from start to end, as the null draws, the look-ahead reruns and
the dry run's reruns compared with it exactly do (a pool worker holds one too), so a prediction never differs
in the last bit between a run and its rerun [OURS].
"""

from __future__ import annotations

import contextlib
import io
import math
import os
import threading
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from functools import cached_property, partial
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from quant_lab.backtest.accounting import REPRICING_LARGE_SHARE, CashTerms, IntervalRecord, Ledger
from quant_lab.backtest.cache import MeasureCache
from quant_lab.backtest.execution import Order, check_orders_can_fill, get_executor, replaced_decisions
from quant_lab.backtest.exits import exit_disclosures, exit_table, gain_of, rows_not_met, stops_check
from quant_lab.backtest.instruments import (
    Disclosure,
    FirstMark,
    InstrumentBook,
    MarkBatch,
    MarkCorrection,
    MarkTracker,
    NewMark,
    OlderCorrection,
)
from quant_lab.backtest.journal import JournalLine, build_journal
from quant_lab.backtest.models import (
    InputServices,
    LabelSet,
    Prediction,
    build_model,
    make_context,
    model_code_version,
    validate_prediction,
)
from quant_lab.backtest.models.base import refuse_labels
from quant_lab.backtest.portfolio import Target, build_constructor
from quant_lab.backtest.ruin import Bankruptcy, Ruin, bankruptcy_of, floor_equity, ruin_of
from quant_lab.backtest.schedule import availability_rule, decision_schedule
from quant_lab.backtest.sheet import booking_hash, sheet_hash
from quant_lab.backtest.universe import (
    DelistingPolicy,
    StopWindow,
    UniverseRule,
    class_share,
    members_hash,
    pre_run_checks,
    prices_stop_check,
)
from quant_lab.data.snapshot import collect_inputs, inputs_snapshot_id
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.knownat import ensure_utc
from quant_lab.pit.view import PointInTimeView

__all__ = ["DECISION_STREAM", "DRYRUN_STREAM", "DUST_UNITS", "INJECTION_STREAM", "LOOKAHEAD_STREAM", "RELABEL_STREAM",
           "BacktestResult", "CloseInstant", "PreparedRun", "RunOptions", "run_backtest"]  # fmt: skip

# Orders below this many units are not placed [OURS: rebalancing a position already at its target leaves float
# dust of about 1e-17 units, which is no trade].
DUST_UNITS = 1e-15
NEVER_PRICED_SHOWN = 5
"""How many names the ``never_priced`` disclosure lists (the first, sorted)."""

DECISION_STREAM = 0
LOOKAHEAD_STREAM = 1
INJECTION_STREAM = 2
RELABEL_STREAM = 3  # then the null draw's index
DRYRUN_STREAM = 4  # then the dry run leg's index

_BLAS = {"depth": 0, "limits": None}
_BLAS_LOCK = threading.Lock()


def _free_blas_control() -> None:
    """Let any thread change the BLAS limit: threadpoolctl lets only the thread that first set a pthreads OpenBLAS
    limit change it again, and only its ``with`` form gives that control back."""
    import threadpoolctl

    ctl = getattr(threadpoolctl, "OpenBLASController", None)
    if ctl is not None and hasattr(ctl, "clear_controlling_thread"):
        ctl.clear_controlling_thread(force=True)


def _reset_blas_after_fork() -> None:  # a forked worker starts with no block open and a free lock
    global _BLAS_LOCK
    _BLAS_LOCK = threading.Lock()
    _BLAS["depth"], _BLAS["limits"] = 0, None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_blas_after_fork)


@contextlib.contextmanager
def one_blas_thread():
    """Hold BLAS to one thread inside the block (``threadpool_limits(limits=1, user_api="blas")``; OpenMP, which
    a text encoder may use, is left alone) [OURS]. Re-entrant and safe across threads: only the outermost block,
    whichever thread enters or leaves it, sets the limit and gives the earlier one back, so the reruns nested in a
    run cost nothing more. A forked worker starts afresh and sets its own limit."""
    from threadpoolctl import threadpool_limits

    with _BLAS_LOCK:
        if _BLAS["depth"] == 0:
            _free_blas_control()
            _BLAS["limits"] = threadpool_limits(limits=1, user_api="blas")
        _BLAS["depth"] += 1
    try:
        yield
    finally:
        with _BLAS_LOCK:
            _BLAS["depth"] -= 1
            if _BLAS["depth"] == 0:
                limits, _BLAS["limits"] = _BLAS["limits"], None
                _free_blas_control()
                limits.restore_original_limits()
                _free_blas_control()


@dataclass(frozen=True)
class CloseInstant:
    """A session close inside a booking interval (accrual, stale check and curve sample happen there), with
    the cash rate known then (read once, so a prepared rerun reuses it). ``rate_stopped``: the date of the last
    value when ``rate`` is ``None`` because that value is older than ``cash.rate.max_age_days``."""

    session: date
    at: datetime
    rate: float | None = None
    rate_stopped: date | None = None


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
    root_at: datetime | None = None
    input_disclosures: tuple[Disclosure, ...] = ()
    universe_disclosures: tuple[Disclosure, ...] = ()
    booking_ex_post: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunOptions:
    """``lookahead`` runs the look-ahead test after the run (``None``: the sheet's
    ``evaluation.lookahead_check``). ``replay`` maps every decision the run reaches to the prediction that
    replaces ``predict`` there, or to ``None`` to call ``predict`` (a look-ahead rerun recomputes the decision
    it tests); a missing decision is refused (``[bad_replay]``). ``stop_after=j`` ends the run at decision
    ``j`` (its root view at ``t_j``); ``stop_at=u`` instead decides at every decision up to ``u`` and books
    until ``u`` (its root view at ``u``, no curve point added at ``u``). ``measure_cache`` (on by default)
    gives the run a fresh ``MeasureCache`` on its data fingerprint, unless ``inputs.cache`` holds one (it must
    carry that fingerprint); off, no cache is used and the run discloses ``measure_cache_off``. ``out_dir`` writes
    the run directory (``jobs.RUN_FILES``) and its status through the run's phases (see ``quant_lab.backtest.jobs``);
    ``progress(done, total)`` is called after each decision. ``ledger`` is the search ledger the run is recorded
    in (see ``quant_lab.backtest.search``): ``None`` resolves it (``QUANT_LAB_LEDGER``, then
    ``~/.quant-lab/ledger/``), a path names it, ``False`` records nothing and discloses ``not_recorded``.
    ``statistic`` (on by default) gives a complete run its registered statistic series
    (``BacktestResult.statistic``, the series the ledger stores) and, when the sheet declares a benchmark, the
    benchmark run (``BacktestResult.benchmark``), after the look-ahead test; a run cut by ``stop_after`` or
    ``stop_at`` has neither. Internal reruns (look-ahead, benchmark, nulls, baselines) pass both
    ``ledger=False`` and ``statistic=False``. ``workers`` (at least 1) is the process count of the look-ahead test
    and of the evaluation's null legs (``evaluate.evaluate``); the result does not depend on it
    (unless a model keeps state outside the run: see ``lookahead.lookahead_test``).
    ``kind_of_run`` is the ledger entry's ``run`` or ``dryrun`` (``dryrun.dry_run_sheet``'s real run: a look at the real result, recorded).
    ``null_estimate`` (off by default) asks the evaluation for the null legs' run-time estimate
    (``evaluate.evaluate(null_estimate=True)``: one timed draw, wall-clock, never in the result). ``exit_table=False``
    books every exit at ``delisting_return`` although the sheet declares a table of exits: the internal comparison
    run, so it needs ``ledger=False``. ``data_disclosures`` are what the caller found of the data it built the catalog
    from, added to the run's disclosures."""

    out_dir: Path | None = None
    lookahead: bool | None = None
    inputs: InputServices | None = None
    measure_cache: bool = True
    replay: Mapping[int, Prediction | None] | None = None
    prepared: PreparedRun | None = None
    stop_after: int | None = None
    stop_at: datetime | None = None
    progress: Callable[[int, int], None] | None = None
    statistic: bool = True
    ledger: str | Path | None | Literal[False] = None
    workers: int = 1
    kind_of_run: Literal["run", "dryrun"] = "run"
    null_estimate: bool = False
    exit_table: bool = True
    data_disclosures: tuple[Disclosure, ...] = ()

    def __post_init__(self) -> None:
        w = self.workers
        if isinstance(w, bool) or not isinstance(w, int) or w < 1:
            raise QuantLabError("bad_option", f"workers must be an integer of at least 1, got {w!r}")
        if not self.exit_table and self.ledger is not False:
            raise QuantLabError(
                "bad_option",
                "exit_table=False leaves out what the sheet declares: the run cannot be recorded, pass ledger=False",
            )
        if self.kind_of_run not in ("run", "dryrun"):
            raise QuantLabError(
                "bad_option", f"kind_of_run must be 'run' or 'dryrun', got {self.kind_of_run!r}"
            )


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
    exits: list = field(
        default_factory=list
    )  # the exits booked (``accounting.BookedExit``), in booking order
    # the gain (``exits.gain_of``) with the same predictions and every exit at ``delisting_return``: a complete
    # top-level run whose table of exits changed a booked return
    exits_at_single_value: dict[str, Any] | None = None
    disclosures: list[Disclosure] = field(default_factory=list)
    ex_post_metadata: list[str] = field(default_factory=list)
    cache_stats: dict[str, Any] = field(default_factory=dict)
    prepared: PreparedRun | None = None
    journal_inputs: dict[str, Any] = field(default_factory=dict, repr=False)
    lookahead: Any = None  # a LookaheadReport
    result_inputs: dict[str, Any] = field(default_factory=dict, repr=False)
    statistic: Any = None  # a StatisticSeries (inference.statistic_series), on complete top-level runs
    benchmark: BacktestResult | None = field(default=None, repr=False)  # the benchmark run, when declared
    bankruptcy: Bankruptcy | None = None  # the first session at or below zero equity (``ruin.bankruptcy_of``)
    ruin: Ruin | None = None  # the ruin flag (``evaluation.ruin_level``; ``ruin.ruin_of``)
    # the attribution equity as booked, before the floor (``None`` when the frame was not floored): the result's
    # curve gaps and ``equity_not_positive`` read it, so the floor never shows as a correction
    raw_attribution: np.ndarray | None = field(default=None, repr=False)
    ledger: dict[str, Any] = field(
        default_factory=lambda: {"run_id": None, "recorded": False, "prefix_hash": None}
    )

    @cached_property
    def journal(self) -> list[JournalLine]:
        """One journal line per decision, built on first access (a rerun that never reads it, such as a replay,
        does not pay for it) from ``journal_inputs``: copies of the decision lines, intervals, predictions,
        targets and fits taken when the run ended. Editing the result's fields, or ``dataclasses.replace``,
        never changes the journal: it is the run's."""
        return build_journal(**self.journal_inputs)

    @cached_property
    def result(self):
        """The exploratory ``StrategyResult`` (``quant-lab/backtest-result/v1``), built on first access from the
        run's fields and ``result_inputs`` (the sheet, catalog, root view, model and booked positions per mark
        session), so a rerun that never reads it does not build the journal it binds. Its ``journal.last_hash``
        is the last hash of ``journal``."""
        from quant_lab.backtest.result import build_strategy_result

        return build_strategy_result(self)

    @cached_property
    def evaluation(self):
        """The run's ``evaluate.Evaluation`` (baselines, search, nulls, minimum detectable effect, decision
        components), computed on first access with the run's ``RunOptions.workers``, or during the run when it
        has an ``out_dir``; ``None`` for a run cut by ``stop_after`` or ``stop_at``. Bound to the ledger prefix
        that ends at the run's completion entry, so a later access gives the same numbers."""
        ri = self.result_inputs
        if ri.get("cut", True) or self.equity is None:
            return None
        from quant_lab.backtest.evaluate import evaluate

        return evaluate(ri["sheet"], ri["catalog"], self, workers=ri.get("workers", 1),
                        null_estimate=bool(ri.get("null_estimate", False)))  # fmt: skip

    @cached_property
    def first_release(self):
        """The first-release curve (``result.first_release_curve``), or ``None`` without sessions."""
        from quant_lab.backtest.result import first_release_curve

        return first_release_curve(self)

    @cached_property
    def equity_parquet(self) -> bytes:
        """``result_equity()`` as the bytes of ``equity.parquet`` (``result.curves.equity_sha256`` binds them)."""
        buf = io.BytesIO()
        self.result_equity().to_parquet(buf, index=False)
        return buf.getvalue()

    def result_equity(self) -> pd.DataFrame:
        """The equity frame with the first-release curve (``first_release``), as ``equity.parquet`` holds it (NaN
        where the curve cannot be built: the result discloses ``first_release_gap_unavailable``)."""
        df = self.equity.copy()
        try:
            fr = self.first_release
        except QuantLabError:
            fr = np.full(len(df), np.nan)
        df["first_release"] = fr if fr is not None else np.zeros(len(df))
        return df


def _table_sets(sheet, catalog) -> tuple[frozenset, frozenset]:
    """The catalog's system-knowledge tables and the sheet's price tables, as ``(source, series_id)``."""
    system = set()
    for name in catalog.names():
        roles = getattr(catalog.get(name), "table_roles", None)
        if callable(roles):
            system.update((name, sid) for sid, role in roles().items() if role == "system_knowledge")
    prices = set()
    for c in sheet.instruments.values():
        sid = getattr(c, "close", None) or getattr(c, "level", None) or getattr(c, "returns", None)
        prices.add((c.source, sid))
    return frozenset(system), frozenset(prices)


def _unexplained(flagged, book, catalog, root_at) -> list[tuple[str, date, date, float]]:
    """The flagged growths with no split of their entity dated in their segment ``(prev, session]`` (rows known at
    the run's root; a fresh view, so the run's access log is not touched)."""
    if not flagged:
        return []
    view = PointInTimeView(catalog, root_at)
    out = []
    for e, prev, s, g in flagged:
        spec = book.classes.get(book.class_of(e) or "")
        sid = getattr(spec, "splits", None)
        if sid:
            df = view.series(spec.source, sid).df
            df = df[(df["entity"] == e).to_numpy(dtype=bool)]
            if any(prev < d <= s and v != 1.0 for d, v in zip(df["valid_date"], df["value"], strict=True)):
                continue
        out.append((e, prev, s, g))
    return out


def _rate_reader(sheet, root) -> Callable[[datetime, date], tuple[float | None, date | None]]:
    """``read(at, session)``: the cash rate known then and ``None``; ``(None, its date)`` when the last value is
    dated more than ``cash.rate.max_age_days`` before the session; ``(None, None)`` when none is known."""
    spec = sheet.cash.rate
    if spec is None:
        return lambda at, session: (None, None)

    def read(at: datetime, session: date) -> tuple[float | None, date | None]:
        p = root.at(at).panel(spec.source, spec.series_id, end=session)
        if p.empty:
            return None, None
        col = spec.entity if spec.entity is not None else p.columns[0]
        if col not in p.columns:
            return None, None
        s = p[col].dropna()
        if not len(s):
            return None, None
        dated = s.index[-1]
        if (session - dated).days > spec.max_age_days:
            return None, dated
        return float(s.iloc[-1]), None

    return read


def _stream(
    tracker: MarkTracker,
    root,
    cal: TradingCalendar,
    lo: datetime | None,
    hi: datetime,
    start: date,
    end: date,
    rate: Callable[[datetime, date], tuple[float | None, date | None]],
) -> tuple:
    """The data events known in ``(lo, hi]`` and the session closes in it (from ``start``), in instant order.
    Consecutive marks known at one instant form a ``MarkBatch`` (a new batch starts when an entity repeats)."""
    events = tracker.advance(root.at(hi), lo, until=end)
    # session dates one day either side of the UTC dates: a close can fall on the previous UTC date (XNZE half
    # days at 12:45 NZDT) or the next (24/7 at 00:00); the instant filter below picks the closes in (lo, hi]
    begin = max(lo.date() - timedelta(days=1), start) if lo is not None else start
    stop = min(hi.date() + timedelta(days=1), end)  # closes only inside the period (and the calendar)
    first = cal.sessions_in_range(begin, stop) if begin <= stop else []
    closes = []
    for s in first:
        c = cal.close_utc(s)
        if (lo is None or c > lo) and c <= hi:
            closes.append(CloseInstant(s, c, *rate(c, s)))
    items: list[tuple[datetime, int, Any]] = [(c.at, 0, c) for c in closes]
    items += [(c.at, 2, CloseEnd(c.session, c.at)) for c in closes]
    items += [(ev.known_at, 1, ev) for ev in events]
    items.sort(key=lambda x: (x[0], x[1]))
    out: list = []
    run: list[NewMark] = []
    seen: set[str] = set()
    for _, _, x in items:
        if type(x) is NewMark:
            if run and (x.known_at != run[0].known_at or x.entity in seen):
                out.append(MarkBatch(run))
                run, seen = [], set()
            run.append(x)
            seen.add(x.entity)
            continue
        if run:
            out.append(MarkBatch(run))
            run, seen = [], set()
        out.append(x)
    if run:
        out.append(MarkBatch(run))
    return tuple(out)


def run_backtest(sheet, catalog, *, options: RunOptions | None = None) -> BacktestResult:
    """Run ``sheet`` on ``catalog`` (see the module docstring and ``RunOptions``). With ``out_dir``, the run
    writes its ``running`` status, then removes the other run files an earlier run left there (``RUN_FILES``);
    the status follows the phases (``decisions``, ``lookahead``, ``baselines``, ``nulls``, ``random_text``,
    ``writing``, ``done``; the evaluation runs before the files are written); a run that raises writes ``failed`` with
    the error (when the status can still be written), then raises. The run holds the directory's lock
    (``jobs.run_lock``: a second run there is ``[run_in_progress]``). An ``out_dir`` that is a file, or that
    holds run files without a quant-lab status, is ``[bad_out_dir]``. The run is recorded in the search ledger (``RunOptions.ledger``): a start entry
    before its first booking window, then a completion with its stored series, or a failure entry when it
    raises; an evaluation that raises comes after the completion, so the ledger holds a complete run beside the
    ``failed`` status. The run holds one BLAS thread (``one_blas_thread``)."""
    with one_blas_thread():
        return _run_backtest(sheet, catalog, options)


def _run_backtest(sheet, catalog, options: RunOptions | None) -> BacktestResult:
    opts = options or RunOptions()
    if opts.out_dir is None:
        return _recorded_run(sheet, catalog, opts)
    from quant_lab.backtest import jobs

    out = Path(opts.out_dir)
    if os.path.lexists(out) and not out.is_dir():
        raise QuantLabError("bad_out_dir", f"the run directory {out.name!r} is a file: give a directory")
    total = len(decision_schedule(sheet))
    where = {"phase": "decisions", "done": 0, "total": total}

    def status(state: str = "running", error: str | None = None) -> None:
        jobs.write_status(out, state, where["phase"], where["done"], where["total"], error)

    def phase(name: str, done: int, n: int) -> None:
        where.update(phase=name, done=done, total=n)
        status()

    user_progress = opts.progress

    def progress(done: int, n: int) -> None:
        phase("decisions", done, n)
        if user_progress is not None:
            user_progress(done, n)

    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise QuantLabError(
            "bad_out_dir", f"cannot make the run directory {out.name!r}: {type(e).__name__}"
        ) from None
    with jobs.run_lock(out):
        jobs.check_clearable(out)
        try:
            phase("decisions", 0, total)  # the running status first, then the earlier run's other files go
            jobs.clear_run_files(out, keep=(jobs.STATUS_FILE,))
            res = _recorded_run(sheet, catalog, replace(opts, progress=progress), on_phase=phase)
            if not res.result_inputs["cut"]:
                from quant_lab.backtest.evaluate import evaluate

                res.__dict__["evaluation"] = evaluate(
                    sheet,
                    catalog,
                    res,
                    workers=opts.workers,
                    out_dir=out,
                    progress=phase,
                    lock_held=True,
                    null_estimate=opts.null_estimate,
                )  # the lazy property's slot: the result reads it
            phase("writing", 0, 4)
            jobs.write_run_files(out, res, sheet, on_file=lambda k: phase("writing", k, 4))
            phase("done", 1, 1)
            status("completed")
        except BaseException as e:
            with contextlib.suppress(Exception):  # the run's error, not the status's, is the one raised
                status("failed", f"{type(e).__name__}: {e}")
            raise
    return res


def _recorded_run(
    sheet, catalog, opts: RunOptions, on_phase: Callable[[str, int, int], None] | None = None
) -> BacktestResult:
    """``_run`` with its search-ledger entries (see ``RunOptions.ledger``)."""
    if opts.ledger is False:
        res = _run(sheet, catalog, opts, on_phase)
        res.disclosures.append(
            Disclosure("not_recorded", "the run was not recorded in the search ledger (RunOptions.ledger=False): "
                       "the search counts do not include it")
        )  # fmt: skip
        return res
    from quant_lab.backtest.search import SearchLedger, ledger_route, ledger_statistic, replay_hash

    book = SearchLedger(opts.ledger)
    run_id: list[str] = []
    replayed = replay_hash(opts.replay)

    def on_start(fingerprint: str, mdl) -> None:
        run_id.append(
            book.start(sheet, data_fingerprint=fingerprint, model_code_version=model_code_version(mdl),
                       kind_of_run=opts.kind_of_run, replay_sha256=replayed, stop_after=opts.stop_after, stop_at=opts.stop_at,
                       prepared=opts.prepared is not None)
        )  # fmt: skip

    try:
        res = _run(sheet, catalog, opts, on_phase, on_start=on_start)
        # keyed at the session closes, as the session statistic series are dated, so one row holds both
        cal = res.result_inputs["calendar"]
        returns = pd.Series(
            res.equity["attribution_return"].to_numpy(dtype=float),
            index=[cal.close_utc(x) for x in res.equity["session"]],
        )
        done = book.complete(run_id[0], returns=returns, statistic=ledger_statistic(res))
    except BaseException as e:
        if run_id:
            # never mask the run's error: if the failure entry cannot be written, the start counts as killed
            with contextlib.suppress(Exception):
                book.fail(run_id[0], getattr(e, "code", None) or type(e).__name__)
        raise
    res.ledger = {"run_id": run_id[0], "recorded": True, "prefix_hash": done.hash}
    res.result_inputs["ledger_path"] = book.path  # in memory only: the evaluation reads its prefix there
    if replayed is not None:
        res.disclosures.append(
            Disclosure("replayed_run_recorded", "a replayed run was recorded in the search ledger: replaying "
                       "other predictions is another trial (a variant of its own); internal reruns pass "
                       "RunOptions(ledger=False)")
        )  # fmt: skip
    res.ledger["route"] = ledger_route(opts.ledger)  # the evaluation discloses a ledger off the home one
    return res


def _rate_stops_text(sheet, stops: Mapping[date, list]) -> str:
    """When the cash rate's series stopped (its last value too old at a close), for ``cash_rate_missing``."""
    if not stops:
        return ""
    each = [
        f"last value dated {d}, not used from {first} ({n} day(s))" for d, (first, n) in sorted(stops.items())
    ]
    more = f"; and {len(each) - NEVER_PRICED_SHOWN} more" if len(each) > NEVER_PRICED_SHOWN else ""
    return (f"; the series stopped for longer than cash.rate.max_age_days ({sheet.cash.rate.max_age_days}): "
            + "; ".join(each[:NEVER_PRICED_SHOWN]) + more)  # fmt: skip


def _names_in(listed) -> list[str]:
    """The names of a ``meta`` list; a model of one's own may put anything there."""
    return [e for e in listed if isinstance(e, str)] if isinstance(listed, list | tuple) else []


def _rule_disclosures(counters, names: Mapping[str, set[str]], slots: int) -> list[Disclosure]:
    """``rule_both_sides`` and ``rule_unknown``: what the rule model listed at the decisions, in name-decisions."""
    what = {
        "both_sides": "long_when and short_when both true on the decision's day: no position (days between "
        "two decisions are not counted)",
        "unknown": "a condition or score that could not be computed on the decision's day (a price missing, or not "
        "known yet at the decision, or not enough history): that part gives no signal; one missing price blinds every "
        "window that holds it",
    }
    out = []
    for key, text in what.items():
        if n := counters.get(f"rule_{key}"):
            first = ", ".join(sorted(names[key])[:NEVER_PRICED_SHOWN])
            more = ", ..." if len(names[key]) > NEVER_PRICED_SHOWN else ""
            out.append(Disclosure(f"rule_{key}", f"{n} name-decision(s) ({100.0 * n / slots:.1f} % of {slots}) had "
                                  f"{text}; {len(names[key])} name(s) ({first}{more})", n))  # fmt: skip
    return out


def _cost_and_rate_disclosures(sheet, catalog, intervals, book) -> list[Disclosure]:
    """``traded_without_cost`` (the classes that traded with no ``cost_bp`` declared, beside ``no_costs`` when some
    class declares one; its count the trades) and the cash rate's ``decimal_rate_above_one`` and ``cash_rate_high``
    (``validate``'s warnings on the series known at ``period.as_of``)."""
    from quant_lab.backtest.validate import cash_rate_series, cash_rate_warnings

    out = []
    if not all(c.cost_bp in (None, 0.0) for c in sheet.instruments.values()):
        per: dict[str, int] = {}
        for rec in intervals:
            for tr in rec.trades:
                c = book.class_of(tr.entity)
                if c is not None and sheet.instruments[c].cost_bp is None:
                    per[c] = per.get(c, 0) + 1
        if per:
            what = ", ".join(f"{c} ({k} trade{'s' if k != 1 else ''})" for c, k in sorted(per.items()))
            out.append(Disclosure("traded_without_cost", f"traded without a declared cost_bp: {what}; these trades "
                                  "are booked gross of costs (declare 0 for a class that truly costs nothing)",
                                  sum(per.values())))  # fmt: skip
    if sheet.cash.rate is not None:
        try:
            rates = cash_rate_series(sheet, catalog)
        except QuantLabError:
            rates = None
        if rates is not None:
            out.extend(Disclosure(p.code, p.message) for p in cash_rate_warnings(sheet, rates))
    return out


def _run(
    sheet,
    catalog,
    opts: RunOptions,
    on_phase: Callable[[str, int, int], None] | None = None,
    on_start: Callable[[str, Any], None] | None = None,
) -> BacktestResult:
    decisions = decision_schedule(sheet)
    # reads no data: refused before the ledger records; a prepared rerun (a null's replay) was checked by its run
    replaced = (
        set(replaced_decisions(sheet, decisions))
        if opts.prepared is not None
        else set(check_orders_can_fill(sheet, decisions))
    )
    replaced_orders = 0  # orders placed at those decisions and cancelled unfilled before their session
    if opts.stop_at is not None:
        stop_at = ensure_utc(opts.stop_at, "stop_at")
        if opts.stop_after is not None:
            raise QuantLabError("bad_option", "give stop_after or stop_at, not both")
        if not decisions[0].at <= stop_at <= sheet.period.as_of:
            raise QuantLabError(
                "bad_option", f"stop_at must lie between the first decision ({decisions[0].at.isoformat()}) "
                f"and period.as_of ({sheet.period.as_of.isoformat()})",
            )  # fmt: skip
        decisions_run = tuple(d for d in decisions if d.at <= stop_at)
        root_at = stop_at
    elif opts.stop_after is not None:
        if not 0 <= opts.stop_after < len(decisions):
            raise QuantLabError("bad_option", f"stop_after must be a decision index below {len(decisions)}")
        decisions_run = decisions[: opts.stop_after + 1]
        root_at = decisions_run[-1].at
    else:
        decisions_run = decisions
        root_at = sheet.period.as_of
    root = PointInTimeView(catalog, root_at)
    book = InstrumentBook.from_sheet(sheet)
    snapshot_inputs = collect_inputs(catalog)
    fingerprint = inputs_snapshot_id(snapshot_inputs)
    bhash = booking_hash(sheet)
    prepared = opts.prepared
    if prepared is not None and (prepared.data_fingerprint != fingerprint or prepared.booking_hash != bhash):
        raise QuantLabError(
            "prepared_mismatch", "the prepared run was built on other data or another booking (period, instruments, "
            "universe, schedule, execution): rerun without prepared",
        )  # fmt: skip
    if prepared is not None and (
        len(prepared.intervals) < len(decisions_run)
        or (opts.stop_after is None and not prepared.complete)
        or (opts.stop_at is not None and prepared.root_at != root_at)
    ):
        raise QuantLabError(
            "prepared_mismatch", f"the prepared run stops after decision {len(prepared.intervals) - 1}: it cannot "
            "book a longer run; rerun without prepared",
        )  # fmt: skip
    # a prepared run on the same data, booking and root instant has passed the input checks and built the
    # universe rule already: its refusals and disclosures are the same
    checked = prepared is not None and prepared.root_at == root_at
    booking_ex_post: list[str] = []  # ex-post disclosures of the booking's own reads (checks, rule, stream)

    def booking_read(fn, *args):
        before = root.ex_post_metadata
        out = fn(*args)
        booking_ex_post.extend(
            x for x in root.ex_post_metadata if x not in before and x not in booking_ex_post
        )
        return out

    exits = exit_table(sheet, catalog) if opts.exit_table else None
    if checked:
        book.disclosures = list(prepared.input_disclosures)
        rule = None
        rule_disclosures = tuple(prepared.universe_disclosures)
    else:
        booking_read(book.check_inputs, root)
        rule = booking_read(UniverseRule.from_sheet, sheet, book, root)
        # refused before the search ledger's start entry: data that cannot make a run (no trial recorded)
        err, notes = booking_read(pre_run_checks, root, book, sheet)
        if err is not None:
            raise err
        if exits is not None and opts.stop_after is None and opts.stop_at is None:
            err, more = booking_read(stops_check, root, book, sheet, exits)
            if err is not None:
                raise err
            notes = [*notes, *more]
        book.disclosures.extend(notes)
        rule_disclosures = tuple(rule.disclosures)
    cal = TradingCalendar(sheet.schedule.calendar)
    avail = availability_rule(sheet)
    tracker = MarkTracker(book)
    ledger = Ledger(sheet.cash.initial_equity, CashTerms.from_sheet(sheet))
    executor = get_executor(
        sheet.execution.executor, avail, book, calendar=cal, unfilled=sheet.execution.unfilled
    )
    policy = DelistingPolicy.from_sheet(sheet, exits)
    mdl = build_model(sheet.signal.model.name, sheet.signal.model.version, sheet.signal.model.params)
    refuse_labels(mdl.info)  # before the search ledger's start entry
    constructor = build_constructor(sheet.portfolio)
    inputs = _run_inputs(opts, fingerprint)
    cache = inputs.cache
    cache_start = cache.stats if cache is not None else None
    rate = _rate_reader(sheet, root)
    counters: Counter = Counter()
    rate_stops: dict[date, list] = {}  # by the last value's date: [the first close without a rate, its days]
    short_names: set[str] = set()  # names left out by portfolio.vol_min_returns
    rule_names: dict[str, set[str]] = {"both_sides": set(), "unknown": set()}  # the rule model's meta lists
    rule_slots = 0  # name-decisions predicted with those lists
    member_slots = 0  # member-decisions, the denominator of never_priced
    unpriced: set[str] = set()  # members seen without any price known yet
    res = BacktestResult(sheet_hash(sheet), fingerprint, decisions_run, root_at)
    system_tables, price_tables = _table_sets(sheet, catalog)
    exposures: list[tuple[date, float, float]] = []
    # positions by mark session: (sessions, codes, values) after each booking that set an entity's value at a
    # session (its mark and the fills priced at it, a correction of it, a delisting), in booking order
    mark_values: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    accrual_cash: list[float] = []  # per close, the cash the close's accrual earned on
    cash_returns: list[float] = []
    last_accrued: list[date | None] = [None]
    interval_trades: list = []
    interval_cancels: list[tuple[str, str, datetime, int]] = []  # (entity, reason, at, the order's decision)
    carried_at: list[list[Order]] = []  # per decision: the orders it carried
    stream_out: list[tuple] = []
    universes: list[tuple[str, ...]] = []
    newest_mark: list[datetime | None] = [None]  # the known_at of the newest mark booked
    live_prev: list[np.ndarray | None] = [None]  # by code: live at the previous period close (prices_stop)
    flagged: list[tuple[str, date, date, float]] = []  # growths beyond implausible_growth, split or not
    bound = sheet.universe.delisting.implausible_growth
    stopped: dict[
        str, list[date]
    ] = {}  # under a table of exits, each share's last price days once gone stale
    stopped_at = np.zeros(0, dtype="datetime64[D]")  # by code: the last of them
    stop_window = StopWindow(policy.stale_sessions)
    end_session = cal.sessions_in_range(sheet.period.start, sheet.period.end)[-1]

    on_marks = getattr(executor, "on_marks", None)  # an executor's batch path, if it has one

    def fill(ev: NewMark) -> None:
        interval_trades.extend(executor.on_mark(ev, ledger))  # the fills of the mark

    last_val = np.zeros(0)  # by code: the last value recorded (0 before any record)
    last_day = np.zeros(0, dtype="datetime64[D]")  # by code: the session of that record

    def keep(codes: np.ndarray, days: np.ndarray, vals: np.ndarray) -> np.ndarray:
        """The records that change the carried value: a value other than the entity's last recorded one, or a
        session before that record's (an entity never held, or held flat, adds nothing)."""
        nonlocal last_val, last_day
        n = len(ledger.entities)
        if len(last_val) < n:
            grow = n - len(last_val)
            last_val = np.concatenate([last_val, np.zeros(grow)])
            last_day = np.concatenate([last_day, np.full(grow, np.datetime64("1970-01-01", "D"))])
        out = (vals != last_val[codes]) | (days < last_day[codes])
        last_val[codes[out]] = vals[out]
        last_day[codes[out]] = days[out]
        return out

    def record(entity: str, session: date, value: float | None = None) -> None:
        i = ledger.code(entity)
        v = np.array([ledger.values()[i] if value is None else value])
        codes = np.array([i], dtype=np.intp)
        days = np.array([session], dtype="datetime64[D]")
        if keep(codes, days, v)[0]:
            mark_values.append((days, codes, v))

    def note_stopped(marks: np.ndarray, stale: np.ndarray) -> None:
        nonlocal stopped_at
        if len(stopped_at) < len(marks):
            new = np.full(len(marks) - len(stopped_at), np.datetime64("NaT", "D"))
            stopped_at = np.concatenate([stopped_at, new])
        fresh = np.flatnonzero(stale & (marks != stopped_at)).tolist()
        names = ledger.entities if fresh else ()
        for i in fresh:
            stopped_at[i] = marks[i]
            stopped.setdefault(names[i], []).append(marks[i].astype(date))

    def book_stream(items) -> None:
        for it in items:
            kind = type(it)
            if kind is MarkBatch:  # book the instant's marks, then fill the pending orders on them in order
                newest_mark[0] = it.known[-1]  # one instant per batch
                far = np.flatnonzero((it.growth > bound) | (it.growth < 1.0 / bound))
                for j in far.tolist():
                    ev_ = it.event(j)
                    flagged.append((ev_.entity, ev_.prev_session, ev_.session, float(ev_.growth)))
                ledger.apply_marks(it)
                if on_marks is not None:
                    interval_trades.extend(on_marks(it, ledger))
                else:
                    pend = executor.pending()
                    if pend:
                        where = it.index
                        for j in sorted(where[e] for e in pend if e in where):
                            fill(it.event(j))
                codes_ = np.fromiter(
                    map(ledger.codes().__getitem__, it.entities), dtype=np.intp, count=len(it)
                )
                vals = ledger.values()[codes_]
                days = np.array(it.unique_sessions, dtype="datetime64[D]")[it.session_inverse]
                sel = keep(codes_, days, vals)
                if sel.any():
                    mark_values.append((days[sel], codes_[sel], vals[sel]))
            elif kind is CloseInstant:
                prev = last_accrued[0]
                days = (it.session - prev).days if prev is not None else 0
                r = it.rate
                accrual_cash.append(ledger.cash)
                ledger.accrue(it.session, it.at, days, r)
                if it.rate_stopped is not None and days > 0:
                    rate_stops.setdefault(it.rate_stopped, [it.session, 0])[1] += days
                last_accrued[0] = it.session
                per_year = 0.0 if r is None else (r / 100.0 if ledger.terms.units == "percent" else r)
                cash_returns.append(per_year * days / 365.0)
            elif kind is CloseEnd:
                marks = ledger.mark_days()
                stale = policy.stale_mask(cal, marks, it.session)
                live = ~np.isnat(marks) & ~ledger.delisted_mask()
                prev = live_prev[0]
                if prev is None:  # the period's first close: live at the session before it (by session index)
                    days_ = cal.session_days()
                    k_ = int(np.searchsorted(days_, np.datetime64(it.session, "D")))
                    before = days_[k_ - 1].astype(date) if k_ else it.session
                    prev = live & ~policy.stale_mask(cal, marks, before)
                start, hit = stop_window.step(prev, live & ~stale, stale)
                err = prices_stop_check(start, hit, lambda: [book.class_of(e) for e in ledger.entities],
                                        lambda c: class_share(book, c, sheet), it.session, marks)  # fmt: skip
                if err is not None:
                    raise err
                live_prev[0] = live & ~stale
                if policy.table is not None:
                    note_stopped(marks, stale)
                if stale.any():
                    names = ledger.entities
                    for i in np.flatnonzero(stale & (ledger.values() != 0.0)).tolist():
                        ledger.delist(names[i], it.at, it.session, policy)
                        record(names[i], it.session)
                    pend = executor.pending()
                    for e in [e for e in names if e in pend] if pend else ():
                        if stale[ledger.code(e)]:  # every pending order of the entity, one line each
                            queue = pend[e]
                            if executor.cancel(e, "stale", it.at):
                                interval_cancels.extend((e, "stale", it.at, o.decision) for o in queue)
                ledger.check_identity()
                ledger.sample(it.at)
                gross, net = ledger.exposures()
                exposures.append((it.session, gross, net))
            else:
                ledger.apply(it)
                if kind is NewMark or kind is FirstMark:
                    newest_mark[0] = it.known_at
                if kind is FirstMark and it.across is not None and it.entity in executor.pending():
                    # a reused id: an order still pending on the old instrument never fills on the new one (the
                    # stale check cancels it first, as reuse_after_sessions exceeds stale_sessions; kept as a guard)
                    queue = executor.pending()[it.entity]
                    if executor.cancel(it.entity, "stale", it.known_at):
                        interval_cancels.extend((it.entity, "stale", it.known_at, o.decision) for o in queue)
                if kind is NewMark:
                    if not 1.0 / bound <= it.growth <= bound:
                        flagged.append((it.entity, it.prev_session, it.session, float(it.growth)))
                    fill(it)
                    record(it.entity, it.session)
                elif kind is MarkCorrection:  # a delisted holding's corrected exit value stands at its mark
                    record(it.entity, it.session, ledger.exit_value(it.entity))
                elif kind is OlderCorrection and it.ratio is not None and ledger.code(it.entity) is not None:
                    # the value after the corrected session's fills, scaled: kept apart from the carried value
                    # ``keep`` tracks (the entity's mark is later)
                    i = ledger.code(it.entity)
                    mark_values.append((np.array([it.session], dtype="datetime64[D]"), np.array([i], dtype=np.intp),
                                        np.array([ledger.value_after(it.entity, it.session)])))  # fmt: skip
                    if it.after != 1.0:  # the level from carried_to on moved: every booked value since too
                        days_, vals_ = ledger.values_since(it.entity, it.carried_to)
                        if len(days_):
                            mark_values.append((days_, np.full(len(days_), i, dtype=np.intp), vals_))
                        record(it.entity, ledger.mark(it.entity))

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
        items = booking_read(_stream, tracker, root, cal, lo, hi, sheet.period.start, end_session, rate)
        window_classes.append(book.assignments()[n_known:])
        delta = Counter(tracker.counts)
        delta.subtract(before)
        window_counts.append(tuple(sorted((c, v) for c, v in delta.items() if v)))
        tracker_counts.update(dict(window_counts[-1]))
        return items

    h = sheet.hypothesis
    with_statistic = opts.statistic and opts.stop_after is None and opts.stop_at is None
    with_benchmark = (h is not None and h.benchmark is not None) or sheet.evaluation.benchmark is not None
    if with_statistic and with_benchmark:
        from quant_lab.backtest.inference import benchmark_sheet

        # a benchmark that names no class or no known price is refused before the ledger records a trial;
        # what only its run finds (delisted, never held, a return gap) is refused after the run
        benchmark_sheet(sheet, catalog)
    if on_start is not None:  # the search ledger's start entry, before the first booking window
        on_start(fingerprint, mdl)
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
            rec.cancelled = list(interval_cancels)
            rec.carried = carried_at[-1]
            res.intervals.append(rec)
        interval_trades.clear()
        interval_cancels.clear()
        ledger.check_identity()
        # settle before sizing: an order whose session has closed is carried (execution.unfilled), the others are
        # cancelled unfilled; the test reads the calendar and the orders only
        gone, carried = executor.settle(d.at)
        replaced_orders += sum(1 for o in gone if o.decision in replaced)
        # tradable: a mark, not delisted, not stale at the decision session
        ok = (~policy.stale_mask(cal, ledger.mark_days(), d.session) & ~ledger.delisted_mask()).tolist()
        code = ledger.codes().get
        # a carried order on a name stale at the decision (an early decision, before the close's stale check) is
        # cancelled stale here: its price never came, and the name is out of the target
        stale_now = sorted({o.entity for o in carried if not ok[code(o.entity)]})
        for e in stale_now:
            if executor.cancel(e, "stale", d.at) and d.index > 0:
                res.intervals[-1].cancelled.extend(
                    (e, "stale", d.at, o.decision) for o in carried if o.entity == e
                )
        if stale_now:
            carried = [o for o in carried if o.entity not in stale_now]
        if d.index > 0:
            res.intervals[-1].cancelled.extend(
                (o.entity, "unfilled", d.at, o.decision) for o in sorted(gone, key=lambda o: o.entity)
            )
        carried_at.append(list(carried))
        carried_units: dict[str, float] = {  # one summation for pending units, as the executor's
            e: math.fsum(o.units for o in carried if o.entity == e)
            for e in dict.fromkeys(o.entity for o in carried)
        }
        # each carried order's value at its entity's last level (counted as held at the decision)
        carried_values = [(o.entity, o.units * ledger.level(o.entity)) for o in carried]
        v = root.at(d.at, track=True)
        if prepared is not None:
            members = prepared.universes[d.index]
        else:  # a booking read, untracked: the decision's reads are the model's
            members = booking_read(rule.members, root.at(d.at), d.session)
            universes.append(members)

        member_codes = [code(e) for e in members]
        priced = [e for e, i in zip(members, member_codes, strict=True) if i is not None and ok[i]]
        counters["never_priced"] += member_codes.count(None)
        member_slots += len(members)
        unpriced.update(e for e, i in zip(members, member_codes, strict=True) if i is None)
        universe = tuple(sorted(priced))
        equity = ledger.equity
        res.decision_equity[d.index] = equity
        skipped = None
        replayed = False
        rng = np.random.default_rng([sheet.seed, DECISION_STREAM, d.index])
        state = ledger.state(d.at)
        if carried_units:
            state = replace(state, pending=dict(carried_units))
        ctx = make_context(v, d.at, universe, book, rng, inputs, state=state)
        every = sheet.signal.refit.every if sheet.signal.refit != "never" else None
        if d.index == 0 or (every is not None and d.index % every == 0):
            res.fits[d.index] = mdl.fit(ctx, LabelSet.empty(d.at))
        if equity <= 0:
            skipped, target = "equity_depleted", Target.all_cash()
            pred = Prediction({})
        elif len(universe) < sheet.universe.min_size:
            skipped, target, pred = "universe_too_small", None, Prediction({})
        else:
            if opts.replay is not None and d.index not in opts.replay:
                raise QuantLabError(
                    "bad_replay",
                    f"the replay has no entry for decision {d.index} ({d.at.isoformat()}): give its prediction, "
                    "or None to predict",
                )  # fmt: skip
            pred = opts.replay[d.index] if opts.replay is not None else None
            if pred is None:
                pred = mdl.predict(ctx)
            else:
                replayed = True
            pred = validate_prediction(pred, universe)
            if (
                rule_names.keys() <= pred.meta.keys()
            ):  # the lists of the rule model, or of one that keeps them too
                rule_slots += len(universe)
                for key, seen in rule_names.items():
                    if listed := set(universe).intersection(_names_in(pred.meta[key])):
                        counters[f"rule_{key}"] += len(listed)
                        seen.update(listed)
            target = constructor.construct(ctx, pred)
            if target.short_history:
                counters["vol_short_history"] += len(target.short_history)
                short_names.update(target.short_history)
        res.predictions[d.index] = pred
        fs = avail.first_tradable_session(d.at)
        orders: list[Order] = []
        if target is not None:
            res.targets[d.index] = target
            ents = ledger.entities
            names = (
                set(target.weights)
                | {ents[i] for i in np.flatnonzero(ledger.values()).tolist()}
                | set(carried_units)
            )
            sized, idx_list = [], []
            for e in sorted(names):
                i = code(e)
                if i is not None and ok[i]:
                    sized.append(e)
                    idx_list.append(i)
            idx = np.array(idx_list, dtype=np.intp)
            lv = ledger.levels()[idx]
            w = np.array([target.weights.get(e, 0.0) for e in sized], dtype=float)
            units = w * max(equity, 0.0) / lv - ledger.values()[idx] / lv
            if carried_units:  # net of the carried orders: once every order fills, units equal the target
                units = units - np.array([carried_units.get(e, 0.0) for e in sized], dtype=float)
            orders = [Order(d.index, e, u, d.at, fs) for e, u in zip(sized, units.tolist(), strict=True)
                      if abs(u) > DUST_UNITS]  # fmt: skip
        executor.place(orders, d.at)  # a skipped decision places nothing and keeps what is carried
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
                "t_d": d.at,
                "view_as_of": v.as_of,
                "universe": universe,
                "held": _held_with_carried(ctx.state, carried_values),
                "carried": tuple(
                    (o.entity, o.decision, o.units, o.first_session, value)
                    for o, (_, value) in zip(carried, carried_values, strict=True)
                ),
                "replayed": replayed,
                "mark_known_at": newest_mark[0],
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
        if opts.stop_at is None and (not ledger.booking_curve or ledger.booking_curve[-1][0] < root_at):
            ledger.sample(root_at)  # what became known after the last close (late entries for the period)
    else:
        final_items = ()
    rec = ledger.take_interval()
    rec.trades = list(interval_trades)
    pend = executor.pending()
    rec.cancelled = list(interval_cancels) + [
        (e, "end_of_run", root_at, o.decision) for e in sorted(pend) for o in pend[e]
    ]
    rec.carried = carried_at[-1] if carried_at else []
    res.intervals.append(rec)
    ledger.check_identity()

    res.booking_curve = list(ledger.booking_curve)
    res.exits = list(ledger.exits)
    res.equity = _equity_frame(ledger, exposures, cash_returns, sheet.cash.initial_equity)
    res.bankruptcy = bankruptcy_of(res.equity, sheet.evaluation.on_bankrupt)
    res.ruin = ruin_of(res.equity, sheet.cash.initial_equity, sheet.evaluation.ruin_level)
    if res.bankruptcy is not None and res.bankruptcy.mode == "stop":
        res.raw_attribution = res.equity["attribution"].to_numpy(dtype=float).copy()
        res.equity = floor_equity(res.equity, res.bankruptcy.row)
    for src in (tracker_counts, ledger.counters, executor.counters):
        counters.update(src)
    disc = list(book.disclosures) + list(rule_disclosures)
    if replaced_orders:
        disc.append(Disclosure("orders_replaced_before_session", f"{replaced_orders} order(s) placed at "
                               f"{len(replaced)} of {len(decisions) - 1} decision(s) were cancelled unfilled before "
                               f"their session closed (schedule.time {sheet.schedule.time}, cutoff_local "
                               f"{sheet.execution.availability.cutoff_local}): the next decision came first",
                               replaced_orders))  # fmt: skip
    if counters.get("orders_carried"):
        disc.append(Disclosure("orders_carried", f"{counters['orders_carried']} order(s) whose session had closed "
                               "before the next decision without a fill (its price was not known yet, or the name "
                               "did not trade) were carried: kept pending, the next orders sized net of them",
                               counters["orders_carried"]))  # fmt: skip
    if counters.get("filled_after_first_session"):
        n_late = counters["filled_after_first_session"]
        disc.append(Disclosure("filled_after_first_session", f"{n_late} order(s) filled at a session after their "
                               "first tradable session (its print was published after a later one's, or never)",
                               n_late))  # fmt: skip
    if counters.get("cancelled_after_session_closed"):
        n_closed = counters["cancelled_after_session_closed"]
        disc.append(Disclosure("cancelled_after_session_closed", f"{n_closed} order(s) were cancelled unfilled "
                               "although their session had closed before the next decision (its price was not "
                               "known yet, or the name did not trade; execution.unfilled: cancel)",
                               n_closed))  # fmt: skip
    implausible = _unexplained(flagged, book, catalog, root_at)
    if policy.table is not None:
        known = ledger.entities
        last_close = last_accrued[0]
        not_met, waiting = [], []
        if last_close is not None:
            not_met = rows_not_met(
                policy.table, stopped, known, sheet.period.start, last_close, policy.stale_sessions
            )
            for i in np.flatnonzero(ledger.values()).tolist():
                m = ledger.mark(known[i])
                if m < last_close and policy.table.match(known[i], m) is not None:
                    waiting.append(known[i])
        disc.extend(Disclosure(*x) for x in exit_disclosures(policy, ledger.exits, known, not_met, waiting))
    elif counters.get("delistings"):
        disc.append(Disclosure("delisting_return_used", f"{counters['delistings']} delisting(s) closed at the "
                               f"declared exit return (long {policy.return_long}, short {policy.return_short})",
                               counters["delistings"]))  # fmt: skip
    if counters.get("fills_repriced"):
        disc.append(Disclosure("fills_repriced", f"{counters['fills_repriced']} fill(s) re-priced at a corrected "
                               "print at constant units: the value and cost differences paid in cash (the "
                               "repricing leg) on the fill session", counters["fills_repriced"]))  # fmt: skip
    if counters.get("late_dividend_through_bad_print"):
        disc.append(Disclosure("late_dividend_through_bad_print", f"{counters['late_dividend_through_bad_print']} "
                               "late action(s) booked to cash grown through a print corrected later: that growth is "
                               "not redone", counters["late_dividend_through_bad_print"]))  # fmt: skip
    if counters.get("repricing_large"):
        disc.append(Disclosure("repricing_large", f"{counters['repricing_large']} re-pricing(s) above "
                               f"{REPRICING_LARGE_SHARE:.0%} of the equity: the decisions between the fill and the "
                               "correction sized on the uncorrected equity, and the interest or financing on the "
                               "phantom cash is not undone", counters["repricing_large"]))  # fmt: skip
    if ledger.resumed_as_new:
        held = [(e, d, x) for e, d, x in ledger.resumed_as_new if x is not None]
        names = sorted({e for e, _, _ in ledger.resumed_as_new})
        detail = "; ".join(
            f"{e} {d} held, not booked back {x:+.2%} of equity" for e, d, x in held[:NEVER_PRICED_SHOWN]
        )
        disc.append(Disclosure(
            "prices_resumed_as_new", f"{len(ledger.resumed_as_new)} name(s) printed again after at least "
            f"{sheet.universe.delisting.reuse_after_sessions} sessions without a price and were booked as new "
            f"instruments (a reused id; ids must be permanent, or set resume_beyond_bound: reverse on the class): "
            f"{', '.join(names[:NEVER_PRICED_SHOWN])}; {len(held)} held when delisted"
            + (f" ({detail})" if held else ""),
            len(ledger.resumed_as_new)))  # fmt: skip
    if counters.get("late_after_reuse"):
        disc.append(Disclosure(
            "late_after_reuse", f"{counters['late_after_reuse']} row(s) of a name's life before it resumed as new "
            "arrived after the resumption (a vendor repairing the hole?) and were not booked",
            counters["late_after_reuse"]))  # fmt: skip
    if implausible:
        first = "; ".join(f"{e} {s_} x{g:.3g}" for e, _, s_, g in implausible[:NEVER_PRICED_SHOWN])
        disc.append(Disclosure(
            "implausible_growth", f"{len(implausible)} booked growth(s) beyond x{bound:g} or "
            f"/{bound:g} (universe.delisting.implausible_growth) with no split in their segment (a reused id, a missing split, a bad "
            f"print?): {first}", len(implausible)))  # fmt: skip
    if counters.get("reversals"):
        disc.append(Disclosure(
            "delisting_reversed", f"{counters['reversals']} delisting(s) reversed: prices resumed within "
            f"reuse_after_sessions, {ledger.reversed_share:.2%} of equity booked back", counters["reversals"]))  # fmt: skip
    if all(c.cost_bp in (None, 0.0) for c in sheet.instruments.values()):
        disc.append(Disclosure("no_costs", "no transaction costs declared: results are gross of costs"))
    disc.extend(_cost_and_rate_disclosures(sheet, catalog, res.intervals, book))
    if sheet.cash.rate is None:  # the sheet declares no rate: every day is without one, by design
        days = counters.pop("cash_rate_missing_days", 0)
        counters["no_cash_rate_days"] = days
        disc.append(Disclosure("no_cash_rate", "the sheet declares no cash rate: cash earned nothing and "
                               "negative cash paid the financing spread only", days))  # fmt: skip
    elif counters.get("cash_rate_missing_days"):
        disc.append(Disclosure("cash_rate_missing", f"{counters['cash_rate_missing_days']} day(s) without a known "
                               "cash rate earned nothing" + _rate_stops_text(sheet, rate_stops),
                               counters["cash_rate_missing_days"]))  # fmt: skip
    if counters.get("vol_short_history"):
        pf = sheet.portfolio
        shown = ", ".join(sorted(short_names)[:NEVER_PRICED_SHOWN]) + (
            ", ..." if len(short_names) > NEVER_PRICED_SHOWN else ""
        )
        disc.append(Disclosure("vol_short_history", f"{counters['vol_short_history']} name-decision(s) the rule "
                               f"chose had fewer than {pf.min_vol_returns} returns in the last {pf.vol_lookback} "
                               "sessions (portfolio.vol_min_returns) and got no inverse_vol position; "
                               f"{len(short_names)} name(s) ({shown})", counters["vol_short_history"]))  # fmt: skip
    if rule_slots:
        disc.extend(_rule_disclosures(counters, rule_names, rule_slots))
    if counters.get("skipped_equity_depleted"):
        disc.append(Disclosure("equity_depleted", f"{counters['skipped_equity_depleted']} decision(s) skipped with "
                               "equity at or below zero: the book was sent to cash", counters["skipped_equity_depleted"]))  # fmt: skip
    if res.bankruptcy is not None:
        bk = res.bankruptcy
        how = ("the attribution equity is floored at zero from then on and every statistic and metric stops there"
               if bk.mode == "stop" else "on_bankrupt continue: the booked path is kept after it")  # fmt: skip
        disc.append(Disclosure("bankrupt", f"bankrupt: the capital fell to zero on {bk.session.isoformat()}; raw "
                               f"final attribution equity {bk.raw_final_attribution:.6g} ({how})"))  # fmt: skip
    if res.ruin is not None:
        fall = (f"fell {-res.ruin.drawdown:.1%} below its running peak" if res.ruin.drawdown >= -1.0
                else "fell below zero: it lost more than its running peak")  # fmt: skip
        disc.append(Disclosure("ruin_level_reached", f"the attribution equity {fall} on "
                               f"{res.ruin.session.isoformat()} (ruin_level {res.ruin.level:g}): a flag only"))  # fmt: skip
    if counters.get("never_priced"):
        n = counters["never_priced"]
        never = sorted(e for e in unpriced if ledger.codes().get(e) is None)
        shown = ", ".join(never[:NEVER_PRICED_SHOWN]) + (", ..." if len(never) > NEVER_PRICED_SHOWN else "")
        disc.append(Disclosure("never_priced", f"{n} member-decision(s) ({100.0 * n / member_slots:.1f} % of "
                               f"{member_slots}) had no price known yet and were left out of the universe; "
                               f"{len(never)} name(s) never priced over the run" + (f" ({shown})" if never else ""),
                               n))  # fmt: skip
    if counters.get("skipped_universe_too_small"):
        disc.append(Disclosure("universe_too_small", f"{counters['skipped_universe_too_small']} decision(s) skipped "
                               f"with fewer than {sheet.universe.min_size} tradable name(s): holdings kept",
                               counters["skipped_universe_too_small"]))  # fmt: skip
    lookahead = opts.lookahead if opts.lookahead is not None else sheet.evaluation.lookahead_check == "on"
    if not lookahead:
        disc.append(Disclosure("lookahead_not_run", "look-ahead test not run (evaluation.lookahead_check off, "
                               "or RunOptions.lookahead=False)"))  # fmt: skip
        if opts.kind_of_run == "dryrun":
            disc.append(Disclosure("lookahead_in_dryrun", "this run is a dry run's: its look-ahead test is the dry "
                                   "run's, with more cuts (dryrun.json, beside the run directory)"))  # fmt: skip
    if not opts.measure_cache:
        disc.append(
            Disclosure("measure_cache_off", "the measure cache was off: every measure value was computed")
        )
    disc.extend(opts.data_disclosures)
    res.disclosures = disc
    res.counters = dict(counters)
    res.cache_stats = {"enabled": cache is not None, "hits": 0, "misses": 0}
    if cache is not None:  # this run's hits and misses (a cache given in inputs may hold earlier ones)
        res.cache_stats.update({k: v - cache_start[k] for k, v in cache.stats.items()})
    ex_post = list(prepared.booking_ex_post) if prepared is not None else []
    res.ex_post_metadata = ex_post + [x for x in root.ex_post_metadata if x not in ex_post]
    res.journal_inputs = _journal_inputs(res, sheet, system_tables, price_tables)
    res.prepared = prepared or PreparedRun(
        fingerprint, bhash, tuple(stream_out), tuple(universes), tuple(final_items), tuple(window_classes),
        tuple(window_counts), complete=opts.stop_after is None and opts.stop_at is None, root_at=root_at,
        input_disclosures=tuple(book.disclosures), universe_disclosures=rule_disclosures,
        booking_ex_post=tuple(booking_ex_post),
    )  # fmt: skip
    res.result_inputs = {
        "sheet": sheet, "catalog": catalog, "root": root, "model": mdl, "book": book, "calendar": cal,
        "snapshot_inputs": tuple(snapshot_inputs), "mark_values": mark_values, "accrual_cash": accrual_cash,
        "names": ledger.entities, "initial_equity": sheet.cash.initial_equity, "workers": opts.workers,
        "null_estimate": opts.null_estimate,
        "cut": opts.stop_after is not None or opts.stop_at is not None, "policy": policy,
    }  # fmt: skip
    if lookahead:  # reruns on derived catalogs: they read the result, never write to it
        from quant_lab.backtest.lookahead import lookahead_test

        on_step = None if on_phase is None else partial(on_phase, "lookahead")
        res.lookahead = lookahead_test(
            sheet, catalog, res, inputs=opts.inputs, measure_cache=opts.measure_cache, progress=on_step,
            workers=opts.workers,
        )  # fmt: skip
        if res.lookahead.status in ("failed", "vacuous"):
            res.disclosures.append(Disclosure(f"lookahead_{res.lookahead.status}", res.lookahead.box_text(),
                                              len(res.lookahead.tested)))  # fmt: skip
    else:
        from quant_lab.backtest.lookahead import LookaheadReport

        res.lookahead = LookaheadReport.not_run(len(decisions_run))
    if with_statistic:
        from quant_lab.backtest.inference import benchmark_run, series_disclosures, statistic_series

        if with_benchmark:
            res.benchmark = benchmark_run(sheet, catalog, real=res)
            # the benchmark's own problems (a gap, a late hold) are the result's: the generic ones are its own
            res.disclosures.extend(d for d in res.benchmark.disclosures if d.code.startswith("benchmark_"))
        res.statistic = statistic_series(sheet, res, benchmark=res.benchmark)
        res.disclosures.extend(series_disclosures(res.statistic))
        if policy.table is not None and any(
            x.booking.ret != policy.exit_return(x.value) for x in ledger.exits
        ):
            skipped_at = {dl["decision"] for dl in res.decision_lines if dl["skipped"]}
            replay = {k: None if k in skipped_at else p for k, p in res.predictions.items()}
            single = RunOptions(replay=replay, prepared=res.prepared, inputs=inputs, lookahead=False,
                                measure_cache=opts.measure_cache, ledger=False, statistic=False,
                                exit_table=False)  # fmt: skip
            res.exits_at_single_value = gain_of(_run(sheet, catalog, single))
    return res


def _held_with_carried(state, carried_values: list[tuple[str, float]]) -> dict[str, float]:
    """The weights held at a decision with the carried orders counted as held, each at its value at the entity's
    last level (``units L``, the journal's carried ``value``) over the equity: what turnover and exposure read, so
    the turnover equals the new orders' value. The model's ``ctx.state.weights`` stay the booked ones
    (``ctx.state.pending`` holds the carried units). At an equity at or below zero nothing is added [OURS: a
    weight over a non-positive equity has no meaning; the journal's recompute skips them alike]."""
    if not carried_values or state.equity <= 0:
        return state.weights
    held = dict(state.weights)
    eq = state.equity
    for e, value in carried_values:
        held[e] = held.get(e, 0.0) + (value / eq if eq else 0.0)
    return held


def _run_inputs(opts: RunOptions, fingerprint: str) -> InputServices:
    """The run's input services, with the run's data fingerprint (another one given is
    ``[cache_fingerprint_mismatch]``). With the measure cache on, a fresh ``MeasureCache`` on the run's data
    unless ``inputs`` holds one (``[cache_fingerprint_mismatch]`` when it carries other data; anything else than
    a ``MeasureCache`` is ``[bad_option]``), and substituted vectors or tokens under the variant ``"real"`` are
    ``[bad_option]``; off, no cache."""
    inputs = opts.inputs or InputServices()
    if inputs.data_fingerprint not in (None, fingerprint):
        raise QuantLabError(
            "cache_fingerprint_mismatch",
            "the input services name other data than the run's catalog: leave data_fingerprint to the engine",
        )
    inputs = replace(inputs, data_fingerprint=fingerprint)
    if not opts.measure_cache:
        return replace(inputs, cache=None)
    substituted = inputs.vectors is not None or inputs.tokens is not None
    if substituted and inputs.variant == "real":
        raise QuantLabError(
            "bad_option", "substituted vectors or tokens with the measure cache on need their own variant (not "
            "'real'): the variant is the cache's name for the inputs",
        )  # fmt: skip
    if inputs.cache is None:
        return replace(inputs, cache=MeasureCache(fingerprint))
    if not isinstance(inputs.cache, MeasureCache):
        raise QuantLabError(
            "bad_option",
            f"InputServices.cache must be a MeasureCache or None, got {type(inputs.cache).__name__}",
        )
    if inputs.cache.data_fingerprint != fingerprint:
        raise QuantLabError(
            "cache_fingerprint_mismatch",
            "the measure cache given in inputs was built on other data: a cache serves one run's data",
        )
    return inputs


def _journal_inputs(res: BacktestResult, sheet, system_tables, price_tables) -> dict[str, Any]:
    """Copies of what the journal is built from, taken when the run ends (see ``BacktestResult.journal``)."""

    def frozen_line(dl: dict) -> dict:
        return dict(dl, tree_log=tuple(dl["tree_log"]), held=dict(dl["held"]), universe=tuple(dl["universe"]))

    def frozen_pred(p: Prediction) -> Prediction:
        def c(m):
            return None if m is None else dict(m)

        return replace(
            p, scores=dict(p.scores), expected_return=c(p.expected_return), uncertainty=c(p.uncertainty)
        )

    return {
        "sheet_hash": res.sheet_hash,
        "data_fingerprint": res.data_fingerprint,
        "decision_lines": tuple(frozen_line(dl) for dl in res.decision_lines),
        "intervals": tuple(rec.snapshot() for rec in res.intervals),
        "predictions": {k: frozen_pred(p) for k, p in res.predictions.items()},
        "targets": {k: Target(dict(t.weights), t.cash) for k, t in res.targets.items()},
        "fits": dict(res.fits),
        "model_name": sheet.signal.model.name,
        "model_version": str(sheet.signal.model.version),
        "system_tables": system_tables,
        "price_tables": price_tables,
    }


def _attribution_returns(lv: np.ndarray, initial: float) -> np.ndarray:
    """Each session's attribution return, ``lv / previous - 1``; NaN where the previous equity is exactly zero
    [OURS]: the division is undefined there, and an infinite return would refuse every statistic downstream. A
    return off a negative equity keeps the formula (its meaning is an open question)."""
    prev = np.concatenate([[initial], lv[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = lv / prev - 1.0
    return np.where(prev != 0, r, np.nan)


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
    df = pd.DataFrame(
        {
            "session": sessions,
            "booking": booking,
            "attribution": lv,
            "attribution_return": _attribution_returns(lv, initial),
            "cash_return": np.asarray(cash_returns[: len(sessions)], dtype=float),
            "gross_exposure": [g for _, g, _ in exposures],
            "net_exposure": [x for _, _, x in exposures],
        }
    )
    return df
