"""The look-ahead test: rerun the engine up to sampled decisions on data that cannot hold the future.

``lookahead_test(sheet, catalog, real)`` draws ``k`` cuts stratified over the run's informative decisions
(not skipped, at least one finite score; over every decision when none is), with ``stratified_cuts`` and the
rng ``default_rng([seed, LOOKAHEAD_STREAM])``, and adds the ``extra`` ones. At each cut ``j`` (instant
``t_j``) it reruns the engine three times:

- ``truncated``, up to ``j`` (``stop_after=j``: the root view at ``t_j``, so per-run state is built from what
  is known then) on ``catalog.truncated(t_j)``, every row known after ``t_j`` removed;
- ``future``, up to ``j`` on ``catalog.with_future_rows(t_j, default_rng([seed, INJECTION_STREAM, j]),
  n_inject)``, adversarial rows known after ``t_j`` added;
- the booking cut (variant ``truncated``): through ``j`` and on to an instant ``u`` inside the decision's
  interval (the close of the ``BOOKING_CUT_SESSIONS``-th session counted from
  ``AvailabilityRule.first_tradable_session(t_j)``, the first session an order of ``j`` can fill at; earlier
  when the next decision or the run's root comes first), on ``catalog.truncated(u)`` (``stop_at=u``), so the fills of
  decision ``j`` are booked without what is known after them.

Vector sources are wrapped in each rerun: truncated, ``load()`` serves only the chunks of the documents the
truncated text sources serve; with injection, it adds ``n_inject`` junk vectors.

The first two reruns replay the real run's predictions before ``j`` and recompute prediction ``j`` (never
read from the real run); the booking cut replays them through ``j``. Each rerun builds a fresh model and
fresh input services with a cold cache, and does not run the look-ahead test itself. Exactly (NaN equals NaN)
equal to the real run must be: prediction ``j`` (scores, expected returns, uncertainties and meta), target
``j``, fit states, decision equities and universe hashes up to ``j``, the held weights at ``j``, and the
booking curve up to ``t_j``; at the booking cut, the booking curve and the trades up to ``u``. A rerun that
raises (the real run did not), or a comparison that raises, fails with field ``error``.

It is evidence on the tested decisions, not a proof. It cannot see state kept outside the run (module or
class attributes, files read outside the catalog) or lookups the caller passes in ``inputs``: a model keeps
state only through ``fit``, and ``predict`` is a function of the context and the fit state.
"""

from __future__ import annotations

import atexit
import dataclasses
import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from functools import partial
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np

from quant_lab.backtest.jobs import scrub_paths
from quant_lab.backtest.models import InputServices
from quant_lab.backtest.schedule import availability_rule
from quant_lab.errors import QuantLabError
from quant_lab.pit.availability import AvailabilityRule
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.invariance import results_equal
from quant_lab.sources.base import SnapshotInput, TextSource, VectorSource, source_inputs
from quant_lab.sources.registry import Catalog

__all__ = ["BOOKING_CUT_SESSIONS", "DETAIL_MAX", "JUNK_VECTOR_SCALE", "RERUNS_PER_CUT", "STATE_HINT", "LookaheadFailure",
           "LookaheadReport", "lookahead_test", "stratified_cuts"]  # fmt: skip

# The reruns of a tested decision, in the order their failures are reported, and how many (progress steps).
_RERUNS = ("truncated", "future", "booking")
RERUNS_PER_CUT = len(_RERUNS)
# A failure's detail is cut to this many characters, before the hint [OURS: a report line, not a dump].
DETAIL_MAX = 200
# The booking cut ends at the close of this session counted from the decision's first tradable session (1: the
# close an order of the decision can first fill at, so a peek past the fill instant meets truncated data)
# [OURS], or earlier (the next decision, the run's root).
BOOKING_CUT_SESSIONS = 1
# Junk vectors added in the injected reruns are drawn N(0, JUNK_VECTOR_SCALE) per coordinate [OURS: far from
# unit-normalised vectors, like the extreme injected values].
JUNK_VECTOR_SCALE = 1e3
# Added to a prediction failure: the usual cause besides a read past the decision.
STATE_HINT = (
    " [a model keeping state outside fit (across predicts, in module or class attributes, in files) also "
    "differs here]"
)

Variant = Literal["truncated", "future"]
Field = Literal["prediction", "target", "fit", "equity", "universe", "booking_curve", "trades", "error"]


@dataclass(frozen=True)
class LookaheadFailure:
    decision: int
    variant: Variant
    field: Field
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "variant": self.variant,
            "field": self.field,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class LookaheadReport:
    """``status`` is ``passed`` (every tested decision equal in every rerun), ``failed``, ``vacuous`` (nothing
    differed, but no tested decision was informative: each was skipped or had no finite score, so there was
    little to compare) or ``not_run``; ``tested`` the decisions tested, sorted; ``total`` the run's decisions;
    ``informative`` how many tested decisions were informative."""

    status: Literal["passed", "failed", "vacuous", "not_run"]
    tested: tuple[int, ...]
    total: int
    failures: tuple[LookaheadFailure, ...] = ()
    informative: int = 0

    @classmethod
    def not_run(cls, total: int) -> LookaheadReport:
        return cls("not_run", (), total)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "tested": list(self.tested),
            "informative": self.informative,
            "total": self.total,
            "failures": [f.to_dict() for f in self.failures],
        }

    def box_text(self) -> str:
        if self.status == "not_run":
            return "look-ahead test not run"
        k = len(self.tested)
        if self.status == "vacuous":
            return f"look-ahead test vacuous: none of the {k} tested of {self.total} decisions had a finite score"
        if self.status == "passed":
            note = f" ({self.informative} informative)" if self.informative < k else ""
            return f"look-ahead test passed on {k} of {self.total} decisions{note}"
        bad = len({f.decision for f in self.failures})
        return (
            f"look-ahead test failed on {bad} of {len(self.tested)} tested decisions ({self.total} decisions)"
        )


def stratified_cuts(n: int, k: int, rng: np.random.Generator) -> tuple[int, ...]:
    """One decision drawn uniformly in each of the ``k`` blocks of ``np.array_split(range(n), k)``; every
    decision when ``k >= n``."""
    if k < 1:
        raise QuantLabError("bad_option", f"the look-ahead test needs at least one cut, got k={k}")
    if n <= 0:
        return ()
    if k >= n:
        return tuple(range(n))
    return tuple(int(b[rng.integers(len(b))]) for b in np.array_split(np.arange(n), k))


def _cut(text: str) -> str:
    text = scrub_paths(text)  # a report line names no host path
    return text if len(text) <= DETAIL_MAX else text[: DETAIL_MAX - 3] + "..."


def _show(x: Any) -> str:
    return repr(x)


def _mapping_diff(where: str, a: Mapping | None, b: Mapping | None) -> str | None:
    if results_equal(a, b):
        return None
    if a is None or b is None:
        return f"{where}: real {'none' if a is None else 'given'}, rerun {'none' if b is None else 'given'}"
    names = sorted(set(a) | set(b), key=str)
    bad = [e for e in names if e not in a or e not in b or not results_equal(a[e], b[e])]
    e = bad[0]
    return f"{where} differ for {len(bad)} of {len(names)} name(s) (first {e}: real {_show(a.get(e))}, rerun {_show(b.get(e))})"


def _prediction_diff(a, b) -> str | None:
    if a is None or b is None:
        return (
            None
            if a is b
            else f"real {'none' if a is None else 'given'}, rerun {'none' if b is None else 'given'}"
        )
    for where in ("scores", "expected_return", "uncertainty", "meta"):
        d = _mapping_diff(where, getattr(a, where), getattr(b, where))
        if d is not None:
            return d
    return None


def _target_diff(a, b) -> str | None:
    if a is None or b is None:
        return (
            None
            if a is b
            else f"real {'none' if a is None else 'given'}, rerun {'none' if b is None else 'given'}"
        )
    d = _mapping_diff("weights", dict(a.weights), dict(b.weights))
    if d is not None:
        return d
    return None if results_equal(a.cash, b.cash) else f"cash: real {a.cash!r}, rerun {b.cash!r}"


def _curve_diff(a: list, b: list) -> str | None:
    if results_equal(a, b):
        return None
    for (ta, va), (tb, vb) in zip(a, b, strict=False):
        if ta != tb or not results_equal(va, vb):
            return f"first difference at {ta.isoformat()}: real {va!r}, rerun {tb.isoformat()} {vb!r}"
    return f"real has {len(a)} point(s) up to the cut, the rerun {len(b)}"


def _fresh_inputs(inputs: InputServices | Callable[[], InputServices] | None) -> InputServices:
    """Each rerun's input services: the run's services (or a factory's new ones) without their cache and data
    fingerprint, so the rerun's engine gives it a fresh, cold ``MeasureCache`` on the rerun's own data. Lookups
    the caller supplies (``vectors``, ``tokens``) are passed as they are: the test does not cover them."""
    if inputs is None:
        return InputServices()
    made = inputs if isinstance(inputs, InputServices) else inputs()
    return replace(made, cache=None, data_fingerprint=None)  # the rerun's data are not the run's


class _VariantVectors:
    """A vector source in a rerun: only the ``served`` chunk ids (truncated), or every vector plus ``junk``
    random ones (injected)."""

    def __init__(
        self, inner, label: str, t: datetime, served: frozenset[str] | None, junk: np.ndarray | None
    ):
        self._inner, self._label, self._t, self._served, self._junk = inner, label, t, served, junk
        self.name, self.licence, self.encoder = inner.name, inner.licence, inner.encoder
        self._set = None

    def load(self):
        if self._set is None:
            es = self._inner.load()
            ids, vec = list(es.chunk_ids), np.asarray(es.vectors)
            sha = list(getattr(es, "text_sha256", [""] * len(ids)))
            if self._served is not None:
                keep = [i for i, c in enumerate(ids) if c in self._served]
                ids, sha = [ids[i] for i in keep], [sha[i] for i in keep]
                vec = vec[np.asarray(keep, dtype=np.intp)].reshape(len(keep), *vec.shape[1:])
            if self._junk is not None:
                taken = set(ids)
                new = [f"future_chunk_{i:04d}" for i in range(len(self._junk))]
                new = [c if c not in taken else f"_{c}_{len(taken)}" for c in new]
                ids, sha = ids + new, sha + ["0" * 64] * len(new)
                vec = np.concatenate([vec, self._junk.astype(vec.dtype).reshape(len(new), *vec.shape[1:])])
            fields = {"vectors": vec, "chunk_ids": ids}
            if hasattr(es, "text_sha256"):
                fields["text_sha256"] = sha
            self._set = replace(es, **fields) if dataclasses.is_dataclass(es) else SimpleNamespace(**fields)
        return self._set

    def _own(self) -> SnapshotInput:
        es = self.load()
        sha = hashlib.sha256(repr(list(es.chunk_ids)).encode() + np.asarray(es.vectors).tobytes()).hexdigest()
        return SnapshotInput(f"{self._label}_vectors@{self._t.isoformat()}", sha, len(es.chunk_ids), None)

    def fingerprint(self) -> list[SnapshotInput]:
        return [*self._inner.fingerprint(), self._own()]

    def disk_fingerprint(self) -> list[SnapshotInput]:
        return [*source_inputs(self._inner, "disk"), self._own()]

    def read_fingerprint(self) -> list[SnapshotInput]:
        return [*source_inputs(self._inner, "read"), self._own()]


def _exits_before(cal: TradingCalendar, t: datetime) -> date:
    """The last session closed at ``t``. A share that traded on it is not known to have left: the rows from it on are
    cut. A booking by ``t`` never needs them, as the last price it books from lies ``stale_sessions + 1`` sessions
    back and a row at most ``match_sessions`` after that."""
    # a close can fall on the UTC date before or after its session's
    day = min(t.date() + timedelta(days=1), cal.last_session)
    while not cal.is_session(day) or cal.close_utc(day) > t:
        day -= timedelta(days=1)
    return day


def _variant_catalog(
    catalog,
    variant: Variant,
    t: datetime,
    rng: np.random.Generator,
    n_inject: int,
    exits_before: date | None = None,
) -> Catalog:
    """``catalog`` truncated at ``t`` or with future rows injected after it, its vector sources wrapped. A table of
    exits is cut before ``exits_before`` (``_exits_before``)."""
    if variant == "truncated":
        out = catalog.truncated(t, exits_before=exits_before)
    else:
        out = catalog.with_future_rows(t, rng, n_inject, exits_before=exits_before)
    vectors = [n for n in catalog.names() if isinstance(catalog.get(n), VectorSource)]
    if not vectors:
        return out
    served = None
    if variant == "truncated":
        served = frozenset(
            c.chunk_id for n in out.names() if isinstance(out.get(n), TextSource) for c in out.get(n).chunks()
        )
    sources = {}
    for n in out.names():
        if n not in vectors:
            sources[n] = out.get(n)
            continue
        dim = int(getattr(catalog.get(n).encoder, "dim", 1))
        junk = None if variant == "truncated" else rng.normal(0.0, JUNK_VECTOR_SCALE, size=(n_inject, dim))
        sources[n] = _VariantVectors(catalog.get(n), variant, t, served, junk)
    return Catalog(sources)


def _informative(real, j: int) -> bool:
    line = real.decision_lines[j] if j < len(real.decision_lines) else {}
    p = real.predictions.get(j)
    scores = list(p.scores.values()) if p is not None else []
    return line.get("skipped") is None and bool(np.isfinite(np.asarray(scores, dtype=float)).any())


def _booking_cut(real, j: int, cal: TradingCalendar, avail: AvailabilityRule) -> datetime | None:
    """The instant the booking cut of decision ``j`` ends at, or ``None`` when the interval is empty."""
    d = real.decisions[j]
    fs = avail.first_tradable_session(d.at)
    after = [
        fs,
        *cal.sessions_in_range(fs + timedelta(days=1), fs + timedelta(days=14 * BOOKING_CUT_SESSIONS)),
    ]
    ends = [real.root_as_of - timedelta(microseconds=1)]
    if len(after) >= BOOKING_CUT_SESSIONS:
        ends.append(cal.close_utc(after[BOOKING_CUT_SESSIONS - 1]))
    if j + 1 < len(real.decisions):
        ends.append(real.decisions[j + 1].at - timedelta(microseconds=1))
    u = min(ends)
    return u if u > d.at else None


def _values_diff(where: str, a: Mapping, b: Mapping) -> str | None:
    if results_equal(dict(a), dict(b)):
        return None
    keys = sorted(set(a) | set(b))
    i = next(i for i in keys if i not in a or i not in b or not results_equal(a[i], b[i]))
    return f"{where} at decision {i}: real {_show(a.get(i))}, rerun {_show(b.get(i))}"


def _trades_diff(a: list, b: list) -> str | None:
    if a == b:
        return None
    for x, y in zip(a, b, strict=False):
        if x != y:
            return f"first differing trade: real {x.entity} {x.units!r} at {x.fill_at.isoformat()}, rerun {y.entity} {y.units!r} at {y.fill_at.isoformat()}"
    return f"real has {len(a)} trade(s) up to the cut, the rerun {len(b)}"


def _trades(res, until: datetime) -> list:
    return [t for rec in res.intervals for t in rec.trades if t.fill_at <= until]


def _cut_checks(real, r, j: int, t: datetime) -> tuple:
    """What a rerun up to decision ``j`` must reproduce, as ``(field, thunk)``."""

    def equity() -> str | None:
        want = {i: real.decision_equity[i] for i in range(j + 1)}
        held = (real.decision_lines[j]["held"], r.decision_lines[j]["held"])
        return _values_diff("equity", want, r.decision_equity) or _mapping_diff("held weights", *held)

    def universe() -> str | None:
        want = {i: real.decision_lines[i]["universe_hash"] for i in range(j + 1)}
        got = {i: x["universe_hash"] for i, x in enumerate(r.decision_lines)}
        return _values_diff("universe hash", want, got)

    return (
        ("prediction", lambda: _prediction_diff(real.predictions.get(j), r.predictions.get(j))),
        ("target", lambda: _target_diff(real.targets.get(j), r.targets.get(j))),
        ("fit", lambda: _values_diff("fit", {i: f for i, f in real.fits.items() if i <= j}, r.fits)),
        ("equity", equity),
        ("universe", universe),
        (
            "booking_curve",
            lambda: _curve_diff([p for p in real.booking_curve if p[0] <= t], list(r.booking_curve)),
        ),
    )


def _booking_checks(real, r, u: datetime) -> tuple:
    """What a booking cut ending at ``u`` must reproduce."""
    return (
        (
            "booking_curve",
            lambda: _curve_diff([p for p in real.booking_curve if p[0] <= u], list(r.booking_curve)),
        ),
        ("trades", lambda: _trades_diff(_trades(real, u), _trades(r, u))),
    )


def _compare(checks) -> list[tuple[str, str]]:
    """Run each ``(field, thunk)``; a thunk that raises is an ``error`` (the real result stays usable)."""
    out = []
    for f, thunk in checks:
        try:
            d = thunk()
        except Exception as e:  # noqa: BLE001 - an unexpected value in a result is a finding, not a crash
            out.append(("error", f"comparison of {f} failed: {type(e).__name__}: {e}"))
            continue
        if d is not None:
            out.append((f, d))
    return out


@dataclass
class _CutJob:
    """What every tested decision reads (sent once per worker)."""

    sheet: Any
    catalog: Any
    real: Any
    n_inject: int
    inputs: Any
    measure_cache: bool
    cal: TradingCalendar
    avail: AvailabilityRule


_G: dict[str, Any] = {}


def _cut_failures(job: _CutJob, j: int, which: str) -> list[LookaheadFailure]:
    """The failures of one rerun (``which`` of ``_RERUNS``) of tested decision ``j``: none for a booking cut that
    does not apply. Each rerun stands alone, so they run in any order and in any process."""
    from quant_lab.backtest.engine import INJECTION_STREAM, RunOptions, run_backtest

    sheet, catalog, real, n_inject = job.sheet, job.catalog, job.real, job.n_inject
    failures: list[LookaheadFailure] = []

    def rerun(variant: Variant, cat: Callable[[], Catalog], opts) -> Any:
        try:
            return run_backtest(sheet, cat(), options=opts)
        except Exception as e:  # noqa: BLE001 - the real run did not raise: any error is a finding
            failures.append(LookaheadFailure(j, variant, "error", _cut(f"{type(e).__name__}: {e}")))
            return None

    def record(variant: Variant, found) -> None:
        for f, d in found:
            hint = STATE_HINT if f == "prediction" else ""
            failures.append(LookaheadFailure(j, variant, f, _cut(d) + hint))

    t = real.decisions[j].at
    if which != "booking":
        replay = {**{i: real.predictions[i] for i in range(j)}, j: None}  # None: recompute decision j
        rng = np.random.default_rng([sheet.seed, INJECTION_STREAM, j])
        opts = RunOptions(replay=replay, stop_after=j, inputs=_fresh_inputs(job.inputs), lookahead=False,
                          measure_cache=job.measure_cache, ledger=False, statistic=False)  # fmt: skip
        r = rerun(
            which,
            partial(_variant_catalog, catalog, which, t, rng, n_inject, _exits_before(job.cal, t)),
            opts,
        )
        if r is not None:
            record(which, _compare(_cut_checks(real, r, j, t)))
        return failures
    u = _booking_cut(real, j, job.cal, job.avail)
    if u is None:
        return failures
    opts = RunOptions(replay={i: real.predictions[i] for i in range(j + 1)}, stop_at=u,
                      inputs=_fresh_inputs(job.inputs), lookahead=False, measure_cache=job.measure_cache,
                      ledger=False, statistic=False)  # fmt: skip
    r = rerun(
        "truncated",
        partial(_variant_catalog, catalog, "truncated", u, None, n_inject, _exits_before(job.cal, u)),
        opts,
    )
    if r is not None:
        record("truncated", _compare(_booking_checks(real, r, u)))
    return failures


def _init(job: _CutJob) -> None:
    from quant_lab.backtest.engine import one_blas_thread

    _G["job"] = job
    _G["limits"] = one_blas_thread()  # one BLAS thread per worker, held for its life
    _G["limits"].__enter__()
    atexit.register(
        _G["limits"].__exit__, None, None, None
    )  # before a started process takes its modules down


def _worker_cut(j: int, which: str) -> list[LookaheadFailure]:
    return _cut_failures(_G["job"], j, which)


def _worker_model() -> str:
    """The class the sheet's model name gives in this process."""
    from quant_lab.backtest.models import build_model

    m = _G["job"].sheet.signal.model
    return _class_name(build_model(m.name, m.version, m.params))


def _class_name(model) -> str:
    return f"{type(model).__module__}.{type(model).__qualname__}"


def _pool_failures(
    job: _CutJob, reruns: Sequence[tuple[int, str]], used: int, step: Callable[[], None]
) -> dict[tuple[int, str], list[LookaheadFailure]]:
    """The failures of each rerun (decision, which) run in ``used`` processes. Reruns are missing when processes
    cannot serve: what the test reads cannot be sent to one, a started process does not know the run's model
    (one registered at run time), or one died. A failure found in a started process is not kept either: such a
    process lacks what the caller set up at run time (a measure registered in ``main()`` or a notebook), which
    fails a clean run. The caller runs the missing ones itself. A pass is kept: that process reproduced the run."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool

    from quant_lab.backtest.nulls import NULL_START_METHOD

    out: dict[tuple[int, str], list[LookaheadFailure]] = {}
    ctx = mp.get_context(NULL_START_METHOD)
    with ProcessPoolExecutor(used, mp_context=ctx, initializer=_init, initargs=(job,)) as ex:
        forked = NULL_START_METHOD == "fork"
        if not forked:  # a forked process holds everything already
            try:
                known = ex.submit(_worker_model).result()
            except Exception:  # noqa: BLE001 - whatever stops a process from starting, this one can run the test
                return out
            if known != _class_name(job.real.result_inputs["model"]):
                return out
        try:
            # the latest decisions first: their reruns are the longest, so the processes end together
            futures = {ex.submit(_worker_cut, *x): x for x in sorted(reruns, key=lambda x: -x[0])}
            for f in as_completed(futures):
                found = f.result()
                if forked or not found:
                    out[futures[f]] = found
                    step()
        except BrokenProcessPool:
            pass
        except BaseException:
            ex.shutdown(cancel_futures=True)
            raise
    return out


def lookahead_test(
    sheet,
    catalog,
    real,
    *,
    k: int | None = None,
    extra: Sequence[int] = (),
    n_inject: int = 20,
    inputs: InputServices | Callable[[], InputServices] | None = None,
    measure_cache: bool = True,
    progress: Callable[[int, int], None] | None = None,
    workers: int = 1,
) -> LookaheadReport:
    """Test ``real`` (the ``BacktestResult`` of ``sheet`` on ``catalog``) for look-ahead (see the module
    docstring). ``k`` defaults to the sheet's ``evaluation.lookahead_cuts``; ``extra`` adds decisions to test
    (refused when out of range); ``n_inject`` rows are injected per observation table (and junk vectors per
    vector source); ``inputs`` are the run's input services or a factory of fresh ones (each rerun gets them
    without their cache, and so a cold one); ``measure_cache`` is the run's option, passed to every rerun so
    a run valid with the cache off is rerun the same way. ``progress(done, total)`` is called before the
    first rerun and after each, ``total`` being ``RERUNS_PER_CUT`` per tested decision (a booking cut that
    does not apply counts as done). ``workers > 1`` runs the reruns in a process pool (the null runner's
    start method, ``nulls.NULL_START_METHOD``; one BLAS thread per worker; under spawn the sheet, catalog, run
    and ``inputs`` are pickled once per worker). What a process cannot run (a model or an input that cannot be
    sent to one, a process that died) is run in this one, and so is a rerun that fails in a process that was not
    forked, which lacks what was set up at run time: this process's answer counts. The report then does not depend
    on ``workers``, with one exception: a model that keeps state outside the run (module or class attributes)
    carries it from one rerun to the next, and that order changes with the processes. As in the null runner, a
    fork copies a process that may hold native threads (BLAS, Arrow), whose locks a child could wait on for ever:
    the workers take none those threads hold, and no time limit stops one that would. The test holds one BLAS thread
    (``engine.one_blas_thread``), serial or not, as the real run does, so the reruns compared exactly with it share
    its arithmetic."""
    from quant_lab.backtest.engine import one_blas_thread

    with one_blas_thread():
        return _lookahead_test(sheet, catalog, real, k=k, extra=extra, n_inject=n_inject, inputs=inputs,
                               measure_cache=measure_cache, progress=progress, workers=workers)  # fmt: skip


def _lookahead_test(sheet, catalog, real, *, k, extra, n_inject, inputs, measure_cache, progress,
                    workers) -> LookaheadReport:  # fmt: skip
    from quant_lab.backtest.engine import LOOKAHEAD_STREAM

    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise QuantLabError("bad_option", f"workers must be an integer of at least 1, got {workers!r}")
    n = len(real.decisions)
    k = sheet.evaluation.lookahead_cuts if k is None else k
    bad = [j for j in extra if not 0 <= j < n]
    if bad:
        raise QuantLabError("bad_option", f"extra look-ahead cuts out of range 0..{n - 1}: {bad[:5]}")
    pool = [j for j in range(n) if _informative(real, j)] or list(range(n))
    cuts = [
        pool[i] for i in stratified_cuts(len(pool), k, np.random.default_rng([sheet.seed, LOOKAHEAD_STREAM]))
    ]
    tested = tuple(sorted(set(cuts) | {int(j) for j in extra}))
    if not tested:
        return LookaheadReport.not_run(n)
    cal = TradingCalendar(sheet.schedule.calendar)
    avail = availability_rule(sheet)
    job = _CutJob(sheet, catalog, real, n_inject, inputs, measure_cache, cal, avail)
    total = RERUNS_PER_CUT * len(tested)
    done = [0]

    def step() -> None:
        if progress is not None:
            progress(done[0], total)
        done[0] += 1

    step()
    reruns = [(j, which) for j in tested for which in _RERUNS]
    used = min(workers, len(reruns))
    found = _pool_failures(job, reruns, used, step) if used > 1 else {}
    failures: list[LookaheadFailure] = []
    for x in reruns:  # in this order, whatever ran them
        if x in found:
            failures.extend(found[x])
            continue
        failures.extend(_cut_failures(job, *x))
        step()
    informative = sum(_informative(real, j) for j in tested)
    status = "failed" if failures else ("passed" if informative else "vacuous")
    return LookaheadReport(status, tested, n, tuple(failures), informative)
