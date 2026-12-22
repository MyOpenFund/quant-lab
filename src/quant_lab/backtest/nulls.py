"""Null distributions of the registered statistic, built from the real run's cached predictions.

The relabelling null [OURS] keeps each date's scores as a set and reassigns them across names with
a donor map that persists while donor and receiver both stay scored. For draw ``b``:

1. a priority ``sigma_b`` is a permutation, drawn from ``default_rng([seed, RELABEL_STREAM, b])``, of the
   sorted ids of every entity with a finite real score at some decision;
2. the donor map (receiver -> donor) starts empty;
3. at each decision, the scored set ``S_d`` holds the names with a finite real score. First the entry of every
   receiver outside ``S_d`` is deleted: a receiver that leaves the scored set gives up its donor and comes back
   without one [OURS: the specification is silent; without this step two receivers can hold one donor after a
   return].
   Then every receiver of ``S_d`` without a donor, or whose donor is not in ``S_d``, takes, receivers in id
   order, the free donor of ``S_d`` of highest ``sigma_b`` priority ("free": held by no receiver of ``S_d``)
   [OURS: ordering receivers by ``sigma_b`` as well, as the specification reads, would make the first map the
   identity];
4. a receiver's null score is its donor's real score at ``d`` (expected returns and uncertainties follow the
   same map).

Each decision's map is a bijection of ``S_d`` onto itself, so the null scores are a permutation of the real
scores with the real NaN mask. A decision the real run skipped replays ``Prediction({})`` and leaves the map
unchanged [OURS].

``run_null`` reruns only construction and accounting: the null predictions replay through the real run's
``PreparedRun`` (``RunOptions(replay=..., prepared=real.prepared)``), as internal runs (no look-ahead test, no
ledger entry, no statistic, a fresh measure cache, nothing written). For a ``signal_link`` quantity there is no
rerun: the rank IC depends only on the scores and the real run's next-period returns. The null statistic is the
registered HAR t (``NULL_STATISTIC``); the raw estimate is stored beside it. See docs/BACKTEST.md (Nulls).

The random-text null (phase 1's ``random_text_lookups``) recomputes the predictions with the text
replaced by noise: draw ``b`` reads random unit vectors (the vector source's dimension) and random tokens drawn
from the unigram pool of the model's text sources at ``period.as_of`` (``unigram_pool``), seeded by
``(sheet.seed, b)``. Each draw has its own input variant (``random-text:<b>``) and a fresh measure cache, so it
never reads a real value, and books through the real run's ``PreparedRun``. Its draws cost about one text run
each; ``out_dir`` keeps a per-draw checkpoint (``nulls/random_text.jsonl``) and the ``random_text`` status phase.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import sys
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.stats import rankdata

from quant_lab.backtest.engine import RELABEL_STREAM, BacktestResult, RunOptions, run_backtest
from quant_lab.backtest.instruments import Disclosure
from quant_lab.backtest.jobs import PHASES, read_status, write_status
from quant_lab.backtest.models import InputServices, Prediction, build_model, model_code_version
from quant_lab.backtest.sheet import StrategySheet, sheet_hash
from quant_lab.errors import QuantLabError
from quant_lab.stats._common import json_safe, mc_se, monte_carlo_p

__all__ = [
    "NULL_CHECKPOINT_SCHEMA",
    "NULL_DRAW_SCHEMA",
    "NULL_START_METHOD",
    "NULL_STATISTIC",
    "RANDOM_TEXT_INPUTS",
    "RELABEL_MIN_SCORED",
    "NullDraw",
    "NullReport",
    "combined_null_p",
    "gross_returns",
    "needs_random_text",
    "random_text_inputs",
    "relabel_predictions",
    "relabel_step",
    "run_null",
]

NULL_STATISTIC = "t"
"""What a null draw compares [OURS]: the registered HAR t (studentised, closer to pivotal across null
runs of different volatility and turnover) rather than the raw estimate, which each draw also stores."""

RELABEL_MIN_SCORED = 2
"""A relabelling where every decision has fewer scored names than this is the identity: refused
(``[null_identity]``) [OURS]."""

NULL_START_METHOD = "fork" if sys.platform.startswith("linux") else "spawn"
"""The worker start method of ``run_null(workers > 1)`` [OURS]: fork on Linux only (macOS defaults to spawn, and
fork there is unsafe with threads); under spawn the worker payload, the ``PreparedRun`` included, is pickled once
per worker."""

NULL_CHECKPOINT_SCHEMA = "quant-lab/null-checkpoint/v1"
NULL_DRAW_SCHEMA = "quant-lab/null-draw/v1"
"""The schema of a checkpoint's draw line (after the ``NULL_CHECKPOINT_SCHEMA`` head)."""

RANDOM_TEXT_INPUTS = ("documents", "vectors")
"""A model whose ``ModelInfo.inputs`` include one of these reads text: its sheet gets the random-text leg."""

_TAIL = {"greater": "positive", "less": "negative", "two_sided": "abs"}
_TIMING_RULES = ("threshold", "score")


# --- the relabelling ------------------------------------------------------------------------------------------


def relabel_step(donors: Mapping[str, str], scored: frozenset, rank: Mapping[str, int]) -> dict[str, str]:
    """One decision of the donor map (receiver -> donor; see the module docstring): the entries of receivers
    outside ``scored`` are deleted, then every receiver of ``scored`` without a donor in ``scored`` takes, in id
    order, the free donor of ``scored`` of lowest ``rank`` (highest priority). Pure: ``donors`` is not
    changed."""
    kept = {r: d for r, d in donors.items() if r in scored}
    held = {d for d in kept.values() if d in scored}
    need = sorted(r for r in scored if kept.get(r) not in scored)
    if need:
        free = sorted((d for d in scored if d not in held), key=rank.__getitem__)
        for r, d in zip(need, free, strict=True):
            kept[r] = d
    return kept


def _finite(v: Any) -> bool:
    return v is not None and math.isfinite(float(v))


def _scored_names(predictions: Mapping[int, Prediction]) -> list[str]:
    return sorted({e for p in predictions.values() for e, v in p.scores.items() if _finite(v)})


def _priority(names: list[str], seed: int, draw: int) -> dict[str, int]:
    perm = np.random.default_rng([seed, RELABEL_STREAM, draw]).permutation(len(names))
    return {names[j]: i for i, j in enumerate(perm.tolist())}


def _skipped(res: BacktestResult) -> dict[int, str | None]:
    return {dl["decision"]: dl["skipped"] for dl in res.decision_lines}


def _donor_maps(
    predictions: Mapping[int, Prediction], skipped: Mapping[int, str | None], names: list[str], seed: int,
    draw: int,
):  # fmt: skip
    """Yield ``(decision, scored set, donor map)`` in decision order; a skipped decision yields ``None`` maps
    and leaves the map unchanged."""
    rank = _priority(names, seed, draw)
    donors: dict[str, str] = {}
    for d in sorted(predictions):
        if skipped.get(d):
            yield d, None, None
            continue
        scored = frozenset(e for e, v in predictions[d].scores.items() if _finite(v))
        donors = relabel_step(donors, scored, rank)
        yield d, scored, donors


def _apply(p: Prediction, scored: frozenset, donors: Mapping[str, str]) -> Prediction:
    def move(values: Mapping[str, float] | None) -> Mapping[str, float] | None:
        if values is None:
            return None
        out = {e: v for e, v in values.items() if e not in scored}
        for r in scored:
            dn = donors[r]
            if dn in values:
                out[r] = values[dn]
        return out

    scores = {e: (p.scores[donors[e]] if e in scored else v) for e, v in p.scores.items()}
    return Prediction(scores, move(p.expected_return), move(p.uncertainty), dict(p.meta))


def _relabel(predictions, skipped, names, seed: int, draw: int) -> dict[int, Prediction]:
    out: dict[int, Prediction] = {}
    for d, scored, donors in _donor_maps(predictions, skipped, names, seed, draw):
        out[d] = Prediction({}) if scored is None else _apply(predictions[d], scored, donors)
    return out


def relabel_predictions(real: BacktestResult, draw: int, seed: int) -> dict[int, Prediction]:
    """The relabelling null's predictions of draw ``draw`` (the module docstring's algorithm), keyed by decision
    index as ``real.predictions``: a replay for ``RunOptions(replay=...)``. A decision the real run skipped maps
    to ``Prediction({})``."""
    preds = real.predictions
    return _relabel(preds, _skipped(real), _scored_names(preds), int(seed), int(draw))


# --- gross returns and turnover -------------------------------------------------------------------------------


def gross_returns(res: BacktestResult) -> np.ndarray:
    """Per session of ``res.equity``: the attribution return plus that session's trading costs over the previous
    attribution equity [OURS: the net path's gross return, not a zero-cost rerun; sizing differs by
    the costs' path dependence]. Costs of a session without an equity row join the last row, as the equity frame
    places late entries."""
    eq = res.equity
    n = len(eq)
    if not n:
        return np.zeros(0)
    pos = {s: i for i, s in enumerate(eq["session"])}
    cost = np.zeros(n)
    for rec in res.intervals:
        for tr in rec.trades:
            cost[pos.get(tr.session, n - 1)] += tr.cost
    lv = eq["attribution"].to_numpy(dtype=float)
    initial = float(res.result_inputs["initial_equity"])
    prev = np.concatenate([[initial], lv[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        return eq["attribution_return"].to_numpy(dtype=float) + cost / prev


def _gross_view(res: BacktestResult) -> BacktestResult:
    eq = res.equity.copy()
    eq["attribution_return"] = gross_returns(res)
    return replace(res, equity=eq)


def _turnover(res: BacktestResult) -> float | None:
    """The mean one-way turnover per decision with a target: half of ``sum |target weight - held weight|``."""
    held = {dl["decision"]: dl["held"] for dl in res.decision_lines}
    t = []
    for d, tg in res.targets.items():
        h = held.get(d) or {}
        w = tg.weights
        t.append(0.5 * math.fsum(abs(w.get(e, 0.0) - h.get(e, 0.0)) for e in set(w) | set(h)))
    return float(np.mean(t)) if t else None


# --- the random text ------------------------------------------------------------------------------------------


def _model_info(sheet: StrategySheet):
    m = sheet.signal.model
    return build_model(m.name, m.version, m.params).info


def _model_params(sheet: StrategySheet) -> dict[str, Any]:
    """The model's parameters as validated (defaults filled), as a mapping."""
    m = sheet.signal.model
    p = build_model(m.name, m.version, m.params).params
    return p.model_dump() if hasattr(p, "model_dump") else dict(m.params)


def _named_sources(params: Mapping[str, Any], key: str) -> list[str]:
    """The sources the model's parameters name under ``key``, at the top level or in ``measure_params``."""
    out = []
    for where in (params, params.get("measure_params") or {}):
        v = where.get(key) if isinstance(where, Mapping) else None
        if isinstance(v, str) and v:
            out.append(v)
    return sorted(set(out))


def needs_random_text(sheet: StrategySheet) -> bool:
    """Whether the sheet gets the random-text leg: its model reads text (``ModelInfo.inputs`` include one of
    ``RANDOM_TEXT_INPUTS``) and ``evaluation.nulls.random_text`` is not ``off``."""
    if sheet.evaluation.nulls.random_text == "off":
        return False
    return any(i in RANDOM_TEXT_INPUTS for i in _model_info(sheet).inputs)


def _random_text_spec(
    sheet: StrategySheet, catalog
) -> tuple[int | None, dict[str, int] | None, tuple[str, ...]]:
    """The draws' vector dimension (the model's vector source's encoder, ``None`` without one), unigram pool (the
    model's text sources at ``period.as_of``, ``None`` without a token) and text sources. The sources are found
    under the parameter names ``text_source`` and ``vector_source`` (``_named_sources``): a model that reads text
    and names neither is refused (``[random_text_no_source]``: its leg would be void), a named vector source that
    is not one is ``[bad_model_params]``."""
    from quant_lab.pit.view import PointInTimeView
    from quant_lab.stats.random_null import unigram_pool

    params = _model_params(sheet)
    vector_sources = _named_sources(params, "vector_source")
    text_sources = _named_sources(params, "text_source")
    if not vector_sources and not text_sources:
        raise QuantLabError(
            "random_text_no_source", f"the model {sheet.signal.model.name!r} reads text but names no "
            "text_source or vector_source parameter: the random-text null cannot replace its text",
        )  # fmt: skip
    dims = set()
    for v in vector_sources:
        try:
            dims.add(int(catalog.get(v).encoder.dim))
        except (AttributeError, KeyError, TypeError, QuantLabError):
            raise QuantLabError(
                "bad_model_params", f"vector_source {v!r} is not a vector source of the catalog (no encoder)"
            ) from None
    if len(dims) > 1:
        raise QuantLabError(
            "bad_model_params", f"the model reads vector sources of different dimensions: {dims}"
        )
    pool = unigram_pool(PointInTimeView(catalog, sheet.period.as_of), text_sources) if text_sources else None
    return (dims.pop() if dims else None), pool, tuple(text_sources)


def _random_text_services(
    seed: int, draw: int, dim: int | None, pool: dict[str, int] | None, text_sources: tuple[str, ...] = ()
) -> InputServices:
    from quant_lab.stats.random_null import random_text_lookups

    vectors, tokens, _ = random_text_lookups(seed, draw, dim=dim, vocabulary=pool)
    if pool is None:  # a token measure would otherwise meet phase 1's generic "pass a vocabulary"

        def tokens(text, chunk_id=None):
            raise QuantLabError(
                "random_text_empty_pool", f"the text sources {list(text_sources)!r} hold no token at the sheet's "
                "as_of: the random-text null has no unigram pool to draw tokens from",
            )  # fmt: skip

    return InputServices(
        cache=None, variant=f"random-text:{draw}", vectors=lambda _view: vectors, tokens=tokens
    )


def random_text_inputs(sheet: StrategySheet, catalog, draw: int) -> InputServices:
    """The input services of random-text draw ``draw``: ``random_text_lookups(sheet.seed, draw, dim=<the
    model's vector source's dimension, None without one>, vocabulary=unigram_pool(<the view at period.as_of>,
    <the model's text sources>))``, under the variant ``random-text:<draw>``, with no cache (the run makes a
    fresh one). For ``RunOptions(inputs=...)``."""
    return _random_text_services(int(sheet.seed), int(draw), *_random_text_spec(sheet, catalog))


def combined_null_p(*reports: NullReport) -> float:
    """The null leg's p of the decision rule [OURS]: the largest p of the legs run (both must pass).
    A leg ``not_run`` (not applicable, or off in the sheet) is left out; a leg ``refused`` or
    ``not_enough_data``, or no leg run, gives NaN (the leg cannot pass)."""
    ps = []
    for r in reports:
        if r.status == "not_run":
            continue
        if r.status != "done" or not math.isfinite(r.p):
            return math.nan
        ps.append(float(r.p))
    return max(ps) if ps else math.nan


# --- reports --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NullDraw:
    """One null draw: its index, a label (``relabel:<b>``, or ``random-text:<b>``, the draw's input variant), the
    registered t (``NULL_STATISTIC``), the raw estimate, the gross t (``gross_returns``; ``None`` without a rerun or
    for ``signal_link``), the null run's turnover (likewise) and the number of decisions whose skip differs from
    the real run's. ``same_as_real``: the draw's predictions equal the real run's at every decision (a random-text
    draw that never reached the text). ``seconds`` (the draw's wall time) does not enter equality: draws are
    compared by what they computed."""

    draw: int
    label: str
    statistic: float
    estimate: float
    statistic_gross: float | None
    turnover: float | None
    skipped_differ: int
    same_as_real: bool = False
    seconds: float = field(default=0.0, compare=False)


@dataclass(frozen=True)
class NullReport:
    """A null leg. ``status`` is ``done``, ``not_run``, ``refused`` or ``not_enough_data`` (the observed
    statistic has no t). ``p`` is the empirical p of ``observed`` against the draws (Phipson and Smyth, the tail
    of the registered direction), ``mc_se`` its Monte Carlo SE; ``p_gross`` the same on gross returns.
    ``reruns`` says whether each draw reran construction and accounting."""

    kind: Literal["relabel", "time_shift", "random_text"]
    status: Literal["done", "not_run", "refused", "not_enough_data"]
    draws: int
    n_used: int
    n_nan: int
    observed: float
    observed_gross: float | None
    p: float
    p_gross: float | None
    mc_se: float
    tail: str
    real_turnover: float | None
    null_turnover_mean: float | None
    n_independent: int | None
    seconds: float
    workers: int
    reruns: bool
    disclosures: tuple[Disclosure, ...] = ()
    draws_detail: list[NullDraw] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in (
            "kind", "status", "draws", "n_used", "n_nan", "observed", "observed_gross", "p", "p_gross", "mc_se",
            "tail", "real_turnover", "null_turnover_mean", "n_independent", "seconds", "workers", "reruns")}  # fmt: skip
        d["statistic"] = NULL_STATISTIC
        d["disclosures"] = [
            {"code": x.code, "message": x.message, "count": x.count} for x in self.disclosures
        ]
        d["draws_detail"] = [asdict(x) for x in self.draws_detail]
        return json_safe(d)


# --- the draws ------------------------------------------------------------------------------------------------


@dataclass
class _Payload:
    """What every draw reads (sent once per worker)."""

    sheet: StrategySheet
    catalog: Any
    prepared: Any
    predictions: dict[int, Prediction]
    skipped: dict[int, str | None]
    names: list[str]
    seed: int
    quantity: str
    benchmark: BacktestResult | None
    ic: list | None  # the signal-link path's precomputed decisions
    kind: str = "relabel"
    text: tuple | None = None  # the random-text path's (dim, unigram pool, text sources)
    shared_cache: Any = None  # a test hook: the random-text draws use this cache (serial runs only)


_G: dict[str, Any] = {}


def _payload(
    sheet, catalog, real: BacktestResult, quantity: str, bench: BacktestResult | None, kind: str = "relabel",
    shared_cache=None, text_spec: tuple | None = None,
) -> _Payload:  # fmt: skip
    """The relabelling's signal-link path carries no ``PreparedRun`` (it never reruns), only the precomputed IC
    decisions; the random-text path carries the ``PreparedRun`` and the draws' text spec (computed once)."""
    if kind == "random_text":
        return _Payload(sheet, catalog, real.prepared, dict(real.predictions), _skipped(real), [], int(sheet.seed),
                        quantity, bench,
                        None, kind, text_spec or _random_text_spec(sheet, catalog), shared_cache)  # fmt: skip
    ic = quantity == "signal_link"
    return _Payload(sheet, catalog, None if ic else real.prepared, dict(real.predictions), _skipped(real),
                    _scored_names(real.predictions), int(sheet.seed), quantity, bench,
                    _ic_plan(real) if ic else None)  # fmt: skip


def _init(payload: _Payload) -> None:
    from threadpoolctl import threadpool_limits

    _G["payload"] = payload
    _G["limits"] = threadpool_limits(1)  # one BLAS thread per worker


def _t(sheet, res, series, bench) -> tuple[float, float]:
    from quant_lab.backtest.inference import registered_inference

    inf = registered_inference(sheet, res, series, benchmark=bench)
    return float(inf.t), float(inf.estimate)


def _stat(sheet, res, bench) -> tuple[float, float]:
    from quant_lab.backtest.inference import statistic_series

    return _t(sheet, res, statistic_series(sheet, res, benchmark=bench), bench)


def _ic_plan(real: BacktestResult) -> list:
    """Per decision, the names entering the rank IC and their next-period returns, as ``_ic_series`` selects them
    (a selection by name only: the null scores keep the real NaN mask); ``None`` for a decision without an IC."""
    from quant_lab.backtest.inference import _calendar, _windows

    w = _windows(real, _calendar(real, None))
    cols = {e: j for j, e in enumerate(w.names)}
    skipped = {d for d, s in _skipped(real).items() if s}
    plan: list = []
    last = len(real.decisions) - 1
    for k, d in enumerate(real.decisions):
        p = real.predictions.get(d.index)
        if k == last or d.index in skipped or p is None:
            plan.append(None)
            continue
        names, rets = [], []
        for e, v in p.scores.items():
            if not _finite(v):
                continue
            j = cols.get(e)
            if j is not None and (w.after[k, j] or w.partial[k, j]):
                continue
            r = w.returns[k, j] if j is not None else math.nan
            if not math.isfinite(r):
                continue
            names.append(e)
            rets.append(r)
        rb = rankdata(np.asarray(rets, dtype=float), method="average") if names else np.zeros(0)
        rb = rb - rb.mean() if names else rb
        plan.append((d.index, d.at, names, rb, float(rb @ rb)))
    return plan


def _avg_ranks(x: np.ndarray) -> np.ndarray:
    """``scipy.stats.rankdata(x, method="average")``, value for value (ranks are integers or halves: exact)."""
    n = x.size
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    new = np.empty(n, dtype=bool)
    new[:1] = True
    np.not_equal(xs[1:], xs[:-1], out=new[1:])
    group = np.cumsum(new) - 1
    edges = np.append(np.flatnonzero(new), n)
    out = np.empty(n)
    out[order] = (0.5 * (edges[:-1] + edges[1:] + 1))[group]
    return out


def _ic_stat(pl: _Payload, null_scores: Callable[[int, list[str]], np.ndarray]) -> tuple[float, float]:
    """The registered t and estimate of the rank IC series with ``null_scores(decision, names)`` in place of the
    real scores (the windows and the name selection are the real run's). The arithmetic is ``_spearman``'s, with
    the returns' centred ranks computed once."""
    from quant_lab.backtest.inference import IC_MIN_NAMES, StatisticSeries

    dates, values = [], []
    for item in pl.ic:
        if item is None:
            continue
        d, at, names, rb, rbb = item
        if len(names) < IC_MIN_NAMES:
            continue
        ra = _avg_ranks(null_scores(d, names))
        ra = ra - ra.mean()
        den = math.sqrt(float(ra @ ra) * rbb)
        if not den > 0.0:
            continue
        dates.append(at)
        values.append(float(ra @ rb) / den)
    series = StatisticSeries("signal_link", "decision", tuple(dates), np.asarray(values, dtype=float))
    return _t(pl.sheet, None, series, None)  # a multi-entity rank IC reads the series only


def _replayed_scores(predictions: Mapping[int, Prediction]) -> Callable[[int, list[str]], np.ndarray]:
    return lambda d, names: np.array([float(predictions[d].scores[e]) for e in names])


def _one_draw(pl: _Payload, b: int) -> NullDraw:
    t0 = time.perf_counter()
    x = _random_text_draw(pl, b) if pl.kind == "random_text" else _relabel_draw(pl, b)
    return replace(x, seconds=time.perf_counter() - t0)


def _relabel_draw(pl: _Payload, b: int) -> NullDraw:
    label = f"relabel:{b}"
    if pl.quantity == "signal_link":
        maps = {
            d: m for d, s, m in _donor_maps(pl.predictions, pl.skipped, pl.names, pl.seed, b) if s is not None
        }

        def null_scores(d: int, names: list[str]) -> np.ndarray:
            sc, m = pl.predictions[d].scores, maps[d]
            return np.array([float(sc[m[e]]) for e in names])

        t, est = _ic_stat(pl, null_scores)
        return NullDraw(b, label, t, est, None, None, 0)
    replay = _relabel(pl.predictions, pl.skipped, pl.names, pl.seed, b)
    return _rerun_draw(pl, b, label, replay)


def _rerun_draw(
    pl: _Payload, b: int, label: str, replay: Mapping[int, Prediction] | None, inputs: InputServices | None = None
) -> NullDraw:  # fmt: skip
    res = run_backtest(pl.sheet, pl.catalog, options=RunOptions(
        replay=replay, inputs=inputs, prepared=pl.prepared, lookahead=False, ledger=False, statistic=False))  # fmt: skip
    t, est = _stat(pl.sheet, res, pl.benchmark)
    tg = turnover = None
    if pl.quantity != "signal_link":
        tg, _ = _stat(pl.sheet, _gross_view(res), pl.benchmark)
        turnover = _turnover(res)
    null_skipped = _skipped(res)
    differ = sum(1 for d in set(null_skipped) | set(pl.skipped) if null_skipped.get(d) != pl.skipped.get(d))
    same = inputs is not None and _same_scores(res.predictions, pl.predictions)
    return NullDraw(b, label, t, est, tg, turnover, differ, same)


def _same_scores(a: Mapping[int, Prediction], b: Mapping[int, Prediction]) -> bool:
    """Whether two runs' scores are equal at every decision (NaN equal to NaN)."""
    if a.keys() != b.keys():
        return False
    for d, p in a.items():
        x, y = p.scores, b[d].scores
        if x.keys() != y.keys():
            return False
        for e, v in x.items():
            w = y[e]
            if not (v == w or (v is not None and w is not None and math.isnan(v) and math.isnan(w))):
                return False
    return True


def _random_text_draw(pl: _Payload, b: int) -> NullDraw:
    """Predictions recomputed on draw ``b``'s random text (its own variant; a fresh cache unless the test hook
    shares one), booked through the real run's ``PreparedRun``."""
    inputs = _random_text_services(pl.seed, b, *pl.text)
    if pl.shared_cache is not None:
        inputs = replace(inputs, cache=pl.shared_cache)
    return _rerun_draw(pl, b, inputs.variant, None, inputs)


def _worker_draw(b: int) -> NullDraw:
    return _one_draw(_G["payload"], b)


# --- the checkpoint -------------------------------------------------------------------------------------------


def _checkpoint_head(sheet, real: BacktestResult, kind: str) -> dict:
    m = sheet.signal.model
    code = json_safe(model_code_version(build_model(m.name, m.version, m.params)))
    return {"schema": NULL_CHECKPOINT_SCHEMA, "sheet_hash": sheet_hash(sheet), "kind": kind,
            "data_fingerprint": real.data_fingerprint, "statistic": NULL_STATISTIC,
            "model_code_version": code}  # fmt: skip


def _read_checkpoint(path: Path, head: dict) -> dict[int, NullDraw]:
    """The draws of a checkpoint whose head is ``head`` (``[bad_checkpoint]`` on another head or an unreadable
    one). A torn last line (no newline: a write cut by a kill) is cut off the file first, so the next line is
    appended on a line of its own; an unreadable draw line is skipped (that draw reruns)."""
    if not path.exists():
        return {}
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raw = raw[: raw.rfind(b"\n") + 1]
        path.write_bytes(raw)
    lines = raw.decode("utf-8", errors="replace").splitlines()
    if not lines:
        return {}
    try:
        first = json.loads(lines[0])
    except json.JSONDecodeError:
        raise QuantLabError(
            "bad_checkpoint", f"the checkpoint {path.name!r} has an unreadable head: remove it"
        ) from None
    if first != head:
        raise QuantLabError(
            "bad_checkpoint",
            f"the checkpoint {path.name!r} belongs to another sheet, data, model code or null: remove it",
        )
    out: dict[int, NullDraw] = {}
    for ln in lines[1:]:
        try:
            x = json.loads(ln)
        except json.JSONDecodeError:  # a line cut by a kill: that draw reruns
            continue
        x.pop("schema", None)
        for k in ("statistic", "estimate"):
            x[k] = math.nan if x[k] is None else x[k]
        out[int(x["draw"])] = NullDraw(**x)
    return out


def _write_checkpoint_line(path: Path, obj: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(json_safe(obj), sort_keys=True) + "\n")


# --- the runner -----------------------------------------------------------------------------------------------


def _quantity(sheet: StrategySheet) -> tuple[str, str]:
    from quant_lab.backtest.inference import NO_HYPOTHESIS

    h = sheet.hypothesis
    return (NO_HYPOTHESIS[0], NO_HYPOTHESIS[1]) if h is None else (h.quantity, h.direction)


def _empirical(values: list[float], observed: float, tail: str) -> tuple[float, int, int]:
    return monte_carlo_p(np.asarray(values, dtype=float), observed, tail)


def run_null(
    sheet: StrategySheet,
    catalog,
    real: BacktestResult,
    *,
    kind: str,
    draws: int,
    workers: int = 1,
    progress: Callable[[int, int], None] | None = None,
    checkpoint: Path | None = None,
    out_dir: Path | None = None,
    shared_cache=None,
) -> NullReport:
    """The ``kind`` null of ``real`` (a complete run of ``sheet`` on ``catalog``) with ``draws`` draws, seeded by
    their index. ``kind="relabel"`` (``sheet.seed``, ``RELABEL_STREAM``):

    - a strategy-return quantity (excess return, alpha, active return): one replay through ``real.prepared`` per
      draw; the gross statistic (``gross_returns``) beside the net one; the null runs' turnover;
    - ``signal_link``: no rerun, the rank IC of the null scores on the real next-period returns.

    ``kind="random_text"`` (the sheet's ``random_text_draws``, else ``draws``, is the caller's choice): one run per
    draw with ``random_text_inputs(sheet, catalog, b)`` (predictions recomputed, its own variant, a fresh cache)
    booked through ``real.prepared``; a strategy-return quantity also gets the gross statistic and the turnover.
    A sheet without the leg (``needs_random_text`` false) gives ``status="not_run"``, disclosed
    (``random_text_not_applicable``, or ``random_text_off``).

    ``workers > 1`` runs the draws in a process pool (``NULL_START_METHOD``, one BLAS thread per worker, the
    payload sent once per worker); the draws are ordered by index and do not depend on ``workers``.
    ``progress(done, total)`` is called as draws finish; ``checkpoint`` (a file) keeps one line per finished
    draw, and a rerun on the same sheet, data and null reuses them. ``out_dir`` (a run directory) puts the
    checkpoint at ``nulls/<kind>.jsonl`` unless ``checkpoint`` is given, and, for ``random_text``, writes the
    status (``running``, phase ``random_text``, done/total) as draws finish, then writes back the status found
    before (``completed``/``done`` when there was none); a draw that raises writes ``failed`` and re-raises. A
    random-text draw whose scores equal the real run's at every decision refuses the leg (``status="refused"``,
    disclosure ``null_identity``): the model does not read the text through the input services. ``shared_cache`` is a test hook: the
    random-text draws use that cache (serial only). Refused: ``[null_identity]`` (relabelling: one entity, or
    every decision with fewer than ``RELABEL_MIN_SCORED`` scored names), ``[random_text_no_source]`` (a text model
    naming no ``text_source`` or ``vector_source``), ``[not_yet_supported]`` (another
    kind), ``[bad_option]`` (a run of another sheet, a cut run, ``draws`` or ``workers`` below 1, a shared cache
    with ``workers > 1`` or with the relabelling)."""
    t0 = time.perf_counter()
    if kind not in ("relabel", "random_text"):
        raise QuantLabError(
            "not_yet_supported", f"the {kind!r} null is not supported yet (relabel and random_text only)"
        )
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 1:
        raise QuantLabError("bad_option", f"draws must be an integer of at least 1, got {draws!r}")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise QuantLabError("bad_option", f"workers must be an integer of at least 1, got {workers!r}")
    if shared_cache is not None and (kind != "random_text" or workers > 1):
        raise QuantLabError("bad_option", "shared_cache is a serial random-text test hook (workers=1)")
    if real.sheet_hash != sheet_hash(sheet):
        raise QuantLabError("bad_option", "the real run is of another sheet: pass the sheet it ran")
    if real.prepared is None or not real.prepared.complete or real.equity is None:
        raise QuantLabError(
            "bad_option", "the null needs a complete real run (not cut by stop_after or stop_at)"
        )
    quantity, direction = _quantity(sheet)
    tail = _TAIL[direction]
    strategy = quantity != "signal_link"
    text = kind == "random_text"
    reruns = strategy or text
    disclosures: list[Disclosure] = []
    sizes: list[int] = []
    if text:
        if not needs_random_text(sheet):
            off = sheet.evaluation.nulls.random_text == "off"
            code = "random_text_off" if off else "random_text_not_applicable"
            why = ("evaluation.nulls.random_text is off" if off
                   else "the model reads no text (documents or vectors)")  # fmt: skip
            return NullReport(kind, "not_run", draws, 0, 0, math.nan, None, math.nan, None, math.nan, tail, None,
                              None, None, time.perf_counter() - t0, 1, False,
                              (Disclosure(code, f"no random-text leg: {why}"),))  # fmt: skip
        text_spec = _random_text_spec(sheet, catalog)  # [random_text_no_source] before any work
    else:
        text_spec = None
        universe = {e for dl in real.decision_lines for e in dl["universe"]}
        if len(universe) <= 1:
            raise QuantLabError(
                "null_identity", "one entity: the relabelling null is the identity (use time_shift)"
            )
        sizes = [sum(1 for v in p.scores.values() if _finite(v)) for p in real.predictions.values()]
        if not sizes or max(sizes) < RELABEL_MIN_SCORED:
            raise QuantLabError(
                "null_identity",
                f"every decision has fewer than {RELABEL_MIN_SCORED} scored names: the relabelling is the identity",
            )
    bench = None
    if quantity in ("alpha", "active_return"):
        from quant_lab.backtest.inference import benchmark_run

        bench = real.benchmark if real.benchmark is not None else benchmark_run(sheet, catalog, real=real)
    # the observed statistic: the registered t of the real run
    from quant_lab.backtest.inference import statistic_series

    series = real.statistic if real.statistic is not None else statistic_series(sheet, real, benchmark=bench)
    observed, _ = _t(sheet, real, series, bench)
    observed_gross = _stat(sheet, _gross_view(real), bench)[0] if strategy else None
    real_turnover = _turnover(real) if strategy else None
    if not text and sheet.portfolio.rule in _TIMING_RULES:
        disclosures.append(Disclosure("timing_not_tested", f"the {sheet.portfolio.rule!r} rule also times the "
                                      "market: the relabelling null holds each date's scores fixed as a set, so "
                                      "it tests the cross-sectional assignment, not the timing"))  # fmt: skip
    degenerate = sum(1 for n in sizes if n < RELABEL_MIN_SCORED)
    if degenerate:
        disclosures.append(Disclosure("relabel_identity_decisions", f"{degenerate} decision(s) with fewer than "
                                      f"{RELABEL_MIN_SCORED} scored names: the relabelling is the identity there",
                                      degenerate))  # fmt: skip
    if strategy:
        disclosures.append(Disclosure("null_gross_from_net", "the null's gross statistic adds each session's costs "
                                      "back to the net run's return; it is not a zero-cost rerun (sizing on the "
                                      "net path)"))  # fmt: skip

    def report(status: str, detail: list[NullDraw], used_workers: int) -> NullReport:
        stats = [d.statistic for d in detail]
        p, n_used, n_nan = _empirical(stats, observed, tail) if detail else (math.nan, 0, 0)
        p_gross = None
        if strategy and detail:
            p_gross = _empirical([d.statistic_gross for d in detail], observed_gross, tail)[0]
        skips = sum(1 for d in detail if d.skipped_differ)
        disc = list(disclosures)
        if skips:
            disc.append(Disclosure("null_skips_differ", f"{skips} null draw(s) skipped other decisions than the "
                                   "real run (equity depleted on another path)", skips))  # fmt: skip
        if n_nan:
            disc.append(
                Disclosure("null_draws_nan", f"{n_nan} null draw(s) gave no t: left out of the p", n_nan)
            )
        turns = [d.turnover for d in detail if d.turnover is not None]
        return NullReport(
            kind, status, draws, n_used, n_nan, observed, observed_gross, p, p_gross, mc_se(p, n_used), tail,
            real_turnover, float(np.mean(turns)) if turns else None, None, time.perf_counter() - t0, used_workers,
            reruns, tuple(disc), detail,
        )  # fmt: skip

    if math.isnan(observed):
        return report("not_enough_data", [], 1)
    payload = _payload(sheet, catalog, real, quantity, bench, kind, shared_cache, text_spec)
    if out_dir is not None and checkpoint is None:
        checkpoint = Path(out_dir) / "nulls" / f"{kind}.jsonl"
    done: dict[int, NullDraw] = {}
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        head = _checkpoint_head(sheet, real, kind)
        done = {b: x for b, x in _read_checkpoint(checkpoint, head).items() if b < draws}
        if not checkpoint.exists() or not checkpoint.read_text(encoding="utf-8").strip():
            _write_checkpoint_line(checkpoint, head)
    todo = [b for b in range(draws) if b not in done]
    status_phase = kind if out_dir is not None and kind in PHASES else None
    before = None
    if status_phase is not None:
        try:
            before = read_status(out_dir)
        except QuantLabError:  # no status yet (or not one of ours): "completed"/"done" when the leg ends
            before = None

    def status() -> None:
        if status_phase is not None:
            write_status(out_dir, "running", status_phase, len(done), draws)

    def finished(x: NullDraw) -> None:
        done[x.draw] = x
        if checkpoint is not None:
            _write_checkpoint_line(checkpoint, {"schema": NULL_DRAW_SCHEMA, **asdict(x)})
        status()
        if progress is not None:
            progress(len(done), draws)
        if x.same_as_real:
            raise _SameAsReal(x.draw)

    def restore() -> None:
        if status_phase is None:
            return
        if before is None:
            write_status(out_dir, "completed", "done", draws, draws)
        else:
            write_status(
                out_dir, before["state"], before["phase"], before["done"], before["total"], before["error"]
            )

    used = min(workers, max(len(todo), 1))
    try:
        status()
        for x in [done[b] for b in sorted(done)]:  # a resumed draw equal to the real run refuses as well
            if x.same_as_real:
                raise _SameAsReal(x.draw)
        if used <= 1:
            for b in todo:
                finished(_one_draw(payload, b))
        else:
            ctx = mp.get_context(NULL_START_METHOD)
            with ProcessPoolExecutor(used, mp_context=ctx, initializer=_init, initargs=(payload,)) as ex:
                try:
                    for x in ex.map(_worker_draw, todo, chunksize=max(1, len(todo) // (8 * used))):
                        finished(x)
                except _SameAsReal:
                    ex.shutdown(cancel_futures=True)
                    raise
    except _SameAsReal as same:
        restore()
        disclosures.append(Disclosure("null_identity", f"random-text draw {same.draw} gave the real run's "
                                      "predictions at every decision: the model does not read the text through "
                                      "the input services, so the leg tests nothing (refused)"))  # fmt: skip
        out = report("refused", [done[b] for b in sorted(done)], used)
        return replace(out, p=math.nan, mc_se=math.nan, p_gross=None if out.p_gross is None else math.nan)
    except BaseException as e:
        if status_phase is not None:
            write_status(out_dir, "failed", status_phase, len(done), draws, error=f"{type(e).__name__}: {e}")
        raise
    restore()
    if text:
        disclosures.append(Disclosure("random_text_draws_differ", "every random-text draw's predictions differ "
                                      "from the real run's at some decision (checked per draw)"))  # fmt: skip
    return report("done", [done[b] for b in range(draws)], used)


class _SameAsReal(Exception):
    """A random-text draw whose predictions equal the real run's: the leg is refused."""

    def __init__(self, draw: int) -> None:
        super().__init__(draw)
        self.draw = draw
