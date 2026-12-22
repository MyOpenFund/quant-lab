"""Null distributions of the registered statistic, built from the real run's cached predictions.

The relabelling null [OURS] keeps each date's scores as a set and reassigns them across names with a map drawn
once per draw and applied afresh at each decision (stateless). The generator of draw ``b`` is
``default_rng([seed, RELABEL_STREAM, b])`` over the sorted ids of every entity with a finite real score at some
decision; at each decision the scored set ``S_d`` holds the names with a finite real score, and a receiver's null
score is its donor's real score at ``d`` (expected returns and uncertainties follow the same map). Two maps
(``RELABEL_MAP``):

- ``permutation`` (the default): a global permutation ``pi_b`` and a second priority ``rho_b`` (the generator's
  first and second permutations). A scored receiver ``r`` takes ``pi_b(r)`` when it is scored; the remaining
  receivers, in id order, take the remaining scored donors in ``rho_b`` order. Where every name is scored the
  map is the uniform permutation ``pi_b``;
- ``circular``: ``pi_b`` read as a circular order; a scored receiver's donor is the next scored name after it
  (the last one's is the first). A single cycle through ``S_d``: no name is its own donor, so, like any
  derangement, the null's mean leans against the observed value (about ``-1 / (|S_d| - 1)`` of it).

Each decision's map is a bijection of ``S_d`` onto itself, so the null scores are a permutation of the real
scores with the real NaN mask. A decision the real run skipped replays ``Prediction({})``.

[OURS: the specification's stateful map (a free donor of highest priority for each receiver without one) drifts
toward the identity: a name that enters or returns is both the receiver without a donor and the free donor, so
it becomes its own donor, and self-donor pairs outlive the others and accumulate; the null then shares the real
run's assignment in part, which made it conservative and cost power.]

``run_null`` reruns only construction and accounting: the null predictions replay through the real run's
``PreparedRun`` (``RunOptions(replay=..., prepared=real.prepared)``), as internal runs (no look-ahead test, no
ledger entry, no statistic, a fresh measure cache, nothing written). For a ``signal_link`` quantity there is no
rerun: the rank IC depends only on the scores and the real run's next-period returns. The null statistic is the
registered HAR t (``NULL_STATISTIC``); the raw estimate is stored beside it. See docs/BACKTEST.md (Nulls).
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import sys
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.stats import rankdata

from quant_lab.backtest.engine import RELABEL_STREAM, BacktestResult, RunOptions, run_backtest
from quant_lab.backtest.instruments import Disclosure
from quant_lab.backtest.models import Prediction
from quant_lab.backtest.sheet import StrategySheet, sheet_hash
from quant_lab.errors import QuantLabError
from quant_lab.stats._common import json_safe, mc_se, monte_carlo_p

__all__ = [
    "NULL_CHECKPOINT_SCHEMA",
    "NULL_LEVEL",
    "NULL_START_METHOD",
    "NULL_STATISTIC",
    "RELABEL_MAP",
    "RELABEL_MIN_SCORED",
    "NullDraw",
    "NullReport",
    "gross_returns",
    "null_p_floor",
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

RELABEL_MAP = "permutation"
"""The relabelling map [OURS] (see the module docstring): ``permutation`` (a global permutation, patched where its
image is unscored) or ``circular`` (the next scored name in a circular order, a derangement)."""

NULL_LEVEL = 0.05
"""The level the null leg is read at (the decision rule's null p < 0.05): ``null_p_floor_above_level`` is
disclosed when the null cannot reach below it."""


def null_p_floor(n_names: int, draws: int, mode: str | None = None) -> float:
    """The smallest p a relabelling null can give [OURS]: ``1 / (1 + min(draws, K))`` with ``K`` the distinct maps
    on ``n`` scored names, ``n!`` permutations (``permutation``) or ``(n - 1)!`` circular orders (``circular``):
    at most ``K`` distinct null values to exceed. ``mode`` defaults to ``RELABEL_MAP``."""
    m = n_names if (mode or RELABEL_MAP) == "permutation" else n_names - 1
    k = math.factorial(m) if 0 <= m <= 20 else math.inf
    return 1.0 / (1.0 + min(draws, k))


_TAIL = {"greater": "positive", "less": "negative", "two_sided": "abs"}
_TIMING_RULES = ("threshold", "score")


# --- the relabelling ------------------------------------------------------------------------------------------


def relabel_step(
    scored: frozenset, rank: Mapping[str, int], image: Mapping[str, str] | None = None
) -> dict[str, str]:
    """One decision's donor map (receiver -> donor; see the module docstring). With ``image`` (the draw's global
    permutation, receiver -> donor), the ``permutation`` map: a receiver keeps its image when it is scored, the
    others, in id order, take the remaining scored names in ``rank`` order (the second priority). Without, the
    ``circular`` map: the names of ``scored`` in ``rank`` order, each taking the next one's score."""
    if image is None:
        order = sorted(scored, key=rank.__getitem__)
        m = len(order)
        return {order[i]: order[(i + 1) % m] for i in range(m)}
    out = {r: image[r] for r in scored if image[r] in scored}
    used = set(out.values())
    rest = sorted(r for r in scored if r not in out)
    free = sorted((d for d in scored if d not in used), key=rank.__getitem__)
    out.update(zip(rest, free, strict=True))
    return out


def _finite(v: Any) -> bool:
    return v is not None and math.isfinite(float(v))


def _scored_names(predictions: Mapping[int, Prediction]) -> list[str]:
    return sorted({e for p in predictions.values() for e, v in p.scores.items() if _finite(v)})


def _orders(n: int, seed: int, draw: int) -> tuple[np.ndarray, np.ndarray]:
    """The draw's global permutation (index ``i`` -> ``perm[i]``; read as a circular order by ``circular``) and
    its second priority (indices by priority)."""
    rng = np.random.default_rng([seed, RELABEL_STREAM, draw])
    return rng.permutation(n), rng.permutation(n)


def _skipped(res: BacktestResult) -> dict[int, str | None]:
    return {dl["decision"]: dl["skipped"] for dl in res.decision_lines}


def _donor_maps(
    predictions: Mapping[int, Prediction], skipped: Mapping[int, str | None], names: list[str], seed: int,
    draw: int, mode: str | None = None,
):  # fmt: skip
    """Yield ``(decision, scored set, donor map)`` in decision order; a skipped decision yields ``None``.
    ``mode`` is the map (default ``RELABEL_MAP``)."""
    perm, prio = _orders(len(names), seed, draw)
    if (mode or RELABEL_MAP) == "circular":
        rank, image = {names[j]: i for i, j in enumerate(perm.tolist())}, None
    else:
        rank = {names[j]: i for i, j in enumerate(prio.tolist())}
        image = {names[i]: names[j] for i, j in enumerate(perm.tolist())}
    for d in sorted(predictions):
        if skipped.get(d):
            yield d, None, None
            continue
        scored = frozenset(e for e, v in predictions[d].scores.items() if _finite(v))
        yield d, scored, relabel_step(scored, rank, image)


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


def _relabel(
    predictions, skipped, names, seed: int, draw: int, mode: str | None = None
) -> dict[int, Prediction]:
    out: dict[int, Prediction] = {}
    for d, scored, donors in _donor_maps(predictions, skipped, names, seed, draw, mode):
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


# --- reports --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NullDraw:
    """One null draw: its index, a label (``relabel:<b>``), the registered t (``NULL_STATISTIC``), the raw
    estimate, the gross t (``gross_returns``; ``None`` without a rerun), the null run's turnover (``None`` without a
    rerun) and the number of decisions whose skip differs from the real run's."""

    draw: int
    label: str
    statistic: float
    estimate: float
    statistic_gross: float | None
    turnover: float | None
    skipped_differ: int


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
    ic_arrays: tuple | None = None  # the signal-link path's score matrix, scored masks and skip flags
    ic_index: dict | None = None  # row -> (instant, name indices, centred return ranks, their square sum)
    relabel_map: str = (
        "permutation"  # RELABEL_MAP when the payload was built (a spawned worker reads no global)
    )


_G: dict[str, Any] = {}


def _payload(sheet, catalog, real: BacktestResult, quantity: str, bench: BacktestResult | None) -> _Payload:
    """The signal-link path carries no ``PreparedRun`` (it never reruns), only the precomputed IC decisions."""
    from quant_lab.backtest.inference import IC_MIN_NAMES

    ic = quantity == "signal_link"
    plan = arrays = index = None
    if ic:
        plan = _ic_plan(real)
        S, mask, skip, row, col = _ic_arrays(real)
        arrays = (S, mask, skip)
        index = {row[it[0]]: (it[1], np.array([col[e] for e in it[2]], dtype=np.intp), it[3], it[4])
                 for it in plan if it is not None and len(it[2]) >= IC_MIN_NAMES}  # fmt: skip
    return _Payload(sheet, catalog, None if ic else real.prepared, dict(real.predictions), _skipped(real),
                    _scored_names(real.predictions), int(sheet.seed), quantity, bench, plan, arrays,
                    index, RELABEL_MAP)  # fmt: skip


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


def _ic_arrays(real: BacktestResult) -> tuple:
    """The real scores as a matrix (decisions in order x the sorted scored names, NaN where absent), the scored
    masks, the skip flags and each decision's row."""
    names = _scored_names(real.predictions)
    col = {e: j for j, e in enumerate(names)}
    order = sorted(real.predictions)
    S = np.full((len(order), len(names)), np.nan)
    for k, d in enumerate(order):
        for e, v in real.predictions[d].scores.items():
            if _finite(v):
                S[k, col[e]] = float(v)
    skipped = _skipped(real)
    skip = np.array([bool(skipped.get(d)) for d in order], dtype=bool)
    return S, np.isfinite(S), skip, {d: k for k, d in enumerate(order)}, col


def _donor_arrays(
    mask: np.ndarray, skip: np.ndarray, perms: np.ndarray, prios: np.ndarray, mode: str | None = None
):
    """``_donor_maps`` on name indices for several draws at once (rows of ``perms`` and ``prios``: the draws'
    ``_orders``; names sorted, so index order is id order): yields ``(row, donor)`` per decision not skipped,
    ``donor[b, r]`` the donor of scored receiver ``r`` in draw ``b`` (-1 for an unscored name)."""
    B, n = perms.shape
    rows = np.arange(B)[:, None]
    circular = (mode or RELABEL_MAP) == "circular"
    if circular:
        pos = np.empty_like(perms)
        np.put_along_axis(pos, perms, np.broadcast_to(np.arange(n), (B, n)), axis=1)
    for k in range(mask.shape[0]):
        if skip[k]:
            continue
        m = mask[k]
        donor = np.full((B, n), -1, dtype=np.intp)
        if circular:
            cols = np.flatnonzero(m)
            if cols.size:
                ordered = cols[
                    np.argsort(pos[:, cols], axis=1)
                ]  # the scored names in circular order, per draw
                donor[rows, ordered] = np.roll(ordered, -1, axis=1)
            yield k, donor
            continue
        ok = m[None, :] & m[perms]  # a scored receiver whose image is scored keeps it
        donor[ok] = perms[ok]
        need = m[None, :] & ~ok
        if need.any():
            used = np.zeros((B, n), dtype=bool)
            ob, orr = np.nonzero(ok)
            used[ob, perms[ob, orr]] = True
            free = np.take_along_axis(m[None, :] & ~used, prios, axis=1)  # free, in priority order
            first = np.take_along_axis(prios, np.argsort(~free, axis=1, kind="stable"), axis=1)
            nb, nr = np.nonzero(need)
            donor[nb, nr] = first[nb, (np.cumsum(need, axis=1) - 1)[nb, nr]]
        yield k, donor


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


def _avg_ranks_rows(x: np.ndarray) -> np.ndarray:
    """``_avg_ranks`` of each row (a row with ties takes ``_avg_ranks`` itself)."""
    B, m = x.shape
    order = np.argsort(x, axis=1, kind="mergesort")
    xs = np.take_along_axis(x, order, axis=1)
    out = np.empty((B, m))
    np.put_along_axis(out, order, np.broadcast_to(np.arange(1.0, m + 1.0), (B, m)), axis=1)
    for b in np.flatnonzero((xs[:, 1:] == xs[:, :-1]).any(axis=1)):
        out[b] = _avg_ranks(x[b])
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


def _ic_draws(pl: _Payload, bs: list[int]) -> list[tuple[float, float]]:
    """The signal-link draws ``bs`` on arrays: ``_donor_arrays`` (``relabel_step``'s map on name indices, all
    draws at once) and ``_ic_stat``'s arithmetic, without building predictions."""
    from quant_lab.backtest.inference import StatisticSeries

    S, mask, skip = pl.ic_arrays
    n = len(pl.names)
    orders = [_orders(n, pl.seed, b) for b in bs]
    perms = np.array([o[0] for o in orders], dtype=np.intp).reshape(len(bs), n)
    prios = np.array([o[1] for o in orders], dtype=np.intp).reshape(len(bs), n)
    idx = pl.ic_index
    vals: dict[int, np.ndarray] = {}
    for k, donor in _donor_arrays(mask, skip, perms, prios, pl.relabel_map):
        item = idx.get(k)
        if item is None:
            continue
        _at, e_idx, rb, rbb = item
        ra = _avg_ranks_rows(S[k][donor[:, e_idx]])
        ra -= ra.mean(axis=1, keepdims=True)
        den = np.sqrt(np.einsum("ij,ij->i", ra, ra) * rbb)
        with np.errstate(divide="ignore", invalid="ignore"):
            vals[k] = np.where(den > 0.0, np.einsum("ij,j->i", ra, rb) / den, np.nan)  # per row: no BLAS
    keys = sorted(vals)
    out = []
    for j in range(len(bs)):
        v = np.array([vals[k][j] for k in keys])
        ok = np.isfinite(v)
        dates = tuple(idx[k][0] for k, f in zip(keys, ok, strict=True) if f)
        out.append(_t(pl.sheet, None, StatisticSeries("signal_link", "decision", dates, v[ok]), None))
    return out


def _replayed_scores(predictions: Mapping[int, Prediction]) -> Callable[[int, list[str]], np.ndarray]:
    return lambda d, names: np.array([float(predictions[d].scores[e]) for e in names])


def _one_draw(pl: _Payload, b: int) -> NullDraw:
    label = f"relabel:{b}"
    if pl.quantity == "signal_link":
        ((t, est),) = _ic_draws(pl, [b])
        return NullDraw(b, label, t, est, None, None, 0)
    replay = _relabel(pl.predictions, pl.skipped, pl.names, pl.seed, b, pl.relabel_map)
    return _rerun_draw(pl, b, label, replay)


def _rerun_draw(pl: _Payload, b: int, label: str, replay: Mapping[int, Prediction]) -> NullDraw:
    res = run_backtest(pl.sheet, pl.catalog, options=RunOptions(
        replay=replay, prepared=pl.prepared, lookahead=False, ledger=False, statistic=False))  # fmt: skip
    t, est = _stat(pl.sheet, res, pl.benchmark)
    tg, _ = _stat(pl.sheet, _gross_view(res), pl.benchmark)
    null_skipped = _skipped(res)
    differ = sum(1 for d in set(null_skipped) | set(pl.skipped) if null_skipped.get(d) != pl.skipped.get(d))
    return NullDraw(b, label, t, est, tg, _turnover(res), differ)


IC_BATCH = 50
"""Signal-link draws computed together (a speed setting: a draw's value does not depend on its batch)."""


def _draw_chunk(pl: _Payload, bs: list[int]) -> list[NullDraw]:
    if pl.quantity == "signal_link":
        return [NullDraw(b, f"relabel:{b}", t, est, None, None, 0) for b, (t, est) in zip(bs, _ic_draws(pl, bs),
                                                                                             strict=True)]  # fmt: skip
    return [_one_draw(pl, b) for b in bs]


def _worker_chunk(bs: list[int]) -> list[NullDraw]:
    return _draw_chunk(_G["payload"], bs)


# --- the checkpoint -------------------------------------------------------------------------------------------


def _checkpoint_head(sheet, real: BacktestResult, kind: str, observed: float) -> dict:
    """The header binding a checkpoint: the sheet, the data, the real predictions (``search.replay_hash``), the
    null, its statistic and the observed value, as JSON reads them back."""
    from quant_lab.backtest.search import replay_hash

    head = {"schema": NULL_CHECKPOINT_SCHEMA, "sheet_hash": sheet_hash(sheet), "kind": kind,
            "data_fingerprint": real.data_fingerprint, "predictions_sha256": replay_hash(real.predictions),
            "statistic": NULL_STATISTIC, "map": RELABEL_MAP, "observed": observed}  # fmt: skip
    return json.loads(json.dumps(json_safe(head), sort_keys=True))


_DRAW_KEYS = frozenset(f.name for f in fields(NullDraw))


def _bad_checkpoint(path: Path, why: str) -> QuantLabError:
    return QuantLabError("bad_checkpoint", f"the checkpoint {path.name!r} {why}: remove it")


def _read_checkpoint(path: Path, head: dict, kind: str) -> dict[int, NullDraw]:
    """The draws a checkpoint holds. Refused (``[bad_checkpoint]``): a header that is cut, or of another sheet,
    data, real run or null; a draw line with missing or extra keys, or whose label is not its draw's. A last line
    cut by a kill (not JSON) is dropped: that draw reruns."""
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return {}
    try:
        got = json.loads(lines[0])
    except json.JSONDecodeError:
        raise _bad_checkpoint(path, "has a cut header") from None
    if got != head:
        raise _bad_checkpoint(path, "belongs to another sheet, data, real run or null")
    out: dict[int, NullDraw] = {}
    for n, ln in enumerate(lines[1:], start=2):
        if not ln.strip():
            continue
        try:
            x = json.loads(ln)
        except json.JSONDecodeError:  # a line cut by a kill: that draw reruns
            continue
        if not isinstance(x, dict) or set(x) != _DRAW_KEYS:
            raise _bad_checkpoint(path, f"line {n} is not a null draw")
        if x["label"] != f"{kind}:{x['draw']}":
            raise _bad_checkpoint(path, f"line {n} labels draw {x['draw']} {x['label']!r}")
        for k in ("statistic", "estimate"):
            x[k] = math.nan if x[k] is None else x[k]
        out[int(x["draw"])] = NullDraw(**x)
    return out


def _write_checkpoint_line(path: Path, obj: dict) -> None:
    """Append one line; a file not ending with a newline (a line cut by a kill) gets one first."""
    with path.open("a+b") as f:
        f.seek(0, 2)
        if f.tell():
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                f.write(b"\n")
        f.write((json.dumps(json_safe(obj), sort_keys=True) + "\n").encode("utf-8"))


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
) -> NullReport:
    """The ``kind`` null of ``real`` (a complete run of ``sheet`` on ``catalog``) with ``draws`` draws, seeded by
    their index (``sheet.seed``, ``RELABEL_STREAM``). ``kind="relabel"``:

    - a strategy-return quantity (excess return, alpha, active return): one replay through ``real.prepared`` per
      draw; the gross statistic (``gross_returns``) beside the net one; the null runs' turnover;
    - ``signal_link``: no rerun, the rank IC of the null scores on the real next-period returns.

    ``workers > 1`` runs the draws in a process pool (``NULL_START_METHOD``, one BLAS thread per worker, the
    payload sent once per worker); the draws are ordered by index and do not depend on ``workers``.
    ``progress(done, total)`` is called as draws finish; ``checkpoint`` (a file) keeps one line per finished
    draw, and a rerun on the same sheet, data and null reuses them. Refused: ``[null_identity]`` (one entity, or
    every decision with fewer than ``RELABEL_MIN_SCORED`` scored names), ``[not_yet_supported]`` (another
    kind), ``[bad_option]`` (a run of another sheet, a cut run, ``draws`` or ``workers`` below 1)."""
    t0 = time.perf_counter()
    if kind != "relabel":
        raise QuantLabError("not_yet_supported", f"the {kind!r} null is not supported yet (relabel only)")
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 1:
        raise QuantLabError("bad_option", f"draws must be an integer of at least 1, got {draws!r}")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise QuantLabError("bad_option", f"workers must be an integer of at least 1, got {workers!r}")
    if real.sheet_hash != sheet_hash(sheet):
        raise QuantLabError("bad_option", "the real run is of another sheet: pass the sheet it ran")
    if real.prepared is None or not real.prepared.complete or real.equity is None:
        raise QuantLabError(
            "bad_option", "the null needs a complete real run (not cut by stop_after or stop_at)"
        )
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
    quantity, direction = _quantity(sheet)
    tail = _TAIL[direction]
    reruns = quantity != "signal_link"
    bench = None
    if quantity in ("alpha", "active_return"):
        from quant_lab.backtest.inference import benchmark_run

        bench = real.benchmark if real.benchmark is not None else benchmark_run(sheet, catalog, real=real)
    # the observed statistic: the registered t of the real run
    from quant_lab.backtest.inference import statistic_series

    series = real.statistic if real.statistic is not None else statistic_series(sheet, real, benchmark=bench)
    observed, _ = _t(sheet, real, series, bench)
    observed_gross = _stat(sheet, _gross_view(real), bench)[0] if reruns else None
    real_turnover = _turnover(real) if reruns else None
    disclosures: list[Disclosure] = []
    if sheet.portfolio.rule in _TIMING_RULES:
        disclosures.append(Disclosure("timing_not_tested", f"the {sheet.portfolio.rule!r} rule also times the "
                                      "market: the relabelling null holds each date's scores fixed as a set, so "
                                      "it tests the cross-sectional assignment, not the timing"))  # fmt: skip
    degenerate = sum(1 for n in sizes if n < RELABEL_MIN_SCORED)
    if degenerate:
        disclosures.append(Disclosure("relabel_identity_decisions", f"{degenerate} decision(s) with fewer than "
                                      f"{RELABEL_MIN_SCORED} scored names: the relabelling is the identity there",
                                      degenerate))  # fmt: skip
    floor = null_p_floor(len(_scored_names(real.predictions)), draws)
    if floor >= NULL_LEVEL:
        disclosures.append(Disclosure("null_p_floor_above_level", f"the smallest p this null can give is {floor:.3g} "
                                      f"(at most {draws} draws over the distinct maps of the scored names), not "
                                      f"below {NULL_LEVEL}: it cannot reject"))  # fmt: skip
    if reruns:
        disclosures.append(Disclosure("null_gross_from_net", "the null's gross statistic adds each session's costs "
                                      "back to the net run's return; it is not a zero-cost rerun (sizing on the "
                                      "net path)"))  # fmt: skip

    def report(status: str, detail: list[NullDraw], used_workers: int) -> NullReport:
        stats = [d.statistic for d in detail]
        p, n_used, n_nan = _empirical(stats, observed, tail) if detail else (math.nan, 0, 0)
        p_gross = None
        if reruns and detail:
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
            "relabel", status, draws, n_used, n_nan, observed, observed_gross, p, p_gross, mc_se(p, n_used), tail,
            real_turnover, float(np.mean(turns)) if turns else None, None, time.perf_counter() - t0, used_workers,
            reruns, tuple(disc), detail,
        )  # fmt: skip

    if math.isnan(observed):
        return report("not_enough_data", [], 1)
    payload = _payload(sheet, catalog, real, quantity, bench)
    done: dict[int, NullDraw] = {}
    head = None
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        head = _checkpoint_head(sheet, real, kind, observed)
        done = {b: x for b, x in _read_checkpoint(checkpoint, head, kind).items() if b < draws}
        if not checkpoint.exists() or not checkpoint.read_text(encoding="utf-8").strip():
            _write_checkpoint_line(checkpoint, head)
    todo = [b for b in range(draws) if b not in done]

    def finished(x: NullDraw) -> None:
        done[x.draw] = x
        if checkpoint is not None:
            _write_checkpoint_line(checkpoint, asdict(x))
        if progress is not None:
            progress(len(done), draws)

    size = IC_BATCH if quantity == "signal_link" else 1
    chunks = [todo[i : i + size] for i in range(0, len(todo), size)]
    used = min(workers, max(len(chunks), 1))
    if used <= 1:
        for c in chunks:
            for x in _draw_chunk(payload, c):
                finished(x)
    else:
        ctx = mp.get_context(NULL_START_METHOD)
        with ProcessPoolExecutor(used, mp_context=ctx, initializer=_init, initargs=(payload,)) as ex:
            for xs in ex.map(_worker_chunk, chunks, chunksize=max(1, len(chunks) // (8 * used))):
                for x in xs:
                    finished(x)
    return report("done", [done[b] for b in range(draws)], used)
