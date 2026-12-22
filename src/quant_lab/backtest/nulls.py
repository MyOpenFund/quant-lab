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
registered HAR t (``NULL_STATISTIC``); the raw estimate is stored beside it.

The time-shift null circularly shifts each name's score path by an offset ``o`` (in decisions) and keeps the
returns: the null score of entity ``e`` at decision ``d`` is its real score at decision ``(d - o) mod T_d``, kept
for the names of ``d``'s universe (a name absent at the source decision gets NaN). ``T_d`` counts the decisions
of the scored span, from the first decision with a finite score to the last [OURS: a warm-up before the first
score keeps its real, empty predictions, so it is not moved into the middle of the path]. Every offset in
``[g, T_d - g]`` is a draw, ``g`` the gap in decisions (``shift_gap``); fewer than ``TIME_SHIFT_MIN_INDEPENDENT``
independent shifts (``T_d // g``) give ``not_enough_data``. ``signal_link`` needs no rerun, on one entity (the
Amihud-Hurvich t of the shifted score path) or several (the rank IC); a strategy-return quantity replays each
offset. See docs/BACKTEST.md (Nulls).
"""

from __future__ import annotations

import itertools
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
from quant_lab.backtest.models import Prediction, build_model
from quant_lab.backtest.sheet import StrategySheet, sheet_hash
from quant_lab.errors import QuantLabError
from quant_lab.stats._common import json_safe, mc_se, monte_carlo_p

__all__ = [
    "NULL_CHECKPOINT_SCHEMA",
    "NULL_START_METHOD",
    "NULL_STATISTIC",
    "RELABEL_MIN_SCORED",
    "TIME_SHIFT_MARGIN_SESSIONS",
    "TIME_SHIFT_MIN_INDEPENDENT",
    "NullDraw",
    "NullReport",
    "ShiftGap",
    "gross_returns",
    "relabel_predictions",
    "relabel_step",
    "run_null",
    "shift_gap",
    "shift_offsets",
    "shift_predictions",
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

TIME_SHIFT_MARGIN_SESSIONS = 20
"""The time shift's gap is ``lookback + horizon + TIME_SHIFT_MARGIN_SESSIONS`` sessions (the specification's 20)."""

TIME_SHIFT_MIN_INDEPENDENT = 20
"""Fewer independent shifts (``T_d // g``) than this give ``not_enough_data`` (the specification's 20)."""

NULL_KINDS = ("relabel", "time_shift")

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


# --- the time shift -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ShiftGap:
    """The time shift's gap: ``g_sessions = lookback + horizon + TIME_SHIFT_MARGIN_SESSIONS`` (the sheet's model
    ``ModelInfo``), ``sessions_per_decision`` the median count of sessions from one decision session to the next
    [OURS], and ``g_decisions = ceil(g_sessions / sessions_per_decision)``, at least 1."""

    g_sessions: int
    g_decisions: int
    sessions_per_decision: float


def shift_gap(sheet: StrategySheet, real: BacktestResult) -> ShiftGap:
    """The time shift's gap of ``real`` (a run of ``sheet``); see ``ShiftGap``."""
    from quant_lab.backtest.inference import _calendar

    m = sheet.signal.model
    info = build_model(m.name, m.version, m.params).info
    g_sessions = int(info.lookback) + int(info.horizon) + TIME_SHIFT_MARGIN_SESSIONS
    cal = _calendar(real, None)
    sess = [d.session for d in real.decisions]
    steps = [cal.sessions_strictly_between(a, b) + 1 for a, b in itertools.pairwise(sess)]
    spd = max(float(np.median(steps)), 1.0) if steps else 1.0
    return ShiftGap(g_sessions, max(1, math.ceil(g_sessions / spd)), spd)


def shift_offsets(g: int, t_d: int) -> range:
    """Every offset of the time shift: ``[g, t_d - g]`` (the specification's range), empty when ``t_d < 2 g``."""
    return range(int(g), int(t_d) - int(g) + 1)


def _shift_span(
    predictions: Mapping[int, Prediction], skipped: Mapping[int, str | None]
) -> tuple[int, int] | None:
    """The first and last decisions with a finite score (``None`` without any)."""
    scored = [
        d for d, p in predictions.items() if not skipped.get(d) and any(_finite(v) for v in p.scores.values())
    ]
    return (min(scored), max(scored)) if scored else None


def _source(d: int, span: tuple[int, int], offset: int) -> int:
    s0, s1 = span
    return s0 + (d - s0 - offset) % (s1 - s0 + 1)


def _moved(src: Prediction, universe) -> Prediction:
    def pick(values: Mapping[str, float] | None) -> dict[str, float] | None:
        return None if values is None else {e: values[e] for e in universe if e in values}

    scores = {e: float(src.scores.get(e, math.nan)) for e in universe}
    return Prediction(scores, pick(src.expected_return), pick(src.uncertainty), dict(src.meta))


def _shift(predictions, universes, skipped, span, offset: int) -> dict[int, Prediction]:
    out: dict[int, Prediction] = {}
    for d in sorted(predictions):
        if skipped.get(d):
            out[d] = Prediction({})
        elif span is None or not span[0] <= d <= span[1]:
            out[d] = predictions[d]
        else:
            out[d] = _moved(predictions[_source(d, span, offset)], universes[d])
    return out


def _universes(res: BacktestResult) -> dict[int, tuple]:
    return {dl["decision"]: tuple(dl["universe"]) for dl in res.decision_lines}


def shift_predictions(real: BacktestResult, offset: int) -> dict[int, Prediction]:
    """The time-shift null's predictions at ``offset`` (the module docstring), keyed by decision index as
    ``real.predictions``: a replay for ``RunOptions(replay=...)``. A decision the real run skipped maps to
    ``Prediction({})``; a decision outside the scored span keeps its real prediction. Expected returns and
    uncertainties move with the scores."""
    if isinstance(offset, bool) or not isinstance(offset, int | np.integer):
        raise QuantLabError("bad_option", f"offset must be an integer, got {offset!r}")
    skipped = _skipped(real)
    return _shift(
        real.predictions, _universes(real), skipped, _shift_span(real.predictions, skipped), int(offset)
    )


def _mask_differs(predictions, universes, skipped, span, offsets) -> int:
    """The number of offsets whose shifted finite-score mask differs from the real one (on non-skipped decisions
    of the span)."""
    s0, s1 = span
    rows = [d for d in range(s0, s1 + 1) if not skipped.get(d)]
    names = sorted({e for d in rows for e in universes[d]})
    if not rows or not names:
        return 0
    col = {e: j for j, e in enumerate(names)}
    L = s1 - s0 + 1
    U = np.zeros((L, len(names)), bool)
    F = np.zeros((L, len(names)), bool)
    for d in range(s0, s1 + 1):
        for e, v in predictions[d].scores.items():
            if e in col and _finite(v):
                F[d - s0, col[e]] = True
    for d in rows:
        U[d - s0, [col[e] for e in universes[d]]] = True
    live = np.array([not skipped.get(d) for d in range(s0, s1 + 1)])
    real = F & U
    return sum(1 for o in offsets if ((np.roll(F, o, axis=0) & U) != real)[live].any())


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
    """One null draw: its index (the offset for the time shift), a label (``relabel:<b>``, ``offset:<o>``), the
    registered t (``NULL_STATISTIC``), the raw estimate, the gross t (``gross_returns``; ``None`` without a rerun),
    the null run's turnover (``None`` without a rerun) and the number of decisions whose skip differs from the real
    run's."""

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
    statistic has no t; for the time shift also too few independent shifts). ``p`` is the empirical p of
    ``observed`` against the draws (Phipson and Smyth, the tail of the registered direction), ``mc_se`` its Monte
    Carlo SE (``None`` for the time shift's enumeration); ``p_gross`` the same on gross returns. ``reruns`` says
    whether each draw reran construction and accounting; ``n_independent`` is the time shift's ``T_d // g``."""

    kind: Literal["relabel", "time_shift", "random_text"]
    status: Literal["done", "not_run", "refused", "not_enough_data"]
    draws: int
    n_used: int
    n_nan: int
    observed: float
    observed_gross: float | None
    p: float
    p_gross: float | None
    mc_se: float | None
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
    universes: dict[int, tuple] | None = None
    span: tuple[int, int] | None = None
    one: Any = None  # the one-entity signal link's inputs (``inference._OneEntity``)
    one_x: np.ndarray | None = None  # its real score path, one value per decision


_G: dict[str, Any] = {}


def _payload(
    sheet, catalog, real: BacktestResult, quantity: str, bench: BacktestResult | None, kind: str = "relabel"
) -> _Payload:
    """The signal-link path carries no ``PreparedRun`` (it never reruns), only the precomputed IC decisions (or,
    on one entity, the entity's returns and score path)."""
    from quant_lab.backtest.inference import (
        _calendar,
        _one_entity_inputs,
        _one_entity_scores,
        _universe_entities,
    )

    link = quantity == "signal_link"
    one = link and len(_universe_entities(real)) == 1
    skipped = _skipped(real)
    pl = _Payload(sheet, catalog, None if link else real.prepared, dict(real.predictions), skipped,
                  _scored_names(real.predictions), int(sheet.seed), quantity, bench,
                  _ic_plan(real, by_universe=kind == "time_shift") if link and not one else None, kind)  # fmt: skip
    if kind == "time_shift":
        pl.universes = _universes(real)
        pl.span = _shift_span(real.predictions, skipped)
    if one:
        entity, pl.one = _one_entity_inputs(real, _calendar(real, None))
        pl.one_x = _one_entity_scores(real, entity)
    return pl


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


def _ic_plan(real: BacktestResult, by_universe: bool = False) -> list:
    """Per decision, the names entering the rank IC and their next-period returns, as ``_ic_series`` selects them
    (a selection by name only); ``None`` for a decision without an IC. The names are those with a finite real
    score (the relabelling keeps the real NaN mask), or with ``by_universe`` every name of the decision's
    universe (the time shift moves the mask: ``_ic_stat`` drops the names whose null score is NaN)."""
    from quant_lab.backtest.inference import _calendar, _windows

    w = _windows(real, _calendar(real, None))
    cols = {e: j for j, e in enumerate(w.names)}
    universes = _universes(real)
    skipped = {d for d, s in _skipped(real).items() if s}
    plan: list = []
    last = len(real.decisions) - 1
    for k, d in enumerate(real.decisions):
        p = real.predictions.get(d.index)
        if k == last or d.index in skipped or p is None:
            plan.append(None)
            continue
        names, rets = [], []
        candidates = universes[d.index] if by_universe else (e for e, v in p.scores.items() if _finite(v))
        for e in candidates:
            j = cols.get(e)
            if j is not None and (w.after[k, j] or w.partial[k, j]):
                continue
            r = w.returns[k, j] if j is not None else math.nan
            if not math.isfinite(r):
                continue
            names.append(e)
            rets.append(r)
        rets_a = np.asarray(rets, dtype=float)
        rb = rankdata(rets_a, method="average") if names else np.zeros(0)
        rb = rb - rb.mean() if names else rb
        plan.append((d.index, d.at, names, rets_a, rb, float(rb @ rb)))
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
    real scores (the windows and the name selection are the real run's; a name whose null score is NaN leaves the
    decision's IC). The arithmetic is ``_spearman``'s, with the returns' centred ranks computed once (again on the
    names left when null scores are NaN)."""
    from quant_lab.backtest.inference import IC_MIN_NAMES, StatisticSeries

    dates, values = [], []
    for item in pl.ic:
        if item is None:
            continue
        d, at, names, rets, rb, rbb = item
        if len(names) < IC_MIN_NAMES:
            continue
        sc = null_scores(d, names)
        ok = np.isfinite(sc)
        if not ok.all():
            if int(ok.sum()) < IC_MIN_NAMES:
                continue
            sc = sc[ok]
            rb = _avg_ranks(rets[ok])
            rb = rb - rb.mean()
            rbb = float(rb @ rb)
        ra = _avg_ranks(sc)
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


def _one_entity_t(pl: _Payload, x: np.ndarray) -> tuple[float, float]:
    """The registered t and estimate of the one-entity signal link on the score path ``x`` (one value per
    decision) and the real run's returns: ``registered_inference``'s Amihud-Hurvich leg."""
    from quant_lab.backtest.inference import _ah_leg, _one_entity_stretch

    xs, ys, _, _, _, hole = _one_entity_stretch(x, pl.one)
    inf = _ah_leg(pl.sheet, xs, ys, hole)
    return float(inf.t), float(inf.estimate)


def _shift_draw(pl: _Payload, o: int) -> NullDraw:
    label = f"offset:{o}"
    if pl.quantity == "signal_link":
        s0, s1 = pl.span
        if pl.one is not None:
            x = pl.one_x.copy()
            x[s0 : s1 + 1] = np.roll(pl.one_x[s0 : s1 + 1], o)
            for d, why in pl.skipped.items():
                if why:
                    x[d] = math.nan
            t, est = _one_entity_t(pl, x)
            return NullDraw(o, label, t, est, None, None, 0)

        def null_scores(d: int, names: list[str]) -> np.ndarray:
            src = _source(d, pl.span, o) if s0 <= d <= s1 else d
            sc = pl.predictions[src].scores
            return np.array([float(sc.get(e, math.nan)) for e in names])

        t, est = _ic_stat(pl, null_scores)
        return NullDraw(o, label, t, est, None, None, 0)
    replay = _shift(pl.predictions, pl.universes, pl.skipped, pl.span, o)
    return _rerun_draw(pl, o, label, replay)


def _one_draw(pl: _Payload, b: int) -> NullDraw:
    if pl.kind == "time_shift":
        return _shift_draw(pl, b)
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


def _rerun_draw(pl: _Payload, b: int, label: str, replay: Mapping[int, Prediction]) -> NullDraw:
    res = run_backtest(pl.sheet, pl.catalog, options=RunOptions(
        replay=replay, prepared=pl.prepared, lookahead=False, ledger=False, statistic=False))  # fmt: skip
    t, est = _stat(pl.sheet, res, pl.benchmark)
    tg, _ = _stat(pl.sheet, _gross_view(res), pl.benchmark)
    null_skipped = _skipped(res)
    differ = sum(1 for d in set(null_skipped) | set(pl.skipped) if null_skipped.get(d) != pl.skipped.get(d))
    return NullDraw(b, label, t, est, tg, _turnover(res), differ)


def _worker_draw(b: int) -> NullDraw:
    return _one_draw(_G["payload"], b)


# --- the checkpoint -------------------------------------------------------------------------------------------


def _checkpoint_head(sheet, real: BacktestResult, kind: str) -> dict:
    return {"schema": NULL_CHECKPOINT_SCHEMA, "sheet_hash": sheet_hash(sheet), "kind": kind,
            "data_fingerprint": real.data_fingerprint, "statistic": NULL_STATISTIC}  # fmt: skip


def _read_checkpoint(path: Path, head: dict) -> dict[int, NullDraw]:
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return {}
    if json.loads(lines[0]) != head:
        raise QuantLabError(
            "bad_checkpoint",
            f"the checkpoint {path.name!r} belongs to another sheet, data or null: remove it",
        )
    out: dict[int, NullDraw] = {}
    for ln in lines[1:]:
        try:
            x = json.loads(ln)
        except json.JSONDecodeError:  # a line cut by a kill: that draw reruns
            continue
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
    draws: int | None = None,
    workers: int = 1,
    progress: Callable[[int, int], None] | None = None,
    checkpoint: Path | None = None,
) -> NullReport:
    """The ``kind`` null of ``real`` (a complete run of ``sheet`` on ``catalog``).

    ``kind="relabel"`` takes ``draws`` draws, seeded by their index (``sheet.seed``, ``RELABEL_STREAM``).
    ``kind="time_shift"`` enumerates every offset in ``[g, T_d - g]`` (``shift_gap``, ``shift_offsets``), each a
    draw labelled ``offset:<o>``, so ``draws`` stays ``None``; ``n_independent = T_d // g`` below
    ``TIME_SHIFT_MIN_INDEPENDENT``, or no offset, gives ``not_enough_data``; ``p`` is the enumeration's
    ``(1 + #{at least as extreme}) / (1 + |O|)`` with no Monte Carlo SE (``mc_se`` None). Either kind:

    - a strategy-return quantity (excess return, alpha, active return): one replay through ``real.prepared`` per
      draw; the gross statistic (``gross_returns``) beside the net one; the null runs' turnover;
    - ``signal_link``: no rerun, the rank IC of the null scores on the real next-period returns (on one entity, the
      Amihud-Hurvich t of the shifted score path).

    ``workers > 1`` runs the draws in a process pool (``NULL_START_METHOD``, one BLAS thread per worker, the
    payload sent once per worker); the draws are ordered by index and do not depend on ``workers``.
    ``progress(done, total)`` is called as draws finish; ``checkpoint`` (a file) keeps one line per finished
    draw, and a rerun on the same sheet, data and null reuses them. Refused: ``[null_identity]`` (a relabelling on
    one entity, or with every decision under ``RELABEL_MIN_SCORED`` scored names), ``[not_yet_supported]``
    (another kind), ``[bad_option]`` (a run of another sheet, a cut run, ``workers`` below 1, a relabelling
    without ``draws`` of at least 1, a time shift with ``draws``)."""
    t0 = time.perf_counter()
    if kind not in NULL_KINDS:
        raise QuantLabError(
            "not_yet_supported", f"the {kind!r} null is not supported yet ({', '.join(NULL_KINDS)})"
        )
    if kind == "relabel" and (isinstance(draws, bool) or not isinstance(draws, int) or draws < 1):
        raise QuantLabError("bad_option", f"draws must be an integer of at least 1, got {draws!r}")
    if kind == "time_shift" and draws is not None:
        raise QuantLabError("bad_option", "the time shift enumerates every offset: leave draws unset (None)")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise QuantLabError("bad_option", f"workers must be an integer of at least 1, got {workers!r}")
    if real.sheet_hash != sheet_hash(sheet):
        raise QuantLabError("bad_option", "the real run is of another sheet: pass the sheet it ran")
    if real.prepared is None or not real.prepared.complete or real.equity is None:
        raise QuantLabError(
            "bad_option", "the null needs a complete real run (not cut by stop_after or stop_at)"
        )
    universe = {e for dl in real.decision_lines for e in dl["universe"]}
    if kind == "relabel" and len(universe) <= 1:
        raise QuantLabError(
            "null_identity", "one entity: the relabelling null is the identity (use time_shift)"
        )
    sizes = [sum(1 for v in p.scores.values() if _finite(v)) for p in real.predictions.values()]
    if kind == "relabel" and (not sizes or max(sizes) < RELABEL_MIN_SCORED):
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
    if kind == "relabel" and sheet.portfolio.rule in _TIMING_RULES:
        disclosures.append(Disclosure("timing_not_tested", f"the {sheet.portfolio.rule!r} rule also times the "
                                      "market: the relabelling null holds each date's scores fixed as a set, so "
                                      "it tests the cross-sectional assignment, not the timing"))  # fmt: skip
    degenerate = sum(1 for n in sizes if n < RELABEL_MIN_SCORED) if kind == "relabel" else 0
    if degenerate:
        disclosures.append(Disclosure("relabel_identity_decisions", f"{degenerate} decision(s) with fewer than "
                                      f"{RELABEL_MIN_SCORED} scored names: the relabelling is the identity there",
                                      degenerate))  # fmt: skip
    if reruns:
        disclosures.append(Disclosure("null_gross_from_net", "the null's gross statistic adds each session's costs "
                                      "back to the net run's return; it is not a zero-cost rerun (sizing on the "
                                      "net path)"))  # fmt: skip

    keys: list[int] = list(range(draws)) if kind == "relabel" else []
    n_independent = None
    skipped = _skipped(real)
    span = None
    if kind == "time_shift":
        disclosures.append(Disclosure("stationarity_assumed", "the time shift compares the real alignment of scores "
                                      "and returns with circularly shifted ones: it assumes the joint process is "
                                      "stationary, so that every offset is a draw of the same law"))  # fmt: skip
        span = _shift_span(real.predictions, skipped)
        if span is not None:
            t_d = span[1] - span[0] + 1
            g = shift_gap(sheet, real).g_decisions
            n_independent = t_d // g
            if span != (0, len(real.decisions) - 1):
                out = len(real.decisions) - t_d
                disclosures.append(Disclosure("shift_span", f"{out} decision(s) outside the scored span (before "
                                              "the first or after the last finite score) are not shifted",
                                              out))  # fmt: skip
            if n_independent >= TIME_SHIFT_MIN_INDEPENDENT:
                keys = list(shift_offsets(g, t_d))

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
        if kind == "time_shift" and detail:
            moved = _mask_differs(real.predictions, _universes(real), skipped, span, [d.draw for d in detail])
            if moved:
                disc.append(Disclosure("shift_mask_differs", f"{moved} offset(s) give another NaN mask than the "
                                       "real scores (a name absent or unscored at the source decision gets NaN)",
                                       moved))  # fmt: skip
        turns = [d.turnover for d in detail if d.turnover is not None]
        n_draws = draws if kind == "relabel" else len(keys)
        se = mc_se(p, n_used) if kind == "relabel" else None
        return NullReport(
            kind, status, n_draws, n_used, n_nan, observed, observed_gross, p, p_gross, se, tail, real_turnover,
            float(np.mean(turns)) if turns else None, n_independent, time.perf_counter() - t0, used_workers, reruns,
            tuple(disc), detail,
        )  # fmt: skip

    if math.isnan(observed) or (kind == "time_shift" and not keys):
        return report("not_enough_data", [], 1)
    payload = _payload(sheet, catalog, real, quantity, bench, kind)
    done: dict[int, NullDraw] = {}
    head = None
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        head = _checkpoint_head(sheet, real, kind)
        wanted = set(keys)
        done = {b: x for b, x in _read_checkpoint(checkpoint, head).items() if b in wanted}
        if not checkpoint.exists() or not checkpoint.read_text(encoding="utf-8").strip():
            _write_checkpoint_line(checkpoint, head)
    todo = [b for b in keys if b not in done]

    def finished(x: NullDraw) -> None:
        done[x.draw] = x
        if checkpoint is not None:
            _write_checkpoint_line(checkpoint, asdict(x))
        if progress is not None:
            progress(len(done), len(keys))

    used = min(workers, max(len(todo), 1))
    if used <= 1:
        for b in todo:
            finished(_one_draw(payload, b))
    else:
        ctx = mp.get_context(NULL_START_METHOD)
        with ProcessPoolExecutor(used, mp_context=ctx, initializer=_init, initargs=(payload,)) as ex:
            for x in ex.map(_worker_draw, todo, chunksize=max(1, len(todo) // (8 * used))):
                finished(x)
    return report("done", [done[b] for b in keys], used)
