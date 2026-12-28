"""Null distributions of the registered statistic, built from the real run's cached predictions.

The relabelling null [OURS] keeps each date's scores as a set and reassigns them across names with a map drawn
once per draw and applied afresh at each decision (stateless). The generator of draw ``b`` is
``default_rng([seed, RELABEL_STREAM, b])`` over the sorted ids of every entity with a finite real score at some
decision; at each decision the scored set ``S_d`` holds the names with a finite real score, and a receiver's null
score is its donor's real score at ``d`` (expected returns and uncertainties follow the same map). Two maps
(``RELABEL_MAP``):

- ``first_return`` (the default): the generator's permutation ``pi_b``, contracted to ``S_d``. A scored receiver
  ``r``'s donor is its first return ``pi_b^k(r)``, the smallest ``k >= 1`` with ``pi_b^k(r)`` in ``S_d`` (the
  next scored name along its cycle). The map is uniform on the permutations of ``S_d`` and is ``pi_b`` itself
  where every name is scored; a receiver keeps its donor while both stay scored and no name between them on the
  cycle returns;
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
registered HAR t (``NULL_STATISTIC``); the raw estimate is stored beside it.

The time-shift null circularly shifts each name's score path by an offset ``o`` (in decisions) and keeps the
returns: the null score of entity ``e`` at decision ``d`` is its real score at decision ``(d - o) mod T_d``, kept
for the names of ``d``'s universe (a name absent at the source decision gets NaN). ``T_d`` counts the decisions
of the scored span, from the first decision with a finite score to the last [OURS: a warm-up before the first
score keeps its real, empty predictions, so it is not moved into the middle of the path]. Every offset in
``[g, T_d - g]`` is a draw, ``g`` the gap in decisions (``shift_gap``); fewer than ``TIME_SHIFT_MIN_INDEPENDENT``
independent shifts (``T_d // g``) give ``not_enough_data``. ``signal_link`` needs no rerun, on one entity (the
Amihud-Hurvich t of the shifted score path) or several (the rank IC); a strategy-return quantity replays each
offset.

The random-text null (the study runner's ``random_text_lookups``) recomputes the predictions with the text
replaced by noise: draw ``b`` reads random unit vectors (the vector source's dimension) and random tokens drawn
from the unigram pool of the model's text sources at ``period.as_of`` (``unigram_pool``), seeded by
``(sheet.seed, b)``. Each draw has its own input variant (``random-text:<b>``) and a fresh measure cache, so it
never reads a real value, and books through the real run's ``PreparedRun``. Its draws cost about one text run
each; ``out_dir`` keeps a per-draw checkpoint (``nulls/random_text.jsonl``) and the ``random_text`` status phase. See docs/BACKTEST.md (Nulls).
"""

from __future__ import annotations

import itertools
import json
import math
import multiprocessing as mp
import os
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.stats import rankdata

from quant_lab.backtest.engine import (
    RELABEL_STREAM,
    BacktestResult,
    RunOptions,
    one_blas_thread,
    run_backtest,
)
from quant_lab.backtest.instruments import Disclosure
from quant_lab.backtest.jobs import PHASES, read_status, run_lock, write_status
from quant_lab.backtest.metrics import PERIODS_PER_YEAR
from quant_lab.backtest.models import InputServices, Prediction, build_model, model_code_version
from quant_lab.backtest.schedule import decision_schedule
from quant_lab.backtest.sheet import StrategySheet, TimeShiftSpec, sheet_hash, verified_sheet_hash
from quant_lab.errors import QuantLabError
from quant_lab.stats._common import json_safe, mc_se, monte_carlo_p

__all__ = [
    "NET_EXPOSURE_VARIES_SD",
    "NET_TURNOVER_RTOL",
    "NOMINAL_SESSIONS_PER_DECISION",
    "NULL_CHECKPOINT_SCHEMA",
    "NULL_COMPARED_ON",
    "NULL_DRAW_SCHEMA",
    "NULL_LEVEL",
    "NULL_PLAIN_TEXT",
    "NULL_REVISION",
    "NULL_START_METHOD",
    "NULL_STATISTIC",
    "RANDOM_TEXT_INPUTS",
    "RELABEL_MAP",
    "RELABEL_MIN_SCORED",
    "TIME_SHIFT_EXTRA_PERIODS",
    "TIME_SHIFT_MARGIN_SESSIONS",
    "TIME_SHIFT_MIN_INDEPENDENT",
    "NullDraw",
    "NullReport",
    "ShiftGap",
    "ShiftPlan",
    "combined_null_p",
    "gross_returns",
    "needs_random_text",
    "null_compared_text",
    "null_p_floor",
    "random_text_inputs",
    "relabel_predictions",
    "relabel_step",
    "run_null",
    "shift_gap",
    "shift_offsets",
    "shift_offsets_used",
    "shift_predictions",
    "time_one_draw",
    "time_shift_plan",
]

NULL_STATISTIC = "t"
"""What a null draw compares [OURS]: the registered HAR t (studentised, closer to pivotal across null
runs of different volatility and turnover) rather than the raw estimate, which each draw also stores."""

NULL_COMPARED_ON = "gross"
"""What every null leg (relabelling, time shift, random text) compares for a strategy-return quantity
(``excess_return``, ``alpha``, ``active_return``): the HAR t on gross returns (``gross_returns``), the real run's
against the draws', with the net p beside it (``p_net``). The null's reassignments trade differently from the real run,
so on net returns its draws pay other costs than the real run and the net p carries that bias; costs are judged by
the analytic leg on net returns. ``signal_link`` compares the signal itself (``compared_on="signal"``)."""

RELABEL_MIN_SCORED = 2
"""A relabelling where every decision has fewer scored names than this is the identity: refused
(``[null_identity]``) [OURS]."""

NULL_START_METHOD = "fork" if sys.platform.startswith("linux") else "spawn"
"""The worker start method of ``run_null(workers > 1)`` [OURS]: fork on Linux only (macOS defaults to spawn, and
fork there is unsafe with threads); under spawn the worker payload, the ``PreparedRun`` included, is pickled once
per worker."""

NULL_CHECKPOINT_SCHEMA = "quant-lab/backtest-null-checkpoint/v1"
"""The head of a backtest null checkpoint (distinct from the study runner's ``quant-lab/null-checkpoint/v1``)."""
NULL_REVISION = 2
"""The revision of the null's draws, bound by checkpoint heads [OURS]. Bump it on any change to what a draw
computes (the maps, the seeding, the shift, the random text, the statistic of a draw), so that a resume never
mixes draws of two revisions. Revision 2: a draw's rerun is floored and its statistic cut at its own bankruptcy
(``evaluation.on_bankrupt: stop``), and a draw records ``bankrupt``."""
NULL_DRAW_SCHEMA = "quant-lab/null-draw/v1"
"""The schema of a checkpoint's draw line (after the ``NULL_CHECKPOINT_SCHEMA`` head)."""

RANDOM_TEXT_INPUTS = ("documents", "vectors")
"""A model whose ``ModelInfo.inputs`` include one of these reads text: its sheet gets the random-text leg."""

TIME_SHIFT_MARGIN_SESSIONS = 20
"""The default of ``evaluation.nulls.time_shift.margin_sessions``: the time shift's gap is ``lookback + horizon +
margin_sessions`` sessions (the specification's 20)."""

TIME_SHIFT_MIN_INDEPENDENT = 20
"""The default of ``evaluation.nulls.time_shift.min_independent``: fewer independent shifts (``T_d // g``), fewer
offsets, or fewer offsets with a t than this give ``not_enough_data`` (the specification's 20)."""

NOMINAL_SESSIONS_PER_DECISION = {"daily": 1, "weekly": 5, "monthly": 21}
"""Sessions per decision by frequency when no calendar is read (``time_shift_plan(nominal=True)``, ``explain``)
[OURS]: within one decision of the calendar's gap (a test on the archetypes)."""

TIME_SHIFT_EXTRA_PERIODS = 1
"""Decision periods added to the time shift's gap [OURS]: the registered statistic pairs a decision's score with
the return of the period after it (from the fill after the decision to the next fill), so the gap also covers that
window, fill lag included. Conservative: it removes offsets, never adds one."""

NULL_KINDS = ("relabel", "time_shift", "random_text")

NULL_PLAIN_TEXT = {
    "relabel": (
        "A random draw hands the run's scores to other names at random, the same reassignment at every decision, "
        "and measures the result again. The real result is compared with the draws: a small p means few random "
        "reassignments did as well, so the result depends on which names got which scores, not only on the "
        "scores' spread. It does not remove the market: scores that line up with the names' market exposure pass "
        "it on the market's return."
    ),
    "time_shift": (
        "Each draw shifts the scores in time against the returns, by one offset, and measures the shifted run. The "
        "test enumerates every allowed offset (far enough apart that the shifted scores cannot see the returns "
        "they are paired with, at most evaluation.nulls.time_shift.max_offsets, evenly spaced): it takes no "
        "number of draws, which only switches it on. The real result is compared with the shifted ones: a small p "
        "means few shifts did as well, so the timing of the scores matters, not only their level."
    ),
    "random_text": (
        "Each draw replaces the text the model reads by random words of the same length and vocabulary, then "
        "measures the run again. The real result is compared with the draws: a small p means "
        "random text rarely did as well, so the result depends on what the text says, not on its volume or form."
    ),
}
"""The plain words of each null, one text per kind (``NULL_KINDS``), with no jargon: what a draw is and what a small
p means. The single source reused by ``validate``'s ``nulls`` question, ``explain`` and the result's plain box
beside the null p; what is compared depends on the registered quantity (``null_compared_text``)."""


def null_compared_text(quantity: str | None) -> str:
    """What a null leg compares, in plain words, for the registered ``quantity`` (``None``: no hypothesis, the
    excess return): the signal itself for ``signal_link``, else returns before costs with the net p beside
    (``NULL_COMPARED_ON``)."""
    if quantity == "signal_link":
        return (
            "The comparison is on the signal itself (the scores' link to the next returns), not on returns."
        )
    return "The comparison is on returns before costs (gross); the p on net returns is shown beside it."


RELABEL_MAP = "first_return"
"""The relabelling map [OURS] (see the module docstring): ``first_return`` (a global permutation contracted to each
date's scored set) or ``circular`` (the next scored name in a circular order, a derangement). Checkpoint heads bind
it (an earlier revision, ``permutation``, patched unscored images by a second priority)."""

NULL_LEVEL = 0.05
"""The level the null leg is read at (the decision rule's null p < 0.05): ``null_p_floor_above_level`` is
disclosed when the null cannot reach below it."""


def null_p_floor(n_names: int, draws: int, mode: str | None = None) -> float:
    """An approximate floor of the relabelling null's p [OURS]: ``1 / K + 1 / (1 + draws)``, with ``n`` the median
    scored names per decision (``run_null`` takes it over the decisions with at least one scored name) and ``K`` the maps of one decision's scored set, ``n!`` (``first_return``) or
    ``(n - 1)!`` (``circular``). ``1 / (1 + draws)`` is the Monte Carlo floor; ``1 / K`` is the chance that a draw
    repeats the map of the most extreme one, so draws tie in clusters when ``K`` is small. ``mode`` defaults to
    ``RELABEL_MAP``."""
    m = n_names if (mode or RELABEL_MAP) == "first_return" else n_names - 1
    k = math.factorial(m) if 0 <= m <= 20 else math.inf
    return 1.0 / k + 1.0 / (1.0 + draws)


_TAIL = {"greater": "positive", "less": "negative", "two_sided": "abs"}
_TIMING_RULES = ("threshold", "score", "slots")

NET_EXPOSURE_VARIES_SD = 0.1
"""The book times the market when the standard deviation of its targets' net weights over the decisions
(``evaluate.exposure_of``'s ``sd_decision``: holding-time weighted, a decision without a target counting as 0) is
above this [OURS]: the relabelling then discloses ``timing_not_tested``. A caller that passes no ``exposure_sd``
(a direct ``run_null``) falls back on the rule name (``threshold``, ``score`` and ``slots`` rules)."""


# --- the relabelling ------------------------------------------------------------------------------------------


def relabel_step(
    scored: frozenset, rank: Mapping[str, int], image: Mapping[str, str] | None = None
) -> dict[str, str]:
    """One decision's donor map (receiver -> donor; see the module docstring). With ``image`` (the draw's global
    permutation, receiver -> donor), the ``first_return`` map: each scored receiver's first return along its
    cycle (``rank`` unused). Without, the ``circular`` map: the names of ``scored`` in ``rank`` order, each taking
    the next one's score. ``[bad_option]``: an ``image`` that is not a permutation of its keys or does not cover
    ``scored`` (its cycles would not return), or, without one, a scored name that ``rank`` does not rank."""
    if image is None:
        if not scored <= rank.keys():
            raise QuantLabError("bad_option", "relabel_step: every scored name needs a rank (circular map)")
    elif (
        not scored <= image.keys()
        or len(set(image.values())) != len(image)
        or set(image.values()) != image.keys()
    ):
        raise QuantLabError(
            "bad_option", "relabel_step: image must be a permutation of names covering the scored set"
        )
    return _step(scored, rank, image)


def _step(scored: frozenset, rank: Mapping[str, int], image: Mapping[str, str] | None) -> dict[str, str]:
    """``relabel_step`` without its checks (the draws' own permutations)."""
    if image is None:
        order = sorted(scored, key=rank.__getitem__)
        m = len(order)
        return {order[i]: order[(i + 1) % m] for i in range(m)}
    out = {}
    for r in scored:
        d = image[r]
        while d not in scored:  # ends: image is a permutation, so r is on its own cycle
            d = image[d]
        out[r] = d
    return out


def _finite(v: Any) -> bool:
    return v is not None and math.isfinite(float(v))


def _scored_names(predictions: Mapping[int, Prediction]) -> list[str]:
    return sorted({e for p in predictions.values() for e, v in p.scores.items() if _finite(v)})


def _orders(n: int, seed: int, draw: int) -> np.ndarray:
    """The draw's global permutation (index ``i`` -> ``perm[i]``; read as a circular order by ``circular``)."""
    return np.random.default_rng([seed, RELABEL_STREAM, draw]).permutation(n)


def _skipped(res: BacktestResult) -> dict[int, str | None]:
    return {dl["decision"]: dl["skipped"] for dl in res.decision_lines}


def _donor_maps(
    predictions: Mapping[int, Prediction], skipped: Mapping[int, str | None], names: list[str], seed: int,
    draw: int, mode: str | None = None,
):  # fmt: skip
    """Yield ``(decision, scored set, donor map)`` in decision order; a skipped decision yields ``None``.
    ``mode`` is the map (default ``RELABEL_MAP``)."""
    perm = _orders(len(names), seed, draw)
    if (mode or RELABEL_MAP) == "circular":
        rank, image = {names[j]: i for i, j in enumerate(perm.tolist())}, None
    else:
        rank, image = {}, {names[i]: names[j] for i, j in enumerate(perm.tolist())}
    for d in sorted(predictions):
        if skipped.get(d):
            yield d, None, None
            continue
        scored = frozenset(e for e, v in predictions[d].scores.items() if _finite(v))
        yield d, scored, _step(scored, rank, image)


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


# --- the time shift -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ShiftGap:
    """The time shift's gap: ``g_sessions = lookback + horizon + margin_sessions`` (the sheet's model
    ``ModelInfo``, ``evaluation.nulls.time_shift.margin_sessions``), ``sessions_per_decision`` the median count of
    sessions from one decision session to the next [OURS], and ``g_decisions = max(1, ceil(g_sessions /
    sessions_per_decision)) + TIME_SHIFT_EXTRA_PERIODS`` (the statistic's own return window, one decision period
    [OURS])."""

    g_sessions: int
    g_decisions: int
    sessions_per_decision: float


def _sessions_per_decision(cal, sessions) -> float:
    """The median count of sessions from one decision session to the next (1 for fewer than two decisions)."""
    steps = [cal.sessions_strictly_between(a, b) + 1 for a, b in itertools.pairwise(sessions)]
    return max(float(np.median(steps)), 1.0) if steps else 1.0


def _gap(sheet: StrategySheet, spd: float, info=None) -> ShiftGap:
    info = _model_info(sheet) if info is None else info
    g_sessions = (
        int(info.lookback) + int(info.horizon) + int(sheet.evaluation.nulls.time_shift.margin_sessions)
    )
    return ShiftGap(g_sessions, max(1, math.ceil(g_sessions / spd)) + TIME_SHIFT_EXTRA_PERIODS, spd)


def shift_gap(sheet: StrategySheet, real: BacktestResult) -> ShiftGap:
    """The time shift's gap of ``real`` (a run of ``sheet``); see ``ShiftGap``."""
    from quant_lab.backtest.inference import _calendar

    return _gap(sheet, _sessions_per_decision(_calendar(real, None), [d.session for d in real.decisions]))


def shift_offsets(g: int, t_d: int, max_offsets: int | None = None) -> list[int]:
    """The offsets of the time shift: every one of ``[g, t_d - g]`` (the specification's range, empty when
    ``t_d < 2 g``), or, when the range holds more than ``max_offsets``, ``max_offsets`` of them evenly spaced with
    both ends kept (``round(linspace(g, t_d - g, max_offsets))``: the spacing is then above 1, so they are
    distinct)."""
    g, t_d = int(g), int(t_d)
    full = range(g, t_d - g + 1)
    if max_offsets is None or len(full) <= int(max_offsets):
        return list(full)
    return sorted({int(x) for x in np.round(np.linspace(g, t_d - g, int(max_offsets)))})


@dataclass(frozen=True)
class ShiftPlan:
    """The time shift's reach before a run (``time_shift_plan``). ``t_d`` the scheduled decisions (assuming the
    first is scored: a model's warm-up without data before the period leaves early decisions unscored, and the run
    counts only its scored span), ``sessions_per_decision`` the median sessions between scheduled decisions (the
    calendar's, or ``NOMINAL_SESSIONS_PER_DECISION``), ``g_sessions`` and ``g_decisions`` the gap as ``shift_gap``,
    ``n_independent = t_d // g_decisions`` against ``min_independent``, ``spare`` their difference, ``reachable``
    when it is not negative, ``tight`` when reachable with ``spare * g_decisions * sessions_per_decision`` below
    the model's ``lookback_sessions`` (one lost shift fails the leg unless the data holds the look-back before the
    period start), ``years_needed = min_independent * g_decisions * sessions_per_decision / 252``,
    ``years_available = t_d * sessions_per_decision / 252``, ``offsets = max(0, t_d - 2 g_decisions + 1)`` and
    ``offsets_used`` at most ``max_offsets``."""

    g_sessions: int
    g_decisions: int
    sessions_per_decision: float
    t_d: int
    n_independent: int
    min_independent: int
    spare: int
    reachable: bool
    tight: bool
    lookback_sessions: int
    years_needed: float
    years_available: float
    offsets: int
    offsets_used: int


def time_shift_plan(sheet: StrategySheet, *, nominal: bool = False, info=None) -> ShiftPlan:
    """The time shift's ``ShiftPlan`` of ``sheet`` before any run: from ``decision_schedule(sheet)`` (its errors
    raised as they are) and the sheet's ``evaluation.nulls.time_shift``. ``nominal`` reads no calendar: the
    sessions per decision of ``NOMINAL_SESSIONS_PER_DECISION`` and a nominal ``t_d``, the period's calendar days
    over the days of one decision (365.25 / 252 daily, 7 weekly, 365.25 / 12 monthly), rounded (at least 1); the
    schedule's checks (``as_of``) are not made. ``info``, the model's ``ModelInfo`` when the caller holds it, saves
    building the model."""
    if nominal:
        sch = sheet.schedule
        freq = "daily" if sch.daily else "monthly" if sch.monthly is not None else "weekly"
        spd = float(NOMINAL_SESSIONS_PER_DECISION[freq])
        days = (sheet.period.end - sheet.period.start).days + 1
        per_decision = {"daily": 365.25 / PERIODS_PER_YEAR, "weekly": 7.0, "monthly": 365.25 / 12}[freq]
        t_d = max(1, round(days / per_decision))
    else:
        from quant_lab.pit.calendar import TradingCalendar

        sched = decision_schedule(sheet)
        spd = _sessions_per_decision(TradingCalendar(sheet.schedule.calendar), [d.session for d in sched])
        t_d = len(sched)
    info = _model_info(sheet) if info is None else info
    gap = _gap(sheet, spd, info)
    ts = sheet.evaluation.nulls.time_shift
    g = gap.g_decisions
    n_ind = t_d // g
    spare = n_ind - int(ts.min_independent)
    lookback = int(info.lookback)
    offsets = max(0, t_d - 2 * g + 1)
    return ShiftPlan(
        g_sessions=gap.g_sessions, g_decisions=g, sessions_per_decision=spd, t_d=t_d, n_independent=n_ind,
        min_independent=int(ts.min_independent), spare=spare, reachable=spare >= 0,
        tight=spare >= 0 and spare * g * spd < lookback, lookback_sessions=lookback,
        years_needed=int(ts.min_independent) * g * spd / PERIODS_PER_YEAR,
        years_available=t_d * spd / PERIODS_PER_YEAR, offsets=offsets,
        offsets_used=min(offsets, int(ts.max_offsets)),
    )  # fmt: skip


def _time_shift_changed(ts: TimeShiftSpec) -> Disclosure | None:
    """``time_shift_parameters_changed`` when a time-shift parameter is not its default."""
    default = TimeShiftSpec()
    changed = [f"{k} {getattr(ts, k)} (default {getattr(default, k)})" for k in type(ts).model_fields
               if getattr(ts, k) != getattr(default, k)]  # fmt: skip
    if not changed:
        return None
    return Disclosure("time_shift_parameters_changed", "the time shift runs with " + ", ".join(changed),
                      len(changed))  # fmt: skip


def _shift_span(
    predictions: Mapping[int, Prediction], skipped: Mapping[int, str | None]
) -> tuple[int, int] | None:
    """The first and last decisions with a finite score (``None`` without any)."""
    scored = [
        d for d, p in predictions.items() if not skipped.get(d) and any(_finite(v) for v in p.scores.values())
    ]
    return (min(scored), max(scored)) if scored else None


def _scored_span(real: BacktestResult) -> tuple[int, int] | None:
    """``_shift_span`` of the real run on the decisions a decision series keeps (``inference.live_decisions``:
    those at or before the close of the bankruptcy session under ``on_bankrupt: stop``)."""
    from quant_lab.backtest.inference import bankruptcy_cut, live_decisions

    if bankruptcy_cut(real) is None:
        return _shift_span(real.predictions, _skipped(real))
    n = live_decisions(real)
    return _shift_span({d: p for d, p in real.predictions.items() if d < n}, _skipped(real))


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
    return _shift(real.predictions, _universes(real), _skipped(real), _scored_span(real), int(offset))


def _mask_differs(predictions, universes, skipped, span, offsets) -> tuple[int, int, int]:
    """On the non-skipped decisions of the span: the number of offsets whose shifted finite-score mask differs from
    the real one, the (decision, name, offset) cells with a finite real score and a NaN shifted one, and the cells
    with a finite real score times the number of offsets."""
    s0, s1 = span
    rows = [d for d in range(s0, s1 + 1) if not skipped.get(d)]
    names = sorted({e for d in rows for e in universes[d]})
    if not rows or not names:
        return 0, 0, 0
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
    moved = lost = 0
    for o in offsets:
        null = np.roll(F, o, axis=0) & U
        moved += bool((null != real)[live].any())
        lost += int((real & ~null)[live].sum())
    return moved, lost, int(real[live].sum()) * len(offsets)


# --- gross returns and turnover -------------------------------------------------------------------------------


def gross_returns(res: BacktestResult) -> np.ndarray:
    """Per session of ``res.equity``: the attribution return plus that session's trading costs (a re-priced fill's
    cost difference on its fill session included) over the previous attribution equity [OURS: the net path's gross return, not a zero-cost rerun; sizing differs by
    the costs' path dependence]. Costs of a session without an equity row join the last row, as the equity frame
    places late entries. After a bankruptcy floored under ``on_bankrupt: stop`` (``res.bankruptcy``) the gross
    return is 0, as the floored attribution return is: the book holds nothing to earn on."""
    eq = res.equity
    n = len(eq)
    if not n:
        return np.zeros(0)
    pos = {s: i for i, s in enumerate(eq["session"])}
    cost = np.zeros(n)
    for rec in res.intervals:
        for tr in rec.trades:
            cost[pos.get(tr.session, n - 1)] += tr.cost
        for rp in getattr(rec, "repriced", ()):  # a fill re-priced at a corrected print: its cost difference
            cost[pos.get(rp.session, n - 1)] += rp.d_cost
    lv = eq["attribution"].to_numpy(dtype=float)
    initial = float(res.result_inputs["initial_equity"])
    prev = np.concatenate([[initial], lv[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        g = eq["attribution_return"].to_numpy(dtype=float) + cost / prev
    bk = getattr(res, "bankruptcy", None)
    if bk is not None and bk.mode == "stop":
        g[bk.row + 1 :] = 0.0
    return g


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
    if pool is None:  # a token measure would otherwise meet the study runner's generic "pass a vocabulary"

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


NET_ANTICONSERVATIVE = "null_net_anticonservative"
"""The disclosure of a leg whose net p (``p_net``) is anti-conservative in the registered direction
(``_net_disclosure``): information on the net p only, the leg's p compares on gross returns."""


NET_TURNOVER_RTOL = 0.01
"""[OURS] The relative gap between the null's mean turnover and the real run's below which no net-bias disclosure is
made: a gap of a rounding error says nothing about costs, and would otherwise block the leg."""


def _net_disclosure(
    null_turn: float, real_turn: float, direction: str, null_centre: float
) -> Disclosure | None:
    """The net p's bias from the null's own turnover [OURS]. Costs lower a net t, so a null that turns over more
    than the real run sits below where it would on net returns: anti-conservative for ``greater``, conservative for
    ``less``; a null that turns over less flips both. ``two_sided`` tests the uncentred |t|, so the side depends
    on the null's centre ``null_centre`` (its mean net t): the shift is anti-conservative when it moves the null
    toward 0 (more turnover and a centre above 0, or less and a centre below 0), and an unknown centre counts as
    anti-conservative. Measured on the zero-drift calibration worlds (null 0.552 against real 0.408 one-way):
    9.50 % for ``greater`` at a nominal 5 %, 2.25 % for ``less`` and two-sided. None when the gap is within
    ``NET_TURNOVER_RTOL``."""
    if abs(null_turn - real_turn) <= NET_TURNOVER_RTOL * max(abs(real_turn), 1e-12):
        return None
    more = null_turn > real_turn
    if direction == "greater":
        anti = more
    elif direction == "less":
        anti = not more
    else:
        anti = not math.isfinite(null_centre) or (null_centre > 0 if more else null_centre < 0)
    head = (f"the null runs turn over {null_turn:.3f} a decision (one-way) against {real_turn:.3f} for the real "
            f"run: on net returns the null pays {'more' if more else 'fewer'} costs than the real run, which moves "
            f"its net t {'down' if more else 'up'} (null centre {null_centre:.2f}); for the registered direction "
            f"({direction}) the net p is ")  # fmt: skip
    if anti:
        return Disclosure(NET_ANTICONSERVATIVE, head + "anti-conservative: the net p beside it (p_net) is not to "
                          "be trusted; the decision compares on gross returns")  # fmt: skip
    return Disclosure("null_net_conservative", head + "conservative: the net p beside it (p_net) loses power, not "
                      "size; the decision compares on gross returns")  # fmt: skip


def combined_null_p(*reports: NullReport) -> float:
    """The null leg's p of the decision rule [OURS]: the largest p of the legs run (both must pass), each leg's
    compared p (``NullReport.p``: on gross returns for a strategy-return quantity, ``NULL_COMPARED_ON``).
    A leg ``not_run`` (not applicable, or off in the sheet) is left out; a leg ``refused`` or
    ``not_enough_data``, or no leg run, gives NaN (the leg cannot pass). A net-bias disclosure
    (``null_net_anticonservative``, ``null_net_conservative``) bears on ``p_net`` only and does not block the leg.
    A consumer tests the result with ``math.isfinite(p) and p <= level``: a NaN compares false both ways."""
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
    """One null draw: its index (the offset for the time shift), a label (``relabel:<b>``, ``offset:<o>``, or
    ``random-text:<b>``, the draw's input variant), the registered t (``NULL_STATISTIC``), the raw estimate, the
    gross t (``gross_returns``; ``None`` without a rerun or for ``signal_link``), the null run's turnover (likewise)
    and the number of decisions whose skip differs from the real run's. ``same_as_real``: the draw's predictions
    equal the real run's at every decision (a random-text draw that never reached the text). ``bankrupt`` is
    ``None`` for a draw whose rerun never reached zero equity, else ``truncated`` (floored under ``on_bankrupt:
    stop``, its statistics cut at its own bankruptcy session), ``no_t`` (likewise, with no registered net t left:
    the report scores
    it as the worst value in the tested direction, ``null_score``) or ``continued`` (``on_bankrupt: continue``:
    the booked path kept). The draw holds what was computed (NaN without a t), as its checkpoint line and the
    report's ``draws_detail`` do: only the p reads a ``no_t`` draw as ``WORST_VALUE[tail]`` (``null_score``), so a
    reader recomputing the p from a written report applies that rule (the JSON writes NaN as null).
    ``seconds`` (the draw's wall time) does not enter equality: draws are compared by what they computed."""

    draw: int
    label: str
    statistic: float
    estimate: float
    statistic_gross: float | None
    turnover: float | None
    skipped_differ: int
    same_as_real: bool = False
    bankrupt: Literal["truncated", "no_t", "continued"] | None = None
    seconds: float = field(default=0.0, compare=False)


@dataclass(frozen=True)
class NullReport:
    """A null leg. ``status`` is ``done``, ``not_run``, ``refused`` or ``not_enough_data`` (the compared observed
    statistic has no t; for the time shift also too few independent shifts). ``compared_on`` says what the leg
    compares: ``gross`` for a strategy-return quantity (``NULL_COMPARED_ON``: the HAR t on ``gross_returns``, the
    real run's and each draw's ``statistic_gross``), ``signal`` for ``signal_link``. ``p`` is the empirical p of
    ``observed`` (the compared t of the real run) against the draws' compared t (Phipson and Smyth, the tail of the
    registered direction), ``n_used`` and ``n_nan`` its counts, ``mc_se`` its Monte Carlo SE (``None`` for the
    time shift's enumeration). ``observed_net`` and ``p_net`` are the same on net returns (the registered t and
    each draw's ``statistic``), reported beside it for a strategy-return quantity, ``None`` for ``signal_link``.
    ``reruns`` says
    whether each draw reran construction and accounting; ``n_independent`` is the time shift's ``T_d // g``.
    ``details`` holds the median scored names of a ``null_p_floor_above_level`` (``floor_names``), the time shift's ``min_independent`` (the sheet's, read by the decision) and its mask counts: ``shift_mask_differs`` (offsets), ``shift_nan_cells`` and
    ``shift_nan_share`` (the cells with a finite real score and a NaN shifted one, over all offsets).

    On net returns the p of a rerun quantity carries the null's own turnover: the null's reassignments usually add
    turnover, so its draws pay more costs than the real run and its net t sits lower. The bias is disclosed with
    both turnovers, by the registered direction: ``null_net_anticonservative`` where it makes the net p
    anti-conservative (``greater`` with more null turnover; ``less`` or ``two_sided`` with less), else
    ``null_net_conservative``. Either bears on ``p_net`` only: ``p`` compares on gross returns."""

    kind: Literal["relabel", "time_shift", "random_text"]
    status: Literal["done", "not_run", "refused", "not_enough_data"]
    compared_on: Literal["gross", "signal"]
    draws: int
    n_used: int
    n_nan: int
    observed: float
    observed_net: float | None
    p: float
    p_net: float | None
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
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in (
            "kind", "status", "compared_on", "draws", "n_used", "n_nan", "observed", "observed_net", "p", "p_net", "mc_se",
            "tail", "real_turnover", "null_turnover_mean", "n_independent", "seconds", "workers", "reruns")}  # fmt: skip
        d["statistic"] = NULL_STATISTIC
        d["disclosures"] = [
            {"code": x.code, "message": x.message, "count": x.count} for x in self.disclosures
        ]
        d["draws_detail"] = [asdict(x) for x in self.draws_detail]
        d["details"] = dict(self.details)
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
    relabel_map: str = "first_return"  # RELABEL_MAP when built (a spawned worker reads no global)
    kind: str = "relabel"
    universes: dict[int, tuple] | None = None
    span: tuple[int, int] | None = None
    one: Any = None  # the one-entity signal link's inputs (``inference._OneEntity``)
    one_x: np.ndarray | None = None  # its real score path, one value per decision
    text: tuple | None = None  # the random-text path's (dim, unigram pool, text sources)
    shared_cache: Any = None  # a test hook: the random-text draws use this cache (serial runs only)


_G: dict[str, Any] = {}


def _payload(
    sheet, catalog, real: BacktestResult, quantity: str, bench: BacktestResult | None, kind: str = "relabel",
    shared_cache=None, text_spec: tuple | None = None,
) -> _Payload:  # fmt: skip
    """The signal-link path carries no ``PreparedRun`` (it never reruns), only the precomputed IC decisions (or,
    for the time shift on one entity, the entity's returns and score path); the random-text path carries the
    ``PreparedRun`` and the draws' text spec (computed once)."""
    from quant_lab.backtest.inference import (
        _calendar,
        _one_entity_inputs,
        _one_entity_scores,
        _universe_entities,
    )

    if kind == "random_text":
        return _Payload(sheet, catalog, real.prepared, dict(real.predictions), _skipped(real), [], int(sheet.seed),
                        quantity, bench, None, kind=kind, text=text_spec or _random_text_spec(sheet, catalog),
                        shared_cache=shared_cache, relabel_map=RELABEL_MAP)  # fmt: skip
    link = quantity == "signal_link"
    one = link and len(_universe_entities(real)) == 1
    skipped = _skipped(real)
    pl = _Payload(sheet, catalog, None if link else real.prepared, dict(real.predictions), skipped,
                  _scored_names(real.predictions), int(sheet.seed), quantity, bench,
                  _ic_plan(real, by_universe=kind == "time_shift") if link and not one else None, kind=kind,
                  relabel_map=RELABEL_MAP)  # fmt: skip
    if kind == "relabel" and link and not one:  # the batched relabelling draws read name indices
        from quant_lab.backtest.inference import IC_MIN_NAMES

        S, mask, skip, row, col = _ic_arrays(real)
        pl.ic_arrays = (S, mask, skip)
        pl.ic_index = {row[it[0]]: (it[1], np.array([col[e] for e in it[2]], dtype=np.intp), it[4], it[5])
                       for it in pl.ic if it is not None and len(it[2]) >= IC_MIN_NAMES}  # fmt: skip
    if kind == "time_shift":
        pl.universes = _universes(real)
        pl.span = _scored_span(real)
    if one:  # cut at the decisions a decision series keeps, as the observed series is (``_one_entity_xy``)
        from quant_lab.backtest.inference import _OneEntity, live_decisions

        n = live_decisions(real)
        entity, oe = _one_entity_inputs(real, _calendar(real, None))
        pl.one = _OneEntity(*(None if a is None else a[:n] for a in (oe.returns, oe.spans_fill, oe.partial,
                                                                     oe.after, oe.delisted)))  # fmt: skip
        pl.one_x = _one_entity_scores(real, entity)[:n]
    return pl


WORKER_ORPHAN_POLL = 0.5
"""Seconds between a pool worker's checks that its parent is alive (``_init``): a worker whose parent died (a
SIGKILL leaves no time to stop the pool) exits within about this delay."""


def _exit_when_orphaned(parent: int) -> None:
    while os.getppid() == parent:
        time.sleep(WORKER_ORPHAN_POLL)
    os._exit(1)


def _init(payload: _Payload, parent: int | None = None) -> None:
    """A pool worker's initializer: the payload, one BLAS thread, and a daemon thread that ends the worker when its
    parent dies [OURS: a forked worker would otherwise run its draw to the end; it no longer holds the run lock,
    ``jobs.run_lock``, either way]."""
    _G["payload"] = payload
    _G["limits"] = one_blas_thread()  # one BLAS thread per worker, held for its life
    _G["limits"].__enter__()
    # the parent's pid comes from the parent: read here, a parent killed before this runs would give the reaper's
    threading.Thread(target=_exit_when_orphaned, args=(os.getppid() if parent is None else parent,),
                     daemon=True).start()  # fmt: skip


def _t(sheet, res, series, bench) -> tuple[float, float]:
    from quant_lab.backtest.inference import registered_inference

    inf = registered_inference(sheet, res, series, benchmark=bench)
    return float(inf.t), float(inf.estimate)


def _stat(sheet, res, bench) -> tuple[float, float]:
    from quant_lab.backtest.inference import statistic_series

    return _t(sheet, res, statistic_series(sheet, res, benchmark=bench), bench)


def _ic_plan(real: BacktestResult, by_universe: bool = False) -> list:
    """Per decision, the names entering the rank IC and their next-period returns, as ``_ic_series`` selects them
    (a selection by name only); ``None`` for a decision without an IC, a decision after the close of the
    bankruptcy session included. The names are those with a finite real score (the relabelling keeps the real NaN
    mask), or with ``by_universe`` every name of the decision's universe (the time shift moves the mask:
    ``_ic_stat`` drops the names whose null score is NaN)."""
    from quant_lab.backtest.inference import _calendar, _windows, bankruptcy_close

    w = _windows(real, _calendar(real, None))
    cols = {e: j for j, e in enumerate(w.names)}
    universes = _universes(real)
    skipped = {d for d, s in _skipped(real).items() if s}
    plan: list = []
    last = len(real.decisions) - 1
    cut = bankruptcy_close(real)  # the decisions after the bankruptcy session leave, as in ``_ic_series``
    for k, d in enumerate(real.decisions):
        p = real.predictions.get(d.index)
        if k == last or d.index in skipped or p is None or (cut is not None and d.at > cut):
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


def _donor_arrays(mask: np.ndarray, skip: np.ndarray, perms: np.ndarray, mode: str | None = None):
    """``_donor_maps`` on name indices for several draws at once (rows of ``perms``: the draws' ``_orders``; names
    sorted, so index order is id order): yields ``(row, donor)`` per decision not skipped, ``donor[b, r]`` the
    donor of scored receiver ``r`` in draw ``b`` (-1 for an unscored name)."""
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
        cols = np.flatnonzero(m)
        if cols.size:
            d = perms[:, cols].copy()  # each scored receiver's image, then followed along the cycle
            open_ = ~m[d]
            while open_.any():  # ends: every receiver is on its own cycle
                bi, ci = np.nonzero(open_)
                d[bi, ci] = perms[bi, d[bi, ci]]
                open_[bi, ci] = ~m[d[bi, ci]]
            donor[:, cols] = d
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


def _ic_draws(pl: _Payload, bs: list[int]) -> list[tuple[float, float]]:
    """The signal-link draws ``bs`` on arrays: ``_donor_arrays`` (``relabel_step``'s map on name indices, all
    draws at once) and ``_ic_stat``'s arithmetic, without building predictions."""
    from quant_lab.backtest.inference import StatisticSeries

    S, mask, skip = pl.ic_arrays
    n = len(pl.names)
    perms = np.array([_orders(n, pl.seed, b) for b in bs], dtype=np.intp).reshape(len(bs), n)
    idx = pl.ic_index
    vals: dict[int, np.ndarray] = {}
    for k, donor in _donor_arrays(mask, skip, perms, pl.relabel_map):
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
                if why and d < x.size:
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
    t0 = time.perf_counter()
    if pl.kind == "time_shift":
        x = _shift_draw(pl, b)
    elif pl.kind == "random_text":
        x = _random_text_draw(pl, b)
    else:
        x = _relabel_draw(pl, b)
    return replace(x, seconds=time.perf_counter() - t0)


def _relabel_draw(pl: _Payload, b: int) -> NullDraw:
    label = f"relabel:{b}"
    if pl.quantity == "signal_link":
        ((t, est),) = _ic_draws(pl, [b])
        return NullDraw(b, label, t, est, None, None, 0)
    replay = _relabel(pl.predictions, pl.skipped, pl.names, pl.seed, b, pl.relabel_map)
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
    return NullDraw(b, label, t, est, tg, turnover, differ, same, _bankrupt_kind(res, t))


def _bankrupt_kind(res: BacktestResult, t: float) -> str | None:
    """``NullDraw.bankrupt`` of a draw's rerun ``res`` with registered t ``t``: ``no_t`` when the registered net t
    is NaN (fewer than ``INFERENCE_MIN_N`` observations before the bankruptcy); the gross t of the same cut series
    is then NaN too."""
    bk = res.bankruptcy
    if bk is None:
        return None
    if bk.mode == "continue":
        return "continued"
    return "no_t" if math.isnan(t) else "truncated"


WORST_VALUE = {"positive": -math.inf, "negative": math.inf, "abs": 0.0}
"""The statistic a draw bankrupt before it has a t takes when the p is computed, by tail [OURS]: the worst value in
the tested direction (``-inf`` for ``greater``, ``+inf`` for ``less``, 0 for the two-sided |t|). Such a draw never
counts as at least as extreme as the observed value, and it stays in the denominator rather than being dropped
as a NaN draw, so the p is lower than with the draw dropped: the rule favours the strategy, it is not the
conservative side. It is still a valid test: the real run and every draw go through the same path functional
(floor at the bankruptcy, cut statistic, the worst value without a t), so they stay exchangeable under the null,
and a real run that goes bankrupt is never attainable (``degraded_reasons`` ``bankrupt``), so the rule never
rescues a strategy that went bankrupt itself."""


def null_score(draw: NullDraw, tail: str) -> NullDraw:
    """``draw`` as the p reads it: a draw bankrupt with no t (``bankrupt == "no_t"``) takes ``WORST_VALUE[tail]``
    as its statistic and, when it has one, its gross statistic; any other draw is returned as it is."""
    if draw.bankrupt != "no_t":
        return draw
    w = WORST_VALUE[tail]
    return replace(draw, statistic=w, statistic_gross=None if draw.statistic_gross is None else w)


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


IC_BATCH = 50
"""Signal-link draws computed together (a speed setting: a draw's value does not depend on its batch)."""


def _draw_chunk(pl: _Payload, bs: list[int]) -> list[NullDraw]:
    """Draws ``bs``: the relabelling's signal-link draws together (``_ic_draws``, each draw's ``seconds`` the
    batch's share), every other draw on its own."""
    if pl.kind == "relabel" and pl.ic_index is not None:
        t0 = time.perf_counter()
        out = _ic_draws(pl, bs)
        each = (time.perf_counter() - t0) / max(len(bs), 1)
        return [NullDraw(b, f"relabel:{b}", t, est, None, None, 0, seconds=each)
                for b, (t, est) in zip(bs, out, strict=True)]  # fmt: skip
    return [_one_draw(pl, b) for b in bs]


def _worker_chunk(bs: list[int]) -> list[NullDraw]:
    return _draw_chunk(_G["payload"], bs)


# --- the checkpoint -------------------------------------------------------------------------------------------


def _checkpoint_head(sheet, real: BacktestResult, kind: str, observed: float) -> dict:
    """The head binding a checkpoint: the sheet, the data, the model code, the real predictions
    (``search.replay_hash``), the null (and for the relabelling its map), its statistic, the observed value, the
    null's own revision (``NULL_REVISION``) and numpy's version, as JSON reads them back."""
    from quant_lab.backtest.search import replay_hash

    m = sheet.signal.model
    code = json_safe(model_code_version(build_model(m.name, m.version, m.params)))
    head = {"schema": NULL_CHECKPOINT_SCHEMA, "sheet_hash": sheet_hash(sheet), "kind": kind,
            "data_fingerprint": real.data_fingerprint, "statistic": NULL_STATISTIC, "model_code_version": code,
            "predictions_sha256": replay_hash(real.predictions), "observed": observed}  # fmt: skip
    if kind == "relabel":
        head["map"] = RELABEL_MAP
    head["null_revision"] = NULL_REVISION
    head["numpy"] = np.__version__  # its generator draws the permutations and the random text
    return json.loads(json.dumps(json_safe(head), sort_keys=True))


_DRAW_KEYS = frozenset(f.name for f in fields(NullDraw)) | {"schema"}
_LABELS = {"relabel": "relabel:{}", "time_shift": "offset:{}", "random_text": "random-text:{}"}


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any, none: bool = False) -> bool:
    return (v is None and none) or (isinstance(v, int | float) and not isinstance(v, bool))


def _typed(x: Mapping[str, Any]) -> bool:
    """A draw line's types: ``draw`` and ``skipped_differ`` integers, ``label`` a string, ``same_as_real`` a
    boolean, ``bankrupt`` null or one of its codes, the statistics numbers or null (NaN is written as null)."""
    return (_is_int(x["draw"]) and _is_int(x["skipped_differ"]) and isinstance(x["label"], str)
            and isinstance(x["same_as_real"], bool) and _is_num(x["seconds"])
            and x["bankrupt"] in (None, "truncated", "no_t", "continued")
            and all(_is_num(x[k], none=True) for k in ("statistic", "estimate", "statistic_gross", "turnover")))  # fmt: skip


def _bad_checkpoint(path: Path, why: str) -> QuantLabError:
    return QuantLabError("bad_checkpoint", f"the checkpoint {path.name!r} {why}: remove it")


def _head_line(head: dict) -> bytes:
    """The head as ``_write_checkpoint_line`` writes it (without its newline)."""
    return json.dumps(json_safe(head), sort_keys=True).encode("utf-8")


def _read_checkpoint(path: Path, head: dict, kind: str) -> dict[int, NullDraw]:
    """The draws of a checkpoint whose head is ``head``. Refused (``[bad_checkpoint]``), the file left as it is: an
    unreadable head (not UTF-8, not JSON), or one of another sheet, data, model code, real run, null or null
    revision (``NULL_REVISION``, numpy); bytes that are not UTF-8; a draw line that is not a
    ``quant-lab/null-draw/v1`` line with every field, or whose label is not its draw's (``relabel:<b>``,
    ``offset:<o>``, ``random-text:<b>``); an unreadable line before the last; one draw written twice with other
    values. Only once the whole file is checked is a write cut by a kill healed: a torn last line (no newline) or
    an unreadable last line is cut off the file, so the next line is appended on a line of its own, and that draw
    reruns. A file holding only a torn copy of this head is emptied (the leg starts afresh)."""
    if not path.exists():
        return {}
    raw = path.read_bytes()
    keep = raw[: raw.rfind(b"\n") + 1]  # the complete lines; the rest is a torn last line
    if not keep:
        if raw and not _head_line(head).startswith(raw):
            raise _bad_checkpoint(path, "has an unreadable head")
        if raw:
            os.truncate(path, 0)
        return {}
    try:
        text = keep.decode("utf-8")
    except UnicodeDecodeError:
        raise _bad_checkpoint(path, "is not UTF-8 text") from None
    lines = text.splitlines()
    try:
        first = json.loads(lines[0])
    except json.JSONDecodeError:
        raise _bad_checkpoint(path, "has an unreadable head") from None
    if first != head:
        raise _bad_checkpoint(
            path, "belongs to another sheet, data, model code, real run, null or null revision"
        )
    out: dict[int, NullDraw] = {}
    last = max((n for n, ln in enumerate(lines) if ln.strip()), default=0)
    for n, ln in enumerate(lines[1:], start=1):
        if not ln.strip():
            continue
        try:
            x = json.loads(ln)
        except json.JSONDecodeError:
            if n == last:  # a line cut by a kill: cut off below, and that draw reruns
                keep = keep[: keep.rfind(ln.encode("utf-8"))]
                continue
            raise _bad_checkpoint(path, f"line {n + 1} is unreadable (not the last line)") from None
        if (
            not isinstance(x, dict)
            or set(x) != _DRAW_KEYS
            or x["schema"] != NULL_DRAW_SCHEMA
            or not _typed(x)
        ):
            raise _bad_checkpoint(path, f"line {n + 1} is not a null draw")
        if x["label"] != _LABELS[kind].format(x["draw"]):
            raise _bad_checkpoint(path, f"line {n + 1} labels draw {x['draw']} {x['label']!r}")
        x.pop("schema")
        for k in ("statistic", "estimate"):
            x[k] = math.nan if x[k] is None else x[k]
        draw = NullDraw(**x)
        seen = out.get(draw.draw)
        if seen is not None and not _same_draw(seen, draw):
            raise _bad_checkpoint(path, f"line {n + 1} writes draw {draw.draw} again with other values")
        out[draw.draw] = draw
    if keep != raw:  # keep is a prefix of raw: a truncate, so a kill while healing loses no kept line
        os.truncate(path, len(keep))
    return out


def _same_draw(a: NullDraw, b: NullDraw) -> bool:
    """Equal draws, NaN equal to NaN (``seconds`` aside)."""
    return json.dumps(json_safe(asdict(replace(a, seconds=0.0))), sort_keys=True) == json.dumps(
        json_safe(asdict(replace(b, seconds=0.0))), sort_keys=True
    )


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


def _timing_disclosure(sheet: StrategySheet, exposure_sd: float | None) -> Disclosure | None:
    """``timing_not_tested`` for a relabelling: on the realised variation of the net exposure when the caller gives
    it (``exposure_sd`` above ``NET_EXPOSURE_VARIES_SD``), else on the rule name (``_TIMING_RULES``); a
    non-finite ``exposure_sd`` reads as not given [OURS: the rule name then decides, as before]."""
    tail = ("the relabelling null holds each date's scores fixed as a set, so it tests the cross-sectional "
            "assignment, not the timing")  # fmt: skip
    if exposure_sd is not None and math.isfinite(float(exposure_sd)):
        sd = float(exposure_sd)
        if sd <= NET_EXPOSURE_VARIES_SD:
            return None
        return Disclosure("timing_not_tested", f"the book's net exposure varies across decisions (standard deviation "
                          f"{sd:.2g} of the targets' net weights, above {NET_EXPOSURE_VARIES_SD:g}): it also times "
                          f"the market, and {tail}")  # fmt: skip
    if sheet.portfolio.rule not in _TIMING_RULES:
        return None
    return Disclosure("timing_not_tested", f"the {sheet.portfolio.rule!r} rule also times the market: {tail}")


def _run_null(
    sheet: StrategySheet,
    catalog,
    real: BacktestResult,
    *,
    kind: str,
    draws: int | None = None,
    workers: int = 1,
    progress: Callable[[int, int], None] | None = None,
    checkpoint: Path | None = None,
    out_dir: Path | None = None,
    shared_cache=None,
    caller_status: bool = False,
    exposure_sd: float | None = None,
    probe: bool = False,
) -> NullReport:
    """The ``kind`` null of ``real`` (a complete run of ``sheet`` on ``catalog``).

    ``kind="relabel"`` takes ``draws`` draws, seeded by their index (``sheet.seed``, ``RELABEL_STREAM``).
    ``kind="time_shift"`` enumerates the offsets in ``[g, T_d - g]`` (``shift_gap``, ``shift_offsets``; at most
    ``evaluation.nulls.time_shift.max_offsets``, evenly spaced with both ends kept, ``time_shift_offsets_thinned``),
    each a draw labelled ``offset:<o>``, so ``draws`` stays ``None``; ``n_independent = T_d // g`` below
    ``evaluation.nulls.time_shift.min_independent``, fewer offsets than that, or fewer offsets with a t, give
    ``not_enough_data``; a time-shift parameter off its default is disclosed (``time_shift_parameters_changed``);
    ``p`` is the enumeration's ``(1 + #{at least as extreme}) / (1 + |O|)``, ``|O|`` the offsets used, with no Monte
    Carlo SE (``mc_se`` None).
    The relabelling and the time shift:

    - a strategy-return quantity (excess return, alpha, active return): one replay through ``real.prepared`` per
      draw; the p compares the gross statistic (``gross_returns``, ``NULL_COMPARED_ON``), the net p beside it
      (``p_net``); the null runs' turnover;
    - ``signal_link``: no rerun, the rank IC of the null scores on the real next-period returns (on one entity, the
      Amihud-Hurvich t of the shifted score path).

    ``kind="random_text"`` (the sheet's ``random_text_draws``, else ``draws``, is the caller's choice): one run per
    draw with ``random_text_inputs(sheet, catalog, b)`` (predictions recomputed, its own variant, a fresh cache)
    booked through ``real.prepared``; a strategy-return quantity also gets the gross statistic and the turnover.
    A sheet without the leg (``needs_random_text`` false) gives ``status="not_run"``, disclosed
    (``random_text_not_applicable``, or ``random_text_off``).

    ``workers > 1`` runs the draws in a process pool (``NULL_START_METHOD``, one BLAS thread per worker, the
    payload sent once per worker); the draws are ordered by index and do not depend on ``workers``.
    ``progress(done, total)`` is called as draws finish; ``checkpoint`` (a file) keeps one line per finished
    draw, and a rerun on the same sheet, data and null reuses them. ``out_dir`` (a run directory) puts the
    checkpoint at ``nulls/<kind>.jsonl`` unless ``checkpoint`` is given, and, for ``random_text`` and ``time_shift``, writes
    the status (``running``, phase ``kind``, done/total) as draws finish, then writes back the status found
    before (``completed``/``done`` when there was none, or when it is this leg's own phase left by a failed or
    killed run of it; with ``lock_held`` the caller owns that status and gets it back); a draw that raises writes ``failed`` and re-raises. A
    random-text draw whose scores equal the real run's at every decision refuses the leg (``status="refused"``,
    disclosure ``null_identity``): the model does not read the text through the input services. ``shared_cache`` is a test hook: the
    random-text draws use that cache (serial only). The relabelling of one entity, or where every decision has
    fewer than ``RELABEL_MIN_SCORED`` scored names, is the identity: ``status="refused"``, disclosure
    ``null_identity``, as the random text's. A relabelling of a book that times the market discloses
    ``timing_not_tested``: ``exposure_sd`` (the standard deviation of the targets' net weights, ``evaluate`` passes
    ``exposure_of(...)["sd_decision"]``) above ``NET_EXPOSURE_VARIES_SD``, or, without it, a rule of
    ``_TIMING_RULES`` (``threshold``, ``score``, ``slots``). Refused: ``[random_text_no_source]`` (a text model
    naming no ``text_source`` or ``vector_source``), ``[not_yet_supported]`` (another
    kind), ``[bad_option]`` (a run of another sheet, a cut run, ``workers`` below 1, ``draws`` below 1 for the
    relabelling and the random text, ``draws`` given for the time shift, a shared cache with ``workers > 1`` or
    outside the random text)."""
    t0 = time.perf_counter()
    if kind not in NULL_KINDS:
        raise QuantLabError(
            "not_yet_supported", f"the {kind!r} null is not supported yet ({', '.join(NULL_KINDS)})"
        )
    if kind != "time_shift" and (isinstance(draws, bool) or not isinstance(draws, int) or draws < 1):
        raise QuantLabError("bad_option", f"draws must be an integer of at least 1, got {draws!r}")
    if kind == "time_shift" and draws is not None:
        raise QuantLabError("bad_option", "the time shift enumerates every offset: leave draws unset (None)")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise QuantLabError("bad_option", f"workers must be an integer of at least 1, got {workers!r}")
    if shared_cache is not None and (kind != "random_text" or workers > 1):
        raise QuantLabError("bad_option", "shared_cache is a serial random-text test hook (workers=1)")
    if real.sheet_hash != verified_sheet_hash(sheet):
        raise QuantLabError("bad_option", "the real run is of another sheet: pass the sheet it ran")
    if real.prepared is None or not real.prepared.complete or real.equity is None:
        raise QuantLabError(
            "bad_option", "the null needs a complete real run (not cut by stop_after or stop_at)"
        )
    quantity, direction = _quantity(sheet)
    tail = _TAIL[direction]
    strategy = quantity != "signal_link"
    compared_on = NULL_COMPARED_ON if strategy else "signal"
    text = kind == "random_text"
    reruns = strategy or text
    disclosures: list[Disclosure] = []
    threshold = float(sheet.hypothesis.threshold) if sheet.hypothesis is not None else 0.0
    if threshold != 0.0:
        disclosures.append(Disclosure("null_tests_zero_not_threshold", "the null leg tests that a signal exists (the "
                                      "draws carry no effect at all, so its null is an effect of 0); the analytic "
                                      f"leg tests the threshold {threshold:g}"))  # fmt: skip
    sizes: list[int] = []
    if text:
        if not needs_random_text(sheet):
            off = sheet.evaluation.nulls.random_text == "off"
            code = "random_text_off" if off else "random_text_not_applicable"
            why = ("evaluation.nulls.random_text is off" if off
                   else "the model reads no text (documents or vectors)")  # fmt: skip
            return NullReport(kind, "not_run", compared_on, draws, 0, 0, math.nan, None, math.nan, None, math.nan,
                              tail, None,
                              None, None, time.perf_counter() - t0, 1, False,
                              (*disclosures, Disclosure(code, f"no random-text leg: {why}")))  # fmt: skip
        text_spec = _random_text_spec(sheet, catalog)  # [random_text_no_source] before any work
    else:
        text_spec = None
    if kind == "relabel":
        universe = {e for dl in real.decision_lines for e in dl["universe"]}
        sizes = [sum(1 for v in p.scores.values() if _finite(v)) for p in real.predictions.values()]
        why = None
        if len(universe) <= 1:
            why = "one entity: the relabelling null is the identity (use time_shift)"
        elif not sizes or max(sizes) < RELABEL_MIN_SCORED:
            why = f"every decision has fewer than {RELABEL_MIN_SCORED} scored names: the relabelling is the identity"
        if why is not None:  # refused as the random text's identity is: a report, no draw, no p
            return NullReport(kind, "refused", compared_on, draws, 0, 0, math.nan, None, math.nan, None, math.nan,
                              tail, None,
                              None, None, time.perf_counter() - t0, 1, False,
                              (*disclosures, Disclosure("null_identity", f"{why} (refused)")))  # fmt: skip
    bench = None
    if quantity in ("alpha", "active_return"):
        from quant_lab.backtest.inference import benchmark_run

        bench = real.benchmark if real.benchmark is not None else benchmark_run(sheet, catalog, real=real)
    # the observed statistic: the registered t of the real run
    from quant_lab.backtest.inference import statistic_series

    series = real.statistic if real.statistic is not None else statistic_series(sheet, real, benchmark=bench)
    registered_t, _ = _t(sheet, real, series, bench)
    # the compared statistic (NULL_COMPARED_ON): gross for a strategy-return quantity, the net t beside it
    observed = _stat(sheet, _gross_view(real), bench)[0] if strategy else registered_t
    observed_net = registered_t if strategy else None
    real_turnover = _turnover(real) if strategy else None
    timing = _timing_disclosure(sheet, exposure_sd) if kind == "relabel" else None
    if timing is not None:
        disclosures.append(timing)
    degenerate = sum(1 for n in sizes if n < RELABEL_MIN_SCORED) if kind == "relabel" else 0
    if degenerate:
        disclosures.append(Disclosure("relabel_identity_decisions", f"{degenerate} decision(s) with fewer than "
                                      f"{RELABEL_MIN_SCORED} scored names: the relabelling is the identity there",
                                      degenerate))  # fmt: skip
    floor_names = None
    if kind == "relabel":
        median = int(
            np.median([n for n in sizes if n])
        )  # over the decisions with a score (not skips, warm-up)
        floor = null_p_floor(median, draws)
        if floor >= NULL_LEVEL:
            floor_names = median
            disclosures.append(Disclosure("null_p_floor_above_level", f"the smallest p this null can give is "
                                          f"about {floor:.3g} ({draws} draws, a median of {median} "
                                          f"scored names a decision), not below {NULL_LEVEL}: it cannot reject"))  # fmt: skip
    if strategy:
        disclosures.append(Disclosure("null_gross_from_net", "the null's gross statistic adds each session's costs "
                                      "back to the net run's return; it is not a zero-cost rerun (sizing on the "
                                      "net path)"))  # fmt: skip

    keys: list[int] = [] if kind == "time_shift" else list(range(draws))
    n_independent = None
    need = int(sheet.evaluation.nulls.time_shift.min_independent)
    skipped = _skipped(real)
    span = None
    if kind == "time_shift":
        disclosures.append(Disclosure("stationarity_assumed", "the time shift compares the real alignment of scores "
                                      "and returns with circularly shifted ones: it assumes the joint process is "
                                      "stationary, so that every offset is a draw of the same law"))  # fmt: skip
        changed = _time_shift_changed(sheet.evaluation.nulls.time_shift)
        if changed is not None:
            disclosures.append(changed)
        span = _scored_span(real)
        if span is not None:
            t_d = span[1] - span[0] + 1
            g = shift_gap(sheet, real).g_decisions
            n_independent = t_d // g
            if span != (0, len(real.decisions) - 1):
                out = len(real.decisions) - t_d
                disclosures.append(Disclosure("shift_span", f"{out} decision(s) outside the scored span (before "
                                              "the first or after the last finite score, or after the bankruptcy "
                                              "session) are not shifted",
                                              out))  # fmt: skip
            every = len(shift_offsets(g, t_d))
            if n_independent >= need and every >= need:
                keys = shift_offsets(g, t_d, sheet.evaluation.nulls.time_shift.max_offsets)
                if len(keys) < every:
                    disclosures.append(Disclosure("time_shift_offsets_thinned", f"{len(keys)} of the {every} "
                                                  "offsets are used, evenly spaced with both ends kept "
                                                  "(evaluation.nulls.time_shift.max_offsets)", every))  # fmt: skip
    total = len(keys)

    def report(status: str, detail: list[NullDraw], used_workers: int) -> NullReport:
        # the draws stay as computed (NaN without a t); only the p reads a "no_t" draw as the worst value
        scored = [null_score(d, tail) for d in detail]
        compared = [d.statistic_gross if strategy else d.statistic for d in scored]
        p, n_used, n_nan = _empirical(compared, observed, tail) if detail else (math.nan, 0, 0)
        p_net = None
        if strategy:
            p_net = _empirical([d.statistic for d in scored], observed_net, tail)[0] if detail else math.nan
        skips = sum(1 for d in detail if d.skipped_differ)
        disc = list(disclosures)
        if skips:
            disc.append(Disclosure("null_skips_differ", f"{skips} null draw(s) skipped other decisions than the "
                                   "real run (equity depleted on another path)", skips))  # fmt: skip
        if n_nan:
            disc.append(
                Disclosure("null_draws_nan", f"{n_nan} null draw(s) gave no t: left out of the p", n_nan)
            )
        bk = Counter(d.bankrupt for d in detail if d.bankrupt is not None)
        if bk:
            parts = (
                [f"{bk['truncated']} kept their statistic cut at their own bankruptcy"]
                if bk["truncated"]
                else []
            )
            if bk["no_t"]:
                parts.append(
                    f"{bk['no_t']} had no t left and count as the worst value in the tested direction"
                )
            if bk["continued"]:
                parts.append(f"{bk['continued']} kept their booked path (on_bankrupt continue)")
            n_bk = sum(bk.values())
            disc.append(Disclosure("null_draws_bankrupt", f"{n_bk} null draw(s) went bankrupt: "
                                   + "; ".join(parts), n_bk))  # fmt: skip
        details: dict[str, Any] = {"min_independent": need} if kind == "time_shift" else {}
        if floor_names is not None:
            details["floor_names"] = floor_names
        if kind == "time_shift" and detail:
            moved, lost, cells = _mask_differs(real.predictions, _universes(real), skipped, span,
                                               [d.draw for d in detail])  # fmt: skip
            share = lost / cells if cells else 0.0
            details.update(shift_mask_differs=moved, shift_nan_cells=lost, shift_nan_share=share)
            if moved:
                disc.append(Disclosure("shift_mask_differs", f"{moved} offset(s) give another NaN mask than the "
                                       "real scores (a name absent or unscored at the source decision gets NaN)",
                                       moved))  # fmt: skip
            if lost:
                disc.append(Disclosure("shift_nan_cells", f"{share:.1%} of the (decision, name) cells with a finite "
                                       "real score get a NaN shifted score, over all offsets (the name is absent or "
                                       "unscored at the source decision)", lost))  # fmt: skip
        if kind == "time_shift" and status == "done" and n_used < need:
            status, p, p_net = "not_enough_data", math.nan, None if p_net is None else math.nan
            disc.append(Disclosure("shift_too_few_finite", f"only {n_used} offset(s) gave a t: fewer than "
                                   f"{need}, so no p", n_used))  # fmt: skip
        turns = [d.turnover for d in detail if d.turnover is not None]
        null_turn = float(np.mean(turns)) if turns else None
        if null_turn is not None and real_turnover is not None:
            stats_ = [d.statistic for d in detail if d.statistic is not None and math.isfinite(d.statistic)]
            centre = float(np.mean(stats_)) if stats_ else math.nan
            nd = _net_disclosure(null_turn, real_turnover, direction, centre)
            if nd is not None:
                disc.append(nd)
        n_draws = len(keys) if kind == "time_shift" else draws
        se = None if kind == "time_shift" else mc_se(p, n_used)
        return NullReport(
            kind, status, compared_on, n_draws, n_used, n_nan, observed, observed_net, p, p_net, se, tail, real_turnover,
            null_turn, n_independent, time.perf_counter() - t0, used_workers, reruns,
            tuple(disc), detail, details,
        )  # fmt: skip

    if math.isnan(observed) or (kind == "time_shift" and not keys):  # no compared t: no p
        return report("not_enough_data", [], 1)
    if probe:  # time_one_draw: the first draw (or offset) alone, serial, nothing written
        keys, total, checkpoint, out_dir, workers = keys[:1], 1, None, None, 1
    payload = _payload(sheet, catalog, real, quantity, bench, kind, shared_cache, text_spec)
    if out_dir is not None and checkpoint is None:
        checkpoint = Path(out_dir) / "nulls" / f"{kind}.jsonl"
    done: dict[int, NullDraw] = {}
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        head = _checkpoint_head(sheet, real, kind, registered_t)
        wanted = set(keys)
        done = {b: x for b, x in _read_checkpoint(checkpoint, head, kind).items() if b in wanted}
        if (
            strategy
        ):  # a checkpoint writes a NaN gross t as null: a rerun draw's gross t is a number, NaN or not
            done = {b: x if x.statistic_gross is not None else replace(x, statistic_gross=math.nan)
                    for b, x in done.items()}  # fmt: skip
        if not checkpoint.exists() or not checkpoint.stat().st_size:
            _write_checkpoint_line(checkpoint, head)
    todo = [b for b in keys if b not in done]
    status_phase = kind if out_dir is not None and kind in PHASES else None
    before = None
    if status_phase is not None:
        try:
            before = read_status(out_dir)
        except QuantLabError:  # no status yet (or not one of ours): "completed"/"done" when the leg ends
            before = None

    def status() -> None:
        if status_phase is not None:
            write_status(out_dir, "running", status_phase, len(done), total)

    def finished(x: NullDraw) -> None:
        done[x.draw] = x
        if checkpoint is not None:
            _write_checkpoint_line(checkpoint, {"schema": NULL_DRAW_SCHEMA, **asdict(x)})
        status()
        if progress is not None:
            progress(len(done), total)
        if x.same_as_real:
            raise _SameAsReal(x.draw)

    def restore() -> None:
        if status_phase is None:
            return
        if before is None or (before["phase"] == status_phase and not caller_status):
            # nothing to give back, or a status this leg left itself (a failed or killed run of it): stale
            write_status(out_dir, "completed", "done", total, total)
        else:
            write_status(
                out_dir, before["state"], before["phase"], before["done"], before["total"], before["error"]
            )

    batched = kind == "relabel" and payload.ic_index is not None
    size = IC_BATCH if batched else 1
    chunks = [todo[i : i + size] for i in range(0, len(todo), size)]
    used = min(workers, max(len(chunks), 1))
    try:
        status()
        for x in [done[b] for b in sorted(done)]:  # a resumed draw equal to the real run refuses as well
            if x.same_as_real:
                raise _SameAsReal(x.draw)
        if used <= 1:
            for c in chunks:
                for x in _draw_chunk(payload, c):
                    finished(x)
        else:
            ctx = mp.get_context(NULL_START_METHOD)
            with ProcessPoolExecutor(
                used, mp_context=ctx, initializer=_init, initargs=(payload, os.getpid())
            ) as ex:
                # one chunk a task (one draw for the rerun kinds), taken as it completes: a finished draw reaches
                # the checkpoint and the status then, not with a batch; the report is ordered by draw at the end
                futures = [ex.submit(_worker_chunk, c) for c in chunks]
                try:
                    for f in as_completed(futures):
                        for x in f.result():
                            finished(x)
                except BaseException:
                    ex.shutdown(cancel_futures=True)
                    raise
    except _SameAsReal:
        restore()
        # which identical draw a pool finishes first is chance: the report names none and holds no draw, so it
        # does not depend on workers (the checkpoint keeps the draws that finished)
        disclosures.append(Disclosure("null_identity", "a random-text draw gave the real run's predictions at "
                                      "every decision: the model does not read the text through the input "
                                      "services, so the leg tests nothing (refused)"))  # fmt: skip
        out = report("refused", [], used)
        return replace(out, p=math.nan, mc_se=math.nan, p_net=None if out.p_net is None else math.nan)
    except BaseException as e:
        if status_phase is not None:
            write_status(out_dir, "failed", status_phase, len(done), total, error=f"{type(e).__name__}: {e}")
        raise
    restore()
    if text:
        disclosures.append(Disclosure("random_text_draws_differ", "every random-text draw's predictions differ "
                                      "from the real run's at some decision (checked per draw)"))  # fmt: skip
    return report("done", [done[b] for b in keys], used)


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
    out_dir: Path | None = None,
    shared_cache=None,
    lock_held: bool = False,
    exposure_sd: float | None = None,
) -> NullReport:
    with one_blas_thread():  # a serial draw is compared with the real run, which holds one BLAS thread too
        return _locked_null(sheet, catalog, real, kind=kind, draws=draws, workers=workers, progress=progress,
                            checkpoint=checkpoint, out_dir=out_dir, shared_cache=shared_cache,
                            lock_held=lock_held, exposure_sd=exposure_sd)  # fmt: skip


def _locked_null(sheet, catalog, real, *, kind, draws, workers, progress, checkpoint, out_dir, shared_cache,
                 lock_held, exposure_sd=None) -> NullReport:  # fmt: skip
    if out_dir is None or lock_held:
        return _run_null(sheet, catalog, real, kind=kind, draws=draws, workers=workers, progress=progress,
                         checkpoint=checkpoint, out_dir=out_dir, shared_cache=shared_cache,
                         caller_status=lock_held, exposure_sd=exposure_sd)  # fmt: skip
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with run_lock(out_dir):
        return _run_null(sheet, catalog, real, kind=kind, draws=draws, workers=workers, progress=progress,
                         checkpoint=checkpoint, out_dir=out_dir, shared_cache=shared_cache,
                         exposure_sd=exposure_sd)  # fmt: skip


run_null.__doc__ = (
    (_run_null.__doc__ or "")
    + """

    With ``out_dir``, the leg holds the run directory's lock (``jobs.run_lock``: a directory another run holds is
    ``[run_in_progress]``) while it writes there; a caller that already holds it (a run writing its directory)
    passes ``lock_held=True``, which is taken on trust (not checked: the lock is not re-entrant, so it cannot be
    probed from the holder's process). A ``checkpoint`` given without ``out_dir`` takes no lock: two legs on one
    checkpoint file at once are the caller's to prevent. A non-zero ``hypothesis.threshold`` is disclosed on every leg
    (``null_tests_zero_not_threshold``): the draws carry no effect, so the null tests against 0. The leg holds one BLAS
    thread (``engine.one_blas_thread``), as the real run and each pool worker do, so a serial draw's arithmetic is
    the real run's and the random text's exact identity check compares like with like. A refused random-text leg
    reports no draw and names none (``draws_detail`` empty, ``n_used`` 0): which identical draw a pool finishes
    first is chance, so the report does not depend on ``workers``."""
)


def time_one_draw(sheet: StrategySheet, catalog, real: BacktestResult, kind: str) -> float | NullReport:
    """The seconds one draw of the ``kind`` null of ``real`` takes: draw 0 of the relabelling or the random text,
    the first offset of the time shift, through the leg's own path (``run_null``'s checks, payload and draw), serial,
    with no checkpoint and nothing written. A leg that would be refused, not run or short of data (no compared t,
    too few independent shifts or offsets) returns its report instead, without timing; a random-text draw equal to
    the real run returns the refused report. Wall-clock: never part of a result."""
    draws = None if kind == "time_shift" else 1
    with one_blas_thread():
        rep = _run_null(sheet, catalog, real, kind=kind, draws=draws, probe=True)
    if rep.status in ("refused", "not_run") or not rep.draws_detail:
        return rep
    return float(rep.draws_detail[0].seconds)


def shift_offsets_used(sheet: StrategySheet, real: BacktestResult) -> int:
    """The offsets the time shift of ``real`` would use (``run_null``'s enumeration over the scored span, at most
    ``evaluation.nulls.time_shift.max_offsets``), 0 when it is short of data (fewer independent shifts or offsets
    than ``min_independent``, or no scored decision)."""
    span = _scored_span(real)
    if span is None:
        return 0
    ts = sheet.evaluation.nulls.time_shift
    t_d = span[1] - span[0] + 1
    g = shift_gap(sheet, real).g_decisions
    need = int(ts.min_independent)
    if t_d // g < need or len(shift_offsets(g, t_d)) < need:
        return 0
    return len(shift_offsets(g, t_d, ts.max_offsets))


class _SameAsReal(Exception):
    """A random-text draw whose predictions equal the real run's: the leg is refused."""

    def __init__(self, draw: int) -> None:
        super().__init__(draw)
        self.draw = draw
