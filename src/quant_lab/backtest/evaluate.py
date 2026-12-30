"""The evaluation of a complete run: baselines, the search correction, the null legs, the minimum detectable
effect and the components of the decision rule. Every run is exploratory: the rule is computed and shown, the
verdict is left empty (``decision["verdict"] is None``).

``evaluate(sheet, catalog, real)`` works in a fixed order:

1. the registered inference (``inference.registered_inference`` on the run's statistic series);
2. the search, on the ledger prefix that ends at the run's own completion entry (``search.ledger_prefix``), so
   an evaluation computed after later runs gives the same counts, trials and correction. The correction is Sidak
   on the registered (EWC) one-sided p with the effective number of trials (``sidak``) for every hypothesis. For
   the DSR-indicated hypotheses (``dsr_indicated``: ``excess_return`` and ``alpha`` with ``greater`` and threshold
   0) the deflated Sharpe ratio is computed beside it, an indication only: it assumes serially independent
   returns (an AR(1) 0.3 series passes the PSR about twice as often as its level) and never enters the decision.
   A long-biased book whose plain leg stands (its net exposure beyond ``evaluation.net_leg.exposure_threshold``
   with ``against: cash``, or a matched book held at cash) is corrected over the family's full variant count
   (``trials.n``, ``net_leg_sidak_full_n``), as the net leg is: its variants share the market, which N_eff would
   count as one trial [OURS]. ``none``
   without a hypothesis, where every quantity the run can compute is reported with its own Sidak p and minimum
   detectable effect (the excess return; alpha and active return with ``evaluation.benchmark``; the rank IC on
   several entities), each ``greater`` against 0 [OURS, as ``inference.NO_HYPOTHESIS``], all with the one N_eff
   of the run's trials (the ledger compares the stored excess-return series) [OURS]. A run not recorded in a
   ledger counts as one trial (``search_not_recorded``) [OURS]. The ledger check is restricted to the prefix;
3. the baselines the sheet declares (``evaluation.baselines``, in order), then the benchmark when the sheet
   names one; a baseline ``required_baselines`` asks for and the sheet does not declare is warned
   (``baseline_missing``);
4. the main null (``nulls.kind``: ``auto`` relabels when the median universe of the run has at least
   ``RELABEL_MEDIAN_MIN`` names, else shifts in time), then the random-text leg for a model that reads text.
   Without ``nulls.draws`` no null runs (``nulls_not_run``). The relabelling and the random text take the
   sheet's draws (``random_text_draws``, else ``draws``); the time shift enumerates its offsets. A stale
   checkpoint in the run directory, or one the leg refuses (``[bad_checkpoint]``: a head that differs only in
   the observed value, a damaged file), is moved aside (``STALE_SUFFIX``, ``null_checkpoint_discarded``) and the
   leg runs afresh, once.

The minimum detectable effect is at the corrected level with power ``MDE_POWER``: the t form solved on the
noncentral t (``stats.mde_t``, ``a*`` the Sidak level, halved two-sided) beyond the threshold (``method: t``).
For a DSR-indicated hypothesis ``dsr_form`` holds the DSR's form beside it, an indication: the Sharpe
``SR0 + (z_{DSR_LEVEL} + z_{power}) SE(SR0)`` (``stats.mde_sharpe``) with its value (times the series' standard
deviation), ``sharpe_annualised``, ``level``, ``power``, ``se_sharpe`` and ``reason`` [OURS].

``decision`` holds ``rule``, ``correction``, ``analytic_p_corrected`` (Sidak's p), ``dsr`` (the indication),
``null_p`` (``nulls.combined_null_p``: the larger p of the legs run, each compared on gross returns for a
strategy-return quantity, ``nulls.NULL_COMPARED_ON``; a net-bias disclosure bears on the net p beside it only), ``null_legs``, ``attainable`` (false
without a hypothesis, ``no_hypothesis``, or without a finite corrected p,
``analytic_leg_unavailable``; the DSR never enters it), ``not_enough_data`` (``rho_c_ge_1``, ``independent_shifts_below_min`` (the time
shift's independent shifts or offsets below its ``min_independent``), ``finite_shifts_below_min`` (enough offsets,
fewer than ``min_independent`` with a finite t, ``shift_too_few_finite``),
``too_few_observations`` (fewer than ``INFERENCE_MIN_N`` observations whatever the reason, or a null whose
observed t is missing), ``zero_variance`` (a null whose observed t is missing because the series does not vary),
``null_draws_below_20`` (a leg that ran with fewer than 20 usable draws: its p cannot go below 0.05), ``null_p_floor_above_level`` (a relabelling whose smallest p is not below the level),
``seed_twin_draws_missing``, ``null_draws_too_few_to_pass`` (a relabelling that would pass on fewer than ``NULL_PASS_DRAWS_MIN`` draws)),
``disclosures`` (codes that bear on the rule: ``nulls_not_run``, ``random_text_off``, ``null_refused``,
``analytic_leg_unavailable`` (its reason in the evaluation's disclosure of that code), ``no_hypothesis``),
``degraded_reasons`` (the ``not_enough_data`` reasons, then ``bankrupt`` for a run whose attribution equity
reached zero, in either ``on_bankrupt`` mode, then ``net_leg_reference_bankrupt`` for a net leg whose reference
went bankrupt first, then ``net_leg_exposure_clamped``, then ``not_recorded`` for a run recorded in no search
ledger (``NOT_RECORDED_REASON``); ``attainable`` is false when it is not empty), ``analytic_leg`` (``net_leg``
when the net leg
judges the analytic leg, with ``correction`` ``sidak`` and ``dsr`` None, else ``registered``), ``bankrupt`` (``{session, mode,
raw_final_attribution}`` or ``None``), ``ruin`` (``{session, drawdown, level}`` or ``None``: a flag, no
degradation), ``verdict`` (None) and ``reason``. ``Evaluation.degraded`` is true when ``degraded_reasons`` is not
empty. See docs/BACKTEST.md (Evaluation).
"""

from __future__ import annotations

import json
import math
import os
import statistics
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from quant_lab.backtest import nulls as nulls_mod
from quant_lab.backtest.costs import cost_sensitivity, costs_text, session_cost_terms
from quant_lab.backtest.engine import BacktestResult, RunOptions, one_blas_thread, run_backtest
from quant_lab.backtest.explain import RELABEL_MEDIAN_MIN
from quant_lab.backtest.inference import (
    INFERENCE_MIN_N,
    RegisteredInference,
    _benchmark_pairs,
    _calendar,
    _inference,
    bankruptcy_cut,
    benchmark_risk,
    benchmark_run,
    metrics_cut,
    registered_inference,
    statistic_series,
)
from quant_lab.backtest.instruments import Disclosure
from quant_lab.backtest.journal import _exposure_and_turnover
from quant_lab.backtest.metrics import PERIODS_PER_YEAR, performance_metrics
from quant_lab.backtest.nulls import (
    RANDOM_TEXT_INPUTS,
    NullReport,
    _checkpoint_head,
    _model_info,
    combined_null_p,
    gross_returns,
    needs_random_text,
    run_null,
)
from quant_lab.backtest.portfolio import effective_net
from quant_lab.backtest.search import (
    SEEDED_NULL_KINDS,
    LedgerCheck,
    SearchCounts,
    SearchLedger,
    TrialSet,
    _chain_problems,
    _sha,
    effective_trials,
    ledger_prefix,
    null_draws_asked,
    null_draws_of_sheet,
    read_null_draws,
    resolve_ledger,
    same_seed_runs,
    search_counts,
    seed_twin_runs,
    write_null_draws,
)
from quant_lab.backtest.sheet import (
    EW_EXPOSURE_MAX,
    EncoderFreeBaseline,
    HypothesisSpec,
    ModelRef,
    NetLegSpec,
    PortfolioSpec,
    SearchSpec,
    StrategySheet,
    _Empty,
    sheet_hash,
    verified_sheet_hash,
)
from quant_lab.errors import QuantLabError
from quant_lab.stats._common import json_safe, mc_se, monte_carlo_p
from quant_lab.stats.hac import ewc_lrv, ewc_nu, hac_mean
from quant_lab.stats.multiple import sidak, sidak_level
from quant_lab.stats.power import mde_t
from quant_lab.stats.sharpe import DSRResult, deflated_sharpe, mde_sharpe, sharpe_moments, sharpe_se

__all__ = [
    "BASELINES",
    "BENCHMARK_LOW_BETA",
    "COMPARISONS",
    "CROSS_SECTIONAL_RULES",
    "DECISION_LEVEL",
    "DECISION_RULE",
    "DSR_LEVEL",
    "DSR_QUANTITIES",
    "EXPLORATORY_REASON",
    "FULL_N_GAP",
    "MDE_POWER",
    "NOT_RECORDED_REASON",
    "NULL_DRAWS_MIN_P",
    "NULL_PASS_DRAWS_MIN",
    "REFERENCE_EXPOSURE",
    "STALE_SUFFIX",
    "BaselineResult",
    "Evaluation",
    "JudgedSeries",
    "NetLeg",
    "NullsBlock",
    "SearchBlock",
    "baseline_sheet",
    "cash_metrics",
    "comparisons",
    "declared_cost_bp",
    "declared_exposure",
    "dsr_indicated",
    "equal_weight_exposure",
    "equal_weight_run",
    "evaluate",
    "exposure_of",
    "judged_inference",
    "judged_series",
    "net_leg",
    "net_leg_exposure",
    "null_run_estimate",
    "plain_leg_full_n",
    "required_baselines",
    "run_baseline",
    "run_costs",
    "target_exposure",
]

DECISION_LEVEL = 0.05
"""The level of both legs of the decision rule: corrected analytic p and null p below it."""

DSR_LEVEL = 0.95
"""The level of the deflated Sharpe ratio's indication (its ``dsr_form`` minimum detectable effect)."""

MDE_POWER = 0.80
"""The power of the minimum detectable effect."""

NULL_DRAWS_MIN_P = 20
"""A null leg with fewer usable draws cannot give a p below ``DECISION_LEVEL`` (1/(1 + 19) = 0.05)."""

NULL_PASS_DRAWS_MIN = 200
"""The fewest draws on which a relabelling, the main shuffle test a seed draws, may pass [OURS] (decision of 2026-12-29).
Its draws are numbered and leave the variant hash, so raising them a few at a time and stopping at the first p below
``DECISION_LEVEL`` costs no try: with 8 % of the draws beating the run it passes 33 times in 100, against 4 at 200 draws.
200 is the number quant-lab proposes and a confirmatory run asks for (``validate.PROPOSED_NULL_DRAWS``). A constant, not a
sheet field: a sheet cannot lower it."""

DSR_QUANTITIES = ("excess_return", "alpha")
"""The quantities whose ``greater`` hypothesis against 0 is corrected by the deflated Sharpe ratio."""

CROSS_SECTIONAL_RULES = ("rank", "quantile", "top_k")
"""Portfolio rules that compare names: they always get the equal-weight baseline."""

BASELINES = ("equal_weight", "encoder_free", "benchmark")

DECISION_RULE = "corrected analytic p < 0.05 and null p < 0.05"
EXPLORATORY_REASON = "exploratory: no confirmatory gate yet"

_UNITS = {
    "excess_return": "return per session",
    "alpha": "return per session",
    "active_return": "return per session",
    "signal_link": "mean rank correlation per decision",
    "signal_link_one_entity": "slope per unit of score",
}


# --- baselines ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BaselineResult:
    """A baseline run beside the strategy: its ``name`` (``BASELINES``), its ``metrics``
    (``performance_metrics``), the registered quantity measured on it (``None`` when it cannot be, ``note``
    says why), its sheet hash (``None`` for an equal-weight baseline held at cash: no sheet is built) and whether
    it was booked through the real run's ``PreparedRun``; ``exposure`` the net exposure the equal-weight baseline
    is held at (``None`` for the other baselines); ``bankrupt`` the ISO date of the baseline's own bankruptcy
    session (``None`` when it never reached zero equity). A built baseline is measured on the strategy's sessions:
    up to the strategy's bankruptcy session under ``on_bankrupt: stop``."""

    name: str
    metrics: dict[str, float | None]
    registered: RegisteredInference | None
    sheet_hash: str | None
    reused_prepared: bool
    note: str | None = None
    exposure: float | None = None
    bankrupt: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return json_safe({
            "name": self.name, "metrics": dict(self.metrics), "sheet_hash": self.sheet_hash,
            "reused_prepared": self.reused_prepared, "note": self.note, "exposure": self.exposure,
            "bankrupt": self.bankrupt,
            "registered": None if self.registered is None else self.registered.to_dict(),
        })  # fmt: skip


def _measure_encoder_based(sheet: StrategySheet) -> bool:
    from quant_lab.measures.base import get_measure

    m = sheet.signal.model.params.get("measure")
    if not isinstance(m, str):
        return False
    try:
        return bool(get_measure(m).info.encoder_based)
    except QuantLabError:
        return False


def _median_universe(sheet: StrategySheet, real: BacktestResult | None) -> float | None:
    if real is not None and real.decision_lines:
        return float(statistics.median(len(dl["universe"]) for dl in real.decision_lines))
    if sheet.universe.static is not None:
        return float(len(sheet.universe.static.entities))
    return None  # a members universe, before a run


def required_baselines(sheet: StrategySheet, real: BacktestResult | None = None) -> tuple[str, ...]:
    """The baselines a run of ``sheet`` should report: ``equal_weight`` for a cross-sectional rule
    (``CROSS_SECTIONAL_RULES``) or any rule on a median universe of at least ``RELABEL_MEDIAN_MIN`` names (the
    run's universes with ``real``; before a run, a static universe's size, and a members universe counts
    [OURS: one baseline more rather than one less]); ``encoder_free`` when the model's ``measure`` is
    ``encoder_based``; ``benchmark`` when the hypothesis names one."""
    out = []
    median = _median_universe(sheet, real)
    if sheet.portfolio.rule in CROSS_SECTIONAL_RULES or median is None or median >= RELABEL_MEDIAN_MIN:
        out.append("equal_weight")
    if _measure_encoder_based(sheet):
        out.append("encoder_free")
    h = sheet.hypothesis
    if h is not None and h.benchmark is not None:
        out.append("benchmark")
    return tuple(out)


def _encoder_free(sheet: StrategySheet):
    for b in sheet.evaluation.baselines:
        if isinstance(b, EncoderFreeBaseline):
            return b.encoder_free
    raise QuantLabError(
        "baseline_missing", "the sheet declares no encoder_free baseline: add {encoder_free: {measure: <an "
        "encoder-free measure>, measure_params: {...}}} to evaluation.baselines",
    )  # fmt: skip


def baseline_sheet(sheet: StrategySheet, which: str, exposure: float | None = None) -> StrategySheet:
    """The derived sheet of a baseline that reruns on the real booking: ``equal_weight`` replaces the signal
    with the ``constant`` model of value ``sign(exposure)`` and the portfolio with ``{score: {}, long_only:
    exposure > 0, gross: |exposure|, net: exposure}`` (an equal-weight long book for a positive net exposure, a
    short-only one for a negative); ``encoder_free`` replaces the model's ``measure`` and ``measure_params``
    with the declared ones. Universe, instruments, costs, cash, schedule and execution stay, so the booking hash
    does. Refused: ``[bad_option]`` (``equal_weight`` without a non-zero finite ``exposure``: at zero exposure the
    baseline is cash, ``run_baseline``)."""
    if which == "equal_weight":
        x = None if exposure is None else float(exposure)
        if x is None or not math.isfinite(x) or x == 0.0:
            raise QuantLabError("bad_option", f"the equal-weight sheet needs a non-zero net exposure, got "
                                f"{exposure!r} (at zero the baseline is held at cash)")  # fmt: skip
        model = ModelRef(name="constant", version="1", params={"value": 1.0 if x > 0 else -1.0})
        return sheet.model_copy(update={
            "signal": sheet.signal.model_copy(update={"model": model}),
            "portfolio": PortfolioSpec(score=_Empty(), long_only=x > 0, gross=abs(x), net=x),
        })  # fmt: skip
    if which == "encoder_free":
        spec = _encoder_free(sheet)
        m = sheet.signal.model
        params = {**m.params, "measure": spec.measure, "measure_params": dict(spec.measure_params)}
        model = ModelRef(name=m.name, version=m.version, params=params)
        return sheet.model_copy(update={"signal": sheet.signal.model_copy(update={"model": model})})
    raise QuantLabError("bad_option", f"no baseline sheet {which!r}: one of {BASELINES[:2]}")


def _cut_at(res: BacktestResult, until) -> tuple[pd.DataFrame, int]:
    """``metrics_cut(res)``, cut further at the session ``until`` (another run's bankruptcy session): its rows up
    to and including ``until``, its decisions strictly before that session's close."""
    eq, n = metrics_cut(res)
    if until is None:
        return eq, n
    close = _calendar(res, None).close_utc(until)
    return eq[eq["session"] <= until], min(n, sum(1 for d in res.decisions if d.at < close))


def _strategy_cut(real: BacktestResult):
    """The session a baseline of ``real`` is measured up to: ``real``'s bankruptcy session under
    ``on_bankrupt: stop``, else ``None``."""
    return real.bankruptcy.session if bankruptcy_cut(real) is not None else None


def _run_metrics(res: BacktestResult, until=None) -> dict[str, float | None]:
    """``performance_metrics`` as the result computes it: the journal's turnover (``sum |target - held|`` per
    decision) and the intervals' cash legs, without building the journal; up to the bankruptcy session under
    ``on_bankrupt: stop`` (``inference.metrics_cut``: the sessions, the decisions and the intervals), and up to
    the session ``until`` when given (``_cut_at``)."""
    eq, n_decisions = _cut_at(res, until)
    turnover = []
    for dl in res.decision_lines[:n_decisions]:
        tg = res.targets.get(dl["decision"])
        turnover.append(_exposure_and_turnover(None if tg is None else dict(tg.weights), dl["held"])[2])
    legs: dict[str, float] = {}
    for rec in res.intervals[:n_decisions]:
        for k, v in rec.cash_legs.items():
            legs[k] = legs.get(k, 0.0) + float(v)
    return performance_metrics(
        eq,
        initial_equity=float(res.result_inputs["initial_equity"]),
        turnover=turnover,
        cash_legs=legs,
    )


def declared_exposure(sheet: StrategySheet) -> float:
    """The constructor's net exposure with both legs filled (``portfolio.effective_net``: ``portfolio.net``, else 0
    with a short leg or the gross without; a leg the rule cannot hold leaves its share in cash, so a short-only book
    declares ``-gross / 2`` by default). The one source ``validate`` and ``explain`` read too."""
    return effective_net(sheet.portfolio)


def _exposure_cut(real: BacktestResult) -> tuple[pd.DataFrame, int]:
    """The rows and decisions the realised exposure reads: up to the bankruptcy session in either
    ``on_bankrupt`` mode (after it, exposure over a negative equity means nothing), the decisions strictly before
    its close; every row and decision without a bankruptcy."""
    bk = getattr(real, "bankruptcy", None)
    if bk is None:
        return real.equity, len(real.decisions)
    close = _calendar(real, None).close_utc(bk.session)
    return real.equity.iloc[: bk.row + 1], sum(1 for d in real.decisions if d.at < close)


def _realised(eq: pd.DataFrame, method: str) -> float | None:
    """The realised net exposure of the rows ``eq`` over their live sessions (booking equity above 0):
    ``equity_weighted``, the sum of net exposure over the sum of booking equity, or ``mean_of_ratios``, the mean of
    the per-session ratios (the result's ``metrics.net_exposure``); ``None`` without a live session."""
    b = np.asarray(eq["booking"], dtype=float)
    x = np.asarray(eq["net_exposure"], dtype=float)
    live = np.isfinite(b) & (b > 0) & np.isfinite(x)
    if not live.any():
        return None
    if method == "mean_of_ratios":
        return float(np.mean(x[live] / b[live]))
    return float(x[live].sum() / b[live].sum())


def _target_moments(eq: pd.DataFrame, decisions, targets, n: int) -> tuple[float | None, float | None]:
    """The mean and the standard deviation of the targets' net weights over the first ``n`` decisions, each
    weighted by the sessions of ``eq`` it is held (from its session to the next decision's, the last to the end of
    ``eq``); a decision without a target (the engine keeps the holdings: too small a universe) carries the previous
    target's net weight, 0 before the first target. The mean is ``None`` without a decision held a session, the sd
    with fewer than two."""
    sess = list(eq["session"])
    if n < 1 or not sess:
        return None, None
    marks = [d.session for d in decisions[:n]]
    pos = np.searchsorted(np.array(sess, dtype=object), np.array(marks, dtype=object), side="left")
    ends = np.append(pos[1:], len(sess))
    w = np.maximum(ends - pos, 0).astype(float)
    nets, last = [], 0.0
    for d in decisions[:n]:
        t = targets.get(d.index)
        if t is not None:
            last = float(sum(t.weights.values()))
        nets.append(last)
    x = np.array(nets, dtype=float)
    if not (w > 0).any():
        return None, None
    m = float((w * x).sum() / w.sum())
    if int((w > 0).sum()) < 2:
        return m, None
    return m, float(math.sqrt(float((w * (x - m) ** 2).sum() / w.sum())))


def target_exposure(real: BacktestResult) -> float | None:
    """The run's mean target net exposure: the targets' net weights, each weighted by the sessions it is held, over
    the decisions before its bankruptcy close (``_target_moments``); ``None`` without one. A book held at a constant
    gross reads that gross exactly, where the realised ratio drifts with the market between decisions."""
    eq, n = _exposure_cut(real)
    return _target_moments(eq, real.decisions, real.targets, n)[0]


def _sd_decision(eq: pd.DataFrame, decisions, targets, n: int) -> float | None:
    """The standard deviation of the targets' net weights over the first ``n`` decisions, each weighted by the
    sessions of ``eq`` it is held (from its session to the next decision's, the last to the end of ``eq``); a
    decision without a target carries the previous one (``_target_moments``). ``None`` with fewer than two
    decisions held a session."""
    return _target_moments(eq, decisions, targets, n)[1]


def exposure_of(sheet: StrategySheet, real: BacktestResult) -> dict[str, Any]:
    """The run's net exposure, on the rows up to its bankruptcy session in either ``on_bankrupt`` mode:
    ``target_mean`` (``target_exposure``: the targets' net weights, each weighted by the sessions it is held, a
    decision without a target carrying the previous one; 0 without one), ``realised`` (a diagnostic beside it, by
    ``evaluation.equal_weight.realised``, ``realised_method``: ``equity_weighted``, the sum of net exposure over the
    sum of booking equity over the live sessions, or ``mean_of_ratios``; 0 without a live session; ``realised_raw``
    the value before the clamp), ``declared`` (``declared_exposure``), ``sd_decision`` (holding-time weighted over
    the same decisions), ``source`` (``target_mean``, ``realised``, ``declared`` or ``number``, from
    ``evaluation.equal_weight.exposure``), ``equal_weight`` (the net exposure the equal-weight baseline is held at:
    the target mean or the realised one clamped to ``EW_EXPOSURE_MAX`` in absolute value, ``clamped`` then true;
    the declared one or a number as the sheet bounds them)."""
    ew = sheet.evaluation.equal_weight
    eq, n = _exposure_cut(real)
    raw = _realised(eq, ew.realised)
    mean, sd = _target_moments(eq, real.decisions, real.targets, n)
    target = 0.0 if mean is None else round(float(mean), EXPOSURE_DECIMALS)
    realised = 0.0 if raw is None else round(float(raw), EXPOSURE_DECIMALS)
    declared = round(declared_exposure(sheet), EXPOSURE_DECIMALS)
    if ew.exposure == "target_mean":
        source, free = "target_mean", target
    elif ew.exposure == "realised_mean":
        source, free = "realised", realised
    else:
        source, free = ("declared", declared) if ew.exposure == "declared" else ("number", float(ew.exposure))
    used = (
        max(-EW_EXPOSURE_MAX, min(EW_EXPOSURE_MAX, free)) if source in ("target_mean", "realised") else free
    )
    return json_safe({
        "target_mean": target, "realised": max(-EW_EXPOSURE_MAX, min(EW_EXPOSURE_MAX, realised)),
        "realised_method": ew.realised, "realised_raw": raw, "clamped": used != free, "unclamped": free,
        "declared": declared, "sd_decision": sd, "source": source, "equal_weight": used,
    })  # fmt: skip


def equal_weight_exposure(sheet: StrategySheet, real: BacktestResult) -> float:
    """The net exposure the equal-weight baseline is held at, by ``evaluation.equal_weight.exposure``: the run's
    mean target one (the default), its realised one, the ``declared`` one, or the number given (``exposure_of``)."""
    return float(exposure_of(sheet, real)["equal_weight"])


def cash_metrics(real: BacktestResult) -> dict[str, float | None]:
    """``performance_metrics`` of a book held at cash on the run's sessions (``metrics_cut``): each session earns
    the run's cash return, no exposure, no trade; its cash legs book that return as interest, as an all-cash run
    does."""
    eq, n = metrics_cut(real)
    c = np.asarray(eq["cash_return"], dtype=float)
    initial = float(real.result_inputs["initial_equity"])
    level = initial * np.cumprod(1.0 + c)
    frame = pd.DataFrame({"session": list(eq["session"]), "booking": level, "attribution": level,
                          "attribution_return": c, "cash_return": c, "gross_exposure": 0.0,
                          "net_exposure": 0.0})  # fmt: skip
    interest = float(level[-1] - initial) if len(level) else 0.0
    return performance_metrics(
        frame, initial_equity=initial, turnover=[0.0] * n, cash_legs={"interest": interest}
    )


def _names_benchmark(sheet: StrategySheet) -> bool:
    h = sheet.hypothesis
    return (h is not None and h.benchmark is not None) or sheet.evaluation.benchmark is not None


def _benchmark_of(sheet: StrategySheet, catalog, real: BacktestResult) -> BacktestResult | None:
    if not _names_benchmark(sheet):
        return None
    return real.benchmark if real.benchmark is not None else benchmark_run(sheet, catalog, real=real)


def _registered(sheet: StrategySheet, res: BacktestResult, bench) -> RegisteredInference:
    series = statistic_series(sheet, res, benchmark=bench)
    return registered_inference(sheet, res, series, benchmark=bench)


def _check_real(sheet: StrategySheet, real: BacktestResult) -> None:
    if real.sheet_hash != verified_sheet_hash(sheet):
        raise QuantLabError("bad_option", "the real run is of another sheet: pass the sheet it ran")
    if (
        real.result_inputs.get("cut")
        or real.prepared is None
        or not real.prepared.complete
        or real.equity is None
    ):
        raise QuantLabError(
            "bad_option", "the evaluation needs a complete run (not cut by stop_after or stop_at)"
        )


def run_baseline(
    sheet: StrategySheet,
    catalog,
    real: BacktestResult,
    which: str,
    *,
    benchmark: BacktestResult | None = None,
    exposure: float | None = None,
    source: str | None = None,
    runs: dict[float, BacktestResult] | None = None,
) -> BaselineResult:
    """The ``which`` baseline (``BASELINES``) of ``real``, a complete run of ``sheet``. ``equal_weight`` and
    ``encoder_free`` run ``baseline_sheet`` through ``real.prepared`` as internal runs (``ledger=False``,
    ``lookahead=False``, ``statistic=False``, nothing written), and measure the sheet's registered quantity on
    it (with the real run's benchmark run). ``benchmark`` is the benchmark run (``real.benchmark``, else
    ``inference.benchmark_run``), measured by its own excess return in the hypothesis' direction [OURS: the
    benchmark's alpha and active return on itself are zero by construction]. The ``equal_weight`` baseline is
    held at ``exposure`` (default ``equal_weight_exposure``; ``source``, ``realised``, ``declared`` or
    ``number`` (the default with an ``exposure``), says where it comes from: a realised one is noted ex-post
    exposure-matched, not an investable benchmark); below ``evaluation.equal_weight.cash_below`` in
    absolute value it is held at cash (``cash_metrics``, no sheet built, no registered quantity, ``note`` says
    so). Refused: ``[baseline_missing]``
    (``encoder_free`` not declared, ``benchmark`` not named), ``[bad_option]``. ``benchmark`` passes the
    benchmark run already made (``evaluate`` makes it once); without it the run's own, else a new one."""
    _check_real(sheet, real)
    if which not in BASELINES:
        raise QuantLabError("bad_option", f"no baseline {which!r}: one of {BASELINES}")
    if which == "benchmark":
        bench = benchmark if benchmark is not None else _benchmark_of(sheet, catalog, real)
        if bench is None:
            raise QuantLabError("baseline_missing", "the sheet names no benchmark (hypothesis or evaluation)")
        h = sheet.hypothesis
        own = HypothesisSpec(
            quantity="excess_return",
            direction=h.direction if h is not None else "greater",
            threshold=float(h.threshold) if h is not None and h.quantity != "signal_link" else 0.0,
        )
        bsheet = bench.result_inputs["sheet"].model_copy(update={"hypothesis": own})
        until = _strategy_cut(real)
        reg, note = _try_registered(bsheet, bench, None, until)
        return BaselineResult("benchmark", _run_metrics(bench, until), reg, bench.sheet_hash, False, note,
                              None, _bankrupt_on(bench))  # fmt: skip
    x = None
    if which == "equal_weight":
        if exposure is None:
            info = exposure_of(sheet, real)
            x, src = float(info["equal_weight"]), info["source"]
        else:
            x, src = float(exposure), source or "number"
        below = float(sheet.evaluation.equal_weight.cash_below)
        if (
            not math.isfinite(x) or abs(x) < below or x == 0.0
        ):  # no book at zero exposure, whatever cash_below
            why = f" below cash_below {below:g}" if abs(x) < below else ""
            return BaselineResult("equal_weight", cash_metrics(real), None, None, False,
                                  f"held at cash: net exposure {x:.4g}{why}", x)  # fmt: skip
    bs = baseline_sheet(sheet, which, x)
    res = run_backtest(
        bs,
        catalog,
        options=RunOptions(prepared=real.prepared, ledger=False, lookahead=False, statistic=False),
    )  # equal_weight_run for the equal-weight book
    if runs is not None and which == "equal_weight":
        runs[x] = res  # the net leg's matched book, when it is held at the same exposure
    bench = benchmark if benchmark is not None else _benchmark_of(sheet, catalog, real)
    until = _strategy_cut(real)
    reg, why = _try_registered(bs, res, bench, until)
    notes = []
    if which == "equal_weight":
        held = f"held at net exposure {x:.4g}"
        if src in ("target_mean", "realised"):
            which_one = "mean target" if src == "target_mean" else "realised"
            held += (
                f" (the strategy's {which_one} one): ex-post exposure-matched, not an investable benchmark"
            )
        notes.append(held)
    bankrupt = _bankrupt_on(res)
    if bankrupt is not None:
        notes.append(f"the baseline went bankrupt on {bankrupt}")
    if why is not None:
        notes.append(why)
    return BaselineResult(which, _run_metrics(res, until), reg, sheet_hash(bs), True,
                          "; ".join(notes) if notes else None, x, bankrupt)  # fmt: skip


def _bankrupt_on(res: BacktestResult) -> str | None:
    bk = getattr(res, "bankruptcy", None)
    return None if bk is None else bk.session.isoformat()


def equal_weight_run(sheet: StrategySheet, catalog, real: BacktestResult, exposure: float) -> BacktestResult:
    """The equal-weight book of ``baseline_sheet(sheet, "equal_weight", exposure)`` booked through the real run's
    ``PreparedRun`` as an internal run (no ledger entry, no look-ahead test, no statistic, nothing written)."""
    return run_backtest(
        baseline_sheet(sheet, "equal_weight", exposure),
        catalog,
        options=RunOptions(prepared=real.prepared, ledger=False, lookahead=False, statistic=False),
    )


# --- the net leg of long-biased books ------------------------------------------------------------------------

REFERENCE_EXPOSURE = {"excess_return": 0.0, "active_return": 1.0}
"""The net exposure the registered quantity's plain leg is measured against: cash (0) for the excess return, the
benchmark (1) for the active return; none for ``alpha`` (beta-adjusted already) and ``signal_link`` (no portfolio
return)."""


@dataclass(frozen=True)
class JudgedSeries:
    """The series the net leg judges: ``against`` (``equal_weight``, the strategy's return minus the matched
    equal-weight book's, the cash return cancelling; ``scaled_benchmark``, the strategy's excess return minus
    ``exposure`` times the benchmark's), the sessions ``dates``, the ``values`` (a return per session), ``cut_at``
    (the earlier bankruptcy session of the two runs, ``None`` without one), the ``exposure`` the reference is held
    at, the ``disclosures`` (``net_leg_baseline_bankrupt``), ``reference_bankrupt`` (the reference's bankruptcy
    session when the series stops before it) and ``strategy_sd`` (the standard deviation of the strategy's own
    returns on the kept sessions: its attribution return against the equal-weight book, its excess return against
    the scaled benchmark), the scale of ``NET_LEG_IDENTICAL_TOL``."""

    against: Literal["equal_weight", "scaled_benchmark"]
    dates: tuple[date, ...]
    values: np.ndarray
    cut_at: date | None
    exposure: float
    disclosures: tuple[Disclosure, ...] = ()
    reference_bankrupt: date | None = None
    strategy_sd: float | None = None


NET_LEG_IDENTICAL_TOL = 1e-9
"""A judged series whose standard deviation is at most this times that of the strategy's own returns on the same
sessions is the book's own matched reference [OURS]: a rule that holds every name differs from the matched book
by rounding (about 1e-18 a session), which is no edge to test. Relative, as ``metrics.ZERO_SD_TOL`` is absolute."""

EXPOSURE_DECIMALS = 12
"""The decimals a net exposure is rounded to [OURS]: a mean of target weights at 1.1 reads 1.1000000000000003, and
the matched book is the displayed baseline's run only when both exposures are equal."""


def _sd(x: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.std(x)) if x.size else None


def _stop_session(res: BacktestResult) -> date | None:
    return res.bankruptcy.session if bankruptcy_cut(res) is not None else None


def _reference_cut(real: BacktestResult, ref: BacktestResult) -> tuple[date | None, date | None]:
    """``(the strategy's last session, the reference's bankruptcy session)``: the strategy keeps its sessions up to
    and including its own bankruptcy session under ``on_bankrupt: stop``; a reference (the matched book, the
    benchmark) that goes bankrupt first or on the same session, in either mode, ends the series strictly before
    that session (its fall to zero is not a return of the strategy's over it)."""
    rs = _stop_session(real)
    bk = getattr(ref, "bankruptcy", None)
    bs = None if bk is None else bk.session
    if bs is not None and (rs is None or bs <= rs):
        return None, bs
    return rs, None


def _keep(sessions, last: date | None, before: date | None) -> list[bool]:
    return [(last is None or s <= last) and (before is None or s < before) for s in sessions]


def judged_series(
    sheet: StrategySheet,
    real: BacktestResult,
    *,
    against: str,
    exposure: float,
    ew_matched: BacktestResult | None = None,
    benchmark: BacktestResult | None = None,
) -> JudgedSeries | RegisteredInference:
    """The net leg's judged series of ``real``: ``equal_weight`` the strategy's attribution return minus the
    matched book's (``ew_matched``, ``equal_weight_run`` at ``exposure``) on the sessions both frames hold, the
    strategy's up to its bankruptcy session under ``on_bankrupt: stop``; a reference bankrupt first or on the same
    session, in either mode, ends the series strictly before its bankruptcy session (``_reference_cut``, disclosed
    ``net_leg_baseline_bankrupt``, ``reference_bankrupt`` set: the decision degrades); ``scaled_benchmark`` ``r - c - exposure (b - c)`` on the benchmark
    pairs (``inference._benchmark_pairs``, ``benchmark`` the benchmark run); ``alpha`` the registered ``alpha``
    inference itself (``dimson_ewc`` on the sheet's benchmark, in the hypothesis' direction and threshold), not a
    series. Refused: ``[bad_option]`` (a missing run, another ``against``)."""
    if against == "alpha":
        if benchmark is None:
            raise QuantLabError("bad_option", "the alpha net leg needs the benchmark run")
        h = sheet.hypothesis
        ref = h.benchmark if h is not None and h.benchmark is not None else sheet.evaluation.benchmark
        hyp = HypothesisSpec(quantity="alpha", benchmark=ref, direction=h.direction if h is not None else "greater",
                             threshold=float(h.threshold) if h is not None else 0.0)  # fmt: skip
        asheet = sheet.model_copy(update={"hypothesis": hyp})
        series = statistic_series(asheet, real, benchmark=benchmark)
        return registered_inference(asheet, real, series, benchmark=benchmark)
    x = float(exposure)
    if against == "scaled_benchmark":
        if benchmark is None:
            raise QuantLabError("bad_option", "the scaled-benchmark net leg needs the benchmark run")
        p = _benchmark_pairs(real, benchmark)
        v = (p.y - p.y_cash) - x * (p.x - p.x_cash)
        last, before = _reference_cut(real, benchmark)
        ok = np.isfinite(v) & np.array(_keep(p.sessions, last, before), dtype=bool)
        disc = _reference_disclosure("benchmark", before)
        return JudgedSeries("scaled_benchmark", tuple(s for s, k in zip(p.sessions, ok, strict=True) if k), v[ok],
                            before or last, x, disc, before, _sd((p.y - p.y_cash)[ok]))  # fmt: skip
    if against != "equal_weight":
        raise QuantLabError("bad_option", f"no judged series against {against!r}")
    if ew_matched is None:
        raise QuantLabError(
            "bad_option", "the equal-weight net leg needs the matched book's run (equal_weight_run)"
        )
    a = real.equity.set_index("session")["attribution_return"]
    b = ew_matched.equity.set_index("session")["attribution_return"]
    last, before = _reference_cut(real, ew_matched)
    common = [s for s, k in zip(a.index, _keep(a.index, last, before), strict=True) if k and s in b.index]
    v = a.loc[common].to_numpy(dtype=float) - b.loc[common].to_numpy(dtype=float)
    ok = np.isfinite(v)
    disc = _reference_disclosure("matched equal-weight book", before)
    return JudgedSeries("equal_weight", tuple(s for s, k in zip(common, ok, strict=True) if k), v[ok],
                        before or last, x, disc, before, _sd(a.loc[common].to_numpy(dtype=float)[ok]))  # fmt: skip


def _reference_disclosure(what: str, before: date | None) -> tuple[Disclosure, ...]:
    if before is None:
        return ()
    return (Disclosure("net_leg_baseline_bankrupt", f"the {what} went bankrupt on {before.isoformat()}, not after "
                       "the strategy: the judged series stops the session before, and the net leg cannot answer "
                       "(net_leg_reference_bankrupt)"),)  # fmt: skip


def judged_inference(sheet: StrategySheet, js: JudgedSeries) -> RegisteredInference:
    """The analytic leg on a judged series: the EWC t of its mean (``ewc_mean``) on ``values - threshold`` in the
    hypothesis' direction, the threshold being the required margin over the reference (a return per session).
    A series without variance (a book that is its own matched baseline: its standard deviation at most
    ``NET_LEG_IDENTICAL_TOL`` times the strategy's returns', ``JudgedSeries.strategy_sd``, and its mean as small)
    answers no edge: ``t = 0``, both p values
    1, no reason, disclosed ``net_leg_identical_to_baseline`` (not degraded); fewer than ``INFERENCE_MIN_N`` values
    give ``not_enough_data``. ``extra`` names ``against`` and ``exposure``."""
    h = sheet.hypothesis
    quantity = h.quantity if h is not None else "excess_return"
    direction = h.direction if h is not None else "greater"
    threshold = float(h.threshold) if h is not None else 0.0
    v = np.asarray(js.values, dtype=float)
    n = int(v.size)
    estimate = float(v.mean()) if n else math.nan
    extra = {"against": js.against, "exposure": js.exposure, "cut_at": None if js.cut_at is None else
             js.cut_at.isoformat()}  # fmt: skip
    disc = list(js.disclosures)
    if n < INFERENCE_MIN_N:
        return _inference(quantity, direction, threshold, estimate, math.nan, ewc_nu(n) if n else None, n,
                          "ewc_mean", "not_enough_data", extra, disc)  # fmt: skip
    scale = js.strategy_sd
    tol = None if scale is None else NET_LEG_IDENTICAL_TOL * scale
    if float(np.ptp(v)) == 0.0 or (
        tol is not None and float(np.std(v)) <= tol and abs(float(v.mean())) <= tol
    ):
        disc.append(Disclosure("net_leg_identical_to_baseline", "the judged series does not vary (the book is its "
                               "own matched reference): no edge over it, t 0 and p 1"))  # fmt: skip
        return RegisteredInference(quantity, direction, threshold, estimate, 0.0, 0.0, ewc_nu(n), 1.0, 1.0, n,
                                   "ewc_mean", None, extra, tuple(disc))  # fmt: skip
    m = hac_mean(v - threshold)
    if m.reason is not None:
        return _inference(quantity, direction, threshold, estimate, math.nan, m.nu, n, "ewc_mean", m.reason, extra,
                          disc)  # fmt: skip
    se = math.sqrt(ewc_lrv(v - v.mean(), m.nu) / n)
    return _inference(quantity, direction, threshold, estimate, se, m.nu, n, "ewc_mean", None, extra, disc)


@dataclass(frozen=True)
class NetLeg:
    """The net leg of the decision's analytic leg (see docs/BACKTEST.md, The net leg of long-biased books):
    ``exposure`` the exposure the matched reference is held at (the book's, ``match``: ``target_mean`` or
    ``realised``; for the equal-weight book bounded by ``EW_EXPOSURE_MAX``), ``exposure_raw`` the book's own
    (``clamped`` when they differ: the net leg cannot judge, ``net_leg_exposure_clamped``), ``reference_exposure``
    (``REFERENCE_EXPOSURE``; ``None`` for ``alpha`` and ``signal_link``), ``gap`` the raw exposure's distance to it,
    ``threshold``
    (``evaluation.net_leg.exposure_threshold``), ``against`` (``cash`` within the threshold or by the sheet,
    ``equal_weight``, ``scaled_benchmark``, ``alpha``, ``not_applicable``), ``judged`` (the judged inference, ``None``
    against cash), ``correction`` (``sidak`` with ``n_trials``, the family's variants, or ``none``) and
    ``corrected_p``."""

    exposure: float
    reference_exposure: float | None
    gap: float | None
    threshold: float
    against: Literal["cash", "plain", "equal_weight", "alpha", "scaled_benchmark", "not_applicable"]
    judged: RegisteredInference | None
    correction: Literal["sidak", "none"]
    n_trials: int
    corrected_p: float | None
    match: str = "target_mean"
    disclosures: tuple[Disclosure, ...] = ()
    reference_bankrupt: str | None = None
    exposure_raw: float | None = None
    clamped: bool = False
    judged_sd: float | None = None
    """The standard deviation (ddof 1) of the judged series a session, the scale of the conclusion's volatility;
    not in ``to_dict``."""

    def to_dict(self) -> dict[str, Any]:
        return json_safe({
            "exposure": self.exposure, "exposure_raw": self.exposure_raw, "clamped": self.clamped,
            "reference_exposure": self.reference_exposure, "gap": self.gap,
            "threshold": self.threshold, "against": self.against, "match": self.match,
            "reference_bankrupt": self.reference_bankrupt,
            "judged": None if self.judged is None else self.judged.to_dict(), "correction": self.correction,
            "n_trials": self.n_trials, "corrected_p": self.corrected_p,
        })  # fmt: skip


def net_leg_exposure(sheet: StrategySheet, real: BacktestResult) -> float:
    """The net exposure the net leg's matched equal-weight book is held at (``evaluation.net_leg.match``): the mean
    target net exposure (``target_exposure``, 0 without a target) or the realised one (``exposure_of``), rounded to
    ``EXPOSURE_DECIMALS`` and bounded by ``EW_EXPOSURE_MAX`` in absolute value (beyond it the net leg cannot judge:
    ``net_leg_exposure_clamped``). The scaled benchmark and the alpha build no book and read the raw exposure."""
    raw = _net_leg_raw_exposure(sheet, real)
    return max(-EW_EXPOSURE_MAX, min(EW_EXPOSURE_MAX, raw))


def _net_leg_raw_exposure(sheet: StrategySheet, real: BacktestResult) -> float:
    """``net_leg_exposure`` before the bound, rounded; 0 when not finite (or without a target or a live session)."""
    if sheet.evaluation.net_leg.match == "realised":
        r = exposure_of(sheet, real)["realised_raw"]
    else:
        r = target_exposure(real)
    if r is None or not math.isfinite(float(r)):
        return 0.0
    return round(float(r), EXPOSURE_DECIMALS)


def _matched_at_cash(sheet: StrategySheet, nu: float) -> bool:
    """The matched equal-weight book at ``nu`` is held at cash: below ``evaluation.equal_weight.cash_below`` in
    absolute value, at zero, or not finite."""
    return not math.isfinite(nu) or nu == 0.0 or abs(nu) < float(sheet.evaluation.equal_weight.cash_below)


def net_leg(
    sheet: StrategySheet,
    catalog,
    real: BacktestResult,
    *,
    benchmark: BacktestResult | None,
    n_trials: int,
    ew_matched: BacktestResult | None = None,
) -> NetLeg:
    """The net leg of ``real``: the book's net exposure (``evaluation.net_leg.match``: ``target_mean``,
    ``target_exposure``, or ``realised``, ``exposure_of``; never ``evaluation.equal_weight.exposure``, a display
    setting), its gap to the quantity's reference exposure (``REFERENCE_EXPOSURE``) and, beyond
    ``evaluation.net_leg.exposure_threshold``, the judged inference against ``evaluation.net_leg.against``
    (``equal_weight``: the matched book, ``ew_matched`` or a new ``equal_weight_run``; for the active return the
    scaled benchmark; ``alpha``: the registered alpha; ``cash``: none, disclosed ``net_leg_against_cash``), corrected
    by Sidak with ``n_trials`` (the family's distinct variants: ``net_leg_sidak_full_n``). A matched book that would
    be held at cash (below ``evaluation.equal_weight.cash_below``) judges against cash, disclosed
    ``net_leg_matched_at_cash``. Within the threshold, or with ``against: cash``, the plain leg stays: ``against``
    reads ``cash`` for the excess return, ``plain`` for the active return. A reference bankrupt first sets
    ``reference_bankrupt`` (its ISO date): the decision degrades (``net_leg_reference_bankrupt``)."""
    spec = sheet.evaluation.net_leg
    h = sheet.hypothesis
    n_trials = max(1, int(n_trials))
    nu = raw = _net_leg_raw_exposure(sheet, real)  # the matched equal-weight book alone is bounded (below)
    threshold = float(spec.exposure_threshold)
    ref = REFERENCE_EXPOSURE.get(h.quantity) if h is not None else None
    if ref is None:
        return NetLeg(nu, None, None, threshold, "not_applicable", None, "none", n_trials, None, spec.match,
                      exposure_raw=raw)  # fmt: skip
    gap = raw - ref
    plain = "cash" if ref == 0.0 else "plain"  # the plain leg: the excess return over cash, the active return
    if abs(gap) <= threshold:
        return NetLeg(
            nu, ref, gap, threshold, plain, None, "none", n_trials, None, spec.match, exposure_raw=raw
        )
    what = f"the net exposure {raw:.4g} is {gap:+.4g} from the reference {ref:g} (beyond {threshold:g})"
    if spec.against == "cash":
        disc = (Disclosure("net_leg_against_cash", f"{what}, and evaluation.net_leg.against is cash: the analytic "
                           "leg is the plain one, which measures the exposure's beta with any edge"),)  # fmt: skip
        return NetLeg(nu, ref, gap, threshold, plain, None, "none", n_trials, None, spec.match, disc,
                      exposure_raw=raw)  # fmt: skip
    js = None
    judged_sd = None
    if spec.against == "alpha":
        against, judged = (
            "alpha",
            judged_series(sheet, real, against="alpha", exposure=nu, benchmark=benchmark),
        )
        judged_sd = _alpha_sd(sheet, real, benchmark)
    elif h.quantity == "active_return":
        js = judged_series(sheet, real, against="scaled_benchmark", exposure=nu, benchmark=benchmark)
        against, judged = "scaled_benchmark", judged_inference(sheet, js)
    else:
        below = float(sheet.evaluation.equal_weight.cash_below)
        nu = max(-EW_EXPOSURE_MAX, min(EW_EXPOSURE_MAX, raw))
        if (
            nu != raw
        ):  # a book at the bound would leave the rest of the exposure's market in the judged series
            disc = (Disclosure(EXPOSURE_CLAMPED_REASON, f"{what}, beyond the matched book's bound +-{EW_EXPOSURE_MAX:g}: "
                               f"held at {nu:g}x it would leave {raw - nu:+.4g}x of the market in the judged series, "
                               "so the net leg cannot judge"),)  # fmt: skip
            return NetLeg(nu, ref, gap, threshold, "equal_weight", None, "none", n_trials, None, spec.match, disc,
                          exposure_raw=raw, clamped=True)  # fmt: skip
        if _matched_at_cash(sheet, nu):
            disc = (Disclosure("net_leg_matched_at_cash", f"{what}, but the matched book would be held at cash "
                               f"(below cash_below {below:g}): the analytic leg is the plain one"),)  # fmt: skip
            return NetLeg(nu, ref, gap, threshold, "cash", None, "none", n_trials, None, spec.match, disc,
                          exposure_raw=raw)  # fmt: skip
        m = ew_matched if ew_matched is not None else equal_weight_run(sheet, catalog, real, nu)
        js = judged_series(sheet, real, against="equal_weight", exposure=nu, ew_matched=m)
        against, judged = "equal_weight", judged_inference(sheet, js)
    p = judged.p_one_sided
    corrected = _f(sidak(p, n_trials)) if p is not None and math.isfinite(p) else None
    disc = [
        Disclosure("net_leg_exposure_matched", f"{what}: the analytic leg is judged against {against.replace('_', ' ')}"
                   f" at {nu:.4g}x"),
        Disclosure("net_leg_sidak_full_n", f"the net leg is corrected by Sidak over the family's {n_trials} "
                   f"variant{'s' if n_trials != 1 else ''}, not N_eff (measured on the raw series, which share the "
                   "market)", n_trials),
    ]  # fmt: skip
    rb = None if js is None else js.reference_bankrupt
    own = real.bankruptcy.session if real.bankruptcy is not None else None
    # the series stops before a reference's fall in any case; the decision degrades for it only when the reference
    # went first (a strategy bankrupt on that session or before is degraded by its own bankruptcy)
    broke = None if rb is None or (own is not None and own <= rb) else rb.isoformat()
    if js is not None:
        judged_sd = _sd1(js.values)
    return NetLeg(nu, ref, gap, threshold, against, judged, "sidak", n_trials, corrected, spec.match,
                  tuple(disc) + tuple(judged.disclosures), broke, raw, judged_sd=judged_sd)  # fmt: skip


def _sd1(x) -> float | None:
    """The standard deviation (ddof 1) of the finite values of ``x``; None with fewer than two."""
    v = np.asarray(x, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.std(v, ddof=1)) if v.size >= 2 else None


def _alpha_sd(sheet: StrategySheet, real: BacktestResult, benchmark: BacktestResult | None) -> float | None:
    """The standard deviation of the alpha net leg's residual series (``statistic_series`` of the registered
    alpha the net leg judges against)."""
    h = sheet.hypothesis
    ref = h.benchmark if h is not None and h.benchmark is not None else sheet.evaluation.benchmark
    hyp = HypothesisSpec(quantity="alpha", benchmark=ref, direction=h.direction if h is not None else "greater",
                         threshold=float(h.threshold) if h is not None else 0.0)  # fmt: skip
    try:
        series = statistic_series(sheet.model_copy(update={"hypothesis": hyp}), real, benchmark=benchmark)
    except QuantLabError:
        return None
    return _sd1(series.values)


def _try_registered(sheet, res, bench, until=None) -> tuple[RegisteredInference | None, str | None]:
    """The registered quantity of ``sheet`` on ``res`` (a baseline's run), its series cut at the session
    ``until`` when given (the strategy's bankruptcy session: observations dated after its close leave,
    ``dropped["after_strategy_bankruptcy"]``); ``None`` and why when it cannot be measured."""
    try:
        if until is None:
            return _registered(sheet, res, bench), None
        q = sheet.hypothesis.quantity if sheet.hypothesis is not None else "excess_return"
        if q in ("alpha", "signal_link"):  # their series are checked against the whole run: not cut here
            return None, (f"not measured: the baseline's {q} is not cut at the strategy's bankruptcy session "
                          f"({until.isoformat()})")  # fmt: skip
        series = statistic_series(sheet, res, benchmark=bench)
        close = _calendar(res, None).close_utc(until)
        keep = [i for i, d in enumerate(series.dates) if d <= close]
        out = len(series.dates) - len(keep)
        if out:
            series = replace(series, dates=tuple(series.dates[i] for i in keep),
                             values=np.asarray(series.values, dtype=float)[keep],
                             dropped={**series.dropped, "after_strategy_bankruptcy": out})  # fmt: skip
        return registered_inference(sheet, res, series, benchmark=bench), None
    except QuantLabError as e:
        from quant_lab.backtest.jobs import scrub_paths

        return None, scrub_paths(f"[{e.code}] {e.message}")  # the result names no host path


# --- comparisons side by side -----------------------------------------------------------------------------------

COMPARISONS = ("cash", "equal_weight", "benchmark", "alpha")
"""The comparisons ``Evaluation.comparisons`` reports side by side, in this order: ``cash`` (the net excess
return), ``equal_weight`` (the return over the matched equal-weight book), ``benchmark`` (the active return) and
``alpha`` (Dimson). Each is an uncorrected indication against 0; the registered quantity's corrected p stays in
``decision``."""

BENCHMARK_LOW_BETA = 0.2
"""A run whose Dimson beta to its benchmark is below this in absolute value discloses
``benchmark_explains_little`` [OURS]: the benchmark explains little of the book, so alpha and the active return
say little more than the excess return."""

_COMPARED = {"cash": "excess_return", "benchmark": "active_return", "alpha": "alpha"}


def _benchmark_ref(sheet: StrategySheet):
    h = sheet.hypothesis
    return h.benchmark if h is not None and h.benchmark is not None else sheet.evaluation.benchmark


def _comparison_direction(sheet: StrategySheet) -> str:
    """The hypothesis' direction, ``greater`` without a hypothesis or for ``two_sided`` [OURS: each comparison asks
    whether the book beats its reference, a one-sided question]."""
    h = sheet.hypothesis
    return h.direction if h is not None and h.direction in ("greater", "less") else "greater"


def _comparison_sheet(sheet: StrategySheet, quantity: str) -> StrategySheet:
    ref = _benchmark_ref(sheet) if quantity in ("alpha", "active_return") else None
    hyp = HypothesisSpec(
        quantity=quantity, benchmark=ref, direction=_comparison_direction(sheet), threshold=0.0
    )
    return sheet.model_copy(update={"hypothesis": hyp})


def _comparison_entry(inf: RegisteredInference | None, direction: str, *, reason: str | None = None,
                      note: str | None = None, exposure: float | None = None) -> dict[str, Any]:  # fmt: skip
    return json_safe({
        "estimate": None if inf is None else _f(inf.estimate), "t": None if inf is None else _f(inf.t),
        "p_one_sided": None if inf is None else _f(inf.p_one_sided), "n": None if inf is None else int(inf.n),
        "method": None if inf is None else inf.method, "direction": direction, "threshold": 0.0,
        "reason": reason if reason is not None or inf is None else inf.reason, "note": note, "exposure": exposure,
    })  # fmt: skip


def _compare(sheet: StrategySheet, real: BacktestResult, bench, quantity: str) -> dict[str, Any]:
    direction = _comparison_direction(sheet)
    try:
        cs = _comparison_sheet(sheet, quantity)
        return _comparison_entry(_registered(cs, real, bench), direction)
    except QuantLabError as e:
        from quant_lab.backtest.jobs import scrub_paths

        return _comparison_entry(None, direction, reason=scrub_paths(f"[{e.code}] {e.message}"))


def comparisons(
    sheet: StrategySheet,
    real: BacktestResult,
    *,
    benchmark: BacktestResult | None,
    exposure: float,
    ew_matched: BacktestResult | None,
    ew_reason: str | None = None,
) -> dict[str, dict[str, Any]]:
    """The ``COMPARISONS`` of ``real`` side by side, each against 0 in the hypothesis' direction (``greater``
    without one or for ``two_sided``), uncorrected: ``estimate``, ``t``, ``p_one_sided``, ``n``, ``method``,
    ``direction``, ``threshold`` (0), ``reason``, ``note`` and ``exposure``. ``cash`` is the net excess return;
    ``equal_weight`` the strategy's return over the matched equal-weight book at ``exposure`` (``ew_matched``, the
    net leg's matched run: ``judged_series`` and ``judged_inference``), or, when that book is held at cash (below
    ``evaluation.equal_weight.cash_below``, ``ew_matched`` ``None``), the ``cash`` figures with a ``note``;
    ``benchmark`` the active return and ``alpha`` the Dimson alpha on ``benchmark`` (the sheet's benchmark run),
    both ``reason: "no_benchmark"`` without one. A quantity that cannot be measured carries its reason;
    ``ew_reason`` is why the equal-weight comparison has no figures (``net_leg_exposure_clamped``); a series cut
    before its reference's bankruptcy carries ``net_leg_reference_bankrupt`` (the matched book, when it went before
    the strategy) or ``benchmark_bankrupt`` (the benchmark and alpha comparisons) beside its figures."""
    direction = _comparison_direction(sheet)
    out: dict[str, dict[str, Any]] = {"cash": _compare(sheet, real, benchmark, "excess_return")}
    own = real.bankruptcy.session if real.bankruptcy is not None else None
    if ew_reason is not None:
        out["equal_weight"] = _comparison_entry(None, direction, reason=ew_reason, exposure=exposure,
                                                note=f"no matched book at {exposure:.4g}x")  # fmt: skip
    elif ew_matched is None or _matched_at_cash(sheet, exposure):
        below = float(sheet.evaluation.equal_weight.cash_below)
        out["equal_weight"] = {**out["cash"], "exposure": exposure,
                               "note": f"held at cash: net exposure {exposure:.4g} below cash_below {below:g}"}  # fmt: skip
    else:
        cs = _comparison_sheet(sheet, "excess_return")
        js = judged_series(cs, real, against="equal_weight", exposure=exposure, ew_matched=ew_matched)
        note = f"over the equal-weight book at {exposure:.4g}x"
        broke = None
        rb = js.reference_bankrupt
        if rb is not None:  # cut the session before the matched book's fall
            note += f"; cut before the matched book's bankruptcy on {rb.isoformat()}"
            if own is None or rb < own:  # the decision degrades for it (as in net_leg)
                broke = REFERENCE_BANKRUPT_REASON
        out["equal_weight"] = _comparison_entry(judged_inference(cs, js), direction, exposure=exposure, note=note,
                                                reason=broke)  # fmt: skip
    bb = getattr(benchmark, "bankruptcy", None)
    bench_first = bb is not None and (own is None or bb.session < own)
    for k in ("benchmark", "alpha"):
        out[k] = (_compare(sheet, real, benchmark, _COMPARED[k]) if benchmark is not None
                  else _comparison_entry(None, direction, reason="no_benchmark"))  # fmt: skip
        if bench_first and out[k]["reason"] is None:
            out[k] = {**out[k], "reason": "benchmark_bankrupt",
                      "note": f"cut before the benchmark's bankruptcy on {bb.session.isoformat()}"}  # fmt: skip
    return {k: out[k] for k in COMPARISONS}


def declared_cost_bp(sheet: StrategySheet) -> dict[str, float]:
    """The instrument classes that declare a non-zero ``cost_bp``, by class name."""
    return {name: float(c.cost_bp) for name, c in sheet.instruments.items()
            if getattr(c, "cost_bp", None) is not None and float(c.cost_bp) > 0.0}  # fmt: skip


def run_costs(sheet: StrategySheet, real: BacktestResult) -> dict[str, Any]:
    """The cost sensitivity of ``real`` from its booked costs (``costs.cost_sensitivity``, no rerun) on the rows
    the statistics read (up to the bankruptcy row under ``on_bankrupt: stop``): the gross excess return
    (``nulls.gross_returns`` minus the cash return), the booked trading costs and the traded value over the
    previous attribution equity (``costs.session_cost_terms``). Adds ``declared_bp`` (``declared_cost_bp``) and
    ``text`` (``costs.costs_text``); the multiples are computed only with declared costs."""
    k, v = session_cost_terms(real)
    n = len(k)
    g = gross_returns(real)[:n] - real.equity["cash_return"].to_numpy(dtype=float)[:n]
    declared = declared_cost_bp(sheet)
    out = cost_sensitivity(g, k, v, has_costs=bool(declared))
    out["declared_bp"] = declared
    out["text"] = costs_text(out)
    return out


def _beta_on_cash(risk: dict[str, Any] | None, quantity: str | None, analytic_leg: str) -> Disclosure | None:
    """``excess_return_carries_beta`` when the plain leg judges an excess return against cash and the book's Dimson
    beta to its benchmark is at least ``BENCHMARK_LOW_BETA`` in absolute value (finding 11 of the daily review of
    2026-12-23): the market's return is part of what is judged, and the shuffle test can pass on it too."""
    beta = None if risk is None else _f(risk.get("beta_dimson"))
    if (
        beta is None
        or abs(beta) < BENCHMARK_LOW_BETA
        or quantity != "excess_return"
        or analytic_leg != "registered"
    ):
        return None
    return Disclosure("excess_return_carries_beta", f"the book's Dimson beta to its benchmark is {beta:.3g}, at "
                      f"least {BENCHMARK_LOW_BETA:g} in absolute value, and its excess return is judged against "
                      "cash: the market's return is part of it, and a book whose scores line up with beta passes "
                      "both tests on it; the alpha comparison removes it")  # fmt: skip


def _low_beta(risk: dict[str, Any] | None) -> Disclosure | None:
    beta = None if risk is None else _f(risk.get("beta_dimson"))
    if beta is None or abs(beta) >= BENCHMARK_LOW_BETA:
        return None
    return Disclosure("benchmark_explains_little", f"the book's Dimson beta to its benchmark is {beta:.3g}, below "
                      f"{BENCHMARK_LOW_BETA:g} in absolute value: the benchmark explains little of it, so alpha and "
                      "the active return say little more than the excess return")  # fmt: skip


# --- the evaluation -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SearchBlock:
    """The search behind the correction: ``counts`` and ``trials`` on the run's ledger prefix (``None`` when
    the run was not recorded), the ``correction`` (``sidak`` or ``none``; ``dsr`` in results written before the
    Sidak route), the Sidak-corrected one-sided p, the ``DSRResult`` (an indication, for a DSR-indicated hypothesis),
    the ledger check (``expect_hash`` the run's prefix hash) and,
    per quantity reported, its estimate, t, one-sided p, correction and corrected p (``by_quantity``);
    ``ledger_wide`` (``{n_eff, corrected_p, counts}``) when the family is small in a large ledger
    (``family_small_ledger_large``), else ``None``."""

    counts: SearchCounts | None
    trials: TrialSet | None
    correction: Literal["sidak", "none"]
    corrected_p: float | None
    dsr: DSRResult | None
    ledger_check: LedgerCheck | None
    by_quantity: dict[str, dict[str, Any]] = field(default_factory=dict)
    ledger_wide: dict[str, Any] | None = None

    @property
    def n_eff(self) -> float:
        return float(self.trials.n_eff) if self.trials is not None else 1.0

    def to_dict(self) -> dict[str, Any]:
        """The result's search block: no ledger path, the ledger check's ``ok`` only."""
        return json_safe({
            "counts": None if self.counts is None else self.counts.to_dict(),
            "trials": None if self.trials is None else self.trials.to_dict(),
            "correction": self.correction, "corrected_p": self.corrected_p, "corrected_p_leg": "registered",
            "dsr": None if self.dsr is None else self.dsr.to_dict(),
            "first_entry_at": None if self.counts is None else self.counts.to_dict()["first_entry_at"],
            "ledger_check": None if self.ledger_check is None else {"ok": self.ledger_check.ok},
            "by_quantity": self.by_quantity, "ledger_wide": self.ledger_wide,
        })  # fmt: skip


@dataclass(frozen=True)
class NullsBlock:
    """The main null leg (relabelling or time shift) and the random-text leg; ``None`` when not run."""

    main: NullReport | None
    random_text: NullReport | None

    def to_dict(self, *, timings: bool = True) -> dict[str, Any]:
        def one(r: NullReport | None):
            if r is None:
                return None
            d = r.to_dict()
            if not timings:  # the result carries what was computed, not how (time, processes)
                d.pop("seconds", None)
                d.pop("workers", None)  # the draws do not depend on it; a resumed leg uses one
                for x in d["draws_detail"]:
                    x.pop("seconds", None)
            return d

        return {"main": one(self.main), "random_text": one(self.random_text)}


@dataclass(frozen=True)
class Evaluation:
    """The evaluation of a run (see the module docstring)."""

    registered: RegisteredInference
    risk: dict[str, Any] | None
    search: SearchBlock
    baselines: list[BaselineResult]
    nulls: NullsBlock
    mde: dict[str, dict[str, Any]]
    decision: dict[str, Any]
    disclosures: list[Disclosure] = field(default_factory=list)
    warnings: list[Disclosure] = field(default_factory=list)
    exposure: dict[str, Any] = field(default_factory=dict)
    net_leg: NetLeg | None = None
    comparisons: dict[str, dict[str, Any]] = field(default_factory=dict)
    costs: dict[str, Any] = field(default_factory=dict)
    null_estimate: dict[str, Any] | None = field(default=None, compare=False)
    """The opt-in run-time estimate of the null legs (``evaluate(null_estimate=True)``); wall-clock, so never in
    ``to_dict()``, the result, a golden or anything hashed."""
    gain_inputs: dict[str, float | None] = field(default_factory=dict, compare=False)
    """The conclusion's inputs no other block stores (``gain_inputs``): ``volatility_annual``, the standard
    deviation of the judged series a year, ``net_mean_annual``, the arithmetic mean net return a year, and
    ``reference_compounded``, the reference's compounded return a year. Not in
    ``to_dict()``: the result stores them in its ``conclusion``."""

    @property
    def degraded(self) -> bool:
        """The run cannot answer: ``decision["degraded_reasons"]`` (the ``not_enough_data`` reasons, then
        ``bankrupt``) is not empty."""
        return bool(self.decision["degraded_reasons"])

    def to_dict(self) -> dict[str, Any]:
        def notes(xs):
            return [{"code": x.code, "message": x.message, "count": x.count} for x in xs]

        return json_safe({
            "registered": self.registered.to_dict(), "risk": self.risk, "search": self.search.to_dict(),
            "baselines": [b.to_dict() for b in self.baselines], "nulls": self.nulls.to_dict(), "mde": self.mde,
            "decision": self.decision, "disclosures": notes(self.disclosures), "warnings": notes(self.warnings),
            "degraded": self.degraded, "exposure": self.exposure,
            "net_leg": None if self.net_leg is None else self.net_leg.to_dict(),
            "comparisons": self.comparisons, "costs": self.costs,
        })  # fmt: skip


def dsr_indicated(sheet: StrategySheet) -> bool:
    """The deflated Sharpe ratio is shown beside the Sidak p (an indication): ``excess_return`` or ``alpha``
    (``DSR_QUANTITIES``), ``greater``, threshold 0."""
    h = sheet.hypothesis
    return (
        h is not None
        and h.quantity in DSR_QUANTITIES
        and h.direction == "greater"
        and float(h.threshold) == 0.0
    )


def _correction(sheet: StrategySheet) -> str:
    return "none" if sheet.hypothesis is None else "sidak"


def _route(sheet: StrategySheet, registered: RegisteredInference, values: np.ndarray,
           trials: TrialSet | None) -> tuple[str, float | None, DSRResult | None]:  # fmt: skip
    """The correction, the Sidak-corrected one-sided p over N_eff (``None`` without a hypothesis) and, for a
    DSR-indicated hypothesis, the deflated Sharpe ratio (an indication; PSR with one trial)."""
    n_eff = float(trials.n_eff) if trials is not None else 1.0
    correction = _correction(sheet)
    corrected_p = _f(sidak(registered.p_one_sided, n_eff)) if correction == "sidak" else None
    dsr = None
    if dsr_indicated(sheet):
        label = "psr" if n_eff == 1.0 else "dsr"
        if registered.reason == "not_enough_data" or registered.n < INFERENCE_MIN_N:
            dsr = _no_dsr(label, n_eff, "too_few_observations")
        else:
            dsr = deflated_sharpe(sharpe_moments(values), n_eff=n_eff,
                                  trial_var=None if trials is None else trials.trial_sharpe_var)  # fmt: skip
    return correction, corrected_p, dsr


def _route_disagreement(corrected_p, dsr: DSRResult | None) -> Disclosure | None:
    """``sidak_passes_dsr_does_not`` when the Sidak p is below the level and the DSR indication is not above
    ``1 - DECISION_LEVEL``: on short or skewed series the EWC t is oversized where the PSR's moments are not
    (docs/INFERENCE.md), so the disagreement is shown [OURS]."""
    if dsr is None or corrected_p is None or not math.isfinite(float(dsr.dsr)):
        return None
    if float(corrected_p) < DECISION_LEVEL and 1.0 - float(dsr.dsr) >= DECISION_LEVEL:
        hurdle = ("" if dsr.label == "psr" else "; or the DSR's hurdle, which rises with the variance of the trials' "
                  "Sharpe ratios, is higher than Šidák's")  # fmt: skip
        return Disclosure("sidak_passes_dsr_does_not", f"the Šidák-corrected p {float(corrected_p):.4g} passes but "
                          f"1 - {dsr.label.upper()} {1.0 - float(dsr.dsr):.4g} does not: on a short or skewed series "
                          f"the t test can be oversized (see docs/INFERENCE.md){hurdle}")  # fmt: skip
    return None


FULL_N_GAP = float(NetLegSpec.model_fields["exposure_threshold"].default)
"""The gap to the reference exposure beyond which a plain leg is corrected over the family's full variant count,
whatever the sheet's ``evaluation.net_leg.exposure_threshold`` [OURS: the default threshold; a raised threshold
keeps the plain leg, never the smaller N_eff correction]."""


def plain_leg_full_n(nl: NetLeg | None) -> bool:
    """A long-biased book whose plain leg stands: its net exposure is beyond ``FULL_N_GAP`` from the reference, and
    the net leg does not judge (``against: cash``, a matched book held at cash, or a raised threshold) nor is
    clamped. Its registered p is then corrected over the family's full variant count, as the net leg is."""
    return (
        nl is not None
        and nl.judged is None
        and not nl.clamped
        and nl.gap is not None
        and abs(float(nl.gap)) > FULL_N_GAP
    )


def _universe_size(real: BacktestResult) -> int:
    return len({e for dl in real.decision_lines for e in dl["universe"]})


def _quantities(sheet: StrategySheet, real: BacktestResult) -> list[tuple[str, StrategySheet]]:
    """``(quantity, sheet registering it)`` for every quantity reported: the hypothesis' alone, or, without
    one, the excess return, alpha and active return with ``evaluation.benchmark``, and the rank IC on several
    entities."""
    if sheet.hypothesis is not None:
        return [(sheet.hypothesis.quantity, sheet)]
    out = [("excess_return", sheet)]
    b = sheet.evaluation.benchmark
    if b is not None:
        for q in ("alpha", "active_return"):
            h = HypothesisSpec(quantity=q, benchmark=b, direction="greater")
            out.append((q, sheet.model_copy(update={"hypothesis": h})))
    if _universe_size(real) > 1:
        h = HypothesisSpec(quantity="signal_link", direction="greater")
        out.append(("signal_link", sheet.model_copy(update={"hypothesis": h})))
    return out


def _search(sheet: StrategySheet, real: BacktestResult) -> tuple[SearchCounts | None, TrialSet | None,
                                                                 LedgerCheck | None]:  # fmt: skip
    if not real.ledger.get("recorded"):
        return None, None, None
    path = real.result_inputs.get("ledger_path")
    run_id, prefix_hash = real.ledger["run_id"], real.ledger["prefix_hash"]
    entries = SearchLedger(path).entries()
    prefix = ledger_prefix(entries, run_id)
    if prefix[-1].hash != prefix_hash:
        raise QuantLabError(
            "ledger_prefix_mismatch", "the run's completion entry in the ledger is not the one it wrote: run "
            "check_ledger on the ledger",
        )  # fmt: skip
    counts = search_counts(prefix, sheet)
    trials = effective_trials(entries, sheet, current_run_id=run_id, path=path)
    return counts, trials, _prefix_check(SearchLedger(path).path, prefix)


def _ledger_disclosures(sheet: StrategySheet, real: BacktestResult, counts: SearchCounts,
                        trials: TrialSet) -> tuple[list[Disclosure], TrialSet | None, bool]:  # fmt: skip
    """``ledger_not_default`` (a ledger other than ``~/.quant-lab/ledger/``: its route, first entry and size),
    ``variant_in_other_family`` and ``seed_twin_in_other_family`` (the run's variant, or another seed of its sheet,
    recorded in another family of its prefix), ``useful_gain_changed`` (earlier starts of the family recorded
    another ``evaluation.useful_gain``, a start written before the field reading as the default: the message lists
    them, the count is how many) and, beyond ``evaluation.search.ledger_family_ratio``, the whole
    ledger's trials (``family_small_ledger_large``), which a rename or a seed twin also computes (returned beside
    the disclosures, with whether the ratio fired). Disclosures only: nothing is blocked [OURS]."""
    from quant_lab.backtest.search import (
        _recorded_useful_gain,
        is_home_ledger,
        seed_twin_in_other_family,
        useful_gain_changed,
        variant_in_other_family,
    )

    path = real.result_inputs.get("ledger_path")
    run_id = real.ledger["run_id"]
    entries = SearchLedger(path).entries()
    prefix = ledger_prefix(entries, run_id)
    start = next(e for e in prefix if e.kind == "start" and e.run_id == run_id)
    out: list[Disclosure] = []
    route = real.ledger.get("route")
    if not is_home_ledger(path):
        how = {"option": "RunOptions.ledger (--ledger)", "environment": "QUANT_LAB_LEDGER"}.get(
            route, str(route)
        )
        first = counts.first_entry_at.date().isoformat() if counts.first_entry_at is not None else "none"
        runs, var = counts.ledger_runs, counts.ledger_variants
        out.append(Disclosure("ledger_not_default", f"the run is recorded in the ledger named by {how}, not the "
                              f"home directory's ledger: first entry {first}, {runs} run"
                              f"{'s' if runs != 1 else ''} and {var} variant{'s' if var != 1 else ''} in it",
                              runs))  # fmt: skip
    twin = variant_in_other_family(prefix, start)
    if twin is not None:
        fam, k = twin
        where = "the whole ledger (family '*')" if fam is None else f"family {fam!r}"
        out.append(Disclosure("variant_in_other_family", f"this run's variant is also recorded in {where} ({k} "
                              f"variant{'s' if k != 1 else ''}): a new family name does not reset the search", k))  # fmt: skip
    seed = seed_twin_in_other_family(prefix, start)
    if seed is not None:
        fam, k = seed
        where = "the whole ledger (family '*')" if fam is None else f"family {fam!r}"
        out.append(Disclosure("seed_twin_in_other_family", f"another seed of this run's sheet is recorded in {where} "
                              f"({k} variant{'s' if k != 1 else ''}): a near-duplicate under another family name",
                              k))  # fmt: skip
    moved = useful_gain_changed(prefix, start)
    if moved:
        k = len(moved)
        earlier = ", ".join(f"{v:g}" for v in moved)
        out.append(Disclosure("useful_gain_changed", f"earlier runs of the family set evaluation.useful_gain to "
                              f"{earlier}; this run sets {_recorded_useful_gain(start):g}: the useful gain moves what counts "
                              "as no useful gain", k))  # fmt: skip
    ratio = float(sheet.evaluation.search.ledger_family_ratio)
    large = (counts.family is not None and counts.ledger_variants > counts.family_variants
             and counts.ledger_variants >= ratio * counts.family_variants)  # fmt: skip
    wide = None
    if large or twin is not None or seed is not None:  # the whole ledger's count beside the family's
        wide = effective_trials(entries, sheet, current_run_id=run_id, path=path, family=None)
    return out, wide, large


def _search_changed(sheet: StrategySheet) -> str:
    """The ``evaluation.search`` fields at a non-default value, as ``name value`` pairs; empty at the defaults."""
    spec, default = sheet.evaluation.search, SearchSpec()
    return ", ".join(f"{k} {getattr(spec, k)}" for k in SearchSpec.model_fields
                     if getattr(spec, k) != getattr(default, k))  # fmt: skip


def _search_defaults() -> str:
    d = SearchSpec()
    return ", ".join(f"{k} {getattr(d, k)}" for k in SearchSpec.model_fields)


def _prefix_check(root: Path, prefix) -> LedgerCheck:
    """The ledger check restricted to the run's prefix [OURS]: its hash chain, and the series file of each
    completion in it present with its sha256. Entries written after the run, a partial line or orphan series
    files (``check_ledger`` on the whole ledger) do not change it, so a later evaluation gives the same."""
    problems = list(_chain_problems(prefix))
    chain = not problems
    series_ok = True
    for e in prefix:
        if e.kind != "complete":
            continue
        f = root / e.series_file
        if not f.is_file() or _sha(f.read_bytes()) != e.series_sha256:
            series_ok = False
            problems.append(f"run {e.run_id}: series file missing or changed")
    return LedgerCheck(chain and series_ok, chain, series_ok, len(prefix), prefix[0].at if prefix else None,
                       "; ".join(problems[:10]) or None, 0, True)  # fmt: skip


def _num_text(x) -> str:
    return "not available" if x is None else f"{float(x):.4g}"


def _f(x) -> float | None:
    if x is None:
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def _units(quantity: str, inf: RegisteredInference) -> str:
    if quantity == "signal_link" and inf.method == "amihud_hurvich":
        return _UNITS["signal_link_one_entity"]
    return _UNITS[quantity]


def _dsr_form(inf: RegisteredInference, values: np.ndarray, dsr: DSRResult | None) -> dict[str, Any]:
    """The DSR's minimum detectable effect, an indication beside the t form: the Sharpe a one-sided PSR(SR0) test
    at ``DSR_LEVEL`` detects with power ``MDE_POWER``, and that Sharpe times the series' standard deviation."""
    units = _units(inf.quantity, inf)
    m = sharpe_moments(values)
    sr0 = dsr.sr0 if dsr is not None else math.nan
    ok = math.isfinite(sr0) and m.degenerate_reason is None and inf.reason is None
    sr = mde_sharpe(m, sr0, level=DSR_LEVEL, power=MDE_POWER) if ok else math.nan
    sd = float(np.std(values[np.isfinite(values)], ddof=1)) if ok else math.nan
    return json_safe({
        "value": sr * sd, "sharpe": sr, "units": units, "level": round(1.0 - DSR_LEVEL, 12), "power": MDE_POWER,
        "se_sharpe": sharpe_se(m, sr0) if ok else math.nan, "method": "dsr", "sided": "one",
        "reason": None if ok else (inf.reason or (dsr.reason if dsr is not None else None) or m.degenerate_reason),
        **_annualised(units, sr * sd), "sharpe_annualised": sr * math.sqrt(PERIODS_PER_YEAR),
    })  # fmt: skip


def _mde(inf: RegisteredInference, values: np.ndarray, n_eff: float, dsr: DSRResult | None = None,
         *, indicated: bool = False) -> dict[str, Any]:  # fmt: skip
    """The t form at the Sidak level over ``n_eff``; with ``indicated``, the DSR's form beside it (``dsr_form``)."""
    units = _units(inf.quantity, inf)
    level = sidak_level(DECISION_LEVEL, n_eff)
    sided = "two" if inf.direction == "two_sided" else "one"
    se = inf.se
    ok = inf.reason is None and math.isfinite(se)
    reason = None if ok else inf.reason
    value = math.nan
    if ok:
        try:
            value = mde_t(se, inf.nu, level, power=MDE_POWER, sided=sided)
        except QuantLabError:
            reason = "mde_not_solved"
    out = json_safe({
        "value": value, "units": units, "level": level, "power": MDE_POWER, "se": se, "nu": inf.nu,
        "method": "t", "sided": sided, "reason": reason, **_annualised(units, value),
    })  # fmt: skip
    if indicated:
        out["dsr_form"] = _dsr_form(inf, values, dsr)
    return out


def _annualised(units: str, value: float) -> dict[str, Any]:
    """The annualised form of a minimum detectable effect: a return per session times ``PERIODS_PER_YEAR``
    (``annualised_units`` "return a year"); a rank correlation or a slope is not a return and has none
    (``annualised_reason`` "not a return") [OURS: a mean IC times the decisions of a year is not a quantity]."""
    if units != _UNITS["excess_return"]:
        return {"annualised": None, "annualised_units": None, "annualised_reason": "not a return"}
    return {
        "annualised": value * PERIODS_PER_YEAR,
        "annualised_units": "return a year",
        "annualised_reason": None,
    }


def _no_dsr(label: str, n_eff: float, reason: str) -> DSRResult:
    return DSRResult(math.nan, math.nan, math.nan, False, label, n_eff, False, reason)


# a leg disclosing it cannot give a p below the level (``nulls.null_p_floor``): a ``not_enough_data`` reason
_NULL_P_FLOOR = "null_p_floor_above_level"


POOLED_NULL_KINDS = SEEDED_NULL_KINDS
"""The null legs whose draws a seed draws (``nulls``: ``default_rng([seed, ..., b])``), so the legs pooled over
seed twins (rule 9 of the daily review of 2026-12-24); the time shift enumerates offsets that no seed moves."""

SEED_TWIN_DRAWS_MISSING_REASON = "seed_twin_draws_missing"
"""The degraded reason of a null leg whose seed twins' draws, or the longer draws of an earlier run of its own seed,
are not all stored in the ledger (recorded before
draws were, or their file removed): the p over them cannot be formed, so the shuffle test cannot pass (a
shuffle-test reason: it blocks only "significant") [OURS]."""

NULL_DRAWS_TOO_FEW_REASON = "null_draws_too_few_to_pass"
"""The degraded reason of a shuffle test that would pass on fewer draws than ``NULL_PASS_DRAWS_MIN``: it cannot answer yet
(a shuffle-test reason: it blocks only "significant")."""


def _draws_of(r: NullReport, seed: int) -> dict[str, Any]:
    """What ``search.write_null_draws`` keeps of a leg: the seed that drew it, its draw count, tail, what it compares
    on, observed values, and each draw's compared and net statistic as computed (non-finite as null), whether it
    went bankrupt with no t and whether its compared statistic was None (``null_score`` reads a no-t draw as the
    worst value, unless that statistic was None)."""
    gross = r.compared_on == "gross"
    compared = [d.statistic_gross if gross else d.statistic for d in r.draws_detail]
    return json_safe({"kind": r.kind, "seed": int(seed), "draws": len(r.draws_detail), "tail": r.tail,
                      "compared_on": r.compared_on, "observed": r.observed, "observed_net": r.observed_net,
                      "compared": compared, "net": [d.statistic for d in r.draws_detail],
                      "no_t": [d.bankrupt == "no_t" for d in r.draws_detail],
                      "compared_none": [gross and d.statistic_gross is None for d in r.draws_detail]})  # fmt: skip


def _scored(values: list, no_t: list, tail: str, none: list | None = None) -> list[float]:
    """The draws as the p reads them (``nulls.null_score``): a ``no_t`` draw takes the worst value unless its value
    was None before it was stored (``none``); any other missing value is NaN. ``[bad_option]`` on a value that is
    neither a number nor null."""
    worst = nulls_mod.WORST_VALUE[tail]
    flags = none if none is not None else [False] * len(values)
    out = []
    for v, bad, was_none in zip(values, no_t, flags, strict=True):
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))):
            raise QuantLabError("bad_option", "a stored null draw is not a number")
        out.append(worst if bad and not was_none else math.nan if v is None else float(v))
    return out


DRAWS_MATCH_RTOL = 1e-9
"""Two runs of one seed drew the same stream when their common draws agree within this relative tolerance [OURS]: the
draws repeat exactly on one machine; another machine's arithmetic may move the last digits."""
DRAWS_MATCH_ATOL = 1e-12
"""The absolute part of ``DRAWS_MATCH_RTOL``, for a statistic at zero [OURS]."""

UNKNOWN_DRAWS_NEEDED = 200
"""The draws a run needs when an earlier run of its seed lost its draw file and nothing tells how many it asked for
[OURS]: the number quant-lab proposes (``validate.PROPOSED_NULL_DRAWS``), so there is always a way out."""

LONGEST_SERIES_CODE = "null_longest_series_of_seed"
"""The disclosure of a null leg whose p an earlier run of the same seed bears on (``_longest_series``)."""

_DRAW_LISTS = ("compared", "net", "no_t", "compared_none")


@dataclass(frozen=True)
class _Stream:
    """``earlier``: the earlier runs of the run's own seed (``search.same_seed_runs``); ``asked(run_id, kind)``: the
    draws an earlier run of the ledger asked of a leg, and how it is known (``search.null_draws_asked``)."""

    earlier: tuple[str, ...] = ()
    asked: Callable[[str, str], tuple[int | None, str]] = lambda run_id, kind: (None, "older")


def _stored_leg(ledger: Path, run_id: str, r: NullReport, asked: int | None) -> dict[str, Any] | None:
    """The leg ``run_id`` stored when ``r`` can use it: the same tail and comparison, a seed, at least one draw, as
    many as the run asked for when that is known, and as many readable values of each kind."""
    stored = (read_null_draws(ledger, run_id) or {}).get(r.kind)
    if (
        not isinstance(stored, dict)
        or stored.get("tail") != r.tail
        or stored.get("compared_on") != r.compared_on
    ):
        return None
    seed, n = stored.get("seed"), stored.get("draws")
    if isinstance(seed, bool) or not isinstance(seed, int) or isinstance(n, bool) or not isinstance(n, int):
        return None
    if n < 1 or (asked is not None and n != asked):
        return None
    if not all(isinstance(stored.get(k), list) and len(stored[k]) == n for k in _DRAW_LISTS):
        return None
    try:
        _scored(stored["compared"], stored["no_t"], r.tail, stored["compared_none"])
        _scored(stored["net"], stored["no_t"], r.tail)
    except QuantLabError:
        return None
    return stored


def _same_draws(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """The draws two legs share by index are the same (``DRAWS_MATCH_RTOL``), so the shorter is the longer's head."""
    n = min(a["draws"], b["draws"])
    if any([bool(x) for x in a[k][:n]] != [bool(x) for x in b[k][:n]] for k in ("no_t", "compared_none")):
        return False
    return all(
        np.allclose(np.array(a[k][:n], dtype=float), np.array(b[k][:n], dtype=float),
                    rtol=DRAWS_MATCH_RTOL, atol=DRAWS_MATCH_ATOL, equal_nan=True)
        for k in ("compared", "net")
    )  # fmt: skip


def _rescored(r: NullReport, compared: list[float], net: list[float]) -> NullReport:
    """``r`` with its p (and net p) over these draws, against its own observed values."""
    p, n_used, n_nan = monte_carlo_p(np.asarray(compared, dtype=float), r.observed, r.tail)
    p_net = r.p_net
    if r.observed_net is not None:
        p_net = monte_carlo_p(np.asarray(net, dtype=float), r.observed_net, r.tail)[0]
    return replace(
        r, p=p, p_net=p_net, draws=len(compared), n_used=n_used, n_nan=n_nan, mc_se=mc_se(p, n_used)
    )


def _longest_series(
    r: NullReport, own: dict[str, Any], ledger: Path, stream: _Stream
) -> tuple[NullReport, dict[str, Any]]:
    """``r`` over the longest series of draws made for its seed, and that series. A seed's draws are numbered, so a
    run asking ``k`` reads the first ``k`` of the same series: a p over a number chosen after a first run would be
    a second look at the test (decision of 2026-12-28). An earlier run's stored draws are used when they are more
    than the run's own and start with them (``_same_draws``). Else (they differ, after a change of the data or of the
    version, or they are missing or damaged) they are never mixed, and the leg needs as many draws as that run asked
    for: with fewer it is missing draws (``SEED_TWIN_DRAWS_MISSING_REASON``) until a run asks for that many. An
    unknown number needs ``UNKNOWN_DRAWS_NEEDED``. A run of an older version that left no draw file
    (``search.null_draws_asked``) is disclosed and blocks nothing: whether it drew cannot be known.

    ``details["same_seed"]``, when an earlier run bears on the leg: ``runs`` (the earlier runs, without those that ran
    no shuffle test), ``asked`` (this run's draws), ``draws`` (used), ``from_run`` (whose; None for its own),
    ``missing`` (the runs with more draws than those used, which cannot be), ``needed`` (the draws that repair it,
    None when nothing is missing), ``changed`` (runs whose draws are not this run's), ``older``, ``p_asked`` and
    ``p_net_asked``."""
    n_own = own["draws"]
    best, best_run = own, None
    absent: list[int] = []
    runs = changed = older = guessed = 0
    for rid in stream.earlier:
        asked, how = stream.asked(rid, r.kind)
        if asked == 0:  # it ran no shuffle test
            continue
        runs += 1
        if how == "older":
            older += 1
            continue
        leg = _stored_leg(ledger, rid, r, asked)
        if leg is not None and _same_draws(own, leg) and leg["seed"] == own["seed"]:
            if leg["draws"] > best["draws"]:
                best, best_run = leg, rid
            continue
        changed += leg is not None
        guessed += asked is None
        absent.append(UNKNOWN_DRAWS_NEEDED if asked is None else asked)
    n = best["draws"]
    lost = [x for x in absent if x > n]
    needed = max(lost, default=None)
    info = {"runs": runs, "asked": n_own, "draws": n, "from_run": best_run, "missing": len(lost), "needed": needed,
            "changed": changed, "older": older, "p_asked": r.p, "p_net_asked": r.p_net}  # fmt: skip
    out = r
    said = []
    if best_run is not None:
        out = _rescored(r, _scored(best["compared"], best["no_t"], r.tail, best["compared_none"]),
                        _scored(best["net"], best["no_t"], r.tail))  # fmt: skip
        names = r.details.get("floor_names")
        if names is not None and nulls_mod.null_p_floor(int(names), n) < nulls_mod.NULL_LEVEL:
            out = replace(out, disclosures=tuple(d for d in out.disclosures if d.code != _NULL_P_FLOOR))
        said.append(f"this run asked for {n_own} draws and an earlier run of the same seed ({best_run}) made {n}, "
                    f"of which they are the first: the shuffle test's p is taken over the {n}")  # fmt: skip
    if changed:
        said.append(f"{changed} earlier run{'s' if changed != 1 else ''} of the same seed drew other values (the "
                    "data or the version changed since, or the stored draws were edited): not mixed with these")  # fmt: skip
    if guessed:
        said.append(f"{guessed} earlier run{'s' if guessed != 1 else ''} of the same seed lost the record of the "
                    f"draws asked for: read as {UNKNOWN_DRAWS_NEEDED}, so the test may stand on fewer draws than an "
                    "earlier run")  # fmt: skip
    if older:
        said.append(f"{older} earlier run{'s' if older != 1 else ''} of the same seed left no count of draws (an "
                    f"older version of quant-lab, or one the ledger does not name): whether "
                    f"{'they' if older != 1 else 'it'} ran a longer shuffle test is not known")  # fmt: skip
    if lost:
        said.append(f"an earlier run of the same seed asked for more draws than the {n} there are here, and its "
                    "draws cannot be used: the shuffle test cannot pass; run this test again with at least "
                    f"{needed} draws")  # fmt: skip
    if not said:  # its own draws are the longest: an identical rerun gives an identical result
        return r, own
    note = Disclosure(LONGEST_SERIES_CODE, "; ".join(said), n)
    return replace(
        out, disclosures=(*out.disclosures, note), details={**out.details, "same_seed": info}
    ), best


def _pooled(
    r: NullReport | None, ledger: Path | None, twins: list[tuple[str, bool, str]], seed: int,
    stream: _Stream | None = None,
) -> NullReport | None:  # fmt: skip
    """``r`` with its p (and net p) over the longest series of draws of its own seed (``_longest_series``) and its
    seed twins' (``search.seed_twin_runs``, their draws
    read from ``ledger``): one Phipson-Smyth p over every draw, the run's own observed value against them. Twins of
    one ``seed_key`` draw the same draws: the longest usable series of the group is pooled, and the group is
    missing when none is usable or when one of its runs asked for more (the run's own seed is never a twin).
    ``details["pooled"]`` holds ``seed_twins``
    (the other seeds pooled), ``draws``, ``own_draws`` (of its own seed), ``missing`` (the seeds without usable
    draws), ``needed`` (the draws a new run of such a seed needs to repair it, None when none is missing), ``p_own`` and
    ``p_net_own`` (over its own seed's); the leg's ``draws`` and ``n_used`` count every pooled draw. A leg not done,
    not seeded (``POOLED_NULL_KINDS``) or with no earlier run is returned as it is."""
    stream = stream or _Stream()
    if r is None or r.status != "done" or r.kind not in POOLED_NULL_KINDS or ledger is None:
        return r
    if not twins and not stream.earlier:
        return r
    r, own = _longest_series(r, _draws_of(r, seed), ledger, stream)
    if not twins:
        return r
    compared = _scored(own["compared"], own["no_t"], r.tail, own["compared_none"])
    net = _scored(own["net"], own["no_t"], r.tail)
    groups: dict[str, list[tuple[str, bool]]] = {}
    for rid, series_ok, key in twins:  # in ledger order; a twin without its series has no usable draws
        groups.setdefault(key, []).append((rid, series_ok))
    missing, needed, seeds = 0, None, {int(seed)}
    for runs in groups.values():
        got, most = None, 0
        for rid, series_ok in runs:
            asked, _ = stream.asked(rid, r.kind)
            most = max(most, asked or 0)
            leg = _stored_leg(ledger, rid, r, asked) if series_ok else None
            if leg is None or leg["seed"] in seeds:
                continue
            if got is None or leg["draws"] > got["draws"]:
                got = leg
        if (
            got is None or got["draws"] < most
        ):  # a longer series of that seed is gone: a shorter one is no stand-in
            missing += 1
            needed = max(needed or NULL_DRAWS_MIN_P, most)
            continue
        seeds.add(got["seed"])
        compared += _scored(got["compared"], got["no_t"], r.tail, got["compared_none"])
        net += _scored(got["net"], got["no_t"], r.tail)
    k = len(seeds) - 1
    info = {"seed_twins": k, "draws": len(compared), "own_draws": own["draws"], "missing": missing,
            "needed": needed, "p_own": r.p, "p_net_own": r.p_net}  # fmt: skip
    gone = f"{missing} seed{'s' if missing != 1 else ''} of its twins without usable stored draws"
    if missing:
        gone += f" (run {'them' if missing != 1 else 'it'} again with at least {needed} draws, then this one)"
    if k:
        text = (f"this run has twins of {k} other seed{'s' if k != 1 else ''} (the same series under the same "
                f"settings): the shuffle test's p is taken over {len(compared)} draws, its own "
                f"{own['draws']} and theirs" + (f"; {gone}" if missing else ""))  # fmt: skip
    else:
        text = (
            f"this run has seed twins but {gone}: the draws cannot be pooled, so the shuffle test cannot pass"
        )
    out = _rescored(r, compared, net)
    note = Disclosure("null_pooled_over_seed_twins", text, k)
    return replace(out, disclosures=(*r.disclosures, note), details={**r.details, "pooled": info})


def _store_draws(real: BacktestResult, legs: list[NullReport | None], sheet: StrategySheet) -> None:
    """Keep a recorded run's own seeded draws in its ledger (``search.write_null_draws``), for a later twin."""
    led = getattr(real, "ledger", None) or {}
    keep = {r.kind: _draws_of(r, sheet.seed) for r in legs if r is not None and r.status == "done"
            and r.kind in POOLED_NULL_KINDS}  # fmt: skip
    if led.get("recorded") and keep:
        write_null_draws((getattr(real, "result_inputs", None) or {}).get("ledger_path"), str(led["run_id"]), keep,
                         {k: null_draws_of_sheet(sheet, k) for k in SEEDED_NULL_KINDS})  # fmt: skip


def _leg_reasons(r: NullReport, registered: RegisteredInference) -> list[str]:
    own = _own_leg_reasons(r, registered)
    if any((r.details.get(k) or {}).get("missing") for k in ("pooled", "same_seed")):
        return [*own, SEED_TWIN_DRAWS_MISSING_REASON]
    return own


def _own_leg_reasons(r: NullReport, registered: RegisteredInference) -> list[str]:
    if r.status == "not_enough_data":
        if math.isnan(r.observed):  # the run's own t is missing: the registered reason says why
            if registered.reason in ("zero_variance", "series_hole"):
                return [registered.reason]
            return ["too_few_observations"]
        if r.kind == "time_shift":  # short of the leg's own min_independent (evaluation.nulls.time_shift)
            need = int(r.details.get("min_independent", NULL_DRAWS_MIN_P))
            if r.n_independent is None or r.n_independent < need or r.draws < need:
                return ["independent_shifts_below_min"]
            return ["finite_shifts_below_min"]
        return ["null_draws_below_20"]
    if r.status == "done" and 1.0 / (1.0 + r.n_used) >= DECISION_LEVEL:
        return ["null_draws_below_20"]
    if r.status == "done" and any(d.code == _NULL_P_FLOOR for d in r.disclosures):
        return [_NULL_P_FLOOR]
    return []


def _too_few_to_pass(main: NullReport | None, null_p: float) -> bool:
    """The null legs pass (``null_p`` below ``DECISION_LEVEL``) on a main leg of a seeded kind that stands on fewer than
    ``NULL_PASS_DRAWS_MIN`` draws, its seed twins' and the longest series of its seed included; draws without a usable
    statistic count, since the number chosen is what was drawn. Legs that do not pass keep their answer. Not said beside
    a lost longer series (``SEED_TWIN_DRAWS_MISSING_REASON``) that already asks for as many."""
    if main is None or main.status != "done" or main.kind not in POOLED_NULL_KINDS:
        return False
    lost = (main.details.get("same_seed") or {}).get("needed") or 0
    return null_p < DECISION_LEVEL and max(main.draws, lost) < NULL_PASS_DRAWS_MIN


def _analytic_unavailable(registered: RegisteredInference, correction: str, corrected_p) -> str | None:
    """Why the corrected analytic leg is missing (no finite Sidak-corrected p), or ``None`` when it is there or
    there is no hypothesis to correct. The DSR, an indication, never makes it missing."""
    if correction == "none":
        return None
    if corrected_p is not None and math.isfinite(float(corrected_p)):
        return None
    return f"no Sidak-corrected p: {registered.reason or 'not finite'}"


def _decision(registered: RegisteredInference, correction: str, corrected_p, dsr: DSRResult | None,
              nulls: NullsBlock, real: BacktestResult | None = None,
              net_leg: NetLeg | None = None) -> dict[str, Any]:  # fmt: skip
    legs = [r for r in (nulls.main, nulls.random_text) if r is not None]
    notes: list[str] = []
    if nulls.main is None:
        notes.append("nulls_not_run")
    for r in legs:
        if r.status == "not_run":
            notes.extend(d.code for d in r.disclosures)
        if r.status == "refused":
            notes.append("null_refused")
    if correction == "none":
        notes.append("no_hypothesis")
    reasons: list[str] = []
    rho = registered.method == "amihud_hurvich" and registered.extra.get("ah_reason") == "not_enough_data"
    if rho:
        reasons.append("rho_c_ge_1")
    if (registered.reason == "not_enough_data" and not rho) or registered.n < INFERENCE_MIN_N:
        reasons.append("too_few_observations")
    for r in legs:
        reasons.extend(_leg_reasons(r, registered))
    null_p = combined_null_p(*legs) if legs else math.nan
    if _too_few_to_pass(nulls.main, null_p):
        reasons.append(NULL_DRAWS_TOO_FEW_REASON)
    judged = net_leg.judged if net_leg is not None else None
    clamped = net_leg is not None and net_leg.clamped
    if clamped:  # the net leg is the analytic leg and cannot judge: no corrected p
        correction, corrected_p = "sidak", None
    if judged is not None:  # the analytic leg is the net leg: its series, Sidak with the family's variants
        if judged.reason == "not_enough_data" or judged.n < INFERENCE_MIN_N:
            reasons.append("too_few_observations")
        correction, corrected_p = "sidak", net_leg.corrected_p
    reasons = list(dict.fromkeys(reasons))
    on_net = judged is not None or clamped
    analytic = _analytic_unavailable(judged if judged is not None else registered, correction, corrected_p)
    if analytic is not None:
        notes.append("analytic_leg_unavailable")
    ran = [r for r in legs if r.status != "not_run"]
    bk = None if real is None else real.bankruptcy
    ruin = None if real is None else real.ruin
    broke = judged is not None and net_leg.reference_bankrupt is not None
    unrecorded = real is not None and not (getattr(real, "ledger", None) or {}).get("recorded")
    degraded = (
        reasons
        + ([BANKRUPT_REASON] if bk is not None else [])
        + ([REFERENCE_BANKRUPT_REASON] if broke else [])
        + ([EXPOSURE_CLAMPED_REASON] if clamped else [])
        + ([NOT_RECORDED_REASON] if unrecorded else [])
    )
    attainable = (
        bool(ran) and all(r.status == "done" for r in ran) and not degraded and correction != "none"
        and math.isfinite(null_p) and analytic is None
    )  # fmt: skip
    # a bankrupt run is never attainable, in either mode: the null's worst-value rule for draws bankrupt before
    # they have a t (``nulls.WORST_VALUE``) leans towards the strategy, and is valid only because of this
    return json_safe({
        "rule": DECISION_RULE, "correction": correction, "analytic_p_corrected": corrected_p,
        "dsr": None if dsr is None or on_net else dsr.dsr, "null_p": null_p,
        "null_legs": [{"kind": r.kind, "status": r.status, "p": r.p, "n_used": r.n_used} for r in legs],
        "attainable": attainable, "not_enough_data": reasons, "degraded_reasons": degraded,
        "bankrupt": None if bk is None else {"session": bk.session.isoformat(), "mode": bk.mode,
                                             "raw_final_attribution": bk.raw_final_attribution},
        "ruin": None if ruin is None else {"session": ruin.session.isoformat(), "drawdown": ruin.drawdown,
                                           "level": ruin.level},
        "disclosures": list(dict.fromkeys(notes)), "verdict": None, "reason": EXPLORATORY_REASON,
        "analytic_leg": "net_leg" if on_net else "registered",
    })  # fmt: skip


NOT_RECORDED_REASON = "not_recorded"
"""The degraded reason of a run recorded in no search ledger (``RunOptions(ledger=False)``, ``--ledger off``): its
correction counts it as the only trial, which nothing checks, so it is never attainable [OURS]."""

EXPOSURE_CLAMPED_REASON = "net_leg_exposure_clamped"
"""The degraded reason of a net leg whose matched equal-weight book would be held beyond ``EW_EXPOSURE_MAX``: at
the bound it would leave the rest of the book's exposure, a market beta, in the judged series, so the net leg
cannot judge and the rule is not attainable [OURS]."""

REFERENCE_BANKRUPT_REASON = "net_leg_reference_bankrupt"
"""The degraded reason of a net leg whose reference (the matched book, the benchmark) went bankrupt first or on
the strategy's session: its judged series stops the session before, and the rule is not attainable."""

BANKRUPT_REASON = "bankrupt"
"""The degraded reason of a run whose attribution equity reached zero (``BacktestResult.bankruptcy``, in either
``on_bankrupt`` mode): listed in ``decision["degraded_reasons"]`` after the ``not_enough_data`` reasons, never
among them; the rule is not attainable."""


STALE_SUFFIX = ".stale.jsonl"
"""A run directory's null checkpoint whose head is another sheet's, data's, model code's or null's is moved to
``nulls/<kind>.stale.jsonl`` (an earlier one replaced) and the leg starts afresh [OURS]."""


def _fresh_checkpoint(
    out: Path | None, sheet: StrategySheet, real: BacktestResult, kind: str
) -> list[Disclosure]:
    """Move aside the run directory's checkpoint of ``kind`` when its head does not match this run (an edited
    sheet, other data or model code): a run directory is reused across variants, so a stale checkpoint must not
    fail the run. An explicit ``run_null(checkpoint=...)`` keeps its hard ``[bad_checkpoint]``."""
    if out is None:
        return []
    path = out / "nulls" / f"{kind}.jsonl"
    if not path.is_file():
        return []
    with path.open("rb") as f:
        first = f.readline()
    if not first.strip():
        return []
    try:
        found = json.loads(first)
        want = _checkpoint_head(sheet, real, kind, math.nan)
        # the observed value is not known yet; a head that differs only there is caught by the leg itself
        # ([bad_checkpoint]), and _run_leg moves it aside as well
        same = isinstance(found, dict) and {k: v for k, v in found.items() if k != "observed"} == {
            k: v for k, v in want.items() if k != "observed"
        }
    except ValueError:
        same = False
    if same:
        return []
    os.replace(path, path.with_name(f"{kind}{STALE_SUFFIX}"))
    return [Disclosure("null_checkpoint_discarded", f"the run directory's {kind} checkpoint belonged to another "
                       f"sheet, data, model code or null: moved to nulls/{kind}{STALE_SUFFIX}, the leg ran afresh")]  # fmt: skip


def _main_kind(sheet: StrategySheet, real: BacktestResult) -> str:
    kind = sheet.evaluation.nulls.kind
    if kind != "auto":
        return kind
    median = _median_universe(sheet, real)
    return "relabel" if median is not None and median >= RELABEL_MEDIAN_MIN else "time_shift"


def _reads_text(sheet: StrategySheet) -> bool:
    return any(i in RANDOM_TEXT_INPUTS for i in _model_info(sheet).inputs)


def evaluate(
    sheet: StrategySheet,
    catalog,
    real: BacktestResult,
    *,
    workers: int = 1,
    out_dir: str | Path | None = None,
    progress: Callable[[str, int, int], None] | None = None,
    lock_held: bool = False,
    null_estimate: bool = False,
) -> Evaluation:
    """The ``Evaluation`` of ``real``, a complete run of ``sheet`` on ``catalog`` (see the module docstring).
    ``workers`` goes to the null legs; ``out_dir`` (the run directory) keeps their checkpoints in ``nulls/``
    and lets the random-text and time-shift legs write their status phases; ``progress(phase, done, total)``
    is called at the phases ``baselines``, ``nulls`` and ``random_text``. Each null leg takes the run directory's
    lock (``jobs.run_lock``) unless ``lock_held`` says the caller already holds it, as ``run_backtest`` does. Refused: ``[bad_option]`` (a run of
    another sheet, or a cut run), ``[ledger_prefix_mismatch]`` (the ledger no longer holds the run's
    completion entry as written). The evaluation holds one BLAS thread (``engine.one_blas_thread``), as the run
    it evaluates does."""
    with one_blas_thread():
        return _evaluate(
            sheet,
            catalog,
            real,
            workers=workers,
            out_dir=out_dir,
            progress=progress,
            lock_held=lock_held,
            null_estimate=null_estimate,
        )


def _run_leg(sheet, catalog, real, out: Path | None, disclosures: list[Disclosure], *, kind: str,
             **kw) -> NullReport:  # fmt: skip
    """``run_null`` into the run directory ``out``; a ``[bad_checkpoint]`` on the directory's own checkpoint
    (one ``_fresh_checkpoint`` let through: a head that differs only in ``observed``, or a damaged file) moves it
    aside as a stale one is and reruns the leg once [OURS: a reused run directory must not fail the run]."""
    try:
        return run_null(sheet, catalog, real, kind=kind, out_dir=out, **kw)
    except QuantLabError as e:
        path = None if out is None else out / "nulls" / f"{kind}.jsonl"
        if e.code != "bad_checkpoint" or path is None or not path.is_file():
            raise
        from quant_lab.backtest.jobs import scrub_paths

        why = scrub_paths(e.message)
    os.replace(path, path.with_name(f"{kind}{STALE_SUFFIX}"))
    disclosures.append(Disclosure("null_checkpoint_discarded", f"the run directory's {kind} checkpoint could not be "
                                  f"read back for this run ({why}): moved to nulls/{kind}{STALE_SUFFIX}, the leg ran "
                                  "afresh"))  # fmt: skip
    return run_null(sheet, catalog, real, kind=kind, out_dir=out, **kw)


def _estimate_reason(r: NullReport, registered: RegisteredInference) -> str:
    if r.status == "not_enough_data":
        return ", ".join(_leg_reasons(r, registered)) or "not_enough_data"
    codes = ("null_identity", "random_text_off", "random_text_not_applicable")
    return "; ".join(d.message for d in r.disclosures if d.code in codes) or r.status


def _estimate_leg(sheet, catalog, real, kind: str, draws: int, workers: int,
                  registered: RegisteredInference) -> dict[str, Any]:  # fmt: skip
    """One leg of the run-time estimate: ``nulls.time_one_draw`` scaled to ``draws`` over the workers a leg of that
    many draws would use (``min(workers, draws)``, at least 1)."""
    used = max(1, min(int(workers), int(draws)))
    got = nulls_mod.time_one_draw(sheet, catalog, real, kind)
    if isinstance(got, NullReport):
        return {"kind": kind, "status": got.status, "reason": _estimate_reason(got, registered),
                "seconds_per_draw": None, "draws": int(draws), "workers": used, "seconds": None}  # fmt: skip
    each = float(got)
    return {"kind": kind, "status": "timed", "reason": None, "seconds_per_draw": each, "draws": int(draws),
            "workers": used, "seconds": each * int(draws) / used}  # fmt: skip


def null_run_estimate(sheet: StrategySheet, catalog, real: BacktestResult, *, workers: int = 1,
                      registered: RegisteredInference | None = None) -> dict[str, Any]:  # fmt: skip
    """The run-time estimate of the null legs a sheet without ``evaluation.nulls.draws`` would run: one timed draw
    of the main null (``nulls.time_one_draw``; ``kind`` as ``evaluation.nulls.kind`` resolves on this run) and, for
    a model that reads text, one of the random text. ``kind``, ``status`` (``timed``, or the leg's ``refused``,
    ``not_run`` or ``not_enough_data`` with its ``reason`` and no seconds), ``seconds_per_draw``, ``draws``
    (``validate.PROPOSED_NULL_DRAWS``, or the offsets the time shift would use, ``nulls.shift_offsets_used``),
    ``workers`` and ``seconds = seconds_per_draw * draws / workers``; ``random_text`` the same for the random-text
    leg (its draws ``random_text_draws``, else ``PROPOSED_NULL_DRAWS``) or ``None``. Wall-clock: held in memory
    and shown, never written to a result."""
    from quant_lab.backtest.validate import PROPOSED_NULL_DRAWS

    reg = (
        registered
        if registered is not None
        else _registered(sheet, real, _benchmark_of(sheet, catalog, real))
    )
    kind = _main_kind(sheet, real)
    draws = nulls_mod.shift_offsets_used(sheet, real) if kind == "time_shift" else PROPOSED_NULL_DRAWS
    out = _estimate_leg(sheet, catalog, real, kind, draws, workers, reg)
    rt = None
    if _reads_text(sheet):
        n = sheet.evaluation.nulls.random_text_draws or PROPOSED_NULL_DRAWS
        rt = _estimate_leg(sheet, catalog, real, "random_text", n, workers, reg)
    return {**out, "random_text": rt}


def _evaluate(
    sheet, catalog, real, *, workers, out_dir, progress, lock_held, null_estimate=False
) -> Evaluation:
    _check_real(sheet, real)
    out = None if out_dir is None else Path(out_dir)

    def phase(name: str, done: int, total: int) -> None:
        if progress is not None:
            progress(name, done, total)

    disclosures: list[Disclosure] = []
    warnings: list[Disclosure] = []
    bench = _benchmark_of(sheet, catalog, real)
    # 1. the registered inference, and every quantity reported
    quantities = _quantities(sheet, real)
    inferences: dict[str, tuple[RegisteredInference, np.ndarray]] = {}
    for q, sq in quantities:
        series = real.statistic if sq is sheet and real.statistic is not None else None
        if series is None or series.quantity != q:
            series = statistic_series(sq, real, benchmark=bench)
        inferences[q] = (registered_inference(sq, real, series, benchmark=bench),
                         np.asarray(series.values, dtype=float))  # fmt: skip
    registered, values = inferences[quantities[0][0]]
    # 2. the search, on the run's ledger prefix
    counts, trials, check = _search(sheet, real)
    if counts is None:
        disclosures.append(Disclosure("search_not_recorded", "the run is not in a search ledger: the correction "
                                      "counts it as the only trial (N_eff = 1)"))  # fmt: skip
    if counts is not None and sheet.family is None and counts.family is not None:
        disclosures.append(Disclosure("family_defaulted", f"the family is the sheet id {sheet.id}: the ledger holds "
                                      f"{counts.ledger_variants} variants in all"))  # fmt: skip
    changed = _search_changed(sheet)
    if counts is not None and changed:
        disclosures.append(Disclosure("search_parameters_changed", f"evaluation.search sets {changed} (the "
                                      f"defaults are {_search_defaults()}): this run's pairs need "
                                      f"{trials.min_common} common dates"))  # fmt: skip
    if counts is not None and trials.merged_identical:
        k = trials.merged_identical
        disclosures.append(Disclosure("identical_series_merged", f"{k} variant{'s' if k > 1 else ''} stored the "
                                      "same series as an earlier one, put to the same test: merged into it "
                                      f"({trials.n} trials)", k))  # fmt: skip
    if counts is not None and trials.seed_variants:
        k = trials.seed_variants
        disclosures.append(Disclosure("seed_variants", f"{k} variant{'s' if k > 1 else ''} stored a series another "
                                      "variant stored with the same settings under another seed or another sheet id: "
                                      "they count as one trial, and their null draws are pooled into one p (a seed "
                                      "draws the shuffle test again)", k))  # fmt: skip
    if counts is not None and trials.test_variants:
        k = trials.test_variants
        disclosures.append(Disclosure("test_variants", f"an identical series was put to {k} other setting"
                                      f"{'s' if k > 1 else ''} (a direction, a threshold, another sheet field "
                                      "than the seed and the id, or the same sheet recorded by an earlier version): "
                                      f"each is a trial ({k} added to N_eff)", k))  # fmt: skip
    if counts is not None and trials.n_eff_unreliable:
        disclosures.append(Disclosure("n_eff_unreliable", f"{trials.n_comparable} comparable trials for "
                                      f"{registered.n} observations: the effective number of trials is unreliable "
                                      "with more trials than observations"))  # fmt: skip
    wide, large = None, False
    if counts is not None:
        found, wide, large = _ledger_disclosures(sheet, real, counts, trials)
        disclosures.extend(found)
    n_eff = float(trials.n_eff) if trials is not None else 1.0
    correction, corrected_p, dsr = _route(sheet, registered, values, trials)
    indicated = dsr_indicated(sheet)
    by_quantity: dict[str, dict[str, Any]] = {}
    mde: dict[str, dict[str, Any]] = {}
    for q, (inf, v) in inferences.items():
        cp = corrected_p if sheet.hypothesis is not None else _f(sidak(inf.p_one_sided, n_eff))
        by_quantity[q] = json_safe({"estimate": inf.estimate, "t": inf.t, "p_one_sided": inf.p_one_sided,
                                    "correction": "sidak", "corrected_p": cp, "reason": inf.reason})  # fmt: skip
        mde[q] = _mde(inf, v, n_eff, dsr, indicated=indicated and sheet.hypothesis is not None)
    search = SearchBlock(counts, trials, correction, corrected_p, dsr, check, by_quantity)
    risk = None
    if bench is not None:
        risk = json_safe(benchmark_risk(real, bench))
        low = _low_beta(risk)
        if low is not None:
            disclosures.append(low)
    # 3. baselines
    names = [b if isinstance(b, str) else "encoder_free" for b in sheet.evaluation.baselines]
    if bench is not None:
        names.append("benchmark")
    for need in required_baselines(sheet, real):
        if need not in names:
            what = {"equal_weight": "the equal-weight portfolio of the universe",
                    "encoder_free": "the encoder-free sibling of an encoder-based measure"}[need]  # fmt: skip
            missing = Disclosure("baseline_missing", f"no {need} baseline ({what}): declare it in "
                                 "evaluation.baselines")  # fmt: skip
            warnings.append(missing)
            disclosures.append(missing)
    exposure = exposure_of(sheet, real)
    if exposure["clamped"]:
        what = "mean target" if exposure["source"] == "target_mean" else "realised"
        disclosures.append(Disclosure("exposure_clamped", f"the {what} net exposure {exposure['unclamped']:.4g} "
                                      f"is beyond +-{EW_EXPOSURE_MAX:g}: the equal-weight baseline is held at "
                                      f"{exposure['equal_weight']:g}"))  # fmt: skip
    gap = abs(exposure["target_mean"] - exposure["realised"])
    if exposure["realised_raw"] is not None and gap > float(sheet.evaluation.equal_weight.target_gap):
        disclosures.append(Disclosure("exposure_target_realised_gap", f"the mean target net exposure "
                                      f"{exposure['target_mean']:.4g} and the realised one {exposure['realised']:.4g} "
                                      f"differ by {gap:.4g} (above {sheet.evaluation.equal_weight.target_gap:g}): "
                                      "unfilled orders or skipped decisions"))  # fmt: skip
    baselines = []
    runs: dict[float, BacktestResult] = {}
    phase("baselines", 0, len(names))
    for i, name in enumerate(names):
        x = exposure["equal_weight"] if name == "equal_weight" else None
        b = run_baseline(sheet, catalog, real, name, benchmark=bench, exposure=x, source=exposure["source"],
                         runs=runs)  # fmt: skip
        baselines.append(b)
        if b.bankrupt is not None:
            disclosures.append(Disclosure("baseline_bankrupt", f"the {name} baseline went bankrupt on {b.bankrupt}: "
                                          "its figures stop there"))  # fmt: skip
        phase("baselines", i + 1, len(names))
    # 4. the main null, then the random text
    ns = sheet.evaluation.nulls
    main = text = None
    if ns.draws is None:
        disclosures.append(Disclosure("nulls_not_run", "no null was run (evaluation.nulls.draws is unset): the "
                                      "null leg of the decision rule is missing"))  # fmt: skip
    else:
        kind = _main_kind(sheet, real)
        draws = ns.draws if kind == "relabel" else None
        total = draws if draws is not None else 1
        phase("nulls", 0, total)
        disclosures.extend(_fresh_checkpoint(out, sheet, real, kind))
        main = _run_leg(sheet, catalog, real, out, disclosures, kind=kind, draws=draws, workers=workers,
                        lock_held=lock_held, progress=(lambda d, t: phase("nulls", d, t)) if kind == "relabel" else None,
                        exposure_sd=exposure["sd_decision"])  # fmt: skip
        phase("nulls", total, total)
        if _reads_text(sheet):
            rt_draws = ns.random_text_draws if ns.random_text_draws is not None else ns.draws
            run_text = needs_random_text(sheet)
            if run_text:
                phase("random_text", 0, rt_draws)
                disclosures.extend(_fresh_checkpoint(out, sheet, real, "random_text"))
            text = _run_leg(sheet, catalog, real, out, disclosures, kind="random_text", draws=rt_draws,
                            workers=workers, lock_held=lock_held)  # fmt: skip
            if run_text:
                phase("random_text", rt_draws, rt_draws)
            disclosures.extend(d for d in text.disclosures if d.code == "random_text_off")
    if sheet.hypothesis is None:
        disclosures.append(Disclosure("no_hypothesis", "no hypothesis: every quantity is reported with its own "
                                      "Sidak p and no correction for the rule, so the rule is not attainable"))  # fmt: skip
    _store_draws(real, [main, text], sheet)  # the run's own draws, before any twin's are added
    twins: list[tuple[str, bool, str]] = []
    led_path = stream = None
    if trials is not None:  # the twins on the whole prefix, any family or sheet id (rule 9)
        led_path = resolve_ledger((getattr(real, "result_inputs", None) or {}).get("ledger_path"))
        entries = SearchLedger(led_path).entries()
        twins = seed_twin_runs(entries, real.ledger["run_id"], led_path)
        starts = {e.run_id: e for e in entries if e.kind == "start"}
        stream = _Stream(
            tuple(same_seed_runs(entries, real.ledger["run_id"])),
            lambda run_id, kind: null_draws_asked(led_path, starts[run_id], sheet, kind),
        )
    main, text = (_pooled(x, led_path, twins, sheet.seed, stream) for x in (main, text))
    for leg in (main, text):
        if leg is not None:
            disclosures.extend(d for d in leg.disclosures if d.code == LONGEST_SERIES_CODE)
    nulls = NullsBlock(main, text)
    # 5. the net leg of a long-biased book (the matched reference instead of the plain one)
    # one matched equal-weight book for the net leg and the comparison beside it (none when held at cash); the
    # displayed baseline's run is reused when it is held at the same exposure
    nu = net_leg_exposure(sheet, real)
    clamped = nu != _net_leg_raw_exposure(
        sheet, real
    )  # no matched book beyond the bound: the net leg cannot judge
    matched = None
    if not clamped and not _matched_at_cash(sheet, nu):
        matched = runs.get(nu)
        if matched is None:
            matched = equal_weight_run(sheet, catalog, real, nu)
    nl = net_leg(sheet, catalog, real, benchmark=bench, n_trials=trials.n if trials is not None else 1,
                 ew_matched=matched)  # fmt: skip
    disclosures.extend(nl.disclosures)
    if sheet.hypothesis is not None and plain_leg_full_n(nl):  # the plain leg of a long-biased book: full n
        n_full = nl.n_trials
        corrected_p = _f(sidak(registered.p_one_sided, n_full))
        q = sheet.hypothesis.quantity
        by_quantity[q] = {**by_quantity[q], "corrected_p": corrected_p}
        mde[q] = _mde(registered, values, float(n_full), dsr, indicated=indicated)
        search = replace(search, corrected_p=corrected_p, by_quantity=by_quantity)
        if abs(float(nl.gap)) <= float(nl.threshold):  # within the sheet's threshold, beyond the default
            disclosures.append(Disclosure("net_leg_threshold_raised", f"evaluation.net_leg.exposure_threshold "
                                          f"{nl.threshold:g} (the default {FULL_N_GAP:g}) keeps this book's net "
                                          f"exposure {nl.exposure_raw:.4g} on the plain leg: it measures the "
                                          "exposure's beta with any edge"))  # fmt: skip
        raised = "" if nl.threshold == FULL_N_GAP else f"; the sheet's threshold is {nl.threshold:g}"
        disclosures.append(Disclosure("net_leg_sidak_full_n", f"the plain leg of a book whose net exposure "
                                      f"{nl.exposure_raw:.4g} is more than {FULL_N_GAP:g} from the reference (the "
                                      f"default net-leg threshold{raised}) is "
                                      f"corrected by Sidak over the family's {n_full} variant"
                                      f"{'s' if n_full != 1 else ''}, not N_eff (its variants share the market)",
                                      n_full))  # fmt: skip
    estimate = None
    if null_estimate and ns.draws is None:
        estimate = null_run_estimate(sheet, catalog, real, workers=workers, registered=registered)
    compared = comparisons(sheet, real, benchmark=bench, exposure=nu, ew_matched=matched,
                           ew_reason=EXPOSURE_CLAMPED_REASON if clamped else None)  # fmt: skip
    # 6. the cost sensitivity, from the booked costs
    costs = run_costs(sheet, real)
    if costs["net_at"] is not None:
        disclosures.append(Disclosure("costs_scaled_first_order", "the net excess at twice and five times the "
                                      "declared costs subtracts the scaled booked costs: the run's sizing does not "
                                      "follow them (first order); borrow and financing are not scaled"))  # fmt: skip
    if nl.judged is not None and sheet.hypothesis is not None:
        m = _mde(nl.judged, np.zeros(0), float(nl.n_trials))
        if any(d.code == "net_leg_identical_to_baseline" for d in nl.judged.disclosures):
            none = "net_leg_identical_to_baseline"  # no edge to detect over itself
            m = {
                **m,
                "value": None,
                "reason": none,
                "se": None,
                "annualised": None,
                "annualised_reason": none,
            }
        mde[sheet.hypothesis.quantity] = m
    if wide is not None and sheet.hypothesis is not None:  # the whole ledger beside the family
        on_variants = nl.judged is not None or plain_leg_full_n(nl)
        p_w = nl.judged.p_one_sided if nl.judged is not None else registered.p_one_sided
        n_w = float(wide.n) if on_variants else float(wide.n_eff)
        lw = json_safe({"n_eff": n_w, "corrected_p": _f(sidak(p_w, n_w)) if p_w is not None else None,
                        "counts": "variants" if on_variants else "n_eff"})  # fmt: skip
        search = replace(search, ledger_wide=lw)
        c = search.counts
        if large:
            disclosures.append(Disclosure("family_small_ledger_large", f"the family {c.family!r} holds "
                                      f"{c.family_variants} of the ledger's {c.ledger_variants} variants (at least "
                                      f"{sheet.evaluation.search.ledger_family_ratio:g} times): over the whole "
                                      f"ledger the count is {n_w:.4g} and the corrected p {_num_text(lw['corrected_p'])}",
                                      c.ledger_variants))  # fmt: skip
    decision = _decision(registered, correction, corrected_p, dsr, nulls, real, net_leg=nl)
    on_cash = _beta_on_cash(risk, None if sheet.hypothesis is None else sheet.hypothesis.quantity,
                            decision["analytic_leg"])  # fmt: skip
    if on_cash is not None:
        disclosures.append(on_cash)
    if decision["analytic_leg"] == "registered":
        disagree = _route_disagreement(corrected_p, dsr)
        if disagree is not None:
            disclosures.append(disagree)
    analytic = (_analytic_unavailable(nl.judged, "sidak", nl.corrected_p) if nl.judged is not None
                else _analytic_unavailable(registered, correction, corrected_p))  # fmt: skip
    if analytic is not None:
        disclosures.append(Disclosure("analytic_leg_unavailable", f"the corrected analytic leg is missing ({analytic}): "
                                      "the rule is not attainable"))  # fmt: skip
    return Evaluation(
        registered,
        risk,
        search,
        baselines,
        nulls,
        mde,
        decision,
        disclosures,
        warnings,
        exposure,
        nl,
        compared,
        costs,
        estimate,
        gain_inputs(sheet, real, values, nl, decision, benchmark=bench, matched=matched),
    )


def gain_inputs(sheet: StrategySheet, real: BacktestResult, values: np.ndarray, nl: NetLeg | None,
                decision: dict[str, Any], *, benchmark: BacktestResult | None = None,
                matched: BacktestResult | None = None) -> dict[str, float | None]:  # fmt: skip
    """``Evaluation.gain_inputs``: ``volatility_annual`` the standard deviation (ddof 1) of the judged series
    times the square root of ``PERIODS_PER_YEAR`` (the registered series, residuals for ``alpha``, or the net leg's
    judged series when it judged; None for ``signal_link``, which is not a return), ``net_mean_annual`` the mean of
    the attribution return on the sessions the metrics read (``metrics_cut``) times ``PERIODS_PER_YEAR``, and
    ``reference_compounded`` the compounded annual return of the judged leg's reference on those sessions, as
    ``metrics.cagr`` compounds the strategy's (``_compounded``): cash (the cash return) for the excess return, the
    benchmark run for the active return, and when the net leg judged the matched book (``matched``) or the
    benchmark held at the net leg's exposure over cash; None for ``alpha`` (registered or the net leg's: its
    reference is the benchmark at the book's own beta, which does not compound as a run), for ``signal_link``, and
    for a reference without a return on every one of those sessions; ``benchmark_compounded`` the same figure for the
    benchmark a relative hypothesis (``active_return``, ``alpha``) names."""
    h = sheet.hypothesis
    quantity = h.quantity if h is not None else "excess_return"
    on_net = decision.get("analytic_leg") == "net_leg" and nl is not None
    sd = None
    if quantity != "signal_link":
        sd = nl.judged_sd if on_net else _sd1(values)
    eq, _ = metrics_cut(real)
    r = eq["attribution_return"].to_numpy(dtype=float) if len(eq) else np.zeros(0)
    r = r[np.isfinite(r)]
    sessions = list(eq["session"]) if len(eq) else []
    cash = eq["cash_return"].to_numpy(dtype=float) if len(eq) else np.zeros(0)

    def on_sessions(run: BacktestResult | None) -> np.ndarray | None:
        if run is None or not len(run.equity):
            return None
        a = run.equity.set_index("session")["attribution_return"]
        return a.reindex(sessions).to_numpy(dtype=float)

    ref: np.ndarray | None = None
    if quantity == "signal_link":
        ref = None
    elif on_net and nl.against == "equal_weight":
        ref = on_sessions(matched)
    elif on_net and nl.against == "scaled_benchmark":
        b = on_sessions(benchmark)
        ref = None if b is None else cash + float(nl.exposure) * (b - cash)
    elif (on_net and nl.against == "alpha") or (not on_net and quantity == "alpha"):
        ref = None  # alpha's reference is the benchmark at the book's own beta, not a run that compounds
    elif on_net or quantity == "active_return":
        ref = on_sessions(benchmark)
    else:
        ref = cash
    bench = on_sessions(benchmark) if quantity in ("active_return", "alpha") else None
    return {
        "benchmark_compounded": None if bench is None else _compounded(bench, expected=len(sessions)),
        "volatility_annual": None if sd is None else _f(sd * math.sqrt(PERIODS_PER_YEAR)),
        "net_mean_annual": _f(float(r.mean()) * PERIODS_PER_YEAR) if r.size else None,
        "reference_compounded": None if ref is None else _compounded(ref, expected=len(sessions)),
    }


def _compounded(returns: np.ndarray, *, expected: int | None = None) -> float | None:
    """``(prod(1 + r))^(PERIODS_PER_YEAR / T) - 1`` over the ``T`` finite returns, as ``metrics.cagr``; None
    without a return, when the level reaches zero or below, or when fewer than ``expected`` sessions have a return
    (a reference that misses sessions would compound over another span than the strategy)."""
    v = np.asarray(returns, dtype=float)
    v = v[np.isfinite(v)]
    if not v.size or (expected is not None and v.size != expected):
        return None
    level = np.cumprod(1.0 + v)
    if not bool((level > 0).all()):
        return None
    return _f(float(level[-1]) ** (PERIODS_PER_YEAR / v.size) - 1.0)
