"""The conclusion of a backtest result: does it gain, and can we conclude. Every figure here is a function of the
fields a result stores, so a fresh result and an older one read later get the same numbers.

The figures (``figures``) come from the analytic leg the evaluation used (``leg_of``): the registered inference, or
the net leg's judged inference, at the Sidak level over the count that leg's correction used (N_eff, or the
family's full variant count for the net leg and a long-biased book's plain leg).

- ``bar``: what the observed gain had to clear to be told apart from luck, the critical value times the standard
  error of the mean, beyond the threshold.
- ``upper`` / ``lower``: the bound of the effect at the same level, in the registered direction (both two-sided).
- ``detectable``: the true gain the test would catch with power ``evaluate.MDE_POWER`` (``stats.mde_t``), the same
  figure as the result's ``mde``.
- ``noise``: the standard error of the mean, a year (the HAC standard error, so it matches the tests).
- ``years_needed``: the years at this noise for the target gain ``max(observed, useful gain)`` to be detectable,
  ``years x (detectable / target)^2`` (the detectable gain falls as one over the square root of the years at a fixed
  noise) [OURS: a planning figure]. None when it would not exceed the years already used, or when the observed gain
  already clears the bar; beyond ``YEARS_NEEDED_CAP`` it is None and ``years_needed_over_cap`` is true.

``sharpe_needed`` is the planning figure before a run: the annual Sharpe ratio from which a true effect is caught
most of the time with its years and tries, ``(q(1 - a*) + q(power)) / sqrt(years)``, and ``bar_needed`` the one a
result will have to clear, ``q(1 - a*) / sqrt(years)``; ``q`` is Student's t with the run's EWC degrees of freedom
when given, else the normal [OURS: the independent-returns approximation; the run's own figures use N_eff].
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student_t

from quant_lab.backtest.metrics import PERIODS_PER_YEAR
from quant_lab.backtest.sheet import counts_as_try
from quant_lab.errors import QuantLabError
from quant_lab.stats._common import json_safe
from quant_lab.stats.multiple import sidak, sidak_level
from quant_lab.stats.power import mde_t

__all__ = [
    "CONCLUSION_STATUSES",
    "INTEGRITY_REASONS",
    "NEXT",
    "NULL_REASONS",
    "PROPOSED_NULL_DRAWS",
    "REASONS",
    "SENTENCE_PCT_DECIMALS",
    "SENTENCE_SHARPE_DECIMALS",
    "SIGNED_PATHS",
    "TEMPLATES",
    "WHY",
    "YEARS_NEEDED_CAP",
    "Figures",
    "Leg",
    "bar_needed",
    "conclude",
    "conclusion_of",
    "figures",
    "fill",
    "integrity_reasons",
    "leg_kind",
    "leg_of",
    "sharpe_needed",
    "status_of",
]

YEARS_NEEDED_CAP = 100
"""Years beyond which a sentence says these data cannot settle the question, instead of a number [OURS]."""

SENTENCE_PCT_DECIMALS = 1
"""Decimals of a return a year in a sentence ("+4.1 % a year"); the ``numbers`` keep full precision [OURS]."""

SENTENCE_SHARPE_DECIMALS = 2
"""Decimals of a Sharpe ratio in a sentence ("Sharpe 0.93") [OURS]."""

_RETURN_REFERENCE = {"excess_return": "cash", "alpha": "alpha", "active_return": "benchmark"}
_NET_REFERENCE = {"equal_weight": "matched_book", "scaled_benchmark": "scaled_benchmark", "alpha": "alpha"}


@dataclass(frozen=True)
class Leg:
    """The analytic leg a result's decision used, from its stored fields."""

    kind: Literal["registered", "net_leg", "full_n"]
    quantity: str
    direction: Literal["greater", "less", "two_sided"]
    threshold: float
    estimate: float | None
    se: float | None
    nu: int | None
    n: int
    corrected_p: float | None
    count: float
    count_kind: Literal["n_eff", "variants"]
    tries: int
    reference: Literal["cash", "benchmark", "alpha", "matched_book", "scaled_benchmark", "not_a_return"]
    units: str
    years: float | None = None


@dataclass(frozen=True)
class Figures:
    level: float
    corrected_level: float
    crit: float
    bar_annual: float | None
    lower_annual: float | None
    upper_annual: float | None
    detectable: float | None
    detectable_annual: float | None
    detectable_sharpe: float | None
    detectable_over_noise: float | None
    noise_annual: float | None
    sharpe_annual: float | None
    years: float
    target_annual: float | None
    years_needed: float | None
    years_needed_over_cap: bool
    volatility_needed: float | None
    beyond_annual: float | None = None


def leg_kind(body: Mapping[str, Any]) -> Literal["registered", "net_leg", "full_n"]:
    """``net_leg`` when the net leg judged the analytic leg, ``full_n`` for a long-biased book's plain leg (beyond
    ``evaluate.FULL_N_GAP``, the net leg neither judging nor clamped), else ``registered``."""
    from quant_lab.backtest.evaluate import FULL_N_GAP

    if ((body.get("decision") or {}).get("analytic_leg")) == "net_leg":
        return "net_leg"
    nl = body.get("net_leg") or {}
    gap = nl.get("gap")
    if gap is not None and abs(float(gap)) > FULL_N_GAP and not nl.get("clamped"):
        return "full_n"
    return "registered"


def _num(v: Any) -> float | None:
    if v is None:
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _nu(v: Any) -> int | None:
    """Degrees of freedom, or None (the normal) when absent or not a positive number."""
    f = _num(v)
    return int(f) if f is not None and f >= 1 else None


def _period_years(body: Mapping[str, Any]) -> float | None:
    """The period's years from the sessions the metrics read (a quantity counted in decisions has fewer)."""
    n = _num((body.get("metrics") or {}).get("sessions"))
    return None if n is None or n <= 0 else n / PERIODS_PER_YEAR


def leg_of(body: Mapping[str, Any]) -> Leg | None:
    """The leg of a result body (``StrategyResult`` dumped by alias); None without a hypothesis or a registered
    block."""
    if body.get("hypothesis") is None or body.get("registered") is None:
        return None
    kind = leg_kind(body)
    reg = body["registered"]
    inf = reg
    if kind == "net_leg":
        inf = (body.get("net_leg") or {}).get("judged") or reg
    q = str(inf.get("quantity") or reg.get("quantity"))
    search = body.get("search") or {}
    trials = search.get("trials") or {}
    counts = search.get("counts") or {}
    if kind == "registered":
        count, count_kind = trials.get("n_eff"), "n_eff"
    else:
        count, count_kind = trials.get("n"), "variants"
    if q == "signal_link":
        reference = "not_a_return"
    elif kind == "net_leg" and (body.get("net_leg") or {}).get("judged"):
        against = ((inf.get("extra") or {}).get("against")) or (body.get("net_leg") or {}).get("against")
        reference = _NET_REFERENCE.get(str(against), "matched_book")
    else:  # a net leg that could not judge (exposure clamped) ran no matched book: the registered reference
        reference = _RETURN_REFERENCE.get(q, "cash")
    mde = (body.get("mde") or {}).get(q) or {}
    used = max(_num(count) or 1.0, 1.0)
    # the tries a sentence names: the family's variants on the Sidak route, the count the level used otherwise
    family = _num(counts.get("family_variants"))
    tries = round(used) if count_kind == "variants" else max(round(family), 1) if family is not None else 1
    return Leg(
        kind=kind, quantity=q, direction=inf.get("direction") or reg.get("direction") or "greater",
        threshold=float(inf.get("threshold") or 0.0), estimate=_num(inf.get("estimate")), se=_num(inf.get("se")),
        nu=_nu(inf.get("nu")), n=int(inf.get("n") or 0),
        corrected_p=_num((body.get("decision") or {}).get("analytic_p_corrected")),
        count=used, count_kind=count_kind, tries=tries, reference=reference, units=str(mde.get("units") or ""),
        years=_period_years(body) if q == "signal_link" else None,
    )  # fmt: skip


def _quantile(p: float, nu: int | None) -> float:
    return float(norm.ppf(p) if nu is None else student_t.ppf(p, nu))


def figures(leg: Leg, *, useful_gain: float, volatility_annual: float | None,
            count: float | None = None) -> Figures:  # fmt: skip
    """The figures of ``leg`` (``count`` overrides ``leg.count``: today's count for a result read later). Non-finite
    inputs read as missing."""
    from quant_lab.backtest.evaluate import DECISION_LEVEL, MDE_POWER

    c = max(_num(leg.count if count is None else count) or 1.0, 1.0)
    a = sidak_level(DECISION_LEVEL, c)
    two = leg.direction == "two_sided"
    nu = _nu(leg.nu)
    crit = _quantile(1.0 - (a / 2.0 if two else a), nu)
    years = leg.years if leg.years is not None else leg.n / PERIODS_PER_YEAR
    is_return = leg.quantity != "signal_link"
    est, se = _num(leg.estimate), _num(leg.se)
    vol = _num(volatility_annual)
    if est is None or se is None or not se > 0.0:
        return Figures(DECISION_LEVEL, a, crit, None, None, None, None, None, None, None, None, None, years,
                       None, None, False, None)  # fmt: skip
    k = PERIODS_PER_YEAR

    def yr(v: float | None) -> float | None:
        return None if v is None or not is_return else v * k

    sign = -1.0 if leg.direction == "less" else 1.0
    bar = leg.threshold + sign * crit * se
    upper = est + crit * se if leg.direction in ("greater", "two_sided") else None
    lower = est - crit * se if leg.direction in ("less", "two_sided") else None
    try:
        detectable = _num(mde_t(se, nu, a, power=MDE_POWER, sided="two" if two else "one"))
    except QuantLabError:
        detectable = None
    root_n = se * math.sqrt(leg.n) if leg.n > 0 else math.nan
    per_year = math.sqrt(k)
    sharpe = est / root_n * per_year if is_return and root_n > 0 else None
    det_sharpe = (
        detectable / root_n * per_year if is_return and detectable is not None and root_n > 0 else None
    )
    target = years_needed = vol_needed = beyond = None
    over = False
    det_a = yr(detectable)
    if is_return:
        # the detectable gain is a distance beyond the threshold: so is the gain to settle
        if two:
            target = max(abs(est) * k, float(useful_gain))
            beyond = max(abs(est - leg.threshold) * k, float(useful_gain) - abs(leg.threshold) * k)
        else:
            target = max(sign * est * k, float(useful_gain))
            beyond = target - sign * leg.threshold * k
        cleared = abs(est - leg.threshold) > crit * se if two else sign * (est - bar) > 0.0
        # two-sided with a threshold: the effect to catch has no single frame; no planning figure [OURS]
        plan = not (two and leg.threshold != 0.0)
        if plan and det_a is not None and beyond > 0.0 and not cleared:
            yn = years * (det_a / beyond) ** 2
            if yn > YEARS_NEEDED_CAP:
                over = True
            elif math.ceil(yn) > math.ceil(years - 1e-9):  # more than the years a sentence shows
                years_needed = yn
                if vol is not None:
                    vol_needed = vol * beyond / det_a
    return Figures(
        level=DECISION_LEVEL, corrected_level=a, crit=crit, bar_annual=yr(bar), lower_annual=yr(lower),
        upper_annual=yr(upper), detectable=detectable, detectable_annual=det_a, detectable_sharpe=det_sharpe,
        detectable_over_noise=None if detectable is None else detectable / se, noise_annual=yr(se),
        sharpe_annual=sharpe, years=years, target_annual=target, years_needed=years_needed,
        years_needed_over_cap=over, volatility_needed=vol_needed, beyond_annual=beyond if is_return else None,
    )  # fmt: skip


def _planning_level(years: float, tries: int, direction: str) -> float:
    from quant_lab.backtest.evaluate import DECISION_LEVEL

    if not years > 0.0:
        raise QuantLabError("invalid_parameter", f"years must be positive, got {years!r}")
    if not tries >= 1:
        raise QuantLabError("invalid_parameter", f"tries must be at least 1, got {tries!r}")
    if direction not in ("greater", "less", "two_sided"):
        raise QuantLabError(
            "invalid_parameter", f"direction must be greater, less or two_sided, got {direction!r}"
        )
    a = sidak_level(DECISION_LEVEL, float(tries))
    return a / 2.0 if direction == "two_sided" else a


def sharpe_needed(years: float, tries: int, direction: str, *, nu: int | None = None) -> float:
    """The annual Sharpe ratio a true effect needs to be caught most of the time (power ``MDE_POWER``) with these
    years and tries, before a run: ``(q(1 - a*) + q(power)) / sqrt(years)``, ``q`` Student's t with ``nu`` degrees
    of freedom (the run's EWC ``nu``) or the normal without (see the module docstring)."""
    from quant_lab.backtest.evaluate import MDE_POWER

    a = _planning_level(years, tries, direction)
    return float((_quantile(1.0 - a, _nu(nu)) + _quantile(MDE_POWER, _nu(nu))) / math.sqrt(years))


def bar_needed(years: float, tries: int, direction: str, *, nu: int | None = None) -> float:
    """The annual Sharpe ratio a result will have to clear to be told apart from luck, before a run:
    ``q(1 - a*) / sqrt(years)`` (lower than ``sharpe_needed``: a result can clear the bar without power)."""
    a = _planning_level(years, tries, direction)
    return float(_quantile(1.0 - a, _nu(nu)) / math.sqrt(years))


# --- the status and its words ----------------------------------------------------------------------------------

CONCLUSION_STATUSES = ("significant", "cannot_conclude", "no_useful_gain", "cannot_answer")
"""The answers to "can we conclude?", in the order of the documentation."""

PROPOSED_NULL_DRAWS = 200
"""The null draws a fix proposes when the shuffle test did not run (the confirmatory minimum) [OURS]."""

SIGNED_PATHS = (
    "gain.",
    "numbers.observed_annual",
    "numbers.best_annual",
    "numbers.bar_annual",
    "numbers.lower_annual",
    "numbers.upper_annual",
    "numbers.threshold_annual",
)
"""Placeholders whose percentage carries its sign ("+4.1 %"); every other percentage is a size ("5.2 %")."""

NULL_REASONS = frozenset(
    {
        "independent_shifts_below_min",
        "finite_shifts_below_min",
        "null_draws_below_20",
        "null_p_floor_above_level",
        "seed_twin_draws_missing",
        "null_draws_too_few_to_pass",
    }
)
"""Degraded reasons that come from the shuffle test: they block only "significant", never an answer the main test
gives alone (cannot conclude on noise, no useful gain) [OURS]."""

FEW_DRAWS = "null_draws_too_few_to_pass"  # evaluate.NULL_DRAWS_TOO_FEW_REASON (a test checks)
WAITS_FOR_SHUFFLE = ("nulls_not_run", FEW_DRAWS)
"""The cases whose answer only waits for the shuffle test, run at all or run on enough draws."""

MOVED_SHUFFLE = "use the shuffle test that moves positions in time"
LONGER = "use a longer period"
REPORT_IT = "report it with the run directory"
SHUFFLE_WORDS = {
    "time_shift": "the same positions moved in time, to see whether luck does as well",
    "relabel": "the same scores given to other instruments, to see whether luck does as well",
}
"""What the shuffle test does, by its kind (``explain.main_null``)."""

REASONS: dict[str, tuple[str, str | None, str]] = {
    "too_few_observations": ("there are too few observations", "period.start", "use a longer period"),
    "rho_c_ge_1": ("the score is too persistent to correct", "signal", "use a score that changes more often"),
    "zero_variance": ("the judged series does not vary", "signal", "check the signal and the universe"),
    "series_hole": ("the statistic series has a hole", "period", "check the data over the period"),
    "independent_shifts_below_min": ("too few independent time shifts for the shuffle test",
                                     "period.start", LONGER),
    "finite_shifts_below_min": ("too few time shifts could be tested for the shuffle test", "period.start", LONGER),
    "null_draws_below_20": ("too few shuffles were usable", "evaluation.nulls.draws",
                            "run the shuffle test again with more draws"),
    "null_p_floor_above_level": ("the shuffle test cannot reach a small enough chance with this universe",
                                 "evaluation.nulls.kind", f"{MOVED_SHUFFLE}, or more instruments"),
    "seed_twin_draws_missing": ("the shuffle draws of an earlier run of this sheet are not stored or not usable",
                                None,
                                "run the earlier seeds of this test again, so that their draws are stored, then this one"),
    "null_draws_too_few_to_pass": ("the shuffle test has too few draws to pass", "evaluation.nulls.draws",
                                   f"run the shuffle test with {PROPOSED_NULL_DRAWS} draws"),
    "bankrupt": ("the book went bankrupt", "portfolio.gross", "lower the leverage or check the strategy"),
    "net_leg_reference_bankrupt": ("the holdings it is compared with went bankrupt first", "evaluation.net_leg",
                                   "judge the book against cash or lower its exposure"),
    "net_leg_exposure_clamped": ("the exposure is beyond what the holdings it is compared with can take", "portfolio.gross",
                                 "lower the exposure"),
    "not_recorded": ("the run was not recorded in the search ledger, so its tries cannot be counted", None,
                     "run it again without --ledger off"),
    "no_hypothesis": ("no hypothesis was declared", "hypothesis", "say what the test must show, for example that it beats cash"),
    "nulls_not_run": ("the shuffle test did not run", "evaluation.nulls.draws",
                      f"run the shuffle test with {PROPOSED_NULL_DRAWS} draws"),
    "null_refused": ("the shuffle test was refused", "evaluation.nulls.kind",
                     "use the other kind of shuffle test"),
    "analytic_leg_unavailable": ("the main test could not be computed", "period.start", LONGER),
    "nothing_to_judge": ("the judged series cannot be measured (it does not vary, or its spread is missing)", "evaluation.net_leg",
                         "judge the book against another reference"),
    "not_attainable": ("a part of the decision rule could not be computed", None,
                       REPORT_IT),
    "evaluation_not_run": ("the evaluation did not run (the run was cut short)", None,
                           "run the whole period"),
    "lookahead_failed": ("the model read data from after its decisions, as the look-ahead test found", "signal",
                         "make the model read only what is known at each decision, then run again"),
    "journal_check_failed": ("the run's journal fails its own check, so its booked figures cannot be trusted",
                             None, "run again; if the check fails again, report it with the run directory"),
}  # fmt: skip
"""Each reason a run cannot answer: ``(sentence, field to change or None, fix)``. The fix is a sentence for the person; the field says where in the
sheet, None when nothing of the sheet changes."""

_A_NEW_TRY = " (a new try)"
_NOT_COUNTED = "it is the same test, and the count goes up by one because this run was not counted"


def _refused(body: Mapping[str, Any], shuffle: Mapping[str, Any]) -> tuple[str, str | None, str]:
    """Why a shuffle test was refused, from the leg's own disclosure, and the way out."""
    sentence, field, fix = REASONS["null_refused"]
    nulls = body.get("nulls") or {}
    for leg in ("main", "random_text"):
        rep = nulls.get(leg) or {}
        if rep.get("status") != "refused":
            continue
        if leg == "random_text":
            why = "random words gave the same result, so the signal does not depend on the text"
            return (
                f"{sentence}: {why}",
                "signal",
                "make the model read its text at each decision, then run again",
            )
        said = " ".join(
            str(d.get("message")) for d in rep.get("disclosures") or [] if d.get("code") == "null_identity"
        )
        why = ("there is only one instrument, so no other can take its scores" if said.startswith("one entity")
               else "no decision had two instruments with a score, so there was nothing to exchange")  # fmt: skip
        years = shuffle.get("years_needed")
        more = (
            "" if years is None else f", on a longer period: that one needs about {_years_words(years)} here"
        )
        return f"{sentence}: {why}", field, f"{MOVED_SHUFFLE}{more}"
    return sentence, field, fix


def _years_words(years: int) -> str:
    return f"{years} year{'' if years == 1 else 's'}"


def _missing_draws(body: Mapping[str, Any]) -> tuple[str, str | None, str] | None:
    """Which earlier draws a shuffle test misses and how many make them again, from the legs' details (``needed``);
    None for a result written before they said it, which misses another seed's (``REASONS``)."""
    nulls = body.get("nulls") or {}
    needs = {(block, leg): (((nulls.get(leg) or {}).get("details") or {}).get(block) or {}).get("needed")
             for block in ("pooled", "same_seed") for leg in ("main", "random_text")}  # fmt: skip

    def many(block: str) -> str:
        main, text = needs[block, "main"], needs[block, "random_text"]
        each = ([] if main is None else [f"at least {int(main)} draws"]) + (
            [] if text is None else [f"at least {int(text)} random-text draws"]
        )
        return " and ".join(each)

    said, fixes, field = [], [], None
    if many("pooled"):
        said.append("the shuffle draws of another seed of this test are not stored or not usable")
        fixes.append(f"run the earlier seeds of this test again with {many('pooled')}, then this one")
    if many("same_seed"):
        said.append("an earlier run of this test asked for more shuffle draws, which cannot be used here")
        fixes.append(f"run this test again with {many('same_seed')}")
        only_text = needs["same_seed", "main"] is None
        field = f"evaluation.nulls.{'random_text_draws' if only_text else 'draws'}"
    return ("; ".join(said), field, "; ".join(fixes)) if fixes else None


def _reason(code: str, body: Mapping[str, Any], shuffle: Mapping[str, Any] | None) -> dict[str, Any]:
    """``REASONS[code]`` with what the run and its sheet add: the years the time shift needs when the period is too
    short for it, the draws that repair a shuffle test missing earlier ones, those a shuffle test stands on when they are too few, why a leg
    was refused, why the main test is missing."""
    sentence, field, fix = REASONS.get(code, (code.replace("_", " "), None, REPORT_IT))
    shuffle = shuffle or {}
    years = shuffle.get("years_needed")
    waits = code == "nulls_not_run" and shuffle.get("kind") == "time_shift"
    if years is not None and (waits or code in ("independent_shifts_below_min", "finite_shifts_below_min")):
        sentence, field = f"the shuffle test needs about {_years_words(years)} here", "period.start"
        fix = LONGER + _A_NEW_TRY
    elif years is not None and code == "null_p_floor_above_level":
        field, fix = "universe", "use more instruments"
    elif code == "null_refused":
        sentence, field, fix = _refused(body, shuffle)
    elif code == "seed_twin_draws_missing":
        sentence, field, fix = _missing_draws(body) or (sentence, field, fix)
    elif code == FEW_DRAWS:
        from quant_lab.backtest.evaluate import NULL_PASS_DRAWS_MIN

        draws = _num(((body.get("nulls") or {}).get("main") or {}).get("draws"))
        if draws is not None:
            sentence = (
                f"the shuffle test has {int(draws)} draws here and can pass only from {NULL_PASS_DRAWS_MIN}"
            )
    elif code == "analytic_leg_unavailable":
        cause = (body.get("registered") or {}).get("reason")
        cause = "too_few_observations" if cause == "not_enough_data" else cause
        if cause in REASONS:
            why, field, fix = REASONS[cause]
            sentence = f"{sentence}: {why}"
    return {"code": code, "text": sentence, "field": field, "fix": fix}


def _reasons_text(reasons: list[dict[str, Any]]) -> str:
    return "; ".join(
        f"{r['text']}: {r['fix']}" if r["fix"].endswith(_A_NEW_TRY) else f"{r['text']} ({r['fix']})"
        for r in reasons
    )


INTEGRITY_REASONS = ("lookahead_failed", "journal_check_failed")
"""Reasons that come before every other answer (rule 4 of the daily review of 2026-12-24): a look-ahead test that
failed (``lookahead_test.status``) or a journal that fails its own check (``journal.check.ok``) reads "cannot
answer", whatever the tests say, and the gain line says why its figures are not a gain."""


def reference_words(
    reference: str,
    *,
    names: int | None = None,
    known: bool = True,
    benchmark: str | None = None,
    short: bool = False,
) -> str:
    """What a result is compared with, in plain words. ``names``: the instruments held (None: they vary; with
    ``known`` false, the result does not say); ``benchmark``: its name; ``short``: a book that is short on average is
    compared with a short."""
    name = benchmark or "the benchmark"
    if reference == "matched_book":
        if not known:
            return f"the same holdings {'sold short' if short else 'kept'} all the time at the same average position"
        what = "instrument" if names == 1 else "instruments"
        how = f"{'sold short' if short else 'held'}{'' if names == 1 else ' in equal parts'}"
        return f"the same {what} {how} all the time at the same average position"
    return {
        "cash": "cash",
        "benchmark": name,
        "alpha": f"{name} held in proportion to the rule's market exposure",
        "scaled_benchmark": f"{name} {'sold short' if short else 'held'} at the same average position",
        "not_a_return": "the next returns",
    }[reference]


def _subject(reference: str, words: str, *, short: bool, one: bool) -> str:
    """Who "gained 1.5 % a year" in an answer: never "it", which reads as the strategy."""
    if reference in ("cash", "benchmark"):
        return words
    them = "it" if one else "them"
    return f"{f'selling {them} short' if short else f'holding {them}'} at that average position"


EXPOSURE_APART = 0.1
"""How far from 100 % of the money the average position is when the answer about a benchmark says it [OURS]: beyond, part of a lead or a shortfall is the size of the position."""

MONEY_QUESTION = "Does it make money?"
BEAT_QUESTION = "Does it beat {words}?"
LINK_QUESTION = "Does the signal follow the next returns?"

TEMPLATES: dict[str, str] = {
    "money.yes": "Yes: {{ gain.compounded | pct }} a year after costs.",
    "money.no": "No: {{ gain.compounded | pct }} a year after costs.",
    "money.even": "Even: it neither gained nor lost after costs.",
    "money.unknown": "Not known: its return a year cannot be compounded.",
    "money.bankrupt": "No: the book went bankrupt on {{ gain.bankrupt_session }}.",
    "money.cut": "Not measured: the run was cut short.",
    "money.cut.comp": "Not measured: the run was cut short; {{ gain.compounded | pct }} a year after costs over the part "
                      "run.",
    "money.no_question": " No question was put to the engine, so it is compared with nothing.",
    "beats.yes": "Yes: by {{ numbers.lead_size | pct }} a year",
    "beats.no": "No: behind by {{ numbers.lead_size | pct }} a year",
    "beats.even": "Even: the same return a year",
    "beats.gained": " ({{ gain.subject }} gained {{ numbers.reference_size | pct }} a year",
    "beats.lost": " ({{ gain.subject }} lost {{ numbers.reference_size | pct }} a year",
    "beats.level": " ({{ gain.subject }} neither gained nor lost",
    "beats.held.gained": "; {{ gain.holding_words }} gained {{ numbers.holding_size | pct }} a year",
    "beats.held.lost": "; {{ gain.holding_words }} lost {{ numbers.holding_size | pct }} a year",
    "beats.held.level": "; {{ gain.holding_words }} neither gained nor lost",
    "beats.end": ").",
    "beats.yes.days": "Yes: its average day does better. No return a year can be given for this comparison.",
    "beats.no.days": "No: its average day does worse. No return a year can be given for this comparison.",
    "beats.even.days": "Even: its average day does the same.",
    "beats.unmeasured": "Not measured: the comparison could not be computed.",
    "beats.less.yes": " The hypothesis says it does worse, and it does.",
    "beats.less.no": " The hypothesis says it does worse, and it does not.",
    "costs.behind": " Its trading costs, {{ numbers.costs_annual | pct }} a year, put it behind: before them it was ahead.",
    "costs.loss": " Its trading costs, {{ numbers.costs_annual | pct }} a year, turned a gain into a loss.",
    "swings.down": " Its average day is ahead, which is what the test reads; its swings cost more than that once "
                   "compounded.",
    "swings.up": " Its average day is behind, which is what the test reads; compounding turns that around.",
    "beats.exposure": " On average it {{ gain.held_words }} of the money: part of the "
                      "difference is how much it held, not what it chose.",
    "beats.other": " The test below reads another comparison: {{ gain.reference_words }}",
    "beats.other.alpha": " The test below reads another comparison: {{ gain.reference_words }}.",
    "link.slope": "The signal's slope on the next returns is {{ gain.vs_reference | num }} per unit of score; a slope is not a gain in money.",
    "link.correlation": "The signal's average rank correlation with the next returns is {{ gain.vs_reference | num }}; a correlation is not a gain in money.",
    "link.unmeasured": "Not measured: the link with the next returns could not be computed.",
    "gain.useful_changed": " The useful gain was changed after earlier runs of this family (see the disclosure useful_gain_changed).",
    "gain.read_ahead": "The look-ahead test failed: the model read data from after its decisions, so these figures "
                       "are not a gain it could have made. ",
    "gain.journal_broken": "The run's journal fails its own check, so these booked figures may be wrong. ",
    "status.significant": "Significant in exploration: after {{ numbers.tries_text }} counted, this {{ gain.judged }} "
                          "is unlikely to be luck (its tested Sharpe ratio, {{ numbers.observed_sharpe | num }}, cleared the "
                          "bar of {{ numbers.bar_sharpe | num }} and the shuffle test). To confirm on a period kept "
                          "aside.",
    "status.significant.ic": "Significant in exploration: after {{ numbers.tries_text }} counted, this link is "
                             "unlikely to be luck. To confirm on a period kept aside.",
    "status.significant.less": "Significant in exploration: after {{ numbers.tries_text }} counted, this "
                               "{{ gain.judged }} is unlikely to be luck (its tested Sharpe ratio, "
                               "{{ numbers.observed_sharpe | num }}, went below {{ numbers.bar_sharpe | num }} and it "
                               "passed the shuffle test). To confirm on a period kept aside.",
    "status.significant.two_sided": "Significant in exploration: after {{ numbers.tries_text }} counted, this "
                                    "{{ gain.judged }} is unlikely to be luck (its tested Sharpe ratio, "
                                    "{{ numbers.observed_sharpe | num }}, was further than "
                                    "{{ numbers.bar_distance_sharpe | num }} from {{ numbers.threshold_words }} and it "
                                    "passed the shuffle test). To confirm on a period kept aside.",
    "status.significant.two_sided.thr": "Significant in exploration: after {{ numbers.tries_text }} counted, this {{ gain.judged }} is unlikely to be luck (its tested Sharpe ratio, {{ numbers.observed_sharpe | num }}, was further than {{ numbers.bar_distance_sharpe | num }} from the threshold of {{ numbers.threshold_sharpe | num }} and it passed the shuffle test). To confirm on a period kept aside.",
    "status.cannot_conclude.noise": "Cannot conclude: this {{ gain.judged }} could be luck. Its tested Sharpe ratio is "
                                    "{{ numbers.observed_sharpe | num }}; to be told apart from luck it had to exceed "
                                    "{{ numbers.bar_sharpe | num }} here, over {{ numbers.years_text }} with "
                                    "{{ numbers.tries_text }} counted.",
    "status.cannot_conclude.noise.less": "Cannot conclude: this {{ gain.judged }} could be luck. Its tested Sharpe ratio is "
                                         "{{ numbers.observed_sharpe | num }}; to be told apart from luck it had to "
                                         "fall below {{ numbers.bar_sharpe | num }} here, over "
                                         "{{ numbers.years_text }} with {{ numbers.tries_text }} counted.",
    "status.cannot_conclude.noise.two_sided": "Cannot conclude: this {{ gain.judged }} could be luck. Its tested "
                                              "Sharpe ratio is {{ numbers.observed_sharpe | num }}; to be told apart from "
                                              "luck it had to be further than {{ numbers.bar_distance_sharpe | num }} "
                                              "from {{ numbers.threshold_words }} here, over "
                                              "{{ numbers.years_text }} with {{ numbers.tries_text }} counted.",
    "status.cannot_conclude.noise.two_sided.thr": "Cannot conclude: this {{ gain.judged }} could be luck. Its tested Sharpe ratio is {{ numbers.observed_sharpe | num }}; to be told apart from luck it had to be further than {{ numbers.bar_distance_sharpe | num }} from the threshold of {{ numbers.threshold_sharpe | num }} here, over {{ numbers.years_text }} with {{ numbers.tries_text }} counted.",
    "status.cannot_conclude.noise.ic": "Cannot conclude: this link could be luck; the data are too noisy, with "
                                       "{{ numbers.tries_text }} counted.",
    "status.cannot_conclude.shuffle": "Cannot conclude: the {{ gain.judged }} clears the noise bar, but books that keep "
                                      "the exposure without the signal's information do as well too often (the "
                                      "shuffle test gives a {{ numbers.null_p | pct }} chance): it may come from the "
                                      "market or the universe, not the signal.",
    "status.cannot_conclude.shuffle.ic": "Cannot conclude: the link clears the noise bar, but books without the "
                                         "signal's information show links as strong too often (the shuffle test "
                                         "gives a {{ numbers.null_p | pct }} chance).",
    "status.no_useful_gain.plain": "No useful gain over {{ gain.reference_words }}: even its best plausible case stays below the "
                                   "{{ numbers.useful_gain | pct }} a year set as useful.",
    "status.no_useful_gain.significant_small": "No useful gain: the {{ gain.judged }} is unlikely to be luck, but even "
                                               "its best plausible case stays below the "
                                               "{{ numbers.useful_gain | pct }} a year set as useful.",
    "status.no_useful_gain.plain.less": "No useful gain: even its largest plausible shortfall stays smaller than the "
                                        "{{ numbers.useful_gain | pct }} a year set as useful.",
    "status.no_useful_gain.significant_small.less": "No useful gain: the {{ gain.judged }} is unlikely to be luck, but "
                                                    "even its largest plausible shortfall stays smaller than the "
                                                    "{{ numbers.useful_gain | pct }} a year set as useful.",
    "status.no_useful_gain.plain.two_sided": "No useful gain: its plausible range stays within "
                                             "{{ numbers.useful_gain | pct }} a year either way, the size set as "
                                             "useful.",
    "status.no_useful_gain.significant_small.two_sided": "No useful gain: the {{ gain.judged }} is unlikely to be "
                                                         "luck, but its plausible range stays within "
                                                         "{{ numbers.useful_gain | pct }} a year either way, the size "
                                                         "set as useful.",
    "status.cannot_answer.pending": "Cannot answer yet: the main test passes (its tested Sharpe ratio, {{ numbers.observed_sharpe | num }}, cleared the bar of {{ numbers.bar_sharpe | num }}), and the shuffle test must confirm it",
    "status.cannot_answer.pending.two_sided": "Cannot answer yet: the main test passes (its tested Sharpe ratio, {{ numbers.observed_sharpe | num }}, was further than {{ numbers.bar_distance_sharpe | num }} from {{ numbers.threshold_words }}), and the shuffle test must confirm it",
    "status.cannot_answer.pending.less": "Cannot answer yet: the main test passes (its tested Sharpe ratio, {{ numbers.observed_sharpe | num }}, went below {{ numbers.bar_sharpe | num }}), and the shuffle test must confirm it",
    "status.cannot_answer": "Cannot answer: {{ reasons_text }}.",
    "status.cannot_answer.yet": "Cannot answer yet: {{ reasons_text }}.",
    "part.shuffle.run": ": run the shuffle test with {{ numbers.null_draws_proposed | num }} draws.",
    "part.shuffle.why": ", but {{ reasons_text }}.",
    "part.counted_as": " ({{ numbers.count | num }} independent)",
    "part.years_needed": " To catch a true Sharpe ratio of {{ numbers.sharpe_to_settle | num }} most of the time: about {{ numbers.years_needed | num }} years of data.",
    "part.years_needed.useful": " To catch a true Sharpe ratio of {{ numbers.sharpe_to_settle | num }}, the useful gain, most of the time: about {{ numbers.years_needed | num }} years of data.",
    "part.over_cap.useful": " To catch a true Sharpe ratio of {{ numbers.sharpe_to_settle | num }}, the useful gain, most of the time would take more than {{ numbers.years_needed_cap | num }} years of data: these data cannot settle it.",
    "part.over_cap": " To catch a true Sharpe ratio of {{ numbers.sharpe_to_settle | num }} most of the time would take more than {{ numbers.years_needed_cap | num }} years of data: these data cannot settle it.",
    "part.beta.alpha_fails": " When the benchmark moves by 1 %, it tends to move by {{ numbers.beta | num }} %: with that "
                             "part taken out, what is left of the {{ gain.judged_short }} could be luck "
                             "(p {{ numbers.alpha_p | num }}).",
    "part.beta.alpha_passes": " When the benchmark moves by 1 %, it tends to move by {{ numbers.beta | num }} %: with that "
                              "part taken out, what is left of the {{ gain.judged_short }} is still unlikely to be luck "
                              "(p {{ numbers.alpha_p | num }}, before counting the tries).",
    "part.beta.unmeasured": " How much of it is the market's was not measured: the test names no benchmark.",
    "part.no_third_answer": " The third answer, no useful gain, needs a gain in money and is not available for a "
                            "link measured as a correlation or a slope.",
}  # fmt: skip
"""The sentences of the block; every number is a placeholder on a field of the block."""

WHY: dict[str, str] = {
    "significant.one": "With one try the bar is the plain one; an exploration still needs one period it has never "
                       "seen to be confirmed.",
    "significant": "With {{ numbers.tries_text }} counted the bar rises, so a lucky variant rarely clears it. An "
                   "exploration still needs one period it has never seen to be confirmed.",
    "cannot_conclude.noise": "The tested Sharpe ratio is the gain a year against {{ gain.reference_words }} divided "
                             "by how much it moves in a year, its noise measured to allow for returns that follow each other. "
                             "It is "
                             "measured with noise: over {{ numbers.years_text }} it is known to about "
                             "{{ numbers.noise_sharpe | num }} either way. To be caught most of the time, a true "
                             "Sharpe ratio must stand clear of that noise by about "
                             "{{ numbers.detectable_over_noise | num }} times it: "
                             "{{ numbers.detectable_sharpe | num }} here. A smaller true effect may exist; these data "
                             "cannot show it.",
    "cannot_conclude.noise.threshold": "The tested Sharpe ratio is the gain a year against "
                                       "{{ gain.reference_words }} divided by how much it moves in a year, its "
                                       "noise measured to allow for returns that follow each other. It is measured "
                                       "with noise: over "
                                       "{{ numbers.years_text }} it is "
                                       "known to about {{ numbers.noise_sharpe | num }} either way. To be caught "
                                       "most of the time, a true effect must stand clear of the threshold by about "
                                       "{{ numbers.detectable_over_noise | num }} times that noise: a Sharpe ratio "
                                       "of {{ numbers.detectable_sharpe | num }} beyond the threshold here. A smaller "
                                       "true effect may exist; these data cannot show it.",
    "cannot_conclude.noise.ic": "A link is measured with noise. Over {{ numbers.years_text }}, with "
                                "{{ numbers.tries_text }} counted, this one cannot be told apart from luck. A weaker "
                                "true link may exist; these data cannot show it.",
    "cannot_conclude.shuffle": "The shuffle test builds books that keep the exposure but lose the signal's "
                               "information (names relabelled, dates shifted or texts drawn at random). When such "
                               "books do as well, the result does not come from the signal.",
    "no_useful_gain": "Even at the edge of the range these data allow, the result stays short of what was set as "
                      "worth having. More data would narrow the range, not lift it.",
    "cannot_answer": "A part of the test could not run, so no conclusion is drawn. Each reason comes with its fix.",
    "cannot_answer.few_draws": "A shuffle test of few draws, run again with a few more each time until it passes, passes by "
                               "luck too often. So a pass counts only from a number of draws set in advance. The draws "
                               "already made are the first of them.",
}  # fmt: skip
"""The plain explanation of each status (``why``), filled with the run's numbers."""

_NEW_TRY = "this counts as a new try"


_COUNTS = {True: "it counts as a new try", False: "it is not a new try"}


def _step(
    action: str, field: str | None, why: str, *, about: str | None = None, tail: str | None = ""
) -> dict[str, Any]:
    """One step: the ``action`` in words, the sheet ``field`` it changes (None: none), ``new_try`` as the search ledger
    counts it (``sheet.counts_as_try``), ``why``, and ``plain``, the whole in one sentence to read out. ``tail`` ends
    it (default: whether it is a new try; None: nothing, for a step that runs nothing)."""
    new = counts_as_try(field)
    detail = "" if about is None else f" ({about})"
    end = "" if tail is None else tail or f"; {_COUNTS[new]}"
    return {"action": action, "field": field, "new_try": new, "why": f"{why}; {_NEW_TRY}" if new else why,
            "plain": f"{action}{detail}{end}"}  # fmt: skip


def _offer(
    action: str, field: str | None, why: str, *, about: str | None = None, tail: str | None = ""
) -> dict[str, Any]:
    return _step(action, field, why, about=about or why, tail=tail)


ACCEPT = _offer(
    "accept that these data cannot conclude", None, "cannot conclude is an answer, not a failure", tail=None
)

NEXT: dict[str, list[dict[str, Any]]] = {
    "significant": [
        _offer("confirm once on a period kept aside", "period.end", "an exploration is confirmed on data it has not seen",
               about="it needs prices from after this test"),
        _offer("look at the benchmark comparison", "comparisons", "a book whose gain is its market exposure passes in a "
               "rising market, and passes again on a period kept aside", tail=None),
    ],
    "significant.ic": [
        _offer("confirm once on a period kept aside", "period.end", "an exploration is confirmed on data it has not seen",
               about="it needs prices from after this test"),
    ],
    "cannot_conclude.noise": [
        ACCEPT,
        _offer(LONGER, "period.start", "more years shrink the noise"),
    ],
    "cannot_conclude.shuffle": [
        ACCEPT,
        _offer("look at the book's exposure", "exposure", "holding the market alone can earn this much", tail=None),
        _offer("look at the benchmark comparison", "comparisons", "the gain may come from the market rather than the signal",
               tail=None),
    ],
    "cannot_conclude.shuffle.ic": [ACCEPT],
    "no_useful_gain": [
        _offer("stop here", None, "even the best plausible case is too small to be worth having", tail=None),
        _offer("try a different idea", "hypothesis", "another idea, not a tuned version of this one",
               about="not a tuned version of this one", tail=None),
    ],
}  # fmt: skip
"""The next actions a client may offer, by status (and case). None tunes a strategy until it passes: after "cannot
conclude", accepting comes first and no step proposes another version."""

_FILL = re.compile(r"\{\{ *([A-Za-z_][A-Za-z0-9_.\-]*) *(?:\| *(num|pct) *)?\}\}")


def _lookup(block: Mapping[str, Any], path: str) -> Any:
    cur: Any = block
    for part in path.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _plain(v: float) -> str:
    """Two significant digits below 10 (never scientific notation), whole numbers above."""
    if abs(v) >= 10.0:
        return f"{v:.0f}"
    return np.format_float_positional(v, precision=2, unique=False, fractional=False, trim="-")


def _fmt_num(path: str, v: float) -> str:
    leaf = path.rsplit(".", 1)[-1]
    if "sharpe" in leaf.split("_") or leaf == "bar_needed":
        return f"{v:.{SENTENCE_SHARPE_DECIMALS}f}"
    if leaf == "years_needed":
        return str(math.ceil(v))
    if leaf.startswith("years"):
        if v >= 2.0 or round(v, 1).is_integer():
            return str(round(v))
        return f"{v:.1f}"
    if float(v).is_integer():
        return str(int(v))
    return _plain(v)


def fill(template: str, block: Mapping[str, Any]) -> str:
    """``template`` with each ``{{ path }}``, ``{{ path | num }}`` and ``{{ path | pct }}`` replaced from
    ``block``: ``pct`` a percentage with ``SENTENCE_PCT_DECIMALS`` (signed on ``SIGNED_PATHS``), ``num`` a number
    (Sharpe ratios with ``SENTENCE_SHARPE_DECIMALS``, years whole from 2 (years needed rounded up), whole numbers
    bare, else two significant digits, never in scientific notation); a missing or non-finite field reads "not
    available"."""

    def one(m: re.Match) -> str:
        path, flt = m.group(1), m.group(2)
        v = _lookup(block, path)
        if flt is None:
            return "not available" if v is None else str(v)
        x = _num(v) if isinstance(v, (int, float)) else None
        if x is None:
            return "not available"
        if flt == "pct":
            signed = any(path == s or (s.endswith(".") and path.startswith(s)) for s in SIGNED_PATHS)
            x *= 100.0
            if round(x, SENTENCE_PCT_DECIMALS) == 0.0:
                return f"{0.0:.{SENTENCE_PCT_DECIMALS}f} %"
            return f"{x:+.{SENTENCE_PCT_DECIMALS}f} %" if signed else f"{abs(x):.{SENTENCE_PCT_DECIMALS}f} %"
        return _fmt_num(path, x)

    return _FILL.sub(one, template)


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(float(v))


def _best(leg: Leg, fig: Figures) -> float | None:
    """The most favourable bound of the effect in the registered direction, a year (negative for a loss)."""
    if leg.direction == "greater":
        return fig.upper_annual
    if leg.direction == "less":
        return None if fig.lower_annual is None else -fig.lower_annual
    if fig.upper_annual is None or fig.lower_annual is None:
        return None
    return max(abs(fig.upper_annual), abs(fig.lower_annual))


def status_of(leg: Leg | None, fig: Figures | None, decision: Mapping[str, Any] | None,
              useful_gain: float, corrected_p: float | None = None) -> tuple[str, str, list[str]]:  # fmt: skip
    """``(status, case, reason codes)`` by precedence: no evaluation or hypothesis, a degraded run (its reasons but
    those of the shuffle test, ``NULL_REASONS``), no corrected p, a judged series that does not vary (cannot
    answer); the best bound below the useful gain (no useful gain, case ``significant_small`` when the rule would
    pass); the corrected p at or above the level (cannot conclude, ``noise``); the shuffle test not done, or
    degraded, or passing on too few draws (cannot answer); its p at or above the level (cannot conclude, ``shuffle``); a decision the
    evaluation found not attainable (cannot answer); else significant."""
    from quant_lab.backtest.evaluate import DECISION_LEVEL

    if decision is None:
        return "cannot_answer", "evaluation_not_run", ["evaluation_not_run"]
    if leg is None:
        return "cannot_answer", "no_hypothesis", ["no_hypothesis"]
    if "degraded_reasons" in decision:
        degraded = list(decision.get("degraded_reasons") or [])
    else:  # a decision written before degraded_reasons: its not_enough_data, then a bankruptcy
        degraded = list(decision.get("not_enough_data") or []) + (
            ["bankrupt"] if decision.get("bankrupt") else []
        )
    core = [r for r in degraded if r not in NULL_REASONS]
    if core:
        return "cannot_answer", "degraded", core
    p = decision.get("analytic_p_corrected") if corrected_p is None else corrected_p
    notes = set(decision.get("disclosures") or [])
    if not _finite(p) or "analytic_leg_unavailable" in notes:
        return "cannot_answer", "analytic_leg_unavailable", ["analytic_leg_unavailable"]
    if leg.n <= 0:
        return "cannot_answer", "degraded", ["too_few_observations"]
    if fig is None or fig.detectable is None:
        return "cannot_answer", "nothing_to_judge", ["nothing_to_judge"]
    null_p = decision.get("null_p")
    null_codes = [r for r in degraded if r in NULL_REASONS]
    null_missing = (
        "nulls_not_run" in notes or "null_refused" in notes or not _finite(null_p) or bool(null_codes)
    )
    attainable = bool(decision.get("attainable", False))
    would_pass = (
        float(p) < DECISION_LEVEL and not null_missing and float(null_p) < DECISION_LEVEL and attainable
    )
    best = None if leg.quantity == "signal_link" else _best(leg, fig)
    if best is not None and best < float(useful_gain):
        return "no_useful_gain", "significant_small" if would_pass else "plain", []
    if float(p) >= DECISION_LEVEL:
        return "cannot_conclude", "noise", []
    if null_missing:
        if null_codes:
            return "cannot_answer", FEW_DRAWS if null_codes == [FEW_DRAWS] else "degraded", null_codes
        code = "null_refused" if "null_refused" in notes else "nulls_not_run"
        return "cannot_answer", code, [code]
    if float(null_p) >= DECISION_LEVEL:
        return "cannot_conclude", "shuffle", []
    if not attainable:
        return "cannot_answer", "not_attainable", ["not_attainable"]
    return "significant", "plain", []


def _thing(leg: Leg) -> str:
    """What the result is called in a sentence: a gain, a loss, or a shortfall (a ``less`` hypothesis)."""
    est = (leg.estimate or 0.0) * PERIODS_PER_YEAR
    if round(est * 100.0, SENTENCE_PCT_DECIMALS) == 0.0:
        return "result"
    if leg.direction == "less":
        return "shortfall" if est < 0.0 else "gain"
    return "gain" if est > 0.0 else "loss"


def _shown(x: float) -> float:
    """A return in percent at the precision a sentence shows, so that the figures of a sentence add up."""
    return round(x * 100.0, SENTENCE_PCT_DECIMALS) + 0.0


def _lead(compounded: float, reference: float) -> float:
    """The difference of two returns a year as a sentence gives it: of the two figures shown."""
    return round(_shown(compounded) - _shown(reference), SENTENCE_PCT_DECIMALS) + 0.0


def _side(x: float) -> str:
    return "yes" if x > 0.0 else "no" if x < 0.0 else "even"


def _judged_words(leg: Leg, words: str, compounded: float | None) -> str:
    """What "can we conclude" judges: a gain or a loss over cash when the money says the same, else a lead over the
    reference or a shortfall against it."""
    est = _shown((leg.estimate or 0.0) * PERIODS_PER_YEAR)
    if est == 0.0:
        return "result"
    if leg.reference == "cash" and compounded is not None and (compounded > 0.0) == (est > 0.0):
        return "gain over cash" if est > 0.0 else "loss against cash"
    return f"lead over {words}" if est > 0.0 else f"shortfall against {words}"


def _simply_held(body: Mapping[str, Any]) -> float | None:
    """The compounded return a year of holding the instruments in equal parts with all of the money: the baseline a result
    shows beside the rule. None without one, when it is held at another size, or when it went bankrupt."""
    for b in body.get("baselines") or []:
        if b.get("name") == "equal_weight" and _num(b.get("exposure")) == 1.0 and b.get("bankrupt") is None:
            return _num((b.get("metrics") or {}).get("cagr"))
    return None


def _gain(
    body: Mapping[str, Any], leg: Leg | None, net_mean_annual: float | None, reference_compounded: float | None = None,
    benchmark_compounded: float | None = None, shuffle: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:  # fmt: skip
    """The ``gain`` block and the sizes its sentences show (``numbers``). Two facts of equal weight, each with its
    question: ``money`` (the compounded return after costs) and ``beats`` (against what the hypothesis names: its
    benchmark, else the judged leg's reference). ``gains`` stays the comparison with the judged leg's reference."""
    metrics = body.get("metrics") or {}
    costs = body.get("costs") or {}
    gross = _num(costs.get("mean_gross"))  # the gross return over cash
    cost = _num(costs.get("mean_cost"))
    hypothesis = body.get("hypothesis") or {}
    bench = (hypothesis.get("benchmark") or {}).get("entity")
    # the matched book is held at the net leg's exposure: a book short on average is compared with a short
    at = (
        _num((body.get("net_leg") or {}).get("exposure"))
        if leg is not None and leg.kind == "net_leg"
        else None
    )
    short = at is not None and at < 0.0
    about = {
        "names": (shuffle or {}).get("names"),
        "known": shuffle is not None,
        "benchmark": bench,
        "short": short,
    }
    held = _num((body.get("exposure") or {}).get("target_mean"))
    words = None if leg is None else reference_words(leg.reference, **about)
    comp = _num(metrics.get("cagr"))
    out: dict[str, Any] = {
        "gains": None, "net_annual": net_mean_annual, "compounded": comp,
        # on the basis of net_annual (the return in full): the net return with the booked costs added back
        "gross_annual": None if net_mean_annual is None or cost is None else net_mean_annual + cost * PERIODS_PER_YEAR,
        "gross_excess_annual": None if gross is None else gross * PERIODS_PER_YEAR,
        "reference": None if leg is None else leg.reference, "reference_words": words,
        "vs_reference": None if leg is None else leg.estimate, "vs_reference_annual": None,
        "reference_compounded": reference_compounded, "vs_reference_compounded": None,
        "benchmark_compounded": benchmark_compounded,
        "thing": "gain" if leg is None else _thing(leg), "judged": "result" if leg is None else _judged_words(leg, words, comp),
        "judged_short": "result",
        "bankrupt_session": None, "read_ahead": False, "journal_broken": False,
        "holding_compounded": None, "holding_words": None, "subject": None, "held_words": None, "questions": [], "text": "",
    }  # fmt: skip
    out["judged_short"] = out["judged"].split()[0]
    sizes: dict[str, Any] = {"lead_size": None, "reference_size": None, "holding_size": None,
                             "costs_annual": None if cost is None else cost * PERIODS_PER_YEAR}  # fmt: skip

    def say(*keys: str) -> str:
        return "".join(fill(TEMPLATES[k], {"gain": out, "numbers": sizes}) for k in keys)

    def ask(id_: str, question: str, answer: str | None, text: str) -> None:
        out["questions"].append({"id": id_, "question": question, "answer": answer, "text": text})

    def done() -> tuple[dict[str, Any], dict[str, Any]]:
        out["text"] = " ".join(
            x["text"] if x["id"] == "link" else f"{x['question']} {x['text']}" for x in out["questions"]
        )
        return out, sizes

    money = None if comp is None else _side(_shown(comp))
    if leg is None:
        if body.get("hypothesis") is not None:
            ask("money", MONEY_QUESTION, None, say("money.cut" if comp is None else "money.cut.comp"))
        else:
            ask("money", MONEY_QUESTION, money, say(f"money.{money or 'unknown'}", "money.no_question"))
        return done()
    if leg.quantity == "signal_link":
        out["gains"] = None if leg.estimate is None else "not_a_return"
        key = "unmeasured" if leg.estimate is None else "slope" if "slope" in leg.units else "correlation"
        bankrupt = (body.get("decision") or {}).get("bankrupt")
        if not bankrupt or leg.estimate is None:
            ask("link", LINK_QUESTION, None, say(f"link.{key}"))
            return done()
    bk = (body.get("decision") or {}).get("bankrupt")
    if bk and leg.estimate is not None:  # a bankrupt book lost, whatever its mean before the fall
        out["gains"] = "no"
        out["bankrupt_session"] = (
            str(bk.get("session") or "a session of the run") if isinstance(bk, Mapping) else None
        )
        ask("money", MONEY_QUESTION, "no", say("money.bankrupt"))
        return done()
    if leg.estimate is not None:
        vs = leg.estimate * PERIODS_PER_YEAR
        out["vs_reference_annual"] = vs
        if comp is not None and reference_compounded is not None and reference_compounded > -1.0:
            out["vs_reference_compounded"] = (1.0 + comp) / (1.0 + reference_compounded) - 1.0
        # the compounded comparison when there is one (what an investor gets), on the difference "does it beat" shows, else
        # the mean; a tie at the precision shown is neither yes nor no
        both = comp is not None and reference_compounded is not None
        side = _lead(comp, reference_compounded) if both else _shown(vs)
        out["gains"] = _side(-side if leg.direction == "less" else side)

    # what "does it beat" is about: the benchmark a relative hypothesis names, else the judged reference
    relative = hypothesis.get("quantity") in ("active_return", "alpha")
    ref, ref_words = reference_compounded, words
    if relative and benchmark_compounded is not None:
        ref, ref_words = benchmark_compounded, reference_words("benchmark", **about)
    one = about["names"] == 1 or leg.reference == "scaled_benchmark"
    asked = "benchmark" if ref_words != words else leg.reference
    out["subject"] = _subject(asked, ref_words, short=short, one=one)
    # the matched book sits at the rule's average position: people also expect the return of simply holding it
    plain: list[str] = []
    if leg.reference == "matched_book":
        whole = out["holding_compounded"] = _simply_held(body)
        if whole is not None and (at is None or round(abs(at - 1.0), 2) > 0.0):
            out["holding_words"] = "simply holding it" if one else "simply holding them in equal parts"
            sizes["holding_size"] = abs(whole)
            plain = ["beats.held." + {"yes": "gained", "no": "lost", "even": "level"}[_side(_shown(whole))]]
    money_text = say(f"money.{money or 'unknown'}")
    alone = (
        leg.reference == "cash"
        and not relative
        and money is not None
        and ref is not None
        and _shown(ref) == 0.0
    )
    before = None if comp is None or cost is None else (1.0 + comp) * (1.0 + cost) ** PERIODS_PER_YEAR - 1.0
    if comp is not None and ref is not None:
        lead = _lead(comp, ref)
        sizes["lead_size"], sizes["reference_size"] = abs(lead) / 100.0, abs(ref)
        beats = _side(lead)
        moved = {"yes": "gained", "no": "lost", "even": "level"}[_side(_shown(ref))]
        beats_text = say(f"beats.{beats}", f"beats.{moved}", *plain, "beats.end")
        eaten = beats == "no" and before is not None and _shown(before) > _shown(ref)
    elif leg.estimate is None:
        beats, beats_text, eaten = None, say("beats.unmeasured"), False
    else:
        beats = _side(_shown(vs))
        beats_text = say(f"beats.{beats}.days")
        eaten = beats == "no" and cost is not None and _shown(vs + cost * PERIODS_PER_YEAR) > 0.0
    tail = ""
    if leg.direction == "less" and beats is not None:
        tail += say("beats.less.yes" if beats == "no" else "beats.less.no")
    elif eaten:
        tail += say("costs.loss" if alone else "costs.behind")
    vs_comp = out["vs_reference_compounded"]
    if (
        vs_comp is not None
        and ref_words == words
        and _shown(vs_comp) != 0.0
        and vs != 0.0
        and (vs_comp > 0.0) != (vs > 0.0)
    ):
        tail += say("swings.down" if vs > 0.0 else "swings.up")
    if relative and beats is not None and held is not None and round(abs(held - 1.0), 6) > EXPOSURE_APART:
        out["held_words"] = f"{'was short for' if held < 0.0 else 'held'} {abs(held) * 100.0:.0f} %"
        tail += say("beats.exposure")
    if relative and ref_words != words:  # the benchmark was asked about, the test judges something beside it
        if reference_compounded is None:
            tail += say("beats.other.alpha")
        else:
            sizes["reference_size"] = abs(reference_compounded)
            out["subject"] = _subject(leg.reference, words, short=short, one=one)
            moved = {"yes": "gained", "no": "lost", "even": "level"}[_side(_shown(reference_compounded))]
            tail += say("beats.other", f"beats.{moved}", "beats.end")
            sizes["reference_size"] = abs(ref)
            out["subject"] = _subject(asked, ref_words, short=short, one=one)
    if alone:  # cash that earns nothing: the two questions are one
        ask("money", MONEY_QUESTION, money, money_text + tail)
        return done()
    ask("money", MONEY_QUESTION, money, money_text)
    ask("beats", BEAT_QUESTION.format(words=ref_words), beats, beats_text + tail)
    if relative:  # the person's own question first
        out["questions"].reverse()
    return done()


def gain_questions(block: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The questions of a ``conclusion`` block and their answers, in the order to say them; a block written before they
    were apart gives its one gain line, as written, under the question it had."""
    gain = block.get("gain")
    if not isinstance(gain, Mapping):
        return []
    if isinstance(gain.get("questions"), list):
        asked = [dict(x) for x in gain["questions"] if isinstance(x, Mapping)]
        return [x for x in asked if isinstance(x.get("question"), str) and isinstance(x.get("text"), str)]
    text = gain.get("text")
    if not isinstance(text, str):
        return []
    return [{"id": "gain", "question": "Does it gain?", "answer": None, "text": text}]


def gain_questions_of(
    body: Mapping[str, Any], block: Mapping[str, Any] | None = None
) -> tuple[list[dict[str, Any]], str | None]:
    """``gain_questions`` of a result body, and the sentence that says they are rebuilt (else None): a block that holds
    one gain line gives the two questions when the figures it stored allow both, and its line as written otherwise (a
    figure missing, a link, or a result whose figures cannot be trusted). ``block``: its ``conclusion`` when read apart."""
    block = body.get("conclusion") if block is None else block
    block = block if isinstance(block, Mapping) else {}
    again = _rebuilt(body, block)
    if again is None:
        return gain_questions(block), None
    return again["questions"], f"{REBUILT} It said: \u201c{block['gain']['text']}\u201d"


def conclusion_text_of(body: Mapping[str, Any], block: Mapping[str, Any] | None = None) -> str | None:
    """The conclusion sentence to show with ``gain_questions_of``: as stored, but for a rebuilt result, whose "this gain"
    names what it judged, as a new result does (a lead over what it was compared with is not a gain in money)."""
    block = body.get("conclusion") if block is None else block
    block = block if isinstance(block, Mapping) else {}
    text = block.get("text")
    again = _rebuilt(body, block)
    if again is None or not isinstance(text, str):
        return text if isinstance(text, str) else None
    return re.sub(
        r"\b(this|the) (?:gain|loss|shortfall|result)(?= could be luck| is unlikely| clears| is not told apart)",
        lambda m: f"{m.group(1)} {again['judged']}", text,
    )  # fmt: skip


def _rebuilt(body: Mapping[str, Any], block: Mapping[str, Any]) -> dict[str, Any] | None:
    """The gain block of an older result worked out again, None when it needs nothing or its figures do not allow it."""
    gain = block.get("gain")
    if not gain_questions(block) or isinstance(gain.get("questions"), list) or integrity_reasons(body):
        return None
    try:
        leg, ref = leg_of(body), _num(gain.get("reference_compounded"))
        shuffle = (block.get("numbers") or {}).get("shuffle")
        again, _ = _gain(body, leg, _num(gain.get("net_annual")), ref, None, shuffle)
    except (AttributeError, KeyError, TypeError, ValueError):  # a damaged result keeps its line
        return None
    whole = again["compounded"] is not None and all(
        x["answer"] is not None and (x["id"] == "money" or ref is not None) for x in again["questions"]
    )
    return None if not whole or gain.get("read_ahead") or gain.get("journal_broken") else again


REBUILT = "These answers are rebuilt from the figures this older result stored."


def as_booked(text: str) -> str:
    """A gain line whose figures cannot be trusted: no "yes" and no "no" before them."""
    return re.sub(r"(^|\? )(?:Yes|No|Even): ", r"\1As booked: ", text)


def integrity_reasons(body: Mapping[str, Any]) -> list[str]:
    """The ``INTEGRITY_REASONS`` a result body carries: ``lookahead_failed`` when its ``lookahead_test.status`` is
    ``failed``, ``journal_check_failed`` when its ``journal.check.ok`` is false (an absent or damaged block says
    nothing)."""

    def block(v: Any) -> Mapping[str, Any]:
        return v if isinstance(v, Mapping) else {}

    out = []
    if block(body.get("lookahead_test")).get("status") == "failed":
        out.append("lookahead_failed")
    if block(block(body.get("journal")).get("check")).get("ok") is False:
        out.append("journal_check_failed")
    return out


def _market(body: Mapping[str, Any], leg: Leg | None = None) -> tuple[float | None, float | None, bool]:
    """``(beta, alpha p, unmeasured)``: the stored Dimson beta to the benchmark and the alpha comparison's
    uncorrected p (both or neither), and whether the result says no benchmark was declared. The comparison is
    one-sided in the hypothesis' direction, ``greater`` for a two-sided one (``evaluate._comparison_direction``): a
    two-sided hypothesis reads its two-sided p, ``2 min(p, 1 - p)``."""
    alpha = ((body.get("comparisons") or {}).get("alpha")) or {}
    if not isinstance(alpha, Mapping):
        return None, None, False
    beta = _num((body.get("risk") or {}).get("beta_dimson"))
    p = _num(alpha.get("p_one_sided")) if alpha.get("reason") is None else None
    if beta is None or p is None:
        return None, None, alpha.get("reason") == "no_benchmark"
    if ((body.get("hypothesis") or {}).get("direction")) == "two_sided":
        # on the side of the judged estimate: an alpha of the other sign does not carry the gain
        # the judged leg's estimate (the net leg's when it judges), else the registered one
        est = leg.estimate if leg is not None else _num((body.get("registered") or {}).get("estimate"))
        side = p if est is None or est >= 0.0 else 1.0 - p
        p = min(1.0, 2.0 * side)
    return beta, p, False


def _tries_text(tries: Any) -> str | None:
    if not _finite(tries):
        return None
    n = int(tries)
    return "1 try" if n == 1 else f"{n} tries"


def conclude(
    body: Mapping[str, Any], *, useful_gain: float, volatility_annual: float | None, net_mean_annual: float | None,
    useful_gain_source: Literal["sheet", "default", "threshold"] = "sheet", count: float | None = None, tries: int | None = None,
    corrected_p: float | None = None, computed_later: bool = False, reference_compounded: float | None = None,
    restated_from: Mapping[str, Any] | None = None, shuffle: Mapping[str, Any] | None = None,
    benchmark_compounded: float | None = None, longest_period: bool | None = None,
) -> dict[str, Any]:  # fmt: skip
    """The ``conclusion`` block of a result body (see docs/BACKTEST.md, The conclusion). ``count``, ``tries`` and
    ``corrected_p`` restate it on another count (today's, for a result read later); ``restated_from`` names the
    stored route a restated ``corrected_p`` replaces (``{correction, stored_p}``, ``conclusion_of``). ``shuffle``
    describes the sheet's shuffle test for the steps about it: ``{kind, years_needed, names}``, the years the time shift
    needs when the period is too short for it (else None), and the number of instruments (None when it varies).
    ``benchmark_compounded``: the compounded return of the benchmark a relative hypothesis names. ``longest_period``:
    the period already takes every price there is, so no longer one is offered (None: not known). Non-finite
    inputs read as missing. A result whose look-ahead test failed or whose journal fails its check cannot answer,
    ahead of every other answer (``INTEGRITY_REASONS``)."""
    from quant_lab.backtest.evaluate import DECISION_LEVEL

    volatility_annual, net_mean_annual = _num(volatility_annual), _num(net_mean_annual)
    reference_compounded = _num(reference_compounded)
    count, corrected_p = _num(count), _num(corrected_p)
    decision = body.get("decision")
    leg = leg_of(body)
    fig = None if leg is None else figures(leg, useful_gain=useful_gain, volatility_annual=volatility_annual,
                                           count=count)  # fmt: skip
    status, case, codes = status_of(leg, fig, decision, useful_gain, corrected_p)
    blocked = integrity_reasons(body)
    if blocked:
        status, case, codes = "cannot_answer", blocked[0], blocked
    search = body.get("search") or {}
    n_eff = _num((search.get("trials") or {}).get("n_eff"))
    is_return = leg is not None and leg.quantity != "signal_link"
    observed = None
    if leg is not None and leg.estimate is not None and is_return:
        observed = leg.estimate * PERIODS_PER_YEAR
    used_count = None if leg is None else (leg.count if count is None else max(count, 1.0))
    n_tries = None if leg is None else (leg.tries if tries is None else int(tries))
    numbers: dict[str, Any] = {
        "level": DECISION_LEVEL, "corrected_level": None if fig is None else fig.corrected_level,
        "tries": n_tries, "tries_text": _tries_text(n_tries),
        "count": used_count, "count_kind": None if leg is None else leg.count_kind, "n_eff": n_eff,
        "corrected_p": _num((decision or {}).get("analytic_p_corrected")) if corrected_p is None else corrected_p,
        "null_p": _num((decision or {}).get("null_p")), "observed_annual": observed,
        "best_annual": None if fig is None or not is_return else _best(leg, fig),
        "threshold_annual": None if leg is None or not is_return else leg.threshold * PERIODS_PER_YEAR,
        "useful_gain": float(useful_gain), "useful_gain_source": useful_gain_source,
        "volatility_annual": volatility_annual, "years_needed_cap": YEARS_NEEDED_CAP,
        "null_draws_proposed": PROPOSED_NULL_DRAWS, "shuffle": None if shuffle is None else dict(shuffle),
        "longest_period": longest_period,
        "corrected_p_restated_from": None if restated_from is None else dict(restated_from),
    }  # fmt: skip
    numbers["beta"], numbers["alpha_p"], numbers["market_unmeasured"] = _market(body, leg)
    for name in ("upper_annual", "lower_annual", "bar_annual", "detectable_annual", "detectable_sharpe",
                 "detectable_over_noise", "noise_annual", "years", "years_needed", "years_needed_over_cap",
                 "volatility_needed"):  # fmt: skip
        numbers[name] = None if fig is None else getattr(fig, name)
    numbers["years_needed_over_cap"] = bool(numbers["years_needed_over_cap"])
    shown = None if numbers["years"] is None else _fmt_num("numbers.years", float(numbers["years"]))
    numbers["years_text"] = None if shown is None else ("1 year" if shown == "1" else f"{shown} years")
    numbers["gain_to_settle_annual"] = None if fig is None else fig.target_annual
    numbers["bar_distance_annual"] = (
        None if fig is None or fig.noise_annual is None else fig.crit * fig.noise_annual
    )
    # every tested figure as an annual Sharpe ratio: the mean over its noise, sigma = se sqrt(n) a year
    sigma = None
    if leg is not None and _finite(leg.se) and leg.se > 0.0 and leg.n > 0 and leg.quantity != "signal_link":
        sigma = leg.se * math.sqrt(leg.n) * math.sqrt(PERIODS_PER_YEAR)

    def sh(v: float | None) -> float | None:
        return None if v is None or sigma is None else v / sigma

    numbers["observed_sharpe"] = None if fig is None else fig.sharpe_annual
    numbers["bar_sharpe"] = sh(numbers["bar_annual"])
    numbers["bar_distance_sharpe"] = sh(numbers["bar_distance_annual"])
    numbers["noise_sharpe"] = None if sigma is None else math.sqrt(PERIODS_PER_YEAR / leg.n)
    # the Sharpe ratio to catch, in the frame of "its tested Sharpe ratio is": the target gain, signed as the hypothesis reads
    frame = 1.0
    if (
        leg is not None
        and leg.direction == "less"
        or leg is not None
        and leg.direction == "two_sided"
        and (leg.estimate or 0.0) < 0.0
    ):
        frame = -1.0
    target = None if fig is None else fig.target_annual
    numbers["sharpe_to_settle"] = None if target is None else sh(frame * target)
    observed_side = None
    if observed is not None and leg is not None:
        observed_side = (
            abs(observed)
            if leg.direction == "two_sided"
            else -observed
            if leg.direction == "less"
            else observed
        )
    numbers["settle_from_useful"] = bool(
        target is not None
        and observed_side is not None
        and observed_side < float(useful_gain)
        and target == float(useful_gain)
    )
    numbers["threshold_sharpe"] = sh(numbers["threshold_annual"])
    codes_disclosed = {d.get("code") for d in (body.get("disclosures") or []) if isinstance(d, Mapping)}
    numbers["useful_gain_changed"] = "useful_gain_changed" in codes_disclosed
    numbers["threshold_words"] = "zero" if leg is None or leg.threshold == 0.0 else "the threshold"
    gain, sizes = _gain(body, leg, net_mean_annual, reference_compounded, _num(benchmark_compounded), shuffle)
    numbers.update(sizes)
    if blocked:  # the figures are not a gain: say why before them
        gain["gains"] = None
        gain["read_ahead"] = "lookahead_failed" in blocked
        gain["journal_broken"] = "journal_check_failed" in blocked
        head = (TEMPLATES["gain.read_ahead"] if gain["read_ahead"] else "") + (
            TEMPLATES["gain.journal_broken"] if gain["journal_broken"] else ""
        )
        gain["text"] = head + as_booked(gain["text"])
        gain["questions"] = [x | {"answer": None, "text": as_booked(x["text"])} for x in gain["questions"]]
    thing = gain["thing"]
    numbers["settle_word"] = (
        thing
        if thing != "result"
        else ("shortfall" if leg is not None and leg.direction == "less" else "gain")
    )
    reasons = []
    for code in codes:
        reasons.append(_reason(code, body, shuffle))
    block: dict[str, Any] = {
        "label": "exploratory", "status": status, "case": case, "gain": gain, "numbers": numbers,
        "reasons": reasons, "reasons_text": _reasons_text(reasons),
        "computed_later": bool(computed_later),
    }  # fmt: skip
    block["text"] = _status_text(block, leg, status, case)
    block["why"] = fill(WHY[_why_key(leg, status, case)], block)
    block["next"] = _next(
        status, case, reasons, leg is not None and leg.quantity == "signal_link", shuffle, numbers
    )
    # alpha already removes the market exposure; without a benchmark there is no comparison to look at
    if numbers["market_unmeasured"] or (leg is not None and leg.quantity == "alpha"):
        block["next"] = [a for a in block["next"] if a["field"] != "comparisons"]
    return json_safe(block)


def conclusion_of(result: Any, *, sheet: Any = None) -> dict[str, Any]:
    """The ``conclusion`` block of a result (a ``StrategyResult``, or its body as ``result.json`` holds it): the
    stored one (the same object), else, for a result written before results concluded, ``conclude`` on its body with
    ``computed_later`` true. Its useful gain is the run's own sheet's when ``sheet`` is given
    (``sheet.effective_useful_gain``; ``useful_gain_source`` ``sheet``, or ``threshold`` when the threshold raised it,
    as for a new result), else ``sheet.USEFUL_GAIN_DEFAULT`` raised by the stored hypothesis
    (``sheet.raised_useful_gain``; ``default``). The volatility, the arithmetic mean net return and the reference's
    compounded return were not stored then, so are None."""
    from quant_lab.backtest.sheet import USEFUL_GAIN_DEFAULT, effective_useful_gain, raised_useful_gain

    if isinstance(result, Mapping):
        stored, body = result.get("conclusion"), dict(result)
    else:
        stored, body = result.conclusion, None
    if body is None:
        body = result.model_dump(mode="json", by_alias=True)
    if stored is not None:  # rule 4 reaches a block stored before it: recomputed when it ignores a gate
        reasons = stored.get("reasons") if isinstance(stored, Mapping) else None
        reasons = reasons if isinstance(reasons, list) else []
        codes = {r.get("code") for r in reasons if isinstance(r, Mapping) and isinstance(r.get("code"), str)}
        if not isinstance(stored, Mapping) or not (set(integrity_reasons(body)) - codes):
            return stored
        body = dict(body)
    body.pop("conclusion", None)
    source: Literal["sheet", "default", "threshold"]
    if sheet is not None:
        useful_gain = effective_useful_gain(sheet)
        source = "sheet" if useful_gain == float(sheet.evaluation.useful_gain) else "threshold"
    else:
        useful_gain, source = raised_useful_gain(USEFUL_GAIN_DEFAULT, body.get("hypothesis")), "default"
    p, restated = _sidak_restated(body)
    return conclude(body, useful_gain=useful_gain, useful_gain_source=source, volatility_annual=None,
                    net_mean_annual=None, reference_compounded=None, computed_later=True, corrected_p=p,
                    restated_from=restated)  # fmt: skip


def _sidak_restated(body: Mapping[str, Any]) -> tuple[float | None, dict[str, Any] | None]:
    """``(p, {correction, stored_p})`` for a result whose stored corrected p came from another route than Šidák (the
    DSR's, before ruling 16 of 2026-12-23): the Šidák p on the stored one-sided p of the leg and the count its
    correction used, so the status, the bar and the bound read one route; ``(None, None)`` otherwise."""
    decision = body.get("decision") or {}
    correction = decision.get("correction")
    if correction in (None, "sidak", "none"):
        return None, None
    leg = leg_of(body)
    if leg is None:
        return None, None
    inf = body.get("registered") or {}
    if leg.kind == "net_leg":
        inf = (body.get("net_leg") or {}).get("judged") or {}
    p1 = _num(inf.get("p_one_sided"))
    if p1 is None:
        return None, None
    return float(sidak(p1, leg.count)), {
        "correction": correction,
        "stored_p": _num(decision.get("analytic_p_corrected")),
    }


def _why_key(leg: Leg | None, status: str, case: str) -> str:
    if status == "significant" and leg is not None and leg.tries == 1:
        return "significant.one"
    if status == "cannot_answer" and case == FEW_DRAWS:
        return "cannot_answer.few_draws"
    if status in ("significant", "no_useful_gain", "cannot_answer"):
        return status
    key = f"{status}.{case}"
    if leg is not None and status == "cannot_conclude" and case == "noise":
        if leg.quantity == "signal_link":
            return key + ".ic"
        if leg.threshold != 0.0:
            return key + ".threshold"
    return key


def _status_text(block: dict[str, Any], leg: Leg | None, status: str, case: str) -> str:
    ic = leg is not None and leg.quantity == "signal_link"
    less = leg is not None and leg.direction == "less" and not ic
    two = leg is not None and leg.direction == "two_sided" and not ic
    nb = block["numbers"]
    thr = leg is not None and leg.threshold != 0.0
    if status == "cannot_answer":
        p, bar = nb["corrected_p"], nb["bar_sharpe"]
        pending = (
            case in WAITS_FOR_SHUFFLE and _finite(p) and float(p) < nb["level"] and bar is not None and not ic
        )
        key = "status.cannot_answer"
        if pending:
            key += ".pending" + (".two_sided" if two else ".less" if less else "")
        elif case == FEW_DRAWS:
            key += ".yet"
        text = fill(TEMPLATES[key], block)
        if pending:
            said = case == FEW_DRAWS or block["reasons"][0]["field"] == "period.start"
            text += fill(TEMPLATES["part.shuffle.why" if said else "part.shuffle.run"], block)
            text += _market_part(block, leg)
        return text + (TEMPLATES["gain.useful_changed"] if nb["useful_gain_changed"] else "")
    if status == "significant":
        key = "status.significant" + (".ic" if ic else ".less" if less else ".two_sided" if two else "")
        key += ".thr" if two and thr else ""
        text = fill(TEMPLATES[key], block)
    elif status == "no_useful_gain":
        key = f"status.no_useful_gain.{case}" + (".less" if less else ".two_sided" if two else "")
        text = fill(TEMPLATES[key], block)
    elif case == "shuffle":
        text = fill(
            TEMPLATES["status.cannot_conclude.shuffle.ic" if ic else "status.cannot_conclude.shuffle"], block
        )
    else:
        key = "status.cannot_conclude.noise"
        key += ".ic" if ic else ".less" if less else ".two_sided" if two else ""
        key += ".thr" if two and thr else ""
        text = fill(TEMPLATES[key], block)
        useful = ".useful" if nb["settle_from_useful"] else ""
        if not ic and nb["years_needed"] is not None:
            text += fill(TEMPLATES["part.years_needed" + useful], block)
        elif not ic and nb["years_needed_over_cap"]:
            text += fill(TEMPLATES["part.over_cap" + useful], block)
    counted = nb["count_kind"] == "n_eff" and _finite(nb["count"]) and _finite(nb["tries"])
    anchor = f"{nb['tries_text']} counted"
    same = _fmt_num("numbers.count", float(nb["count"])) == str(nb["tries"]) if counted else True
    if counted and not same and anchor in text:
        text = text.replace(anchor, anchor + fill(TEMPLATES["part.counted_as"], block), 1)
    if ic:
        text += TEMPLATES["part.no_third_answer"]
    if status == "significant":
        text += _market_part(block, leg)
    if nb["useful_gain_changed"]:
        text += TEMPLATES["gain.useful_changed"]
    return text


def _market_part(block: dict[str, Any], leg: Leg | None) -> str:
    """What a claim of a gain says of its market exposure (finding 5 of 2026-12-24, 11 of 2026-12-23): the beta to
    the benchmark and whether the alpha also passes, or that the exposure was not measured; nothing for alpha (it
    removes the exposure), a link, or a result that stores neither."""
    if leg is None or leg.quantity in ("alpha", "signal_link"):
        return ""
    nb = block["numbers"]
    if nb["beta"] is not None:
        from quant_lab.backtest.evaluate import DECISION_LEVEL

        key = "part.beta.alpha_passes" if nb["alpha_p"] < DECISION_LEVEL else "part.beta.alpha_fails"
        return fill(TEMPLATES[key], block)
    return TEMPLATES["part.beta.unmeasured"] if nb["market_unmeasured"] else ""


def _next(
    status: str, case: str, reasons: list[dict[str, Any]], ic: bool = False, shuffle: Mapping[str, Any] | None = None,
    numbers: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:  # fmt: skip
    if status != "cannot_answer":
        key = status if status in NEXT else f"{status}.{case}"
        if ic and f"{key}.ic" in NEXT:
            key = f"{key}.ic"
        steps = [dict(a) for a in NEXT[key]]
        nb = numbers or {}
        if nb.get("years_needed_over_cap") or nb.get(
            "longest_period"
        ):  # no amount settles it, or there is no more
            steps = [a for a in steps if a["action"] != LONGER]
        elif nb.get("years_needed") is not None:
            about = f"about {_fmt_num('numbers.years_needed', nb['years_needed'])} years in all, {nb['years_text']} here"
            steps = [_offer(LONGER, a["field"], "more years shrink the noise", about=about) if a["action"] == LONGER else a
                     for a in steps]  # fmt: skip
        return steps
    out = []
    for r in reasons:
        code, text, field, fix = r["code"], r["text"], r["field"], r["fix"]
        if fix.endswith(_A_NEW_TRY):  # the period is too short for the time shift
            out.append(_step(f"{text}: {fix.removesuffix(_A_NEW_TRY)}", field, text, tail=_A_NEW_TRY))
        elif code in WAITS_FOR_SHUFFLE:
            # few draws are said of the relabelling only, whatever the sheet alone would tell
            kind = "relabel" if code == FEW_DRAWS else None if shuffle is None else shuffle["kind"]
            out.append(_step(fix, field, text, about=None if kind is None else SHUFFLE_WORDS[kind]))
        elif code == "not_recorded":
            out.append(_step(fix, field, text, tail=f": {_NOT_COUNTED}"))
        else:
            out.append(_step(fix, field, text, tail=None if fix == REPORT_IT else ""))
        if field == "period.start" and "shuffle test" in text and _can_exchange(shuffle):
            out.append(
                _step(
                    "use the shuffle test that gives the scores to other instruments",
                    "evaluation.nulls.kind",
                    text,
                )
            )
    return out


def _can_exchange(shuffle: Mapping[str, Any] | None) -> bool:
    """Whether the instruments are enough for a relabelling to reach a p below the level."""
    from quant_lab.backtest.evaluate import DECISION_LEVEL
    from quant_lab.backtest.nulls import null_p_floor

    names = (shuffle or {}).get("names")
    return names is not None and names > 1 and null_p_floor(int(names), PROPOSED_NULL_DRAWS) < DECISION_LEVEL
