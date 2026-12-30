"""``validate_sheet``: every error, warning and open question of a strategy sheet, in one deterministic answer.

- **Errors** are what stops a run: every sheet problem (later-version features, schema, cross checks) in one
  list, the signal model that cannot be built (``unknown_model``, ``model_version_mismatch``,
  ``bad_model_params``), a text source the model names but the sheet does not declare, what the run builds first
  (the calendar, the decision schedule, the executor, a schedule whose orders are mostly replaced before their
  session, ``orders_cannot_fill``: ``BUILD_PATHS``), and, with a catalog, the run's input
  checks, its universe rule and the
  series and entities the sheet names but the data lacks (``unknown_series``, ``unknown_entity``). With
  ``confirmatory`` it adds what a confirmatory run will require: a hypothesis, a cash rate for
  ``excess_return`` and ``alpha``, ``MIN_CONFIRMATORY_NULL_DRAWS`` null draws, the required baselines, the
  look-ahead test, a benchmark present at ``period.as_of``, and data that can be checked (sources that cannot be
  built or read are ``catalog_not_checked`` errors; without a catalog or a base directory it stays a warning).
- **Warnings** are choices a run accepts and discloses: no costs, nulls off, a missing baseline, the
  look-ahead test off, a delisting return in the position's favour, random-text draws on a model that reads no
  text (neither documents nor vectors, ``nulls.RANDOM_TEXT_INPUTS``), a universe where nobody leaves over more than ``UNIVERSE_TURNOVER_MIN_YEARS`` years, a catalog that
  was not checked, a time shift that is the main null and cannot run or runs only if the first decision is scored
  (``time_shift_unreachable``, ``time_shift_tight``: ``nulls.time_shift_plan(nominal=True)``, no calendar read),
  time-shift or search parameters changed from their defaults, a declared net exposure beyond the net leg's
  threshold (``net_leg_will_judge``) and a market-neutral book tested against a benchmark
  (``benchmark_explains_little``, the pre-run proxy of the measured low beta), and, with a catalog, fills that
  often wait for publication (``fills_wait_for_publication``: at least ``FILLS_WAIT_WARN_SHARE`` of the fill
  sessions' closes known after the next decision).
- **Questions** are the decisions the sheet leaves to a default and that change the result. Each names its
  sheet ``field``, why it matters, its options and the default that applies. Every option's ``value`` and the
  ``default`` are patches: a mapping of dotted sheet paths to the value to write there (a string in angle
  brackets, ``<...>``, is a placeholder the user supplies). Writing any option, the default included, closes
  the question: a question is open while its field is not declared in the sheet.

Errors and warnings are sorted by (path, code, message); questions keep the order of ``QUESTIONS``.
"""

from __future__ import annotations

import dataclasses
import math
import statistics
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from quant_lab.backtest.conclusion import bar_needed, fill, sharpe_needed
from quant_lab.backtest.explain import RELABEL_MEDIAN_MIN, declared_net, fmt_number, main_null
from quant_lab.backtest.metrics import PERIODS_PER_YEAR
from quant_lab.backtest.models import build_model
from quant_lab.backtest.models.base import refuse_labels
from quant_lab.backtest.nulls import (
    NULL_PLAIN_TEXT,
    RANDOM_TEXT_INPUTS,
    RELABEL_MIN_SCORED,
    null_compared_text,
    time_shift_plan,
)
from quant_lab.backtest.portfolio import has_short_leg
from quant_lab.backtest.search import SearchLedger, keyed_sheet, search_counts
from quant_lab.backtest.sheet import (
    FAMILY_WHOLE_LEDGER,
    MARGIN_MAX_MINUTES,
    SearchSpec,
    SheetError,
    SheetProblem,
    StrategySheet,
    TimeShiftSpec,
    build_sheet_catalog,
    collect_sheet,
    load_sheet_raw,
    variant_hash,
)
from quant_lab.backtest.universe import DelistingPolicy
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.stats.hac import ewc_nu
from quant_lab.study.validate import MIN_CONFIRMATORY_NULL_DRAWS

__all__ = [
    "CAN_CONCLUDE_TEXT",
    "CAN_CONCLUDE_WARN_SHARPE",
    "CASH_RATE_WARN_ABOVE",
    "COST_TIERS",
    "DECIMAL_RATE_WARN_ABOVE",
    "FILLS_WAIT_WARN_SHARE",
    "OWN_CLOSE_UNSEEN_MIN",
    "PROPOSED_NULL_DRAWS",
    "QUESTIONS",
    "UNIVERSE_TURNOVER_MIN_YEARS",
    "CanConclude",
    "CashAccrual",
    "Option",
    "Question",
    "Validation",
    "cash_accrual",
    "cash_rate_series",
    "cash_rate_warnings",
    "mean_cash_rate_text",
    "traded_classes",
    "validate_sheet",
]

OWN_CLOSE_UNSEEN_MIN = 1
"""A ``schedule.time: close`` sheet is warned (``decisions_without_own_close``) when at least this many decisions
cannot see their own session's close (the median ``known_at`` of that session's prices is after the decision)
[OURS]: one decision is enough to tell, and the margin that fixes it is the user's choice."""

UNIVERSE_TURNOVER_MIN_YEARS = 5
"""Over a period longer than this many years, a universe where no entity ever leaves is warned about
(``static_never_leaves``, ``members_never_leave``): it usually holds only today's survivors."""

PROPOSED_NULL_DRAWS = MIN_CONFIRMATORY_NULL_DRAWS
"""The null draws a ``nulls`` answer proposes, and the draws the evaluation's run-time estimate counts: the
confirmatory minimum (200)."""

COST_TIERS = (
    (5.0, 25.0, "liquid large caps"),
    (10.0, 50.0, "mid caps"),
    (25.0, 150.0, "small caps or names hard to borrow"),
    (0.0, 0.0, "frictionless on purpose"),
)
"""The cost tiers a ``costs`` answer offers [OURS]: ``(cost_bp, short_borrow_bp, what)``, the one-way trading cost
in basis points of the traded value and the annual borrow fee of a short leg, each tier one patch of both."""

DECIMAL_RATE_WARN_ABOVE = 1.0
"""Under ``cash.rate.units: decimal``, a rate whose absolute value is above this on the series known at
``period.as_of`` is warned (``decimal_rate_above_one``): 1.5 read as a decimal is 150 % a year, usually a percent
series declared in the wrong units."""

CASH_RATE_WARN_ABOVE = 0.15
"""A cash rate above this, a year as a decimal (15 %), anywhere on the series known at ``period.as_of`` and read in
the declared units, is warned (``cash_rate_high``) [OURS]: a rate that high is more often a units or series slip
than a market."""

FILLS_WAIT_WARN_SHARE = 0.1
"""[OURS] With a catalog, ``fills_wait_for_publication`` warns when at least this share of the closes the orders
would fill at (each decision's first tradable session, per priced name) is known after the next decision: one
close in ten published after the next decision. Those orders are carried (``execution.unfilled``)."""

DAYS_PER_YEAR = 365.25
MAIN_SERIES = {"price": "close", "index": "level", "return": "returns"}
OPTIONAL_SERIES = {"price": ("dividends", "splits")}


@dataclass(frozen=True)
class Option:
    """One answer: ``value`` is the patch it writes (dotted sheet path to value), ``consequence`` what it does."""

    value: dict[str, Any]
    consequence: str

    def to_dict(self) -> dict:
        return {"value": self.value, "consequence": self.consequence}


@dataclass(frozen=True)
class Question:
    """A decision the sheet leaves to a default. ``field`` is the sheet path it is about; ``default`` is the
    patch that applies when the question stays open, with its ``default_consequence``."""

    id: str
    field: str
    question: str
    why: str
    options: tuple[Option, ...]
    default: dict[str, Any]
    default_consequence: str

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "field": self.field,
            "question": self.question,
            "why": self.why,
            "options": [o.to_dict() for o in self.options],
            "default": self.default,
            "default_consequence": self.default_consequence,
        }


def _problem_dict(p: SheetProblem) -> dict:
    return {"path": p.path, "code": p.code, "message": p.message, "fix": p.fix}


@dataclass(frozen=True)
class CanConclude:
    """What the sheet's data can conclude on, before the run. ``years``: the schedule calendar's sessions over
    the period over ``PERIODS_PER_YEAR``; ``tries``: the family's recorded variants plus one unless this
    variant is already recorded (``recorded``), one without a ledger (``tries_source`` ``"no_ledger"``) or with one
    that cannot be read (``"ledger_unreadable"``, warned as ``ledger_unreadable``);
    ``level`` the decision level and ``corrected_level`` its Sidak level over ``tries``; ``sharpe_needed``
    ``conclusion.sharpe_needed`` (None for ``signal_link``); ``text`` the sentence; ``note`` what the count
    leaves out (None when nothing)."""

    years: float
    tries: int
    tries_source: Literal["ledger", "no_ledger", "ledger_unreadable"]
    recorded: bool
    level: float
    corrected_level: float
    sharpe_needed: float | None
    bar_needed: float | None
    text: str
    note: str | None

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class Validation:
    """What ``validate_sheet`` found. ``ok`` is true when there is no error; warnings and questions do not stop
    a run. ``checked_catalog`` says whether the data checks ran; ``checked`` states what they read, in plain
    words: ``cash_rate``, the period's mean annual cash rate (always given: "not read" without the data).
    ``can_conclude`` says what the data can conclude on (None when the sheet does not parse or its calendar is
    unknown, or the period holds no session)."""

    errors: tuple[SheetProblem, ...]
    warnings: tuple[SheetProblem, ...]
    questions: tuple[Question, ...]
    checked_catalog: bool
    confirmatory: bool = False
    checked: Mapping[str, str] = dataclasses.field(default_factory=dict, hash=False)
    can_conclude: CanConclude | None = None

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "confirmatory": self.confirmatory,
            "checked_catalog": self.checked_catalog,
            "checked": dict(self.checked),
            "errors": [_problem_dict(p) for p in self.errors],
            "warnings": [_problem_dict(p) for p in self.warnings],
            "questions": [q.to_dict() for q in self.questions],
            "can_conclude": None if self.can_conclude is None else self.can_conclude.to_dict(),
        }


# --- the questions ------------------------------------------------------------------------------------------
# Wording, options and consequences. ``{...}`` fields are filled from the sheet when a question is asked.

QUESTIONS: dict[str, dict[str, Any]] = {
    "hypothesis": {
        "field": "hypothesis",
        "question": "What must this strategy show to count as working?",
        "why": (
            "Without a hypothesis the run reports every quantity with its inference and registers no test: an "
            "indication only. A confirmatory run refuses a sheet without one."
        ),
        "options": [
            (
                {"hypothesis": {"quantity": "excess_return", "direction": "greater", "threshold": 0.0}},
                (
                    "it must earn more than cash: the mean return over cash.rate, tested by the EWC t, corrected by "
                    "Šidák over the family's effective trials (the deflated Sharpe ratio is shown as an indication) "
                    "or, for a long-biased book, the net leg against its matched reference (needs cash.rate)"
                ),
            ),
            (
                {
                    "hypothesis": {
                        "quantity": "alpha",
                        "direction": "greater",
                        "benchmark": {"instrument": "{instrument}", "entity": "<benchmark entity id>"},
                    }
                },
                (
                    "it must beat a benchmark after its market exposure: the Dimson alpha (benchmark excess return "
                    "and one lag), tested by its EWC t, corrected by Šidák over the family's effective trials (the "
                    "deflated Sharpe ratio is shown as an indication; needs cash.rate)"
                ),
            ),
            (
                {
                    "hypothesis": {
                        "quantity": "active_return",
                        "direction": "less",
                        "benchmark": {"instrument": "{instrument}", "entity": "<benchmark entity id>"},
                    }
                },
                (
                    "the mean return minus the benchmark's, here in the direction 'less' (stay below it, e.g. a hedge); "
                    "'greater' tests beating it"
                ),
            ),
            (
                {"hypothesis": {"quantity": "signal_link", "direction": "greater"}},
                (
                    "only the scores' link to the next-period returns: the mean rank IC across entities, or the "
                    "Amihud-Hurvich slope on one entity; the portfolio's returns are not tested"
                ),
            ),
            (
                {"hypothesis": None},
                "no test: every quantity reported as an indication; refused by a confirmatory run",
            ),
        ],
        "default": {"hypothesis": None},
        "default_consequence": "no hypothesis: an exploratory run with no registered test",
    },
    "costs": {
        "field": "{first_path}",
        "question": "{costs_question}",
        "why": "{costs_why}",
        "options": [],  # one patch per COST_TIERS row, built when asked
        "default": {},  # the undeclared fields at their defaults, built when asked
        "default_consequence": "{costs_default}",
    },
    "cash": {
        "field": "cash.rate",
        "question": "Which series is the cash rate (the return of holding cash)?",
        "why": (
            "Without cash.rate, cash earns nothing, negative cash pays only the financing spread, and excess "
            "returns are raw returns; excess_return and alpha cannot be tested in a confirmatory run."
        ),
        "options": [
            (
                {"cash.rate": {"source": "{source}", "series_id": "<rate series id>", "units": "percent"}},
                (
                    "cash accrues that rate (actual/365); financing and borrow are charged over it; excess returns are "
                    "over it (units: percent or decimal)"
                ),
            ),
            ({"cash.rate": None}, "no rate: cash earns nothing (disclosed no_cash_rate)"),
        ],
        "default": {"cash.rate": None},
        "default_consequence": "cash earns nothing and excess returns are raw returns (disclosed no_cash_rate)",
    },
    "selected_at": {
        "field": "universe.static.selected_at",
        "question": "When was this list of {n} entities chosen?",
        "why": (
            "A list typed today usually holds today's survivors; unless it was known by period.start, the "
            "run discloses survivorship_static (ex-post metadata)."
        ),
        "options": [
            (
                {"universe.static.selected_at": "{start}"},
                (
                    "the list was known before the period: no survivorship disclosure; refused if an entity's first "
                    "price is known later (the list could not have named it)"
                ),
            ),
            (
                {"universe.static.selected_at": "<the instant the list was chosen, UTC>"},
                "a later instant: the survivorship disclosure stays",
            ),
            ({"universe.static.selected_at": None}, "unknown: the run discloses survivorship_static"),
        ],
        "default": {"universe.static.selected_at": None},
        "default_consequence": "the list may hold today's survivors: survivorship_static disclosed",
    },
    "delisting_return": {
        "field": "universe.delisting.delisting_return",
        "question": "What return does a position get when its entity leaves the universe or stops printing?",
        "why": (
            "A members universe closes a position that leaves without a final price at its mark times "
            "(1 + this return), adverse to the position; a too kind value hides failures."
        ),
        "options": [
            (
                {"universe.delisting.delisting_return": {"long": -0.30, "short": 0.0}},
                "Shumway (1997) performance delistings: a long loses 30 %, a short gets no windfall",
            ),
            (
                {"universe.delisting.delisting_return": {"long": -0.50, "short": 0.0}},
                "harsher, for small or distressed names",
            ),
            (
                {"universe.delisting.delisting_return": {"long": 0.0, "short": 0.0}},
                "exit at the last mark: kind to longs in names that failed",
            ),
        ],
        "default": {"universe.delisting.delisting_return": {"long": -0.30, "short": 0.0}},
        "default_consequence": "long -30 %, short 0 %, reversed if prices resume",
    },
    "benchmark": {
        "field": "{benchmark_path}.entity",
        "question": "Which entity of class {instrument!r} is the benchmark? {entity!r} has no price known at period.as_of.",
        "why": (
            "The hypothesis is judged against this benchmark's returns; without its prices alpha, the active "
            "return and the correlation cannot be computed."
        ),
        "options": [],  # filled from the catalog
        "default": {},
        "default_consequence": "the run cannot compute the benchmark leg and stops with an error",
    },
    "fill_time": {
        "field": "schedule.time",
        "question": "When is each decision taken, and until when can its orders reach the market?",
        "why": (
            "schedule.time is the decision instant (the model sees what is known then); an order fills at "
            "the close of the first session whose close and execution.availability.cutoff_local are after "
            "it. The defaults (close both) decide at each session's close ({close_at} on a regular day, an "
            "early close on its own day) on that close, and fill at the next session's close."
        ),
        "options": [
            (
                {"schedule.time": "close", "execution.availability.cutoff_local": "close"},
                "decide at the close ({close_at}) on the day's close, fill at the next session's close",
            ),
            (
                {
                    "schedule.time": "close",
                    "execution.availability.cutoff_local": "close",
                    "schedule.close_margin": 15,
                },
                (
                    "decide 15 minutes after the close ({margin_at}), so a close published within the quarter "
                    "hour is seen; fill at the next session's close"
                ),
            ),
            (
                {"schedule.time": "{before}", "execution.availability.cutoff_local": "close"},
                ("decide at {before_at}, before the close, without that day's close; {before_fill}"),
            ),
        ],
        "default": {"schedule.time": "close", "execution.availability.cutoff_local": "close"},
        "default_consequence": "decide at the close ({close_at}), fill at the next session's close",
    },
    "model_card": {
        "field": "signal.model",
        "question": "What was model {model!r} trained on, and up to when?",
        "why": (
            "The model declares no card, so the result cannot split performance before and after its training "
            "cutoff, and a model trained on the test period looks better than it is. A card lives in the "
            "model's ModelInfo (code), not in the sheet."
        ),
        "options": [
            ({}, "keep the model without a card: no card split, the training cutoff stays unknown"),
            (
                {
                    "signal.model.name": "<a model that declares a card>",
                    "signal.model.version": "<its version>",
                },
                "use a model with a card: the result splits performance at its training cutoff",
            ),
        ],
        "default": {},
        "default_consequence": "no card: the training cutoff is unknown and the result has no card split",
    },
    "family": {
        "field": "family",
        "question": "Which family of variants does this sheet belong to?",
        "why": (
            "The multiple-testing correction counts the variants tried in the sheet's family: every variant of "
            "the idea must carry the same family, or the correction counts too few. The whole search ledger's "
            "count is printed beside the family's either way."
        ),
        "options": [
            (
                {"family": "{id}"},
                "count only the variants of this idea; keep this name across every variant of it",
            ),
            (
                {"family": "<a project name>"},
                "count the variants of a project: every sheet that declares the same name",
            ),
            (
                {"family": "{whole_ledger}"},
                "the whole ledger: every variant counts, unrelated ones included",
            ),
        ],
        "default": {"family": "{default_family}"},
        "default_consequence": "{default_family_consequence}",
    },
    "nulls": {
        "field": "evaluation.nulls.draws",
        "question": "Should the run test its result against a null (random draws), and with how many draws?",
        "why": "",  # the plain words of the main null, filled when asked
        "options": [],  # built from the main null when asked
        "default": {"evaluation.nulls.draws": None},
        "default_consequence": "no null runs: the null leg is not_run (disclosed nulls_off), and the decision "
        "rule's null p stays missing",
    },
    "timing": {
        "field": "evaluation.nulls.kind",
        "question": "With {names}, which null should test the scores: their timing or their cross-section?",
        "why": (
            "With few names the relabelling has few reassignments and cannot test when the book is in the market; "
            "the time shift tests timing and selection together but needs a long history. auto takes the time "
            "shift below {relabel_min} names. A book whose realised net exposure varies is flagged after the run "
            "(timing_not_tested) when the relabelling runs."
        ),
        "options": [],  # built from the sheet's reach when asked
        "default": {"evaluation.nulls.kind": "auto"},
        "default_consequence": "{auto_consequence}",
    },
}


def _fill(obj: Any, values: Mapping[str, str]) -> Any:
    if isinstance(obj, str):
        return obj.format(**values) if "{" in obj else obj
    if isinstance(obj, dict):
        return {_fill(k, values): _fill(v, values) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_fill(v, values) for v in obj]
    return obj


def _question(qid: str, values: Mapping[str, Any], options=None, default=None, why=None) -> Question:
    t = QUESTIONS[qid]
    opts = (
        options
        if options is not None
        else [Option(_fill(v, values), _fill(c, values)) for v, c in t["options"]]
    )
    return Question(
        id=qid,
        field=_fill(t["field"], values),
        question=_fill(t["question"], values),
        why=_fill(t["why"], values) if why is None else why,
        options=tuple(opts),
        default=_fill(t["default"], values) if default is None else default,
        default_consequence=_fill(t["default_consequence"], values),
    )


def _declared(model: Any, *path: str) -> bool:
    """Whether every key of ``path`` was written in the sheet (not filled by a default)."""
    cur = model
    for key in path:
        if cur is None or key not in cur.model_fields_set:
            return False
        cur = getattr(cur, key)
    return True


# --- checks -------------------------------------------------------------------------------------------------


# The fix of a refusal raised by the run's own steps, by code, when the refusal carries none (``err.fix``)
FIXES = {
    "orders_cannot_fill": "set execution.availability.cutoff_local: close (or keep the defaults: decide at the "
    "close), lag_sessions: 0, or decide less often",
    "decision_after_as_of": "move period.as_of after the last decision's instant, or end the period earlier",
    "not_a_session": "redate or drop the rows, or set non_session_rows: drop on the class",
    "dated_after_known": "stamp known_at when the value was published (its local date no earlier than the session "
    "before valid_date)",
    "action_session_collision": "correct the date or remove the superseded row; if both are real, write one row "
    "on the session with the summed dividend or the product of the split factors",
    "dividend_crosses_split": "date the dividend on the session in post-split units, or correct the date",
    "model_not_installed": "install the package of the model the sheet names (its name and version), then check "
    "again",
}


def _p(path: str, code: str, message: str, fix: str | None = None) -> SheetProblem:
    return SheetProblem(path, code, message, fix if fix is not None else FIXES.get(code))


def _model_info(s: StrategySheet, errors: list[SheetProblem]):
    m = s.signal.model
    try:
        info = build_model(m.name, m.version, m.params).info
        refuse_labels(info)
        return info
    except QuantLabError as e:
        where = {"model_version_mismatch": "signal.model.version", "bad_model_params": "signal.model.params"}
        fixes = {
            "unknown_model": "use a model that list_models() shows, or install its plugin",
            "model_version_mismatch": "pin one of the versions the message lists",
            "labels_unavailable": "use a model that does not declare needs_labels",
            "bad_model_params": "fix the parameter the message names (unknown parameters are refused)",
        }
        msg = e.message
        if e.code in ("unknown_model", "model_version_mismatch"):
            msg += f"; hash provisional: model {m.name!r} version {m.version!r} not installed"
        errors.append(_p(where.get(e.code, "signal.model.name"), e.code, msg, fixes.get(e.code)))
        return None


def _text_source_checks(s: StrategySheet) -> list[SheetProblem]:
    params = s.signal.model.params
    out = []
    for path, name in (
        ("signal.model.params.text_source", params.get("text_source")),
        (
            "signal.model.params.measure_params.vector_source",
            (params.get("measure_params") or {}).get("vector_source"),
        ),
    ):
        if isinstance(name, str) and name not in s.sources:
            out.append(
                _p(
                    path,
                    "unknown_source",
                    f"the model reads source {name!r}, which the sheet does not declare",
                    f"declare it under sources or use one of {sorted(s.sources)}",
                )
            )
    return out


BASELINE_HINTS = {
    "equal_weight": ("the equal-weight portfolio of the universe", "add equal_weight"),
    "encoder_free": (
        "the encoder-free sibling of an encoder-based measure",
        "add {encoder_free: {measure: <an encoder-free measure>, measure_params: {...}}}",
    ),
}


def _required_baselines(s: StrategySheet) -> list[tuple[str, str, str]]:
    """The baselines ``evaluate.required_baselines`` asks of ``s`` before a run that it does not declare (the
    benchmark baseline is never declared: the evaluation adds it), so validate and the run never disagree."""
    from quant_lab.backtest.evaluate import required_baselines  # the evaluation's rule, imported when used

    have = {b if isinstance(b, str) else "encoder_free" for b in s.evaluation.baselines}
    return [
        (name, *BASELINE_HINTS[name])
        for name in required_baselines(s)
        if name != "benchmark" and name not in have
    ]


def _sheet_warnings(s: StrategySheet, reads_text: bool | None, confirmatory: bool) -> list[SheetProblem]:
    out = []
    if all(not c.cost_bp for c in s.instruments.values()):
        out.append(
            _p(
                "instruments",
                "no_costs",
                "no class books a cost: returns are gross of costs",
                "set cost_bp on each class (one way, bp of the traded value)",
            )
        )
    m = s.signal.model
    if s.portfolio.rule == "slots" and m.name == "rule" and m.params.get("score") is not None:
        out.append(
            _p(
                "portfolio.slots",
                "score_in_slots",
                "slots holds a name at its score times its slot: a score beyond 1 or -1 stops the run, and a small "
                "one holds almost nothing",
                "rank the names (top_k, quantile or rank), or write long_when and short_when",
            )
        )
    ev = s.evaluation
    if ev.nulls.draws is None and not confirmatory:
        out.append(
            _p(
                "evaluation.nulls.draws",
                "nulls_off",
                "no null runs: the null leg is not_run",
                f"set draws (at least {MIN_CONFIRMATORY_NULL_DRAWS} for a confirmatory run)",
            )
        )
    if ev.lookahead_check == "off" and not confirmatory:
        out.append(
            _p(
                "evaluation.lookahead_check",
                "lookahead_off",
                "the look-ahead test is off: disclosed",
                "set lookahead_check: on",
            )
        )
    if reads_text is not None and not confirmatory:
        for name, what, fix in _required_baselines(s):
            out.append(_p("evaluation.baselines", "baseline_missing", f"no {name} baseline ({what})", fix))
    if reads_text is False and ev.nulls.random_text_draws is not None:
        out.append(
            _p(
                "evaluation.nulls.random_text_draws",
                "random_text_without_text",
                f"model {s.signal.model.name!r} reads no text, so no random-text leg runs",
                "remove random_text_draws",
            )
        )
    ex = s.universe.delisting.exits
    if ex is not None:
        t, at = ex.takeover_return, "universe.delisting.exits.takeover_return"
        for side, r, kind in (("long", t.long, t.long > 0), ("short", t.short, t.short < 0)):
            if kind:
                out.append(
                    _p(
                        f"{at}.{side}",
                        "delisting_return_favourable",
                        f"a {side} gains {abs(r):.0%} on every takeover whose return was not measured: the assumption "
                        "pays the strategy",
                        "use 0, or give the measured returns in the table",
                    )
                )
    dr = s.universe.delisting.delisting_return
    if dr.long > 0:
        out.append(
            _p(
                "universe.delisting.delisting_return.long",
                "delisting_return_favourable",
                f"a delisted long gains {dr.long:+.0%}: delisting then pays the strategy",
                "use 0 or a loss (default -0.30)",
            )
        )
    if dr.short < 0:
        out.append(
            _p(
                "universe.delisting.delisting_return.short",
                "delisting_return_favourable",
                f"a delisted short gains {-dr.short:+.0%} (the price falls by {-dr.short:.0%})",
                "use 0 or a loss for the short (default 0)",
            )
        )
    return out


def _confirmatory_errors(s: StrategySheet, reads_text: bool | None) -> list[SheetProblem]:
    out = []
    h = s.hypothesis
    if h is None:
        out.append(
            _p(
                "hypothesis",
                "hypothesis_required",
                "a confirmatory run tests a registered hypothesis",
                "add hypothesis: {quantity, direction, threshold}",
            )
        )
    elif h.quantity in ("excess_return", "alpha") and s.cash.rate is None:
        out.append(
            _p(
                "cash.rate",
                "cash_rate_required",
                f"{h.quantity} is measured over the cash rate",
                "add cash.rate: {source, series_id}",
            )
        )
    n = s.evaluation.nulls
    min_draws = MIN_CONFIRMATORY_NULL_DRAWS
    if n.draws is None or n.draws < min_draws:
        got = "none" if n.draws is None else str(n.draws)
        out.append(
            _p(
                "evaluation.nulls.draws",
                "null_draws_too_few",
                f"a confirmatory run needs at least {min_draws} null draws, got {got}",
                f"set draws: {min_draws} or more",
            )
        )
    if (
        reads_text
        and n.random_text != "off"
        and n.random_text_draws is not None
        and n.random_text_draws < min_draws
    ):
        out.append(
            _p(
                "evaluation.nulls.random_text_draws",
                "null_draws_too_few",
                f"a confirmatory run needs at least {min_draws} random-text draws, got {n.random_text_draws}",
                f"set random_text_draws: {min_draws} or more, or remove it",
            )
        )
    if reads_text is not None:
        for name, what, fix in _required_baselines(s):
            out.append(
                _p(
                    "evaluation.baselines",
                    "baseline_missing",
                    f"a confirmatory run needs the {name} baseline ({what})",
                    fix,
                )
            )
    if s.evaluation.lookahead_check == "off":
        out.append(
            _p(
                "evaluation.lookahead_check",
                "lookahead_off",
                "a confirmatory run needs the look-ahead test",
                "set lookahead_check: on",
            )
        )
    return out


# --- what the run builds first --------------------------------------------------------------------------------

BUILD_PATHS = {
    "unknown_calendar": "schedule.calendar",
    "decision_after_as_of": "period.as_of",
    "no_decisions": "period",
    "unknown_executor": "execution.executor",
    "orders_cannot_fill": "schedule.time",
}
"""Where a refusal of the run's first steps lands (``schedule``, else, for a refusal of the input checks or the
universe rule on the catalog, ``instruments`` and ``universe``)."""


def _build_errors(s: StrategySheet) -> list[SheetProblem]:
    """What ``run_backtest`` builds before its first decision without data: the calendar, the decision schedule
    and the executor; each refusal is an error at its sheet path (``BUILD_PATHS``)."""
    from quant_lab.backtest.execution import check_orders_can_fill, get_executor
    from quant_lab.backtest.instruments import InstrumentBook
    from quant_lab.backtest.schedule import availability_rule, decision_schedule

    out = []

    def check(fn, default_path: str) -> bool:
        try:
            fn()
        except QuantLabError as e:
            out.append(_p(BUILD_PATHS.get(e.code, default_path), e.code, e.message))
            return False
        return True

    if not check(lambda: TradingCalendar(s.schedule.calendar), "schedule.calendar"):
        return out  # the schedule and the executor need the calendar
    if check(lambda: decision_schedule(s), "schedule"):
        try:
            check_orders_can_fill(s)
        except QuantLabError as e:  # a lagged schedule is fixed at its lag first
            lagged = s.execution.availability.lag_sessions > 0
            out.append(
                _p("execution.availability.lag_sessions" if lagged else "schedule.time", e.code, e.message)
            )
    check(
        lambda: get_executor(
            s.execution.executor,
            availability_rule(s),
            InstrumentBook.from_sheet(s),
            calendar=TradingCalendar(s.schedule.calendar),
            unfilled=s.execution.unfilled,
        ),
        "execution.executor",
    )
    return out


def _input_errors(s: StrategySheet, catalog) -> list[SheetProblem]:
    """The run's input checks and universe rule on the catalog at ``period.as_of`` (``InstrumentBook.input_problems``,
    the first refusal of each series; ``UniverseRule.from_sheet``): a refusal is an error at ``instruments`` or
    ``universe``; then the run's pre-run data checks (``universe.pre_run_checks``): ``[sparse_prints]`` (at
    ``universe.delisting.stale_sessions``) and ``[prices_stop]`` (at ``period.end``; at
    ``universe.delisting.stale_sessions`` when the names printed again and raising it is the first fix)."""
    from quant_lab.backtest.instruments import InstrumentBook
    from quant_lab.backtest.universe import UniverseRule
    from quant_lab.pit.view import PointInTimeView

    root = PointInTimeView(catalog, s.period.as_of)
    book = InstrumentBook.from_sheet(s)
    refused = [_p("instruments", e.code, e.message) for e in book.input_problems(root)]
    if refused:
        return refused
    try:
        UniverseRule.from_sheet(s, book, root)
    except QuantLabError as e:
        return [_p("universe", e.code, e.message)]
    from quant_lab.backtest.universe import pre_run_checks

    out = []
    err, _ = pre_run_checks(root, book, s)
    if err is not None:
        if err.code == "sparse_prints":
            path = "universe.delisting.stale_sessions"
            fix = "raise stale_sessions to the longest print spacing and reuse_after_sessions at least 2 above it"
        else:  # names that printed again: the first fix is to raise stale_sessions
            raise_first = (getattr(err, "fix", None) or "").startswith(
                "raise universe.delisting.stale_sessions"
            )
            path = "universe.delisting.stale_sessions" if raise_first else "period.end"
            fix = "extend the data, end the period earlier, or set universe.delisting.prices_stop_share: null"
        out.append(_p(path, err.code, err.message, getattr(err, "fix", None) or fix))
    return out


def _exits_errors(s: StrategySheet, catalog, prices_ok: bool) -> list[SheetProblem]:
    """The declared table of exits, read and checked against the prices as the run does: a refusal is an error at its
    source."""
    from quant_lab.backtest.exits import exit_table, stops_check
    from quant_lab.backtest.instruments import InstrumentBook
    from quant_lab.pit.view import PointInTimeView

    try:
        table = exit_table(s, catalog)
        if table is not None and prices_ok:
            root = PointInTimeView(catalog, s.period.as_of)
            err, _ = stops_check(root, InstrumentBook.from_sheet(s), s, table)
            if err is not None:
                raise err
    except QuantLabError as e:
        return [_p("universe.delisting.exits.source", e.code, e.message)]
    return []


def _exits_warnings(s: StrategySheet, catalog, printed: dict[str, set[str]]) -> list[SheetProblem]:
    """``exits_name_no_entity``: the table names none of the shares that have prices."""
    from quant_lab.backtest.exits import exit_table

    try:
        table = exit_table(s, catalog)
    except QuantLabError:  # an error already
        return []
    if table is None or not printed or table.entities & set().union(*printed.values()):
        return []
    shown = ", ".join(sorted(table.entities)[:3]) or "no row inside the calendar"
    return [
        _p(
            "universe.delisting.exits.source",
            "exits_name_no_entity",
            f"the table of exits names no share of the sheet's prices ({shown}): every exit would be booked at the "
            "single value",
            "write the prices' entity ids in the table (a ticker is not an id)",
        )
    ]


# --- catalog checks -----------------------------------------------------------------------------------------


class _Data:
    """The catalog's frames, read once each, restricted to rows known at ``period.as_of``."""

    def __init__(self, catalog, as_of) -> None:
        self.catalog, self.as_of = catalog, pd.Timestamp(as_of)
        self._frames: dict[tuple[str, str], pd.DataFrame] = {}

    def series_ids(self, source: str) -> set[str] | None:
        try:
            src = self.catalog.get(source)
        except QuantLabError:
            return None
        ids = getattr(src, "series_ids", None)
        return set(ids()) if callable(ids) else None

    def frame(self, source: str, series_id: str) -> pd.DataFrame:
        key = (source, series_id)
        if key not in self._frames:
            df = self.catalog.get(source).series(series_id).df
            self._frames[key] = df[df["known_at"] <= self.as_of]
        return self._frames[key]

    def entities(self, source: str, series_id: str) -> set[str]:
        return set(self.frame(source, series_id)["entity"].astype(str))


def _class_series(c) -> list[tuple[str, str]]:
    out = [(MAIN_SERIES[c.kind], getattr(c, MAIN_SERIES[c.kind]))]
    out += [(r, getattr(c, r)) for r in OPTIONAL_SERIES.get(c.kind, ()) if getattr(c, r) is not None]
    return out


def _series_problems(s: StrategySheet, data: _Data) -> tuple[list[SheetProblem], dict[str, set[str]]]:
    """Unknown sources, series and entities; and, per usable class, the entities its main series prints."""
    out: list[SheetProblem] = []
    printed: dict[str, set[str]] = {}
    for name, c in s.instruments.items():
        ids = data.series_ids(c.source)
        if ids is None:
            out.append(
                _p(
                    f"instruments.{name}.source",
                    "unknown_source",
                    f"the catalog has no market source {c.source!r}",
                    "check the source's kind and config",
                )
            )
            continue
        ok = True
        for role, sid in _class_series(c):
            if sid not in ids:
                ok = ok and role != MAIN_SERIES[c.kind]
                out.append(
                    _p(
                        f"instruments.{name}.{role}",
                        "unknown_series",
                        f"source {c.source!r} has no series {sid!r}",
                        f"use one of {sorted(ids)[:20]}",
                    )
                )
        if not ok:
            continue
        ents = data.entities(c.source, getattr(c, MAIN_SERIES[c.kind]))
        if c.entities is not None:
            for i, e in enumerate(c.entities):
                if e not in ents:
                    out.append(
                        _p(
                            f"instruments.{name}.entities.{i}",
                            "unknown_entity",
                            f"{e!r} has no {MAIN_SERIES[c.kind]} known at period.as_of",
                            "check the entity id, or remove it",
                        )
                    )
            ents = ents & set(c.entities)
        printed[name] = ents
    r = s.cash.rate
    if r is not None:
        ids = data.series_ids(r.source)
        if ids is None:
            out.append(
                _p("cash.rate.source", "unknown_source", f"the catalog has no market source {r.source!r}")
            )
        elif r.series_id not in ids:
            out.append(
                _p(
                    "cash.rate.series_id",
                    "unknown_series",
                    f"source {r.source!r} has no series {r.series_id!r}",
                    f"use one of {sorted(ids)[:20]}",
                )
            )
        elif r.entity is not None and r.entity not in data.entities(r.source, r.series_id):
            out.append(
                _p(
                    "cash.rate.entity",
                    "unknown_entity",
                    f"series {r.series_id!r} has no row for {r.entity!r} known at period.as_of",
                    "check the entity id, or remove entity",
                )
            )
    m = s.universe.members
    if m is not None:
        ids = data.series_ids(m.source)
        if ids is None:
            out.append(
                _p(
                    "universe.members.source",
                    "unknown_source",
                    f"the catalog has no market source {m.source!r}",
                )
            )
        elif m.series_id not in ids:
            out.append(
                _p(
                    "universe.members.series_id",
                    "unknown_series",
                    f"source {m.source!r} has no series {m.series_id!r}",
                    f"use one of {sorted(ids)[:20]}",
                )
            )
    st = s.universe.static
    if st is not None and len(printed) == len(s.instruments):
        anywhere = set().union(*printed.values())
        for i, e in enumerate(st.entities):
            if e not in anywhere:
                out.append(
                    _p(
                        f"universe.static.entities.{i}",
                        "unknown_entity",
                        f"{e!r} has no price in any instrument class known at period.as_of",
                        "check the entity id, or remove it",
                    )
                )
    return out, printed


def _benchmark_absent(s: StrategySheet, printed: dict[str, set[str]]):
    """``(path, benchmark, candidates)`` when the named benchmark has no price known at ``period.as_of``."""
    for path, b in (
        ("hypothesis.benchmark", s.hypothesis and s.hypothesis.benchmark),
        ("evaluation.benchmark", s.evaluation.benchmark),
    ):
        if b is not None and b.instrument in printed and b.entity not in printed[b.instrument]:
            return path, b, sorted(printed[b.instrument])
    return None


BENCHMARK_CANDIDATES_MAX = 5
"""How many of the benchmark class's entities the benchmark question offers (the first, sorted)."""


def _benchmark_question(s: StrategySheet, path: str, b, candidates: list[str]) -> Question:
    opts = [
        Option({f"{path}.entity": e}, f"judge the strategy against {e!r} of class {b.instrument!r}")
        for e in candidates[:BENCHMARK_CANDIDATES_MAX]
    ]
    opts.append(
        Option(
            {f"{path}.entity": "<another entity id with prices>"}, "another entity of the class, with prices"
        )
    )
    if path == "hypothesis.benchmark":
        opts.append(
            Option(
                {
                    "hypothesis": {
                        "quantity": "excess_return",
                        "direction": s.hypothesis.direction,
                        "threshold": s.hypothesis.threshold,
                    }
                },
                "drop the benchmark: test the return over cash instead (needs cash.rate)",
            )
        )
    else:
        opts.append(
            Option({"evaluation.benchmark": None}, "no benchmark: alpha and active return not reported")
        )
    return _question(
        "benchmark", {"benchmark_path": path, "instrument": b.instrument, "entity": b.entity}, options=opts
    )


def _turnover_warnings(s: StrategySheet, data: _Data, printed: dict[str, set[str]]) -> list[SheetProblem]:
    years = (s.period.end - s.period.start).days / DAYS_PER_YEAR
    if years <= UNIVERSE_TURNOVER_MIN_YEARS:
        return []
    start, end = s.period.start, s.period.end  # valid dates are dates
    m = s.universe.members
    if m is not None:
        if m.series_id not in (data.series_ids(m.source) or set()):
            return []
        df = data.frame(m.source, m.series_id)
        v = df[(df["valid_date"] >= start) & (df["valid_date"] <= end)]
        if len(v) and not (v["value"] <= 0).any():
            return [
                _p(
                    "universe.members",
                    "members_never_leave",
                    f"no entity ever leaves the members table over {years:.1f} years: it may list only today's "
                    "survivors",
                    "check the table records exits (0), or use one with point-in-time members",
                )
            ]
        return []
    st = s.universe.static
    last: dict[str, date] = {}
    for name, c in s.instruments.items():
        if name not in printed:
            continue
        df = data.frame(c.source, getattr(c, MAIN_SERIES[c.kind]))
        df = df[df["entity"].isin(st.entities) & (df["valid_date"] <= end)]
        for e, d in df.groupby("entity")["valid_date"].max().items():
            last[str(e)] = max(last.get(str(e), d), d)
    if not last:
        return []
    ref = max(last.values())
    cal = TradingCalendar(s.schedule.calendar)
    policy = DelistingPolicy.from_sheet(s)
    if any(e not in last or policy.is_stale(cal, last[e], ref) for e in st.entities):
        return []
    return [
        _p(
            "universe.static",
            "static_never_leaves",
            f"no entity of the static universe stops printing over {years:.1f} years: it may hold only today's "
            "survivors",
            "use a members universe, or declare selected_at if the list was known then",
        )
    ]


def _same_close_warnings(s: StrategySheet) -> list[SheetProblem]:
    """``fills_at_the_same_close``: an explicit decision time before the calendar's regular close with the cutoff at
    the close: the orders fill at that same session's close, a few hours after the decision (before, they filled
    at the next session's)."""
    from quant_lab.backtest.schedule import regular_close

    sc, av = s.schedule, s.execution.availability
    if sc.time == "close" or av.cutoff_local != "close":
        return []
    try:
        close = regular_close(sc.calendar, s.period.start, s.period.end)
    except QuantLabError:
        return []
    hh, mm = (int(x) for x in sc.time.split(":"))
    if (hh, mm) >= (close.hour, close.minute):
        return []
    return [
        _p(
            "execution.availability.cutoff_local",
            "fills_at_the_same_close",
            f"decisions at {sc.time} local time fill at the same session's close ({close.strftime('%H:%M')}): "
            "cutoff_local is the close, so a price known before it trades that session",
            (
                # every session decides: an earlier cutoff alone sends each order past the next decision
                f"keep it to trade the same day, or decide less often (weekly or monthly) and set "
                f'execution.availability.cutoff_local to "{sc.time}" to fill at the next session\'s close'
                if sc.daily
                else f'set execution.availability.cutoff_local to "{sc.time}" to fill at the next session\'s '
                "close, or keep it to trade the same day"
            ),
        )
    ]


def _own_close_warnings(s: StrategySheet, data: _Data, printed: dict[str, set[str]]) -> list[SheetProblem]:
    """``decisions_without_own_close``: a decision at the close whose session's prices (the median ``known_at``
    over the sheet's classes) are known after it, as on an early close with prices stamped at a fixed time."""
    from quant_lab.backtest.schedule import decision_schedule

    if s.schedule.time != "close":
        return []  # an explicit time decides before the close on purpose
    try:
        decisions = decision_schedule(s)
    except QuantLabError:
        return []
    frames = [
        data.frame(c.source, getattr(c, MAIN_SERIES[c.kind]))[["valid_date", "known_at"]]
        for name, c in s.instruments.items()
        if name in printed
    ]
    if not frames:
        return []
    known = pd.concat(frames).groupby("valid_date")["known_at"].median()
    late = []
    seen = 0
    for d in decisions:
        k = known.get(d.session)
        if k is None or pd.isna(k):
            continue
        seen += 1
        if k > pd.Timestamp(d.at):
            late.append((k - pd.Timestamp(d.at)).total_seconds() / 60.0)
    if len(late) < OWN_CLOSE_UNSEEN_MIN:
        return []
    minutes = statistics.median(late)
    if minutes <= 0:
        return []
    fix = (
        f"set schedule.close_margin to about {math.ceil(minutes)} minutes to see it, or leave it if deciding on the "
        "previous close is intended"
        if math.ceil(minutes) <= MARGIN_MAX_MINUTES
        else f"a margin cannot cover {_delay_words(minutes * 60)} (close_margin is at most {MARGIN_MAX_MINUTES} "
        "minutes): deciding on the previous close is what the run does; set a later explicit schedule.time only "
        "if the close is published the same day"
    )
    return [
        _p(
            "schedule.close_margin",
            "decisions_without_own_close",
            f"{len(late)} of {seen} decisions do not see their own session's close (known a median of "
            f"{minutes:.0f} minutes later): they decide on the previous close",
            fix,
        )
    ]


# --- the cash rate ------------------------------------------------------------------------------------------

CASH_RATE_NOT_READ = "the period's mean cash rate: not read (the data was not checked)"
CASH_RATE_NONE = "no cash rate declared: cash earns nothing"
CASH_RATE_HAS_ERRORS = "the period's mean cash rate: not read (cash.rate has errors)"


def cash_rate_series(s: StrategySheet, catalog) -> pd.Series:
    """The sheet's cash rate rows known at ``period.as_of``, annual decimals (``units`` applied): the latest version
    of each valid date, for ``cash.rate.entity``, or for every entity of the series when the sheet names none (the
    run reads the first entity visible at each close), indexed by valid date. Empty when the sheet declares no rate
    or the series holds no row for it."""
    from quant_lab.pit.view import PointInTimeView

    r = s.cash.rate
    if r is None:
        return pd.Series(dtype=float)
    p = PointInTimeView(catalog, s.period.as_of).panel(r.source, r.series_id)
    cols = [r.entity] if r.entity is not None else list(p.columns)
    parts = [p[c].dropna().astype(float) for c in cols if c in p.columns]
    v = pd.concat(parts) if parts else pd.Series(dtype=float)
    return v / 100.0 if r.units == "percent" else v


@dataclass(frozen=True)
class CashAccrual:
    """How the run accrues cash over the period: ``mean`` the annual rate (a decimal) averaged over the calendar
    days accrued at a known rate (``None`` when none is), ``days`` those days, ``days_without`` the days accrued
    with no known rate (cash earns nothing on them); ``stopped`` the date of the last value found older than
    ``cash.rate.max_age_days`` (``None``: none was)."""

    mean: float | None
    days: int
    days_without: int
    stopped: date | None = None


def cash_accrual(s: StrategySheet, catalog) -> CashAccrual:
    """The run's own accrual: at each session close from ``period.start`` to ``period.end`` the rate known at that
    close (the engine's reader: the series' latest value dated on or before the session, for ``cash.rate.entity``,
    else the first entity visible then) earns over the calendar days since the previous close (none at the first
    close), actual/365."""
    from quant_lab.backtest.engine import _rate_reader
    from quant_lab.pit.view import PointInTimeView

    cal = TradingCalendar(s.schedule.calendar)
    read = _rate_reader(s, PointInTimeView(catalog, s.period.as_of))
    units = s.cash.rate.units if s.cash.rate is not None else "percent"
    total = days = without = 0
    prev = stopped = None
    for session in cal.sessions_in_range(s.period.start, s.period.end):
        n = (session - prev).days if prev is not None else 0
        prev = session
        if not n:
            continue
        r, too_old = read(cal.close_utc(session), session)
        if r is None:  # the reader drops NaN values, and a value older than max_age_days
            stopped = too_old or stopped
            without += n
            continue
        total += (r / 100.0 if units == "percent" else r) * n
        days += n
    return CashAccrual(total / days if days else None, days, without, stopped)


def mean_cash_rate_text(s: StrategySheet, catalog) -> str:
    """The period's mean annual cash rate in plain words (``cash_accrual``), with the days accrued without a known
    rate counted apart."""
    start, end = s.period.start, s.period.end
    if s.cash.rate is None:
        return CASH_RATE_NONE
    a = cash_accrual(s, catalog)
    old = "" if a.stopped is None else (
        f" (the last value, dated {a.stopped}, is not used beyond cash.rate.max_age_days "
        f"({s.cash.rate.max_age_days}))"
    )  # fmt: skip
    if a.mean is None:
        if not a.days_without:
            return f"no cash accrues over the period ({start} to {end}): it holds one session or none"
        return f"no cash rate known over the period ({start} to {end}): cash earns nothing{old}"
    text = f"cash earns {100.0 * a.mean:.2f} % a year on average over the period ({start} to {end}"
    if not a.days_without:
        return text + ")"
    return (
        text
        + f"), over its {a.days} day(s) accrued at a known rate; on its other {a.days_without} day(s) no rate "
        f"is known and cash earns nothing{old}"
    )


def cash_rate_warnings(s: StrategySheet, rates: pd.Series) -> list[SheetProblem]:
    """``decimal_rate_above_one`` and ``cash_rate_high`` on the whole series known at ``period.as_of``."""
    r = s.cash.rate
    if r is None or rates.empty:
        return []
    out = []
    if r.units == "decimal":
        over = rates[rates.abs() > DECIMAL_RATE_WARN_ABOVE]
        if len(over):
            top = float(over.abs().max())
            out.append(
                _p(
                    "cash.rate",
                    "decimal_rate_above_one",
                    f"cash.rate is read as a decimal and {len(over)} row(s) are above {fmt_number(DECIMAL_RATE_WARN_ABOVE)} "
                    f"in absolute value (largest {fmt_number(top)}, {fmt_number(100.0 * top)} % a year)",
                    "did you mean units: percent?",
                )
            )
    high = rates[rates > CASH_RATE_WARN_ABOVE]
    if len(high):
        top = float(high.max())
        out.append(
            _p(
                "cash.rate",
                "cash_rate_high",
                f"the cash rate, read in {r.units}, reaches {100.0 * top:.2f} % a year on {len(high)} row(s) "
                f"(first {high.index[0]}), above {fmt_number(100.0 * CASH_RATE_WARN_ABOVE)} % a year",
                "check cash.rate.units and the series",
            )
        )
    return out


def _delay_words(seconds: float) -> str:
    minutes = seconds / 60.0
    if minutes < 120:
        m = round(minutes)
        return f"{m} minute" + ("" if m == 1 else "s")
    if minutes < 48 * 60:
        return f"{minutes / 60.0:.1f} hours"
    return f"{minutes / 1440.0:.1f} days"


def _fills_wait_warnings(s: StrategySheet, data: _Data, printed: dict[str, set[str]]) -> list[SheetProblem]:
    """``fills_wait_for_publication``: for each decision but the last, its first tradable session ``fs`` and each
    name of a class whose main series first prints ``fs``; the share of those closes first known after the next
    decision's instant (a correction is not a first print), with the median delay after the close."""
    from quant_lab.backtest.schedule import availability_rule, decision_schedule

    try:
        ds = decision_schedule(s)
    except QuantLabError:
        return []
    if len(ds) < 2:
        return []
    cal = TradingCalendar(s.schedule.calendar)
    rule = availability_rule(s)
    fs = {}  # first tradable session -> the next decision's instant (the earliest when two share one)
    for d, nxt in pairwise(ds):
        f = rule.first_tradable_session(d.at)
        fs.setdefault(f, nxt.at)
    total, delays = 0, []
    for name, c in s.instruments.items():
        if name not in printed:
            continue
        df = data.frame(c.source, getattr(c, MAIN_SERIES[c.kind]))
        df = df[df["valid_date"].isin(list(fs))]
        if df.empty:
            continue
        first = df.groupby(["entity", "valid_date"])["known_at"].min().reset_index()
        nxt = pd.to_datetime(first["valid_date"].map(fs), utc=True)
        close = pd.to_datetime(first["valid_date"].map(lambda v: cal.close_utc(v)), utc=True)
        late = first["known_at"] > nxt
        total += len(first)
        delays += ((first["known_at"][late] - close[late]).dt.total_seconds()).tolist()
    if not total or len(delays) < FILLS_WAIT_WARN_SHARE * total:
        return []
    median = float(pd.Series(delays).median())
    if median <= 0:
        return []
    if (
        median / 60.0 > MARGIN_MAX_MINUTES
    ):  # no margin covers it: the carried orders fill when it is published
        fix = (
            f"a margin cannot cover {_delay_words(median)} (close_margin is at most {MARGIN_MAX_MINUTES} minutes): "
            "keep execution.unfilled: carry_closed (the orders fill when the close is published), or check the "
            "source's known_at"
        )
    else:
        fix = (
            "set schedule.close_margin to the usual publication delay"
            if s.schedule.time == "close"
            else "set schedule.time to close and schedule.close_margin to the usual publication delay"
        ) + f" (about {_delay_words(median)}), or check the source's known_at"
    return [
        _p(
            "schedule.time",
            "fills_wait_for_publication",
            f"{len(delays)} of {total} closes the orders fill at ({len(delays) / total:.1%} of them) are first "
            f"known after the next decision (median {_delay_words(median)} after the close): those orders "
            "are carried to the next interval (execution.unfilled: carry_closed) or cancelled (cancel)",
            fix,
        )
    ]


# --- questions ----------------------------------------------------------------------------------------------


def _fill_time_values(s: StrategySheet) -> dict[str, str]:
    """The ``fill_time`` question's words on the sheet's calendar: its regular close, the close plus 15 minutes,
    an hour before the close, and whether that earlier time fills the same day on every session of the period
    (a session that closes at or before it, an early close or a shorter season, fills at the next one)."""
    from quant_lab.backtest.schedule import calendar_place, regular_close

    name = s.schedule.calendar
    cal = TradingCalendar(name)
    close = regular_close(name, s.period.start, s.period.end)
    place = calendar_place(name)
    at = datetime.combine(s.period.start, close)
    before = (at - timedelta(hours=1)).time()
    after_before = [
        d for d in cal.sessions_in_range(s.period.start, s.period.end)
        if cal.close_utc(d) <= datetime.combine(d, before, cal.tz)
    ]  # fmt: skip
    fill = "fill at that day's close"
    if after_before:
        fill += (
            f", except on the {len(after_before)} sessions of the period that close at or before then (the "
            f"first {after_before[0].isoformat()}), which fill at the next session's close"
        )
    hhmm = before.strftime("%H:%M")
    if close == time(0, 0) and all(
        cal.close_utc(d).date() > d for d in cal.sessions_in_range(s.period.start, s.period.end)
    ):
        close_at = f"the end of the session day (00:00 {place})"
    else:
        close_at = f"{close.strftime('%H:%M')} {place}"
    return {
        "close_at": close_at,
        "margin_at": f"{(at + timedelta(minutes=15)).strftime('%H:%M')} {place}",
        "before": hhmm,
        "before_at": f"{hhmm} {place}",
        "before_fill": fill,
    }


def _questions(s: StrategySheet, info, benchmark_q: Question | None, reach=None) -> list[Question]:
    out = []
    first_class = next(iter(s.instruments))
    if not _declared(s, "hypothesis"):
        out.append(_question("hypothesis", {"instrument": first_class}))
    costs = _costs_question(s, reach)
    if costs is not None:
        out.append(costs)
    if not _declared(s, "cash", "rate"):
        out.append(_question("cash", {"source": next(iter(s.sources))}))
    if s.universe.static is not None and not _declared(s.universe.static, "selected_at"):
        n = len(s.universe.static.entities)
        tz = TradingCalendar(s.schedule.calendar).tz
        start = datetime.combine(s.period.start, time(0, 0), tz).astimezone(UTC)
        out.append(_question("selected_at", {"n": str(n), "start": start.strftime("%Y-%m-%dT%H:%M:%SZ")}))
    if s.universe.members is not None and not _declared(s.universe, "delisting", "delisting_return"):
        out.append(_question("delisting_return", {}))
    if benchmark_q is not None:
        out.append(benchmark_q)
    if not (_declared(s.schedule, "time") and _declared(s.execution, "availability", "cutoff_local")):
        out.append(_question("fill_time", _fill_time_values(s)))
    if info is not None and info.card is None:
        out.append(_question("model_card", {"model": s.signal.model.name}))
    if not _declared(s, "family"):
        out.append(_family_question(s))
    plan = _shift_plan(s, info)
    if not _declared(s.evaluation, "nulls", "draws"):
        out.append(_nulls_question(s, info, plan))
    if _few_names(s) and not _declared(s.evaluation, "nulls", "kind"):
        timing = _timing_question(s, plan)
        if timing is not None:
            out.append(timing)
    return out


def _universe_names(s: StrategySheet, data: _Data) -> set[str] | None:
    """The names the universe can hold, from the data: a static list, or every entity of the members table with a
    row above 0 dated on or before ``period.end``; ``None`` when the members table cannot be read."""
    if s.universe.static is not None:
        return set(s.universe.static.entities)
    m = s.universe.members
    if m is None or m.series_id not in (data.series_ids(m.source) or set()):
        return None
    df = data.frame(m.source, m.series_id)
    df = df[(df["value"] > 0) & (df["valid_date"] <= s.period.end)]
    return set(df["entity"].astype(str)) or None  # an empty members table tells nothing of reach


def traded_classes(s: StrategySheet, reach=None) -> list[str]:
    """The instrument classes a universe name can reach, in sheet order. A class is not traded when its
    ``entities`` list is declared and disjoint from a static universe's list, or, with the data (``reach``:
    the entities each class's main series prints known at ``period.as_of``, within its ``entities``, and the
    universe's names), when none of its entities is a universe name. Without the data an unrestricted class
    counts as traded, and so does a class whose series could not be read; when no class is reachable, every class
    counts as traded."""
    static = set(s.universe.static.entities) if s.universe.static is not None else None
    printed, names = reach if reach is not None else (None, None)
    out = []
    for n, c in s.instruments.items():
        if c.entities is not None and static is not None and not set(c.entities) & static:
            continue
        if printed is not None and names is not None and n in printed and not printed[n] & names:
            continue
        out.append(n)
    # no class reachable is a universe that matches no class (its own refusal), not a book that trades nothing
    return out or list(s.instruments)


def _costs_question(s: StrategySheet, reach=None) -> Question | None:
    """Open while a traded class (``traded_classes``) leaves ``cost_bp`` undeclared (an explicit 0 closes it), or,
    for a book with a short leg, while ``cash.short_borrow_bp`` is undeclared; each option is one ``COST_TIERS``
    row written to the undeclared fields of the open classes only."""
    open_classes = [n for n in traded_classes(s, reach) if "cost_bp" not in s.instruments[n].model_fields_set]
    none_declared = not any("cost_bp" in c.model_fields_set for c in s.instruments.values())
    cost_open = bool(open_classes)
    borrow_open = has_short_leg(s.portfolio) and not _declared(s, "cash", "short_borrow_bp")
    if not (cost_open or borrow_open):
        return None
    cost_paths = [f"instruments.{n}.cost_bp" for n in open_classes]
    asks = []
    if cost_open:
        asks.append(
            f"what does a trade cost, one way, in basis points of the traded value ({', '.join(open_classes)})"
        )
    if borrow_open:
        asks.append("what does borrowing a short position cost, in basis points a year of its value")
    why = []
    if cost_open:
        who = (
            "No class declares cost_bp"
            if none_declared
            else f"Class {open_classes[0]} can be traded and declares no cost_bp"
            if len(open_classes) == 1
            else f"Classes {', '.join(open_classes)} can be traded and declare no cost_bp"
        )
        why.append(
            f"{who}, so trades are booked free: returns are gross of costs and turnover is free, which flatters a "
            "strategy that trades often."
        )
        guessed = [n for n in open_classes if s.instruments[n].entities is None]
        if reach is None and len(s.instruments) > 1 and guessed:
            why.append(
                f"Class {guessed[0]} lists no entities and the data was not read, so it counts as traded: declare "
                "its entities (or validate with the data) when only a benchmark uses it."
                if len(guessed) == 1
                else f"Classes {', '.join(guessed)} list no entities and the data was not read, so they count as "
                "traded: declare their entities (or validate with the data) when only a benchmark uses them."
            )
    if borrow_open:
        why.append(
            "The book holds a short leg and cash.short_borrow_bp is not declared: shorts pay the default "
            f"{fmt_number(s.cash.short_borrow_bp)} bp a year, cheap for small or hard-to-borrow names."
        )
    options = []
    for cost, borrow, what in COST_TIERS:
        value: dict[str, Any] = dict.fromkeys(cost_paths, cost)
        said = [f"{fmt_number(cost)} bp a trade"] if cost_open else []
        if borrow_open:
            value["cash.short_borrow_bp"] = borrow
            said.append(f"{fmt_number(borrow)} bp a year to borrow")
        tail = []
        if cost == 0 and cost_open:
            tail.append("results stay gross of costs and the no_costs warning stays")
        if borrow == 0 and borrow_open:
            tail.append("borrowing is free (not warned)")
        tail = (": " + "; ".join(tail)) if tail else ""
        options.append(Option(value, f"{' and '.join(said)}: {what}{tail}"))
    default: dict[str, Any] = dict.fromkeys(cost_paths)
    said = []
    if cost_open and none_declared:
        said.append("no trading cost booked: returns gross of costs (disclosed no_costs)")
    elif cost_open:
        said.append(f"no trading cost booked on {', '.join(open_classes)}: its trades are gross of costs")
    if borrow_open:
        default["cash.short_borrow_bp"] = s.cash.short_borrow_bp
        said.append(f"shorts pay {fmt_number(s.cash.short_borrow_bp)} bp a year to borrow")
    question = "; and ".join(asks)
    return _question(
        "costs",
        {
            "first_path": (cost_paths or ["cash.short_borrow_bp"])[0],
            "costs_question": question[0].upper() + question[1:] + "?",
            "costs_why": " ".join(why),
            "costs_default": "; ".join(said),
        },
        options=options,
        default=default,
    )


def _family_question(s: StrategySheet) -> Question:
    from quant_lab.backtest.search import effective_family

    whole = effective_family(s) is None
    consequence = (
        "the whole ledger: every variant counts, unrelated ones included (disclosed family_defaulted)"
        if whole
        else f"the family is the sheet id {s.id}: only the variants with this id count, the whole ledger's count "
        "is printed beside it (disclosed family_defaulted); a renamed id is a new family"
    )
    return _question(
        "family",
        {
            "id": s.id,
            "whole_ledger": FAMILY_WHOLE_LEDGER,
            "default_family": FAMILY_WHOLE_LEDGER if whole else s.id,
            "default_family_consequence": consequence,
        },
    )


def _few_names(s: StrategySheet) -> bool:
    """One entity or a static universe below ``RELABEL_MEDIAN_MIN`` names: the pre-run case where the timing of
    the scores can go untested (the rule name is not a condition)."""
    return s.universe.static is not None and len(s.universe.static.entities) < RELABEL_MEDIAN_MIN


def _shift_plan(s: StrategySheet, info):
    """The time shift's nominal plan (no calendar read), ``None`` when the model or the schedule cannot be read."""
    if info is None:
        return None
    try:
        return time_shift_plan(s, nominal=True, info=info)
    except QuantLabError:
        return None


def _years(x: float) -> str:
    return f"{x:.1f} years"


def _shift_reach(plan) -> str:
    return (
        f"the time shift needs {_years(plan.years_needed)} of decisions for {plan.min_independent} independent "
        f"shifts (a gap of {plan.g_decisions} decisions); the period gives {_years(plan.years_available)}"
    )


SHIFT_REMEDIES = (
    "a longer period, a model with a shorter look-back, or a lower evaluation.nulls.time_shift.min_independent "
    "(disclosed time_shift_parameters_changed)"
)


NULLS_TIME_SHIFT_QUESTION = (
    "Should the run test its result against the time-shift null? Setting draws switches it on: it enumerates its "
    "offsets, whatever the number."
)


def _nulls_question(s: StrategySheet, info, plan) -> Question:
    main = main_null(s)
    why = NULL_PLAIN_TEXT[main]
    reads_text = info is not None and any(i in RANDOM_TEXT_INPUTS for i in info.inputs)
    if reads_text and s.evaluation.nulls.random_text != "off":
        why += " " + NULL_PLAIN_TEXT["random_text"]
    why += " " + null_compared_text(s.hypothesis.quantity if s.hypothesis is not None else None)
    why += (
        " Cost: about one replay of the run per draw (per offset for the time shift). A first run without draws, with --null-estimate, times one "
        "draw and reports the measured time."
    )
    if main == "time_shift":
        used = f" ({plan.offsets_used} here)" if plan is not None and plan.reachable else ""
        on = (
            f"switch the null on: the time shift enumerates its allowed offsets{used}, at most "
            f"evaluation.nulls.time_shift.max_offsets, whatever the number"
        )
        if plan is not None and not plan.reachable:
            on += (
                f"; here the main null cannot run (time_shift_unreachable: {_shift_reach(plan)}): use "
                f"{SHIFT_REMEDIES}, or {_relabel_patch(s)}"
            )
    else:
        on = f"{PROPOSED_NULL_DRAWS} random draws, the confirmatory minimum"
    if reads_text and s.evaluation.nulls.random_text != "off":
        on += f"; the random-text leg draws {s.evaluation.nulls.random_text_draws or PROPOSED_NULL_DRAWS}"
    options = [
        Option({"evaluation.nulls.draws": PROPOSED_NULL_DRAWS}, on),
        Option(
            {"evaluation.nulls.draws": None},
            "no null: the null leg is not_run and the decision rule's null p stays missing; refused by a "
            "confirmatory run",
        ),
    ]
    q = _question("nulls", {}, options=options, why=why)
    if main == "time_shift":  # no draws to choose: the number only switches the time shift on
        q = dataclasses.replace(q, question=NULLS_TIME_SHIFT_QUESTION)
    return q


def _timing_question(s: StrategySheet, plan) -> Question | None:
    """The timing question, ``None`` when no real choice (time shift, relabelling) remains (``time_shift_unreachable``
    names the remedies) or when the only one is a reachable time shift, which ``auto`` takes anyway. A lone
    relabelling is asked: ``auto`` would take the unreachable time shift."""
    n = len(s.universe.static.entities)
    options = []
    if plan is not None and plan.reachable:
        tight = (
            f"; tight: the data must hold {plan.lookback_sessions} sessions before the period start"
            if plan.tight
            else ""
        )
        options.append(
            Option(
                {"evaluation.nulls.kind": "time_shift"},
                f"the time shift: tests the timing and the selection of the scores ({plan.n_independent} "
                f"independent shifts, {plan.min_independent} needed{tight})",
            )
        )
    if n >= RELABEL_MIN_SCORED:
        options.append(
            Option(
                {"evaluation.nulls.kind": "relabel"},
                f"the relabelling: tests only which of the {n} names get which scores, not when the book is in "
                "the market (timing_not_tested when its exposure varies)",
            )
        )
    if plan is not None and not plan.reachable:
        auto = f"the time shift, which cannot run here (time_shift_unreachable: {_shift_reach(plan)})"
    else:
        auto = f"the time shift (below {RELABEL_MEDIAN_MIN} names)"
    if not options or (len(options) == 1 and options[0].value["evaluation.nulls.kind"] == "time_shift"):
        return None
    options.append(Option({"evaluation.nulls.kind": "auto"}, f"auto: {auto}"))
    return _question(
        "timing",
        {
            "names": "one name" if n == 1 else f"{n} names",
            "relabel_min": str(RELABEL_MEDIAN_MIN),
            "auto_consequence": f"auto: {auto}",
        },
        options=options,
    )


RELABEL_PATCH = (
    "set evaluation.nulls.kind: relabel (it runs from two names and tests which names get which scores, not their "
    "timing)"
)


def _relabel_patch(s: StrategySheet) -> str:
    """The relabelling remedy of an unreachable time shift: the patch when the universe can be relabelled (a
    members universe, or a static one of at least ``RELABEL_MIN_SCORED`` names), else a universe of more names."""
    st = s.universe.static
    if st is None or len(st.entities) >= RELABEL_MIN_SCORED:
        return RELABEL_PATCH
    return f"relabel a universe of at least {RELABEL_MEDIAN_MIN} names"


def _null_warnings(s: StrategySheet, plan) -> list[SheetProblem]:
    """The time shift's reach when it is the main null (before a run, nominal sessions per decision) and the
    null and search parameters at a non-default value."""
    out = []
    if plan is not None and main_null(s) == "time_shift":
        if not plan.reachable:
            out.append(
                _p(
                    "evaluation.nulls.time_shift",
                    "time_shift_unreachable",
                    f"{_shift_reach(plan)}: the main null cannot run (not_enough_data)",
                    f"use {SHIFT_REMEDIES}, or {_relabel_patch(s)}",
                )
            )
        elif plan.tight:
            out.append(
                _p(
                    "evaluation.nulls.time_shift",
                    "time_shift_tight",
                    f"{_shift_reach(plan)}: reachable only if the first decision is scored, which needs "
                    f"{plan.lookback_sessions} sessions of data before the period start",
                    f"hold the look-back before period.start, or use {SHIFT_REMEDIES}",
                )
            )
    for path, have, default, code in (
        (
            "evaluation.nulls.time_shift",
            s.evaluation.nulls.time_shift,
            TimeShiftSpec(),
            "time_shift_parameters_changed",
        ),
        ("evaluation.search", s.evaluation.search, SearchSpec(), "search_parameters_changed"),
    ):
        changed = [
            f"{k} {getattr(have, k)} (default {getattr(default, k)})"
            for k in type(have).model_fields
            if getattr(have, k) != getattr(default, k)
        ]
        if changed:
            out.append(_p(path, code, "non-default parameters, disclosed by the run: " + ", ".join(changed)))
    return out


def _exposure_warnings(s: StrategySheet) -> list[SheetProblem]:
    """The declared net exposure against the registered quantity's reference (the net leg's rule, before a run:
    the run judges the mean target net exposure, which can differ) and the low-beta proxy of a market-neutral
    book tested against a benchmark."""
    from quant_lab.backtest.evaluate import REFERENCE_EXPOSURE

    h = s.hypothesis
    if h is None:
        return []
    nl = s.evaluation.net_leg
    net = declared_net(s)
    threshold = float(nl.exposure_threshold)
    out = []
    ref = REFERENCE_EXPOSURE.get(h.quantity)
    if ref is not None and abs(net - ref) > threshold:
        if nl.against == "cash":
            what = (
                "nothing else (against: cash): the plain leg then measures the exposure's beta with any edge"
            )
        elif nl.against == "alpha":
            what = "the Dimson alpha on the benchmark"
        elif h.quantity == "active_return":
            what = "the benchmark scaled to the book's net exposure"
        else:
            what = "an equal-weight book of the universe held at the book's net exposure"
        out.append(
            _p(
                "evaluation.net_leg",
                "net_leg_will_judge",
                f"the declared net exposure {fmt_number(net)} is {fmt_number(abs(net - ref))} from the reference "
                f"exposure {fmt_number(ref)} of {h.quantity}, beyond evaluation.net_leg.exposure_threshold "
                f"{fmt_number(threshold)}: the net leg will judge the book against {what} (the run measures the "
                f"gap on the {'mean target' if nl.match == 'target_mean' else 'realised'} net exposure)",
                "nothing to fix: the rule applies; set evaluation.net_leg.against to choose the reference",
            )
        )
    if h.quantity in ("alpha", "active_return") and abs(net) <= threshold:
        out.append(
            _p(
                "hypothesis.benchmark",
                "benchmark_explains_little",
                f"the declared net exposure {fmt_number(net)} is within {fmt_number(threshold)} of 0 (a "
                f"market-neutral book): the benchmark likely explains little of its returns, so {h.quantity} "
                "says little more than the excess return; the run discloses the measured beta",
                "keep alpha if the scores may line up with the names' market exposure (alpha removes it, the excess "
                "return does not); else excess_return says as much",
            )
        )
    return out


# --- entry point --------------------------------------------------------------------------------------------


# --- what the data can conclude on ----------------------------------------------------------------------------

CAN_CONCLUDE_WARN_SHARPE = 1.0
"""Above this annual Sharpe ratio needed, ``hard_to_conclude`` asks whether a longer period exists [OURS: few
strategies show more]."""

NO_LEDGER_NOTE = "no ledger read: counted as one try"
RAW_TRIES_NOTE = (
    "each variant tried counts as a whole try here, while the run counts similar variants as fewer tries, so the "
    "run's own figures may differ a little"
)
LEDGER_UNREAD_NOTE = "the ledger could not be read ({code}): counted as one try"

CAN_CONCLUDE_TEXT: dict[str, str] = {
    "period": "With a period of {{ years | num }} {{ year_word }} and {{ tries | num }} {{ try_word }} counted",
    "period.under_year": "With a period under a year and {{ tries | num }} {{ try_word }} counted",
    "return": ", a result will have to clear a Sharpe ratio of about {{ bar_needed | num }} to be told apart from luck, and a true Sharpe ratio is caught most of the time only from about {{ sharpe_needed | num }} (a Sharpe ratio is the gain a year divided by how much the returns move in a year).",
    "return.less": ", a shortfall will have to reach a Sharpe ratio below zero by more than about {{ bar_needed | num }} to be told apart from luck, and a true shortfall is caught most of the time only from about {{ sharpe_needed | num }} below zero (a Sharpe ratio is the gain a year divided by how much the returns move in a year).",
    "return.two_sided": ", a result will have to be further than about {{ bar_needed | num }} from zero, either way, to be told apart from luck, and a true effect is caught most of the time only from about {{ sharpe_needed | num }} either way (a Sharpe ratio is the gain a year divided by how much the returns move in a year).",
    "return.no_hypothesis": ", once a hypothesis is declared (a run without one cannot conclude), a result will have to clear a Sharpe ratio of about {{ bar_needed | num }} to be told apart from luck, and a true Sharpe ratio is caught most of the time only from about {{ sharpe_needed | num }} (a Sharpe ratio is the gain a year divided by how much the returns move in a year).",
    "signal_link": ", the test is on a rank correlation between the scores and the next returns, not on a gain "
                   "a year: no Sharpe ratio can be stated before the run.",
    "hard": ", a true Sharpe ratio is caught most of the time only from about {{ sharpe_needed | num }}, and few strategies show that much.",
    "hard.less": ", a true shortfall is caught most of the time only from a Sharpe ratio of about {{ sharpe_needed | num }} below zero, and few strategies show that much.",
    "hard.two_sided": ", a true effect is caught most of the time only from a Sharpe ratio of about {{ sharpe_needed | num }} either way, and few strategies show that much.",
    "hard.fix": "is a longer period available? An earlier period.start lowers the Sharpe ratio needed",
    "unreadable": "the search ledger could not be read ({{ code }}): the run's own count will be used, and this "
                  "figure counts one try, so it may be too hopeful",
    "unreadable.fix": "repair or move the ledger, or pass --ledger off to validate without it",
}  # fmt: skip
"""The words of ``can_conclude`` and of ``hard_to_conclude``; every number is a placeholder on a field."""


def _tries(sheet: StrategySheet, ledger) -> tuple[int, str, bool, str | None]:
    """(tries, tries_source, recorded, note) from the ledger (see ``CanConclude``)."""
    if ledger is None or ledger is False:
        return 1, "no_ledger", False, NO_LEDGER_NOTE
    try:
        entries = SearchLedger(ledger).entries()
    except (
        QuantLabError,
        OSError,
        UnicodeDecodeError,
    ) as e:  # a ledger that cannot be read is said, never a crash
        code = f"[{e.code}]" if isinstance(e, QuantLabError) else type(e).__name__
        return 1, "ledger_unreadable", False, LEDGER_UNREAD_NOTE.format(code=code)
    vh = variant_hash(keyed_sheet(sheet, entries))
    variants = search_counts(entries, sheet).family_variants
    recorded = search_counts([e for e in entries if e.variant_hash == vh], sheet).family_runs > 0
    tries = variants if recorded else variants + 1
    return tries, "ledger", recorded, RAW_TRIES_NOTE if tries > 1 else None


def can_conclude_after(sheet: StrategySheet, tries: int, recorded: bool) -> CanConclude | None:
    """``can_conclude`` on a count of tries the caller holds: the recap counts them on the data and the model code
    too, as the run will, while ``validate_sheet`` compares the sheet alone."""
    return _can_conclude(sheet, None, (tries, "ledger", recorded, RAW_TRIES_NOTE if tries > 1 else None))[0]


def _can_conclude(
    sheet: StrategySheet, ledger, counted=None
) -> tuple[CanConclude | None, list[SheetProblem]]:
    """``can_conclude`` and its ``hard_to_conclude`` warning (None when the period has no session); ``counted``
    replaces ``_tries``."""
    from quant_lab.backtest.evaluate import DECISION_LEVEL
    from quant_lab.stats.multiple import sidak_level

    try:
        n = len(
            TradingCalendar(sheet.schedule.calendar).sessions_in_range(sheet.period.start, sheet.period.end)
        )
    except QuantLabError:
        return None, []
    if n == 0:
        return None, []
    years = n / PERIODS_PER_YEAR
    tries, source, recorded, note = _tries(sheet, ledger) if counted is None else counted
    h = sheet.hypothesis
    link = h is not None and h.quantity == "signal_link"
    direction = "greater" if h is None else h.direction
    variant = ".no_hypothesis" if h is None else "" if direction == "greater" else f".{direction}"
    nu = ewc_nu(n)  # the run's EWC degrees of freedom on these sessions
    needed = None if link else sharpe_needed(years, tries, direction, nu=nu)
    bar = None if link else bar_needed(years, tries, direction, nu=nu)
    shown = fill("{{ years | num }}", {"years": years})  # the word follows the number shown
    one_year = shown in ("1", "1.0")
    words = {"years": years, "tries": tries, "sharpe_needed": needed, "bar_needed": bar,
             "year_word": "year" if one_year else "years", "try_word": "try" if tries == 1 else "tries"}  # fmt: skip
    period = fill(CAN_CONCLUDE_TEXT["period" if years >= 1.0 else "period.under_year"], words)
    text = period + fill(CAN_CONCLUDE_TEXT["signal_link" if link else "return" + variant], words)
    cc = CanConclude(years, tries, source, recorded, DECISION_LEVEL, sidak_level(DECISION_LEVEL, float(tries)),
                     needed, bar, text, note)  # fmt: skip
    warn = []
    if needed is not None and needed > CAN_CONCLUDE_WARN_SHARPE:
        hard = "hard" + (variant if variant in (".less", ".two_sided") else "")
        msg = period[0].lower() + period[1:] + fill(CAN_CONCLUDE_TEXT[hard], words)
        warn.append(_p("period.start", "hard_to_conclude", msg.rstrip("."), CAN_CONCLUDE_TEXT["hard.fix"]))
    if source == "ledger_unreadable":
        code = note[note.index("(") + 1 : note.index(")")] if note and "(" in note else "unknown"
        warn.append(_p("family", "ledger_unreadable", fill(CAN_CONCLUDE_TEXT["unreadable"], {"code": code}),
                       CAN_CONCLUDE_TEXT["unreadable.fix"]))  # fmt: skip
    return cc, warn


def _key(p: SheetProblem) -> tuple:
    return (p.path, p.code, p.message)


def _scrub(e: Exception) -> str:
    return f"[{e.code}]" if isinstance(e, QuantLabError) else type(e).__name__


def validate_sheet(
    source: Path | str | Mapping | StrategySheet,
    *,
    catalog=None,
    base_dir: Path | str | None = None,
    confirmatory: bool = False,
    ledger: str | Path | Literal[False] | None = None,
) -> Validation:
    """Every error, warning and open question of a sheet given as a YAML path, a raw mapping or a parsed
    ``StrategySheet``. ``catalog`` (else one built from the sheet's sources against ``base_dir``, by default
    the sheet file's folder) enables the data checks; ``confirmatory`` adds what a confirmatory run
    requires. ``ledger`` (a search ledger directory; None or False reads none and counts one try) gives the
    tries of ``can_conclude``. Never raises on a bad sheet: its problems are the errors."""
    errors: list[SheetProblem] = []
    warnings: list[SheetProblem] = []
    if isinstance(source, StrategySheet):
        sheet = source
    else:
        if isinstance(source, str | Path):
            if base_dir is None:
                base_dir = Path(source).parent
            try:
                raw = load_sheet_raw(source)
            except SheetError as e:
                raw, errors = None, list(e.problems)
        else:
            raw = source
        sheet = None
        if raw is not None:
            sheet, problems = collect_sheet(raw, env="collect")
            errors += problems
    if sheet is None:
        warnings.append(
            _p("sources", "catalog_not_checked", "the sheet has errors: the data was not checked")
        )
        return _done(errors, warnings, [], False, confirmatory, {"cash_rate": CASH_RATE_NOT_READ})

    info = _model_info(sheet, errors)
    reads_text = None if info is None else any(i in RANDOM_TEXT_INPUTS for i in info.inputs)
    errors += _text_source_checks(sheet)
    warnings += _sheet_warnings(sheet, reads_text, confirmatory)
    warnings += _null_warnings(sheet, _shift_plan(sheet, info))
    warnings += _exposure_warnings(sheet)
    warnings += _same_close_warnings(sheet)
    if confirmatory:
        errors += _confirmatory_errors(sheet, reads_text)
    built = _build_errors(sheet)
    errors += built
    if any(p.code == "unknown_calendar" for p in built):  # the data checks and questions read the calendar
        warnings.append(
            _p("sources", "catalog_not_checked", "the calendar is unknown: the data was not checked")
        )
        return _done(errors, warnings, [], False, confirmatory, {"cash_rate": _cash_rate_unread(sheet)})
    can_conclude, hard = _can_conclude(sheet, ledger)
    warnings += hard

    checked = False
    benchmark_q = None
    reach = None
    said = {"cash_rate": _cash_rate_unread(sheet)}
    unchecked: list[SheetProblem] = []
    if catalog is None and base_dir is not None:
        try:
            catalog = build_sheet_catalog(sheet, base_dir)
        except Exception as e:  # noqa: BLE001 - a source that cannot be built is a warning, never a crash
            unchecked.append(
                _p(
                    "sources",
                    "catalog_not_checked",
                    f"the sources cannot be built: {_scrub(e)}",
                    "check each source's kind and config (paths are relative to the sheet)",
                )
            )
    elif catalog is None:
        warnings.append(
            _p(
                "sources",
                "catalog_not_checked",
                "no catalog or base directory given: the data was not checked",
                "pass the sheet's path, base_dir or a catalog",
            )
        )
    if catalog is not None:
        try:
            data = _Data(catalog, sheet.period.as_of)
            found, printed = _series_problems(sheet, data)
            errors += found
            if not found:  # the run's own checks, on data whose series exist
                errors += _input_errors(sheet, catalog)
            errors += _exits_errors(sheet, catalog, prices_ok=not errors)
            absent = _benchmark_absent(sheet, printed)
            if absent is not None:
                path, b, candidates = absent
                benchmark_q = _benchmark_question(sheet, path, b, candidates)
                if confirmatory:
                    errors.append(
                        _p(
                            f"{path}.entity",
                            "benchmark_absent",
                            f"{b.entity!r} has no {b.instrument} price known at period.as_of",
                            "pick an entity of the class with prices (see the benchmark question)",
                        )
                    )
            warnings += _turnover_warnings(sheet, data, printed)
            warnings += _exits_warnings(sheet, catalog, printed)
            warnings += _own_close_warnings(sheet, data, printed)
            reach = (printed, _universe_names(sheet, data))
            if sheet.cash.rate is not None and not any(p.path.startswith("cash.rate") for p in found):
                warnings += cash_rate_warnings(sheet, cash_rate_series(sheet, catalog))
                said["cash_rate"] = mean_cash_rate_text(sheet, catalog)
            elif sheet.cash.rate is not None:
                said["cash_rate"] = CASH_RATE_HAS_ERRORS

            if "orders_cannot_fill" not in {e.code for e in errors}:  # the refusal already names the fix
                warnings += _fills_wait_warnings(sheet, data, printed)
            checked = True
        except Exception as e:  # noqa: BLE001 - a source that fails on read is a warning, never a crash
            unchecked.append(_p("sources", "catalog_not_checked", f"the data cannot be read: {_scrub(e)}"))
    # a confirmatory run needs its data checked: sources that cannot be built or read are an error there
    (errors if confirmatory else warnings).extend(unchecked)
    questions = _questions(sheet, info, benchmark_q, reach if checked else None)
    return _done(errors, warnings, questions, checked, confirmatory, said, can_conclude)


def _cash_rate_unread(s: StrategySheet) -> str:
    return CASH_RATE_NONE if s.cash.rate is None else CASH_RATE_NOT_READ


def _done(errors, warnings, questions, checked, confirmatory, said, can_conclude=None) -> Validation:
    return Validation(
        tuple(sorted(set(errors), key=_key)),
        tuple(sorted(set(warnings), key=_key)),
        tuple(questions),
        checked,
        confirmatory,
        dict(said),
        can_conclude,
    )
