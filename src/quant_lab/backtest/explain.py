"""A deterministic plain-language restatement of a strategy sheet, and the published JSON schemas.

``explain_sheet(sheet)`` reads only the frozen ``StrategySheet`` (no catalog, no file, no network): the same
object the engine runs, so what it says is what the engine does. Given a ``catalog``, it also reads the cash rate
known at ``period.as_of`` and states the period's mean annual rate (without one it says "not read"); nothing
else changes. A client (the MCP) shows it to the user for
approval before a run. The sentences come in ``BLOCKS`` order; every field of the canonical sheet is stated
except ``EXPLAIN_SILENT`` (a test changes each other field and checks that the text changes). A field the sheet
leaves at its default is said, marked "(default)", and listed in ``defaults_applied`` by its dotted path;
``costs`` is listed when no instrument class declares a cost. Numbers use ``EXPLAIN_FORMAT`` and never show a
rounded value; dates and instants are ISO (instants in UTC with ``Z``).

``strategy_schemas()`` gives the JSON schemas of the strategy sheet (descriptions and examples), the
exploratory result and the journal line, each with its name as ``$id``.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Any

from pydantic import BaseModel, ValidationError

from quant_lab.backtest.costs import COST_MULTIPLES
from quant_lab.backtest.models.rule import RuleParams
from quant_lab.backtest.nulls import (
    NULL_PLAIN_TEXT,
    RANDOM_TEXT_INPUTS,
    TIME_SHIFT_EXTRA_PERIODS,
    time_shift_plan,
)
from quant_lab.backtest.portfolio import effective_net, has_short_leg
from quant_lab.backtest.rules import describe, parse_rule
from quant_lab.backtest.search import effective_family
from quant_lab.backtest.sheet import (
    EW_EXPOSURE_MAX,
    STRATEGY_SCHEMA,
    EncoderFreeBaseline,
    StrategySheet,
    effective_useful_gain,
)

__all__ = [
    "BLOCKS",
    "EXPLAIN_FORMAT",
    "EXPLAIN_SILENT",
    "EXPLORATORY_SENTENCE",
    "HYPOTHESIS_TEMPLATES",
    "RELABEL_MEDIAN_MIN",
    "Explanation",
    "Section",
    "explain_sheet",
    "fmt_number",
    "rule_sentences",
    "strategy_schemas",
]

BLOCKS = (
    "header",
    "period",
    "universe",
    "schedule",
    "signal",
    "portfolio",
    "execution",
    "cash and costs",
    "hypothesis",
    "evaluation",
)
"""The sections, in order. Sources and instrument classes are stated in ``universe`` (what can be held and
where its data comes from); costs in ``cash and costs``."""

EXPLAIN_FORMAT = "{:g}"
"""Numbers are written with this format; when it would round the value, the shortest exact form is written
instead (``repr``), so a threshold is never shown other than it is [OURS]."""

EXPLAIN_SILENT = ("schema", "sources.*.kind")
"""The canonical fields ``explain`` does not state, by design: the schema id (one value in v1) and a source's
connector kind (its connector ``name`` is stated). Patterns over dotted paths (``fnmatch``)."""

EXPLORATORY_SENTENCE = (
    "Every run of this version is exploratory: its conclusion is to be confirmed once on a period kept aside."
)

RELABEL_MEDIAN_MIN = 10
"""``nulls.kind: auto`` relabels when the median universe has at least this many names, else shifts in time
(the median is [OURS]; the specification says universes under 10 entities). Stated by ``explain``; the null legs apply the same rule."""

HYPOTHESIS_TEMPLATES = {
    "excess_return": "Judged on whether its return above cash is {cmp} {threshold} a session.",
    "alpha": "Judged on whether its return above cash, after removing its exposure to {benchmark} (same-day and "
    "one-day-lagged), is {cmp} {threshold}.",
    "active_return": "Judged on whether it {beats} {benchmark} by {by} {threshold} a session.",
    "signal_link": "Judged on whether its scores rank the next period's returns: a mean rank correlation {cmp} "
    "{threshold}.",
    "signal_link_one_entity": "Judged on whether its score predicts the next period's return (a slope corrected "
    "for the score's persistence) {cmp} {threshold}.",
    "none": "No hypothesis: every quantity is reported as an indication, not a test.",
}
"""The hypothesis sentence per quantity (``signal_link_one_entity`` for a static universe of one entity)."""

_CMP = {"greater": "greater than", "less": "less than", "two_sided": "different from"}
_ACTIVE = {
    "greater": ("beats", "more than"),
    "less": ("beats", "less than"),
    "two_sided": ("differs from", "an amount other than"),
}
_WEEKDAY = {"mon": "Monday", "tue": "Tuesday", "wed": "Wednesday", "thu": "Thursday", "fri": "Friday"}


@dataclass(frozen=True)
class Section:
    """One block of the restatement and its sentences."""

    block: str
    sentences: tuple[str, ...]

    def to_dict(self) -> dict:
        return {"block": self.block, "sentences": list(self.sentences)}


@dataclass(frozen=True)
class Explanation:
    """``text`` (the sections joined), the ``sections``, the dotted paths of the ``defaults_applied`` (and
    ``costs``) and the ``hypothesis_sentence``."""

    text: str
    sections: tuple[Section, ...]
    defaults_applied: tuple[str, ...]
    hypothesis_sentence: str

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "sections": [s.to_dict() for s in self.sections],
            "defaults_applied": list(self.defaults_applied),
            "hypothesis_sentence": self.hypothesis_sentence,
        }


# --- formatting ----------------------------------------------------------------------------------------------


def fmt_number(x: float) -> str:
    """``EXPLAIN_FORMAT``, or the exact shortest form when the format would round."""
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, int):
        return str(x)
    s = EXPLAIN_FORMAT.format(x)
    return s if float(s) == x else repr(float(x))


def _bp(x: float) -> str:
    return f"{fmt_number(x)} bp"


def _instant(t: datetime) -> str:
    return t.isoformat().replace("+00:00", "Z")


def _value(v: Any) -> str:
    """A parameter value, keys sorted: the same sheet always reads the same. Strings are quoted, so the
    string "1" never reads as the number 1."""
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if v is None:
        return "none"
    if isinstance(v, bool | int | float):
        return fmt_number(v)
    if isinstance(v, date | datetime):
        return _instant(v) if isinstance(v, datetime) else v.isoformat()
    if isinstance(v, Mapping):
        return "{" + ", ".join(f"{k}: {_value(v[k])}" for k in sorted(v)) + "}"
    if isinstance(v, list | tuple):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    return str(v)


def _params(p: Mapping[str, Any]) -> str:
    return ", ".join(f"{k} {_value(p[k])}" for k in sorted(p))


def _names(xs) -> str:
    return ", ".join(xs)


class _Defaults:
    """Marks the fields a sheet leaves at their default and records their paths."""

    def __init__(self) -> None:
        self.paths: list[str] = []

    def __call__(self, model: BaseModel, field: str, path: str) -> str:
        if field in model.model_fields_set:
            return ""
        self.paths.append(path)
        return " (default)"

    def note(self, model: BaseModel, field: str, path: str) -> str:
        """Record the default without a marker: for sentences that already say "no ... declared"."""
        self(model, field, path)
        return ""


def _bench(b) -> str:
    return f"{b.entity} in class {b.instrument}"


def _one_entity(s: StrategySheet) -> bool:
    return s.universe.static is not None and len(s.universe.static.entities) == 1


def declared_net(s: StrategySheet) -> float:
    """The declared net exposure: ``evaluate.declared_exposure`` (``portfolio.effective_net``, the net the
    constructor builds with both legs filled), the one source the run reads too."""
    return effective_net(s.portfolio)


def net_leg_judges(s: StrategySheet) -> bool:
    """Whether the net leg is expected to judge the book (on the declared net exposure): a quantity with a
    reference exposure, a gap beyond ``net_leg.exposure_threshold`` and ``against`` not ``cash``. The run measures
    the gap on ``net_leg.match``'s exposure, which can differ, and falls back on the plain leg when the matched book
    would sit below ``cash_below`` (or degrades beyond ``EW_EXPOSURE_MAX``): stated once, in the net-leg sentence."""
    from quant_lab.backtest.evaluate import REFERENCE_EXPOSURE

    h, nl = s.hypothesis, s.evaluation.net_leg
    ref = None if h is None else REFERENCE_EXPOSURE.get(h.quantity)
    return (
        ref is not None and nl.against != "cash" and abs(declared_net(s) - ref) > float(nl.exposure_threshold)
    )


def plain_leg_full_n_declared(s: StrategySheet) -> bool:
    """On the declared net exposure: a quantity with a reference exposure, a gap beyond ``evaluate.FULL_N_GAP`` and
    a net leg that does not judge (``against: cash`` or a raised threshold): the plain leg is corrected over the
    family's full variant count."""
    from quant_lab.backtest.evaluate import FULL_N_GAP, REFERENCE_EXPOSURE

    h = s.hypothesis
    ref = None if h is None else REFERENCE_EXPOSURE.get(h.quantity)
    return ref is not None and not net_leg_judges(s) and abs(declared_net(s) - ref) > FULL_N_GAP


def main_null(s: StrategySheet) -> str:
    """The main null before a run: the declared kind, else ``auto``'s rule on a static universe's size (the time
    shift below ``RELABEL_MEDIAN_MIN`` names); a members universe, whose size is known only after the run, is taken
    as relabelled [OURS]."""
    kind = s.evaluation.nulls.kind
    if kind != "auto":
        return kind
    st = s.universe.static
    return "time_shift" if st is not None and len(st.entities) < RELABEL_MEDIAN_MIN else "relabel"


def _model_info(s: StrategySheet):
    """The sheet's model ``ModelInfo`` for a registered model, read from the registry alone (no installed
    metadata, no plugin); ``None`` for a plugin model or bad params, whose time-shift numbers ``explain`` leaves to
    ``validate``."""
    from quant_lab.backtest.models.base import builtin_model_info

    m = s.signal.model
    return builtin_model_info(m.name, m.version, m.params)


REFERENCE_WORDS = {0.0: "cash", 1.0: "the benchmark"}


# --- blocks ------------------------------------------------------------------------------------------------


def _header(s: StrategySheet, d: _Defaults) -> list[str]:
    out = [f"Strategy {s.id}" + (f" ({s.label})." if s.label else "."), f"Question: {s.question}"]
    if s.family is None and effective_family(s) is not None:
        out.append(
            "No family declared"
            + d.note(s, "family", "family")
            + f": the multiple-testing correction counts the variants of the sheet id {s.id}, and the whole "
            "search ledger's count is printed beside it."
        )
    elif s.family is None:
        out.append(
            "No family declared"
            + d.note(s, "family", "family")
            + ": the multiple-testing correction counts every "
            "variant in the search ledger."
        )
    elif effective_family(s) is None:
        out.append(
            f"Family {s.family} (the whole ledger): the multiple-testing correction counts every variant in the "
            "search ledger."
        )
    else:
        out.append(
            f"Family {s.family}: the multiple-testing correction counts the variants of this family (the whole "
            "ledger's count is shown beside it)."
        )
    out.append(f"Seed {s.seed}" + d(s, "seed", "seed") + ": every random draw of the run derives from it.")
    return out


def _period(s: StrategySheet, d: _Defaults) -> list[str]:
    p = s.period
    return [
        f"Decisions from {p.start.isoformat()} to {p.end.isoformat()}.",
        (
            f"Data as known at {_instant(p.as_of)}: nothing that became known later is read, and booking runs on "
            "to that instant."
        ),
    ]


def _class(name: str, c, d: _Defaults) -> list[str]:
    at = f"instruments.{name}"
    src = f"in {c.currency}, from source {c.source}"
    if c.kind == "price":
        out = [
            f"Class {name}: raw closes from series {c.close} {src}; a growth is the total return over the segment."
        ]
        if c.dividends is None:
            out.append(f"Class {name} has no dividend series" + d.note(c, "dividends", f"{at}.dividends") +
                       ": dividends are not counted.")  # fmt: skip
        else:
            out.append(f"Class {name} counts the dividends of series {c.dividends}.")
        if c.splits is None:
            out.append(f"Class {name} has no split series" + d.note(c, "splits", f"{at}.splits") +
                       ": no split is applied, so a split reads as a price move.")  # fmt: skip
        else:
            out.append(f"Class {name} applies the splits of series {c.splits}.")
        basis = (
            "a dividend is scaled by the splits between the mark and its ex-date"
            if c.dividend_basis == "post_split"
            else "a dividend is taken as written, never scaled by splits"
        )
        out.append(
            f"Class {name} dividend basis {c.dividend_basis}"
            + d(c, "dividend_basis", f"{at}.dividend_basis")
            + f": {basis}."
        )
    elif c.kind == "index":
        out = [
            f"Class {name}: index levels from series {c.level} {src}; a growth is the ratio of two levels."
        ]
    else:
        out = [
            f"Class {name}: producer returns from series {c.returns} {src}; a growth is 1 plus the return."
        ]
    if c.entities is None:
        out.append(
            f"Class {name} admits every entity of its series" + d(c, "entities", f"{at}.entities") + "."
        )
    else:
        out.append(f"Class {name} admits only {_names(c.entities)}.")
    out.append(
        f"A class {name} series where one update rewrites at least {c.rebase_min_sessions} past sessions"
        + d(c, "rebase_min_sessions", f"{at}.rebase_min_sessions")
        + f" by a common factor (within {fmt_number(c.rebase_tolerance)}"
        + d(c, "rebase_tolerance", f"{at}.rebase_tolerance")
        + ") is refused as re-based."
    )
    own = getattr(c, "prices_stop_share", None)
    if own is not None:  # the default (the universe's share) is stated with the delisting rule
        what = "never refuses the run" if own == "off" else f"refuses the run at a share of {fmt_number(own)}"
        out.append(
            f"A class {name} price stop {what}"
            + d(c, "prices_stop_share", f"{at}.prices_stop_share")
            + " (its own share, not the universe's)."
        )
    if getattr(c, "resume_beyond_bound", "new_instrument") == "reverse":  # the default is stated with reuse
        out.append(
            f"A class {name} name that prints again after the reuse bound resumes its old life: the delisting"
            + d(c, "resume_beyond_bound", f"{at}.resume_beyond_bound")
            + " is reversed, as for a suspension."
        )
    rows = "refused" if c.non_session_rows == "refuse" else "dropped and disclosed"
    out.append(
        f"A class {name} close, level or return on a day that is not a session is {rows}"
        + d(c, "non_session_rows", f"{at}.non_session_rows")
        + "; a dividend or split on such a day takes effect at the next session."
    )
    return out


def _universe(s: StrategySheet, d: _Defaults) -> list[str]:
    out = [f"Source {k}: connector {s.sources[k].name}." for k in sorted(s.sources)]
    for name in sorted(s.instruments):
        out += _class(name, s.instruments[name], d)
    u = s.universe
    if u.static is not None:
        st = u.static
        if st.selected_at is None:
            sel = (
                ", with no selection date"
                + d.note(st, "selected_at", "universe.static.selected_at")
                + ": it may hold only today's survivors, and the run discloses survivorship_static"
            )
        else:
            sel = f", selected at {_instant(st.selected_at)}"
        out.append(f"Universe: the fixed list {_names(st.entities)}{sel}.")
    else:
        m = u.members
        out.append(
            f"Universe: the point-in-time members in series {m.series_id} of source {m.source}, as known at "
            "each decision."
        )
    out.append("A decision holds only names with a price known by then.")
    out.append(
        f"A decision with fewer than {u.min_size} names" + d(u, "min_size", "universe.min_size") +
        " is skipped and the holdings are kept."
    )  # fmt: skip
    dl = u.delisting
    r = dl.delisting_return
    dd = "" if "delisting" in u.model_fields_set else d(u, "delisting", "universe.delisting")
    out.append(
        f"A name whose prices stop for {dl.stale_sessions} sessions"
        + (dd or d(dl, "stale_sessions", "universe.delisting.stale_sessions"))
        + f" is closed at its last price with a return of {fmt_number(r.long)} on a long position and "
        f"{fmt_number(r.short)} on a short one"
        + (dd or d(dl, "delisting_return", "universe.delisting.delisting_return"))
        + f"; prices that resume within {dl.reuse_after_sessions} sessions book the reversal."
    )
    if dl.exits is not None:
        x, tr = dl.exits, dl.exits.takeover_return
        out.append(
            f"The table of exits in source {x.source} says why each share left: a takeover or a failure books its "
            "measured return when that return starts from the last price, whatever the side; another takeover books "
            f"{fmt_number(tr.long)} on a long and {fmt_number(tr.short)} on a short"
            + d(x, "takeover_return", "universe.delisting.exits.takeover_return")
            + "; a move to another market books nothing; the rest keeps the return above. A row counts within "
            f"{x.match_sessions} sessions of the last price"
            + d(x, "match_sessions", "universe.delisting.exits.match_sessions")
            + ". Prices that stop without such a row while a later price or row shows that the share had not left "
            + ("refuse the run" if x.unexplained_stops == "refuse" else "book the return above and are named")
            + d(x, "unexplained_stops", "universe.delisting.exits.unexplained_stops")
            + ". The point-in-time view does not serve the table to the model."
        )
    if dl.prices_stop_share is None:
        stop = "prices that stop on one close for many names of a class are booked as delistings"
    else:
        stop = (
            f"a window of {dl.stale_sessions + 1} closes in which a share of at least "
            f"{fmt_number(dl.prices_stop_share)} of a class's live names goes stale refuses the run as a price "
            "file that stops"
        )
    out.append(
        stop[0].upper() + stop[1:]
        + (dd or d(dl, "prices_stop_share", "universe.delisting.prices_stop_share"))
        + ", and so do names printing too sparsely for the stale rule (sparse prints)"
        + f"; a name that prints again after {dl.reuse_after_sessions} sessions without a price"
        + (dd or d(dl, "reuse_after_sessions", "universe.delisting.reuse_after_sessions"))
        + " is a new instrument (its id was reused)."
    )  # fmt: skip
    fields = type(dl).model_fields
    if dl.implausible_growth != fields["implausible_growth"].default:  # the defaults are stated in the docs
        out.append(
            f"A booked growth beyond x{fmt_number(dl.implausible_growth)} with no split is disclosed"
            + d(dl, "implausible_growth", "universe.delisting.implausible_growth")
            + "."
        )
    if dl.names_stopped_together != fields["names_stopped_together"].default:
        out.append(
            f"{dl.names_stopped_together} names of a class stopping with one last price are disclosed"
            + d(dl, "names_stopped_together", "universe.delisting.names_stopped_together")
            + "."
        )
    if dl.sparse_share != fields["sparse_share"].default:
        out.append(
            f"Without a price-stop share, a share of {fmt_number(dl.sparse_share)} of sparse names refuses the run"
            + d(dl, "sparse_share", "universe.delisting.sparse_share")
            + "."
        )
    return out


def _schedule(s: StrategySheet, d: _Defaults) -> list[str]:
    sc = s.schedule
    roll = d(sc, "roll", "schedule.roll")
    if sc.daily:
        when = "at every session"
        rolls = f"Roll {sc.roll}{roll} is read by weekly schedules only."
    elif sc.weekly is not None:
        day = _WEEKDAY[sc.weekly]
        when = f"every {day}"
        rolls = f"A {day} that is not a session rolls to the {sc.roll} session{roll}."
    else:
        when = f"on the {sc.monthly} session of each month"
        rolls = f"Roll {sc.roll}{roll} is read by weekly schedules only."
    return [
        f"Decisions {when}, on the {sc.calendar} calendar" + d(sc, "calendar", "schedule.calendar") +
        _decision_time(s, d) + ".",
        rolls,
        "Each decision sees only what was known at its instant.",
    ]  # fmt: skip


def _close_words(s: StrategySheet) -> str:
    """`` (16:30 London on a regular day)``: the calendar's regular close over the period; empty for a calendar
    that is not known."""
    from quant_lab.backtest.schedule import calendar_place, regular_close
    from quant_lab.errors import QuantLabError

    try:
        close = regular_close(s.schedule.calendar, s.period.start, s.period.end)
        place = calendar_place(s.schedule.calendar)
    except QuantLabError:
        return ""
    if close == time(0, 0):  # a close at midnight ends the session day (24/7)
        return f" (the end of the session day, 00:00 {place})"
    return f" ({close.strftime('%H:%M')} {place} on a regular day)"


def _before_close(s: StrategySheet) -> bool:
    """Whether the explicit decision time is before the calendar's regular close (on a regular day)."""
    from quant_lab.backtest.schedule import regular_close

    try:
        close = regular_close(s.schedule.calendar, s.period.start, s.period.end)
    except Exception:  # noqa: BLE001 - an unknown calendar is refused elsewhere; no clause then
        return False
    hh, mm = (int(x) for x in s.schedule.time.split(":"))
    return (hh, mm) < (close.hour, close.minute)


def _decision_time(s: StrategySheet, d: _Defaults) -> str:
    sc = s.schedule
    if sc.time != "close":
        same = (
            "; its orders fill at the same session's close (prices are usable up to the close)"
            if s.execution.availability.cutoff_local == "close" and _before_close(s)
            else ""
        )
        return f", at {sc.time} local time" + d(sc, "time", "schedule.time") + same
    if sc.close_margin:
        margin = f" plus {sc.close_margin} minutes" + d(sc, "close_margin", "schedule.close_margin")
    else:
        margin = d.note(sc, "close_margin", "schedule.close_margin")
    return (
        ", at each session's close" + d(sc, "time", "schedule.time") + _close_words(s) + margin
        + "; an early close decides at its own close"
    )  # fmt: skip


def _sentence(start: str, node) -> str:
    return f"{start} {describe(node)}."


def rule_sentences(s: StrategySheet) -> tuple[str, ...]:
    """What a sheet of the ``rule`` model buys and sells, and how long it holds, from its formulas alone: when it
    buys, when it sells, when it leaves, how long a position lasts; or the score of each name. Empty for another
    model, or for params the model refuses."""
    m = s.signal.model
    if (m.name, m.version) != ("rule", "1"):
        return ()
    try:
        p = RuleParams.model_validate(m.params)
    except ValidationError:
        return ()
    if p.score is not None:
        return (
            _sentence("Each name's score is", parse_rule(p.score)),
            "A name whose score cannot be computed at a decision gets no position.",
        )
    out = []
    if p.long_when is not None:
        out.append(_sentence("Buy when", parse_rule(p.long_when)))
    if p.short_when is not None:
        short = has_short_leg(s.portfolio)
        out.append(_sentence("Sell short when" if short else "Go to cash when", parse_rule(p.short_when)))
    if p.exit_when is not None:
        sides = (
            "neither the buy nor the sell condition is true"
            if p.long_when is not None and p.short_when is not None
            else f"the {'buy' if p.long_when is not None else 'sell'} condition is not true"
        )
        out.append(_sentence(f"On a day when {sides}, leave the position when", parse_rule(p.exit_when)))
    if p.hold == "none":
        out.append(
            "Hold a position only while its condition is true at the decision. A day when neither side is true and "
            "one cannot be computed gives no position."
            if p.long_when is not None and p.short_when is not None
            else "Hold a position only while its condition is true at the decision. A day when it cannot be computed "
            "gives no position."
        )
        return tuple(out)
    ends = (
        "until then, or until the opposite signal" if p.exit_when is not None else "until the opposite signal"
    )
    if p.long_when is None or p.short_when is None:  # no opposite signal
        ends = "until then" if p.exit_when is not None else ""
    lasts = f"{p.hold_max} session{'' if p.hold_max == 1 else 's'} at most after the last signal"
    out.append(f"Keep the position {ends + ', ' if ends else ''}{lasts}.")
    if s.schedule.daily is None:
        out.append(
            "The days between two decisions are read too: a signal on one of them counts at the next decision."
        )
    return tuple(out)


def _signal(s: StrategySheet, d: _Defaults) -> list[str]:
    sg = s.signal
    m = sg.model
    params = f" with parameters {_params(m.params)}" if m.params else " with no parameters" + d(
        m, "params", "signal.model.params"
    )  # fmt: skip
    out = [*rule_sentences(s), f"Scores come from model {m.name} version {m.version}{params}."]
    if sg.inputs:
        out.append(
            f"Inputs listed: {_names(sg.inputs)}; they are recorded, and the model reads the view and what its "
            "parameters name."
        )
    else:
        out.append("No inputs listed" + d.note(sg, "inputs", "signal.inputs") + ".")
    if sg.refit == "never":
        out.append(
            "The model is fitted once, at the first decision, and never refitted"
            + d(sg, "refit", "signal.refit")
            + "."
        )
    else:
        out.append(
            f"The model is fitted at the first decision and refitted every {sg.refit.every} decisions."
        )
    return out


def _leg_word(side: str) -> str:
    return {"top": "the top bucket", "bottom": "the bottom bucket", "none": "nothing"}[side]


def _rule(pf) -> str:
    r = pf.rule
    if r == "rank":
        return (
            "Weights are proportional to the ranks of the scores (long only)"
            if pf.long_only
            else "Weights are proportional to the demeaned ranks of the scores"
        )
    if r == "quantile":
        q = pf.quantile
        return (
            f"The names are sorted into {q.n} buckets by score; long {_leg_word(q.long)}, short "
            f"{_leg_word(q.short)}"
        )
    if r == "top_k":
        k = pf.top_k
        short = f"short the {k.short_k} lowest" if k.short_k else "no short leg (short_k 0)"
        return (
            f"Long the {k.k} highest scores, {short}; names tied at the boundary enter together or not at all"
        )
    if r == "threshold":
        t = pf.threshold
        long = (
            "no long leg"
            if t.long_above is None
            else f"long the names scoring above {fmt_number(t.long_above)}"
        )
        short = (
            "no short leg"
            if t.short_below is None
            else f"short the names scoring below {fmt_number(t.short_below)}"
        )
        return f"{long[0].upper()}{long[1:]}, {short}"
    if r == "slots":
        return (
            f"Each name of the universe has an equal slot, {fmt_number(pf.gross)} of equity over the number of names: "
            "a score of 1 holds the whole slot long, -1 the whole slot short, and an unused slot stays in cash"
        )
    return "Weights are proportional to the raw scores: long the positive ones, short the negative ones"


def _net_origin(pf, short: bool, d: _Defaults) -> str:
    if pf.net is not None:
        return d(pf, "net", "portfolio.net")
    d.note(pf, "net", "portfolio.net")
    return (
        " (none declared: 0 with a short leg)" if short else " (none declared: the gross without a short leg)"
    )


def _portfolio(s: StrategySheet, d: _Defaults) -> list[str]:
    pf = s.portfolio
    out = [_rule(pf) + "."]
    out.append(
        (
            "Long only: no short position is held"
            if pf.long_only and pf.rule == "slots"
            else "Long only: no short leg is held"
            if pf.long_only
            else "Short positions are held where the score is negative"
            if pf.rule == "slots"
            else "Short legs are held as the rule says"
        )
        + d(pf, "long_only", "portfolio.long_only")
        + "."
    )
    if pf.rule == "slots":  # the fields below belong to the two legs of the other rules, and are refused here
        out.append(f"Gross exposure at most {fmt_number(pf.gross)}" + d(pf, "gross", "portfolio.gross") + ".")
        return out
    weigh = {
        "equal": "Inside a leg, names get equal weights",
        "score": "Inside a leg, weights are proportional to the absolute score",
        "inverse_vol": "Inside a leg, weights are proportional to 1 over the volatility of each name's returns "
        "(no position when it cannot be computed)",
    }[pf.weighting]
    out.append(weigh + d(pf, "weighting", "portfolio.weighting") + ".")
    out.append(
        f"Volatility lookback {pf.vol_lookback} sessions" + d(pf, "vol_lookback", "portfolio.vol_lookback") +
        (" (read by inverse_vol weighting only)." if pf.weighting != "inverse_vol" else ".")
    )  # fmt: skip
    out.append(
        f"A name with fewer than {pf.min_vol_returns} returns in them gets no position"
        + d(pf, "vol_min_returns", "portfolio.vol_min_returns") +
        (" (read by inverse_vol weighting only)." if pf.weighting != "inverse_vol" else ".")
    )  # fmt: skip
    short = has_short_leg(pf)
    net = pf.net if pf.net is not None else (0.0 if short else pf.gross)
    long_share, short_share = (pf.gross + net) / 2.0, (pf.gross - net) / 2.0
    out.append(
        f"Gross exposure {fmt_number(pf.gross)}"
        + d(pf, "gross", "portfolio.gross")
        + f" and net {fmt_number(net)}"
        + _net_origin(pf, short, d)
        + f": the long leg gets {fmt_number(long_share)} of equity and the short leg {fmt_number(short_share)}; "
        "an empty leg leaves its share in cash."
    )
    if pf.max_weight is None:
        out.append("No cap per name" + d.note(pf, "max_weight", "portfolio.max_weight") + ".")
    else:
        out.append(
            f"No name above {fmt_number(pf.max_weight)} of equity: the excess goes to the other names, then to cash."
        )
    return out


def _execution(s: StrategySheet, d: _Defaults) -> list[str]:
    ex = s.execution
    av = ex.availability
    da = "" if "availability" in ex.model_fields_set else d(ex, "availability", "execution.availability")
    cutoff = (
        "at or after the session's close" + _close_words(s)
        if av.cutoff_local == "close"
        else f"at or after {av.cutoff_local} local time (or the session close when earlier)"
    )
    carry = (
        "an order still unfilled at the next decision whose session has closed is kept pending (its price is "
        "not known yet); any other unfilled order is cancelled and replaced"
        if ex.unfilled == "carry_closed"
        else "an order still unfilled at the next decision is cancelled and replaced"
    )
    corrected = (
        "A fill at a print corrected later is re-priced at the corrected print, at constant units (the "
        "difference paid in cash)."
    )
    return [
        f"A price known {cutoff}"
        + (da or d(av, "cutoff_local", "execution.availability.cutoff_local"))
        + f" is usable from the next session, plus {av.lag_sessions} "
        "sessions" + (da or d(av, "lag_sessions", "execution.availability.lag_sessions")) + ".",
        f"Orders placed at a decision fill at the first close known after it ({ex.fill}"
        + d(ex, "fill", "execution.fill")
        + f"), through executor {ex.executor}"
        + d(ex, "executor", "execution.executor")
        + f"; {carry}"
        + d(ex, "unfilled", "execution.unfilled")
        + ".",
        corrected,
    ]


CASH_MEAN_NOT_READ = (
    "The period's mean cash rate is not read here: explain was given no data (validate states it)."
)


def _cash_mean_sentence(s: StrategySheet, catalog) -> str | None:
    """The period's mean annual cash rate as a sentence (``validate.mean_cash_rate_text`` on the rate known at
    ``period.as_of``); ``None`` without a declared rate; "not read" without a catalog or on data that cannot be
    read."""
    if s.cash.rate is None:
        return None
    if catalog is None:
        return CASH_MEAN_NOT_READ
    from quant_lab.backtest.validate import mean_cash_rate_text
    from quant_lab.errors import QuantLabError

    try:
        text = mean_cash_rate_text(s, catalog)
    except Exception as e:  # noqa: BLE001 - data that cannot be read is said, never a crash
        code = f"[{e.code}]" if isinstance(e, QuantLabError) else type(e).__name__
        return f"The period's mean cash rate is not read: the data cannot be read ({code})."
    return text[0].upper() + text[1:] + "."


def _cash(s: StrategySheet, d: _Defaults, mean_said: str | None = None) -> list[str]:
    out = []
    names = sorted(s.instruments)
    if all(s.instruments[n].cost_bp is None for n in names):
        d.paths.append("costs")
        out.append("No cost declared: results are gross of costs.")
        for n in names:
            d.note(s.instruments[n], "cost_bp", f"instruments.{n}.cost_bp")
    else:
        for n in names:
            c = s.instruments[n]
            if c.cost_bp is None:
                out.append(
                    f"No cost declared for class {n}" + d.note(c, "cost_bp", f"instruments.{n}.cost_bp") +
                    ": its trades are gross of costs."
                )  # fmt: skip
            else:
                out.append(f"Trades in class {n} cost {_bp(c.cost_bp)} of the traded value.")
    cs = s.cash
    if cs.rate is None:
        out.append(
            "No cash rate declared"
            + d.note(cs, "rate", "cash.rate")
            + ": cash earns nothing, and the run discloses no_cash_rate."
        )
        rate = "the rate (0 here)"
    else:
        r = cs.rate
        ent = f", entity {r.entity}" if r.entity is not None else d(r, "entity", "cash.rate.entity")
        units = d(r, "units", "cash.rate.units")
        out.append(
            f"Cash earns the annualised rate of series {r.series_id} of source {r.source}{ent}, quoted in {r.units}{units}, "
            "accrued actual/365 over calendar days at the rate known then."
        )
        out.append(
            f"A value dated more than {r.max_age_days} days before a close is not used"
            + d(r, "max_age_days", "cash.rate.max_age_days")
            + ": cash earns nothing then, and the run discloses cash_rate_missing."
        )
        out.append(mean_said or CASH_MEAN_NOT_READ)
        rate = "that rate"
    out.append(
        f"Negative cash pays {rate} plus {_bp(cs.financing_spread_bp)} a year"
        + d(cs, "financing_spread_bp", "cash.financing_spread_bp")
        + f"; short positions pay {_bp(cs.short_borrow_bp)} a year on their value"
        + d(cs, "short_borrow_bp", "cash.short_borrow_bp")
        + "."
    )
    multiples = " and ".join(fmt_number(m) for m in COST_MULTIPLES)
    out.append(
        "The result reports the break-even cost (the one-way cost per traded value that takes the mean gross "
        f"excess return to 0) and, with declared costs, the net excess return at {multiples} times the declared "
        "trading costs (first order: the sizing does not follow the scaled costs; borrow and financing are not "
        "scaled)."
    )
    out.append(
        f"The run starts with equity {fmt_number(cs.initial_equity)}"
        + d(cs, "initial_equity", "cash.initial_equity")
        + "."
    )
    return out


def hypothesis_sentence(s: StrategySheet) -> str:
    h = s.hypothesis
    if h is None:
        return HYPOTHESIS_TEMPLATES["none"]
    t = fmt_number(h.threshold)
    if h.quantity == "active_return":
        beats, by = _ACTIVE[h.direction]
        return HYPOTHESIS_TEMPLATES["active_return"].format(beats=beats, benchmark=_bench(h.benchmark), by=by,
                                                            threshold=t)  # fmt: skip
    key = "signal_link_one_entity" if h.quantity == "signal_link" and _one_entity(s) else h.quantity
    bench = _bench(h.benchmark) if h.benchmark is not None else ""
    return HYPOTHESIS_TEMPLATES[key].format(cmp=_CMP[h.direction], threshold=t, benchmark=bench)


def _percent(x: float) -> str:
    """A share as a percent, ``0.01`` -> ``1 %`` (rounded at 10 decimals, so binary noise is never written)."""
    return f"{fmt_number(round(float(x) * 100.0, 10))} %"


def _useful_gain(s: StrategySheet, d: _Defaults) -> str:
    """The useful gain: what a return quantity's gain must reach to count (stated as unused otherwise)."""
    ev, h = s.evaluation, s.hypothesis
    mark = d(ev, "useful_gain", "evaluation.useful_gain")
    if h is None or h.quantity == "signal_link":
        why = "no hypothesis" if h is None else "signal_link is not a return"
        return f"The useful gain, {fmt_number(ev.useful_gain)}{mark}, is not used: {why}."
    eff = effective_useful_gain(s)
    raised = eff > float(ev.useful_gain)
    size = f"{_percent(eff)} a year{'' if raised else mark}"
    if h.direction == "less":
        head = f"A shortfall smaller than {size} below the reference"
    elif h.direction == "two_sided":
        head = f"A difference within {size} either way of the reference"
    else:
        head = f"A gain below {size} above the reference"
    if raised:
        return (f"{head} counts as no useful gain: the hypothesis threshold a year, above the useful gain of "
                f"{_percent(ev.useful_gain)}{mark}.")  # fmt: skip
    return f"{head} counts as no useful gain."


def _hypothesis(s: StrategySheet, d: _Defaults) -> list[str]:
    h = s.hypothesis
    sentence = hypothesis_sentence(s)
    if h is None:
        d.paths.append("hypothesis")
        return [sentence, _useful_gain(s, d)]
    out = [sentence, _useful_gain(s, d)]
    if "threshold" not in h.model_fields_set:
        d.paths.append("hypothesis.threshold")
    if h.quantity == "signal_link" and _one_entity(s):
        analytic = "the Amihud-Hurvich reduced-bias slope and its t"
    elif h.quantity == "signal_link":
        analytic = "the EWC t of the mean rank correlation per decision"
    elif h.quantity == "alpha":
        analytic = "the intercept of a regression on the benchmark's return above cash (same day and one day "
        analytic += "before), with an EWC t"
    else:
        analytic = "the EWC t of the mean"
    dsr = h.quantity in ("excess_return", "alpha") and h.direction == "greater" and h.threshold == 0.0
    if net_leg_judges(s):  # the analytic leg is the net leg: Šidák over the family's variants, never the DSR
        analytic = "the EWC t of the book's margin over its matched reference (the net leg, below)"
        corrected = (
            "a p value below 0.05 after the Šidák correction over the family's variants, on the net leg"
        )
    elif plain_leg_full_n_declared(s):  # a long-biased book's plain leg: the family's full variant count
        corrected = (
            "a p value below 0.05 after the Šidák correction over the family's full variant count "
            "(net_leg_sidak_full_n)"
            + (" (the deflated Sharpe ratio is shown as an indication)" if dsr else "")
        )
    elif dsr:
        corrected = (
            "a p value below 0.05 after the Šidák correction over the family's effective trials (the deflated "
            "Sharpe ratio is shown as an indication)"
        )
    else:
        corrected = "a p value below 0.05 after the Šidák correction for the variants tried"
    null = (
        "a null p below 0.05 (the larger of the two when a random-text leg also runs)"
        if s.evaluation.nulls.draws is not None
        else "a null p below 0.05, which this sheet leaves missing (no null draws)"
    )
    out.append(
        f"The test uses {analytic}; the decision rule asks for {corrected}, and {null}. It is computed and "
        "shown, never turned into a verdict."
    )
    if h.threshold != 0.0:
        out.append(
            "The null leg tests that a signal exists (no effect at all under the null); the analytic leg tests "
            f"the threshold {fmt_number(h.threshold)}."
        )
    if h.quantity == "signal_link" and _one_entity(s):
        out.append("Both legs are required: the Amihud-Hurvich slope and the time shift.")
    out += _net_leg(s)
    return out


def _net_leg(s: StrategySheet) -> list[str]:
    """The net leg's rule on the declared net exposure (the run measures the gap on ``net_leg.match``'s exposure,
    which can differ) and the low-beta proxy of a market-neutral book tested against a benchmark."""
    from quant_lab.backtest.evaluate import REFERENCE_EXPOSURE

    h, nl = s.hypothesis, s.evaluation.net_leg
    net, thr = declared_net(s), float(nl.exposure_threshold)
    match = "mean target" if nl.match == "target_mean" else "realised"
    out = []
    ref = REFERENCE_EXPOSURE.get(h.quantity)
    if ref is not None:
        gap = abs(net - ref)
        head = f"The declared net exposure {fmt_number(net)}"
        if gap <= thr:
            out.append(
                f"{head} is within the threshold {fmt_number(thr)} of the reference exposure {fmt_number(ref)} of "
                f"{h.quantity}: the plain leg (over {REFERENCE_WORDS[ref]}) judges it; the run checks the gap on "
                f"the {match} net exposure."
            )
        else:
            if nl.against == "cash":
                how = (
                    "the analytic leg stays the plain one (net_leg against cash), which measures the exposure's "
                    "beta with any edge, Šidák-corrected over the family's full variant count (net_leg_sidak_full_n)"
                )
            else:
                if nl.against == "alpha":
                    what = "judged on the Dimson alpha on the benchmark"
                elif h.quantity == "active_return":
                    what = f"judged against the benchmark scaled to its {match} net exposure"
                else:
                    cash = fmt_number(float(s.evaluation.equal_weight.cash_below))
                    what = (f"judged against an equal-weight book at its {match} net exposure (the plain leg when "
                            f"that book would sit below cash_below {cash}; beyond ±{fmt_number(EW_EXPOSURE_MAX)} "
                            "the net leg cannot judge)")  # fmt: skip
                how = (
                    f"the analytic leg is {what}, Šidák-corrected over the family's variants; the threshold "
                    f"{fmt_number(h.threshold)} is then the required margin over that book, a return per session"
                )
            out.append(
                f"{head} is {fmt_number(gap)} from the reference exposure {fmt_number(ref)} of {h.quantity}, beyond "
                f"the net leg's threshold {fmt_number(thr)}: {how}."
            )
    if h.quantity in ("alpha", "active_return") and abs(net) <= thr:
        out.append(
            f"The declared net exposure {fmt_number(net)} is within {fmt_number(thr)} of 0 (a market-neutral book): "
            "the benchmark likely explains little of its returns; the run discloses the measured beta."
        )
    return out


def _nulls(s: StrategySheet, d: _Defaults) -> list[str]:
    n = s.evaluation.nulls
    nd = "" if "nulls" in s.evaluation.model_fields_set else d(s.evaluation, "nulls", "evaluation.nulls")
    out = []
    if n.draws is None:
        out.append(
            "No null draws" + d.note(n, "draws", "evaluation.nulls.draws") +
            ": no null is run, and the result reports nulls: not_run."
        )  # fmt: skip
    else:
        out.append(f"{n.draws} null draws.")
    kd = nd or d(n, "kind", "evaluation.nulls.kind")
    if n.kind == "relabel":
        out.append("Null kind relabel: the scores are reassigned across names at each decision.")
    elif n.kind == "time_shift":
        out.append(
            "Null kind time_shift: the scores are shifted in time by every offset of at least the gap."
        )
    elif _one_entity(s):
        out.append(f"Null kind auto{kd}: with one entity, the time shift.")
    else:
        out.append(
            f"Null kind auto{kd}: the relabelling null when the median universe has at least "
            f"{RELABEL_MEDIAN_MIN} names, the time shift otherwise."
        )
    main = main_null(s)
    out.append(NULL_PLAIN_TEXT[main])
    quantity = s.hypothesis.quantity if s.hypothesis is not None else "excess_return"
    if quantity == "signal_link":
        out.append("Each null leg compares the signal itself (the registered statistic of the scores).")
    else:
        out.append(
            "The null legs compare the HAR t on returns before costs (gross), with the net p beside it: a null's "
            "reassignments trade differently from the real run, so costs are judged by the analytic leg on net "
            "returns."
        )
    rd = nd or d(n, "random_text", "evaluation.nulls.random_text")
    if n.random_text == "off":
        out.append("No random-text leg (random_text off).")
    else:
        if n.random_text_draws is not None:
            draws = f"{n.random_text_draws} draws"
        else:
            draws = (
                "as many draws as the null" if n.draws is not None else "no draws while the null is not run"
            ) + (nd or d(n, "random_text_draws", "evaluation.nulls.random_text_draws"))
        out.append(f"Random text auto{rd}: if the model reads text, a random-text leg reruns it on random text, "
                   f"with {draws}.")  # fmt: skip
        info = _model_info(s)
        if info is not None and any(i in RANDOM_TEXT_INPUTS for i in info.inputs):
            out.append(NULL_PLAIN_TEXT["random_text"])
    ts = n.time_shift
    td = nd or (
        "" if "time_shift" in n.model_fields_set else d(n, "time_shift", "evaluation.nulls.time_shift")
    )
    out.append(
        f"The time shift{td} needs {ts.min_independent} independent shifts"
        + ("" if td else d(ts, "min_independent", "evaluation.nulls.time_shift.min_independent"))
        + f", keeps a margin of {ts.margin_sessions} sessions in its gap"
        + ("" if td else d(ts, "margin_sessions", "evaluation.nulls.time_shift.margin_sessions"))
        + f" and enumerates at most {ts.max_offsets} offsets"
        + ("" if td else d(ts, "max_offsets", "evaluation.nulls.time_shift.max_offsets"))
        + "."
    )
    if main == "time_shift":
        out += _shift_plan(s)
    return out


def _shift_plan(s: StrategySheet) -> list[str]:
    """The time shift's formula with the sheet's numbers (``time_shift_plan(nominal=True)``: no calendar read)."""
    from quant_lab.errors import QuantLabError

    info = _model_info(s)
    if info is None:
        plugin = (
            "The time shift's gap depends on the model's look-back and horizon, which its plugin declares: "
            "validate states the history it needs."
        )
        return [plugin]
    try:
        p = time_shift_plan(s, nominal=True, info=info)
    except QuantLabError:
        return []
    margin = s.evaluation.nulls.time_shift.margin_sessions
    horizon = p.g_sessions - p.lookback_sessions - margin
    periods = "period" if TIME_SHIFT_EXTRA_PERIODS == 1 else "periods"
    text = (
        f"With this sheet the time shift's gap is {p.g_decisions} decisions ({p.g_sessions} sessions: the model's "
        f"look-back {p.lookback_sessions}, its horizon {horizon} and the margin {margin}, at about "
        f"{fmt_number(p.sessions_per_decision)} session{'' if p.sessions_per_decision == 1 else 's'} a decision, plus {TIME_SHIFT_EXTRA_PERIODS} decision "
        f"{periods}); {p.min_independent} independent shifts need about {p.years_needed:.1f} years of decisions, "
        f"and the period gives about {p.years_available:.1f} years (nominal sessions per decision)"
    )
    if not p.reachable:
        text += ": the time shift cannot run (not_enough_data)."
    elif p.tight:
        text += (
            ": reachable only if the first decision is scored, which needs "
            f"{p.lookback_sessions} sessions of data before the period start."
        )
    else:
        text += f", {p.spare} independent shifts to spare."
    if p.reachable and p.offsets > p.offsets_used:
        text += f" It enumerates {p.offsets_used} of the {p.offsets} offsets, evenly spaced, both ends kept."
    elif p.reachable:
        text += f" It enumerates all {p.offsets} offsets."
    return [text]


def _block_default(d: _Defaults, ev: BaseModel, block: str):
    """The marker of a whole block left out, else a marker per field."""
    whole = "" if block in ev.model_fields_set else d(ev, block, f"evaluation.{block}")
    sub = getattr(ev, block)

    def field(name: str) -> str:
        return "" if whole else d(sub, name, f"evaluation.{block}.{name}")

    return whole, field


def _evaluation(s: StrategySheet, d: _Defaults) -> list[str]:
    ev = s.evaluation
    out = []
    if ev.metrics is None:
        out.append("Every performance metric is reported" + d(ev, "metrics", "evaluation.metrics") + ".")
    else:
        out.append(f"Metrics listed: {_names(ev.metrics)}; the result reports every performance metric.")
    if not ev.baselines:
        out.append("No baseline declared" + d.note(ev, "baselines", "evaluation.baselines") + ".")
    else:
        parts = []
        for b in ev.baselines:
            if isinstance(b, EncoderFreeBaseline):
                e = b.encoder_free
                p = (
                    f" with parameters {_params(e.measure_params)}"
                    if e.measure_params
                    else " with no parameters"
                )
                parts.append(f"the encoder-free sibling (the same strategy scored by measure {e.measure}{p})")
            else:
                parts.append("equal weight (the same universe, equally weighted)")
        out.append("Baselines beside the strategy: " + "; ".join(parts) + ".")
    out += _nulls(s, d)
    out.append(
        f"Standard error of a one-entity signal_link slope: {ev.predictive_se}"
        + d(ev, "predictive_se", "evaluation.predictive_se")
        + (" (the paper's OLS part)." if ev.predictive_se == "ols" else " (an EWC part).")
    )
    if ev.benchmark is None:
        out.append("No reporting benchmark" + d.note(ev, "benchmark", "evaluation.benchmark") + ".")
    else:
        out.append(
            f"Reporting benchmark {_bench(ev.benchmark)}: alpha, active return and correlation are reported "
            "beside the metrics."
        )
    cuts = d(ev, "lookahead_cuts", "evaluation.lookahead_cuts")
    if ev.lookahead_check == "on":
        out.append(
            "After the run, the look-ahead test" + d(ev, "lookahead_check", "evaluation.lookahead_check") +
            f" reruns it at {ev.lookahead_cuts} cut decisions{cuts} on data truncated there and with future "
            "rows injected, and checks that nothing up to each cut changes."
        )  # fmt: skip
    else:
        out.append(f"No look-ahead test (lookahead_check off; {ev.lookahead_cuts} cuts{cuts} when on).")
    out.append(
        f"On a bankruptcy: {ev.on_bankrupt}" + d(ev, "on_bankrupt", "evaluation.on_bankrupt")
        + (" (the book is floored at zero from that session and every statistic is cut there; a null draw "
           "bankrupt before it has a t counts as the worst value in the tested direction)."
           if ev.on_bankrupt == "stop" else " (the booked path is kept as it is, flagged).")
    )  # fmt: skip
    out.append(
        "In both modes a bankruptcy is disclosed and degrades the decision (bankrupt): not attainable."
    )
    if ev.ruin_level == 0.0:
        out.append("No ruin flag (ruin_level 0" + d(ev, "ruin_level", "evaluation.ruin_level") + ").")
    else:
        out.append(f"A ruin flag at a fall of {fmt_number(ev.ruin_level)} below the running peak of equity.")
    ew_whole, ew = _block_default(d, ev, "equal_weight")
    x = ev.equal_weight.exposure
    out.append(
        f"The equal-weight baseline{ew_whole} is held at "
        + (f"a net exposure of {fmt_number(x)}" if isinstance(x, float) else f"the {x.replace('_', ' ')} net exposure")
        + ew("exposure")
        + f", the realised one measured {ev.equal_weight.realised.replace('_', ' ')}"
        + ew("realised")
        + f", at cash below an absolute exposure of {fmt_number(ev.equal_weight.cash_below)}"
        + ew("cash_below")
        + f"; a gap above {fmt_number(ev.equal_weight.target_gap)} between the mean target and the realised net "
        "exposure is disclosed"
        + ew("target_gap")
        + "."
    )  # fmt: skip
    nl_whole, nl = _block_default(d, ev, "net_leg")
    out.append(
        f"A long-biased book's net leg{nl_whole} is judged against {ev.net_leg.against.replace('_', ' ')}"
        + nl("against")
        + f" when its net exposure is more than {fmt_number(ev.net_leg.exposure_threshold)} from the reference"
        + nl("exposure_threshold")
        + f", the matched book held at the {'mean target' if ev.net_leg.match == 'target_mean' else 'realised'} net"
        " exposure" + nl("match") + "."
    )
    bench = (s.hypothesis is not None and s.hypothesis.benchmark is not None) or ev.benchmark is not None
    out.append(
        "Beside the registered test, the result shows as uncorrected indications the excess return over cash "
        "and over the matched equal-weight book"
        + (", the active return and the alpha on the benchmark." if bench else
           "; the active return and the alpha need a benchmark, which this sheet does not name.")
    )  # fmt: skip
    se_whole, se = _block_default(d, ev, "search")
    out.append(
        f"The search ledger's correlations{se_whole} need {ev.search.common_dates_session} common sessions"
        + se("common_dates_session")
        + f" for a pair of per-session series or {ev.search.common_dates_decision} common decisions"
        + se("common_dates_decision")
        + " for a pair of per-decision series; a ledger with at least "
        + f"{fmt_number(ev.search.ledger_family_ratio)} times the family's variants"
        + se("ledger_family_ratio")
        + " is disclosed with its whole-ledger correction."
    )
    out.append(
        "Two signal_link variants of the same test whose stored statistic series are identical (same dates, same "
        "values, read and hash-checked) count as one trial."
    )
    out.append(EXPLORATORY_SENTENCE)
    return out


_BUILDERS = {
    "header": _header,
    "period": _period,
    "universe": _universe,
    "schedule": _schedule,
    "signal": _signal,
    "portfolio": _portfolio,
    "execution": _execution,
    "cash and costs": _cash,
    "hypothesis": _hypothesis,
    "evaluation": _evaluation,
}


def explain_sheet(sheet: StrategySheet, catalog=None) -> Explanation:
    """The plain-language restatement of ``sheet`` (see the module docstring); ``catalog`` adds the period's
    mean cash rate."""
    d = _Defaults()
    builders = {
        **_BUILDERS,
        "cash and costs": functools.partial(_cash, mean_said=_cash_mean_sentence(sheet, catalog)),
    }
    sections = tuple(Section(b, tuple(builders[b](sheet, d))) for b in BLOCKS)
    text = (
        "\n\n".join(f"{s.block[0].upper()}{s.block[1:]}\n" + "\n".join(s.sentences) for s in sections) + "\n"
    )
    return Explanation(
        text=text,
        sections=sections,
        defaults_applied=tuple(dict.fromkeys(d.paths)),
        hypothesis_sentence=hypothesis_sentence(sheet),
    )


# --- schemas -------------------------------------------------------------------------------------------------


def strategy_schemas() -> dict[str, dict]:
    """The JSON schemas of ``quant-lab/strategy/v1`` (descriptions and examples),
    ``quant-lab/backtest-result/v1`` and ``quant-lab/journal/v1``, each with its name as ``$id``."""
    from quant_lab.backtest.journal import JOURNAL_SCHEMA, JournalLine
    from quant_lab.backtest.result import STRATEGY_RESULT_SCHEMA, StrategyResult

    bodies = {
        STRATEGY_SCHEMA: StrategySheet.model_json_schema(by_alias=True),
        STRATEGY_RESULT_SCHEMA: StrategyResult.model_json_schema(by_alias=True),
        JOURNAL_SCHEMA: JournalLine.model_json_schema(by_alias=True),
    }
    return {name: {"$id": name, **body} for name, body in bodies.items()}
