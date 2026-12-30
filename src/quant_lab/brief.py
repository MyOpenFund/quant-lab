"""From a draft to a sheet, the recap a person says yes to, and the short answer of a run.

``complete`` fills what a draft leaves out with ``DEFAULTS`` and with what the frozen data say, and records in
``brief.decided`` who chose each value. ``write_sheet`` writes the sheet beside its data, where its sources
resolve. ``recap`` says in one page what a run of that sheet would do. ``short_answer`` reads a run.

**The recap cannot say something else than what runs.** It reads the sheet, the frozen folder and the search
ledger, never a text written for it: the rule in words comes from ``explain.rule_sentences``, the exact formulas stand
beside it, and every value of the sheet that is not at its default and has no row of its own is listed as "Also
set". The person's reason is the one free text shown, in quotes. A sheet that reads other data than the frozen
folder, or that the engine would refuse, has no recap.

**It is a question, not an approval.** Nothing here records a yes, and the last line asks for it.

**Try number.** A try is what the search ledger counts as one: the sheet's variant hash, the data and the model's
code, within the family. A first run is 1, a new version adds one, the same version asked again adds none.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, Literal

import numpy as np
import pandas as pd
import yaml

from quant_lab.backtest.conclusion import (
    LINK_QUESTION,
    REASONS,
    SENTENCE_PCT_DECIMALS,
    SHUFFLE_WORDS,
    WAITS_FOR_SHUFFLE,
    conclusion_of,
    conclusion_text_of,
    fill,
    gain_questions_of,
)
from quant_lab.backtest.explain import explain_sheet, fmt_number, main_null, rule_sentences
from quant_lab.backtest.journal import check_journal
from quant_lab.backtest.models.base import Prediction, build_model, model_code_version
from quant_lab.backtest.nulls import time_shift_plan
from quant_lab.backtest.portfolio import build_constructor, has_short_leg
from quant_lab.backtest.result import load_strategy_result
from quant_lab.backtest.rules import lookback, parse_rule, sessions_read
from quant_lab.backtest.schedule import availability_rule, calendar_place, decision_schedule, regular_close
from quant_lab.backtest.search import (
    SearchLedger,
    effective_family,
    family_variant_keys,
    is_home_ledger,
    keyed_sheet,
    ledger_chain_broken,
    rename_hash,
    variant_key,
)
from quant_lab.backtest.sheet import (
    MARGIN_MAX_MINUTES,
    RULES,
    StrategySheet,
    build_sheet_catalog,
    effective_useful_gain,
    non_default_leaves,
    parse_sheet,
    sheet_hash,
    variant_hash,
)
from quant_lab.backtest.validate import CanConclude, can_conclude_after, validate_sheet
from quant_lab.connect import Frozen, load_frozen
from quant_lab.connect.freeze import FREEZE_FILE, PRICES_FILE
from quant_lab.data.snapshot import collect_inputs, inputs_snapshot_id
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar

__all__ = [
    "DEFAULTS",
    "QUESTION",
    "Recap",
    "RecapRow",
    "answer_markdown",
    "complete",
    "expected_minutes",
    "positions",
    "positions_words",
    "recap",
    "short_answer",
    "write_sheet",
]

DEFAULTS: Mapping[str, Any] = MappingProxyType(
    {
        "schedule.daily": True,
        "schedule.time": "close",
        "schedule.close_margin": 0,
        "execution.availability.cutoff_local": "close",
        "cost_bp": 5.0,
        "cash.rate": None,
        "cash.short_borrow_bp": 25.0,
        "portfolio.slots": MappingProxyType({}),
        "portfolio.quantile.short": "none",
        "portfolio.top_k.short_k": 0,
        "portfolio.long_only": True,
        "hypothesis.quantity": "excess_return",
        "hypothesis.direction": "greater",
        "evaluation.useful_gain": 0.01,
        "evaluation.baselines": ("equal_weight",),
        "evaluation.equal_weight.exposure": 1.0,
        "evaluation.nulls.draws": None,
        "evaluation.nulls.kind": "auto",
        "universe.static.selected_at": None,
        "brief.asked_for": ("cagr", "volatility"),
    }
)
"""[OURS] What ``complete`` writes where a draft is silent, by sheet path. ``cost_bp`` goes to every instrument
class; ``portfolio.slots`` only to a draft with a position rule and no portfolio; the short side is closed where the
portfolio rule says it (``quantile.short``, ``top_k.short_k``, else ``long_only``), only when nothing asks for one; ``schedule.close_margin`` grows to the delay the prices are known with. The
period and the instruments come from the frozen data."""

QUESTION = "Does this look right? Shall I run it? (yes / no)"
"""The last line of every recap, word for word."""

DETAILS = "Ask for the details to see every setting."
"""The line before it: the Markdown is short, ``Recap.details`` is not."""

IDEA_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
"""[OURS] What an idea's id may be, whole: it names the sheet's file and the run directory."""

RUN_SECONDS_PER_DECISION = 0.010
"""[OURS] Seconds a run takes per decision for one instrument, look-ahead test included, on 4 cores (measured: about 50
for the 5,033 daily decisions of 20 years, 78 on a loaded machine)."""
RUN_SECONDS_TO_START = 3.0
"""[OURS] Seconds before the first decision."""

BLIND_SHARE_FIRST = 0.2
"""[OURS] The share of decisions a rule cannot be computed at from which the recap says so first, before its table."""

GROSS_RISK_FROM = 3.0
"""[OURS] The multiple of the money beyond which the recap says what move loses everything."""

COVERAGE_SHOWN = 10
"""[OURS] The instruments found that the recap's data table lists; those missing are always listed."""
NAMES_SHOWN = 5
"""[OURS] The instruments a recap's sentence names; beyond, it gives their number."""

METRIC_WORDS = {
    "cagr": "return a year",
    "volatility": "volatility",
    "max_drawdown": "worst fall",
    "sharpe_naive": "Sharpe ratio (simple)",
    "sortino": "Sortino ratio",
    "calmar": "return a year over the worst fall",
    "hit_rate": "share of days that gain",
    "turnover_annual": "times the book is renewed a year",
    "costs": "trading costs, as a share of the starting money",
}
PERCENT_METRICS = ("cagr", "volatility", "max_drawdown", "hit_rate", "costs")

CONCLUDE_QUESTION = "Can we conclude?"
"""The question after those of the gain block (``conclusion.gain.questions``)."""

NEVER_TRADED = "The rule never bought or sold over this period."

By = Literal["you", "default", "–"]
_PARAMS = "signal.model.params"
_DAY = {"mon": "Monday", "tue": "Tuesday", "wed": "Wednesday", "thu": "Thursday", "fri": "Friday"}


# --- the draft ----------------------------------------------------------------------------------------------


def _without_nulls(node: Any) -> Any:
    """A null in a draft is a value left out."""
    if isinstance(node, Mapping):
        return {str(k): _without_nulls(v) for k, v in node.items() if v is not None}
    return list(node) if isinstance(node, tuple) else node


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root + ".")


def _paths(node: Any, prefix: str = "") -> Iterator[str]:
    if isinstance(node, Mapping) and node:
        for k, v in node.items():
            yield from _paths(v, f"{prefix}.{k}" if prefix else str(k))
    elif prefix:
        yield prefix


_MAPPINGS = (
    "signal", "signal.model", "signal.model.params", "portfolio", *(f"portfolio.{x}" for x in RULES), "schedule", "period",
    "instruments", "universe", "universe.static", "execution", "execution.availability", "cash", "cash.rate",
    "hypothesis", "evaluation", "evaluation.nulls", "evaluation.equal_weight", "evaluation.net_leg", "brief",
    "brief.decided",
)  # fmt: skip
_LISTS = ("universe.static.entities", "evaluation.baselines", "brief.asked_for")


def _check_shape(draft: Mapping[str, Any]) -> None:
    """``[draft_incomplete]`` naming the first block of a draft that is not of the kind a sheet has there."""

    def at(path: str) -> Any:
        node: Any = draft
        for k in path.split("."):
            node = node.get(k) if isinstance(node, Mapping) else None
        return node

    names = tuple(
        f"instruments.{n}" for n in (at("instruments") if isinstance(at("instruments"), Mapping) else ())
    )
    if at("signal.model.name") == "rule":
        names = (*names, "signal.model.params.define")
    for path in (*_MAPPINGS, *names):
        if (v := at(path)) is not None and not isinstance(v, Mapping):
            raise _refuse("draft_incomplete", f"{path} must hold named values, not {v!r:.60}")
    for path in _LISTS:
        if (v := at(path)) is not None and not isinstance(v, list | tuple):
            raise _refuse("draft_incomplete", f"{path} must be a list, such as [{v!s:.40}]")
    for path, by in (at("brief.decided") or {}).items():
        if by not in ("person", "default"):
            raise _refuse("draft_incomplete", f"brief.decided: {path} is person or default, not {by!r:.60}")


def _refuse(code: str, message: str) -> QuantLabError:
    return QuantLabError(code, message)


def _calendar(frozen: Frozen) -> str:
    """The calendar the folder was frozen on (``Frozen`` does not carry it)."""
    return json.loads((frozen.folder / FREEZE_FILE).read_text(encoding="utf-8"))["calendar"]


def _verified(frozen: Frozen) -> Frozen:
    now = load_frozen(frozen.folder)
    if now.sha256 != frozen.sha256:
        raise _refuse("frozen_changed", "the folder holds other data than the data given: freeze it again")
    return now


def _closes(frozen: Frozen) -> pd.DataFrame:
    """``entity``, ``valid_date`` and the instant each close was first known."""
    df = pd.read_parquet(
        frozen.folder / PRICES_FILE, columns=["series_id", "entity", "valid_date", "known_at"]
    )
    df = df[df["series_id"] == "close"]
    return df.groupby(["entity", "valid_date"], as_index=False)["known_at"].min()


def _sessions_needed(name: str, version: str, params: Mapping[str, Any]) -> int:
    """Sessions of prices, the day's included, before the signal can be computed: the longest window of a rule (a
    position kept is replayed on what there is), the look-back of another model."""
    info = build_model(name, version, params).info
    if name != "rule":
        return max(1, int(info.lookback))
    p = info.params.model_validate(dict(params))
    return max(lookback(parse_rule(t)) for t in (p.long_when, p.short_when, p.exit_when, p.score) if t)


def _first_usable(closes: pd.DataFrame, entities, need: int) -> date | None:
    """The first day one of ``entities`` has ``need`` prices behind it, that day's included."""
    days = [sorted(closes.loc[closes["entity"] == e, "valid_date"]) for e in entities]
    return min((d[need - 1] for d in days if len(d) >= need), default=None)


def _delays(closes: pd.DataFrame, calendar: str) -> pd.Series:
    """Minutes between each session's close and the instant its price is known (0 when known by then)."""
    cal = TradingCalendar(calendar)
    at = {d: cal.close_utc(d) for d in set(closes["valid_date"])}
    late = closes["known_at"] - pd.to_datetime(closes["valid_date"].map(at), utc=True)
    return (late.dt.total_seconds() / 60.0).clip(lower=0.0)


def _day(value: Any, what: str) -> date:
    if isinstance(value, datetime) or not isinstance(value, date | str):
        raise _refuse("bad_period", f"{what} must be a day such as 2015-01-31")
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise _refuse("bad_period", f"{what} {value!r} is not a day: write 2015-01-31") from None


def _as_of(closes: pd.DataFrame, end: date, calendar: str) -> datetime:
    """The instant the data are read at: once all of them is known, and after the last decision. It depends on the
    data and the period only, so the same question asked another day is the same try."""
    cal = TradingCalendar(calendar)
    last = max(d for d in cal.sessions_in_range(min(closes["valid_date"]), end))
    known = closes["known_at"].max().to_pydatetime()
    return max(known, cal.close_utc(last) + timedelta(days=1)).astimezone(UTC).replace(
        microsecond=0
    ) + timedelta(seconds=1)


def _own_price(time: Any, calendar: str, start: date, end: date) -> bool:
    """Whether a decision at ``schedule.time`` can see its own session's close, on a regular day."""
    if time == "close" or not re.fullmatch(r"\d\d:\d\d", str(time)):
        return True
    return str(time) >= regular_close(calendar, start, end).strftime("%H:%M")


def complete(draft: Mapping[str, Any], frozen: Frozen, *, idea_id: str) -> StrategySheet:
    """The sheet of a draft: a mapping of sheet blocks, only ``signal`` required.

    ``idea_id`` becomes both ``id`` and ``family``, so every version of an idea is counted together. What the draft
    gives is the person's (``brief.decided``: ``person``) unless its own ``brief.decided`` says ``default``; what is
    filled here is ``default``. The data blocks come from ``frozen``; a draft may set an instrument class's
    other fields (``cost_bp``) and pick among the frozen names, nothing else (``[draft_other_data]``).

    ``hypothesis.benchmark`` may be a frozen name alone (``SPY``): the question is then whether the rule beats it
    (``active_return`` unless the draft says otherwise), and it is not traded unless the draft lists it.
    The test then judges the lead over the benchmark itself (``evaluation.net_leg.against: cash``, the plain leg).

    A start before the first day the signal can be computed is moved to it, an end after the last price to that day.
    ``[draft_incomplete]`` for an ``idea_id`` that could not name a file (``IDEA_ID``), for what no default can settle or
    a block of the wrong kind; ``[history_too_short]`` when the
    signal can be computed on no day, ``[prices_too_late]`` when no decision knows the price it needs, with what to
    change; ``[bad_sheet]`` with its problems for a sheet the engine would refuse."""
    if not isinstance(draft, Mapping):
        raise _refuse("draft_incomplete", "a draft holds the blocks of a sheet, by name")
    if not isinstance(idea_id, str) or not IDEA_ID.fullmatch(idea_id):
        raise _refuse(
            "draft_incomplete",
            "the idea's id names its files: start it with a letter or a digit, then only letters without accents, digits, "
            "points, hyphens and underscores (for example weekly-dip)",
        )
    _check_shape(draft)
    try:
        return _complete(draft, _verified(frozen), idea_id)
    except (TypeError, AttributeError, KeyError) as e:
        raise _refuse(
            "draft_incomplete", f"a value of the draft is not of the kind expected there: {e}"
        ) from None


def _complete(draft: Mapping[str, Any], frozen: Frozen, idea_id: str) -> StrategySheet:
    raw = _without_nulls(draft)
    given_brief = raw.pop("brief", {})
    said = dict(given_brief.get("decided") or {})
    model = raw.get("signal", {}).get("model")
    if not model or not isinstance(model.get("name"), str):
        raise _refuse("draft_incomplete", "say what makes you buy or sell: signal.model is missing")

    def chosen_by(path: str) -> str:
        """The draft's own word on a path or on a block that holds it, else the person."""
        return next((said[k] for k in sorted(said, key=len, reverse=True) if _under(path, k)), "person")

    generated = {"schema", "id", "family", "label", "question", "description", "sources"}
    decided = {
        p: chosen_by(p)
        for k, v in raw.items()
        if k not in generated
        for p in _paths(v, k)
        if p not in ("signal.model.name", "signal.model.version")
    }
    if "asked_for" in given_brief:
        decided["brief.asked_for"] = chosen_by("brief.asked_for")

    def fill(path: str, value: Any) -> None:
        """Write ``value`` at ``path`` unless the draft did, and mark it as a default."""
        *parents, last = path.split(".")
        node = raw
        for k in parents:
            node = node.setdefault(k, {})
            if not isinstance(node, dict):
                raise _refuse("draft_incomplete", f"{path}: {k} must be a mapping")
        if last not in node:
            node[last] = value
            decided[path] = "default"

    # the data: always the frozen folder's
    calendar = _calendar(frozen)
    _own_data(raw, frozen, calendar)
    raw["sources"] = frozen.sources
    given = raw.get("instruments", {})
    raw["instruments"] = {
        name: {**given.get(name, {}), **block} for name, block in frozen.instruments.items()
    }
    decided = {p: v for p, v in decided.items() if not _frozen_path(p, frozen)}
    raw.setdefault("schedule", {})["calendar"] = calendar
    decided.pop("schedule.calendar", None)
    versus = _draft_benchmark(raw, frozen)
    universe = raw.setdefault("universe", {}).setdefault("static", {})
    if "entities" not in universe:
        if not frozen.entities:
            raise _refuse("draft_incomplete", "no instrument was found: there is nothing to test")
        universe["entities"] = [e for e in frozen.entities if e != versus] or list(frozen.entities)
        path = "universe.static.entities"
        # the instruments the data were asked for; without the benchmark, the choice is ours and the recap says it
        decided[path] = chosen_by(path) if len(universe["entities"]) == len(frozen.entities) else "default"
    fill("universe.static.selected_at", DEFAULTS["universe.static.selected_at"])

    # the signal, then what it needs
    raw["signal"]["model"].setdefault("version", "1")
    params = model.get("params", {})
    is_rule = model["name"] == "rule"
    portfolio = raw.setdefault("portfolio", {})
    if not any(r in portfolio for r in RULES):
        if not is_rule or "score" in params:
            raise _refuse(
                "draft_incomplete", "say how many instruments to hold, for example portfolio.top_k: {k: 10}"
            )
        fill("portfolio.slots", {})
    if "long_only" not in portfolio and not _asks_short(params if is_rule else {}, portfolio):
        field = {"quantile": "quantile.short", "top_k": "top_k.short_k"}
        path = next(
            (f"portfolio.{f}" for rule, f in field.items() if rule in portfolio), "portfolio.long_only"
        )
        fill(path, DEFAULTS[path])
    if not any(k in raw["schedule"] for k in ("daily", "weekly", "monthly")):
        fill("schedule.daily", DEFAULTS["schedule.daily"])
    for name in raw["instruments"]:
        fill(f"instruments.{name}.cost_bp", DEFAULTS["cost_bp"])
    if versus is not None and "quantity" not in raw["hypothesis"]:
        raw["hypothesis"]["quantity"] = "active_return"
        # naming a benchmark asks whether it is beaten
        decided["hypothesis.quantity"] = chosen_by("hypothesis.benchmark")
    fill("hypothesis.quantity", DEFAULTS["hypothesis.quantity"])
    fill("hypothesis.direction", DEFAULTS["hypothesis.direction"])
    if versus is not None and raw["hypothesis"]["quantity"] == "active_return":
        # asked "does it beat SPY", the test judges the lead over SPY itself, not over SPY held at the rule's average
        path = "evaluation.net_leg.against"
        fill(path, "cash")
    for path in ("schedule.time", "execution.availability.cutoff_local", "cash.rate", "cash.short_borrow_bp",
                 "evaluation.useful_gain", "evaluation.nulls.draws", "evaluation.nulls.kind"):  # fmt: skip
        fill(path, DEFAULTS[path])
    if "baselines" not in raw["evaluation"]:
        fill("evaluation.baselines", list(DEFAULTS["evaluation.baselines"]))
        fill("evaluation.equal_weight.exposure", DEFAULTS["evaluation.equal_weight.exposure"])

    prices = _closes(frozen)
    names = [str(e) for e in universe["entities"]]
    closes = prices[prices["entity"].isin(names)]
    if closes.empty:
        raise _refuse("draft_other_data", "none of the instruments of the draft is in the frozen data")
    need = _sessions_needed(model["name"], str(model["version"]), params)
    own = _own_price(raw["schedule"]["time"], calendar, min(closes["valid_date"]), max(closes["valid_date"]))
    against = prices[prices["entity"] == versus]
    _fill_period(raw, decided, closes, calendar, need if own else need + 1, against)
    if raw["schedule"]["time"] == "close" and "close_margin" not in raw["schedule"]:
        coverable = _delays(closes, calendar)
        coverable = coverable[coverable <= MARGIN_MAX_MINUTES]
        fill("schedule.close_margin", math.ceil(coverable.max()) if len(coverable) else 0)

    asked = given_brief.get("asked_for")
    if asked is None:
        asked, decided["brief.asked_for"] = list(DEFAULTS["brief.asked_for"]), "default"
    raw |= {"schema": "quant-lab/strategy/v1", "id": idea_id, "family": idea_id}
    raw["brief"] = {**given_brief, "asked_for": asked, "decided": decided}
    raw["brief"].setdefault("reason", None)
    raw.setdefault("label", idea_id)
    raw.setdefault("question", "What does this rule earn after costs?")
    if lost := [k for k in said if not any(_under(p, k) or _under(k, p) for p in decided)]:
        raise _refuse("draft_incomplete", f"brief.decided names {lost[0]}, which the draft does not set")
    sheet = parse_sheet(raw, where="draft")
    _check_holds(sheet)
    sight = _sight(sheet, closes)
    if sight.stops and sight.total and sight.unseen == sight.total:
        why = "is not known yet" if sight.late else "is missing"
        raise _refuse(
            "prices_too_late" if sight.late else "prices_missing",
            f"at every decision a price the rule needs {why}, so it would never trade: {_way_out(sheet, closes, sight)}",
        )
    return sheet


def _frozen_path(path: str, frozen: Frozen) -> bool:
    return any(path == f"instruments.{n}.{k}" for n, block in frozen.instruments.items() for k in block)


def _own_data(raw: Mapping[str, Any], frozen: Frozen, calendar: str) -> None:
    """Refuse a draft that names other data than the frozen folder: the recap would describe another test."""

    def refuse(what: str) -> QuantLabError:
        return _refuse("draft_other_data", f"{what}: the data come from the frozen folder, leave it out")

    if "sources" in raw and raw["sources"] != frozen.sources:
        raise refuse("the draft names its own sources")
    if (c := raw.get("schedule", {}).get("calendar", calendar)) != calendar:
        raise refuse(f"the draft asks for the calendar {c} and the data are on {calendar}")
    for name, block in raw.get("instruments", {}).items():
        if name not in frozen.instruments:
            known = ", ".join(frozen.instruments)
            raise _refuse(
                "draft_other_data", f"no instrument class {name!r} in the frozen data; it holds {known}"
            )
        for k, v in block.items() if isinstance(block, Mapping) else ():
            if k in frozen.instruments[name] and v != frozen.instruments[name][k]:
                raise refuse(f"instruments.{name}.{k} is {v!r} in the draft")
    if "members" in raw.get("universe", {}):
        raise refuse("the draft asks for a list of members that changes with time")
    entities = (raw.get("universe", {}).get("static") or {}).get("entities", [])
    unknown = [str(e) for e in entities if e not in frozen.entities] if isinstance(entities, list) else []
    if unknown:
        raise _refuse("draft_other_data", f"no price was frozen for {', '.join(unknown[:NAMES_SHOWN])}")


def _asks_short(params: Mapping[str, Any], portfolio: Mapping[str, Any]) -> bool:
    """Whether the draft's own words ask for short positions: a side to sell short, or a short leg written."""

    def leg(rule: str, field: str) -> Any:
        block = portfolio.get(rule)
        return block.get(field) if isinstance(block, Mapping) else None

    return bool(
        "short_when" in params
        or leg("top_k", "short_k")
        or leg("quantile", "short") not in (None, "none")
        or leg("threshold", "short_below") is not None
        or "net" in portfolio
        or portfolio.get("long_only") is False
    )


def _draft_benchmark(raw: dict, frozen: Frozen) -> str | None:
    """The benchmark a draft names, written as the sheet names it, and refused when no price was frozen for it."""
    given = raw.get("hypothesis", {}).get("benchmark")
    if given is None:
        return None
    if isinstance(given, str):
        given = {"entity": given}
    given = raw["hypothesis"]["benchmark"] = {"instrument": next(iter(frozen.instruments)), **given}
    entity = given.get("entity")
    if entity not in frozen.entities:
        raise _refuse(
            "draft_other_data",
            f"no price was frozen for {entity}, which the rule must beat: freeze it with the others",
        )
    return entity


def _benchmark(sheet: StrategySheet) -> str | None:
    """The benchmark of a question such as "does it beat SPY"."""
    h = sheet.hypothesis
    return None if h is None or h.benchmark is None else h.benchmark.entity


def _fill_period(
    raw: dict, decided: dict, closes: pd.DataFrame, calendar: str, need: int, against: pd.DataFrame
) -> None:
    """The period, inside what the instruments' prices and the benchmark's (``against``) allow."""
    period = raw.setdefault("period", {})
    last = min(max(x["valid_date"]) for x in (closes, against) if len(x))
    if "end" not in period or _day(period["end"], "period.end") > last:
        period["end"], decided["period.end"] = last, "default"
    end = _day(period["end"], "period.end")
    usable = _first_usable(closes, closes["entity"].unique(), need)
    if usable is None or usable > end:
        have = int(closes[closes["valid_date"] <= end].groupby("entity").size().max()) if len(closes) else 0
        raise _refuse(
            "history_too_short",
            f"the signal needs {need} days of prices and there are {have} up to {end}: use a shorter window or more years",
        )
    if len(against):
        usable = max(usable, min(against["valid_date"]))
    if "start" not in period or _day(period["start"], "period.start") < usable:
        period["start"], decided["period.start"] = usable, "default"
    start = _day(period["start"], "period.start")
    if start > end:
        raise _refuse("bad_period", f"the test would start on {start}, after its last day of prices, {end}")
    period["start"], period["end"] = start.isoformat(), end.isoformat()
    if "as_of" not in period:
        period["as_of"], decided["period.as_of"] = (
            _as_of(pd.concat([closes, against]), end, calendar).isoformat(),
            "default",
        )


def write_sheet(sheet: StrategySheet, frozen: Frozen) -> Path:
    """Write the sheet in the frozen folder, where its sources resolve, and return its path. The name carries a
    hash of the content, so the sheet of an earlier recap is never replaced by another."""
    body = sheet.model_dump(mode="json", by_alias=True, exclude_unset=True)
    text = yaml.safe_dump(body, sort_keys=False, allow_unicode=True)
    path = frozen.folder / f"{sheet.id}-{hashlib.sha256(text.encode()).hexdigest()[:8]}.yaml"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


# --- the sheet in rows --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RecapRow:
    """One line of the recap: what is chosen, the choice, and who made it: ``you``, ``default``, or ``–`` when the
    sheet does not say or nobody chooses it. A line of several parts names those another one chose
    (``you; cash: default``)."""

    what: str
    choice: str
    by: str


class _Rows:
    """The rows of a sheet, and the paths they account for."""

    def __init__(self, sheet: StrategySheet) -> None:
        self.sheet = sheet
        self.decided = sheet.brief.decided if sheet.brief is not None else {}
        self.leaves = non_default_leaves(sheet)
        self.rows: list[RecapRow] = []
        self.said: set[str] = set()

    def by(self, *paths: str) -> By:
        """``you`` only when the record says so of every one of these paths: a choice is never lent to the person."""
        found, flat = set(), self._flat()
        for p in paths:
            said = {v for k, v in self.decided.items() if _under(k, p) or _under(p, k)}
            found |= said or {"unsaid" if any(_under(k, p) for k in flat) else "default"}
        return "you" if found == {"person"} else "default" if "default" in found else "–"

    def _flat(self) -> set[str]:
        """The leaves, a rule's parameters away from their own defaults among them."""
        out = set(self.leaves) - {_PARAMS}
        p = _rule_params(self.sheet)
        if p is None:
            return out | ({_PARAMS} & set(self.leaves))
        moved = (k for k, f in type(p).model_fields.items() if k != "define" and getattr(p, k) != f.default)
        return out | {f"{_PARAMS}.{k}" for k in moved}

    def add(
        self, what: str, choice: str, *paths: str, also: tuple[str, ...] = (), by: By | None = None
    ) -> None:
        self.rows.append(RecapRow(what, choice, self.by(*paths) if by is None else by))
        self.said |= {*paths, *also}

    def rest(self, silent: tuple[str, ...]) -> None:
        """Every value that is not at its default and that no row says."""
        for path, value in self.leaves.items():
            if not any(_under(path, p) for p in (*self.said, *silent)):
                text = json.dumps(value, ensure_ascii=False, sort_keys=True)
                self.add(f"Also set: `{path}`", text, path)


def _rule_params(sheet: StrategySheet):
    """The rule's parameters as the model reads them; None for another model."""
    m = sheet.signal.model
    return build_model(m.name, m.version, m.params).params if m.name == "rule" else None


def _signal_rows(sheet: StrategySheet) -> list[tuple[str, str, tuple[str, ...]]]:
    """``(what, in words, sheet paths)`` for each part of the signal, in the words of ``explain``."""
    said = rule_sentences(sheet)
    p = _rule_params(sheet)
    if p is None or not said:
        words = [s for x in explain_sheet(sheet).sections if x.block == "signal" for s in x.sentences]
        return [("Signal", words[0], ("signal.model",))]
    # a name the formulas use may be somebody else's choice
    define = (f"{_PARAMS}.define",) if sheet.signal.model.params.get("define") else ()
    if p.score is not None:
        return [("Ranking", " ".join(said), (f"{_PARAMS}.score", *define))]
    given = [f for f in ("long_when", "short_when", "exit_when") if getattr(p, f) is not None]
    conditions, holding = said[: len(given)], " ".join(said[len(given) :])
    what = {
        "long_when": "Buy",
        "short_when": "Sell short" if _sides(sheet)[1] else "Go to cash",
        "exit_when": "Leave",
    }
    rows = [(what[f], text, (f"{_PARAMS}.{f}", *define)) for f, text in zip(given, conditions, strict=True)]
    return [*rows, ("Hold", holding, (f"{_PARAMS}.hold", f"{_PARAMS}.hold_max"))]


def _formulas(sheet: StrategySheet) -> str | None:
    p = _rule_params(sheet)
    if p is None:
        return None
    return "; ".join(f"{f}: `{getattr(p, f)}`" for f in ("long_when", "short_when", "exit_when", "score")
                     if getattr(p, f) is not None)  # fmt: skip


def _named(sheet: StrategySheet) -> str:
    st = sheet.universe.static
    if st is None:
        return f"the members in series {sheet.universe.members.series_id}"
    return ", ".join(st.entities) if len(st.entities) <= NAMES_SHOWN else f"{len(st.entities)} instruments"


_RANKINGS = ("rank", "quantile", "top_k")


@dataclass(frozen=True)
class Positions:
    """The most a run can hold on each side: the share of the money, and the instruments (scores without ties)."""

    long: float
    short: float
    long_names: int
    short_names: int


class _EvenMarket:
    """Returns of one same volatility, for a constructor asked what it would hold."""

    def counted_returns(self, names, n):
        rows = [[0.01 * (-1) ** k] * len(names) for k in range(n)]
        return pd.DataFrame(rows, columns=list(names)), dict.fromkeys(names, n)


def _probes(rule: str, n: int, buys: bool, sells: bool, conditions: bool, levels: tuple[float, float]):
    """Scores that take a constructor to what it can hold: every count above and below, distinct and equal; the
    names left over have none."""
    counts = sorted({c for k in (0, 1, 2, 3, n // 2, n - 2, n - 1, n) if 0 <= (c := k) <= n})
    for up in counts:
        for down in {c for c in counts if up + c <= n} | {n - up}:
            flat = n - up - down
            if conditions:
                if (buys or not up) and (sells or not down):
                    yield [1.0] * up + [0.0] * flat + [-1.0] * down
                continue
            above, below = levels
            yield [above] * up + [below] * down
            yield [above + 1e-6 * i for i in range(up)] + [below - 1e-6 * i for i in range(down)]


@lru_cache(maxsize=256)
def _reach(portfolio, n: int, buys: bool, sells: bool, conditions: bool) -> Positions:
    """``Positions`` read off the constructor the run uses, on ``_probes`` and every number of names up to ``n``."""
    build = build_constructor(portfolio)
    t = portfolio.threshold
    # a score near the end of the scale on each side, or just past a threshold beyond it
    above = max(0.99, (t.long_above or 0.0) + 1.0) if t else 0.99
    below = min(-0.99, (t.short_below or 0.0) - 1.0) if t else -0.99
    most = [0.0, 0.0, 0, 0]
    slots = portfolio.rule == "slots"
    k = 0 if portfolio.top_k is None else portfolio.top_k.k + portfolio.top_k.short_k
    sizes = range(1, n + 1) if n <= 12 else sorted({m for m in (1, 2, 3, k, k + 1, n // 2, n) if 1 <= m <= n})
    for m in sizes:
        names = [f"n{i}" for i in range(m)]
        ctx = SimpleNamespace(universe=names, at=datetime(2000, 1, 3, tzinfo=UTC), market=_EvenMarket())
        for scores in _probes(
            portfolio.rule, m, buys, sells, conditions, (1.0, -1.0) if slots else (above, below)
        ):
            if slots:
                scores = [max(-1.0, min(1.0, x)) for x in scores]
            if portfolio.rule in _RANKINGS and len(set(scores)) < len(scores):
                continue  # tied names enter a ranking together or not at all: a corner no price ever gives
            held = build.construct(ctx, Prediction(dict(zip(names, scores, strict=False)))).weights.values()
            long, short = [x for x in held if x > 0], [-x for x in held if x < 0]
            now = (sum(long), sum(short), len(long), len(short))
            most = [max(a, b) for a, b in zip(most, now, strict=True)]
    return Positions(*most)


def positions(sheet: StrategySheet) -> Positions:
    """The most a run of the sheet can hold on each side, from its own constructor."""
    p, st = _rule_params(sheet), sheet.universe.static
    conditions = p is not None and p.score is None
    buys, sells = (p.long_when is not None, p.short_when is not None) if conditions else (True, True)
    return _reach(sheet.portfolio, 100 if st is None else len(st.entities), buys, sells, conditions)


def _sides(sheet: StrategySheet) -> tuple[bool, bool]:
    """Whether a run of the sheet can buy, and whether it can sell short."""
    most = positions(sheet)
    return most.long > 0, most.short > 0


def _held(sheet: StrategySheet) -> tuple[str, str]:
    """What a ranking buys and what it sells short, in words."""
    pf, st, most = sheet.portfolio, sheet.universe.static, positions(sheet)
    if pf.rule == "quantile":
        q = pf.quantile
        return (
            f"the {q.long} one of {q.n} equal groups by score",
            f"the {q.short} one of {q.n} equal groups by score",
        )
    if pf.rule == "top_k":
        every = st is not None and pf.top_k.k >= len(st.entities)
        long = "every instrument with a score" if every else _several(most.long_names, "highest score")
        return long, _several(most.short_names, "lowest score")
    if pf.rule == "threshold":
        t = pf.threshold
        return (f"the scores above {fmt_number(t.long_above or 0.0)}", f"the scores below {fmt_number(t.short_below or 0.0)}")  # fmt: skip
    if pf.rule == "rank":
        if has_short_leg(pf):
            return (
                "the instruments ranked above the middle, more for a higher rank",
                "those ranked below it, more for a lower rank",
            )
        return "every instrument with a score, more for a higher rank", ""
    return "the scores above 0, in proportion", "the scores below 0, in proportion"


def _several(n: int, what: str) -> str:
    return f"the {what}" if n == 1 else f"the {n} {what}s"


def _ranking_sentence(sheet: StrategySheet) -> str:
    """What is done with the scores, in one sentence."""
    p, (long, short) = _rule_params(sheet), _sides(sheet)
    lead = "The conditions give a score of 1, -1 or 0. " if p is not None and p.score is None else ""
    if sheet.portfolio.rule == "slots":
        return f"{lead}Hold an equal share of each instrument, times its score{'' if short else '; a score below 0 is cash'}."
    buys, sells = _held(sheet)
    if long and short:
        return f"{lead}Buy {buys}, and sell short {sells}."
    return f"{lead}Buy {buys}." if long else f"{lead}Sell short {sells}." if short else f"{lead}Hold nothing."


def _shared(sheet: StrategySheet, names: int) -> str:
    """How a side's money is shared between its instruments."""
    pf = sheet.portfolio
    if names < 2 or pf.rule not in ("quantile", "top_k", "threshold"):
        return ""
    return {
        "equal": ", in equal parts",
        "score": ", each by the size of its score",
        "inverse_vol": f", more in the calmer ones (by their volatility over {pf.vol_lookback} sessions)",
    }[pf.weighting]


def positions_words(sheet: StrategySheet) -> str:
    """What is held, on which side, with how much of the money: the figures are those of ``positions``."""
    pf, most, (long, short) = sheet.portfolio, positions(sheet), _sides(sheet)
    if not (long or short):
        return "holds nothing"
    p = _rule_params(sheet)
    conditions = p is not None and p.score is None
    if pf.rule == "slots":
        how = "bought or sold short" if long and short else "sold short" if short else "bought"
        if has_short_leg(pf) and not short:
            how += " (short positions are allowed, but the rule asks for none)"
        money = _percent(max(most.long, most.short))
        if not conditions:
            each = "" if _alone(sheet) else "an equal share for each instrument with a price, "
            return (
                f"{each}up to {money} of the money, by the size of the score, {how}; the rest stays in cash"
            )
        if _alone(sheet):
            return f"{money} of the money, {how}, else cash"
        return f"an equal share for each instrument with a price, {money} of the money in all, {how}; an unused share stays in cash"
    buys, sells = _held(sheet)
    # a cap leaves money out when too few names share it
    upto = "up to " if pf.max_weight is not None else ""
    parts = (
        [f"with {upto}{_percent(most.long)} of the money, buys {buys}{_shared(sheet, most.long_names)}"]
        if long
        else []
    )
    if short:
        parts.append(
            f"with {upto}{_percent(most.short)} of the money, sells short {sells}{_shared(sheet, most.short_names)}"
        )
    if pf.max_weight is not None and parts:
        parts.append(f"at most {_percent(pf.max_weight)} in one instrument")
    if has_short_leg(pf) and not short:
        parts.append(
            "short positions are allowed, but the rule asks for none"
            if conditions
            else "every instrument is bought, so none is left to sell short"
            if pf.rule == "top_k"
            else "none can be sold short with these instruments"
        )
    return "; ".join(parts)


def _direction(sheet: StrategySheet) -> tuple[str, str]:
    """The direction in words, and the path that settles whether short positions are held."""
    pf, p, (long, short) = sheet.portfolio, _rule_params(sheet), _sides(sheet)
    words = {
        (True, True): "buys and sells short",
        (True, False): "buys only",
        (False, True): "sells short only",
    }
    own = {
        "quantile": "portfolio.quantile.short",
        "top_k": "portfolio.top_k.short_k",
        "threshold": "portfolio.threshold.short_below",
    }
    if pf.long_only or pf.rule not in own:
        path = (
            f"{_PARAMS}.short_when" if short and p is not None and p.score is None else "portfolio.long_only"
        )
    else:
        path = own[pf.rule]
    if path == "portfolio.long_only" and short and pf.net is not None:
        path = "portfolio.net"  # a balance between two sides asks for both
    return words.get((long, short), "holds nothing"), path


def _check_holds(sheet: StrategySheet) -> None:
    """Refuse a portfolio that says nothing on these instruments: a ranking of one name, or a rule that can hold none."""
    if sheet.portfolio.rule in _RANKINGS and _alone(sheet):
        raise _refuse(
            "ranking_needs_names",
            f"portfolio.{sheet.portfolio.rule} ranks instruments against one another, and there is only one: write a rule "
            "with conditions (long_when, short_when) and slots, or give more instruments",
        )
    if not any(_sides(sheet)):
        raise _refuse(
            "never_trades",
            f"with these instruments, portfolio.{sheet.portfolio.rule} can hold nothing: use fewer groups, more instruments, "
            "or allow the side the signal asks for",
        )


def _sentence(sheet: StrategySheet) -> str:
    """The test in a few plain sentences, from the sheet alone."""
    parts = [text for _, text, _ in _signal_rows(sheet)]
    p = _rule_params(sheet)
    if sheet.portfolio.rule != "slots" or p is None or p.score is not None:
        parts.append(_ranking_sentence(sheet))
    return f"On {_named(sheet)}. {' '.join(parts)}"


def _years(sheet: StrategySheet) -> str:
    """The years tested, to one decimal under ten."""
    years = (sheet.period.end - sheet.period.start).days / 365.25
    if years < 1.0:
        return "less than a year"
    said = f"{years:.1f}".removesuffix(".0") if years < 10.0 else f"{years:.0f}"
    return f"{said} year{'' if said == '1' else 's'}"


def _percent(x: float) -> str:
    return f"{fmt_number(round(float(x) * 100.0, 10))} %"


def _trades(sheet: StrategySheet) -> str:
    """When a decision is taken, on which price, and when its orders are done, read off the run's own schedule."""
    sc, cal, rule = sheet.schedule, TradingCalendar(sheet.schedule.calendar), availability_rule(sheet)
    place = calendar_place(sc.calendar)
    seen: Counter = Counter()
    for d in decision_schedule(sheet):
        done = rule.first_tradable_session(d.at)
        seen[(d.at >= cal.close_utc(d.session), len(cal.sessions_in_range(d.session, done)) - 1)] += 1
    (own, wait), often = seen.most_common(1)[0]
    if sc.time != "close":
        at = f"at {sc.time} {place} time"
    elif sc.close_margin:
        at = f"{sc.close_margin} minutes after the close, once the day's price is known"
    else:
        at = f"at the close ({regular_close(sc.calendar, sheet.period.start, sheet.period.end).strftime('%H:%M')} {place} on a regular day)"
    if not own:
        at += " on the previous session's close"
    done = (
        "that session's close"
        if wait == 0
        else "the next session's close"
        if wait == 1
        else f"the close {wait} sessions later"
    )
    usual = "" if often == seen.total() else " (on a regular day)"
    return f"decided {at}, done at {done}{usual}"


_USEFUL = {"greater": "a gain", "less": "a shortfall", "two_sided": "a difference"}


def _useful(sheet: StrategySheet) -> str:
    h = sheet.hypothesis
    if h is None or h.quantity == "signal_link":
        return ""
    if effective_useful_gain(sheet) == 0.0:
        return f"; {_USEFUL[h.direction]} of any size counts"
    return f"; {_USEFUL[h.direction]} under {_percent(effective_useful_gain(sheet))} a year counts as nothing useful"


def _the_question(sheet: StrategySheet) -> str:
    """The question the test judges, in the words of the answer."""
    h = sheet.hypothesis
    if h is None:
        return "none, so the engine cannot conclude"
    if h.quantity == "signal_link":
        return LINK_QUESTION[0].lower() + LINK_QUESTION[1:]
    other = _benchmark(sheet) if h.quantity in ("active_return", "alpha") else "cash"
    if h.direction == "less":
        return f"does it do worse than {other}?"
    if h.direction == "two_sided":
        return f"does it differ from {other}?"
    return "does it make money, more than cash?" if other == "cash" else f"does it beat {other}?"


def _judged(sheet: StrategySheet) -> str:
    h = sheet.hypothesis
    if h is None:
        return "nothing: without a question put to it, the engine cannot conclude"
    leg, name = sheet.evaluation.net_leg, _benchmark(sheet)
    margin = f" plus {fmt_number(h.threshold)} a session" if h.threshold else ""
    if h.quantity == "signal_link":
        return explain_sheet(sheet).hypothesis_sentence.rstrip(".")
    if h.quantity == "alpha":
        return f"{name} held in proportion to the rule's market exposure{margin}{_useful(sheet)}"
    long, short = _sides(sheet)
    if h.quantity == "active_return":
        said = f"{name} held all the time{margin}"
        if leg.against == "equal_weight":
            said += (f"; or, when the rule holds on average {_percent(leg.exposure_threshold)} of the money more or less than "
                     f"all of it, {name} held at that average")  # fmt: skip
        return said + _useful(sheet)
    if leg.against != "equal_weight":
        return f"cash{margin}{_useful(sheet)}"
    over = f"more than {_percent(leg.exposure_threshold)} of the money on average"
    when = (f"what the rule buys less what it sells short is {over}" if long and short
            else f"the rule sells short {over}" if short else f"the rule holds {over}")  # fmt: skip
    same = (
        f"the same instrument{'' if _alone(sheet) else 's'} {'sold short' if short and not long else 'held'}"
    )
    return f"cash{margin}; or, when {when}, {same} all the time at that average{_useful(sheet)}"


def _alone(sheet: StrategySheet) -> bool:
    st = sheet.universe.static
    return st is not None and len(st.entities) == 1


def _beside(sheet: StrategySheet) -> str:
    ev = sheet.evaluation
    if not ev.baselines:
        return "nothing"
    if ev.baselines == ["equal_weight"] and ev.equal_weight.exposure == 1.0:
        return (
            "holding the same instrument all the time"
            if _alone(sheet)
            else "holding all the instruments in equal shares"
        )
    names = [b if isinstance(b, str) else "the same strategy without its text encoder" for b in ev.baselines]
    return ", ".join(names).replace(
        "equal_weight", f"the instruments in equal shares (exposure {ev.equal_weight.exposure})"
    )


def _cutoff_words(sheet: StrategySheet) -> str:
    return f"a decision from {sheet.execution.availability.cutoff_local} on is done a session later"


def _frequency(sheet: StrategySheet) -> tuple[str, str]:
    sc = sheet.schedule
    if sc.daily:
        return "every session", "schedule.daily"
    if sc.weekly is not None:
        return f"every {_DAY[sc.weekly]}", "schedule.weekly"
    return f"on the {sc.monthly} session of each month", "schedule.monthly"


def sheet_details(
    sheet: StrategySheet, *, silent: tuple[str, ...] = ()
) -> tuple[tuple[RecapRow, ...], tuple[RecapRow, ...]]:
    """Every setting in a row of its own, then the rows short enough to read at a glance (the report's first section
    shows these too), made from the same choices. ``silent``: paths the caller accounts for; any other value away from
    its default gets a row, in both."""
    r = _Rows(sheet)
    for what, said, paths in _signal_rows(sheet):
        r.add(what, said, *paths)
    if (exact := _formulas(sheet)) is not None:
        r.add("Exact formula", exact, by="–")
    r.said |= {"signal.model"}
    short = _sides(sheet)[1]
    direction, path = _direction(sheet)
    r.add("Direction", direction, path, also=("portfolio.long_only",))
    r.add("Money", positions_words(sheet), _rule_path(sheet), also=(f"portfolio.{sheet.portfolio.rule}",))
    r.add("Share of the money", _percent(sheet.portfolio.gross), "portfolio.gross",
          also=("portfolio.weighting",) if sheet.portfolio.rule in ("quantile", "top_k", "threshold") else ())  # fmt: skip
    for what, field in (
        ("Balance of the two sides", "net"),
        ("Cap on one instrument", "max_weight"),
        ("Weighting", "weighting"),
    ):
        value = getattr(sheet.portfolio, field)
        if value not in (None, "equal") and (
            field != "weighting" or sheet.portfolio.rule in ("quantile", "top_k", "threshold")
        ):
            r.add(what, value if isinstance(value, str) else _percent(value), f"portfolio.{field}")
    st = sheet.universe.static
    versus = _benchmark(sheet)
    beside = ""
    if st and versus and versus not in st.entities:
        ours = r.by("universe.static.entities") == "default"  # the draft did not say whether it is bought too
        more = ", not bought; to buy it too, list it among the instruments" if ours else ""
        beside = f" ({versus}: only to compare{more})"
    r.add("Instruments", f"{', '.join(st.entities)}{beside}" if st else _named(sheet),
          "universe.static.entities" if st else "universe.members")  # fmt: skip
    r.add("From", sheet.period.start.isoformat(), "period.start")
    r.add("To", f"{sheet.period.end.isoformat()} ({_years(sheet)})", "period.end")
    often, path = _frequency(sheet)
    r.add("Decides", often, path)
    r.add("Trades", _trades(sheet), "schedule.time" if sheet.schedule.time != "close" else "schedule.close_margin",
          also=("schedule.time", "execution.availability"))  # fmt: skip
    delay, a = "execution.availability", sheet.execution.availability
    if a != type(a)():
        said, paths = [], []
        if a.cutoff_local != "close":
            said.append(_cutoff_words(sheet))
            paths.append(f"{delay}.cutoff_local")
        if a.lag_sessions:  # the day an order is done, in the row above, has it already
            said.append(f"every order waits {_plural(a.lag_sessions, 'session')}, counted in the row above")
            paths.append(f"{delay}.lag_sessions")
        r.add("Delay", "; ".join(said), *paths)
    several = len(sheet.instruments) > 1
    for name, c in sheet.instruments.items():
        cost = (
            "none: results are before costs"
            if not c.cost_bp
            else f"{_percent(c.cost_bp / 1e4)} of each trade"
        )
        r.add(f"Costs ({name})" if several else "Costs", cost, f"instruments.{name}.cost_bp")
    if short:
        r.add(
            "Selling short costs",
            f"{_percent(sheet.cash.short_borrow_bp / 1e4)} a year",
            "cash.short_borrow_bp",
        )
    if sheet.portfolio.gross > 1.0:
        r.add("Borrowing costs", f"{_percent(sheet.cash.financing_spread_bp / 1e4)} a year above what cash earns",
              "cash.financing_spread_bp")  # fmt: skip
    rate = sheet.cash.rate
    r.add("Cash earns", "nothing" if rate is None else f"the rate in series {rate.series_id}", "cash.rate")
    h = sheet.hypothesis
    asked = [f"hypothesis.{f}" for f in ("quantity", *(("benchmark",) if _benchmark(sheet) else ()),
             *(("direction",) if h is not None and h.direction != "greater" else ()))]  # fmt: skip
    r.add("The question", _the_question(sheet), *asked, also=("hypothesis",))
    r.add(
        "Judged against",
        _judged(sheet),
        *asked,
        also=("evaluation.net_leg.exposure_threshold", "evaluation.net_leg.against"),
    )
    r.add("Useful from", f"{_percent(effective_useful_gain(sheet))} a year", "evaluation.useful_gain")
    r.add("Shown beside", _beside(sheet), "evaluation.baselines", also=("evaluation.equal_weight.exposure",))
    draws = sheet.evaluation.nulls.draws
    r.add(
        "Shuffle test", "not run" if draws is None else f"run, {draws} draws asked", "evaluation.nulls.draws"
    )
    named = ("schema", "id", "label", "question", "description", "schedule.calendar")
    r.rest((*named, *(("family",) if sheet.family == sheet.id else ()), *silent))
    b = sheet.brief
    if b is not None:
        r.add("Economic reason", "none given" if b.reason is None else f"“{b.reason}”", by="–")
        r.add("You will see", ", ".join(METRIC_WORDS[m] for m in b.asked_for), "brief.asked_for")
    return tuple(r.rows), tuple(_short_rows(sheet, r))


def _rule_path(sheet: StrategySheet) -> str:
    """The setting that says which instruments a portfolio rule holds."""
    rule = sheet.portfolio.rule
    main = {"quantile": "n", "top_k": "k"}.get(rule)
    if rule == "threshold":
        main = "long_above" if sheet.portfolio.threshold.long_above is not None else "short_below"
    return f"portfolio.{rule}" + (f".{main}" if main else "")


def _by_parts(*parts: tuple[str, str]) -> str:
    """Who chose a row made of ``(name, by)`` parts: the first part's, then in brackets the parts that differ."""
    first = parts[0][1]
    others: dict[str, list[str]] = {}
    for name, by in parts:
        if by != first and name not in others.setdefault(by, []):
            others[by].append(name)
    said = "; ".join(f"{_and(names)}: {by}" for by, names in others.items())
    return f"{first} ({said})" if said else first


def _and(names: list[str]) -> str:
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


def _window(text: str) -> str:
    """A named piece of a formula by its only window ("20 days"), else by its text."""
    windows = set(re.findall(r"(\d+)\s*\)", text))
    return f"{windows.pop()} days" if len(windows) == 1 else f"`{' '.join(text.split())}`"


def _signal_parts(sheet: StrategySheet, r: _Rows) -> list[tuple[str, str]]:
    """Who chose each part of a rule; a named piece of a formula apart, by its own text."""
    p = _rule_params(sheet)
    names = {"score": "ranking", "long_when": "buy", "short_when": "sell short" if _sides(sheet)[1] else "go to cash",
             "exit_when": "leave"}  # fmt: skip
    parts = [(name, r.by(f"{_PARAMS}.{f}")) for f, name in names.items() if getattr(p, f) is not None]
    define = sheet.signal.model.params.get("define") or {}
    parts += [(_window(str(text)), r.by(f"{_PARAMS}.define.{name}")) for name, text in define.items()]
    if p.score is None:
        parts.append(("holding", r.by(f"{_PARAMS}.hold")))
    if p.hold != "none":
        parts.append((f"{p.hold_max} sessions", r.by(f"{_PARAMS}.hold_max")))
    return parts


def _short_rows(sheet: StrategySheet, r: _Rows) -> Iterator[RecapRow]:
    """The rows of ``r`` said shorter: related settings share a row, and what the sentence says is not said again."""
    full = {x.what: x for x in r.rows}

    def by(**parts: str) -> str:
        return _by_parts(*((k.replace("_", " "), full[what].by) for k, what in parts.items() if what in full))

    exact = _formulas(sheet)
    if exact is not None:
        yield RecapRow("Signal", exact, _by_parts(*_signal_parts(sheet, r)))
    else:
        m = sheet.signal.model
        yield RecapRow("Signal", f"model {m.name} {m.version}", full["Signal"].by)
    side = "selling short" if _sides(sheet)[1] else "buying only"
    held = [
        ("positions", full["Money"].by),
        (side, full["Direction"].by),
        ("share of the money", full["Share of the money"].by),
    ]
    held += [(name, full[what].by) for name, what in (("balance", "Balance of the two sides"), ("cap", "Cap on one instrument"),
                                                      ("weighting", "Weighting")) if what in full]  # fmt: skip
    yield RecapRow("Positions", full["Money"].choice, _by_parts(*held))
    yield full["Instruments"]
    yield RecapRow("Period", f"{full['From'].choice} to {full['To'].choice}", by(start="From", end="To"))
    often, when = full["Decides"].choice, full["Trades"].choice
    # the sessions an order waits are in ``when`` already
    delay = f"; {_cutoff_words(sheet)}" if sheet.execution.availability.cutoff_local != "close" else ""
    yield RecapRow("Trades", f"{often}, {when}{delay}", by(frequency="Decides", time="Trades", delay="Delay"))
    costs = [x for x in r.rows if x.what.startswith("Costs")]
    said = [x.choice if len(costs) == 1 else f"{x.what[7:-1]}: {x.choice}" for x in costs]
    parts = [("costs" if len(costs) == 1 else x.what[7:-1], x.by) for x in costs]
    if (short := full.get("Selling short costs")) is not None:
        said.append(f"selling short costs {short.choice}")
        parts.append(("selling short", short.by))
    if (loan := full.get("Borrowing costs")) is not None:
        said.append(f"borrowing costs {loan.choice}")
        parts.append(("borrowing", loan.by))
    said.append(f"cash earns {full['Cash earns'].choice}")
    yield RecapRow("Costs and cash", "; ".join(said), _by_parts(*parts, ("cash", full["Cash earns"].by)))
    yield full["The question"]
    yield RecapRow("Compared with", f"{full['Judged against'].choice}; shown beside: {full['Shown beside'].choice}",
                   by(judgement="Judged against", useful_gain="Useful from", shown_beside="Shown beside"))  # fmt: skip
    yield from (x for x in r.rows if x.what.startswith("Also set"))
    yield from (full[x] for x in ("Economic reason", "You will see") if x in full)


# --- the recap ----------------------------------------------------------------------------------------------


def expected_minutes(sheet: StrategySheet) -> float:
    """The minutes a run should take for one instrument on 4 cores, without a shuffle test, by its decisions."""
    return (RUN_SECONDS_TO_START + RUN_SECONDS_PER_DECISION * len(decision_schedule(sheet))) / 60.0


def _time_words(sheet: StrategySheet) -> str:
    """A cautious figure, rounded up; what was not measured is said to take longer, without a figure."""
    minutes = math.ceil(expected_minutes(sheet))
    longer = [what for what, applies in (("several instruments", not _alone(sheet)),
                                         ("the shuffle test", sheet.evaluation.nulls.draws is not None)) if applies]  # fmt: skip
    said = f"about {_plural(minutes, 'minute')}"
    return f"{said}, and longer for {' and '.join(longer)}" if longer else said


def _shuffle_line(sheet: StrategySheet, by: str) -> str:
    draws, null = sheet.evaluation.nulls.draws, main_null(sheet)
    said = "not run" if draws is None else f"asked, {draws} draws"
    if by == "you":
        said += " (your choice)"
    if null == "time_shift" and not (plan := time_shift_plan(sheet, nominal=True)).reachable:
        said += f"; it needs about {_plural(math.ceil(plan.years_needed), 'year')} here, so lucky timing cannot be ruled out"
    return f"Shuffle test ({SHUFFLE_WORDS[null]}): {said}."


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _luck_line(sheet: StrategySheet, c: CanConclude, tries: int | None) -> str:
    """``can_conclude`` in one plain sentence, on its own figures."""
    h = sheet.hypothesis
    if h is None:
        return "Without a question put to the engine, this run cannot tell a gain from luck."
    if c.bar_needed is None:
        return "How far the result can be told apart from luck is known only after the run."
    counted = (
        "if this is the only try" if tries is None else f"and {tries} {'try' if tries == 1 else 'tries'}"
    )
    bar = fill("{{ bar_needed | num }}", {"bar_needed": c.bar_needed})
    level = {
        "greater": f"of about {bar}",
        "less": f"below about -{bar}",
        "two_sided": f"beyond about ±{bar}",
    }
    return (f"To be told apart from luck, over {_years(sheet)}{',' if tries is None else ''} {counted}: a Sharpe ratio "
            f"{level[h.direction]} (gain a year divided by its volatility).")  # fmt: skip


@dataclass(frozen=True)
class Recap:
    """What a run of ``sheet`` would do, for a person to accept or not. ``try_number`` is the count of tries of
    the idea with this one in it, ``None`` when it cannot be known; ``new_try`` whether this one adds to it.
    ``rows``, ``lines`` and ``notes`` are what the Markdown shows; ``details`` has every setting in a row of its own,
    and ``can_conclude`` the whole sentence that the last of ``lines`` shortens.
    ``warning``: what must be read before the table (a rule that often cannot be computed), or None.
    ``sheet_hash`` and ``frozen_sha256`` name the test described."""

    sentence: str
    warning: str | None
    rows: tuple[RecapRow, ...]
    details: tuple[RecapRow, ...]
    lines: tuple[str, ...]
    data: tuple[dict[str, Any], ...]
    notes: tuple[str, ...]
    can_conclude: str | None
    try_number: int | None
    new_try: bool | None
    minutes: float
    sheet_hash: str
    frozen_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "rows": [asdict(r) for r in self.rows],
                "details": [asdict(r) for r in self.details], "lines": list(self.lines), "data": [dict(d) for d in self.data],
                "notes": list(self.notes), "question": QUESTION}  # fmt: skip

    def to_markdown(self) -> str:
        from quant_lab.report.backtest import Bullets, Para, Table, to_markdown

        missing = [d for d in self.data if not d["found"]]
        found = [d for d in self.data if d["found"]]
        rows = [[d["asked"], "yes" if d["found"] else "no", d["from"], d["period"]]
                for d in (*missing, *found[:COVERAGE_SHOWN])]  # fmt: skip
        if len(found) > COVERAGE_SHOWN:
            rows.append([f"{len(found) - COVERAGE_SHOWN} more", "yes", "", ""])
        blocks: list[Any] = [
            Table(["", "Choice", "Decided by"], [[r.what, r.choice, r.by] for r in self.rows])
        ]
        if len(self.data) == 1 and found and not found[0]["note"] and not found[0]["missing_sessions"]:
            d = found[0]
            blocks.append(Para(f"Prices: {d['from']}, {d['period']}."))
        else:
            blocks.append(Table(["Prices needed", "Found", "From", "Period"], rows))
        blocks += [Para(x) for x in self.lines]
        if self.notes:
            blocks.append(Bullets(list(self.notes)))
        if self.warning:
            blocks.insert(0, Para(f"Warning: {self.warning}"))
        head = to_markdown([Para(self.sentence)]).strip()
        return f"**{head}**\n\n{to_markdown(blocks)}\n{DETAILS}\n\n{QUESTION}\n"


def recap(
    sheet: StrategySheet,
    frozen: Frozen,
    *,
    ledger: str | Path | Literal[False] | None = None,
    usual_ledger: bool = False,
) -> Recap:
    """The recap of ``sheet`` on ``frozen``. ``usual_ledger``: the ledger read is the caller's usual one (a server that keeps
    its own), so nothing is said of the home directory's. ``ledger`` as for a run: a directory, ``None`` for the default one,
    ``False`` for none (the try number is then unknown). It writes nothing.

    ``[recap_other_data]`` for a sheet that does not read the frozen folder, ``[sheet_invalid]`` with its
    ``problems`` for one the engine would refuse, ``[frozen_changed]`` for a folder that moved."""
    frozen = _verified(frozen)
    _same_data(sheet, frozen)
    _check_holds(sheet)
    catalog = build_sheet_catalog(sheet, frozen.folder)
    v = validate_sheet(sheet, catalog=catalog, ledger=False)
    if not v.checked_catalog and v.ok:
        raise _refuse("sheet_invalid", "the frozen data could not be checked against the sheet")
    if not v.ok:
        what = "; ".join(f"{p.path}: {p.message}" for p in v.errors[:3])
        err = _refuse("sheet_invalid", f"this test cannot run: {what}")
        err.problems = tuple(v.errors)
        raise err
    prices = _closes(frozen)
    closes = prices[prices["entity"].isin(sheet.universe.static.entities)]
    read = prices[prices["entity"].isin([*sheet.universe.static.entities, _benchmark(sheet)])]
    as_of = _as_of(read, sheet.period.end, sheet.schedule.calendar)
    silent = ["sources", *(f"instruments.{n}.{k}" for n, block in frozen.instruments.items() for k in block)]
    if sheet.period.as_of == as_of:
        silent.append("period.as_of")
    details, rows = sheet_details(sheet, silent=tuple(silent))
    number, new, words, more = _try(sheet, catalog, ledger, usual_ledger)
    tried = RecapRow("Try", words, "–")
    shuffle = next(x.by for x in details if x.what == "Shuffle test")
    concluded = v.can_conclude if number is None else can_conclude_after(sheet, number, not new)
    lines = [_shuffle_line(sheet, shuffle), f"Time to run: {_time_words(sheet)}."]
    if (gross := sheet.portfolio.gross) > GROSS_RISK_FROM:
        lines.insert(
            0,
            f"Risk: with {fmt_number(gross)} times the money, a move of {fmt_number(round(100.0 / gross, 1))} % against it loses everything.",
        )
    if concluded is not None:
        lines.append(_luck_line(sheet, concluded, number))
    sight = _sight(sheet, closes)
    late = _late_words(sheet, closes, sight)
    first = (
        late
        if (sight.stops or sight.late < sight.unseen)
        and sight.unseen >= BLIND_SHARE_FIRST * max(sight.total, 1)
        else None
    )
    full_text = None if concluded is None else concluded.text
    if full_text is not None and number is None:
        full_text += " The tries of this idea are not counted here; every other try raises these figures."
    return Recap(
        sentence=_sentence(sheet),
        warning=first,
        rows=(*rows, tried),
        details=(*details, tried, RecapRow("Time to run", _time_words(sheet), "–")),
        lines=tuple(lines),
        data=tuple(_coverage(sheet, frozen)),
        notes=(
            *_data_notes(sheet, frozen, closes),
            *([late] if late and not first else []),
            *more,
            *(f"Not settled: {q.question}" for q in v.questions),
        ),
        can_conclude=full_text,
        try_number=number,
        new_try=new,
        minutes=expected_minutes(sheet),
        sheet_hash=sheet_hash(sheet),
        frozen_sha256=frozen.sha256,
    )


def _same_data(sheet: StrategySheet, frozen: Frozen) -> None:
    def refuse(what: str) -> QuantLabError:
        return _refuse("recap_other_data", f"{what}: the recap would not describe the test that runs")

    if {k: s.model_dump(mode="json", exclude_unset=True) for k, s in sheet.sources.items()} != frozen.sources:
        raise refuse("the sheet's sources are not the frozen folder's")
    if set(sheet.instruments) != set(frozen.instruments):
        raise refuse("the sheet's instrument classes are not the frozen folder's")
    for name, block in frozen.instruments.items():
        have = sheet.instruments[name].model_dump(mode="json")
        # a series the folder holds and the sheet leaves out (its dividends) changes the test too
        if any(have.get(k) != v for k, v in block.items()):
            raise refuse(f"instruments.{name} does not read the frozen folder as it is written")
    if sheet.schedule.calendar != _calendar(frozen):
        raise refuse("the sheet's calendar is not the frozen data's")
    st = sheet.universe.static
    if st is None or not {*st.entities, _benchmark(sheet) or st.entities[0]} <= set(frozen.entities):
        raise refuse("the sheet's instruments are not all in the frozen folder")


OTHER_LEDGER = (
    "The usual ledger holds earlier tries of this idea, and this count reads another one: they are not in it."
)
EMPTY_LEDGER = "The ledger of tries is empty: if tries were made elsewhere, or in a session whose files are gone, they are not counted."
"""What makes a count of tries too low, said where the count is shown."""


def _tried_in_the_usual_ledger(family: str | None) -> bool:
    """Whether the home ledger holds runs of this idea: said beside a count read in another ledger. A server that keeps its
    own ledger has none there, and hears nothing."""
    try:
        return bool(
            family_variant_keys(SearchLedger(Path.home() / ".quant-lab" / "ledger").entries(), family)
        )
    except (QuantLabError, OSError, UnicodeDecodeError, RuntimeError):
        return False


def _count_note(result, usual_ledger: bool = False) -> str | None:
    """Why the count of tries a run stored may be too low, or None: more tests in its ledger than in its idea, tries of
    the idea in the usual ledger when the run used another (``ledger_not_default``), or a ledger that held nothing before."""
    counts = (result.search or {}).get("counts")
    if not counts:
        return None
    said, whole = [], counts["ledger_variants"]
    if counts.get("family") is not None and whole > counts["family_variants"]:
        said.append(f"{whole} tests in all were recorded in this ledger at the run: a try of this idea under another name "
                    "is not in its count.")  # fmt: skip
    apart = any(d.code == "ledger_not_default" for d in result.disclosures)
    if apart and not usual_ledger and _tried_in_the_usual_ledger(counts.get("family")):
        said.append(OTHER_LEDGER)
    elif counts["ledger_runs"] == 1:
        said.append("It was the first test in this ledger: if tries were made elsewhere, or in a session whose files are "
                    "gone, they are not counted.")  # fmt: skip
    return " ".join(said) or None


def _try(
    sheet: StrategySheet, catalog, ledger, usual_ledger: bool = False
) -> tuple[int | None, bool | None, str, list[str]]:
    """``(number, new, words, notes)`` from the ledger, keyed as the run will be (``search.variant_key``)."""
    if ledger is False:
        return None, None, "not counted: no ledger is read", []
    try:
        entries = SearchLedger(ledger).entries()
    except (QuantLabError, OSError, UnicodeDecodeError) as e:
        code = e.code if isinstance(e, QuantLabError) else type(e).__name__
        return None, None, f"unknown: the ledger of tries could not be read ({code})", []
    if ledger_chain_broken(entries):
        return None, None, "unknown: the ledger of tries was changed by hand or cut (ledger_chain_broken)", []
    m = sheet.signal.model
    code = model_code_version(build_model(m.name, m.version, m.params))
    data = inputs_snapshot_id(collect_inputs(catalog))
    keyed = keyed_sheet(sheet, entries)
    key = variant_key(
        SimpleNamespace(
            variant_hash=variant_hash(keyed),
            data_fingerprint=data,
            model_code_version={str(k): None if v is None else str(v) for k, v in code.items()},
            replay_sha256=None,
        )
    )
    family = effective_family(sheet)
    seen = family_variant_keys(entries, family)
    number, new = len(seen | {key}), key not in seen
    of = "in the whole ledger" if family is None else "of this idea"
    whole = len(family_variant_keys(entries, None) | {key})
    beside = f"; {whole} tests in all recorded here" if family is not None and whole > number else ""
    same = rename_hash(keyed)
    others = sorted({e.family or e.sheet_id for e in entries if e.kind == "start" and e.rename_hash == same
                     and e.data_fingerprint == data and (e.family or e.sheet_id) != family})  # fmt: skip
    notes = [f"This same test was already run under another name ({others[0]}): its tries are not in this count."
             ] if others and family is not None else []  # fmt: skip
    if not usual_ledger and not is_home_ledger(ledger or None) and _tried_in_the_usual_ledger(family):
        notes.append(OTHER_LEDGER)
    elif not any(e.kind == "start" for e in entries):
        notes.append(EMPTY_LEDGER)
    if new:
        return number, True, f"{_ordinal(number)} {of}{beside}", notes
    tries = "1 try" if number == 1 else f"{number} tries"
    return number, False, f"already started: it adds none to the {tries} {of}{beside}", notes


def _ordinal(n: int) -> str:
    end = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{end}"


def _coverage(sheet: StrategySheet, frozen: Frozen) -> Iterator[dict[str, Any]]:
    used = {*sheet.universe.static.entities, _benchmark(sheet)}
    for c in frozen.coverage:
        if c.found and c.entity not in used:
            continue
        kind, _, code = c.origin.partition(":")
        origin = {"file": "your file", "store": "the store", "live": "read live"}.get(kind, kind)
        yield {
            "asked": c.asked if c.entity in (None, c.asked) else f"{c.asked} ({c.entity})",
            "found": c.found,
            "from": (f"{origin} ({code})" if code else origin) if c.found else "",
            "period": f"{c.first} to {c.last}" if c.found else (c.note or ""),
            "sessions": c.sessions,
            "missing_sessions": c.missing_sessions,
            "note": c.note,
        }


def _as_sentence(note: str) -> str:
    return f"{note[:1].upper()}{note[1:].rstrip('.')}."


def _data_notes(sheet: StrategySheet, frozen: Frozen, closes: pd.DataFrame) -> Iterator[str]:
    """One line for each thing about the data that changes how the result reads."""
    used = set(sheet.universe.static.entities)
    start, end = sheet.period.start, sheet.period.end
    yield from map(_as_sentence, frozen.notes)
    m = sheet.signal.model
    need = _sessions_needed(m.name, m.version, m.params)
    if not _own_price(sheet.schedule.time, sheet.schedule.calendar, start, end):
        need += 1  # the day's own price comes after the decision
    usable = _first_usable(closes, used, need)
    last = "" if end != max(closes["valid_date"]) else f" It ends on {end}, the last day of prices."
    if usable is not None and start == usable:
        first = min(closes["valid_date"])
        yield (f"The test starts on {start}, the first day the signal can be computed: prices start on {first} and "
               f"it needs {need} of them.{last}")  # fmt: skip
    elif last:
        yield last.strip()
    versus = _benchmark(sheet)
    reach = {c.entity: (c.first, c.last) for c in frozen.coverage if c.found}.get(versus)
    if reach is not None and versus not in used:
        if start == reach[0] and usable is not None and usable < start:
            yield f"The test starts on {start}, the first day of prices of {versus}, which it is compared with."
        if end == reach[1] and end < max(closes["valid_date"]):
            yield f"The test ends on {end}, the last day of prices of {versus}, which it is compared with."
    if usable is None or usable > start:
        yield f"The signal cannot be computed before {usable or 'the end'}: the test holds cash until then."
    stale = sheet.universe.delisting
    cal = TradingCalendar(sheet.schedule.calendar)
    for c in frozen.coverage:
        if not c.found:
            yield f"{c.asked} was not found, and the test runs without it: {c.note or 'no reason given'}."
            continue
        if c.entity not in used and c.entity != versus:
            yield f"{c.entity} is in the data and is not part of this test."
            continue
        if c.missing_sessions:
            days = "1 day has" if c.missing_sessions == 1 else f"{c.missing_sessions} days have"
            yield f"{c.entity}: {days} no price between {c.first} and {c.last}."
        if c.note:
            yield f"{c.entity}: {c.note}"
        if c.entity not in used:
            continue  # the benchmark: held, not traded by the rule
        own = _first_usable(closes, [c.entity], need)
        if len(used) > 1 and (own is None or own > start):
            yield (
                f"{c.entity} joins the test on {own}."
                if own
                else f"{c.entity} has too few prices to join the test."
            )
        if (
            c.last is not None
            and c.last < end
            and len(cal.sessions_in_range(c.last, end)) > stale.stale_sessions
        ):
            r = stale.delisting_return
            yield (f"{c.entity} has no price after {c.last}: a position held then is closed with an assumed return of "
                   f"{_percent(r.long)} if bought, {_percent(r.short)} if sold short.")  # fmt: skip
    p = _rule_params(sheet)
    if p is not None and p.score is not None and sheet.portfolio.rule == "slots":
        yield (
            "Each instrument is held at its score times its share: a score beyond 1 or -1 stops the run, and a small "
            "one holds almost nothing."
        )


@dataclass(frozen=True)
class _Sight:
    """What the decisions know of the prices the signal reads. ``total`` counts each instrument at each decision it has
    a history for; ``unseen`` those where no condition (or score) can be computed, ``late`` the part of them where every
    price exists but one is not known yet, ``partly`` those where one condition can be computed and another not;
    ``wait`` the longest minutes from the last close to the prices needed. ``stops``: nothing is then held (a rule that
    keeps no position, or a score)."""

    total: int
    unseen: int
    late: int
    partly: int
    wait: int
    stops: bool


def _sight(sheet: StrategySheet, closes: pd.DataFrame) -> _Sight:
    m, p = sheet.signal.model, _rule_params(sheet)
    need = _sessions_needed(m.name, m.version, m.params)
    texts = [] if p is None else [t for t in (p.long_when, p.short_when, p.score) if t]
    reads = [np.array(sorted(sessions_read(parse_rule(t)))) for t in texts] or [np.array([0])]
    cal = TradingCalendar(sheet.schedule.calendar)
    sessions = cal.sessions_in_range(min(closes["valid_date"]), max(closes["valid_date"]))
    where = {d: i for i, d in enumerate(sessions)}
    closed = np.array([cal.close_utc(d).timestamp() for d in sessions])
    at = np.array([d.at.timestamp() for d in decision_schedule(sheet)])
    last = np.searchsorted(closed, at, side="right") - 1  # the last session closed by each decision
    total = unseen = late = partly = 0
    wait = 0.0
    for _, g in closes.groupby("entity"):
        known = np.full(len(sessions), np.inf)  # inf: no price at all
        spots = np.array([where[d] for d in g["valid_date"]])
        known[spots] = [k.timestamp() for k in g["known_at"]]
        if len(spots) < need:
            continue
        has = (last >= np.sort(spots)[need - 1]) & (last <= spots.max())
        i, t = last[has], at[has]
        if not len(i):
            continue
        needed = np.array([known[np.maximum(i[:, None] - back, 0)].max(axis=1) for back in reads])
        blind = needed > t
        none = blind.all(axis=0)
        soonest = needed.min(axis=0)
        waits = none & np.isfinite(soonest)
        total += len(i)
        unseen += int(none.sum())
        late += int(waits.sum())
        partly += int((blind.any(axis=0) & ~none).sum())
        if waits.any():
            wait = max(wait, float((soonest - closed[i])[waits].max()) / 60.0)
    return _Sight(total, unseen, late, partly, math.ceil(round(wait, 6)), p is not None and p.hold == "none")


def _way_out(sheet: StrategySheet, closes: pd.DataFrame, sight: _Sight) -> str:
    """What makes the rule computable, each tried on the data before it is offered."""
    if not sight.late:
        return "use a shorter window, or prices without a missing day"
    out = []
    sc = sheet.schedule
    if sight.wait <= MARGIN_MAX_MINUTES:
        out.append(f"`schedule.close_margin: {sight.wait}` (with `schedule.time: close`) waits for the price")
    else:
        close = regular_close(sc.calendar, sheet.period.start, sheet.period.end)
        hour = f"{max(close.hour - 1, 0):02d}:{close.minute:02d}"
        other = sheet.model_copy(update={"schedule": sc.model_copy(update={"time": hour, "close_margin": 0})})
        tried = _sight(other, closes)
        if tried.unseen < BLIND_SHARE_FIRST * tried.total:
            when = "the next day" if sc.daily else "the same day"
            out.append(f'`schedule.time: "{hour}"` decides {when} at {hour}, on the price of the day before')
    p = _rule_params(sheet)
    if p is not None and p.score is None:
        out.append(
            "`hold: until_opposite` keeps a position through such a day and reads the price at a later decision"
        )
    return "; or ".join(out) or "use prices known sooner"


def _late_words(sheet: StrategySheet, closes: pd.DataFrame, sight: _Sight) -> str | None:
    """A line on the decisions that cannot compute their signal, None when there is none."""
    if not sight.unseen:
        if not sight.partly:
            return None
        share = f"{100.0 * sight.partly / sight.total:.1f} % of the decisions ({sight.partly:,} of {sight.total:,})"
        return f"At {share} one of its conditions cannot be computed, for a price missing or not known yet, and counts as not met."
    n = sight.unseen
    why = (
        "is not known yet"
        if sight.late == n
        else "is not known yet or missing"
        if sight.late
        else "is missing"
    )
    if sight.late < n:
        why += " (a day that has no price leaves every window over it unknown)"
    share = f"{100.0 * n / sight.total:.1f} % of the decisions ({n:,} of {sight.total:,})"
    if sight.stops:
        effect = f"so the signal cannot be computed there and nothing is held. What helps: {_way_out(sheet, closes, sight)}"
    elif _rule_params(sheet) is None:
        effect = "so the price before is used"
    elif sight.late == n:
        effect = "so a signal of that day is seen at a later decision"
    else:
        effect = "so a position is kept there, and a new signal can be missed"
    return f"At {share} a price the signal needs {why}, {effect}."


# --- the short answer ---------------------------------------------------------------------------------------


def _with_plain(step: Mapping[str, Any]) -> dict[str, Any]:
    """A step as the engine wrote it; one written before steps had ``plain`` reads out its action and its reason."""
    return {"plain": f"{step['action']}: {step['why']}", **step}


def short_answer(run_dir: str | Path, *, usual_ledger: bool = False) -> dict[str, Any]:
    """What to say first of a completed run, every figure as the engine stored it.

    ``warning`` (one sentence to say before any figure: a look-ahead test that failed, a bankruptcy, a run that cannot
    be judged or was not recorded; else None), ``asked`` (the metrics of ``brief.asked_for``: ``metric``, ``label``, ``value``, and ``text`` to read out),
    ``worst_fall``, ``questions`` (does it make money, does it beat what it is compared with: each
    ``{id, question, answer, text}``, in the order to say them), ``rebuilt`` (the sentence to say with them when an older result answered in one line and they are worked out again
    from its stored figures, else None), ``gain`` (the line as stored) and ``conclusion`` (the
    engine's sentences), ``try_number`` (the tries of the idea
    counted at the run, None when it was not recorded), ``count_note`` (why that count may be too low, to say with it;
    else None; ``usual_ledger`` as for ``recap``), ``next`` (``conclusion.next``, ``plain`` being the
    sentence to read out), ``never_traded`` with its
    ``sentence``. ``[run_not_completed]`` for a run that is not finished; ``[journal_check_failed]`` when its
    journal fails the check, for no figure can then be given."""
    from quant_lab.backtest.jobs import INTERRUPTED, STATUS_FILE, observed_status, require_completed

    d = Path(run_dir)
    if not d.is_dir():
        raise _refuse("bad_result", f"no run directory {d.name!r}")
    if (d / STATUS_FILE).is_file() and observed_status(d).get("error") == INTERRUPTED:
        raise _refuse(
            "run_not_completed", f"the run in {d.name!r} was stopped before its end: run the sheet again"
        )
    require_completed(d)
    result = load_strategy_result(d / "result.json")
    check = check_journal(d)
    if not check.ok:
        bad = sorted(k for k, v in check.checks.items() if not v.ok)
        raise _refuse("journal_check_failed", f"the run's journal fails {bad}: its figures cannot be given")
    sheet = _sheet_of(d)
    brief = None if sheet is None else sheet.brief
    asked = DEFAULTS["brief.asked_for"] if brief is None else brief.asked_for
    block = conclusion_of(result)
    questions, rebuilt = gain_questions_of(body := result.model_dump(mode="json", by_alias=True), block)
    counts = (result.search or {}).get("counts") or {}
    with (d / "journal.jsonl").open(encoding="utf-8") as fh:
        never = not any(json.loads(line).get("trades") for line in fh if line.strip())
    return {
        "warning": _answer_warning(result, block),
        "asked": [_figure(m, result.metrics.get(m)) for m in asked],
        "worst_fall": _figure("max_drawdown", result.metrics.get("max_drawdown")),
        "gain": result.plain.gain_text or (block.get("gain") or {}).get("text"),
        "questions": questions,
        "rebuilt": rebuilt,
        "conclusion": conclusion_text_of(body, block) or result.plain.conclusion_text,
        "try_number": counts.get("family_variants"),
        "count_note": _count_note(result, usual_ledger),
        "next": [_with_plain(a) for a in block.get("next") or []],
        "never_traded": never,
        "sentence": NEVER_TRADED if never else None,
    }


def _answer_warning(result, block: Mapping[str, Any]) -> str | None:
    """``block``: the run's conclusion; when it cannot answer, its reasons are said too."""
    said: dict[str, str] = {}
    if (result.lookahead_test or {}).get("status") == "failed":
        said["lookahead_failed"] = (
            "the look-ahead test failed (the model read data from after its decisions), so these figures are not a gain"
        )
    decision = result.decision or {}
    broke = decision.get("bankrupt")
    if broke:
        said["bankrupt"] = f"the book went bankrupt on {broke['session']}"
    if (result.search or {}).get("counts") is None:
        said["not_recorded"] = REASONS["not_recorded"][0]
    known = {"lookahead_failed", "bankrupt", "not_recorded"}
    for code in decision.get("degraded_reasons") or decision.get("not_enough_data") or []:
        if code not in known and code not in WAITS_FOR_SHUFFLE:
            said[code] = REASONS[code][0] if code in REASONS else str(code).replace("_", " ")
    if not decision:
        said["evaluation_not_run"] = REASONS["evaluation_not_run"][0]
    if block.get("status") == "cannot_answer":
        for r in block.get("reasons") or []:
            # one that only waits for its shuffle test: the conclusion and the next step say so
            if r["code"] not in WAITS_FOR_SHUFFLE:
                said.setdefault(r["code"], r["text"])
    text = "; ".join(dict.fromkeys(said.values()))
    return f"{text[0].upper()}{text[1:]}." if text else None


def answer_markdown(answer: Mapping[str, Any]) -> str:
    """``short_answer`` as a few lines to read out: the warning before any figure."""
    figures = [answer["worst_fall"], *answer["asked"]]
    figures = [*answer["asked"], *([] if figures[0] in answer["asked"] else figures[:1])]
    lines = [f"**Warning: {answer['warning']}**"] if answer["warning"] else []
    lines += [answer["sentence"]] if answer["never_traded"] else []
    said = ", ".join(f"{f['label']} {f['text']}" for f in figures)
    lines.append(f"{said[0].upper()}{said[1:]}.")
    for x in answer["questions"]:
        lines += [f"**{x['question']}**", x["text"]]
    lines += [answer["rebuilt"]] if answer["rebuilt"] else []
    for x in [{"question": CONCLUDE_QUESTION, "text": answer["conclusion"]}]:
        lines += [f"**{x['question']}**", x["text"]] if x["text"] else []
    if (n := answer["try_number"]) is not None and n > 1:
        lines.append(f"{n} tries of this idea counted at this run.")
    lines += [answer["count_note"]] if answer["count_note"] else []
    if answer["next"]:
        steps = [f"- {a['plain'][0].upper()}{a['plain'][1:]}." for a in answer["next"]]
        lines.append("\n".join(["What could come next:", "", *steps]))
    return "\n\n".join(lines) + "\n"


def _sheet_of(run_dir: Path) -> StrategySheet | None:
    from quant_lab.backtest.sheet import load_sheet

    try:
        return load_sheet(run_dir / "sheet.yaml")
    except QuantLabError:
        return None


def report_section(run_dir: str | Path) -> tuple[str, list[list[str]], list[str]] | str | None:
    """What the report says first of a run whose sheet has a ``brief``: the sentence, the recap's rows with the
    try number the run counted, and the notes on its data (``freeze.json`` in the run directory, only when it
    describes the prices the run read). None without a ``brief``; a reason when the run's sheet cannot be trusted
    to be the one it ran."""
    from quant_lab.backtest.result import run_sheet
    from quant_lab.backtest.sheet import load_sheet_raw

    d = Path(run_dir)
    try:
        raw = load_sheet_raw(d / "sheet.yaml")
    except QuantLabError:
        return None
    if not isinstance(raw, Mapping) or raw.get("brief") is None:
        return None
    result = load_strategy_result(d / "result.json")
    sheet = run_sheet(d, result)
    if sheet is None:
        return "sheet.yaml is not the sheet this run was made with"
    counted = ((result.search or {}).get("counts") or {}).get("family_variants")
    if counted is None:
        tries = "not counted: the run is in no ledger"
    else:
        tries = f"{'1 try' if counted == 1 else f'{counted} tries'} of this idea counted at the run, this one included"
    _, rows = sheet_details(sheet, silent=("sources", "period.as_of", *_data_fields(sheet)))
    rows = tuple(replace(r, what="You asked to see") if r.what == "You will see" else r for r in rows)
    table = [[r.what, r.choice, r.by] for r in (*rows, RecapRow("Tries", tries, "–"))]
    return _sentence(sheet), table, _frozen_notes(d, result)


def _data_fields(sheet: StrategySheet) -> Iterator[str]:
    """Where the prices are read, field by field: the data, not a choice."""
    for name in sheet.instruments:
        for field in ("kind", "source", "currency", "close", "dividends", "dividend_basis", "splits"):
            yield f"instruments.{name}.{field}"


def _frozen_notes(run_dir: Path, result) -> list[str]:
    try:
        body = json.loads((run_dir / FREEZE_FILE).read_text(encoding="utf-8"))
        sha = body["files"][PRICES_FILE]["sha256"]
        if not any(i.get("sha256") == sha for i in result.data_fingerprint.inputs):
            return []
        used = [f"{c['entity']}: {c['note']}" for c in body["coverage"] if c["found"] and c["note"]]
        missing = [f"{c['asked']} was not found: {c['note'] or 'no reason given'}" for c in body["coverage"]
                   if not c["found"]]  # fmt: skip
        return [_as_sentence(n) for n in (*body["notes"], *missing, *used)]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


def _figure(metric: str, value: float | None) -> dict[str, Any]:
    from quant_lab.report.backtest import fmt_num

    text = fmt_num(value)
    if metric in PERCENT_METRICS and value is not None:  # rounded as the engine's two sentences
        text = f"{100.0 * value:.{SENTENCE_PCT_DECIMALS}f} %"
    return {"metric": metric, "label": METRIC_WORDS[metric], "value": value, "text": text}
