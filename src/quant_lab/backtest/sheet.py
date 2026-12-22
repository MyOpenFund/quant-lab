"""The strategy sheet ``quant-lab/strategy/v1``: one declarative YAML file per strategy variant.

``parse_sheet(raw)`` resolves ``${ENV}`` in source ``config`` blocks only (an unset variable is
``[missing_env]``) and validates; every refusal is a ``SheetError`` (``[bad_sheet]``) carrying
``problems``: ``SheetProblem(path, code, message, fix)``, one per field, so a client (the MCP, an LLM)
can say which key to change and how. Features of a later version are refused with code
``not_yet_supported``.

``sheet_hash`` identifies a variant: the sha256 of the canonical JSON (sorted keys, no spaces, UTF-8) of
the sheet with its defaults filled, without ``label``, ``description`` and every source's ``config`` (so a
host path never identifies a variant; the data fingerprint identifies the data). ``booking_hash`` covers
only the blocks that decide the booked event stream (period, sources, instruments, cash, universe,
schedule, execution).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    ValidationError,
    model_validator,
)
from pydantic_core import PydanticCustomError

from quant_lab.errors import QuantLabError
from quant_lab.sources.registry import Catalog
from quant_lab.study.catalog import build_sources
from quant_lab.study.spec import SourceSpec, resolve_env

__all__ = [
    "STRATEGY_SCHEMA",
    "SheetError",
    "SheetProblem",
    "StrategySheet",
    "booking_hash",
    "build_sheet_catalog",
    "canonical_sheet",
    "collect_sheet",
    "load_sheet",
    "load_sheet_raw",
    "parse_sheet",
    "sheet_hash",
]

STRATEGY_SCHEMA = "quant-lab/strategy/v1"
Name = Annotated[str, Field(min_length=1)]
HHMM = Annotated[str, Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")]
UTCDatetime = Annotated[AwareDatetime, AfterValidator(lambda d: d.astimezone(UTC))]
"""Aware datetimes are normalised to UTC, so the hash does not depend on the offset written."""


def _number_to_str(v: Any) -> Any:
    return str(v) if isinstance(v, int | float) and not isinstance(v, bool) else v


def _bool_to_on_off(v: Any) -> Any:
    return ("on" if v else "off") if isinstance(v, bool) else v  # YAML reads a bare on / off as a bool


Version = Annotated[str, BeforeValidator(_number_to_str), Field(min_length=1)]
OnOff = Annotated[Literal["on", "off"], BeforeValidator(_bool_to_on_off)]


@dataclass(frozen=True)
class SheetProblem:
    """One refusal: the dotted ``path`` of the field, a ``code``, a message and, when known, the ``fix``."""

    path: str
    code: str
    message: str
    fix: str | None = None


class SheetError(QuantLabError):
    """``[bad_sheet]`` with the list of ``problems``."""

    def __init__(self, problems: list[SheetProblem] | tuple[SheetProblem, ...], where: str = "sheet") -> None:
        self.problems = tuple(problems)
        text = "; ".join(f"{p.path or '(sheet)'}: {p.message}" for p in self.problems)
        super().__init__("bad_sheet", f"{where}: {text}")

    def __reduce__(self):
        return (type(self), (self.problems,))


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True, allow_inf_nan=False)


# --- blocks -------------------------------------------------------------------------------------------------


class PeriodSpec(_Strict):
    start: date
    end: date
    as_of: UTCDatetime

    @model_validator(mode="after")
    def _order(self) -> PeriodSpec:
        if self.start > self.end:
            raise ValueError("start must not be after end")
        return self


class _ClassCommon(_Strict):
    source: Name
    currency: Name
    cost_bp: float | None = Field(default=None, ge=0.0)
    entities: list[Name] | None = None
    rebase_min_sessions: int = Field(default=20, ge=2)
    rebase_tolerance: float = Field(default=1e-6, gt=0.0)
    non_session_rows: Literal["refuse", "drop"] = "refuse"


class PriceClass(_ClassCommon):
    kind: Literal["price"]
    close: Name
    dividends: Name | None = None
    splits: Name | None = None
    dividend_basis: Literal["post_split", "pre_split"] = "post_split"


class IndexClass(_ClassCommon):
    kind: Literal["index"]
    level: Name


class ReturnClass(_ClassCommon):
    kind: Literal["return"]
    returns: Name


InstrumentClass = Annotated[PriceClass | IndexClass | ReturnClass, Field(discriminator="kind")]


class RateSpec(_Strict):
    source: Name
    series_id: Name
    entity: Name | None = None
    units: Literal["percent", "decimal"] = "percent"


class CashSpec(_Strict):
    rate: RateSpec | None = None
    short_borrow_bp: float = Field(default=25.0, ge=0.0)
    financing_spread_bp: float = Field(default=50.0, ge=0.0)
    initial_equity: float = Field(default=1.0, gt=0.0)


class StaticUniverse(_Strict):
    entities: list[Name] = Field(min_length=1)
    selected_at: UTCDatetime | None = None


class MembersUniverse(_Strict):
    source: Name
    series_id: Name


class DelistingReturn(_Strict):
    long: float = Field(default=-0.30, gt=-1.0)
    short: float = Field(default=0.0, gt=-1.0)


class DelistingSpec(_Strict):
    stale_sessions: int = Field(default=5, ge=1)
    delisting_return: DelistingReturn = Field(default_factory=DelistingReturn)


class UniverseSpec(_Strict):
    static: StaticUniverse | None = None
    members: MembersUniverse | None = None
    min_size: int = Field(default=1, ge=1)
    delisting: DelistingSpec = Field(default_factory=DelistingSpec)

    @model_validator(mode="after")
    def _one(self) -> UniverseSpec:
        if (self.static is None) == (self.members is None):
            raise ValueError("declare exactly one of static or members")
        return self


class ScheduleSpec(_Strict):
    calendar: Name = "XNYS"
    daily: Literal[True] | None = None
    weekly: Literal["mon", "tue", "wed", "thu", "fri"] | None = None
    monthly: Literal["first", "last"] | None = None
    roll: Literal["next", "previous"] = "next"
    time: HHMM = "16:00"

    @model_validator(mode="after")
    def _one(self) -> ScheduleSpec:
        if sum(x is not None for x in (self.daily, self.weekly, self.monthly)) != 1:
            raise ValueError("declare exactly one of daily, weekly or monthly")
        return self


class ModelRef(_Strict):
    name: Name
    version: Version
    params: dict[str, Any] = Field(default_factory=dict)


class EverySpec(_Strict):
    every: int = Field(ge=1)


class SignalSpec(_Strict):
    model: ModelRef
    inputs: list[Name] = Field(default_factory=list)
    refit: Literal["never"] | EverySpec = "never"
    train_window: None = None


class _Empty(_Strict):
    pass


class QuantileRule(_Strict):
    n: int = Field(ge=2)
    long: Literal["top", "bottom", "none"] = "top"
    short: Literal["top", "bottom", "none"] = "bottom"


class TopKRule(_Strict):
    k: int = Field(ge=1)
    short_k: int = Field(default=0, ge=0)


class ThresholdRule(_Strict):
    long_above: float | None = None
    short_below: float | None = None


RULES = ("rank", "quantile", "top_k", "threshold", "score")


class PortfolioSpec(_Strict):
    rank: _Empty | None = None
    quantile: QuantileRule | None = None
    top_k: TopKRule | None = None
    threshold: ThresholdRule | None = None
    score: _Empty | None = None
    weighting: Literal["equal", "score", "inverse_vol"] = "equal"
    vol_lookback: int = Field(default=63, ge=2)
    max_weight: float | None = Field(default=None, gt=0.0)
    gross: float = Field(default=1.0, gt=0.0)
    net: float | None = None
    long_only: bool = False

    @model_validator(mode="after")
    def _one(self) -> PortfolioSpec:
        if sum(getattr(self, r) is not None for r in RULES) != 1:
            raise ValueError(f"declare exactly one rule among {', '.join(RULES)}")
        return self

    @property
    def rule(self) -> str:
        return next(r for r in RULES if getattr(self, r) is not None)


class AvailabilityBlock(_Strict):
    cutoff_local: HHMM = "16:00"
    lag_sessions: int = Field(default=0, ge=0)


class ExecutionSpec(_Strict):
    availability: AvailabilityBlock = Field(default_factory=AvailabilityBlock)
    fill: Literal["next_close"] = "next_close"
    executor: Name = "default"


class BenchmarkRef(_Strict):
    instrument: Name
    entity: Name


class HypothesisSpec(_Strict):
    """What the run must show. ``alpha`` and ``active_return`` name their ``benchmark``; ``signal_link`` takes
    none (``[benchmark_unused]``); ``metric`` hypotheses come in a later version (``not_yet_supported``)."""

    quantity: Literal["excess_return", "alpha", "active_return", "signal_link"]
    benchmark: BenchmarkRef | None = None
    direction: Literal["greater", "less", "two_sided"]
    threshold: float = 0.0


NULL_DRAWS_MIN = 20
"""The fewest null draws a sheet may ask for: with B draws the smallest empirical p is 1/(1 + B), and
p < 0.05 needs B >= 20 (1/20 = 0.05 is not below 0.05)."""


def _enough_draws(v: int) -> int:
    if v < NULL_DRAWS_MIN:
        raise PydanticCustomError(
            "null_draws_too_few",
            "{draws} draws cannot give a null p below 0.05 (the smallest p is 1/(1 + draws))",
            {"draws": v},
        )
    return v


Draws = Annotated[int, AfterValidator(_enough_draws)]


class NullsSpec(_Strict):
    """The null legs. ``draws`` unset runs no null (``nulls: not_run``, disclosed). ``kind: auto`` picks the
    relabelling null or the time shift from the universe; ``random_text`` adds the random-text leg for models
    that read text (``off`` skips it), with ``random_text_draws`` draws (default ``draws``)."""

    draws: Draws | None = None
    kind: Literal["auto", "relabel", "time_shift"] = "auto"
    random_text: Annotated[Literal["auto", "off"], BeforeValidator(_bool_to_on_off)] = "auto"
    random_text_draws: Draws | None = None


class EncoderFreeSpec(_Strict):
    measure: Name
    measure_params: dict[str, Any] = Field(default_factory=dict)


class EncoderFreeBaseline(_Strict):
    """The encoder-free sibling of a text or graph signal: the same strategy scored by ``measure``."""

    encoder_free: EncoderFreeSpec


def _baseline_kind(v: Any) -> str:
    return "encoder free" if isinstance(v, Mapping) else "baseline name"  # tags with a space: never a path


Baseline = Annotated[
    Annotated[Literal["equal_weight"], Tag("baseline name")] | Annotated[EncoderFreeBaseline, Tag("encoder free")],
    Discriminator(_baseline_kind),
]  # fmt: skip


class EvaluationSpec(_Strict):
    """What a run reports beside its metrics. ``predictive_se`` is the SE(beta) part of the one-entity
    Amihud-Hurvich slope (``ols``, the paper's; or ``ewc``); ``benchmark`` is for runs without a hypothesis
    (alpha, active return and correlation reported); a hypothesis names its own."""

    metrics: list[Name] | None = None
    baselines: list[Baseline] = Field(default_factory=list)
    nulls: NullsSpec = Field(default_factory=NullsSpec)
    predictive_se: Literal["ols", "ewc"] = "ols"
    benchmark: BenchmarkRef | None = None
    lookahead_check: OnOff = "on"
    lookahead_cuts: int = Field(default=3, ge=1)


class StrategySheet(_Strict):
    """A strategy variant. Frozen; read it, never mutate it."""

    schema_: Literal["quant-lab/strategy/v1"] = Field(alias="schema")
    id: Name
    label: str
    question: str
    family: str | None = None
    seed: int = Field(default=0, ge=0)
    description: str | None = None
    period: PeriodSpec
    sources: dict[Name, SourceSpec]
    instruments: dict[Name, InstrumentClass] = Field(min_length=1)
    cash: CashSpec = Field(default_factory=CashSpec)
    universe: UniverseSpec
    schedule: ScheduleSpec
    signal: SignalSpec
    portfolio: PortfolioSpec
    execution: ExecutionSpec = Field(default_factory=ExecutionSpec)
    hypothesis: HypothesisSpec | None = None
    target: None = None
    evaluation: EvaluationSpec = Field(default_factory=EvaluationSpec)


# --- later-version features ----------------------------------------------------------------------------

_LATER = "a later version adds it; remove it for now"


def _later_features(raw: Mapping[str, Any]) -> list[SheetProblem]:
    out = []

    def add(path: str, what: str) -> None:
        out.append(SheetProblem(path, "not_yet_supported", f"{what} is not supported yet", _LATER))

    inst = raw.get("instruments")
    if isinstance(inst, Mapping):
        currencies = set()
        for name, c in inst.items():
            if isinstance(c, Mapping):
                if c.get("kind") == "yield":
                    add(f"instruments.{name}.kind", "kind: yield")
                if c.get("currency") is not None:
                    currencies.add(c.get("currency"))
        if len(currencies) > 1:
            add("instruments", f"more than one currency ({', '.join(sorted(map(str, currencies)))})")
    for block, key, what in (
        ("schedule", "on_events", "schedule.on_events"),
        ("universe", "documents", "a documents universe"),
        ("portfolio", "vol_target", "portfolio.vol_target"),
        ("portfolio", "turnover_cap", "portfolio.turnover_cap"),
    ):
        b = raw.get(block)
        if isinstance(b, Mapping) and key in b:
            add(f"{block}.{key}", what)
    hyp = raw.get("hypothesis")
    if isinstance(hyp, Mapping):
        if hyp.get("quantity") == "metric":
            add("hypothesis.quantity", "quantity: metric")
        if "metric" in hyp:
            add("hypothesis.metric", "hypothesis.metric")
    if raw.get("target") is not None:
        add("target", "a training target (labels)")
    sig = raw.get("signal")
    if isinstance(sig, Mapping) and sig.get("train_window") is not None:
        add("signal.train_window", "signal.train_window")
    ex = raw.get("execution")
    if isinstance(ex, Mapping) and ex.get("fill") == "next_open":
        add("execution.fill", "fill: next_open")
    return out


_FIXES = {
    "extra_forbidden": "remove this key or check its spelling (unknown keys are refused)",
    "missing": "add this key",
    "literal_error": "use one of the allowed values",
    "string_type": 'write it as a quoted string (YAML reads 16:00 as a number: quote it, "16:00")',
    "string_pattern_mismatch": 'use the format shown, e.g. "16:00" for a time (HH:MM, 00:00 to 23:59)',
    "timezone_aware": "add a UTC offset, e.g. 2021-01-31T00:00:00Z",
    "finite_number": "use a finite number (no .inf or .nan)",
    "union_tag_invalid": "set kind to one of the allowed kinds",
    "union_tag_not_found": "add a kind key",
    "value_error": "see the message",
    "greater_than": "use a larger value",
    "greater_than_equal": "use a larger value",
    "less_than_equal": "use a smaller value",
    "too_short": "add at least one item",
    "int_parsing": "use a whole number",
    "int_from_float": "use a whole number",
    "string_too_short": "use a non-empty name",
    "null_draws_too_few": f"use at least {NULL_DRAWS_MIN} draws (200 for a confirmatory run), or remove the key",
}


def _real_path(raw: Any, loc: tuple) -> str:
    """The dotted path of an error, following the raw mapping: pydantic's union branch names and tags are
    dropped, user keys are kept even when they look like a tag (a class named ``index``)."""
    parts: list[str] = []
    cur = raw
    for i, x in enumerate(loc):
        key = "schema" if x == "schema_" else x
        if (
            isinstance(cur, Mapping)
            and key in cur
            or isinstance(cur, list)
            and isinstance(key, int)
            and key < len(cur)
        ):
            parts.append(str(key))
            cur = cur[key]
        elif i == len(loc) - 1 and isinstance(key, str) and key.isidentifier():
            parts.append(key)  # a missing or unknown key at the end of the path
    return ".".join(parts)


def _problems(e: ValidationError, raw: Any) -> list[SheetProblem]:
    out = [
        SheetProblem(_real_path(raw, err["loc"]), err["type"], err["msg"], _FIXES.get(err["type"]))
        for err in e.errors()
    ]
    out.sort(key=lambda p: -p.path.count("."))  # a union failure: the most specific branch first
    return out


def _problem(path: str, code: str, message: str, fix: str) -> SheetProblem:
    return SheetProblem(path, code, message, fix)


def _benchmark_checks(s: StrategySheet) -> list[SheetProblem]:
    out = []
    h, ev = s.hypothesis, s.evaluation
    for path, b in (("hypothesis.benchmark", h and h.benchmark), ("evaluation.benchmark", ev.benchmark)):
        if b is not None and b.instrument not in s.instruments:
            out.append(
                _problem(
                    f"{path}.instrument",
                    "unknown_instrument",
                    f"{b.instrument!r} is not a declared instrument class",
                    f"use one of {sorted(s.instruments)}",
                )
            )
    if h is not None and h.quantity in ("alpha", "active_return") and h.benchmark is None:
        out.append(
            _problem(
                "hypothesis.benchmark",
                "missing",
                f"{h.quantity} is measured against a benchmark",
                "add benchmark: {instrument: <a declared class>, entity: <its id>}",
            )
        )
    if h is not None and h.quantity == "signal_link" and h.benchmark is not None:
        out.append(
            _problem(
                "hypothesis.benchmark",
                "benchmark_unused",
                "signal_link tests the scores against the next-period returns; no benchmark enters it",
                "remove hypothesis.benchmark, or test alpha or active_return against it",
            )
        )
    if h is not None and ev.benchmark is not None:
        out.append(
            _problem(
                "evaluation.benchmark",
                "benchmark_misplaced",
                "evaluation.benchmark is for runs without a hypothesis; a hypothesis names its own benchmark",
                "move it to hypothesis.benchmark (signal_link takes none), or remove it",
            )
        )
    return out


def _evaluation_checks(s: StrategySheet) -> list[SheetProblem]:
    out = []
    n = s.evaluation.nulls
    if n.random_text_draws is not None and (n.draws is None or n.random_text == "off"):
        why = "random_text is off" if n.random_text == "off" else "no null runs without nulls.draws"
        out.append(
            _problem(
                "evaluation.nulls.random_text_draws",
                "random_text_draws_unused",
                f"random_text_draws is set but {why}",
                "remove random_text_draws, or set nulls.draws (and random_text: auto)",
            )
        )
    seen = []
    for i, b in enumerate(s.evaluation.baselines):
        if b in seen:
            out.append(
                _problem(
                    f"evaluation.baselines.{i}",
                    "duplicate_baseline",
                    "this baseline is listed twice",
                    "remove the repeated entry",
                )
            )
        seen.append(b)
        if isinstance(b, EncoderFreeBaseline):
            try:
                json.dumps(b.encoder_free.measure_params, allow_nan=False)
            except ValueError:
                out.append(
                    _problem(
                        f"evaluation.baselines.{i}.encoder_free.measure_params",
                        "finite_number",
                        "a measure parameter is not finite",
                        _FIXES["finite_number"],
                    )
                )
    return out


def _cross_checks(s: StrategySheet) -> list[SheetProblem]:
    out = _benchmark_checks(s) + _evaluation_checks(s)
    refs = [(f"instruments.{name}.source", c.source) for name, c in s.instruments.items()]
    if s.cash.rate is not None:
        refs.append(("cash.rate.source", s.cash.rate.source))
    if s.universe.members is not None:
        refs.append(("universe.members.source", s.universe.members.source))
    for path, src in refs:
        if src not in s.sources:
            out.append(
                _problem(
                    path,
                    "unknown_source",
                    f"no source {src!r}",
                    f"declare it under sources or use one of {sorted(s.sources)}",
                )
            )
    from quant_lab.backtest.portfolio import has_short_leg

    pf = s.portfolio
    if pf.net is not None and not has_short_leg(pf) and pf.net != pf.gross:
        out.append(
            _problem(
                "portfolio.net",
                "net_without_short_leg",
                f"rule {pf.rule} has no short leg, so net equals gross ({pf.gross}); got {pf.net}",
                "remove net, or add a short leg to the rule",
            )
        )
    try:
        json.dumps(s.signal.model.params, allow_nan=False)
    except ValueError:
        out.append(
            _problem(
                "signal.model.params",
                "finite_number",
                "a model parameter is not finite",
                _FIXES["finite_number"],
            )
        )
    return out


def _resolve_sources(raw: Mapping[str, Any]) -> dict:
    raw = dict(raw)
    sources = raw.get("sources")
    if isinstance(sources, Mapping):
        raw["sources"] = {
            k: ({**v, "config": resolve_env(v["config"], f"source {k!r}")} if isinstance(v, Mapping) and "config" in v else v)
            for k, v in sources.items()
        }  # fmt: skip
    return raw


def _raw_source_refs(raw: Mapping[str, Any]) -> list[SheetProblem]:
    """The source references of a sheet that failed its schema, read from the raw mapping, so a bad cross
    reference is reported beside the schema problems."""
    sources = raw.get("sources")
    if not isinstance(sources, Mapping):
        return []
    refs = []
    inst = raw.get("instruments")
    if isinstance(inst, Mapping):
        refs += [
            (f"instruments.{n}.source", c.get("source")) for n, c in inst.items() if isinstance(c, Mapping)
        ]
    for path, block, key in (
        ("cash.rate.source", "cash", "rate"),
        ("universe.members.source", "universe", "members"),
    ):
        b = raw.get(block)
        ref = b.get(key) if isinstance(b, Mapping) else None
        if isinstance(ref, Mapping):
            refs.append((path, ref.get("source")))
    return [
        _problem(path, "unknown_source", f"no source {src!r}", f"declare it under sources or use one of {sorted(sources)}")
        for path, src in refs
        if isinstance(src, str) and src and src not in sources
    ]  # fmt: skip


def _covered_by_later(p: SheetProblem, later: list[SheetProblem]) -> bool:
    """A schema problem that only restates a later-version feature (the same key, or the union that refused
    its ``kind``)."""
    return any(
        p.path == lp.path or (p.code.startswith("union_tag") and lp.path.startswith(p.path + "."))
        for lp in later
        if lp.path != "instruments"
    )


def collect_sheet(
    raw: Any, *, env: Literal["raise", "collect"] = "raise"
) -> tuple[StrategySheet | None, list[SheetProblem]]:
    """The parsed sheet (``None`` when it has problems) and every problem in one list: later-version
    features, then schema problems (those restating a later feature dropped), then cross checks (from the
    parsed sheet, or the source references of the raw mapping when the schema failed). With
    ``env="collect"`` an unset ``${ENV}`` is a ``missing_env`` problem; ``"raise"`` keeps the
    ``[missing_env]`` error."""
    if not isinstance(raw, Mapping):
        return None, [SheetProblem("", "bad_type", "a sheet is a mapping of blocks")]
    later = _later_features(raw)
    problems = list(later)
    if env == "raise":
        raw = _resolve_sources(raw)
    else:
        raw, missing = _resolve_sources_collect(raw)
        problems += missing
    try:
        sheet = StrategySheet.model_validate(raw)
    except ValidationError as e:
        problems += [p for p in _problems(e, raw) if not _covered_by_later(p, later)]
        problems += _raw_source_refs(raw)
        return None, problems
    problems += _cross_checks(sheet)
    return (None if problems else sheet), problems


def _resolve_sources_collect(raw: Mapping[str, Any]) -> tuple[dict, list[SheetProblem]]:
    raw = dict(raw)
    out = []
    sources = raw.get("sources")
    if isinstance(sources, Mapping):
        resolved = {}
        for k, v in sources.items():
            if isinstance(v, Mapping) and "config" in v:
                try:
                    v = {**v, "config": resolve_env(v["config"], f"source {k!r}")}
                except QuantLabError as e:
                    out.append(
                        _problem(
                            f"sources.{k}.config", e.code, e.message, "set the variable, or write the value"
                        )
                    )
            resolved[k] = v
        raw["sources"] = resolved
    return raw, out


def parse_sheet(raw: Mapping[str, Any], *, where: str = "sheet") -> StrategySheet:
    """Validate a sheet given as a mapping (``${ENV}`` resolved in source configs). Every problem is raised
    at once, in one ``SheetError``: later-version features first, then the schema, then the cross checks."""
    sheet, problems = collect_sheet(raw)
    if problems:
        raise SheetError(problems, where)
    return sheet


def load_sheet_raw(path: str | Path) -> dict:
    """The raw mapping of a sheet YAML file (``yaml.safe_load``; an empty file is ``{}``), unvalidated:
    ``[bad_sheet]`` with ``unreadable`` when it cannot be read or parsed."""
    p = Path(path)
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise SheetError(
            [SheetProblem("", "unreadable", f"cannot read {p.name!r}: {type(e).__name__}")]
        ) from None
    return raw if raw is not None else {}


def load_sheet(path: str | Path) -> StrategySheet:
    """Read a sheet YAML file (``yaml.safe_load``) and ``parse_sheet`` it."""
    return parse_sheet(load_sheet_raw(path), where=Path(path).name)


# --- hashes and catalog -------------------------------------------------------------------------------------


def canonical_sheet(sheet: StrategySheet) -> dict:
    """The hashed content: defaults filled, without label, description and source configs."""
    d = sheet.model_dump(mode="json", by_alias=True)
    d.pop("label", None)
    d.pop("description", None)
    d["sources"] = {k: {kk: vv for kk, vv in v.items() if kk != "config"} for k, v in d["sources"].items()}
    return d


def _sha(obj: Any) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sheet_hash(sheet: StrategySheet) -> str:
    return _sha(canonical_sheet(sheet))


BOOKING_BLOCKS = ("period", "sources", "instruments", "cash", "universe", "schedule", "execution")


def booking_hash(sheet: StrategySheet) -> str:
    """The hash of the blocks that decide the booked event stream (a prepared run is reusable across
    variants that share it)."""
    c = canonical_sheet(sheet)
    return _sha({k: c[k] for k in BOOKING_BLOCKS})


def build_sheet_catalog(sheet: StrategySheet, base_dir: str | Path) -> Catalog:
    """Build the sheet's sources; relative paths resolve against ``base_dir``."""
    return build_sources(sheet.sources, base_dir)
