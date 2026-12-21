"""The strategy sheet ``quant-lab/strategy/v1``: one declarative YAML file per strategy variant.

``parse_sheet(raw)`` resolves ``${ENV}`` in source ``config`` blocks only (an unset variable is
``[missing_env]``) and validates; every refusal is a ``SheetError`` (``[bad_sheet]``) carrying
``problems``: ``SheetProblem(path, code, message, fix)``, one per field, so a client (the MCP, an LLM)
can say which key to change and how. Features of a later chantier (2d) are refused with code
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
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, model_validator

from quant_lab.errors import QuantLabError
from quant_lab.sources.registry import Catalog
from quant_lab.study.catalog import build_sources
from quant_lab.study.spec import SourceSpec, _resolve_env

__all__ = [
    "STRATEGY_SCHEMA",
    "SheetError",
    "SheetProblem",
    "StrategySheet",
    "booking_hash",
    "build_sheet_catalog",
    "canonical_sheet",
    "load_sheet",
    "parse_sheet",
    "sheet_hash",
]

STRATEGY_SCHEMA = "quant-lab/strategy/v1"
Name = Annotated[str, Field(min_length=1)]
HHMM = Annotated[str, Field(pattern=r"^\d{2}:\d{2}$")]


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
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


# --- blocks -------------------------------------------------------------------------------------------------


class PeriodSpec(_Strict):
    start: date
    end: date
    as_of: AwareDatetime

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
    selected_at: AwareDatetime | None = None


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
    version: Name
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
    quantity: Literal["excess_return", "alpha", "active_return", "signal_link", "metric"]
    benchmark: BenchmarkRef | None = None
    direction: Literal["greater", "less", "two_sided"]
    threshold: float = 0.0
    metric: Name | None = None


class NullsSpec(_Strict):
    draws: int | None = Field(default=None, ge=1)


class EvaluationSpec(_Strict):
    metrics: list[Name] | None = None
    baselines: list[Name] = Field(default_factory=list)
    nulls: NullsSpec = Field(default_factory=NullsSpec)
    lookahead_check: Literal["on", "off"] = "on"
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


# --- later-chantier features ---------------------------------------------------------------------------

_LATER = "a later chantier (2d) adds it; remove it for now"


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
}


def _problems(e: ValidationError) -> list[SheetProblem]:
    out = []
    for err in e.errors():
        loc = [str(x) for x in err["loc"] if not str(x).startswith("function-")]
        loc = [
            x for x in loc if x not in ("PriceClass", "IndexClass", "ReturnClass", "price", "index", "return")
        ]
        path = ".".join("schema" if x == "schema_" else x for x in loc)
        out.append(SheetProblem(path, err["type"], err["msg"], _FIXES.get(err["type"])))
    return out


def _cross_checks(s: StrategySheet) -> list[SheetProblem]:
    out = []
    h = s.hypothesis
    if h is not None and h.quantity in ("alpha", "active_return"):
        if h.benchmark is None:
            out.append(
                SheetProblem(
                    "hypothesis.benchmark", "missing", f"{h.quantity} is measured against a benchmark",
                    "add benchmark: {instrument: <a declared class>, entity: <its id>}",
                )
            )  # fmt: skip
        elif h.benchmark.instrument not in s.instruments:
            out.append(
                SheetProblem(
                    "hypothesis.benchmark.instrument", "unknown_instrument",
                    f"{h.benchmark.instrument!r} is not a declared instrument class",
                    f"use one of {sorted(s.instruments)}",
                )
            )  # fmt: skip
    for name, c in s.instruments.items():
        if c.source not in s.sources:
            out.append(
                SheetProblem(f"instruments.{name}.source", "unknown_source", f"no source {c.source!r}",
                             f"declare it under sources or use one of {sorted(s.sources)}")
            )  # fmt: skip
    return out


def _resolve_sources(raw: Mapping[str, Any]) -> dict:
    raw = dict(raw)
    sources = raw.get("sources")
    if isinstance(sources, Mapping):
        raw["sources"] = {
            k: ({**v, "config": _resolve_env(v["config"], f"source {k!r}")} if isinstance(v, Mapping) and "config" in v else v)
            for k, v in sources.items()
        }  # fmt: skip
    return raw


def parse_sheet(raw: Mapping[str, Any], *, where: str = "sheet") -> StrategySheet:
    """Validate a sheet given as a mapping (``${ENV}`` resolved in source configs)."""
    if not isinstance(raw, Mapping):
        raise SheetError([SheetProblem("", "bad_type", "a sheet is a mapping of blocks")], where)
    later = _later_features(raw)
    if later:
        raise SheetError(later, where)
    raw = _resolve_sources(raw)
    try:
        sheet = StrategySheet.model_validate(raw)
    except ValidationError as e:
        raise SheetError(_problems(e), where) from None
    cross = _cross_checks(sheet)
    if cross:
        raise SheetError(cross, where)
    return sheet


def load_sheet(path: str | Path) -> StrategySheet:
    """Read a sheet YAML file (``yaml.safe_load``) and ``parse_sheet`` it."""
    p = Path(path)
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise SheetError(
            [SheetProblem("", "unreadable", f"cannot read {p.name!r}: {type(e).__name__}")]
        ) from None
    return parse_sheet(raw if raw is not None else {}, where=p.name)


# --- hashes and catalog -------------------------------------------------------------------------------------


def canonical_sheet(sheet: StrategySheet) -> dict:
    """The hashed content: defaults filled, without label, description and source configs."""
    d = sheet.model_dump(mode="json", by_alias=True)
    d.pop("label", None)
    d.pop("description", None)
    d["sources"] = {k: {kk: vv for kk, vv in v.items() if kk != "config"} for k, v in d["sources"].items()}
    return d


def _sha(obj: Any) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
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
