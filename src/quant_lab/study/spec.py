"""The study specification: a declarative YAML file, schema ``quant-lab/study/v1``.

``StudySpec`` is a pydantic model that refuses unknown keys at every nesting level. ``load_study(path)``
reads YAML with ``yaml.safe_load``, resolves ``${NAME}`` environment placeholders inside source
``config`` blocks only (an unset variable is ``[missing_env]``) and validates; any schema error is
``[bad_study]``.

Top-level fields:

- ``schema`` (``"quant-lab/study/v1"``), ``id``, ``label`` (a human title), ``question`` (the plain-language
  question the report's box answers), ``description`` (free text), ``seed`` (root seed, int >= 0),
  ``as_of`` (aware datetime: the point-in-time view every read goes through);
- ``sources``: ``{name: {kind, name, config}}``, the catalog sources the study reads. ``kind`` and ``name``
  build a source through the registry (``quant_lab.sources.registry.get_source``); ``config`` holds its
  arguments (host paths through ``${ENV}``). ``run_study`` reads the sources by these names from the
  catalog it is given; ``config`` never reaches the analysis hash or the result;
- ``design``: ``{type: "event", ...}`` (``EventDesign``) or ``{type: "panel", ...}`` (``PanelDesign``), with
  ``event_source``, ``event_type`` and a ``sample`` rule (``start``/``end`` dates on the event's UTC
  ``event_time`` date, inclusive; ``entities``);
- ``embedding_set``: ``{source, card_hash}``: the vector source whose encoder card dates the study (its
  ``vector_source`` is filled into encoder-based measures that do not name one); ``card_hash`` pins the
  card (``[embedding_set_mismatch]`` at run time otherwise);
- ``graph_rule``: a mapping of ``GraphRule`` fields, filled as the ``rule`` parameter of every measure that
  takes one and does not set it; recorded with its ``rule_hash``;
- ``measures``: ``{column: {measure, params, stability, description}}``; ``measure`` is a registered name;
  ``stability`` is the **measured** bootstrap stability ``{value, source}`` (declared, not recomputed by
  the runner: the source says where it was measured);
- ``targets``: ``{column: {source, series_id, entity, fn}}`` with ``fn = {name, args, scale}`` one of the
  built-in targets (``abs_change``, ``signed_change``, ``fwd_mean_abs(h)``, ``trailing_mean_abs(n)``,
  ``window_change(a, b)``). A panel has exactly one target, a total-return series, without ``fn``; its
  tests name a window of ``design.windows`` as their target;
- ``controls``: ``{column: {type: attr, key} | {type: series, source, series_id, entity, fn} |
  {type: prior_event, source, prior_type, target}}`` (prior-event controls: event designs only);
- ``tests``: a list of ``{id, measure, target, controls, method, direction, effect, primary, selection,
  reference_selector, sibling_of, nw_lags, quantiles, overlapping, p_dist, description}``. ``controls``
  names control columns or measure columns (a baseline measure used as a control). Methods: event
  designs ``partial_spearman``, ``ols_hac``, ``pesaran_timmermann``; panels ``fama_macbeth``,
  ``quantile_sorts`` (``overlapping`` required). ``pesaran_timmermann`` and ``quantile_sorts`` cannot partial
  out controls, so a test using them declares none (a measure needing a baseline then needs
  ``allow_no_baseline``). A ``primary`` test must belong to a family (the decision is made there). ``effect`` is the assumed effect (a correlation) for the
  Fisher-z power. ``selection: true`` marks a test whose measure is built from a graph selection; its
  ``reference_selector`` siblings (``sibling_of`` the test) compute the same measure on each eigenmind
  reference selector's picks;
- ``families``: ``{name: {tests, description}}``; the decision rule runs over each family. All tests of a
  family share one direction. A test in a family is a confirmatory decision test;
- ``decision_rule``: ``{analytic_alpha, null_alpha, bh_q}`` (register: 0.05, 0.05, 0.10); the direction is
  the family's;
- ``robustness``: Freedman–Lane draws (500), the date-shift placebo (±6…60 sessions, exclusion within 1
  session of a same-type event), the encoder split minimums (20 events / 12 periods, power floor 0.5)
  and ``max_skipped_share`` (0.5, panel periods);
- ``timeline``: ``{priors: {event_type: [prior types]}, reason}`` (``Timeline``);
- ``allow_no_baseline``: ``{test id: reason}``, a stated reason to run a test without its baseline.

**Analysis hash.** ``analysis_hash(spec)`` is the sha256 of the canonical JSON (sorted keys, no spaces,
UTF-8) of ``spec.model_dump(mode="json", by_alias=True)`` without: the top-level ``id``, ``label``,
``question`` and ``description``; every ``description`` key at any depth; and every source's ``config``.
Everything else (schema, seed, as_of, source kinds and names, design, sample, embedding set, graph rule,
measures with their declared stability, targets, controls, tests, families, decision rule, robustness,
timeline, allow_no_baseline reasons) is covered. It identifies the analysis for the random-text null's
checkpoints and for the gate.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from quant_lab.errors import QuantLabError
from quant_lab.graph.reference_selectors import REFERENCE_SELECTORS
from quant_lab.graph.rule import GraphRule

__all__ = [
    "EVENT_METHODS",
    "PANEL_METHODS",
    "SCHEMA",
    "StudySpec",
    "analysis_hash",
    "canonical_analysis",
    "load_study",
    "resolve_env",
]

SCHEMA = "quant-lab/study/v1"
EVENT_METHODS = ("partial_spearman", "ols_hac", "pesaran_timmermann")
LRV_METHODS_OF_TESTS = ("ols_hac", "fama_macbeth", "quantile_sorts")
"""Methods whose analytic p rests on a long-run variance: ``lrv`` (default EWC) applies to them only."""
PANEL_METHODS = ("fama_macbeth", "quantile_sorts")
NO_CONTROL_METHODS = ("pesaran_timmermann", "quantile_sorts")
"""Methods with no way to partial out controls: a test using one must declare no control."""
TARGET_FNS = ("abs_change", "signed_change", "fwd_mean_abs", "trailing_mean_abs", "window_change")
_TARGET_ARITY = {
    "abs_change": 0,
    "signed_change": 0,
    "fwd_mean_abs": 1,
    "trailing_mean_abs": 1,
    "window_change": 2,
}
_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

Name = Annotated[str, Field(min_length=1)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


def _nonblank(value: str | None, what: str) -> str | None:
    if value is not None and not value.strip():
        raise ValueError(f"{what} must not be blank")
    return value


# --- sources, targets, controls ------------------------------------------------------------------


class SourceSpec(_Strict):
    kind: Name
    name: Name
    config: dict[str, Any] = Field(default_factory=dict)


class TargetFnSpec(_Strict):
    name: Literal["abs_change", "signed_change", "fwd_mean_abs", "trailing_mean_abs", "window_change"]
    args: list[int] = Field(default_factory=list)
    scale: float | None = None

    @model_validator(mode="after")
    def _arity(self) -> TargetFnSpec:
        if len(self.args) != _TARGET_ARITY[self.name]:
            raise ValueError(
                f"target {self.name} takes {_TARGET_ARITY[self.name]} argument(s), got {self.args}"
            )
        if self.scale is not None and not (math.isfinite(self.scale) and self.scale != 0):
            raise ValueError("scale must be a finite non-zero number")
        return self


class SeriesSpec(_Strict):
    source: Name
    series_id: Name
    entity: Name | None = None
    fn: TargetFnSpec | None = None


class AttrControlSpec(_Strict):
    type: Literal["attr"]
    key: Name
    description: str | None = None


class SeriesControlSpec(_Strict):
    type: Literal["series"]
    source: Name
    series_id: Name
    entity: Name | None = None
    fn: TargetFnSpec
    description: str | None = None


class PriorEventControlSpec(_Strict):
    type: Literal["prior_event"]
    source: Name
    prior_type: Name
    target: SeriesSpec
    description: str | None = None

    @model_validator(mode="after")
    def _fn(self) -> PriorEventControlSpec:
        if self.target.fn is None:
            raise ValueError("a prior-event control's target needs a fn")
        return self


ControlSpec = Annotated[
    AttrControlSpec | SeriesControlSpec | PriorEventControlSpec, Field(discriminator="type")
]


# --- measures ------------------------------------------------------------------------------------


class StabilitySpec(_Strict):
    """A measured bootstrap stability in [0, 1] and where it was measured."""

    value: float = Field(ge=0.0, le=1.0)
    source: Name

    @field_validator("source")
    @classmethod
    def _source(cls, v: str) -> str:
        return _nonblank(v, "stability source")  # type: ignore[return-value]


class MeasureEntry(_Strict):
    measure: Name
    params: dict[str, Any] = Field(default_factory=dict)
    stability: StabilitySpec | None = None
    description: str | None = None


# --- designs -------------------------------------------------------------------------------------


class SampleSpec(_Strict):
    start: date | None = None
    end: date | None = None
    entities: list[Name] | None = None

    @model_validator(mode="after")
    def _order(self) -> SampleSpec:
        if self.start is not None and self.end is not None and self.end < self.start:
            raise ValueError("sample end is before its start")
        return self


class EventDesignSpec(_Strict):
    type: Literal["event"]
    event_source: Name
    event_type: Name
    align: Literal["close_to_close", "event_time_aware"]
    non_trading_day: Literal["next", "drop"]
    trim: tuple[int, int] | None = None
    """None: derived from the placebo's max_shift and the targets' spans (``EventDesign.trim_for``)."""
    post_after_seconds: float = Field(default=0.0, ge=0.0)
    calendar: Name = "XNYS"
    sample: SampleSpec = Field(default_factory=SampleSpec)


class AvailabilitySpec(_Strict):
    calendar: Name = "XNYS"
    cutoff_local: str = Field(default="16:00", pattern=r"^\d{2}:\d{2}$")
    lag_sessions: int = Field(default=0, ge=0)


class PanelDesignSpec(_Strict):
    type: Literal["panel"]
    event_source: Name
    event_type: Name
    windows: dict[Name, tuple[int, int]]
    period: Literal["week", "month", "quarter", "year"] = "month"
    min_entities: int = Field(default=10, ge=1)
    universe: Name
    universe_source: Name | None = None
    require_member: bool = True
    delisted_member: Literal["to_cash", "exclude"] = "to_cash"
    own_series_ended: Literal["drop", "to_cash"] = "drop"
    """A row whose own entity's series ends inside a window: dropped (survivorship, disclosed) or held as
    cash after its last observation."""
    min_benchmark_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    availability: AvailabilitySpec = Field(default_factory=AvailabilitySpec)
    sample: SampleSpec = Field(default_factory=SampleSpec)


DesignSpec = Annotated[EventDesignSpec | PanelDesignSpec, Field(discriminator="type")]


# --- tests, families, rule, robustness ------------------------------------------------------------


class TestSpec(_Strict):
    __test__ = False  # not a pytest class

    id: Name
    measure: Name
    target: Name
    controls: list[Name] = Field(default_factory=list)
    method: Literal["partial_spearman", "ols_hac", "pesaran_timmermann", "fama_macbeth", "quantile_sorts"]
    direction: Literal["positive", "negative"]
    effect: float | None = None
    primary: bool = False
    selection: bool = False
    reference_selector: str | None = None
    sibling_of: str | None = None
    lrv: Literal["ewc", "nw", "nw_legacy"] | None = None
    nw_lags: int | None = Field(default=None, ge=0)
    quantiles: int = Field(default=5, ge=2)
    overlapping: bool | None = None
    p_dist: Literal["t", "normal"] | None = None
    description: str | None = None

    @model_validator(mode="after")
    def _fields(self) -> TestSpec:
        if self.effect is not None and not (0.0 < abs(self.effect) < 1.0):
            raise ValueError(f"test {self.id!r}: effect is a correlation in (-1, 1) without 0")
        if self.reference_selector is not None:
            if self.reference_selector not in REFERENCE_SELECTORS:
                raise ValueError(f"test {self.id!r}: reference_selector must be one of {REFERENCE_SELECTORS}")
            if self.sibling_of is None:
                raise ValueError(
                    f"test {self.id!r}: a reference-selector test names the test it is sibling_of"
                )
        if self.method in NO_CONTROL_METHODS and self.controls:
            raise ValueError(
                f"test {self.id!r}: {self.method} takes no controls (they would be ignored); "
                "use a method that partials them out"
            )
        if self.lrv is not None and self.method not in LRV_METHODS_OF_TESTS:
            raise ValueError(
                f"test {self.id!r}: lrv applies only to {', '.join(LRV_METHODS_OF_TESTS)}; remove it from {self.method}"
            )
        if (self.lrv or "ewc") != "nw_legacy":
            if self.nw_lags is not None:
                raise ValueError(
                    f"test {self.id!r}: nw_lags applies only to lrv: nw_legacy; add `lrv: nw_legacy` to keep the "
                    "legacy Newey-West method (fixed lags), or remove nw_lags (EWC chooses its cosine terms from the sample)"
                )
            if self.p_dist is not None and self.method in LRV_METHODS_OF_TESTS:
                raise ValueError(
                    f"test {self.id!r}: p_dist applies only to lrv: nw_legacy; EWC uses Student's t(nu) and NW "
                    "fixed-b p-values"
                )
        if self.method == "quantile_sorts" and self.overlapping is None:
            raise ValueError(f"test {self.id!r}: quantile_sorts needs overlapping: true or false")
        if len(set(self.controls)) != len(self.controls):
            raise ValueError(f"test {self.id!r}: a control is listed twice")
        return self


class FamilySpec(_Strict):
    tests: list[Name] = Field(min_length=1)
    description: str | None = None


class DecisionRuleSpec(_Strict):
    analytic_alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    null_alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    bh_q: float = Field(default=0.10, gt=0.0, lt=1.0)


class PlaceboSpec(_Strict):
    enabled: bool = True
    max_shift: int = Field(default=60, ge=1)
    min_abs: int = Field(default=6, ge=1)
    exclusion_within: int = Field(default=1, ge=0)


class EncoderSplitSpec(_Strict):
    min_post_events: int = Field(default=20, ge=1)
    min_post_periods: int = Field(default=12, ge=2)
    power_floor: float = Field(default=0.5, gt=0.0, lt=1.0)


class RobustnessSpec(_Strict):
    freedman_lane_draws: int = Field(default=500, ge=1)
    placebo: PlaceboSpec = Field(default_factory=PlaceboSpec)
    encoder_split: EncoderSplitSpec = Field(default_factory=EncoderSplitSpec)
    max_skipped_share: float = Field(default=0.5, ge=0.0, le=1.0)


class TimelineSpec(_Strict):
    priors: dict[Name, list[Name]] = Field(default_factory=dict)
    reason: str | None = None


class EmbeddingSetSpec(_Strict):
    source: Name
    card_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


# --- the study -------------------------------------------------------------------------------------


class StudySpec(_Strict):
    """A study; see the module documentation."""

    schema_: Literal["quant-lab/study/v1"] = Field(alias="schema")
    id: Name
    label: Name
    question: str | None = None
    description: str | None = None
    seed: int = Field(ge=0)
    as_of: AwareDatetime
    sources: dict[Name, SourceSpec]
    design: DesignSpec
    embedding_set: EmbeddingSetSpec | None = None
    graph_rule: dict[str, Any] | None = None
    measures: dict[Name, MeasureEntry]
    targets: dict[Name, SeriesSpec]
    controls: dict[Name, ControlSpec] = Field(default_factory=dict)
    tests: list[TestSpec] = Field(min_length=1)
    families: dict[Name, FamilySpec] = Field(default_factory=dict)
    decision_rule: DecisionRuleSpec = Field(default_factory=DecisionRuleSpec)
    robustness: RobustnessSpec = Field(default_factory=RobustnessSpec)
    timeline: TimelineSpec = Field(default_factory=TimelineSpec)
    allow_no_baseline: dict[Name, str] = Field(default_factory=dict)

    def test(self, test_id: str) -> TestSpec:
        for t in self.tests:
            if t.id == test_id:
                return t
        raise QuantLabError("unknown_test", f"no test {test_id!r}")

    def families_of(self, test_id: str) -> list[str]:
        return [f for f, fam in self.families.items() if test_id in fam.tests]

    @model_validator(mode="after")
    def _references(self) -> StudySpec:
        from quant_lab.measures import get_measure  # registers the built-in measures

        problems: list[str] = []
        for col, m in self.measures.items():
            try:
                get_measure(m.measure)
            except QuantLabError as e:
                problems.append(f"measure column {col!r}: {e.message}")
        if self.graph_rule is not None:
            try:
                GraphRule(**self.graph_rule)
            except (TypeError, QuantLabError) as e:
                problems.append(f"graph_rule: {e}")
        names = [*self.measures, *self.targets, *self.controls]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            problems.append(f"column names used twice across measures, targets and controls: {dup}")
        panel = isinstance(self.design, PanelDesignSpec)
        if panel:
            if len(self.targets) != 1 or any(t.fn is not None for t in self.targets.values()):
                problems.append("a panel study has exactly one target, a total-return series without fn")
            if any(isinstance(c, PriorEventControlSpec) for c in self.controls.values()):
                problems.append("prior-event controls belong to event designs")
            target_names = set(self.design.windows)
        else:
            if any(t.fn is None for t in self.targets.values()):
                problems.append("every event-design target needs a fn")
            target_names = set(self.targets)
        methods = PANEL_METHODS if panel else EVENT_METHODS
        ids = [t.id for t in self.tests]
        if len(set(ids)) != len(ids):
            problems.append(f"test ids repeat: {sorted({i for i in ids if ids.count(i) > 1})}")
        for t in self.tests:
            if t.measure not in self.measures:
                problems.append(f"test {t.id!r}: measure column {t.measure!r} is not declared")
            if t.target not in target_names:
                problems.append(f"test {t.id!r}: target {t.target!r} is not one of {sorted(target_names)}")
            if t.method not in methods:
                problems.append(f"test {t.id!r}: method {t.method!r} is not one of {methods} for this design")
            for c in t.controls:
                if c not in self.controls and c not in self.measures:
                    problems.append(f"test {t.id!r}: control {c!r} is neither a control nor a measure column")
                if c == t.measure:
                    problems.append(f"test {t.id!r}: its measure {c!r} cannot be its own control")
            if t.sibling_of is not None and t.sibling_of not in ids:
                problems.append(f"test {t.id!r}: sibling_of {t.sibling_of!r} is not a test")
        directions = {t.id: t.direction for t in self.tests}
        in_family = {i for fam in self.families.values() for i in fam.tests}
        for t in self.tests:
            if t.primary and t.id not in in_family:
                problems.append(f"test {t.id!r} is primary but in no family: no decision would be made on it")
        for f, fam in self.families.items():
            unknown = [i for i in fam.tests if i not in directions]
            if unknown:
                problems.append(f"family {f!r}: unknown tests {unknown}")
                continue
            if len(set(fam.tests)) != len(fam.tests):
                problems.append(f"family {f!r}: a test is listed twice")
            if len({directions[i] for i in fam.tests}) > 1:
                problems.append(f"family {f!r}: its tests do not share one direction")
        for tid, reason in self.allow_no_baseline.items():
            if tid not in directions:
                problems.append(f"allow_no_baseline: {tid!r} is not a test")
            if not reason.strip():
                problems.append(f"allow_no_baseline: test {tid!r} needs a reason")
        if self.timeline.reason is not None and not self.timeline.reason.strip():
            problems.append("timeline reason must not be blank")
        if problems:
            raise ValueError("; ".join(problems))
        return self


# --- loading and hashing ---------------------------------------------------------------------------


def resolve_env(value: Any, where: str) -> Any:
    """``value`` with every ``${NAME}`` in its strings replaced by the environment variable (nested dicts and
    lists too); an unset variable is ``[missing_env]`` naming ``where``."""
    if isinstance(value, str):

        def sub(m: re.Match) -> str:
            name = m.group(1)
            if name not in os.environ:
                raise QuantLabError("missing_env", f"{where}: environment variable {name} is not set")
            return os.environ[name]

        return _ENV.sub(sub, value)
    if isinstance(value, dict):
        return {k: resolve_env(v, where) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_env(v, where) for v in value]
    return value


def load_study(path: str | Path) -> StudySpec:
    """Read a study YAML file (``yaml.safe_load``), resolve ``${ENV}`` in source configs, validate."""
    p = Path(path)
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise QuantLabError("bad_study", f"cannot read study {p.name!r}: {type(e).__name__}") from None
    if not isinstance(raw, dict):
        raise QuantLabError("bad_study", f"study {p.name!r} is not a mapping")
    sources = raw.get("sources")
    if isinstance(sources, dict):
        raw = dict(raw)
        raw["sources"] = {
            k: (
                {**v, "config": resolve_env(v["config"], f"source {k!r}")}
                if isinstance(v, dict) and "config" in v
                else v
            )
            for k, v in sources.items()
        }
    try:
        return StudySpec.model_validate(raw)
    except ValidationError as e:
        lines = [f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors()]
        raise QuantLabError("bad_study", f"study {p.name!r}: " + "; ".join(lines)) from None


def _drop_descriptions(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _drop_descriptions(v) for k, v in obj.items() if k != "description"}
    if isinstance(obj, list):
        return [_drop_descriptions(v) for v in obj]
    return obj


def canonical_analysis(spec: StudySpec) -> dict[str, Any]:
    """The blocks the analysis hash covers (see the module documentation)."""
    d = spec.model_dump(mode="json", by_alias=True)
    for key in ("id", "label", "question", "description"):
        d.pop(key, None)
    d["sources"] = {k: {"kind": v["kind"], "name": v["name"]} for k, v in d["sources"].items()}
    return _drop_descriptions(d)


def analysis_hash(spec: StudySpec) -> str:
    """sha256 of the canonical JSON of ``canonical_analysis(spec)``."""
    text = json.dumps(canonical_analysis(spec), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
