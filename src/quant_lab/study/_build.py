"""Turns the study's declarative blocks into the design objects (targets, controls, measures, designs)."""

from __future__ import annotations

from datetime import time, timedelta
from typing import Any

from quant_lab.designs import (
    AttrControl,
    EventDesign,
    MeasureSpec,
    PanelDesign,
    PriorEventControl,
    Target,
    TargetSpec,
)
from quant_lab.designs.targets import (
    abs_change,
    fwd_mean_abs,
    signed_change,
    trailing_mean_abs,
    window_change,
)
from quant_lab.measures import get_measure
from quant_lab.pit.availability import AvailabilityRule
from quant_lab.study.spec import (
    AttrControlSpec,
    EventDesignSpec,
    PanelDesignSpec,
    PriorEventControlSpec,
    SeriesSpec,
    StudySpec,
    TargetFnSpec,
)

__all__ = [
    "build_controls",
    "build_design",
    "build_measures",
    "build_targets",
    "effective_params",
    "target_fn",
]


def target_fn(spec: TargetFnSpec) -> Target:
    if spec.name == "abs_change":
        fn = abs_change
    elif spec.name == "signed_change":
        fn = signed_change
    elif spec.name == "fwd_mean_abs":
        fn = fwd_mean_abs(*spec.args)
    elif spec.name == "trailing_mean_abs":
        fn = trailing_mean_abs(*spec.args)
    else:
        fn = window_change(*spec.args)
    return fn.with_scale(spec.scale) if spec.scale is not None else fn


def _series(spec: SeriesSpec) -> TargetSpec:
    return TargetSpec(spec.source, spec.series_id, target_fn(spec.fn) if spec.fn else None, spec.entity)


def build_targets(study: StudySpec) -> dict[str, TargetSpec]:
    return {k: _series(v) for k, v in study.targets.items()}


def build_controls(study: StudySpec, names: list[str] | None = None) -> dict[str, Any]:
    """The study's controls (all, or the named control columns) as design controls."""
    out: dict[str, Any] = {}
    for k, c in study.controls.items():
        if names is not None and k not in names:
            continue
        if isinstance(c, AttrControlSpec):
            out[k] = AttrControl(c.key)
        elif isinstance(c, PriorEventControlSpec):
            out[k] = PriorEventControl(c.source, c.prior_type, _series(c.target))
        else:
            out[k] = TargetSpec(c.source, c.series_id, target_fn(c.fn), c.entity)
    return out


def effective_params(study: StudySpec, column: str) -> dict[str, Any]:
    """A measure column's parameters with the study defaults filled in: ``vector_source`` from the
    embedding set (encoder-based measures that take it) and ``rule`` from the study's graph rule
    (measures that take a rule), when the column does not set them."""
    entry = study.measures[column]
    m = get_measure(entry.measure)
    allowed = getattr(m, "PARAMS", None)
    params = dict(entry.params)
    if (
        study.embedding_set is not None
        and m.info.encoder_based
        and "vector_source" not in params
        and (allowed is None or "vector_source" in allowed)
    ):
        params["vector_source"] = study.embedding_set.source
    if study.graph_rule is not None and "rule" not in params and allowed is not None and "rule" in allowed:
        params["rule"] = dict(study.graph_rule)
    return params


def build_measures(study: StudySpec) -> dict[str, MeasureSpec]:
    return {k: MeasureSpec(v.measure, effective_params(study, k)) for k, v in study.measures.items()}


def build_design(study: StudySpec) -> EventDesign | PanelDesign:
    d = study.design
    if isinstance(d, EventDesignSpec):
        return EventDesign(
            d.event_type,
            d.align,
            d.non_trading_day,
            trim=tuple(d.trim) if d.trim is not None else None,
            max_shift=study.robustness.placebo.max_shift,
            post_after=timedelta(seconds=d.post_after_seconds),
            calendar=d.calendar,
        )
    assert isinstance(d, PanelDesignSpec)
    hh, mm = (int(x) for x in d.availability.cutoff_local.split(":"))
    return PanelDesign(
        {k: tuple(v) for k, v in d.windows.items()},
        period=d.period,
        min_entities=d.min_entities,
        universe=d.universe,
        universe_source=d.universe_source,
        availability=AvailabilityRule(d.availability.calendar, time(hh, mm), d.availability.lag_sessions),
        require_member=d.require_member,
        event_type=d.event_type,
        delisted_member=d.delisted_member,
        own_series_ended=d.own_series_ended,
        min_benchmark_coverage=d.min_benchmark_coverage,
    )
