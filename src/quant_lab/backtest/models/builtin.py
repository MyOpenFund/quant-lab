"""Built-in models, version "1": rule-based, no training (cards say so).

- ``measure_score``: a registered measure of each member's latest document (see ``MeasureScore``);
- ``constant``: every member scores ``value`` (the null-signal baseline);
- ``momentum``: ``TR[-1-skip] / TR[-1-lookback] - 1`` (Jegadeesh and Titman 1993; 12-1 defaults
  ``lookback`` 252, ``skip`` 21 [OURS]);
- ``moving_average``: ``mean(TR[-fast:]) / mean(TR[-slow:]) - 1`` (Brock, Lakonishok and LeBaron 1992 family;
  ``fast`` 50, ``slow`` 200 [OURS]).
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import timedelta
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from quant_lab.backtest.cache import MeasureCache, MeasureKey, params_hash
from quant_lab.backtest.models.base import ModelCard, ModelInfo, Prediction, model
from quant_lab.errors import QuantLabError
from quant_lab.graph.rule import GraphRule
from quant_lab.measures.base import bind_measure, get_measure

__all__ = [
    "MEASURE_SCORE_MAX_AGE_DAYS",
    "MEASURE_SCORE_MAX_DAYS",
    "SESSIONS_PER_YEAR",
    "Constant",
    "MeasureScore",
    "MeasureScoreParams",
    "Momentum",
    "MovingAverage",
    "measure_score_lookback",
]

# The newest document older than this many days is no item (the phase 1 novelty gap window).
MEASURE_SCORE_MAX_AGE_DAYS = 400
# ``max_age_days`` and ``window_days`` above this many days (a century) are refused [OURS: a bound, so that no
# window reaches before the calendar].
MEASURE_SCORE_MAX_DAYS = 36500
# Calendar days become sessions at this rate in ``measure_score``'s declared look-back [OURS].
SESSIONS_PER_YEAR = 252
DAYS_PER_YEAR = 365

_RULE = "rule-based, no training"


def _card(name: str) -> ModelCard:
    return ModelCard(name, _RULE, None, "none", f"{name}: {_RULE}; no look-ahead from training")


class _P(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ConstantParams(_P):
    value: float = 1.0


class MomentumParams(_P):
    lookback: int = Field(default=252, ge=1)
    skip: int = Field(default=21, ge=0)

    @model_validator(mode="after")
    def _order(self):
        if self.skip >= self.lookback:
            raise ValueError("skip must be smaller than lookback")
        return self


class MAParams(_P):
    fast: int = Field(default=50, ge=1)
    slow: int = Field(default=200, ge=2)

    @model_validator(mode="after")
    def _order(self):
        if self.fast >= self.slow:
            raise ValueError("fast must be smaller than slow")
        return self


class _Base:
    def __init__(self, params) -> None:
        self.params = params

    def fit(self, ctx, labels) -> str:
        return ""


@model
class Constant(_Base):
    info = ModelInfo("constant", "1", ConstantParams, 0, 0, (), _card("constant"))

    def predict(self, ctx) -> Prediction:
        return Prediction({e: float(self.params.value) for e in ctx.universe})


@model
class Momentum(_Base):
    info = ModelInfo("momentum", "1", MomentumParams, 252, 0, ("prices",), _card("momentum"))

    def __init__(self, params) -> None:
        super().__init__(params)
        self.info = replace(type(self).info, lookback=params.lookback)  # momentum(504) reports 504

    def predict(self, ctx) -> Prediction:
        p = self.params
        tr = ctx.market.total_return(ctx.universe, p.lookback + 1)
        v = tr.to_numpy(dtype=float)
        if len(v) < p.lookback + 1:
            return Prediction(dict.fromkeys(ctx.universe, math.nan))
        a, b = v[-1 - p.lookback], v[-1 - p.skip]
        ok = np.isfinite(a) & np.isfinite(b) & (a != 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(ok, b / np.where(ok, a, 1.0) - 1.0, np.nan)
        return Prediction(dict(zip(tr.columns, s.tolist(), strict=True)))


@model
class MovingAverage(_Base):
    info = ModelInfo("moving_average", "1", MAParams, 200, 0, ("prices",), _card("moving_average"))

    def __init__(self, params) -> None:
        super().__init__(params)
        self.info = replace(type(self).info, lookback=params.slow)

    def predict(self, ctx) -> Prediction:
        p = self.params
        tr = ctx.market.total_return(ctx.universe, p.slow)
        v = tr.to_numpy(dtype=float)
        if len(v) < p.slow:
            return Prediction(dict.fromkeys(ctx.universe, math.nan))
        v = v[-p.slow :]
        s = v[-p.fast :].mean(axis=0) / v.mean(axis=0) - 1.0  # a NaN anywhere in the window gives NaN
        s = np.where(np.isfinite(s), s, np.nan)
        return Prediction(dict(zip(tr.columns, s.tolist(), strict=True)))


class MeasureScoreParams(_P):
    measure: str
    measure_params: dict[str, Any] = Field(default_factory=dict)
    text_source: str
    doc_type: str
    entity_scheme: str | None = None
    max_age_days: float = Field(default=MEASURE_SCORE_MAX_AGE_DAYS, ge=0, le=MEASURE_SCORE_MAX_DAYS)
    combine: Literal["latest", "mean_window"] = "latest"
    window_days: float | None = Field(default=None, gt=0, le=MEASURE_SCORE_MAX_DAYS)
    evaluate_at: Literal["document", "decision"] = "document"

    @model_validator(mode="after")
    def _check(self):
        try:
            get_measure(self.measure)
        except QuantLabError as e:
            raise ValueError(str(e)) from None
        if self.combine == "mean_window" and self.window_days is None:
            raise ValueError("combine mean_window needs window_days")
        if self.combine != "mean_window" and self.window_days is not None:
            raise ValueError("window_days is read only with combine mean_window")
        own = self.measure_params.get("text_source", self.text_source)
        if own != self.text_source:
            raise ValueError(
                f"measure_params.text_source {own!r} differs from text_source {self.text_source!r}"
            )
        if "rule" in self.measure_params and not isinstance(self.measure_params["rule"], dict):
            raise ValueError("measure_params.rule must be a mapping of GraphRule fields")
        try:
            params_hash(self.measure_params)
        except QuantLabError as e:
            raise ValueError(str(e)) from None
        return self


def measure_score_lookback(max_age_days: float, window_days: float | None) -> int:
    """The declared look-back in sessions: ``ceil(max(max_age_days, window_days or 0) * 252 / 365)``."""
    return math.ceil(max(max_age_days, window_days or 0) * SESSIONS_PER_YEAR / DAYS_PER_YEAR)


def _score_card(p: MeasureScoreParams) -> ModelCard:
    vs = p.measure_params.get("vector_source")
    if vs is None:
        return ModelCard(f"measure_score:{p.measure}", _RULE, None, "none",
                         f"measure_score ({p.measure}): {_RULE}; encoder-free")  # fmt: skip
    return ModelCard(
        f"measure_score:{p.measure}",
        _RULE,
        None,
        f"the encoder card of vector source {vs!r}, read in the view (its key enters the measure cache)",
        f"measure_score ({p.measure}): {_RULE}; encoder-based: the encoder's training cutoff applies, and the "
        "view discloses an encoder whose cutoff is not before the decision",
    )


def _known(d) -> dict[str, str]:
    return {"doc_id": d.doc_id, "known_at": d.known_at.at.isoformat()}


def _order(d):
    return (d.known_at.at, d.released_at, d.doc_id)


@model
class MeasureScore(_Base):
    """At each decision, for each member, the latest visible document of ``doc_type`` known within
    ``max_age_days`` (ties: later ``released_at``, then larger ``doc_id``) is the item, and its measure is the
    score; ``combine: mean_window`` averages the non-NaN values of the documents known in
    ``(at - window_days, at]``. No document (or no non-NaN value) gives NaN. Each value is the measure in the
    view at ``eval_at``: the document's ``known_at`` (``evaluate_at: document``, the default: computed once per
    run) or the decision (``decision``); the phase 1 measure contract makes the two equal. Values go through
    ``ctx.inputs.cache`` (a ``MeasureCache``) when there is one, keyed with ``ctx.inputs.variant``; vectors and
    tokens come from ``ctx.inputs`` when substituted. ``meta["items"]`` names each member's item (a list of
    them with ``mean_window``)."""

    info = ModelInfo("measure_score", "1", MeasureScoreParams, measure_score_lookback(MEASURE_SCORE_MAX_AGE_DAYS,
                     None), 0, ("documents", "vectors"), _card("measure_score"))  # fmt: skip

    def __init__(self, params) -> None:
        super().__init__(params)
        p = params
        self._mparams = {**p.measure_params, "text_source": p.text_source}
        self._phash = params_hash(self._mparams)
        rule = p.measure_params.get("rule")
        self._rhash = GraphRule(**rule).rule_hash if rule is not None else ""
        self.info = replace(type(self).info, lookback=measure_score_lookback(p.max_age_days, p.window_days),
                            card=_score_card(p))  # fmt: skip

    def _items(self, ctx) -> dict[str, list]:
        p = self.params
        members = set(ctx.universe)
        out: dict[str, list] = {}
        for d in ctx.view.documents(p.text_source, p.doc_type):
            if d.entity.value in members and (p.entity_scheme is None or d.entity.scheme == p.entity_scheme):
                out.setdefault(d.entity.value, []).append(d)
        at = ctx.at
        if p.combine == "latest":
            lo = at - timedelta(days=p.max_age_days)
            picked = {
                e: [max(c, key=_order)]
                for e, ds in out.items()
                if (c := [d for d in ds if d.known_at.at >= lo])
            }
        else:
            lo = at - timedelta(days=p.window_days)
            picked = {
                e: sorted(c, key=_order)
                for e, ds in out.items()
                if (c := [d for d in ds if d.known_at.at > lo])
            }
        return picked

    def _check_inputs(self, inputs) -> None:
        cache = inputs.cache
        if cache is None:
            return
        if not isinstance(cache, MeasureCache):
            raise QuantLabError(
                "bad_cache", f"measure_score reads a MeasureCache, got {type(cache).__name__}"
            )
        if inputs.data_fingerprint is None:
            raise QuantLabError(
                "bad_option", "a measure cache needs InputServices.data_fingerprint (the data the view serves; "
                "the engine sets it): without it a value could be served on other data",
            )  # fmt: skip
        if (inputs.vectors is not None or inputs.tokens is not None) and inputs.variant == "real":
            raise QuantLabError(
                "bad_option", "substituted vectors or tokens with a measure cache need their own variant (not "
                "'real'): the variant is the cache's name for the inputs",
            )  # fmt: skip

    def _vectors(self, inputs, d, eval_at):
        """The vector lookup builder. At the decision clock the default lookup is held to the document's clock
        for the encoder (refused or disclosed as at the document clock); a substituted one is used as is."""
        vs = self.params.measure_params.get("vector_source")
        if inputs.vectors is not None or vs is None or eval_at == d.known_at.at:
            return inputs.vectors

        def build(view):
            def lookup(ids):
                view._encoder_check(vs, d.known_at.at)
                return view.vectors(vs, ids)

            return lookup

        return build

    def predict(self, ctx) -> Prediction:
        p = self.params
        inputs = ctx.inputs
        self._check_inputs(inputs)
        cache = inputs.cache
        vs = p.measure_params.get("vector_source")
        # the encoder card enters the key when the real vectors are read (in both modes, so a missing vector
        # source behaves the same with and without a cache)
        card = ctx.view.encoder_card(vs).card_hash if vs is not None and inputs.vectors is None else ""
        items = self._items(ctx)

        def value(d) -> float:
            eval_at = d.known_at.at if p.evaluate_at == "document" else ctx.at
            fn = bind_measure(p.measure, {"source": p.text_source, "doc_id": d.doc_id}, self._mparams,
                              vectors=self._vectors(inputs, d, eval_at), tokens=inputs.tokens)  # fmt: skip
            view = ctx.view.at(eval_at)
            if cache is None:
                return fn(view)
            key = MeasureKey(p.measure, self._phash, self._rhash, card, inputs.data_fingerprint, p.text_source,
                             d.doc_id, eval_at.isoformat(), inputs.variant, view.basis,
                             view.strict_encoder)  # fmt: skip
            return cache.get_or_compute(key, fn, view=view)

        scores: dict[str, float] = {}
        meta: dict[str, Any] = {}
        for e in ctx.universe:
            ds = items.get(e)
            if not ds:
                scores[e] = math.nan
                continue
            vals = [value(d) for d in ds]
            kept = [v for v in vals if not math.isnan(v)]
            scores[e] = sum(kept) / len(kept) if kept else math.nan
            meta[e] = _known(ds[0]) if p.combine == "latest" else [_known(d) for d in ds]
        return Prediction(scores, meta={"items": meta})
