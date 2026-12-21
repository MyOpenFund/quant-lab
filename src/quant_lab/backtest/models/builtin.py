"""Built-in price models, version "1": rule-based, no training (cards say so).

- ``constant``: every member scores ``value`` (the null-signal baseline);
- ``momentum``: ``TR[-1-skip] / TR[-1-lookback] - 1`` (Jegadeesh and Titman 1993; 12-1 defaults
  ``lookback`` 252, ``skip`` 21 [OURS]);
- ``moving_average``: ``mean(TR[-fast:]) / mean(TR[-slow:]) - 1`` (Brock, Lakonishok and LeBaron 1992 family;
  ``fast`` 50, ``slow`` 200 [OURS]).
"""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, model_validator

from quant_lab.backtest.models.base import ModelCard, ModelInfo, Prediction, model

__all__ = ["Constant", "Momentum", "MovingAverage"]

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

    def predict(self, ctx) -> Prediction:
        p = self.params
        tr = ctx.market.total_return(ctx.universe, p.lookback + 1)
        out = {}
        for e in ctx.universe:
            col = tr[e] if e in tr.columns else None
            if col is None or len(col) < p.lookback + 1:
                out[e] = math.nan
                continue
            a, b = col.iloc[-1 - p.lookback], col.iloc[-1 - p.skip]
            out[e] = float(b / a - 1.0) if math.isfinite(a) and math.isfinite(b) and a else math.nan
        return Prediction(out)


@model
class MovingAverage(_Base):
    info = ModelInfo("moving_average", "1", MAParams, 200, 0, ("prices",), _card("moving_average"))

    def predict(self, ctx) -> Prediction:
        p = self.params
        tr = ctx.market.total_return(ctx.universe, p.slow)
        out = {}
        for e in ctx.universe:
            col = tr[e] if e in tr.columns else None
            if col is None or len(col) < p.slow or col.isna().any():
                out[e] = math.nan
                continue
            out[e] = float(col.iloc[-p.fast :].mean() / col.iloc[-p.slow :].mean() - 1.0)
        return Prediction(out)
