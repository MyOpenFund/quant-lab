"""The model protocol, its context, and the registry (spec §4.4).

A model sees only a ``DecisionContext``: the view at the decision instant, the universe, the portfolio state,
a seeded generator, a ``MarketReader`` (total returns in the sheet's conventions) and ``InputServices`` (the
measure cache, the variant and the vector / token lookups the 2b-2 nulls substitute). ``build_model(name,
version, params)`` looks in the registry, then in the ``quant_lab.models`` entry points; the sheet pins the
version.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import inspect
import math
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel, ValidationError

from quant_lab.backtest.accounting import PortfolioState
from quant_lab.backtest.market import MarketReader
from quant_lab.errors import QuantLabError

__all__ = [
    "DecisionContext",
    "InputServices",
    "LabelSet",
    "Model",
    "ModelCard",
    "ModelInfo",
    "Prediction",
    "build_model",
    "list_models",
    "make_context",
    "model",
    "model_code_version",
    "validate_prediction",
]


@dataclass(frozen=True)
class InputServices:
    cache: Any = None
    variant: str = "real"
    vectors: Callable | None = None
    tokens: Callable | None = None


@dataclass(frozen=True)
class DecisionContext:
    view: Any
    at: datetime
    universe: tuple[str, ...]
    state: PortfolioState
    rng: np.random.Generator
    market: MarketReader
    inputs: InputServices = field(default_factory=InputServices)


@dataclass(frozen=True)
class Prediction:
    scores: Mapping[str, float]
    expected_return: Mapping[str, float] | None = None
    uncertainty: Mapping[str, float] | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LabelSet:
    at: datetime
    rows: tuple = ()

    @classmethod
    def empty(cls, at: datetime) -> LabelSet:
        return cls(at)


@dataclass(frozen=True)
class ModelCard:
    model_id: str
    description: str
    training_cutoff: date | None
    cutoff_source: str
    disclosure: str


@dataclass(frozen=True)
class ModelInfo:
    name: str
    version: str
    params: type[BaseModel]
    lookback: int
    horizon: int
    inputs: tuple[Literal["prices", "documents", "vectors", "series"], ...]
    card: ModelCard | None = None
    needs_labels: bool = False


class Model(Protocol):
    info: ModelInfo

    def fit(self, ctx: DecisionContext, labels: LabelSet) -> str: ...

    def predict(self, ctx: DecisionContext) -> Prediction: ...


_REGISTRY: dict[str, dict[str, type]] = {}


def model(cls: type) -> type:
    """Register a model class (its ``info`` names it and its version)."""
    info = cls.info
    _REGISTRY.setdefault(info.name, {})[info.version] = cls
    return cls


def _entry_point_classes(name: str) -> list[type]:
    out = []
    for ep in md.entry_points(group="quant_lab.models"):
        if ep.name == name:
            out.append(ep.load())
    return out


def list_models() -> dict[str, list[str]]:
    found = {k: sorted(v) for k, v in _REGISTRY.items()}
    for ep in md.entry_points(group="quant_lab.models"):
        try:
            cls = ep.load()
            found.setdefault(cls.info.name, []).append(cls.info.version)
        except (ImportError, AttributeError):  # a broken plugin is listed by name only
            found.setdefault(ep.name, [])
    return found


def build_model(name: str, version: str, params: Mapping[str, Any] | None = None):
    versions = dict(_REGISTRY.get(name, {}))
    for cls in _entry_point_classes(name):
        versions[cls.info.version] = cls
    if not versions:
        raise QuantLabError("unknown_model", f"no model {name!r}; available: {sorted(list_models())}")
    cls = versions.get(str(version))
    if cls is None:
        raise QuantLabError(
            "model_version_mismatch",
            f"model {name!r} has versions {sorted(versions)!r}, not {str(version)!r}",
        )
    try:
        p = cls.info.params.model_validate(dict(params or {}))
    except ValidationError as e:
        msg = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
        raise QuantLabError("bad_model_params", f"model {name!r}: {msg}") from None
    return cls(p)


def model_code_version(m) -> dict:
    mod = sys.modules.get(type(m).__module__)
    top = type(m).__module__.split(".")[0]
    dist = md.packages_distributions().get(top)
    if dist:
        name = dist[0]
        return {"distribution": name, "version": md.version(name), "source_sha256": None}
    try:
        src = inspect.getsource(mod) if mod is not None else inspect.getsource(type(m))
    except (OSError, TypeError):
        src = repr(type(m))
    return {"distribution": None, "version": None, "source_sha256": hashlib.sha256(src.encode()).hexdigest()}


def validate_prediction(p: Prediction, universe) -> None:
    members = set(universe)
    outside = sorted(set(p.scores) - members)
    if outside:
        raise QuantLabError(
            "prediction_outside_universe", f"scores for entities outside the universe: {outside[:5]}"
        )
    for e, v in p.scores.items():
        if v is None or (isinstance(v, float) and math.isinf(v)):
            raise QuantLabError("bad_prediction", f"score of {e!r} is {v!r}: use a finite number or NaN")


def make_context(
    view, at, universe, book, rng, inputs: InputServices | None = None, state=None
) -> DecisionContext:
    from quant_lab.pit.calendar import TradingCalendar

    st = state or PortfolioState(at, 0.0, 0.0, {}, {}, {})
    cal = book.calendar if hasattr(book, "calendar") else TradingCalendar("XNYS")
    return DecisionContext(
        view, at, tuple(universe), st, rng, MarketReader(view, book, cal), inputs or InputServices()
    )
