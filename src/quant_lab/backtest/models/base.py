"""The model protocol, its context, and the registry.

A model sees only a ``DecisionContext``: the view at the decision instant, the universe, the portfolio state,
a seeded generator, a ``MarketReader`` (total returns in the sheet's conventions) and ``InputServices`` (the
measure cache, the variant and the vector / token lookups the nulls substitute). ``build_model(name,
version, params)`` looks in the registry, then in the ``quant_lab.models`` entry points; the sheet pins the
version.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import inspect
import math
import numbers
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
    "params_dump",
    "refuse_labels",
    "validate_prediction",
]


@dataclass(frozen=True)
class InputServices:
    """What a model reads beside the view: ``cache`` (a ``MeasureCache`` or None), ``variant`` (the name of the
    inputs: ``"real"`` for the real ones; substituted ``vectors`` or ``tokens`` with a cache need another name),
    the substituted lookups, and ``data_fingerprint`` (the data the view serves, set by the engine; a cache is
    only used when it is known)."""

    cache: Any = None
    variant: str = "real"
    vectors: Callable | None = None
    tokens: Callable | None = None
    data_fingerprint: str | None = None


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
    """A model keeps state only through ``fit``: ``predict(ctx)`` is a function of the context and the latest
    fit state. A rerun (the look-ahead test, a null) builds a fresh instance, calls ``fit`` where the run did and
    replays or recomputes predictions, so a model that carries state from one ``predict`` to the next, or keeps
    it in module or class attributes, or reads files outside the catalog, is outside the contract: a stateful
    ``predict`` fails the look-ahead test by design."""

    info: ModelInfo

    def fit(self, ctx: DecisionContext, labels: LabelSet) -> str: ...

    def predict(self, ctx: DecisionContext) -> Prediction: ...


_REGISTRY: dict[str, dict[str, type]] = {}
ENTRY_POINT_GROUP = "quant_lab.models"


def model(cls: type) -> type:
    """Register a model class (its ``info`` names it and its version). A second class for one (name,
    version) is refused (``[model_conflict]``)."""
    info = cls.info
    have = _REGISTRY.get(info.name, {}).get(info.version)
    if have is not None and have is not cls:
        raise QuantLabError(
            "model_conflict",
            f"model {info.name!r} version {info.version!r} is already registered by "
            f"{have.__module__}.{have.__qualname__}",
        )
    _REGISTRY.setdefault(info.name, {})[info.version] = cls
    return cls


def _load(ep) -> type:
    """The class behind one entry point, refused when broken or named otherwise (``[bad_model_plugin]``)."""
    where = f"entry point {ep.name!r} = {ep.value!r} in {ENTRY_POINT_GROUP}"
    try:
        cls = ep.load()
        info = cls.info
        name, version = info.name, str(info.version)
    except Exception as e:  # any failure of a plugin is reported the same way
        raise QuantLabError("bad_model_plugin", f"{where} cannot be loaded: {type(e).__name__}: {e}") from e
    if name != ep.name:
        raise QuantLabError("bad_model_plugin", f"{where} declares the model {name!r}: name them the same")
    have = _REGISTRY.get(name, {}).get(version)
    if have is not None and have is not cls:  # a plugin may also register itself with @model
        raise QuantLabError(
            "model_conflict", f"{where} declares {name!r} version {version!r}, already a registered model"
        )
    return cls


def _plugins(name: str | None = None) -> dict[str, dict[str, type]]:
    """Entry-point models (all, or those named ``name``); collisions refused (``[model_conflict]``)."""
    out: dict[str, dict[str, type]] = {}
    for ep in md.entry_points(group=ENTRY_POINT_GROUP):
        if name is not None and ep.name != name:
            continue
        cls = _load(ep)
        v = str(cls.info.version)
        have = out.setdefault(ep.name, {}).get(v)
        if have is not None and have is not cls:
            raise QuantLabError(
                "model_conflict",
                f"two plugins declare {ep.name!r} version {v!r}: {have.__module__} and {cls.__module__}",
            )
        out[ep.name][v] = cls
    return out


def list_models() -> dict[str, list[str]]:
    """Every model name with its versions, sorted, built-ins first then plugins (a broken or colliding
    plugin is refused, as in ``build_model``)."""
    found = {k: set(v) for k, v in _REGISTRY.items()}
    for k, v in _plugins().items():
        found.setdefault(k, set()).update(v)
    return {k: sorted(v) for k, v in sorted(found.items())}


def builtin_model_info(name: str, version: str, params: Mapping[str, Any] | None = None):
    """The ``ModelInfo`` of a registered (built-in or ``@model``) model built from ``params``, reading no entry
    point (no installed metadata, no plugin import); ``None`` for a model the registry lacks or bad params. For
    ``explain``, which reads only the sheet."""
    cls = _REGISTRY.get(name, {}).get(str(version))
    if cls is None:
        return None
    try:
        return cls(cls.info.params.model_validate(dict(params or {}))).info
    except (ValidationError, QuantLabError):
        return None


def _validated_params(name: str, cls: type, params: Mapping[str, Any] | None) -> BaseModel:
    try:
        return cls.info.params.model_validate(dict(params or {}))
    except ValidationError as e:
        msg = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
        raise QuantLabError("bad_model_params", f"model {name!r}: {msg}") from None


def params_dump(name: str, version: str, params: Mapping[str, Any] | None) -> dict | None:
    """``params`` as the model validates them (defaults filled, values coerced), as JSON: what the sheet hash
    reads, so a default written or left out, or ``252.0`` for ``252``, is one sheet. The registry first; the
    ``quant_lab.models`` entry points only when the registry has no model ``name`` at ``version`` (so a sheet
    naming a registered model and version never imports a plugin). ``None`` for an unknown name or version (the params are then
    hashed as written); refused params raise ``[bad_model_params]``."""
    cls = _REGISTRY.get(name, {}).get(str(version))
    if cls is None:
        cls = _plugins(name).get(name, {}).get(str(version))
    if cls is None:
        return None
    return _validated_params(name, cls, params).model_dump(mode="json")


def build_model(name: str, version: str, params: Mapping[str, Any] | None = None):
    """The registry first, then the ``quant_lab.models`` entry points named ``name``. Refused: an unknown
    name, a version that is not there, bad params, a broken plugin, or a plugin colliding with a registered
    (name, version)."""
    versions = dict(_REGISTRY.get(name, {}))
    for v, cls in _plugins(name).get(name, {}).items():
        versions.setdefault(v, cls)
    if not versions:
        known = sorted(set(_REGISTRY) | {ep.name for ep in md.entry_points(group=ENTRY_POINT_GROUP)})
        raise QuantLabError("unknown_model", f"no model {name!r}; available: {known}")
    cls = versions.get(str(version))
    if cls is None:
        raise QuantLabError(
            "model_version_mismatch",
            f"model {name!r} has versions {sorted(versions)!r}, not {str(version)!r}",
        )
    return cls(_validated_params(name, cls, params))


def refuse_labels(info: ModelInfo) -> None:
    """A model that declares ``needs_labels`` is refused (``[labels_unavailable]``): this version builds no
    labels, and ``fit`` would train on an empty set."""
    if getattr(info, "needs_labels", False):
        raise QuantLabError(
            "labels_unavailable", f"model {info.name!r} version {info.version!r} needs labels (needs_labels) and "
            "this version of quant-lab builds none: it would be trained on an empty set",
        )  # fmt: skip


def model_code_version(m) -> dict:
    """``{"distribution", "version", "source_sha256"}``: the installed distribution of the model's top
    package (``None`` when not installed) and always the sha256 of the model's module source."""
    mod = sys.modules.get(type(m).__module__)
    top = type(m).__module__.split(".")[0]
    dist = md.packages_distributions().get(top)
    try:
        src = inspect.getsource(mod) if mod is not None else inspect.getsource(type(m))
    except (OSError, TypeError):
        src = repr(type(m))
    sha = hashlib.sha256(src.encode()).hexdigest()
    if dist:
        return {"distribution": dist[0], "version": md.version(dist[0]), "source_sha256": sha}
    return {"distribution": None, "version": None, "source_sha256": sha}


def _number(where: str, e: str, v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        raise QuantLabError("bad_prediction", f"{where} of {e!r} is {v!r}: use a real number or NaN")
    x = float(v)
    if math.isinf(x):
        raise QuantLabError("bad_prediction", f"{where} of {e!r} is {v!r}: use a finite number or NaN")
    return x


def validate_prediction(p: Prediction, universe) -> Prediction:
    """``p`` with every value coerced with ``float``. Refused: keys outside the universe
    (``[prediction_outside_universe]``) and, in scores, expected returns and uncertainties, a value that is
    not a real number (strings, complex, booleans, ``None``) or is infinite (``[bad_prediction]``), and a
    ``meta`` that is not a mapping (``[bad_prediction]``; it is copied, and compared exactly by the look-ahead
    test). NaN is allowed (no view on that member)."""
    if not isinstance(p.meta, Mapping):
        raise QuantLabError("bad_prediction", f"meta must be a mapping, got {type(p.meta).__name__}")
    members = set(universe)
    out = {}
    for where, values in (("score", p.scores), ("expected_return", p.expected_return),
                          ("uncertainty", p.uncertainty)):  # fmt: skip
        if values is None:
            out[where] = None
            continue
        outside = sorted(set(values) - members)
        if outside:
            raise QuantLabError(
                "prediction_outside_universe", f"{where} for entities outside the universe: {outside[:5]}"
            )
        out[where] = {e: _number(where, e, v) for e, v in values.items()}
    return Prediction(out["score"], out["expected_return"], out["uncertainty"], dict(p.meta))


def make_context(
    view, at, universe, book, rng, inputs: InputServices | None = None, state=None
) -> DecisionContext:
    from quant_lab.pit.calendar import TradingCalendar

    if view.as_of != at:
        raise QuantLabError(
            "bad_context",
            f"the view is at {view.as_of.isoformat()}, the decision at {at.isoformat()}: use view.at(at)",
        )
    st = state or PortfolioState(at, 0.0, 0.0, {}, {}, {})
    cal = book.calendar if hasattr(book, "calendar") else TradingCalendar("XNYS")
    return DecisionContext(
        view, at, tuple(universe), st, rng, MarketReader(view, book, cal), inputs or InputServices()
    )
