"""Models: the protocol, the registry (``quant_lab.models`` entry points) and the built-ins."""

from __future__ import annotations

from quant_lab.backtest.models import builtin, rule  # noqa: F401  (register the built-ins)
from quant_lab.backtest.models.base import (
    DecisionContext,
    InputServices,
    LabelSet,
    Model,
    ModelCard,
    ModelInfo,
    Prediction,
    build_model,
    list_models,
    make_context,
    model,
    model_code_version,
    validate_prediction,
)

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
