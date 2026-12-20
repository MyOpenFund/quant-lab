"""Measures: the registry (``base``) and the registered measures, loaded on import (spec §5.7)."""

from quant_lab.measures import base, graphs, novelty, subgraphs  # noqa: F401  (they register their measures on import)
from quant_lab.measures.base import (
    MeasureContext,
    MeasureInfo,
    bind_measure,
    compute,
    get_measure,
    list_measures,
    make_context,
    measure,
)

__all__ = [
    "MeasureContext",
    "MeasureInfo",
    "bind_measure",
    "compute",
    "get_measure",
    "list_measures",
    "make_context",
    "measure",
]
