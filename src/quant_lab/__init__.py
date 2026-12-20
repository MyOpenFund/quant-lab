"""quant-lab: point-in-time tests of whether dated text tells markets something new.

The public surface is listed in ``docs/PUBLIC_API.md``: the names below, ``quant_lab.stats`` (inference)
and ``quant_lab.graph`` (graphs over vectors).
"""

from quant_lab.data.records import Chunk, Document, EntityRef, Event
from quant_lab.data.series import SeriesFrame
from quant_lab.data.snapshot import DataSnapshot, create_snapshot, read_snapshot, verify_snapshot
from quant_lab.encode.cards import EncoderCard
from quant_lab.encode.store import EmbeddingSet, load_embedding_set, save_embedding_set
from quant_lab.errors import LookAheadError, QuantLabError, QuantLabWarning
from quant_lab.measures import MeasureInfo, measure
from quant_lab.pit.availability import AvailabilityRule
from quant_lab.pit.knownat import KnownAt
from quant_lab.pit.view import PointInTimeView
from quant_lab.report import lint_narrative, render_report, write_report
from quant_lab.sources.registry import Catalog, register_source
from quant_lab.study import (
    Prereg,
    Result,
    StudySpec,
    build_catalog,
    check_gate,
    dry_run,
    dry_run_prereg,
    load_prereg,
    load_result,
    load_study,
    run_confirmatory,
    run_study,
)

__version__ = "0.1.0"

__all__ = [
    "AvailabilityRule",
    "Catalog",
    "Chunk",
    "DataSnapshot",
    "Document",
    "EmbeddingSet",
    "EncoderCard",
    "EntityRef",
    "Event",
    "KnownAt",
    "LookAheadError",
    "MeasureInfo",
    "PointInTimeView",
    "Prereg",
    "QuantLabError",
    "QuantLabWarning",
    "Result",
    "SeriesFrame",
    "StudySpec",
    "__version__",
    "build_catalog",
    "check_gate",
    "create_snapshot",
    "dry_run",
    "dry_run_prereg",
    "lint_narrative",
    "load_embedding_set",
    "load_prereg",
    "load_result",
    "load_study",
    "measure",
    "read_snapshot",
    "register_source",
    "render_report",
    "run_confirmatory",
    "run_study",
    "save_embedding_set",
    "verify_snapshot",
    "write_report",
]
