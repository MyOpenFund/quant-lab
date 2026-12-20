"""Designs: event studies, point-in-time panels, their targets and the information timeline (spec §5.8).

Every design reads through a ``PointInTimeView`` and returns a ``DesignFrame``: the rows, the dropped
rows counted by reason (never filled), the measures' diagnostics and the view's ex-post disclosures.
"""

from quant_lab.designs._common import (
    BASE_DROP_KEYS,
    AttrControl,
    DesignFrame,
    MeasureSpec,
    PriorEventControl,
    TargetSpec,
)
from quant_lab.designs.event import EventDesign, post_row_column
from quant_lab.designs.panel import PanelDesign
from quant_lab.designs.targets import Target
from quant_lab.designs.timeline import Timeline

__all__ = [
    "BASE_DROP_KEYS",
    "AttrControl",
    "DesignFrame",
    "EventDesign",
    "MeasureSpec",
    "PanelDesign",
    "PriorEventControl",
    "Target",
    "TargetSpec",
    "Timeline",
    "post_row_column",
]
