"""The information timeline: which earlier events carry information a later event repeats (spec §5.8).

``Timeline(priors)`` maps an event type to the event types released before it whose content it may
repeat (minutes after the statement of the same meeting, a final release after a flash estimate). A
study of an event type with priors must control for them, or state why it does not:

- ``requires_prior_control(event_type)``: ``True`` when the type has at least one prior;
- ``problems(event_type, controls, reason)``: what is wrong with a study's controls, as plain messages
  (empty when nothing is). Each prior needs a ``PriorEventControl`` for that prior type among
  ``controls``, unless a non-empty ``reason`` is stated; a ``PriorEventControl`` for a type that is not
  a declared prior is reported too.

Refused with ``[bad_timeline]``: priors that are not a mapping of event type to a list of event types.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from quant_lab.designs._common import PriorEventControl
from quant_lab.errors import QuantLabError

__all__ = ["Timeline"]


def _name(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


@dataclass(frozen=True)
class Timeline:
    """Priors per event type; see the module documentation."""

    priors: Mapping[str, Sequence[str]]

    def __post_init__(self) -> None:
        if not isinstance(self.priors, Mapping):
            raise QuantLabError("bad_timeline", f"priors must be a mapping, got {type(self.priors).__name__}")
        clean: dict[str, tuple[str, ...]] = {}
        for k, v in self.priors.items():
            if not _name(k):
                raise QuantLabError("bad_timeline", f"an event type must be a non-empty string, got {k!r}")
            if isinstance(v, str) or not isinstance(v, Sequence) or not all(_name(x) for x in v):
                raise QuantLabError(
                    "bad_timeline", f"priors of {k!r} must be a list of event types, got {v!r}"
                )
            clean[k] = tuple(dict.fromkeys(v))
        object.__setattr__(self, "priors", clean)

    def priors_of(self, event_type: str) -> tuple[str, ...]:
        return tuple(self.priors.get(event_type, ()))

    def requires_prior_control(self, event_type: str) -> bool:
        return bool(self.priors_of(event_type))

    def problems(
        self, event_type: str, controls: Mapping[str, Any] | None = None, reason: str | None = None
    ) -> list[str]:
        """Messages for each prior left without a control or a stated reason, and each stray prior control."""
        declared = self.priors_of(event_type)
        covered = {
            name: c.prior_type for name, c in (controls or {}).items() if isinstance(c, PriorEventControl)
        }
        out: list[str] = []
        stated = isinstance(reason, str) and bool(reason.strip())
        if not stated:
            for p in declared:
                if p not in covered.values():
                    out.append(
                        f"event type {event_type!r} has prior {p!r}: declare a prior-event control for it "
                        "or state a reason"
                    )
        for name, p in covered.items():
            if p not in declared:
                out.append(
                    f"control {name!r} controls for {p!r}, which is not a declared prior of {event_type!r}"
                )
        return out
