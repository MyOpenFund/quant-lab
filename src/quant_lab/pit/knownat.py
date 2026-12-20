"""The known-at clock: when a piece of information became usable, and how we know."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from quant_lab.errors import QuantLabError

KnownAtKind = Literal["published", "collected", "estimated"]
KNOWN_AT_KINDS = ("published", "collected", "estimated")


def ensure_utc(dt: datetime, field: str) -> datetime:
    """Return ``dt`` converted to UTC; refuse naive datetimes."""
    if not isinstance(dt, datetime) or dt.tzinfo is None or dt.utcoffset() is None:
        raise QuantLabError("naive_datetime", f"{field} must be a timezone-aware datetime, got {dt!r}")
    return dt.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class KnownAt:
    at: datetime
    kind: KnownAtKind
    basis: str

    def __post_init__(self) -> None:
        if self.kind not in KNOWN_AT_KINDS:
            raise QuantLabError(
                "bad_known_at_kind", f"known_at.kind must be one of {KNOWN_AT_KINDS}, got {self.kind!r}"
            )
        object.__setattr__(self, "at", ensure_utc(self.at, "known_at.at"))
