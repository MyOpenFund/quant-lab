"""Encoder cards (spec §5.6): which model, which revision, and from when it may know things.

A text encoder learned from a corpus that ends somewhere; vectors it produces may carry knowledge up to
that point. ``effective_cutoff`` is the date a study must treat as the encoder's knowledge horizon: the
stated training cutoff, or the release date when no cutoff is stated (the model cannot know anything
published after its own release).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from quant_lab.errors import QuantLabError

__all__ = ["EncoderCard"]


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _date(value: Any) -> bool:
    return isinstance(value, date) and not isinstance(value, datetime)


@dataclass(frozen=True)
class EncoderCard:
    """Identity and dating of an encoder.

    Refused with ``[bad_card]``: empty ``model_id``, ``revision``, ``release_source`` or ``licence``;
    ``dim`` not a positive int; dates that are not plain dates; a stated ``training_cutoff`` without a
    ``cutoff_source`` (or the reverse); a ``training_cutoff`` after ``release_date``; non-string
    ``prefixes``.
    """

    model_id: str
    revision: str
    dim: int
    release_date: date
    release_source: str
    training_cutoff: date | None
    cutoff_source: str | None
    licence: str
    prefixes: dict[str, str] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        def bad(msg: str) -> QuantLabError:
            return QuantLabError("bad_card", f"encoder card {self.model_id!r}: {msg}")

        for name in ("model_id", "revision", "release_source", "licence"):
            if not _text(getattr(self, name)):
                raise bad(f"{name} must be a non-empty string")
        if not isinstance(self.dim, int) or isinstance(self.dim, bool) or self.dim < 1:
            raise bad(f"dim must be a positive int, got {self.dim!r}")
        if not _date(self.release_date):
            raise bad(f"release_date must be a date, got {self.release_date!r}")
        if self.training_cutoff is None:
            if self.cutoff_source is not None:
                raise bad("cutoff_source given without a training_cutoff")
        else:
            if not _date(self.training_cutoff):
                raise bad(f"training_cutoff must be a date, got {self.training_cutoff!r}")
            if not _text(self.cutoff_source):
                raise bad("a stated training_cutoff needs a cutoff_source")
            if self.training_cutoff > self.release_date:
                raise bad("training_cutoff is after release_date")
        if not isinstance(self.prefixes, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in self.prefixes.items()
        ):
            raise bad(f"prefixes must map str to str, got {self.prefixes!r}")
        object.__setattr__(self, "prefixes", dict(self.prefixes))

    @property
    def effective_cutoff(self) -> date:
        """The stated training cutoff, else the release date."""
        return self.training_cutoff if self.training_cutoff is not None else self.release_date

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "dim": self.dim,
            "release_date": self.release_date.isoformat(),
            "release_source": self.release_source,
            "training_cutoff": self.training_cutoff.isoformat() if self.training_cutoff else None,
            "cutoff_source": self.cutoff_source,
            "licence": self.licence,
            "prefixes": dict(sorted(self.prefixes.items())),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EncoderCard:
        try:
            cutoff = data["training_cutoff"]
            return cls(
                model_id=data["model_id"],
                revision=data["revision"],
                dim=data["dim"],
                release_date=date.fromisoformat(data["release_date"]),
                release_source=data["release_source"],
                training_cutoff=date.fromisoformat(cutoff) if cutoff is not None else None,
                cutoff_source=data["cutoff_source"],
                licence=data["licence"],
                prefixes=data.get("prefixes", {}),
            )
        except (KeyError, TypeError, ValueError) as e:
            raise QuantLabError("bad_card", f"cannot read encoder card: {e!r}") from e

    @property
    def card_hash(self) -> str:
        """sha256 of the canonical JSON of ``to_dict()``."""
        text = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
