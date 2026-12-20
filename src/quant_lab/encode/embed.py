"""The embed step (spec §5.6): chunks in, a unit-norm ``EmbeddingSet`` out.

``Encoder`` is any object with ``encode(texts) -> array``; tests use deterministic fakes. The
``sentence-transformers`` adapter imports its library only when built, so this module imports without
the ``[embed]`` extra.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

from quant_lab.data.records import Chunk
from quant_lab.encode.cards import EncoderCard
from quant_lab.encode.store import EmbeddingSet, normalise
from quant_lab.errors import QuantLabError

__all__ = ["DEFAULT_ROLE", "Encoder", "SentenceTransformerEncoder", "embed", "text_sha256"]

# The card prefix applied to chunk texts unless the caller names another role (e.g. "query").
DEFAULT_ROLE = "document"


@runtime_checkable
class Encoder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def embed(
    chunks: Sequence[Chunk], card: EncoderCard, encoder: Encoder, *, role: str = DEFAULT_ROLE
) -> EmbeddingSet:
    """Encode each chunk's text, prefixed with ``card.prefixes[role]``.

    A card with prefixes must have one for ``role`` (``[unknown_role]``: a missing or misspelt role would
    otherwise silently encode without the model's prefix); a card without prefixes uses none.

    ``text_sha256`` hashes the chunk text without the prefix. The encoder must return one row of width
    ``card.dim`` per text (``[encoder_mismatch]``). Vectors come back float32 unit norm; ``meta`` records
    the prefix, its role and the encoder's ``device`` attribute (``"unspecified"`` when it has none).
    """
    if card.prefixes and role not in card.prefixes:
        raise QuantLabError(
            "unknown_role",
            f"encoder card {card.model_id!r} has prefixes for {sorted(card.prefixes)}, not {role!r}",
        )
    prefix = card.prefixes.get(role, "")
    texts = [prefix + c.text for c in chunks]
    if texts:
        raw = np.asarray(encoder.encode(texts))
        if raw.shape != (len(texts), card.dim):
            raise QuantLabError(
                "encoder_mismatch",
                f"encoder returned shape {raw.shape}, expected {(len(texts), card.dim)} for {card.model_id!r}",
            )
        vectors = normalise(raw)
    else:
        vectors = np.zeros((0, card.dim), dtype=np.float32)
    meta: dict[str, Any] = {
        "prefix": prefix,
        "prefix_role": role,
        "device": str(getattr(encoder, "device", "unspecified")),
    }
    return EmbeddingSet(
        vectors, [c.chunk_id for c in chunks], [text_sha256(c.text) for c in chunks], card, meta
    )


class SentenceTransformerEncoder:
    """``Encoder`` over a sentence-transformers model at the card's revision (needs the ``[embed]`` extra)."""

    def __init__(self, card: EncoderCard, device: str = "cpu", batch_size: int = 32) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise QuantLabError(
                "missing_extra", "sentence-transformers is not installed; install the [embed] extra"
            ) from e
        self.card = card
        self.device = device
        self.batch_size = batch_size
        self._model = SentenceTransformer(card.model_id, revision=card.revision, device=device)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(list(texts), batch_size=self.batch_size, convert_to_numpy=True))
