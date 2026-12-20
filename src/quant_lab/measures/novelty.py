"""Novelty baselines: how far a document moved from its reference document.

Three measures, registered on import:

- ``novelty.embedding``: 1 − cos(mean of the unit vectors of the item's chunks of a part, the same mean
  for the reference document); encoder-based.
- ``novelty.terms``: 1 − cos of term-count vectors, vocabulary fitted on the pair only; encoder-free.
- ``novelty.tfidf``: 1 − cos of TF-IDF vectors, IDF fitted on the documents visible at ``as_of``
  (``fit_scope="point_in_time"``) or, deliberately wrong, on every document (``"full_sample"``).

Parameters (``ctx.params``):

- ``text_source``: the text source name (required for an ``Event`` item; a mapping item may carry its
  own ``"source"``, which must then agree with ``text_source`` when both are given);
- ``vector_source``: the vector source name (``novelty.embedding`` only, used by the default lookup);
- ``part``: the part whose chunks are compared (a non-empty string, else ``[bad_params]``); ``None`` (the
  default) compares every chunk;
- ``reference``: ``"previous_event"`` (default) or ``{"same_entity_gap_days": [lo, hi]}``:

  - ``"previous_event"``: the most recent document visible in the view of the same entity and the same
    ``doc_type`` whose view clock (``known_at`` or ``released_at``, the view's ``basis``) is strictly
    before the item's; ties go to the later ``released_at``, then the larger ``doc_id``;
  - ``{"same_entity_gap_days": [lo, hi]}``: the most recent visible document of the same entity and the
    same ``doc_type``, with a view clock strictly before the item's, released between ``lo`` and ``hi``
    days (inclusive, ``0 <= lo <= hi``) before the item's ``released_at``; ties go to the later view
    clock, then the larger ``doc_id``.

- ``novelty.tfidf`` also takes ``fit_scope`` (``"point_in_time"`` default, or ``"full_sample"``) and
  ``idf_doc_type`` (``"same"`` default: the IDF corpus is the documents of the item's ``doc_type``;
  ``"all"``: every document of the source).

**Pinned to the item's clock.** A reference is always known strictly before the item, and the
point-in-time IDF corpus stops at the item's clock: an item's value depends only on what was known at
the item's availability time, so a caller may use any later ``as_of`` and get the same value.

**NaN, never an error, never 0**, when there is nothing to compare: no reference document, no chunk of
the part in the item or in the reference, no token in either, or a mean vector of zero length. The
inference layer counts NaNs. Errors are kept for bad inputs: unknown parameters or malformed values
(``[bad_params]``), an item with no or several documents (``[no_item_document]``, ``[ambiguous_item]``),
a malformed item (``[bad_item]``), a missing source name (``[missing_param]``), an item document not
visible at ``as_of`` (``LookAheadError``) and non-finite or zero vectors (``[bad_vector]``).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from quant_lab.data.records import Chunk, Document, Event
from quant_lab.errors import LookAheadError, QuantLabError
from quant_lab.measures.base import MeasureContext, MeasureInfo, check_params, measure

__all__ = ["EmbeddingNovelty", "TermsNovelty", "TfidfNovelty"]

NAN = float("nan")
REFERENCES = ("previous_event", "same_entity_gap_days")
FIT_SCOPES = ("point_in_time", "full_sample")
IDF_DOC_TYPES = ("same", "all")
_COMMON = frozenset({"text_source", "vector_source", "part", "reference"})


# --- item and reference ------------------------------------------------------------------------


def _item_ref(ctx: MeasureContext) -> tuple[str, str]:
    """(text source, doc_id) of the item."""
    param = ctx.params.get("text_source")
    item = ctx.item
    if isinstance(item, Event):
        if not item.doc_ids:
            raise QuantLabError("no_item_document", f"event {item.event_id!r} carries no document")
        if len(item.doc_ids) > 1:
            raise QuantLabError(
                "ambiguous_item", f"event {item.event_id!r} carries {len(item.doc_ids)} documents"
            )
        source, doc_id = param, item.doc_ids[0]
    elif isinstance(item, Mapping):
        doc_id = item.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id:
            raise QuantLabError("bad_item", f"an item mapping needs a doc_id, got {dict(item)!r}")
        source = item.get("source", param)
        if param is not None and "source" in item and item["source"] != param:
            raise QuantLabError(
                "bad_item", f"item source {item['source']!r} differs from text_source {param!r}"
            )
    else:
        raise QuantLabError("bad_item", f"an item is an Event or a mapping, got {type(item).__name__}")
    if not isinstance(source, str) or not source:
        raise QuantLabError("missing_param", "set params['text_source'] (the text source of the item)")
    return source, doc_id


def _clock(ctx: MeasureContext) -> Callable[[Document], datetime]:
    if ctx.view.basis == "released_at":
        return lambda d: d.released_at
    return lambda d: d.known_at.at


def _gap_days(value: Any) -> tuple[float, float]:
    ok = (
        isinstance(value, Sequence)
        and not isinstance(value, str)
        and len(value) == 2
        and all(isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x) for x in value)
    )
    if not ok or not 0 <= value[0] <= value[1]:
        raise QuantLabError(
            "bad_params", f"same_entity_gap_days must be [lo, hi] with 0 <= lo <= hi, got {value!r}"
        )
    return float(value[0]), float(value[1])


def _reference_rule(params: Mapping[str, Any]) -> tuple[str, tuple[float, float] | None]:
    ref = params.get("reference", "previous_event")
    if ref == "previous_event":
        return "previous_event", None
    if isinstance(ref, Mapping) and set(ref) == {"same_entity_gap_days"}:
        return "same_entity_gap_days", _gap_days(ref["same_entity_gap_days"])
    raise QuantLabError(
        "bad_params",
        f"reference must be 'previous_event' or {{'same_entity_gap_days': [lo, hi]}}, got {ref!r}",
    )


def _pair(ctx: MeasureContext) -> tuple[str, Document, Document | None]:
    """(text source, item document, reference document or None), all read through the view."""
    rule, gap = _reference_rule(ctx.params)
    part = ctx.params.get("part")
    if part is not None and not (isinstance(part, str) and part):
        raise QuantLabError("bad_params", f"part must be a non-empty string or None, got {part!r}")
    source, doc_id = _item_ref(ctx)
    visible = ctx.view.documents(source)
    item = next((d for d in visible if d.doc_id == doc_id), None)
    if item is None:
        raise LookAheadError(
            f"{source}: item document {doc_id!r} is not visible at {ctx.view.as_of.isoformat()}"
        )
    clock = _clock(ctx)
    same = [
        d
        for d in visible
        if d.doc_id != item.doc_id and d.entity == item.entity and d.doc_type == item.doc_type
    ]
    # Either rule only considers documents known strictly before the item (by the view's clock), so the
    # reference cannot change when a later as_of reveals a document known after the item.
    before = [d for d in same if clock(d) < clock(item)]
    if rule == "previous_event":
        ref = max(before, key=lambda d: (clock(d), d.released_at, d.doc_id), default=None)
    else:
        assert gap is not None
        lo, hi = timedelta(days=gap[0]), timedelta(days=gap[1])
        window = [d for d in before if lo <= item.released_at - d.released_at <= hi]
        ref = max(window, key=lambda d: (d.released_at, clock(d), d.doc_id), default=None)
    return source, item, ref


def _part_chunks(chunks: Sequence[Chunk], part: Any) -> list[Chunk]:
    return [c for c in chunks if part is None or c.part == part]


def _chunks(ctx: MeasureContext, source: str, doc_id: str) -> list[Chunk]:
    return _part_chunks(ctx.view.chunks(source, [doc_id]), ctx.params.get("part"))


def _tokens(ctx: MeasureContext, chunks: Sequence[Chunk]) -> list[str]:
    return [t for c in chunks for t in ctx.tokens(c.text, c.chunk_id)]


def _one_minus_cos(a: np.ndarray, b: np.ndarray) -> float:
    """1 − cos(a, b) in float64, clipped to [0, 2]; NaN when either vector has zero length."""
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return NAN
    cos = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return 1.0 - cos


def _mean_unit(rows: Any, n: int) -> np.ndarray:
    v = np.asarray(rows, dtype=np.float64)
    if v.ndim != 2 or v.shape[0] != n:
        raise QuantLabError("bad_vector", f"the vector lookup returned shape {v.shape} for {n} chunk ids")
    if not np.all(np.isfinite(v)):
        raise QuantLabError("bad_vector", "the vector lookup returned non-finite values")
    norms = np.linalg.norm(v, axis=1)
    if np.any(norms == 0.0):
        raise QuantLabError("bad_vector", "the vector lookup returned a zero vector")
    return (v / norms[:, None]).mean(axis=0)


def _counts_cosine(a: Counter, b: Counter, weight: Callable[[str], float] | None = None) -> float:
    if not a or not b:
        return NAN
    vocab = sorted(set(a) | set(b))
    w = np.array([weight(t) if weight else 1.0 for t in vocab], dtype=np.float64)
    va = np.array([a.get(t, 0) for t in vocab], dtype=np.float64) * w
    vb = np.array([b.get(t, 0) for t in vocab], dtype=np.float64) * w
    return _one_minus_cos(va, vb)


# --- measures ----------------------------------------------------------------------------------


@measure(
    MeasureInfo(
        name="novelty.embedding",
        family="baseline",
        algebra=(
            "1 - cos(mean of the unit vectors of the item's chunks of a part, the same mean for the same "
            "entity's previous document of the same type, or the one within a gap window)"
        ),
        stability="Lipschitz in the vectors (a mean of unit vectors, then a cosine)",
        references=(),
        requires_baseline=None,
        encoder_based=True,
    )
)
class EmbeddingNovelty:
    """1 − cos of the mean unit vectors of the item's and the reference's chunks of ``part``.

    Vectors are read only through ``ctx.vectors``. NaN when there is no reference, no chunk of the part
    on either side, or a mean of zero length (see the module docstring).
    """

    PARAMS = _COMMON

    def compute(self, ctx: MeasureContext) -> float:
        check_params(ctx.params, self.PARAMS, "novelty.embedding")
        source, item, ref = _pair(ctx)
        if ref is None:
            return NAN
        a, b = _chunks(ctx, source, item.doc_id), _chunks(ctx, source, ref.doc_id)
        if not a or not b:
            return NAN
        va = _mean_unit(ctx.vectors([c.chunk_id for c in a]), len(a))
        vb = _mean_unit(ctx.vectors([c.chunk_id for c in b]), len(b))
        return _one_minus_cos(va, vb)


@measure(
    MeasureInfo(
        name="novelty.terms",
        family="baseline",
        algebra="1 - cos of term-count vectors of the item and its reference, vocabulary fitted on the pair only",
        stability="no look-ahead by construction: it reads only the item and its reference",
        references=(),
        requires_baseline=None,
        encoder_based=False,
    )
)
class TermsNovelty:
    """1 − cos of the term counts of the item and the reference (tokens through ``ctx.tokens``)."""

    PARAMS = _COMMON

    def compute(self, ctx: MeasureContext) -> float:
        check_params(ctx.params, self.PARAMS, "novelty.terms")
        source, item, ref = _pair(ctx)
        if ref is None:
            return NAN
        a = Counter(_tokens(ctx, _chunks(ctx, source, item.doc_id)))
        b = Counter(_tokens(ctx, _chunks(ctx, source, ref.doc_id)))
        return _counts_cosine(a, b)


@measure(
    MeasureInfo(
        name="novelty.tfidf",
        family="baseline",
        algebra=(
            "1 - cos of TF-IDF vectors of the item and its reference: raw term counts times the smooth "
            "IDF ln((1 + N) / (1 + df)) + 1 over a corpus of documents"
        ),
        stability=(
            "point-in-time IDF (fit_scope='point_in_time': documents known at as_of) is truncation-"
            "invariant; fit_scope='full_sample' is deliberate look-ahead (IDF over every document, "
            "including those known after as_of) and fails truncation invariance; it exists only to show "
            "that the check catches it"
        ),
        references=(
            (
                "Salton, G. and Buckley, C. (1988), Term-weighting approaches in automatic text "
                "retrieval, Information Processing & Management 24(5), 513-523"
            ),
        ),
        requires_baseline=None,
        encoder_based=False,
    )
)
class TfidfNovelty:
    """1 − cos of TF-IDF vectors of the item and the reference.

    TF is the raw count of each token in the part; IDF is ``ln((1 + N) / (1 + df)) + 1`` where ``N`` is
    the number of corpus documents with at least one token in the part and ``df`` the number of those
    holding the term. The corpus:

    - ``fit_scope="point_in_time"`` (default): documents visible in the view (``ctx.view.documents``)
      whose view clock is at or before the item's, plus the pair itself, so the value does not depend on
      ``as_of`` beyond the item's availability;
    - ``fit_scope="full_sample"``: **deliberate look-ahead**: every document of the raw source, read
      through ``view._catalog`` and so including documents known after ``as_of``. Never use it in a
      study; it is kept only to show that ``assert_truncation_invariant`` catches such a read.

    Either way the corpus holds the item's ``doc_type`` only, unless ``idf_doc_type="all"``.
    """

    PARAMS = _COMMON | {"fit_scope", "idf_doc_type"}

    def compute(self, ctx: MeasureContext) -> float:
        check_params(ctx.params, self.PARAMS, "novelty.tfidf")
        scope = ctx.params.get("fit_scope", "point_in_time")
        if scope not in FIT_SCOPES:
            raise QuantLabError("bad_params", f"fit_scope must be one of {FIT_SCOPES}, got {scope!r}")
        types = ctx.params.get("idf_doc_type", "same")
        if types not in IDF_DOC_TYPES:
            raise QuantLabError("bad_params", f"idf_doc_type must be one of {IDF_DOC_TYPES}, got {types!r}")
        source, item, ref = _pair(ctx)
        if ref is None:
            return NAN
        a = Counter(_tokens(ctx, _chunks(ctx, source, item.doc_id)))
        b = Counter(_tokens(ctx, _chunks(ctx, source, ref.doc_id)))
        if not a or not b:
            return NAN
        doc_type = item.doc_type if types == "same" else None
        n, df = self._document_frequencies(ctx, source, item, ref, doc_type, scope)

        def idf(term: str) -> float:
            return math.log((1.0 + n) / (1.0 + df.get(term, 0))) + 1.0

        return _counts_cosine(a, b, idf)

    @staticmethod
    def _document_frequencies(
        ctx: MeasureContext,
        source: str,
        item: Document,
        ref: Document,
        doc_type: str | None,
        scope: str,
    ) -> tuple[int, Counter]:
        if scope == "point_in_time":
            clock = _clock(ctx)
            pair = {item.doc_id, ref.doc_id}
            docs = [
                d for d in ctx.view.documents(source, doc_type) if clock(d) <= clock(item) or d.doc_id in pair
            ]
            chunks = ctx.view.chunks(source, [d.doc_id for d in docs]) if docs else []
        else:  # full_sample: deliberate look-ahead around the view (see the class docstring)
            raw = ctx.view._catalog.get(source)
            docs = [d for d in raw.documents() if doc_type is None or d.doc_type == doc_type]
            chunks = raw.chunks([d.doc_id for d in docs]) if docs else []
        by_doc: dict[str, set[str]] = {}
        for c in _part_chunks(chunks, ctx.params.get("part")):
            by_doc.setdefault(c.doc_id, set()).update(ctx.tokens(c.text, c.chunk_id))
        sets = [s for s in by_doc.values() if s]
        df: Counter = Counter()
        for s in sets:
            df.update(s)
        return len(sets), df
