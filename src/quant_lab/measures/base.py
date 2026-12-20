"""Measure registry and the context a measure reads from.

A measure is a **pure function of point-in-time inputs and two substitutable lookups**:

- documents and chunks come only through ``ctx.view`` (a ``PointInTimeView``);
- vectors come only through ``ctx.vectors(chunk_ids)`` (a ``VectorLookup``);
- tokens come only through ``ctx.tokens(text, chunk_id)`` (a ``TokenLookup``), called per chunk.

A measure never reads a source directly. Because vectors and tokens go through lookups, the random-text
null can rerun any measure with substituted vectors or tokens and nothing else changed.

``make_context`` builds the default lookups: vectors read through ``view.vectors`` (so the view's
served-chunk gate applies: only chunks the view served through ``chunks()`` can be looked up) and the
``default_tokenizer``.

Registration: ``@measure(info)`` on a class with a ``compute(ctx) -> float`` method. ``get_measure(name)``
returns the registered instance (``[unknown_measure]`` otherwise); ``list_measures()`` returns all of
them, sorted by name. Registering a name twice is refused with ``[duplicate_measure]``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np

from quant_lab.data.records import Event
from quant_lab.errors import QuantLabError
from quant_lab.pit.view import PointInTimeView

__all__ = [
    "FAMILIES",
    "Family",
    "MeasureContext",
    "MeasureInfo",
    "TokenLookup",
    "VectorLookup",
    "bind_measure",
    "check_params",
    "compute",
    "default_tokenizer",
    "get_measure",
    "list_measures",
    "make_context",
    "measure",
    "record",
    "view_vector_lookup",
]

Family = Literal["baseline", "graph", "subspace", "custom"]
FAMILIES: tuple[str, ...] = ("baseline", "graph", "subspace", "custom")

VectorLookup = Callable[[Sequence[str]], np.ndarray]
"""Rows (one per chunk id, in order) for the given chunk ids."""


class TokenLookup(Protocol):
    """Tokens of one chunk's text, in order: ``tokens(text, chunk_id)`` (both positional). Measures always
    pass the chunk id; the default tokenizer ignores it, and the random-text null keys its random tokens
    by it (each chunk gets independent tokens, as each chunk gets an independent random vector)."""

    def __call__(self, text: str, chunk_id: str | None = None, /) -> list[str]: ...


# Runs of Unicode letters or digits; underscores and every other character separate tokens.
_TOKEN = re.compile(r"[^\W_]+")


def default_tokenizer(text: str, chunk_id: str | None = None) -> list[str]:
    """Lower-cased runs of Unicode letters and digits (``[^\\W_]+`` after ``str.lower``), in order.

    Punctuation, whitespace, hyphens and underscores separate tokens; no stemming and no stop words.
    ``"Re-rating, été 2025"`` gives ``["re", "rating", "été", "2025"]``. ``chunk_id`` is accepted for the
    ``TokenLookup`` signature and ignored.
    """
    return _TOKEN.findall(text.lower())


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True, slots=True)
class MeasureInfo:
    """What a measure is, as the registry and the reports state it.

    ``algebra`` names the algebraic object the measure computes; ``stability`` says how it moves when its
    inputs move (or why it is unsafe). ``encoder_based`` is true when the value depends on an encoder's
    vectors (such measures get the encoder-cutoff split and need an encoder-free sibling; see docs/POINT_IN_TIME.md).

    Refused with ``[bad_measure_info]``: an empty ``name``, ``algebra`` or ``stability``, a ``family``
    outside ``FAMILIES``, ``references`` that are not strings, a non-string ``requires_baseline`` other
    than ``None``, or a non-bool ``encoder_based``.
    """

    name: str
    family: Family
    algebra: str
    stability: str
    references: tuple[str, ...] = ()
    requires_baseline: str | None = None
    encoder_based: bool = False

    def __post_init__(self) -> None:
        def bad(msg: str) -> QuantLabError:
            return QuantLabError("bad_measure_info", f"measure {self.name!r}: {msg}")

        for name in ("name", "algebra", "stability"):
            if not _nonempty(getattr(self, name)):
                raise bad(f"{name} must be a non-empty string")
        if self.family not in FAMILIES:
            raise bad(f"family must be one of {FAMILIES}, got {self.family!r}")
        refs = tuple(self.references)
        if not all(isinstance(r, str) for r in refs):
            raise bad("references must be strings")
        object.__setattr__(self, "references", refs)
        if self.requires_baseline is not None and not _nonempty(self.requires_baseline):
            raise bad("requires_baseline must be a measure name or None")
        if not isinstance(self.encoder_based, bool):
            raise bad("encoder_based must be a bool")


@dataclass(frozen=True, slots=True)
class MeasureContext:
    """Everything a measure may read: the view, the item, its parameters and the two lookups.

    ``item`` is an ``Event`` (its single document is used) or a mapping ``{"source", "doc_id"}``.
    ``make_context`` builds one with the default lookups.

    ``diagnostics`` is an optional sink for what a measure computes beside its value (graph summaries,
    eigengaps, counts), written only through ``record``. A measure's value never depends on it: the same
    inputs give the same value with or without a sink.

    Rule for every measure: an item's value depends only on what was known at the item's availability
    time (its document's clock in the view); callers may still use a later ``as_of`` and must get the
    same value.
    """

    view: PointInTimeView
    item: Event | Mapping[str, Any]
    params: Mapping[str, Any]
    vectors: VectorLookup
    tokens: TokenLookup
    diagnostics: MutableMapping[str, Any] | None = None


def record(ctx: MeasureContext, key: str, value: Any) -> None:
    """Write ``value`` under ``key`` into ``ctx.diagnostics``; a no-op when the context has no sink.

    ``key`` must be a non-empty string and ``value`` JSON-safe (``json.dumps`` with ``allow_nan=False``:
    plain dicts, lists, strings, finite numbers, bools, None), else ``[bad_diagnostic]``. A key recorded
    twice keeps the last value.
    """
    if ctx.diagnostics is None:
        return
    if not _nonempty(key):
        raise QuantLabError("bad_diagnostic", f"a diagnostic key must be a non-empty string, got {key!r}")
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise QuantLabError("bad_diagnostic", f"diagnostic {key!r} is not JSON-safe: {exc}") from None
    ctx.diagnostics[key] = value


def view_vector_lookup(view: PointInTimeView, source: str | None) -> VectorLookup:
    """The default ``VectorLookup``: ``view.vectors(source, ids)``, so only served chunks can be read.

    With no ``source`` the lookup refuses every call with ``[missing_param]`` (``vector_source``), so a
    measure that needs no vectors can run without one.
    """
    if source is None:

        def missing(chunk_ids: Sequence[str]) -> np.ndarray:
            raise QuantLabError("missing_param", "this measure reads vectors: set params['vector_source']")

        return missing

    def lookup(chunk_ids: Sequence[str]) -> np.ndarray:
        return view.vectors(source, chunk_ids)

    return lookup


def make_context(
    view: PointInTimeView,
    item: Event | Mapping[str, Any],
    params: Mapping[str, Any] | None = None,
    *,
    vectors: VectorLookup | None = None,
    tokens: TokenLookup | None = None,
    diagnostics: MutableMapping[str, Any] | None = None,
) -> MeasureContext:
    """A context with default lookups: vectors through ``view.vectors(params["vector_source"], ...)`` and
    the ``default_tokenizer``. Pass ``vectors`` or ``tokens`` to substitute either (the random-text null
    does), and ``diagnostics`` (a mutable mapping) to collect what the measure records.

    An item's value depends only on what was known at the item's availability time; callers may still
    use a later ``as_of`` (the view must merely show the item)."""
    if params is None:
        params = {}
    if not isinstance(params, Mapping):
        raise QuantLabError("bad_params", f"params must be a mapping, got {type(params).__name__}")
    params = dict(params)
    return MeasureContext(
        view=view,
        item=item,
        params=params,
        vectors=vectors if vectors is not None else view_vector_lookup(view, params.get("vector_source")),
        tokens=tokens if tokens is not None else default_tokenizer,
        diagnostics=diagnostics,
    )


def check_params(params: Mapping[str, Any], allowed: Iterable[str], measure_name: str) -> None:
    """Refuse parameter names a measure does not know with ``[bad_params]`` (a typo must not be ignored)."""
    unknown = sorted(set(params) - set(allowed))
    if unknown:
        raise QuantLabError("bad_params", f"{measure_name}: unknown parameters {unknown}")


# --- registry ----------------------------------------------------------------------------------

_REGISTRY: dict[str, Any] = {}


def measure(info: MeasureInfo) -> Callable[[type], type]:
    """Class decorator: register one instance of the class under ``info.name`` and set ``cls.info``.

    The class must define a callable ``compute(ctx) -> float`` (``[bad_measure]`` otherwise); a name
    already registered is refused with ``[duplicate_measure]``.
    """
    if not isinstance(info, MeasureInfo):
        raise QuantLabError("bad_measure_info", f"@measure needs a MeasureInfo, got {type(info).__name__}")

    def register(cls: type) -> type:
        if not callable(getattr(cls, "compute", None)):
            raise QuantLabError("bad_measure", f"{cls.__name__} has no compute(ctx) method")
        if info.name in _REGISTRY:
            raise QuantLabError("duplicate_measure", f"a measure named {info.name!r} is already registered")
        cls.info = info  # type: ignore[attr-defined]
        _REGISTRY[info.name] = cls()
        return cls

    return register


def get_measure(name: str) -> Any:
    """The registered measure instance (``.info``, ``.compute(ctx)``); ``[unknown_measure]`` otherwise."""
    try:
        return _REGISTRY[name]
    except KeyError:
        raise QuantLabError(
            "unknown_measure", f"no measure named {name!r}; registered: {sorted(_REGISTRY)}"
        ) from None


def list_measures() -> list[Any]:
    """Every registered measure instance, sorted by name."""
    return [_REGISTRY[k] for k in sorted(_REGISTRY)]


def compute(name: str, ctx: MeasureContext) -> float:
    """``get_measure(name).compute(ctx)`` as a Python float (NaN allowed).

    A value that is not a real number (``None``, a string, a bool, a sequence) is refused with
    ``[bad_measure_value]``.
    """
    value = get_measure(name).compute(ctx)
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.integer | np.floating):
        raise QuantLabError(
            "bad_measure_value", f"measure {name!r} returned {type(value).__name__} {value!r}, not a number"
        )
    return float(value)


def bind_measure(
    name: str,
    item: Event | Mapping[str, Any],
    params: Mapping[str, Any] | None = None,
    *,
    vectors: Callable[[PointInTimeView], VectorLookup] | None = None,
    tokens: TokenLookup | None = None,
    diagnostics: MutableMapping[str, Any] | None = None,
) -> Callable[[PointInTimeView], float]:
    """The measure for a fixed item and parameters, as a function of the view.

    This is the shape ``assert_truncation_invariant`` runs. ``vectors``, when given, builds the vector
    lookup from each view (default: ``view_vector_lookup``); ``tokens`` replaces the tokenizer;
    ``diagnostics`` is passed to every context (each call overwrites the keys it records).
    """
    get_measure(name)  # unknown names fail here, not at the first view
    fixed = dict(params or {})

    def fn(view: PointInTimeView) -> float:
        lookup = vectors(view) if vectors is not None else None
        return compute(
            name, make_context(view, item, fixed, vectors=lookup, tokens=tokens, diagnostics=diagnostics)
        )

    return fn
