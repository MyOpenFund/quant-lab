"""The per-run measure cache.

A text or graph signal computes one measure per document at an evaluation instant. ``MeasureCache`` keeps each
value under a ``MeasureKey``: the measure, a hash of its parameters, the graph rule hash, the encoder card hash,
the data fingerprint, the document (source and id), the evaluation instant and the input variant.

**Key equivalence.** Within one data fingerprint, the rows a computation can read are exactly those visible at
its evaluation instant. So (fingerprint, ``eval_at``) determines the (id, ``known_at``) of every row the
computation read, and the key needs no list of rows. There is no separate graph cache: a graph is built inside
its measure, so caching the value caches the build.

A cache carries one data fingerprint and refuses a key with another (``[cache_fingerprint_mismatch]``): a value
computed on other data is never served. The engine gives each run a fresh cache (on the run's fingerprint) and
each look-ahead rerun a cold one.

**Reads on a hit.** Given the view at the key's instant, a miss computes in a tracked child of it and keeps the
reads it made (and the ex-post disclosures it added); a hit re-logs those reads into the view
(``PointInTimeView.relog``). A decision's reads, its newest clock and its journal are then the same whether a
value was computed or served.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from quant_lab.errors import QuantLabError

__all__ = ["MeasureCache", "MeasureKey", "params_hash"]


@dataclass(frozen=True, slots=True)
class MeasureKey:
    """What a cached measure value depends on (see the module docstring). ``eval_at`` is an ISO instant."""

    measure: str
    params_hash: str
    rule_hash: str
    card_hash: str
    data_fingerprint: str
    source: str
    doc_id: str
    eval_at: str
    variant: str


def params_hash(params: Mapping[str, Any]) -> str:
    """sha256 of the canonical JSON of a measure's parameters (sorted keys, no whitespace; a value with no JSON
    form is written with ``str``)."""
    blob = json.dumps(dict(params), sort_keys=True, separators=(",", ":"), default=str, allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class _Entry:
    value: float
    reads: tuple = ()
    disclosures: tuple[str, ...] = ()


class MeasureCache:
    """Measure values of one run, on one data fingerprint."""

    def __init__(self, data_fingerprint: str) -> None:
        if not isinstance(data_fingerprint, str) or not data_fingerprint:
            raise QuantLabError("bad_cache", f"a cache needs a data fingerprint, got {data_fingerprint!r}")
        self._fp = data_fingerprint
        self._store: dict[MeasureKey, _Entry] = {}
        self._hits = 0
        self._misses = 0

    @property
    def data_fingerprint(self) -> str:
        return self._fp

    @property
    def stats(self) -> dict[str, int]:
        return {"hits": self._hits, "misses": self._misses}

    def keys(self) -> tuple[MeasureKey, ...]:
        """The keys held, in the order they were first stored."""
        return tuple(self._store)

    def __iter__(self) -> Iterator[MeasureKey]:
        return iter(self.keys())

    def __len__(self) -> int:
        return len(self._store)

    def __contains__(self, key: object) -> bool:
        return key in self._store

    def _check(self, key: Any) -> None:
        if not isinstance(key, MeasureKey):
            raise QuantLabError("bad_cache_key", f"a cache key is a MeasureKey, got {type(key).__name__}")
        if key.data_fingerprint != self._fp:
            raise QuantLabError(
                "cache_fingerprint_mismatch",
                f"the key is on data {key.data_fingerprint[:12]!r}, the cache on {self._fp[:12]!r}: a cache "
                "serves one data fingerprint (use one cache per run)",
            )

    def get_or_compute(self, key: MeasureKey, fn: Callable[..., float], *, view=None) -> float:
        """The value under ``key``, computed by ``fn`` on a miss.

        Without ``view``, ``fn()`` is called. With ``view`` (a ``PointInTimeView`` at the key's instant, else
        ``[bad_cache_key]``), a miss calls ``fn`` on a tracked child of ``view`` and keeps its reads and new
        ex-post disclosures; a hit re-logs them into ``view``."""
        self._check(key)
        if view is not None and view.as_of.isoformat() != key.eval_at:
            raise QuantLabError(
                "bad_cache_key", f"the view is at {view.as_of.isoformat()}, the key at {key.eval_at}"
            )
        entry = self._store.get(key)
        if entry is not None:
            self._hits += 1
            if view is not None:
                view.relog(entry.reads, entry.disclosures)
            return entry.value
        if view is None:
            entry = _Entry(float(fn()))
        else:
            before = set(view.ex_post_metadata)
            child = view.at(view.as_of, track=True)
            value = float(fn(child))
            added = tuple(x for x in view.ex_post_metadata if x not in before)
            entry = _Entry(value, tuple(child.tree_access_log), added)
        self._misses += 1
        self._store[key] = entry
        return entry.value

    def poison(self, key: MeasureKey, value: float) -> None:
        """Replace the value under ``key`` (stored if absent, with no reads); counts nothing. For tests: a
        poisoned real cache must make the look-ahead test fail."""
        self._check(key)
        old = self._store.get(key)
        self._store[key] = _Entry(float(value), old.reads, old.disclosures) if old else _Entry(float(value))
