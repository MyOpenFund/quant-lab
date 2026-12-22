"""Random-text null: rerun a whole measure pipeline with the text replaced by noise.

``random_text_null(pipeline, *, n_draws, seed, checkpoint=None, workers=1, dim=None, reference=None,
tokenizer=default_tokenizer, identity=None, vocabulary=None) -> NullResult``

``pipeline(vectors, tokens, rng) -> float`` computes the study statistic from a ``VectorLookup``, a
``TokenLookup`` and a ``numpy.random.Generator``, exactly as for the real data. Draw ``i`` gets:

- ``rng``: ``default_rng(SeedSequence(seed).spawn(n_draws)[i])``. Child ``i`` depends only on ``seed``
  and ``i``, so draw ``i`` has the same value whatever ``n_draws`` or ``workers``;
- ``vectors(chunk_ids)``: one i.i.d. random unit vector per chunk id (isotropic: normalised standard
  normals), stable within the draw (the same chunk id gives the same vector in every call, in any order)
  and new in every draw. The dimension is ``dim``, or the column count of ``reference(chunk_ids)`` (the
  real lookup, read once on the first call); with neither, a vector lookup is refused with
  ``[missing_param]``;
- ``tokens(text, chunk_id)``: as many tokens as ``tokenizer(text)`` gives, each drawn i.i.d. with
  replacement from ``vocabulary``, a fixed unigram pool: a sequence of tokens with their multiplicity, or a
  mapping from token to a positive integer count (e.g. every token of the documents a study can read at its
  ``as_of``). The pool is held as its unique tokens in sorted order with cumulative counts; token ``j`` of
  a chunk is the unique token whose cumulative interval holds ``floor(u * total)``, with ``u`` a uniform
  that is a pure function of (draw, ``chunk_id``, ``j``), exactly like the vectors, which are keyed by
  chunk id. Text lengths are preserved and the content is noise. Each chunk gets independent random
  tokens: a paragraph repeated verbatim in two documents (two chunk ids, since chunk ids include the
  document id) gets different tokens, so verbatim duplicates are broken under the null and the null p
  tests whether the real text, its duplication included, carries signal. A call without a chunk id is
  refused with ``[missing_param]``. The pool is the same for every item and draw, so the null's word
  frequencies are stationary (no vocabulary drift over the sample). A within-text shuffle would leave
  every bag-of-words measure unchanged, which is why the pool is used. Without ``vocabulary`` a token
  lookup is refused with ``[missing_param]`` (as a vector lookup without a dimension).

The vectors and shuffles are counter-based: a value is a SplitMix64 hash (Steele, Lea and Flood 2014,
"Fast splittable pseudorandom number generators", OOPSLA) of a key from the draw's ``SeedSequence``
(``child.spawn(2)``: vectors, tokens), a BLAKE2b hash of the chunk id, and the component or token index,
turned into a normal deviate by the inverse normal CDF (vectors) or a pool index (tokens).
``random_text_lookups(seed, i, dim=..., vocabulary=...)`` returns draw ``i``'s lookups and generator,
exactly those a pipeline receives, for a caller that needs one draw outside the null (the dry run). Nothing depends on the order of lookups or on
threads.

**Values.** A value must be a real number; NaN is allowed (dropped and counted in ``n_nan`` when a p is
computed) and ``±inf`` or a non-number is refused with ``[bad_null_value]``.

**p-value.** ``NullResult.p_one_sided(observed, direction)`` is ``(1 + #{null >= observed}) / (1 + n)``
(``"positive"``) or ``(1 + #{null <= observed}) / (1 + n)`` (``"negative"``) over the ``n`` non-NaN draws
(Phipson and Smyth 2010); ``NullResult.mc_se(p) = sqrt(p (1 - p) / n)`` is its Monte Carlo standard error.
The minimum number of draws for confirmatory runs is enforced by the study gate, not here.

**Checkpoint.** With ``checkpoint`` (a path), the file is append-only JSON Lines: a header
``{"checkpoint": "quant-lab/null-checkpoint/v1", "seed": s, "dim": d, "identity": id, "vocabulary": h}``
(``h`` the sha256 of the canonical JSON of ``{"key": TOKEN_KEY, "pool": <sorted [token, count] pairs>}``,
or null; a checkpoint from a text-keyed version has another ``h`` and is refused) then one line
``{"draw": i, "value": v}`` per finished draw (NaN as ``null``), flushed as each draw ends. ``identity``
(optional string) names what produced the values, e.g. the hash of the analysis (pipeline, data,
embeddings); ``dim`` is the ``dim`` argument; when the dimension comes from the reference lookup, it is
appended as a ``{"dim": d}`` line once the first draw has read it, and a resume reading a reference of
another dimension is refused. A later call with the same file reads it and refuses
(``[checkpoint_mismatch]``) another seed, another identity, another vocabulary, a known dimension that differs from this
run's, or a non-integer, negative or repeated draw index; an unreadable line is ``[checkpoint_corrupt]``.
It drops a torn last line left by an interrupted write and computes only the missing draws
``0 .. n_draws - 1``. Without ``identity`` nothing ties the file to the pipeline or the data: pass one
whenever the file can outlive a change of either.

**Workers.** ``workers > 1`` runs draws in a thread pool (threads, not processes: the pipeline is often
a closure that cannot be pickled, and numpy releases the GIL in its heavy loops). The pipeline must be
thread-safe (no shared mutable state). BLAS is limited to one thread during the run whatever ``workers``,
so the values are bitwise identical for any ``workers``.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from threadpoolctl import threadpool_limits

from quant_lab.errors import QuantLabError
from quant_lab.measures.base import TokenLookup, VectorLookup, default_tokenizer
from quant_lab.stats._common import check_direction, check_int, json_safe, mc_se, monte_carlo_p

__all__ = ["NullResult", "random_text_lookups", "random_text_null", "unigram_pool"]

CHECKPOINT_SCHEMA = "quant-lab/null-checkpoint/v1"
TOKEN_KEY = "draw,chunk_id,position"
"""What a random token is keyed by (hashed into the vocabulary digest of checkpoints)."""

Pipeline = Callable[[VectorLookup, TokenLookup, np.random.Generator], float]


@dataclass(frozen=True, eq=False)
class NullResult:
    """The null values in draw order (``values[i]`` is draw ``i``; NaN kept in place)."""

    values: np.ndarray
    seed: int

    @property
    def n_draws(self) -> int:
        return int(self.values.size)

    @property
    def n_nan(self) -> int:
        return int(np.isnan(self.values).sum())

    def p_one_sided(self, observed: float, direction: str) -> float:
        return monte_carlo_p(self.values, observed, check_direction(direction))[0]

    def mc_se(self, p: float) -> float:
        return mc_se(p, self.n_draws - self.n_nan)

    def to_dict(self) -> dict:
        return json_safe(
            {"values": self.values, "seed": self.seed, "n_draws": self.n_draws, "n_nan": self.n_nan}
        )


# ---------------------------------------------------------------- counter-based noise

_M = np.uint64(0xFFFFFFFFFFFFFFFF)
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)


def _splitmix(x: np.ndarray) -> np.ndarray:
    """SplitMix64 finaliser on a uint64 array (wrapping arithmetic)."""
    with np.errstate(over="ignore"):
        z = x + _GOLDEN
        z = (z ^ (z >> np.uint64(30))) * _C1
        z = (z ^ (z >> np.uint64(27))) * _C2
        return z ^ (z >> np.uint64(31))


@functools.lru_cache(maxsize=1 << 18)  # chunk ids repeat across draws; hashing them dominated a draw
def _hash64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def _uniforms(key: int, names: Sequence[str], width: int) -> np.ndarray:
    """``(len(names), width)`` uniforms in (0, 1), a pure function of (key, name, column)."""
    h = np.array([_hash64(s) for s in names], dtype=np.uint64)
    with np.errstate(over="ignore"):
        base = _splitmix(h ^ np.uint64(key))
        cols = np.arange(width, dtype=np.uint64) * _GOLDEN
        bits = _splitmix(base[:, None] + cols[None, :])
    return ((bits >> np.uint64(11)).astype(np.float64) + 0.5) * 2.0**-53


class _Dim:
    """The vector dimension shared by all draws: the ``dim`` argument, else the checkpoint's, else the
    reference lookup's column count read on the first vector lookup (then checked against the checkpoint
    and appended to it as a ``{"dim": d}`` line)."""

    def __init__(self, dim: int | None, file_dim: int | None, reference: VectorLookup | None, record) -> None:
        self.value = dim
        self.file_dim = file_dim
        self.reference = reference
        self.record = record
        self.checked = dim is not None
        self.lock = threading.Lock()

    def get(self, ids: list[str]) -> int:
        if self.checked:
            return self.value  # type: ignore[return-value]
        with self.lock:
            if not self.checked:
                if self.reference is None:
                    if self.file_dim is None:
                        raise QuantLabError(
                            "missing_param",
                            "the pipeline reads vectors: pass dim or a reference lookup to the null",
                        )
                    self.value = self.file_dim
                else:
                    ref = np.asarray(self.reference(ids))
                    if ref.ndim != 2 or ref.shape[1] < 1:
                        raise QuantLabError(
                            "invalid_shape", f"the reference lookup returned shape {ref.shape}"
                        )
                    d = int(ref.shape[1])
                    if self.file_dim is not None and d != self.file_dim:
                        raise QuantLabError(
                            "checkpoint_mismatch",
                            f"the checkpoint was written with dim {self.file_dim}, the reference lookup has {d}",
                        )
                    if self.file_dim is None:
                        self.record({"dim": d})
                    self.value = d
                self.checked = True
        return self.value  # type: ignore[return-value]


def _vector_lookup(key: int, dims: _Dim) -> VectorLookup:
    def lookup(chunk_ids: Sequence[str]) -> np.ndarray:
        ids = [str(c) for c in chunk_ids]
        g = ndtri(_uniforms(key, ids, dims.get(ids)))
        return g / np.linalg.norm(g, axis=1, keepdims=True)

    return lookup


@dataclass(frozen=True, eq=False)
class _Pool:
    """A unigram pool: unique tokens (sorted) and their cumulative counts."""

    tokens: tuple[str, ...]
    cumulative: np.ndarray

    @property
    def total(self) -> int:
        return int(self.cumulative[-1])

    def digest(self) -> str:
        """sha256 of ``{"key": TOKEN_KEY, "pool": [[token, count], ...]}``: the key scheme is hashed with the
        pool, so a checkpoint written under another keying of the random tokens is refused."""
        counts = np.diff(np.concatenate([[0], self.cumulative]))
        pairs = [[t, int(c)] for t, c in zip(self.tokens, counts, strict=True)]
        body = {"key": TOKEN_KEY, "pool": pairs}
        return hashlib.sha256(
            json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")
        ).hexdigest()


def _check_vocabulary(vocabulary: Sequence[str] | Mapping[str, int] | None) -> _Pool | None:
    if vocabulary is None:
        return None
    bad = QuantLabError(
        "invalid_parameter",
        "vocabulary must be a sequence of non-empty token strings or a mapping token -> positive int count",
    )
    if isinstance(vocabulary, str):
        raise bad
    if isinstance(vocabulary, Mapping):
        counts: dict[str, int] = {}
        for t, c in vocabulary.items():
            if (
                not (isinstance(t, str) and t)
                or isinstance(c, bool)
                or not isinstance(c, int | np.integer)
                or c < 1
            ):
                raise bad
            counts[t] = int(c)
    else:
        counts = {}
        for t in vocabulary:
            if not (isinstance(t, str) and t):
                raise bad
            counts[t] = counts.get(t, 0) + 1
    if not counts:
        raise QuantLabError("invalid_parameter", "vocabulary must hold at least one token")
    tokens = tuple(sorted(counts))
    return _Pool(tokens, np.cumsum([counts[t] for t in tokens], dtype=np.int64))


def _vocabulary_hash(pool: _Pool | None) -> str | None:
    return None if pool is None else pool.digest()


def _token_lookup(key: int, tokenizer: TokenLookup, pool: _Pool | None) -> TokenLookup:
    def lookup(text: str, chunk_id: str | None = None) -> list[str]:
        if pool is None:
            raise QuantLabError(
                "missing_param", "the pipeline reads tokens: pass a vocabulary (the unigram pool) to the null"
            )
        if not (isinstance(chunk_id, str) and chunk_id):
            raise QuantLabError(
                "missing_param", "random tokens are keyed by chunk id: call tokens(text, chunk_id)"
            )
        n = len(list(tokenizer(text)))
        if n == 0:
            return []
        k = np.minimum((_uniforms(key, [chunk_id], n)[0] * pool.total).astype(np.int64), pool.total - 1)
        idx = np.searchsorted(pool.cumulative, k, side="right")
        return [pool.tokens[i] for i in idx]

    return lookup


# ---------------------------------------------------------------- draws


def _child(seed: int, i: int) -> np.random.SeedSequence:
    """Child ``i`` of ``SeedSequence(seed).spawn(n)`` for any ``n > i``."""
    return np.random.SeedSequence(seed, spawn_key=(i,))


def _lookups(
    seed: int, i: int, dims: _Dim, tokenizer, pool
) -> tuple[VectorLookup, TokenLookup, np.random.Generator]:
    child = _child(seed, i)
    vec_ss, tok_ss = child.spawn(2)
    vkey = int(vec_ss.generate_state(1, np.uint64)[0])
    tkey = int(tok_ss.generate_state(1, np.uint64)[0])
    return _vector_lookup(vkey, dims), _token_lookup(tkey, tokenizer, pool), np.random.default_rng(child)


def unigram_pool(view, text_sources: Iterable[str]) -> dict[str, int] | None:
    """The random-text null's unigram pool, as token counts: every token (``default_tokenizer``) of every chunk
    of the documents ``view`` (a ``PointInTimeView``) shows in ``text_sources`` (several sources: counts
    summed); ``None`` when no source is named or the sources hold no token. The pool is one fixed distribution
    for the whole sample, so the null's word frequencies are stationary (no vocabulary drift); later documents
    shape those frequencies, which is noise for the null, not information about any item."""
    counts: Counter = Counter()
    for name in sorted(set(text_sources)):
        ids = [d.doc_id for d in view.documents(name)]
        chunks = view.chunks(name, ids) if ids else []
        counts.update(t for c in chunks for t in default_tokenizer(c.text))
    return dict(counts) or None


def random_text_lookups(
    seed: int,
    draw: int,
    *,
    dim: int | None = None,
    vocabulary: Sequence[str] | Mapping[str, int] | None = None,
    tokenizer: TokenLookup = default_tokenizer,
) -> tuple[VectorLookup, TokenLookup, np.random.Generator]:
    """The vector lookup, token lookup and generator of draw ``draw`` of ``random_text_null(seed=seed)``
    (same ``dim``, ``vocabulary`` and ``tokenizer``)."""
    seed = check_int(seed, "seed", minimum=0)
    draw = check_int(draw, "draw", minimum=0)
    if dim is not None:
        dim = check_int(dim, "dim", minimum=1)
    return _lookups(
        seed, draw, _Dim(dim, None, None, lambda _: None), tokenizer, _check_vocabulary(vocabulary)
    )


def _draw(pipeline: Pipeline, seed: int, i: int, dims: _Dim, tokenizer, pool) -> float:
    value = pipeline(*_lookups(seed, i, dims, tokenizer, pool))
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.integer | np.floating):
        raise QuantLabError("bad_null_value", f"draw {i} returned {type(value).__name__}, not a number")
    value = float(value)
    if math.isinf(value):
        raise QuantLabError("bad_null_value", f"draw {i} returned an infinite value")
    return value


def _read_checkpoint(
    path: Path, seed: int, dim, identity, vocab: str | None
) -> tuple[dict[int, float], int | None]:
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):  # torn last line from an interrupted write
        raw = raw[: raw.rfind(b"\n") + 1]
        path.write_bytes(raw)
    lines = raw.decode("utf-8").splitlines()
    if not lines:
        return {}, None
    try:
        recs = [json.loads(x) for x in lines]
    except json.JSONDecodeError as exc:
        raise QuantLabError("checkpoint_corrupt", f"{path.name}: unreadable line: {exc}") from None
    head = recs[0]
    if not isinstance(head, dict) or head.get("checkpoint") != CHECKPOINT_SCHEMA:
        raise QuantLabError("checkpoint_corrupt", f"{path.name}: missing {CHECKPOINT_SCHEMA} header")
    file_dim = head.get("dim")
    dims_differ = file_dim is not None and dim is not None and file_dim != dim
    vocab_differs = head.get("vocabulary") != vocab
    if head.get("seed") != seed or head.get("identity") != identity or dims_differ or vocab_differs:
        raise QuantLabError(
            "checkpoint_mismatch",
            f"{path.name} was written with seed {head.get('seed')!r}, identity {head.get('identity')!r}, "
            f"dim {file_dim!r}, vocabulary {head.get('vocabulary')!r}; this run has seed {seed!r}, identity "
            f"{identity!r}, dim {dim!r}, vocabulary {vocab!r}",
        )
    done: dict[int, float] = {}
    for rec in recs[1:]:
        if isinstance(rec, dict) and set(rec) == {"dim"}:  # dimension read from the reference lookup
            d = rec["dim"]
            if isinstance(d, bool) or not isinstance(d, int) or (file_dim is not None and d != file_dim):
                raise QuantLabError("checkpoint_mismatch", f"{path.name}: dim line {d!r} conflicts")
            file_dim = d
            continue
        i = rec.get("draw") if isinstance(rec, dict) else None
        if isinstance(i, bool) or not isinstance(i, int) or i < 0 or i in done:
            raise QuantLabError("checkpoint_mismatch", f"{path.name}: bad or repeated draw index {i!r}")
        v = rec.get("value")
        if v is not None and (isinstance(v, bool) or not isinstance(v, int | float)):
            raise QuantLabError("checkpoint_corrupt", f"{path.name}: draw {i} has value {v!r}")
        done[i] = float("nan") if v is None else float(v)
    if file_dim is not None and dim is not None and file_dim != dim:
        raise QuantLabError(
            "checkpoint_mismatch", f"{path.name} was written with dim {file_dim}, this run has {dim}"
        )
    return done, file_dim


def random_text_null(
    pipeline: Pipeline,
    *,
    n_draws: int,
    seed: int,
    checkpoint: Path | str | None = None,
    workers: int = 1,
    dim: int | None = None,
    reference: VectorLookup | None = None,
    tokenizer: TokenLookup = default_tokenizer,
    identity: str | None = None,
    vocabulary: Sequence[str] | Mapping[str, int] | None = None,
) -> NullResult:
    n_draws = check_int(n_draws, "n_draws", minimum=1)
    seed = check_int(seed, "seed", minimum=0)
    workers = check_int(workers, "workers", minimum=1)
    if dim is not None:
        dim = check_int(dim, "dim", minimum=1)
    if identity is not None and not isinstance(identity, str):
        raise QuantLabError("invalid_parameter", f"identity must be a string, got {type(identity).__name__}")
    tokens_pool = _check_vocabulary(vocabulary)
    vocab = _vocabulary_hash(tokens_pool)
    values = np.full(n_draws, np.nan)
    done: dict[int, float] = {}
    file_dim = None
    path = Path(checkpoint) if checkpoint is not None else None
    if path is not None and path.exists():
        done, file_dim = _read_checkpoint(path, seed, dim, identity, vocab)
    for i, v in done.items():
        if i < n_draws:
            values[i] = v
    todo = [i for i in range(n_draws) if i not in done]

    fh = None
    lock = threading.Lock()

    def record(obj: dict) -> None:
        if fh is not None:
            with lock:
                fh.write(json.dumps(obj) + "\n")
                fh.flush()

    if path is not None:
        fresh = not path.exists() or path.stat().st_size == 0
        fh = path.open("a", encoding="utf-8")
        if fresh:
            record(
                {
                    "checkpoint": CHECKPOINT_SCHEMA,
                    "seed": seed,
                    "dim": dim,
                    "identity": identity,
                    "vocabulary": vocab,
                }
            )
    dims = _Dim(dim, file_dim, reference, record)

    def run(i: int) -> None:
        v = _draw(pipeline, seed, i, dims, tokenizer, tokens_pool)
        values[i] = v
        record({"draw": i, "value": None if math.isnan(v) else v})

    try:
        with threadpool_limits(limits=1, user_api="blas"):
            if workers == 1:
                for i in todo:
                    run(i)
            else:
                pool = ThreadPoolExecutor(max_workers=workers)
                try:
                    for fut in [pool.submit(run, i) for i in todo]:
                        fut.result()
                except BaseException:
                    pool.shutdown(wait=True, cancel_futures=True)
                    raise
                pool.shutdown(wait=True)
    finally:
        if fh is not None:
            fh.close()
    return NullResult(values, seed)
