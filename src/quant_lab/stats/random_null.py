"""Random-text null: rerun a whole measure pipeline with the text replaced by noise.

``random_text_null(pipeline, *, n_draws, seed, checkpoint=None, workers=1, dim=None, reference=None,
tokenizer=default_tokenizer) -> NullResult``

``pipeline(vectors, tokens, rng) -> float`` computes the study statistic from a ``VectorLookup``, a
``TokenLookup`` and a ``numpy.random.Generator``, exactly as for the real data. Draw ``i`` gets:

- ``rng``: ``default_rng(SeedSequence(seed).spawn(n_draws)[i])``. Child ``i`` depends only on ``seed``
  and ``i``, so draw ``i`` has the same value whatever ``n_draws`` or ``workers``;
- ``vectors(chunk_ids)``: one i.i.d. random unit vector per chunk id (isotropic: normalised standard
  normals), stable within the draw (the same chunk id gives the same vector in every call, in any order)
  and new in every draw. The dimension is ``dim``, or the column count of ``reference(chunk_ids)`` (the
  real lookup, read once on the first call); with neither, a vector lookup is refused with
  ``[missing_param]``;
- ``tokens(text)``: the tokens of ``tokenizer(text)`` shuffled within the text, by a permutation fixed
  for the draw and the text (the same text gives the same shuffle within a draw).

The vectors and shuffles are counter-based: a value is a SplitMix64 hash (Steele, Lea and Flood 2014,
"Fast splittable pseudorandom number generators", OOPSLA) of a key from the draw's ``SeedSequence``
(``child.spawn(2)``: vectors, tokens), a BLAKE2b hash of the chunk id or text, and the component index,
turned into a normal deviate by the inverse normal CDF. Nothing depends on the order of lookups or on
threads.

**Values.** A value must be a real number; NaN is allowed (dropped and counted in ``n_nan`` when a p is
computed) and ``±inf`` or a non-number is refused with ``[bad_null_value]``.

**p-value.** ``NullResult.p_one_sided(observed, direction)`` is ``(1 + #{null >= observed}) / (1 + n)``
(``"positive"``) or ``(1 + #{null <= observed}) / (1 + n)`` (``"negative"``) over the ``n`` non-NaN draws
(Phipson and Smyth 2010); ``NullResult.mc_se(p) = sqrt(p (1 - p) / n)`` is its Monte Carlo standard error.
The minimum number of draws for confirmatory runs is enforced by the study gate, not here.

**Checkpoint.** With ``checkpoint`` (a path), the file is append-only JSON Lines: a header
``{"checkpoint": "quant-lab/null-checkpoint/v1", "seed": s, "dim": d}`` then one line
``{"draw": i, "value": v}`` per finished draw (NaN as ``null``), flushed as each draw ends. A later call
with the same file reads it, refuses another seed or dimension, a non-integer, negative or repeated draw
index (``[checkpoint_mismatch]``) or an unreadable line (``[checkpoint_corrupt]``), drops a torn last line
left by an interrupted write, and computes only the missing draws ``0 .. n_draws - 1``. The file does not
identify the pipeline or the data: use one file per (pipeline, data, seed).

**Workers.** ``workers > 1`` runs draws in a thread pool (threads, not processes: the pipeline is often
a closure that cannot be pickled, and numpy releases the GIL in its heavy loops). The pipeline must be
thread-safe (no shared mutable state). BLAS is limited to one thread during the run whatever ``workers``,
so the values are bitwise identical for any ``workers``.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from threadpoolctl import threadpool_limits

from quant_lab.errors import QuantLabError
from quant_lab.measures.base import TokenLookup, VectorLookup, default_tokenizer
from quant_lab.stats._common import check_direction, check_int, json_safe, mc_se, monte_carlo_p

__all__ = ["NullResult", "random_text_null"]

CHECKPOINT_SCHEMA = "quant-lab/null-checkpoint/v1"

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
        return json_safe({"values": self.values, "seed": self.seed, "n_draws": self.n_draws,
                          "n_nan": self.n_nan})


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


def _vector_lookup(key: int, dim: int | None, reference: VectorLookup | None) -> VectorLookup:
    state: dict[str, int] = {}
    if dim is not None:
        state["dim"] = dim

    def lookup(chunk_ids: Sequence[str]) -> np.ndarray:
        ids = [str(c) for c in chunk_ids]
        if "dim" not in state:
            if reference is None:
                raise QuantLabError(
                    "missing_param", "the pipeline reads vectors: pass dim or a reference lookup to the null"
                )
            ref = np.asarray(reference(ids))
            if ref.ndim != 2 or ref.shape[1] < 1:
                raise QuantLabError("invalid_shape", f"the reference lookup returned shape {ref.shape}")
            state["dim"] = int(ref.shape[1])
        g = ndtri(_uniforms(key, ids, state["dim"]))
        return g / np.linalg.norm(g, axis=1, keepdims=True)

    return lookup


def _token_lookup(key: int, tokenizer: TokenLookup) -> TokenLookup:
    def lookup(text: str) -> list[str]:
        toks = list(tokenizer(text))
        if len(toks) < 2:
            return toks
        order = np.argsort(_uniforms(key, [text], len(toks))[0], kind="stable")
        return [toks[i] for i in order]

    return lookup


# ---------------------------------------------------------------- draws


def _child(seed: int, i: int) -> np.random.SeedSequence:
    """Child ``i`` of ``SeedSequence(seed).spawn(n)`` for any ``n > i``."""
    return np.random.SeedSequence(seed, spawn_key=(i,))


def _draw(pipeline: Pipeline, seed: int, i: int, dim, reference, tokenizer) -> float:
    child = _child(seed, i)
    vec_ss, tok_ss = child.spawn(2)
    vkey = int(vec_ss.generate_state(1, np.uint64)[0])
    tkey = int(tok_ss.generate_state(1, np.uint64)[0])
    value = pipeline(_vector_lookup(vkey, dim, reference), _token_lookup(tkey, tokenizer),
                     np.random.default_rng(child))
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.integer | np.floating):
        raise QuantLabError("bad_null_value", f"draw {i} returned {type(value).__name__}, not a number")
    value = float(value)
    if math.isinf(value):
        raise QuantLabError("bad_null_value", f"draw {i} returned an infinite value")
    return value


def _read_checkpoint(path: Path, seed: int, dim) -> dict[int, float]:
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):  # torn last line from an interrupted write
        raw = raw[: raw.rfind(b"\n") + 1]
        path.write_bytes(raw)
    lines = raw.decode("utf-8").splitlines()
    if not lines:
        return {}
    try:
        recs = [json.loads(x) for x in lines]
    except json.JSONDecodeError as exc:
        raise QuantLabError("checkpoint_corrupt", f"{path.name}: unreadable line: {exc}") from None
    head = recs[0]
    if not isinstance(head, dict) or head.get("checkpoint") != CHECKPOINT_SCHEMA:
        raise QuantLabError("checkpoint_corrupt", f"{path.name}: missing {CHECKPOINT_SCHEMA} header")
    if head.get("seed") != seed or head.get("dim") != dim:
        raise QuantLabError(
            "checkpoint_mismatch",
            f"{path.name} was written with seed {head.get('seed')!r}, dim {head.get('dim')!r}; "
            f"this run has seed {seed!r}, dim {dim!r}",
        )
    done: dict[int, float] = {}
    for rec in recs[1:]:
        i = rec.get("draw") if isinstance(rec, dict) else None
        if isinstance(i, bool) or not isinstance(i, int) or i < 0 or i in done:
            raise QuantLabError("checkpoint_mismatch", f"{path.name}: bad or repeated draw index {i!r}")
        v = rec.get("value")
        if v is not None and (isinstance(v, bool) or not isinstance(v, int | float)):
            raise QuantLabError("checkpoint_corrupt", f"{path.name}: draw {i} has value {v!r}")
        done[i] = float("nan") if v is None else float(v)
    return done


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
) -> NullResult:
    n_draws = check_int(n_draws, "n_draws", minimum=1)
    seed = check_int(seed, "seed", minimum=0)
    workers = check_int(workers, "workers", minimum=1)
    if dim is not None:
        dim = check_int(dim, "dim", minimum=1)
    values = np.full(n_draws, np.nan)
    done: dict[int, float] = {}
    path = Path(checkpoint) if checkpoint is not None else None
    if path is not None and path.exists():
        done = _read_checkpoint(path, seed, dim)
    for i, v in done.items():
        if i < n_draws:
            values[i] = v
    todo = [i for i in range(n_draws) if i not in done]

    fh = None
    lock = threading.Lock()
    if path is not None:
        fresh = not path.exists() or path.stat().st_size == 0
        fh = path.open("a", encoding="utf-8")
        if fresh:
            fh.write(json.dumps({"checkpoint": CHECKPOINT_SCHEMA, "seed": seed, "dim": dim}) + "\n")
            fh.flush()

    def run(i: int) -> None:
        v = _draw(pipeline, seed, i, dim, reference, tokenizer)
        values[i] = v
        if fh is not None:
            with lock:
                fh.write(json.dumps({"draw": i, "value": None if math.isnan(v) else v}) + "\n")
                fh.flush()

    try:
        with threadpool_limits(limits=1, user_api="blas"):
            if workers == 1:
                for i in todo:
                    run(i)
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for fut in [pool.submit(run, i) for i in todo]:
                        fut.result()
    finally:
        if fh is not None:
            fh.close()
    return NullResult(values, seed)
