"""Thematic sub-graphs and the movement score: the seeds ask the question, the graph decides the members.

Selectors (``a`` is each node's direct relevance to a theme, e.g. its cosine to the theme's anchors):

- ``seed_members(a, q_seed)``: the simple-text baseline, the top ``q_seed`` share of nodes by ``a``;
- ``diffusion_members(W, a, q_seed, q_mem, alpha, T)``: the seed indicator ``s`` (``1 / |seed|`` on each
  seed) diffused on the graph, ``h = sum_{t=0..T} (alpha P)^t s`` with ``P = D^{-1/2} W D^{-1/2}`` (a
  truncated personalised PageRank); isolated nodes keep ``h = s``. Members are the top ``q_mem`` share by
  ``h`` rounded to ``H_DECIMALS`` (12) decimals, ties broken by ``a`` (higher first) and then by index
  (lower first). The rounding makes equal masses computed in different float orders (noise near 1e-17)
  tie, so the result is deterministic and matches any exact evaluation of the same sum. ``q_seed <= q_mem``
  is required, but it does not guarantee that every seed is a member: under the symmetric ``P`` a
  non-seed hub can collect more mass than a leaf seed (a star whose leaves are the seeds);
- ``hidden_members(W, members, seed, min_hops)``: the hidden channel, the members at graph distance
  ``>= min_hops`` (default 2) from every seed. A seed's one-hop neighbours are already nearly a community
  of the seed in a clustered k-NN graph, so they are what a looser text filter would also find; a node no
  seed can reach counts as far.

Counts. A share ``q`` of ``n`` nodes keeps ``max(1, ceil(q n - 1e-9))`` nodes (the tolerance stops float
noise such as ``0.1 * 30 = 3.0000000000000004`` from adding a node). Seeds: no node when ``n = 0`` or when
no entry of ``a`` is positive (nothing is relevant: the seed set and the diffusion members are empty);
otherwise the top count by ``a``, ties to the lower index, so at least one seed. Every selector returns
node indices in ascending order.

Movement score (``movement_score`` / ``movement_details``): did the new text move the theme's summary
more than old text of the same size would have? For ``b = 1..B``, with ``perm`` a permutation of the old
ids drawn from ``rng`` and ``nb = round(frac * len(old))``:

- ``A_b = old[perm[:nb]]`` (the base) and ``R_b = old[perm[nb:nb + len(new)]]``;
- ``R_b`` is drawn from the **held-out pool** ``old \\ A_b``: old ids that are not in the base, so the
  null never adds a node the base already holds (no duplicated vector) and never compares a set with
  itself;
- ``delta_real_b = distance(summarise(A_b), summarise(A_b + new))`` and
  ``delta_null_b = distance(summarise(A_b), summarise(A_b + R_b))``.

``z = (mean delta_real - mean delta_null) / sd(delta_null)`` (sample sd, ``ddof = 1``) over the finite
draws. ``summarise`` recomputes everything it needs (graph, membership, spectrum) on each id set, so
selection is redone in every graph.

NaN with a coded ``QuantLabWarning``, never an error:

- ``[movement_skipped]``: no new id, fewer old ids than ``min_base`` (default 0: no floor), an empty base
  (``nb = 0``), or a held-out pool smaller than the new set (``len(old) - nb < len(new)``): old text of the
  new set's size cannot be held out;
- ``[movement_degenerate]``: no finite ``delta_real``, fewer than two finite ``delta_null``, or a null sd
  that is zero up to float noise (``sd <= 1e-12 * max(1, |mean delta_null|)``): old text never moves the
  summary, so no movement can be scaled.

**Calibration (read before using z).**

- ``z`` is not N(0, 1). Its null sd comes from only ``B`` draws, and the mean and sd of non-negative,
  skewed distances co-vary, so even an exchangeable null does not give a standard normal. Measured on a
  synthetic five-topic fixture (diffusion sub-graph spectra, 200 old and 30 new nodes): with a fixed old
  window and fresh new draws from the same distribution, grand mean z +0.34 and P(z > 1.645) 7.1 %; with
  new and old drawn as a random split of one pool, mean z -0.03 and P(z > 1.645) 2.9 %.
- ``MOVEMENT_THRESHOLD`` (1.645) is the register's **reporting** threshold (``z if z > threshold else 0``
  marks a large movement); it is not a 5 % test.
- Events whose old windows overlap share part of their base, so a series of z over events is serially
  correlated: inference on it needs HAC standard errors or clustering.
- The random-text null calibrates only the exchangeable case. A decision must rest on the null p-value,
  never on ``z > 1.645`` alone.

Compared with the reference script this was ported from: the same draws (``perm[:nb]`` and
``perm[nb:nb + len(new)]``) and the same ``z``; the script floored the null sd at ``1e-9`` (here: NaN and
a warning) and skipped events whose base held fewer than 30 nodes (here ``min_base``, default 0, a floor on
the number of old ids, makes such a floor a parameter: ``min_base = 38`` gives a base of at least 30 at
``frac = 0.8``; with no floor a small base gives degenerate summaries, which the summary function reports
as NaN).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import shortest_path

from quant_lab.errors import QuantLabError, QuantLabWarning
from quant_lab.graph._checks import square

__all__ = [
    "ALPHA",
    "DIFFUSION_STEPS",
    "H_DECIMALS",
    "MOVEMENT_DRAWS",
    "MOVEMENT_FRAC",
    "MOVEMENT_THRESHOLD",
    "Q_MEMBERS",
    "Q_SEED",
    "diffusion_members",
    "hidden_members",
    "movement_details",
    "movement_score",
    "seed_members",
]

# Parameter register: sub-graphs and the movement score.
Q_SEED = 0.10
Q_MEMBERS = 0.25
ALPHA = 0.85
DIFFUSION_STEPS = 10
MOVEMENT_DRAWS = 10
MOVEMENT_FRAC = 0.8
MOVEMENT_THRESHOLD = 1.645  # decision threshold for later use; the score returns z

_COUNT_TOL = 1e-9
H_DECIMALS = 12  # diffusion masses are compared after rounding to this many decimals
_SD_RTOL = 1e-12  # a null sd at or below this share of max(1, |mean|) counts as zero


def _bad(msg: str) -> QuantLabError:
    return QuantLabError("bad_params", msg)


def _real(v: Any) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


def _share(q: Any, name: str) -> float:
    if not _real(q) or not math.isfinite(q) or not 0 < q <= 1:
        raise _bad(f"{name} must be a number in (0, 1], got {q!r}")
    return float(q)


def _relevance(a: Any) -> np.ndarray:
    try:
        arr = np.asarray(a, dtype=float)
    except (TypeError, ValueError):
        raise _bad("a must be a 1-D array of finite numbers") from None
    if arr.ndim != 1 or not np.isfinite(arr).all():
        raise _bad(f"a must be a 1-D array of finite numbers, got shape {arr.shape}")
    return arr


def _count(q: float, n: int) -> int:
    return min(n, max(1, math.ceil(q * n - _COUNT_TOL)))


def _seed(a: np.ndarray, q_seed: float) -> np.ndarray:
    n = len(a)
    if n == 0 or not np.any(a > 0):
        return np.zeros(0, dtype=int)
    order = np.lexsort((np.arange(n), -a))  # a descending, then index ascending
    return np.sort(order[: _count(q_seed, n)])


def seed_members(a: np.ndarray, q_seed: float = Q_SEED) -> np.ndarray:
    """The top ``q_seed`` share of nodes by relevance ``a`` (ties to the lower index), ascending.

    Empty when there is no node or no positive ``a``; otherwise at least one seed. ``[bad_params]`` for a
    non-finite or non-1-D ``a`` or a ``q_seed`` outside (0, 1].
    """
    return _seed(_relevance(a), _share(q_seed, "q_seed"))


def diffusion_members(
    W: Any,
    a: np.ndarray,
    q_seed: float = Q_SEED,
    q_mem: float = Q_MEMBERS,
    alpha: float = ALPHA,
    T: int = DIFFUSION_STEPS,
) -> np.ndarray:
    """Members reached by diffusing the seed indicator on ``W``: top ``q_mem`` by ``h``, ascending.

    ``h = sum_{t=0..T} (alpha P)^t s``, ``P = D^{-1/2} W D^{-1/2}``, ``s = 1/|seed|`` on the seeds of
    ``seed_members(a, q_seed)``; isolated nodes keep ``h = s``. Ties in ``h`` go to the higher ``a``, then
    the lower index. Empty when the seed set is empty. ``q_seed <= q_mem`` (``[bad_params]``). ``W`` must be a finite, symmetric, non-negative
    square matrix the size of ``a`` (``[bad_matrix]``); ``alpha`` in [0, 1] and ``T`` an int >= 0
    (``[bad_params]``).
    """
    a = _relevance(a)
    q_seed, q_mem = _share(q_seed, "q_seed"), _share(q_mem, "q_mem")
    if q_seed > q_mem:
        raise _bad(
            f"q_seed ({q_seed}) must not exceed q_mem ({q_mem}): there must be room for the seeds among the "
            "members (a non-seed hub can still outrank a leaf seed)"
        )
    if not _real(alpha) or not 0 <= alpha <= 1:
        raise _bad(f"alpha must be a number in [0, 1], got {alpha!r}")
    if isinstance(T, (bool, np.bool_)) or not isinstance(T, (int, np.integer)) or T < 0:
        raise _bad(f"T must be an int >= 0, got {T!r}")
    n = len(a)
    if n == 0:
        return np.zeros(0, dtype=int)
    A = square(W, "W", adjacency=True)
    if A.shape[0] != n:
        raise QuantLabError("bad_matrix", f"W has {A.shape[0]} nodes but a has {n}")
    seed = _seed(a, q_seed)
    if len(seed) == 0:
        return np.zeros(0, dtype=int)
    s = np.zeros(n)
    s[seed] = 1.0 / len(seed)
    deg = A.sum(axis=1)
    inv = np.where(deg > 0, 1.0 / np.sqrt(np.where(deg > 0, deg, 1.0)), 0.0)
    P = inv[:, None] * A * inv[None, :]
    h, x = s.copy(), s.copy()
    for _ in range(int(T)):
        x = alpha * (P @ x)
        h = h + x
    h = np.where(deg > 0, h, s)
    h = np.round(h, H_DECIMALS)  # float noise must not defeat the tie-break
    order = np.lexsort((np.arange(n), -a, -h))  # h descending, then a descending, then index
    return np.sort(order[: _count(q_mem, n)])


def _indices(x: Any, n: int, what: str) -> np.ndarray:
    arr = np.asarray(x)
    if arr.size == 0:
        return np.zeros(0, dtype=int)
    if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer) or arr.min() < 0 or arr.max() >= n:
        raise QuantLabError("bad_members", f"{what} must be node indices in [0, {n})")
    return arr.astype(int)


def hidden_members(W: Any, members: Any, seed: Any, min_hops: int = 2) -> np.ndarray:
    """Members at graph distance ``>= min_hops`` from every seed (unreachable counts as far), ascending.

    Hop distance on the edges of ``W`` (weights ignored). With no seed every member is hidden. Seeds are
    at distance 0, so they are never hidden. ``[bad_members]`` for indices outside ``W``; ``[bad_params]``
    for ``min_hops`` not an int >= 1.
    """
    if isinstance(min_hops, (bool, np.bool_)) or not isinstance(min_hops, (int, np.integer)) or min_hops < 1:
        raise _bad(f"min_hops must be an int >= 1, got {min_hops!r}")
    A = square(W, "W", adjacency=True)
    n = A.shape[0]
    mem = np.unique(_indices(members, n, "members"))
    sd = np.unique(_indices(seed, n, "seed"))
    if len(mem) == 0 or len(sd) == 0:
        return mem
    dist = shortest_path(sparse.csr_matrix(A > 0), unweighted=True, directed=False, indices=sd)
    nearest = np.atleast_2d(dist).min(axis=0)
    return mem[nearest[mem] >= min_hops]


def _warn(code: str, message: str) -> None:
    warnings.warn(f"[{code}] {message}", QuantLabWarning, stacklevel=3)


def _ids(x: Any, what: str) -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim != 1:
        raise QuantLabError("bad_ids", f"{what} must be a 1-D array of ids, got shape {arr.shape}")
    if len(np.unique(arr)) != len(arr):
        raise QuantLabError("bad_ids", f"{what} holds a duplicated id")
    return arr


def movement_details(
    old_ids: np.ndarray,
    new_ids: np.ndarray,
    summarise: Callable[[np.ndarray], Any],
    distance: Callable[[Any, Any], float],
    *,
    rng: np.random.Generator,
    B: int = MOVEMENT_DRAWS,
    frac: float = MOVEMENT_FRAC,
    min_base: int = 0,
) -> dict[str, Any]:
    """The movement score with its components (see the module docstring).

    Returns ``z`` (NaN when skipped or degenerate, with a coded warning), ``mean_real``, ``mean_null``,
    ``sd_null``, the per-draw ``delta_real`` and ``delta_null`` lists (NaN kept), ``nonfinite_real``,
    ``nonfinite_null``, ``base_size`` (``nb``), ``held_out_pool`` (``len(old) - nb``), ``new_size`` and
    ``B``. ``[bad_ids]`` when an id is duplicated or both old and new; ``[bad_params]`` for ``B`` not an
    int >= 2, ``frac`` outside (0, 1), ``min_base`` not an int >= 0 or ``rng`` not a
    ``numpy.random.Generator``. ``z`` is not N(0, 1): see the module docstring's calibration notes.
    """
    if isinstance(min_base, (bool, np.bool_)) or not isinstance(min_base, (int, np.integer)) or min_base < 0:
        raise _bad(f"min_base must be an int >= 0, got {min_base!r}")
    if isinstance(B, (bool, np.bool_)) or not isinstance(B, (int, np.integer)) or B < 2:
        raise _bad(f"B must be an int >= 2, got {B!r}")
    if not _real(frac) or not 0 < frac < 1:
        raise _bad(f"frac must be a number in (0, 1), got {frac!r}")
    if not isinstance(rng, np.random.Generator):
        raise _bad("rng must be a numpy.random.Generator")
    old, new = _ids(old_ids, "old_ids"), _ids(new_ids, "new_ids")
    if np.intersect1d(old, new).size:
        raise QuantLabError("bad_ids", "an id is both old and new")
    nb = round(frac * len(old))
    out: dict[str, Any] = {
        "z": math.nan,
        "mean_real": math.nan,
        "mean_null": math.nan,
        "sd_null": math.nan,
        "delta_real": [],
        "delta_null": [],
        "nonfinite_real": 0,
        "nonfinite_null": 0,
        "base_size": nb,
        "held_out_pool": len(old) - nb,
        "new_size": len(new),
        "B": int(B),
    }
    if len(old) < min_base:
        _warn("movement_skipped", f"{len(old)} old id(s), below min_base {min_base}")
        return out
    if len(new) == 0 or nb == 0 or len(old) - nb < len(new):
        _warn(
            "movement_skipped",
            f"{len(new)} new id(s), base {nb}, held-out pool {len(old) - nb}: the pool must hold the new set",
        )
        return out
    real, null = [], []
    for _ in range(int(B)):
        perm = rng.permutation(len(old))
        base, held = old[perm[:nb]], old[perm[nb : nb + len(new)]]
        s0 = summarise(base)
        real.append(float(distance(s0, summarise(np.concatenate([base, new])))))
        null.append(float(distance(s0, summarise(np.concatenate([base, held])))))
    r, n0 = np.array(real), np.array(null)
    rf, nf = r[np.isfinite(r)], n0[np.isfinite(n0)]
    out.update(
        delta_real=real,
        delta_null=null,
        nonfinite_real=int(len(r) - len(rf)),
        nonfinite_null=int(len(n0) - len(nf)),
    )
    if len(rf) == 0 or len(nf) < 2:
        _warn("movement_degenerate", f"{len(rf)} finite real and {len(nf)} finite null draw(s) of {B}")
        return out
    sd = float(np.std(nf, ddof=1))
    out.update(mean_real=float(rf.mean()), mean_null=float(nf.mean()), sd_null=sd)
    if not sd > _SD_RTOL * max(1.0, abs(out["mean_null"])):
        _warn(
            "movement_degenerate", f"old text never moves the summary (null sd {sd:.3g} is zero up to noise)"
        )
        return out
    out["z"] = (out["mean_real"] - out["mean_null"]) / sd
    return out


def movement_score(
    old_ids: np.ndarray,
    new_ids: np.ndarray,
    summarise: Callable[[np.ndarray], Any],
    distance: Callable[[Any, Any], float],
    *,
    rng: np.random.Generator,
    B: int = MOVEMENT_DRAWS,
    frac: float = MOVEMENT_FRAC,
    min_base: int = 0,
) -> float:
    """``z = (mean delta_real - mean delta_null) / sd(delta_null)``; NaN (with a warning) when skipped.

    ``z`` is not N(0, 1) and 1.645 is a reporting threshold, not a 5 % test; z over events with
    overlapping old windows is serially correlated; decide on the random-text null p-value, never on
    ``z > 1.645`` alone (module docstring, calibration notes).
    """
    return float(
        movement_details(old_ids, new_ids, summarise, distance, rng=rng, B=B, frac=frac, min_base=min_base)[
            "z"
        ]
    )
