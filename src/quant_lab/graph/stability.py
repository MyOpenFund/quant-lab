"""Measured bootstrap stability of a selection or a per-row score, and the audit-only floor.

Definition (the same resampling scheme as ``compare_rules``, so the two numbers read alike). Over ``B``
subsamples of ``m = round(frac * n)`` rows drawn without replacement (sorted), ``fn`` is applied to the
subsample and its output is mapped back to original row numbers, then compared with ``fn`` on the full
set restricted to the subsample's rows:

* ``fn`` returns a ``set`` (or ``frozenset``) of row positions **in its input**: the score of a draw is
  the Jaccard index between the subsample's selection (mapped to original rows) and the full selection
  restricted to the rows drawn. Two empty sets give NaN (no selection is no evidence of stability);
* ``fn`` returns a 1-D numeric ``numpy.ndarray`` with one score per input row: the score of a draw is
  the Spearman rank correlation between the subsample's scores and the full scores of the same rows.
  A constant array on either side gives NaN (Spearman is undefined).

The value is the mean over the draws that are not NaN (NaN when all are); ``bootstrap_stability_details``
also returns the per-draw scores and the number of NaN draws. The question asked is "would the selection
have been the same had these rows been missing?", i.e. stability under resampling of the input. A rule
that decides each row on its own (a fixed threshold on a per-row score) scores exactly 1. A fixed-size
rule on a fixed score (the top k rows) scores about ``frac``: each selected row a draw loses is replaced
by another, so a draw that loses j of k rows scores (k - j) / k. A rule that depends on the sample as a whole (a principal
axis, a spectral embedding, a threshold quantile) moves with the sample, and that movement is what the
score measures.

A measure whose measured stability is below ``AUDIT_ONLY_FLOOR`` (0.5) is audit-only: it may be read, never
registered or used as a time series. ``is_audit_only`` applies the floor and treats NaN (not measurable) as
audit-only.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from quant_lab.errors import QuantLabError

__all__ = ["AUDIT_ONLY_FLOOR", "bootstrap_stability", "bootstrap_stability_details", "is_audit_only"]

# parameters register: a measured stability below this floor makes a measure audit-only
AUDIT_ONLY_FLOOR = 0.5


def is_audit_only(stability: float) -> bool:
    """Whether a measured stability falls below ``AUDIT_ONLY_FLOOR``; NaN (unmeasured) counts as below."""
    return bool(math.isnan(stability) or stability < AUDIT_ONLY_FLOOR)


def _check_vectors(vectors: Any) -> np.ndarray:
    try:
        V = np.asarray(vectors, dtype=float)
    except (TypeError, ValueError) as exc:
        raise QuantLabError("bad_vector", f"vectors are not numeric: {exc}") from None
    if V.ndim != 2 or V.shape[0] < 2 or V.shape[1] == 0:
        raise QuantLabError(
            "bad_vector", f"vectors must be a 2-D array with at least 2 rows, got shape {V.shape}"
        )
    if not np.isfinite(V).all():
        raise QuantLabError("bad_vector", "vectors contain NaN or infinite values")
    return V


def _output(out: Any, m: int) -> tuple[str, Any]:
    """('set', frozenset of positions) or ('array', float scores), checked against ``m`` input rows."""
    if isinstance(out, (set, frozenset)):
        items = []
        for i in out:
            if isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < m:
                raise QuantLabError(
                    "bad_stability_output", f"a set must hold row positions in [0, {m}), got {i!r}"
                )
            items.append(int(i))
        return "set", frozenset(items)
    if isinstance(out, np.ndarray):
        if out.dtype.kind not in "biuf" or out.shape != (m,):
            raise QuantLabError(
                "bad_stability_output",
                f"an array must hold one numeric score per input row (shape ({m},)), got {out.dtype} {out.shape}",
            )
        scores = out.astype(float)
        if not np.isfinite(scores).all():
            raise QuantLabError("bad_stability_output", "scores contain NaN or infinite values")
        return "array", scores
    raise QuantLabError(
        "bad_stability_output",
        f"fn must return a set of row positions or a numpy array, got {type(out).__name__}",
    )


def _jaccard(a: frozenset, b: frozenset) -> float:
    union = a | b
    return math.nan if not union else len(a & b) / len(union)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return math.nan
    return float(spearmanr(a, b).statistic)


def bootstrap_stability_details(
    fn: Callable[[np.ndarray], np.ndarray | set],
    vectors: Any,
    *,
    rng: np.random.Generator,
    B: int = 20,
    frac: float = 0.8,
) -> dict[str, Any]:
    """The measured stability with its draws: ``{"value", "kind", "scores", "draws", "nan_draws", "m"}``.

    ``kind`` is ``"set"`` (Jaccard) or ``"array"`` (Spearman); ``scores`` holds one value per draw (NaN
    allowed); ``value`` is their mean ignoring NaN (NaN when every draw is NaN); ``m`` is the subsample
    size. See the module docstring for the definition.

    Refused with ``[bad_stability]`` (``B`` not an int >= 1, ``frac`` outside (0, 1], ``rng`` not a
    ``numpy.random.Generator``, or a subsample of fewer than 2 rows), ``[bad_vector]`` (not a finite 2-D
    numeric array of at least 2 rows) and ``[bad_stability_output]`` (an output that is neither a set of
    row positions in range nor a finite numeric array of one score per row, or whose kind changes
    between calls). Errors raised by ``fn`` propagate unchanged.
    """
    if isinstance(B, bool) or not isinstance(B, (int, np.integer)) or B < 1:
        raise QuantLabError("bad_stability", f"B must be an int >= 1, got {B!r}")
    if isinstance(frac, bool) or not isinstance(frac, (int, float)) or not 0 < frac <= 1:
        raise QuantLabError("bad_stability", f"frac must lie in (0, 1], got {frac!r}")
    if not isinstance(rng, np.random.Generator):
        raise QuantLabError("bad_stability", "rng must be a numpy.random.Generator")
    V = _check_vectors(vectors)
    n = len(V)
    m = round(frac * n)
    if m < 2:
        raise QuantLabError(
            "bad_stability", f"a subsample of round({frac} * {n}) = {m} rows is too small (need 2)"
        )

    kind, full = _output(fn(V), n)
    scores: list[float] = []
    for _ in range(int(B)):
        idx = np.sort(rng.choice(n, size=m, replace=False))
        sub_kind, sub = _output(fn(V[idx]), m)
        if sub_kind != kind:
            raise QuantLabError(
                "bad_stability_output", f"fn returned a {kind} on the full set and a {sub_kind} here"
            )
        if kind == "set":
            kept = frozenset(idx.tolist())
            scores.append(_jaccard(frozenset(int(idx[i]) for i in sub), full & kept))
        else:
            scores.append(_spearman(sub, full[idx]))
    finite = [s for s in scores if not math.isnan(s)]
    return {
        "value": float(np.mean(finite)) if finite else math.nan,
        "kind": kind,
        "scores": scores,
        "draws": len(scores),
        "nan_draws": len(scores) - len(finite),
        "m": m,
    }


def bootstrap_stability(
    fn: Callable[[np.ndarray], np.ndarray | set],
    vectors: Any,
    *,
    rng: np.random.Generator,
    B: int = 20,
    frac: float = 0.8,
) -> float:
    """Mean Jaccard (sets of row positions) or mean Spearman (per-row score arrays) of ``fn`` under
    resampling of the rows of ``vectors``; NaN draws are ignored (see ``bootstrap_stability_details``
    for their count, and the module docstring for the definition)."""
    return bootstrap_stability_details(fn, vectors, rng=rng, B=B, frac=frac)["value"]
