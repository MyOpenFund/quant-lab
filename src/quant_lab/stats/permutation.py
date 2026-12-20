"""Permutation tests of one regression coefficient in the presence of nuisance regressors.

``freedman_lane(y, X, col, groups, n=500, rng, *, direction="positive")`` (Freedman and Lane 1983,
"A nonstochastic interpretation of reported significance levels", J. Business & Economic Statistics 1(4);
Anderson and Robinson 2001, "Permutation tests for linear models", Aust. N. Z. J. Statistics 43(1)):

1. fit the reduced model ``y ~ X without col``: fitted values ``f`` and residuals ``e``;
2. for each draw, permute ``e`` (within each group of ``groups``; ``None`` = one group of all rows) and
   refit the full model to ``y* = f + e_perm``; keep the coefficient of ``col``.

The statistic is the OLS coefficient of ``col`` (the observed one is the full-model coefficient). The
one-sided p is ``(1 + #{null >= observed}) / (1 + n)`` for ``direction="positive"`` and
``(1 + #{null <= observed}) / (1 + n)`` for ``"negative"`` (Phipson and Smyth 2010), with
``mc_se = sqrt(p (1 - p) / n)``. Permuting within groups (e.g. within periods of a panel) keeps the
between-group structure of the nuisance part; residuals of a singleton group never move. When ``col`` is
constant within every group (a group-level regressor), the within-group null is near-degenerate (the
naive one exactly so): both functions emit a ``QuantLabWarning`` ``[col_constant_within_groups]``; permute
across groups (``groups=None`` or coarser groups) for such a regressor.

``naive_permutation(...)`` takes the same arguments and permutes the column ``col`` itself (within
groups), refitting the full model each draw. It ignores the correlation between ``col`` and the nuisance
regressors and is oversized when they are correlated; it exists only as an explicit comparison option.

Design rules (both functions):

- ``X`` is 2-D with the tested column at index ``col`` (of the ``X`` passed). If no column of ``X`` is
  constant, an intercept column is added (``intercept_added`` on the result); ``col`` still refers to the
  caller's ``X``.
- Rows with NaN in ``y``, ``X`` or ``groups`` are dropped (``dropped`` counts them).
- ``rng`` is a ``numpy.random.Generator`` or an integer seed; ``None`` is refused (``[invalid_parameter]``):
  a permutation p must be reproducible.
- Refusals: ``[length_mismatch]``, ``[invalid_shape]``, ``[non_finite]``, ``[invalid_parameter]`` (bad
  ``col``, ``n``, ``direction``), ``[too_few_observations]`` (no more rows than columns), and
  ``[singular_design]`` when the full model or the reduced model is rank-deficient (the coefficient of
  ``col`` would not be identified, or the reduced residuals not unique).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_lab.errors import QuantLabError, QuantLabWarning
from quant_lab.stats._common import as_vector, check_direction, check_int, json_safe, mc_se, monte_carlo_p

__all__ = ["PermResult", "freedman_lane", "naive_permutation"]

_CHUNK = 4_000_000  # elements of the (draws x rows) permutation matrix built at once


@dataclass(frozen=True, eq=False)
class PermResult:
    """Observed coefficient, the ``n_draws`` permuted coefficients and the one-sided p; ``n_obs`` is the
    number of rows used.
    ``to_dict()`` is JSON-safe (NaN -> None); the null draws are not included."""

    observed: float
    null: np.ndarray
    p_one_sided: float
    direction: str
    method: str
    n_obs: int
    dropped: int
    intercept_added: bool

    @property
    def n_draws(self) -> int:
        return int(self.null.size)

    @property
    def mc_se(self) -> float:
        return mc_se(self.p_one_sided, self.n_draws)

    def to_dict(self) -> dict:
        return json_safe(
            {
                "observed": self.observed,
                "p_one_sided": self.p_one_sided,
                "mc_se": self.mc_se,
                "direction": self.direction,
                "method": self.method,
                "n_draws": self.n_draws,
                "n_obs": self.n_obs,
                "dropped": self.dropped,
                "intercept_added": self.intercept_added,
            }
        )


def _prepare(y, X, col, groups, n, rng, direction):
    yv = as_vector(y, "y")
    try:
        Xm = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as exc:
        raise QuantLabError("invalid_input", f"X is not numeric: {exc}") from None
    if Xm.ndim != 2:
        raise QuantLabError("invalid_shape", f"X must be 2-D, got shape {Xm.shape}")
    if np.isinf(Xm).any():
        raise QuantLabError("non_finite", "X contains an infinite value")
    if Xm.shape[0] != yv.size:
        raise QuantLabError("length_mismatch", f"X has {Xm.shape[0]} rows, y has {yv.size}")
    if isinstance(col, bool) or not isinstance(col, int | np.integer) or not 0 <= col < Xm.shape[1]:
        raise QuantLabError(
            "invalid_parameter", f"col must index a column of X (0..{Xm.shape[1] - 1}), got {col!r}"
        )
    n = check_int(n, "n", minimum=1)
    direction = check_direction(direction)
    if rng is None:
        raise QuantLabError("invalid_parameter", "rng is required (a numpy Generator or an integer seed)")
    gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    if groups is None:
        codes = np.zeros(yv.size, dtype=np.int64)
        gmissing = np.zeros(yv.size, dtype=bool)
    else:
        g = np.asarray(groups)
        if g.ndim != 1 or g.size != yv.size:
            raise QuantLabError("length_mismatch", f"groups has shape {g.shape}, y has {yv.size} rows")
        codes, _ = pd.factorize(pd.Series(g), use_na_sentinel=True)
        gmissing = codes < 0
    keep = ~(np.isnan(yv) | np.isnan(Xm).any(axis=1) | gmissing)
    yv, Xm, codes = yv[keep], Xm[keep], codes[keep]
    col = int(col)
    intercept_added = not any(np.ptp(Xm[:, j]) == 0 for j in range(Xm.shape[1])) if Xm.shape[0] else True
    if intercept_added:
        Xm = np.column_stack([Xm, np.ones(Xm.shape[0])])
    rows, k = Xm.shape
    if rows <= k:
        raise QuantLabError("too_few_observations", f"{rows} complete rows for {k} columns")
    if np.linalg.matrix_rank(Xm) < k:
        raise QuantLabError("singular_design", "the full model is rank-deficient: col is not identified")
    if groups is not None and _constant_within_groups(Xm[:, col], codes):
        warnings.warn(
            QuantLabWarning(
                "[col_constant_within_groups] the tested column is constant within every group: "
                "the within-group permutation null is near-degenerate"
            ),
            stacklevel=3,
        )
    Z = np.delete(Xm, col, axis=1)
    if np.linalg.matrix_rank(Z) < Z.shape[1]:
        raise QuantLabError("singular_design", "the reduced model (X without col) is rank-deficient")
    return yv, Xm, Z, col, codes, n, gen, direction, int((~keep).sum()), intercept_added


def _constant_within_groups(x: np.ndarray, codes: np.ndarray) -> bool:
    if x.size == 0:
        return False
    lo = np.full(codes.max() + 1, np.inf)
    hi = np.full(codes.max() + 1, -np.inf)
    np.minimum.at(lo, codes, x)
    np.maximum.at(hi, codes, x)
    present = np.isfinite(lo)
    return bool(np.all(hi[present] - lo[present] <= 1e-12 * max(1.0, float(np.abs(x).max()))))


def _permutations(codes: np.ndarray, n_draws: int, gen: np.random.Generator):
    """Yield blocks of permutation index rows, each permuting positions only within their group."""
    rows = codes.size
    base = np.argsort(codes, kind="stable")
    sorted_codes = codes[base].astype(float)
    block = max(1, _CHUNK // max(rows, 1))
    done = 0
    while done < n_draws:
        b = min(block, n_draws - done)
        keys = sorted_codes[None, :] + gen.random((b, rows))  # group first, then a random order
        within = np.argsort(keys, axis=1, kind="stable")
        perm = np.empty((b, rows), dtype=np.int64)
        perm[:, base] = base[within]
        yield perm
        done += b


def freedman_lane(
    y, X, col: int, groups, n: int = 500, rng=None, *, direction: str = "positive"
) -> PermResult:
    yv, Xm, Z, col, codes, n, gen, direction, dropped, added = _prepare(y, X, col, groups, n, rng, direction)
    # coefficient of col = c @ y, with c the col-th row of (X'X)^-1 X'
    c = np.linalg.pinv(Xm)[col]
    gamma = np.linalg.lstsq(Z, yv, rcond=None)[0]
    e = yv - Z @ gamma
    observed = float(c @ yv)
    # c @ (Z gamma) == 0 (the reduced fit has no col component), so each draw's coefficient is c @ e_perm
    null = np.concatenate([e[perm] @ c for perm in _permutations(codes, n, gen)])
    p, _, _ = monte_carlo_p(null, observed, direction)
    return PermResult(observed, null, p, direction, "freedman_lane", int(yv.size), dropped, added)


def naive_permutation(
    y, X, col: int, groups, n: int = 500, rng=None, *, direction: str = "positive"
) -> PermResult:
    yv, Xm, Z, col, codes, n, gen, direction, dropped, added = _prepare(y, X, col, groups, n, rng, direction)
    x = Xm[:, col]
    proj = np.linalg.pinv(Z)  # (Z'Z)^-1 Z'
    e = yv - Z @ (proj @ yv)
    observed = float(np.linalg.pinv(Xm)[col] @ yv)
    out = []
    for perm in _permutations(codes, n, gen):
        xp = x[perm]
        r = xp - (xp @ proj.T) @ Z.T  # residual of each permuted column on the nuisance (Frisch-Waugh-Lovell)
        out.append((r @ e) / np.einsum("ij,ij->i", r, xp))
    null = np.concatenate(out)
    p, _, _ = monte_carlo_p(null, observed, direction)
    return PermResult(observed, null, p, direction, "naive", int(yv.size), dropped, added)
