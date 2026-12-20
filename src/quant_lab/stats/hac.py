"""OLS with Newey-West (HAC) standard errors, and the Newey-West t of a mean.

References: Newey and West (1987), "A simple, positive semi-definite, heteroskedasticity and autocorrelation
consistent covariance matrix", Econometrica 55(3); Newey and West (1994), "Automatic lag selection in
covariance matrix estimation", Review of Economic Studies 61(4).

``ols_hac(y, X, lags=None, small_sample=False)``

- ``X`` is used as given: add a column of ones yourself for an intercept. A 1-D ``X`` is one regressor.
- Covariance: ``(X'X)^-1 S (X'X)^-1`` with ``S = sum_t u_t u_t' + sum_{j=1..L} w_j (G_j + G_j')``,
  ``u_t = x_t e_t``, ``G_j = sum_t u_t u_{t-j}'`` and Bartlett weights ``w_j = 1 - j / (L + 1)``.
- Default lags: ``floor(4 * (n / 100) ** (2 / 9))`` (the Newey-West 1994 rule of thumb), ``n`` after
  dropping missing rows.
- ``small_sample=False`` (default) applies no correction; ``True`` multiplies the covariance by
  ``n / (n - k)``. Either way the result equals statsmodels ``OLS(y, X).fit(cov_type="HAC",
  cov_kwds={"maxlags": L, "use_correction": small_sample})``.
- p-values are two-sided from the standard normal (asymptotic), as statsmodels does for HAC by default.
- Rows with NaN in ``y`` or ``X`` are dropped (``dropped`` counts them). Refusals: ``[length_mismatch]``,
  ``[too_few_observations]`` (``n <= k``), ``[singular_design]`` (rank-deficient ``X``), ``[invalid_lags]``
  (negative, or ``lags >= n``).

``newey_west_mean(s, lags=6)`` returns ``(mean, t)`` with ``t = mean / sqrt(LRV / n)`` where
``LRV = g_0 + 2 sum_{j=1..L} (1 - j / (L + 1)) g_j`` and ``g_j = (1/n) sum_t d_t d_{t-j}``,
``d = s - mean`` (the ddof=0 autocovariances), so ``lags=0`` gives ``mean / (std(ddof=0) / sqrt(n))``.
It equals statsmodels' HAC t of a regression on a constant (no correction). Lags above ``n - 1`` add
nothing and are capped (``lags`` on the result is the lag used). NaN values are dropped. The returned
``MeanT`` unpacks as ``(mean, t)`` and also carries ``n``, ``dropped``, ``lags`` and ``reason``:
``too_few_observations`` (``n < 2``; ``t`` NaN, ``mean`` NaN when ``n == 0``) or ``zero_variance``
(a constant series; ``t`` NaN). It never raises on a degenerate series.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats as sps

from quant_lab.errors import QuantLabError
from quant_lab.stats._common import as_vector, check_lags

__all__ = ["MeanT", "OLSResult", "default_lags", "newey_west_mean", "ols_hac"]


def default_lags(n: int) -> int:
    """Newey-West (1994) rule of thumb: ``floor(4 * (n / 100) ** (2 / 9))``."""
    return math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))


@dataclass(frozen=True)
class OLSResult:
    """Coefficients, HAC standard errors, t and two-sided normal p, one entry per column of ``X``."""

    params: np.ndarray
    bse: np.ndarray
    t: np.ndarray
    p: np.ndarray
    n: int
    lags: int
    small_sample: bool
    dropped: int = 0


def _bartlett_long_run(u: np.ndarray, lags: int) -> np.ndarray:
    """``sum_t u_t u_t' + sum_j w_j (G_j + G_j')`` for the rows ``u_t`` of ``u``."""
    S = u.T @ u
    for j in range(1, lags + 1):
        G = u[j:].T @ u[:-j]
        S += (1.0 - j / (lags + 1.0)) * (G + G.T)
    return S


def ols_hac(y, X, lags: int | None = None, *, small_sample: bool = False) -> OLSResult:
    yv = as_vector(y, "y")
    Xm = np.asarray(X, dtype=float)
    if Xm.ndim == 1:
        Xm = Xm[:, None]
    if Xm.ndim != 2:
        raise QuantLabError("invalid_shape", f"X must be 1-D or 2-D, got shape {Xm.shape}")
    if np.isinf(Xm).any():
        raise QuantLabError("non_finite", "X contains an infinite value")
    if Xm.shape[0] != yv.shape[0]:
        raise QuantLabError("length_mismatch", f"X has {Xm.shape[0]} rows, y has {yv.shape[0]}")
    keep = ~(np.isnan(yv) | np.isnan(Xm).any(axis=1))
    yv, Xm = yv[keep], Xm[keep]
    n, k = Xm.shape
    if n <= k:
        raise QuantLabError("too_few_observations", f"{n} complete rows for {k} regressors")
    if np.linalg.matrix_rank(Xm) < k:
        raise QuantLabError("singular_design", "the columns of X are linearly dependent")
    L = default_lags(n) if lags is None else check_lags(lags)
    if L >= n:
        raise QuantLabError("invalid_lags", f"lags={L} must be below the number of rows {n}")
    XtX_inv = np.linalg.inv(Xm.T @ Xm)
    params = XtX_inv @ Xm.T @ yv
    u = Xm * (yv - Xm @ params)[:, None]
    cov = XtX_inv @ _bartlett_long_run(u, L) @ XtX_inv
    if small_sample:
        cov *= n / (n - k)
    bse = np.sqrt(np.diag(cov))
    t = params / bse
    p = 2.0 * sps.norm.sf(np.abs(t))
    return OLSResult(params, bse, t, p, n, L, bool(small_sample), int((~keep).sum()))


class MeanT(tuple):
    """``(mean, t)`` that also carries ``n``, ``dropped``, ``lags`` and ``reason`` as attributes."""

    n: int
    dropped: int
    lags: int
    reason: str | None

    def __new__(cls, mean: float, t: float, *, n: int, dropped: int, lags: int, reason: str | None):
        obj = super().__new__(cls, (mean, t))
        obj.n, obj.dropped, obj.lags, obj.reason = n, dropped, lags, reason
        return obj

    @property
    def mean(self) -> float:
        return self[0]

    @property
    def t(self) -> float:
        return self[1]

    def __reduce__(self):
        return (_mean_t, (self[0], self[1], self.n, self.dropped, self.lags, self.reason))


def _mean_t(mean, t, n, dropped, lags, reason) -> MeanT:
    return MeanT(mean, t, n=n, dropped=dropped, lags=lags, reason=reason)


def newey_west_mean(s, lags: int = 6) -> MeanT:
    v = as_vector(s, "s")
    L = check_lags(lags)
    ok = ~np.isnan(v)
    v = v[ok]
    n, dropped = int(v.size), int((~ok).sum())
    L = min(L, max(n - 1, 0))
    if n < 2:
        mean = float(v[0]) if n == 1 else math.nan
        return MeanT(mean, math.nan, n=n, dropped=dropped, lags=L, reason="too_few_observations")
    mean = float(v.mean())
    d = v - mean
    lrv = float(d @ d) / n
    for j in range(1, L + 1):
        lrv += 2.0 * (1.0 - j / (L + 1.0)) * float(d[j:] @ d[:-j]) / n
    if lrv <= 1e-24 * max(1.0, mean * mean):
        return MeanT(mean, math.nan, n=n, dropped=dropped, lags=L, reason="zero_variance")
    return MeanT(mean, mean / math.sqrt(lrv / n), n=n, dropped=dropped, lags=L, reason=None)
