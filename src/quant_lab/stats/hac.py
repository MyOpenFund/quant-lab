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
- p-values are two-sided; ``p_dist="normal"`` (default) uses the standard normal as statsmodels does for HAC
  by default, ``p_dist="t"`` Student's t with ``n - k`` degrees of freedom.
- Rows with NaN in ``y`` or ``X`` are dropped (``dropped`` counts them). Refusals: ``[length_mismatch]``,
  ``[too_few_observations]`` (``n <= k``), ``[singular_design]`` (rank-deficient ``X``), ``[invalid_lags]``
  (negative, or ``lags >= n``).

``newey_west_mean(s, lags=6, *, p_dist="t")`` returns ``(mean, t)`` with ``t = mean / sqrt(LRV / n)`` where
``LRV = g_0 + 2 sum_{j=1..L} (1 - j / (L + 1)) g_j`` and ``g_j = (1/n) sum_t d_t d_{t-j}``,
``d = s - mean`` (the ddof=0 autocovariances), so ``lags=0`` gives ``mean / (std(ddof=0) / sqrt(n))``.
It equals statsmodels' HAC t of a regression on a constant (no correction). Lags above ``n - 1`` add
nothing and are capped (``lags_used`` on the result). NaN values are dropped. The returned ``MeanT``
unpacks as ``(mean, t)`` and also carries ``p`` (two-sided), ``df``, ``p_dist``, ``n``, ``dropped``,
``lags_used``, ``analytic_p_oversized`` and ``reason``: ``too_few_observations`` (``n < 2``; ``t``/``p`` NaN,
``mean`` NaN when ``n == 0``) or ``zero_variance`` (a constant series; ``t``/``p`` NaN). It never raises on a
degenerate series.

**Size of the analytic p.** ``p_dist="t"`` (default) uses Student's t with ``n - 1`` degrees of freedom;
``"normal"`` the standard normal. Either way, with lags 6 the analytic test is 2-4x oversized below about 60
observations. Simulated true size of a nominal 5 % two-sided test, iid series, lags 6, 100,000 draws:

| periods | normal p | t(n - 1) p |
|---|---|---|
| 12 | 23.9 % | 19.6 % |
| 24 | 14.4 % | |
| 36 | 11.2 % | |
| 60 | 8.9 % | |
| 120 | 6.9 % | |

(worse under positive autocorrelation, e.g. AR(1) 0.3). ``analytic_p_oversized`` is True when fewer than 60
observations are used. The analytic p is therefore one leg of a decision rule whose guard is the
random-text or permutation null, never a verdict on its own.

``ols_hac`` takes the same ``p_dist`` with default ``"normal"`` (statsmodels-equal); ``"t"`` uses ``n - k``
degrees of freedom.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from quant_lab.errors import QuantLabError
from quant_lab.stats._common import (
    OVERSIZED_BELOW_PERIODS,
    as_vector,
    check_lags,
    check_p_dist,
    json_safe,
    two_sided_p,
)

__all__ = ["MeanT", "OLSResult", "default_lags", "newey_west_mean", "ols_hac"]


def default_lags(n: int) -> int:
    """Newey-West (1994) rule of thumb: ``floor(4 * (n / 100) ** (2 / 9))``."""
    return math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))


@dataclass(frozen=True)
class OLSResult:
    """Coefficients, HAC standard errors, t and two-sided p, one entry per column of ``X``.

    Arrays are compared element-wise by ``==`` (NaN never equal); ``to_dict()`` is JSON-safe (NaN -> None).
    """

    params: np.ndarray
    bse: np.ndarray
    t: np.ndarray
    p: np.ndarray
    n: int
    lags: int
    small_sample: bool
    dropped: int = 0
    p_dist: str = "normal"

    @property
    def lags_used(self) -> int:
        return self.lags

    def __eq__(self, other) -> bool:
        if not isinstance(other, OLSResult):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    __hash__ = None

    def to_dict(self) -> dict:
        return json_safe(
            {
                "params": self.params,
                "bse": self.bse,
                "t": self.t,
                "p": self.p,
                "n": self.n,
                "lags_used": self.lags,
                "small_sample": self.small_sample,
                "dropped": self.dropped,
                "p_dist": self.p_dist,
            }
        )


def _bartlett_long_run(u: np.ndarray, lags: int) -> np.ndarray:
    """``sum_t u_t u_t' + sum_j w_j (G_j + G_j')`` for the rows ``u_t`` of ``u``."""
    S = u.T @ u
    for j in range(1, lags + 1):
        G = u[j:].T @ u[:-j]
        S += (1.0 - j / (lags + 1.0)) * (G + G.T)
    return S


def ols_hac(
    y, X, lags: int | None = None, *, small_sample: bool = False, p_dist: str = "normal"
) -> OLSResult:
    yv = as_vector(y, "y")
    p_dist = check_p_dist(p_dist)
    try:
        Xm = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as exc:
        raise QuantLabError("invalid_input", f"X is not numeric: {exc}") from None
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
    p = two_sided_p(t, p_dist, n - k)
    return OLSResult(params, bse, t, p, n, L, bool(small_sample), int((~keep).sum()), p_dist)


class MeanT(tuple):
    """``(mean, t)`` that also carries ``p``, ``df``, ``p_dist``, ``n``, ``dropped``, ``lags_used``,
    ``analytic_p_oversized`` and ``reason`` as attributes. ``to_dict()`` is JSON-safe (NaN -> None)."""

    _FIELDS = ("p", "df", "p_dist", "n", "dropped", "lags_used", "reason")

    def __new__(
        cls,
        mean: float,
        t: float,
        *,
        p: float,
        df: int,
        p_dist: str,
        n: int,
        dropped: int,
        lags_used: int,
        reason: str | None,
    ):
        obj = super().__new__(cls, (mean, t))
        obj.p, obj.df, obj.p_dist, obj.n = p, df, p_dist, n
        obj.dropped, obj.lags_used, obj.reason = dropped, lags_used, reason
        return obj

    @property
    def mean(self) -> float:
        return self[0]

    @property
    def t(self) -> float:
        return self[1]

    @property
    def lags(self) -> int:
        return self.lags_used

    @property
    def analytic_p_oversized(self) -> bool:
        return self.n < OVERSIZED_BELOW_PERIODS

    def to_dict(self) -> dict:
        return json_safe(
            {
                "mean": self[0],
                "t": self[1],
                **{f: getattr(self, f) for f in self._FIELDS},
                "analytic_p_oversized": self.analytic_p_oversized,
            }
        )

    def __reduce__(self):
        return (_mean_t, (self[0], self[1], *(getattr(self, f) for f in self._FIELDS)))


def _mean_t(mean, t, p, df, p_dist, n, dropped, lags_used, reason) -> MeanT:
    return MeanT(mean, t, p=p, df=df, p_dist=p_dist, n=n, dropped=dropped, lags_used=lags_used, reason=reason)


def newey_west_mean(s, lags: int = 6, *, p_dist: str = "t") -> MeanT:
    v = as_vector(s, "s")
    L = check_lags(lags)
    p_dist = check_p_dist(p_dist)
    ok = ~np.isnan(v)
    v = v[ok]
    n, dropped = int(v.size), int((~ok).sum())
    L = min(L, max(n - 1, 0))
    df = n - 1 if p_dist == "t" else None

    def out(mean: float, t: float, reason: str | None) -> MeanT:
        p = math.nan if math.isnan(t) else float(two_sided_p(t, p_dist, n - 1))
        return MeanT(mean, t, p=p, df=df, p_dist=p_dist, n=n, dropped=dropped, lags_used=L, reason=reason)

    if n < 2:
        return out(float(v[0]) if n == 1 else math.nan, math.nan, "too_few_observations")
    mean = float(v.mean())
    d = v - mean
    lrv = float(d @ d) / n
    for j in range(1, L + 1):
        lrv += 2.0 * (1.0 - j / (L + 1.0)) * float(d[j:] @ d[:-j]) / n
    if lrv <= 1e-24 * max(1.0, mean * mean):
        return out(mean, math.nan, "zero_variance")
    return out(mean, mean / math.sqrt(lrv / n), None)
