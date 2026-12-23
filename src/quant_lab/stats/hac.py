"""Long-run variance (HAC) inference: OLS with HAC standard errors, and the HAC t of a mean.

**Default: EWC** (Lazarus, Lewis, Stock and Watson 2018, "HAR Inference: Recommendations for Practice",
Journal of Business & Economic Statistics 36(4); Müller 2004). The long-run variance of ``z_t`` is
``Omega = (1/nu) sum_{j=1..nu} L_j L_j'`` with ``L_j = sqrt(2/T) sum_{t=1..T} z_t cos(pi j (t - 1/2) / T)``
(the Type II discrete cosine transform, their eq. (10)), ``nu = max(1, floor(0.4 T^(2/3)))`` cosine terms
(eq. (4); footnote 3: rounded down), and the t-ratio is referred to Student's t with ``nu`` degrees of freedom
(fixed-b exact). ``z_t = y_t - mean`` for a mean, ``z_t = x_t e_t`` for OLS. For m restrictions the paper's
eq. (14) gives ``F* = (nu - m + 1) / nu * W / m ~ F(m, nu - m + 1)``; no multi-restriction test uses it yet.

``lrv`` selects the estimator everywhere: ``"ewc"`` (default), ``"nw"`` (Newey-West with ``S = ceil(1.3
T^(1/2))``, the paper's eq. (3), and fixed-b p-values from ``quant_lab.stats.fixed_b``), ``"nw_legacy"``
(legacy: Newey-West with a fixed or rule-of-thumb lag and a normal or t(n - k) p, oversized on short
series; kept for reproducing earlier results). ``lags`` is accepted only with ``"nw_legacy"``.

``hac_mean(s, *, lrv="ewc", lags=None, p_dist="t")`` returns a ``MeanT``; ``newey_west_mean(s, lags=6)`` is
``hac_mean(s, lrv="nw_legacy", lags=lags)``.

Legacy (``lrv="nw_legacy"``), the original estimator.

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
    check_int,
    check_lags,
    check_lrv,
    check_p_dist,
    json_safe,
    two_sided_p,
)

__all__ = [
    "MeanT",
    "OLSResult",
    "default_lags",
    "ewc_lrv",
    "ewc_nu",
    "hac_mean",
    "newey_west_mean",
    "nw_truncation",
    "ols_hac",
]


def ewc_nu(T: int) -> int:
    """LLSW (2018) eq. (4): ``max(1, floor(0.4 T^(2/3)))`` cosine terms (the 1e-9 guards 0.4 * 1000^(2/3))."""
    T = check_int(T, "T", minimum=0)
    return max(1, math.floor(0.4 * T ** (2.0 / 3.0) + 1e-9))


def nw_truncation(T: int) -> int:
    """LLSW (2018) eq. (3): ``S = ceil(1.3 T^(1/2))``, capped at ``T - 1`` (and at least 0)."""
    T = check_int(T, "T", minimum=0)
    return max(0, min(math.ceil(1.3 * math.sqrt(T) - 1e-9), T - 1))


def ewc_lrv(z, nu: int):
    """EWC long-run variance of the rows of ``z`` (T x k, or a 1-D series): a k x k matrix, or a float.

    No demeaning is done here: pass ``y - mean`` or ``x * e``."""
    zz = np.asarray(z, dtype=float)
    one_d = zz.ndim == 1
    if one_d:
        zz = zz[:, None]
    if zz.ndim != 2:
        raise QuantLabError("invalid_shape", f"z must be 1-D or 2-D, got shape {zz.shape}")
    T = zz.shape[0]
    nu = check_int(nu, "nu", minimum=1)
    if nu > T - 1:
        raise QuantLabError(
            "invalid_parameter", f"nu = {nu} cosine terms need at least {nu + 1} rows, got {T}"
        )
    basis = math.sqrt(2.0 / T) * np.cos(np.pi * np.outer(np.arange(1, nu + 1), np.arange(T) + 0.5) / T)
    lam = basis @ zz
    out = lam.T @ lam / nu
    return float(out[0, 0]) if one_d else out


def _degenerate_coefficients(cov: np.ndarray, XtX_inv: np.ndarray, u: np.ndarray) -> np.ndarray:
    """True where the HAC variance is rounding noise against the lag-0 (White) variance: with few rows a
    time-symmetric score is orthogonal to every cosine, and the t would be astronomically large."""
    white = np.diag(XtX_inv @ (u.T @ u) @ XtX_inv)
    return np.diag(cov) <= 1e-20 * white


def _nan_where(mask: np.ndarray, *arrays: np.ndarray) -> list[np.ndarray]:
    out = []
    for a in arrays:
        a = np.array(a, dtype=float)
        a[mask] = math.nan
        out.append(a)
    return out


def _mean_degeneracy(d: np.ndarray, mean: float, lrv_value: float) -> str | None:
    """``zero_variance`` for a constant series (relative to its mean), ``degenerate_lrv`` when the long-run
    variance is rounding noise against the variance (a time-symmetric short series), else None."""
    var = float(d @ d) / d.size
    if var <= 1e-28 * mean * mean or not np.any(d):
        return "zero_variance"
    if lrv_value <= 1e-20 * var:
        return "degenerate_lrv"
    return None


def check_lrv_args(lrv: str, lags) -> str:
    lrv = check_lrv(lrv)
    if lags is not None and lrv != "nw_legacy":
        raise QuantLabError(
            "invalid_parameter",
            f"lags applies only to lrv='nw_legacy' (got lrv={lrv!r}); EWC chooses its cosine terms and NW its "
            "truncation from the sample size",
        )
    return lrv


def resolve_hac(lrv: str, lags, p_dist) -> tuple[str, int | None, str]:
    """``(lrv, lags, p_dist)`` for callers of ``hac_mean`` (Fama-MacBeth, sorts): ``lags`` and ``p_dist`` only
    with ``nw_legacy`` (defaults 6 and ``"t"``); EWC reports ``p_dist="t"``, NW ``"fixed_b"``."""
    lrv = check_lrv_args(lrv, lags)
    if lrv == "nw_legacy":
        return lrv, check_lags(6 if lags is None else lags), check_p_dist("t" if p_dist is None else p_dist)
    if p_dist is not None:
        raise QuantLabError("invalid_parameter", f"p_dist applies only to lrv='nw_legacy' (got lrv={lrv!r})")
    return lrv, None, "t" if lrv == "ewc" else "fixed_b"


def lags_reported(lrv: str, lags: int | None, n: int) -> int:
    """``lags_used`` of a mean over ``n`` periods: 0 for EWC, S for NW, the capped lag for ``nw_legacy``."""
    if lrv == "ewc":
        return 0
    if lrv == "nw":
        return nw_truncation(n)
    return min(lags, max(n - 1, 0))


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
    lrv: str = "nw_legacy"
    nu: int | None = None
    p_bound: bool | np.ndarray = False
    """Per coefficient for ``lrv="nw"`` (True where p was clipped at the fixed-b table's 0.001); False else."""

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
                "lrv": self.lrv,
                "nu": self.nu,
                "p_bound": self.p_bound,
            }
        )


def _bartlett_lrv_llsw(u: np.ndarray, S: int) -> np.ndarray:
    """LLSW (2018) eq. (6) times T: ``sum_t u_t u_t' + sum_{j=1..S-1} (1 - j/S) (G_j + G_j')``."""
    out = u.T @ u
    for j in range(1, S):
        G = u[j:].T @ u[:-j]
        out += (1.0 - j / S) * (G + G.T)
    return out


NW_MIN_OBSERVATIONS = 8
"""Below 8 rows S/T exceeds the fixed-b table (b > 0.5) or the fixed-b size is far off (9.6 % at T = 5 for a
nominal 5 %); the ``nw`` option then gives no p rather than a wrong one."""


def _fixed_b_p(t, S: int, n: int):
    """``(p, p_bound)``; ``p_bound`` means only "p clipped at the table's smallest level"."""
    from quant_lab.stats.fixed_b import nw_fixed_b_p

    return nw_fixed_b_p(t, S / n)


def _bartlett_long_run(u: np.ndarray, lags: int) -> np.ndarray:
    """``sum_t u_t u_t' + sum_j w_j (G_j + G_j')`` for the rows ``u_t`` of ``u``."""
    S = u.T @ u
    for j in range(1, lags + 1):
        G = u[j:].T @ u[:-j]
        S += (1.0 - j / (lags + 1.0)) * (G + G.T)
    return S


def ols_hac(
    y,
    X,
    lags: int | None = None,
    *,
    lrv: str = "ewc",
    small_sample: bool = False,
    p_dist: str | None = None,
) -> OLSResult:
    lrv = check_lrv_args(lrv, lags)
    if lrv != "nw_legacy" and (p_dist is not None or small_sample):
        raise QuantLabError(
            "invalid_parameter", f"p_dist and small_sample apply only to lrv='nw_legacy' (got lrv={lrv!r})"
        )
    yv = as_vector(y, "y")
    p_dist = check_p_dist("normal" if p_dist is None else p_dist)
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
    XtX_inv = np.linalg.inv(Xm.T @ Xm)
    params = XtX_inv @ Xm.T @ yv
    u = Xm * (yv - Xm @ params)[:, None]
    if lrv == "ewc":
        nu = ewc_nu(n)
        cov = n * XtX_inv @ ewc_lrv(u, nu) @ XtX_inv
        bad = _degenerate_coefficients(cov, XtX_inv, u)
        bse = np.sqrt(np.clip(np.diag(cov), 0.0, None))
        t = params / np.where(bad, 1.0, bse)
        p = two_sided_p(t, "t", nu)
        bse, t, p = _nan_where(bad, bse, t, p)
        return OLSResult(params, bse, t, p, n, 0, False, int((~keep).sum()), "t", "ewc", nu)
    if lrv == "nw":
        return _ols_nw_fixed_b(params, XtX_inv, u, n, int((~keep).sum()))
    L = default_lags(n) if lags is None else check_lags(lags)
    if L >= n:
        raise QuantLabError("invalid_lags", f"lags={L} must be below the number of rows {n}")
    cov = XtX_inv @ _bartlett_long_run(u, L) @ XtX_inv
    if small_sample:
        cov *= n / (n - k)
    bse = np.sqrt(np.diag(cov))
    t = params / bse
    p = two_sided_p(t, p_dist, n - k)
    return OLSResult(params, bse, t, p, n, L, bool(small_sample), int((~keep).sum()), p_dist, "nw_legacy")


def _ols_nw_fixed_b(params, XtX_inv, u, n, dropped) -> OLSResult:
    S = nw_truncation(n)
    cov = XtX_inv @ _bartlett_lrv_llsw(u, S) @ XtX_inv
    bad = _degenerate_coefficients(cov, XtX_inv, u)
    if n < NW_MIN_OBSERVATIONS:
        bad = np.ones_like(bad)
    bse = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    t = params / np.where(bad, 1.0, bse)
    if n >= NW_MIN_OBSERVATIONS:
        p, bound = _fixed_b_p(np.where(bad, 0.0, t), S, n)
    else:
        p, bound = np.full(t.shape, math.nan), np.zeros(t.shape, dtype=bool)
    bse, t, p = _nan_where(bad, bse, t, p)
    bound = np.asarray(bound, dtype=bool) & ~bad
    return OLSResult(params, bse, t, p, n, S, False, dropped, "fixed_b", "nw", None, bound)


class MeanT(tuple):
    """``(mean, t)`` that also carries ``p``, ``df``, ``p_dist``, ``n``, ``dropped``, ``lags_used``,
    ``analytic_p_oversized`` and ``reason`` as attributes. ``to_dict()`` is JSON-safe (NaN -> None)."""

    _FIELDS = ("p", "df", "p_dist", "n", "dropped", "lags_used", "reason", "lrv", "nu", "p_bound")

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
        lrv: str = "nw_legacy",
        nu: int | None = None,
        p_bound: bool = False,
    ):
        obj = super().__new__(cls, (mean, t))
        obj.p, obj.df, obj.p_dist, obj.n = p, df, p_dist, n
        obj.dropped, obj.lags_used, obj.reason = dropped, lags_used, reason
        obj.lrv, obj.nu, obj.p_bound = lrv, nu, p_bound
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
        """Only the legacy Newey-West t is oversized on short series; EWC and fixed-b NW are not."""
        return self.lrv == "nw_legacy" and self.n < OVERSIZED_BELOW_PERIODS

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


def _mean_t(
    mean, t, p, df, p_dist, n, dropped, lags_used, reason, lrv="nw_legacy", nu=None, p_bound=False
) -> MeanT:
    return MeanT(
        mean,
        t,
        p=p,
        df=df,
        p_dist=p_dist,
        n=n,
        dropped=dropped,
        lags_used=lags_used,
        reason=reason,
        lrv=lrv,
        nu=nu,
        p_bound=p_bound,
    )


def hac_mean(s, *, lrv: str = "ewc", lags: int | None = None, p_dist: str | None = None) -> MeanT:
    """The HAC t of the mean of ``s`` (NaN dropped first); see the module docstring for ``lrv``.

    ``reason``: ``too_few_observations``, ``zero_variance`` (a constant series) or, for ``ewc`` and ``nw``,
    ``degenerate_lrv`` (a short, time-symmetric series whose long-run variance is rounding noise)."""
    lrv = check_lrv_args(lrv, lags)
    if lrv == "nw_legacy":
        return newey_west_mean(s, 6 if lags is None else lags, p_dist="t" if p_dist is None else p_dist)
    if p_dist is not None:
        raise QuantLabError("invalid_parameter", f"p_dist applies only to lrv='nw_legacy' (got lrv={lrv!r})")
    v = as_vector(s, "s")
    ok = ~np.isnan(v)
    v = v[ok]
    n, dropped = int(v.size), int((~ok).sum())
    if lrv == "nw":
        return _mean_nw_fixed_b(v, n, dropped)
    nu = ewc_nu(n) if n >= 1 else None

    def out(mean: float, t: float, reason: str | None) -> MeanT:
        p = math.nan if math.isnan(t) else float(two_sided_p(t, "t", nu))
        return MeanT(
            mean,
            t,
            p=p,
            df=nu,
            p_dist="t",
            n=n,
            dropped=dropped,
            lags_used=0,
            reason=reason,
            lrv="ewc",
            nu=nu,
        )

    if n < 2:
        return out(float(v[0]) if n == 1 else math.nan, math.nan, "too_few_observations")
    mean = float(v.mean())
    d = v - mean
    lrv_value = ewc_lrv(d, nu)
    reason = _mean_degeneracy(d, mean, lrv_value)
    if reason:
        return out(mean, math.nan, reason)
    return out(mean, mean / math.sqrt(lrv_value / n), None)


def _mean_nw_fixed_b(v, n, dropped) -> MeanT:
    S = nw_truncation(n)

    def out(mean: float, t: float, reason: str | None) -> MeanT:
        p, bound = (math.nan, False) if math.isnan(t) else _fixed_b_p(t, S, n)
        return MeanT(
            mean,
            t,
            p=p,
            df=None,
            p_dist="fixed_b",
            n=n,
            dropped=dropped,
            lags_used=S,
            reason=reason,
            lrv="nw",
            p_bound=bool(bound),
        )

    if n < NW_MIN_OBSERVATIONS:
        return out(float(v.mean()) if n >= 1 else math.nan, math.nan, "too_few_observations")
    mean = float(v.mean())
    d = (v - mean)[:, None]
    lrv_value = float(_bartlett_lrv_llsw(d, S)[0, 0]) / n
    reason = _mean_degeneracy(d[:, 0], mean, lrv_value)
    if reason:
        return out(mean, math.nan, reason)
    return out(mean, mean / math.sqrt(lrv_value / n), None)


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
