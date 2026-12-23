"""Shared input checks for ``quant_lab.stats``. Every refusal is a coded ``QuantLabError``."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from quant_lab.errors import QuantLabError


def as_vector(x, name: str) -> np.ndarray:
    """``x`` as a 1-D float array. NaN means missing; ``±inf`` is refused with ``[non_finite]``."""
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError) as exc:
        raise QuantLabError("invalid_input", f"{name} is not numeric: {exc}") from None
    if a.ndim != 1:
        raise QuantLabError("invalid_shape", f"{name} must be 1-D, got shape {a.shape}")
    if np.isinf(a).any():
        raise QuantLabError("non_finite", f"{name} contains an infinite value")
    return a


def check_int(value, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise QuantLabError("invalid_parameter", f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def check_lags(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise QuantLabError("invalid_lags", f"lags must be an integer >= 0, got {value!r}")
    return int(value)


def check_real(value, name: str, *, minimum: float | None = None) -> float:
    """A finite real number (not a bool), ``>= minimum`` when given."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise QuantLabError("invalid_parameter", f"{name} must be a number, got {value!r}") from None
    if isinstance(value, bool) or not math.isfinite(v) or (minimum is not None and v < minimum):
        bound = f" >= {minimum}" if minimum is not None else ""
        raise QuantLabError("invalid_parameter", f"{name} must be a finite number{bound}, got {value!r}")
    return v


def check_n_eff(value) -> float:
    """An effective number of trials: a finite real ``>= 1``."""
    return check_real(value, "n_eff", minimum=1.0)


def check_open_unit(value, name: str) -> float:
    """A float strictly inside (0, 1)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise QuantLabError(
            "invalid_parameter", f"{name} must be a number in (0, 1), got {value!r}"
        ) from None
    if not (0.0 < v < 1.0) or math.isnan(v):
        raise QuantLabError("invalid_parameter", f"{name} must be in (0, 1), got {value!r}")
    return v


def check_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    if not isinstance(df, pd.DataFrame):
        raise QuantLabError("invalid_input", f"expected a pandas DataFrame, got {type(df).__name__}")
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise QuantLabError("missing_column", f"columns not in the frame: {missing}")
    if len(set(columns)) != len(columns):
        raise QuantLabError("invalid_parameter", f"a column is used twice: {list(columns)}")


def numeric_frame(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """The columns as float; non-numeric columns are refused, ``±inf`` too."""
    out = {}
    for c in columns:
        if not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            raise QuantLabError("invalid_input", f"column {c!r} must be numeric, got {df[c].dtype}")
        v = df[c].to_numpy(dtype=float)
        if np.isinf(v).any():
            raise QuantLabError("non_finite", f"column {c!r} contains an infinite value")
        out[c] = v
    return pd.DataFrame(out, index=df.index)


def is_constant(a: np.ndarray, scale: float = 1.0) -> bool:
    """True when ``a`` has (numerically) no spread relative to ``scale``."""
    return a.size == 0 or float(np.ptp(a)) <= 1e-12 * max(1.0, scale)


P_DISTS = ("t", "normal")

LRV_METHODS = ("ewc", "nw", "nw_legacy")
"""Long-run variance estimators: EWC (default, LLSW 2018), Newey-West with the LLSW truncation rule and
fixed-b p-values, and the legacy Newey-West (``nw_legacy``) with a fixed or rule-of-thumb lag."""


def check_lrv(value) -> str:
    if value not in LRV_METHODS:
        raise QuantLabError("invalid_parameter", f"lrv must be one of {LRV_METHODS}, got {value!r}")
    return value


OVERSIZED_BELOW_PERIODS = 60
"""Below this many periods the legacy Newey-West t (``lrv="nw_legacy"``, lags 6) has a materially oversized
analytic p; results of that method flag it with ``analytic_p_oversized``."""


def check_p_dist(value) -> str:
    if value not in P_DISTS:
        raise QuantLabError("invalid_parameter", f"p_dist must be one of {P_DISTS}, got {value!r}")
    return value


def two_sided_p(t, p_dist: str, df: int):
    """Two-sided p of ``t`` from Student's t with ``df`` degrees of freedom, or from the standard normal."""
    from scipy import stats as sps

    if p_dist == "normal":
        return 2.0 * sps.norm.sf(np.abs(t))
    if df < 1:
        return np.full(np.shape(t), np.nan) if np.ndim(t) else float("nan")
    return 2.0 * sps.t.sf(np.abs(t), df)


def json_safe(obj):
    """A JSON-serialisable copy: NaN and ±inf become ``None``, numpy scalars and arrays become Python
    numbers and lists, mapping keys become strings, tuples become lists."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def series_records(index, columns: dict) -> list[dict]:
    """``[{"period": str(key), col: value, ...}, ...]`` for per-period results (period keys as strings)."""
    return [
        {"period": str(key), **{c: json_safe(v[i]) for c, v in columns.items()}}
        for i, key in enumerate(index)
    ]


DIRECTIONS = ("positive", "negative")

TIE_RTOL = 1e-10
"""Relative tolerance under which a null value counts as tied with (hence as extreme as) the observed one."""


def check_direction(value) -> str:
    if value not in DIRECTIONS:
        raise QuantLabError("invalid_parameter", f"direction must be one of {DIRECTIONS}, got {value!r}")
    return value


def monte_carlo_p(null, observed: float, tail: str) -> tuple[float, int, int]:
    """``(p, n_used, n_nan)`` of ``observed`` against Monte Carlo ``null`` draws.

    ``p = (1 + #{null at least as extreme as observed}) / (1 + n_used)`` (Phipson and Smyth 2010,
    "Permutation p-values should never be zero", Stat. Appl. Genet. Mol. Biol. 9(1)), with ``tail``
    ``"positive"`` (``null >= observed``), ``"negative"`` (``null <= observed``) or ``"abs"``
    (``|null| >= |observed|``). Null values within ``TIE_RTOL * |observed|`` of the bound count as ties,
    hence as extreme (the conservative side of floating-point noise). NaN draws are dropped and counted
    in ``n_nan``, never treated as extreme or not. A NaN ``observed``, or no usable draw, gives p NaN.
    """
    a = np.asarray(null, dtype=float).ravel()
    nan = np.isnan(a)
    a = a[~nan]
    n_used, n_nan = int(a.size), int(nan.sum())
    obs = float(observed)
    if math.isnan(obs) or n_used == 0:
        return float("nan"), n_used, n_nan
    if tail == "abs":
        a, obs = np.abs(a), abs(obs)
        tail = "positive"
    tol = TIE_RTOL * abs(obs)
    if tail == "positive":
        k = int((a >= obs - tol).sum())
    elif tail == "negative":
        k = int((a <= obs + tol).sum())
    else:
        raise QuantLabError("invalid_parameter", f"tail must be positive, negative or abs, got {tail!r}")
    return (1.0 + k) / (1.0 + n_used), n_used, n_nan


def mc_se(p: float, n_used: int) -> float:
    """Monte Carlo standard error ``sqrt(p (1 - p) / n_used)`` of an empirical p (NaN without draws)."""
    p = float(p)
    if n_used <= 0 or math.isnan(p):
        return float("nan")
    return math.sqrt(p * (1.0 - p) / n_used)


def check_p_values(p) -> np.ndarray:
    """``p`` as a 1-D float array; NaN allowed, anything outside [0, 1] refused with ``[invalid_p_value]``."""
    try:
        a = np.asarray(p, dtype=float)
    except (TypeError, ValueError):
        raise QuantLabError("invalid_p_value", "p must be numeric") from None
    if a.ndim != 1:
        raise QuantLabError("invalid_shape", f"p must be 1-D, got shape {a.shape}")
    ok = ~np.isnan(a)
    if np.isinf(a).any() or (a[ok] < 0).any() or (a[ok] > 1).any():
        raise QuantLabError("invalid_p_value", "every p-value must lie in [0, 1] (NaN allowed)")
    return a
