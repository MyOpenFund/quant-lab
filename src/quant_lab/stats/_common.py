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


def check_open_unit(value, name: str) -> float:
    """A float strictly inside (0, 1)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise QuantLabError("invalid_parameter", f"{name} must be a number in (0, 1), got {value!r}") from None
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
