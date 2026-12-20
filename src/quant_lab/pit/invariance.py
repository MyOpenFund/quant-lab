"""Truncation invariance: a point-in-time computation must not notice what happens after ``t`` (spec §5.4).

``assert_truncation_invariant(fn, catalog, t, rng=...)`` runs ``fn`` on three views at ``t``:

- ``base``: ``PointInTimeView(catalog, t)``;
- ``truncated``: ``PointInTimeView(catalog.truncated(t), t)`` (everything known after ``t`` removed);
- ``future``: ``PointInTimeView(catalog.with_future_rows(t, rng, n_inject), t)`` (adversarial rows known
  after ``t`` added).

All three must give equal results (or raise the same error). A computation that reads around the view
(through ``view._catalog``) or otherwise depends on rows past ``t`` changes between them.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from quant_lab.data.series import SeriesFrame
from quant_lab.pit.knownat import ensure_utc
from quant_lab.pit.view import PointInTimeView
from quant_lab.sources.registry import Catalog

__all__ = ["assert_truncation_invariant", "results_equal"]

_PANDAS = (pd.DataFrame, pd.Series, pd.Index)


def _float_like(x: Any) -> bool:
    return isinstance(x, float | np.floating) and not isinstance(x, bool)


def results_equal(a: Any, b: Any) -> bool:
    """Exact equality for computation results; NaN equals NaN.

    Handles scalars, numpy arrays, pandas objects (same type, index, dtypes and values), ``SeriesFrame``,
    and lists, tuples and dicts of these (same container type). Anything else falls back to ``==``.
    """
    if _float_like(a) and _float_like(b):
        return bool((math.isnan(a) and math.isnan(b)) or a == b)
    if isinstance(a, SeriesFrame) or isinstance(b, SeriesFrame):
        return (
            isinstance(a, SeriesFrame)
            and isinstance(b, SeriesFrame)
            and results_equal(a.df, b.df)
            and results_equal(a.meta, b.meta)
        )
    if isinstance(a, _PANDAS) or isinstance(b, _PANDAS):
        if type(a) is not type(b):
            return False
        try:
            if isinstance(a, pd.DataFrame):
                pd.testing.assert_frame_equal(a, b, check_exact=True)
            elif isinstance(a, pd.Series):
                pd.testing.assert_series_equal(a, b, check_exact=True)
            else:
                pd.testing.assert_index_equal(a, b, exact=True)
        except AssertionError:
            return False
        return True
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)) or a.shape != b.shape:
            return False
        try:
            return bool(np.array_equal(a, b, equal_nan=True))
        except TypeError:  # non-numeric dtypes cannot hold NaN
            return bool(np.array_equal(a, b))
    if isinstance(a, list | tuple) or isinstance(b, list | tuple):
        return (
            type(a) is type(b)
            and len(a) == len(b)
            and all(results_equal(x, y) for x, y in zip(a, b, strict=True))
        )
    if isinstance(a, Mapping) or isinstance(b, Mapping):
        return (
            isinstance(a, Mapping)
            and isinstance(b, Mapping)
            and a.keys() == b.keys()
            and all(results_equal(a[k], b[k]) for k in a)
        )
    if type(a) is not type(b) and (a is None or b is None):
        return False
    try:
        eq = a == b
        return bool(np.all(eq)) if not isinstance(eq, bool) else eq
    except (TypeError, ValueError):
        return False


def _outcome(fn: Callable[[PointInTimeView], Any], view: PointInTimeView) -> tuple[str, Any]:
    try:
        return ("ok", fn(view))
    except Exception as e:  # noqa: BLE001 - any failure is part of the outcome compared across variants
        return ("error", e)


def _same(a: tuple[str, Any], b: tuple[str, Any]) -> bool:
    if a[0] != b[0]:
        return False
    if a[0] == "error":
        return type(a[1]) is type(b[1]) and getattr(a[1], "code", None) == getattr(b[1], "code", None)
    return results_equal(a[1], b[1])


def _show(outcome: tuple[str, Any]) -> str:
    text = repr(outcome[1]) if outcome[0] == "ok" else f"raised {outcome[1]}"
    return text if len(text) <= 200 else text[:197] + "..."


def assert_truncation_invariant(
    fn: Callable[[PointInTimeView], Any],
    catalog: Catalog,
    t: datetime,
    *,
    rng: np.random.Generator,
    n_inject: int = 20,
) -> None:
    """Raise ``AssertionError`` naming each variant (``truncated``, ``future``) whose result differs from
    ``base``. An exception is part of the outcome (its type, and its code when it has one); if all three
    raise the same, the base exception is re-raised."""
    t = ensure_utc(t, "t")
    variants = {
        "base": catalog,
        "truncated": catalog.truncated(t),
        "future": catalog.with_future_rows(t, rng, n_inject),
    }
    outcomes = {name: _outcome(fn, PointInTimeView(cat, t)) for name, cat in variants.items()}
    base = outcomes["base"]
    differ = [name for name in ("truncated", "future") if not _same(base, outcomes[name])]
    if differ:
        details = "; ".join(f"{name}: {_show(outcomes[name])}" for name in differ)
        raise AssertionError(
            f"not truncation-invariant at {t.isoformat()}: {', '.join(differ)} differ from base "
            f"(base: {_show(base)}; {details})"
        )
    if base[0] == "error":
        raise base[1]
