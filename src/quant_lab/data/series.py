"""Bitemporal series: every value carries what it describes and when it became known.

``SeriesFrame.from_frame`` refuses a table with a missing column (``[missing_column]``), a missing key
(``[missing_key]``), a missing ``observed_at`` or ``known_at`` (``[missing_time]``), a naive one
(``[naive_datetime]``), a non-numeric value (``[bad_value]``) or an unknown ``known_at_kind``."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime
from typing import Any

import pandas as pd

from quant_lab.errors import QuantLabError
from quant_lab.pit.knownat import KNOWN_AT_KINDS, ensure_utc

__all__ = ["SeriesFrame", "derive"]

REQUIRED = (
    "series_id",
    "entity",
    "valid_date",
    "observed_at",
    "known_at",
    "known_at_kind",
    "known_at_basis",
    "value",
)
_VERSION_KEY = ["series_id", "entity", "valid_date"]


def _utc_column(s: pd.Series, field: str) -> pd.Series:
    missing = int(s.isna().sum())
    if missing:  # a missing clock is not a naive one: say which
        raise QuantLabError("missing_time", f"column {field!r} has {missing} missing value(s)")
    if isinstance(s.dtype, pd.DatetimeTZDtype):  # fast path: already aware, convert as a block
        return s.dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
    if pd.api.types.is_datetime64_dtype(s.dtype):
        raise QuantLabError("naive_datetime", f"column {field!r} holds naive datetimes; give a timezone")
    vals = [ensure_utc(v, field) for v in s]
    return pd.Series(pd.to_datetime(vals, utc=True), index=s.index, dtype="datetime64[ns, UTC]")


def _to_date(v: Any) -> date:
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    try:
        return pd.Timestamp(v).date()
    except (ValueError, TypeError) as e:
        raise QuantLabError("bad_valid_date", f"cannot read valid_date {v!r}") from e


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise QuantLabError("missing_column", f"series frame is missing columns {missing}")
    out = df[list(REQUIRED) + [c for c in df.columns if c not in REQUIRED]].copy()
    for col in ("series_id", "entity", "valid_date"):
        if out[col].isna().any():
            raise QuantLabError("missing_key", f"column {col!r} has missing values")
    out["series_id"] = out["series_id"].astype(str)
    out["entity"] = out["entity"].astype(str)
    out["known_at_basis"] = out["known_at_basis"].astype(str)
    if pd.api.types.is_datetime64_any_dtype(out["valid_date"].dtype):  # fast path: a datetime64 column
        out["valid_date"] = pd.Series(list(out["valid_date"].dt.date), index=out.index, dtype=object)
    else:
        out["valid_date"] = pd.Series([_to_date(v) for v in out["valid_date"]], index=out.index, dtype=object)
    out["observed_at"] = _utc_column(out["observed_at"], "observed_at")
    out["known_at"] = _utc_column(out["known_at"], "known_at")
    try:
        out["value"] = pd.to_numeric(out["value"], errors="raise").astype(float)
    except (ValueError, TypeError) as e:
        raise QuantLabError("bad_value", f"value must be numeric: {e}") from e
    bad = sorted({str(k) for k in out["known_at_kind"] if k not in KNOWN_AT_KINDS})
    if bad:
        raise QuantLabError("bad_known_at_kind", f"known_at_kind must be one of {KNOWN_AT_KINDS}, got {bad}")
    out = out.drop_duplicates().reset_index(drop=True)
    dup = out.duplicated(subset=[*_VERSION_KEY, "known_at"], keep=False)
    if dup.any():
        first = out[dup].iloc[0]
        raise QuantLabError(
            "duplicate_version",
            f"series {first['series_id']!r} entity {first['entity']!r} valid {first['valid_date']} "
            f"has conflicting rows with the same known_at {first['known_at'].isoformat()}",
        )
    return out


class SeriesFrame:
    """Immutable bitemporal table of values: one row per (series, entity, valid date, known_at)."""

    def __init__(self, df: pd.DataFrame, meta: dict | None = None) -> None:
        self._df = _normalize(df)
        self._meta = dict(meta or {})

    @classmethod
    def from_frame(cls, df: pd.DataFrame, *, meta: dict | None = None) -> SeriesFrame:
        return cls(df, meta)

    @classmethod
    def _trusted(cls, df: pd.DataFrame, meta: dict | None = None) -> SeriesFrame:
        """A frame from rows of an already normalised frame (a subset or a reordering), without
        re-normalising. Internal: the point-in-time view uses it for its fast paths."""
        obj = cls.__new__(cls)
        obj._df = df
        obj._meta = dict(meta or {})
        return obj

    @property
    def df(self) -> pd.DataFrame:
        return self._df.copy()

    @property
    def meta(self) -> dict:
        return dict(self._meta)

    def max_known_at(self) -> datetime | None:
        if self._df.empty:
            return None
        return self._df["known_at"].max().to_pydatetime()

    def asof(self, t: datetime) -> SeriesFrame:
        """Latest version of each value known at ``t`` (inclusive)."""
        t = ensure_utc(t, "asof")
        known = self._df[self._df["known_at"] <= pd.Timestamp(t)]
        known = known.sort_values("known_at", kind="stable")
        latest = known.groupby(_VERSION_KEY, sort=False).tail(1)
        return SeriesFrame(latest.reset_index(drop=True), self._meta)

    def _one_version(self, df: pd.DataFrame, what: str) -> None:
        if df["entity"].nunique() > 1:
            raise QuantLabError("multiple_entities", f"{what} holds several entities; select one")
        if df.duplicated(subset=["entity", "valid_date"]).any():
            raise QuantLabError(
                "multiple_versions", f"{what} holds several versions of one valid_date; call asof() first"
            )

    def values(self, series_id: str, entity: str | None = None) -> pd.Series:
        sub = self._df[self._df["series_id"] == series_id]
        if entity is not None:
            sub = sub[sub["entity"] == entity]
        self._one_version(sub, f"series {series_id!r}")
        s = pd.Series(sub["value"].to_numpy(dtype=float), index=pd.Index(sub["valid_date"], dtype=object))
        s.index.name = "valid_date"
        return s.sort_index()


def derive(
    a: SeriesFrame,
    b: SeriesFrame,
    fn: Callable[[pd.Series, pd.Series], pd.Series],
    series_id: str,
) -> SeriesFrame:
    """Combine two single-version series on valid_date; the result is known when both inputs are."""
    da, db = a._df, b._df
    a._one_version(da, "left input")
    b._one_version(db, "right input")
    cols = ["entity", "observed_at", "known_at", "known_at_kind", "known_at_basis", "value"]
    left = da.set_index("valid_date")[cols].add_suffix("_a")
    right = db.set_index("valid_date")[cols].add_suffix("_b")
    m = left.join(right, how="inner").sort_index()
    value = fn(m["value_a"], m["value_b"]).astype(float)
    kinds = m["known_at_kind_a"].combine(
        m["known_at_kind_b"],
        lambda x, y: (
            "estimated" if "estimated" in (x, y) else "collected" if "collected" in (x, y) else "published"
        ),
    )
    out = pd.DataFrame(
        {
            "series_id": series_id,
            "entity": m["entity_a"],
            "valid_date": m.index,
            "observed_at": m[["observed_at_a", "observed_at_b"]].max(axis=1),
            "known_at": m[["known_at_a", "known_at_b"]].max(axis=1),
            "known_at_kind": kinds,
            "known_at_basis": "derived:max(" + m["known_at_basis_a"] + "," + m["known_at_basis_b"] + ")",
            "value": value,
            "observed_mismatch": m["observed_at_a"] != m["observed_at_b"],
        }
    ).reset_index(drop=True)
    ids = [*dict.fromkeys(da["series_id"])] + [*dict.fromkeys(db["series_id"])]
    return SeriesFrame(out, {"derived_from": ids})
