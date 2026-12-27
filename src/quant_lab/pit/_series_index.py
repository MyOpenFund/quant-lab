"""Per-table sorted arrays behind the fast ``PointInTimeView`` series paths.

A ``_SeriesIndex`` is built once per (source, series id) and shared by a view and every view derived from it
with ``at``. It answers three questions without a per-row Python loop:

- ``visible(as_of)``: the source-order rows with ``known_at <= as_of`` (``series``);
- ``since(after, as_of)``: rows with ``after < known_at <= as_of`` sorted by (known_at, valid_date, entity);
  ``rows(...)`` gives the same rows as tuples, read from the arrays without a table;
- ``panel(as_of)``: the latest version of each (entity, valid_date) known at ``as_of``, kept incrementally:
  instants usually increase from one call to the next, so only the newly known rows are applied; an earlier
  instant resets the state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from quant_lab.errors import LookAheadError

__all__ = ["SeriesIndex", "to_ns"]


_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_NS_MIN, _NS_MAX = np.iinfo("int64").min + 1, np.iinfo("int64").max


def to_ns(t: datetime) -> int:
    """Nanoseconds since the epoch, clamped to the int64 range (an instant in year 1500 or 9000 is valid)."""
    if type(t) is datetime and t.tzinfo is not None and 1700 <= t.year <= 2200:  # exact, without a Timestamp
        d = t - _EPOCH
        return (d.days * 86_400_000_000 + d.seconds * 1_000_000 + d.microseconds) * 1000
    try:
        return int(pd.Timestamp(t).as_unit("ns").value)
    except (OverflowError, pd.errors.OutOfBoundsDatetime):
        return _NS_MAX if t.year > 2000 else _NS_MIN


def _ns(col: pd.Series) -> np.ndarray:
    return col.dt.as_unit("ns").to_numpy(dtype="datetime64[ns]").view("int64")


def _datetimes(ns: np.ndarray) -> list[datetime]:
    """Aware UTC datetimes of an int64 nanosecond array, cut to the microsecond (as ``Timestamp.to_pydatetime``)."""
    return [t.replace(tzinfo=UTC) for t in (ns // 1000).view("datetime64[us]").tolist()]


@dataclass
class _PanelState:
    pos: int = 0
    values: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    known: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype="int64"))
    first: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype="int64"))  # first known per cell
    seen_dates: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    seen_entities: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))


class SeriesIndex:
    """Sorted views of one normalised ``SeriesFrame`` table."""

    def __init__(self, df: pd.DataFrame, meta: dict) -> None:
        self.df = df.reset_index(drop=True)
        self.meta = meta
        self.known_src = _ns(self.df["known_at"])
        order = np.argsort(self.known_src, kind="stable")
        self.order = order
        self.known_sorted = self.known_src[order]
        ent_values, ent_code = np.unique(self.df["entity"].to_numpy(dtype=str), return_inverse=True)
        dates = self.df["valid_date"].to_numpy(dtype=object)
        date_values = np.array(sorted(set(dates)), dtype=object)
        date_pos = {d: i for i, d in enumerate(date_values)}
        self.entities = ent_values
        self.dates = date_values
        self.ent_code = ent_code.astype("int64")
        self.date_code = np.fromiter((date_pos[d] for d in dates), dtype="int64", count=len(dates))
        self.values = self.df["value"].to_numpy(dtype=float)
        # what ``rows`` alone reads, filled by its first call: observed_at (ns), and each row's name as a code
        self._row_columns: tuple[np.ndarray, np.ndarray, list[str]] | None = None
        if len(self.known_src) and int(self.known_src.min()) == np.iinfo("int64").min:
            raise LookAheadError("series index: a row has no known_at (NaT)")
        self._state = self._fresh()

    def _fresh(self) -> _PanelState:
        nd, ne = len(self.dates), len(self.entities)
        return _PanelState(
            0,
            np.full((nd, ne), np.nan),
            np.full((nd, ne), np.iinfo("int64").min, dtype="int64"),
            np.full((nd, ne), np.iinfo("int64").max, dtype="int64"),
            np.zeros(nd, dtype=bool),
            np.zeros(ne, dtype=bool),
        )

    # --- series -----------------------------------------------------------------------------------

    def visible(self, as_of_ns: int) -> pd.DataFrame:
        return self.df.loc[self.known_src <= as_of_ns].reset_index(drop=True)

    def _window(self, after_ns: int | None, as_of_ns: int) -> np.ndarray:
        """The positions of the rows known in ``(after, as_of]``, by (known_at, valid_date, entity)."""
        lo = 0 if after_ns is None else int(np.searchsorted(self.known_sorted, after_ns, side="right"))
        hi = int(np.searchsorted(self.known_sorted, as_of_ns, side="right"))
        idx = self.order[lo:hi]
        if idx.size > 1:
            keys = np.lexsort((self.ent_code[idx], self.date_code[idx], self.known_src[idx]))
            idx = idx[keys]
        return idx

    def since(self, after_ns: int | None, as_of_ns: int) -> pd.DataFrame:
        return self.df.iloc[self._window(after_ns, as_of_ns)].reset_index(drop=True)

    def rows(
        self, after_ns: int | None, as_of_ns: int
    ) -> tuple[list[tuple[str, date, float, datetime, datetime]], int | None]:
        """The rows of ``since`` as (entity, valid_date, value, known_at, observed_at) tuples, and the largest
        ``known_at`` (ns) among them (``None`` without a row)."""
        idx = self._window(after_ns, as_of_ns)
        if not idx.size:
            return [], None
        if self._row_columns is None:
            # the column's own strings: numpy's fixed-width ones (``entities``) drop a trailing NUL
            name_code, names = pd.factorize(self.df["entity"])
            self._row_columns = _ns(self.df["observed_at"]), name_code, names.tolist()
        observed, name_code, names = self._row_columns
        known = self.known_src[idx]
        rows = zip(
            [names[c] for c in name_code[idx].tolist()],
            [self.dates[c] for c in self.date_code[idx].tolist()],
            self.values[idx].tolist(),
            _datetimes(known),
            _datetimes(observed[idx]),
            strict=True,
        )
        return list(rows), int(known.max())

    # --- panel ------------------------------------------------------------------------------------

    def panel(
        self,
        as_of_ns: int,
        entities: list[str] | None,
        start: date | None,
        end: date | None,
    ) -> tuple[pd.DataFrame, int | None]:
        """The latest-version panel at ``as_of`` and the largest ``known_at`` (ns) among its cells."""
        st = self._advance(as_of_ns)
        if st.pos and int(st.known.max()) > as_of_ns:
            raise LookAheadError("panel: a cell known after as_of survived the incremental update")
        dmask = st.seen_dates.copy()
        if start is not None:  # the dates are sorted
            dmask[: int(np.searchsorted(self.dates, start, side="left"))] = False
        if end is not None:
            dmask[int(np.searchsorted(self.dates, end, side="right")) :] = False
        emask = st.seen_entities.copy()
        if entities is not None:
            emask &= np.isin(self.entities, np.asarray(list(entities), dtype=str))
        missing = np.iinfo("int64").min
        has = st.known[np.ix_(dmask, emask)] != missing  # a cell has a row (its latest value may be NaN)
        rows, cols = has.any(axis=1), has.any(axis=0)
        dmask[np.flatnonzero(dmask)[~rows]] = False
        emask[np.flatnonzero(emask)[~cols]] = False
        vals = st.values[np.ix_(dmask, emask)].copy()
        known = st.known[np.ix_(dmask, emask)]
        filled = known != missing
        top = int(known[filled].max()) if filled.any() else None
        out = pd.DataFrame(
            vals,
            index=pd.Index(list(self.dates[dmask]), dtype=object, name="valid_date"),
            columns=pd.Index([str(x) for x in self.entities[emask]], name="entity"),
        )
        return out, top

    def _advance(self, as_of_ns: int) -> _PanelState:
        """The panel state at ``as_of``: the newly known rows applied (an earlier instant resets it)."""
        st = self._state
        p = int(np.searchsorted(self.known_sorted, as_of_ns, side="right"))
        if p < st.pos:
            st = self._state = self._fresh()
        if p > st.pos:
            idx = self.order[st.pos : p]
            d, e = self.date_code[idx], self.ent_code[idx]
            cell = d * max(len(self.entities), 1) + e
            # Keep the last row per cell: rows are in known_at order, so the last is the latest version.
            _, last_rev = np.unique(cell[::-1], return_index=True)
            keep = idx[::-1][last_rev]
            st.values[self.date_code[keep], self.ent_code[keep]] = self.values[keep]
            st.known[self.date_code[keep], self.ent_code[keep]] = self.known_src[keep]
            # ... and the first row per cell its first known instant (kept when an earlier batch set it)
            _, first_at = np.unique(cell, return_index=True)
            head = idx[first_at]
            r, c = self.date_code[head], self.ent_code[head]
            st.first[r, c] = np.minimum(st.first[r, c], self.known_src[head])
            st.seen_dates[d] = True
            st.seen_entities[e] = True
            st.pos = p
        return st

    def first_known(
        self, as_of_ns: int, entities: list[str] | None, start: date | None, end: date | None
    ) -> pd.DataFrame:
        """The instant (ns) each (entity, valid_date) cell was first known, among rows known at ``as_of``: index
        ``valid_date``, columns ``entity`` (the cells ``panel`` gives), ``np.iinfo("int64").max`` where a cell has
        no row. Rows in arrival order replay how a reader that saw them one by one would have met them."""
        st = self._advance(as_of_ns)
        lo = 0 if start is None else int(np.searchsorted(self.dates, start, side="left"))
        hi = len(self.dates) if end is None else int(np.searchsorted(self.dates, end, side="right"))
        ecodes = np.arange(len(self.entities)) if entities is None else np.flatnonzero(
            np.isin(self.entities, np.asarray(list(entities), dtype=str)))  # fmt: skip
        none = np.iinfo("int64").max
        grid = st.first[lo:hi][:, ecodes]  # the incremental state's slice: no pass over the rows
        keep_r, keep_c = (grid != none).any(axis=1), (grid != none).any(axis=0)
        return pd.DataFrame(
            grid[np.ix_(keep_r, keep_c)],
            index=pd.Index(list(self.dates[lo:hi][keep_r]), dtype=object, name="valid_date"),
            columns=pd.Index([str(x) for x in self.entities[ecodes][keep_c]], name="entity"),
        )
