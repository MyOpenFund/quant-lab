"""Total returns in the sheet's instrument conventions, as known at a view's instant (for models).

``MarketReader.total_return(entities, n)`` is a sessions x entities table of the last ``n`` sessions whose
close is at or before ``view.as_of``. Its values are the cumulative product of the instrument's growth from
print to print, the growth the mark tracker books (``instruments.MarkTracker``): from the previous print
``m`` to the next print ``s'``,

- price: ``(raw(s') F(m, s') + sum_x D_x F(m, x)) / raw(m)``, ``F`` the product of the split factors with
  ex-date in ``(m, x]``, ``x`` the dividend ex-dates in ``(m, s']`` (``pre_split`` dividends unscaled);
- index: ``level(s') / level(m)``; return: ``1 + r(s')``.

An action dated on a day that is not a session keeps its own date, as the tracker books it: the cumulative
split factors and dividends run over the sessions and the action dates together and are read at the sessions,
so it counts at the next session, after a split dated before it and before one dated after it. A name that prints again after at least ``universe.delisting.reuse_after_sessions`` sessions without a price is
a new instrument, as the tracker books it: no growth crosses the gap, the cells before its new first print in
the window are NaN and it reads 1.0 there. Actions wait for the next print: a session without a print has growth 1.0 (the last close is carried, a zero
return [OURS]), so a split or a dividend on a session with no print, or known before a close that is known
late, never shows as a jump. Cells before an entity's first print are NaN. The values are 1.0 at the session
before the window (the base) for an entity priced by then, else 1.0 at its first print in the window.

The reader reads ``BASE_MARGIN_SESSIONS`` sessions before the base, so a base inside a gap of up to that
many sessions keeps the carried close; an entity whose last print is older than the margin reads NaN at the
base (its close is too stale to carry). Dates before the calendar's first session are clamped to it.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from quant_lab.errors import QuantLabError

__all__ = ["BASE_MARGIN_SESSIONS", "CALENDAR_DAYS_PER_SESSION", "CALENDAR_MARGIN_DAYS", "MarketReader"]

# Sessions read before the window's base so a base inside a gap keeps the carried close [OURS: about one
# trading month; a longer gap at the base reads NaN].
BASE_MARGIN_SESSIONS = 21
# The calendar span read to find the last k sessions: k * CALENDAR_DAYS_PER_SESSION + CALENDAR_MARGIN_DAYS days
# [OURS: 7/5 days per session plus holidays; a span too short would return fewer sessions]
CALENDAR_DAYS_PER_SESSION = 1.6
CALENDAR_MARGIN_DAYS = 10


def _restarts(has: np.ndarray, reuse: int | None, first: np.ndarray | None = None) -> np.ndarray | None:
    """The cells (sessions x names, consecutive sessions) whose print, when it arrived, followed the newest print
    known before it after at least ``reuse`` sessions without a price: a reused id, a new instrument, as the
    tracker decides it on arrival (``first``: each cell's first-known instant; without it, the visible order).
    A print dated before the newest one known when it arrived (a late row) never restarts. None when none."""
    if reuse is None or not has.any():
        return None
    n_rows = has.shape[0]
    rows_ = np.arange(n_rows)[:, None]
    if first is not None:
        # a name whose prints arrived in session order (the common case) restarts where the visible gap does: no sort
        low = np.iinfo("int64").min
        seen = np.maximum.accumulate(np.where(has, first, low), axis=0)
        ordered = ((first == seen) | ~has).all(axis=0)
        if ordered.all():
            first = None
    if first is None:
        last = np.maximum.accumulate(np.where(has, rows_, -1), axis=0)
        prev_ = np.full_like(last, -1)
        prev_[1:] = last[:-1]
        out = has & (rows_ - prev_ - 1 >= reuse)
        return out if out.any() else None
    r, c = np.nonzero(has)
    f = first[r, c]
    order = np.lexsort((r, f, c))  # by name, then arrival (first-known, then session, as the tracker sorts)
    r, c = r[order], c[order]
    key = r + c * (n_rows + 1)
    run = np.maximum.accumulate(key)
    prev = np.full(len(r), -1, dtype=np.int64)
    same = np.zeros(len(r), dtype=bool)
    same[1:] = c[1:] == c[:-1]
    prev[1:] = np.where(same[1:], run[:-1] - c[1:] * (n_rows + 1), -1)
    # no print known before it within ``reuse`` sessions (none at all counts: the grid reaches ``reuse`` sessions
    # before the rows the caller keeps, so an older print could only be further back)
    hit = (r > prev) & (r - prev - 1 >= reuse)
    out = np.zeros(has.shape, dtype=bool)
    out[r[hit], c[hit]] = True
    return out if out.any() else None


def _first_session(cal) -> date:
    return cal.first_session


class MarketReader:
    """Total returns and returns at ``view.as_of`` in the sheet's conventions (see the module docstring)."""

    def __init__(self, view, book, calendar) -> None:
        self.view, self.book, self.calendar = view, book, calendar

    def _sessions(self, k: int) -> list[date]:
        """The last ``k`` sessions whose close is at or before ``as_of`` (fewer at the calendar start)."""
        t = self.view.as_of
        cal = self.calendar
        first = _first_session(cal)
        hi = min(t.date() + timedelta(days=1), cal.last_session)
        if hi < first:
            return []
        lo = max(first, hi - timedelta(days=int(k * CALENDAR_DAYS_PER_SESSION) + CALENDAR_MARGIN_DAYS))
        sessions = cal.sessions_in_range(lo, hi)
        while sessions and cal.close_utc(sessions[-1]) > t:
            sessions.pop()
        return sessions[-k:]

    def _panel(self, source: str, sid: str | None, ents: list[str], idx: pd.Index) -> pd.DataFrame | None:
        if sid is None:
            return None
        p = self.view.panel(source, sid, entities=ents, start=idx[0], end=idx[-1])
        return None if p.size == 0 else p

    def _grid(self, source: str, sid: str | None, ents: list[str], idx: pd.Index, fill: float,
              p: pd.DataFrame | None = None) -> np.ndarray:  # fmt: skip
        """``idx`` x ents values of one series (``fill`` where a cell has no visible row); ``p`` its panel when
        already read."""
        out = np.full((len(idx), len(ents)), fill)
        if p is None:
            p = self._panel(source, sid, ents, idx)
        if p is None:
            return out
        v = p.to_numpy(dtype=float)
        ri = idx.get_indexer(p.index)
        ci = np.arange(len(ents)) if list(p.columns) == ents else pd.Index(ents).get_indexer(p.columns)
        if v.shape == out.shape and (ri == np.arange(len(idx))).all() and (ci == np.arange(len(ents))).all():
            out = v.copy()
        else:
            rk, ck = ri >= 0, ci >= 0
            out[np.ix_(ri[rk], ci[ck])] = v[np.ix_(rk, ck)]
        if not np.isnan(fill):
            out[np.isnan(out)] = fill
        return out

    def _class_growth(self, spec, ents: list[str], idx: pd.Index) -> tuple[np.ndarray, np.ndarray]:
        """Per-session growth (1.0 where no print, or at the first print) and the has-a-print mask."""
        if spec.kind == "return":
            r = self._grid(spec.source, spec.returns, ents, idx, np.nan)
            has = ~np.isnan(r)
            seen_before = np.zeros_like(has)
            seen_before[1:] = np.logical_or.accumulate(has, axis=0)[:-1]
            return np.where(has & seen_before, 1.0 + r, 1.0), has
        p = self._grid(spec.source, spec.close if spec.kind == "price" else spec.level, ents, idx, np.nan)
        has = ~np.isnan(p)
        rows = np.arange(len(idx))[:, None]
        last = np.maximum.accumulate(np.where(has, rows, -1), axis=0)
        prev = np.full_like(last, -1)
        prev[1:] = last[:-1]  # the previous print strictly before each session
        ok = has & (prev >= 0)
        flat = np.where(prev >= 0, prev, 0) * p.shape[1] + np.arange(p.shape[1])

        def at_m(a: np.ndarray) -> np.ndarray:  # a at the previous print of each cell
            return a.ravel()[flat]

        pm = at_m(p)
        if spec.kind == "index":
            g = p / pm
        else:
            # actions on their own dates (the tracker's rule): the cumulative factors run over the sessions and
            # the action dates together, then are read at the sessions, so an action on a non-session counts
            # between the two sessions around it, before or after a split exactly as its date says
            ks = self._panel(spec.source, spec.splits, ents, idx)
            ds = self._panel(spec.source, spec.dividends, ents, idx)
            extra = {x for q in (ks, ds) if q is not None for x in q.index} - set(idx)
            u = pd.Index(sorted({*idx, *extra}), dtype=object) if extra else idx
            at = u.get_indexer(idx) if extra else None
            k = self._grid(spec.source, spec.splits, ents, u, 1.0, ks)
            d = self._grid(spec.source, spec.dividends, ents, u, 0.0, ds)
            splits = bool((k != 1.0).any())
            c = np.cumprod(k, axis=0) if splits else None  # F(m, x) = c[x] / c[m]
            cs = (c if at is None else c[at]) if splits else None
            cm = at_m(cs) if splits else None
            g = p * (cs / cm) if splits else p.copy()
            if (d != 0.0).any():
                if spec.dividend_basis == "post_split" and splits:
                    cd = np.cumsum(d * c, axis=0)
                    cd = cd if at is None else cd[at]
                    g += (cd - at_m(cd)) / cm
                else:
                    sd = np.cumsum(d, axis=0)
                    sd = sd if at is None else sd[at]
                    g += sd - at_m(sd)
            g /= pm
        return np.where(ok, g, 1.0), has

    def total_return(self, entities, n_sessions: int) -> pd.DataFrame:
        return self.total_return_printed(entities, n_sessions)[0]

    def total_return_printed(self, entities, n_sessions: int) -> tuple[pd.DataFrame, np.ndarray]:
        """``total_return`` and, cell by cell, whether the session holds a print of the entity (a session without
        one carries the level): what a model needs to tell a price from a carried one."""
        entities = list(entities)
        n = max(int(n_sessions), 1)
        read = self._sessions(n + 1 + BASE_MARGIN_SESSIONS)
        cols = pd.Index(entities, name="entity")
        if not read:
            empty = pd.DataFrame(np.empty((0, len(entities))), index=pd.Index([], dtype=object, name="valid_date"),
                                 columns=cols)  # fmt: skip
            return empty, np.zeros((0, len(entities)), dtype=bool)
        idx = pd.Index(read, dtype=object, name="valid_date")
        uniq = list(dict.fromkeys(entities))
        values = np.full((len(read), len(uniq)), np.nan)
        printed = np.zeros((len(read), len(uniq)), dtype=bool)
        pos = {e: j for j, e in enumerate(uniq)}
        by_class: dict[str, list[str]] = {}
        for e in uniq:
            c = self.book.class_of(e) or self._guess_class(e)
            if c is not None:
                by_class.setdefault(c, []).append(e)
        reuse = getattr(self.book, "reuse_after_sessions", None)
        for c, ents in by_class.items():
            spec = self.book.classes[c]
            g, has = self._class_growth(spec, ents, idx)
            new = (
                reuse is not None
                and getattr(spec, "resume_beyond_bound", "new_instrument") == "new_instrument"
            )
            fresh = self._fresh(spec, ents, idx, reuse) if new else None
            if fresh is not None:
                g = np.where(fresh, 1.0, g)
            tr = np.where(np.logical_or.accumulate(has, axis=0), np.cumprod(g, axis=0), np.nan)
            if fresh is not None:  # a reused id: the window starts at its new life's first print
                for j in np.flatnonzero(fresh.any(axis=0)):
                    r = int(np.flatnonzero(fresh[:, j])[-1])
                    tr[:r, j] = np.nan
                    tr[r:, j] = tr[r:, j] / tr[r, j]
            values[:, [pos[e] for e in ents]] = tr
            printed[:, [pos[e] for e in ents]] = has
        out = values[-n:]
        b = len(read) - n - 1
        if b >= 0:
            base = values[b]
            out = out / np.where(np.isfinite(base), base, 1.0)
        order = [pos[e] for e in entities]
        return pd.DataFrame(out[:, order], index=idx[-len(out) :], columns=cols), printed[-n:][:, order]

    def _fresh(self, spec, ents: list[str], idx: pd.Index, reuse: int) -> np.ndarray | None:
        """``idx`` x ents: the prints that restart a name (``_restarts``), decided on a grid that reaches ``reuse``
        sessions before ``idx``, so a print whose previous one lies before the window is judged as the tracker
        judged it on arrival."""
        ext_idx = pd.Index(
            self._sessions(len(idx) + reuse), dtype=object, name=idx.name
        )  # ends where idx ends
        first = self._first_known(spec, ents, ext_idx)
        if first is None:
            return None
        has = first != np.iinfo("int64").max
        out = _restarts(has, reuse, first)
        if out is None:
            return None
        keep = out[len(ext_idx) - len(idx) :]
        return keep if keep.any() else None

    def _first_known(self, spec, ents: list[str], idx: pd.Index) -> np.ndarray | None:
        """sessions x ents: the instant each value print was first known (int64 ns), as the tracker met them."""
        get = getattr(self.view, "panel_first_known", None)
        if get is None:
            return None
        sid = getattr(spec, {"price": "close", "index": "level", "return": "returns"}[spec.kind])
        p = get(spec.source, sid, entities=ents, start=idx[0], end=idx[-1])
        out = np.full((len(idx), len(ents)), np.iinfo("int64").max, dtype=np.int64)
        if p.size:
            ri = idx.get_indexer(p.index)
            ci = pd.Index(ents).get_indexer(p.columns)
            rk, ck = ri >= 0, ci >= 0
            out[np.ix_(ri[rk], ci[ck])] = p.to_numpy(dtype=np.int64)[np.ix_(rk, ck)]
        return out

    def _guess_class(self, e: str) -> str | None:
        """The class of an entity not assigned yet (no mark booked): the class that admits it; when several
        do, the one whose price series (close, level or returns) has a row for it visible at the view. Several
        such classes are refused with ``[ambiguous_class]`` (the mark tracker would refuse it too); none gives
        no class (NaN returns)."""
        found = [n for n, spec in self.book.classes.items() if spec.entities is None or e in spec.entities]
        if len(found) <= 1:
            return found[0] if found else None
        priced = [n for n in found if self._has_row(self.book.classes[n], e)]
        if len(priced) > 1:
            raise QuantLabError(
                "ambiguous_class",
                f"entity {e!r} has prices in classes {priced!r} and no mark yet to decide; "
                "restrict each class with entities:",
            )
        return priced[0] if priced else None

    def _has_row(self, spec, e: str) -> bool:
        sid = getattr(spec, {"price": "close", "index": "level", "return": "returns"}[spec.kind])
        p = self.view.panel(spec.source, sid, entities=[e])
        return bool(p.size) and bool(p.notna().to_numpy().any())

    def returns(self, entities, n_sessions: int) -> pd.DataFrame:
        return self.counted_returns(entities, n_sessions)[0]

    def counted_returns(self, entities, n_sessions: int) -> tuple[pd.DataFrame, dict[str, int]]:
        """``returns`` and each entity's number of returns in them: the sessions with a print and an earlier one in
        the window. A session without a print shows a return of 0 (the level is carried) and is not counted."""
        tr, printed = self.total_return_printed(entities, n_sessions + 1)
        rets = (tr / tr.shift(1) - 1.0).iloc[1:]
        n = (printed[1:] & rets.notna().to_numpy()).sum(axis=0)
        return rets, dict(zip(rets.columns, n.tolist(), strict=True))
