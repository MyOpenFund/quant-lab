"""Total returns in the sheet's instrument conventions, as known at a view's instant (for models).

``MarketReader.total_return(entities, n)`` is a sessions x entities table ending at the last session whose
close is at or before ``view.as_of``: the cumulative product of the per-session growth of the instrument
(price: raw close with split factors and dividends, as the mark formula; index: level ratio; return: 1 + r),
built on the latest known values. A session with no print carries the last close (zero return [OURS]); cells
before an entity's first print are NaN. A split is therefore never read as momentum.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

__all__ = ["MarketReader"]


class MarketReader:
    def __init__(self, view, book, calendar) -> None:
        self.view, self.book, self.calendar = view, book, calendar

    def _sessions(self, n: int) -> list[date]:
        t = self.view.as_of
        last = t.date()
        cal = self.calendar
        while not cal.is_session(last) or cal.close_utc(last) > t:
            last = last - pd.Timedelta(days=1).to_pytimedelta()
        lo = last - pd.Timedelta(days=int(n * 1.6) + 10).to_pytimedelta()
        sessions = cal.sessions_in_range(lo, last)
        return sessions[-n:]

    def _panel(self, source: str, sid: str, entities, start: date, end: date) -> pd.DataFrame:
        return self.view.panel(source, sid, entities=list(entities), start=start, end=end)

    def total_return(self, entities, n_sessions: int) -> pd.DataFrame:
        entities = list(entities)
        n = max(int(n_sessions), 1)
        sessions = self._sessions(n + 1)
        idx = pd.Index(sessions, dtype=object, name="valid_date")
        out = pd.DataFrame(np.nan, index=idx, columns=pd.Index(entities, name="entity"))
        if not sessions:
            return out
        start, end = sessions[0], sessions[-1]
        by_class: dict[str, list[str]] = {}
        for e in entities:
            c = self.book.class_of(e) or self._guess_class(e)
            if c is not None:
                by_class.setdefault(c, []).append(e)
        for c, ents in by_class.items():
            spec = self.book.classes[c]
            if spec.kind == "return":
                r = self._panel(spec.source, spec.returns, ents, start, end).reindex(index=idx, columns=ents)
                growth = (1.0 + r).where(r.notna(), 1.0)
                first = r.notna().cummax()
            else:
                col = spec.close if spec.kind == "price" else spec.level
                p = self._panel(spec.source, col, ents, start, end).reindex(index=idx, columns=ents)
                first = p.notna().cummax()
                p = p.ffill()
                k = pd.DataFrame(1.0, index=idx, columns=ents)
                d = pd.DataFrame(0.0, index=idx, columns=ents)
                if spec.kind == "price" and spec.splits:
                    k = (
                        self._panel(spec.source, spec.splits, ents, start, end)
                        .reindex(index=idx, columns=ents)
                        .fillna(1.0)
                    )
                if spec.kind == "price" and spec.dividends:
                    d = (
                        self._panel(spec.source, spec.dividends, ents, start, end)
                        .reindex(index=idx, columns=ents)
                        .fillna(0.0)
                    )
                scale = k if spec.kind == "price" and spec.dividend_basis == "post_split" else 1.0
                growth = (p * k + d * scale) / p.shift(1)
                growth = growth.where(growth.notna(), 1.0)
            tr = growth.where(first, np.nan)
            tr.iloc[0] = tr.iloc[0].where(tr.iloc[0].isna(), 1.0)
            out[ents] = tr.where(first).cumprod()
        return out.iloc[1:]

    def _guess_class(self, e: str) -> str | None:
        for name, spec in self.book.classes.items():
            if spec.entities is None or e in spec.entities:
                return name
        return None

    def returns(self, entities, n_sessions: int) -> pd.DataFrame:
        tr = self.total_return(entities, n_sessions + 1)
        return (tr / tr.shift(1) - 1.0).iloc[1:]
