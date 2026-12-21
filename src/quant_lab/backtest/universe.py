"""The point-in-time universe and the delisting policy.

``UniverseRule.members(view, session)`` gives the sorted members at a decision:

- ``members``: each entity's latest row with ``valid_date <= session`` among the versions known at
  ``view.as_of``; a value above 0 means a member, 0 (or below) means out. A NaN value reads as no row
  (the previous row stands);
- ``static``: the declared list. Without ``selected_at`` on or before ``period.start`` it carries the
  ``survivorship_static`` disclosure (a list typed today usually holds today's survivors). A ``selected_at``
  earlier than an entity's first visible close is refused (``[selected_at_before_first_price]``): the list
  could not have named it then.

``DelistingPolicy``: an entity whose prices stop is closed at its mark times
``1 + exit_return``, adverse to the position (long ``return_long``, default -30 %, Shumway 1997; short
``return_short``, default 0 %, no windfall). It is stale when at least ``stale_sessions`` sessions lie strictly
between its mark and the session [OURS: the open interval leaves one session of grace for publication].
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date, datetime, time

import numpy as np
import pandas as pd

from quant_lab.backtest.instruments import Disclosure
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar

__all__ = ["DelistingPolicy", "Disclosure", "UniverseRule", "members_hash"]


def members_hash(members) -> str:
    return hashlib.sha256("\n".join(sorted(members)).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DelistingPolicy:
    stale_sessions: int = 5
    return_long: float = -0.30
    return_short: float = 0.0

    @classmethod
    def from_sheet(cls, sheet) -> DelistingPolicy:
        d = sheet.universe.delisting
        return cls(d.stale_sessions, d.delisting_return.long, d.delisting_return.short)

    def exit_return(self, value: float) -> float:
        """The exit return for a position of signed ``value``: adverse to the position."""
        return self.return_long if value > 0 else self.return_short

    def is_stale(self, calendar: TradingCalendar, mark: date, session: date) -> bool:
        return calendar.sessions_strictly_between(mark, session) >= self.stale_sessions

    def stale_mask(self, calendar: TradingCalendar, marks: np.ndarray, session: date) -> np.ndarray:
        """``is_stale`` for an array of ``datetime64[D]`` marks before ``session`` (NaT, or a mark on or after
        the session, is never stale)."""
        days = calendar.session_days()
        s = np.datetime64(session, "D")
        # sessions strictly between m and s = hi - #(days <= m), with hi = #(days < s); at least n of them
        # iff #(days <= m) <= hi - n iff m < days[hi - n]: one threshold for every mark
        k = int(np.searchsorted(days, s, side="left")) - self.stale_sessions
        if k < 0:
            return np.zeros(marks.shape, dtype=bool)
        return marks < (min(days[k], s) if k < len(days) else s)


class UniverseRule:
    def __init__(self, kind: str, static: tuple[str, ...], source: str | None, series_id: str | None,
                 disclosures: tuple[Disclosure, ...]) -> None:  # fmt: skip
        self.kind, self.static, self.source, self.series_id = kind, static, source, series_id
        self.disclosures = disclosures

    @classmethod
    def from_sheet(cls, sheet, book, root_view) -> UniverseRule:
        u = sheet.universe
        if u.members is not None:
            df = root_view.series(u.members.source, u.members.series_id).df
            bad = df[~np.isfinite(df["value"].to_numpy(dtype=float))] if len(df) else df
            if len(bad):
                r = bad.iloc[0]
                raise QuantLabError(
                    "bad_member_value",
                    f"{u.members.source}:{u.members.series_id}: {len(bad)} non-finite membership value(s), first "
                    f"{r['entity']} {r['valid_date']}: use 1 for a member and 0 for an exit",
                )
            return cls("members", (), u.members.source, u.members.series_id, ())
        st = u.static
        ents = tuple(sorted(st.entities))
        if st.selected_at is not None:
            first: dict[str, pd.Timestamp] = {}
            for s in book.series:
                if s.role not in ("close", "level", "returns"):
                    continue
                df = root_view.series(s.source, s.series_id).df
                for e, k in df.groupby("entity")["known_at"].min().items():
                    first[e] = min(first.get(e, k), k)
            late = sorted(e for e in ents if e in first and first[e].to_pydatetime() > st.selected_at)
            if late:
                raise QuantLabError(
                    "selected_at_before_first_price",
                    f"universe.static.selected_at {st.selected_at.isoformat()} is before the first known price of "
                    f"{late}: the list could not have named them then; move selected_at or remove them",
                )
        disc: tuple[Disclosure, ...] = ()
        cal = TradingCalendar(sheet.schedule.calendar)
        start_instant = datetime.combine(sheet.period.start, time(0, 0), cal.tz)
        if st.selected_at is None or st.selected_at > start_instant:
            disc = (
                Disclosure(
                    "survivorship_static",
                    "a static universe without selected_at on or before period.start: it may hold only today's "
                    "survivors (ex-post metadata)",
                ),
            )
        return cls("static", ents, None, None, disc)

    def members(self, view, session: date) -> tuple[str, ...]:
        if self.kind == "static":
            return self.static
        p = view.panel(self.source, self.series_id, end=session)
        if p.empty:
            return ()
        arr = p.to_numpy(dtype=float)
        has = ~np.isnan(arr)
        last_row = (
            arr.shape[0] - 1 - np.argmax(has[::-1], axis=0)
        )  # each entity's latest row up to the session
        latest = arr[last_row, np.arange(arr.shape[1])]
        out = [e for e, v, h in zip(p.columns, latest, has.any(axis=0), strict=True) if h and v > 0]
        return tuple(sorted(str(e) for e in out))
