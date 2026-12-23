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

A price file that stops is not a wave of delistings: at a close where a share of at least
``universe.delisting.prices_stop_share`` (0.9) of a class's live names (a mark, not delisted, not stale at the
previous close) goes stale, the run is refused (``[prices_stop]``, ``prices_stop_check``); the same rule runs
before the run on the root view for data that ends before the period (``data_end_check``). Prints spaced at or
above ``stale_sessions`` (monthly data) are refused before the run (``[sparse_prints]``,
``sparse_prints_check``): every name would go stale between two prints.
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

__all__ = ["DelistingPolicy", "Disclosure", "UniverseRule", "class_prints", "data_end_check", "members_hash",
           "prices_stop_check", "sparse_prints_check"]  # fmt: skip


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


# --- a price file that stops, sparse prints -----------------------------------------------------------------


def _causes(stale: int, last: date) -> str:
    return (
        f"the price data ends or pauses at {last}; if these names trade on another calendar, a holiday there can "
        f"look like this; if prices are published {stale} sessions or more after their session, raise "
        f"stale_sessions; otherwise extend the data, end the period before {last}, or set prices_stop_share: null "
        "to book them as delistings"
    )


def prices_stop_error(
    cls: str, k: int, n: int, share: float, last: date, at: str, stale: int
) -> QuantLabError:
    return QuantLabError(
        "prices_stop",
        f"class {cls!r}: {k} of {n} live names (share {k / n:.2f}, prices_stop_share {share:g}) have no price "
        f"after {last} and are stale {at}: {_causes(stale, last)}",
    )


def prices_stop_check(live_prev: np.ndarray, stale_now: np.ndarray, classes, share: float | None,
                      session: date, marks: np.ndarray, stale: int) -> QuantLabError | None:  # fmt: skip
    """The run's check at one close: per class, the names live at the previous close (``live_prev``) that are stale
    now (``stale_now``); a share of at least ``share`` of them (one live name is enough) is ``[prices_stop]``.
    ``classes`` gives each code's class (None: not assigned), or a callable that does, ``marks`` the marks (``datetime64[D]``)."""
    if share is None:
        return None
    hit = live_prev & stale_now
    if not hit.any():
        return None
    if callable(classes):
        classes = classes()
    by: dict[str, list[int]] = {}
    for i, c in enumerate(classes):
        if c is not None and live_prev[i]:
            by.setdefault(c, []).append(i)
    for c in sorted(by):
        idx = np.asarray(by[c], dtype=np.intp)
        k, n = int(hit[idx].sum()), len(idx)
        if k and k / n >= share:
            last = marks[idx][hit[idx]].max().astype(date)
            return prices_stop_error(c, k, n, share, last, f"at the {session} close", stale)
    return None


def class_prints(view, book, end: date) -> dict[str, dict[str, np.ndarray]]:
    """Per class, each name's print sessions (indices into the calendar's sessions, sorted, unique): its value
    rows (close, level or return) visible at ``view``, on a session, on or before ``end``."""
    days = book.calendar.session_days()
    out: dict[str, dict[str, np.ndarray]] = {}
    for s in book.series:
        if s.role not in ("close", "level", "returns"):
            continue
        spec = book.classes[s.cls]
        df = view.series(s.source, s.series_id).df
        if spec.entities is not None:
            df = df[df["entity"].isin(spec.entities)]
        if df.empty:
            continue
        df = df[(df["valid_date"] <= end).to_numpy(dtype=bool)]
        df = df[book._session_mask(df["valid_date"])] if len(df) else df
        per = out.setdefault(s.cls, {})
        for e, g in df.groupby("entity", sort=True):
            at = np.unique(np.searchsorted(days, np.array(list(g["valid_date"]), dtype="datetime64[D]")))
            per[str(e)] = at
    return out


def _last_session(view, book, sheet) -> date | None:
    """The period's last session whose close is at or before ``view.as_of`` (a run cut short stops there)."""
    cal = book.calendar
    sessions = cal.sessions_in_range(sheet.period.start, sheet.period.end)
    while sessions and cal.close_utc(sessions[-1]) > view.as_of:
        sessions.pop()
    return sessions[-1] if sessions else None


def sparse_prints_check(view, book, sheet) -> QuantLabError | None:
    """``[sparse_prints]`` before the run: a class whose median print spacing (sessions from a print to the next,
    over every name's consecutive prints) leaves at least ``stale_sessions`` sessions without a price between
    prints: every name would go stale, and be closed as delisted, between two prints."""
    dl = sheet.universe.delisting
    end = _last_session(view, book, sheet)
    if end is None:
        return None
    for cls, per in sorted(class_prints(view, book, end).items()):
        steps = np.concatenate(
            [np.diff(a) for a in per.values() if len(a) > 1] or [np.zeros(0, dtype=np.intp)]
        )
        if not len(steps):
            continue
        spacing = int(np.ceil(np.median(steps)))  # a median between two spacings reads as the longer one
        if spacing - 1 >= dl.stale_sessions:
            return QuantLabError(
                "sparse_prints",
                f"class {cls!r}: prices print every {spacing} sessions (median over {len(per)} name(s)), so "
                f"{spacing - 1} sessions without a price lie between prints, at or above stale_sessions "
                f"{dl.stale_sessions}: every name would go stale between prints; set universe.delisting."
                f"stale_sessions to at least {spacing} and reuse_after_sessions above it",
            )
    return None


def data_end_check(view, book, sheet) -> QuantLabError | None:
    """``[prices_stop]`` before the run, on the root view: per class, the names whose last print is one session
    ``S`` with at least ``stale_sessions`` sessions strictly between ``S`` and the period's last session closed by
    ``view.as_of`` (a run cut short checks up to its root), against the
    names live at ``S`` (a print on or before it, the latest one not stale at it), as the run divides."""
    dl = sheet.universe.delisting
    if dl.prices_stop_share is None:
        return None
    cal = book.calendar
    days = cal.session_days()
    end = _last_session(view, book, sheet)
    if end is None:
        return None
    end_i = int(np.searchsorted(days, np.datetime64(end, "D")))
    start_i = int(np.searchsorted(days, np.datetime64(sheet.period.start, "D")))
    stale = dl.stale_sessions
    for cls, per in sorted(class_prints(view, book, end).items()):
        lasts = {e: int(a[-1]) for e, a in per.items() if len(a)}
        # stale at the period's last session, and gone stale inside the period
        cands = sorted({x for x in lasts.values() if end_i - x - 1 >= stale and x + stale + 1 >= start_i})
        for s_i in cands:
            k = sum(1 for x in lasts.values() if x == s_i)
            n = 0
            for a in per.values():
                j = int(np.searchsorted(a, s_i, side="right"))
                if j and s_i - int(a[j - 1]) - 1 < stale:
                    n += 1
            if n and k / n >= dl.prices_stop_share:
                return prices_stop_error(cls, k, n, dl.prices_stop_share, days[s_i].astype(date),
                                         "at the period's end", stale)  # fmt: skip
    return None
