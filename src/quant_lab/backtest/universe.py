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
``return_short``, default 0 %, no windfall), or at the return a declared table of exits gives it (``exit_for``,
``quant_lab.backtest.exits``). It is stale when at least ``stale_sessions`` sessions lie strictly
between its mark and the session [OURS: the open interval leaves one session of grace for publication].

A price file that stops is not a wave of delistings: when, within a window of ``stale_sessions + 1`` closes, a share of
at least the class's ``prices_stop_share`` (its own, else ``universe.delisting.prices_stop_share``, 0.9) of the
names live at the window's start goes stale, the run is refused (``[prices_stop]``, ``StopWindow``,
``prices_stop_check``). ``pre_run_checks`` replays the same rule before the run on the root view, close by close on
the prints known by each close, so a run is refused before its ledger entry; it also refuses a class whose prices
all stop before the period and names whose own print spacing is sparse (``[sparse_prints]``), and discloses names
stopping together, sparse names below the share and forward-filled ends.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from datetime import date, datetime, time

import numpy as np
import pandas as pd

from quant_lab.backtest.exits import ExitBooking, ExitTable
from quant_lab.backtest.instruments import Disclosure
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar

__all__ = ["DelistingPolicy", "Disclosure", "StopWindow", "UniverseRule", "class_prints",
           "class_share", "members_hash", "pre_run_checks", "prices_stop_check"]  # fmt: skip


def members_hash(members) -> str:
    return hashlib.sha256("\n".join(sorted(members)).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DelistingPolicy:
    stale_sessions: int = 5
    return_long: float = -0.30
    return_short: float = 0.0
    takeover_long: float = 0.0
    takeover_short: float = 0.0
    table: ExitTable | None = None

    @classmethod
    def from_sheet(cls, sheet, table: ExitTable | None = None) -> DelistingPolicy:
        """The sheet's policy; ``table`` is its table of exits (``exits.exit_table``), without which every exit is
        booked at ``delisting_return``."""
        d = sheet.universe.delisting
        out = cls(d.stale_sessions, d.delisting_return.long, d.delisting_return.short)
        if table is None or d.exits is None:
            return out
        t = d.exits.takeover_return
        return replace(out, takeover_long=t.long, takeover_short=t.short, table=table)

    def exit_return(self, value: float) -> float:
        """The exit return for a position of signed ``value``: adverse to the position."""
        return self.return_long if value > 0 else self.return_short

    def exit_for(self, entity: str, mark: date, value: float) -> ExitBooking:
        """What the exit of ``entity``, last priced at ``mark``, books on a position of signed ``value``, and why.
        A row's own return is booked when it was measured from the price of ``mark``; any other takeover books
        ``takeover_return``, a move nothing, and the rest ``exit_return``."""
        row = self.table.match(entity, mark) if self.table is not None else None
        if row is None:
            return ExitBooking(entity, mark, self.exit_return(value), "no_row")
        if row.reason == "move":
            return ExitBooking(entity, mark, 0.0, "move", row)
        if row.reason == "unknown":
            return ExitBooking(entity, mark, self.exit_return(value), "unknown", row)
        measured = row.basis == "measured"
        if measured and self.table.session_of(row.exit_day) == mark:
            return ExitBooking(entity, mark, float(row.ret), f"{row.reason}_measured", row)
        if row.reason == "takeover":
            r = self.takeover_long if value > 0 else self.takeover_short
        else:
            r = self.exit_return(value)
        return ExitBooking(entity, mark, r, f"{row.reason}_assumed", row, day_differs=measured)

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

SHOWN = 5


def class_share(book, cls: str, sheet) -> float | None:
    """The price-stop share of a class: its own ``prices_stop_share`` (``off``: none), else the universe's."""
    own = getattr(book.classes[cls], "prices_stop_share", None)
    if own == "off":
        return None
    return float(own) if own is not None else sheet.universe.delisting.prices_stop_share


def _causes(last: date, raise_to: int | None = None) -> str:
    first = (
        f"raise universe.delisting.stale_sessions to {raise_to} (the longest stretch these names went without a "
        "known price before printing again, a publication lag included); or: "
        if raise_to is not None
        else ""
    )
    return first + (
        f"the price data ends or pauses at {last}; if these names trade on another calendar, a holiday there can "
        "look like this; if prices are published sessions after their session, the lag adds to the sessions "
        "without a price: raise stale_sessions; if the names print sparsely for part of the period (monthly, then "
        "daily), their print spacing there exceeds stale_sessions: raise it to that spacing; otherwise extend the "
        f"data, end the period before {last}, or set prices_stop_share: null (or off on the class) to book them as "
        "delistings"
    )


def prices_stop_error(cls: str, k: int, n: int, share: float, last: date, at: str,
                      raise_to: int | None = None) -> QuantLabError:  # fmt: skip
    """``[prices_stop]``; ``raise_to``, when the names printed again, the ``stale_sessions`` that keeps them live
    (first in the message, and in ``err.fix``)."""
    err = QuantLabError(
        "prices_stop",
        f"class {cls!r}: {k} of {n} live names (share {k / n:.2f}, prices_stop_share {share:g}) went stale "
        f"{at}, the newest with prices on {last}: {_causes(last, raise_to)}",
    )
    err.fix = (
        f"raise universe.delisting.stale_sessions to {raise_to}; " if raise_to is not None else ""
    ) + "extend the data, end the period earlier, or set universe.delisting.prices_stop_share: null"
    return err


class StopWindow:
    """The rolling price-stop rule shared by the run and the pre-run scan: at each close, per class, the names
    live at the close ``stale_sessions + 1`` closes back (a mark, not stale; a name first printed or first known
    since is not counted) against those of them that went stale since; a share of at least the class's
    ``prices_stop_share`` is ``[prices_stop]``. A stop staggered over a few sessions, or ids renamed with their
    history backfilled after the stop (or with no gap), fall in one window. Not caught: a rename whose new ids were
    live before the stop (their history known all along, or one session of overlap): the class then counts both
    sets, and half of it stopping looks like a wave of delistings (``names_stopped_together`` discloses it). The
    denominator is the class of the table (its instrument class), not the universe."""

    def __init__(self, stale_sessions: int) -> None:
        # the window spans stale_sessions + 1 closes: a name that prints on its last session goes stale
        # stale_sessions + 1 closes later, so a name replaced the next session is still live at the window's start
        # (derived from the stale rule, not a parameter)
        self.width = stale_sessions + 1
        self._live: list[np.ndarray] = []  # live at each close (by code), the oldest first
        self._newly: list[np.ndarray] = []  # went stale at each close

    @staticmethod
    def _pad(a: np.ndarray, n: int) -> np.ndarray:
        return a if len(a) >= n else np.concatenate([a, np.zeros(n - len(a), dtype=bool)])

    def step(self, live_before: np.ndarray, live_now: np.ndarray, stale_now: np.ndarray) -> tuple:
        """Record a close (``live_before``: live at the previous close); returns (start, hit): the names live at
        the window's start and those of them stale at some close since."""
        n = len(live_now)
        if not self._live:
            self._live.append(self._pad(live_before, n))
        self._live.append(self._pad(live_now, n))
        self._newly.append(self._pad(live_before, n) & stale_now)
        if len(self._newly) > self.width:
            self._newly.pop(0)
            self._live.pop(0)
        start = self._pad(self._live[0], n)
        hit = np.zeros(n, dtype=bool)
        for x in self._newly:
            hit |= self._pad(x, n)
        return start, hit & start


def prices_stop_check(start: np.ndarray, hit: np.ndarray, classes, shares, session: date,
                      marks: np.ndarray) -> QuantLabError | None:  # fmt: skip
    """``[prices_stop]`` at one close from a ``StopWindow`` step: per class, ``hit`` among ``start``. ``classes``
    gives each code's class (None: not assigned), or a callable that does; ``shares`` maps a class to its share
    (None: off); ``marks`` the marks (``datetime64[D]``)."""
    if not hit.any():
        return None
    if callable(classes):
        classes = classes()
    by: dict[str, list[int]] = {}
    for i, c in enumerate(classes):
        if c is not None and i < len(start) and start[i]:
            by.setdefault(c, []).append(i)
    for c in sorted(by):
        share = shares(c)
        if share is None:
            continue
        idx = np.asarray(by[c], dtype=np.intp)
        k, n = int(hit[idx].sum()), len(idx)
        if k and k / n >= share:
            last = marks[idx][hit[idx]].max().astype(date)
            return prices_stop_error(c, k, n, share, last, f"within the {session} close's window")
    return None


def class_prints(view, book, end: date) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Per class, each name's value prints visible at ``view``, on a session, on or before ``end``: (session
    indices into the calendar's sessions, sorted and unique; the instant each was first known, ns; the latest value
    of each)."""
    days = book.calendar.session_days()
    out: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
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
        if df.empty:
            continue
        di = np.searchsorted(days, np.array(list(df["valid_date"]), dtype="datetime64[D]"))
        kn = df["known_at"].dt.tz_convert(None).to_numpy().astype("datetime64[ns]").view("int64")
        val = df["value"].to_numpy(dtype=float)
        ent = df["entity"].to_numpy()
        order = np.lexsort((kn, di, ent))
        di, kn, val, ent = di[order], kn[order], val[order], ent[order]
        cut = np.flatnonzero(ent[1:] != ent[:-1]) + 1
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(ent)], strict=True):
            d_, k_, v_ = di[a:b], kn[a:b], val[a:b]
            u, first = np.unique(
                d_, return_index=True
            )  # sorted by date then known: the first row is the first
            last = np.r_[first[1:], len(d_)] - 1  # ... and the last row of each date its latest version
            per[str(ent[a])] = (u, k_[first], v_[last])
    return out


def _sparse(cls: str, per: dict, stale: int, share: float,
            lag: dict[str, int] | None = None) -> tuple[QuantLabError | None, Disclosure | None]:  # fmt: skip
    """Per name, the median spacing of its prints; names whose median leaves at least ``stale`` sessions without a
    price between prints are sparse. A share of sparse names of at least ``share`` (the class's price-stop share,
    else ``universe.delisting.sparse_share``) is ``[sparse_prints]``; fewer are disclosed (``sparse_names``)."""
    spaced = {e: np.diff(a[0]) for e, a in per.items() if len(a[0]) > 1}
    if not spaced:
        return None, None
    sparse = sorted(e for e, g in spaced.items() if int(np.ceil(np.median(g))) - 1 >= stale)
    if not sparse:
        return None, None
    longest = max(int(spaced[e].max()) for e in sparse)
    late = max((lag or {}).get(e, 0) for e in sparse)
    names = ", ".join(sparse[:SHOWN])
    if len(sparse) / len(spaced) >= share:
        err = QuantLabError(
            "sparse_prints",
            f"class {cls!r}: {len(sparse)} of {len(spaced)} names print sparsely, every "
            f"{int(np.ceil(np.median([np.median(spaced[e]) for e in sparse])))} sessions (each name's median spacing leaves "
            f"at least stale_sessions {stale} sessions without a price between prints: {names}): every such name "
            f"would go stale between prints; set universe.delisting.stale_sessions to at least {longest + late} (the "
            f"longest spacing {longest} plus the publication lag {late}) and reuse_after_sessions at least 2 above it",
        )
        err.fix = (
            f"raise universe.delisting.stale_sessions to {longest + late} and reuse_after_sessions to "
            f"{longest + late + 2} or more"
        )
        return err, None
    return None, Disclosure(
        "sparse_names", f"class {cls!r}: {len(sparse)} of {len(spaced)} names print sparsely (median spacing at or "
        f"above stale_sessions {stale}: {names}); they go stale between prints", len(sparse))  # fmt: skip


def _last_close_index(view, book, sheet) -> list[tuple[int, int]]:
    """The period's sessions closed by ``view.as_of``: (session index into the calendar's sessions, close ns)."""
    cal = book.calendar
    sessions = cal.sessions_in_range(sheet.period.start, sheet.period.end)
    days = cal.session_days()
    out = []
    for d in sessions:
        c = cal.close_utc(d)
        if c > view.as_of:
            break
        out.append((int(np.searchsorted(days, np.datetime64(d, "D"))), int(pd.Timestamp(c).value)))
    return out


def _raise_to(mark: np.ndarray, sess: np.ndarray, has: np.ndarray, cols: np.ndarray, t: int) -> int | None:
    """The ``stale_sessions`` that keeps the names ``cols`` live through their stretch without a known price at
    close ``t``: one more than the longest such stretch, when each of them prints again later; else None (the data
    ends: no stale_sessions keeps them)."""
    best = 0
    for j in cols.tolist():
        later = np.maximum.accumulate(mark[::-1, j])[::-1]
        if later[t] <= mark[t, j]:
            return None
        gap = (sess[:, 0] - mark[:, j] - 1)[has[:, j] & (mark[:, j] < later)]
        best = max(best, int(gap.max()) if gap.size else 0)
    return best + 1


def _lags(prints: dict, book) -> dict[str, dict[str, int]]:
    """Per class and name, the longest publication lag of its prints in sessions: from a print's session to the
    first session whose close is at or after the instant it was first known."""
    cal = book.calendar
    days = cal.session_days()
    allidx = [a[0] for per in prints.values() for a in per.values() if len(a[0])]
    if not allidx:
        return {}
    lo = int(min(x.min() for x in allidx))
    hi = min(int(max(x.max() for x in allidx)) + 260, len(days) - 1)
    closes = np.array([pd.Timestamp(cal.close_utc(days[i].astype(date))).value for i in range(lo, hi + 1)],
                      dtype=np.int64)  # fmt: skip
    out: dict[str, dict[str, int]] = {}
    for cls, per in prints.items():
        for e, (d_, k_, _) in per.items():
            at = np.searchsorted(closes, k_, side="left") + lo
            out.setdefault(cls, {})[e] = int(max(0, (at - d_).max())) if len(d_) else 0
    return out


def pre_run_checks(view, book, sheet) -> tuple[QuantLabError | None, list[Disclosure]]:
    """Before the run, on the root view: ``[sparse_prints]`` per name, then the run's price-stop rule replayed at
    every period close on the prints known by each close (``StopWindow``, publication lags included), a class whose
    names all stop before the period, and forward-filled prices at the data's end (identical values for more than
    ``stale_sessions`` sessions to the end: disclosed, never refused, since a flat synthetic or illiquid series
    looks the same). Returns the first
    refusal and the disclosures (``names_stopped_together``, ``sparse_names``, ``constant_prints_at_end``)."""
    dl = sheet.universe.delisting
    stale = dl.stale_sessions
    together_min = dl.names_stopped_together
    closes = _last_close_index(view, book, sheet)
    if not closes:
        return None, []
    days = book.calendar.session_days()
    end = days[closes[-1][0]].astype(date)
    prints = class_prints(view, book, end)
    notes: list[Disclosure] = []
    lags = _lags(prints, book)
    for cls, per in sorted(prints.items()):
        own = class_share(book, cls, sheet)
        err, note = _sparse(cls, per, stale, own if own is not None else dl.sparse_share, lags.get(cls))
        if err is not None:
            return err, notes
        if note is not None:
            notes.append(note)
    ci = np.array([c[0] for c in closes], dtype=np.int64)
    cns = np.array([c[1] for c in closes], dtype=np.int64)
    for cls, per in sorted(prints.items()):
        share = class_share(book, cls, sheet)
        names = sorted(per)
        if not names:
            continue
        # each name's mark at each close: the newest session among the prints known by then
        mark = np.full((len(closes) + 1, len(names)), -1, dtype=np.int64)
        prev_close = (
            int(pd.Timestamp(book.calendar.close_utc(days[ci[0] - 1].astype(date))).value) if ci[0] else 0
        )
        at = np.r_[prev_close, cns]
        for j, e in enumerate(names):
            d_, k_, _ = per[e]
            o = np.argsort(k_, kind="stable")
            run = np.maximum.accumulate(d_[o])
            pos = np.searchsorted(k_[o], at, side="right") - 1
            mark[:, j] = np.where(pos >= 0, run[np.maximum(pos, 0)], -1)
        sess = np.r_[ci[0] - 1, ci][:, None]
        has = mark >= 0
        stale_m = has & (sess - mark - 1 >= stale)
        live = has & ~stale_m
        if not live.any() and has[-1].any():
            last = days[int(mark[-1].max())].astype(date)
            return QuantLabError(
                "prices_stop",
                f"class {cls!r}: no name has a price within stale_sessions {stale} of any close of the period (the "
                f"newest price is on {last}, before the period): {_causes(last)}",
            ), notes
        win = StopWindow(stale)
        together = 0
        example = None
        for t in range(1, len(closes) + 1):
            start, hit = win.step(live[t - 1], live[t], stale_m[t])
            newly = live[t - 1] & stale_m[t]
            if newly.sum() >= together_min:
                vals, counts = np.unique(mark[t][newly], return_counts=True)
                if counts.max() >= together_min:
                    together += 1
                    example = example or (int(counts.max()), days[int(vals[np.argmax(counts)])].astype(date),
                                          days[ci[t - 1]].astype(date))  # fmt: skip
            if share is None or not start.any():
                continue
            k, n = int(hit.sum()), int(start.sum())
            if k and k / n >= share:
                last = days[int(mark[t][hit].max())].astype(date)
                return prices_stop_error(cls, k, n, share, last,
                                         f"within the {days[ci[t - 1]].astype(date)} close's window",
                                         _raise_to(mark, sess, has, np.flatnonzero(hit), t)), notes  # fmt: skip
        if together:
            k_, last, at_ = example
            notes.append(Disclosure(
                "names_stopped_together", f"class {cls!r}: on {together} close(s), at least {together_min} "
                f"names went stale with one last price (first: {k_} names on {last}, stale at the {at_} close): a "
                "file or a feed that stops for part of a class?", together))  # fmt: skip
        if book.classes[cls].kind != "return":
            flat = []
            for j, e in enumerate(names):
                d_, _, v_ = per[e]
                if (
                    not live[-1, j] or len(v_) < 2 or (v_ == v_[0]).all()
                ):  # a series that never moved: not a fill
                    continue
                same = v_ == v_[-1]
                k = len(v_) - (int(np.flatnonzero(~same)[-1]) + 1 if (~same).any() else 0)
                if k >= 2 and d_[-1] - d_[len(d_) - k] > stale:
                    flat.append(e)
            if flat:
                notes.append(Disclosure(
                    "constant_prints_at_end", f"class {cls!r}: {len(flat)} live name(s) print one identical value for "
                    f"more than stale_sessions {stale} sessions to the end (forward-filled?): {', '.join(flat[:SHOWN])}",
                    len(flat)))  # fmt: skip
    return None, notes
