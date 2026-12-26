"""The table of exits: why each share left the market, and the return its exit books.

A sheet may declare ``universe.delisting.exits``, a source of ``ExitRow`` (``sources.files.FileExits``). The table is
outcome data without a clock, so nothing but the booking of an exit reads it: the point-in-time view refuses the
source, and ``DelistingPolicy.exit_for`` is asked only at the close where the engine closes the position anyway. The
table changes the return of an exit, never its day.

A row serves the exit of its own entity whose last price is within ``match_sessions`` sessions of its ``exit_day`` (a
day that is not a session counts as the session before it). Two rows of one entity that one exit could both match
are refused, so a match is never ambiguous. The cases (``EXIT_CASES``):

- ``takeover_measured``, ``failure_measured``: the row's own return, for a long and a short alike; only when the row
  was measured from the price of the exit's last session;
- ``takeover_assumed``: ``exits.takeover_return``;
- ``failure_assumed``, ``unknown``, ``no_row`` (no row matches): the sheet's ``delisting_return``. A guess written in
  the table is never booked: the assumption stays one number in the sheet;
- ``move``: 0. The share went on trading elsewhere and the data lost it.

A row dated later than the last price by more than ``match_sessions`` says that the share still traded when our prices
had stopped: a hole in the data, not an exit. A complete run is refused before it starts (``holes_check``), since
booking the stop would turn an outage of ours into a loss.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from itertools import pairwise
from typing import Any

import numpy as np

from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.sources.base import ExitRow, ExitSource

__all__ = [
    "EXIT_CASES",
    "EXIT_GUESSES",
    "EXIT_NAMES_SHOWN",
    "EXIT_RETURN_LARGE",
    "ExitBooking",
    "ExitTable",
    "case_counts",
    "exit_disclosures",
    "exit_table",
    "exits_block",
    "gain_of",
    "holes_check",
    "rows_not_met",
]

EXIT_CASES = (
    "takeover_measured",
    "takeover_assumed",
    "failure_measured",
    "failure_assumed",
    "move",
    "unknown",
    "no_row",
)
EXIT_GUESSES = ("takeover_assumed", "failure_assumed", "unknown", "no_row")
"""The cases booked on an assumption of the sheet."""


@dataclass(frozen=True)
class ExitBooking:
    """What an exit books: the share, the session of its last price, the return, the case (``EXIT_CASES``) and the
    row used. ``day_differs``: a measured return was left out because it starts from another session's price."""

    entity: str
    mark: date
    ret: float
    case: str
    row: ExitRow | None = None
    day_differs: bool = False


class ExitTable:
    """The rows by entity, on a calendar (rows dated outside it are left out)."""

    def __init__(self, rows: Iterable[ExitRow], calendar: TradingCalendar, match_sessions: int) -> None:
        self.match_sessions = int(match_sessions)
        self._days = calendar.session_days().astype("datetime64[D]")
        self._by: dict[str, list[tuple[int, ExitRow]]] = {}
        rows = list(rows)
        days = np.array([r.exit_day for r in rows], dtype="datetime64[D]")
        at = np.searchsorted(self._days, days, side="right") - 1
        inside = (days >= self._days[0]) & (days <= self._days[-1])
        for r, p, ok in zip(rows, at.tolist(), inside.tolist(), strict=True):
            if ok:
                self._by.setdefault(r.entity, []).append((p, r))
        for e, rs in self._by.items():
            rs.sort(key=lambda x: (x[0], x[1].exit_day))
            for (p, a), (q, b) in pairwise(rs):
                if q - p <= 2 * self.match_sessions:
                    raise QuantLabError(
                        "exit_rows_too_close",
                        f"{e!r} leaves on {a.exit_day} and on {b.exit_day}, {q - p} session(s) apart: with "
                        f"match_sessions {self.match_sessions} one exit could match both; keep the right row, or "
                        "lower universe.delisting.exits.match_sessions",
                    )

    def __len__(self) -> int:
        return sum(len(v) for v in self._by.values())

    @property
    def entities(self) -> frozenset[str]:
        return frozenset(self._by)

    def rows(self, entity: str) -> tuple[ExitRow, ...]:
        return tuple(r for _, r in self._by.get(entity, ()))

    def position(self, d: date) -> int:
        """The place in the calendar of the session on or before ``d``."""
        return int(np.searchsorted(self._days, np.datetime64(d, "D"), side="right")) - 1

    def session_of(self, d: date) -> date:
        """The session on or before ``d``."""
        return self.session_at(self.position(d))

    def session_at(self, position: int) -> date:
        return self._days[position].astype(date)

    def match(self, entity: str, mark: date) -> ExitRow | None:
        """The row of ``entity`` within ``match_sessions`` sessions of ``mark``, if any."""
        rows = self._by.get(entity)
        if not rows:
            return None
        m = self.position(mark)
        return next((r for p, r in rows if abs(p - m) <= self.match_sessions), None)


def exit_table(sheet, catalog, calendar: TradingCalendar | None = None) -> ExitTable | None:
    """The table a sheet declares, read from ``catalog`` (None without one): ``[not_an_exit_table]`` for a source
    of another kind, ``[exit_rows_too_close]``, and the source's own refusals."""
    spec = sheet.universe.delisting.exits
    if spec is None:
        return None
    src = catalog.get(spec.source)
    if not isinstance(src, ExitSource):
        raise QuantLabError(
            "not_an_exit_table",
            f"source {spec.source!r} is not a table of exits: declare it with kind files, name exits",
        )
    cal = calendar if calendar is not None else TradingCalendar(sheet.schedule.calendar)
    return ExitTable(src.exit_rows(), cal, spec.match_sessions)


# --- a hole in the prices ------------------------------------------------------------------------------------


def _universe_names(view, sheet, end: date) -> set[str]:
    """The names the universe can hold by ``end``: the static list, or who was ever a member."""
    u = sheet.universe
    if u.static is not None:
        return set(u.static.entities)
    df = view.series(u.members.source, u.members.series_id).df
    df = df[(df["value"] > 0).to_numpy(dtype=bool) & (df["valid_date"] <= end).to_numpy(dtype=bool)]
    return set(df["entity"].astype(str))


def _price_positions(view, book, names: set[str], end: date) -> dict[str, tuple[np.ndarray, bool]]:
    """Per name of ``names``, the sorted calendar positions of its prices up to ``end``, and whether a long gap makes
    its id a new instrument."""
    days = book.calendar.session_days()
    out: dict[str, tuple[np.ndarray, bool]] = {}
    for s in book.series:
        if s.role not in ("close", "level", "returns"):
            continue
        spec = book.classes[s.cls]
        df = view.series(s.source, s.series_id).df
        wanted = names if spec.entities is None else names & set(spec.entities)
        df = df[df["entity"].isin(wanted) & (df["valid_date"] <= end).to_numpy(dtype=bool)]
        for e, d in df.groupby("entity")["valid_date"]:
            at = np.searchsorted(days, np.array(sorted(set(d)), dtype="datetime64[D]"), side="right") - 1
            out[str(e)] = (np.unique(at), spec.resume_beyond_bound == "new_instrument")
    return out


def holes_check(view, book, sheet, table: ExitTable) -> None:
    """Refuse (``[exit_after_prices_stop]``) a complete run in which a share of the universe would be booked as gone
    although a row of the table dates its last trade more than ``match_sessions`` sessions after its last price.
    ``view`` is the root view: a run cut short does not ask, since the prices after its cut are not a hole. Whatever
    the row's reason, it says the share still traded; a stop whose prices come back is undone and not refused."""
    dl, cal = sheet.universe.delisting, book.calendar
    sessions = cal.sessions_in_range(sheet.period.start, sheet.period.end)
    first, last = table.position(sessions[0]), table.position(sessions[-1])
    names = table.entities & _universe_names(view, sheet, sessions[-1])
    holes = []
    for e, (at, restarts) in sorted(_price_positions(view, book, names, sessions[-1]).items()):
        rows = [(table.position(r.exit_day), r) for r in table.rows(e)]
        for p, nxt in zip(at.tolist(), [*at.tolist()[1:], None], strict=True):
            if nxt is not None and (not restarts or nxt - p - 1 < dl.reuse_after_sessions):
                continue  # prices come back under the same life: no exit stands here
            if not first <= p + dl.stale_sessions + 1 <= last:
                continue  # the exit is not booked in this run
            if any(abs(q - p) <= table.match_sessions for q, _ in rows):
                continue
            later = [(q, r) for q, r in rows if q > p and (nxt is None or q < nxt)]
            if later:
                q, r = later[0]
                holes.append((e, table.session_at(p), r.exit_day, q - p))
    if not holes:
        return
    shown = "; ".join(
        f"{e} (last price {a}, last traded {b}, {k} sessions missing)"
        for e, a, b, k in holes[:EXIT_NAMES_SHOWN]
    )
    more = f"; and {len(holes) - EXIT_NAMES_SHOWN} more" if len(holes) > EXIT_NAMES_SHOWN else ""
    raise QuantLabError(
        "exit_after_prices_stop",
        f"{len(holes)} share(s) still traded, by the table of exits, more than {table.match_sessions} sessions after "
        f"their last price: {shown}{more}. This is a hole in the prices, not an exit: booking it would invent a loss. "
        "Fill the missing prices; or correct exit_day, the last session traded and not the legal delisting date; or "
        "leave the share out of the universe",
    )


# --- what a run says of its exits ----------------------------------------------------------------------------

EXIT_RETURN_LARGE = 0.5
"""A measured takeover return beyond this size is disclosed (``exit_return_large``): holders were already paid close
to the last price, so it is likely a percent written as a decimal [OURS]."""
EXIT_NAMES_SHOWN = 5
"""How many shares a disclosure on exits names (the first, sorted)."""


def _names(items: Iterable[str]) -> str:
    items = sorted(set(items))
    more = len(items) - EXIT_NAMES_SHOWN
    return ", ".join(items[:EXIT_NAMES_SHOWN]) + (f" and {more} more" if more > 0 else "")


def _pct(x: float) -> str:
    return f"{100.0 * x:+.1f} %"


def case_counts(exits: Iterable[Any]) -> dict[str, int]:
    """How many ``accounting.BookedExit`` of each case, every case listed."""
    out = dict.fromkeys(EXIT_CASES, 0)
    for x in exits:
        out[x.booking.case] += 1
    return out


def rows_not_met(
    table: ExitTable,
    stopped: Mapping[str, Iterable[date]],
    known: Iterable[str],
    start: date,
    last_close: date,
    stale_sessions: int,
) -> list[ExitRow]:
    """The takeover and failure rows, dated from ``start`` on, of the shares ``known`` to the run whose prices do not
    stop near the row's day: a wrong day, or a share that went on trading. ``stopped`` gives each share's last price
    days at which it went stale, held or not. A row the closes up to ``last_close`` cannot decide is left out; so is
    a move, whose share normally goes on trading."""
    out, end = [], table.position(last_close)
    k = table.match_sessions
    for e in sorted(table.entities & set(known)):
        at = [table.position(d) for d in stopped.get(e, ())]
        for r in table.rows(e):
            p = table.position(r.exit_day)
            if (
                r.reason not in ("takeover", "failure")
                or r.exit_day < start
                or p + k + stale_sessions + 1 > end
            ):
                continue
            if not any(abs(p - q) <= k for q in at):
                out.append(r)
    return out


def exit_disclosures(policy, exits: list, known: Iterable[str], not_met: list[ExitRow],
                     waiting: list[str]) -> list[tuple[str, str, int]]:  # fmt: skip
    """The run's disclosures on its exits under a table, as ``(code, message, count)``. ``waiting``: the shares still
    held at their last price at the end, whose prices stopped near a row of the table."""
    n, t = case_counts(exits), policy.table
    known = set(known)
    here = sum(len(t.rows(e)) for e in t.entities & known)
    out = [(
        "exit_table_used", (f"the table of exits has {len(t)} row(s), {here} for the shares of this run; "
        f"{len(exits) - n['no_row']} of the {len(exits)} exit(s) booked found a row. It says today what became of each "
        "share: it is read only when an exit is booked, and the point-in-time view does not serve it to a model"), here,
    )]  # fmt: skip
    single = n["failure_assumed"] + n["unknown"] + n["no_row"]
    if single:
        out.append((
            "delisting_return_used", (f"{single} exit(s) closed at the declared single value (long {policy.return_long}, "
            f"short {policy.return_short}), a guess: {n['no_row']} without a row, {n['unknown']} unknown, "
            f"{n['failure_assumed']} failure(s) whose return was not measured"), single,
        ))  # fmt: skip

    def those(code: str, message: str, names: list[str]) -> None:
        if names:
            out.append((code, f"{len(names)} {message}: {_names(names)}", len(names)))

    those("exit_takeover_assumed", f"takeover(s) booked at takeover_return (long {policy.takeover_long}, short "
          f"{policy.takeover_short}), a guess",
          [x.booking.entity for x in exits if x.booking.case == "takeover_assumed"])  # fmt: skip
    those("exit_moved", "share(s) moved to another market and the data lost them there: closed at the last price; "
          "complete the prices or chain the ids", [x.booking.entity for x in exits if x.booking.case == "move"])  # fmt: skip
    those("exit_day_differs", "measured return(s) left out because the row's exit_day is not the last price's session "
          "(the return starts from another price); the reason's assumption is booked instead",
          [x.booking.entity for x in exits if x.booking.day_differs])  # fmt: skip
    those("exit_return_large", f"measured takeover return(s) beyond {EXIT_RETURN_LARGE:.0%} (a percent written as a "
          "decimal?)", [x.booking.entity for x in exits if x.booking.case == "takeover_measured"
                        and abs(x.booking.ret) > EXIT_RETURN_LARGE])  # fmt: skip
    those("exit_rows_unmatched", "takeover or failure row(s) name a share whose prices do not stop near that day (a "
          "wrong day, or it went on trading), not used", [f"{r.entity} {r.exit_day}" for r in not_met])  # fmt: skip
    those("exit_not_booked_yet", "share(s) still held at the last price although the prices stopped and the table has "
          "a row: the data end before the exit is booked", waiting)  # fmt: skip
    return out


def gain_of(run) -> dict[str, Any]:
    """A run's compounded gain a year and final equity (``None`` and 0 when bankrupt under ``on_bankrupt: stop``)."""
    from quant_lab.backtest.inference import metrics_cut
    from quant_lab.backtest.metrics import performance_metrics

    eq, _ = metrics_cut(run)
    m = performance_metrics(eq, initial_equity=float(run.result_inputs["initial_equity"]))
    b = run.bankruptcy
    return {
        "compounded": m["cagr"],
        "final_equity": float(run.equity["attribution"].iloc[-1]) if len(run.equity) else None,
        "bankrupt_session": None if b is None else b.session.isoformat(),
    }


def exits_block(res) -> dict[str, Any] | None:
    """The result's ``exits`` (None when the sheet declares no table)."""
    policy = res.result_inputs.get("policy")
    if policy is None or policy.table is None:
        return None
    n = case_counts(res.exits)
    names = [
        {
            "entity": x.booking.entity,
            "last_price": x.booking.mark.isoformat(),
            "booked": x.session.isoformat(),
            "side": "long" if x.value > 0 else "short",
            "case": x.booking.case,
            "return": x.booking.ret,
            "source": None if x.booking.row is None else x.booking.row.source,
            "reversed": x.reversed,
        }
        for x in res.exits
    ]
    out = {
        "booked": len(res.exits),
        "by_case": n,
        "guesses": sum(n[c] for c in EXIT_GUESSES),
        "reversed": sum(x.reversed for x in res.exits),
        "names": names,
        "gain": gain_of(res) if res.exits_at_single_value is not None else None,
        "single_value": res.exits_at_single_value,
    }
    out["text"] = _text(out, policy)
    return out


def _count(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _text(b: Mapping[str, Any], policy) -> str:
    total, n = b["booked"], b["by_case"]
    if not total:
        return "A table of exits is declared; no share held left the market."
    parts = []
    t, f = n["takeover_measured"], n["failure_measured"]
    if t + f:
        what = ", ".join(_count(k, w) for k, w in ((t, "takeover"), (f, "failure")) if k)
        parts.append(f"{t + f} at a measured return ({what})")
    if n["move"]:
        parts.append(f"{n['move']} moved to another market")
    if b["guesses"]:
        parts.append(f"{b['guesses']} on an assumption")
    text = f"{_count(total, 'exit')} of shares held: {', '.join(parts)}."
    if b["reversed"]:
        text += f" {b['reversed']} undone since: prices came back."
    if b["single_value"] is None:
        return text

    def gain(g: Mapping[str, Any]) -> str:
        return "not defined (the capital fell to zero)" if g["compounded"] is None else _pct(g["compounded"])

    return (
        f"{text} Gain a year: {gain(b['gain'])}; with the same predictions and every exit at the single value (long "
        f"{_pct(policy.return_long)}, short {_pct(policy.return_short)}): {gain(b['single_value'])}."
    )
