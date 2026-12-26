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
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from itertools import pairwise

import numpy as np

from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.sources.base import ExitRow, ExitSource

__all__ = ["EXIT_CASES", "EXIT_GUESSES", "ExitBooking", "ExitTable", "exit_table"]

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
        for r in rows:
            if self._days[0] <= np.datetime64(r.exit_day, "D") <= self._days[-1]:
                self._by.setdefault(r.entity, []).append((self.position(r.exit_day), r))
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
        return self._days[self.position(d)].astype(date)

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
