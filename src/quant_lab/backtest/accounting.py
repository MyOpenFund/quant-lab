"""One cash ledger: positions, marks and corrections, grown late entries, interest, borrow, financing, costs,
delisting, and two curves.

Each entity has a value ``V``, a synthetic level ``L`` (1.0 at its first mark) and units ``u = V / L``.

- ``NewMark``: ``V <- V R``, ``L <- L R``.
- ``MarkCorrection``: ``V <- V ratio``, ``L <- L ratio``. A fill at the mark is re-priced at constant units
  (``fills_repriced``): with ``tau`` the signed value and ``|tau|`` the absolute values traded at the mark (two
  fills of one session kept apart), ``c`` the class's cost, ``d = tau (ratio - 1)`` and ``dc = |tau| (ratio -
  1) c / 1e4``, ``cash -= d + dc`` in the ``repricing`` leg; the P&L at the mark is ``V_into(m) (ratio - 1) -
  dc``. The stored fill is scaled (``tau <- tau ratio``), so corrections compound. ``ratio`` is the level's
  (``R_new / R_old`` of the segment ending at the mark, see ``instruments``). A delisted holding's corrected
  stale mark scales its exit value (``V_exit (ratio - 1)`` P&L of the mark, its exit return's share P&L of the
  delisting session) and re-prices a fill there the same way. A re-pricing above ``REPRICING_LARGE_SHARE`` of
  the equity is counted ``repricing_large``.
- ``OlderCorrection`` (a session ``s`` older than the mark, ``carried_to`` the end of the booked segment from
  ``s``): the held-through value telescoped at ``carried_to``, so ``V`` and ``L`` do not change. A fill at ``s``
  is re-priced as above, ``-d`` attributed to ``carried_to`` (the growth that carried the phantom gain), ``-dc``
  to ``s``; ``x = V_into(s) (ratio - 1)`` moves in the attribution from ``carried_to`` to ``s`` (no cash); the
  booked level and ``V_after`` at ``s`` are scaled by ``ratio``. Not re-priced: a return class (its corrections
  are segment deltas: ``ratio`` is ``None``). Interest, financing and borrow on the cash difference between the
  fill and the correction are not back-accrued [OURS]. With ``after != 1`` (a dividend in the growth booked at
  ``s``) the level from ``carried_to`` on moves by ``after``: ``_rescale``. A corrected exit mark of a delisting
  since resumed moves the exit return's share from the resume to the delisting session; a corrected resume
  print moves the reversal booked there by ``h (ratio - 1)``, ``h`` the value held at the resume (in both
  correction paths).
- ``SegmentDelta`` (a late action or a late return): ``cash += V_after(a) delta L(c) / L(b)``, attributed to its
  session; ``c`` is the current mark while the position stayed open since ``b``, else the session it closed.
- A trade of ``units`` at the fill session: ``tau = units L``; ``cash -= tau + |tau| cost_bp / 1e4``.
- Accrual at a session close on the balances carried into it, over calendar days (actual/365): positive cash
  earns the rate; negative cash pays the rate plus ``spread_bp``; shorts pay ``borrow_bp`` on ``|V|``.
- Delisting: ``cash += V (1 + r)`` with ``r`` the policy's ``exit_for`` (``universe``), ``V = 0``; the entity is provisional and its next mark books
  the reversal ``V_exit R - V_exit (1 + exit_return)``.

A separate tally ``E`` adds every P&L entry; ``check_identity`` requires ``|cash + sum V - E| <=
IDENTITY_TOL max(1, |E|, |cash| + sum |V|)``. A trade that leaves less than ``CLOSE_DUST_REL`` of the larger of the position
and the trade is a close (the position goes to exactly zero). Entity codes are assigned at their first mark, in the order entities become known.

Storage: values, levels and marks are arrays by entity code; the booked level history and the ``V_after``
history are session x entity arrays (NaN where nothing is booked) that grow by doubling. ``apply_marks`` books
a ``MarkBatch`` with array arithmetic and equals applying its marks one by one, to the bit: every element is
computed by the same floating-point operations, and the P&L tally and attribution add the batch's entries in
order. A delisted (provisional) entity in a batch goes through the one-by-one path, in its place. Interval
records keep the raw operations and expand positions, steps and growths on first access; a position is
listed when it is held at the start or the end of the interval or has a step (the growths list every mark).
"""

from __future__ import annotations

import itertools
import math
import operator
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from functools import reduce
from types import MappingProxyType
from typing import Any, Literal, NamedTuple

import numpy as np

from quant_lab.backtest.instruments import (
    FirstMark,
    LatePrint,
    MarkBatch,
    MarkCorrection,
    NewMark,
    OlderCorrection,
    SegmentDelta,
)
from quant_lab.errors import QuantLabError

__all__ = ["CLOSE_DUST_REL", "IDENTITY_TOL", "REPRICING_LARGE_SHARE", "CashTerms", "IntervalRecord", "Ledger", "PortfolioState",
           "Repricing", "TradeBooking"]  # fmt: skip

# |cash + sum V - P&L tally| <= IDENTITY_TOL max(1, |tally|, |cash| + sum |V|) [OURS: 1e-10 as the journal's
# recompute; the gross book in the scale keeps it relative when a large long-short book's equity nears zero]
IDENTITY_TOL = 1e-10
# a trade leaving |V + tau| <= CLOSE_DUST_REL max(|V|, |tau|) closes the position exactly [OURS: float dust of
# a full close is about 1e-16 relative]
CLOSE_DUST_REL = 1e-12
# a fill re-priced by more than REPRICING_LARGE_SHARE of the equity then is counted ``repricing_large`` [OURS: 1 %:
# the decisions in between sized on the uncorrected equity and the cash carried financing on the phantom cash,
# neither undone]
REPRICING_LARGE_SHARE = 0.01
# a rescale's flows not attributed to a session must stay below RESCALE_DUST_REL of the flows' scale, or the
# rescale missed a flow [OURS: float dust of a few operations is about 1e-15 relative]
RESCALE_DUST_REL = 1e-9

LEGS = ("interest", "financing", "borrow", "costs", "segment_deltas", "delisting", "reversals", "repricing")


class Repricing(NamedTuple):
    """A fill re-priced at a corrected print: the entity, the fill session, the extra cash its value cost
    (``d_value``), the extra cost (``d_cost``) and the extra traded value (``d_traded``, ``sum |tau|`` scaled)."""

    entity: str
    session: date
    d_value: float
    d_cost: float
    d_traded: float


@dataclass(frozen=True)
class CashTerms:
    units: Literal["percent", "decimal"] = "percent"
    borrow_bp: float = 25.0
    spread_bp: float = 50.0

    @classmethod
    def from_sheet(cls, sheet) -> CashTerms:
        c = sheet.cash
        return cls(c.rate.units if c.rate else "percent", c.short_borrow_bp, c.financing_spread_bp)


@dataclass(frozen=True)
class TradeBooking:
    value: float
    cost: float


@dataclass(frozen=True)
class PortfolioState:
    at: datetime
    equity: float
    cash: float
    values: dict[str, float]
    weights: dict[str, float]
    marks: dict[str, date | None]
    pending: dict[str, float] = field(default_factory=dict)  # units of carried orders, by entity


@dataclass
class BookedExit:
    """An exit the ledger booked: what it books and why (an ``exits.ExitBooking``), the session of the close, the
    position's value at its last price (as corrected since), and whether prices came back since (its reversal is booked)."""

    booking: Any
    session: date
    value: float
    reversed: bool = False


class IntervalRecord:
    """The journal's raw material for one interval. ``positions`` (per entity ``{start, steps, end}``) and
    ``growths`` (per entity ``[[session, R], ...]``) are expanded from the ledger's raw operations on first
    access."""

    def __init__(self, cash_start: float, names: list[str] | None = None) -> None:
        self.cash_start = cash_start
        self.cash_end = 0.0
        self.cash_legs: dict[str, float] = dict.fromkeys(LEGS, 0.0)
        self.trades: list = []  # the TradeRecords of the interval (filled by the engine)
        self.cancelled: list[tuple[str, str, datetime]] = []  # (entity, reason, at), filled by the engine
        self.repriced: list[Repricing] = []  # the fills re-priced in the interval, in booking order
        self.carried: list = []  # the orders the interval's decision carried (Orders), filled by the engine
        self.exits: list = []  # the ExitBookings of the interval, in booking order, under a table of exits only
        self._names = names if names is not None else []
        self._ops: list[tuple] = []
        self._end: np.ndarray | None = None
        self._expanded: tuple[dict, dict, dict] | None = None

    def _expand(self) -> tuple[dict, dict, dict]:
        if self._expanded is not None:
            return self._expanded
        names = self._names
        positions: dict[str, dict] = {}
        growths: dict[str, list] = {}
        levels: dict[str, list] = {}

        def touch(i: int, start: float) -> list:
            e = names[i]
            pos = positions.get(e)
            if pos is None:
                pos = positions[e] = {"start": start, "steps": []}
            return pos["steps"]

        for op in self._ops:
            kind = op[0]
            if kind == "B":  # a mark batch: codes, values before, the batch
                _, codes, before, batch = op
                for i, v, s, r in zip(codes.tolist(), before.tolist(), batch.sessions, batch.growth.tolist(),
                                      strict=True):  # fmt: skip
                    steps = touch(i, v)
                    growths.setdefault(names[i], []).append((s, r))
                    if v != 0.0:
                        steps.append(("g", r))
            elif kind == "m":
                _, i, v, s, r = op
                steps = touch(i, v)
                growths.setdefault(names[i], []).append((s, r))
                if v != 0.0:
                    steps.append(("g", r))
            elif kind == "T":  # fills at one instant: codes, values before, trade values
                _, codes, before, taus = op
                for i, v, x in zip(codes.tolist(), before.tolist(), taus.tolist(), strict=True):
                    steps = touch(i, v)
                    if x:
                        steps.append(("t", x))
            elif kind == "touch":
                touch(op[1], op[2])
            elif kind == "L":  # a level change without a growth: after the entity's growths booked so far
                e = names[op[1]]
                levels.setdefault(e, []).append((len(growths.get(e, ())), op[2]))
            else:  # t, c, d: (kind, code, start, x)
                _, i, start, x = op
                steps = touch(i, start)
                if kind == "d" or x:
                    steps.append((kind, x))
        end = self._end if self._end is not None else np.zeros(0)
        for i in np.flatnonzero(end).tolist():  # holdings without a step are listed too
            e = names[i]
            if e not in positions:
                positions[e] = {"start": float(end[i]), "steps": []}
        code = {e: i for i, e in enumerate(names[: len(end)])}
        for e, pos in positions.items():
            i = code.get(e)
            pos["end"] = float(end[i]) if i is not None else 0.0
        # touched by a mark only, never held: the growths carry it
        positions = {e: p for e, p in positions.items() if p["steps"] or p["start"] != 0.0 or p["end"] != 0.0}
        self._expanded = (positions, growths, levels)
        return self._expanded

    def snapshot(self) -> IntervalRecord:
        """A copy whose public fields (legs, trades, cancellations) and expansion are its own, so later edits
        of this record never reach it (the raw operations are shared: nothing writes them once taken)."""
        out = IntervalRecord(self.cash_start, self._names)
        out.cash_end = self.cash_end
        out.cash_legs = dict(self.cash_legs)
        out.trades = list(self.trades)
        out.cancelled = list(self.cancelled)
        out.repriced = list(self.repriced)
        out.carried = list(self.carried)
        out.exits = list(self.exits)
        out._ops, out._end = self._ops, self._end
        return out

    @property
    def positions(self) -> dict[str, dict]:
        return self._expand()[0]

    @property
    def equity_end(self) -> float:
        """Cash plus every position at the interval's end (the ledger's equity then)."""
        return self.cash_end + (float(self._end.sum()) if self._end is not None else 0.0)

    @property
    def growths(self) -> dict[str, list]:
        return self._expand()[1]

    @property
    def levels(self) -> dict[str, list]:
        """Per entity, the level changes without a growth (corrections, rescales) as ``(n, ratio)``: ``n`` the
        entity's growths booked in the interval before it."""
        return self._expand()[2]


class Ledger:
    def __init__(self, initial_equity: float = 1.0, terms: CashTerms | None = None) -> None:
        self.terms = terms or CashTerms()
        self.cash = float(initial_equity)
        self._tally = float(initial_equity)
        self._code: dict[str, int] = {}
        self._names: list[str] = []
        self._V = np.zeros(0)
        self._L = np.zeros(0)
        self._into = np.zeros(0)  # the value held into the mark (after its growth, before fills)
        self._adj = np.zeros(0)  # growth of booked late entries, per entity
        self._mark = np.empty(0, dtype=object)  # the mark session (a date) or None
        self._mark_day = np.empty(0, dtype="datetime64[D]")
        # booked history: session rows x entity columns, NaN where nothing is booked
        self._row_of: dict[date, int] = {}
        self._row_day = np.full(64, np.datetime64("NaT"), dtype="datetime64[D]")
        self._levels = np.full((64, 16), np.nan)  # true levels at booked sessions
        self._v_after = np.full((64, 16), np.nan)  # V_after(a) at segment starts where it was non-zero
        self._closes: dict[str, list[date]] = defaultdict(list)
        # per entity and fill session: (tau, sum |tau|, cost_bp), scaled by every correction of that print
        self._fills: dict[str, dict[date, list[float]]] = defaultdict(dict)
        self._provisional: dict[str, tuple[float, float]] = {}
        # each delisting: [exit mark, delisting session, exit value, exit return, resume session, held value at
        # the resume, its ``BookedExit``], the resume's two None while it is provisional; re-pricing scales them
        self._exits: dict[str, list[list]] = defaultdict(list)
        self.exits: list[BookedExit] = []  # every exit booked, in booking order
        self._late_booked: set[str] = set()  # entities with a booked late entry
        self._late_spans: dict[str, list[list]] = defaultdict(
            list
        )  # [b, c, counted] of late actions grown b to c
        # names whose id came back as a new instrument, in booking order: (entity, session, the reversal the gap's
        # growth would have booked as a share of the equity then, or None when the name was not held)
        self.resumed_as_new: list[tuple[str, date, float | None]] = []
        self.reversed_share = 0.0  # the reversals booked back, each as a share of the equity then
        self.booking_curve: list[tuple[datetime, float]] = []
        self.attribution: dict[date, float] = defaultdict(float)
        self.counters: dict[str, int] = defaultdict(int)
        self._interval = IntervalRecord(self.cash, self._names)

    # --- reads ------------------------------------------------------------------------------------------

    @property
    def entities(self) -> tuple[str, ...]:
        return tuple(self._names)

    def _i(self, e: str) -> int:
        return self._code[e]

    def value(self, e: str) -> float:
        return float(self._V[self._code[e]]) if e in self._code else 0.0

    def level(self, e: str) -> float:
        return float(self._L[self._code[e]])

    def units(self, e: str) -> float:
        return self.value(e) / self.level(e) if e in self._code else 0.0

    def is_delisted(self, e: str) -> bool:
        """True while the entity is closed by the delisting policy and its prices have not resumed."""
        return e in self._provisional

    def exit_value(self, e: str) -> float | None:
        """The exit value of a delisted holding (as corrected since), else ``None``."""
        p = self._provisional.get(e)
        return None if p is None else float(p[0])

    def mark(self, e: str) -> date | None:
        return self._mark[self._code[e]] if e in self._code else None

    def code(self, e: str) -> int | None:
        """The entity's code (its position in ``entities``), or None before its first mark."""
        return self._code.get(e)

    def codes(self) -> Mapping[str, int]:
        """Every entity's code (a read-only mapping)."""
        return MappingProxyType(self._code)

    def mark_days(self) -> np.ndarray:
        """Each entity's mark as ``datetime64[D]`` (NaT before its first mark), by code."""
        return self._mark_day

    def values(self) -> np.ndarray:
        """Each entity's value, by code (a read-only view)."""
        v = self._V.view()
        v.flags.writeable = False
        return v

    def levels(self) -> np.ndarray:
        """Each entity's synthetic level, by code (a read-only view)."""
        v = self._L.view()
        v.flags.writeable = False
        return v

    def delisted_mask(self) -> np.ndarray:
        """``is_delisted`` by code."""
        out = np.zeros(len(self._names), dtype=bool)
        for e in self._provisional:
            out[self._code[e]] = True
        return out

    def exposures(self) -> tuple[float, float]:
        """Gross and net exposure: the sums of ``|V|`` and of ``V``."""
        return float(np.abs(self._V).sum()), float(self._V.sum())

    @property
    def equity(self) -> float:
        return self.cash + float(self._V.sum())

    def state(self, at: datetime) -> PortfolioState:
        eq = self.equity
        values = dict(zip(self._names, self._V.tolist(), strict=True))
        weights = {e: (v / eq if eq else 0.0) for e, v in values.items()}
        return PortfolioState(
            at, eq, self.cash, values, weights, dict(zip(self._names, self._mark, strict=True))
        )

    def check_identity(self) -> None:
        e = self._tally
        eq = self.equity
        scale = max(1.0, abs(e), abs(self.cash) + float(np.abs(self._V).sum()))
        if not (np.isfinite(e) and np.isfinite(eq)) or abs(eq - e) > IDENTITY_TOL * scale:
            raise QuantLabError(
                "ledger_identity",
                f"cash + positions = {eq!r} but the P&L tally is {e!r}: a ledger bug",
            )

    # --- internals --------------------------------------------------------------------------------------

    def _pnl(self, amount: float, session: date) -> None:
        self._tally += amount
        self.attribution[session] += amount

    def _op(self, *op) -> None:
        self._interval._ops.append(op)

    def _leg(self, name: str, amount: float) -> None:
        self._interval.cash_legs[name] += amount

    def _new_entity(self, e: str) -> int:
        i = len(self._names)
        self._code[e] = i
        self._names.append(e)
        self._V = np.append(self._V, 0.0)
        self._L = np.append(self._L, 1.0)
        self._into = np.append(self._into, 0.0)
        self._adj = np.append(self._adj, 1.0)
        self._mark = np.append(self._mark, np.array([None], dtype=object))
        self._mark_day = np.append(self._mark_day, np.datetime64("NaT", "D"))
        if i >= self._levels.shape[1]:
            self._levels = self._grow(self._levels, 1)
            self._v_after = self._grow(self._v_after, 1)
        return i

    @staticmethod
    def _grow(a: np.ndarray, axis: int) -> np.ndarray:
        shape = list(a.shape)
        shape[axis] *= 2
        out = np.full(shape, np.nan)
        out[: a.shape[0], : a.shape[1]] = a
        return out

    def _row(self, d: date) -> int:
        r = self._row_of.get(d)
        if r is None:
            r = len(self._row_of)
            if r >= self._levels.shape[0]:
                self._levels = self._grow(self._levels, 0)
                self._v_after = self._grow(self._v_after, 0)
                days = np.full(self._levels.shape[0], np.datetime64("NaT"), dtype="datetime64[D]")
                days[: len(self._row_day)] = self._row_day
                self._row_day = days
            self._row_of[d] = r
            self._row_day[r] = np.datetime64(d, "D")
        return r

    def _rows(self, sessions: tuple, inverse: np.ndarray):
        """Rows of a batch's sessions: a scalar for one session, else an array aligned with the batch."""
        if len(sessions) == 1:
            return self._row(sessions[0])
        return np.fromiter((self._row(d) for d in sessions), dtype=np.intp, count=len(sessions))[inverse]

    def _level_at(self, i: int, d: date) -> float:
        r = self._row_of.get(d)
        return float(self._levels[r, i]) if r is not None else np.nan

    def _set_level(self, i: int, d: date) -> None:
        row = self._row(d)  # first: a new row may grow (replace) the arrays
        self._levels[row, i] = float(self._L[i]) * float(self._adj[i])

    # --- events -----------------------------------------------------------------------------------------

    def apply(self, ev) -> None:
        if isinstance(ev, FirstMark):
            i = self._code.get(ev.entity)
            if i is None:
                i = self._new_entity(ev.entity)
            else:  # a reused id: a new instrument; a delisted holding's exit stands, no reversal
                if self._V[i] != 0.0:
                    raise QuantLabError(
                        "reuse_while_held",
                        f"{ev.entity!r} restarts as a new instrument while it holds a value",
                    )
                exit_ = self._provisional.pop(ev.entity, None)
                share = None
                if exit_ is not None:
                    v_exit, xr = exit_
                    eq = self.equity
                    r = ev.across if ev.across is not None else 1.0 + xr
                    share = v_exit * (r - (1.0 + xr)) / eq if eq > 0 else 0.0
                self.resumed_as_new.append((ev.entity, ev.session, share))
            self._L[i] = 1.0
            self._mark[i] = ev.session
            self._mark_day[i] = np.datetime64(ev.session, "D")
            row = self._row(ev.session)
            self._levels[row, i] = float(self._adj[i])
            self._into[i] = 0.0
        elif isinstance(ev, NewMark):
            self._on_mark(ev.entity, ev.prev_session, ev.session, ev.growth)
        elif isinstance(ev, MarkCorrection):
            self._on_correction(ev)
        elif isinstance(ev, SegmentDelta):
            self._on_segment_delta(ev)
        elif isinstance(ev, OlderCorrection):
            self._on_older_correction(ev)
        elif isinstance(ev, LatePrint):
            pass  # counted by the tracker; nothing to book
        elif isinstance(ev, MarkBatch):
            self.apply_marks(ev)
        else:
            raise QuantLabError("bad_event", f"unknown event {type(ev).__name__}")

    def apply_marks(self, batch: MarkBatch | Sequence[NewMark]) -> None:
        """The batch path for plain marks: equal to applying each in order (see the module docstring)."""
        if not isinstance(batch, MarkBatch):
            for b in MarkBatch.split(batch):
                self.apply_marks(b)
            return
        prov = self._provisional
        if prov and not prov.keys().isdisjoint(batch.entities):
            # delisted entities book their reversal one by one, in their place; the rest go by runs
            run: list[NewMark] = []
            for ev in batch.events:
                if ev.entity in prov:
                    if run:
                        self._apply_batch(MarkBatch(run))
                        run = []
                    self._on_mark(ev.entity, ev.prev_session, ev.session, ev.growth)
                else:
                    run.append(ev)
            if run:
                self._apply_batch(MarkBatch(run))
            return
        self._apply_batch(batch)

    def _apply_batch(self, b: MarkBatch) -> None:
        codes = np.fromiter(map(self._code.__getitem__, b.entities), dtype=np.intp, count=len(b))
        r = b.growth
        v = self._V[codes]
        nz = v != 0.0
        if nz.any():
            prow = self._rows(b.prev_sessions, b.prev_inverse)
            self._v_after[prow if np.isscalar(prow) else prow[nz], codes[nz]] = v[nz]
        pnl = v * (r - 1.0)
        nv = v * r
        self._V[codes] = nv
        lv = self._L[codes] * r
        self._L[codes] = lv
        srow = self._rows(b.unique_sessions, b.session_inverse)
        self._levels[srow, codes] = lv * self._adj[codes]
        self._into[codes] = nv
        if len(b.unique_sessions) == 1:
            s = b.unique_sessions[0]
            self._mark[codes] = s
            self._mark_day[codes] = np.datetime64(s, "D")
        else:
            sess = np.empty(len(b), dtype=object)
            sess[:] = b.sessions
            self._mark[codes] = sess
            self._mark_day[codes] = sess.astype("datetime64[D]")
        self._interval._ops.append(("B", codes, v, b))
        amounts = pnl.tolist()
        self._tally = reduce(operator.add, amounts, self._tally)
        att = self.attribution
        if len(b.unique_sessions) == 1:
            s = b.unique_sessions[0]
            att[s] = reduce(operator.add, amounts, att[s])
        else:
            for x, s in zip(amounts, b.sessions, strict=True):
                att[s] += x

    def _on_mark(self, e: str, prev: date, s: date, r: float) -> None:
        i = self._i(e)
        if e in self._provisional:
            # prices resumed: book the reversal as if the exit value had been held through this mark
            v_exit, xr = self._provisional.pop(e)
            rec = self._exits[e][-1]
            rec[4], rec[5] = s, v_exit * r
            rec[6].reversed = True
            amount = v_exit * r - v_exit * (1.0 + xr)
            eq = self.equity
            self.reversed_share += amount / eq if eq > 0 else 0.0
            self.counters["reversals"] += 1
            self.cash += amount
            self._leg("reversals", amount)
            self._pnl(amount, s)
            row = self._row(prev)
            self._v_after[row, i] = v_exit
            if self._closes[e] and self._closes[e][-1] == prev:
                self._closes[e][-1] = s  # the holding is now deemed closed at the resumption
        v = float(self._V[i])
        if v != 0.0:
            row = self._row(prev)
            self._v_after[row, i] = v
        pnl = v * (r - 1.0)
        self._V[i] = v * r
        self._L[i] *= r
        self._mark[i] = s
        self._mark_day[i] = np.datetime64(s, "D")
        self._set_level(i, s)
        self._into[i] = self._V[i]
        self._op("m", i, v, s, r)
        self._pnl(pnl, s)

    def _on_correction(self, ev: MarkCorrection) -> None:
        e = ev.entity
        i = self._i(e)
        start = float(self._V[i])
        if e in self._provisional:  # the stale mark of a delisted holding is corrected: scale the exit
            self._op("touch", i, start)
            v_exit, xr = self._provisional[e]
            grown = v_exit * (ev.ratio - 1.0)  # the exit value's change, P&L of the mark
            amount = grown * (1.0 + xr)
            self._provisional[e] = (v_exit * ev.ratio, xr)
            rec = self._exits[e][-1]
            rec[2] = rec[6].value = v_exit * ev.ratio
            self.cash += amount
            self._leg("delisting", amount)
            # a fill at the stale mark is re-priced as any (no phantom P&L): the exit scaling holds its value
            d, dc = self._reprice(e, ev.session, ev.ratio)
            if d is None:
                d = dc = 0.0
            self._pnl(grown - d - dc, ev.session)
            self._pnl(grown * xr, rec[1])  # the exit return's share, at the delisting
            self._L[i] *= ev.ratio
            self._op("L", i, ev.ratio)
            self._set_level(i, ev.session)
            self._correct_resume(
                e, ev.session, ev.ratio
            )  # the stale mark may be an earlier delisting's resume
            self._late_through(e, ev.session)
            return
        r = ev.ratio
        new = start * r
        d, dc = self._reprice(e, ev.session, r)
        if d is None:  # no fill at the mark: the value held into it is the value
            new = start + float(self._into[i]) * (r - 1.0)
            d = dc = 0.0
        self._V[i] = start + (new - start)  # as the journal walks it, to the bit
        self._L[i] *= r
        self._op("L", i, r)
        self._set_level(i, ev.session)
        self._into[i] = float(self._into[i]) * r
        self._op("c", i, start, new - start)
        self._pnl(new - start - d - dc, ev.session)
        self._correct_resume(e, ev.session, r)
        self._late_through(e, ev.session)

    def _late_through(self, e: str, s: date) -> None:
        """Count a late action whose cash and level adjustment read the print of ``s`` (from its segment's start to
        the mark it was grown to), now corrected: they are not redone (``late_dividend_through_bad_print``)."""
        for span in self._late_spans.get(e, ()):
            if not span[2] and span[0] <= s <= span[1]:
                span[2] = True
                self.counters["late_dividend_through_bad_print"] += 1

    def _correct_resume(self, e: str, s: date, r: float) -> None:
        """A corrected print of a session where a delisted holding's prices resumed: the reversal booked there
        held the exit value through that print, so it moves by ``h (r - 1)``, ``h`` the value held at the resume."""
        for rec in self._exits.get(e, ()):
            if rec[4] == s:
                amount = rec[5] * (r - 1.0)
                rec[5] *= r
                self.cash += amount
                self._leg("reversals", amount)
                self._pnl(amount, s)

    def _reprice(self, e: str, s: date, ratio: float) -> tuple[float | None, float]:
        """Re-price the fills of ``e`` at ``s`` by ``ratio``: book ``cash -= d + dc`` in the ``repricing`` leg,
        record it in the interval and scale the stored fill. ``(None, 0)`` without a fill there (no entry)."""
        f = self._fills.get(e, {}).get(s)
        if f is None:
            return None, 0.0
        tau, abs_tau, cost_bp = f
        d = tau * (ratio - 1.0)
        dt = abs_tau * (ratio - 1.0)  # a level ratio is positive
        dc = dt * cost_bp / 1e4
        f[0], f[1] = tau * ratio, abs_tau * ratio
        eq = abs(self.equity)
        if abs(d + dc) > REPRICING_LARGE_SHARE * eq:
            self.counters["repricing_large"] += 1
        self.cash -= d + dc
        self._leg("repricing", -(d + dc))
        self._interval.repriced.append(Repricing(e, s, d, dc, dt))
        self.counters["fills_repriced"] += 1
        return d, dc

    def _on_older_correction(self, ev: OlderCorrection) -> None:
        e, s, to, r = ev.entity, ev.session, ev.carried_to, ev.ratio
        i = self._code.get(e)
        row = self._row_of.get(s)
        if r is None or to is None or i is None or row is None or r == 1.0:
            return
        va = float(self._v_after[row, i])
        va = 0.0 if np.isnan(va) else va  # flat after s (or never held)
        f = self._fills.get(e, {}).get(s)
        held = va - (f[0] if f is not None else 0.0)  # V_into(s): the value after s less its fills
        d, dc = self._reprice(e, s, r)
        if d is not None:
            self._tally -= d + dc
            self.attribution[to] -= d
            self.attribution[s] -= dc
        x = held * (r - 1.0)
        if x:
            self.attribution[s] += x
            self.attribution[to] -= x
        for rec in self._exits.get(e, ()):
            if rec[0] == s and rec[4] is not None:  # the exit mark of a delisting since resumed
                share = (
                    rec[2] * (r - 1.0) * rec[3]
                )  # the exit return's share: at the delisting, not the resume
                self.attribution[rec[1]] += share
                self.attribution[rec[4]] -= share
                rec[2] *= r
                rec[6].value = rec[2]
        self._levels[row, i] *= r
        if va:
            self._v_after[row, i] = va * r
        self._correct_resume(e, s, r)
        self._late_through(e, s)
        if ev.after != 1.0:
            self._rescale(e, i, s, to, ev.after)

    def _rescale(self, e: str, i: int, s: date, n: date, k: float) -> None:
        """The level of ``e`` from mark ``n`` on moves by ``k`` (a corrected print of ``s`` through a booked
        dividend): the value and the level now, the booked history from ``n`` on, the fills from ``n`` on
        (re-priced at constant units), the exit values and resumes of delistings from ``n`` on. Each session's
        attribution moves by ``k - 1`` times its booked growth of the entity (at ``n``, of the value held into it),
        less the cost differences; an exit return's share goes to its delisting."""
        cash0, start = self.cash, float(self._V[i])
        rows = len(self._row_of)
        days = self._row_day[:rows]
        lev, va = self._levels[:rows, i], self._v_after[:rows, i]
        seq = sorted((days[j], j) for j in np.flatnonzero(~np.isnan(lev) & (days >= np.datetime64(s, "D"))))
        att: dict[date, float] = defaultdict(float)
        mag = abs(
            start
        )  # the magnitudes the flows are computed from: float dust scales with them, not with k - 1
        for (_, jp), (d, j) in itertools.pairwise(seq):
            held = 0.0 if np.isnan(va[jp]) else float(va[jp])
            into = held * float(lev[j]) / float(lev[jp])
            mag += abs(held) + abs(into)
            day = d.astype(date)
            att[day] += (k - 1.0) * (into if day == n else into - held)
        for t in [t for t in self._fills.get(e, {}) if t >= n]:
            mag += self._fills[e][t][1]
            _, dc = self._reprice(e, t, k)
            att[t] -= dc
        for rec in self._exits.get(e, ()):
            mag += abs(rec[2]) + abs(rec[5] or 0.0)
            if rec[0] == s and rec[4] is not None:
                # the exit mark is s, resumed at n: the reversal held the exit value through n's growth, which
                # moves by k (its attribution is in the growth of n above)
                amount = rec[5] * (k - 1.0)
                rec[5] *= k
                self.cash += amount
                self._leg("reversals", amount)
            if rec[0] < n:
                continue
            amount = rec[2] * (k - 1.0) * (1.0 + rec[3])
            self.cash += amount
            self._leg("delisting", amount)
            att[rec[1]] += rec[2] * (k - 1.0) * rec[3]
            if rec[4] is not None:
                back = (k - 1.0) * (rec[5] - rec[2] * (1.0 + rec[3]))
                self.cash += back
                self._leg("reversals", back)
                att[rec[4]] -= rec[2] * (k - 1.0) * rec[3]
                rec[5] *= k
            rec[2] *= k
            rec[6].value = rec[2]
            if rec[4] is None:
                self._provisional[e] = (rec[2], rec[3])
        later = days >= np.datetime64(n, "D")
        lev[later] *= k
        sel = later & ~np.isnan(va)
        va[sel] *= k
        new = start * k
        self._V[i] = start + (new - start)  # as the journal walks it, to the bit
        self._L[i] *= k
        self._op("L", i, k)
        self._into[i] = float(self._into[i]) * k
        if new != start:
            self._op("c", i, start, new - start)
        total = (new - start) + (self.cash - cash0)
        mark = self._mark[i]
        dust = total - math.fsum(att.values())
        scale = mag + abs(new) + abs(self.cash - cash0) + math.fsum(abs(x) for x in att.values())
        # a late entry's growth is in the booked history (true levels) but its value sits in cash, not in the
        # position: after one, the remainder is not dust (the history cannot tell them apart)
        if abs(dust) > RESCALE_DUST_REL * scale and e in self._late_booked:
            self.counters["late_dividend_through_bad_print"] += 1  # with the late entries left ungrown
        elif abs(dust) > RESCALE_DUST_REL * scale:
            raise QuantLabError(
                "ledger_rescale",
                f"{e!r}: a rescale from {n} by {k!r} leaves {dust!r} unattributed (scale {scale!r}): a ledger bug",
            )
        att[mark] += dust  # float dust only
        self._tally += total
        for day, x in att.items():
            self.attribution[day] += x

    def values_since(self, e: str, s: date) -> tuple[np.ndarray, np.ndarray]:
        """The booked values of ``e`` after its fills at each of its booked sessions from ``s`` up to before its
        mark (``V_after``, 0 where flat), as ``(days, values)``."""
        i = self._code.get(e)
        if i is None:
            return np.zeros(0, dtype="datetime64[D]"), np.zeros(0)
        rows = len(self._row_of)
        days = self._row_day[:rows]
        sel = ~np.isnan(self._levels[:rows, i]) & (days >= np.datetime64(s, "D"))
        sel &= days < self._mark_day[i]
        order = np.argsort(days[sel], kind="stable")
        va = self._v_after[:rows, i][sel][order]
        return days[sel][order], np.where(np.isnan(va), 0.0, va)

    def value_after(self, e: str, s: date) -> float:
        """The booked value of ``e`` after its fills at ``s`` (``V_after(s)``), 0 where none is booked."""
        i, row = self._code.get(e), self._row_of.get(s)
        if i is None or row is None:
            return 0.0
        v = float(self._v_after[row, i])
        return 0.0 if np.isnan(v) else v

    def _on_segment_delta(self, ev: SegmentDelta) -> None:
        e = ev.entity
        i = self._code.get(e)
        a, b = ev.start_session, ev.end_session
        ra = self._row_of.get(a)
        va = float(self._v_after[ra, i]) if i is not None and ra is not None else np.nan
        if np.isnan(va) or va == 0.0:
            return
        closes = [c for c in self._closes[e] if c >= b]
        c = closes[0] if closes else self.mark(e)
        la, lb, lc = self._level_at(i, a), self._level_at(i, b), self._level_at(i, c)
        if np.isnan(la) or np.isnan(lb) or np.isnan(lc):
            raise QuantLabError(
                "ledger_level_missing", f"{e!r}: no booked level at {a}, {b} or {c}: a ledger bug"
            )
        # true levels: synthetic levels times the growth of booked late entries
        at_b = va * ev.delta
        amount = at_b * lc / lb
        # the hidden value also grew what was held after b: later segment starts carry it, and the true level
        # from b on includes the corrected segment (so a second late entry keeps the cross terms)
        n = len(self._row_of)
        days = self._row_day[:n]
        lev = self._levels[:n, i]
        va_col = self._v_after[:n, i]
        sel = (days >= np.datetime64(b, "D")) & (days < np.datetime64(c, "D")) & ~np.isnan(va_col)
        va_col[sel] += at_b * lev[sel] / lb
        k = 1.0 + ev.delta / (lb / la)
        later = days >= np.datetime64(b, "D")
        lev[later] *= k
        self._adj[i] *= k
        self.cash += amount
        self._leg("segment_deltas", amount)
        self._pnl(amount, ev.session)
        self._late_booked.add(e)
        if ev.cause in ("late_action", "action_revision") and amount:
            # sized on the segment's levels (a to b) and grown to c at the prints known now
            self._late_spans[e].append([a, c, False])

    # --- trades, accrual, delisting ----------------------------------------------------------------------

    def trade(self, e: str, units: float, at: datetime, session: date, cost_bp: float | None) -> TradeBooking:
        i = self._code.get(e)
        if i is None:
            raise QuantLabError("trade_before_first_mark", f"no price known yet for {e!r}")
        tau = float(units) * float(self._L[i])
        cost = abs(tau) * (cost_bp or 0.0) / 1e4
        before = float(self._V[i])
        if before and abs(before + tau) <= CLOSE_DUST_REL * max(abs(before), abs(tau)):
            tau = -before  # a close through float dust is a close
            cost = abs(tau) * (cost_bp or 0.0) / 1e4
        self.cash -= tau + cost
        self._V[i] = before + tau
        after = float(self._V[i])
        self._add_fill(e, session, tau, cost_bp or 0.0)
        if before != 0.0 and (after == 0.0 or (before > 0) != (after > 0)):
            self._closes[e].append(session)
        self._op("t", i, before, tau)
        self._leg("costs", -cost)
        self._pnl(-cost, session)
        return TradeBooking(tau, cost)

    def trades(self, entities: Sequence[str], units: np.ndarray, sessions: Sequence[date],
               cost_bp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """``trade`` for several entities at once (each at most once, ``cost_bp`` 0 for none): equal to
        calling ``trade`` on each in order, to the bit. Returns the trade values and costs."""
        codes = np.fromiter(map(self._code.__getitem__, entities), dtype=np.intp, count=len(entities))
        tau = np.asarray(units, dtype=float) * self._L[codes]
        cost = np.abs(tau) * cost_bp / 1e4
        before = self._V[codes]
        dust = (before != 0.0) & (
            np.abs(before + tau) <= CLOSE_DUST_REL * np.maximum(np.abs(before), np.abs(tau))
        )
        if dust.any():  # a close through float dust is a close
            tau = np.where(dust, -before, tau)
            cost = np.where(dust, np.abs(tau) * cost_bp / 1e4, cost)
        after = before + tau
        self.cash = reduce(operator.sub, (tau + cost).tolist(), self.cash)
        self._V[codes] = after
        closed = (before != 0.0) & ((after == 0.0) | ((before > 0) != (after > 0)))
        for e, s, c, x, bp in zip(
            entities,
            sessions,
            closed.tolist(),
            tau.tolist(),
            np.asarray(cost_bp, dtype=float).tolist(),
            strict=True,
        ):
            self._add_fill(e, s, x, bp)
            if c:
                self._closes[e].append(s)
        self._interval._ops.append(("T", codes, before, tau))
        neg = (-cost).tolist()
        legs = self._interval.cash_legs
        legs["costs"] = reduce(operator.add, neg, legs["costs"])
        self._tally = reduce(operator.add, neg, self._tally)
        att = self.attribution
        for x, s in zip(neg, sessions, strict=True):
            att[s] += x
        return tau, cost

    def _add_fill(self, e: str, s: date, tau: float, cost_bp: float) -> None:
        f = self._fills[e].get(s)
        if f is None:
            self._fills[e][s] = [tau, abs(tau), cost_bp]
        else:
            f[0] += tau
            f[1] += abs(tau)

    def accrue(self, session: date, at: datetime, days: int, rate: float | None) -> None:
        if days <= 0:
            return
        if rate is None:
            self.counters["cash_rate_missing_days"] += days
            r = 0.0
        else:
            r = rate / 100.0 if self.terms.units == "percent" else rate
        year = days / 365.0
        if self.cash > 0:
            interest = self.cash * r * year
            self.cash += interest
            self._leg("interest", interest)
            self._pnl(interest, session)
        elif self.cash < 0:
            fin = self.cash * (r + self.terms.spread_bp / 1e4) * year
            self.cash += fin
            self._leg("financing", fin)
            self._pnl(fin, session)
        shorts = float(-self._V[self._V < 0].sum())
        if shorts:
            borrow = -shorts * self.terms.borrow_bp / 1e4 * year
            self.cash += borrow
            self._leg("borrow", borrow)
            self._pnl(borrow, session)

    def delist(self, e: str, at: datetime, session: date, policy) -> None:
        i = self._i(e)
        v = float(self._V[i])
        if v == 0.0 or e in self._provisional:
            return
        x = policy.exit_for(e, self.mark(e), v)
        xr = x.ret
        booked = BookedExit(x, session, v)
        self.exits.append(booked)
        if policy.table is not None:
            self._interval.exits.append(x)
        self.cash += v * (1.0 + xr)
        self._V[i] = 0.0
        self._into[i] = 0.0
        self._provisional[e] = (v, xr)
        self._exits[e].append([self.mark(e), session, v, xr, None, None, booked])
        self._closes[e].append(self.mark(e))  # closed at its mark: the last session with a level
        self._op("d", i, v, v)
        self._leg("delisting", v * xr)
        self._pnl(v * xr, session)
        self.counters["delistings"] += 1

    # --- curves and intervals -------------------------------------------------------------------------

    def sample(self, at: datetime) -> None:
        """Record the booking curve point at ``at`` (a session close)."""
        self.booking_curve.append((at, self.equity))

    def take_interval(self) -> IntervalRecord:
        rec = self._interval
        rec.cash_end = self.cash
        rec._end = self._V.copy()
        self._interval = IntervalRecord(self.cash, self._names)
        return rec
