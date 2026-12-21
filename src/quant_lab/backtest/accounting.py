"""One cash ledger: positions, marks and corrections, grown late entries, interest, borrow, financing, costs,
delisting, and two curves (plan 2b-1, Task 6).

Each entity has a value ``V``, a synthetic level ``L`` (1.0 at its first mark) and units ``u = V / L``.

- ``NewMark``: ``V <- V R``, ``L <- L R``.
- ``MarkCorrection``: ``V += V_into(m) (ratio - 1)`` (only the value held into the mark: a fill at the mark
  stands at its first price, counted as ``fills_on_corrected_prices``), ``L <- L ratio``.
- ``SegmentDelta`` (a late action or a late return): ``cash += V_after(a) delta L(c) / L(b)``, attributed to its
  session; ``c`` is the current mark while the position stayed open since ``b``, else the session it closed.
- A trade of ``units`` at the fill session: ``tau = units L``; ``cash -= tau + |tau| cost_bp / 1e4``.
- Accrual at a session close on the balances carried into it, over calendar days (actual/365): positive cash
  earns the rate; negative cash pays the rate plus ``spread_bp``; shorts pay ``borrow_bp`` on ``|V|``.
- Delisting: ``cash += V (1 + exit_return(V))``, ``V = 0``; the entity is provisional and its next mark books
  the reversal ``V_exit R - V_exit (1 + exit_return)``.

A separate tally ``E`` adds every P&L entry; ``check_identity`` requires ``|cash + sum V - E| <= 1e-10
max(1, |E|)``. Entity codes are assigned at their first mark, in the order entities become known.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Literal

import numpy as np

from quant_lab.backtest.instruments import (
    FirstMark,
    LatePrint,
    MarkCorrection,
    NewMark,
    OlderCorrection,
    SegmentDelta,
)
from quant_lab.errors import QuantLabError

__all__ = ["CashTerms", "IntervalRecord", "Ledger", "PortfolioState", "TradeBooking"]

LEGS = ("interest", "financing", "borrow", "costs", "segment_deltas", "delisting", "reversals")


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


@dataclass
class IntervalRecord:
    cash_start: float
    cash_end: float = 0.0
    cash_legs: dict[str, float] = field(default_factory=lambda: dict.fromkeys(LEGS, 0.0))
    positions: dict[str, dict] = field(default_factory=dict)
    growths: dict[str, list] = field(default_factory=dict)
    trades: list = field(default_factory=list)  # the TradeRecords of the interval (filled by the engine)


class Ledger:
    def __init__(self, initial_equity: float = 1.0, terms: CashTerms | None = None) -> None:
        self.terms = terms or CashTerms()
        self.cash = float(initial_equity)
        self._tally = float(initial_equity)
        self._code: dict[str, int] = {}
        self._V = np.zeros(0)
        self._L = np.zeros(0)
        self._mark: list[date | None] = []
        self._into: dict[str, float] = {}
        self._levels: dict[str, dict[date, float]] = defaultdict(dict)
        self._v_after: dict[str, dict[date, float]] = defaultdict(dict)
        self._closes: dict[str, list[date]] = defaultdict(list)
        self._trades_at: dict[str, set[date]] = defaultdict(set)
        self._provisional: dict[str, tuple[float, float]] = {}
        self._adj: dict[str, float] = defaultdict(lambda: 1.0)  # growth of booked late entries, per entity
        self.booking_curve: list[tuple[datetime, float]] = []
        self.attribution: dict[date, float] = defaultdict(float)
        self.counters: dict[str, int] = defaultdict(int)
        self._interval = IntervalRecord(self.cash)

    # --- reads ------------------------------------------------------------------------------------------

    @property
    def entities(self) -> tuple[str, ...]:
        return tuple(self._code)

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

    def mark(self, e: str) -> date | None:
        return self._mark[self._code[e]] if e in self._code else None

    @property
    def equity(self) -> float:
        return self.cash + float(self._V.sum())

    def state(self, at: datetime) -> PortfolioState:
        eq = self.equity
        values = {e: float(self._V[i]) for e, i in self._code.items()}
        weights = {e: (v / eq if eq else 0.0) for e, v in values.items()}
        return PortfolioState(
            at, eq, self.cash, values, weights, {e: self._mark[i] for e, i in self._code.items()}
        )

    def check_identity(self) -> None:
        e = self._tally
        if not (np.isfinite(e) and np.isfinite(self.equity)) or abs(self.equity - e) > 1e-10 * max(
            1.0, abs(e)
        ):
            raise QuantLabError(
                "ledger_identity",
                f"cash + positions = {self.equity!r} but the P&L tally is {e!r}: a ledger bug",
            )

    # --- internals --------------------------------------------------------------------------------------

    def _pnl(self, amount: float, session: date) -> None:
        self._tally += amount
        self.attribution[session] += amount

    def _touch(self, e: str) -> None:
        """Open the entity's interval record with its value before this change."""
        self._interval.positions.setdefault(
            e, {"start": self.value(e) if e in self._code else 0.0, "steps": []}
        )

    def _step(self, e: str, kind: str, x: float) -> None:
        self._interval.positions[e]["steps"].append([kind, x])

    def _leg(self, name: str, amount: float) -> None:
        self._interval.cash_legs[name] += amount

    def _new_entity(self, e: str) -> int:
        i = len(self._code)
        self._code[e] = i
        self._V = np.append(self._V, 0.0)
        self._L = np.append(self._L, 1.0)
        self._mark.append(None)
        return i

    # --- events -----------------------------------------------------------------------------------------

    def apply(self, ev) -> None:
        if isinstance(ev, FirstMark):
            i = self._code.get(ev.entity)
            if i is None:
                i = self._new_entity(ev.entity)
            self._L[i] = 1.0
            self._mark[i] = ev.session
            self._levels[ev.entity][ev.session] = self._adj[ev.entity]
            self._into[ev.entity] = 0.0
        elif isinstance(ev, NewMark):
            self._on_mark(ev.entity, ev.prev_session, ev.session, ev.growth)
        elif isinstance(ev, MarkCorrection):
            self._on_correction(ev)
        elif isinstance(ev, SegmentDelta):
            self._on_segment_delta(ev)
        elif isinstance(ev, LatePrint | OlderCorrection):
            pass  # counted by the tracker; nothing to book
        else:
            raise QuantLabError("bad_event", f"unknown event {type(ev).__name__}")

    def apply_marks(self, batch: Sequence[NewMark]) -> None:
        """The batch path for plain marks (equal to applying each in order)."""
        for ev in batch:
            self._on_mark(ev.entity, ev.prev_session, ev.session, ev.growth)

    def _on_mark(self, e: str, prev: date, s: date, r: float) -> None:
        i = self._i(e)
        if e in self._provisional:
            # prices resumed: book the reversal as if the exit value had been held through this mark
            v_exit, xr = self._provisional.pop(e)
            amount = v_exit * r - v_exit * (1.0 + xr)
            self.cash += amount
            self._leg("reversals", amount)
            self._pnl(amount, s)
            self._v_after[e][prev] = v_exit
            if self._closes[e] and self._closes[e][-1] == prev:
                self._closes[e][-1] = s  # the holding is now deemed closed at the resumption
        v = float(self._V[i])
        self._touch(e)
        if v != 0.0:
            self._v_after[e][prev] = v
        pnl = v * (r - 1.0)
        self._V[i] = v * r
        self._L[i] *= r
        self._mark[i] = s
        self._levels[e][s] = float(self._L[i]) * self._adj[e]
        self._into[e] = float(self._V[i])
        self._interval.growths.setdefault(e, []).append([s, r])
        if v != 0.0:
            self._step(e, "g", r)
        self._pnl(pnl, s)

    def _on_correction(self, ev: MarkCorrection) -> None:
        e = ev.entity
        i = self._i(e)
        self._touch(e)
        if e in self._provisional:  # the stale mark of a delisted holding is corrected: scale the exit
            v_exit, xr = self._provisional[e]
            amount = v_exit * (ev.ratio - 1.0) * (1.0 + xr)
            self._provisional[e] = (v_exit * ev.ratio, xr)
            self.cash += amount
            self._leg("delisting", amount)
            self._pnl(amount, ev.session)
            self._L[i] *= ev.ratio
            self._levels[e][ev.session] = float(self._L[i]) * self._adj[e]
            return
        pnl = self._into.get(e, 0.0) * (ev.ratio - 1.0)
        if ev.session in self._trades_at[e]:
            self.counters["fills_on_corrected_prices"] += 1
        self._V[i] += pnl
        self._L[i] *= ev.ratio
        self._levels[e][ev.session] = float(self._L[i]) * self._adj[e]
        self._into[e] = self._into.get(e, 0.0) * ev.ratio
        if pnl:
            self._step(e, "c", pnl)
        self._pnl(pnl, ev.session)

    def _on_segment_delta(self, ev: SegmentDelta) -> None:
        e = ev.entity
        va = self._v_after[e].get(ev.start_session, 0.0)
        if va == 0.0:
            return
        tl = self._levels[e]  # true levels: synthetic levels times the growth of booked late entries
        a, b = ev.start_session, ev.end_session
        closes = [c for c in self._closes[e] if c >= b]
        c = closes[0] if closes else self.mark(e)
        if b not in tl or c not in tl or a not in tl:
            raise QuantLabError(
                "ledger_level_missing", f"{e!r}: no booked level at {a}, {b} or {c}: a ledger bug"
            )
        at_b = va * ev.delta
        amount = at_b * tl[c] / tl[b]
        # the hidden value also grew what was held after b: later segment starts carry it, and the true level
        # from b on includes the corrected segment (so a second late entry keeps the cross terms)
        for s in list(self._v_after[e]):
            if b <= s < c:
                self._v_after[e][s] += at_b * tl[s] / tl[b]
        k = 1.0 + ev.delta / (tl[b] / tl[a])
        for s in tl:
            if s >= b:
                tl[s] *= k
        self._adj[e] *= k
        self.cash += amount
        self._leg("segment_deltas", amount)
        self._pnl(amount, ev.session)

    # --- trades, accrual, delisting ----------------------------------------------------------------------

    def trade(self, e: str, units: float, at: datetime, session: date, cost_bp: float | None) -> TradeBooking:
        i = self._code.get(e)
        if i is None:
            raise QuantLabError("trade_before_first_mark", f"no price known yet for {e!r}")
        tau = float(units) * float(self._L[i])
        cost = abs(tau) * (cost_bp or 0.0) / 1e4
        self._touch(e)
        before = float(self._V[i])
        if before and abs(before + tau) <= 1e-12 * max(abs(before), abs(tau)):
            tau = -before  # a close through float dust is a close
            cost = abs(tau) * (cost_bp or 0.0) / 1e4
        self.cash -= tau + cost
        self._V[i] = before + tau
        after = float(self._V[i])
        self._trades_at[e].add(session)
        self._into[e] = self._into.get(e, 0.0)  # the value held into the mark is unchanged by the fill
        if before != 0.0 and (after == 0.0 or (before > 0) != (after > 0)):
            self._closes[e].append(session)
        if tau:
            self._step(e, "t", tau)
        self._leg("costs", -cost)
        self._pnl(-cost, session)
        return TradeBooking(tau, cost)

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
        self._touch(e)
        xr = policy.exit_return(v)
        self.cash += v * (1.0 + xr)
        self._V[i] = 0.0
        self._into[e] = 0.0
        self._provisional[e] = (v, xr)
        self._closes[e].append(self.mark(e))  # closed at its mark: the last session with a level
        self._step(e, "d", v)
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
        for e, i in self._code.items():  # holdings without a step are listed too
            if e not in rec.positions and self._V[i] != 0.0:
                rec.positions[e] = {"start": float(self._V[i]), "steps": []}
        for e, pos in rec.positions.items():
            pos["end"] = self.value(e)
        self._interval = IntervalRecord(self.cash)
        return rec
