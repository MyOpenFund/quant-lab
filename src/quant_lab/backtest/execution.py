"""Orders and the ``next_close`` executor.

An order is pending from its decision instant ``t_d``. It fills at the first price that **becomes known**
after ``t_d``, for a session newer than the entity's mark, on or after
``AvailabilityRule.first_tradable_session(t_d)``, with ``observed_at`` strictly after ``t_d``; it is booked at
that price's ``known_at``, so fills and marks follow one clock. The engine applies a mark to the ledger first
and then calls ``on_mark``, so a fill books after the session's growth, at ``tau = units L(s)``. An order still
unfilled at the next decision is cancelled and replaced (``unfilled_orders``); an order on a stale or delisted
entity is cancelled (``cancelled_stale`` / ``cancelled_delisted``).
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from itertools import pairwise
from typing import Protocol

import numpy as np

from quant_lab.backtest.instruments import MarkBatch, NewMark
from quant_lab.errors import QuantLabError
from quant_lab.pit.availability import AvailabilityRule

__all__ = ["ORDERS_REPLACED_REFUSE_SHARE", "DefaultExecutor", "Executor", "Order", "TradeRecord",
           "check_orders_can_fill", "get_executor", "replaced_before_session"]  # fmt: skip

ORDERS_REPLACED_REFUSE_SHARE = 0.5
"""[OURS] A schedule whose orders are replaced before their session closes at this share of its decisions (all
but the last) or more is refused (``[orders_cannot_fill]``): most of its orders could never fill. Below it, and
above zero, the run discloses ``orders_replaced_before_session``."""

COUNTERS = ("unfilled_orders", "orders_placed", "cancelled_stale", "cancelled_delisted")
CANCEL_REASONS = ("stale", "delisted")


@dataclass(frozen=True)
class Order:
    decision: int
    entity: str
    units: float
    placed_at: datetime
    first_session: date


@dataclass(frozen=True)
class TradeRecord:
    decision: int
    entity: str
    units: float
    value: float
    price: float
    cost: float
    session: date
    decision_at: datetime
    fill_at: datetime
    observed_at: datetime


class Executor(Protocol):
    counters: dict[str, int]

    def place(self, orders: list[Order], at: datetime) -> int: ...

    def on_mark(self, ev: NewMark, ledger) -> TradeRecord | None: ...

    def cancel(self, entity: str, reason: str, at: datetime) -> bool: ...

    def pending(self) -> dict[str, Order]: ...


class DefaultExecutor:
    """``next_close`` fills under the rule of the module docstring."""

    def __init__(self, rule: AvailabilityRule, book=None) -> None:
        self.rule, self.book = rule, book
        self._pending: dict[str, Order] = {}
        self._costs: dict[str, float] = {}
        self.counters: dict[str, int] = defaultdict(int, dict.fromkeys(COUNTERS, 0))

    def place(self, orders: list[Order], at: datetime) -> int:
        fs = self.rule.first_tradable_session(at)
        seen: set[str] = set()
        for o in orders:
            problem = None
            if o.placed_at != at:
                problem = f"placed_at {o.placed_at.isoformat()} is not the decision instant {at.isoformat()}"
            elif o.first_session != fs:
                problem = f"first_session {o.first_session} is not the availability rule's {fs}"
            elif not math.isfinite(o.units):
                problem = f"units {o.units!r} are not finite"
            elif o.entity in seen:
                problem = "two orders for one entity"
            if problem:
                raise QuantLabError("bad_order", f"order on {o.entity!r}: {problem}")
            seen.add(o.entity)
        cancelled = len(self._pending)
        self.counters["unfilled_orders"] += cancelled
        self._pending = {o.entity: o for o in orders if o.units != 0.0}
        self.counters["orders_placed"] += len(self._pending)
        return cancelled

    def pending(self) -> dict[str, Order]:
        return dict(self._pending)

    def cancel(self, entity: str, reason: str, at: datetime) -> bool:
        if reason not in CANCEL_REASONS:
            raise QuantLabError(
                "bad_reason", f"cancel reason must be one of {CANCEL_REASONS}, got {reason!r}"
            )
        if self._pending.pop(entity, None) is None:
            return False
        self.counters[f"cancelled_{reason}"] += 1
        return True

    def on_mark(self, ev: NewMark, ledger) -> TradeRecord | None:
        """Fill a pending order on this mark if the rule allows. The tracker emits ``NewMark`` only for a
        session after the entity's mark, so "newer than the mark" holds by construction; the ledger must have
        booked this mark already (the fill books after the session's growth)."""
        if not isinstance(ev, NewMark):
            raise QuantLabError("bad_event", f"on_mark takes a NewMark, got {type(ev).__name__}")
        if ledger.mark(ev.entity) != ev.session:
            raise QuantLabError(
                "mark_not_applied",
                f"apply the {ev.session} mark of {ev.entity!r} to the ledger before on_mark",
            )
        o = self._pending.get(ev.entity)
        if o is None or not _fills(ev.known_at, ev.observed_at, ev.session, o):
            return None
        cost_bp = self.book.cost_bp(ev.entity) if self.book is not None else None
        booking = ledger.trade(ev.entity, o.units, ev.known_at, ev.session, cost_bp)
        del self._pending[ev.entity]
        return TradeRecord(
            o.decision, o.entity, o.units, booking.value, ev.value, booking.cost, ev.session, o.placed_at,
            ev.known_at, ev.observed_at,
        )  # fmt: skip

    def on_marks(self, batch: MarkBatch, ledger) -> list[TradeRecord]:
        """``on_mark`` for every mark of a batch already booked, in batch order, with one ledger call: the
        fills equal calling ``on_mark`` on each mark in order."""
        pend = self._pending
        if not pend:
            return []
        where, mark = batch.index, ledger.mark
        ents, sessions, known, observed = batch.entities, batch.sessions, batch.known, batch.observed
        fills: list[tuple[int, Order]] = []
        for j in sorted(where[e] for e in pend if e in where):
            e, s = ents[j], sessions[j]
            if mark(e) != s:
                raise QuantLabError(
                    "mark_not_applied", f"apply the {s} mark of {e!r} to the ledger before on_mark"
                )
            o = pend[e]
            if _fills(known[j], observed[j], s, o):
                fills.append((j, o))
        if not fills:
            return []
        for _, o in fills:
            del pend[o.entity]
        cost_bp = np.array([self._cost_bp(o.entity) for _, o in fills])
        units = np.array([o.units for _, o in fills])
        tau, cost = ledger.trades(
            [o.entity for _, o in fills], units, [sessions[j] for j, _ in fills], cost_bp
        )
        price = batch.values.tolist()
        return [
            TradeRecord(
                o.decision, o.entity, o.units, v, price[j], c, sessions[j], o.placed_at, known[j], observed[j]
            )
            for (j, o), v, c in zip(fills, tau.tolist(), cost.tolist(), strict=True)
        ]

    def _cost_bp(self, entity: str) -> float:
        c = self._costs.get(entity)
        if c is None:  # the class of an entity never changes once known (a mark comes after it)
            c = self._costs[entity] = (self.book.cost_bp(entity) if self.book is not None else None) or 0.0
        return c


def _fills(known_at: datetime, observed_at: datetime, session: date, o: Order) -> bool:
    """The fill rule: known and observed after the decision, on or after its first tradable session."""
    return known_at > o.placed_at and observed_at > o.placed_at and session >= o.first_session


def replaced_before_session(decisions, rule: AvailabilityRule, calendar) -> tuple[int, ...]:
    """The indices ``d`` (every decision but the last) whose order is replaced before its session: the close of
    its first tradable session ``fs(d) = rule.first_tradable_session(t_d)`` comes strictly after the next
    decision's instant ``t_{d+1}`` (a close at the next decision counts as closed). Reads the calendar only."""
    out = []
    for d, nxt in pairwise(decisions):
        if calendar.close_utc(rule.first_tradable_session(d.at)) > nxt.at:
            out.append(d.index)
    return tuple(out)


def check_orders_can_fill(sheet, decisions=None) -> int:
    """The number of the sheet's orders replaced before their session (``replaced_before_session`` on
    ``decisions``, by default the sheet's whole schedule); ``[orders_cannot_fill]`` when they are at least
    ``ORDERS_REPLACED_REFUSE_SHARE`` of the decisions but the last. Reads no data."""
    from quant_lab.backtest.schedule import (
        availability_rule,
        calendar_place,
        decision_schedule,
        regular_close,
    )
    from quant_lab.pit.calendar import TradingCalendar

    ds = decision_schedule(sheet) if decisions is None else decisions
    name = sheet.schedule.calendar
    rule = availability_rule(sheet)
    replaced = replaced_before_session(ds, rule, TradingCalendar(name))
    n = len(ds) - 1
    if n <= 0 or len(replaced) < ORDERS_REPLACED_REFUSE_SHARE * n:
        return len(replaced)
    close = regular_close(name, sheet.period.start, sheet.period.end).strftime("%H:%M")
    av = sheet.execution.availability
    lag = f", lag_sessions {av.lag_sessions}" if av.lag_sessions else ""
    fixes = ["leave schedule.time and execution.availability.cutoff_local at close"]
    if av.lag_sessions:
        fixes.append("lower execution.availability.lag_sessions")
    if av.cutoff_local != "close":
        fixes.append(f"set cutoff_local to {close} (the close) to trade the same session")
    fixes.append("decide less often")
    raise QuantLabError(
        "orders_cannot_fill",
        f"{len(replaced)} of {n} orders ({len(replaced) / n:.1%}) on {name} are replaced before their session "
        f"closes (refused from {ORDERS_REPLACED_REFUSE_SHARE:.0%}): with schedule.time {sheet.schedule.time} and "
        f"cutoff_local {av.cutoff_local}{lag}, each order goes to a session whose close ({close} "
        f"{calendar_place(name)} on a regular day) comes after the next decision, which replaces it; "
        + ", or ".join(fixes),
    )


def get_executor(name: str, rule: AvailabilityRule, book=None) -> Executor:
    if name == "default":
        return DefaultExecutor(rule, book)
    raise QuantLabError("unknown_executor", f"unknown executor {name!r}; the only one is 'default'")
