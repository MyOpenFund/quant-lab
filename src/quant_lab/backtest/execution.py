"""Orders and the ``next_close`` executor.

An order is pending from its decision instant ``t_d``. It fills at the first price that **becomes known**
after ``t_d``, for a session newer than the entity's mark, on or after
``AvailabilityRule.first_tradable_session(t_d)``, with ``observed_at`` strictly after ``t_d``; it is booked at
that price's ``known_at``, so fills and marks follow one clock. The engine applies a mark to the ledger first
and then calls ``on_mark``, so a fill books after the session's growth, at ``tau = units L(s)``.

At each decision the engine calls ``settle`` before it sizes the new orders. An unfilled order whose first
session closed at or before the decision (``close_utc(first_session) <= t``) executed in reality, only its price
is not known yet: under ``unfilled: carry_closed`` it is **carried** (kept pending, same units, same fill rule;
``orders_carried`` counts each such order once), under ``cancel`` it is cancelled (``unfilled_orders`` and
``cancelled_after_session_closed``). Any other unfilled order is cancelled (``unfilled_orders``). The test reads
the calendar and the order only. An entity may then hold several pending orders, oldest first: a mark fills
every one the rule allows, in that order, booked as one trade of their net units (one cost on the net value),
each order keeping its record. ``cancel`` on a stale or delisted entity
cancels all of its orders (``cancelled_stale`` / ``cancelled_delisted``, per order).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from itertools import pairwise
from typing import Literal, Protocol

import numpy as np

from quant_lab.backtest.instruments import MarkBatch, NewMark
from quant_lab.errors import QuantLabError
from quant_lab.pit.availability import AvailabilityRule
from quant_lab.pit.calendar import TradingCalendar

__all__ = ["ORDERS_REPLACED_REFUSE_MIN", "ORDERS_REPLACED_REFUSE_SHARE", "DefaultExecutor", "Executor", "Order",
           "TradeRecord", "check_orders_can_fill", "get_executor", "replaced_before_session",
           "replaced_decisions"]  # fmt: skip

ORDERS_REPLACED_REFUSE_SHARE = 0.5
"""[OURS] A schedule whose orders are replaced before their session closes at this share of its decisions (all
but the last) or more is refused (``[orders_cannot_fill]``): most of its orders could never fill. Below it, and
above zero, the run discloses ``orders_replaced_before_session``."""

ORDERS_REPLACED_REFUSE_MIN = 5
"""[OURS] The refusal needs this many replaced decisions too: a short period whose few orders are replaced is
disclosed, not refused."""

COUNTERS = ("unfilled_orders", "orders_placed", "cancelled_stale", "cancelled_delisted")
"""Counters every run carries; ``orders_carried`` and ``cancelled_after_session_closed`` appear when they occur."""
CANCEL_REASONS = ("stale", "delisted")
UNFILLED_MODES = ("carry_closed", "cancel")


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
    """What the engine asks of an executor: ``settle`` at each decision before sizing (``(cancelled, carried)``),
    ``place`` the decision's orders, ``on_mark`` the fills of a mark (a list), ``cancel`` an entity's orders (a
    count), ``pending`` (a list of orders per entity, oldest first)."""

    counters: dict[str, int]

    def settle(self, at: datetime) -> tuple[list[Order], list[Order]]: ...

    def place(self, orders: list[Order], at: datetime) -> int: ...

    def on_mark(self, ev: NewMark, ledger) -> list[TradeRecord]: ...

    def cancel(self, entity: str, reason: str, at: datetime) -> int: ...

    def pending(self) -> Mapping[str, list[Order]]: ...


class DefaultExecutor:
    """``next_close`` fills under the rule of the module docstring. ``calendar`` (the rule's calendar) dates each
    order's session close; ``unfilled`` (``carry_closed`` or ``cancel``, ``execution.unfilled``) is what
    ``settle`` does with an unfilled order whose session has closed. Both are required keywords."""

    def __init__(self, rule: AvailabilityRule, book=None, *, calendar: TradingCalendar,
                 unfilled: Literal["carry_closed", "cancel"]) -> None:  # fmt: skip
        if unfilled not in UNFILLED_MODES:
            raise QuantLabError("bad_unfilled", f"unfilled must be one of {UNFILLED_MODES}, got {unfilled!r}")
        if getattr(calendar, "name", None) != rule.calendar:
            raise QuantLabError(
                "bad_calendar",
                f"the executor's calendar {getattr(calendar, 'name', calendar)!r} is not the rule's "
                f"{rule.calendar!r}",
            )
        self.rule, self.book, self.calendar, self.unfilled = rule, book, calendar, unfilled
        self._pending: dict[str, list[Order]] = {}  # per entity, oldest first
        self._settled_at: datetime | None = None
        self._carried: set[tuple[int, str]] = set()
        self._new_carried: set[tuple[int, str]] = set()  # first carried at the last settle
        self._costs: dict[str, float] = {}
        self.counters: dict[str, int] = defaultdict(int, dict.fromkeys(COUNTERS, 0))

    def settle(self, at: datetime) -> tuple[list[Order], list[Order]]:
        """At a decision instant ``at``, before its orders are sized: an unfilled order whose first session closed
        at or before ``at`` is carried (kept pending, under ``carry_closed``); every other one is cancelled
        (``unfilled_orders``; under ``cancel`` an order whose session had closed is also counted
        ``cancelled_after_session_closed``). Returns ``(cancelled, carried)``, by entity, oldest first. Reads the
        calendar and the orders only."""
        cancelled: list[Order] = []
        carried: list[Order] = []
        self._new_carried = set()
        close = self.calendar.close_utc
        for e in sorted(self._pending):
            keep = []
            for o in self._pending[e]:
                closed = close(o.first_session) <= at
                if closed and self.unfilled == "carry_closed":
                    keep.append(o)
                    if (o.decision, e) not in self._carried:
                        self._carried.add((o.decision, e))
                        self._new_carried.add((o.decision, e))
                        self.counters["orders_carried"] += 1
                else:
                    cancelled.append(o)
                    self.counters["unfilled_orders"] += 1
                    if closed:
                        self.counters["cancelled_after_session_closed"] += 1
            if keep:
                self._pending[e] = keep
                carried.extend(keep)
            else:
                del self._pending[e]
        self._settled_at = at
        return cancelled, carried

    def place(self, orders: list[Order], at: datetime) -> int:
        """Check and queue the decision's orders (after what is carried). An order of zero units is not queued.
        Returns how many pending orders were cancelled: ``settle(at)``'s, when it was not called at ``at``."""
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
        cancelled = 0 if self._settled_at == at else len(self.settle(at)[0])
        placed = [o for o in orders if o.units != 0.0]
        for o in placed:
            self._pending.setdefault(o.entity, []).append(o)
        self.counters["orders_placed"] += len(placed)
        return cancelled

    def pending(self) -> dict[str, list[Order]]:
        """The pending orders per entity, oldest first (copies)."""
        return {e: list(v) for e, v in self._pending.items()}

    def pending_units(self) -> dict[str, float]:
        """The units still to fill per entity (the sum of its pending orders)."""
        return {e: math.fsum(o.units for o in v) for e, v in self._pending.items()}

    def cancel(self, entity: str, reason: str, at: datetime) -> int:
        """Cancel every pending order of ``entity`` (each counted ``cancelled_<reason>``); returns how many."""
        if reason not in CANCEL_REASONS:
            raise QuantLabError(
                "bad_reason", f"cancel reason must be one of {CANCEL_REASONS}, got {reason!r}"
            )
        gone = self._pending.pop(entity, None)
        if not gone:
            return 0
        self.counters[f"cancelled_{reason}"] += len(gone)
        if at == self._settled_at:  # carried at this decision and cancelled there: it was never carried
            for o in gone:
                if (o.decision, entity) in self._new_carried:
                    self._new_carried.discard((o.decision, entity))
                    self._carried.discard((o.decision, entity))
                    self.counters["orders_carried"] -= 1
        return len(gone)

    def on_mark(self, ev: NewMark, ledger) -> list[TradeRecord]:
        """Fill the pending orders of this mark's entity that the rule allows, oldest first, and book them as one
        trade of their net units (one cost, on the net value: see ``_records``). The tracker emits ``NewMark``
        only for a session after the entity's mark, so "newer than the mark" holds by construction; the ledger
        must have booked this mark already (the fill books after the session's growth)."""
        if not isinstance(ev, NewMark):
            raise QuantLabError("bad_event", f"on_mark takes a NewMark, got {type(ev).__name__}")
        if ledger.mark(ev.entity) != ev.session:
            raise QuantLabError(
                "mark_not_applied",
                f"apply the {ev.session} mark of {ev.entity!r} to the ledger before on_mark",
            )
        fills = self._take(ev.entity, ev.known_at, ev.observed_at, ev.session)
        if not fills:
            return []
        booking = ledger.trade(ev.entity, _net(fills), ev.known_at, ev.session, self._cost_bp(ev.entity))
        return self._records(fills, booking.value, booking.cost, ledger.level(ev.entity), ev.value, ev.session,
                             ev.known_at, ev.observed_at)  # fmt: skip

    def on_marks(self, batch: MarkBatch, ledger) -> list[TradeRecord]:
        """``on_mark`` for every mark of a batch already booked, in batch order, with one ``ledger.trades`` call
        (each entity once, at its net units): the fills equal calling ``on_mark`` on each mark in order, to the
        bit."""
        pend = self._pending
        if not pend:
            return []
        where, mark = batch.index, ledger.mark
        ents, sessions, known, observed = batch.entities, batch.sessions, batch.known, batch.observed
        groups: list[tuple[int, list[Order]]] = []
        for j in sorted(where[e] for e in pend if e in where):
            e, s = ents[j], sessions[j]
            if mark(e) != s:
                raise QuantLabError(
                    "mark_not_applied", f"apply the {s} mark of {e!r} to the ledger before on_mark"
                )
            got = self._take(e, known[j], observed[j], s)
            if got:
                groups.append((j, got))
        if not groups:
            return []
        names = [ents[j] for j, _ in groups]
        cost_bp = np.array([self._cost_bp(e) for e in names])
        units = np.array([_net(g) for _, g in groups])
        tau, cost = ledger.trades(names, units, [sessions[j] for j, _ in groups], cost_bp)
        price = batch.values.tolist()
        out: list[TradeRecord] = []
        for (j, g), v, c in zip(groups, tau.tolist(), cost.tolist(), strict=True):
            out += self._records(g, v, c, ledger.level(ents[j]), price[j], sessions[j], known[j], observed[j])
        return out

    def _take(self, entity: str, known_at: datetime, observed_at: datetime, session: date) -> list[Order]:
        """Remove and return the entity's pending orders the fill rule allows on this print, oldest first."""
        queue = self._pending.get(entity)
        if not queue:
            return []
        fills = [o for o in queue if _fills(known_at, observed_at, session, o)]
        if fills:
            rest = [o for o in queue if not any(o is f for f in fills)]
            if rest:
                self._pending[entity] = rest
            else:
                del self._pending[entity]
        return fills

    def _records(self, fills: list[Order], value: float, cost: float, level: float, price: float, session: date,
                 known_at: datetime, observed_at: datetime) -> list[TradeRecord]:  # fmt: skip
        """One record per filled order. One order keeps the booking's value and cost. Several orders booked as one
        trade of their net units [OURS: their fills cancel out in the market, so one cost on the net value]: each
        records its own value (``units L``) and the net cost split in proportion to ``|units|``."""
        for o in fills:
            if session > o.first_session:
                self.counters["filled_after_first_session"] += 1
        if len(fills) == 1:
            o = fills[0]
            return [TradeRecord(o.decision, o.entity, o.units, value, price, cost, session, o.placed_at, known_at,
                                observed_at)]  # fmt: skip
        gross = math.fsum(abs(o.units) for o in fills)
        return [
            TradeRecord(o.decision, o.entity, o.units, o.units * level, price, cost * abs(o.units) / gross, session,
                        o.placed_at, known_at, observed_at)
            for o in fills
        ]  # fmt: skip

    def _cost_bp(self, entity: str) -> float:
        c = self._costs.get(entity)
        if c is None:  # the class of an entity never changes once known (a mark comes after it)
            c = self._costs[entity] = (self.book.cost_bp(entity) if self.book is not None else None) or 0.0
        return c


def _net(orders: list[Order]) -> float:
    """The net units of orders filling together (``math.fsum``, as every sum of pending units)."""
    return math.fsum(o.units for o in orders)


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


def replaced_decisions(sheet, decisions=None) -> tuple[int, ...]:
    """``replaced_before_session`` on the sheet's schedule (``decisions``, by default the whole of it), its rule and
    calendar. Reads no data."""
    from quant_lab.backtest.schedule import availability_rule, decision_schedule
    from quant_lab.pit.calendar import TradingCalendar

    ds = decision_schedule(sheet) if decisions is None else decisions
    return replaced_before_session(ds, availability_rule(sheet), TradingCalendar(sheet.schedule.calendar))


def check_orders_can_fill(sheet, decisions=None) -> tuple[int, ...]:
    """The sheet's decisions whose orders are replaced before their session (``replaced_decisions``);
    ``[orders_cannot_fill]`` when they are at least ``ORDERS_REPLACED_REFUSE_MIN`` and at least
    ``ORDERS_REPLACED_REFUSE_SHARE`` of the decisions but the last. Reads no data."""
    from quant_lab.backtest.schedule import calendar_place, decision_schedule, regular_close

    ds = decision_schedule(sheet) if decisions is None else decisions
    replaced = replaced_decisions(sheet, ds)
    n = len(ds) - 1
    if len(replaced) < ORDERS_REPLACED_REFUSE_MIN or len(replaced) < ORDERS_REPLACED_REFUSE_SHARE * n:
        return replaced
    name = sheet.schedule.calendar
    close = f"{regular_close(name, sheet.period.start, sheet.period.end).strftime('%H:%M')} {calendar_place(name)}"
    av = sheet.execution.availability
    lag = f", lag_sessions {av.lag_sessions}" if av.lag_sessions else ""
    fixes = []
    if av.lag_sessions:
        fixes.append("set execution.availability.lag_sessions to 0")
    if av.cutoff_local != "close":
        fixes.append(f"set execution.availability.cutoff_local to close (the session's close, {close} on a regular "
                     "day) to trade the same session")  # fmt: skip
    fixes.append("leave schedule.time and execution.availability.cutoff_local at close (the defaults)")
    fixes.append("decide less often (weekly or monthly)")
    raise QuantLabError(
        "orders_cannot_fill",
        f"{len(replaced)} of {n} decisions' orders ({len(replaced) / n:.1%}) on {name} are replaced before their "
        f"session closes (refused from {ORDERS_REPLACED_REFUSE_SHARE:.0%} and {ORDERS_REPLACED_REFUSE_MIN}): with "
        f"schedule.time {sheet.schedule.time} and cutoff_local {av.cutoff_local}{lag}, each order goes to a session "
        f"whose close ({close} on a regular day) comes after the next decision, which replaces it; "
        + ", or ".join(fixes),
    )


def get_executor(name: str, rule: AvailabilityRule, book=None, *, calendar: TradingCalendar,
                 unfilled: Literal["carry_closed", "cancel"]) -> Executor:  # fmt: skip
    """The executor ``name`` (only ``default``: ``DefaultExecutor``), on ``calendar`` with ``unfilled``."""
    if name == "default":
        return DefaultExecutor(rule, book, calendar=calendar, unfilled=unfilled)
    raise QuantLabError("unknown_executor", f"unknown executor {name!r}; the only one is 'default'")
