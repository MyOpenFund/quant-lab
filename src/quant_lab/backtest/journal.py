"""The hash-chained journal (``journal.jsonl``, schema ``quant-lab/journal/v1``) and its check without data.

One ``JournalLine`` per decision ``d`` records the decision (instant, view, reads, universe, model, prediction,
target) and what its interval booked, from ``t_d`` to the next decision (or to the root's instant after the
last one): trades, cancelled orders, the cash legs, each touched position as ``{start, steps, end}`` and the
growths of the marks. Steps are applied in order: ``["g", R]`` multiplies the value by the mark's growth,
``["t", tau]`` adds a trade value, ``["c", x]`` adds a correction's change of the position's value and ``["d",
V]`` closes the position at a delisting (its value goes to cash). ``repriced`` (omitted when empty) lists the
fills re-priced at a corrected print, ``(entity, session, d_value, d_cost)``: the cash paid for the value and the
cost differences, booked in the ``repricing`` leg (a journal without that leg reads it as 0). ``carried`` (omitted
when empty) lists the orders of earlier decisions carried at the decision, and ``levels`` (omitted when empty)
the level changes without a growth booked in the interval (a correction, a rescale), per entity ``(n, ratio)``
with ``n`` the entity's growths booked before it. ``exits`` (omitted when empty; written only under a table of
exits) lists the exits booked: the entity, the session of its last price, the return and the case.

Each line carries ``prev_hash`` and ``hash``: ``hash`` is the sha256 of the line's canonical JSON without
``hash`` (sorted keys, no whitespace, UTF-8, an optional non-finite float written as null, datetimes as aware
UTC ISO strings truncated to the microsecond, dates as ISO dates), and the first line's ``prev_hash`` is
``journal_genesis(sheet_hash, data_fingerprint)``. Required floats (values, weights, growths, steps) are
finite: a non-finite one is refused when the journal is built (``[journal_not_finite]``). Lines validate
strictly, on construction, on assignment and on read (no numeric strings, no float for an integer).

``check_journal_lines`` re-derives the bookkeeping from the lines alone: the chain, monotone decisions, reads
before the decision, the universe and prediction summaries, fills after their decisions, weights that
reconcile (with exposure and turnover), positions (tied to the line's growths and trades), cash and equity
that recompute (the cash with ``d_value + d_cost`` of each re-priced fill, which the ``repricing`` leg must
equal), and the last hash bound
into the result. It reads no data, so it certifies bookkeeping, not the absence of look-ahead; the cash legs
(interest, borrow, financing, late entries), a correction's P&L and a trade's ``units x price`` need the data
and are not re-derived.

``check_journal(run_dir, sheet_path=, data_dir=, with_data=)`` checks a run directory (``journal.jsonl`` and
what ``result.json`` binds); with the data it rebuilds the sheet's catalog and re-derives the schedule, every
growth, fill, stale cancellation and delisting through the independent reference path
(``quant_lab.backtest.reference``), every re-priced fill both ways (``repricing_rederived``: each revision of a
traded print has its record, ``d_value = tau (ratio - 1)`` with the reference's level ratio, and each record such
a revision), and checks every decision's observation clocks.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError

from quant_lab.backtest.accounting import LEGS
from quant_lab.backtest.jobs import require_completed
from quant_lab.backtest.portfolio import WEIGHTS_TOL
from quant_lab.backtest.sheet import (
    EARLIER_SHEET_REVISIONS,
    UTCDatetime,
    earlier_sheet_hash,
    load_sheet,
    verified_sheet_hash,
)
from quant_lab.backtest.universe import members_hash
from quant_lab.errors import QuantLabError

__all__ = [
    "ENTITY_LISTING_MAX",
    "JOURNAL_SCHEMA",
    "CheckItem",
    "JournalCheck",
    "JournalLine",
    "build_journal",
    "check_journal",
    "check_journal_lines",
    "journal_genesis",
    "line_hash",
    "prediction_summary",
    "read_journal",
    "write_journal",
]

JOURNAL_SCHEMA = "quant-lab/journal/v1"
ENTITY_LISTING_MAX = 500  # a universe is listed by name up to this many entities
TOP_N = 5  # the prediction's top and bottom names listed (the v1 field names top5 and bottom5 carry it)
# WEIGHTS_TOL (from portfolio): |sum of weights + cash - 1| [OURS]
# positions, cash and equity recompute within VALUE_TOL times a scale [OURS: the scale makes the 1e-10
# tolerance relative for large books and absolute near zero, as the ledger identity does; a position scales
# on max(1, |V|), cash on max(1, |start|, sum |legs|, sum |cash moves|), equity on the gross book]
VALUE_TOL = 1e-10
ORDER_WEIGHT_TOL = 1e-9
"""[OURS] A target weight further than this from the held weight (carried values included) means the decision
placed an order on the name, which the journal must show filled, carried or cancelled."""
MAX_DETAILS = 5  # failing lines named in a check's detail, then a count of the rest
_OMITTED_WHEN_EMPTY = (
    "repriced",
    "carried",
    "levels",
    "exits",
)  # optional line fields left out of the JSON (and the hash) when empty

Step = tuple[Literal["g", "t", "c", "d"], FiniteFloat]


class _Rec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)


class UniverseRecord(_Rec):
    count: int
    hash: str
    entities: list[str] | None = None


class ModelRef(_Rec):
    name: str
    version: str


class PredictionRecord(_Rec):
    hash: str
    count: int
    nan_count: int
    top5: list[tuple[str, FiniteFloat]] = Field(max_length=TOP_N)
    bottom5: list[tuple[str, FiniteFloat]] = Field(max_length=TOP_N)


class TargetRecord(_Rec):
    weights: dict[str, FiniteFloat]
    cash: FiniteFloat


class Exposure(_Rec):
    gross: FiniteFloat
    net: FiniteFloat


class TradeLine(_Rec):
    decision: int
    entity: str
    units: FiniteFloat
    value: FiniteFloat
    price: FiniteFloat
    cost: FiniteFloat
    session: date
    decision_at: UTCDatetime
    fill_at: UTCDatetime
    observed_at: UTCDatetime


class CancelLine(_Rec):
    entity: str
    reason: Literal["stale", "unfilled", "end_of_run"]
    at: UTCDatetime
    decision: int | None = None  # the cancelled order's decision (omitted when None: journals written before)


class CarriedLine(_Rec):
    """An order of an earlier ``decision`` carried at this line's decision: its session had closed, its price
    was not known yet. ``value`` is ``units`` at the entity's last level then, the value counted as held."""

    entity: str
    decision: int
    units: FiniteFloat
    first_session: date
    value: FiniteFloat


class RepricedLine(_Rec):
    entity: str
    session: date
    d_value: FiniteFloat
    d_cost: FiniteFloat


class ExitLine(_Rec):
    """An exit booked under a table of exits: ``session`` the last price's, ``case`` one of ``exits.EXIT_CASES``."""

    model_config = ConfigDict(populate_by_name=True)

    entity: str
    session: date
    ret: FiniteFloat = Field(alias="return")
    case: str


class CashRecord(_Rec):
    start: FiniteFloat
    legs: dict[str, FiniteFloat]
    end: FiniteFloat


class PositionRecord(_Rec):
    start: FiniteFloat
    steps: list[Step]
    end: FiniteFloat


class JournalLine(_Rec):
    model_config = ConfigDict(populate_by_name=True)  # strict, validated on assignment, as every record

    schema_: Literal[JOURNAL_SCHEMA] = Field(JOURNAL_SCHEMA, alias="schema")  # type: ignore[valid-type]
    # decision
    decision_id: int
    t_d: UTCDatetime
    view_as_of: UTCDatetime
    # reads (the decision view's tree log, child views included)
    max_known_at: dict[str, UTCDatetime | None]
    system_knowledge_reads: list[str]
    access_fingerprint: str
    newest_price_age_hours: float | None
    mark_age_hours: float | None
    # universe, model, prediction
    universe: UniverseRecord
    refit: bool
    model: ModelRef
    state_fingerprint: str | None
    replayed: bool
    prediction: PredictionRecord
    # portfolio
    target: TargetRecord | None
    equity_at_decision: FiniteFloat
    exposure: Exposure
    turnover: FiniteFloat
    skipped: str | None
    # interval
    trades: list[TradeLine]
    cancelled: list[CancelLine]
    cash: CashRecord
    positions: dict[str, PositionRecord]
    growths: dict[str, list[tuple[date, FiniteFloat]]]
    repriced: list[RepricedLine] = Field(default_factory=list)  # omitted from the JSON when empty
    carried: list[CarriedLine] = Field(default_factory=list)  # omitted from the JSON when empty
    # per entity, the level changes without a growth (a correction, a rescale) as (growths booked before, ratio);
    # omitted from the JSON when empty
    levels: dict[str, list[tuple[int, FiniteFloat]]] = Field(default_factory=dict)
    exits: list[ExitLine] = Field(default_factory=list)  # omitted from the JSON when empty
    equity_end: FiniteFloat
    # chain
    prev_hash: str
    hash: str = ""


class CheckItem(BaseModel):
    ok: bool
    detail: str = ""


class JournalCheck(BaseModel):
    ok: bool
    checks: dict[str, CheckItem]
    n_lines: int
    last_hash: str | None


# --- hashing ------------------------------------------------------------------------------------------------


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _clean(x: Any) -> Any:
    """JSON-ready data with non-finite floats as null."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    return x


def _dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _canonical(obj: Any) -> str:
    return _dumps(_clean(obj))


def _line_json(line: JournalLine, *, with_hash: bool) -> str:
    # pydantic writes the JSON (non-finite floats as null, datetimes as ISO); the json module sorts the keys
    raw = json.loads(line.model_dump_json(by_alias=True, exclude=None if with_hash else {"hash"}))
    for key in _OMITTED_WHEN_EMPTY:  # a journal without them hashes as it did before they existed
        if not raw.get(key, True):
            del raw[key]
    for c in raw.get("cancelled", ()):
        if c.get("decision", 0) is None:
            del c["decision"]
    return _dumps(raw)


def journal_genesis(sheet_hash: str, data_fingerprint: str) -> str:
    """The first line's ``prev_hash``: it binds the journal to the variant and the data."""
    return _sha(f"{JOURNAL_SCHEMA}|{sheet_hash}|{data_fingerprint}")


def line_hash(line: JournalLine) -> str:
    """The sha256 of the line's canonical JSON without ``hash``."""
    return _sha(_line_json(line, with_hash=False))


# --- files --------------------------------------------------------------------------------------------------


def write_journal(lines: Sequence[JournalLine], path: str | Path) -> None:
    """One canonical JSON line per decision (UTF-8, ``\\n``)."""
    text = "".join(_line_json(x, with_hash=True) + "\n" for x in lines)
    Path(path).write_text(text, encoding="utf-8")


def read_journal(path: str | Path) -> list[JournalLine]:
    """The lines of a journal file; an unreadable line is refused with ``[bad_journal]`` naming it."""
    out: list[JournalLine] = []
    for i, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        if not raw.strip():
            continue
        try:
            out.append(JournalLine.model_validate_json(raw))
        except ValidationError as e:
            first = str(e).splitlines()[0]
            raise QuantLabError("bad_journal", f"line {i}: {first}") from None
    return out


# --- building -----------------------------------------------------------------------------------------------


def _pairs(values: Mapping[str, float]) -> list[list]:
    return [[e, s] for e, s in sorted((str(e), float(s)) for e, s in values.items())]


def prediction_summary(pred) -> PredictionRecord:
    """Hash, count, NaN count, and the top and bottom ``TOP_N`` finite scores (ties by entity). The hash is
    over the scores sorted by entity (NaN as null) or, when the prediction has expected returns or
    uncertainties, over ``{"scores", "expected_return", "uncertainty"}`` with each sorted the same way."""
    pairs = _pairs(pred.scores)
    items = [(e, s) for e, s in pairs]
    finite = [(e, s) for e, s in items if math.isfinite(s)]
    top = sorted(finite, key=lambda x: (-x[1], x[0]))[:TOP_N]
    bottom = sorted(finite, key=lambda x: (x[1], x[0]))[:TOP_N]
    nan_count = sum(1 for _, s in items if math.isnan(s))
    er, unc = getattr(pred, "expected_return", None), getattr(pred, "uncertainty", None)
    if er is not None or unc is not None:
        text = _canonical({"scores": pairs, "expected_return": None if er is None else _pairs(er),
                           "uncertainty": None if unc is None else _pairs(unc)})  # fmt: skip
    else:
        text = _canonical(pairs) if nan_count or len(finite) < len(items) else _dumps(pairs)
    return PredictionRecord(
        hash=_sha(text),
        count=len(items),
        nan_count=nan_count,
        top5=top,
        bottom5=bottom,
    )


def _jsonable(x: Any) -> Any:
    if isinstance(x, date):  # datetimes are dates too: aware views log UTC instants
        return x.isoformat()
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if x is None or isinstance(x, str | int | float | bool):
        return x
    raise QuantLabError(
        "journal_unhashable_read", f"a read argument of type {type(x).__name__} has no canonical JSON form"
    )


def _hours(t_d: datetime, t: datetime | None) -> float | None:
    return None if t is None else (t_d - t).total_seconds() / 3600.0


def _reads(log, t_d, system_tables, price_tables) -> tuple[dict, list[str], str, float | None]:
    """Per source the largest observation clock read, the system-knowledge tables read, the log's
    fingerprint and the age of the newest price read (hours)."""
    top: dict[str, Any] = {}
    system: set[str] = set()
    newest = None
    for r in log:
        src = r.args[0] if r.args else ""
        key = (src, r.args[1]) if len(r.args) > 1 and isinstance(r.args[1], str) else None
        if key is not None and key in system_tables:
            system.add(f"{key[0]}:{key[1]}")
            continue
        m = r.max_known_at
        if src not in top or (m is not None and (top[src] is None or m > top[src])):
            top[src] = m
        if m is not None and key is not None and key in price_tables and (newest is None or m > newest):
            newest = m
    fp = _sha(_canonical([[r.method, _jsonable(r.args), r.n_items, _jsonable(r.max_known_at)] for r in log]))
    return top, sorted(system), fp, _hours(t_d, newest)


def _trade(t) -> TradeLine:
    return TradeLine(
        decision=t.decision, entity=t.entity, units=t.units, value=t.value, price=t.price, cost=t.cost,
        session=t.session, decision_at=t.decision_at, fill_at=t.fill_at, observed_at=t.observed_at,
    )  # fmt: skip


def _cancel(c: tuple) -> CancelLine:
    """A cancellation ``(entity, reason, at)`` or ``(entity, reason, at, decision)``."""
    return CancelLine(entity=c[0], reason=c[1], at=c[2], decision=c[3] if len(c) > 3 else None)


def build_journal(
    *,
    sheet_hash: str,
    data_fingerprint: str,
    decision_lines: Sequence[Mapping],
    intervals: Sequence,
    predictions: Mapping[int, Any],
    targets: Mapping[int, Any],
    fits: Mapping[int, str],
    model_name: str,
    model_version: str,
    system_tables: frozenset = frozenset(),
    price_tables: frozenset = frozenset(),
) -> list[JournalLine]:
    """The journal of a run from its decision lines and interval records (one interval per decision). A
    non-finite value in a required float is refused with ``[journal_not_finite]``, any other invalid value
    with ``[journal_invalid]``."""
    lines: list[JournalLine] = []
    prev = journal_genesis(sheet_hash, data_fingerprint)
    state = None
    for dl, rec in zip(decision_lines, intervals, strict=True):
        k = dl["decision"]
        t_d = dl["t_d"]
        if k in fits:
            state = fits[k]
        top, system, fp, age = _reads(dl["tree_log"], t_d, system_tables, price_tables)
        members = dl["universe"]
        tgt = targets.get(k)
        held = dl["held"]
        w = dict(tgt.weights) if tgt is not None else None
        gross, net, turnover = _exposure_and_turnover(w, held)
        try:
            line = JournalLine(
                decision_id=k,
                t_d=t_d,
                view_as_of=dl["view_as_of"],
                max_known_at=top,
                system_knowledge_reads=system,
                access_fingerprint=fp,
                newest_price_age_hours=age,
                mark_age_hours=_hours(t_d, dl.get("mark_known_at")),
                universe=UniverseRecord(
                    count=len(members),
                    hash=dl["universe_hash"],
                    entities=list(members) if len(members) <= ENTITY_LISTING_MAX else None,
                ),
                refit=k in fits,
                model=ModelRef(name=model_name, version=model_version),
                state_fingerprint=state,
                replayed=bool(dl.get("replayed", False)),
                prediction=prediction_summary(predictions[k]),
                target=None if tgt is None else TargetRecord(weights=w, cash=float(tgt.cash)),
                equity_at_decision=dl["equity"],
                exposure=Exposure(gross=gross, net=net),
                turnover=turnover,
                skipped=dl["skipped"],
                trades=[_trade(t) for t in rec.trades],
                cancelled=[_cancel(c) for c in rec.cancelled],
                carried=[
                    CarriedLine(entity=e, decision=k_, units=u, first_session=fs, value=v)
                    for e, k_, u, fs, v in dl.get("carried", ())
                ],
                cash=CashRecord(start=rec.cash_start, legs=dict(rec.cash_legs), end=rec.cash_end),
                positions={
                    e: PositionRecord(start=p["start"], steps=p["steps"], end=p["end"])
                    for e, p in rec.positions.items()
                },
                growths=rec.growths,
                levels=getattr(rec, "levels", {}),
                repriced=[
                    RepricedLine(entity=r.entity, session=r.session, d_value=r.d_value, d_cost=r.d_cost)
                    for r in getattr(rec, "repriced", ())
                ],
                exits=[
                    ExitLine(entity=x.entity, session=x.mark, ret=x.ret, case=x.case)
                    for x in getattr(rec, "exits", ())
                ],
                equity_end=rec.equity_end,
                prev_hash=prev,
            )
        except ValidationError as e:
            where = " ".join(x.strip() for x in str(e).splitlines()[1:3])
            finite = all(err["type"] == "finite_number" for err in e.errors())
            raise QuantLabError(
                "journal_not_finite" if finite else "journal_invalid", f"decision {k}: {where}"
            ) from None
        line.hash = line_hash(line)
        prev = line.hash
        lines.append(line)
    return lines


def _exposure_and_turnover(
    weights: Mapping[str, float] | None, held: Mapping[str, float]
) -> tuple[float, ...]:
    """Gross and net exposure of the target (of the holdings when there is none) and the turnover
    ``sum |target weight - held weight|`` (0 without a target). Exact sums (``math.fsum``), so the result
    does not depend on the iteration order of the names."""
    if weights is None:
        return math.fsum(abs(x) for x in held.values()), math.fsum(held.values()), 0.0
    turnover = math.fsum(abs(weights.get(e, 0.0) - held.get(e, 0.0)) for e in set(weights) | set(held))
    return math.fsum(abs(x) for x in weights.values()), math.fsum(weights.values()), turnover


# --- the check ----------------------------------------------------------------------------------------------


class _Fails:
    def __init__(self) -> None:
        self.items: list[str] = []

    def add(self, i: int, what: str) -> None:
        self.items.append(f"line {i}: {what}")

    def item(self) -> CheckItem:
        if not self.items:
            return CheckItem(ok=True)
        shown = "; ".join(self.items[:MAX_DETAILS])
        more = len(self.items) - MAX_DETAILS
        return CheckItem(ok=False, detail=shown + (f" (and {more} more)" if more > 0 else ""))


def _close(a: float, b: float, scale: float) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= VALUE_TOL * max(1.0, abs(scale))


def _walk(start: float, steps: Sequence[Step]) -> tuple[float, list[tuple[float, float]]]:
    """The value after the steps, and each ``d`` step's recorded value with the running value it closed."""
    v = start
    closed = []
    for kind, x in steps:
        if kind == "g":
            v *= x
        elif kind == "d":
            closed.append((x, v))
            v = 0.0
        else:
            v += x
    return v, closed


def _is_subsequence(part: Sequence[float], whole: Sequence[float]) -> bool:
    it = iter(whole)
    return all(any(x == y for y in it) for x in part)


def tie_steps(x: JournalLine, e: str) -> tuple[str | None, list[tuple[str, float, Any]]]:
    """Walk position ``e`` of line ``x`` against the line's own growths and trades: a held position takes every
    booked growth of the entity, in order; a flat one takes none; a ``t`` step comes right after the mark of its
    trade's session (the fill books after that session's growth), one per trade. Returns the first failure (or
    None) and the steps, each with its mark session (``g``), its trade (``t``) or None (``c``, ``d``)."""
    p = x.positions[e]
    marks = list(x.growths.get(e, ()))
    groups = _fill_groups(x, e)
    ptr, v, out = 0, p.start, []
    for kind, val in p.steps:
        if kind == "g":
            if v == 0.0:
                return f"{e!r} takes a growth while flat", out
            if ptr >= len(marks) or marks[ptr][1] != val:
                return f"{e!r} has a growth step that is not its next booked growth", out
            out.append((kind, val, marks[ptr][0]))
            ptr += 1
            v *= val
        elif kind == "t":
            if not groups:
                return f"{e!r} has a trade step without a trade", out
            g = groups.pop(0)
            t = g[0]
            total = math.fsum(u.value for u in g)
            if not _close(val, total, max(abs(val), math.fsum(abs(u.value) for u in g))):
                return f"{e!r} has a trade step {val!r}, its fill at {t.session} books {total!r}", out
            while ptr < len(marks) and marks[ptr][0] <= t.session:
                if v != 0.0 and marks[ptr][0] != t.session:
                    return f"{e!r} is held through {marks[ptr][0]} without its growth", out
                if v != 0.0:
                    return f"{e!r} trades at {t.session} before the growth of that session", out
                ptr += 1
            if ptr == 0 or marks[ptr - 1][0] != t.session:
                return f"{e!r} trades at {t.session} with no mark of that session before it", out
            out.append((kind, val, t))
            v += val
        else:
            out.append((kind, val, None))
            v = 0.0 if kind == "d" else v + val
    if groups:
        return f"{e!r} has a trade without its trade step", out
    if v != 0.0 and ptr < len(marks):
        return f"{e!r} is held through {marks[ptr][0]} without its growth", out
    return None, out


def _fill_groups(x: JournalLine, e: str) -> list[list[TradeLine]]:
    """The trades of ``e`` in line ``x`` grouped by fill (session and instant), in order: the orders of one name
    filling on one print book one trade step, at their net value."""
    groups: dict[tuple, list[TradeLine]] = {}
    for t in x.trades:
        if t.entity == e:
            groups.setdefault((t.session, t.fill_at), []).append(t)
    # the executor books the net units (``math.fsum``): zero net units, or a zero value, book no step
    return [g for g in groups.values() if math.fsum(t.units for t in g) != 0.0 and any(t.value for t in g)]


@dataclass
class _Order:
    carried: list[tuple[int, CarriedLine]]
    ends: list[int]  # the lines that fill or cancel it


def _orders(lines: Sequence[JournalLine]) -> dict[tuple[str, int], _Order]:
    """Every order a carried line, a trade of an earlier decision or a cancellation names: its carried lines and
    the lines where it fills or is cancelled."""
    out: dict[tuple[str, int], _Order] = {}

    def get(key):
        return out.setdefault(key, _Order([], []))

    for i, x in enumerate(lines):
        for c in x.carried:
            get((c.entity, c.decision)).carried.append((i, c))
        for t in x.trades:
            get((t.entity, t.decision)).ends.append(i)
        for c in x.cancelled:
            if c.decision is not None:
                get((c.entity, c.decision)).ends.append(i)
    return out


def _order_life(i: int, x: JournalLine, life: dict, fills: _Fails) -> None:
    """An order is live from its decision until its fill or its cancellation: a carried line at line ``i`` needs the
    order live, carried at ``i - 1`` unless placed there, with the units and first session of its other carried
    lines; an order fills or is cancelled once; a cancellation of an earlier decision's order needs its carried
    line; a carried trade is the carried value grown to its fill and its session is not before the order's first
    session."""
    seen: set[tuple[str, int]] = set()
    for c in x.carried:
        key = (c.entity, c.decision)
        if key in seen:
            fills.add(i, f"carried order on {c.entity!r} of decision {c.decision} listed twice")
            continue
        seen.add(key)
        o = life[key]
        lines_ = [k for k, _ in o.carried]
        if o.ends and min(o.ends) < i:
            fills.add(
                i, f"carried order on {c.entity!r} of decision {c.decision} after its fill or cancellation"
            )
        if i > c.decision + 1 and i - 1 not in lines_:
            fills.add(
                i,
                f"carried order on {c.entity!r} of decision {c.decision} not carried at the decision before",
            )
        first = o.carried[0][1]
        if c.units != first.units or c.first_session != first.first_session:
            fills.add(i, f"carried order on {c.entity!r} of decision {c.decision} changes its units or first "
                         "session between its carried lines")  # fmt: skip
        if len(o.ends) > 1 and i == o.carried[0][0]:
            fills.add(
                i, f"order on {c.entity!r} of decision {c.decision} filled or cancelled {len(o.ends)} times"
            )
    carried = {(c.entity, c.decision): c for c in x.carried}
    for c in x.cancelled:
        if c.decision is not None and c.decision < x.decision_id and (c.entity, c.decision) not in carried:
            fills.add(i, f"cancellation of {c.entity!r} of decision {c.decision} without a carried line")
    for t in x.trades:
        via = carried.get((t.entity, t.decision))
        if via is None or t.decision == x.decision_id:
            continue
        if t.session < via.first_session:
            fills.add(i, f"trade on {t.entity!r} of decision {t.decision} at {t.session}, before its first session "
                         f"{via.first_session}")  # fmt: skip
        grown = via.value  # through the growths and the level changes booked before the fill, in order
        changes = list(x.levels.get(t.entity, ()))
        for n, (s, r) in enumerate(x.growths.get(t.entity, ())):
            while changes and changes[0][0] <= n:
                grown *= changes.pop(0)[1]
            grown *= r
            if s == t.session:
                break
        if not _close(grown, t.value, max(abs(grown), abs(t.value))):
            fills.add(i, f"trade on {t.entity!r} of decision {t.decision} books {t.value!r}, its carried value "
                         f"grown to {t.session} is {grown!r}")  # fmt: skip


def _netted_fills(i: int, x: JournalLine, fills: _Fails) -> None:
    """Records of one name and one print share its level (``value / units``), and the net cost in proportion to
    ``|units|``; every record of a name and session has one level."""
    groups: dict[tuple, list[TradeLine]] = {}
    for t in x.trades:
        groups.setdefault((t.entity, t.session), []).append(t)
    for (e, s), g in groups.items():
        rated = [t for t in g if t.units != 0.0]
        if len(rated) < 2:
            continue
        level = rated[0].value / rated[0].units
        if any(not _close(t.value / t.units, level, abs(level)) for t in rated[1:]):
            fills.add(i, f"trades on {e!r} at {s} record different levels (value over units)")
        gross = math.fsum(abs(t.units) for t in rated)
        cost = math.fsum(t.cost for t in rated)
        if any(not _close(t.cost * gross, cost * abs(t.units), cost * gross) for t in rated):
            fills.add(i, f"trades on {e!r} at {s} split their cost otherwise than by units")


def check_journal_lines(
    lines: Sequence[JournalLine], *, last_hash: str | None = None, genesis: str | None = None
) -> JournalCheck:
    """Check a journal without the data. ``last_hash`` (from ``result.json``) must equal the last line's
    hash, or the genesis for an empty journal; ``genesis`` (from the sheet hash and data fingerprint), when
    given, must be the first line's ``prev_hash`` (and the first line must be decision 0)."""
    names = ("chain", "monotone_decisions", "reads_before_decision", "universe_and_prediction",
             "fills_after_decisions", "weights_reconcile", "positions_recompute", "cash_recomputes",
             "equity_recomputes")  # fmt: skip
    f = {n: _Fails() for n in names}
    chain, mono, reads, summary = (
        f["chain"],
        f["monotone_decisions"],
        f["reads_before_decision"],
        f["universe_and_prediction"],
    )
    fills, weights, pos, cash, equity = (f[n] for n in names[4:])
    prev = genesis
    decision_at = {x.decision_id: x.t_d for x in lines}  # a carried trade's decision instant
    life = _orders(lines)
    # a journal whose cancellations all name their decision lists every order (an older one does not)
    named = all(c.decision is not None for x in lines for c in x.cancelled)
    for i, x in enumerate(lines):
        # chain
        if x.schema_ != JOURNAL_SCHEMA:
            chain.add(i, f"schema {x.schema_!r}")
        if line_hash(x) != x.hash:
            chain.add(i, "hash does not match the line")
        if prev is not None and x.prev_hash != prev:
            chain.add(
                i, "prev_hash does not match " + ("the genesis" if i == 0 else "the previous line's hash")
            )
        prev = x.hash
        before = lines[i - 1] if i else None
        after = lines[i + 1] if i + 1 < len(lines) else None
        # monotone decisions
        if before is not None and not (x.decision_id == before.decision_id + 1 and x.t_d > before.t_d):
            mono.add(i, f"decision {x.decision_id} at {x.t_d.isoformat()} does not follow decision "
                        f"{before.decision_id} at {before.t_d.isoformat()}")  # fmt: skip
        if i == 0 and genesis is not None and x.decision_id != 0:
            mono.add(i, f"the first line after the genesis is decision {x.decision_id}, not 0")
        if x.view_as_of != x.t_d:
            mono.add(i, "the decision view is not at the decision instant")
        # reads before the decision
        for src, t in sorted(x.max_known_at.items()):
            if t is not None and t > x.t_d:
                reads.add(i, f"source {src!r} read a clock {t.isoformat()} after the decision")
        sk = x.system_knowledge_reads
        if sk != sorted(set(sk)) or any(":" not in r for r in sk):
            reads.add(i, "system-knowledge reads are not a sorted list of distinct source:series names")
        for what, age in (
            ("newest_price_age_hours", x.newest_price_age_hours),
            ("mark_age_hours", x.mark_age_hours),
        ):
            if age is not None and math.isfinite(age) and age < 0:
                reads.add(i, f"{what} {age!r} is negative (a clock after the decision)")
        # universe and prediction
        u = x.universe
        if u.entities is not None:
            if u.count != len(u.entities) or u.count > ENTITY_LISTING_MAX:
                summary.add(i, f"universe count {u.count} but {len(u.entities)} name(s) listed")
            if u.hash != members_hash(u.entities):
                summary.add(i, "universe hash does not match the names listed")
        elif u.count <= ENTITY_LISTING_MAX:
            summary.add(i, f"a universe of {u.count} name(s) is not listed")
        pr = x.prediction
        if not 0 <= pr.nan_count <= pr.count:
            summary.add(i, f"prediction NaN count {pr.nan_count} outside 0..{pr.count}")
        elif max(len(pr.top5), len(pr.bottom5)) > min(TOP_N, pr.count - pr.nan_count):
            summary.add(i, "more top or bottom names than finite scores")
        if pr.count > u.count:
            summary.add(i, f"prediction of {pr.count} scores, the universe has {u.count} name(s)")
        if x.target is not None and len(x.target.weights) > u.count:
            summary.add(i, f"target lists {len(x.target.weights)} names, the universe has {u.count}")
        top, bottom = pr.top5, pr.bottom5
        if u.entities is not None and not {e for e, _ in top + bottom} <= set(u.entities):
            summary.add(i, "top or bottom names outside the universe")
        if top != sorted(top, key=lambda t: (-t[1], t[0])):
            summary.add(i, "top names not sorted (score down, then entity)")
        if bottom != sorted(bottom, key=lambda t: (t[1], t[0])):
            summary.add(i, "bottom names not sorted (score up, then entity)")
        if (
            top
            and bottom
            and (max(s for _, s in bottom) > top[0][1] or min(s for _, s in top) < bottom[0][1])
        ):
            summary.add(i, "bottom names score above the top or top names below the bottom")
        # fills after decisions: a trade of this decision, or of an earlier one through a carried line
        carried = {(c.entity, c.decision): c for c in x.carried}
        for c in x.carried:
            if not 0 <= c.decision < x.decision_id:
                fills.add(
                    i, f"carried order on {c.entity!r} of decision {c.decision}, not an earlier decision"
                )
        for t in x.trades:
            own = t.decision == x.decision_id
            via = carried.get((t.entity, t.decision))
            if not own and via is None:
                fills.add(i, f"trade on {t.entity!r} of decision {t.decision} without a carried order")
            elif own and t.decision_at != x.t_d:
                fills.add(
                    i,
                    f"trade on {t.entity!r} belongs to decision {t.decision} at {t.decision_at.isoformat()}",
                )
            elif not own and (
                t.decision_at != decision_at.get(t.decision, t.decision_at) or t.units != via.units
            ):
                fills.add(i, f"trade on {t.entity!r} of decision {t.decision} is not its carried order on "
                             f"{t.entity!r} of decision {t.decision} ({via.units!r} units)")  # fmt: skip
            if not (t.fill_at > x.t_d and t.observed_at > t.decision_at):  # observed after its own decision
                fills.add(i, f"trade on {t.entity!r} filled at {t.fill_at.isoformat()} (observed "
                             f"{t.observed_at.isoformat()}), not after the decision")  # fmt: skip
            elif after is not None and t.fill_at > after.t_d:
                fills.add(i, f"trade on {t.entity!r} filled after the next decision")
            if (
                t.session < t.decision_at.date()
            ):  # no upper bound: a print may be known before its session's date
                fills.add(i, f"trade on {t.entity!r} at session {t.session}, before the decision date")
            if t.cost < 0:
                cash.add(i, f"trade on {t.entity!r} has a negative cost {t.cost!r}")
        if x.target is None and any(t.decision == x.decision_id or (t.entity, t.decision) not in carried
                                    for t in x.trades):  # fmt: skip
            fills.add(i, "trades on a decision without a target")
        if all(c.decision is not None for c in x.cancelled):  # per order
            both = sorted(
                {(t.entity, t.decision) for t in x.trades} & {(c.entity, c.decision) for c in x.cancelled}
            )
            for e, k in both:
                fills.add(i, f"{e!r} of decision {k} is both filled and cancelled")
        else:  # a journal written before cancellations named their decision: per entity
            filled = {t.entity for t in x.trades}
            for e in sorted(filled & {c.entity for c in x.cancelled}):
                fills.add(i, f"{e!r} is both filled and cancelled")
        # every carried order of the line fills in its interval, is carried on by the next decision or is cancelled
        moved = {(t.entity, t.decision) for t in x.trades} | {(c.entity, c.decision) for c in x.cancelled}
        if after is not None:
            moved |= {(c.entity, c.decision) for c in after.carried}
        for key in sorted(set(carried) - moved):
            fills.add(i, f"carried order on {key[0]!r} of decision {key[1]} neither filled, carried on nor "
                         "cancelled")  # fmt: skip
        _order_life(i, x, life, fills)
        _netted_fills(i, x, fills)
        # a name the decision moves has an order of that decision in the journal (sized on a positive equity)
        if x.target is not None and named and x.equity_at_decision > 0:
            eq0_ = x.equity_at_decision
            held_ = {e: (p.start / eq0_ if eq0_ else 0.0) for e, p in x.positions.items()}
            for c in x.carried if eq0_ > 0 else ():
                held_[c.entity] = held_.get(c.entity, 0.0) + c.value / eq0_
            for e, w_ in sorted(x.target.weights.items()):
                if abs(w_ - held_.get(e, 0.0)) > ORDER_WEIGHT_TOL and (e, x.decision_id) not in life:
                    fills.add(i, f"the target moves {e!r} by {w_ - held_.get(e, 0.0):+.3g} of equity and no order of "
                                 "the decision on it fills, is carried or is cancelled")  # fmt: skip
        for c in x.cancelled:
            if c.reason == "unfilled":
                ok = after is not None and c.at == after.t_d
            elif c.reason == "end_of_run":
                ok = after is None and c.at >= x.t_d
            else:
                ok = c.at > x.t_d and (after is None or c.at <= after.t_d)
            if not ok:
                fills.add(
                    i, f"{c.reason} cancellation of {c.entity!r} at {c.at.isoformat()} outside its interval"
                )
        # weights reconcile, exposure and turnover
        if x.target is None:
            if x.skipped is None:
                weights.add(i, "no target on a decision that was not skipped")
        else:
            total = sum(x.target.weights.values()) + x.target.cash
            if not math.isfinite(total) or abs(total - 1.0) > WEIGHTS_TOL:
                weights.add(i, f"weights and cash sum to {total!r}")
            if u.entities is not None:
                outside = sorted(set(x.target.weights) - set(u.entities))
                if outside:
                    weights.add(i, f"target weights outside the universe: {outside[:5]}")
        eq0 = x.equity_at_decision
        held = {e: (p.start / eq0 if eq0 else 0.0) for e, p in x.positions.items()}
        for c in (
            x.carried if eq0 > 0 else ()
        ):  # a carried order counts as held, at its value (equity above 0)
            held[c.entity] = held.get(c.entity, 0.0) + c.value / eq0
        gross, net, turnover = _exposure_and_turnover(None if x.target is None else x.target.weights, held)
        if not (_close(gross, x.exposure.gross, gross) and _close(net, x.exposure.net, gross)):
            weights.add(i, f"exposure recomputes to gross {gross!r}, net {net!r}; the line says "
                           f"{x.exposure.gross!r}, {x.exposure.net!r}")  # fmt: skip
        if not _close(turnover, x.turnover, turnover):
            weights.add(i, f"turnover recomputes to {turnover!r}, the line says {x.turnover!r}")
        # positions recompute
        if i == 0 and genesis is not None:  # nothing is held before the first decision
            for e, p in sorted(x.positions.items()):
                if p.start != 0.0:
                    pos.add(i, f"{e!r} is held before the first decision ({p.start!r})")
        for e, p in x.positions.items():
            if not p.steps and p.start == 0.0 and p.end == 0.0:
                pos.add(i, f"{e!r} is listed but neither held nor stepped")
            v, closed = _walk(p.start, p.steps)
            if not _close(v, p.end, p.end):
                pos.add(i, f"{e!r} recomputes to {v!r}, the line says {p.end!r}")
            for rec, run in closed:
                if not _close(rec, run, run):
                    pos.add(i, f"{e!r} is delisted at {rec!r}, its running value is {run!r}")
            g = [r for kind, r in p.steps if kind == "g"]
            if g and not _is_subsequence(g, [r for _, r in x.growths.get(e, ())]):
                pos.add(i, f"{e!r} has growth steps that are not among its booked growths")
            else:
                problem, _ = tie_steps(x, e)
                if problem is not None:
                    pos.add(i, problem)
            if before is not None:
                was = before.positions.get(e)
                if not _close(p.start, was.end if was is not None else 0.0, p.start):
                    pos.add(i, f"{e!r} starts at {p.start!r}, the previous line ended it at "
                               f"{was.end if was is not None else 0.0!r}")  # fmt: skip
        if before is not None:
            for e, was in before.positions.items():
                if e not in x.positions and not _close(was.end, 0.0, was.end):
                    pos.add(i, f"{e!r} ended the previous line at {was.end!r} and is not listed")
        # cash recomputes
        traded: dict[str, float] = {}
        moves: list[float] = []
        for e, p in x.positions.items():
            for kind, v in p.steps:
                if kind == "t":
                    traded[e] = traded.get(e, 0.0) + v
                    moves.append(-v)
                elif kind == "d":
                    moves.append(v)
        for r in x.repriced:
            moves.append(-(r.d_value + r.d_cost))
        legs = [v for k, v in x.cash.legs.items() if k != "repricing"]
        c = x.cash.start + sum(legs) + sum(moves)
        scale = max(abs(x.cash.start), math.fsum(abs(v) for v in legs), math.fsum(abs(v) for v in moves))
        if not _close(c, x.cash.end, scale):
            cash.add(i, f"cash recomputes to {c!r}, the line says {x.cash.end!r}")
        paid = -math.fsum(r.d_value + r.d_cost for r in x.repriced)
        leg = x.cash.legs.get("repricing", 0.0)
        if not _close(leg, paid, math.fsum(abs(r.d_value) + abs(r.d_cost) for r in x.repriced)):
            cash.add(i, f"the repricing leg is {leg!r}, its re-priced fills paid {paid!r}")
        unknown = sorted(set(x.cash.legs) - set(LEGS))
        if unknown:
            cash.add(i, f"unknown cash legs {unknown}")
        if before is not None and not _close(x.cash.start, before.cash.end, x.cash.start):
            cash.add(i, "cash start differs from the previous line's end")
        booked: dict[str, float] = {}
        for t in x.trades:
            booked[t.entity] = booked.get(t.entity, 0.0) + t.value
        for e in sorted(set(booked) | set(traded)):
            if not _close(booked.get(e, 0.0), traded.get(e, 0.0), booked.get(e, 0.0)):
                cash.add(i, f"trades on {e!r} book {booked.get(e, 0.0)!r}, its steps {traded.get(e, 0.0)!r}")
        costs = -sum(t.cost for t in x.trades)
        if not _close(costs, x.cash.legs.get("costs", 0.0), costs):
            cash.add(i, f"trade costs {-costs!r} differ from the costs leg {x.cash.legs.get('costs', 0.0)!r}")
        # equity recomputes, within the gross book
        end = sum(p.end for p in x.positions.values()) + x.cash.end
        gross_end = math.fsum(abs(p.end) for p in x.positions.values()) + abs(x.cash.end)
        if not _close(end, x.equity_end, gross_end):
            equity.add(i, f"positions and cash sum to {end!r}, equity_end is {x.equity_end!r}")
        start = sum(p.start for p in x.positions.values()) + x.cash.start
        gross_start = math.fsum(abs(p.start) for p in x.positions.values()) + abs(x.cash.start)
        if not _close(start, x.equity_at_decision, gross_start):
            equity.add(
                i, f"positions and cash start at {start!r}, equity_at_decision is {x.equity_at_decision!r}"
            )
        if after is not None and not _close(after.equity_at_decision, x.equity_end, gross_end):
            equity.add(i, f"equity_end {x.equity_end!r} but the next decision's equity is "
                          f"{after.equity_at_decision!r}")  # fmt: skip
    last = lines[-1].hash if lines else genesis
    bound = _Fails()
    if last_hash is not None and last_hash != last:
        bound.add(len(lines) - 1 if lines else 0, f"last hash {last!r} is not the bound {last_hash!r}")
    checks = {n: f[n].item() for n in names} | {"last_hash_bound": bound.item()}
    return JournalCheck(
        ok=all(c.ok for c in checks.values()), checks=checks, n_lines=len(lines), last_hash=last
    )


# --- the check of a run directory, with or without the data -------------------------------------------------

RUN_JOURNAL = "journal.jsonl"
RUN_RESULT = "result.json"
RUN_SHEET = "sheet.yaml"
RUN_EQUITY = "equity.parquet"
DATA_CHECKS = ("decisions_on_schedule", "growths_rederived", "fills_rederived", "delistings_rederived",
               "repricing_rederived", "levels_rederived", "max_known_at_le_decision")  # fmt: skip


class _RunFiles(BaseModel):
    lines: list[JournalLine]
    sheet_hash: str
    data_fingerprint: str
    last_hash: str | None
    root_as_of: datetime | None
    equity_sha256: str | None = None


def _read_run_dir(run_dir: str | Path) -> _RunFiles:
    """The journal and, from ``result.json``, the sheet hash (``sheet.sheet_hash``), the data fingerprint
    (``data_fingerprint``, a snapshot id or ``{snapshot_id, ...}``), the bound last hash (``journal.last_hash``)
    and the run's root instant (``period.root_as_of``, when given). A missing or unreadable file is
    ``[bad_run_dir]``."""
    d = Path(run_dir)
    journal, result = d / RUN_JOURNAL, d / RUN_RESULT
    if not journal.is_file() or not result.is_file():
        raise QuantLabError("bad_run_dir", f"{d.name!r} holds no {RUN_JOURNAL} and {RUN_RESULT}")
    try:
        r = json.loads(result.read_text(encoding="utf-8"))
        fp = r["data_fingerprint"]
        fp = fp["snapshot_id"] if isinstance(fp, Mapping) else fp
        root = (r.get("period") or {}).get("root_as_of")
        curves = r.get("curves") or {}
        files = _RunFiles(
            lines=[],
            sheet_hash=r["sheet"]["sheet_hash"],
            data_fingerprint=fp,
            last_hash=r["journal"]["last_hash"],
            root_as_of=datetime.fromisoformat(root) if root is not None else None,
            equity_sha256=curves.get("equity_sha256") if isinstance(curves, Mapping) else None,
        )
        if files.root_as_of is not None and files.root_as_of.tzinfo is None:
            raise ValueError(f"period.root_as_of {root!r} is not an aware instant")
    except (ValueError, KeyError, TypeError, AttributeError, ValidationError) as e:
        raise QuantLabError("bad_run_dir", f"{RUN_RESULT}: {type(e).__name__} {e}") from None
    try:
        files.lines = read_journal(journal)
    except UnicodeDecodeError as e:
        raise QuantLabError("bad_run_dir", f"{RUN_JOURNAL} is not UTF-8: {e.reason}") from None
    return files


_REVISION_WORDS = {
    1: "variant revision 1",
    2: "sheet-hash revision 2, before evaluation.useful_gain",
    3: "sheet-hash revision 3, before cash.rate.max_age_days and portfolio.vol_min_returns",
}


def _earlier_revision(sheet, recorded: str) -> int | None:
    """The earlier sheet-hash revision (``sheet.EARLIER_SHEET_REVISIONS``) under which ``sheet`` hashes to
    ``recorded``, else None."""
    return next(
        (r for r in EARLIER_SHEET_REVISIONS if earlier_sheet_hash(sheet, revision=r) == recorded), None
    )


def _file_checks(d: Path, run: _RunFiles) -> dict[str, CheckItem]:
    """``sheet_bound``: ``sheet.yaml`` hashes to the result's sheet hash; ``equity_bound`` (when the result
    binds one): ``equity.parquet`` has the sha256 the result binds. A directory mixing two runs' files fails."""
    out = {}
    sheet = d / RUN_SHEET
    if not sheet.is_file():
        out["sheet_bound"] = CheckItem(ok=False, detail=f"no {RUN_SHEET} beside the journal")
    else:
        try:
            loaded = load_sheet(sheet)
            got = verified_sheet_hash(loaded)
        except QuantLabError as e:
            detail = (
                e.message if e.code == "model_not_installed" else f"{RUN_SHEET} does not load: [{e.code}]"
            )
            out["sheet_bound"] = CheckItem(ok=False, detail=detail)
        else:
            ok = got == run.sheet_hash
            earlier = (
                None if ok else _earlier_revision(loaded, run.sheet_hash)
            )  # a run of an earlier revision
            out["sheet_bound"] = CheckItem(ok=ok or earlier is not None, detail="" if ok else (
                f"{RUN_SHEET} hashes to {run.sheet_hash[:12]} as written by an earlier version "
                f"({_REVISION_WORDS[earlier]})"
                if earlier is not None
                else f"{RUN_SHEET} hashes to {got[:12]}, {RUN_RESULT} binds {run.sheet_hash[:12]}"))  # fmt: skip
    if run.equity_sha256 is not None:
        eq = d / RUN_EQUITY
        got = hashlib.sha256(eq.read_bytes()).hexdigest() if eq.is_file() else None
        ok = got == run.equity_sha256
        out["equity_bound"] = CheckItem(ok=ok, detail="" if ok else (f"no {RUN_EQUITY}" if got is None else
                                        f"{RUN_EQUITY} has sha256 {got[:12]}, {RUN_RESULT} binds "
                                        f"{run.equity_sha256[:12]}"))  # fmt: skip
    return out


def check_journal(
    run_dir: str | Path,
    *,
    sheet_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    with_data: bool = False,
) -> JournalCheck:
    """Check a run directory's journal: ``check_journal_lines`` with the genesis and the last hash bound in
    ``result.json`` (a null last hash binds an empty journal only); ``with_data`` also re-derives the schedule,
    the growths, the fills and the delistings from the catalog through the reference path
    (``quant_lab.backtest.reference``) and checks every decision's observation clocks.

    With data, ``sheet_path`` is required (``[sheet_required]``), its hash must be the run's
    (``[sheet_mismatch]``), and the catalog it builds must have the run's data fingerprint
    (``[data_mismatch]``). A run of an earlier sheet-hash revision is recognised by ``sheet.earlier_sheet_hash``:
    revisions 2 (before ``evaluation.useful_gain``) and 3 (before ``cash.rate.max_age_days`` and
    ``portfolio.vol_min_returns``), whose missing fields the re-derivation does not read, are re-derived by this
    version's rules; revision 1 is ``[earlier_version]``. Relative data paths resolve against ``data_dir``, by
    default the sheet's folder. A directory whose ``status.json`` is not ``completed`` is ``[run_not_completed]``."""
    require_completed(run_dir)
    run = _read_run_dir(run_dir)
    genesis = journal_genesis(run.sheet_hash, run.data_fingerprint)
    bound = run.last_hash if run.last_hash is not None else genesis
    base = check_journal_lines(run.lines, last_hash=bound, genesis=genesis)
    checks = dict(base.checks)
    if run.last_hash is None and run.lines:
        checks["last_hash_bound"] = CheckItem(
            ok=False, detail=f"{RUN_RESULT} binds no last hash, the journal has {len(run.lines)} line(s)"
        )
    checks |= _file_checks(Path(run_dir), run)
    if with_data:
        if sheet_path is None:
            raise QuantLabError(
                "sheet_required", "the check with data needs the run's sheet: give sheet_path"
            )
        from quant_lab.backtest.sheet import build_sheet_catalog, load_sheet, verified_sheet_hash
        from quant_lab.data.snapshot import catalog_fingerprint

        sheet = load_sheet(sheet_path)
        got = verified_sheet_hash(sheet)
        earlier = None if got == run.sheet_hash else _earlier_revision(sheet, run.sheet_hash)
        # a run of revision 2 or 3 re-derives by today's rules: no check reads their new fields
        if earlier == 1:
            raise QuantLabError(
                "earlier_version",
                "this run was written by an earlier version of quant-lab (variant revision 1: decisions at 16:00, "
                "unfilled orders cancelled, no price-stop or reuse rule): its sheet is recognised and the check "
                "without data holds, but the re-derivation with data follows this version's rules; check it with "
                "that version",
            )
        if got != run.sheet_hash and earlier is None:
            raise QuantLabError(
                "sheet_mismatch",
                f"the sheet's hash {got[:12]} is not the run's {run.sheet_hash[:12]}: give the run's sheet",
            )
        base_dir = Path(data_dir) if data_dir is not None else Path(sheet_path).parent
        catalog = build_sheet_catalog(sheet, base_dir)
        fp = catalog_fingerprint(catalog)
        if fp != run.data_fingerprint:
            raise QuantLabError(
                "data_mismatch", f"the sheet's data has fingerprint {fp[:12]}, the run's is "
                f"{run.data_fingerprint[:12]}: the check re-derives the run on its own data",
            )  # fmt: skip
        root = run.root_as_of if run.root_as_of is not None else sheet.period.as_of
        from quant_lab.backtest.schedule import decision_schedule

        first = decision_schedule(sheet)[0].at
        if not first <= root <= sheet.period.as_of:
            raise QuantLabError(
                "bad_run_dir", f"{RUN_RESULT}: period.root_as_of {root.isoformat()} is outside the run, from its first "
                f"decision {first.isoformat()} to period.as_of {sheet.period.as_of.isoformat()}",
            )  # fmt: skip
        checks |= _data_checks(run.lines, catalog, sheet, root)
    return JournalCheck(
        ok=all(c.ok for c in checks.values()), checks=checks, n_lines=base.n_lines, last_hash=base.last_hash
    )


def _data_checks(lines: Sequence[JournalLine], catalog, sheet, root: datetime) -> dict[str, CheckItem]:
    """The checks with data (``DATA_CHECKS``) of journal lines, against the reference path at ``root``."""
    from quant_lab.backtest.reference import ReferencePath, growths_close
    from quant_lab.backtest.schedule import decision_schedule

    ref = ReferencePath(catalog, sheet, root)
    f = {n: _Fails() for n in DATA_CHECKS}
    sources = set(sheet.sources)
    # the schedule
    decisions = [d for d in decision_schedule(sheet) if d.at <= root]
    if len(lines) != len(decisions):
        f["decisions_on_schedule"].add(
            len(lines) - 1 if lines else 0, f"{len(lines)} line(s), the schedule has {len(decisions)} decision(s) "
            f"up to the run's root {root.isoformat()}",
        )  # fmt: skip
    for i, (x, d) in enumerate(zip(lines, decisions, strict=False)):
        if x.decision_id != d.index or x.t_d != d.at:
            f["decisions_on_schedule"].add(
                i,
                f"decision {x.decision_id} at {x.t_d.isoformat()}, the schedule's {d.index} is at {d.at.isoformat()}",
            )
    provisional: dict[str, list] = {}  # entity -> [exit value, exit return, delisting close]
    # entity -> [exit value, exit return, value held at the resume, exit mark, resume session, resume known_at]
    resumed: dict[str, list] = {}
    _repricing_checks(lines, ref, root, f["repricing_rederived"])
    _levels_checks(lines, ref, root, f["levels_rederived"])
    t_of = {x.decision_id: x.t_d for x in lines}  # a cancelled or carried order's decision instant
    carry = sheet.execution.unfilled == "carry_closed"
    session_of = {d.at: d.session for d in decisions}  # a stale cancellation at a decision: its session
    orders = _orders(lines)
    named = all(c.decision is not None for x in lines for c in x.cancelled)
    for i, x in enumerate(lines):
        lo = x.t_d
        hi = lines[i + 1].t_d if i + 1 < len(lines) else root
        # growths
        want = ref.growths(lo, hi)
        for e in sorted(set(want) | set(x.growths)):
            got, exp = x.growths.get(e, []), want.get(e, [])
            if [s for s, _ in got] != [s for s, _ in exp]:
                f["growths_rederived"].add(
                    i,
                    f"{e!r} books marks {[str(s) for s, _ in got]}, the reference {[str(s) for s, _ in exp]}",
                )
                continue
            for (s, g), (_, r) in zip(got, exp, strict=True):
                if not growths_close(g, r):
                    f["growths_rederived"].add(i, f"{e!r} at {s}: growth {g!r}, the reference {r!r}")
        # fills and cancellations, against the reference fill and staleness
        fills = f["fills_rederived"]
        for t in x.trades:
            fill = ref.fill(t.entity, t.decision_at)
            booked = (t.session, t.fill_at, t.observed_at, t.price)
            if fill is None or tuple(fill) != booked:
                fills.add(
                    i, f"trade on {t.entity!r} fills at {t.session} ({t.fill_at.isoformat()}, price {t.price!r}), the "
                    + ("reference finds no fill" if fill is None else
                       f"reference at {fill.session} ({fill.fill_at.isoformat()}, price {fill.price!r})"),
                )  # fmt: skip
            stale = [c for c in ref.stale_closes(t.entity, t.decision_at, t.fill_at) if c < t.fill_at]
            if stale:
                fills.add(i, f"trade on {t.entity!r} fills at {t.fill_at.isoformat()}, after its order went stale "
                             f"at {stale[0].isoformat()}")  # fmt: skip
        for c in x.cancelled:
            placed = t_of.get(c.decision, x.t_d) if c.decision is not None else x.t_d  # the order's decision
            stale = ref.stale_closes(c.entity, placed, c.at)
            if c.reason == "stale":
                at_decision = c.at in session_of and ref.stale_at(c.entity, c.at, session_of[c.at])
                if c.at not in stale and not at_decision:
                    fills.add(i, f"order on {c.entity!r} cancelled stale at {c.at.isoformat()}, the entity is not "
                                 "stale then")  # fmt: skip
                continue
            if c.reason == "unfilled" and carry:  # carried, never cancelled, once its session has closed
                fs = ref.first_tradable_session(placed)
                if ref.close(fs) <= c.at:
                    fills.add(i, f"order on {c.entity!r} cancelled (unfilled) at {c.at.isoformat()}, its session "
                                 f"{fs} had closed: it is carried (execution.unfilled: carry_closed)")  # fmt: skip
            fill = ref.fill(c.entity, placed)
            if fill is not None and fill.fill_at <= c.at and not (stale and stale[0] < fill.fill_at):
                fills.add(
                    i, f"order on {c.entity!r} cancelled ({c.reason}) at {c.at.isoformat()}, the reference fills "
                    f"it at {fill.session} ({fill.fill_at.isoformat()})",
                )  # fmt: skip
            elif stale:
                fills.add(i, f"order on {c.entity!r} cancelled ({c.reason}) at {c.at.isoformat()}, it went stale "
                             f"at {stale[0].isoformat()}")  # fmt: skip
        if (
            x.target is not None and named and x.equity_at_decision > 0
        ):  # every moved name, tradable, has an order
            eq0 = x.equity_at_decision
            held = {e: (p.start / eq0 if eq0 else 0.0) for e, p in x.positions.items()}
            for c in x.carried if eq0 > 0 else ():
                held[c.entity] = held.get(c.entity, 0.0) + c.value / eq0
            for e in sorted(set(held) | set(x.target.weights)):
                move = x.target.weights.get(e, 0.0) - held.get(e, 0.0)
                if (abs(move) > ORDER_WEIGHT_TOL and (e, x.decision_id) not in orders
                        and not ref.stale_at(e, x.t_d, session_of[x.t_d])):  # fmt: skip
                    fills.add(i, f"the target moves {e!r} by {move:+.3g} of equity, tradable at the decision, and no "
                                 "order of the decision on it fills, is carried or is cancelled")  # fmt: skip
        groups: dict[tuple, list] = {}
        for t in x.trades:
            groups.setdefault((t.entity, t.session, t.fill_at), []).append(t)
        for (e, s_, _), g in groups.items():  # one cost on the net value of a name's fills on one print
            want = abs(math.fsum(t.value for t in g)) * ref.cost_bp(e) / 1e4
            got = math.fsum(t.cost for t in g)
            if not _close(got, want, max(abs(want), math.fsum(abs(t.value) for t in g))):
                fills.add(
                    i, f"trades on {e!r} at {s_} cost {got!r}, the net value at its class's cost_bp {want!r}"
                )
        for c in x.carried:  # its first session, closed by the decision that carries it
            placed = t_of.get(c.decision)
            fs = ref.first_tradable_session(placed) if placed is not None else None
            if fs != c.first_session:
                fills.add(i, f"carried order on {c.entity!r} of decision {c.decision}: first session "
                             f"{c.first_session}, the reference's first tradable session {fs}")  # fmt: skip
            elif ref.close(fs) > x.t_d:
                fills.add(i, f"carried order on {c.entity!r} of decision {c.decision}: its session {fs} had not "
                             f"closed at {x.t_d.isoformat()}")  # fmt: skip
            else:
                known = ref.fill(c.entity, placed)
                if known is not None and known.fill_at <= x.t_d:
                    fills.add(i, f"carried order on {c.entity!r} of decision {c.decision}: the reference fills it at "
                                 f"{known.fill_at.isoformat()}, before the decision that carries it")  # fmt: skip
        # delistings: a held stale entity is closed at its first stale close, at its exit value
        dl = f["delistings_rederived"]
        exit_leg, reversal_leg, terms = 0.0, 0.0, []
        left: list[tuple] = []  # the exits the reference books: entity, last price's session, return, case
        for e in sorted(x.positions):
            problem, steps = tie_steps(x, e)
            if problem is not None:
                continue  # positions_recompute names it
            v, cursor = x.positions[e].start, lo
            closes = ref.stale_closes(e, lo, hi)

            for kind, val, what in steps:
                if kind in ("g", "t"):
                    at = what.fill_at if kind == "t" else _known_at(ref, e, what, lo, hi)
                    if (
                        v != 0.0
                        and at is not None
                        and (c := _first_close(closes, cursor, at, inclusive=False)) is not None
                    ):
                        dl.add(i, f"{e!r} is held when it goes stale at {c.isoformat()} and is not delisted")
                        break
                    v = v * val if kind == "g" else v + val
                    cursor = at if at is not None else cursor
                elif kind == "d":
                    c = _first_close(closes, cursor, hi, inclusive=True)
                    if c is None:
                        dl.add(i, f"{e!r} is delisted while it is not stale")
                        break
                    skipped = [str(m.session) for m in ref.marks_in(e, cursor, c)]
                    if skipped:  # a mark known before the stale close is a growth the position held
                        dl.add(i, f"{e!r} is delisted at {c.isoformat()} before its mark(s) {skipped}")
                        break
                    last = ref.mark_at(e, c)
                    xr, case = ref.exit_return(e, last, val)
                    if sheet.universe.delisting.exits is not None:
                        left.append((e, last, xr, case))
                    exit_leg += val * xr
                    terms.append(val * xr)
                    provisional[e] = [val, xr, c]
                    v, cursor = 0.0, c
                else:
                    v += val
            else:
                if v != 0.0 and (c := _first_close(closes, cursor, hi, inclusive=True)) is not None:
                    dl.add(i, f"{e!r} is held when it goes stale at {c.isoformat()} and is not delisted")
        said = Counter((z.entity, z.session, z.ret, z.case) for z in x.exits)
        for got in sorted((said - Counter(left)).elements()):
            dl.add(
                i,
                f"the exit of {got[0]!r} after {got[1]} is booked at {got[2]!r} ({got[3]}), not the reference's",
            )
        for want_x in sorted((Counter(left) - said).elements()):
            dl.add(i, f"the reference books the exit of {want_x[0]!r} after {want_x[1]} at {want_x[2]!r} "
                      f"({want_x[3]}), the line does not")  # fmt: skip
        for e in sorted(provisional):
            v_exit, xr, at = provisional[e]
            resume = next(iter(ref.marks_in(e, at, root)), None)
            m = ref.mark_at(e, at)
            # a correction of the stale mark scales the exit by its ratio; one of an earlier print whose growth held
            # a dividend scales the level from its next mark on, the exit with it
            for k, d, _, _, q, after, nxt in ref.all_corrections(e):
                if k <= at or (resume is not None and k > resume.known_at) or not lo < k <= hi:
                    continue
                fac = q if d == m else (after if d < m and nxt is not None and nxt <= m else 1.0)
                if fac != 1.0:
                    amount = v_exit * (fac - 1.0) * (1.0 + xr)
                    exit_leg += amount
                    terms.append(amount)
                    v_exit *= fac
            provisional[e][0] = v_exit
            if resume is not None and lo < resume.known_at <= hi and resume.growth is None:
                del provisional[
                    e
                ]  # a reused id: a new instrument's first mark, the exit stands (no reversal)
            elif resume is not None and lo < resume.known_at <= hi:
                amount = v_exit * resume.growth - v_exit * (1.0 + xr)
                reversal_leg += amount
                terms.append(amount)
                del provisional[e]
                resumed[e] = [v_exit, xr, v_exit * resume.growth, m, resume.session, resume.known_at]
        for e in sorted(resumed):
            v_exit, xr, h, m, back, known = resumed[e]
            for k, d, _, _, q, after, nxt in ref.all_corrections(e):
                if k <= known or not lo < k <= hi:
                    continue
                if d == back:  # the resume print corrected: the reversal held the exit value through it
                    amount = h * (q - 1.0)
                    reversal_leg += amount
                    terms.append(amount)
                    h *= q
                elif d == m:  # the exit mark corrected after the resume: exit and reversal offset
                    v_exit *= q
                    if after != 1.0:  # through a booked dividend the resume's growth moves: the reversal too
                        amount = h * (after - 1.0)
                        reversal_leg += amount
                        terms.append(amount)
                        h *= after
                elif d < m and after != 1.0 and nxt is not None and nxt <= m:
                    a = v_exit * (after - 1.0) * (1.0 + xr)
                    b = (after - 1.0) * (h - v_exit * (1.0 + xr))
                    exit_leg += a
                    reversal_leg += b
                    terms.extend((a, b))
                    v_exit, h = v_exit * after, h * after
            resumed[e] = [v_exit, xr, h, m, back, known]
        scale = math.fsum(abs(t) for t in terms)
        for leg, want_leg in (("delisting", exit_leg), ("reversals", reversal_leg)):
            have = x.cash.legs.get(leg, 0.0)
            if not _close(have, want_leg, scale):
                dl.add(i, f"the {leg} leg is {have!r}, the reference exit values give {want_leg!r}")
        # observation clocks
        for src, t in sorted(x.max_known_at.items()):
            if src not in sources:
                f["max_known_at_le_decision"].add(i, f"source {src!r} is not a source of the sheet")
            elif t is not None and t > x.t_d:
                f["max_known_at_le_decision"].add(
                    i, f"source {src!r} read {t.isoformat()}, after the decision"
                )
    return {n: f[n].item() for n in DATA_CHECKS}


def _levels_checks(lines: Sequence[JournalLine], ref, root: datetime, fails: _Fails) -> None:
    """``levels_rederived``, both ways: each line's ``levels`` are the reference's revisions that move a level
    (``ReferencePath.level_revisions``) known in its interval ``(t_i, t_{i+1}]``, in order, each at its factor
    within ``VALUE_TOL`` and after the entity's growths booked before it (marks known strictly before it, or at
    its instant)."""
    starts = [x.t_d for x in lines]
    ends = starts[1:] + [root]
    names = sorted({e for x in lines for e in x.growths} | {e for x in lines for e in x.levels})
    want: dict[int, dict[str, list]] = {}
    for e in names:
        for k, d, factor in ref.level_revisions(e):
            if k > root:
                continue
            i = bisect.bisect_left(starts, k) - 1
            if i < 0:
                continue
            lo = starts[i]
            le = [m for m in ref.marks_in(e, lo, k) if m.growth is not None]
            lt = [m for m in le if m.known_at < k]
            want.setdefault(i, {}).setdefault(e, []).append((len(lt), len(le), factor, d))
    for i, x in enumerate(lines):
        exp = want.get(i, {})
        for e in sorted(set(exp) | set(x.levels)):
            have, ex = list(x.levels.get(e, ())), exp.get(e, [])
            if len(have) > len(ex):
                fails.add(i, f"{e!r} has {len(have) - len(ex)} level change(s) for which the data has no revision "
                             f"in the line's interval (to {ends[i].isoformat()})")  # fmt: skip
            elif len(have) < len(ex):
                fails.add(
                    i, f"{e!r}: {len(ex) - len(have)} revision(s) of a booked print with no level change"
                )
            for (n, r), (lo_n, hi_n, factor, d) in zip(have, ex, strict=False):
                if not (lo_n <= n <= hi_n) or not _close(r, factor, abs(factor)):
                    fails.add(
                        i, f"{e!r}: level change ({n}, {r!r}), the revision of {d} gives ({lo_n}, {factor!r})"
                    )


def _repricing_checks(lines: Sequence[JournalLine], ref, root: datetime, fails: _Fails) -> None:
    """``repricing_rederived``, both ways. The reference's revisions of each entity's booked prints, in
    ``known_at`` order, re-price the journal's fills made before them: a revision of session ``s`` the fills at
    ``s`` by its level ratio and, when the growth booked at ``s`` held a dividend, the fills from the next mark
    on by its ``after`` ratio. Each such re-pricing must have its record in the line whose interval ``(t_i,
    t_{i+1}]`` holds the revision's ``known_at`` (the root after the last line), with ``d_value = tau (f - 1)``
    and ``d_cost = sum|tau| (f - 1) x cost rate`` (``tau`` and ``sum |tau|`` the trades' values at that session
    scaled by the earlier re-pricings, the rate their booked cost over ``sum |tau|``), within ``VALUE_TOL x
    max(|equity at the decision|, |tau| (f + 1))``; and every record must be such a re-pricing."""
    fills: dict[tuple[str, date], list] = {}  # (entity, session) -> [tau, sum |tau|, cost rate, fill instant]
    for x in lines:
        for t in x.trades:
            f = fills.setdefault((t.entity, t.session), [0.0, 0.0, 0.0, t.fill_at])
            f[0] += t.value
            f[1] += abs(t.value)
            f[2] += t.cost
            f[3] = min(f[3], t.fill_at)
    for f in fills.values():
        f[2] = f[2] / f[1] if f[1] else 0.0
    starts = [x.t_d for x in lines]
    want: dict[int, dict[tuple[str, date], list]] = {}
    by_entity: dict[str, list[date]] = {}
    for e, t in fills:
        by_entity.setdefault(e, []).append(t)
    for e in sorted(by_entity):
        sessions = sorted(by_entity[e])
        for k, d, _, _, q, after, nxt in ref.all_corrections(e):
            if k > root:
                continue
            i = bisect.bisect_left(starts, k) - 1  # the line whose interval (t_i, t_{i+1}] holds k
            targets = [(d, q)]
            if after != 1.0 and nxt is not None:
                targets += [(t, after) for t in sessions if t >= nxt]
            for t, f_ in targets:
                fl = fills.get((e, t))
                if fl is None or fl[3] >= k or i < 0:
                    continue
                tau, abs_tau, rate, _ = fl
                want.setdefault(i, {}).setdefault((e, t), []).append(
                    (tau * (f_ - 1.0), abs_tau * (f_ - 1.0) * rate, abs(tau) * (f_ + 1.0))
                )
                fl[0], fl[1] = tau * f_, abs_tau * f_
    for i, x in enumerate(lines):
        expected = want.get(i, {})
        got: dict[tuple[str, date], list] = {}
        for r in x.repriced:
            got.setdefault((r.entity, r.session), []).append(r)
        for key in sorted(set(got) | set(expected)):
            e, s = key
            have, exp = got.get(key, []), expected.get(key, [])
            if key not in fills:
                fails.add(i, f"{e!r} is re-priced at {s} without a trade there")
                continue
            if len(have) < len(exp):
                fails.add(
                    i,
                    f"{e!r} at {s}: {len(exp) - len(have)} revision(s) of a traded print with no re-pricing",
                )
            elif len(have) > len(exp):
                fails.add(i, f"{e!r} is re-priced at {s}, the data has no revision that re-prices it in the "
                             "line's interval")  # fmt: skip
            floor = abs(x.equity_at_decision)
            for r, (d, dc, scale) in zip(have, exp, strict=False):
                for what, v, w in (("d_value", r.d_value, d), ("d_cost", r.d_cost, dc)):
                    if not (math.isfinite(v) and abs(v - w) <= VALUE_TOL * max(floor, scale)):
                        fails.add(i, f"{e!r} at {s}: {what} {v!r}, the data give {w!r}")


def _first_close(closes: Sequence[datetime], cursor: datetime, until: datetime, *, inclusive: bool):
    """The first close in ``[cursor, until)`` (``[cursor, until]`` when inclusive), or None."""
    for c in closes:
        if c >= cursor and (c <= until if inclusive else c < until):
            return c
    return None


def _known_at(ref, e: str, session, lo: datetime, hi: datetime) -> datetime | None:
    """The ``known_at`` of the reference mark of ``e`` at ``session`` booked in ``(lo, hi]``."""
    for m in ref.marks_in(e, lo, hi):
        if m.session == session:
            return m.known_at
    return None
