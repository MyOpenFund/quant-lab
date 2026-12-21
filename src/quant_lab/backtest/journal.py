"""The hash-chained journal (``journal.jsonl``, schema ``quant-lab/journal/v1``) and its check without data.

One ``JournalLine`` per decision ``d`` records the decision (instant, view, reads, universe, model, prediction,
target) and what its interval booked, from ``t_d`` to the next decision (or to the root's instant after the
last one): trades, cancelled orders, the cash legs, each touched position as ``{start, steps, end}`` and the
growths of the marks. Steps are applied in order: ``["g", R]`` multiplies the value by the mark's growth,
``["t", tau]`` adds a trade value, ``["c", x]`` adds a correction's P&L and ``["d", V]`` closes the position at
a delisting (its value goes to cash).

Each line carries ``prev_hash`` and ``hash``: ``hash`` is the sha256 of the line's canonical JSON without
``hash`` (sorted keys, no whitespace, UTF-8, NaN (any non-finite float) written as null, datetimes as aware UTC ISO strings, dates
as ISO dates), and the first line's ``prev_hash`` is ``journal_genesis(sheet_hash, data_fingerprint)``.

``check_journal_lines`` re-derives the bookkeeping from the lines alone: the chain, monotone decisions, fills
after their decisions, weights that reconcile, positions, cash and equity that recompute, and the last hash
bound into the result. It reads no data, so it certifies bookkeeping, not the absence of look-ahead.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from quant_lab.backtest.sheet import UTCDatetime
from quant_lab.errors import QuantLabError

__all__ = [
    "ENTITY_LISTING_MAX",
    "JOURNAL_SCHEMA",
    "CheckItem",
    "JournalCheck",
    "JournalLine",
    "build_journal",
    "check_journal_lines",
    "journal_genesis",
    "line_hash",
    "prediction_summary",
    "read_journal",
    "write_journal",
]

JOURNAL_SCHEMA = "quant-lab/journal/v1"
ENTITY_LISTING_MAX = 500  # a universe is listed by name up to this many entities
TOP_N = 5  # the prediction's top and bottom names listed
WEIGHTS_TOL = 1e-12  # |sum of weights + cash - 1|
# positions, cash and equity recompute within VALUE_TOL * max(1, |V|) [OURS: the scale max(1, |V|) makes the
# 1e-10 tolerance relative for large books and absolute near zero, as the ledger identity does]
VALUE_TOL = 1e-10
MAX_DETAILS = 5  # failing lines named in a check's detail, then a count of the rest

Step = tuple[Literal["g", "t", "c", "d"], float]


class _Rec(BaseModel):
    model_config = ConfigDict(extra="forbid")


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
    top5: list[tuple[str, float]]
    bottom5: list[tuple[str, float]]


class TargetRecord(_Rec):
    weights: dict[str, float]
    cash: float


class Exposure(_Rec):
    gross: float
    net: float


class TradeLine(_Rec):
    decision: int
    entity: str
    units: float
    value: float
    price: float
    cost: float
    session: date
    decision_at: UTCDatetime
    fill_at: UTCDatetime
    observed_at: UTCDatetime


class CancelLine(_Rec):
    entity: str
    reason: Literal["stale", "unfilled", "end_of_run"]
    at: UTCDatetime


class CashRecord(_Rec):
    start: float
    legs: dict[str, float]
    end: float


class PositionRecord(_Rec):
    start: float
    steps: list[Step]
    end: float


class JournalLine(_Rec):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_: Literal["quant-lab/journal/v1"] = Field(JOURNAL_SCHEMA, alias="schema")
    # decision
    decision_id: int
    t_d: UTCDatetime
    view_as_of: UTCDatetime
    # reads (the decision view's tree log, child views included)
    max_known_at: dict[str, UTCDatetime | None]
    system_knowledge_reads: list[str]
    access_fingerprint: str
    newest_price_age_hours: float | None
    # universe, model, prediction
    universe: UniverseRecord
    refit: bool
    model: ModelRef
    state_fingerprint: str | None
    prediction: PredictionRecord
    # portfolio
    target: TargetRecord | None
    equity_at_decision: float
    exposure: Exposure
    turnover: float
    skipped: str | None
    # interval
    trades: list[TradeLine]
    cancelled: list[CancelLine]
    cash: CashRecord
    positions: dict[str, PositionRecord]
    growths: dict[str, list[tuple[date, float]]]
    equity_end: float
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
    raw = line.model_dump_json(by_alias=True, exclude=None if with_hash else {"hash"})
    return _dumps(json.loads(raw))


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
            out.append(JournalLine.model_validate(json.loads(raw)))
        except (json.JSONDecodeError, ValidationError) as e:
            first = str(e).splitlines()[0]
            raise QuantLabError("bad_journal", f"line {i}: {first}") from None
    return out


# --- building -----------------------------------------------------------------------------------------------


def prediction_summary(pred) -> PredictionRecord:
    """Hash (over the scores sorted by entity, NaN as null), count, NaN count, and the top and bottom
    ``TOP_N`` finite scores (ties by entity)."""
    items = sorted((str(e), float(s)) for e, s in pred.scores.items())
    finite = [(e, s) for e, s in items if math.isfinite(s)]
    top = sorted(finite, key=lambda x: (-x[1], x[0]))[:TOP_N]
    bottom = sorted(finite, key=lambda x: (x[1], x[0]))[:TOP_N]
    nan_count = sum(1 for _, s in items if math.isnan(s))
    pairs = [[e, s] for e, s in items]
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
    return repr(x)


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
    age = None if newest is None else (t_d - newest).total_seconds() / 3600.0
    return top, sorted(system), fp, age


def _trade(t) -> TradeLine:
    return TradeLine(
        decision=t.decision, entity=t.entity, units=t.units, value=t.value, price=t.price, cost=t.cost,
        session=t.session, decision_at=t.decision_at, fill_at=t.fill_at, observed_at=t.observed_at,
    )  # fmt: skip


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
    """The journal of a run from its decision lines and interval records (one interval per decision)."""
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
        if tgt is not None:
            w = dict(tgt.weights)
            exposure = Exposure(gross=sum(abs(x) for x in w.values()), net=sum(w.values()))
            turnover = sum(abs(w.get(e, 0.0) - held.get(e, 0.0)) for e in set(w) | set(held))
            target = TargetRecord(weights=w, cash=float(tgt.cash))
        else:
            exposure = Exposure(gross=sum(abs(x) for x in held.values()), net=sum(held.values()))
            turnover, target = 0.0, None
        positions = {e: PositionRecord(start=p["start"], steps=p["steps"], end=p["end"])
                     for e, p in rec.positions.items()}  # fmt: skip
        line = JournalLine(
            decision_id=k,
            t_d=t_d,
            view_as_of=dl["view_as_of"],
            max_known_at=top,
            system_knowledge_reads=system,
            access_fingerprint=fp,
            newest_price_age_hours=age,
            universe=UniverseRecord(
                count=len(members),
                hash=dl["universe_hash"],
                entities=list(members) if len(members) <= ENTITY_LISTING_MAX else None,
            ),
            refit=k in fits,
            model=ModelRef(name=model_name, version=model_version),
            state_fingerprint=state,
            prediction=prediction_summary(predictions[k]),
            target=target,
            equity_at_decision=dl["equity"],
            exposure=exposure,
            turnover=turnover,
            skipped=dl["skipped"],
            trades=[_trade(t) for t in rec.trades],
            cancelled=[CancelLine(entity=e, reason=r, at=at) for e, r, at in rec.cancelled],
            cash=CashRecord(start=rec.cash_start, legs=dict(rec.cash_legs), end=rec.cash_end),
            positions=positions,
            growths=rec.growths,
            equity_end=rec.equity_end,
            prev_hash=prev,
        )
        line.hash = line_hash(line)
        prev = line.hash
        lines.append(line)
    return lines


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


def _recompute(start: float, steps: Sequence[Step]) -> float:
    v = start
    for kind, x in steps:
        if kind == "g":
            v *= x
        elif kind == "d":
            v = 0.0
        else:
            v += x
    return v


def check_journal_lines(
    lines: Sequence[JournalLine], *, last_hash: str | None = None, genesis: str | None = None
) -> JournalCheck:
    """Check a journal without the data. ``last_hash`` (from ``result.json``) must equal the last line's
    hash, or the genesis for an empty journal; ``genesis`` (from the sheet hash and data fingerprint), when
    given, must be the first line's ``prev_hash``."""
    chain, mono, fills, weights, pos, cash, equity = (_Fails() for _ in range(7))
    prev = genesis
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
        if x.view_as_of != x.t_d:
            mono.add(i, "the decision view is not at the decision instant")
        # fills after decisions
        for t in x.trades:
            if t.decision != x.decision_id or t.decision_at != x.t_d:
                fills.add(
                    i,
                    f"trade on {t.entity!r} belongs to decision {t.decision} at {t.decision_at.isoformat()}",
                )
            if not (t.fill_at > x.t_d and t.observed_at > x.t_d):
                fills.add(i, f"trade on {t.entity!r} filled at {t.fill_at.isoformat()} (observed "
                             f"{t.observed_at.isoformat()}), not after the decision")  # fmt: skip
            elif after is not None and t.fill_at > after.t_d:
                fills.add(i, f"trade on {t.entity!r} filled after the next decision")
        # weights reconcile
        if x.target is None:
            if x.skipped is None:
                weights.add(i, "no target on a decision that was not skipped")
        else:
            total = sum(x.target.weights.values()) + x.target.cash
            if not math.isfinite(total) or abs(total - 1.0) > WEIGHTS_TOL:
                weights.add(i, f"weights and cash sum to {total!r}")
        # positions recompute
        for e, p in x.positions.items():
            v = _recompute(p.start, p.steps)
            if not _close(v, p.end, p.end):
                pos.add(i, f"{e!r} recomputes to {v!r}, the line says {p.end!r}")
            if before is not None:
                was = before.positions.get(e)
                if not _close(p.start, was.end if was is not None else 0.0, p.start):
                    pos.add(i, f"{e!r} starts at {p.start!r}, the previous line ended it at "
                               f"{was.end if was is not None else 0.0!r}")  # fmt: skip
        # cash recomputes
        traded: dict[str, float] = {}
        moved = 0.0
        for e, p in x.positions.items():
            for kind, v in p.steps:
                if kind == "t":
                    traded[e] = traded.get(e, 0.0) + v
                    moved -= v
                elif kind == "d":
                    moved += v
        c = x.cash.start + sum(x.cash.legs.values()) + moved
        if not _close(c, x.cash.end, x.cash.end):
            cash.add(i, f"cash recomputes to {c!r}, the line says {x.cash.end!r}")
        if before is not None and not _close(x.cash.start, before.cash.end, x.cash.start):
            cash.add(i, "cash start differs from the previous line's end")
        booked: dict[str, float] = {}
        for t in x.trades:
            booked[t.entity] = booked.get(t.entity, 0.0) + t.value
        for e in set(booked) | set(traded):
            if not _close(booked.get(e, 0.0), traded.get(e, 0.0), booked.get(e, 0.0)):
                cash.add(i, f"trades on {e!r} book {booked.get(e, 0.0)!r}, its steps {traded.get(e, 0.0)!r}")
        costs = -sum(t.cost for t in x.trades)
        if not _close(costs, x.cash.legs.get("costs", 0.0), costs):
            cash.add(i, f"trade costs {-costs!r} differ from the costs leg {x.cash.legs.get('costs', 0.0)!r}")
        # equity recomputes
        end = sum(p.end for p in x.positions.values()) + x.cash.end
        if not _close(end, x.equity_end, x.equity_end):
            equity.add(i, f"positions and cash sum to {end!r}, equity_end is {x.equity_end!r}")
        start = sum(p.start for p in x.positions.values()) + x.cash.start
        if not _close(start, x.equity_at_decision, x.equity_at_decision):
            equity.add(
                i, f"positions and cash start at {start!r}, equity_at_decision is {x.equity_at_decision!r}"
            )
        if after is not None and not _close(after.equity_at_decision, x.equity_end, x.equity_end):
            equity.add(i, f"equity_end {x.equity_end!r} but the next decision's equity is "
                          f"{after.equity_at_decision!r}")  # fmt: skip
    last = lines[-1].hash if lines else genesis
    bound = _Fails()
    if last_hash is not None and last_hash != last:
        bound.add(len(lines) - 1 if lines else 0, f"last hash {last!r} is not the bound {last_hash!r}")
    checks = {
        "chain": chain.item(),
        "monotone_decisions": mono.item(),
        "fills_after_decisions": fills.item(),
        "weights_reconcile": weights.item(),
        "positions_recompute": pos.item(),
        "cash_recomputes": cash.item(),
        "equity_recomputes": equity.item(),
        "last_hash_bound": bound.item(),
    }
    return JournalCheck(
        ok=all(c.ok for c in checks.values()), checks=checks, n_lines=len(lines), last_hash=last
    )
