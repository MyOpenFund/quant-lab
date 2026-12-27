"""Prices read through market-data (extra ``[market]``), one instrument at a time, then frozen.

``freeze_market(instruments, start, end, out, mode=...)`` asks ``market_data.api.price_history`` for raw closes,
dividends, splits and the instant each became known:

- ``store``: the open-data store of the environment, or the one passed as ``store``;
- ``live``: the provider, with the reader's own key (from the environment, or ``api_key``);
- ``auto``: the store when it covers the period, else live. A store that holds only a part of the period is
  (its ends, or too many days missing between them) is compared with the live series: the one with more
  sessions is taken whole, and a live series whose closes do not match the store's (another company under the
  same ticker), or share no day with them, is left aside.

An instrument comes from one place only, never stitched. Each one is saved in ``out/parts/`` as it arrives, so
a read that stops (a limit, a cut connection) resumes without asking again; the parts are removed once the
folder is frozen, so freezing again reads again. A part is read again when its answer could differ: one from
before another session closed, one settled for want of a key (never kept) or read while the store could not be,
once it can. An earlier freeze in the folder stays whole until the first part is saved. A whole read stops at the last session closed when it started, so
its instruments end on the same day however long it takes.

Conversion to the engine's conventions. Closes stay raw and keep the instant market-data gives them. A split is
the number of new shares for one old share, a dividend is cash per share after that day's split: the engine's
``dividend_basis: post_split``. As in market-data's total return, a dividend in another currency than the price
is not applied (counted in a note), nor is a close, an amount or a factor that is not a positive number.

No key is written, and none appears in an error.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from quant_lab.connect.freeze import (
    CoverageRow,
    Frozen,
    Row,
    Sessions,
    as_day,
    as_names,
    check_folder,
    check_period,
    merged_actions,
    parquet_bytes,
    plural,
    rows_table,
    set_earlier_aside,
    utc_now,
    write_atomic,
    write_frozen,
)
from quant_lab.errors import QuantLabError

__all__ = [
    "FREE_REQUESTS_PER_DAY",
    "FREE_REQUESTS_PER_HOUR",
    "FREE_SYMBOLS_PER_MONTH",
    "LiveEstimate",
    "freeze_market",
    "live_estimate",
]

MODES = ("auto", "store", "live")
CALENDAR = "XNYS"  # market-data's default session calendar, and the sheet's
PARTS = "parts"
_CLOSED_WITHIN = 14  # days that always hold a closed session
MARKET_CLOCK = "market_data"  # known_at_basis: the instant market-data computes for the row

# The free plan's limits, as market-data publishes them (a test compares the two when it is installed) [OURS].
FREE_REQUESTS_PER_HOUR = 50
FREE_REQUESTS_PER_DAY = 1000
FREE_SYMBOLS_PER_MONTH = 500

# A store covers the period when its first and last prices are within this many sessions of the period's [OURS].
STORE_EDGE_SESSIONS = 5
# A store missing more than this share of the period's sessions, between its first and last prices, does not
# cover it [OURS].
STORE_MISSING_SHARE = 0.02
# The largest median gap between the store's and the live closes of one instrument [OURS].
SAME_SERIES_TOLERANCE = 0.01

SPLIT_TYPES = ("split", "stock_dividend")  # market-data's action types that change the number of shares

LIVE_NOTE = "prices as the provider gives them today; past corrections are not visible"

_PART = re.compile(r"[0-9a-f]{16}\.(?:parquet|json)(?:\.tmp)?")
_TOO_MANY = re.compile(r"\bHTTP 429\b")
_KEY_VARIABLE = re.compile(r"\b[A-Z][A-Z0-9_]*_KEY\b")


@dataclass(frozen=True)
class LiveEstimate:
    """A live read of ``n`` instruments on a free key, one request each: how many fit in the first hour, the
    minutes until the last one, and how many go beyond the month's allowance (they cannot be read this month
    and are not in ``minutes``). It assumes nothing was asked in the last hour, day and month."""

    fits_now: int
    minutes: int
    beyond_month: int = 0


def live_estimate(n: int) -> LiveEstimate:
    """How long a live read of ``n`` instruments takes on a free key (see ``LiveEstimate``)."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise QuantLabError("bad_count", f"n must be a number of instruments, got {n!r}")
    this_month = min(n, FREE_SYMBOLS_PER_MONTH)
    days, rest = divmod(max(this_month - 1, 0), FREE_REQUESTS_PER_DAY)
    minutes = days * 24 * 60 + (rest // FREE_REQUESTS_PER_HOUR) * 60
    return LiveEstimate(min(n, FREE_REQUESTS_PER_HOUR), max(minutes, 1) if n else 0, n - this_month)


def _api() -> SimpleNamespace:
    """market-data's read and its errors, imported on first use."""
    try:
        from market_data import api
    except ImportError:
        raise QuantLabError(
            "missing_extra",
            "market-data is not installed; install the [market] extra, or use a file of prices",
        ) from None
    if not hasattr(api, "price_history"):
        raise QuantLabError("missing_extra", "this market-data is too old; install the [market] extra again")
    return SimpleNamespace(
        price_history=api.price_history,
        ApiError=api.ApiError,
        MissingKeyError=api.MissingKeyError,
        absent=(api.UnknownInstrumentError, api.NoDataError),
    )


class _NoStore(Exception):
    """No usable store; ``shown`` when one was configured, so its absence must be said."""

    def __init__(self, why: str, *, shown: bool) -> None:
        super().__init__(why)
        self.shown = shown


def _open_store() -> Any:
    """The store of the environment. Errors name the exception's type only: its text may hold a host."""
    try:
        from open_data_store.config import StoreConfig
        from open_data_store.reader import Store
    except ImportError as e:
        raise _NoStore("the store reader is not installed; install the [market] extra", shown=False) from e
    try:
        cfg = StoreConfig.from_env()
    except RuntimeError as e:
        shown = any(k.startswith("OPEN_DATA_STORE_") and v for k, v in os.environ.items())
        raise _NoStore(str(e), shown=shown) from None
    try:
        return Store.open(cfg)
    except Exception as e:  # noqa: BLE001 - the catalogue's own errors, of many types
        raise _NoStore(f"the store cannot be opened ({type(e).__name__})", shown=True) from None


@dataclass(frozen=True)
class _Part:
    """One instrument as read: its coverage, its rows (``rows_table``) and what identifies it."""

    row: CoverageRow
    table: pa.Table
    currency: str | None = None
    instrument_id: str | None = None
    keep: bool = True  # False: settled for want of a key, so a resumed read asks again


def _missing(name: str, origin: str, why: str, sessions: Sessions) -> _Part:
    return _Part(CoverageRow(name, False, None, origin, None, None, 0, 0, why), rows_table([], sessions))


def _positive(v: Any) -> bool:
    return isinstance(v, int | float) and math.isfinite(v) and v > 0


def _part(
    name: str, history: Any, live: bool, sessions: Sessions, start: date, end: date, now: datetime
) -> tuple[_Part | None, str | None]:
    """``history`` (a ``PriceHistory`` of one instrument) as a part, up to the last session closed at ``now``; or
    None and why: no price at all (``missing``), or none usable."""
    if name in history.missing:
        return None, "no price over the period"
    rows: list[Row] = []
    sources: set[str] = set()
    currencies: set[str | None] = set()
    ids: set[str] = set()
    bad = outside = late = unfinished = 0
    for r in history.prices.to_pylist():
        d = r["session_date"]
        if not start <= d <= end:
            continue
        if not _positive(r["close"]):
            bad += 1
            continue
        if d < sessions.calendar.first_session or sessions.at(d) != d:
            outside += 1
            continue
        close_at = sessions.close(d)
        if close_at > now:
            unfinished += 1
            continue
        after = r["known_at"] > close_at
        late += after
        kind = "collected" if after else "published"
        rows.append(Row("close", name, d, r["known_at"], kind, MARKET_CLOCK, float(r["close"])))
        sources.add(r["source_code"])
        currencies.add(r["currency"])
        ids.add(r["instrument_id"])
    if not rows:
        whys = (
            (bad, "not a positive number"),
            (outside, f"on days that are not {sessions.name} sessions"),
            (unfinished, "of a session that has not closed yet"),
        )
        return None, "no usable price over the period: " + ", ".join(f"{n} {why}" for n, why in whys if n)
    if None in currencies or len(currencies) > 1:
        shown = sorted("unknown" if c is None else c for c in currencies)
        raise QuantLabError(
            "mixed_currencies", f"the prices of {name!r} have no single currency: {', '.join(shown)}"
        )
    (currency,) = currencies
    days = sorted(r.session for r in rows)
    actions: list[tuple[date, Row]] = []
    skipped = foreign = 0
    changed: list[tuple[date, str, datetime]] = []  # actions known after their session's close
    for r in history.actions.to_pylist():
        ex = r["ex_date"]
        if not start <= ex <= end or ex < sessions.calendar.first_session or sessions.at(ex) > end:
            continue
        if not _positive(r["value"]):
            skipped += 1
            continue
        if r["kind"] == "dividend" and r["currency"] != currency:
            foreign += 1
            continue
        sid = {"dividend": "dividends", "split": "splits"}[r["kind"]]
        session = sessions.at(ex)
        if sessions.close(session) > now:
            continue
        after = r["known_at"] > sessions.close(session)
        if after and days[0] < session <= days[-1]:  # else it enters no return
            changed.append((ex, r["kind"], r["known_at"]))
        kind = "collected" if after else "published"
        actions.append((ex, Row(sid, name, session, r["known_at"], kind, MARKET_CLOCK, float(r["value"]))))
    notes = []
    if bad:
        notes.append(f"{plural(bad, 'price')} left out: not a positive number")
    if outside:
        notes.append(
            f"{plural(outside, 'price')} dropped: dated on days that are not {sessions.name} sessions"
        )
    if late:
        notes.append(
            f"{plural(late, 'price')} known only after that day's close: the close itself was corrected later"
        )
    if unfinished:
        notes.append(f"{plural(unfinished, 'price')} dropped: that session has not closed yet")
    if changed:
        ex, what, known = min(changed)
        count = "1 split or dividend" if len(changed) == 1 else f"{len(changed)} splits or dividends"
        whose = "its" if len(changed) == 1 else "their"
        notes.append(
            f"{count} of {name!r} known only after {whose} day's close (first: the {what} of {ex}, known on "
            f"{known.date()}): a test sees a false jump until then"
        )
    if skipped:
        notes.append(f"{plural(skipped, 'dividend or split value')} left out: not a positive number")
    if foreign:
        notes.append(f"{plural(foreign, 'dividend')} left out: not in {currency}")
    left_out = getattr(history, "left_out", None)  # the actions market-data could not apply, with its reason
    for r in left_out.to_pylist() if left_out is not None else ():
        if not days[0] < r["ex_date"] <= days[-1]:
            continue  # no return of the period holds it
        what = r["action_type"].replace("_", " ")
        jump = ": the closes hold a false jump there" if r["action_type"] in SPLIT_TYPES else ""
        notes.append(f"a {what} of {r['ex_date']} is left out ({r['reason'].replace('_', ' ')}){jump}")
    origin = f"{'live' if live else 'store'}:{'+'.join(sorted(sources))}"
    row = CoverageRow(name, True, name, origin, days[0], days[-1], len(days), sessions.missing(days),
                      "; ".join(notes) or None)  # fmt: skip
    return _Part(row, rows_table([*rows, *merged_actions(actions, sessions)], sessions), currency,
                 min(ids) if len(ids) == 1 else None), None  # fmt: skip


def _closes(part: _Part) -> dict[date, float]:
    t = part.table
    columns = (t[c].to_pylist() for c in ("series_id", "valid_date", "value"))
    return {d: v for sid, d, v in zip(*columns, strict=True) if sid == "close"}


def _same_series(a: _Part, b: _Part) -> bool | None:
    """Whether the raw closes agree on the sessions both hold; None when they share none."""
    x, y = _closes(a), _closes(b)
    ratios = [x[d] / y[d] for d in x.keys() & y.keys()]
    return None if not ratios else abs(float(np.median(ratios)) - 1.0) <= SAME_SERIES_TOLERANCE


def _said(part: _Part, note: str) -> _Part:
    return replace(part, row=replace(part.row, note="; ".join(n for n in (part.row.note, note) if n)))


def _renamed(part: _Part, name: str) -> _Part:
    """The same prices under the name asked."""
    if part.row.entity == name:
        return part
    at = part.table.schema.get_field_index("entity")
    names = pa.array([name] * part.table.num_rows, pa.string())
    return replace(
        part,
        row=replace(part.row, asked=name, entity=name),
        table=part.table.set_column(at, part.table.schema.field(at), names),
    )


class _Reader:
    """Reads one instrument at a time by the rules of ``mode``."""

    def __init__(self, api, sessions, start, end, mode, store, store_problem, api_key, adapter, now) -> None:
        self.api, self.sessions, self.start, self.end, self.mode = api, sessions, start, end, mode
        self.store, self.store_problem, self.api_key, self.adapter = store, store_problem, api_key, adapter
        self.now = now
        self.live: dict[str, tuple[_Part | None, str | None]] = {}  # answers by name whatever its case

    def seen(self, name: str, part: _Part) -> None:
        """Take a live part saved by a stopped read as the provider's answer for ``name``."""
        if part.row.origin.startswith("live:"):
            self.live.setdefault(name.casefold(), (part, None))

    def _live(self, name: str) -> tuple[_Part | None, str | None]:
        """The live answer: one request for the names that differ by case only, which providers ignore. A store
        may tell them apart, so it is asked for each."""
        key = name.casefold()
        if key not in self.live:
            self.live[key] = self._history(name, live=True)
        part, why = self.live[key]
        return (None if part is None else _renamed(part, name)), why

    def read(self, name: str) -> _Part:
        held, why = None, None
        if self.mode != "live" and self.store is not None:
            try:
                held, why = self._history(name, live=False)
            except (
                self.api.ApiError
            ) as e:  # several instruments or sources: never a silent pick, live included
                return _missing(name, "store", str(e), self.sessions)
        if self.mode == "store" or name.startswith("mof:"):  # a store id means nothing to a provider
            return held or _missing(name, "store", why or "no store to read it from", self.sessions)
        if held is not None and self._covers(held.row):
            return held
        try:
            fresh, live_why = self._live(name)
        except self.api.MissingKeyError as e:
            if held is not None:
                note = "the store holds a part of the period only, and there is no key to look further"
                return replace(_said(held, note), keep=False)
            raise self._no_key(name, e, why) from None
        except self.api.ApiError as e:
            fresh, live_why = None, str(e)
        if held is None:
            reasons = "; ".join(f"{k}: {v}" for k, v in (("store", why), ("live", live_why)) if v)
            return fresh or _missing(name, "live", reasons if why else live_why, self.sessions)
        if fresh is None or fresh.row.sessions <= held.row.sessions:
            return held
        same = _same_series(held, fresh)
        if not same:
            what = (
                "have no common day to compare with the store's" if same is None else "are of another series"
            )
            return _said(held, f"the live prices under this name {what}, so they were left aside")
        return _said(fresh, "read live: the store holds a part of the period only")

    def _no_key(self, name: str, e: Exception, why: str | None) -> QuantLabError:
        found = _KEY_VARIABLE.search(str(e))
        set_it = f"set {found.group()} to your own key" if found else "set the provider's key"
        store = f" ({why})" if why else f" ({self.store_problem})" if self.store_problem else ""
        return QuantLabError(
            "missing_key",
            f"reading {name!r} live needs an API key{store}: {set_it} in the environment, or use a store or a "
            "file of prices",
        )

    def _covers(self, row: CoverageRow) -> bool:
        between = self.sessions.calendar.sessions_strictly_between
        day = timedelta(days=1)
        end = min(self.end, _last_closed(self.sessions, self.now))
        if row.missing_sessions > STORE_MISSING_SHARE * between(self.start - day, end + day):
            return False
        before = between(self.start - day, row.first)  # the period's sessions before the first price
        after = between(row.last, end + day)  # and after the last one
        return max(before, after) <= STORE_EDGE_SESSIONS

    def _history(self, name: str, *, live: bool) -> tuple[_Part | None, str | None]:
        """The part read, or None and why. market-data's own refusals (``ApiError``) other than an unknown name
        and an empty period are raised; any other failure is coded, without the key or a path."""
        where = (
            {"profile": "none", "api_key": self.api_key, "adapter": self.adapter}
            if live
            else {"profile": "server", "store": self.store}
        )
        try:
            history = self.api.price_history([name], self.start, self.end, **where)
        except self.api.absent as e:
            return None, str(e)
        except self.api.ApiError:
            raise
        except Exception as e:  # noqa: BLE001 - the provider's and the store's errors, of many types
            raise self._failure(name, e, live) from None
        return _part(name, history, live, self.sessions, self.start, self.end, self.now)

    def _failure(self, name: str, e: Exception, live: bool) -> QuantLabError:
        if not live:
            return QuantLabError(
                "store_read_failed", f"reading {name!r} from the store failed ({type(e).__name__})"
            )
        kind = type(e).__name__
        # market-data's provider errors are written without the key; another exception's text may hold a URL
        text = str(e) if type(e).__module__.split(".")[0] == "market_data" else kind
        secret = getattr(self.api_key, "reveal", lambda: self.api_key)()
        if secret:
            text = text.replace(secret, "<key>")
        limited = kind.endswith("QuotaError") or _TOO_MANY.search(text)
        code = "bad_key" if kind.endswith("KeyError") and text != kind else (
            "provider_limit" if limited else "live_read_failed")  # fmt: skip
        return QuantLabError(
            code, f"reading {name!r} live stopped: {text}. What was read is kept: ask again to go on"
        )


def _part_id(name: str, start: date, end: date, mode: str, adapter: Any) -> str:
    ask = [1, name, start.isoformat(), end.isoformat(), mode, getattr(adapter, "source_code", None)]
    return hashlib.sha256(json.dumps(ask).encode()).hexdigest()[:16]


def _last_closed(sessions: Sessions, now: datetime) -> date:
    """The last session closed at ``now``."""
    days = sessions.calendar.sessions_in_range(now.date() - timedelta(days=_CLOSED_WITHIN), now.date())
    return max(d for d in days if sessions.close(d) <= now)


@dataclass(frozen=True)
class _Moment:
    """When and with what a part was read."""

    last_closed: str
    store: bool  # whether a store was there to read

    def still_good(self, then: _Moment) -> bool:
        """Whether a part read at ``then`` ends on the same session as one read now, with the same places to
        look."""
        return then.last_closed == self.last_closed and (then.store or not self.store)


def _save_part(folder: Path, pid: str, part: _Part, moment: _Moment) -> None:
    data = parquet_bytes(part.table)
    body = asdict(replace(part, table=None)) | {"read": asdict(moment)}
    body["sha256"] = hashlib.sha256(data).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    write_atomic(folder / f"{pid}.parquet", data)
    write_atomic(folder / f"{pid}.json", json.dumps(body, default=str).encode())


def _saved_part(folder: Path, pid: str, moment: _Moment) -> _Part | None:
    """The part saved by a stopped read; None when it is to be read (again): there is none, it is damaged, or its
    answer could differ at ``moment``."""
    try:
        body = json.loads((folder / f"{pid}.json").read_bytes())
        data = (folder / f"{pid}.parquet").read_bytes()
        if hashlib.sha256(data).hexdigest() != body["sha256"]:
            return None
        row = body["row"]
        for k in ("first", "last"):
            row[k] = None if row[k] is None else date.fromisoformat(row[k])
        part = _Part(CoverageRow(**row), pq.read_table(pa.BufferReader(data)), body["currency"],
                     body["instrument_id"])  # fmt: skip
        return part if moment.still_good(_Moment(**body["read"])) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _clear_parts(folder: Path) -> None:
    if not folder.is_dir():
        return
    for p in folder.iterdir():
        if _PART.fullmatch(p.name):
            p.unlink()
    if not any(folder.iterdir()):
        folder.rmdir()


def freeze_market(
    instruments: Sequence[str],
    start: date,
    end: date,
    out: str | Path,
    *,
    mode: Literal["auto", "store", "live"] = "auto",
    store: Any = None,
    api_key: Any = None,
    adapter: Any = None,
    progress: Callable[[int, int], None] | None = None,
) -> Frozen:
    """Freeze the prices of ``instruments`` from ``start`` to ``end`` into ``out`` (see the module docstring).

    ``store`` and ``adapter`` replace the store and the live provider of the environment (the caller closes
    them). ``progress(done, total)`` is called after each instrument.

    An instrument nothing knows, or whose name means several, is a coverage row ``found=False`` with the reason;
    the others go on. Refused: no key where a live read is needed (``[missing_key]``, naming the variable), a
    refused key (``[bad_key]``), a limit reached (``[provider_limit]``), another failed read
    (``[live_read_failed]``, ``[store_read_failed]``), no store with ``mode="store"`` (``[no_store]``), two
    currencies (``[mixed_currencies]``)."""
    if mode not in MODES:
        raise QuantLabError("bad_mode", f"mode must be one of {', '.join(MODES)}, got {mode!r}")
    names = as_names(instruments)
    start, end = as_day(start, "start"), as_day(end, "end")
    if start is None or end is None:
        raise QuantLabError("bad_period", "give the first and the last day of the period")
    check_period(start, end)
    api = _api()
    sessions = Sessions(CALENDAR)
    now = utc_now()
    folder = check_folder(out)
    parts_dir = folder / PARTS

    opened = problem = None
    notes: list[str] = []
    if mode != "live" and store is None:
        try:
            store = opened = _open_store()
        except _NoStore as e:
            problem = str(e)
            if mode == "store":
                raise QuantLabError("no_store", f"no store to read: {problem}") from None
            if e.shown:
                notes.append(f"the store was not read: {problem}")
    reader = _Reader(api, sessions, start, end, mode, store, problem, api_key, adapter, now)
    moment = _Moment(_last_closed(sessions, now).isoformat(), store is not None)
    parts: list[_Part] = []
    currency: dict[str, str] = {}
    try:
        for i, name in enumerate(names):
            pid = _part_id(name, start, end, mode, adapter)
            part = _saved_part(parts_dir, pid, moment)
            if part is not None:
                reader.seen(name, part)
            else:
                part = reader.read(name)
                if part.keep:
                    _save_part(parts_dir, pid, part, moment)
                    set_earlier_aside(folder)
            if part.currency is not None:
                currency.setdefault(part.currency, name)
            if len(currency) > 1:
                (a, x), (b, y) = currency.items()
                raise QuantLabError(
                    "mixed_currencies", f"{x!r} is in {a} and {y!r} in {b}: one test uses one currency"
                )
            parts.append(part)
            if progress is not None:
                progress(i + 1, len(names))
    finally:
        if opened is not None:
            opened.close()

    coverage, tables, entities = [], [], []
    holder: dict[str, str] = {}
    for name, part in zip(names, parts, strict=True):
        row = part.row
        first = holder.setdefault(part.instrument_id or name, name)
        if row.found and first != name:  # two names of one instrument: held once
            row = replace(row, entity=first, note=f"the same instrument as {first!r}, counted once")
        elif row.found:
            entities.append(row.entity)
            tables.append(part.table)
        coverage.append(row)
    if any(c.origin.startswith("live:") for c in coverage):
        notes.append(LIVE_NOTE)
    table = pa.concat_tables(tables) if tables else rows_table([], sessions)
    frozen = write_frozen(
        folder,
        table.sort_by([(c, "ascending") for c in ("series_id", "entity", "valid_date", "known_at")]),
        calendar=CALENDAR,
        currency=next(iter(currency), "USD"),
        entities=entities,
        coverage=coverage,
        notes=notes,
    )
    _clear_parts(parts_dir)
    return frozen
