"""A person's own price file (CSV or Parquet), read strictly and frozen.

A number or a date with two readings is refused, never guessed: dates are ISO (``2024-01-31``), decimals use a
point, columns are separated by commas. Each refusal is ``[bad_price_file]`` with the line (the row for Parquet),
the value and what to write instead.

Closes are used as written. Dividends are cash per share held on their date, after that day's split; a split is
the number of new shares for one old share. The file's path is never written.
"""

from __future__ import annotations

import csv
import io
import math
import re
from bisect import bisect_left
from collections.abc import Iterable, Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from quant_lab.connect.freeze import (
    PRICES_FILE,
    CoverageRow,
    Frozen,
    Row,
    Sessions,
    as_day,
    as_names,
    check_folder,
    check_period,
    merged_actions,
    plural,
    rows_table,
    utc_now,
    write_frozen,
)
from quant_lab.errors import QuantLabError

__all__ = ["COLUMNS", "freeze_file"]

COLUMNS = ("date", "close", "instrument", "dividend", "split", "currency", "known_at")
"""The columns read; ``date`` and ``close`` are required."""

CLOSE_RULE = "file_close_rule"  # known_at_basis without a known_at column: known at that session's close
FILE_CLOCK = "file_known_at"  # known_at_basis when the file says it

_DATE = re.compile(r"(\d{4}-\d{2}-\d{2})(?:[T ]00:00(?::00(?:\.0+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?")
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")

# A split factor within these bounds is not compared with the closes: an ordinary day can hide it [OURS].
SPLIT_CHECK_BAND = (0.67, 1.5)
# How close to "no move" or to the factor itself a move must be to deny a split [OURS].
SPLIT_FIT_TOLERANCE = 0.10
# A move beyond this, once the split is counted, is said in a note [OURS].
SPLIT_NOTE_MOVE = 0.25
_LISTED = 5  # names quoted in a message


def _bad(where: str, message: str) -> QuantLabError:
    return QuantLabError("bad_price_file", f"{where}: {message}")


def _quoted(names: Iterable[str]) -> str:
    names = list(names)
    more = f" and {len(names) - _LISTED} more" if len(names) > _LISTED else ""
    return ", ".join(repr(n) for n in names[:_LISTED]) + more


class _Table:
    """The file as text or typed cells: ``header``, ``lines`` (the line or row number of each record) and
    ``cells`` (one list per column)."""

    def __init__(self, path: Path) -> None:
        self.name = path.name
        suffix = path.suffix.lower()
        if suffix not in (".csv", ".parquet"):
            raise _bad(self.name, "give a .csv or a .parquet file")
        try:
            data = path.read_bytes()
        except OSError as e:
            raise _bad(self.name, f"the file cannot be read ({type(e).__name__})") from None
        self.unit = "line" if suffix == ".csv" else "row"
        (self._csv if suffix == ".csv" else self._parquet)(data)

    def where(self, i: int) -> str:
        return f"{self.name} {self.unit} {self.lines[i]}"

    def _csv(self, data: bytes) -> None:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise _bad(self.name, "the text is not UTF-8: save the file as 'CSV UTF-8'") from None
        first = text.split("\n", 1)[0]
        for sep, called in ((";", "';'"), ("\t", "tabs")):
            if first.count(sep) and first.count(sep) >= first.count(","):
                raise _bad(
                    f"{self.name} line 1",
                    f"columns are separated by {called}: separate them with commas, and write decimals with a "
                    "point (12.5, not 12,5)",
                )
        reader = csv.reader(io.StringIO(text, newline=""))
        rows: list[list[str]] = []
        self.header: list[str] = []
        self.lines: list[int] = []
        try:
            for row in reader:
                if not any(c.strip() for c in row):
                    continue  # an empty line, or a spreadsheet's trailing separators
                if not self.header:
                    self.header = [c.strip() for c in row]
                    continue
                if len(row) != len(self.header):
                    why = (
                        "a decimal comma splits a number in two: write 12.5, not 12,5"
                        if len(row) > len(self.header)
                        else "a value is missing, or the line was cut"
                    )
                    raise _bad(
                        f"{self.name} line {reader.line_num}",
                        f"{len(row)} values for {len(self.header)} columns; {why}",
                    )
                rows.append([c.strip() for c in row])
                self.lines.append(reader.line_num)
        except csv.Error as e:
            raise _bad(f"{self.name} line {reader.line_num}", f"not readable as CSV ({e})") from None
        if not self.header:
            raise _bad(self.name, "the file is empty")
        self.cells: list[list[Any]] = [list(c) for c in zip(*rows, strict=True)] or [[] for _ in self.header]

    def _parquet(self, data: bytes) -> None:
        try:
            df = pd.read_parquet(io.BytesIO(data))
        except Exception as e:  # noqa: BLE001 - pyarrow raises many types; the text may hold a path
            raise _bad(self.name, f"not readable as Parquet ({type(e).__name__})") from None
        if any(n is not None for n in df.index.names):  # a date kept as the index
            df = df.reset_index()
        self.header = [str(c).strip() for c in df.columns]
        self.lines = list(range(1, len(df) + 1))
        self.cells = [df.iloc[:, j].tolist() for j in range(df.shape[1])]


def _pick(table: _Table, columns: Mapping[str, str] | None) -> dict[str, list[Any]]:
    """The cells of each column read, by its name here."""
    columns = dict(columns or {})
    unknown = [k for k in columns if k not in COLUMNS]
    if unknown:
        raise QuantLabError(
            "bad_columns",
            f"no column {_quoted(map(str, unknown))} to map: the names are {', '.join(COLUMNS)}",
        )
    folded = [h.casefold() for h in table.header]
    out: dict[str, list[Any]] = {}
    for name in COLUMNS:
        wanted = columns.get(name, name)
        hits = [j for j, h in enumerate(table.header) if h == wanted]
        hits = hits or [j for j, h in enumerate(folded) if h == wanted.strip().casefold()]
        if len(hits) > 1:
            raise _bad(table.name, f"two columns are named {wanted!r}: keep one")
        if hits:
            out[name] = table.cells[hits[0]]
        elif name in columns:
            raise _bad(table.name, f"no column {wanted!r}; the file holds {_quoted(table.header)}")
    lacking = [n for n in ("date", "close") if n not in out]
    if lacking:
        raise _bad(
            table.name,
            f"no column {_quoted(lacking)}; the file holds {_quoted(table.header)}: rename it, or say which "
            f"column it is with columns={{{lacking[0]!r}: ...}}",
        )
    return out


def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, str) and not v) or (not isinstance(v, str) and bool(pd.isna(v)))


def _day(v: Any, where: str) -> date:
    if isinstance(v, datetime):  # pandas Timestamps included
        if (v.hour, v.minute, v.second, v.microsecond) != (0, 0, 0, 0):
            raise _bad(where, f"date {str(v)!r} holds a time: daily closes need one plain date per row")
        return v.date()
    if isinstance(v, date):
        return v
    if _blank(v):
        raise _bad(where, "the date is missing")
    m = _DATE.fullmatch(v) if isinstance(v, str) else None
    if m is not None:
        try:
            return date.fromisoformat(m.group(1))
        except ValueError:
            raise _bad(where, f"date {v!r} is not a day of the calendar") from None
    raise _bad(where, f"date {str(v)!r}: write year-month-day, for example 2024-04-03 for 3 April 2024")


def _number(v: Any, what: str, where: str) -> float:
    if isinstance(v, str):
        if not _NUMBER.fullmatch(v):
            hint = "write decimals with a point and no thousands separator (1234.5)"
            if what == "split" and re.fullmatch(r"\d+\s*[:/]\s*\d+", v):
                hint = "write the new shares for one old share (2 for a 2-for-1 split, 0.1 for a 1-for-10)"
            raise _bad(where, f"{what} {v!r} is not a number: {hint}")
        out = float(v)
    elif isinstance(v, bool):
        raise _bad(where, f"{what} {v!r} is not a number")
    else:
        try:
            out = float(v)
        except (TypeError, ValueError):
            raise _bad(where, f"{what} {str(v)!r} is not a number") from None
    if not math.isfinite(out):
        raise _bad(where, f"{what} {str(v)!r} is not a finite number")
    return out


def _instant(v: Any, where: str) -> datetime:
    if _blank(v):
        raise _bad(where, "known_at is missing: fill it on every line, or remove the column")
    try:
        t = v.to_pydatetime(warn=False) if isinstance(v, pd.Timestamp) else v
        t = datetime.fromisoformat(t) if isinstance(t, str) else t
    except ValueError:
        t = None
    if not isinstance(t, datetime):
        raise _bad(where, f"known_at {str(v)!r}: write an instant with its time zone, 2024-04-03T21:00:00Z")
    if t.utcoffset() is None:
        raise _bad(where, f"known_at {str(v)!r} has no time zone: write 2024-04-03T21:00:00Z, for example")
    return pd.Timestamp(t).tz_convert("UTC").to_pydatetime()


def _check_splits(
    splits: list[tuple[int, Row]],
    closes: Mapping[str, list[Row]],
    table: _Table,
    sessions: Sessions,
    trust: bool,
) -> str | None:
    """Compare each split with the prices around it; refuse one they deny (unless ``trust``), and return a note on
    the hard moves that remain.

    A split ``f`` leaves a raw close at about ``1 / f`` of itself. It is denied when the two prices are on
    adjacent sessions and the move is close to none (closes already adjusted) or to ``f`` (the split upside down),
    and not closer to ``1 / f``. Splits between the same two prices are taken together."""
    steps: dict[tuple[str, int], list[tuple[int, Row]]] = {}
    days = {e: sorted(rows, key=lambda r: r.session) for e, rows in closes.items()}
    for i, r in splits:
        k = bisect_left(days.get(r.entity, []), r.session, key=lambda c: c.session)
        if 0 < k < len(days.get(r.entity, [])):
            steps.setdefault((r.entity, k), []).append((i, r))
    low, high = SPLIT_CHECK_BAND
    hard = []
    for (entity, k), group in steps.items():
        factor = math.prod(r.value for _, r in group)
        before, after = days[entity][k - 1], days[entity][k]
        move = after.value / before.value
        i, r = group[-1]
        near = [x for x in (1.0, factor) if abs(move / x - 1.0) <= SPLIT_FIT_TOLERANCE]
        off = min((abs(math.log(move / x)) for x in near), default=math.inf)
        adjacent = sessions.calendar.sessions_strictly_between(before.session, after.session) == 0
        denied = not low <= factor <= high and adjacent and off < abs(math.log(move * factor))
        if denied and not trust:
            reason = (
                "the closes look already adjusted for it: remove the split column, or give the closes as traded"
                if off == abs(math.log(move))
                else f"it looks written upside down: write the new shares for one old share ({1 / r.value:g}, not "
                f"{r.value:g}), or remove the split column if the closes are already adjusted"
            )
            raise _bad(
                table.where(i),
                f"split {r.value:g} of {entity!r} does not fit its closes, {before.value:g} on {before.session} "
                f"then {after.value:g} on {after.session}; {reason}. If the file is right, say so with "
                "trust_splits (--trust-splits)",
            )
        if abs(move * factor - 1.0) > SPLIT_NOTE_MOVE:
            hard.append(f"{entity!r}, split {r.value:g} on {r.session}: {move * factor - 1.0:+.0%}")
    if not hard:
        return None
    more = f" and {len(hard) - _LISTED} more" if len(hard) > _LISTED else ""
    return (
        f"the price moves by more than {SPLIT_NOTE_MOVE:.0%} once the split is counted, so check it: "
        f"{'; '.join(hard[:_LISTED])}{more}"
    )


def freeze_file(
    path: str | Path,
    out: str | Path,
    *,
    start: date | None = None,
    end: date | None = None,
    columns: Mapping[str, str] | None = None,
    instruments=None,
    currency: str = "USD",
    calendar: str = "XNYS",
    trust_splits: bool = False,
) -> Frozen:
    """Freeze a person's price file into the folder ``out``.

    Columns ``date`` and ``close``; optionally ``instrument`` (without it, ``instruments`` names the one
    instrument of the file), ``dividend``, ``split``, ``currency`` (else ``currency``) and ``known_at``. Names
    are matched whatever their case; ``columns={"close": "Dernier"}`` maps other names. With an ``instrument``
    column, ``instruments`` keeps those only, and one that is absent is a coverage row ``found=False``.

    Refused, with the line: a date that is not ISO, a decimal comma, two rows for one day and instrument, a price
    at or below 0, a ``known_at`` without a time zone, two currencies, a split the closes deny (already adjusted,
    or written upside down; ``trust_splits`` takes it as written). A refusal leaves an earlier freeze in ``out`` as it
    was. Closes dated on days that are not sessions of ``calendar`` are dropped and counted; a dividend or a split there takes effect at the next session."""
    source = Path(path)
    start, end = as_day(start, "start"), as_day(end, "end")
    check_period(start, end)
    sessions = Sessions(calendar)
    asked = None if instruments is None else as_names(instruments)
    if source.resolve() == (Path(out) / PRICES_FILE).resolve():
        raise QuantLabError(
            "bad_out_dir", "freezing there would overwrite the file read: give another folder"
        )
    folder = check_folder(out)
    table = _Table(source)
    cells = _pick(table, columns)
    if "instrument" not in cells and (asked is None or len(asked) != 1):
        raise _bad(
            table.name,
            "no column 'instrument': name the one instrument of the file with instruments, or add the column",
        )

    n = len(table.lines)
    if not n:
        raise _bad(table.name, "the file holds no row")
    if "instrument" in cells:
        names = []
        for i, v in enumerate(cells["instrument"]):
            if _blank(v):
                raise _bad(table.where(i), "the instrument is missing")
            names.append(str(v).strip())
    else:
        names = [asked[0]] * n
    held = sorted(set(names))
    wanted = held if asked is None else asked
    keep = set(wanted)

    now = utc_now()
    today = now.date()
    first_session = sessions.calendar.first_session
    spans: dict[str, list[date]] = {}  # every day the file holds, inside the period or not
    seen: dict[tuple[str, date], int] = {}
    closes: dict[str, list[Row]] = {}
    actions: list[tuple[date, Row]] = []
    splits: list[tuple[int, Row]] = []
    currencies: dict[str, int] = {}
    dropped = {"not_session": 0, "too_old": 0, "unfinished": 0}
    moved = early = late = 0
    parsed: dict[Any, date] = {}
    for i in range(n):
        entity = names[i]
        if entity not in keep:
            continue
        where = table.where(i)
        raw = cells["date"][i]
        d = parsed.get(raw) if isinstance(raw, str) else None
        if d is None:
            d = _day(raw, where)
            if isinstance(raw, str):
                parsed[raw] = d
        span = spans.setdefault(entity, [d, d])
        span[0], span[1] = min(span[0], d), max(span[1], d)
        if (start is not None and d < start) or (end is not None and d > end):
            continue
        twin = seen.setdefault((entity, d), i)
        if twin != i:
            raise _bad(
                where,
                f"a second row for {entity!r} on {d} (the first: {table.unit} {table.lines[twin]}): keep one",
            )
        if d > today:
            raise _bad(where, f"date {d} is in the future")
        if _blank(cells["close"][i]):
            raise _bad(where, "the close is missing: remove the line when there was no price that day")
        close = _number(cells["close"][i], "close", where)
        if close <= 0:
            raise _bad(where, f"close {close:g} is not above 0")
        if "currency" in cells:
            ccy = cells["currency"][i]
            if _blank(ccy):
                raise _bad(where, "the currency is missing: fill it on every line, or remove the column")
            currencies.setdefault(str(ccy).strip(), i)
            if len(currencies) > 1:
                a, b = currencies
                raise _bad(where, f"two currencies ({a!r}, then {b!r}): one test uses one currency")
        if d < first_session:
            dropped["too_old"] += 1
            continue
        session = sessions.at(d)
        at = sessions.close(session)
        if "known_at" in cells:
            known = _instant(cells["known_at"][i], where)
            if known > now:
                raise _bad(where, f"known_at {known.isoformat()} is in the future")
            local = known.astimezone(sessions.calendar.tz).date()
            if local < first_session or sessions.calendar.next_session(local) < d:
                raise _bad(where, f"known_at {known.isoformat()} is before the day of the price, {d}")
            kind, basis = "published", FILE_CLOCK
        else:
            known, kind, basis = at, "estimated", CLOSE_RULE
        for name, sid, neutral in (("dividend", "dividends", (0.0,)), ("split", "splits", (0.0, 1.0))):
            if name not in cells or _blank(cells[name][i]):
                continue
            v = _number(cells[name][i], name, where)
            if v < 0:
                raise _bad(where, f"{name} {v:g} is below 0")
            if v not in neutral and at <= now and (end is None or session <= end):
                row = Row(sid, entity, session, known, kind, basis, v)
                actions.append((d, row))
                if sid == "splits":
                    splits.append((i, row))
                moved += session != d
        if session != d:
            dropped["not_session"] += 1
        elif at > now:
            dropped["unfinished"] += 1
        else:
            closes.setdefault(entity, []).append(Row("close", entity, d, known, kind, basis, close))
            early += known < at
            late += known > at
    hard_moves = _check_splits(splits, closes, table, sessions, trust_splits)

    coverage = []
    for name in wanted:
        rows = closes.get(name, [])
        days = [r.session for r in rows]
        note = None
        if name not in spans:
            note = f"not in the file, which holds {_quoted(held)}"
        elif not rows:
            note = f"no price on a session of the period; the file goes from {spans[name][0]} to {spans[name][1]}"
        coverage.append(
            CoverageRow(
                asked=name,
                found=bool(rows),
                entity=name if rows else None,
                origin="file",
                first=min(days, default=None),
                last=max(days, default=None),
                sessions=len(days),
                missing_sessions=sessions.missing(days),
                note=note,
            )
        )
    entities = [c.entity for c in coverage if c.entity is not None]
    rows = [r for e in entities for r in closes[e]]
    rows += merged_actions([(d, r) for d, r in actions if r.entity in closes], sessions)

    notes = []
    if "known_at" not in cells:
        notes.append("the file does not say when each price became known: each counts from that day's close")
    if "dividend" not in cells:
        notes.append(
            "dividends are not in the file: returns leave them out unless the prices are already adjusted"
        )
    if "split" not in cells:
        notes.append(
            "splits are not in the file: a split reads as a fall unless the prices are already adjusted"
        )
    if "dividend" in cells or "split" in cells:
        notes.append(
            "dividends and splits are applied to the closes as written, which must be as traded, not adjusted"
        )
    if hard_moves:
        notes.append(hard_moves)
    if dropped["not_session"]:
        notes.append(
            f"{plural(dropped['not_session'], 'price')} dropped: dated on days that are not {calendar} sessions "
            "(weekends, holidays)"
        )
    if moved:
        notes.append(f"{moved} dividend(s) or split(s) dated on such days, counted at the next session")
    if dropped["too_old"]:
        notes.append(
            f"{plural(dropped['too_old'], 'price')} dropped: before {first_session}, the first session known"
        )
    if dropped["unfinished"]:
        notes.append(f"{plural(dropped['unfinished'], 'price')} dropped: that session has not closed yet")
    if early:
        notes.append(f"{plural(early, 'price')} known before that session's close, as the file says")
    if late:
        notes.append(
            f"{plural(late, 'price')} known only after that day's close, as the file says: "
            f"{'it counts' if late == 1 else 'they count'} from then"
        )
    used = {(columns or {}).get(c, c).strip().casefold() for c in COLUMNS}
    unused = [h for h in table.header if h.casefold() not in used]
    if unused:
        notes.append(f"columns of the file not used: {_quoted(unused)}")
    return write_frozen(
        folder,
        rows_table(rows, sessions),
        calendar=calendar,
        currency=next(iter(currencies), currency),
        entities=entities,
        coverage=coverage,
        notes=notes,
    )
