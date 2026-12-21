"""The search ledger (``quant-lab/ledger/v1``): every run counted from its start, so a correction knows how
many variants were tried.

A ledger is a directory (``resolve_ledger``: the argument, then ``QUANT_LAB_LEDGER``, then
``~/.quant-lab/ledger/``, created on first write) holding:

- ``entries.jsonl``: one canonical JSON line per entry, append-only. A run writes a ``start`` entry before its
  first booking window and, at its end, a ``complete`` entry (with its stored series) or a ``fail`` entry. A
  run killed in between keeps its ``start`` alone: it counts as a run and as an independent variant, without
  series.
- ``series/<run_id>.parquet``: the completed run's attribution returns (on sessions) and its statistic series
  (on its own dates), column ``date``, ``attribution_return``, ``statistic``, NaN where the other has none.
- ``ledger.lock``: every read and write takes an exclusive lock on it (``fcntl.flock`` on POSIX,
  ``msvcrt.locking`` on Windows), waiting at most ``LOCK_TIMEOUT_S`` (``[ledger_locked]``).

Entries are hash-chained as the journal is: ``hash`` is the sha256 of the entry's canonical JSON without
``hash`` (sorted keys, no whitespace, UTF-8), ``prev_hash`` the previous entry's ``hash`` (the first entry's is
``ledger_genesis()``). Deleting the ledger cannot be prevented; editing an entry breaks the chain and
``check_ledger`` finds it. A write interrupted by a crash leaves a partial last line (no newline): readers
ignore it, ``check_ledger`` reports it (``ok`` false), and the next write removes it before appending (the
entry it carried never completed, so its run counts as killed). Entries carry no absolute path and no host
name.

Counts and trials of a run are computed on its **prefix** (``ledger_prefix``): the entries up to and including
its own completion entry, so they do not move when later runs are recorded.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import math
import os
import time
import uuid
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, model_validator

from quant_lab.errors import QuantLabError
from quant_lab.stats.multiple import effective_n
from quant_lab.stats.sharpe import sharpe_moments

__all__ = [
    "COMMON_DATES_MIN",
    "LEDGER_ENV",
    "LEDGER_SCHEMA",
    "LOCK_TIMEOUT_S",
    "NO_HYPOTHESIS_QUANTITY",
    "LedgerCheck",
    "LedgerEntry",
    "SearchCounts",
    "SearchLedger",
    "TrialSet",
    "check_ledger",
    "effective_trials",
    "entry_hash",
    "ledger_genesis",
    "ledger_prefix",
    "ledger_statistic",
    "resolve_ledger",
    "rho_bar_matrix",
    "search_counts",
]

LEDGER_SCHEMA = "quant-lab/ledger/v1"
LEDGER_ENV = "QUANT_LAB_LEDGER"
ENTRIES_FILE = "entries.jsonl"
LOCK_FILE = "ledger.lock"
SERIES_DIR = "series"

LOCK_TIMEOUT_S = 30.0
"""How long a write waits for the lock before ``[ledger_locked]`` [OURS]."""
LOCK_POLL_S = 0.01
"""The lock's retry interval [OURS]."""

COMMON_DATES_MIN = 252
"""The fewest common dates a pair of statistic series needs to enter the average correlation."""

NO_HYPOTHESIS_QUANTITY = "excess_return"
"""The registered quantity of a run without a hypothesis, for comparability [OURS; the spec's default series]."""

_WINDOWS = os.name == "nt"


# --- entries ------------------------------------------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class LedgerHypothesis(_Strict):
    quantity: str
    benchmark: dict[str, str] | None
    direction: str
    threshold: float


_START = ("sheet_id", "sheet_hash", "data_fingerprint", "model_code_version", "kind_of_run")
_COMPLETE = ("series_file", "series_sha256", "n", "frequency", "quantity")


class LedgerEntry(_Strict):
    """One ledger line. ``start``: the variant (sheet id and hash, family, hypothesis, currency), the data
    fingerprint, the model code version and ``kind_of_run`` (``run`` or ``dryrun``). ``complete``: the series
    file (relative to the ledger) and its sha256, the statistic's observation count ``n``, ``frequency``,
    ``quantity``, its non-annualised Sharpe, skewness, kurtosis (non-excess) and mean (``estimate``).
    ``fail``: ``error_code``."""

    schema_: Literal["quant-lab/ledger/v1"] = Field(default=LEDGER_SCHEMA, alias="schema")
    kind: Literal["start", "complete", "fail"]
    run_id: str
    at: AwareDatetime
    prev_hash: str
    hash: str = ""
    # start
    sheet_id: str | None = None
    sheet_hash: str | None = None
    family: str | None = None
    hypothesis: LedgerHypothesis | None = None
    currency: str | None = None
    data_fingerprint: str | None = None
    model_code_version: dict[str, str | None] | None = None
    kind_of_run: Literal["run", "dryrun"] | None = None
    # complete
    series_file: str | None = None
    series_sha256: str | None = None
    n: int | None = None
    frequency: str | None = None
    quantity: str | None = None
    sharpe: float | None = None
    skew: float | None = None
    kurt: float | None = None
    estimate: float | None = None
    # fail
    error_code: str | None = None

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, populate_by_name=True)

    @model_validator(mode="after")
    def _fields_of_kind(self) -> LedgerEntry:
        need = {"start": _START, "complete": _COMPLETE, "fail": ("error_code",)}[self.kind]
        missing = [f for f in need if getattr(self, f) is None]
        if missing:
            raise ValueError(f"a {self.kind} entry needs {', '.join(missing)}")
        for f in ("sharpe", "skew", "kurt", "estimate"):
            v = getattr(self, f)
            if v is not None and not math.isfinite(v):
                raise ValueError(f"{f} must be finite or null")
        return self

    def dump(self, *, with_hash: bool = True) -> dict:
        return json.loads(self.model_dump_json(by_alias=True, exclude=None if with_hash else {"hash"}))


def _dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha(text: str | bytes) -> str:
    return hashlib.sha256(text.encode("utf-8") if isinstance(text, str) else text).hexdigest()


def ledger_genesis() -> str:
    """The first entry's ``prev_hash``."""
    return _sha(f"{LEDGER_SCHEMA}|genesis")


def entry_hash(e: LedgerEntry) -> str:
    return _sha(_dumps(e.dump(with_hash=False)))


def _parse(line: str) -> LedgerEntry:
    d = json.loads(line)
    if isinstance(d, dict) and isinstance(d.get("at"), str):
        d["at"] = datetime.fromisoformat(d["at"])
    if isinstance(d, dict) and isinstance(d.get("hypothesis"), dict):
        d["hypothesis"] = LedgerHypothesis(**d["hypothesis"])
    return LedgerEntry(**d)


def _finite_or_none(x: float) -> float | None:
    x = float(x)
    return x if math.isfinite(x) else None


# --- paths and the lock -------------------------------------------------------------------------------------


def resolve_ledger(path: str | Path | None = None) -> Path:
    """The ledger directory: ``path``, then ``QUANT_LAB_LEDGER``, then ``~/.quant-lab/ledger/``. Nothing is
    created here; the first write creates it."""
    if path is not None:
        return Path(path).expanduser()
    env = os.environ.get(LEDGER_ENV)
    if env:
        return Path(env).expanduser()
    return Path.home() / ".quant-lab" / "ledger"


def _try_lock(fd: int) -> bool:
    if _WINDOWS:
        msvcrt = importlib.import_module("msvcrt")
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:  # BlockingIOError: another process holds it
        return False
    return True


def _unlock(fd: int) -> None:
    if _WINDOWS:
        msvcrt = importlib.import_module("msvcrt")
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    fcntl.flock(fd, fcntl.LOCK_UN)


@contextmanager
def _locked(root: Path, timeout: float | None = None) -> Iterator[None]:
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root / LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        limit = LOCK_TIMEOUT_S if timeout is None else timeout
        deadline = time.monotonic() + limit
        while not _try_lock(fd):
            if time.monotonic() >= deadline:
                raise QuantLabError(
                    "ledger_locked",
                    f"the search ledger stayed locked for {limit:g} s: another run is writing to it; retry, "
                    "or point this run at another ledger",
                )
            time.sleep(LOCK_POLL_S)
        try:
            yield
        finally:
            _unlock(fd)
    finally:
        os.close(fd)


# --- reading ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Lines:
    complete: list[str]  # the newline-terminated lines, without the newline
    partial: bytes  # an interrupted write's trailing bytes (no newline), or b""
    size_complete: int  # the byte length of the complete lines


def _read_lines(root: Path) -> _Lines:
    p = root / ENTRIES_FILE
    if not p.exists():
        return _Lines([], b"", 0)
    raw = p.read_bytes()
    cut = raw.rfind(b"\n") + 1
    text = raw[:cut].decode("utf-8")
    return _Lines(text.split("\n")[:-1] if text else [], raw[cut:], cut)


def _entries(root: Path) -> list[LedgerEntry]:
    out = []
    for i, line in enumerate(_read_lines(root).complete):
        try:
            out.append(_parse(line))
        except (ValueError, TypeError, ValidationError) as e:
            raise QuantLabError(
                "ledger_corrupt",
                f"ledger line {i + 1} is unreadable ({type(e).__name__}); run check_ledger on the ledger",
            ) from None
    return out


@dataclass(frozen=True)
class _ExcessSeries:
    quantity: str
    frequency: str
    dates: tuple
    values: np.ndarray
    benchmark: str | None = None


def ledger_statistic(res) -> Any:
    """The statistic series a run stores: ``res.statistic`` when the run carries one, else its per-session
    excess return (attribution return minus cash return), the series of a run without a hypothesis."""
    stat = getattr(res, "statistic", None)
    if stat is not None:
        return stat
    eq = res.equity
    if eq is None or not len(eq):
        return _ExcessSeries(NO_HYPOTHESIS_QUANTITY, "session", (), np.zeros(0))
    values = eq["attribution_return"].to_numpy(dtype=float) - eq["cash_return"].to_numpy(dtype=float)
    return _ExcessSeries(NO_HYPOTHESIS_QUANTITY, "session", tuple(eq["session"]), values)


# --- the ledger ---------------------------------------------------------------------------------------------


def _hypothesis(sheet) -> LedgerHypothesis | None:
    h = getattr(sheet, "hypothesis", None)
    if h is None:
        return None
    b = h.benchmark
    return LedgerHypothesis(
        quantity=h.quantity,
        benchmark=None if b is None else {"instrument": b.instrument, "entity": b.entity},
        direction=h.direction,
        threshold=float(h.threshold),
    )


def _currency(sheet) -> str:
    return ",".join(sorted({c.currency for c in sheet.instruments.values()}))


def _now() -> datetime:
    return datetime.now(UTC)


def _series_frame(returns: pd.Series, statistic) -> pd.DataFrame:
    """``date``, ``attribution_return``, ``statistic`` on the union of the two date sets."""
    dates = [d if isinstance(d, date) and not isinstance(d, datetime) else pd.Timestamp(d).date()
             for d in statistic.dates]  # fmt: skip
    values = np.asarray(statistic.values, dtype=float)
    if len(dates) != values.size:
        raise QuantLabError("ledger_bad_series", "the statistic series has as many dates as values")
    if len(set(dates)) != len(dates):
        raise QuantLabError("ledger_bad_series", "the statistic series repeats a date")
    st = pd.Series(values, index=pd.Index(dates, dtype=object), name="statistic")
    r = pd.Series(np.asarray(returns, dtype=float), index=pd.Index(
        [pd.Timestamp(d).date() for d in returns.index], dtype=object), name="attribution_return")  # fmt: skip
    if r.index.has_duplicates:
        raise QuantLabError("ledger_bad_series", "the attribution returns repeat a session")
    df = pd.concat([r, st], axis=1)
    df = df.loc[sorted(df.index)]
    df.index.name = "date"
    return df.reset_index()


class SearchLedger:
    """An append-only, locked, hash-chained search ledger in ``path`` (see the module docstring)."""

    def __init__(self, path: str | Path | None = None, *, lock_timeout: float | None = None) -> None:
        self.path = resolve_ledger(path)
        self.lock_timeout = lock_timeout

    def _append(self, payload: dict[str, Any], check=None) -> LedgerEntry:
        with _locked(self.path, self.lock_timeout):
            lines = _read_lines(self.path)
            p = self.path / ENTRIES_FILE
            if lines.partial:  # an interrupted write: its entry never completed
                with open(p, "r+b") as f:
                    f.truncate(lines.size_complete)
            prev = ledger_genesis()
            if lines.complete:
                try:
                    prev = _parse(lines.complete[-1]).hash
                except (ValueError, TypeError, ValidationError):
                    raise QuantLabError(
                        "ledger_corrupt",
                        "the ledger's last line is unreadable: run check_ledger on the ledger",
                    ) from None
            if check is not None:
                check(lines.complete)
            e = LedgerEntry(**payload, prev_hash=prev, at=_now())
            e = e.model_copy(update={"hash": entry_hash(e)})
            data = (_dumps(e.dump()) + "\n").encode("utf-8")
            fd = os.open(p, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                os.write(fd, data)
                os.fsync(fd)
            finally:
                os.close(fd)
            return e

    def start(
        self, sheet, *, data_fingerprint: str, model_code_version: dict, kind_of_run: str = "run"
    ) -> str:
        """Record a run's start; returns its run id."""
        from quant_lab.backtest.sheet import sheet_hash

        run_id = f"{_now():%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:16]}"
        self._append(
            {
                "kind": "start", "run_id": run_id, "sheet_id": sheet.id, "sheet_hash": sheet_hash(sheet),
                "family": sheet.family, "hypothesis": _hypothesis(sheet), "currency": _currency(sheet),
                "data_fingerprint": data_fingerprint,
                "model_code_version": {str(k): (None if v is None else str(v)) for k, v in model_code_version.items()},
                "kind_of_run": kind_of_run,
            }
        )  # fmt: skip
        return run_id

    def _open_run(self, run_id: str):
        needle = f'"run_id":{json.dumps(run_id)}'

        def check(lines: list[str]) -> None:  # a substring scan, then a parse of the run's own lines only
            kinds = [json.loads(x).get("kind") for x in lines if needle in x]
            if "start" not in kinds:
                raise QuantLabError("ledger_unknown_run", f"no start entry for run {run_id!r} in the ledger")
            if len(kinds) > 1:
                raise QuantLabError("ledger_run_closed", f"run {run_id!r} is already completed or failed")

        return check

    def complete(self, run_id: str, *, returns: pd.Series, statistic) -> LedgerEntry:
        """Store the run's attribution returns (indexed by session) and its statistic series (an object with
        ``quantity``, ``frequency``, ``dates`` and ``values``, as ``StatisticSeries``), then record the
        completion."""
        df = _series_frame(returns, statistic)
        rel = f"{SERIES_DIR}/{run_id}.parquet"
        target = self.path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".parquet.tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, target)
        digest = _sha(target.read_bytes())
        stat = df["statistic"].to_numpy(dtype=float)
        m = sharpe_moments(stat)
        finite = stat[np.isfinite(stat)]
        est = float(finite.mean()) if finite.size else math.nan
        return self._append(
            {
                "kind": "complete", "run_id": run_id, "series_file": rel, "series_sha256": digest,
                "n": int(finite.size), "frequency": str(statistic.frequency), "quantity": str(statistic.quantity),
                "sharpe": _finite_or_none(m.sr), "skew": _finite_or_none(m.skew), "kurt": _finite_or_none(m.kurt),
                "estimate": _finite_or_none(est),
            },
            check=self._open_run(run_id),
        )  # fmt: skip

    def fail(self, run_id: str, error_code: str) -> LedgerEntry:
        """Record that the run raised (``error_code``: the error's code, or its type name)."""
        return self._append(
            {"kind": "fail", "run_id": run_id, "error_code": str(error_code)}, check=self._open_run(run_id)
        )

    def entries(self) -> list[LedgerEntry]:
        """Every complete entry, in order (a partial last line is ignored; ``[ledger_corrupt]`` on an
        unreadable line before it). The chain is checked by ``check_ledger``, not here."""
        if not (self.path / ENTRIES_FILE).exists():
            return []
        with _locked(self.path, self.lock_timeout):
            return _entries(self.path)


# --- the check ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LedgerCheck:
    """``ok`` when the chain holds, every stored series matches its hash and no partial line is left;
    ``detail`` names the first problems."""

    ok: bool
    chain: bool
    series_hashes: bool
    n_entries: int
    first_at: datetime | None
    detail: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["first_at"] = None if self.first_at is None else self.first_at.isoformat()
        return d


def check_ledger(path: str | Path | None = None) -> LedgerCheck:
    """Check the ledger in ``path`` (resolved as ``resolve_ledger``): every line readable, each ``hash`` the
    sha256 of its entry, each ``prev_hash`` the previous one's (the genesis first), completions and failures
    after their run's start and at most one per run, and every completed run's series file present with its
    sha256."""
    root = resolve_ledger(path)
    if not (root / ENTRIES_FILE).exists():
        return LedgerCheck(True, True, True, 0, None, None)
    with _locked(root):
        lines = _read_lines(root)
        problems: list[str] = []
        chain, entries = True, []
        prev = ledger_genesis()
        for i, line in enumerate(lines.complete):
            try:
                e = _parse(line)
            except (ValueError, TypeError, ValidationError) as ex:
                chain = False
                problems.append(f"line {i + 1} unreadable ({type(ex).__name__})")
                prev = None
                continue
            if e.hash != entry_hash(e):
                chain = False
                problems.append(f"line {i + 1}: hash does not match its content")
            if prev is not None and e.prev_hash != prev:
                chain = False
                problems.append(f"line {i + 1}: prev_hash does not match the previous entry")
            prev = e.hash
            entries.append(e)
        started, closed = set(), set()
        for e in entries:
            if e.kind == "start":
                if e.run_id in started:
                    chain = False
                    problems.append(f"run {e.run_id}: two start entries")
                started.add(e.run_id)
            elif e.run_id not in started or e.run_id in closed:
                chain = False
                problems.append(f"run {e.run_id}: a {e.kind} entry without an open start")
            else:
                closed.add(e.run_id)
        series_ok = True
        for e in entries:
            if e.kind != "complete":
                continue
            f = root / e.series_file
            if not f.is_file():
                series_ok = False
                problems.append(f"run {e.run_id}: series file missing")
            elif _sha(f.read_bytes()) != e.series_sha256:
                series_ok = False
                problems.append(f"run {e.run_id}: series file does not match its sha256")
        if lines.partial:
            problems.append(
                f"a partial last line ({len(lines.partial)} bytes, an interrupted write): ignored by readers, "
                "removed by the next write"
            )
    ok = chain and series_ok and not lines.partial
    first = entries[0].at if entries else None
    return LedgerCheck(ok, chain, series_ok, len(entries), first, "; ".join(problems[:10]) or None)


# --- counts -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SearchCounts:
    """Runs (start entries) and variants (distinct sheet hashes) in the whole ledger and in the sheet's
    family (the whole ledger when the sheet names none, ``family`` None); ``killed_or_failed`` counts the
    family's runs without a completion; ``first_entry_at`` the ledger's first entry (both counts
    and the first date are printed)."""

    ledger_runs: int
    ledger_variants: int
    family: str | None
    family_runs: int
    family_variants: int
    killed_or_failed: int
    first_entry_at: datetime | None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["first_entry_at"] = None if self.first_entry_at is None else self.first_entry_at.isoformat()
        return d


def _family_starts(entries: Sequence[LedgerEntry], family: str | None) -> list[LedgerEntry]:
    return [e for e in entries if e.kind == "start" and (family is None or e.family == family)]


def search_counts(entries: Sequence[LedgerEntry], sheet) -> SearchCounts:
    """The counts of ``entries`` (pass a run's ``ledger_prefix`` to bind them to the run)."""
    starts = [e for e in entries if e.kind == "start"]
    done = {e.run_id for e in entries if e.kind == "complete"}
    family = getattr(sheet, "family", None)
    fam = _family_starts(entries, family)
    return SearchCounts(
        ledger_runs=len(starts),
        ledger_variants=len({e.sheet_hash for e in starts}),
        family=family,
        family_runs=len(fam),
        family_variants=len({e.sheet_hash for e in fam}),
        killed_or_failed=sum(1 for e in fam if e.run_id not in done),
        first_entry_at=entries[0].at if entries else None,
    )


def ledger_prefix(entries: Sequence[LedgerEntry], run_id: str) -> list[LedgerEntry]:
    """The entries up to and including ``run_id``'s completion entry (``[ledger_run_not_complete]`` when it
    has none). Its last entry's ``hash`` is the run's ``ledger_prefix_hash``."""
    for i, e in enumerate(entries):
        if e.kind == "complete" and e.run_id == run_id:
            return list(entries[: i + 1])
    raise QuantLabError("ledger_run_not_complete", f"run {run_id!r} has no completion entry in the ledger")


# --- effective trials ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TrialSet:
    """The trials behind a run's correction, on its ledger prefix and within its family.

    ``n`` distinct sheet hashes; ``n_comparable`` of them comparable to the run (same quantity, benchmark,
    currency and frequency, with a checked series), the run's own included; ``rho_bar`` the mean correlation
    of their statistic series over the ``pairs_used`` pairs with at least ``COMMON_DATES_MIN`` common dates
    (0 without such a pair), clipped to [0, 1] (``rho_clipped``); ``n_eff = effective_n(rho_bar, n_comparable)
    + (n - n_comparable)``; ``n_eff_unreliable`` when ``n_comparable`` exceeds the run's observation count;
    ``trial_sharpe_var`` the ddof = 1 variance of the ``trial_var_n`` comparable non-annualised statistic
    Sharpes (None below 2); ``not_comparable`` counts the other variants by reason (``quantity``,
    ``benchmark``, ``currency``, ``frequency``, ``no_series``, ``series_missing``, ``series_hash``)."""

    n: int
    n_comparable: int
    rho_bar: float
    pairs_used: int
    rho_clipped: bool
    n_eff: float
    n_eff_unreliable: bool
    trial_sharpe_var: float | None
    trial_var_n: int
    not_comparable: dict[str, int] = field(default_factory=dict)
    drives: str = "n_eff"

    def to_dict(self) -> dict:
        return asdict(self)


def rho_bar_matrix(frame: pd.DataFrame, min_common: int = COMMON_DATES_MIN) -> tuple[float, int, bool]:
    """``(rho_bar, pairs_used, clipped)`` of the columns of ``frame`` (dates x variants, NaN where absent):
    the mean pairwise-complete Pearson correlation over pairs with at least ``min_common`` common finite
    values, clipped to [0, 1]; 0 without such a pair. Computed with masked matrix products: common counts
    ``M'M``, pairwise sums ``X'M``, sums of squares ``(X^2)'M`` and cross products ``X'X``."""
    x = frame.to_numpy(dtype=float)
    if x.shape[1] < 2:
        return 0.0, 0, False
    mask = np.isfinite(x)
    m = mask.astype(float)
    cnt = m.sum(axis=0)
    centre = np.where(cnt > 0, np.nansum(np.where(mask, x, 0.0), axis=0) / np.maximum(cnt, 1), 0.0)
    x0 = np.where(mask, x - centre, 0.0)  # centred by column for precision; correlation is shift invariant
    n = m.T @ m
    s = x0.T @ m  # s[i, j] = sum of x_i over the dates i and j share
    ss = (x0 * x0).T @ m
    p = x0.T @ x0
    with np.errstate(invalid="ignore", divide="ignore"):
        mi = s / n
        mj = s.T / n
        cov = p / n - mi * mj
        vi = ss / n - mi * mi
        vj = ss.T / n - mj * mj
        r = cov / np.sqrt(vi * vj)
    iu = np.triu_indices(x.shape[1], k=1)
    sel = (n[iu] >= min_common) & np.isfinite(r[iu]) & (vi[iu] > 0) & (vj[iu] > 0)
    used = int(sel.sum())
    if used == 0:
        return 0.0, 0, False
    raw = float(np.clip(r[iu][sel], -1.0, 1.0).mean())
    clipped = raw < 0.0 or raw > 1.0
    return min(1.0, max(0.0, raw)), used, clipped


def _grid(cols: dict[str, tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """Dates x variants on the union date grid, NaN where a variant has no value."""
    if not cols:
        return pd.DataFrame()
    grid = np.unique(np.concatenate([d for d, _ in cols.values()]))
    x = np.full((grid.size, len(cols)), np.nan)
    for j, (d, v) in enumerate(cols.values()):
        x[np.searchsorted(grid, d), j] = v
    return pd.DataFrame(x, index=grid, columns=list(cols))


def _quantity(start: LedgerEntry, complete: LedgerEntry) -> str:
    return complete.quantity or (start.hypothesis.quantity if start.hypothesis else NO_HYPOTHESIS_QUANTITY)


def _benchmark(start: LedgerEntry):
    b = start.hypothesis.benchmark if start.hypothesis is not None else None
    return None if b is None else (b["instrument"], b["entity"])


def effective_trials(
    entries: Sequence[LedgerEntry], sheet, *, current_run_id: str, path: str | Path | None = None
) -> TrialSet:
    """The run's ``TrialSet`` (see the class) on ``ledger_prefix(entries, current_run_id)``, within the
    sheet's family; each variant is its latest completed run in the prefix, and a variant without one (killed
    or failed) counts as independent. ``path`` is the ledger holding the series files."""
    from quant_lab.backtest.sheet import sheet_hash

    root = resolve_ledger(path)
    prefix = ledger_prefix(entries, current_run_id)
    starts = {e.run_id: e for e in prefix if e.kind == "start"}
    completes = {e.run_id: e for e in prefix if e.kind == "complete"}
    cur_start = starts.get(current_run_id)
    if cur_start is None:
        raise QuantLabError("ledger_unknown_run", f"no start entry for run {current_run_id!r} in the ledger")
    if cur_start.sheet_hash != sheet_hash(sheet):
        raise QuantLabError(
            "ledger_sheet_mismatch", f"run {current_run_id!r} ran another sheet than the one given"
        )
    family = getattr(sheet, "family", None)
    order: list[str] = []
    latest: dict[str, LedgerEntry] = {}  # sheet hash -> its latest completion in the prefix
    fam_ids = set()
    for s in _family_starts(prefix, family):
        fam_ids.add(s.run_id)
        if s.sheet_hash not in order:
            order.append(s.sheet_hash)
    for e in prefix:
        if e.kind == "complete" and e.run_id in fam_ids:
            latest[starts[e.run_id].sheet_hash] = e
    cur_c = completes[current_run_id]
    latest[cur_start.sheet_hash] = cur_c
    key = (_quantity(cur_start, cur_c), _benchmark(cur_start), cur_start.currency, cur_c.frequency)
    reasons: dict[str, int] = {}
    comparable: list[LedgerEntry] = []
    cols: dict[str, pd.Series] = {}
    for h in order:
        c = latest.get(h)
        if c is None:
            reasons["no_series"] = reasons.get("no_series", 0) + 1
            continue
        s = starts[c.run_id]
        k = (_quantity(s, c), _benchmark(s), s.currency, c.frequency)
        why = next((name for name, a, b in zip(("quantity", "benchmark", "currency", "frequency"), k, key,
                                                strict=True) if a != b), None)  # fmt: skip
        raw = b""
        if why is None:
            f = root / c.series_file
            if not f.is_file():
                why = "series_missing"
            else:
                raw = f.read_bytes()
                if _sha(raw) != c.series_sha256:
                    why = "series_hash"
        if why is not None:
            reasons[why] = reasons.get(why, 0) + 1
            continue
        comparable.append(c)
        # read the bytes whose hash was checked
        df = pd.read_parquet(io.BytesIO(raw), columns=["date", "statistic"])
        cols[c.run_id] = (
            pd.to_datetime(df["date"]).to_numpy("datetime64[D]"),
            df["statistic"].to_numpy(float),
        )
    n, n_c = len(order), len(comparable)
    frame = _grid(cols)
    rho, pairs, clipped = rho_bar_matrix(frame) if n_c >= 2 else (0.0, 0, False)
    t_obs = int(cur_c.n)
    unreliable = n_c > t_obs
    if n_c == 0:  # the run's own series failed its check: every variant is independent
        n_eff = float(n)
    else:
        with warnings.catch_warnings():  # the flag carries the warning
            warnings.simplefilter("ignore")
            n_eff = effective_n(rho, n_c, T=max(t_obs, 1)) + (n - n_c)
    sharpes = [c.sharpe for c in comparable if c.sharpe is not None]
    var = float(np.var(sharpes, ddof=1)) if len(sharpes) >= 2 else None
    return TrialSet(n, n_c, rho, pairs, clipped, float(n_eff), unreliable, var, len(sharpes),
                    dict(sorted(reasons.items())))  # fmt: skip
