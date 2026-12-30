"""The search ledger (``quant-lab/ledger/v1``): every run counted from its start, so a correction knows how
many variants were tried.

A ledger is a directory (``resolve_ledger``: the argument, then ``QUANT_LAB_LEDGER``, then
``~/.quant-lab/ledger/``, created on first write) holding:

- ``entries.jsonl``: one canonical JSON line per entry, append-only. A run writes a ``start`` entry before its
  first booking window and, at its end, a ``complete`` entry (with its stored series) or a ``fail`` entry. A
  run killed in between keeps its ``start`` alone: it counts as a run and as an independent variant, without
  series.
- ``series/<run_id>.parquet``: the completed run's attribution returns (at the session closes) and its statistic series
  (on its own dates or instants), columns ``date`` (an ISO date, or an aware UTC ISO instant),
  ``attribution_return``, ``statistic``, NaN where the other has none.
- ``ledger.lock``: every read and write takes an exclusive lock on it (``fcntl.flock`` on POSIX,
  ``msvcrt.locking`` on Windows), waiting at most ``LOCK_TIMEOUT_S`` (``[ledger_locked]``). A lock call that
  fails for another reason than "held elsewhere" is ``[ledger_lock_unsupported]``: the ledger needs a
  filesystem with working locks. A directory that cannot be created or written is ``[ledger_unwritable]``.

Entries are hash-chained as the journal is: ``hash`` is the sha256 of the entry's canonical JSON without
``hash`` (sorted keys, no whitespace, UTF-8), ``prev_hash`` the previous entry's ``hash`` (the first entry's is
``ledger_genesis()``). Deleting the ledger cannot be prevented; editing an entry breaks the chain and
``check_ledger`` finds it; a full rewrite of the chain is found only against a hash kept elsewhere (a result's
``prefix_hash``, through ``check_ledger(expect_hash=)``). A write interrupted by a crash leaves a partial last
line (no newline): readers ignore it, ``check_ledger`` reports it (``ok`` false), and the next write moves it
aside to ``entries.partial-<instant>`` before appending (its run counts as killed). A final line without its
newline that is a whole entry continuing the chain is not a crash: the next write refuses it
(``[ledger_partial_line_valid]``). Entries carry no absolute path and no host name.

A **variant** is a distinct ``(variant hash, data fingerprint, model code, replay hash)`` (``variant_key``): the
same sheet on other data, with other model code, or replaying other predictions is another trial. An upgrade of
quant-lab makes one only when it changed what a shipped model computes (``SIGNAL_CHANGED_IN``), and an edit of a field
the variant hash leaves out (``sheet.VARIANT_HASH_EXCLUDED``: null draws, baselines, ...) is the same trial run again.
A start entry written before entries carried a variant
hash keys by its sheet hash. Optional fields absent from an entry (``variant_hash``) are left out of its
canonical JSON, so an older line re-hashes to its stored ``hash``. Counts and trials of a run are computed on
its **prefix** (``ledger_prefix``): the entries up to and including its own completion entry, so they do not
move when later runs are recorded, and within its **family** (``effective_family``): the sheet's ``family``,
else its id (``FAMILY_DEFAULT``; ``family: "*"`` the whole ledger), read at read time from each start entry's declared family and sheet id.
A result read later is set against the ledger as it stands by ``since_run`` (``SinceRun``: the runs and variants
recorded after the run, its corrected p then and now), from the run's start entry and recorded hashes alone.
"""

from __future__ import annotations

import errno
import functools
import hashlib
import importlib
import io
import json
import math
import os
import re
import struct
import time
import uuid
import warnings
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple

import numpy as np
import pandas as pd
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, model_validator

from quant_lab.errors import QuantLabError
from quant_lab.stats._common import json_safe
from quant_lab.stats.multiple import effective_n
from quant_lab.stats.sharpe import sharpe_moments

__all__ = [
    "COMMON_DATES_MIN",
    "FAMILY_DEFAULT",
    "INFERENCE_HASH_BLOCKS",
    "LEDGER_ENV",
    "LEDGER_ROUTES",
    "LEDGER_SCHEMA",
    "LOCK_TIMEOUT_S",
    "MERGE_MIN_DISTINCT",
    "MERGE_QUANTITIES",
    "NO_HYPOTHESIS_QUANTITY",
    "NULL_DRAWS_SCHEMA",
    "SINCE_LEGS",
    "SINCE_STATUSES",
    "LedgerCheck",
    "LedgerEntry",
    "RhoBar",
    "SearchCounts",
    "SearchLedger",
    "SinceRun",
    "TrialSet",
    "check_ledger",
    "effective_family",
    "effective_trials",
    "entry_hash",
    "family_variant_keys",
    "inference_hash",
    "is_home_ledger",
    "keyed_sheet",
    "ledger_chain_broken",
    "ledger_genesis",
    "ledger_prefix",
    "ledger_route",
    "ledger_statistic",
    "null_draws_asked",
    "null_draws_file",
    "null_draws_of_sheet",
    "read_null_draws",
    "rename_hash",
    "replay_hash",
    "resolve_ledger",
    "rho_bar_matrix",
    "same_seed_runs",
    "search_counts",
    "seed_twin_in_other_family",
    "seed_twin_runs",
    "seedless_hash",
    "since_run",
    "statistic_key",
    "useful_gain_changed",
    "variant_in_other_family",
    "variant_key",
    "write_null_draws",
]

LEDGER_SCHEMA = "quant-lab/ledger/v1"
LEDGER_ENV = "QUANT_LAB_LEDGER"
ENTRIES_FILE = "entries.jsonl"
PARTIAL_PREFIX = "entries.partial-"
LOCK_FILE = "ledger.lock"
SERIES_DIR = "series"
NULLS_DIR = "nulls"
NULL_DRAWS_SCHEMA = "quant-lab/ledger-null-draws/v1"

LOCK_TIMEOUT_S = 30.0
"""How long a write waits for the lock before ``[ledger_locked]`` [OURS]."""
LOCK_POLL_S = 0.01
"""The lock's retry interval [OURS]."""

COMMON_DATES_MIN: dict[str, int] = {"session": 252, "decision": 60}
"""The fewest common dates a pair of statistic series needs to enter the average correlation, by the series'
frequency: 252 sessions (spec), 60 decisions [OURS: about 5 years of monthly or 14 months of weekly decisions]. The
defaults of the sheet's ``evaluation.search`` (``common_dates_session``, ``common_dates_decision``), which a run
reads; a frequency with no minimum of its own takes the larger of the two [OURS: fewer pairs, a larger N_eff]."""

MERGE_MIN_DISTINCT = 2
"""The fewest distinct finite values a stored series needs to merge with an identical one [OURS: a constant
series, such as the zeros of a strategy that never trades, says nothing about the strategy behind it]."""

FAMILY_DEFAULT: Literal["id", "ledger"] = "id"
"""The family of a sheet that declares none: ``"id"``, its sheet id (a start entry without a family belongs to
its sheet id's family), or ``"ledger"``, the whole ledger [OURS]. Read at read time, so changing it re-reads
old ledgers consistently; the ledger-wide counts are printed beside the family's either way."""

NO_HYPOTHESIS_QUANTITY = "excess_return"
"""The registered quantity of a run without a hypothesis, for comparability [OURS: the default series]."""

_WINDOWS = os.name == "nt"
_HELD_ERRNOS = {errno.EAGAIN, errno.EACCES, getattr(errno, "EWOULDBLOCK", errno.EAGAIN)}
_HELD_ERRNOS_WINDOWS = _HELD_ERRNOS | {getattr(errno, "EDEADLK", 36), getattr(errno, "EDEADLOCK", 36)}


# --- entries ------------------------------------------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class LedgerHypothesis(_Strict):
    quantity: str
    benchmark: dict[str, str] | None
    direction: str
    threshold: float


_START = ("sheet_id", "sheet_hash", "data_fingerprint", "model_code_version", "kind_of_run", "prepared")
_COMPLETE = ("series_file", "series_sha256", "n", "frequency", "quantity")


class LedgerEntry(_Strict):
    """One ledger line. ``start``: the variant (sheet id, sheet hash, ``variant_hash`` and ``inference_hash``,
    which entries written before them lack, the declared family, hypothesis, currency), the data
    fingerprint, the model code version, ``kind_of_run`` (``run`` or ``dryrun``), and how the run was driven:
    ``replay_sha256`` (the hash of the replayed predictions, or null), ``stop_after`` or ``stop_at`` (a cut
    run), ``prepared`` (a prepared rerun) and the sheet's ``useful_gain`` (absent from entries written before
    it). ``complete``: the series file (exactly
    ``series/<run_id>.parquet``) and its sha256, the statistic's observation count ``n``, ``frequency``,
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
    variant_hash: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None
    inference_hash: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None
    seedless_hash: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None
    rename_hash: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None
    family: str | None = None
    hypothesis: LedgerHypothesis | None = None
    currency: str | None = None
    data_fingerprint: str | None = None
    model_code_version: dict[str, str | None] | None = None
    kind_of_run: Literal["run", "dryrun"] | None = None
    replay_sha256: str | None = None
    stop_after: int | None = None
    stop_at: AwareDatetime | None = None
    prepared: bool | None = None
    useful_gain: float | None = None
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
        for f in ("sharpe", "skew", "kurt", "estimate", "useful_gain"):
            v = getattr(self, f)
            if v is not None and not math.isfinite(v):
                raise ValueError(f"{f} must be finite or null")
        if self.kind == "complete" and self.series_file != series_file_of(self.run_id):
            raise ValueError(f"series_file must be {series_file_of(self.run_id)!r}")
        for f in _OMIT_WHEN_NONE:
            if self.kind != "start" and getattr(self, f) is not None:
                raise ValueError(f"{f} is written on start entries only")
        return self

    @property
    def cut(self) -> bool:
        """A start entry of a run cut short (``stop_after`` or ``stop_at``)."""
        return self.stop_after is not None or self.stop_at is not None

    def dump(self, *, with_hash: bool = True) -> dict:
        """The entry's canonical mapping; an absent optional field (``_OMIT_WHEN_NONE``) is left out, so an
        entry written before the field existed re-hashes to its stored ``hash``."""
        exclude = {f for f in _OMIT_WHEN_NONE if getattr(self, f) is None}
        if not with_hash:
            exclude.add("hash")
        return json.loads(self.model_dump_json(by_alias=True, exclude=exclude or None))


_OMIT_WHEN_NONE = ("variant_hash", "inference_hash", "seedless_hash", "rename_hash", "useful_gain")
"""Fields added to the entry after the ledger format was first written: dumped only when set."""


def series_file_of(run_id: str) -> str:
    return f"{SERIES_DIR}/{run_id}.parquet"


def _dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha(text: str | bytes) -> str:
    return hashlib.sha256(text.encode("utf-8") if isinstance(text, str) else text).hexdigest()


def ledger_genesis() -> str:
    """The first entry's ``prev_hash``."""
    return _sha(f"{LEDGER_SCHEMA}|genesis")


def entry_hash(e: LedgerEntry) -> str:
    return _sha(_dumps(e.dump(with_hash=False)))


def _parse(line: str | bytes) -> LedgerEntry:
    d = json.loads(line)
    if not isinstance(d, dict):
        raise TypeError("a ledger line is a JSON object")
    for k in ("at", "stop_at"):
        if isinstance(d.get(k), str):
            d[k] = datetime.fromisoformat(d[k])
    if isinstance(d.get("hypothesis"), dict):
        d["hypothesis"] = LedgerHypothesis(**d["hypothesis"])
    return LedgerEntry(**d)


def _finite_or_none(x: float) -> float | None:
    x = float(x)
    return x if math.isfinite(x) else None


SIGNAL_CHANGED_IN: tuple[str, ...] = ()
"""The releases of quant-lab (``"X.Y.Z"``) that changed what a model it ships computes on the same data [OURS]: a run
of an earlier release and one of a later release are two variants. The recorded source hash covers the model's own
module only, not the formulas, the measures and the graphs it calls. ``tests/contract/test_signal_sources.py`` fails
when one of those sources changes, until someone has decided whether the release goes here."""


def _signal_epoch(version: str | None) -> str | None:
    """How many of ``SIGNAL_CHANGED_IN`` a recorded quant-lab version holds. A checkout records no version: it is the
    releases' own while no release changed a signal, and apart from them after (one variant too many rather than one
    too few). A version that is not three numbers stands for itself."""
    if version is None:
        return None if SIGNAL_CHANGED_IN else "0"
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        return version
    release = tuple(map(int, version.split(".")))
    return str(sum(tuple(map(int, v.split("."))) <= release for v in SIGNAL_CHANGED_IN))


def _model_code(code: dict[str, str | None] | None) -> tuple[str, str | None]:
    """What of a recorded model code version makes another trial [OURS]: all of it for a plugin (its version also
    stands for the modules its model's own source leaves out); for a model quant-lab ships, its source and
    ``SIGNAL_CHANGED_IN``. So a mere upgrade of quant-lab, or the move from an installed package to a checkout, is not
    a try. A record without a source hash is kept whole."""
    own = code and (code.get("distribution") is None or code["distribution"] in _own_names())
    if not own or not re.fullmatch(r"[0-9a-f]{64}", code.get("source_sha256") or ""):
        return _dumps(code), None
    return code["source_sha256"], _signal_epoch(code.get("version"))


@functools.lru_cache(maxsize=1)
def _own_names() -> frozenset[str]:
    from quant_lab.study.runner import own_distribution

    return frozenset(own_distribution())


def variant_key(start: LedgerEntry) -> tuple:
    """What makes a start entry's run another trial: the variant hash (the sheet hash for an entry written
    before it), the data fingerprint, the model code (``_model_code``: an upgrade of quant-lab that
    changes no signal is not a trial) and the replay hash."""
    v = start.variant_hash if start.variant_hash is not None else start.sheet_hash
    return (v, start.data_fingerprint, _model_code(start.model_code_version), start.replay_sha256)


INFERENCE_HASH_BLOCKS = ("hypothesis", "evaluation", "seed")
"""The sheet fields whose variant leaves make the test a series is put to [OURS]: the hypothesis, every evaluation
field the variant hash keeps (so a change that could move the p, or the search parameters, is never
merge-neutral) and the seed, which draws every null (k seeds are k null p values)."""

MERGE_QUANTITIES = ("signal_link",)
"""The registered quantities whose identical series may merge [OURS]: a rank IC depends on the scores and the
returns only, so two constructions on one signal are one test of it; a strategy-return series also feeds the
null legs and the net leg through its construction, so identical return series stay separate trials."""


def inference_hash(sheet) -> str:
    """The identity of the test a run's series is put to: the sha256 of ``{"revision": VARIANT_REVISION,
    "fields": <the variant fields (``sheet.variant_fields``) under INFERENCE_HASH_BLOCKS>}``: the hypothesis
    (quantity, benchmark, direction, threshold), the evaluation fields in the variant hash (the predictive SE,
    the null kind, the net leg, the search parameters, ...) and the seed."""
    from quant_lab.backtest.sheet import VARIANT_REVISION, variant_fields

    fields = {k: v for k, v in variant_fields(sheet).items()
              if any(k == b or k.startswith(b + ".") for b in INFERENCE_HASH_BLOCKS)}  # fmt: skip
    return _sha(_dumps({"revision": VARIANT_REVISION, "fields": fields}))


NEUTRAL_FIELDS = ("id",)
"""The variant fields that a renamed sheet changes and that the rename and seed keys leave out: the sheet id (the
label and the family already leave the variant hash) [OURS: a new id on an identical sheet is a new name, not a new
idea]."""


def _neutral_hash(sheet, kind: str, drop: tuple[str, ...]) -> str:
    from quant_lab.backtest.sheet import VARIANT_REVISION, variant_fields

    fields = {k: v for k, v in variant_fields(sheet).items()
              if not any(k == d or k.startswith(d + ".") for d in drop)}  # fmt: skip
    return _sha(_dumps({"revision": VARIANT_REVISION, "key": kind, "fields": fields}))


def rename_hash(sheet) -> str:
    """The variant fields of ``sheet`` without ``NEUTRAL_FIELDS``: a sheet renamed (another id, another family)
    keeps it (recorded on start entries, read by ``variant_in_other_family``)."""
    return _neutral_hash(sheet, "rename", NEUTRAL_FIELDS)


def seedless_hash(sheet) -> str:
    """The variant fields of ``sheet`` without ``NEUTRAL_FIELDS`` and the seed: two variants that differ only by
    their seed or their id share it (recorded on start entries, read by ``seed_twin_in_other_family`` and the trial
    count's settings)."""
    return _neutral_hash(sheet, "seedless", NEUTRAL_FIELDS + ("seed",))


def _hashed_before(sheet):
    """``sheet`` as quant-lab 0.1.0 and 0.1.1 hashed it for the ledger: ``evaluation.nulls.time_shift.max_offsets`` at its
    default, whatever its value. None for a sheet that leaves it there: its hashes never changed."""
    from quant_lab.backtest.sheet import TimeShiftSpec

    ns, default = sheet.evaluation.nulls, TimeShiftSpec.model_fields["max_offsets"].default
    if ns.time_shift.max_offsets == default:
        return None
    shift = ns.time_shift.model_copy(update={"max_offsets": default})
    return _with_nulls(sheet, ns.model_copy(update={"time_shift": shift}))


def keyed_sheet(sheet, entries: Sequence[LedgerEntry]):
    """The sheet whose variant, inference, seedless and rename hashes a run of ``sheet`` takes in a ledger that holds
    ``entries``: ``sheet`` itself, or ``_hashed_before(sheet)`` when a release that left ``max_offsets`` out of these hashes
    already recorded this very sheet there, so that running it again after an upgrade is no new try. Recognised by the
    sheet hash, which always held the field, with or without a shuffle test. Another value is a new try."""
    from quant_lab.backtest.sheet import variant_hash

    before = _hashed_before(sheet)
    if before is None:
        return sheet
    left_out = variant_hash(before)
    known = {e.sheet_hash for e in entries if e.kind == "start" and e.variant_hash == left_out}
    return before if any(known & hashes for _, hashes in _with_or_without_draws(sheet)) else sheet


LEDGER_ROUTES = ("option", "environment", "home")


def ledger_route(path: str | Path | None = None) -> str:
    """How ``resolve_ledger(path)`` found its directory: ``option`` (``path``: ``RunOptions.ledger``, ``--ledger``),
    ``environment`` (``QUANT_LAB_LEDGER``) or ``home`` (``~/.quant-lab/ledger/``)."""
    if path is not None:
        return "option"
    return "environment" if os.environ.get(LEDGER_ENV) else "home"


def is_home_ledger(path: str | Path | None = None) -> bool:
    """The ledger ``path`` resolves to is the shared home ledger ``~/.quant-lab/ledger/``."""
    home = Path.home() / ".quant-lab" / "ledger"
    try:
        return resolve_ledger(path).resolve() == home.resolve()
    except OSError:
        return False


def variant_in_other_family(
    entries: Sequence[LedgerEntry], start: LedgerEntry
) -> tuple[str | None, int] | None:
    """The first other family (``None``: a ``family: "*"`` run) in ``entries`` holding a start entry with
    ``start``'s variant fields but its id (``rename_hash``; the variant hash for an entry written before it): an
    exact rename, with that family's variant count; ``None`` without one or for an entry without either hash."""
    return _twin(entries, start, "rename", same_variant=True)


def seed_twin_in_other_family(
    entries: Sequence[LedgerEntry], start: LedgerEntry
) -> tuple[str | None, int] | None:
    """The first other family holding a start entry that differs from ``start`` only by its seed (and maybe its
    id: the same ``seedless_hash``, another ``rename_hash``), with that family's variant count."""
    return _twin(entries, start, "seedless_hash", same_variant=False)


def _same_rename(a: LedgerEntry, b: LedgerEntry) -> bool:
    """The same variant fields but the id: both ``rename_hash`` set and equal, or both variant hashes set and equal (an
    entry written before ``rename_hash``)."""
    if a.rename_hash is not None and b.rename_hash is not None and a.rename_hash == b.rename_hash:
        return True
    return a.variant_hash is not None and a.variant_hash == b.variant_hash


def _twin(entries, start, field_name: str, *, same_variant: bool):
    if field_name == "rename":
        if start.rename_hash is None and start.variant_hash is None:
            return None
        match = lambda e: _same_rename(e, start)
    else:
        key = getattr(start, field_name)
        if key is None:
            return None
        match = lambda e: getattr(e, field_name) == key
    family = _start_family(start)
    for e in entries:
        if e.kind != "start" or not match(e) or _start_family(e) == family:
            continue
        if not same_variant and _same_rename(e, start):
            continue
        other = _start_family(e)
        return other, len({variant_key(x) for x in _family_starts(entries, other)})
    return None


def effective_family(sheet) -> str | None:
    """The family a sheet's counts and trials are taken in, ``None`` for the whole ledger: ``family: "*"``
    (``sheet.FAMILY_WHOLE_LEDGER``) is the whole ledger, any other declared ``family`` is itself; an undeclared
    one is the sheet id under ``FAMILY_DEFAULT = "id"``, the whole ledger under ``"ledger"``."""
    from quant_lab.backtest.sheet import FAMILY_WHOLE_LEDGER

    family = getattr(sheet, "family", None)
    if family == FAMILY_WHOLE_LEDGER:
        return None
    if family is not None:
        return family
    if FAMILY_DEFAULT == "id":
        return sheet.id
    if FAMILY_DEFAULT == "ledger":
        return None
    raise QuantLabError("bad_option", f"FAMILY_DEFAULT is {FAMILY_DEFAULT!r}: use 'id' or 'ledger'")


def _entry_family(start: LedgerEntry) -> str | None:
    """A start entry's family, read as ``effective_family`` reads a sheet's."""
    if start.family is not None:
        return start.family
    return start.sheet_id if FAMILY_DEFAULT == "id" else None


def replay_hash(replay: Mapping[int, Any] | None) -> str | None:
    """The sha256 of a replay map (decision index to a prediction, or None to predict), each prediction by
    its journal hash; None without a replay."""
    if replay is None:
        return None
    from quant_lab.backtest.journal import prediction_summary

    return _sha(_dumps({str(int(k)): None if p is None else prediction_summary(p).hash
                        for k, p in sorted(replay.items())}))  # fmt: skip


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


def _unsupported(e: OSError) -> QuantLabError:
    return QuantLabError(
        "ledger_lock_unsupported",
        f"the search ledger's lock failed ({errno.errorcode.get(e.errno, e.errno)}: {e.strerror or e}): the "
        "ledger needs a filesystem with working file locks; put it on a local disk",
    )


def _try_lock(fd: int) -> bool:
    """True when the lock is taken, False when another process holds it; ``[ledger_lock_unsupported]`` on any
    other failure."""
    if _WINDOWS:
        msvcrt = importlib.import_module("msvcrt")
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError as e:
            if e.errno in _HELD_ERRNOS_WINDOWS:
                return False
            raise _unsupported(e) from None
        return True
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    except OSError as e:
        if e.errno in _HELD_ERRNOS:
            return False
        raise _unsupported(e) from None
    return True


def _unlock(fd: int) -> None:
    if _WINDOWS:
        msvcrt = importlib.import_module("msvcrt")
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    fcntl.flock(fd, fcntl.LOCK_UN)


def _unwritable(e: OSError) -> QuantLabError:
    return QuantLabError(
        "ledger_unwritable",
        f"the search ledger's directory cannot be written ({errno.errorcode.get(e.errno, e.errno)}: "
        f"{e.strerror or e}): point {LEDGER_ENV}, RunOptions(ledger=) or --ledger PATH at a writable directory, "
        "or record nothing with RunOptions(ledger=False) or --ledger off",
    )


@contextmanager
def _ledger_io() -> Iterator[None]:
    """A filesystem error on the ledger's own files is ``[ledger_unwritable]``."""
    try:
        yield
    except OSError as e:
        raise _unwritable(e) from None


@contextmanager
def _locked(root: Path, timeout: float | None = None) -> Iterator[None]:
    with _ledger_io():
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


def _fsync_dir(d: Path) -> None:
    if _WINDOWS:
        return
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


# --- the null draws of a run (pooled over seed twins) ---------------------------------------------------------


def null_draws_file(run_id: str) -> str:
    """Where a recorded run keeps its null draws in the ledger: ``nulls/<run_id>.json``."""
    return f"{NULLS_DIR}/{run_id}.json"


SEEDED_NULL_KINDS = ("relabel", "random_text")
"""The shuffle tests whose draws a seed draws; a run's draw file records how many it asked of each."""

LAST_VERSION_WITHOUT_COUNT = "0.1.1"
"""The last release of quant-lab whose runs may leave no draw file: later ones write it for every recorded run."""


def write_null_draws(
    path: str | Path | None, run_id: str, legs: Mapping[str, Mapping[str, Any]], asked: Mapping[str, int]
) -> None:
    """Write the null draws of the recorded run ``run_id`` (``legs``: kind -> ``{tail, observed, observed_net,
    compared, net}``, the draws' statistics as the p reads them, NaN as null; ``asked``: kind -> the draws the
    run asks for, 0 for none) to ``null_draws_file`` in the ledger,
    atomically, so a later seed twin pools them and a later run of the same seed cannot stand on fewer
    (``read_null_draws``). Every recorded run writes it, without legs until its shuffle tests are done. Not chained:
    a missing file makes a twin's
    pooled p unavailable, but an edited one can change it (the ledger's tamper evidence covers the entries and the
    series files, not these)."""
    root = resolve_ledger(path)
    target = root / null_draws_file(run_id)
    body = {
        "schema": NULL_DRAWS_SCHEMA,
        "run_id": run_id,
        "asked": dict(asked),
        "legs": json_safe(dict(legs)),
    }
    with _ledger_io():
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")  # one per writer
        tmp.write_text(_dumps(body), encoding="utf-8")
        os.replace(tmp, target)


def _setting_runs(
    entries: Sequence[LedgerEntry], current_run_id: str
) -> tuple[LedgerEntry | None, list[tuple[LedgerEntry, LedgerEntry, bool]]]:
    """The completion of ``current_run_id`` and, in ledger order, the ``(start, completion, same_seed)`` of each earlier
    completed, uncut run of its prefix put to its settings, seed aside (``_setting_of``)."""
    prefix = ledger_prefix(entries, current_run_id)
    starts = {e.run_id: e for e in prefix if e.kind == "start"}
    cur_s = starts.get(current_run_id)
    cur_c = next((e for e in prefix if e.kind == "complete" and e.run_id == current_run_id), None)
    if cur_s is None or cur_c is None:
        return None, []
    want = (cur_c.quantity, _benchmark(cur_s), cur_s.currency, cur_c.frequency)
    out = []
    for c in prefix:
        s = starts.get(c.run_id)
        if c.kind != "complete" or c.run_id == current_run_id or s is None or s.cut:
            continue
        if (c.quantity, _benchmark(s), s.currency, c.frequency) != want or _setting_of(s) != _setting_of(
            cur_s
        ):
            continue
        out.append((s, c, _seed_key(s) == _seed_key(cur_s)))
    return cur_c, out


def _seed_key(e: LedgerEntry) -> str:
    return e.inference_hash or e.rename_hash or e.run_id


def seed_twin_runs(
    entries: Sequence[LedgerEntry], current_run_id: str, path: str | Path | None = None
) -> list[tuple[str, bool, str]]:
    """The seed twins of the run ``current_run_id`` on its ledger prefix, whatever their family, sheet id or kind of
    run (a dry run's real run included), in ledger order: ``(run_id, series_ok, seed_key)`` for each earlier
    completed, uncut run whose start records the run's settings without the seed (``_setting_of``) and whose
    comparable series file (``statistic_key``) is the run's, and whose seed is not the run's own
    (``same_seed_runs``). ``seed_key`` names
    its seed from the chained start entry (``inference_hash``: under the same settings, two starts differ in it by
    their seed only; ``rename_hash``, then the run id, for an entry without it), so twins of one seed are one group.
    ``series_ok`` is false for a start that records the run's ``seedless_hash`` but whose series file is missing or
    does not match its sha256, or for every such start when the run's own series cannot be read: it cannot be told
    apart from a twin, so its draws count as missing."""
    root = resolve_ledger(path)
    cur_c, runs = _setting_runs(entries, current_run_id)
    twins = [(s, c) for s, c, same_seed in runs if not same_seed]
    if cur_c is None or not twins:
        return []

    def key_of(c: LedgerEntry) -> str | None:
        f = root / c.series_file
        if not f.is_file():
            return None
        raw = f.read_bytes()
        if _sha(raw) != c.series_sha256:
            return None
        df = pd.read_parquet(io.BytesIO(raw), columns=["date", "statistic"])
        return statistic_key(df["date"].to_numpy(dtype=object), df["statistic"].to_numpy(dtype=float))

    own = key_of(cur_c)
    out: list[tuple[str, bool, str]] = []
    for s, c in twins:
        k = None if own is None else key_of(c)
        if own is not None and k == own:
            out.append((c.run_id, True, _seed_key(s)))
        elif k is None and s.seedless_hash is not None:  # equal to the run's: ``_setting_of``
            out.append((c.run_id, False, _seed_key(s)))
    return out


def same_seed_runs(entries: Sequence[LedgerEntry], current_run_id: str) -> list[str]:
    """The run ids of the earlier completed, uncut runs of the run ``current_run_id``'s own seed and settings on its
    ledger prefix, whatever their family, sheet id, kind of run or data, in ledger order: what bears on how many
    draws its shuffle test stands on. Their statistic series is not read: a change of the data, however small, does
    not make a smaller number of draws a first look."""
    return [s.run_id for s, _, same_seed in _setting_runs(entries, current_run_id)[1] if same_seed]


def null_draws_of_sheet(sheet, kind: str) -> int:
    """The draws ``sheet`` asks of its ``kind`` shuffle test (``SEEDED_NULL_KINDS``), 0 when it runs none."""
    ns = sheet.evaluation.nulls
    if ns.draws is None:
        return 0
    n = ns.random_text_draws if kind == "random_text" and ns.random_text_draws is not None else ns.draws
    return int(n)


def null_draws_asked(
    path: str | Path | None, start: LedgerEntry, sheet, kind: str
) -> tuple[int | None, Literal["known", "unknown", "older"]]:
    """How many draws the run of ``start`` asked of its ``kind`` shuffle test, 0 for none, and how it is known:
    ``known``; ``unknown``, its draw file was removed or damaged and nothing else tells; ``older``, it has no draw file
    and its entry does not show that its version writes one for every run (``LAST_VERSION_WITHOUT_COUNT``), so none
    may ever have been there. Read from the draw file (its ``asked``, else the draws of the leg that an older version
    stored), then from the entry's sheet hash, against ``sheet`` as it is and ``sheet`` without a shuffle test (under
    the current and the earlier hash revisions)."""
    body = _null_draws_body(path, start.run_id)
    if body is not None:
        asked = body.get("asked")
        n = asked.get(kind) if isinstance(asked, dict) else None
        if isinstance(n, int) and not isinstance(n, bool) and n >= 0:
            return n, "known"
        leg = body["legs"].get(kind)
        n = leg.get("draws") if isinstance(leg, dict) else None
        if isinstance(n, int) and not isinstance(n, bool) and n > 0:
            return n, "known"
    n = _asked_by_hash(start, sheet, kind)
    if n is not None:
        return n, "known"
    gone = not (resolve_ledger(path) / null_draws_file(start.run_id)).exists()
    return None, "older" if gone and not _always_writes_draws(start) else "unknown"


def _always_writes_draws(start: LedgerEntry) -> bool:
    """The entry names a release after ``LAST_VERSION_WITHOUT_COUNT``. An entry records quant-lab's version with a
    model it ships and as an installed package; one of a plugin's model or of a checkout names none."""
    code = start.model_code_version or {}
    version = code.get("version") or ""
    if code.get("distribution") not in _own_names() or not re.fullmatch(r"\d+\.\d+\.\d+", version):
        return False
    release, last = (tuple(map(int, v.split("."))) for v in (version, LAST_VERSION_WITHOUT_COUNT))
    return release > last


def _asked_by_hash(start: LedgerEntry, sheet, kind: str) -> int | None:
    return next((null_draws_of_sheet(s, kind) for s, hashes in _with_or_without_draws(sheet) if start.sheet_hash in hashes),
                None)  # fmt: skip


def _with_nulls(sheet, nulls):
    return sheet.model_copy(update={"evaluation": sheet.evaluation.model_copy(update={"nulls": nulls})})


def _with_or_without_draws(sheet) -> Iterator[tuple[Any, set[str | None]]]:
    """``sheet`` as it is, then without a shuffle test, each with its sheet hashes (the current and the earlier
    revisions)."""
    from quant_lab.backtest.sheet import EARLIER_SHEET_REVISIONS, earlier_sheet_hash, sheet_hash

    ns = sheet.evaluation.nulls
    for nulls in (ns, ns.model_copy(update={"draws": None}),
                  ns.model_copy(update={"draws": None, "random_text_draws": None})):  # fmt: skip
        other = _with_nulls(sheet, nulls)
        yield other, {sheet_hash(other), *(earlier_sheet_hash(other, r) for r in EARLIER_SHEET_REVISIONS)}


def _null_draws_body(path: str | Path | None, run_id: str) -> dict[str, Any] | None:
    f = resolve_ledger(path) / null_draws_file(run_id)
    try:
        body = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(body, dict) or body.get("schema") != NULL_DRAWS_SCHEMA or body.get("run_id") != run_id:
        return None
    return body if isinstance(body.get("legs"), dict) else None


def read_null_draws(path: str | Path | None, run_id: str) -> dict[str, Any] | None:
    """The legs ``write_null_draws`` stored for ``run_id``, or None when the file is missing, unreadable or not of
    ``NULL_DRAWS_SCHEMA`` for that run."""
    body = _null_draws_body(path, run_id)
    return None if body is None else body["legs"]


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


def _parse_all(lines: Sequence[str]) -> list[LedgerEntry]:
    out = []
    for i, line in enumerate(lines):
        try:
            out.append(_parse(line))
        except (ValueError, TypeError, ValidationError) as e:
            raise QuantLabError(
                "ledger_corrupt",
                f"ledger line {i + 1} is unreadable ({type(e).__name__}); run check_ledger on the ledger",
            ) from None
    return out


def _continues(partial: bytes, last: LedgerEntry | None) -> bool:
    """Whether trailing bytes without a newline are a whole entry continuing the chain."""
    try:
        e = _parse(partial)
    except (ValueError, TypeError, ValidationError, UnicodeDecodeError):
        return False
    prev = last.hash if last is not None else ledger_genesis()
    return e.hash == entry_hash(e) and e.prev_hash == prev


@dataclass(frozen=True)
class _ExcessSeries:
    quantity: str
    frequency: str
    dates: tuple
    values: np.ndarray
    benchmark: str | None = None


def ledger_statistic(res) -> Any:
    """The statistic series a run stores: ``res.statistic`` (the registered statistic series of a complete run,
    ``inference.statistic_series``) when the run carries one; else, for a run without one (cut by
    ``stop_after`` or ``stop_at``, or run with ``statistic=False``), its per-session excess return (attribution
    return minus cash return), dated at the session closes as ``statistic_series`` dates it, up to the
    bankruptcy session under ``on_bankrupt: stop``."""
    stat = getattr(res, "statistic", None)
    if stat is not None:
        return stat
    eq = res.equity
    if eq is None or not len(eq):
        return _ExcessSeries(NO_HYPOTHESIS_QUANTITY, "session", (), np.zeros(0))
    bk = getattr(res, "bankruptcy", None)
    if bk is not None and bk.mode == "stop":  # cut at the bankruptcy session, as statistic_series cuts
        eq = eq.iloc[: bk.row + 1]
    values = eq["attribution_return"].to_numpy(dtype=float) - eq["cash_return"].to_numpy(dtype=float)
    cal = res.result_inputs.get("calendar")
    dates = tuple(cal.close_utc(s) for s in eq["session"]) if cal is not None else tuple(eq["session"])
    return _ExcessSeries(NO_HYPOTHESIS_QUANTITY, "session", dates, values)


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


def _key(d: Any) -> str:
    """A series key: a date as its ISO date, an aware instant as its UTC ISO instant; a naive instant is
    refused unless at midnight (then its date)."""
    if isinstance(d, pd.Timestamp):
        d = d.to_pydatetime()
    elif isinstance(d, np.datetime64):
        d = pd.Timestamp(d).to_pydatetime()
    if isinstance(d, datetime):
        if d.tzinfo is None:
            if d.time() != datetime.min.time():
                raise QuantLabError(
                    "ledger_bad_series", f"a naive instant {d.isoformat()} in a series: give aware instants"
                )
            return d.date().isoformat()
        return d.astimezone(UTC).isoformat()
    if isinstance(d, date):
        return d.isoformat()
    raise QuantLabError(
        "ledger_bad_series", f"a series key of type {type(d).__name__}: give dates or instants"
    )


def _series_frame(returns: pd.Series, statistic) -> pd.DataFrame:
    """``date``, ``attribution_return``, ``statistic`` on the union of the two key sets."""
    keys = [_key(d) for d in statistic.dates]
    values = np.asarray(statistic.values, dtype=float)
    if len(keys) != values.size:
        raise QuantLabError("ledger_bad_series", "the statistic series has as many dates as values")
    if len(set(keys)) != len(keys):
        raise QuantLabError("ledger_bad_series", "the statistic series repeats a date")
    st = pd.Series(values, index=pd.Index(keys, dtype=object), name="statistic")
    r = pd.Series(np.asarray(returns, dtype=float), index=pd.Index([_key(d) for d in returns.index], dtype=object),
                  name="attribution_return")  # fmt: skip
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
        with _locked(self.path, self.lock_timeout), _ledger_io():
            lines = _read_lines(self.path)
            p = self.path / ENTRIES_FILE
            last = None
            if lines.complete:
                try:
                    last = _parse(lines.complete[-1])
                except (ValueError, TypeError, ValidationError):
                    raise QuantLabError(
                        "ledger_corrupt",
                        "the ledger's last line is unreadable: run check_ledger on the ledger",
                    ) from None
            if lines.partial:
                if _continues(lines.partial, last):
                    raise QuantLabError(
                        "ledger_partial_line_valid",
                        "the ledger's last line is a whole entry without its newline, not an interrupted "
                        "write: it is not removed; run check_ledger and restore the newline",
                    )
                aside = self.path / f"{PARTIAL_PREFIX}{_now():%Y%m%dT%H%M%S%f}-{uuid.uuid4().hex[:8]}"
                with open(aside, "wb") as f:  # kept, not dropped: the evidence of the interrupted write
                    f.write(lines.partial)
                    f.flush()
                    os.fsync(f.fileno())
                with open(p, "r+b") as f:
                    f.truncate(lines.size_complete)
                    os.fsync(f.fileno())
            if check is not None:
                check(lines.complete)
            e = LedgerEntry(
                **payload, prev_hash=last.hash if last is not None else ledger_genesis(), at=_now()
            )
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
        self,
        sheet,
        *,
        data_fingerprint: str,
        model_code_version: dict,
        kind_of_run: str = "run",
        replay_sha256: str | None = None,
        stop_after: int | None = None,
        stop_at: datetime | None = None,
        prepared: bool = False,
    ) -> str:
        """Record a run's start; returns its run id. The draws it asks of its shuffle tests are written first
        (``write_null_draws``, 0 for none), so a later run of its seed can tell a run without a shuffle test, or one stopped
        during it, from a file removed since."""
        from quant_lab.backtest.sheet import sheet_hash, variant_hash

        keyed = sheet if _hashed_before(sheet) is None else keyed_sheet(sheet, self.entries())
        run_id = f"{_now():%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:16]}"
        write_null_draws(self.path, run_id, {}, {k: null_draws_of_sheet(sheet, k) for k in SEEDED_NULL_KINDS})
        try:
            self._append(
                {
                    "kind": "start", "run_id": run_id, "sheet_id": sheet.id, "sheet_hash": sheet_hash(sheet),
                    "variant_hash": variant_hash(keyed), "inference_hash": inference_hash(keyed),
                    "seedless_hash": seedless_hash(keyed), "rename_hash": rename_hash(keyed),
                    "family": sheet.family, "hypothesis": _hypothesis(sheet), "currency": _currency(sheet),
                    "data_fingerprint": data_fingerprint,
                    "model_code_version": {str(k): (None if v is None else str(v)) for k, v in model_code_version.items()},
                    "kind_of_run": kind_of_run, "replay_sha256": replay_sha256,
                    "stop_after": None if stop_after is None else int(stop_after),
                    "stop_at": None if stop_at is None else stop_at.astimezone(UTC), "prepared": bool(prepared),
                    "useful_gain": float(sheet.evaluation.useful_gain),
                }
            )  # fmt: skip
        except BaseException:  # no entry: no run to keep a count for
            (self.path / null_draws_file(run_id)).unlink(missing_ok=True)
            raise
        return run_id

    def _open_run(self, run_id: str):
        needle = json.dumps(run_id)

        def check(lines: list[str]) -> None:  # a substring filter, then the parsed field decides
            kinds = []
            for x in lines:
                if needle in x:
                    d = json.loads(x)
                    if d.get("run_id") == run_id:
                        kinds.append(d.get("kind"))
            if "start" not in kinds:
                raise QuantLabError("ledger_unknown_run", f"no start entry for run {run_id!r} in the ledger")
            if len(kinds) > 1:
                raise QuantLabError("ledger_run_closed", f"run {run_id!r} is already completed or failed")

        return check

    def complete(self, run_id: str, *, returns: pd.Series, statistic) -> LedgerEntry:
        """Store the run's attribution returns (indexed by session) and its statistic series (an object with
        ``quantity``, ``frequency``, ``dates`` and ``values``, as ``StatisticSeries``; dates or aware
        instants), then record the completion. The series file and its directory are synced first."""
        df = _series_frame(returns, statistic)
        rel = series_file_of(run_id)
        target = self.path / rel
        with _ledger_io():
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".parquet.tmp")
            df.to_parquet(tmp, index=False)
            with open(tmp, "rb+") as f:
                os.fsync(f.fileno())
            os.replace(tmp, target)
            _fsync_dir(target.parent)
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
        unreadable line before it). The chain is checked by ``check_ledger`` and ``effective_trials``."""
        if not (self.path / ENTRIES_FILE).exists():
            return []
        with _locked(self.path, self.lock_timeout):
            lines = _read_lines(self.path).complete
        return _parse_all(lines)


# --- the check ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LedgerCheck:
    """``ok`` when the chain holds, every stored series matches its hash, no series file is orphaned, no
    partial line is left and, when asked, the expected hash is in the chain (``expect_found``); ``detail``
    names the first problems."""

    ok: bool
    chain: bool
    series_hashes: bool
    n_entries: int
    first_at: datetime | None
    detail: str | None = None
    orphan_series: int = 0
    expect_found: bool | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["first_at"] = None if self.first_at is None else self.first_at.isoformat()
        return d


def _chain_problems(entries: Sequence[LedgerEntry]) -> list[str]:
    out, prev = [], ledger_genesis()
    for i, e in enumerate(entries):
        if e.hash != entry_hash(e):
            out.append(f"line {i + 1}: hash does not match its content")
        if prev is not None and e.prev_hash != prev:
            out.append(f"line {i + 1}: prev_hash does not match the previous entry")
        prev = e.hash
    return out


def ledger_chain_broken(entries: Sequence[LedgerEntry]) -> bool:
    """Whether an entry was edited, removed or moved: the counts of such a ledger mean nothing, and a run refuses it."""
    return bool(_chain_problems(entries))


def orphan_series(root: Path, entries: list[LedgerEntry]) -> list[str]:
    """The series files under ``root`` that no entry of ``entries`` accounts for (``series/<run_id>.parquet``
    whose run has no completion and no open start), sorted: the trace of entries removed, a cut tail included,
    which the chain alone cannot show."""
    started = {e.run_id for e in entries if e.kind == "start"}
    closed = {e.run_id for e in entries if e.kind != "start"}
    named = {e.series_file for e in entries if e.kind == "complete"}
    open_runs = started - closed
    sdir = Path(root) / SERIES_DIR
    if not sdir.is_dir():
        return []
    return [f"{SERIES_DIR}/{f.name}" for f in sorted(sdir.glob("*.parquet"))
            if f"{SERIES_DIR}/{f.name}" not in named and f.stem not in open_runs]  # fmt: skip


def check_ledger(path: str | Path | None = None, *, expect_hash: str | None = None) -> LedgerCheck:
    """Check the ledger in ``path`` (resolved as ``resolve_ledger``): every line readable, each ``hash`` the
    sha256 of its entry, each ``prev_hash`` the previous one's (the genesis first), completions and failures
    after their run's start and at most one per run, every completed run's series file present with its
    sha256, and no series file that no entry accounts for (``orphan_series``: a file whose run has no
    completion and no open start, the trace of removed entries). ``expect_hash`` (a result's
    ``prefix_hash``) must be an entry's hash: a full rewrite of the chain is found only this way. The lines
    are read under the lock; the series files are hashed after it is released."""
    root = resolve_ledger(path)
    if not (root / ENTRIES_FILE).exists():
        found = None if expect_hash is None else False
        return LedgerCheck(found is not False, True, True, 0, None, None, 0, found)
    with _locked(root):
        lines = _read_lines(root)
    problems: list[str] = []
    chain, entries = True, []
    prev: str | None = ledger_genesis()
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
    named = set()
    for e in entries:
        if e.kind != "complete":
            continue
        named.add(e.series_file)
        f = root / e.series_file
        if not f.is_file():
            series_ok = False
            problems.append(f"run {e.run_id}: series file missing")
        elif _sha(f.read_bytes()) != e.series_sha256:
            series_ok = False
            problems.append(f"run {e.run_id}: series file does not match its sha256")
    found_orphans = orphan_series(root, entries)
    orphans = len(found_orphans)
    for rel in found_orphans[:3]:
        problems.append(f"orphan series {rel}: no entry completes it (entries removed?)")
    if lines.partial:
        last = entries[-1] if entries else None
        what = ("a whole entry without its newline (not an interrupted write; the next write refuses it)"
                if _continues(lines.partial, last)
                else "an interrupted write: ignored by readers, moved aside by the next write")  # fmt: skip
        problems.append(f"a partial last line ({len(lines.partial)} bytes): {what}")
    aside = sorted(x.name for x in root.glob(f"{PARTIAL_PREFIX}*"))
    if aside:
        problems.append(f"{len(aside)} interrupted write(s) kept aside ({aside[0]}...)")
    found = None if expect_hash is None else any(e.hash == expect_hash for e in entries)
    ok = chain and series_ok and not lines.partial and orphans == 0 and found is not False
    if found is False:
        problems.append("the expected hash is not in the chain (the ledger was rewritten or is another one)")
    first = entries[0].at if entries else None
    return LedgerCheck(
        ok, chain, series_ok, len(entries), first, "; ".join(problems[:10]) or None, orphans, found
    )


# --- counts -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SearchCounts:
    """Runs (start entries) and variants (distinct ``variant_key``) in the whole ledger and in the sheet's
    family (``effective_family``: its ``family``, else its id, ``None`` for the whole ledger);
    ``killed_or_failed`` counts the family's runs without a completion, runs still in flight when the entries
    were read included;
    ``first_entry_at`` the ledger's first entry (both counts and the first date are printed)."""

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
    return [e for e in entries if e.kind == "start" and (family is None or _entry_family(e) == family)]


def family_variant_keys(entries: Sequence[LedgerEntry], family: str | None) -> set[tuple]:
    """The distinct ``variant_key`` of a family's runs (``None``: the whole ledger), as ``search_counts`` counts
    them: a run about to start is a new try when its own key is not among them."""
    return {variant_key(e) for e in _family_starts(entries, family)}


def search_counts(entries: Sequence[LedgerEntry], sheet) -> SearchCounts:
    """The counts of ``entries`` (pass a run's ``ledger_prefix`` to bind them to the run)."""
    starts = [e for e in entries if e.kind == "start"]
    done = {e.run_id for e in entries if e.kind == "complete"}
    family = effective_family(sheet)
    fam = _family_starts(entries, family)
    return SearchCounts(
        ledger_runs=len(starts),
        ledger_variants=len({variant_key(e) for e in starts}),
        family=family,
        family_runs=len(fam),
        family_variants=len({variant_key(e) for e in fam}),
        killed_or_failed=sum(1 for e in fam if e.run_id not in done),
        first_entry_at=entries[0].at if entries else None,
    )


def useful_gain_changed(prefix: Sequence[LedgerEntry], start: LedgerEntry) -> tuple[float, ...]:
    """The useful gains the family's earlier starts in ``prefix`` recorded that differ from ``start``'s, distinct
    and in increasing order. A start without the field (written before it) ran at the default
    ``sheet.USEFUL_GAIN_DEFAULT``, and counts as such on either side, so lowering the useful gain after older runs
    is disclosed. A useful gain moved within a family is disclosed: it moves what counts as no useful gain."""
    own = _recorded_useful_gain(start)
    family = _entry_family(start)
    seen = {_recorded_useful_gain(e) for e in prefix
            if e.kind == "start" and e.run_id != start.run_id and _entry_family(e) == family}  # fmt: skip
    return tuple(sorted(v for v in seen if v != own))


def _recorded_useful_gain(start: LedgerEntry) -> float:
    """The useful gain a start entry ran at: its ``useful_gain``, or the default ``sheet.USEFUL_GAIN_DEFAULT`` for an
    entry written before the field."""
    from quant_lab.backtest.sheet import USEFUL_GAIN_DEFAULT

    return USEFUL_GAIN_DEFAULT if start.useful_gain is None else float(start.useful_gain)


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

    - ``n``: the trials of the family: its variants (``variant_key``), comparable variants of a
      ``MERGE_QUANTITIES`` quantity that store the same series (``statistic_key`` of a read, hash-checked file
      with at least ``MERGE_MIN_DISTINCT`` distinct finite values) put to the same test (the same
      ``inference_hash``; an entry without one never merges) counting once; ``merged_identical`` counts the
      variants merged into another.
    - ``n_comparable``: the trials comparable to the run (same quantity, benchmark, currency and frequency,
      from their chained completion entry), the run's own included; ``trial_sharpe_var`` is the ddof = 1
      variance of their ``trial_var_n`` non-annualised statistic Sharpes, one per trial (None below 2).
    - ``rho_bar``: the mean correlation of the comparable statistic series, one per trial, over the
      ``pairs_used`` pairs with at least the sheet's common-dates minimum for the run's frequency
      (``evaluation.search``: ``common_dates_session``, ``common_dates_decision``; ``COMMON_DATES_MIN``)
      (0 without such a pair), clipped to [0, 1] (``rho_clipped``); ``min_common`` the minimum used;
      ``n_measured`` the trials in at least one such pair.
    - ``n_eff = effective_n(rho_bar, n_measured) + (n - n_measured - test_variants - seed_variants) +
      test_variants``: identical series (``statistic_key``, at least ``MERGE_MIN_DISTINCT`` distinct values) are
      one column of the correlation measure; a trial no pair measured counts as independent; ``test_variants``
      counts the extra settings an identical series was put to (any variant field but the seed: a direction, a
      threshold, an evaluation setting; ``seedless_hash``), each a trial [OURS: a setting picked after seeing the
      data is a search]; ``seed_variants`` counts the variants storing an identical series under the same settings
      and another seed: no trial, disclosed (``seed_variants``). ``n_eff <= n``;
      ``n_eff_unreliable`` when ``n_comparable`` exceeds the run's observation count.
    - ``not_comparable`` counts variants by reason: ``quantity``, ``benchmark``, ``currency``, ``frequency``
      (independent) and ``no_series`` (no completion: killed, failed or in flight); ``series_missing`` and
      ``series_hash`` mark comparable variants whose file could not enter ``rho_bar``."""

    n: int
    n_comparable: int
    rho_bar: float
    pairs_used: int
    rho_clipped: bool
    n_eff: float
    n_eff_unreliable: bool
    trial_sharpe_var: float | None
    trial_var_n: int
    n_measured: int = 0
    not_comparable: dict[str, int] = field(default_factory=dict)
    drives: str = "n_eff"
    merged_identical: int = 0
    min_common: int = COMMON_DATES_MIN["session"]
    test_variants: int = 0
    seed_variants: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class RhoBar(NamedTuple):
    rho_bar: float
    pairs_used: int
    clipped: bool
    n_measured: int


def rho_bar_matrix(frame: pd.DataFrame, min_common: int = COMMON_DATES_MIN["session"]) -> RhoBar:
    """The mean pairwise correlation of the columns' sample means, over the pairs of ``frame`` (dates x variants,
    NaN where absent) with at least ``min_common`` common finite values and non-zero variance on them, clipped to
    [0, 1]; 0 without such a pair. A pair's correlation is its pairwise-complete Pearson correlation on the common
    dates times the overlap share ``n_common / sqrt(n_i n_j)`` (``n_i`` a column's finite values): the correlation
    of two sample means of serially uncorrelated series that share ``n_common`` dates [OURS: without it, windows of
    one series on shifted periods correlate at 1 and count as one trial]. The mean runs over every pair of the
    ``n_measured`` columns (those in a qualifying pair): a pair with fewer common values, or no variance on them,
    enters at 0, as a trial no pair measures counts as independent [OURS: a period that shares too few dates with
    another is no longer left out of the mean, where it raised ρ̄]. ``n_measured`` counts the columns in at least one such pair.
    Computed with masked matrix products: common counts ``M'M``, pairwise sums ``X'M``, sums of squares
    ``(X^2)'M`` and cross products ``X'X``."""
    x = frame.to_numpy(dtype=float)
    if x.ndim != 2 or x.shape[1] < 2:
        return RhoBar(0.0, 0, False, 0)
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
        share = n / np.sqrt(
            np.outer(cnt, cnt)
        )  # the overlap share of each pair (an empty column: NaN, unused)
    iu = np.triu_indices(x.shape[1], k=1)
    sel = (n[iu] >= min_common) & np.isfinite(r[iu]) & (vi[iu] > 0) & (vj[iu] > 0)
    used = int(sel.sum())
    if used == 0:
        return RhoBar(0.0, 0, False, 0)
    cols = np.unique(np.concatenate([iu[0][sel], iu[1][sel]]))
    measured = int(cols.size)
    # every pair of measured trials: a qualifying pair its share times its correlation, a pair it cannot measure 0
    # (as a trial no pair measures counts as independent)
    both = np.isin(iu[0], cols) & np.isin(iu[1], cols)
    raw = float(np.where(sel, np.clip(np.nan_to_num(r[iu]), -1.0, 1.0) * share[iu], 0.0)[both].mean())
    clipped = raw < 0.0 or raw > 1.0
    return RhoBar(min(1.0, max(0.0, raw)), used, clipped, measured)


def statistic_key(dates: np.ndarray, values: np.ndarray) -> str:
    """The identity of a statistic series: the sha256 of its finite pairs sorted by date then value, framed as
    the pair count (little-endian uint64), the ISO dates joined by newlines, a NUL, then the values as
    little-endian float64 bytes. Two series with the same key have the same dates and bit-identical values
    (exact equality only). A date is a date, an aware instant or the ISO string the series file stores (a date
    holding a newline or a NUL is ``[ledger_bad_series]``); ``-0.0`` reads as ``0.0``; NaN and infinite values
    are dropped."""
    vals = np.asarray(values, dtype=float)
    if len(dates) != vals.size:
        raise QuantLabError("ledger_bad_series", "the statistic series has as many dates as values")
    ok = np.isfinite(vals)
    d = np.asarray(dates, dtype=object)[ok]
    if pd.api.types.infer_dtype(d, skipna=False) not in ("string", "empty"):
        d = np.array([x if isinstance(x, str) else _key(x) for x in d], dtype=object)
    keys = d.astype(str)
    v = vals[ok] + 0.0
    order = np.lexsort((v, keys))
    joined = "\n".join(d[order].tolist())
    if "\0" in joined or joined.count("\n") != max(keys.size - 1, 0):
        raise QuantLabError("ledger_bad_series", "a series date holds a newline or a NUL")
    head = struct.pack("<Q", keys.size) + joined.encode("utf-8")
    return _sha(head + b"\0" + v[order].astype("<f8").tobytes())


def _common_dates_min(sheet, frequency: str | None) -> int:
    """The fewest common dates a pair of ``frequency`` series needs, from the sheet's ``evaluation.search``;
    another frequency takes the larger minimum."""
    spec = sheet.evaluation.search
    by = {"session": spec.common_dates_session, "decision": spec.common_dates_decision}
    return by.get(frequency, max(by.values()))


def _grid(cols: dict[str, tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """Keys x variants on the union key grid, NaN where a variant has no value."""
    if not cols:
        return pd.DataFrame()
    codes, uniq = pd.factorize(np.concatenate([k for k, _ in cols.values()]))
    x = np.full((len(uniq), len(cols)), np.nan)
    at = 0
    for j, (k, v) in enumerate(cols.values()):
        x[codes[at : at + k.size], j] = v
        at += k.size
    return pd.DataFrame(x, columns=list(cols))


def _setting_of(start: LedgerEntry) -> tuple:
    """What a start entry put its series to, seed aside: its ``seedless_hash`` (every variant field but the seed);
    an entry written before it, its ``(direction, threshold)``."""
    if start.seedless_hash is not None:
        return ("seedless", start.seedless_hash)
    h = start.hypothesis
    return ("test",) if h is None else ("test", h.direction, float(h.threshold))


def _benchmark(start: LedgerEntry):
    b = start.hypothesis.benchmark if start.hypothesis is not None else None
    return None if b is None else (b["instrument"], b["entity"])


def effective_trials(
    entries: Sequence[LedgerEntry],
    sheet,
    *,
    current_run_id: str,
    path: str | Path | None = None,
    through: Literal["prefix", "ledger"] = "prefix",
    family: Any = "sheet",
) -> TrialSet:
    """The run's ``TrialSet`` (see the class) on ``ledger_prefix(entries, current_run_id)`` (``through="prefix"``)
    or on every entry now (``"ledger"``: the run read later, its own variant represented by its own completion),
    within the sheet's family (``effective_family``; ``family=None`` the whole ledger, another string that family).
    The hash chain read is verified first
    (``[ledger_chain_broken]``); the run's start entry must record the sheet's hash, or the hash an
    earlier version wrote for it (``sheet.earlier_sheet_hash``, revisions 2 and 3), else ``[ledger_sheet_mismatch]``. Each variant is its latest completed uncut run (its latest cut run only when it has
    no uncut one); a variant without a completion counts as independent. Comparable ``signal_link`` variants whose
    series files are read, hash-checked and identical (``statistic_key``), put to the same test
    (``inference_hash``), are one trial; a variant without a readable series is never merged. ``path`` is the
    ledger holding the series files."""
    from quant_lab.backtest.sheet import earlier_sheet_hash, verified_sheet_hash

    if through not in ("prefix", "ledger"):
        raise QuantLabError("bad_option", f"through must be 'prefix' or 'ledger', got {through!r}")
    root = resolve_ledger(path)
    prefix = ledger_prefix(entries, current_run_id)
    window = prefix if through == "prefix" else list(entries)
    broken = _chain_problems(window)
    if broken:
        raise QuantLabError(
            "ledger_chain_broken", f"the ledger's hash chain is broken ({broken[0]}): run check_ledger on it"
        )
    cur_start = next((e for e in prefix if e.kind == "start" and e.run_id == current_run_id), None)
    if cur_start is None:
        raise QuantLabError("ledger_unknown_run", f"no start entry for run {current_run_id!r} in the ledger")
    if cur_start.sheet_hash != verified_sheet_hash(sheet) and cur_start.sheet_hash not in (
        earlier_sheet_hash(sheet, revision=2),
        earlier_sheet_hash(sheet, revision=3),
    ):  # a run recorded before a field entered the sheet hash is still its sheet's
        raise QuantLabError(
            "ledger_sheet_mismatch", f"run {current_run_id!r} ran another sheet than the one given"
        )
    cur_c = prefix[-1]
    fam = effective_family(sheet) if family == "sheet" else family
    return _trial_set(window, cur_start, cur_c, family=fam,
                      min_common=_common_dates_min(sheet, cur_c.frequency), root=root,
                      own=through == "ledger")  # fmt: skip


def _trial_set(
    window: Sequence[LedgerEntry],
    cur_start: LedgerEntry,
    cur_c: LedgerEntry,
    *,
    family: str | None,
    min_common: int,
    root: Path,
    own: bool = False,
) -> TrialSet:
    """The ``TrialSet`` of the run whose start and completion entries are ``cur_start`` and ``cur_c``, on the
    entries ``window`` and within ``family`` (``None``: the whole ledger); with ``own`` the run's variant is
    represented by its own completion, not its latest."""
    starts = {e.run_id: e for e in window if e.kind == "start"}
    order: list[tuple] = []
    fam_ids = set()
    for s in _family_starts(window, family):
        fam_ids.add(s.run_id)
        if variant_key(s) not in order:
            order.append(variant_key(s))
    latest: dict[tuple, LedgerEntry] = {}  # variant -> its latest completion, uncut runs first
    for e in window:
        if e.kind == "complete" and e.run_id in fam_ids:
            k = variant_key(starts[e.run_id])
            held = latest.get(k)
            if held is None or not starts[e.run_id].cut or starts[held.run_id].cut:
                latest[k] = e
    if own and variant_key(cur_start) in order:
        latest[variant_key(cur_start)] = cur_c
    key = (cur_c.quantity, _benchmark(cur_start), cur_start.currency, cur_c.frequency)
    reasons: dict[str, int] = {}
    comparable: list[LedgerEntry] = []
    cols: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    seen: set[tuple] = set()  # (test, statistic key) of the trials with a read series
    same_series: dict[str, dict[tuple, int]] = {}  # statistic key -> (direction, threshold) -> trials
    merged = 0
    for v in order:
        c = latest.get(v)
        if c is None:
            reasons["no_series"] = reasons.get("no_series", 0) + 1
            continue
        s = starts[c.run_id]
        k = (c.quantity, _benchmark(s), s.currency, c.frequency)
        why = next((name for name, a, b in zip(("quantity", "benchmark", "currency", "frequency"), k, key,
                                                strict=True) if a != b), None)  # fmt: skip
        if why is not None:
            reasons[why] = reasons.get(why, 0) + 1
            continue
        f = root / c.series_file
        if not f.is_file():
            reasons["series_missing"] = reasons.get("series_missing", 0) + 1
            comparable.append(c)  # its Sharpe is in the chained entry: it enters V whatever its file
            continue
        raw = f.read_bytes()
        if _sha(raw) != c.series_sha256:
            reasons["series_hash"] = reasons.get("series_hash", 0) + 1
            comparable.append(c)
            continue
        df = pd.read_parquet(
            io.BytesIO(raw), columns=["date", "statistic"]
        )  # the bytes whose hash was checked
        dates, values = df["date"].to_numpy(dtype=object), df["statistic"].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        varies = np.unique(finite + 0.0).size >= MERGE_MIN_DISTINCT
        skey = statistic_key(dates, values) if varies else None
        if (  # a merge needs a signal_link series that varies, from an entry that records its test
            c.quantity in MERGE_QUANTITIES and s.inference_hash is not None and varies
        ):
            sk = (s.inference_hash, skey)
            if sk in seen:  # the same series put to the same test as an earlier trial: the same trial
                merged += 1
                continue
            seen.add(sk)
        comparable.append(c)
        if skey is not None:  # one column per distinct series: an identical one is a test of it, or a seed
            tests = same_series.setdefault(skey, {})
            tests[_setting_of(s)] = tests.get(_setting_of(s), 0) + 1
            if sum(tests.values()) > 1:
                continue
        cols[c.run_id] = (dates, values)
    n, n_c = len(order) - merged, len(comparable)
    rb = rho_bar_matrix(_grid(cols), min_common) if len(cols) >= 2 else RhoBar(0.0, 0, False, 0)
    t_obs = int(cur_c.n)
    # an identical series under other settings (a direction, a threshold, an evaluation setting): one trial each;
    # under the same settings but another seed: no trial
    test_variants = sum(len(t) - 1 for t in same_series.values())
    seed_variants = sum(k - 1 for t in same_series.values() for k in t.values())
    rest = (
        n - rb.n_measured - test_variants - seed_variants
    )  # the trials of their own column no pair measured
    if rb.n_measured >= 2:
        with warnings.catch_warnings():  # the flag carries the warning
            warnings.simplefilter("ignore")
            n_eff = effective_n(rb.rho_bar, rb.n_measured, T=max(t_obs, 1)) + rest + test_variants
    else:
        n_eff = float(n - seed_variants)
    sharpes = [c.sharpe for c in comparable if c.sharpe is not None]
    var = float(np.var(sharpes, ddof=1)) if len(sharpes) >= 2 else None
    return TrialSet(
        n=n, n_comparable=n_c, rho_bar=rb.rho_bar, pairs_used=rb.pairs_used, rho_clipped=rb.clipped,
        n_eff=float(n_eff), n_eff_unreliable=n_c > t_obs, trial_sharpe_var=var, trial_var_n=len(sharpes),
        n_measured=rb.n_measured, not_comparable=dict(sorted(reasons.items())), merged_identical=merged,
        min_common=min_common, test_variants=test_variants, seed_variants=seed_variants,
    )  # fmt: skip


# --- runs recorded after a result ----------------------------------------------------------------------------

SINCE_STATUSES = (
    "current",
    "runs_after",
    "run_not_in_ledger",
    "ledger_changed",
    "not_recorded",
    "not_checked",
)
SINCE_LEGS = ("registered", "net_leg", "full_n")


@dataclass(frozen=True)
class SinceRun:
    """A recorded run read later against the ledger as it stands (``since_run``).

    - ``status``: ``current`` (the run's completion is the ledger's last entry), ``runs_after`` (entries recorded
      after it: runs started, completed or failed since; a run started before it and completed after it moves the
      count without adding a run, ``completed_after``), ``run_not_in_ledger``
      (the ledger holds no entry of the run and is not the one it was recorded in: another ledger, or an empty
      one), ``ledger_changed`` (its hash chain is broken, the run's completion is not the recorded one, or the
      ledger the run was recorded in lost its entries), ``not_recorded`` (the run was recorded in no ledger) or
      ``not_checked`` (no ledger was read).
    - ``runs_after``, ``variants_after``: the runs started after the run's completion in its family, and the
      variants among them not tried before; ``ledger_runs_after``, ``ledger_variants_after`` the same in the whole
      ledger.
    - ``counts``: ``n_eff`` (the registered p, Sidak over N_eff) or ``variants`` (the net leg, or the plain leg of
      a long-biased book: Sidak over the family's variant count); ``n_eff_then`` and ``n_eff_now`` that count on
      the run's prefix and on the whole ledger, the run's variant represented by its own completion;
      ``corrected_p_then`` and ``corrected_p_now`` the Sidak p over them; ``ledger_wide_corrected_p_now`` over the
      whole ledger's trials, every family.
    - ``renamed``: the run's variant hash recorded in another family anywhere in the ledger (``{family,
      variants, by}``, an exact match: ``by`` ``variant``, its variant fields but the id, ``rename_hash``, or
      ``series``, an identical stored series; ``family`` ``None`` is a ``family: "*"`` run, the whole ledger), else
      ``None``; ``seed_twin`` another seed of its sheet in another family (``{family, variants}``);
      ``unhashed_starts`` the start entries without a variant hash (written before it), which the detector cannot
      see.
    - ``completed_after``: the completions recorded after the run's own.
    - ``corrected_p_recorded``, ``correction_recorded``: what the result said (filled by ``result.read_result``)."""

    status: Literal[
        "current", "runs_after", "run_not_in_ledger", "ledger_changed", "not_recorded", "not_checked"
    ]
    counts: Literal["n_eff", "variants"] = "n_eff"
    runs_after: int | None = None
    variants_after: int | None = None
    ledger_runs_after: int | None = None
    ledger_variants_after: int | None = None
    n_eff_then: float | None = None
    n_eff_now: float | None = None
    corrected_p_then: float | None = None
    corrected_p_now: float | None = None
    ledger_wide_n_eff_now: float | None = None
    ledger_wide_corrected_p_now: float | None = None
    renamed: dict[str, Any] | None = None
    unhashed_starts: int | None = None
    completed_after: int | None = None
    corrected_p_recorded: float | None = None
    correction_recorded: str | None = None
    seed_twin: dict[str, Any] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _series_key(root: Path, c: LedgerEntry) -> str | None:
    """The ``statistic_key`` of a completion's series file when it reads and checks, else ``None``."""
    f = root / c.series_file
    if not f.is_file():
        return None
    raw = f.read_bytes()
    if _sha(raw) != c.series_sha256:
        return None
    df = pd.read_parquet(io.BytesIO(raw), columns=["date", "statistic"])
    values = df["statistic"].to_numpy(dtype=float)
    if np.unique(values[np.isfinite(values)] + 0.0).size < MERGE_MIN_DISTINCT:
        return None
    return statistic_key(df["date"].to_numpy(dtype=object), values)


def _series_in_other_family(entries, start, cur_c, root: Path) -> tuple[str | None, int] | None:
    """The first other family holding a completed run whose stored series is identical to the run's own
    (``statistic_key``): a rename under other settings, with that family's variant count."""
    own = _series_key(root, cur_c)
    if own is None:
        return None
    family = _start_family(start)
    starts = {e.run_id: e for e in entries if e.kind == "start"}
    for e in entries:
        s = starts.get(e.run_id) if e.kind == "complete" else None
        if s is None or e.run_id == cur_c.run_id or _start_family(s) == family:
            continue
        if _series_key(root, e) == own:
            other = _start_family(s)
            return other, len({variant_key(x) for x in _family_starts(entries, other)})
    return None


def _p_sidak(p: float | None, n: float | None) -> float | None:
    from quant_lab.stats.multiple import sidak

    if p is None or n is None or not math.isfinite(float(p)):
        return None
    v = float(sidak(float(p), max(1.0, float(n))))
    return v if math.isfinite(v) else None


def _start_family(start: LedgerEntry) -> str | None:
    """The family a run's own counts were taken in, from its start entry: ``family: "*"`` is the whole ledger."""
    from quant_lab.backtest.sheet import FAMILY_WHOLE_LEDGER

    return None if start.family == FAMILY_WHOLE_LEDGER else _entry_family(start)


def _new_variants(
    before: Sequence[LedgerEntry], after: Sequence[LedgerEntry], family: str | None
) -> tuple[int, int]:
    """The runs started in ``after`` within ``family`` (``None``: every family), and their variants not among
    ``before``'s."""
    seen = {variant_key(e) for e in _family_starts(before, family)}
    later = _family_starts(after, family)
    return len(later), len({variant_key(e) for e in later} - seen)


def since_run(
    entries: Sequence[LedgerEntry],
    *,
    run_id: str | None,
    prefix_hash: str | None,
    p_one_sided: float | None,
    leg: str = "registered",
    net_leg_p: float | None = None,
    path: str | Path | None = None,
    min_common: int | None = None,
    first_entry_at: datetime | None = None,
) -> SinceRun:
    """The run ``run_id`` read against ``entries`` (the ledger as it stands; ``path`` holds its series files): its
    sheet hash, variant and family come from its start entry, never from a sheet file, and its prefix must end at
    its completion entry, whose hash is ``prefix_hash`` (the result's). ``leg``: ``registered`` (Sidak of
    ``p_one_sided`` over N_eff), ``net_leg`` (Sidak of ``net_leg_p`` over the family's variants) or ``full_n``
    (Sidak of ``p_one_sided`` over the family's variants: the plain leg of a long-biased book). ``min_common`` is
    the run's common-dates minimum (its result's ``search.trials.min_common``; default ``COMMON_DATES_MIN`` for
    its frequency); ``first_entry_at`` the ledger's first entry when the run was recorded (its result's
    ``search.first_entry_at``), which tells a ledger that lost the run's entries from another ledger."""
    if leg not in SINCE_LEGS:
        raise QuantLabError("bad_option", f"leg must be one of {SINCE_LEGS}, got {leg!r}")
    if run_id is None:
        return SinceRun("not_recorded")
    if _chain_problems(entries):
        return SinceRun("ledger_changed")
    done = next((i for i, e in enumerate(entries) if e.kind == "complete" and e.run_id == run_id), None)
    start = next((e for e in entries if e.kind == "start" and e.run_id == run_id), None)
    if done is None or start is None:
        same = first_entry_at is not None and bool(entries) and entries[0].at == first_entry_at
        return SinceRun("ledger_changed" if start is not None or same else "run_not_in_ledger")
    if prefix_hash is not None and entries[done].hash != prefix_hash:
        return SinceRun("ledger_changed")
    root = resolve_ledger(path)
    prefix, after = list(entries[: done + 1]), list(entries[done + 1 :])
    family = _start_family(start)
    cur_c = entries[done]
    if min_common is None:
        min_common = COMMON_DATES_MIN.get(cur_c.frequency, max(COMMON_DATES_MIN.values()))
    then = _trial_set(prefix, start, cur_c, family=family, min_common=min_common, root=root)
    now = _trial_set(entries, start, cur_c, family=family, min_common=min_common, root=root, own=True)
    wide = _trial_set(entries, start, cur_c, family=None, min_common=min_common, root=root, own=True)
    variants = leg != "registered"
    p = net_leg_p if leg == "net_leg" else p_one_sided

    def count(t: TrialSet) -> float:
        return float(t.n) if variants else float(t.n_eff)

    runs, new = _new_variants(prefix, after, family)
    l_runs, l_new = _new_variants(prefix, after, None)
    renamed = None
    twin = variant_in_other_family(entries, start)
    if twin is not None:
        renamed = {"family": twin[0], "variants": twin[1], "by": "variant"}
    else:
        other = _series_in_other_family(entries, start, cur_c, root)
        if other is not None:
            renamed = {"family": other[0], "variants": other[1], "by": "series"}
    seed = seed_twin_in_other_family(entries, start)
    seed_twin = None if seed is None else {"family": seed[0], "variants": seed[1]}
    unhashed = sum(1 for e in entries if e.kind == "start" and e.variant_hash is None)
    completed = sum(1 for e in after if e.kind == "complete")
    return SinceRun(
        "runs_after" if after else "current", "variants" if variants else "n_eff", runs, new, l_runs, l_new,
        count(then), count(now), _p_sidak(p, count(then)), _p_sidak(p, count(now)), count(wide),
        _p_sidak(p, count(wide)), renamed, unhashed, completed, seed_twin=seed_twin,
    )  # fmt: skip
