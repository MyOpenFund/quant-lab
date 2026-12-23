"""The run directory of a backtest and its status file.

``run_backtest(..., options=RunOptions(out_dir=DIR))`` writes ``RUN_FILES`` into ``DIR``:

- ``status.json`` (``quant-lab/backtest-status/v1``): progress only, never interim P&L. ``state`` is
  ``running``, ``completed`` or ``failed``; ``phase`` is ``decisions``, ``lookahead``, ``baselines`` and ``nulls``
  (the evaluation's baselines and main null leg, ``evaluate.evaluate``), ``random_text`` and ``time_shift`` (those
  null legs' draws, ``nulls.run_null``), ``writing`` or ``done``; a dry run's own directory (``dryrun.dry_run_sheet``)
  goes through ``dryrun_run``, ``dryrun_lookahead``, ``dryrun_nulls``, ``dryrun_journal`` and ``done``; ``done`` and ``total`` count the phase's steps;
  ``error`` names the exception of a failed run,
  with absolute paths replaced by ``<path>``. It is rewritten atomically (a temporary file in the
  directory, then ``os.replace``), so a reader never sees a half-written file and a crash while writing
  leaves the previous status;
- ``journal.jsonl``: the run's journal, whose last hash ``result.json`` binds;
- ``result.json``: the ``StrategyResult``;
- ``equity.parquet``: the equity frame and the first-release curve;
- ``nulls/<kind>.jsonl``: the null legs' checkpoints, when the evaluation runs a null;
- ``sheet.yaml``: the sheet as hashed (defaults filled, source configs left out, so no host path), with its
  label and description; ``load_sheet`` reads it back to the same sheet hash.

A run holds the directory's lock (``run_lock``: a second run is ``[run_in_progress]``), writes its
``running`` status, then removes the other ``RUN_FILES`` an earlier run left (``clear_run_files``; only in a
directory with no run file or a quant-lab status, ``check_clearable``), so a failed run leaves its ``failed``
status only; ``check_journal`` refuses a directory whose status is not ``completed``
(``require_completed``, ``[run_not_completed]``).

No file names a host or an absolute path. A client (the CLI, an MCP) launches the run and polls the status.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from quant_lab.errors import QuantLabError

try:
    import fcntl
except ImportError:  # pragma: no cover - not on POSIX
    fcntl = None

__all__ = [
    "LOCK_FILE",
    "PHASES",
    "RUN_FILES",
    "STATES",
    "STATUS_FILE",
    "STATUS_MODE",
    "STATUS_SCHEMA",
    "check_clearable",
    "clear_run_files",
    "observed_status",
    "read_status",
    "require_completed",
    "run_lock",
    "scrub_paths",
    "sheet_document",
    "write_run_files",
    "write_status",
]

STATUS_SCHEMA = "quant-lab/backtest-status/v1"
STATUS_FILE = "status.json"
# The run lock, held while a run writes the directory and removed after [OURS].
LOCK_FILE = ".run.lock"
RUN_FILES = ("status.json", "journal.jsonl", "result.json", "equity.parquet", "sheet.yaml")
STATES = ("running", "completed", "failed")
PHASES = (
    "decisions",
    "lookahead",
    "baselines",
    "nulls",
    "random_text",
    "time_shift",
    "dryrun_run",
    "dryrun_lookahead",
    "dryrun_nulls",
    "dryrun_journal",
    "writing",
    "done",
)
# The status file's mode (a temporary file is created 0600) [OURS: readable by the client that polls it].
STATUS_MODE = 0o644
# An error message is cut to this many characters in the status [OURS].
ERROR_MAX = 500
# A token that starts like an absolute path (POSIX, home, Windows drive or UNC) [OURS].
_ABS_PATH = re.compile(r"(?:(?<![\w.])/|~/|\b[A-Za-z]:[\\/]|\\\\)[^\s'\"(),:;]*")


def scrub_paths(text: str) -> str:
    """``text`` with every absolute path replaced by ``<path>``."""
    return _ABS_PATH.sub("<path>", text)


def write_status(
    directory: str | Path, state: str, phase: str, done: int, total: int, error: str | None = None
) -> dict[str, Any]:
    """Write ``status.json`` atomically and return what was written (``[bad_status]`` on an unknown state or
    phase, or counts that are not ``0 <= done <= total``)."""
    if state not in STATES or phase not in PHASES:
        raise QuantLabError("bad_status", f"state must be one of {STATES} and phase one of {PHASES}")
    if not (isinstance(done, int) and isinstance(total, int) and 0 <= done <= total):
        raise QuantLabError(
            "bad_status", f"done and total must be counts with done <= total, got {done}, {total}"
        )
    body = {
        "schema": STATUS_SCHEMA,
        "state": state,
        "phase": phase,
        "done": done,
        "total": total,
        "error": None if error is None else scrub_paths(error)[:ERROR_MAX],
        "updated_at": datetime.now(UTC).isoformat(),
    }
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".status-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(body, sort_keys=True, indent=2) + "\n")
        os.chmod(tmp, STATUS_MODE)
        os.replace(tmp, d / STATUS_FILE)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return body


def read_status(directory: str | Path) -> dict[str, Any]:
    """The status of a run directory (``[bad_status]`` when it is missing, unreadable, of another schema, or
    without a known ``state`` and ``phase``)."""
    p = Path(directory) / STATUS_FILE
    try:
        body = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise QuantLabError("bad_status", f"cannot read {STATUS_FILE}: {type(e).__name__}") from None
    if not isinstance(body, dict) or body.get("schema") != STATUS_SCHEMA:
        raise QuantLabError("bad_status", f"{STATUS_FILE} is not a {STATUS_SCHEMA} status")
    if body.get("state") not in STATES or body.get("phase") not in PHASES:
        raise QuantLabError("bad_status", f"{STATUS_FILE} has no known state ({STATES}) and phase ({PHASES})")
    return body


LOCK_RETRY_SECONDS = 0.05
"""How long ``run_lock`` retries the exclusive lock before refusing ``[run_in_progress]`` [OURS]: a status probe
(``observed_status``) holds a shared lock for an instant, which must not refuse a starting run."""
LOCK_RETRY_STEP = 0.005
"""The pause between two tries of ``run_lock`` [OURS]."""

OBSERVE_TRIES = 3
"""How many times ``observed_status`` probes a status that keeps moving between its reads [OURS]; after the last
it returns the status as written."""

INTERRUPTED = (
    "interrupted: the run's process ended without writing its status (killed, or the machine stopped)"
)
"""The ``error`` of ``observed_status`` for a ``running`` status whose run lock nobody holds."""


def _lock_held(d: Path) -> bool | None:
    """Whether a live process holds the run lock of ``d`` (``None`` without ``fcntl``: cannot tell). The probe
    takes a shared lock for an instant and never creates or removes the lock file."""
    if fcntl is None:
        return None
    try:
        fd = os.open(d / LOCK_FILE, os.O_RDONLY)
    except FileNotFoundError:
        return False  # a run removes its lock file when it ends; a killed one leaves it, unlocked
    except OSError:
        return None  # an unreadable lock file: cannot tell
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        return None  # no flock on this file system: cannot tell
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)
        if not _same_file(fd, d / LOCK_FILE):
            return None  # the file probed was unlinked under the probe (a run ended, another may start)
        return False
    finally:
        os.close(fd)


def _same_file(fd: int, path: Path) -> bool:
    """Whether ``fd`` is still the file named ``path`` (not an inode a release unlinked)."""
    try:
        st, now = os.fstat(fd), os.stat(path)
    except FileNotFoundError:
        return False
    return (st.st_dev, st.st_ino) == (now.st_dev, now.st_ino)


def observed_status(directory: str | Path) -> dict[str, Any]:
    """``read_status``, with a ``running`` status whose run lock no live process holds read as ``failed``
    (``error`` ``INTERRUPTED``, ``written_state`` ``running``): a killed run. Without ``fcntl`` the status is as
    written. For a client polling a run (``backtest status``); the run's own code reads ``read_status``."""
    body = read_status(directory)
    for _ in range(OBSERVE_TRIES):
        if body["state"] != "running" or _lock_held(Path(directory)) is not False:
            return body
        again = read_status(directory)  # the run may have written, completed or released its lock since
        if again == body:
            return {**body, "state": "failed", "error": INTERRUPTED, "written_state": "running"}
        body = again  # it moved: probe again
    return body


_HELD_LOCKS: set[int] = set()
"""The descriptors of the run locks this process holds (``run_lock``)."""


def _drop_inherited_locks() -> None:
    """In a forked child: close the copies of the parent's lock descriptors. An ``flock`` belongs to the open file
    description, so a child that kept a copy would hold the lock after its parent died; closing the copy leaves
    the parent's lock as it is."""
    for fd in list(_HELD_LOCKS):
        with contextlib.suppress(OSError):
            os.close(fd)
    _HELD_LOCKS.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_drop_inherited_locks)


def _lock_retrying(path: Path, busy: QuantLabError) -> int:
    """The exclusive lock on ``path``, opened afresh at each try for ``LOCK_RETRY_SECONDS`` (a try that locks an
    inode a finishing run unlinked opens the path again); ``busy`` after. The descriptor is tracked in
    ``_HELD_LOCKS`` from its open, so a fork during the retry never inherits an untracked copy. Another
    ``OSError`` of ``flock`` (a file system without locks) is ``[lock_unsupported]``."""
    deadline = time.monotonic() + LOCK_RETRY_SECONDS
    while True:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, STATUS_MODE)
        _HELD_LOCKS.add(fd)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if _same_file(fd, path):
                return fd
        except BlockingIOError:
            pass
        except OSError as e:
            _HELD_LOCKS.discard(fd)
            os.close(fd)
            raise QuantLabError(
                "lock_unsupported", f"the run lock {LOCK_FILE} cannot be taken here ({type(e).__name__}: "
                f"{e.strerror or e}): use a local file system for the run directory",
            ) from None  # fmt: skip
        _HELD_LOCKS.discard(fd)
        os.close(fd)
        if time.monotonic() >= deadline:
            raise busy
        time.sleep(LOCK_RETRY_STEP)


@contextlib.contextmanager
def run_lock(directory: str | Path) -> Iterator[None]:
    """Hold the run directory's exclusive lock (``LOCK_FILE``, removed on release); a directory another run
    holds is ``[run_in_progress]``. With ``fcntl``, an ``flock`` that the system releases when its process
    dies; without it, a file created exclusively [OURS: a lock left by a killed process is removed by hand]. A
    process forked while the lock is held does not hold it (its copy of the descriptor is closed in the child,
    ``os.register_at_fork``), so forked workers that outlive a killed parent do not keep the directory locked."""
    d = Path(directory)
    path = d / LOCK_FILE
    busy = QuantLabError(
        "run_in_progress", f"another run is writing {d.name!r} (it holds {LOCK_FILE}): wait for it, or give "
        "another --out",
    )  # fmt: skip
    if fcntl is None:
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, STATUS_MODE)
        except FileExistsError:
            raise busy from None
    else:
        fd = _lock_retrying(path, busy)
    _HELD_LOCKS.add(fd)
    owner = os.getpid()
    try:
        yield
    finally:
        if os.getpid() == owner:  # a forked child unwinding this block must not release the parent's lock
            _HELD_LOCKS.discard(fd)
            with contextlib.suppress(OSError):
                path.unlink()
            os.close(fd)


def _has_status(d: Path) -> bool:
    try:
        read_status(d)
    except QuantLabError:
        return False
    return True


def check_clearable(directory: str | Path) -> None:
    """``[bad_out_dir]`` when ``directory`` holds a run file but no quant-lab status (files a run did not
    write): a run clears a directory only when it holds no run file, or a readable ``status.json``."""
    d = Path(directory)
    if not d.is_dir() or not any(os.path.lexists(d / n) for n in RUN_FILES):
        return
    if not _has_status(d):
        raise QuantLabError(
            "bad_out_dir", f"{d.name!r} holds run file names but no quant-lab {STATUS_FILE}: not a run "
            "directory, so nothing is removed; give another --out",
        )  # fmt: skip


def clear_run_files(directory: str | Path, keep: tuple[str, ...] = ()) -> None:
    """Remove the ``RUN_FILES`` (but ``keep``) an earlier run left in ``directory`` (nothing else; a link is
    removed, not its target), so a run that fails there never leaves an older run's files that still check."""
    d = Path(directory)
    if d.is_dir():
        for name in RUN_FILES:
            if name not in keep and os.path.lexists(d / name):
                (d / name).unlink()


def require_completed(directory: str | Path) -> None:
    """``[run_not_completed]`` when ``directory`` holds a ``status.json`` whose state is not ``completed`` (a
    run still running, or one that failed; an unreadable status is ``[bad_status]``); a directory without a
    status passes [OURS: files written by ``write_run_files`` alone carry no status]."""
    d = Path(directory)
    if not os.path.lexists(d / STATUS_FILE):
        return
    st = read_status(d)
    if st["state"] != "completed":
        raise QuantLabError(
            "run_not_completed", f"the run in {d.name!r} is {st['state']} (phase {st['phase']}): its files are "
            "not a completed run's",
        )  # fmt: skip


def sheet_document(sheet) -> dict[str, Any]:
    """The sheet as ``sheet.yaml`` holds it: defaults filled, source configs left out."""
    d = sheet.model_dump(mode="json", by_alias=True, exclude_none=True)
    d["sources"] = {k: {kk: vv for kk, vv in v.items() if kk != "config"} for k, v in d["sources"].items()}
    return d


def write_run_files(directory: str | Path, res, sheet, on_file=None) -> None:
    """Write ``journal.jsonl``, ``equity.parquet``, ``sheet.yaml`` and ``result.json`` (last: it binds the
    journal written first) for the ``BacktestResult`` ``res``; ``on_file(k)`` is called after the k-th file."""
    from quant_lab.backtest.journal import write_journal

    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    result = res.result  # builds the journal it binds
    write_journal(res.journal, d / "journal.jsonl")
    _report(on_file, 1)
    (d / "equity.parquet").write_bytes(res.equity_parquet)
    _report(on_file, 2)
    text = yaml.safe_dump(sheet_document(sheet), sort_keys=False, allow_unicode=True)
    (d / "sheet.yaml").write_text(text, encoding="utf-8", newline="\n")
    _report(on_file, 3)
    (d / "result.json").write_text(
        result.model_dump_json(by_alias=True, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    _report(on_file, 4)


def _report(on_file, k: int) -> None:
    if on_file is not None:
        on_file(k)
