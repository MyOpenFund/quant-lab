"""The report of one backtest run, from its run directory alone (see "The report" in ``docs/BACKTEST.md``).

It reads ``result.json``, ``equity.parquet``, ``journal.jsonl``, ``sheet.yaml`` and ``status.json`` as written,
and prints their fields: it adds no statistic. The one derived series is the **gross** curve, the net
(attribution) path with each session's trading costs added back, the series ``nulls.gross_returns`` defines and
the null legs and the costs block compare on, compounded; with the cash curve it is drawn beside the net curve.

Every read of ``result.json`` is defensive (``_get``): a field missing, ``None`` or of another type prints "n/a"
or "not reported by this run", and its section's code joins ``missing``. Only a result that is not a
``quant-lab/backtest-result/v1`` file (``[bad_result]``) or a run that is not completed (``[run_not_completed]``,
``[bad_status]``) is refused.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from quant_lab.errors import QuantLabError

RESULT_SCHEMA = "quant-lab/backtest-result/v1"
RESULT_FILE = "result.json"
EQUITY_FILE = "equity.parquet"
JOURNAL_FILE = "journal.jsonl"
SHEET_FILE = "sheet.yaml"
EQUITY_COLUMNS = ("session", "attribution", "attribution_return", "cash_return")

# [OURS] The initial equity's sources, in order (D3): the first row (exact: the engine's first attribution
# return is off the initial equity), then ``sheet.yaml``'s ``cash.initial_equity`` (not hash-bound, hence
# second); with neither the curves are dropped.
INITIAL_EQUITY_SOURCES = ("row0", "sheet")
# [OURS] A non-finite return (NaN off an equity of exactly zero, or inf) carries the curve flat (D5); the count
# is stated under the chart.
CARRY_NONFINITE = True

_MISSING = object()


def _get(d: Any, path: str, default: Any = None) -> Any:
    """``d["a"]["b"]...`` for ``path`` ``"a.b..."``; ``default`` on a missing key, a non-mapping on the way, or
    ``None``."""
    cur = d
    for part in path.split("."):
        if not isinstance(cur, Mapping):
            return default
        cur = cur.get(part, _MISSING)
        if cur is _MISSING or cur is None:
            return default
    return cur


def _num(x: Any) -> float | None:
    """A finite float, else ``None`` (a bool is not a number here)."""
    if isinstance(x, bool) or not isinstance(x, int | float):
        return None
    x = float(x)
    return x if math.isfinite(x) else None


@dataclass(frozen=True)
class _RunDir:
    path: Path
    result: dict
    result_sha256: str
    equity: Any  # pandas.DataFrame | None
    sessions: list[str]
    costs: np.ndarray | None  # booked trading costs per equity row, from the journal
    orphan_trades: int  # trades whose session has no equity row (their cost joins the last row)
    initial_equity: float | None
    initial_source: str | None
    missing: dict[str, str] = field(default_factory=dict)


def _load_result(d: Path) -> tuple[dict, str]:
    p = d / RESULT_FILE
    try:
        raw = p.read_bytes()
        result = json.loads(raw)
    except (OSError, ValueError) as e:
        raise QuantLabError("bad_result", f"{d.name}/{RESULT_FILE} cannot be read: {type(e).__name__}") from e
    if not isinstance(result, dict) or result.get("schema") != RESULT_SCHEMA:
        got = result.get("schema") if isinstance(result, dict) else type(result).__name__
        raise QuantLabError(
            "bad_result", f"{d.name}/{RESULT_FILE} is not a {RESULT_SCHEMA} file (schema {got!r})"
        )
    return result, hashlib.sha256(raw).hexdigest()


def _load_equity(d: Path, result: dict, missing: dict[str, str]):
    import pandas as pd

    p = d / EQUITY_FILE
    if not p.is_file():
        missing["equity"] = f"no {EQUITY_FILE}"
        return None
    raw = p.read_bytes()
    bound = _get(result, "curves.equity_sha256")
    if isinstance(bound, str) and hashlib.sha256(raw).hexdigest() != bound:
        missing["equity"] = "equity_unbound"
        return None
    try:
        eq = pd.read_parquet(p)
    except Exception as e:  # noqa: BLE001 - an unreadable file drops the curves, not the report
        missing["equity"] = f"unreadable: {type(e).__name__}"
        return None
    if not all(c in eq.columns for c in EQUITY_COLUMNS):
        missing["equity"] = "columns"
        return None
    return eq.reset_index(drop=True)


def _iso(x: Any) -> str:
    iso = getattr(x, "isoformat", None)
    return iso() if callable(iso) else str(x)


def _load_costs(d: Path, result: dict, sessions: list[str], missing: dict[str, str]):
    """The booked trading costs per equity row, streamed from the journal (only ``trades[].session``,
    ``trades[].cost`` and ``hash`` are kept), bound by the result's ``journal.last_hash``."""
    p = d / JOURNAL_FILE
    if not p.is_file():
        missing["gross_curve"] = f"no {JOURNAL_FILE}"
        return None, 0
    pos = {s: i for i, s in enumerate(sessions)}
    n = len(sessions)
    costs = np.zeros(n)
    orphans = 0
    last = None
    try:
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                last = rec.get("hash")
                for tr in rec.get("trades") or ():
                    c = float(tr["cost"])
                    i = pos.get(str(tr["session"]))
                    if i is None:
                        orphans += 1
                        i = n - 1
                    costs[i] += c
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        missing["gross_curve"] = f"unreadable journal: {type(e).__name__}"
        return None, 0
    bound = _get(result, "journal.last_hash")
    if last is None or last != bound:
        missing["gross_curve"] = "journal_unbound"
        return None, 0
    return costs, orphans


def _initial_equity(d: Path, eq, missing: dict[str, str]) -> tuple[float | None, str | None]:
    a0 = _num(float(eq["attribution"].iloc[0])) if len(eq) else None
    r0 = _num(float(eq["attribution_return"].iloc[0])) if len(eq) else None
    if a0 is not None and r0 is not None and 1.0 + r0 != 0.0:
        e0 = a0 / (1.0 + r0)
        if math.isfinite(e0) and e0 > 0:
            return e0, "row0"
    try:
        import yaml

        doc = yaml.safe_load((d / SHEET_FILE).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - a missing or unreadable sheet is the next fallback
        doc = None
    e0 = _num(_get(doc, "cash.initial_equity"))
    if e0 is not None and e0 > 0:
        return e0, "sheet"
    missing["initial_equity"] = "neither the first equity row nor sheet.yaml gives it"
    return None, None


def _load_run_dir(run_dir: str | Path) -> _RunDir:
    """Read a run directory (see the module docstring); raises only on a run not completed or a bad result."""
    from quant_lab.backtest.jobs import require_completed

    d = Path(run_dir)
    if not d.is_dir():
        raise QuantLabError("bad_result", f"{d.name!r} is not a directory")
    require_completed(d)
    result, sha = _load_result(d)
    missing: dict[str, str] = {}
    eq = _load_equity(d, result, missing)
    sessions = [_iso(s) for s in eq["session"]] if eq is not None else []
    costs, orphans, e0, src = None, 0, None, None
    if eq is not None and len(eq):
        costs, orphans = _load_costs(d, result, sessions, missing)
        e0, src = _initial_equity(d, eq, missing)
    elif eq is not None:
        missing["equity"] = "no rows"
        eq = None
    return _RunDir(d, result, sha, eq, sessions, costs, orphans, e0, src, missing)


# --- curves ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Curves:
    sessions: list[str]
    net: np.ndarray
    gross: np.ndarray | None  # NaN after ``gross_ends_at``
    cash: np.ndarray
    initial_equity: float
    bankrupt_row: int | None
    bankrupt_mode: str | None
    gross_ends_at: int | None
    nonfinite_rows: int
    orphan_trades: int
    notes: list[str]


def _compound(e0: float, r: np.ndarray) -> tuple[np.ndarray, int]:
    bad = ~np.isfinite(r)
    r = np.where(bad, 0.0, r) if CARRY_NONFINITE else r
    return e0 * np.cumprod(1.0 + r), int(bad.sum())


def _curves(rd: _RunDir) -> _Curves | None:
    """Net, gross and cash curves on the equity rows; ``None`` without equity or an initial equity."""
    if rd.equity is None or rd.initial_equity is None:
        return None
    eq, e0 = rd.equity, rd.initial_equity
    net = eq["attribution"].to_numpy(dtype=float)
    cash, _ = _compound(e0, eq["cash_return"].to_numpy(dtype=float))
    session = _get(rd.result, "decision.bankrupt.session")
    mode = _get(rd.result, "decision.bankrupt.mode")
    b = rd.sessions.index(session) if isinstance(session, str) and session in rd.sessions else None
    notes: list[str] = []
    gross, ends, nonfinite = None, None, 0
    if rd.costs is not None:
        prev = np.concatenate([[e0], net[:-1]])
        with np.errstate(divide="ignore", invalid="ignore"):
            g = eq["attribution_return"].to_numpy(dtype=float) + rd.costs / prev
        if b is not None and mode == "stop":
            g[b + 1 :] = 0.0  # the stop rule first (nulls.gross_returns), then the non-finite carry
        gross, nonfinite = _compound(e0, g)
        notes.append(
            "gross: the net path with each session's trading costs added back, not a zero-cost rerun"
        )
        if b is not None and mode == "continue":
            gross[b + 1 :] = np.nan
            ends = b
            notes.append(
                "under on_bankrupt: continue the gross line ends at the bankruptcy session (returns off a "
                "negative equity do not compound)"
            )
        elif b is not None and mode == "stop" and rd.costs[b] > 0:
            notes.append(
                "the gross line stays above zero at the bankruptcy session by that session's trading costs"
            )
        if nonfinite:
            notes.append(f"{nonfinite} session(s) with a non-finite gross return carried flat")
        if rd.orphan_trades:
            notes.append(
                f"{rd.orphan_trades} trade(s) on a session without an equity row booked on the last row"
            )
    return _Curves(list(rd.sessions), net, gross, cash, e0, b, mode if b is not None else None, ends,
                   nonfinite, rd.orphan_trades, notes)  # fmt: skip
