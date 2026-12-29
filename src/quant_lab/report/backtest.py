"""The report of one backtest run, from its run directory alone (see "The report" in ``docs/BACKTEST.md``).

It reads ``result.json``, ``equity.parquet``, ``journal.jsonl``, ``sheet.yaml`` and ``status.json`` as written,
and prints their fields: it adds no statistic (a result written before results carried a ``conclusion`` gets one
from the engine's own conclusion code, on its stored fields, and says so). The one derived series is the **gross** curve, the net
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
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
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
# [OURS] The first row gives the initial equity only when its growth ``1 + r0`` is above this: a first session
# that lost (almost) everything cannot be divided back to the equity it started from.
ROW0_MIN_GROWTH = 1e-6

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
    try:
        x = float(x)
    except OverflowError:  # a JSON integer beyond a float
        return None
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
    except (OSError, ValueError, RecursionError) as e:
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
    try:
        raw = p.read_bytes()
    except OSError as e:
        missing["equity"] = f"unreadable: {type(e).__name__}"
        return None
    bound = _get(result, "curves.equity_sha256")
    if isinstance(bound, str) and hashlib.sha256(raw).hexdigest() != bound:
        missing["equity"] = "equity_unbound"
        return None
    if not isinstance(bound, str):  # drawn, but said: nothing binds the file to this result
        missing["equity_binding"] = "the result names no equity sha256: the curves are not bound to it"
    try:
        eq = pd.read_parquet(p)
    except Exception as e:  # noqa: BLE001 - an unreadable file drops the curves, not the report
        missing["equity"] = f"unreadable: {type(e).__name__}"
        return None
    if not all(c in eq.columns for c in EQUITY_COLUMNS):
        missing["equity"] = "columns"
        return None
    eq = eq.reset_index(drop=True)
    try:
        for c in EQUITY_COLUMNS[1:]:
            eq[c] = pd.to_numeric(eq[c], errors="raise").astype(float)
    except (ValueError, TypeError):
        missing["equity"] = "columns"
        return None
    return eq


def _iso(x: Any) -> str:
    """A session as its ISO date (``YYYY-MM-DD``): a ``datetime.date``, a timestamp read back as
    ``datetime64`` or a string all give the journal's key."""
    iso = getattr(x, "isoformat", None)
    return (iso() if callable(iso) else str(x))[:10]


def _load_costs(d: Path, result: dict, sessions: list[str], missing: dict[str, str]):
    """The booked trading costs per equity row, streamed from the journal (only ``trades[].session``,
    ``trades[].cost``, ``hash`` and ``prev_hash`` are kept), bound by the result's ``journal.last_hash`` and
    ``journal.lines``, each line's ``prev_hash`` the previous line's ``hash`` (the chain is followed, not
    recomputed: an edit inside a line that keeps its hash is not seen; ``backtest journal check`` recomputes it)."""
    p = d / JOURNAL_FILE
    if not p.is_file():
        missing["gross_curve"] = f"no {JOURNAL_FILE}"
        return None, 0
    pos = {s: i for i, s in enumerate(sessions)}
    n = len(sessions)
    costs = np.zeros(n)
    orphans = 0
    last, lines, broken = None, 0, False
    try:
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if lines and rec.get("prev_hash") != last:
                    broken = True
                last = rec.get("hash")
                lines += 1
                for tr in rec.get("trades") or ():
                    c = _num(tr["cost"])
                    if c is None:
                        raise ValueError("a trade cost that is not a finite number")
                    i = pos.get(str(tr["session"]))
                    if i is None:
                        orphans += 1
                        i = n - 1
                    costs[i] += c
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError, RecursionError) as e:
        missing["gross_curve"] = f"unreadable journal: {type(e).__name__}"
        return None, 0
    bound = _get(result, "journal.last_hash")
    if last is None or last != bound or broken or lines != _get(result, "journal.lines"):
        missing["gross_curve"] = "journal_unbound"
        return None, 0
    return costs, orphans


def _initial_equity(d: Path, eq, missing: dict[str, str]) -> tuple[float | None, str | None]:
    a0 = _num(float(eq["attribution"].iloc[0])) if len(eq) else None
    r0 = _num(float(eq["attribution_return"].iloc[0])) if len(eq) else None
    if a0 is not None and r0 is not None and 1.0 + r0 > ROW0_MIN_GROWTH:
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


# [OURS] Relative tolerance of the journal's summed trade costs against the result's ``metrics.costs`` times the
# initial equity (a cross-check of the journal against a stored field; skipped for a bankrupt run, whose cash legs
# stop at the bankruptcy interval).
COSTS_RTOL = 1e-9


def _cross_check_costs(result: dict, costs, e0, missing: dict[str, str]):
    stored = _num(_get(result, "metrics.costs"))
    if costs is None or e0 is None or stored is None or _get(result, "decision.bankrupt") is not None:
        return costs
    total, want = float(costs.sum()), stored * e0
    if abs(total - want) > COSTS_RTOL * max(abs(want), 1e-12):
        missing["gross_curve"] = "journal_costs_differ"  # the journal's trade costs are not the run's
        return None
    return costs


def _load_run_dir(run_dir: str | Path) -> _RunDir:
    """Read a run directory (see the module docstring); raises only on a run not completed or a bad result."""
    from quant_lab.backtest.jobs import require_completed

    d = Path(run_dir)
    if not d.is_dir():
        raise QuantLabError("bad_result", f"{d.resolve().name!r} is not a directory")
    require_completed(d)
    result, sha = _load_result(d)
    missing: dict[str, str] = {}
    eq = _load_equity(d, result, missing)
    sessions = [_iso(s) for s in eq["session"]] if eq is not None else []
    costs, orphans, e0, src = None, 0, None, None
    if eq is not None and len(eq):
        costs, orphans = _load_costs(d, result, sessions, missing)
        e0, src = _initial_equity(d, eq, missing)
        costs = _cross_check_costs(result, costs, e0, missing)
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
    cash, cash_nonfinite = _compound(e0, eq["cash_return"].to_numpy(dtype=float))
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
    if cash_nonfinite:
        notes.append(f"{cash_nonfinite} session(s) with a non-finite cash return carried flat")
    if rd.costs is not None and rd.orphan_trades:
        notes.append(f"{rd.orphan_trades} trade(s) on a session without an equity row booked on the last row")
    return _Curves(list(rd.sessions), net, gross, cash, e0, b, mode if b is not None else None, ends,
                   nonfinite, rd.orphan_trades, notes)  # fmt: skip


# --- the document model ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Heading:
    level: int
    text: str


@dataclass(frozen=True)
class Para:
    text: str


@dataclass(frozen=True)
class Bullets:
    items: list[str]


@dataclass(frozen=True)
class Table:
    header: list[str]
    rows: list[list[str]]


@dataclass(frozen=True)
class Chart:
    curves: _Curves


# [OURS] Number formats (D6): significant digits of a number or a p (the plain box's 4), decimals of a
# percentage (a fraction of capital, an annual return).
SIG_DIGITS = 4
PCT_DECIMALS = 2
NA = "n/a"
NOT_REPORTED = "not reported by this run"

REASON_TEXT = {
    "rho_c_ge_1": "the persistence estimate of the predictor is at or above 1 (Amihud–Hurvich cannot correct it)",
    "independent_shifts_below_min": "the time shift has too few independent offsets",
    "finite_shifts_below_min": "the time shift has too few offsets with a finite statistic",
    "too_few_observations": "too few observations",
    "zero_variance": "the registered series does not vary",
    "null_draws_below_20": "a null leg ran with fewer than 20 usable draws (its p cannot go below 0.05)",
    "null_p_floor_above_level": "the relabelling's smallest attainable p is not below the level",
    "seed_twin_draws_missing": "the shuffle draws of an earlier run of this sheet are not stored or not usable, so the p over them cannot be formed",
    "null_draws_too_few_to_pass": "the relabelling would pass, on fewer draws than a pass needs",
    "bankrupt": "the capital fell to zero",
    "net_leg_reference_bankrupt": "the net leg's matched reference went bankrupt first",
    "net_leg_exposure_clamped": "the matched book's exposure is beyond its bound: the net leg cannot judge",
    "nulls_not_run": "no null draws were run",
    "random_text_off": "the random-text leg is off",
    "null_refused": "a null leg was refused",
    "analytic_leg_unavailable": "the corrected analytic leg is missing",
    "no_hypothesis": "the sheet registers no hypothesis",
    "not_recorded": "not recorded: the run went to no search ledger (`--ledger off`), so nothing counts the variants tried",
}
"""Plain words for the decision's ``not_enough_data``, ``degraded_reasons`` and ``disclosures`` codes; an
unknown code is printed as itself."""

COMPARED_ON_TEXT = {"gross": "gross returns (before costs)", "net": "net returns (after costs)"}
NULL_ORDER = ("main", "random_text")
COMPARISON_ORDER = ("cash", "equal_weight", "benchmark", "alpha")
COMPARISON_TEXT = {
    "cash": "cash (the net excess return)",
    "equal_weight": "the same instruments held in equal parts at the same average position",
    "benchmark": "the benchmark (active return)",
    "alpha": "alpha on the benchmark",
}
METRIC_COLUMNS = (
    ("cagr", "CAGR", "pct"),
    ("volatility", "volatility", "pct"),
    ("sharpe_naive", "Sharpe", "num"),
    ("sharpe_lo", "Sharpe (Lo)", "num"),
    ("max_drawdown", "max drawdown", "pct"),
    ("turnover_annual", "turnover a year", "num"),
    ("gross_exposure", "gross exposure", "num"),
    ("net_exposure", "net exposure", "num"),
)
COMPUTED_LATER_TEXT = (
    "This result was written before results carried their conclusion: the answer was computed later from the "
    "stored fields, with the default useful gain; the run stored fewer inputs than a new run does, so a few "
    "figures are left out."
)
STORED_CAVEAT = (
    "These p values are as stored at the run; runs recorded in the search ledger since may change the corrected "
    "p (`quant-lab backtest show RUN_DIR`, RUN_DIR this run's directory, reads it against the ledger now)."
)
STORED_CAVEAT_LEDGER = (
    "These p values are as stored at the run; runs recorded in the search ledger since may change the corrected "
    "p (`quant-lab backtest show RUN_DIR --ledger PATH`, RUN_DIR this run's directory and PATH the ledger it was "
    "recorded in, not the default one, reads it against the ledger now)."
)
OLD_LINES_TEXT = "Older technical lines, kept for the audit (the answer above replaces them):"
RESTATED_TEXT = (
    "The run stored its corrected p by an earlier route ({route}: {stored}); the answer restates it by Šidák on the "
    "stored one-sided p and count ({p}), so its status, its bar and its bound read one route."
)


def fmt_num(x: Any) -> str:
    v = _num(x)
    return NA if v is None else f"{v:.{SIG_DIGITS}g}"


def fmt_pct(x: Any) -> str:
    v = _num(x)
    return NA if v is None else f"{100.0 * v:.{PCT_DECIMALS}f}%"


def _fmt(x: Any, kind: str) -> str:
    return fmt_pct(x) if kind == "pct" else fmt_num(x)


def _s(x: Any) -> str:
    """A stored text or code as text; a number through ``fmt_num``; anything else ``n/a``."""
    if isinstance(x, str):
        return x
    if isinstance(x, bool):
        return "yes" if x else "no"
    if _num(x) is not None:
        return fmt_num(x)
    return NA


def _list(x: Any) -> list:
    return x if isinstance(x, list) else []


def _codes(x: Any) -> list[str]:
    """Codes of a list of strings or of ``{code, ...}`` mappings."""
    out = []
    for item in _list(x):
        code = item if isinstance(item, str) else _get(item, "code")
        if isinstance(code, str):
            out.append(code)
    return out


def _reason(code: str) -> str:
    text = REASON_TEXT.get(code)
    return f"{text} (`{code}`)" if text else f"`{code}`"


def _sheet_title(r: dict) -> str:
    for path in ("sheet.label", "sheet.id"):
        v = _get(r, path)
        if isinstance(v, str) and v.strip():
            return v
    return "backtest run"


class _Sections:
    def __init__(self, rd: _RunDir):
        self.rd, self.r = rd, rd.result
        self.missing: dict[str, str] = dict(rd.missing)
        self.blocks: list[Any] = []

    def add(self, *blocks: Any) -> None:
        self.blocks.extend(blocks)

    def absent(self, code: str, heading: str) -> None:
        self.missing.setdefault(code, NOT_REPORTED)
        self.add(Heading(2, heading), Para(f"{heading}: {NOT_REPORTED}."))

    @cached_property
    def brief(self) -> tuple[str, list[list[str]], list[str]] | str | None:
        """What the recap said of the run, a reason it cannot be restated, or None for a sheet without a ``brief``."""
        from quant_lab.brief import report_section

        try:
            return report_section(self.rd.path)
        except Exception as e:  # noqa: BLE001 - a sheet or a result it cannot read drops the section, not the report
            return f"the sheet cannot be restated: {type(e).__name__}"

    # 1
    def header(self) -> None:
        r = self.r
        self.add(Heading(1, f"Backtest report: {_sheet_title(r)}"), Para(self._status_line()))
        q = _get(r, "sheet.question")
        if isinstance(q, str):
            self.add(Para(f"Question: {q}"))
        if self.brief is None:
            self.identity()

    def identity(self) -> None:
        """What names this run: after the title, or, for a person who came with an idea (a ``brief``), at the end."""
        r = self.r
        if self.brief is not None:
            self.add(Heading(2, "How to find this run again"))
        self.add(
            Table(
                ["", ""],
                [
                    ["sheet", f"{_s(_get(r, 'sheet.id'))} (hash {_s(_get(r, 'sheet.sheet_hash'))[:12]})"],
                    ["run", f"{_s(_get(r, 'run_id'))}, {_s(_get(r, 'label'))}, created {_s(_get(r, 'created_at'))}"],
                    ["result.json sha256", self.rd.result_sha256],
                    ["period", (f"{_s(_get(r, 'period.first_session'))} to {_s(_get(r, 'period.last_session'))}: "
                               f"{_s(_get(r, 'period.sessions'))} sessions, {_s(_get(r, 'period.decisions'))} decisions")],
                ],
            )
        )  # fmt: skip

    def _status_line(self) -> str:
        """One line under the title from stored fields (finding 13 of 2026-12-23): a failed look-ahead test, a
        journal that fails its check, a bankruptcy and the degraded reasons say "cannot answer" before any figure;
        else the run is exploratory, with the look-ahead test and the journal check as stored."""
        from quant_lab.backtest.conclusion import NULL_REASONS

        r = self.r
        look = _get(r, "lookahead_test.status")
        ok = _get(r, "journal.check.ok")
        dec = _get(r, "decision")
        dec = dec if isinstance(dec, Mapping) else {}
        core, shuffle = [], []
        if look == "failed":
            core.append("the look-ahead test failed: the model read data from after its decisions")
        if ok is False:
            core.append("the journal fails its own check")
        bk = dec.get("bankrupt")
        said_bk = bool(bk)  # as status_of reads it
        if said_bk and isinstance(bk, Mapping):
            core.append(f"the book went bankrupt on {_s(bk.get('session'))}")
        elif said_bk:
            core.append("the book went bankrupt (its session not reported)")
        if not dec:
            core.append(REASON_TEXT.get("evaluation_not_run", "the evaluation did not run"))
        reasons = dec.get("degraded_reasons") if "degraded_reasons" in dec else dec.get("not_enough_data")
        for code in _codes(reasons):
            if code == "bankrupt" and said_bk:
                continue
            text = REASON_TEXT.get(code, code.replace("_", " "))
            (shuffle if code in NULL_REASONS else core).append(text)
        if core:
            return "Status: cannot answer: " + "; ".join(core + shuffle) + "."
        looked = {"passed": "the look-ahead test passed", "vacuous": "the look-ahead test tested no decision",
                  "not_run": "the look-ahead test was not run"}.get(look if isinstance(look, str) else "",
                                                                    "the look-ahead test: not reported")  # fmt: skip
        journal = ("the journal check passed" if ok is True
                   else "the journal check: not reported" if ok is None or ok is not False else "")  # fmt: skip
        tail = "; ".join(x for x in (looked, journal) if x)
        if shuffle:
            tail += "; the shuffle test could not run fully: " + "; ".join(shuffle)
        return f"Status: exploratory, no verdict; {tail}."

    # 1 bis
    def asked(self) -> None:
        """What was tested, as the recap says it; only for a sheet with a ``brief``."""
        said = self.brief
        if said is None:
            return
        self.add(Heading(2, "What was tested"))
        if isinstance(said, str):
            self.missing.setdefault("brief", said)
            self.add(Para(f"Not shown: {said}."))
            return
        sentence, rows, notes = said
        self.add(Para(sentence))
        if any(what == "Economic reason" and choice == "none given" for what, choice, _ in rows):
            self.add(Para("Run without an economic reason."))
        self.add(Table(["", "Choice", "Decided by"], rows))
        if notes:
            self.add(Para("About the data:"), Bullets(notes))

    # 2
    def _conclusion(self) -> tuple[Mapping | None, str | None]:
        """The result's ``conclusion`` block, or one computed from the stored fields for a result written before
        it (``computed_later``); ``(None, reason)`` when neither works. A ``conclusion`` that is stored
        but not a mapping is not recomputed: the result claims one, and another would not be the run's."""
        stored = self.r.get("conclusion")
        if isinstance(stored, Mapping):
            return stored, None
        if stored is not None:
            return None, f"stored as {type(stored).__name__}, not a block"
        try:
            from quant_lab.backtest import conclusion_of

            return conclusion_of(self.r), None
        except Exception as e:  # noqa: BLE001 - a result the conclusion cannot read drops the section, not the report
            return None, f"cannot be computed from the stored fields: {type(e).__name__}"

    def answer(self) -> None:
        c, why_not = self._conclusion()
        if c is None:
            self.missing.setdefault("conclusion", why_not or NOT_REPORTED)
            self.add(Heading(2, "The answer"), Para(f"The answer: {NOT_REPORTED}."))
            return
        self.add(Heading(2, "The answer"))
        gain, text = _get(c, "gain.text"), c.get("text")
        if not isinstance(gain, str) or not isinstance(text, str):
            self.missing.setdefault("conclusion", "the block has no gain line or no conclusion sentence")
        gain_line = gain if isinstance(gain, str) else f"Does it gain: {NOT_REPORTED}."
        end = text if isinstance(text, str) else f"Can we conclude: {NOT_REPORTED}."
        from quant_lab.backtest.conclusion import conclusion_text_of, gain_questions_of

        questions, rebuilt = gain_questions_of(self.r, c)
        end = conclusion_text_of(self.r, c) or end
        if self.brief is None:
            if rebuilt:
                self.add(*(Para(_s(f"{x['question']} {x['text']}")) for x in questions), Para(_s(rebuilt)))
            else:
                self.add(Para(gain_line))
            self.add(Para(end))
        else:
            for x in questions or [{"question": "Does it gain?", "text": gain_line}]:
                self.add(Heading(3, _s(x["question"])), Para(_s(x["text"])))
            if rebuilt:
                self.add(Para(_s(rebuilt)))
            self.add(Heading(3, "Can we conclude?"), Para(end))
        why = c.get("why")
        if isinstance(why, str):
            self.add(Para(f"Why: {why}"))
        items = []
        for a in _list(c.get("next")):
            action = _get(a, "action")
            if not isinstance(action, str):
                continue
            if isinstance(plain := _get(a, "plain"), str):
                items.append(plain)
                continue
            field_ = _get(a, "field")  # written before steps had their plain sentence
            reason = _get(a, "why")
            items.append(action + (f" (`{field_}`)" if isinstance(field_, str) else "")
                         + (f": {reason}" if isinstance(reason, str) else ""))  # fmt: skip
        if items:
            self.add(Para("What a next step could be:"), Bullets(items))
        if c.get("computed_later") is True:
            self.add(Para(COMPUTED_LATER_TEXT))
        restated = _get(c, "numbers.corrected_p_restated_from")
        if isinstance(restated, Mapping):
            self.add(Para(RESTATED_TEXT.format(route=_s(restated.get("correction")),
                                               stored=fmt_num(restated.get("stored_p")),
                                               p=fmt_num(_get(c, "numbers.corrected_p")))))  # fmt: skip

    # 3
    def plain(self) -> None:
        p = _get(self.r, "plain")
        if not isinstance(p, Mapping):
            return self.absent("plain", "In plain words")
        self.add(Heading(2, "In plain words"), Para("The run's own plain-language box, as written."))
        items, old = [], []
        for key, label in (
            ("gain_text", "gain"),
            ("conclusion_text", "conclusion"),
            ("answer", "answer"),
            ("confidence", "confidence"),
            ("null_text", "null test"),
            ("mde_text", "smallest detectable effect"),
            ("n_variants", None),
            ("costs_text", "costs"),
            ("exits_text", "exits"),
            ("lookahead", None),
        ):
            v = p.get(key)
            if isinstance(v, str):
                (items if key in ("gain_text", "conclusion_text") else old).append(
                    v if label is None else f"{label}: {v}"
                )
        if items:
            self.add(Bullets(items))
        if old:  # m4 of #16: the lines written before results carried their answer, apart from it
            self.add(Para(OLD_LINES_TEXT), Bullets(old))
        dont = [x for x in _list(p.get("what_it_does_not_show")) if isinstance(x, str)]
        if dont:
            self.add(Para("What this run does not show:"), Bullets(dont))

    # 4
    def _route(self) -> str:
        r = self.r
        corr = _get(r, "decision.correction")
        leg = _get(r, "decision.analytic_leg")
        codes = set(_codes(_get(r, "disclosures"))) | set(_codes(_get(r, "decision.disclosures")))
        name = "probabilistic" if _get(r, "search.dsr.label") == "psr" else "deflated"
        judges = isinstance(_get(r, "net_leg.judged"), Mapping)
        if corr == "dsr":
            route = (f"1 − the {name} Sharpe ratio ({name[0].upper()}SR {fmt_num(_get(r, 'decision.dsr'))}; a result "
                     "written before the Šidák route)")  # fmt: skip
        elif corr == "sidak":
            if leg == "net_leg":
                n = _get(r, "net_leg.n_trials")
                route = f"Šidák over {_s(n)} variant{'s' if _num(n) != 1 else ''}"
            elif "net_leg_sidak_full_n" in codes:
                n = _get(r, "net_leg.n_trials", _get(r, "search.trials.n"))
                route = (f"Šidák over the family's {_s(n)} variant{'s' if _num(n) != 1 else ''} (the plain leg of a "
                         "long-biased book)")  # fmt: skip
            elif isinstance(_get(r, "search.trials"), Mapping):
                route = f"Šidák over N_eff {fmt_num(_get(r, 'search.trials.n_eff'))}"
            elif _get(r, "search") is not None and _get(r, "search.counts") is None:
                route = "Šidák over N_eff 1 (the run is in no search ledger)"
            else:
                route = f"Šidák over N_eff {fmt_num(_get(r, 'search.dsr.n_eff'))}"
            wide = _get(r, "search.ledger_wide")
            if isinstance(wide, Mapping):
                what = "variants" if wide.get("counts") == "variants" else "N_eff"
                route += (f"; over the whole ledger: {what} {fmt_num(wide.get('n_eff'))}, corrected p "
                          f"{fmt_num(wide.get('corrected_p'))}")  # fmt: skip
            dsr = _get(r, "decision.dsr", _get(r, "search.dsr.dsr"))
            if (
                leg != "net_leg" and _num(dsr) is not None
            ):  # the DSR is the registered leg's, never the net leg's
                route += f"; the {name} Sharpe ratio {fmt_num(dsr)} is shown as an indication"
        elif corr == "none":
            route = "no correction"
        else:
            route = f"`{_s(corr)}`"
        if leg == "net_leg" and judges:
            route += "; judged against the matched book (the net leg)"
        elif leg == "net_leg":
            route += "; the net leg is the analytic leg and cannot judge: no corrected p"
        elif isinstance(leg, str) and leg != "registered":
            route += f"; analytic leg `{leg}`"
        return route

    def decision(self) -> None:
        r = self.r
        dec = _get(r, "decision")
        if not isinstance(dec, Mapping):
            return self.absent("decision", "The decision")
        self.add(Heading(2, "The decision"))
        verdict = dec.get("verdict")
        tail = "" if isinstance(verdict, str) else "; it gives no verdict"
        self.add(Para(f"Rule: {_s(dec.get('rule'))}. The run states the rule's two components below{tail}."))
        items = [
            f"corrected analytic p {fmt_num(dec.get('analytic_p_corrected'))}, by {self._route()}",
            (
                f"null p {fmt_num(dec.get('null_p'))} (the largest p of the null legs run, each on the statistic it "
                "compares, below)"
            ),
            (
                f"the run can be judged by the rule (attainable): {_s(dec.get('attainable'))}; this says the data can "
                "answer, not that the rule is met"
            ),
        ]
        items.append(
            f"verdict: {verdict}" if isinstance(verdict, str) else f"no verdict: {_s(dec.get('reason'))}"
        )
        self.add(Bullets(items))
        reasons = list(
            dict.fromkeys(_codes(dec.get("not_enough_data")) + _codes(dec.get("degraded_reasons")))
        )
        if reasons:
            self.add(Para("Why it cannot answer:"), Bullets([_reason(c) for c in reasons]))
        notes = _codes(dec.get("disclosures"))
        if notes:
            lead = "The decision's disclosures" + (
                " (they bear on attainable):" if dec.get("attainable") is False else ":"
            )
            self.add(Para(lead), Bullets([_reason(c) for c in notes]))
        self.nulls()
        codes = set(_codes(_get(r, "disclosures")))
        self.add(Para(STORED_CAVEAT_LEDGER if "ledger_not_default" in codes else STORED_CAVEAT))

    def nulls(self) -> None:
        nulls = _get(self.r, "nulls")
        if not isinstance(nulls, Mapping):
            self.missing.setdefault("nulls", NOT_REPORTED)
            self.add(Para(f"Null legs: {NOT_REPORTED}."))
            return
        keys = [k for k in NULL_ORDER if k in nulls] + sorted(k for k in nulls if k not in NULL_ORDER)
        items = []
        for k in keys:
            leg = nulls[k]
            if not isinstance(leg, Mapping):
                items.append(f"{k}: not run")
                continue
            on = leg.get("compared_on")
            on_text = COMPARED_ON_TEXT.get(on, on) if isinstance(on, str) else _s(on)
            text = f"{k} ({_s(leg.get('kind'))}, {_s(leg.get('status'))}): p {fmt_num(leg.get('p'))} compared on {on_text}"
            if on == "gross" or _num(leg.get("p_net")) is not None:
                text += f"; net p {fmt_num(leg.get('p_net'))}"
            text += f"; {_s(leg.get('n_used'))} usable draws of {_s(leg.get('draws'))}"
            items.append(text)
        self.add(Para("Null legs:"), Bullets(items or ["none"]))

    # 5
    def curves(self) -> None:
        self.add(Heading(2, "Equity curves"))
        c = _curves(self.rd)
        if c is None:
            why = "; ".join(
                f"{k}: {v}" for k, v in self.rd.missing.items() if k in ("equity", "initial_equity")
            )
            self.missing.setdefault("curves", why or NOT_REPORTED)
            self.add(Para(f"Curves not drawn ({why or NOT_REPORTED})."))
        else:
            self.add(Chart(c))
            if c.gross is None:
                self.add(Para(f"No gross curve: {self.rd.missing.get('gross_curve', NOT_REPORTED)}."))
            for n in c.notes:
                self.add(Para(n[0].upper() + n[1:] + "."))
            if c.bankrupt_row is not None:
                self.add(Para(f"Bankrupt on {c.sessions[c.bankrupt_row]} ({c.bankrupt_mode})."))
            ok = _get(self.r, "journal.check.ok")
            if c.gross is not None and ok is not None:
                self.add(Para(f"The journal's own check at the run: {_s(ok)}."))
        r = self.r
        rows = []
        if c is not None:
            rows.append(["net (attribution), last session", fmt_num(c.net[-1])])
            g = (
                c.gross[c.gross_ends_at if c.gross_ends_at is not None else -1]
                if c.gross is not None
                else None
            )
            rows.append(["gross, last session drawn", fmt_num(g)])
            rows.append(["cash, last session", fmt_num(c.cash[-1])])
        rows += [
            ["booking, final (as stored)", fmt_num(_get(r, "curves.booking_final"))],
            ["attribution, final (as stored)", fmt_num(_get(r, "curves.attribution_final"))],
            ["booking − attribution gap, final / largest", (f"{fmt_num(_get(r, 'curves.gap.final'))} / "
                                                           f"{fmt_num(_get(r, 'curves.gap.max_abs'))}")],
            ["first-release gap, final / largest", (f"{fmt_num(_get(r, 'curves.first_release_gap.final'))} / "
                                                   f"{fmt_num(_get(r, 'curves.first_release_gap.max_abs'))}")],
        ]  # fmt: skip
        self.add(Table(["curve", "value"], rows))
        if c is not None:
            pts = curve_points(c)
            self.add(
                Para("The curves at the first session, each year's last session and the last session:"),
                Table(["session", "net", "gross", "cash"],
                      [[s, fmt_num(n), fmt_num(g), fmt_num(k)] for s, n, g, k in pts]),
            )  # fmt: skip

    # 6
    def side_by_side(self) -> None:
        r = self.r
        self.add(Heading(2, "Side by side"))
        comp = _get(r, "comparisons")
        if isinstance(comp, Mapping):
            keys = [k for k in COMPARISON_ORDER if k in comp] + sorted(
                k for k in comp if k not in COMPARISON_ORDER
            )
            rows = []
            for k in keys:
                c = comp[k] if isinstance(comp[k], Mapping) else {}
                note = c.get("note") if isinstance(c.get("note"), str) else c.get("reason")
                rows.append([COMPARISON_TEXT.get(k, k), fmt_num(c.get("estimate")), fmt_num(c.get("t")),
                             fmt_num(c.get("p_one_sided")), _s(c.get("n")), _s(c.get("exposure")), _s(note)])  # fmt: skip
            self.add(
                Para("The strategy against each reference, as stored: the estimate per session (the mean return over "
                     "the reference; alpha for the alpha row), uncorrected, against 0 in the stored direction "
                     f"({_s(_get(comp, 'cash.direction'))}); indications, the decision above is the test's."),
                Table(["against", "estimate per session", "t", "one-sided p", "n", "exposure", "note"], rows),
            )  # fmt: skip
        else:
            self.missing.setdefault("comparisons", NOT_REPORTED)
            self.add(Para(f"Comparisons: {NOT_REPORTED}."))
        rows = []
        m = _get(r, "metrics")
        if isinstance(m, Mapping):
            rows.append(["the strategy", *(_fmt(m.get(k), kind) for k, _, kind in METRIC_COLUMNS), ""])
        else:
            self.missing.setdefault("metrics", NOT_REPORTED)
        baselines = _list(_get(r, "baselines"))
        for b in baselines:
            if not isinstance(b, Mapping):
                continue
            bm = b.get("metrics") if isinstance(b.get("metrics"), Mapping) else {}
            note = "; ".join(x for x in (b.get("note"), f"bankrupt {b['bankrupt']}" if isinstance(b.get("bankrupt"), str)
                                         else None) if isinstance(x, str))  # fmt: skip
            rows.append([_s(b.get("name")), *(_fmt(bm.get(k), kind) for k, _, kind in METRIC_COLUMNS), note])
        self.add(Table(["book", *(label for _, label, _ in METRIC_COLUMNS), "note"], rows))
        if not baselines:
            self.add(Para("No baseline reported."))
        self.add(Para("The benchmark's and the matched book's curves are not in the run directory: they are "
                      "compared in these tables only."))  # fmt: skip

    # 7
    def costs(self) -> None:
        c = _get(self.r, "costs")
        if not isinstance(c, Mapping):
            return self.absent("costs", "Costs")
        self.add(Heading(2, "Costs"))
        if isinstance(c.get("text"), str):
            self.add(Para(c["text"] + "."))
        loses = c.get("loses_before_costs") is True

        def be(x: Any) -> str:
            return "none (loses to cash before costs)" if loses else fmt_num(x)

        declared = c.get("declared_bp")
        declared_text = (
            ", ".join(f"{k} {fmt_num(v)} bp" for k, v in declared.items())
            if isinstance(declared, Mapping)
            else NA
        )
        self.add(
            Table(
                ["", ""],
                [
                    ["break-even cost, bp of the traded value", be(c.get("break_even_bp"))],
                    ["break-even multiple of the declared costs", be(c.get("break_even_multiple"))],
                    ["declared costs", declared_text or "none"],
                    ["loses to cash before costs", _s(c.get("loses_before_costs"))],
                ],
            )
        )
        net_at = c.get("net_at")
        if isinstance(net_at, Mapping):
            rows = []
            for k, v in net_at.items():
                v = v if isinstance(v, Mapping) else {}
                rows.append([_s(k), fmt_num(v.get("mean")), fmt_pct(v.get("annual")), fmt_num(v.get("t")),
                             fmt_num(v.get("p_one_sided"))])  # fmt: skip
            self.add(
                Para("The mean excess over cash at multiples of the declared costs (first order: the sizing does "
                     "not follow the scaled costs):"),
                Table(["costs", "mean per session", "a year (mean × 252, not compounded)", "t", "one-sided p"], rows),
            )  # fmt: skip
        m = _get(self.r, "metrics")
        if isinstance(m, Mapping):
            self.add(
                Para("Cash legs over the initial equity:"),
                Table(["costs paid", "financing paid", "borrow paid", "interest earned"],
                      [[fmt_pct(m.get(k)) for k in ("costs", "financing", "borrow", "interest")]]),
            )  # fmt: skip

    # 8
    def exposure(self) -> None:
        r = self.r
        e, nl = _get(r, "exposure"), _get(r, "net_leg")
        self.add(Heading(2, "Exposure and the net leg"))
        if isinstance(e, Mapping):
            self.add(
                Table(["exposure (field as stored)", "value"], [[str(k), _s(v)] for k, v in e.items() if not isinstance(v, Mapping | list)])
            )  # fmt: skip
        else:
            self.missing.setdefault("exposure", NOT_REPORTED)
            self.add(Para(f"Exposure: {NOT_REPORTED}."))
        if not isinstance(nl, Mapping):
            self.missing.setdefault("net_leg", NOT_REPORTED)
            self.add(Para(f"Net leg: {NOT_REPORTED}."))
            return
        g = _num(nl.get("gap"))
        gap, thr, against = (
            fmt_num(None if g is None else abs(g)),
            fmt_num(nl.get("threshold")),
            _s(nl.get("against")),
        )
        judged = nl.get("judged")
        if isinstance(judged, Mapping):
            text = (f"The net leg judges: |gap| {gap} beyond the threshold {thr}, against {against}: t "
                    f"{fmt_num(judged.get('t'))}, one-sided p {fmt_num(judged.get('p_one_sided'))}, corrected p "
                    f"{fmt_num(nl.get('corrected_p'))} ({_s(nl.get('correction'))} over {_s(nl.get('n_trials'))}).")  # fmt: skip
            codes = _codes(judged.get("disclosures"))
            if codes:
                text += " Its disclosures: " + ", ".join(f"`{c}`" for c in codes) + "."
        elif _get(r, "decision.analytic_leg") == "net_leg":
            text = f"The net leg cannot judge (|gap| {gap}, threshold {thr})"
            text += ": the exposure is clamped." if nl.get("clamped") is True else "."
        else:
            text = f"The net leg does not judge (against {against}): |gap| {gap}, threshold {thr}."
        self.add(Para(text))
        ref = nl.get("reference_bankrupt")
        if ref is not None:
            self.add(
                Para(
                    f"The net leg's reference went bankrupt: {_s(ref) if not isinstance(ref, Mapping) else json.dumps(ref, default=str)}."
                )
            )

    # 9
    def bankruptcy(self) -> None:
        dec = _get(self.r, "decision")
        self.add(Heading(2, "Bankruptcy and ruin"))
        if not isinstance(dec, Mapping):
            self.add(Para(f"Bankruptcy: {NOT_REPORTED}."))
            return
        b = dec.get("bankrupt")
        if isinstance(b, Mapping):
            self.add(Para(f"The capital fell to zero: bankrupt on {_s(b.get('session'))} (mode {_s(b.get('mode'))}); "
                          f"raw final attribution equity {fmt_num(b.get('raw_final_attribution'))}."))  # fmt: skip
        else:
            self.add(Para("The capital never fell to zero."))
        ruin = dec.get("ruin")
        if isinstance(ruin, Mapping):
            self.add(Para(f"Ruin level reached on {_s(ruin.get('session'))}: drawdown {fmt_pct(ruin.get('drawdown'))} "
                          f"(level {fmt_pct(ruin.get('level'))})."))  # fmt: skip

    def exits(self) -> None:
        names = _list(_get(self.r, "exits.names"))
        if not names:  # no table of exits, or no share left: the plain box says it
            return
        rows = [
            [_s(x.get("entity")), _s(x.get("side")), _s(x.get("last_price")), _s(x.get("booked")),
             str(x.get("case", NA)).replace("_", " "), fmt_pct(x.get("return")), _s(x.get("source")),
             "prices came back" if x.get("reversed") else ""]
            for x in names if isinstance(x, Mapping)
        ]  # fmt: skip
        self.add(Heading(2, "Shares that left the market"),
                 Para("Each exit booked under the sheet's table of exits. Measured returns are the table's; assumed, "
                      "unknown and no row are the sheet's assumption, a guess."),
                 Table(["share", "side", "last price", "booked", "case", "return", "source", ""], rows))  # fmt: skip

    # 10
    def disclosures(self) -> None:
        r = self.r
        self.add(Heading(2, "Disclosures and warnings"))
        items = []
        for d in _list(_get(r, "disclosures")):
            if isinstance(d, Mapping) and isinstance(d.get("code"), str):
                items.append(f"`{d['code']}`: {_s(d.get('message'))}")
            elif isinstance(d, str):
                items.append(f"`{d}`")
        for w in _list(_get(r, "warnings")):
            items.append(f"warning: {w if isinstance(w, str) else json.dumps(w, default=str)}")
        self.add(Bullets(items) if items else Para("None."))

    # 11
    def facts(self) -> None:
        r = self.r
        pk = _get(r, "environment.packages")
        rows = [
            ["look-ahead test", _s(_get(r, "lookahead_test.box"))],
            ["journal check at the run", f"ok {_s(_get(r, 'journal.check.ok'))}, {_s(_get(r, 'journal.lines'))} lines"],
            ["data snapshot", _s(_get(r, "data_fingerprint.snapshot_id"))],
            ["search ledger", (f"run {_s(_get(r, 'ledger.run_id'))}, completion entry {_s(_get(r, 'ledger.prefix_hash'))}"
                               if isinstance(_get(r, "ledger"), Mapping) else "not recorded in this result")],
            ["model", f"{_s(_get(r, 'model.name'))} {_s(_get(r, 'model.version'))}: {_s(_get(r, 'model.card.disclosure'))}"],
            ["packages", ", ".join(f"{k} {v}" for k, v in pk.items()) if isinstance(pk, Mapping) else NA],
        ]  # fmt: skip
        self.add(Heading(2, "Run facts"), Table(["", ""], rows))


def _build_report(rd: _RunDir) -> tuple[list[Any], dict[str, str]]:
    """The report's blocks and ``missing`` (code → reason: what the run directory could not fill)."""
    s = _Sections(rd)
    for section in (s.header, s.asked, s.answer, s.plain, s.decision, s.curves, s.side_by_side, s.costs, s.exposure, s.exits, s.bankruptcy,
                    s.disclosures, s.facts):  # fmt: skip
        section()
    if s.brief is not None:
        s.identity()
    return s.blocks, s.missing


def curve_points(c: _Curves) -> list[tuple[str, float, float | None, float]]:
    """The curves at the first session, each calendar year's last session and the last session."""
    idx = [0]
    for i in range(1, len(c.sessions)):
        if c.sessions[i][:4] != c.sessions[i - 1][:4]:
            idx.append(i - 1)
    idx.append(len(c.sessions) - 1)
    idx = sorted(set(idx))
    g = c.gross
    return [
        (c.sessions[i], float(c.net[i]), None if g is None else float(g[i]), float(c.cash[i])) for i in idx
    ]


# --- renderers -------------------------------------------------------------------------------------------


def _md_cell(x: str) -> str:
    return _md_text(x).replace("|", "\\|")


def _md_text(x: str) -> str:
    """One line of Markdown prose: newlines collapsed (a stored string cannot open a heading, a list or a block)
    a ``<`` that could open a tag escaped (no raw HTML; ``p < 0.05`` stays as written), ``[``, ``]`` and ``!``
    backslash-escaped (no link or image) and a leading block marker escaped (no heading, list, quote, fence or
    rule)."""
    s = re.sub(r"<(?=[A-Za-z/!?])", "&lt;", " ".join(x.split()))
    s = re.sub(r"([\[\]!])", r"\\\1", s)
    m = _ORDERED.match(s)
    if m:  # an ordered-list marker: the backslash goes before its delimiter
        return m.group(1) + "\\" + s[len(m.group(1)) :]
    return _BLOCK.sub(r"\\\1", s)


# a line that Markdown would read as a block: a heading, a quote, a list item (a marker then a space, or alone), a
# fence or a rule; a number ("2.274", "-0.5") or a code span stays as written
_BLOCK = re.compile(r"^(#{1,6}(?=\s|$)|>|[-+*](?=\s|$)|```|~~~|[-*_=](?=(?:\s*[-*_=]){2,}\s*$))")
_ORDERED = re.compile(
    r"^(\d+)(?=[.)](?:\s|$))"
)  # an ordered-list marker: digits, then "." or ")" and a space


def to_markdown(blocks: list[Any]) -> str:
    out: list[str] = []
    for b in blocks:
        if isinstance(b, Heading):
            out.append(f"{'#' * b.level} {_md_text(b.text)}")
        elif isinstance(b, Para):
            out.append(_md_text(b.text))
        elif isinstance(b, Bullets):
            out.append("\n".join(f"- {_md_text(x)}" for x in b.items))
        elif isinstance(b, Table):
            head = [_md_cell(h) for h in b.header]
            lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
            lines += ["| " + " | ".join(_md_cell(c) for c in row) + " |" for row in b.rows]
            out.append("\n".join(lines))
        elif isinstance(b, Chart):
            continue  # Markdown has no chart: the curve table follows it
    return "\n\n".join(out) + "\n"


# Series colours (light, dark): the first three categorical slots of the reference palette, validated together.
SERIES = (
    ("net", "net", "#257de0", "#338ced"),
    ("gross", "gross", "#f47230", "#e76624"),
    ("cash", "cash", "#00b894", "#00a888"),
)

_CSS = """
:root { --surface: #ffffff; --text: #191919; --muted: #666666; --grid: #e6e6e6;
  --net: #257de0; --gross: #f47230; --cash: #00b894; }
@media (prefers-color-scheme: dark) { :root { --surface: #191919; --text: #efefef; --muted: #9c9c9c;
  --grid: #383838; --net: #338ced; --gross: #e76624; --cash: #00a888; } }
body { background: var(--surface); color: var(--text); font: 15px/1.5 system-ui, -apple-system, "Segoe UI",
  sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1rem; }
h1 { font-size: 1.6rem; } h2 { font-size: 1.2rem; margin-top: 2rem; border-bottom: 1px solid var(--grid); }
table { border-collapse: collapse; margin: .5rem 0 1rem; font-variant-numeric: tabular-nums; }
th, td { border-bottom: 1px solid var(--grid); padding: .25rem .6rem; text-align: left; vertical-align: top; }
th { color: var(--muted); font-weight: 600; }
code { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: .9em; }
svg text { fill: var(--muted); font: 12px system-ui, sans-serif; }
svg .label { fill: var(--text); }
.legend span { margin-right: 1rem; } .legend i { display: inline-block; width: 1.2rem; height: 2px;
  vertical-align: middle; margin-right: .3rem; }
"""


def _inline(text: str) -> str:
    """Escape, then render `code` spans."""
    parts = html_escape(text).split("`")
    return "".join(f"<code>{p}</code>" if i % 2 else p for i, p in enumerate(parts))


def html_escape(x: str) -> str:
    import html

    return html.escape(x, quote=True)


def svg_chart(c: _Curves, width: int = 720, height: int = 320) -> str:
    """One inline SVG: the net, gross and cash curves on one linear axis, a direct label at each line's end, the
    yearly ticks and, when the run went bankrupt, a dashed rule at that session. No script, no external asset."""
    left, right, top, bottom = 56, 120, 12, 28
    w, h = width - left - right, height - top - bottom
    series = [(k, label, getattr(c, k)) for k, label, _, _ in SERIES if getattr(c, k) is not None]
    finite = np.concatenate([v[np.isfinite(v)] for _, _, v in series]) if series else np.zeros(1)
    lo, hi = float(finite.min()), float(finite.max())
    if hi - lo < 1e-12:
        lo, hi = lo - 0.5, hi + 0.5
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    n = len(c.sessions)

    def x(i: int) -> float:
        return left + (w * i / (n - 1) if n > 1 else w / 2)

    def y(v: float) -> float:
        return top + h * (hi - v) / (hi - lo)

    out = [(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
           f'height="{height}" role="img" aria-label="equity curves: net, gross and cash">')]  # fmt: skip
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        out.append(
            f'<line x1="{left}" x2="{left + w}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="var(--grid)"/>'
        )
        out.append(f'<text x="{left - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v:.3g}</text>')
    for i in range(1, n):
        if c.sessions[i][:4] != c.sessions[i - 1][:4]:
            out.append(
                f'<text x="{x(i):.1f}" y="{height - 8}" text-anchor="middle">{html_escape(c.sessions[i][:4])}</text>'
            )
    if c.bankrupt_row is not None:
        bx = x(c.bankrupt_row)
        out.append(f'<line x1="{bx:.1f}" x2="{bx:.1f}" y1="{top}" y2="{top + h}" stroke="var(--muted)" '
                   'stroke-dasharray="4 3"/>')  # fmt: skip
        out.append(f'<text class="label" x="{bx + 4:.1f}" y="{top + 12}">'
                   f"bankrupt {html_escape(c.sessions[c.bankrupt_row])}</text>")  # fmt: skip
    ends: list[tuple[float, str, str]] = []
    for key, label, v in series:
        pts = " ".join(f"{x(i):.1f},{y(float(v[i])):.1f}" for i in range(n) if np.isfinite(v[i]))
        out.append(f'<polyline fill="none" stroke="var(--{key})" stroke-width="2" stroke-linejoin="round" '
                   f'points="{pts}"><title>{label}</title></polyline>')  # fmt: skip
        last = int(np.flatnonzero(np.isfinite(v))[-1]) if np.isfinite(v).any() else None
        if last is not None:
            ends.append((y(float(v[last])), label, f"{float(v[last]):.4g}"))
    ends.sort()
    prev = -1e9
    for yy, label, val in ends:  # direct labels at the right edge, nudged apart
        yy = max(yy, prev + 14)
        prev = yy
        out.append(
            f'<text class="label" x="{left + w + 6}" y="{yy + 4:.1f}">{html_escape(label)} {val}</text>'
        )
    out.append("</svg>")
    return "\n".join(out)


def _html_table(t: Table) -> str:
    head = "".join(f"<th>{_inline(h)}</th>" for h in t.header) if any(t.header) else ""
    rows = "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in row) + "</tr>" for row in t.rows)
    return f"<table>{f'<thead><tr>{head}</tr></thead>' if head else ''}<tbody>{rows}</tbody></table>"


def to_html(blocks: list[Any], title: str) -> str:
    body: list[str] = []
    for b in blocks:
        if isinstance(b, Heading):
            body.append(f"<h{b.level}>{_inline(b.text)}</h{b.level}>")
        elif isinstance(b, Para):
            body.append(f"<p>{_inline(b.text)}</p>")
        elif isinstance(b, Bullets):
            body.append("<ul>" + "".join(f"<li>{_inline(x)}</li>" for x in b.items) + "</ul>")
        elif isinstance(b, Table):
            body.append(_html_table(b))
        elif isinstance(b, Chart):
            legend = "".join(
                f'<span><i style="background: var(--{k})"></i>{label}</span>'
                for k, label, _, _ in SERIES
                if getattr(b.curves, k) is not None
            )
            body.append(
                f'<figure>{svg_chart(b.curves)}<figcaption class="legend">{legend}</figcaption></figure>'
            )
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html_escape(title)}</title>\n<style>{_CSS}</style>\n</head>\n<body>\n"
        + "\n".join(body)
        + "\n</body>\n</html>\n"
    )


# --- entry points ----------------------------------------------------------------------------------------

FORMATS = ("md", "html")
REPORT_STEM = "backtest-report"
# [OURS] The run id's first characters in the report's file name (D2): a rerun into the same directory leaves the
# earlier report under its own run id, never under the new run's.
RUN_ID_CHARS = 12


def backtest_report_name(run_id: str | None, fmt: str) -> str:
    """``backtest-report-<run id's first 12 characters>.<md|html>``; ``backtest-report.<ext>`` without a run id."""
    if fmt not in FORMATS:
        raise QuantLabError("bad_option", f"report format {fmt!r}: one of {list(FORMATS)}")
    safe = re.sub(r"[^A-Za-z0-9_-]", "", run_id)[:RUN_ID_CHARS] if isinstance(run_id, str) else ""
    tag = f"-{safe}" if safe.strip("-_") else ""
    return f"{REPORT_STEM}{tag}.{fmt}"


def _title(rd: _RunDir) -> str:
    return f"Backtest report: {_sheet_title(rd.result)}"


def _render(rd: _RunDir, fmt: str) -> tuple[str, dict[str, str]]:
    if fmt not in FORMATS:
        raise QuantLabError("bad_option", f"report format {fmt!r}: one of {list(FORMATS)}")
    blocks, missing = _build_report(rd)
    return (to_markdown(blocks) if fmt == "md" else to_html(blocks, _title(rd))), missing


def render_backtest_report(run_dir: str | Path, fmt: str = "md") -> str:
    """The report of the run in ``run_dir`` as Markdown (``"md"``) or a self-contained HTML page (``"html"``)."""
    if fmt not in FORMATS:
        raise QuantLabError("bad_option", f"report format {fmt!r}: one of {list(FORMATS)}")
    return _render(_load_run_dir(run_dir), fmt)[0]


def _write_atomic(path: Path, text: str) -> None:
    import os
    import tempfile

    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _write(run_dir: str | Path, out_dir: str | Path | None, formats) -> tuple[_RunDir, list[Path], dict]:
    formats = tuple(formats)
    for fmt in formats:
        if fmt not in FORMATS:
            raise QuantLabError("bad_option", f"report format {fmt!r}: one of {list(FORMATS)}")
    rd = _load_run_dir(run_dir)
    out = Path(out_dir) if out_dir is not None else rd.path
    out.mkdir(parents=True, exist_ok=True)
    paths, missing = [], {}
    for fmt in formats:
        text, missing = _render(rd, fmt)
        p = out / backtest_report_name(_get(rd.result, "run_id"), fmt)
        if p.parent != out or p.is_dir():
            raise QuantLabError(
                "bad_option", f"the report's file name {p.name!r} is not a file in the output directory"
            )
        _write_atomic(p, text)
        paths.append(p)
    return rd, paths, missing


def write_backtest_report(
    run_dir: str | Path, out_dir: str | Path | None = None, formats=FORMATS
) -> list[Path]:
    """Write the report of the run in ``run_dir`` in each of ``formats`` into ``out_dir`` (default: the run
    directory), each atomically, named by ``backtest_report_name``; returns the paths written."""
    return _write(run_dir, out_dir, formats)[1]


def write_backtest_report_summary(
    run_dir: str | Path, out_dir: str | Path | None = None, formats=FORMATS
) -> dict[str, Any]:
    """``write_backtest_report``, returning what ``backtest report`` prints: ``run_dir`` (the directory's name),
    ``files`` (the names written), ``run_id``, ``result_sha256`` and ``missing`` (code → reason: what the run
    directory could not fill)."""
    rd, paths, missing = _write(run_dir, out_dir, formats)
    return {
        "run_dir": rd.path.resolve().name,
        "files": [p.name for p in paths],
        "run_id": _get(rd.result, "run_id"),
        "result_sha256": rd.result_sha256,
        "missing": dict(missing),
    }
