"""The dry run of a strategy sheet: the rehearsal a confirmatory gate reads before any confirmatory run.

``dry_run_sheet(sheet, catalog, out_dir, *, sheet_path, ...)`` makes the real run into ``out_dir/run/`` (a look at
the real result, so it is recorded in the search ledger, its entry marked ``kind_of_run: "dryrun"``; with the same
sheet hash it adds a run, not a variant; its own look-ahead test is off, the dry run's replaces it, and its result
discloses ``lookahead_in_dryrun``; the whole dry run holds one BLAS thread, as the reruns compared with it exactly), then runs
the legs below and writes ``out_dir/dryrun.json``. A ``sheet_path`` holding another sheet is refused before the run
(``[bad_option]``). Every other run it makes is internal (no ledger entry, no statistic,
no look-ahead test, nothing written). ``out_dir/status.json`` follows the phases ``dryrun_run`` (the real run's
decisions), ``dryrun_lookahead`` (the reruns), ``dryrun_nulls`` (the draws of the null sub-leg running),
``dryrun_journal`` and ``done``; a dry run that raises writes ``failed`` and leaves no ``dryrun.json``.

The legs, each ``{"status": "pass" | "fail", "causes": [...], "detail": ...}`` with its own fields (causes only on
a failure; ``not_applicable`` on ``random_text_effect`` only):

1. ``lookahead``: ``lookahead_test`` with ``lookahead_cuts`` stratified cuts (the sheet's
   ``evaluation.lookahead_cuts`` when it asks for more) plus the extra cuts (``extra_cuts``): every refit decision
   (a fit after decision 0) and every decision whose universe hash differs from the previous decision's; when
   there are more than ``DRYRUN_EXTRA_CUTS_MAX`` [OURS], every refit first, the rest stratified among the
   universe changes with ``stratified_cuts`` on ``default_rng([seed, DRYRUN_STREAM, 0])`` [OURS]. Fails on ``failed``, ``vacuous`` or
   ``not_run``.
2. ``journal``: ``check_journal(out_dir/run, sheet_path=sheet_path, with_data=True)``; one cause per failing
   check, or the refusal's code (``sheet_mismatch``, ``data_mismatch``, ...).
3. ``null_fast_path``: for ``fast_path_draws`` draws of the main null (``nulls.kind``; ``auto`` as the
   evaluation picks it): relabelling draws ``0, 1, ...``, or time-shift offsets spread evenly over
   ``[g, T_d - g]`` (any offset from 1 when there are too few), the replay through the real run's
   ``PreparedRun`` must equal the replay without it: equal equity frames, and journal lines equal but for
   ``replayed`` and the hashes. It guards the shortcut every null draw and baseline takes. A ``signal_link``
   null reruns nothing (the rank IC of null scores on the real returns): its own fast path is guarded by the
   null's fast-equals-slow test, not by this leg.
4. ``random_text_effect`` (a model that reads text, ``nulls.RANDOM_TEXT_INPUTS``; ``not_applicable``
   otherwise): ``random_text_draws`` random-text draws and the main null (``null_draws`` draws, or the time
   shift's offsets) are compared on one statistic (``compared``): the rank IC t (``ic_t``) on a run whose median
   universe per decision holds at least ``inference.IC_MIN_NAMES`` names and that ranks them (a rule of ``evaluate.CROSS_SECTIONAL_RULES``) or registers ``signal_link``, so no cost
   enters it (relabelling adds turnover random text does not); else the gross t (``gross_t``, the null's gross
   statistic) for a strategy-return quantity; else the registered t (``t``, the one-entity slope). The
   location criterion (``location_check``, phase 1's ``null_location`` carried over): suspect when
   ``|mean_RT - mean_null| > z_location * sqrt(sd_RT^2 / R_RT + sd_null^2 / R_null)`` over the finite draws
   (with both spreads zero, when the means differ): the pipeline then earns an effect without the text, through
   another channel. The leg runs whatever the sheet's ``random_text`` setting [OURS: the rehearsal does not let
   a sheet skip it], and reuses the real run's evaluation legs when they computed the compared statistic (the
   main null with as many draws, the random text with at least as many). It fails on ``location``, on
   ``untestable`` (fewer finite draws on a side than ``min_finite_draws``, ``NULL_DRAWS_MIN`` by default [OURS];
   a gate reads ``rt.n`` and ``null.n``), on ``null_identity`` (random-text draws equal to the
   real predictions: the text is not read through the input services) and on ``no_comparison`` (either leg
   refused or without enough data) [OURS: a rehearsal that cannot compare does not pass].
5. ``null_inputs``: information only (``status`` ``info``, ``criterion`` false), never in the verdict; an error
   there is recorded (``null_status: error``) and never stops the dry run. The
   pipeline, its main null included, runs on the main null's first draw taken as the real predictions, and its
   null p is recorded. That observed statistic is itself a null draw, exchangeable with the null it is compared
   to, so it passes about 5 % of the time whatever the pipeline; a leak outside the text is caught by legs 1-4.

``verdict`` (``dry_run_verdict``): ``suspect`` when any criterion leg (1-4) fails, else ``clean``; ``failing``
has one entry per cause, ``"<leg>: <code> (<detail>)"``, in leg order.

``dryrun.json`` (``DRYRUN_SCHEMA``): ``sheet_hash``, ``data_fingerprint``, ``criteria`` (``lookahead_cuts``,
``fast_path_draws``, ``random_text_draws``, ``null_draws``, ``z_location``, ``min_finite_draws``; the values used),
``legs``, ``verdict``, ``failing``, ``seed``, ``created_at``, ``timings`` (seconds per phase) and ``ledger``
(``recorded``, ``run_id``, ``kind_of_run`` of the real run). No path. ``DEFAULT_CRITERIA`` are the criteria a
gate compares a dry run's with (fewer cuts or draws, or a larger ``z_location``, weaken it). See docs/BACKTEST.md
(The dry run).
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from quant_lab.backtest import jobs
from quant_lab.backtest.engine import DRYRUN_STREAM, BacktestResult, RunOptions, one_blas_thread, run_backtest
from quant_lab.backtest.journal import check_journal
from quant_lab.backtest.lookahead import DETAIL_MAX, lookahead_test, stratified_cuts
from quant_lab.backtest.nulls import (
    NullReport,
    relabel_predictions,
    run_null,
    shift_gap,
    shift_offsets,
    shift_predictions,
)
from quant_lab.backtest.sheet import (
    NULL_DRAWS_MIN,
    StrategySheet,
    load_sheet,
    parse_sheet,
    sheet_hash,
    verified_sheet_hash,
)
from quant_lab.errors import QuantLabError
from quant_lab.stats._common import json_safe

__all__ = [
    "CRITERION_LEGS",
    "DEFAULT_CRITERIA",
    "DRYRUN_EXTRA_CUTS_MAX",
    "DRYRUN_FAST_PATH_DRAWS",
    "DRYRUN_FILE",
    "DRYRUN_NULL_DRAWS",
    "DRYRUN_RANDOM_TEXT_DRAWS",
    "DRYRUN_RUN_DIR",
    "DRYRUN_SCHEMA",
    "LEGS",
    "Z_LOCATION",
    "BacktestDryRun",
    "dry_run_sheet",
    "dry_run_verdict",
    "extra_cuts",
    "location_check",
]

DRYRUN_SCHEMA = "quant-lab/backtest-dryrun/v1"
DRYRUN_FILE = "dryrun.json"
DRYRUN_RUN_DIR = "run"
"""The real run's directory inside the dry run's."""

DRYRUN_LOOKAHEAD_CUTS = 20
"""The look-ahead test's stratified cuts (the specification's 20)."""

DRYRUN_EXTRA_CUTS_MAX = 10
"""At most this many extra look-ahead cuts (refits and universe changes), stratified among them [OURS: at about a
minute a cut on a large sheet, a members universe changing at most decisions would leave the test unbounded]."""

DRYRUN_FAST_PATH_DRAWS = 3
"""Null draws whose prepared replay is compared with a replay without the ``PreparedRun`` [OURS]."""

DRYRUN_RANDOM_TEXT_DRAWS = 20
"""Random-text draws of the location criterion [OURS]."""

DRYRUN_NULL_DRAWS = 200
"""Main null draws when the sheet sets none (the confirmatory minimum)."""

Z_LOCATION = 3.29
"""The location criterion's z (two-sided 0.001), phase 1's ``z_location``."""

DEFAULT_CRITERIA: dict[str, Any] = {
    "lookahead_cuts": DRYRUN_LOOKAHEAD_CUTS,  # at least
    "fast_path_draws": DRYRUN_FAST_PATH_DRAWS,  # at least
    "random_text_draws": DRYRUN_RANDOM_TEXT_DRAWS,  # at least
    "null_draws": DRYRUN_NULL_DRAWS,  # at least
    "z_location": Z_LOCATION,  # at most
    "min_finite_draws": NULL_DRAWS_MIN,  # at least
}
"""The dry run's default criteria; a dry run made with weaker ones is weakened."""

LEGS = ("lookahead", "journal", "null_fast_path", "random_text_effect", "null_inputs")
CRITERION_LEGS = LEGS[:4]
"""The legs the verdict reads; ``null_inputs`` is information only."""

_STATUSES = ("pass", "fail")
_NOT_APPLICABLE_LEGS = ("random_text_effect",)
_INFO_STATUSES = ("info", "not_applicable")


# --- pure parts -----------------------------------------------------------------------------------------------


def dry_run_verdict(
    legs: Mapping[str, Mapping[str, Any]],
) -> tuple[Literal["clean", "suspect"], tuple[str, ...]]:
    """``("suspect", failing)`` when any criterion leg (``CRITERION_LEGS``) has status ``fail``, else
    ``("clean", ())``; ``failing`` holds ``"<leg>: <code> (<detail>)"`` per cause, in leg order. ``null_inputs`` is
    never read. ``[bad_dryrun]`` on a missing leg, a status the leg cannot have (``pass`` or ``fail``;
    ``not_applicable`` on ``random_text_effect`` only; ``info`` or ``not_applicable`` on ``null_inputs``), a failure
    without a cause, or a leg that does not fail with causes."""
    missing = [n for n in LEGS if n not in legs]
    if missing:
        raise QuantLabError("bad_dryrun", f"the dry run has no {', '.join(missing)} leg")
    failing: list[str] = []
    for name in CRITERION_LEGS:
        leg = legs[name]
        allowed = _STATUSES + (("not_applicable",) if name in _NOT_APPLICABLE_LEGS else ())
        if leg.get("status") not in allowed:
            raise QuantLabError(
                "bad_dryrun", f"the {name} leg's status {leg.get('status')!r} is not one of {allowed}"
            )
        causes = list(leg.get("causes") or ())
        if leg["status"] != "fail" and causes:
            raise QuantLabError("bad_dryrun", f"the {name} leg is {leg['status']} with causes")
        if leg["status"] == "fail":
            if not causes:
                raise QuantLabError("bad_dryrun", f"the {name} leg fails without a cause")
            failing.extend(f"{name}: {c['code']} ({c['detail']})" for c in causes)
    if legs["null_inputs"].get("status") not in _INFO_STATUSES:
        raise QuantLabError("bad_dryrun", f"the null_inputs leg's status must be one of {_INFO_STATUSES}")
    return ("suspect" if failing else "clean"), tuple(failing)


def location_check(rt: np.ndarray, null: np.ndarray, z: float, min_n: int = 2) -> dict[str, Any]:
    """Phase 1's location criterion between the random-text draws ``rt`` and the null draws ``null`` (NaN left
    out): ``suspect`` is ``|mean_rt - mean_null| > z * sqrt(sd_rt^2 / n_rt + sd_null^2 / n_null)`` (sample sd,
    ``ddof=1``; with both sd zero, ``mean_rt != mean_null``), or ``None`` with fewer than ``min_n`` (at least 2)
    finite draws on a side (untestable)."""
    a = np.asarray(rt, dtype=float)
    b = np.asarray(null, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    out: dict[str, Any] = {"n_rt": int(a.size), "n_null": int(b.size), "mean_rt": None, "sd_rt": None,
                           "mean_null": None, "sd_null": None, "difference": None, "bound": None, "suspect": None}  # fmt: skip
    if a.size < max(2, int(min_n)) or b.size < max(2, int(min_n)):
        return out
    ma, mb, sa, sb = float(a.mean()), float(b.mean()), float(a.std(ddof=1)), float(b.std(ddof=1))
    bound = float(z) * math.sqrt(sa**2 / a.size + sb**2 / b.size)
    diff = abs(ma - mb)
    suspect = diff > bound if bound > 0.0 else ma != mb
    out.update(
        mean_rt=ma, sd_rt=sa, mean_null=mb, sd_null=sb, difference=diff, bound=bound, suspect=bool(suspect)
    )
    return out


def _refits_and_changes(real: BacktestResult) -> tuple[list[int], list[int]]:
    """The refit decisions (a fit after decision 0) and the decisions whose universe hash differs from the
    previous decision's, each sorted."""
    refits = sorted(int(d) for d in real.fits if int(d) != 0)
    hashes = [dl["universe_hash"] for dl in real.decision_lines]
    return refits, [i for i in range(1, len(hashes)) if hashes[i] != hashes[i - 1]]


def extra_cuts(real: BacktestResult, seed: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The extra look-ahead cuts of ``real``: ``(available, tested)``. ``available`` holds, sorted, every refit
    decision (a fit after decision 0, the first fit) and every decision whose universe hash differs from the
    previous decision's; ``tested`` is all of them, or, when there are more than ``DRYRUN_EXTRA_CUTS_MAX``, every
    refit first and the remaining places stratified among the universe changes (``stratified_cuts`` on
    ``default_rng([seed, DRYRUN_STREAM, 0])``; among the refits when they alone fill the cap) [OURS: a refit is a
    new fit state, the instant a fit that reads ahead shows]."""
    refits, changes = _refits_and_changes(real)
    available = tuple(sorted(set(refits) | set(changes)))
    if len(available) <= DRYRUN_EXTRA_CUTS_MAX:
        return available, available
    rng = np.random.default_rng([seed, DRYRUN_STREAM, 0])
    if len(refits) >= DRYRUN_EXTRA_CUTS_MAX:
        return available, tuple(refits[i] for i in stratified_cuts(len(refits), DRYRUN_EXTRA_CUTS_MAX, rng))
    rest = [c for c in changes if c not in set(refits)]
    picked = [rest[i] for i in stratified_cuts(len(rest), DRYRUN_EXTRA_CUTS_MAX - len(refits), rng)]
    return available, tuple(sorted(set(refits) | set(picked)))


# --- the result -----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BacktestDryRun:
    """A dry run (see the module docstring); ``to_dict()`` is ``dryrun.json``'s content."""

    sheet_hash: str
    data_fingerprint: str
    criteria: dict[str, Any]
    legs: dict[str, dict[str, Any]]
    verdict: Literal["clean", "suspect"]
    failing: tuple[str, ...]
    seed: int
    created_at: datetime
    timings: dict[str, float] = field(default_factory=dict)
    ledger: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return json_safe({
            "schema": DRYRUN_SCHEMA, "sheet_hash": self.sheet_hash, "data_fingerprint": self.data_fingerprint,
            "criteria": dict(self.criteria), "legs": self.legs, "verdict": self.verdict, "failing": list(self.failing),
            "seed": self.seed, "created_at": self.created_at.isoformat(), "timings": dict(self.timings), "ledger": dict(self.ledger),
        })  # fmt: skip


# --- the legs -------------------------------------------------------------------------------------------------


def _short(text: str) -> str:
    text = jobs.scrub_paths(str(text))  # a dry-run line names no host path
    return text if len(text) <= DETAIL_MAX else text[: DETAIL_MAX - 3] + "..."


def _cause(code: str, detail: str) -> dict[str, str]:
    return {"code": code, "detail": _short(detail)}


def _leg(status: str, causes: list[dict[str, str]], detail: str, **fields) -> dict[str, Any]:
    return json_safe({"status": status, "causes": causes, "detail": _short(detail), **fields})


def _rerun(sheet, catalog, replay, prepared=None) -> BacktestResult:
    """An internal replay of ``replay`` (through ``prepared`` when given)."""
    return run_backtest(sheet, catalog, options=RunOptions(replay=replay, prepared=prepared, lookahead=False,
                                                           ledger=False, statistic=False))  # fmt: skip


def _lookahead_leg(sheet, catalog, real, k: int, workers: int, progress) -> dict[str, Any]:
    available, extra = extra_cuts(real, int(sheet.seed))
    refits, changes = _refits_and_changes(real)
    rep = lookahead_test(sheet, catalog, real, k=k, extra=extra, workers=workers, progress=progress)
    fields = {"tested": list(rep.tested), "total": rep.total, "informative": rep.informative, "extra": list(extra),
              "extra_available": len(available), "extra_tested": len(extra), "refits": refits,
              "universe_changes": changes, "failures": [f.to_dict() for f in rep.failures]}  # fmt: skip
    if rep.status == "passed":
        return _leg("pass", [], rep.box_text(), **fields)
    detail = rep.box_text()
    if rep.failures:
        f = rep.failures[0]
        detail += f"; first: decision {f.decision} {f.variant} {f.field}: {f.detail}"
    return _leg("fail", [_cause(rep.status, detail)], detail, **fields)


def _journal_leg(run_dir: Path, sheet_path) -> dict[str, Any]:
    try:
        c = check_journal(run_dir, sheet_path=sheet_path, with_data=True)
    except QuantLabError as e:
        return _leg("fail", [_cause(e.code, e.message)], f"[{e.code}] {e.message}", checks={})
    checks = {name: item.ok for name, item in c.checks.items()}
    if c.ok:
        return _leg("pass", [], f"{len(checks)} checks passed on {c.n_lines} line(s)", checks=checks)
    bad = [(n, i) for n, i in c.checks.items() if not i.ok]
    causes = [_cause(n, i.detail or "failed") for n, i in bad]
    return _leg("fail", causes, f"{len(bad)} of {len(checks)} checks failed", checks=checks)


def _span(real: BacktestResult) -> tuple[int, int] | None:
    from quant_lab.backtest.nulls import _scored_span

    return _scored_span(real)


def _shift_draws(sheet, real, n: int) -> list[int]:
    """``n`` offsets spread evenly over ``[g, T_d - g]``, or the first offsets from 1 when there are too few."""
    span = _span(real)
    if span is None:
        return []
    t_d = span[1] - span[0] + 1
    offsets = list(shift_offsets(shift_gap(sheet, real).g_decisions, t_d))
    if len(offsets) < n:
        offsets = list(range(1, t_d))
    if len(offsets) <= n:
        return offsets
    return [offsets[int(i)] for i in np.linspace(0, len(offsets) - 1, n).round().astype(int)]


def _draws(sheet, real, kind: str, n: int) -> list[tuple[str, dict]]:
    """The main null's first draws as ``(label, replay)``."""
    if kind == "relabel":
        return [(f"relabel:{b}", relabel_predictions(real, b, int(sheet.seed))) for b in range(n)]
    return [(f"offset:{o}", shift_predictions(real, o)) for o in _shift_draws(sheet, real, n)]


def _journal_rows(res: BacktestResult) -> list[dict]:
    return [x.model_dump(mode="json", exclude={"replayed", "hash", "prev_hash"}) for x in res.journal]


def _fast_path_differs(fast: BacktestResult, slow: BacktestResult) -> str | None:
    try:
        pd.testing.assert_frame_equal(fast.equity, slow.equity, check_exact=True)
    except AssertionError as e:
        return "equity: " + " ".join(str(e).split())
    a, b = _journal_rows(fast), _journal_rows(slow)
    if len(a) != len(b):
        return f"journal: {len(a)} line(s) with prepared, {len(b)} without"
    for x, y in zip(a, b, strict=True):
        if x != y:
            keys = sorted(k for k in x if x[k] != y.get(k))
            return f"journal: decision {x['decision_id']} differs in {', '.join(keys)}"
    return None


def _fast_path_leg(sheet, catalog, real, kind: str, n: int, progress) -> dict[str, Any]:
    try:
        draws = _draws(sheet, real, kind, n)
    except Exception as e:  # noqa: BLE001 - draws that cannot be built are a finding
        return _leg("fail", [_cause("error", f"the {kind} draws: {type(e).__name__}: {e}")], "no draw", kind=kind,
                    draws=[])  # fmt: skip
    if not draws:
        draws = [
            ("real", dict(real.predictions))
        ]  # nothing to shift: the real predictions still test the path
    causes: list[dict[str, str]] = []
    for i, (label, replay) in enumerate(draws):
        progress(2 * i, 2 * len(draws))
        try:
            fast = _rerun(sheet, catalog, replay, real.prepared)
            progress(2 * i + 1, 2 * len(draws))
            slow = _rerun(sheet, catalog, replay)
        except Exception as e:  # noqa: BLE001 - the real run did not raise: an error on either path is a finding
            causes.append(_cause("error", f"{label}: {type(e).__name__}: {e}"))
            continue
        d = _fast_path_differs(fast, slow)
        if d is not None:
            causes.append(_cause("differs", f"{label}: {d}"))
    progress(2 * len(draws), 2 * len(draws))
    labels = [x for x, _ in draws]
    if causes:
        return _leg("fail", causes, f"{len(causes)} of {len(draws)} draw(s) differ", kind=kind, draws=labels)
    return _leg("pass", [], f"{len(draws)} draw(s) equal with and without the prepared run", kind=kind,
                draws=labels)  # fmt: skip


def _main_kind(sheet, real) -> str:
    from quant_lab.backtest.evaluate import _main_kind as main

    return main(sheet, real)


def _reads_text(sheet) -> bool:
    from quant_lab.backtest.evaluate import _reads_text as reads

    return reads(sheet)


def _median_universe(real: BacktestResult) -> float:
    sizes = [len(dl["universe"]) for dl in real.decision_lines]
    return float(np.median(sizes)) if sizes else 0.0


def _compared(sheet: StrategySheet, real: BacktestResult) -> str:
    from quant_lab.backtest.evaluate import CROSS_SECTIONAL_RULES
    from quant_lab.backtest.inference import IC_MIN_NAMES
    from quant_lab.backtest.nulls import _quantity

    quantity = _quantity(sheet)[0]
    ranks = quantity == "signal_link" or sheet.portfolio.rule in CROSS_SECTIONAL_RULES
    if _median_universe(real) >= IC_MIN_NAMES and ranks:
        return "ic_t"
    return "gross_t" if quantity != "signal_link" else "t"


def _derived(sheet: StrategySheet, *, hypothesis: dict | None) -> StrategySheet:
    """``sheet`` with the random-text leg on and, given, another hypothesis."""
    d = sheet.model_dump(mode="json", by_alias=True, exclude_none=True)
    d.setdefault("evaluation", {}).setdefault("nulls", {})["random_text"] = "auto"
    if hypothesis is not None:
        d["hypothesis"] = hypothesis
    return parse_sheet(d)


def _null_summary(r: NullReport | None, values: list[float]) -> dict[str, Any]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return {"status": None if r is None else r.status, "draws": None if r is None else r.draws, "n": int(v.size),
            "mean": float(v.mean()) if v.size else None, "sd": float(v.std(ddof=1)) if v.size > 1 else None}  # fmt: skip


def _values(r: NullReport | None, compared: str) -> list[float]:
    if r is None or r.status != "done":
        return []
    if compared == "gross_t":
        return [math.nan if x.statistic_gross is None else float(x.statistic_gross) for x in r.draws_detail]
    return [float(x.statistic) for x in r.draws_detail]


def _try_null(sheet, catalog, real, **kw) -> tuple[NullReport | None, tuple[str, str] | None]:
    try:
        return run_null(sheet, catalog, real, **kw), None
    except QuantLabError as e:
        return None, (e.code, e.message)


def _random_text_leg(
    sheet, catalog, real, kind: str, criteria: dict, workers: int, progress
) -> dict[str, Any]:
    if not _reads_text(sheet):
        return _leg("not_applicable", [], "the model reads no text (documents or vectors)")
    compared = _compared(sheet, real)
    quantity = sheet.hypothesis.quantity if sheet.hypothesis is not None else None
    hypothesis = None
    if compared == "ic_t" and quantity != "signal_link":
        hypothesis = {"quantity": "signal_link", "direction": "greater"}
    derived = _derived(sheet, hypothesis=hypothesis)
    dreal = real
    if verified_sheet_hash(derived) != real.sheet_hash:
        over = {"sheet_hash": sheet_hash(derived)}
        if hypothesis is not None:
            over |= {"statistic": None, "benchmark": None}  # another quantity: its series is recomputed
        dreal = dataclasses.replace(real, **over)
    ev = real.__dict__.get("evaluation")  # computed during the run (out_dir); never recomputed here
    same_stat = hypothesis is None
    n_null, n_rt = criteria["null_draws"], criteria["random_text_draws"]
    main = text = None
    reused = {"main": False, "random_text": False}
    if same_stat and ev is not None and ev.nulls.main is not None and ev.nulls.main.status == "done":
        m = ev.nulls.main
        if m.kind == kind and (kind == "time_shift" or m.draws == n_null):
            main, reused["main"] = m, True
    if same_stat and ev is not None and ev.nulls.random_text is not None:
        t = ev.nulls.random_text
        if t.status == "done" and t.draws >= n_rt:
            text, reused["random_text"] = t, True
    problems: list[dict[str, str]] = []
    if main is None:
        main, err = _try_null(derived, catalog, dreal, kind=kind, draws=n_null if kind == "relabel" else None,
                              workers=workers, progress=progress)  # fmt: skip
        if err is not None:
            problems.append(_cause("no_comparison", f"the {kind} null is refused: [{err[0]}] {err[1]}"))
    if text is None:
        text, err = _try_null(derived, catalog, dreal, kind="random_text", draws=n_rt, workers=workers,
                              progress=progress)  # fmt: skip
        if err is not None:
            problems.append(_cause(err[0], f"the random-text leg is refused: {err[1]}"))
    rt_v, null_v = _values(text, compared), _values(main, compared)
    loc = location_check(
        np.asarray(rt_v), np.asarray(null_v), criteria["z_location"], criteria["min_finite_draws"]
    )
    fields = {"compared": compared, "main_kind": kind, "sheet_random_text": sheet.evaluation.nulls.random_text,
              "reused": reused, "rt": _null_summary(text, rt_v), "null": _null_summary(main, null_v),
              "difference": loc["difference"], "bound": loc["bound"], "suspect": loc["suspect"],
              "z_location": criteria["z_location"]}  # fmt: skip
    if text is not None and text.status == "refused":
        msg = next((x.message for x in text.disclosures if x.code == "null_identity"), "refused")
        problems.append(_cause("null_identity", msg))
    if main is not None and main.status == "refused":
        msg = next((x.message for x in main.disclosures if x.code == "null_identity"), "no reason given")
        problems.append(_cause("no_comparison", f"the {kind} null is refused: {msg}"))
    for name, r in (("the main null", main), ("the random-text leg", text)):
        if r is not None and r.status not in ("done", "refused"):
            problems.append(_cause("no_comparison", f"{name} is {r.status}"))
    if problems:
        return _leg("fail", problems, "no location comparison", **fields)
    if loc["suspect"] is None:
        why = (f"{loc['n_rt']} random-text and {loc['n_null']} null draw(s) with a finite {compared}, below "
               f"{criteria['min_finite_draws']}")  # fmt: skip
        return _leg("fail", [_cause("untestable", why)], why, **fields)
    what = (f"|{loc['mean_rt']:.4g} - {loc['mean_null']:.4g}| = {loc['difference']:.4g} against "
            f"{loc['bound']:.4g} ({compared})")  # fmt: skip
    if loc["suspect"]:
        return _leg("fail", [_cause("location", what)], what, **fields)
    return _leg("pass", [], what, **fields)


def _null_inputs_leg(
    sheet, catalog, real, kind: str, criteria: dict, workers: int, progress
) -> dict[str, Any]:
    """Information only: an error here is recorded (``null_status: error``), never raised."""
    try:
        return _null_inputs(sheet, catalog, real, kind, criteria, workers, progress)
    except Exception as e:  # noqa: BLE001 - the information leg never stops the dry run
        return _leg("info", [], f"{type(e).__name__}: {e}", criterion=False, kind=kind, draw=None,
                    null_status="error", observed=None, p=None, n_used=0)  # fmt: skip


def _null_inputs(sheet, catalog, real, kind: str, criteria: dict, workers: int, progress) -> dict[str, Any]:
    draws = _draws(sheet, real, kind, 1)
    if not draws:
        return _leg("not_applicable", [], f"the {kind} null has no draw", criterion=False, kind=kind)
    label, replay = draws[0]
    pseudo = _rerun(sheet, catalog, replay, real.prepared)
    pseudo.benchmark = real.benchmark
    rep, err = _try_null(sheet, catalog, pseudo, kind=kind, draws=criteria["null_draws"] if kind == "relabel" else None,
                         workers=workers, progress=progress)  # fmt: skip
    if err is not None:
        return _leg("info", [], f"[{err[0]}] {err[1]}", criterion=False, kind=kind, draw=label, null_status="refused",
                    observed=None, p=None, n_used=0)  # fmt: skip
    return _leg("info", [], f"the pipeline on {label} taken as real: null p {rep.p:.4g} (information only)",
                criterion=False, kind=kind, draw=label, null_status=rep.status, observed=rep.observed, p=rep.p,
                n_used=rep.n_used)  # fmt: skip


# --- the dry run ----------------------------------------------------------------------------------------------


def _int_at_least(name: str, v: Any, low: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int | np.integer) or v < low:
        raise QuantLabError("bad_option", f"{name} must be an integer of at least {low}, got {v!r}")
    return int(v)


def _write_json(path: Path, body: dict) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".dryrun-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(body, sort_keys=True, indent=2) + "\n")
        os.chmod(tmp, jobs.STATUS_MODE)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def dry_run_sheet(
    sheet: StrategySheet,
    catalog,
    out_dir: str | Path,
    *,
    sheet_path: str | Path,
    workers: int = 1,
    lookahead_cuts: int = DRYRUN_LOOKAHEAD_CUTS,
    fast_path_draws: int = DRYRUN_FAST_PATH_DRAWS,
    random_text_draws: int = DRYRUN_RANDOM_TEXT_DRAWS,
    null_draws: int | None = None,
    z_location: float = Z_LOCATION,
    min_finite_draws: int = NULL_DRAWS_MIN,
    ledger: str | Path | None | Literal[False] = None,
) -> BacktestDryRun:
    """The dry run of ``sheet`` on ``catalog`` into ``out_dir`` (see the module docstring); ``sheet_path`` is the
    sheet's file, for the journal check with data. ``workers`` goes to the real run's evaluation, the look-ahead
    reruns and the null legs (the report does not depend on it). ``null_draws`` defaults to the sheet's
    ``evaluation.nulls.draws``, else ``DRYRUN_NULL_DRAWS``; every criterion is recorded in ``dryrun.json``.
    ``ledger`` is the real run's ``RunOptions.ledger``. Refused: ``[bad_option]`` (``workers``,
    ``lookahead_cuts`` or ``fast_path_draws`` below 1, ``random_text_draws`` below 2, ``null_draws`` below
    ``NULL_DRAWS_MIN``, ``z_location`` not above 0), ``[run_in_progress]`` (another dry run holds ``out_dir``),
    ``[bad_out_dir]`` (a file, or a run directory: one holding a run's files beside its status). The whole dry
    run holds one BLAS thread (``engine.one_blas_thread``), as every rerun compared with the real run exactly."""
    with one_blas_thread():
        return _dry_run_sheet(sheet, catalog, out_dir, sheet_path=sheet_path, workers=workers,
                              lookahead_cuts=lookahead_cuts, fast_path_draws=fast_path_draws,
                              random_text_draws=random_text_draws, null_draws=null_draws, z_location=z_location,
                              min_finite_draws=min_finite_draws, ledger=ledger)  # fmt: skip


def _dry_run_sheet(sheet, catalog, out_dir, *, sheet_path, workers, lookahead_cuts, fast_path_draws,
                   random_text_draws, null_draws, z_location, min_finite_draws, ledger) -> BacktestDryRun:  # fmt: skip
    workers = _int_at_least("workers", workers, 1)
    if null_draws is None:
        null_draws = sheet.evaluation.nulls.draws or DRYRUN_NULL_DRAWS
    criteria = {
        "lookahead_cuts": _int_at_least("lookahead_cuts", lookahead_cuts, 1),
        "fast_path_draws": _int_at_least("fast_path_draws", fast_path_draws, 1),
        "random_text_draws": _int_at_least("random_text_draws", random_text_draws, 2),
        "null_draws": _int_at_least("null_draws", null_draws, NULL_DRAWS_MIN),
        "z_location": z_location,
        "min_finite_draws": _int_at_least("min_finite_draws", min_finite_draws, 2),
    }
    if (isinstance(z_location, bool) or not isinstance(z_location, int | float) or not math.isfinite(z_location)
            or not z_location > 0):  # fmt: skip
        raise QuantLabError("bad_option", f"z_location must be a finite number above 0, got {z_location!r}")
    criteria["z_location"] = float(z_location)
    criteria["lookahead_cuts"] = max(criteria["lookahead_cuts"], int(sheet.evaluation.lookahead_cuts))
    if verified_sheet_hash(load_sheet(sheet_path)) != verified_sheet_hash(sheet):
        raise QuantLabError("bad_option", "sheet_path holds another sheet than the one given: the journal check "
                            "with data reads it, so pass the file the sheet was loaded from")  # fmt: skip
    out = Path(out_dir)
    if os.path.lexists(out) and not out.is_dir():
        raise QuantLabError("bad_out_dir", f"the dry-run directory {out.name!r} is a file: give a directory")
    run_files = [n for n in jobs.RUN_FILES if n != jobs.STATUS_FILE and os.path.lexists(out / n)]
    if (
        run_files
    ):  # a dry run writes none of them at its top level: a run directory, not the dry run's to clear
        raise QuantLabError("bad_out_dir", f"{out.name!r} holds a run's files ({', '.join(run_files)}): a run "
                            "directory, not a dry run's; give another --out")  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    where = {"phase": "dryrun_run", "done": 0, "total": 0}

    def status(phase: str, done: int, total: int) -> None:
        where.update(phase=phase, done=min(done, total), total=total)
        jobs.write_status(out, "running", phase, where["done"], total)

    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    with jobs.run_lock(out):
        jobs.check_clearable(out)
        try:
            status("dryrun_run", 0, 0)
            (out / DRYRUN_FILE).unlink(missing_ok=True)  # an earlier verdict never outlives this dry run
            t = time.perf_counter()
            real = run_backtest(sheet, catalog, options=RunOptions(
                out_dir=out / DRYRUN_RUN_DIR, lookahead=False, workers=workers, ledger=ledger,
                kind_of_run="dryrun", progress=lambda d, n: status("dryrun_run", d, n)))  # fmt: skip
            timings["run"] = time.perf_counter() - t
            t = time.perf_counter()
            status("dryrun_lookahead", 0, 1)
            legs: dict[str, dict[str, Any]] = {}
            legs["lookahead"] = _lookahead_leg(sheet, catalog, real, criteria["lookahead_cuts"], workers,
                                               lambda d, n: status("dryrun_lookahead", d, n))  # fmt: skip
            timings["lookahead"] = time.perf_counter() - t
            t = time.perf_counter()
            on_nulls: Callable[[int, int], None] = lambda d, n: status("dryrun_nulls", d, n)
            status("dryrun_nulls", 0, 1)
            kind = _main_kind(sheet, real)
            legs["null_fast_path"] = _fast_path_leg(
                sheet, catalog, real, kind, criteria["fast_path_draws"], on_nulls
            )
            legs["random_text_effect"] = _random_text_leg(
                sheet, catalog, real, kind, criteria, workers, on_nulls
            )
            legs["null_inputs"] = _null_inputs_leg(sheet, catalog, real, kind, criteria, workers, on_nulls)
            timings["nulls"] = time.perf_counter() - t
            t = time.perf_counter()
            status("dryrun_journal", 0, 1)
            legs["journal"] = _journal_leg(out / DRYRUN_RUN_DIR, sheet_path)
            status("dryrun_journal", 1, 1)
            timings["journal"] = time.perf_counter() - t
            legs = {name: legs[name] for name in LEGS}
            verdict, failing = dry_run_verdict(legs)
            timings["total"] = time.perf_counter() - t0
            d = BacktestDryRun(real.sheet_hash, real.data_fingerprint, criteria, legs, verdict, failing,
                               int(sheet.seed), datetime.now(UTC), timings,
                               {"recorded": bool(real.ledger.get("recorded")), "run_id": real.ledger.get("run_id"),
                                "kind_of_run": "dryrun" if real.ledger.get("recorded") else None})  # fmt: skip
            _write_json(out / DRYRUN_FILE, d.to_dict())
            jobs.write_status(out, "completed", "done", 1, 1)
        except BaseException as e:
            with contextlib.suppress(Exception):
                (out / DRYRUN_FILE).unlink(missing_ok=True)  # no verdict outlives an error
            with contextlib.suppress(Exception):  # the dry run's error, not the status's, is the one raised
                jobs.write_status(out, "failed", where["phase"], where["done"], where["total"],
                                  error=f"{type(e).__name__}: {e}")  # fmt: skip
            raise
    return d
