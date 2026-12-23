"""The exploratory result of a backtest, schema ``quant-lab/backtest-result/v1``.

A ``StrategyResult`` is JSON-safe (missing numbers are ``None``, never NaN; ``extra="forbid"`` everywhere)
and names no host and no absolute path (sources by their catalog names, data inputs by their snapshot names).
Every run of this version is ``exploratory``: it reports each quantity with its inference and no verdict,
and the plain box answers "indication, not a test". Fields:

- ``run_id`` (random) and ``created_at`` (UTC ISO): the only fields that differ between two runs of the same
  sheet on the same data; ``label`` (``exploratory``);
- ``sheet`` (id, label, question, schema, sheet hash, family) and ``data_fingerprint`` (snapshot id and
  inputs: names, sha256, rows, latest known-at);
- ``model`` (name, version, params, code version, card), ``environment`` (Python and package versions),
  ``seeds`` (the sheet's seed and the streams), ``encoders`` (each vector source's card, card hash,
  effective cutoff and its basis), ``period`` (the sheet's period, the root view's instant, decisions and
  sessions);
- ``metrics`` (``metrics.performance_metrics`` on the attribution curve) and ``inference``: the EWC t of the
  mean excess return per session (``hac_mean``: mean, t, p, the estimator, nu, n) and both Sharpe ratios,
  an indication only;
- ``card_split``: the same inference on the sessions on or before the model card's ``training_cutoff`` and on
  those after it; for a model without one whose params name a ``measure_params.vector_source``, the encoder's
  effective cutoff (``encoder_training_cutoff`` or ``encoder_release_date``). A side without a session has
  ``n = 0``, no numbers and a note, and the run discloses ``card_split_one_sided``; no cutoff gives ``None``
  and ``no_card_cutoff``; the metrics, the inference and the split read the sessions up to and including the
  bankruptcy session under ``on_bankrupt: stop`` (``inference.metrics_cut``);
- ``curves``: the final booking and attribution equity (0 after a floor), their gap (final and largest
  absolute) and the first-release gap (``first_release_curve``), both gaps on the attribution as booked
  (``BacktestResult.raw_attribution`` after a floor: the floor is not a correction);
- ``lookahead_test`` (the report and its box), ``journal`` (last hash, line count, the check without data);
- ``diagnostics``: the run's counters, the measure cache's hits and misses, the age of the newest price the
  model read at each decision (min, median, max hours), the exits from the tradable universe,
  ``corrections_booked`` (corrections of an entity's current mark, held or not, that the tracker applied) and
  ``delistings`` (positions closed at the delisting return: an entity with a non-zero position when its prices
  went stale; a stale entity not held is not counted);
- ``disclosures``, ``ex_post_metadata``, ``warnings`` (``all_decisions_skipped``; ``most_orders_cancelled``
  when more than ``CANCELLED_WARN_SHARE`` of the orders placed were cancelled unfilled), ``licences``;
- the evaluation blocks (``BacktestResult.evaluation``, ``evaluate.Evaluation``): ``hypothesis``, ``registered``,
  ``risk``, ``search`` (counts, trials, correction (``sidak``, or ``dsr`` in results written before the Sidak
  route), the plain leg's corrected p, ``corrected_p_leg``, the DSR as an indication,
  ``first_entry_at``, ``ledger_check.ok``, ``by_quantity``; no ledger path), ``baselines``, ``nulls`` (the reports
  without their timings), ``mde``, ``decision`` (the rule's components, ``analytic_leg``, ``verdict`` None),
  ``exposure`` and ``net_leg`` (``Evaluation.exposure``, ``Evaluation.net_leg``); ``None`` blocks for a cut run
  (``evaluation_not_run``);
- ``plain``: the question, the answer, the look-ahead box, ``n_variants``, ``mde_text``, ``confidence`` (each
  number a field of the result; the net leg's line when it judges the analytic leg) and what the run does not
  show.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import uuid
from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from quant_lab.backtest.jobs import scrub_paths
from quant_lab.backtest.journal import check_journal_lines, journal_genesis
from quant_lab.backtest.metrics import excess_returns, performance_metrics
from quant_lab.errors import QuantLabError
from quant_lab.stats._common import json_safe
from quant_lab.stats.hac import hac_mean

__all__ = [
    "CANCELLED_WARN_SHARE",
    "EXPLORATORY_ANSWER",
    "STRATEGY_RESULT_SCHEMA",
    "CardSplit",
    "PlainBox",
    "SplitSide",
    "StrategyResult",
    "build_strategy_result",
    "first_release_curve",
    "load_strategy_result",
]

STRATEGY_RESULT_SCHEMA = "quant-lab/backtest-result/v1"
EXPLORATORY_ANSWER = "indication, not a test"
# most_orders_cancelled: more than this share of the orders placed were cancelled unfilled [OURS].
CANCELLED_WARN_SHARE = 0.5
# What an exploratory run does not show, always [OURS: wording].
DOES_NOT_SHOW = ("a verdict: an exploratory run computes the decision rule's components, not a test",)


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, populate_by_name=True)


class SheetRecord(_M):
    id: str
    label: str
    question: str
    schema_: str = Field(alias="schema")
    sheet_hash: str
    family: str | None


class DataRecord(_M):
    snapshot_id: str
    inputs: list[dict[str, Any]]


class ModelRecord(_M):
    name: str
    version: str
    params: dict[str, Any]
    code_version: dict[str, Any]
    card: dict[str, Any] | None


class Seeds(_M):
    root: int
    streams: dict[str, int]


class PeriodRecord(_M):
    start: str
    end: str
    as_of: str
    root_as_of: str
    decisions: int
    first_decision: str | None
    last_decision: str | None
    sessions: int
    first_session: str | None
    last_session: str | None


class MeanInference(_M):
    mean: float | None
    t: float | None
    p: float | None
    lrv: str
    nu: int | None
    n: int


class Inference(_M):
    excess_return: MeanInference | None
    sharpe_naive: float | None
    sharpe_lo: float | None
    note: str


class SplitSide(_M):
    n: int
    mean: float | None
    t: float | None
    p: float | None
    note: str | None = None


class CardSplit(_M):
    cutoff: str
    basis: Literal["model_training_cutoff", "encoder_training_cutoff", "encoder_release_date"]
    source: str | None
    before: SplitSide
    after: SplitSide


class Gap(_M):
    final: float | None
    max_abs: float | None


class Curves(_M):
    booking_final: float | None
    attribution_final: float | None
    gap: Gap
    first_release_gap: Gap | None
    equity_sha256: str  # of equity.parquet (``BacktestResult.equity_parquet``): the check binds the file


class JournalRecord(_M):
    last_hash: str
    lines: int
    check: dict[str, Any]


class AgeSummary(_M):
    min: float | None
    median: float | None
    max: float | None


class Diagnostics(_M):
    counters: dict[str, int]
    cache: dict[str, Any]
    newest_price_age_hours: AgeSummary
    universe_exits: int
    corrections_booked: int
    delistings: int


class Notice(_M):
    code: str
    message: str
    count: int = 0


class PlainBox(_M):
    question: str
    answer: Literal["indication, not a test"]
    lookahead: str
    n_variants: str | None = None
    mde_text: str | None = None
    confidence: str | None = None
    costs_text: str | None = None
    null_text: str | None = None
    what_it_does_not_show: list[str]


class StrategyResult(_M):
    schema_: Literal["quant-lab/backtest-result/v1"] = Field(default=STRATEGY_RESULT_SCHEMA, alias="schema")
    run_id: str
    created_at: str
    label: Literal["exploratory"]
    sheet: SheetRecord
    data_fingerprint: DataRecord
    model: ModelRecord
    environment: dict[str, Any]
    seeds: Seeds
    encoders: list[dict[str, Any]]
    period: PeriodRecord
    metrics: dict[str, float | None]
    inference: Inference
    card_split: CardSplit | None
    curves: Curves
    lookahead_test: dict[str, Any]
    journal: JournalRecord
    diagnostics: Diagnostics
    disclosures: list[Notice]
    ex_post_metadata: list[str]
    warnings: list[Notice]
    licences: dict[str, str | None]
    hypothesis: dict[str, Any] | None
    registered: dict[str, Any] | None
    risk: dict[str, Any] | None
    search: dict[str, Any] | None
    baselines: list[dict[str, Any]]
    nulls: dict[str, Any] | None
    mde: dict[str, dict[str, Any]]
    decision: dict[str, Any] | None
    plain: PlainBox
    exposure: dict[str, Any] | None = None
    net_leg: dict[str, Any] | None = None
    comparisons: dict[str, dict[str, Any]] | None = None
    costs: dict[str, Any] | None = None


def load_strategy_result(path: str | Path) -> StrategyResult:
    """Read a ``result.json``: ``[bad_result]`` when it cannot be read or is not a v1 backtest result."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as e:
        raise QuantLabError("bad_result", f"cannot read result {p.name!r}: {type(e).__name__}") from None
    try:
        return StrategyResult.model_validate_json(text)
    except ValidationError as e:
        lines = [f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors()[:5]]
        raise QuantLabError("bad_result", f"result {p.name!r}: " + "; ".join(lines)) from None


# --- pieces -------------------------------------------------------------------------------------------------


def _f(x) -> float | None:
    if x is None:
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def _mean_record(x: np.ndarray) -> MeanInference | None:
    if not x.size:
        return None
    m = hac_mean(x)
    return MeanInference(mean=_f(m.mean), t=_f(m.t), p=_f(m.p), lrv=m.lrv, nu=m.nu, n=m.n)


def _side(x: np.ndarray, what: str) -> SplitSide:
    if not x.size:
        return SplitSide(n=0, mean=None, t=None, p=None, note=f"no session {what} the cutoff")
    m = hac_mean(x)
    note = None if m.reason is None else f"no inference: {m.reason.replace('_', ' ')}"
    return SplitSide(n=m.n, mean=_f(m.mean), t=_f(m.t), p=_f(m.p), note=note)


def _card_cutoff(mdl, catalog) -> tuple[date, str, str | None] | None:
    """``(cutoff, basis, vector source)``: the model card's training cutoff, else the effective cutoff of the
    encoder of the ``measure_params.vector_source`` the model's params name, else ``None``."""
    card = getattr(getattr(mdl, "info", None), "card", None)
    if card is not None and card.training_cutoff is not None:
        return card.training_cutoff, "model_training_cutoff", None
    mp = getattr(getattr(mdl, "params", None), "measure_params", None)
    vs = mp.get("vector_source") if isinstance(mp, Mapping) else None
    if isinstance(vs, str) and vs in catalog.names():
        enc = getattr(catalog.get(vs), "encoder", None)
        if enc is not None:
            basis = "encoder_training_cutoff" if enc.training_cutoff is not None else "encoder_release_date"
            return enc.effective_cutoff, basis, vs
    return None


def first_release_curve(res) -> np.ndarray | None:
    """The equity of the run's booked positions with the latest returns [OURS diagnostic]: from the initial
    equity, each session ``s`` adds ``sum_e V_e(s-1) R_e(s) + C(s) cash_return(s)``. ``V_e(s)`` is the value at
    the mark of session ``s``, after the fills priced at ``s`` (and a correction of that mark, or a delisting
    at ``s``), carried to later sessions until the entity's next booking; ``C(s)`` is the cash the close of
    ``s`` accrued on; ``R`` the total returns of ``MarketReader(root view).returns`` (0 where an entity has
    none). Keying the positions by mark session, not by close instant, keeps the curve aligned when closes are
    known after their close. Its gap to the attribution curve is what first releases, costs, the financing
    spread, borrow, delistings and late entries changed; ``None`` without sessions."""
    ri = res.result_inputs
    eq = res.equity
    if eq is None or not len(eq):
        return None
    sessions = list(eq["session"])
    T = len(sessions)
    grid = np.array(sessions, dtype="datetime64[D]")
    recs = ri["mark_values"]
    if recs:
        days = np.concatenate([d for d, _, _ in recs])
        codes = np.concatenate([c for _, c, _ in recs]).astype(np.intp)
        vals = np.concatenate([v for _, _, v in recs]).astype(float)
    else:
        days, codes, vals = np.zeros(0, dtype="datetime64[D]"), np.zeros(0, dtype=np.intp), np.zeros(0)
    keep = days <= grid[-1]  # bookings after the period's last session are not on the curve
    days, codes, vals = days[keep], codes[keep], vals[keep]
    held = sorted(set(codes[vals != 0.0].tolist()))
    names = ri["names"]
    V = np.zeros((T, len(held)))
    if held:
        sel = np.isin(codes, held)
        rows = np.maximum(np.searchsorted(grid, days[sel], side="right") - 1, 0)
        col = {c: j for j, c in enumerate(held)}
        cols = np.fromiter((col[c] for c in codes[sel].tolist()), dtype=np.intp, count=int(sel.sum()))
        # the last booking of an entity at a session wins; sessions without one carry the previous value
        last = pd.DataFrame({"r": rows, "c": cols, "v": vals[sel]}).drop_duplicates(["r", "c"], keep="last")
        M = np.full((T, len(held)), np.nan)
        M[last["r"].to_numpy(), last["c"].to_numpy()] = last["v"].to_numpy()
        V = pd.DataFrame(M).ffill().fillna(0.0).to_numpy()
    C = np.asarray(ri["accrual_cash"][:T], dtype=float)
    R = np.zeros((T, len(held)))
    if held:
        from quant_lab.backtest.market import MarketReader

        cal, root = ri["calendar"], ri["root"]
        last_day = min(root.as_of.date(), cal.last_session)  # the reader clamps to the calendar too
        n = len(cal.sessions_in_range(sessions[0], last_day)) + 1
        ents = [names[i] for i in held]
        got = MarketReader(root, ri["book"], cal).returns(ents, n)
        R = got.reindex(pd.Index(sessions, dtype=object)).to_numpy(dtype=float, copy=True)
        R[~np.isfinite(R)] = 0.0
    cr = np.array(eq["cash_return"], dtype=float)
    cr[~np.isfinite(cr)] = 0.0
    step = C * cr
    step[1:] += (V[:-1] * R[1:]).sum(axis=1)
    return ri["initial_equity"] + np.cumsum(step)


def _gap(a: np.ndarray, b: np.ndarray) -> Gap:
    d = a - b
    d = d[np.isfinite(d)]
    if not d.size:
        return Gap(final=None, max_abs=None)
    return Gap(final=_f(d[-1]), max_abs=_f(np.abs(d).max()))


def _card_dict(card) -> dict[str, Any] | None:
    if card is None:
        return None
    return json_safe(
        {k: (v.isoformat() if isinstance(v, date) else v) for k, v in dataclasses.asdict(card).items()}
    )


def _encoders(catalog) -> list[dict[str, Any]]:
    out = []
    for name in sorted(catalog.names()):
        enc = getattr(catalog.get(name), "encoder", None)
        if enc is None or not hasattr(enc, "effective_cutoff"):
            continue
        out.append({"source": name, "card": enc.to_dict(), "card_hash": enc.card_hash,
                    "effective_cutoff": enc.effective_cutoff.isoformat(),
                    "cutoff_basis": "training_cutoff" if enc.training_cutoff is not None else "release_date"})  # fmt: skip
    return out


def _licences(catalog) -> dict[str, str | None]:
    out = {}
    for name in sorted(catalog.names()):
        lic = getattr(catalog.get(name), "licence", None)
        out[name] = None if lic is None else str(lic)
    return out


def _exits(decision_lines) -> int:
    n, prev = 0, None
    for dl in decision_lines:
        cur = set(dl["universe"])
        if prev is not None:
            n += len(prev - cur)
        prev = cur
    return n


def _ages(lines) -> AgeSummary:
    a = np.array(
        [x.newest_price_age_hours for x in lines if x.newest_price_age_hours is not None], dtype=float
    )
    if not a.size:
        return AgeSummary(min=None, median=None, max=None)
    return AgeSummary(min=_f(a.min()), median=_f(np.median(a)), max=_f(a.max()))


# --- the result ---------------------------------------------------------------------------------------------


def build_strategy_result(res) -> StrategyResult:
    """The ``StrategyResult`` of a ``BacktestResult`` (``res.result`` calls it once, on first access)."""
    from quant_lab.backtest.engine import DECISION_STREAM, INJECTION_STREAM, LOOKAHEAD_STREAM
    from quant_lab.data.snapshot import input_dict
    from quant_lab.study.runner import run_environment

    ri = res.result_inputs
    sheet, catalog, mdl = ri["sheet"], ri["catalog"], ri["model"]
    initial = float(ri["initial_equity"])
    eq = res.equity
    lines = res.journal
    genesis = journal_genesis(res.sheet_hash, res.data_fingerprint)
    last_hash = lines[-1].hash if lines else genesis
    check = check_journal_lines(lines, last_hash=last_hash, genesis=genesis)
    from quant_lab.backtest.inference import metrics_cut

    eq_m, n_decisions = metrics_cut(res)  # up to the bankruptcy session under on_bankrupt: stop
    legs: dict[str, float] = {}
    for rec in res.intervals[:n_decisions]:
        for k, v in rec.cash_legs.items():
            legs[k] = legs.get(k, 0.0) + float(v)
    metrics = performance_metrics(
        eq_m, initial_equity=initial, turnover=[x.turnover for x in lines[:n_decisions]], cash_legs=legs
    )
    disclosures = [Notice(code=d.code, message=d.message, count=d.count) for d in res.disclosures]
    warnings: list[Notice] = []

    # the inference and the card split read the sessions the metrics read (up to the bankruptcy session)
    x_all = excess_returns(eq_m) if len(eq_m) else np.zeros(0)
    ok = np.isfinite(x_all)
    x = x_all[ok]
    if sheet.cash.rate is None:
        disclosures.append(Notice(code="excess_is_raw", message="no cash rate: the excess returns are the raw "
                                  "returns (a cash return of zero)"))  # fmt: skip
    lv = np.asarray(eq["attribution"], dtype=float) if len(eq) else np.zeros(0)
    # the attribution as booked (before a floor): the curve gaps and equity_not_positive count what the book did,
    # so the floor never shows as a correction
    raw = res.raw_attribution if res.raw_attribution is not None else lv
    if (raw <= 0).any():
        disclosures.append(Notice(code="equity_not_positive", message="the attribution equity reached zero or "
                                  "below: CAGR and Calmar are not defined", count=int((raw <= 0).sum())))  # fmt: skip

    cut = _card_cutoff(mdl, catalog)
    split = None
    if cut is None:
        disclosures.append(Notice(code="no_card_cutoff", message="the model card states no training cutoff and "
                                  "the model names no encoder: no split before and after a cutoff"))  # fmt: skip
    else:
        c, basis, src = cut
        days = (
            np.array([s <= c for s in eq_m["session"]], dtype=bool)[ok]
            if len(eq_m)
            else np.zeros(0, dtype=bool)
        )
        split = CardSplit(cutoff=c.isoformat(), basis=basis, source=src,
                          before=_side(x[days], "on or before"), after=_side(x[~days], "after"))  # fmt: skip
        if split.before.n == 0 or split.after.n == 0:
            empty = "before" if split.before.n == 0 else "after"
            disclosures.append(Notice(code="card_split_one_sided", message=f"the cutoff {c.isoformat()} ({basis}) "
                                      f"leaves no session {empty} it: one side of the split is empty"))  # fmt: skip

    first = None
    try:
        fr = first_release_curve(res)
    except QuantLabError as e:
        fr = None
        disclosures.append(Notice(code="first_release_gap_unavailable", message=scrub_paths(str(e))))
    if fr is not None:
        first = _gap(raw, fr)
    booking = np.asarray(eq["booking"], dtype=float) if len(eq) else np.zeros(0)
    curves = Curves(
        booking_final=_f(booking[-1]) if booking.size else None,
        attribution_final=_f(lv[-1]) if lv.size else None,
        gap=_gap(booking, raw),
        first_release_gap=first,
        equity_sha256=hashlib.sha256(res.equity_parquet).hexdigest(),
    )

    n = len(res.decision_lines)
    if n and all(dl["skipped"] for dl in res.decision_lines):
        warnings.append(Notice(code="all_decisions_skipped", message=f"every one of the {n} decisions was "
                               "skipped: the run never traded on its model", count=n))  # fmt: skip
    placed = res.counters.get("orders_placed", 0)
    unfilled = res.counters.get("unfilled_orders", 0)
    if placed and unfilled / placed > CANCELLED_WARN_SHARE:
        warnings.append(Notice(code="most_orders_cancelled", message=f"{unfilled} of {placed} orders were cancelled "
                               f"unfilled (more than {CANCELLED_WARN_SHARE:.0%}): prices arrive later than the "
                               "schedule trades", count=unfilled))  # fmt: skip

    ev = res.evaluation
    if ev is None:
        disclosures.append(Notice(code="evaluation_not_run", message="the run was cut (stop_after or stop_at): no "
                                  "baselines, search correction, nulls or minimum detectable effect"))  # fmt: skip
    else:
        disclosures.extend(Notice(code=d.code, message=d.message, count=d.count) for d in ev.disclosures)
        warnings.extend(Notice(code=d.code, message=d.message, count=d.count) for d in ev.warnings)
    codes = {d.code for d in disclosures}
    does_not_show = list(DOES_NOT_SHOW)
    if "no_costs" in codes:
        does_not_show.append("results after transaction costs: none were declared")
    if res.lookahead.status == "not_run":
        does_not_show.append("whether the model reads ahead: the look-ahead test was not run")
    does_not_show.extend(_evaluation_gaps(ev, sheet))
    params = getattr(mdl, "params", None)
    params = (
        params.model_dump(mode="json") if isinstance(params, BaseModel) else dict(sheet.signal.model.params)
    )
    from quant_lab.backtest.models import model_code_version

    sessions = list(eq["session"]) if len(eq) else []
    body = {
        "run_id": uuid.uuid4().hex,
        "created_at": datetime.now(UTC).isoformat(),
        "label": "exploratory",
        "sheet": {
            "id": sheet.id,
            "label": sheet.label,
            "question": sheet.question,
            "schema": sheet.schema_,
            "sheet_hash": res.sheet_hash,
            "family": sheet.family,
        },
        "data_fingerprint": {
            "snapshot_id": res.data_fingerprint,
            "inputs": [input_dict(i) for i in ri["snapshot_inputs"]],
        },
        "model": {
            "name": sheet.signal.model.name,
            "version": str(sheet.signal.model.version),
            "params": params,
            "code_version": model_code_version(mdl),
            "card": _card_dict(getattr(mdl.info, "card", None)),
        },
        "environment": run_environment(),
        "seeds": {
            "root": sheet.seed,
            "streams": {
                "decision": DECISION_STREAM,
                "lookahead": LOOKAHEAD_STREAM,
                "injection": INJECTION_STREAM,
            },
        },
        "encoders": _encoders(catalog),
        "period": {
            "start": sheet.period.start.isoformat(),
            "end": sheet.period.end.isoformat(),
            "as_of": sheet.period.as_of.isoformat(),
            "root_as_of": res.root_as_of.isoformat(),
            "decisions": n,
            "first_decision": res.decisions[0].at.isoformat() if res.decisions else None,
            "last_decision": res.decisions[-1].at.isoformat() if res.decisions else None,
            "sessions": len(sessions),
            "first_session": sessions[0].isoformat() if sessions else None,
            "last_session": sessions[-1].isoformat() if sessions else None,
        },
        "metrics": metrics,
        "inference": {
            "excess_return": _mean_record(x),
            "sharpe_naive": metrics["sharpe_naive"],
            "sharpe_lo": metrics["sharpe_lo"],
            "note": "the EWC t of the mean excess return per session and both Sharpe ratios: an indication, "
            "not a test (no multiplicity correction, no null)",
        },
        "card_split": split,
        "curves": curves,
        "lookahead_test": {**res.lookahead.to_dict(), "box": res.lookahead.box_text()},
        "journal": {"last_hash": last_hash, "lines": len(lines), "check": check.model_dump(mode="json")},
        "diagnostics": {
            "counters": dict(sorted(res.counters.items())),
            "cache": dict(res.cache_stats),
            "newest_price_age_hours": _ages(lines),
            "universe_exits": _exits(res.decision_lines),
            "corrections_booked": res.counters.get("corrections_booked", 0),
            "delistings": res.counters.get("delistings", 0),
        },
        "disclosures": disclosures,
        "ex_post_metadata": list(res.ex_post_metadata),
        "warnings": warnings,
        "licences": _licences(catalog),
        **_evaluation_blocks(ev, sheet),
        "plain": {
            "question": sheet.question,
            "answer": EXPLORATORY_ANSWER,
            "lookahead": res.lookahead.box_text(),
            **_plain_evaluation(ev, sheet),
            "what_it_does_not_show": does_not_show,
        },
    }
    return StrategyResult.model_validate(_safe(body))


def _evaluation_blocks(ev, sheet) -> dict[str, Any]:
    """The result's evaluation blocks (empty for a cut run). The search block names no ledger path; the null
    reports leave out their timings, so two runs of one sheet on one data differ only in identity and counts."""
    h = sheet.hypothesis
    out: dict[str, Any] = {"hypothesis": None if h is None else h.model_dump(mode="json")}
    if ev is None:
        out.update(registered=None, risk=None, search=None, baselines=[], nulls=None, mde={}, decision=None,
                   exposure=None, net_leg=None, comparisons=None, costs=None)  # fmt: skip
        return out
    nl = getattr(ev, "net_leg", None)
    out.update(
        registered=ev.registered.to_dict(), risk=ev.risk, search=ev.search.to_dict(),
        baselines=[b.to_dict() for b in ev.baselines], nulls=ev.nulls.to_dict(timings=False), mde=ev.mde,
        decision=ev.decision, exposure=getattr(ev, "exposure", None) or None,
        net_leg=None if nl is None else nl.to_dict(),
        comparisons=getattr(ev, "comparisons", None) or None, costs=getattr(ev, "costs", None) or None,
    )  # fmt: skip
    return out  # never ``null_estimate``: a wall-clock figure, held in memory and printed only


def _num(x: float | None) -> str:
    return "not available" if x is None or not math.isfinite(float(x)) else f"{float(x):.4g}"


def _plain_evaluation(ev, sheet) -> dict[str, str | None]:
    """The plain box's evaluation sentences; every number is a field of the result (``search``, ``mde``,
    ``decision``, ``net_leg``, ``costs``): a statistic with 4 significant digits (``_num``), an annual return as a
    percentage with two decimals, a break-even cost with 3 significant digits (``costs.costs_text``)."""
    if ev is None:
        return {
            "n_variants": None,
            "mde_text": None,
            "confidence": None,
            "costs_text": None,
            "null_text": None,
        }
    s = ev.search
    if s.counts is None:
        n_variants = "variants tried: not counted (the run is not in a search ledger)"
    else:
        c = s.counts
        since = "" if c.first_entry_at is None else f" since {c.first_entry_at.date().isoformat()}"
        fam = "the whole ledger" if c.family is None else repr(c.family)
        if c.family is not None and sheet.family is None:  # the family default (family_defaulted)
            fam += " (the sheet id: no family declared)"
        k = s.trials.merged_identical if s.trials is not None else 0
        merged = f"; {k} identical series merged" if k else ""
        n_variants = (f"{_count(c.ledger_variants, 'variant')} tried{since}; {c.family_variants} in family {fam} "
                      f"(N_eff {_num(s.n_eff)}{merged})")  # fmt: skip
    q = ev.registered.quantity
    m = ev.mde.get(q) or {}
    nl = getattr(ev, "net_leg", None)
    judged = nl is not None and nl.judged is not None
    # under the net leg the effect is the margin over the matched reference, not the registered quantity itself
    on = f"over the matched {nl.against.replace('_', '-')} book" if judged else f"on {q}"
    if judged and nl.against == "alpha":
        on = "on the alpha"
    elif judged and nl.against == "scaled_benchmark":
        on = "over the benchmark scaled to the book's exposure"
    if m.get("value") is None:
        mde_text = f"no minimum detectable effect {on}: {m.get('reason') or 'not available'}"
    else:
        beyond = "" if float(ev.registered.threshold) == 0.0 else " beyond the threshold"
        a = m.get("annualised")
        if a is None:
            year = ""
        elif m.get("annualised_units") == "return a year" and math.isfinite(float(a)):
            year = f", about {float(a):.2%} a year"
        else:
            year = f", about {_num(a)} {m.get('annualised_units') or 'a year'}"
        mde_text = (f"with this data an effect below {_num(m['value'])} ({m['units']}{beyond}{year}) {on} could "
                    f"not have been detected (power {_num(m['power'])}, level {_num(m['level'])})")  # fmt: skip
    d = ev.decision
    if nl is not None and nl.judged is not None:  # the analytic leg is the net leg: not the plain DSR or p
        trials = "trial" if nl.n_trials == 1 else "trials"
        first = (f"{_judged_against(nl, sheet)}: t {_num(nl.judged.t)}, Šidák p {_num(nl.corrected_p)} over "
                 f"{nl.n_trials} {trials}")  # fmt: skip
    elif nl is not None and getattr(nl, "clamped", False):  # the net leg is the analytic leg and cannot judge
        from quant_lab.backtest.sheet import EW_EXPOSURE_MAX

        first = (f"the net leg cannot judge: the book's exposure {_num(nl.exposure_raw)}x is beyond "
                 f"±{EW_EXPOSURE_MAX:g}")  # fmt: skip
    elif s.correction == "sidak":
        over = f"N_eff {_num(s.n_eff)}"
        if any(x.code == "net_leg_sidak_full_n" for x in ev.disclosures):  # a long-biased book's plain leg
            over = f"over the family's {_count(nl.n_trials, 'variant')}, not N_eff"
        first = f"Šidák-corrected analytic p {_num(d['analytic_p_corrected'])} ({over})"
        if s.dsr is not None:  # a DSR-indicated hypothesis: the DSR beside it, never the rule
            first += (f"; {s.dsr.label.upper()} {_num(d['dsr'])}: an indication only (it assumes independent "
                      "returns and is conservative after a search)")  # fmt: skip
    else:
        first = f"no hypothesis: uncorrected analytic p {_num(ev.registered.p_one_sided)} for {q}"
    null = "null p not run" if ev.nulls.main is None else f"null p {_num(d['null_p'])}"
    from quant_lab.backtest.costs import costs_text

    bk = d.get("bankrupt")
    broke = "" if not bk else f"; bankrupt on {bk['session']}"
    stated = {"bankrupt"} if bk else set()
    if nl is not None and getattr(nl, "reference_bankrupt", None):
        broke += f"; the reference went bankrupt on {nl.reference_bankrupt}: the net leg cannot judge"
        stated.add("net_leg_reference_bankrupt")
    if nl is not None and getattr(nl, "clamped", False):
        stated.add("net_leg_exposure_clamped")  # said by the first clause
    broke += _cannot_answer(d.get("degraded_reasons") or [], stated=stated)
    costs = getattr(ev, "costs", None) or {}
    return {
        "n_variants": n_variants, "mde_text": mde_text, "confidence": f"{first}; {null}{broke}",
        "costs_text": costs_text(costs) if costs else None, "null_text": _null_text(ev, sheet),
    }  # fmt: skip


REASON_WORDS = {
    "too_few_observations": "too few observations",
    "rho_c_ge_1": "a score too persistent to correct (rho_c at or above 1)",
    "zero_variance": "a series without variance",
    "series_hole": "a hole in the statistic series",
    "independent_shifts_below_min": "too few independent time shifts",
    "finite_shifts_below_min": "too few time shifts with a t",
    "null_draws_below_20": "fewer than 20 usable null draws",
    "null_p_floor_above_level": "a null that cannot reach below 0.05",
    "bankrupt": "a bankruptcy",
    "net_leg_reference_bankrupt": "the net leg's reference went bankrupt first",
    "net_leg_exposure_clamped": "an exposure beyond the matched book's bound",
    "not_recorded": "a run not recorded in a search ledger",
}
"""The plain words of each degraded reason in the plain box (another reason reads with its underscores as spaces)."""


def _cannot_answer(reasons, *, stated: set[str]) -> str:
    """The plain box's tail for a degraded decision: the reasons not already stated, in words."""
    if not reasons:
        return ""
    words = [REASON_WORDS.get(r, r.replace("_", " ")) for r in reasons if r not in stated]
    return f"; cannot answer: {', '.join(words)}" if words else "; the run cannot answer"


def _count(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _judged_against(nl, sheet) -> str:
    """What the net leg judged the book against, in words."""
    x = f"{_num(nl.exposure)}x"
    if nl.against == "equal_weight":
        return f"judged against an equal-weight book at {x} exposure"
    if nl.against == "scaled_benchmark":
        return f"judged against the benchmark scaled to {x} exposure"
    if nl.against == "alpha":
        b = sheet.hypothesis.benchmark if sheet.hypothesis is not None else None
        return "judged by its alpha" + ("" if b is None else f" on {b.entity}")
    return f"net leg vs {nl.against.replace('_', ' ')} at {x}"


def _leg_text(r) -> str:
    from quant_lab.backtest.nulls import NULL_PLAIN_TEXT

    if r.status != "done":
        return f"the {r.kind.replace('_', ' ')} null was {r.status.replace('_', ' ')}."
    if r.compared_on == "gross":
        on = f"compared on gross returns (before costs); net p {_num(r.p_net)}"
    else:
        on = f"compared on the {r.compared_on}"
    return f"{NULL_PLAIN_TEXT[r.kind]} Null p {_num(r.p)}, {on}."


def _null_text(ev, sheet) -> str | None:
    """The plain words of each null leg that ran (``nulls.NULL_PLAIN_TEXT``) beside its p and what it compared,
    and, for a threshold other than 0, what the null leg tests against what the analytic leg tests."""
    legs = [r for r in (ev.nulls.main, ev.nulls.random_text) if r is not None and r.status != "not_run"]
    if not legs:
        return None
    out = " ".join(_leg_text(r) for r in legs)
    h = sheet.hypothesis
    if h is not None and float(h.threshold) != 0.0:
        out += (" The null leg tests that a signal exists (no effect at all under the null); the analytic leg tests "
                f"the threshold {h.threshold:g}.")  # fmt: skip
    return out


def _evaluation_gaps(ev, sheet) -> list[str]:
    """What the evaluation did not show."""
    if ev is None:
        return ["the evaluation (baselines, search, nulls, minimum detectable effect): the run was cut"]
    out = []
    if ev.search.counts is None:
        out.append("the variants tried: the run is not in a search ledger, so it counts as the only trial")
    main, text = ev.nulls.main, ev.nulls.random_text
    if main is None:
        out.append("a null test: evaluation.nulls.draws is unset")
    elif main.status in ("refused", "not_enough_data"):
        out.append(f"a null test: the {main.kind} null was {main.status.replace('_', ' ')}")
    if (
        text is not None
        and text.status == "not_run"
        and any(d.code == "random_text_off" for d in text.disclosures)
    ):
        out.append("whether the text matters: the random-text leg is off, so the rule rests on one null leg")
    for w in ev.warnings:
        if w.code == "baseline_missing":
            out.append(f"a required baseline: {w.message}")
    if not ev.baselines:
        out.append("baselines: none declared")
    if ev.risk is None:
        out.append("risk against a benchmark (beta, correlation): no benchmark declared")
    return out


def _safe(obj: Any) -> Any:
    """``json_safe`` through nested pydantic records (kept as records)."""
    if isinstance(obj, BaseModel):
        return obj
    if isinstance(obj, dict):
        return {str(k): _safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_safe(v) for v in obj]
    return json_safe(obj)
