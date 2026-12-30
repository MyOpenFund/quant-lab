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
- ``disclosures``, ``ex_post_metadata``, ``warnings`` (``all_decisions_skipped``; ``RUN_WARNED`` disclosures;
  ``most_orders_cancelled``
  when more than ``CANCELLED_WARN_SHARE`` of the orders placed were cancelled unfilled), ``licences``;
- the evaluation blocks (``BacktestResult.evaluation``, ``evaluate.Evaluation``): ``hypothesis``, ``registered``,
  ``risk``, ``search`` (counts, trials, correction (``sidak``, or ``dsr`` in results written before the Sidak
  route), the plain leg's corrected p, ``corrected_p_leg``, the DSR as an indication,
  ``first_entry_at``, ``ledger_check.ok``, ``by_quantity``; no ledger path), ``baselines``, ``nulls`` (the reports
  without their timings), ``mde``, ``decision`` (the rule's components, ``analytic_leg``, ``verdict`` None),
  ``exposure`` and ``net_leg`` (``Evaluation.exposure``, ``Evaluation.net_leg``); ``None`` blocks for a cut run
  (``evaluation_not_run``);
- ``ledger``: the run's search-ledger identity, ``{run_id, prefix_hash}`` (``None`` for a run recorded in no
  ledger, and in results written before it), read by ``read_result``;
- ``exits``: under a table of exits (``exits.exits_block``), the exits booked by case, each share's, and the gain
  beside the one with the same predictions and every exit at ``delisting_return``; ``None`` without a table;
- ``conclusion``: does it gain, can we conclude (``conclusion.conclude`` on the result body as written, with the
  effective useful gain ``sheet.effective_useful_gain`` and ``Evaluation.gain_inputs``; a cut run's cannot answer);
  ``None`` in results written before it;
- ``plain``: the question, the conclusion's two sentences (``gain_text``, ``conclusion_text``), the answer, the
  look-ahead box, ``n_variants``, ``mde_text``, ``confidence`` (each
  number a field of the result; the net leg's line when it judges the analytic leg) and what the run does not
  show.

``read_result(run_dir, *, ledger=None)`` reads a completed run directory later: the result as written and the runs
recorded after it in the ledger as it stands (``ReadResult``: ``result``, ``since`` (``search.SinceRun``),
``notices``, ``conclusion``, ``conclusion_now``, ``plain``). It reads ``status.json`` and ``result.json``: the run's
ledger run id, prefix hash, p and leg from the result, its sheet hash, variant and family from its start entry;
``sheet.yaml`` only for the useful gain of a result written before results concluded, when it hashes to the
result's sheet hash.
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

from quant_lab.backtest.conclusion import conclude, conclusion_of
from quant_lab.backtest.exits import exits_block
from quant_lab.backtest.jobs import scrub_paths
from quant_lab.backtest.journal import check_journal_lines, journal_genesis
from quant_lab.backtest.metrics import excess_returns, performance_metrics
from quant_lab.backtest.sheet import effective_useful_gain
from quant_lab.errors import QuantLabError
from quant_lab.stats._common import json_safe
from quant_lab.stats.hac import hac_mean

__all__ = [
    "CANCELLED_WARN_SHARE",
    "EXPLORATORY_ANSWER",
    "LEDGER_NOT_CHECKED",
    "STRATEGY_RESULT_SCHEMA",
    "CardSplit",
    "PlainBox",
    "ReadResult",
    "SplitSide",
    "StrategyResult",
    "build_strategy_result",
    "first_release_curve",
    "load_strategy_result",
    "read_result",
    "run_sheet",
]

STRATEGY_RESULT_SCHEMA = "quant-lab/backtest-result/v1"
EXPLORATORY_ANSWER = "indication, not a test"
# most_orders_cancelled: more than this share of the orders placed were cancelled unfilled [OURS].
RUN_WARNED = ("decimal_rate_above_one", "cash_rate_high", "traded_without_cost", "frozen_not_checked")
"""The run's disclosures that are also its result's warnings: a cash rate likely in the wrong units, a traded
class without a declared cost, or prices that could not be checked against their recap's (``backtest run``)."""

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
    gain_text: str | None = None
    conclusion_text: str | None = None
    answer: Literal["indication, not a test"]
    lookahead: str
    n_variants: str | None = None
    mde_text: str | None = None
    confidence: str | None = None
    costs_text: str | None = None
    exits_text: str | None = None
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
    ledger: dict[str, str] | None = None
    conclusion: dict[str, Any] | None = None
    exits: dict[str, Any] | None = None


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

    warnings.extend(Notice(code=d.code, message=d.message, count=d.count) for d in res.disclosures
                    if d.code in RUN_WARNED)  # fmt: skip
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
    exits = exits_block(res)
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
        "ledger": _ledger_record(res),
        "exits": exits,
        "plain": {
            "question": sheet.question,
            "answer": EXPLORATORY_ANSWER,
            "lookahead": res.lookahead.box_text(),
            **_plain_evaluation(ev, sheet),
            "exits_text": None if exits is None else exits["text"],
            "what_it_does_not_show": does_not_show,
        },
    }
    first = StrategyResult.model_validate(_safe(body))
    written = first.model_dump(mode="json", by_alias=True)  # the body as result.json holds it
    inputs = ev.gain_inputs if ev is not None else {}
    block = conclude(
        written, useful_gain=effective_useful_gain(sheet),
        useful_gain_source="sheet" if effective_useful_gain(sheet) == float(sheet.evaluation.useful_gain) else "threshold",
        volatility_annual=inputs.get("volatility_annual"), net_mean_annual=inputs.get("net_mean_annual"),
        reference_compounded=inputs.get("reference_compounded"), shuffle=_shuffle_test(sheet),
        benchmark_compounded=inputs.get("benchmark_compounded"), longest_period=_longest_period(sheet),
    )  # fmt: skip
    written["conclusion"] = block
    written["plain"].update(gain_text=block["gain"]["text"], conclusion_text=block["text"])
    return StrategyResult.model_validate(written)


def _longest_period(sheet) -> bool | None:
    """Whether the period takes every price there is: ``brief.complete`` set both ends itself, from the first day the
    signal can be computed to the last price. None for a sheet that does not say who chose its period."""
    if sheet.brief is None:
        return None
    return all(sheet.brief.decided.get(p) == "default" for p in ("period.start", "period.end"))


def _shuffle_test(sheet) -> dict[str, Any] | None:
    """The sheet's shuffle test as ``conclude`` describes it: its kind, the years the time shift needs when the period is
    too short for it (else None), and the number of instruments (None for members that vary). None when the sheet's
    model or schedule cannot say."""
    from quant_lab.backtest.explain import main_null
    from quant_lab.backtest.nulls import time_shift_plan

    try:
        plan = time_shift_plan(sheet, nominal=True)
    except QuantLabError:
        return None
    static = sheet.universe.static
    return {
        "kind": main_null(sheet),
        "years_needed": None if plan.reachable else math.ceil(plan.years_needed),
        "names": None if static is None else len(static.entities),
    }


def _ledger_record(res) -> dict[str, str] | None:
    """The run's search-ledger identity, ``{run_id, prefix_hash}`` (its start entry's run id and its completion
    entry's hash), for a reader of the result later (``read_result``); ``None`` for a run recorded in no ledger."""
    led = getattr(res, "ledger", None) or {}
    if not led.get("recorded"):
        return None
    return {"run_id": str(led["run_id"]), "prefix_hash": str(led["prefix_hash"])}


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
            why = ("it assumes independent returns" if s.dsr.label == "psr"
                   else "it assumes independent returns and is conservative after a search")  # fmt: skip
            first += f"; {s.dsr.label.upper()} {_num(d['dsr'])}: an indication only ({why})"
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
    "seed_twin_draws_missing": "an earlier run without usable stored null draws",
    "null_draws_too_few_to_pass": "too few null draws for a pass to count",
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


# --- reading a result later ----------------------------------------------------------------------------------

LEDGER_NOT_CHECKED = "off"
"""``read_result(..., ledger=LEDGER_NOT_CHECKED)`` reads no ledger: ``since.status`` is ``not_checked``."""


@dataclasses.dataclass(frozen=True)
class ReadResult:
    """A run directory's result read later (``read_result``): the ``result`` as written, ``since`` (the runs
    recorded after it, ``search.SinceRun``, with what the result recorded), ``notices`` (``runs_recorded_after``,
    ``variant_in_other_family``, ``starts_without_variant_hash``, ``run_matched_by_content``,
    ``then_differs_from_recorded``, ``ledger_unreadable``), ``conclusion`` (the result's block at the run,
    ``conclusion.conclusion_of``), ``conclusion_now`` (the same block restated on today's count, ``_conclusion_now``;
    None without one) and ``plain``: the conclusion at the run and today ("At the run: significant after 1 try;
    today: cannot conclude after 31 tries."), then the result's plain confidence line prefixed with the Šidák p on
    today's count, on the count then and as recorded ("Šidák p on today's count 0.486 (on the count then 0.053; at
    the run: recorded 0.053 by Šidák); ...")."""

    result: StrategyResult
    since: Any
    notices: tuple[Notice, ...]
    plain: str
    conclusion: dict[str, Any] | None = None
    conclusion_now: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return _safe({
            "run_id": self.result.run_id, "sheet": self.result.sheet.model_dump(mode="json", by_alias=True),
            "plain": self.plain, "conclusion": self.conclusion, "conclusion_now": self.conclusion_now,
            "decision": self.result.decision, "since": self.since.to_dict(),
            "notices": [n.model_dump(mode="json") for n in self.notices],
        })  # fmt: skip


def _leg_of(result: StrategyResult) -> tuple[str, float | None, float | None]:
    """``(leg, registered p, net leg p)`` from the result's recorded blocks: ``net_leg`` when the net leg judged the
    analytic leg, ``full_n`` for a long-biased book's plain leg (beyond ``evaluate.FULL_N_GAP``, the net leg not
    judging nor clamped), else ``registered``."""
    from quant_lab.backtest.conclusion import leg_kind

    p = (result.registered or {}).get("p_one_sided")
    kind = leg_kind({"decision": result.decision, "net_leg": result.net_leg})
    if kind == "net_leg":
        return kind, p, ((result.net_leg or {}).get("judged") or {}).get("p_one_sided")
    return kind, p, None


def _recorded_count(result: StrategyResult, leg: str) -> float | None:
    """The count the result's correction used: N_eff, or the family's variants for the net leg and a long-biased
    book's plain leg."""
    trials = (result.search or {}).get("trials") or {}
    v = trials.get("n" if leg != "registered" else "n_eff")
    return None if v is None else float(v)


def _prefix_counts(entries, done: int, family: str | None) -> tuple[int, int, Any]:
    """``(ledger runs, family runs, first entry)`` of the prefix ending at ``entries[done]``."""
    from quant_lab.backtest.search import _start_family

    starts = [e for e in entries[: done + 1] if e.kind == "start"]
    fam = len(starts) if family is None else sum(1 for e in starts if _start_family(e) == family)  # "*": all
    return len(starts), fam, entries[0].at if entries else None


def _match_by_content(entries, result: StrategyResult) -> tuple[str | None, str | None, int, str | None]:
    """A result written before results carried their ledger run id: ``(run id, completion hash, matches, status)``.
    A candidate is a completed run whose start entry records the result's sheet hash and data fingerprint, whose
    completion records its registered estimate and observation count (each compared when both sides have it), and
    whose prefix reproduces the counts the result records (ledger runs, family runs, first entry); the earliest
    match is taken. Without one the status says why: ``ledger_changed`` when a start of that sheet and data is
    there (its completion lost, or its prefix changed) or the ledger's first entry is the result's, else
    ``run_not_in_ledger``."""
    from quant_lab.backtest.search import _start_family

    reg = result.registered or {}
    search = result.search or {}
    counts = search.get("counts") or {}
    first = search.get("first_entry_at")
    first_at = None if first is None else datetime.fromisoformat(first)
    starts = {e.run_id: e for e in entries if e.kind == "start" and e.kind_of_run == "run"
              and e.sheet_hash == result.sheet.sheet_hash
              and e.data_fingerprint == result.data_fingerprint.snapshot_id}  # fmt: skip
    est, n = reg.get("estimate"), reg.get("n")
    found = []
    for i, e in enumerate(entries):
        if e.kind != "complete" or e.run_id not in starts:
            continue
        if est is not None and e.estimate is not None and not math.isclose(e.estimate, est, rel_tol=1e-12):
            continue
        if n is not None and e.n is not None and e.n != n:
            continue
        runs, fam, at = _prefix_counts(entries, i, _start_family(starts[e.run_id]))
        if (counts.get("ledger_runs") in (None, runs) and counts.get("family_runs") in (None, fam)
                and (first_at is None or at == first_at)):  # fmt: skip
            found.append(e)
    if found:
        return found[0].run_id, found[0].hash, len(found), None
    same = first_at is not None and bool(entries) and entries[0].at == first_at
    return None, None, 0, "ledger_changed" if starts or same else "run_not_in_ledger"


SEARCH_NOTICE_CODES = (
    "ledger_not_default",
    "family_small_ledger_large",
    "variant_in_other_family",
    "seed_twin_in_other_family",
    "test_variants",
    "seed_variants",
    "useful_gain_changed",
)
"""The run's search disclosures that ``read_result`` carries into its notices."""

_ROUTE_WORDS = {"sidak": "Šidák", "dsr": "the deflated Sharpe ratio (1 − DSR)", "none": "no correction"}


def _headline(result: StrategyResult, since) -> str:
    """The plain line's head: the Šidák p on today's count, on the count then, and what the result recorded; the
    whole ledger's count when the run's variant is also in another family."""
    d = result.decision or {}
    hyp = d.get("correction") not in (None, "none")
    what = "Šidák p" if hyp else "Šidák p of the registered quantity"
    if since.corrected_p_now is None and since.corrected_p_then is None:
        return f"{what} not available ({since.status.replace('_', ' ')})"
    if hyp:
        rec = (f"at the run: recorded {_num(since.corrected_p_recorded)} by "
               f"{_ROUTE_WORDS.get(since.correction_recorded, since.correction_recorded)}")  # fmt: skip
    else:
        rec = "at the run: no corrected p recorded (no hypothesis)"
    now, then, wide = since.corrected_p_now, since.corrected_p_then, since.ledger_wide_corrected_p_now
    if since.renamed is not None:
        fam = since.renamed["family"]
        where = "the whole ledger" if fam is None else f"family {fam!r}"
        thing = "stored series" if since.renamed.get("by") == "series" else "variant"
        return (f"{what} on the whole ledger's count {_num(wide)} (the {thing} is also in {where}; on today's "
                f"family count {_num(now)}, on the count then {_num(then)}; {rec})")  # fmt: skip
    ledger = (
        ""
        if wide is None or now is None or _num(wide) == _num(now)
        else f"; over the whole ledger {_num(wide)}"
    )
    if since.status == "current" and _num(now) == _num(then):
        return f"{what} {_num(now)}, unchanged since the run{ledger} ({rec})"
    return f"{what} on today's count {_num(now)} (on the count then {_num(then)}{ledger}; {rec})"


_STATUS_WORDS = {
    "significant": "significant",
    "cannot_conclude": "cannot conclude",
    "no_useful_gain": "no useful gain",
    "cannot_answer": "cannot answer",
}

_SINCE_WORDS = {
    "not_checked": "no ledger read",
    "not_recorded": "the run was recorded in no ledger",
    "run_not_in_ledger": "the run is not in this ledger",
    "ledger_changed": "the ledger changed",
}


def run_sheet(d: Path, result: StrategyResult):
    """The run's own sheet: ``sheet.yaml`` in the run directory when it loads and hashes to the result's sheet hash,
    today's or an earlier revision's (``sheet.earlier_sheet_hash``); else None (a sheet missing, refused, its model
    not installed, or edited)."""
    from quant_lab.backtest.sheet import (
        EARLIER_SHEET_REVISIONS,
        earlier_sheet_hash,
        load_sheet,
        verified_sheet_hash,
    )

    f = d / "sheet.yaml"
    if not f.is_file():
        return None
    want = result.sheet.sheet_hash
    try:
        sheet = load_sheet(f)
        ok = verified_sheet_hash(sheet) == want or any(
            earlier_sheet_hash(sheet, revision=r) == want for r in EARLIER_SHEET_REVISIONS
        )
    except (QuantLabError, ValueError, OSError):
        return None
    return sheet if ok else None


def _finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _conclusion_now(result: StrategyResult, block: Mapping[str, Any], since) -> dict[str, Any] | None:
    """``block`` (the conclusion at the run) restated on today's count: ``conclude`` with ``count`` the count now
    (``since.n_eff_now``; the whole ledger's, ``ledger_wide_n_eff_now``, when the run's variant is also in another
    family), its Šidák p, and ``tries`` the count itself on a variants leg, else the tries at the run plus the new
    variants since (``variants_after``; on the whole ledger, its variants at the run plus ``ledger_variants_after``).
    The useful gain, the volatility, the mean net return and the reference's return are the block's. None when the
    count or the p now is not a finite number (``conclude`` would silently keep the run's)."""
    wide = since.renamed is not None
    count = since.ledger_wide_n_eff_now if wide else since.n_eff_now
    p = since.ledger_wide_corrected_p_now if wide else since.corrected_p_now
    if not (_finite_number(count) and _finite_number(p)) or float(count) < 1.0:
        return None
    nb, gain = block.get("numbers") or {}, block.get("gain") or {}
    tries: int | None
    if since.counts == "variants":
        tries = round(float(count))
    else:
        base = ((result.search or {}).get("counts") or {}).get("ledger_variants") if wide else nb.get("tries")
        after = since.ledger_variants_after if wide else since.variants_after
        tries = int(base) + int(after) if _finite_number(base) and _finite_number(after) else None
    body = result.model_dump(mode="json", by_alias=True)
    body.pop("conclusion", None)
    return conclude(
        body, useful_gain=float(nb["useful_gain"]), useful_gain_source=nb.get("useful_gain_source") or "sheet",
        volatility_annual=nb.get("volatility_annual"), net_mean_annual=gain.get("net_annual"),
        reference_compounded=gain.get("reference_compounded"), count=float(count), tries=tries,
        corrected_p=float(p), computed_later=True, shuffle=nb.get("shuffle"),
        benchmark_compounded=gain.get("benchmark_compounded"), longest_period=nb.get("longest_period"),
    )  # fmt: skip


def _conclusion_line(then: Mapping[str, Any], now: Mapping[str, Any] | None, since) -> str:
    """The plain line's first sentence: the status at the run and today, with their tries."""

    def said(c: Mapping[str, Any]) -> str:
        tries = (c.get("numbers") or {}).get("tries_text")
        return _STATUS_WORDS.get(c["status"], c["status"]) + (f" after {tries}" if tries else "")

    at_run = said(then)
    if now is None and since.status in ("current", "runs_after") and then.get("status") == "cannot_answer":
        line = (
            f"{at_run}, at the run and today (its reasons do not depend on the count)"  # nothing to restate
        )
    elif now is None:
        why = _SINCE_WORDS.get(since.status, since.status.replace("_", " "))
        line = f"at the run: {at_run}; today: not known ({why})"
    elif said(now) == at_run:
        line = f"{at_run}, at the run and today"
    else:
        line = f"at the run: {at_run}; today: {said(now)}"
    return line[0].upper() + line[1:] + "."


def read_result(run_dir: str | Path, *, ledger: str | Path | None = None) -> ReadResult:
    """Read a completed run directory's ``result.json`` and the runs recorded after it in ``ledger`` (default
    ``search.resolve_ledger``: ``QUANT_LAB_LEDGER``, else ``~/.quant-lab/ledger/``; ``"off"`` reads none). The
    run's ledger run id and prefix hash, its p and its leg come from the result; its sheet hash, variant and family
    from its start entry in the ledger (``search.since_run``); ``sheet.yaml`` only for the useful gain of a result
    without a conclusion (``run_sheet``). The conclusion at the run is ``conclusion.conclusion_of``, today's
    ``_conclusion_now``; ``plain`` starts with both (``_conclusion_line``). A result
    written before results carried their ledger run id (``ledger`` absent) is matched by content
    (``_match_by_content``, notice ``run_matched_by_content``). An unreadable ledger is ``ledger_changed``
    (notice ``ledger_unreadable``). ``[run_not_completed]`` for a directory whose status is not ``completed``;
    ``[bad_result]`` for an unreadable result."""
    from quant_lab.backtest.jobs import require_completed
    from quant_lab.backtest.search import SearchLedger, SinceRun, since_run

    d = Path(run_dir)
    if not d.is_dir():
        raise QuantLabError("bad_result", f"no run directory {d.name!r}")
    require_completed(d)
    if not (d / "result.json").is_file():
        raise QuantLabError("bad_result", f"no result.json in the run directory {d.name!r}")
    result = load_strategy_result(d / "result.json")
    notices: list[Notice] = []
    search = result.search
    leg, p, p_net = _leg_of(result)
    if search is None:
        since = SinceRun("not_checked")
    elif search.get("counts") is None:
        since = SinceRun("not_recorded")
    elif isinstance(ledger, str) and ledger == LEDGER_NOT_CHECKED:
        since = SinceRun("not_checked")
    else:
        book = SearchLedger(ledger)
        try:
            entries = book.entries()
        except QuantLabError as e:
            if e.code != "ledger_corrupt":
                raise
            entries = None
            since = SinceRun("ledger_changed")
            notices.append(
                Notice(code="ledger_unreadable", message=f"the ledger cannot be read: {e.message}")
            )
        if entries is not None:
            rec = result.ledger or {}
            run_id, prefix_hash = rec.get("run_id"), rec.get("prefix_hash")
            status = None
            if run_id is None:
                run_id, prefix_hash, k, status = _match_by_content(entries, result)
                if run_id is not None:
                    notices.append(Notice(code="run_matched_by_content", message=(
                        "the result predates the ledger run id in results: its run was matched by its sheet hash, "
                        "data fingerprint, registered estimate and count, and the ledger runs, family runs and "
                        f"first entry its result records ({k} match{'es' if k != 1 else ''}"
                        f"{', the earliest taken' if k > 1 else ''})"), count=k))  # fmt: skip
            if run_id is None:
                since = SinceRun(status or "run_not_in_ledger")
            else:
                first = search.get("first_entry_at")
                trials = search.get("trials") or {}
                since = since_run(
                    entries, run_id=run_id, prefix_hash=prefix_hash, p_one_sided=p, leg=leg, net_leg_p=p_net,
                    path=book.path, min_common=trials.get("min_common"),
                    first_entry_at=None if first is None else datetime.fromisoformat(first),
                )  # fmt: skip
            gone = _removed_series(book, entries) if since.status in ("current", "runs_after") else []
            if gone:  # m2 of #15: a cut tail leaves the prefix whole; its series files remain
                since = SinceRun("ledger_changed")
                notices.append(Notice(code="ledger_entries_removed", message=(
                    f"{len(gone)} series file{'s' if len(gone) != 1 else ''} of the ledger "
                    f"{'have' if len(gone) != 1 else 'has'} no entry: entries recorded after this run were removed, "
                    "so today's count cannot be known"), count=len(gone)))  # fmt: skip
    dec = result.decision or {}
    since = dataclasses.replace(since, corrected_p_recorded=dec.get("analytic_p_corrected"),
                                correction_recorded=dec.get("correction"))  # fmt: skip
    if since.status == "runs_after":
        notices.append(Notice(code="runs_recorded_after", message=(
            f"{since.ledger_runs_after} run{'s' if since.ledger_runs_after != 1 else ''} started and "
            f"{since.completed_after} completed after this one ({since.runs_after} started in its family, "
            f"{since.variants_after} new variant{'s' if since.variants_after != 1 else ''}): the Šidák p on "
            f"today's count is {_num(since.corrected_p_now)}, {_num(since.ledger_wide_corrected_p_now)} over the "
            "whole ledger"), count=since.ledger_runs_after))  # fmt: skip
    if since.renamed is not None:
        r = since.renamed
        where = "the whole ledger (family '*')" if r["family"] is None else f"family {r['family']!r}"
        notices.append(Notice(code="variant_in_other_family", message=(
            f"this run's {'stored series' if r.get('by') == 'series' else 'variant'} is also recorded in {where} "
            f"({r['variants']} variant{'s' if r['variants'] != 1 else ''}): a renamed family does not reset the "
            "search"), count=int(r["variants"])))  # fmt: skip
    if since.seed_twin is not None and since.renamed is None:
        t = since.seed_twin
        where = "the whole ledger (family '*')" if t["family"] is None else f"family {t['family']!r}"
        notices.append(Notice(code="seed_twin_in_other_family", message=(
            f"another seed of this run's sheet is recorded in {where} ({t['variants']} variant"
            f"{'s' if t['variants'] != 1 else ''}): a near-duplicate under another family name"),
            count=int(t["variants"])))  # fmt: skip
    have = {n.code for n in notices}
    for d in result.disclosures:  # the run's own search disclosures, as the result recorded them
        if d.code in SEARCH_NOTICE_CODES and d.code not in have:
            notices.append(Notice(code=d.code, message=f"at the run: {d.message}", count=d.count))
    if since.unhashed_starts:
        notices.append(Notice(code="starts_without_variant_hash", message=(
            f"{since.unhashed_starts} start entr{'ies' if since.unhashed_starts != 1 else 'y'} of the ledger carry "
            "no variant hash (written before it): the renamed-variant check cannot see them"),
            count=since.unhashed_starts))  # fmt: skip
    _then_vs_recorded(result, since, leg, notices)
    block = conclusion_of(
        result, sheet=None if result.conclusion is not None else run_sheet(Path(run_dir), result)
    )
    now = _conclusion_now(result, block, since)
    head = _headline(result, since)
    plain = (head if result.plain.confidence is None
             else f"{head}; older technical line, kept for the audit: {result.plain.confidence}")  # fmt: skip
    plain = f"{_conclusion_line(block, now, since)} {plain}"
    return ReadResult(result, since, tuple(notices), plain, block, now)


def _removed_series(book, entries) -> list[str]:
    """The series files of ``book`` whose run has no start entry at all: the trace of entries removed (a cut tail),
    not of a completion whose append failed (its start and failure entries are there). Read twice when one is
    found, so a run recorded between the two reads is not taken for one removed."""
    from quant_lab.backtest.search import orphan_series

    def gone(es) -> list[str]:
        started = {e.run_id for e in es if e.kind == "start"}
        return [
            f
            for f in orphan_series(book.path, es)
            if f.rsplit("/", 1)[-1].removesuffix(".parquet") not in started
        ]

    first = gone(entries)
    if not first:
        return first
    try:
        return gone(book.entries())
    except QuantLabError:  # unreadable on the second read: the first read stands
        return first


def _then_vs_recorded(result: StrategyResult, since, leg: str, notices: list[Notice]) -> None:
    """``then_differs_from_recorded`` when the count or the Šidák p recomputed on the run's prefix is not what the
    result recorded (another route, as the DSR's, or a ledger read differently)."""
    if since.corrected_p_then is None:
        return
    count = _recorded_count(result, leg)
    p_rec = since.corrected_p_recorded
    count_ok = count is None or math.isclose(count, since.n_eff_then, rel_tol=1e-9)
    p_ok = p_rec is None or math.isclose(p_rec, since.corrected_p_then, rel_tol=1e-9, abs_tol=1e-15)
    if count_ok and p_ok and since.correction_recorded in ("sidak", "none", None):
        return
    route = _ROUTE_WORDS.get(since.correction_recorded, since.correction_recorded)
    notices.append(Notice(code="then_differs_from_recorded", message=(
        f"on the run's prefix today's route gives the Šidák p {_num(since.corrected_p_then)} over "
        f"{_num(since.n_eff_then)}; the result recorded {_num(p_rec)} by {route} over {_num(count)}")))  # fmt: skip
