"""The dry run: the whole study on random text and the real market data.

``dry_run(spec, catalog, out_dir, *, seed=None, null_draws=200, expected_n=None, n_tolerance=0.10,
placebo_alpha=0.05, z_location=3.29, lookahead_instants=3, decision_rule=None, prereg_hash=None,
workers=1) -> DryRunResult`` writes ``out_dir/dryrun.json``. ``dry_run_prereg(prereg, catalog, out_dir,
...)`` runs it with a bound pre-registration's study, decision rule, ``power.expected_n`` and hash.

**What runs.** The study runner (label ``dryrun``) with one change: after the design's rows are built on
the real data, every measure column is recomputed on **one random-text draw**: draw 0 of the random-text
null keyed by ``seed`` (``random_text_lookups(seed, 0, ...)``; ``seed`` defaults to, and for the gate must
be, the study's ``seed``): every vector an i.i.d. random unit vector, every chunk's tokens i.i.d. draws
from the unigram pool of the documents visible at ``as_of`` (``_Run.vocabulary``), keyed by chunk id (a
paragraph repeated verbatim in two documents gets independent tokens), the same draw for
every column. Targets and non-measure controls stay real. Rows whose random-text measures are NaN are
left out (``random_text_dropped``). Every test is then estimated on that frame with the normal legs: the
random-text null with ``null_draws`` draws (the study's per-test seeds; checkpoints carry
``"mode": "dryrun-<seed>"`` so they never mix with a real run's), Freedman–Lane, the date-shift placebo
(event designs), the encoder split, the family decisions.

**Verdict.** ``suspect`` when any leg fails, ``clean`` otherwise; ``failing`` has one entry per cause,
``"<test id>: <code> (<detail>)"``, ``"measure <column>: look_ahead (<what changed or was not known>)"`` or
``"sample: sample_drift (<detail>)"``. The legs:

- ``null_location``: the null's draws are centred away from zero: ``|mean| > z_location · sd / √N`` over
  the ``N`` non-NaN draws (``z_location`` 3.29, two-sided 0.001), or all draws equal and non-zero. On
  random text the statistic has no effect to find, and every implemented statistic (Spearman / partial
  Spearman rho, OLS and rank coefficients, the Pesaran–Timmermann statistic, Fama–MacBeth mean slope,
  top-minus-bottom spread) has 0 as its no-effect value, so a centred-away null means the pipeline
  produces an effect without the text (it reads the target, or the market around the event);
- ``placebo`` (event designs; panels have no date-shift placebo): the two-sided date-shift p is below
  ``placebo_alpha`` / ``m``, ``m`` the size of the largest declared family holding the test (Bonferroni
  over a family; 1 for a test in no family): the event date stands out although the text is noise;
- ``look_ahead``, two checks. (a) ``assert_truncation_invariant`` (``quant_lab.pit.invariance``) on every
  measure column of the study, bound to an event of the sample and run on the real catalog, at the row
  instants (``design.measure_instant``: a panel row's decision instant, an event row's aligned instant, at
  most ``as_of``) of ``lookahead_instants`` (3) kept events (ordered by ``event_known_at``) at positions
  ``floor((j + 1) · n / (instants + 1))``, ``j = 0 … instants - 1`` (evenly spread through the sample).
  A result that changes when rows known after the instant are removed or injected is a look-ahead (e.g.
  a full-sample fit read around the view); so is a result at the instant that differs from the result
  in a view at the study's ``as_of`` (a fit over everything the view shows, not clamped to the item's
  clock; the ``make_context`` contract: an item's value depends only on what was known at its
  availability time); so is a ``LookAheadError`` at the instant (the item reads what was not known when
  its row was decided). A measure that raises the same other ``QuantLabError`` in every view is recorded
  as not testable (any other exception propagates). A measure with no truncation outcome ``invariant`` or
  ``look_ahead`` at any instant (or with no instant at all) has no look-ahead evidence: the dry run is
  suspect (``"measure <column>: lookahead_untested (...)"``) and a ``[lookahead_untested]`` warning is
  recorded in ``warnings``; the gate refuses a suspect dry run. Records carry ``"check":
  "truncation"``. (b) For **every** kept event and every measure naming a ``text_source``, the item
  document must be known at the row's instant (``ItemClocks``): one record per measure, ``"check":
  "item_visibility"``, with ``n_checked``, ``n_not_known``, the first 20 ``event_ids`` and the outcome
  ``visible`` or ``look_ahead``. The run drops such rows (``item_not_known``); the dry run calls the
  study suspect;
- ``sample_drift``: the executed sample differs from the registered one. Registered: the study's
  ``design.sample`` (``start``, ``end``) and ``expected_n``. Executed: the events kept by the sample rule
  and the design's analysed rows on the real data. It differs when (a) ``start`` and ``end`` are both
  declared and the set of calendar years (UTC date of ``event_time``) holding at least one kept event is
  not every year from ``start`` to ``end``; or (b) ``expected_n`` is given and the analysed row count
  differs from it by more than ``n_tolerance`` × ``expected_n`` (relative). Both sides are recorded.

The single-draw decision rule (a test supported on random text) is recorded as information
(``passes_rule``) but is not a criterion: the observed statistic is itself one random-text draw,
exchangeable with the null's, so it passes about ``null_alpha`` of the time whatever the pipeline.

**dryrun.json** (``quant-lab/dryrun/v1``): ``analysis_hash`` (the study's, on the study as given),
``prereg_hash`` (or null), ``decision_rule`` (the one that ran), ``seed``, ``expected_n``, ``criteria``
(``null_draws``, ``placebo_alpha``, ``n_tolerance``, ``z_location``, ``lookahead_instants``), ``verdict``,
``failing``, ``statistics`` (per test), ``lookahead`` (per check), ``sample``, ``snapshot_id``,
``random_text_dropped``, ``warnings`` and ``created_at``. No path. The gate refuses a dry run whose
criteria are weaker than ``DEFAULT_CRITERIA`` (``[dryrun_weakened]``).
"""

from __future__ import annotations

import dataclasses
import json
import math
import warnings
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from threadpoolctl import threadpool_limits

from quant_lab.data.records import Event
from quant_lab.designs import DesignFrame
from quant_lab.designs._common import ItemClocks, row_view
from quant_lab.errors import LookAheadError, QuantLabError
from quant_lab.measures import bind_measure
from quant_lab.pit.invariance import assert_truncation_invariant, results_equal
from quant_lab.pit.view import PointInTimeView
from quant_lab.sources.base import event_known_at
from quant_lab.stats import DecisionRule, TestOutcome, decide, random_text_lookups
from quant_lab.stats._common import check_int, check_open_unit, json_safe
from quant_lab.study.result import Result, TestRecord, WarningRecord
from quant_lab.study.runner import _collect_warnings, _nan, _Run
from quant_lab.study.spec import DecisionRuleSpec, PanelDesignSpec, StudySpec, analysis_hash
from quant_lab.study.validate import MIN_CONFIRMATORY_NULL_DRAWS, validate_study

__all__ = [
    "DEFAULT_CRITERIA",
    "DRYRUN_FILE",
    "DRYRUN_SCHEMA",
    "DryRunResult",
    "dry_run",
    "dry_run_prereg",
]

DRYRUN_FILE = "dryrun.json"
DRYRUN_SCHEMA = "quant-lab/dryrun/v1"
DEFAULT_CRITERIA: dict[str, Any] = {
    "null_draws": MIN_CONFIRMATORY_NULL_DRAWS,  # at least
    "placebo_alpha": 0.05,  # at least (a smaller alpha flags less)
    "n_tolerance": 0.10,  # at most
    "z_location": 3.29,  # at most
    "lookahead_instants": 3,  # at least
}
"""The dry run's default criteria; the gate refuses a dry run made with weaker ones."""


@dataclass(frozen=True)
class DryRunResult:
    verdict: Literal["clean", "suspect"]
    failing: list[str]
    analysis_hash: str
    seed: int = 0
    statistics: dict[str, dict[str, Any]] = field(default_factory=dict)
    sample: dict[str, Any] = field(default_factory=dict)
    lookahead: list[dict[str, Any]] = field(default_factory=list)
    decision_rule: dict[str, Any] = field(default_factory=dict)
    criteria: dict[str, Any] = field(default_factory=dict)


class _DryRun(_Run):
    def __init__(
        self,
        spec: StudySpec,
        catalog: Any,
        out: Path,
        null_draws: int,
        workers: int,
        observed_seed: int,
        ahash: str,
    ) -> None:
        super().__init__(spec, catalog, out, "dryrun", null_draws, workers)
        self.ahash = ahash
        self.observed_seed = observed_seed
        self.checkpoint_tag = f"dryrun-{observed_seed}"
        self.real_rows = 0
        self.random_dropped: list[str] = []
        self.kept: list[Event] = []

    def _observed_frame(
        self, frame: DesignFrame, events: dict[str, Event], view: PointInTimeView
    ) -> DesignFrame:
        self.real_rows = len(frame.df)
        self.kept = list(events.values())
        df = frame.df.copy()
        row_events = [events[eid] for eid in df["event_id"]]
        instants = self.measure_instants(df)
        for col, ms in self.measures.items():
            src = self._vector_source(col)
            dim = self.catalog.get(src).encoder.dim if src is not None else None
            vectors, tokens, _ = random_text_lookups(
                self.observed_seed, 0, dim=dim, vocabulary=self.vocabulary([col])
            )
            v = PointInTimeView(self.catalog, self.spec.as_of, "known_at")
            df[col] = [
                bind_measure(
                    ms.name, e, ms.params, vectors=lambda _v, vectors=vectors: vectors, tokens=tokens
                )(row_view(v, t, "known_at"))
                for e, t in zip(row_events, instants, strict=True)
            ]
        nan = df[list(self.measures)].isna().any(axis=1)
        self.random_dropped = [str(e) for e in df.loc[nan, "event_id"]]
        return dataclasses.replace(frame, df=df.loc[~nan].reset_index(drop=True))


def _passes(r: TestRecord, rule: DecisionRuleSpec) -> bool:
    if r.verdicts:
        return all(v.supported for v in r.verdicts)
    dr = DecisionRule(r.direction, rule.analytic_alpha, rule.null_alpha, rule.bh_q)
    return decide([TestOutcome(r.test_id, _nan(r.estimate), _nan(r.p_analytic), _nan(r.p_null))], dr)[
        0
    ].supported


def _location(values: np.ndarray | None, z: float) -> tuple[bool, dict[str, Any]]:
    if values is None:
        return False, {"n": 0}
    v = values[~np.isnan(values)]
    if v.size < 2:
        return False, {"n": int(v.size)}
    mean, sd = float(v.mean()), float(v.std(ddof=1))
    bound = z * sd / math.sqrt(v.size)
    off = abs(mean) > bound if sd > 0 else mean != 0.0
    return off, {"n": int(v.size), "mean": mean, "sd": sd, "bound": bound}


def _family_size(spec: StudySpec, test_id: str) -> int:
    return max([len(spec.families[f].tests) for f in spec.families_of(test_id)], default=1)


def _instants(kept: list[Event], k: int) -> list[Event]:
    n = len(kept)
    if n == 0:
        return []
    order = sorted(kept, key=lambda e: (event_known_at(e), e.event_id))
    idx = sorted({min(n - 1, (j + 1) * n // (k + 1)) for j in range(k)})
    return [order[i] for i in idx]


def _outcome(fn: Any, view: PointInTimeView) -> tuple[str, Any]:
    try:
        return "ok", fn(view)
    except QuantLabError as err:
        return "error", err.code


def _same(a: tuple[str, Any], b: tuple[str, Any]) -> bool:
    return a[0] == b[0] and (results_equal(a[1], b[1]) if a[0] == "ok" else a[1] == b[1])


def _untested(lookahead: list[dict[str, Any]], columns: list[str]) -> list[str]:
    """Measure columns with no look-ahead evidence: no truncation check at any instant came out
    ``invariant`` or ``look_ahead`` (every one was ``not_testable``, or there was no instant)."""
    tested = {
        r["measure"]
        for r in lookahead
        if r.get("check") == "truncation" and r["outcome"] in ("invariant", "look_ahead")
    }
    return [col for col in columns if col not in tested]


def _untested_warnings(columns: list[str]) -> list[WarningRecord]:
    return [
        WarningRecord(
            code="lookahead_untested",
            message=f"measure {col!r}: not testable at any look-ahead instant: the dry run has no look-ahead "
            "evidence for it",
            count=1,
            origin="run",
        )
        for col in columns
    ]


def _row_instant(runner: _DryRun, e: Event) -> datetime | None:
    """Where the run computes ``e``'s measures: the design's row instant, at most the study's as_of."""
    t = runner.design.measure_instant(e)
    return None if t is None else min(t, runner.spec.as_of)


def _truncation(runner: _DryRun, k: int, seed: int) -> list[dict[str, Any]]:
    out = []
    for j, e in enumerate(_instants(runner.kept, k)):
        t = _row_instant(runner, e)
        for col, ms in runner.measures.items():
            rec: dict[str, Any] = {"check": "truncation", "measure": col, "event_id": e.event_id}
            if t is None:
                rec.update({"at": None, "outcome": "not_testable", "detail": "[calendar_out_of_range]"})
                out.append(rec)
                continue
            rec["at"] = t.isoformat()
            fn = bind_measure(ms.name, e, ms.params)
            try:
                assert_truncation_invariant(fn, runner.catalog, t, rng=np.random.default_rng([seed, j]))
                at_t = _outcome(fn, PointInTimeView(runner.catalog, t))
                at_as_of = _outcome(fn, PointInTimeView(runner.catalog, runner.spec.as_of))
                if _same(at_t, at_as_of):
                    rec["outcome"] = "invariant"
                else:
                    rec.update({"outcome": "look_ahead", "reason": "as_of_view"})
                    rec["detail"] = (
                        f"value at the row's instant {at_t[1]!r} differs from the value in the study's as_of "
                        f"view {at_as_of[1]!r}"
                    )[:400]
            except AssertionError as err:
                rec.update({"outcome": "look_ahead", "reason": "truncation", "detail": str(err)[:400]})
            except LookAheadError as err:  # the item reads what was not known at its own instant
                rec.update({"outcome": "look_ahead", "reason": "not_known", "detail": str(err)[:400]})
            except QuantLabError as err:
                rec["outcome"] = "not_testable"
                rec["detail"] = f"[{err.code}]"
            out.append(rec)
    return out


def _visibility(runner: _DryRun) -> list[dict[str, Any]]:
    """For every kept event and every measure naming a text source: is the item document known at the
    row's instant? One record per measure column."""
    view = PointInTimeView(runner.catalog, runner.spec.as_of)
    placed = [(e, t) for e in runner.kept if (t := _row_instant(runner, e)) is not None]
    out = []
    for col, ms in runner.measures.items():
        clocks = ItemClocks(view, {col: ms}, "known_at")
        if not clocks.sources:
            continue
        late = [e.event_id for e, t in placed if clocks.not_known(e, t)]
        out.append(
            {
                "check": "item_visibility",
                "measure": col,
                "n_checked": len(placed),
                "n_not_known": len(late),
                "event_ids": late[:20],
                "outcome": "look_ahead" if late else "visible",
            }
        )
    return out


def _lookahead(runner: _DryRun, k: int, seed: int) -> list[dict[str, Any]]:
    return _truncation(runner, k, seed) + _visibility(runner)


def _lookahead_failing(rec: dict[str, Any]) -> str:
    col = rec["measure"]
    if rec["check"] == "item_visibility":
        return (
            f"measure {col}: look_ahead (the item document of {rec['n_not_known']} of {rec['n_checked']} kept "
            f"event(s) is not known at the row's instant: {rec['event_ids'][:5]})"
        )
    if rec["reason"] == "not_known":
        return f"measure {col}: look_ahead (reads data not known at the row's instant {rec['at']})"
    if rec["reason"] == "as_of_view":
        return (
            f"measure {col}: look_ahead (its value at {rec['at']} differs from its value in the as_of view)"
        )
    return f"measure {col}: look_ahead (changes when rows known after {rec['at']} are removed or injected)"


def _sample(
    spec: StudySpec, executed: dict[str, Any], n_rows: int, expected_n: int | None, tolerance: float
) -> dict[str, Any]:
    s = spec.design.sample
    years = list(range(s.start.year, s.end.year + 1)) if s.start is not None and s.end is not None else None
    reasons = []
    if years is not None and executed["years"] != years:
        reasons.append(f"executed years {executed['years']} differ from the registered years {years}")
    if expected_n is not None and abs(n_rows - expected_n) > tolerance * expected_n:
        reasons.append(
            f"{n_rows} analysed rows against {expected_n} expected (tolerance {tolerance:.0%} of expected_n)"
        )
    return {
        "registered": {
            "start": s.start.isoformat() if s.start else None,
            "end": s.end.isoformat() if s.end else None,
            "entities": list(s.entities) if s.entities is not None else None,
            "years": years,
            "expected_n": expected_n,
            "n_tolerance": tolerance,
        },
        "executed": {
            "first_event": executed["first_event"],
            "last_event": executed["last_event"],
            "years": executed["years"],
            "n_events_in_sample": executed["n_events_in_sample"],
            "n_rows": n_rows,
        },
        "drift": bool(reasons),
        "reasons": reasons,
    }


def dry_run(
    spec: StudySpec,
    catalog: Any,
    out_dir: str | Path,
    *,
    seed: int | None = None,
    null_draws: int = DEFAULT_CRITERIA["null_draws"],
    expected_n: int | None = None,
    n_tolerance: float = DEFAULT_CRITERIA["n_tolerance"],
    placebo_alpha: float = DEFAULT_CRITERIA["placebo_alpha"],
    z_location: float = DEFAULT_CRITERIA["z_location"],
    lookahead_instants: int = DEFAULT_CRITERIA["lookahead_instants"],
    decision_rule: DecisionRuleSpec | None = None,
    prereg_hash: str | None = None,
    workers: int = 1,
) -> DryRunResult:
    """Run ``spec`` on random text and the real market data; see the module documentation."""
    if not isinstance(spec, StudySpec):
        raise QuantLabError("bad_study", f"spec must be a StudySpec, got {type(spec).__name__}")
    seed = spec.seed if seed is None else check_int(seed, "seed", minimum=0)
    null_draws = check_int(null_draws, "null_draws", minimum=1)
    workers = check_int(workers, "workers", minimum=1)
    lookahead_instants = check_int(lookahead_instants, "lookahead_instants", minimum=0)
    if expected_n is not None:
        expected_n = check_int(expected_n, "expected_n", minimum=1)
    n_tolerance = 0.0 if n_tolerance == 0 else check_open_unit(n_tolerance, "n_tolerance")
    placebo_alpha = check_open_unit(placebo_alpha, "placebo_alpha")
    if isinstance(z_location, bool) or not isinstance(z_location, int | float) or not z_location > 0:
        raise QuantLabError("invalid_parameter", f"z_location must be a number > 0, got {z_location!r}")
    if decision_rule is not None and not isinstance(decision_rule, DecisionRuleSpec):
        raise QuantLabError("invalid_parameter", "decision_rule must be a DecisionRuleSpec")
    ahash = analysis_hash(spec)
    rule = decision_rule if decision_rule is not None else spec.decision_rule
    run_spec = spec.model_copy(update={"decision_rule": rule})
    problems = validate_study(spec, label="dryrun", null_draws=null_draws)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runner = _DryRun(run_spec, catalog, out, null_draws, workers, seed, ahash)
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1, user_api="blas"):
        warnings.simplefilter("always")
        result: Result = runner.execute()
        lookahead = _lookahead(runner, lookahead_instants, seed)
    records = [WarningRecord(code=p.code, message=p.message, count=1, origin="validator") for p in problems]
    records += _collect_warnings(caught)
    untested = _untested(lookahead, list(runner.measures))
    records += _untested_warnings(untested)
    records.sort(key=lambda w: (w.origin != "validator", w.code, w.message))

    statistics: dict[str, dict[str, Any]] = {}
    failing: list[str] = []
    panel = isinstance(spec.design, PanelDesignSpec)
    for r in result.tests:
        off, loc = _location(runner.null_values.get(r.test_id), float(z_location))
        threshold = placebo_alpha / _family_size(spec, r.test_id)
        misbehaves = not panel and r.p_placebo is not None and r.p_placebo < threshold
        statistics[r.test_id] = json_safe(
            {
                "method": r.method,
                "measure": r.measure,
                "target": r.target,
                "direction": r.direction,
                "n": r.n,
                "estimate": r.estimate,
                "p_analytic": r.p_analytic,
                "p_null": r.p_null,
                "null_draws": r.null_draws,
                "null_location": loc,
                "null_off_centre": off,
                "p_fl": r.p_fl,
                "p_placebo": r.p_placebo,
                "placebo_threshold": None if panel else threshold,
                "placebo_misbehaves": misbehaves,
                "passes_rule": _passes(r, rule),
                "observed_draw_seed": seed,
            }
        )
        if off:
            failing.append(
                f"{r.test_id}: null_location (null mean {loc['mean']:.4g} beyond {z_location} SE, "
                f"bound {loc['bound']:.4g}, on random text)"
            )
        if misbehaves:
            failing.append(
                f"{r.test_id}: placebo (date-shift p {r.p_placebo:.4g} < {threshold:.4g} on random text)"
            )
    for rec in lookahead:
        if rec["outcome"] == "look_ahead":
            failing.append(_lookahead_failing(rec))
    for col in untested:  # no evidence is not a clean bill of health
        failing.append(
            f"measure {col}: lookahead_untested (no truncation check could be made at any instant)"
        )
    sample = _sample(spec, result.design["sample"], runner.real_rows, expected_n, n_tolerance)
    if sample["drift"]:
        failing.append(f"sample: sample_drift ({'; '.join(sample['reasons'])})")
    verdict: Literal["clean", "suspect"] = "suspect" if failing else "clean"
    criteria = {
        "null_draws": null_draws,
        "placebo_alpha": placebo_alpha,
        "n_tolerance": n_tolerance,
        "z_location": float(z_location),
        "lookahead_instants": lookahead_instants,
    }
    body = {
        "schema": DRYRUN_SCHEMA,
        "label": "dryrun",
        "study": {"id": spec.id, "label": spec.label},
        "analysis_hash": ahash,
        "prereg_hash": prereg_hash,
        "decision_rule": rule.model_dump(mode="json"),
        "seed": seed,
        "expected_n": expected_n,
        "criteria": criteria,
        "verdict": verdict,
        "failing": failing,
        "statistics": statistics,
        "lookahead": lookahead,
        "sample": sample,
        "snapshot_id": result.snapshot["snapshot_id"],
        "random_text_dropped": runner.random_dropped,
        "warnings": [w.model_dump() for w in records],
        "created_at": datetime.now(UTC).isoformat(),
    }
    (out / DRYRUN_FILE).write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return DryRunResult(
        verdict, failing, ahash, seed, statistics, sample, lookahead, body["decision_rule"], criteria
    )


def dry_run_prereg(prereg: Any, catalog: Any, out_dir: str | Path, **kwargs: Any) -> DryRunResult:
    """``dry_run`` on a bound pre-registration's study, with its decision rule, ``power.expected_n`` and
    analysis hash (recorded as ``prereg_hash``)."""
    return dry_run(
        prereg.study_spec,
        catalog,
        out_dir,
        expected_n=prereg.power.expected_n,
        decision_rule=prereg.decision_rule,
        prereg_hash=prereg.analysis_hash,
        **kwargs,
    )
