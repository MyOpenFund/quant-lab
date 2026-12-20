"""The dry run: the whole study on random text and the real market data (spec §5.10).

``dry_run(spec, catalog, out_dir, *, seed, null_draws=200, expected_n=None, n_tolerance=0.10,
placebo_alpha=0.05, decision_rule=None, workers=1) -> DryRunResult`` writes ``out_dir/dryrun.json``.
``dry_run_prereg(prereg, catalog, out_dir, *, seed, ...)`` runs it with a pre-registration's study,
decision rule and ``power.expected_n``.

**What runs.** The study runner (``run_study``'s machinery, label ``dryrun``) with one change: after the
design's rows are built on the real data, every measure column is recomputed on **one random-text draw**
keyed by ``seed`` (draw 0 of ``random_text_null(seed=seed)``: every vector replaced by an i.i.d. random
unit vector, every text's tokens shuffled within the text, the same draw for every column). Targets and
non-measure controls stay real. Rows whose random-text measures are NaN are left out (counted in
``random_text_dropped``). Every test is then estimated on that frame with the normal inference legs:
the random-text null with ``null_draws`` draws (its seeds and the Freedman–Lane seeds are the study's;
checkpoints carry ``"mode": "dryrun-<seed>"`` in their identity, so they are never shared with a real run),
Freedman–Lane with the study's draws, the date-shift placebo, the encoder split.

**Verdict.** ``suspect`` when any of these holds, ``clean`` otherwise; ``failing`` lists one entry per
cause, ``"<test id>: <code> (<detail>)"`` or ``"sample: sample_drift (<detail>)"``:

- ``decision_rule``: a test passes the decision rule on random text: supported in one of its families,
  or, for a test in no family, by ``decide`` on that test alone with its direction. The rule is
  ``decision_rule`` when given (the pre-registration's), else the study's;
- ``placebo``: the date-shift placebo misbehaves on random text: its two-sided p is below
  ``placebo_alpha`` (0.05), i.e. the event date stands out from the shifted dates although the text
  carries no information. A pipeline that reads the market around the event, or text the study could
  not have read (a full-sample fit), makes the real date special and is caught here;
- ``sample_drift``: the executed sample differs from the registered one. Registered: the study's
  ``design.sample`` (``start``, ``end``) and ``expected_n``. Executed: the events kept by the sample rule
  and the design's analysed rows on the real data. It differs when (a) ``start`` and ``end`` are both
  declared and the set of calendar years (UTC date of ``event_time``) holding at least one kept event is
  not every year from ``start`` to ``end`` (a registered year without data, e.g. a source that starts
  later than declared); or (b) ``expected_n`` is given and the analysed row count differs from it by more
  than ``n_tolerance`` × ``expected_n`` (0.10, relative). With only one bound declared, (a) is not checked.
  Both sides are recorded under ``sample``.

**dryrun.json** (``quant-lab/dryrun/v1``): ``analysis_hash`` (the study's, ``analysis_hash(spec)``, on
the study as given, whatever rule ran), ``decision_rule`` (the one that ran), ``seed``, ``null_draws``,
``placebo_alpha``, ``verdict``, ``failing``, ``statistics`` (per test: method, measure, target,
direction, n, estimate, the analytic, null, Freedman–Lane and placebo p, ``passes_rule``,
``placebo_misbehaves``, ``observed_draw_seed``), ``sample`` (registered, executed, drift, reasons),
``snapshot_id``, ``random_text_dropped``, ``warnings`` (validator problems and run warnings, as in a
result) and ``created_at``. No path: data appear by snapshot id, sources by catalog name.

**Limit.** Bag-of-words measures (term counts, TF-IDF) do not change under a within-text token shuffle,
so on them the dry run sees the real text: a real term effect whose placebo stands out is flagged like a
leak. The verdict says the analysis needs a look, not that it is wrong.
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

from threadpoolctl import threadpool_limits

from quant_lab.data.records import Event
from quant_lab.designs import DesignFrame
from quant_lab.errors import QuantLabError
from quant_lab.measures import bind_measure
from quant_lab.pit.view import PointInTimeView
from quant_lab.stats import DecisionRule, TestOutcome, decide, random_text_null
from quant_lab.stats._common import json_safe
from quant_lab.study.result import Result, TestRecord, WarningRecord
from quant_lab.study.runner import _collect_warnings, _nan, _num, _Run
from quant_lab.study.spec import DecisionRuleSpec, StudySpec, analysis_hash
from quant_lab.study.validate import validate_study

__all__ = [
    "DEFAULT_DRYRUN_NULL_DRAWS",
    "DEFAULT_N_TOLERANCE",
    "DEFAULT_PLACEBO_ALPHA",
    "DRYRUN_FILE",
    "DRYRUN_SCHEMA",
    "DryRunResult",
    "dry_run",
    "dry_run_prereg",
]

DRYRUN_FILE = "dryrun.json"
DRYRUN_SCHEMA = "quant-lab/dryrun/v1"
DEFAULT_DRYRUN_NULL_DRAWS = 200
DEFAULT_PLACEBO_ALPHA = 0.05
DEFAULT_N_TOLERANCE = 0.10


@dataclass(frozen=True)
class DryRunResult:
    verdict: Literal["clean", "suspect"]
    failing: list[str]
    analysis_hash: str
    seed: int = 0
    statistics: dict[str, dict[str, Any]] = field(default_factory=dict)
    sample: dict[str, Any] = field(default_factory=dict)
    decision_rule: dict[str, Any] = field(default_factory=dict)
    null_draws: int = 0


class _DryRun(_Run):
    def __init__(self, spec: StudySpec, catalog: Any, out: Path, null_draws: int, workers: int,
                 observed_seed: int, ahash: str) -> None:
        super().__init__(spec, catalog, out, "dryrun", null_draws, workers)
        self.ahash = ahash
        self.observed_seed = observed_seed
        self.checkpoint_tag = f"dryrun-{observed_seed}"
        self.real_rows = 0
        self.random_dropped: list[str] = []

    def _observed_frame(self, frame: DesignFrame, events: dict[str, Event], view: PointInTimeView) -> DesignFrame:
        self.real_rows = len(frame.df)
        df = frame.df.copy()
        row_events = [events[eid] for eid in df["event_id"]]
        catalog, as_of = self.catalog, self.spec.as_of
        for col, ms in self.measures.items():
            src = self._vector_source(col)
            dim = catalog.get(src).encoder.dim if src is not None else None
            got: dict[str, list[float]] = {}

            def pipeline(vectors, tokens, rng, ms=ms, got=got) -> float:
                v = PointInTimeView(catalog, as_of, "known_at")
                got["values"] = [
                    bind_measure(ms.name, e, ms.params, vectors=lambda _v: vectors, tokens=tokens)(v)
                    for e in row_events
                ]
                return 0.0

            random_text_null(pipeline, n_draws=1, seed=self.observed_seed, dim=dim)
            df[col] = got["values"]
        nan = df[list(self.measures)].isna().any(axis=1)
        self.random_dropped = [str(e) for e in df.loc[nan, "event_id"]]
        return dataclasses.replace(frame, df=df.loc[~nan].reset_index(drop=True))


def _check(name: str, v: Any, *, minimum: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < minimum:
        raise QuantLabError("invalid_parameter", f"{name} must be an int >= {minimum}, got {v!r}")
    return v


def _unit(name: str, v: Any, *, closed_low: bool) -> float:
    ok = isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)
    ok = ok and (0.0 <= v < 1.0 if closed_low else 0.0 < v < 1.0)
    if not ok:
        raise QuantLabError("invalid_parameter", f"{name} must be in {'[0, 1)' if closed_low else '(0, 1)'}, got {v!r}")
    return float(v)


def _passes(r: TestRecord, rule: DecisionRuleSpec) -> bool:
    if r.verdicts:
        return any(v.supported for v in r.verdicts)
    dr = DecisionRule(r.direction, rule.analytic_alpha, rule.null_alpha, rule.bh_q)
    return decide([TestOutcome(r.test_id, _nan(r.estimate), _nan(r.p_analytic), _nan(r.p_null))], dr)[0].supported


def _sample(spec: StudySpec, executed: dict[str, Any], n_rows: int, expected_n: int | None,
            tolerance: float) -> dict[str, Any]:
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
    seed: int,
    null_draws: int = DEFAULT_DRYRUN_NULL_DRAWS,
    expected_n: int | None = None,
    n_tolerance: float = DEFAULT_N_TOLERANCE,
    placebo_alpha: float = DEFAULT_PLACEBO_ALPHA,
    decision_rule: DecisionRuleSpec | None = None,
    workers: int = 1,
) -> DryRunResult:
    """Run ``spec`` on random text and the real market data; see the module documentation."""
    if not isinstance(spec, StudySpec):
        raise QuantLabError("bad_study", f"spec must be a StudySpec, got {type(spec).__name__}")
    seed = _check("seed", seed, minimum=0)
    null_draws = _check("null_draws", null_draws, minimum=1)
    workers = _check("workers", workers, minimum=1)
    if expected_n is not None:
        expected_n = _check("expected_n", expected_n, minimum=1)
    n_tolerance = _unit("n_tolerance", n_tolerance, closed_low=True)
    placebo_alpha = _unit("placebo_alpha", placebo_alpha, closed_low=False)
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
    records = [WarningRecord(code=p.code, message=p.message, count=1, origin="validator") for p in problems]
    records += _collect_warnings(caught)
    records.sort(key=lambda w: (w.origin != "validator", w.code, w.message))

    statistics: dict[str, dict[str, Any]] = {}
    failing: list[str] = []
    for r in result.tests:
        passes = _passes(r, rule)
        misbehaves = r.p_placebo is not None and r.p_placebo < placebo_alpha
        statistics[r.test_id] = json_safe({
            "method": r.method,
            "measure": r.measure,
            "target": r.target,
            "direction": r.direction,
            "n": r.n,
            "estimate": r.estimate,
            "p_analytic": r.p_analytic,
            "p_null": r.p_null,
            "null_draws": r.null_draws,
            "p_fl": r.p_fl,
            "p_placebo": r.p_placebo,
            "passes_rule": passes,
            "placebo_misbehaves": misbehaves,
            "observed_draw_seed": seed,
        })
        if passes:
            failing.append(
                f"{r.test_id}: decision_rule (passes on random text: p_analytic {_num(r.p_analytic)}, "
                f"p_null {_num(r.p_null)})"
            )
        if misbehaves:
            failing.append(f"{r.test_id}: placebo (date-shift p {r.p_placebo:.4g} < {placebo_alpha} on random text)")
    sample = _sample(spec, result.design["sample"], runner.real_rows, expected_n, n_tolerance)
    if sample["drift"]:
        failing.append(f"sample: sample_drift ({'; '.join(sample['reasons'])})")
    verdict: Literal["clean", "suspect"] = "suspect" if failing else "clean"
    body = {
        "schema": DRYRUN_SCHEMA,
        "label": "dryrun",
        "study": {"id": spec.id, "label": spec.label},
        "analysis_hash": ahash,
        "decision_rule": rule.model_dump(mode="json"),
        "seed": seed,
        "null_draws": null_draws,
        "placebo_alpha": placebo_alpha,
        "verdict": verdict,
        "failing": failing,
        "statistics": statistics,
        "sample": sample,
        "snapshot_id": result.snapshot["snapshot_id"],
        "random_text_dropped": runner.random_dropped,
        "warnings": [w.model_dump() for w in records],
        "created_at": datetime.now(UTC).isoformat(),
    }
    (out / DRYRUN_FILE).write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return DryRunResult(verdict, failing, ahash, seed, statistics, sample, body["decision_rule"], null_draws)


def dry_run_prereg(prereg: Any, catalog: Any, out_dir: str | Path, *, seed: int, **kwargs: Any) -> DryRunResult:
    """``dry_run`` on a bound pre-registration's study, with its decision rule and ``power.expected_n``."""
    return dry_run(
        prereg.study_spec,
        catalog,
        out_dir,
        seed=seed,
        expected_n=prereg.power.expected_n,
        decision_rule=prereg.decision_rule,
        **kwargs,
    )
