"""The result of a study run, schema ``quant-lab/result/v1``.

A ``Result`` is JSON-safe: missing numbers are ``None`` (never NaN), dates are ISO strings, and nothing in
it names a host, a user or an absolute path (sources appear by their catalog names, data inputs by the
snapshot's file names, checkpoints not at all). Fields:

- ``run_id`` (random) and ``created_at`` (UTC ISO): the only fields that differ between two runs of the
  same study on the same data;
- ``label``; ``study`` (id, label, question, schema, analysis hash, as_of, design type, the decision rule
  that ran); ``prereg`` and ``dryrun_ref`` (``None`` from ``run_study``; filled by ``run_confirmatory``
  with the gate's record and the dry run's);
- ``snapshot``: the data snapshot's id and inputs (names, hashes, rows, latest known-at);
- ``environment``: Python version and implementation, package versions (no host name);
- ``seeds``: the root seed and, per test, the random-text null seed and the Freedman–Lane seed;
- ``encoders``: each vector source's encoder card, card hash, effective cutoff and its basis;
- ``measures``: per measure column, the registered name, family, algebra, stated stability, references,
  the declared measured stability and its source, whether it is encoder-based;
- ``graph``: the study's graph rule and its ``rule_hash`` (when declared);
- ``graph_summaries``: per measure column, the per-item diagnostics the measures recorded (graph
  summaries with their rule hash, eigengaps, bridge counts, sub-graph shares) and the rule hashes seen;
- ``anchors_authored_at``: per measure column, the anchor sets' authorship dates recorded by sub-graph
  measures (researcher look-ahead; see docs/POINT_IN_TIME.md);
- ``selector_completions``: reference-selector completion records found in the diagnostics (key
  ``reference_selection``) and the ``[selector_completed]`` warnings;
- ``design``: the design's drops (with event ids), meta (``target_vintage``, ``benchmark_truncated``,
  ``n_members`` summarised as min / median / max), executed sample and row count;
- ``tests``: one ``TestRecord`` per test (``verdicts``: its verdict in each family; ``verdict``: the
  deciding one, the first family that does not support it, else the first: a test in several families is
  supported only if all support it); ``families``: the verdicts per declared family;
- ``ex_post_metadata``: the view's disclosures (system-knowledge tables, encoders with a late cutoff);
- ``warnings``: ``QuantLabWarning``s caught during the run (code, message, count) and the validator's
  problems in exploratory runs; ``licences`` of the sources read; ``disclosure``: the generated encoder
  paragraph; ``plain``: the plain-language box.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from quant_lab.errors import QuantLabError

__all__ = [
    "RESULT_SCHEMA",
    "EncoderSplit",
    "PlainBox",
    "Result",
    "SplitSide",
    "TestRecord",
    "VerdictRecord",
    "WarningRecord",
    "load_result",
]

RESULT_SCHEMA = "quant-lab/result/v1"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class SplitSide(_Model):
    """One side of the encoder split. ``n`` counts events (event design) or kept periods (panel);
    ``n_rows`` the rows. ``p`` is ``None`` when ``inference`` is False (below the minimum)."""

    n: int
    n_rows: int
    estimate: float | None
    p: float | None
    inference: bool
    power: float | None = None


class EncoderSplit(_Model):
    encoder: str
    source: str
    cutoff: str
    cutoff_basis: Literal["training_cutoff", "release_date"]
    unit: Literal["events", "periods"]
    min_post: int
    share_pre: float | None
    pre: SplitSide
    post: SplitSide
    notes: list[str] = Field(default_factory=list)


class VerdictRecord(_Model):
    family: str
    test_id: str
    supported: bool
    p_max: float | None
    bh: bool
    reason: str | None


class TestRecord(_Model):
    __test__ = False  # not a pytest class

    test_id: str
    method: str
    measure: str
    target: str
    controls: list[str]
    direction: str
    primary: bool
    n: int
    estimate_statistic: str
    estimate: float | None
    p_analytic: float | None
    analytic: dict[str, Any]
    analytic_p_oversized: bool | None
    lags_used: int | None
    p_dist: str | None
    lrv: str | None = None
    df: int | None = None
    p_bound: bool | None = None
    p_null: float | None
    null_draws: int
    null_mc_se: float | None
    null: dict[str, Any]
    p_fl: float | None
    p_fl_statistic: str | None
    freedman_lane: dict[str, Any] | None
    p_placebo: float | None
    placebo: dict[str, Any] | None
    power: float | None
    verdict: VerdictRecord | None
    verdicts: list[VerdictRecord]
    encoder_split: EncoderSplit | None
    column_cost: dict[str, int] = Field(default_factory=dict)


class WarningRecord(_Model):
    code: str
    message: str
    count: int
    origin: Literal["run", "validator"]


class PlainBox(_Model):
    question: str
    answer: Literal["yes", "no", "not enough data"]
    confidence: str
    does_not_show: list[str]


class Result(_Model):
    schema_: Literal["quant-lab/result/v1"] = Field(default=RESULT_SCHEMA, alias="schema")
    run_id: str
    created_at: str
    label: str
    study: dict[str, Any]
    prereg: dict[str, Any] | None = None
    snapshot: dict[str, Any]
    environment: dict[str, Any]
    seeds: dict[str, Any]
    encoders: list[dict[str, Any]]
    measures: dict[str, Any]
    graph: dict[str, Any] | None
    graph_summaries: dict[str, Any]
    anchors_authored_at: dict[str, list[str | None]]
    selector_completions: list[dict[str, Any]]
    design: dict[str, Any]
    tests: list[TestRecord]
    families: dict[str, list[VerdictRecord]]
    dryrun_ref: dict[str, Any] | None = None
    warnings: list[WarningRecord]
    licences: dict[str, str]
    disclosure: str
    ex_post_metadata: list[str]
    plain: PlainBox


def load_result(path: str | Path) -> Result:
    """Read a ``result.json`` written by ``run_study``: ``[bad_result]`` when it cannot be read or is not a
    ``quant-lab/result/v1`` result."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as e:
        raise QuantLabError("bad_result", f"cannot read result {p.name!r}: {type(e).__name__}") from None
    try:
        return Result.model_validate_json(text)
    except ValidationError as e:
        lines = [f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors()[:5]]
        raise QuantLabError("bad_result", f"result {p.name!r}: " + "; ".join(lines)) from None
