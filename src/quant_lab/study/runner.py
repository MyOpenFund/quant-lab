"""The study runner: executes a ``StudySpec`` on a catalog and writes ``result.json``.

``run_study(spec, catalog, out_dir, *, label, null_draws, workers=1) -> Result``

1. **Validate** (``validate_study`` with ``null_draws``). Under a confirmatory label (``confirmatory``,
   ``confirmatory-local``, ``prospective``) any problem raises a ``QuantLabError`` with the first problem's
   code; otherwise the problems are recorded as warnings (origin ``validator``).
2. **Data.** Every source the study names must be in the catalog (``[unknown_source]``); the embedding
   set's card must match its ``card_hash`` when one is declared (``[embedding_set_mismatch]``). A data
   snapshot is written under ``out_dir/snapshot`` and its id and inputs go into the result. All reads go
   through one ``PointInTimeView`` at the study's ``as_of``; each row's measures are computed in a view
   of it at the row's own instant (``view.at``), and a row whose document came later is dropped
   (``item_not_known``, warned and disclosed in the plain box).
3. **Design rows.** Events of the design's type are read through the view and filtered by the sample
   rule; one ``EventDesign`` or ``PanelDesign`` frame holds every measure, target and control. **Shared
   rows**: a row with a missing value in any column is dropped for every test, so a test and its
   encoder-free sibling are compared on the same rows. The cost is disclosed: the design's
   ``dropped_by_column`` says which column removed which rows, and each test's ``column_cost`` (with a
   ``[column_cost]`` warning) counts the rows removed from it by columns it does not use.
4. **Tests.** Per test, the analytic estimate and p: event designs ``partial_spearman`` (rho),
   ``ols_hac`` (slope of the measure in ``y ~ 1 + measure + controls``; the test's ``lrv``, EWC with t(nu)
   by default, ``nw_legacy`` with ``nw_lags`` / ``p_dist`` and ``analytic_p_oversized`` below 60 rows),
   ``pesaran_timmermann`` (statistic; ``actual`` is the target, ``predicted`` the measure; one-sided p);
   panels ``fama_macbeth`` (rank slope, the test's ``lrv``, ``min_entities`` of the design) and ``quantile_sorts`` (top minus bottom spread). ``TestRecord``
   names the statistic (``estimate_statistic``, ``ESTIMATE_STATISTIC``).
5. **Random-text null** (``null_draws``): the test's measure and its measure controls are recomputed on
   every kept row with random vectors and random tokens (a fresh view per draw, at each row's instant), then the same
   estimator. Random tokens are i.i.d. draws from a unigram pool: every token of the documents visible at
   ``as_of`` in the text sources of the recomputed columns (``_Run.vocabulary``), keyed by chunk id (verbatim duplicates broken), text lengths kept; ``p_null`` is one-sided in the test's direction with its Monte Carlo SE. Seeds: per test,
   ``SeedSequence(root, spawn_key=(k, 0))`` (null) and ``(k, 1)`` (Freedman–Lane) with ``k`` the first
   four bytes of the sha256 of the test id, i.e. ``SeedSequence(root).spawn`` keyed by the test id
   (stable whatever the other tests). Checkpoint: ``out_dir/null/<test id>.jsonl`` with the identity
   ``{"analysis_hash", "snapshot_id", "test_id"}`` (JSON): the analysis hash qualified by the data, so a
   checkpoint is never reused on other data or by another test.
6. **Freedman–Lane** (``robustness.freedman_lane_draws``, 500): the coefficient of the measure in
   ``target ~ measure + controls``, residuals of the reduced model permuted across events (event designs)
   or within periods (panels); on ranks for rank-based methods (within-period ranks for panels), on raw
   values for ``ols_hac``; not applicable to ``pesaran_timmermann``. Its statistic is named in
   ``p_fl_statistic`` (``FL_STATISTIC``): for quantile sorts it is the rank coefficient, not the spread.
7. **Date-shift placebo** (event designs): every row's target recomputed ``s`` sessions away for
   ``s`` in ±``min_abs``…±``max_shift`` (6…60), rows whose shifted day lies within ``exclusion_within``
   (1) sessions of an event of the same type on the same series left out at that shift, the estimator
   rerun with the controls held; two-sided p (``shift_placebo``). By default the design's ``trim`` is
   derived from ``max_shift`` and the targets' spans (``EventDesign.trim_for``; recorded in
   ``design.meta["trim"]`` with ``trim_derived``); an explicit ``trim`` must cover the largest shift
   plus the target's span (``max_shift - lo`` before, ``max_shift + hi`` after), else
   ``[placebo_out_of_trim]`` before anything runs.
8. **Encoder split**: every test whose measure is encoder-based is re-estimated on the rows
   on or before the encoder's effective cutoff and after it, by the local date in the design calendar's
   time zone (event: ``event_time``; panel: ``known_at``, availability calendar); a row on the cutoff's
   local date counts as before it (the conservative side: the encoder may have read it). An
   encoder-based measure with no vector source cannot be split: ``encoder_unresolved`` (a validator
   problem: an error for confirmatory labels, a warning otherwise) and the disclosure says so. After the cutoff, inference needs ``min_post_events`` (20) events or
   ``min_post_periods`` (12) kept periods; below that ``p`` is ``None`` (``n`` and the estimate are
   reported). Power (Fisher z, one-sided, at the test's declared ``effect`` with its controls) is
   reported for the full sample and the post side of event designs; below ``power_floor`` (0.5) a
   ``[low_power]`` warning is emitted. A generated paragraph discloses the encoder, the basis of its
   cutoff, the share of rows before it and the split results.
9. **Decision**: ``decide`` over each declared family with ``DecisionRule(direction of the family,
   decision_rule alphas)``. ``TestRecord.verdicts`` holds a test's verdict in each family it belongs to;
   ``TestRecord.verdict`` is the deciding one: the first family that does not support the test, else the
   first family. A test in several families is supported only if every one supports it.
10. **Plain-language box** (rule documented in ``plain_box``).
11. **Gate record.** A confirmatory label (``confirmatory``, ``confirmatory-local``, ``prospective``) needs
    ``gate``, the gate's record ``{"prereg": GateResult.to_dict(), "dryrun_ref": {...}}`` with the same
    label (``[ungated_confirmatory]`` without it, so only ``run_confirmatory`` makes a confirmatory
    result); the run's snapshot must be the one the gate checked (``[snapshot_mismatch]``, nothing
    written); the record fills ``Result.prereg`` and ``Result.dryrun_ref`` before ``result.json`` is
    written. A dry run that read another snapshot than the run is warned (``[dryrun_other_snapshot]``).

**Usable null draws.** After the run, the decided tests (those of the declared families; every test
without families) need at least 200 usable random-text null draws (run minus missing): below that a
confirmatory label raises ``[null_too_small]`` and writes nothing; another label records the warning when
draws were lost (``usable_null_draws``).

BLAS is limited to one thread for the whole run (``threadpoolctl``); ``workers`` threads run the null's
draws, whose values do not depend on ``workers``. ``QuantLabWarning``s emitted during the run are
recorded (code, message, count), sorted, so two runs give the same list; any other warning is recorded
too, under ``python_warning`` (``"<Category>: <message>"``, paths replaced by ``<path>``).
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import uuid
import warnings
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from importlib.metadata import PackageNotFoundError, distributions, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from quant_lab.data.records import Event
from quant_lab.data.snapshot import create_snapshot
from quant_lab.designs import DesignFrame, EventDesign, post_row_column
from quant_lab.designs._common import SeriesReader, row_view
from quant_lab.errors import QuantLabError, QuantLabWarning
from quant_lab.graph.rule import GraphRule
from quant_lab.measures import bind_measure, get_measure
from quant_lab.measures.base import default_tokenizer
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView
from quant_lab.stats import (
    DecisionRule,
    TestOutcome,
    decide,
    fama_macbeth,
    freedman_lane,
    ols_hac,
    partial_spearman,
    pesaran_timmermann,
    power_at,
    quantile_sorts,
    random_text_null,
    rank_scaled,
    shift_placebo,
)
from quant_lab.stats._common import OVERSIZED_BELOW_PERIODS, json_safe
from quant_lab.stats.placebo import exclusion_mask
from quant_lab.study._build import (
    build_controls,
    build_design,
    build_measures,
    build_targets,
    effective_params,
)
from quant_lab.study.result import (
    EncoderSplit,
    PlainBox,
    Result,
    SplitSide,
    TestRecord,
    VerdictRecord,
    WarningRecord,
)
from quant_lab.study.spec import PanelDesignSpec, StudySpec, TestSpec, analysis_hash
from quant_lab.study.validate import (
    CONFIRMATORY_LABELS,
    MIN_CONFIRMATORY_NULL_DRAWS,
    check_label,
    encoder_free_siblings,
    unresolved_encoder,
    validate_study,
)

__all__ = ["RESULT_FILE", "plain_box", "run_environment", "run_study", "select_events"]

RESULT_FILE = "result.json"
PACKAGES = (
    "eigenmind",
    "numpy",
    "scipy",
    "pandas",
    "pyarrow",
    "statsmodels",
    "scikit-learn",
    "pydantic",
    "threadpoolctl",
    "exchange_calendars",
)
RANK_METHODS = ("partial_spearman", "fama_macbeth", "quantile_sorts")
ESTIMATE_STATISTIC = {
    "partial_spearman": "partial_spearman_rho",
    "ols_hac": "ols_coefficient",
    "pesaran_timmermann": "pt_statistic",
    "fama_macbeth": "mean_period_slope",
    "quantile_sorts": "spread",
}
"""What ``TestRecord.estimate`` (and the null and placebo statistics) measure, per method."""
FL_STATISTIC = {
    "partial_spearman": "rank_coefficient",
    "ols_hac": "ols_coefficient",
    "pesaran_timmermann": None,
    "fama_macbeth": "rank_coefficient",
    "quantile_sorts": "rank_coefficient",
}
"""What the Freedman-Lane p tests: for quantile sorts the within-period rank coefficient, not the spread."""
HIGH_POWER = 0.8
ROBUSTNESS_ALPHA = 0.05
"""A robustness leg contradicts a plain "yes" at or above this p (the register's 5 % level): a date-shift
placebo that does not single out the event date, a null post-cutoff side."""
_CODE = re.compile(r"^\[([A-Za-z0-9_\-]+)\]")
_PATH = re.compile(r"(?:[A-Za-z]:\\|~/|/)[^\s'\"]*[/\\][^\s'\"]*")


def _num(x: Any) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _nan(x: float | None) -> float:
    return float("nan") if x is None else float(x)


def _fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.4g}"


# --- analytic estimators ---------------------------------------------------------------------------


@dataclass
class Analytic:
    estimate: float
    p: float
    n: int
    details: dict[str, Any] = field(default_factory=dict)
    oversized: bool | None = None
    lags_used: int | None = None
    p_dist: str | None = None
    lrv: str | None = None
    df: int | None = None
    p_bound: bool | None = None


def _analytic(test: TestSpec, df: pd.DataFrame, min_entities: int | None) -> Analytic:
    y, m, cs = test.target, test.measure, list(test.controls)
    nan = float("nan")
    if test.method == "partial_spearman":
        r = partial_spearman(
            df[m].to_numpy(float), df[y].to_numpy(float), [df[c].to_numpy(float) for c in cs]
        )
        return Analytic(r.rho, r.p, r.n, r.to_dict())
    if test.method == "ols_hac":
        X = np.column_stack([np.ones(len(df)), df[m].to_numpy(float), *(df[c].to_numpy(float) for c in cs)])
        lrv = test.lrv or "ewc"
        try:
            if lrv == "nw_legacy":
                r = ols_hac(df[y].to_numpy(float), X, test.nw_lags, lrv=lrv, p_dist=test.p_dist or "t")
            else:
                r = ols_hac(df[y].to_numpy(float), X, lrv=lrv)
        except QuantLabError as e:
            if e.code not in ("too_few_observations", "singular_design", "invalid_lags"):
                raise
            return Analytic(nan, nan, 0, {"reason": e.code}, lrv=lrv)
        # An OLS slope's HAC t stays oversized on short samples under every estimator (EWC: about 8 % at 12
        # rows, 10 % with two controls; docs/INFERENCE.md), so it is flagged below 60 rows whatever the lrv.
        oversized = r.n < OVERSIZED_BELOW_PERIODS
        df_ = r.nu if r.lrv == "ewc" else (r.n - X.shape[1] if r.p_dist == "t" else None)
        bound = bool(np.atleast_1d(r.p_bound)[1]) if np.ndim(r.p_bound) else bool(r.p_bound)
        return Analytic(
            float(r.params[1]),
            float(r.p[1]),
            r.n,
            r.to_dict(),
            oversized,
            r.lags,
            r.p_dist,
            r.lrv,
            df_,
            bound,
        )
    if test.method == "pesaran_timmermann":
        r = pesaran_timmermann(df[y].to_numpy(float), df[m].to_numpy(float))
        return Analytic(r.stat, r.p, r.n, r.to_dict())
    lrv = test.lrv or "ewc"
    hac = {"lrv": lrv}
    if lrv == "nw_legacy":
        hac.update(nw_lags=6 if test.nw_lags is None else test.nw_lags, p_dist=test.p_dist or "t")
    if test.method == "fama_macbeth":
        r = fama_macbeth(df, y, [m], cs, "period", min_entities=min_entities or 10, **hac)
        return Analytic(
            r.slope,
            r.p,
            r.periods,
            r.to_dict(),
            r.analytic_p_oversized,
            r.lags_used,
            r.p_dist,
            r.lrv,
            r.df,
            r.p_bound.get(m, False),
        )
    r = quantile_sorts(
        df,
        m,
        y,
        "period",
        q=test.quantiles,
        overlapping=bool(test.overlapping),
        **hac,
    )
    return Analytic(
        r.spread,
        r.p,
        r.periods,
        r.to_dict(),
        r.analytic_p_oversized,
        r.lags_used,
        r.p_dist,
        r.lrv,
        r.df,
        r.p_bound,
    )


def _skipped_share(a: Analytic) -> float | None:
    skipped = a.details.get("skipped_periods")
    if not isinstance(skipped, dict):
        return None
    total = sum(skipped.values()) + a.n
    return sum(skipped.values()) / total if total else None


# --- the run -------------------------------------------------------------------------------------


def _seed_pair(root: int, test_id: str) -> tuple[int, int]:
    k = int.from_bytes(hashlib.sha256(test_id.encode("utf-8")).digest()[:4], "big")

    def one(j: int) -> int:
        hi, lo = np.random.SeedSequence(root, spawn_key=(k, j)).generate_state(2, np.uint32)
        return ((int(hi) << 32) | int(lo)) & ((1 << 63) - 1)  # fits a signed 64-bit integer

    return one(0), one(1)


def _safe_name(test_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", test_id)
    if safe != test_id:
        safe += "-" + hashlib.sha256(test_id.encode("utf-8")).hexdigest()[:8]
    return safe


def _own_distribution() -> list[str]:
    """The installed distribution that provides the ``quant_lab`` command (its name is not hard-coded)."""
    for d in distributions():
        if any(ep.group == "console_scripts" and ep.value.startswith("quant_lab.") for ep in d.entry_points):
            return [d.metadata["Name"]]
    return []


def run_environment() -> dict[str, Any]:
    """The Python version and implementation and the versions of the packages a result records."""
    packages = {}
    for p in (*_own_distribution(), *PACKAGES):
        try:
            packages[p] = version(p)
        except PackageNotFoundError:
            packages[p] = None
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "packages": packages,
    }


def _rule_hashes(obj: Any, out: set[str]) -> None:
    if isinstance(obj, dict):
        h = obj.get("rule_hash")
        if isinstance(h, str):
            out.add(h)
        for v in obj.values():
            _rule_hashes(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _rule_hashes(v, out)


def select_events(spec: StudySpec, view: PointInTimeView) -> tuple[list[Event], list[Event], dict[str, Any]]:
    """The design's events visible in ``view`` (``every``), those kept by the sample rule (``kept``: UTC
    date of ``event_time`` within ``start``/``end`` inclusive, entity in ``entities``) and the executed
    sample's summary (rule, counts, first and last event dates, years)."""
    d = spec.design
    every = view.events(d.event_source, d.event_type)
    s = d.sample
    kept = []
    for e in every:
        day = e.event_time.astimezone(UTC).date()
        if s.start is not None and day < s.start:
            continue
        if s.end is not None and day > s.end:
            continue
        if s.entities is not None and e.entity.value not in s.entities:
            continue
        kept.append(e)
    days = [e.event_time.astimezone(UTC).date() for e in kept]
    sample = {
        "rule": json_safe(s.model_dump(mode="json")),
        "n_events_read": len(every),
        "n_events_in_sample": len(kept),
        "first_event": min(days).isoformat() if days else None,
        "last_event": max(days).isoformat() if days else None,
        "years": sorted({d.year for d in days}),
    }
    return every, kept, sample


class _Run:
    def __init__(self, spec: StudySpec, catalog: Any, out: Path, label: str, null_draws: int, workers: int):
        self.spec, self.catalog, self.out = spec, catalog, out
        self.label, self.null_draws, self.workers = label, null_draws, workers
        self.ahash = analysis_hash(spec)
        self.panel = isinstance(spec.design, PanelDesignSpec)
        self.measures = build_measures(spec)
        self.targets = build_targets(spec)
        self.controls = build_controls(spec)
        self.design = build_design(spec)
        self.seeds: dict[str, dict[str, int]] = {}
        self.checkpoint_tag: str | None = None
        self.null_values: dict[str, np.ndarray] = {}
        """The random-text null's values per test id (draw order), kept for the dry run's location check."""
        self._pools: dict[str, dict[str, int]] = {}
        """When set, added to the null checkpoints' identity (``"mode"``) so another kind of run (the dry
        run) never shares checkpoints with this one."""

    # --- data --------------------------------------------------------------------------------

    def _check_sources(self) -> None:
        for name in self.spec.sources:
            self.catalog.get(name)
        es = self.spec.embedding_set
        if es is not None:
            card = self.catalog.get(es.source).encoder
            if es.card_hash is not None and card.card_hash != es.card_hash:
                raise QuantLabError(
                    "embedding_set_mismatch",
                    f"vector source {es.source!r} has card hash {card.card_hash[:12]}, the study pins "
                    f"{es.card_hash[:12]}",
                )

    def _vector_source(self, column: str) -> str | None:
        src = effective_params(self.spec, column).get("vector_source")
        return (
            src
            if isinstance(src, str) and get_measure(self.spec.measures[column].measure).info.encoder_based
            else None
        )

    def _events(self, view: PointInTimeView) -> tuple[list[Event], list[Event], dict[str, Any]]:
        return select_events(self.spec, view)

    # --- per test ----------------------------------------------------------------------------

    def measure_instants(self, df: pd.DataFrame) -> list[Any]:
        """Each row's instant, where the design computed its measures (panel: decision instant; event:
        aligned instant); the null and the dry run recompute the measures there."""
        return list(df["decision_at" if self.panel else "aligned_at"])

    def _min_entities(self) -> int | None:
        return self.spec.design.min_entities if self.panel else None

    def _estimate(self, test: TestSpec, df: pd.DataFrame) -> Analytic:
        return _analytic(test, df, self._min_entities())

    def _text_source(self, column: str) -> str | None:
        src = effective_params(self.spec, column).get("text_source")
        return src if isinstance(src, str) and src else None

    def vocabulary(self, columns: list[str]) -> dict[str, int] | None:
        """The random-text null's unigram pool for these measure columns, as token counts: every token
        (default tokenizer) of every chunk of the documents visible at the study's ``as_of`` in the columns'
        text sources (several sources: counts summed); None when no column names a text source or the
        sources hold no token. Counted once per source; one source's counts are returned without a copy.
        The pool is one fixed distribution for the whole sample, so the null's word frequencies are
        stationary (no vocabulary drift); later documents shape those frequencies, which is noise for the
        null, not information about any item."""
        sources = sorted({s for c in columns if (s := self._text_source(c)) is not None})
        if not sources:
            return None
        for name in sources:
            if name not in self._pools:
                view = PointInTimeView(self.catalog, self.spec.as_of)
                ids = [d.doc_id for d in view.documents(name)]
                chunks = view.chunks(name, ids) if ids else []
                self._pools[name] = dict(Counter(t for c in chunks for t in default_tokenizer(c.text)))
        if len(sources) == 1:
            pool = self._pools[sources[0]]
        else:
            pool = dict(sum((Counter(self._pools[n]) for n in sources), Counter()))
        return pool or None

    def _null(
        self, test: TestSpec, df: pd.DataFrame, events: list[Event], observed: float, snapshot_id: str
    ) -> dict[str, Any]:
        seed = self.seeds[test.id]["null"]
        cols = [test.measure, *(c for c in test.controls if c in self.spec.measures)]
        if math.isnan(observed) or df.empty:
            return {"method": "random_text", "n_draws": 0, "n_nan": 0, "seed": seed, "reason": "observed_nan"}
        sources = sorted({s for c in cols if (s := self._vector_source(c)) is not None})
        dims = {self.catalog.get(s).encoder.dim for s in sources}
        if len(dims) > 1:
            raise QuantLabError("bad_study", f"test {test.id!r} reads vector sources of different dimensions")
        dim = dims.pop() if dims else None
        specs = {c: self.measures[c] for c in cols}
        base = df.copy()
        catalog, as_of = self.catalog, self.spec.as_of
        instants = self.measure_instants(base)

        def pipeline(vectors, tokens, rng) -> float:
            view = PointInTimeView(catalog, as_of)
            views = [row_view(view, t, "known_at") for t in instants]
            frame = base.copy()
            for c, ms in specs.items():
                frame[c] = [
                    bind_measure(ms.name, e, ms.params, vectors=lambda _v: vectors, tokens=tokens)(v)
                    for e, v in zip(events, views, strict=True)
                ]
            return self._estimate(test, frame).estimate

        ckpt_dir = self.out / "null"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ident: dict[str, Any] = {"analysis_hash": self.ahash, "snapshot_id": snapshot_id, "test_id": test.id}
        if self.checkpoint_tag is not None:
            ident["mode"] = self.checkpoint_tag
        identity = json.dumps(ident, sort_keys=True)
        res = random_text_null(
            pipeline,
            n_draws=self.null_draws,
            seed=seed,
            checkpoint=ckpt_dir / f"{_safe_name(test.id)}.jsonl",
            workers=self.workers,
            dim=dim,
            identity=identity,
            vocabulary=self.vocabulary(cols),
        )
        self.null_values[test.id] = res.values
        p = res.p_one_sided(observed, test.direction)
        return {
            "method": "random_text",
            "n_draws": res.n_draws,
            "n_nan": res.n_nan,
            "seed": seed,
            "mc_se": _num(res.mc_se(p)),
            "p_one_sided": _num(p),
        }

    def _freedman_lane(self, test: TestSpec, df: pd.DataFrame) -> dict[str, Any] | None:
        seed = self.seeds[test.id]["freedman_lane"]
        if test.method == "pesaran_timmermann":
            return {"reason": "not_applicable", "seed": seed}
        cols = [test.target, test.measure, *test.controls]
        keep = [*cols, "period"] if self.panel else cols
        sub = df[keep].dropna()
        if test.method in RANK_METHODS:
            ranked = pd.DataFrame(index=sub.index)
            for c in cols:
                if self.panel:
                    ranked[c] = sub.groupby("period")[c].transform(lambda s: rank_scaled(s.to_numpy(float)))
                else:
                    ranked[c] = rank_scaled(sub[c].to_numpy(float))
            values = ranked
        else:
            values = sub[cols]
        groups = sub["period"].to_numpy() if self.panel else None
        try:
            r = freedman_lane(
                values[test.target].to_numpy(float),
                values[[test.measure, *test.controls]].to_numpy(float),
                0,
                groups,
                n=self.spec.robustness.freedman_lane_draws,
                rng=seed,
                direction=test.direction,
            )
        except QuantLabError as e:
            if e.code not in ("too_few_observations", "singular_design"):
                raise
            return {"reason": e.code, "seed": seed}
        return {**r.to_dict(), "scale": "ranks" if test.method in RANK_METHODS else "values", "seed": seed}

    def _placebo(
        self,
        test: TestSpec,
        df: pd.DataFrame,
        events: dict[str, Event],
        every: list[Event],
        view: PointInTimeView,
    ) -> dict[str, Any] | None:
        cfg = self.spec.robustness.placebo
        if self.panel or not cfg.enabled or df.empty:
            return None
        design = self.design
        assert isinstance(design, EventDesign)
        cal = TradingCalendar(design.calendar)
        reader = SeriesReader(view, cal)
        tspec = self.targets[test.target]
        post_col = post_row_column(list(self.targets), test.target)
        cache: dict = {}
        rows: list[tuple[tuple[str, str, str], Any, int]] = []
        for eid, post in zip(df["event_id"], df[post_col], strict=True):
            e = events[eid]
            key = (tspec.source, tspec.series_id, tspec.entity_for(e))
            ss = reader.sessions(*key)
            rows.append((key, ss, int(ss.index(post))))
        same_type: dict[tuple[str, str, str], list[int]] = {}
        for e in every:
            key = (tspec.source, tspec.series_id, tspec.entity_for(e))
            ss = reader.sessions(*key)
            idx = design.post_index(ss, e.event_time + design.post_after, cal, cache)
            if idx is not None:
                same_type.setdefault(key, []).append(idx)
        keys = sorted({k for k, _, _ in rows})
        positions = {k: np.array([i for i, (kk, _, _) in enumerate(rows) if kk == k]) for k in keys}
        base = df.copy()

        def stat(s: int) -> float:
            if s == 0:
                return self._estimate(test, base).estimate
            vals = np.full(len(rows), np.nan)
            for k in keys:
                pos = positions[k]
                idx = np.array([rows[i][2] for i in pos], dtype=np.int64)
                mask = exclusion_mask(idx, s, same_type.get(k, []), within=cfg.exclusion_within)
                for j, i in enumerate(pos):
                    if not mask[j]:
                        vals[i] = tspec.fn(rows[i][1].values, rows[i][2] + s)
            frame = base.copy()
            frame[test.target] = vals
            return self._estimate(test, frame).estimate

        shifts = range(-cfg.max_shift, cfg.max_shift + 1)
        r = shift_placebo(stat, shifts=shifts, min_abs=cfg.min_abs)
        return {**r.to_dict(), "max_shift": cfg.max_shift, "exclusion_within": cfg.exclusion_within}

    def _check_placebo_trim(self) -> None:
        """Refuse a placebo whose shifted targets would leave the trimmed series (``[placebo_out_of_trim]``):
        a target with span ``(lo, hi)`` shifted by ``±max_shift`` reads ``max_shift - lo`` sessions before
        the post row and ``max_shift + hi`` after it, which the design's ``trim`` must guarantee."""
        cfg = self.spec.robustness.placebo
        if self.panel or not cfg.enabled:
            return
        trim = self.design.trim
        if trim is None:  # derived from max_shift and the targets: covers the shifts by construction
            return
        for t in self.spec.tests:
            lo, hi = self.targets[t.target].fn.span
            need = (cfg.max_shift - lo, cfg.max_shift + hi)
            if trim[0] < need[0] or trim[1] < need[1]:
                raise QuantLabError(
                    "placebo_out_of_trim",
                    f"test {t.id!r}: shifts up to ±{cfg.max_shift} sessions of target {t.target!r} (span "
                    f"{(lo, hi)}) need trim of at least {list(need)}, the design has {list(trim)}",
                )

    def _power(self, test: TestSpec, n: int) -> float | None:
        if self.panel or test.effect is None or test.method not in ("partial_spearman", "ols_hac"):
            return None
        try:
            return power_at(n, test.effect, k=len(test.controls))
        except QuantLabError:
            return None

    def _split(self, test: TestSpec, df: pd.DataFrame) -> EncoderSplit | None:
        src = self._vector_source(test.measure)
        if src is None:
            return None
        card = self.catalog.get(src).encoder
        cutoff: date = card.effective_cutoff
        basis = "training_cutoff" if card.training_cutoff is not None else "release_date"
        cfg = self.spec.robustness.encoder_split
        col = "known_at" if self.panel else "event_time"
        tz = TradingCalendar(
            self.spec.design.availability.calendar if self.panel else self.spec.design.calendar
        ).tz
        days = [pd.Timestamp(t).tz_convert(tz).date() for t in df[col]]
        pre_mask = np.array([d <= cutoff for d in days], dtype=bool)
        notes: list[str] = []

        def side(mask: np.ndarray, post: bool) -> SplitSide:
            sub = df[mask]
            a = self._estimate(test, sub) if len(sub) else Analytic(float("nan"), float("nan"), 0)
            n = a.n if self.panel else len(sub)
            minimum = cfg.min_post_periods if self.panel else cfg.min_post_events
            inference = (not post) or n >= minimum
            power = self._power(test, len(sub)) if post else None
            if post and power is not None and power < cfg.power_floor:
                msg = (
                    f"test {test.id!r}: power {power:.2f} after the encoder cutoff ({n} events) at the "
                    f"declared effect {test.effect}, below {cfg.power_floor}"
                )
                notes.append(msg)
                warnings.warn(QuantLabWarning(f"[low_power] {msg}"), stacklevel=2)
            if post and not inference:
                notes.append(
                    f"no inference after the cutoff: {n} {'periods' if self.panel else 'events'}, fewer than {minimum}"
                )
            return SplitSide(
                n=n,
                n_rows=len(sub),
                estimate=_num(a.estimate),
                p=_num(a.p) if inference else None,
                inference=inference,
                power=_num(power),
            )

        return EncoderSplit(
            encoder=card.model_id,
            source=src,
            cutoff=cutoff.isoformat(),
            cutoff_basis=basis,
            unit="periods" if self.panel else "events",
            min_post=cfg.min_post_periods if self.panel else cfg.min_post_events,
            share_pre=float(pre_mask.mean()) if len(pre_mask) else None,
            pre=side(pre_mask, False),
            post=side(~pre_mask, True),
            notes=notes,
        )

    def _test(
        self,
        test: TestSpec,
        frame: DesignFrame,
        events: dict[str, Event],
        every: list[Event],
        view: PointInTimeView,
        snapshot_id: str,
    ) -> TestRecord:
        df = frame.df
        a = self._estimate(test, df)
        row_events = [events[eid] for eid in df["event_id"]]
        null_info = self._null(test, df, row_events, a.estimate, snapshot_id)
        fl = self._freedman_lane(test, df)
        placebo = self._placebo(test, df, events, every, view)
        power = self._power(test, a.n)
        floor = self.spec.robustness.encoder_split.power_floor
        if power is not None and power < floor:
            warnings.warn(
                QuantLabWarning(
                    f"[low_power] test {test.id!r}: power {power:.2f} at the declared effect {test.effect} "
                    f"with {a.n} rows, below {floor}"
                ),
                stacklevel=2,
            )
        if power is None and test.primary:
            warnings.warn(
                QuantLabWarning(
                    f"[power_not_computed] test {test.id!r}: no power at a declared effect "
                    f"({'no effect declared' if test.effect is None else 'not available for ' + test.method})"
                ),
                stacklevel=2,
            )
        cost = self._column_cost(test, frame)
        if cost:
            warnings.warn(
                QuantLabWarning(
                    f"[column_cost] test {test.id!r}: columns it does not use removed rows from it "
                    f"({', '.join(f'{c}: {n}' for c, n in cost.items())})"
                ),
                stacklevel=2,
            )
        p_null = null_info.get("p_one_sided")
        return TestRecord(
            test_id=test.id,
            method=test.method,
            measure=test.measure,
            target=test.target,
            controls=list(test.controls),
            direction=test.direction,
            primary=test.primary,
            n=int(a.n),
            estimate_statistic=ESTIMATE_STATISTIC[test.method],
            estimate=_num(a.estimate),
            p_analytic=_num(a.p),
            analytic=json_safe(a.details),
            analytic_p_oversized=a.oversized,
            lags_used=a.lags_used,
            p_dist=a.p_dist,
            lrv=a.lrv,
            df=a.df,
            p_bound=a.p_bound,
            p_null=p_null,
            null_draws=null_info["n_draws"],
            null_mc_se=null_info.get("mc_se"),
            null=null_info,
            p_fl=_num(fl.get("p_one_sided")) if fl else None,
            p_fl_statistic=FL_STATISTIC[test.method],
            freedman_lane=json_safe(fl) if fl else None,
            p_placebo=_num(placebo.get("p_two_sided")) if placebo else None,
            placebo=json_safe(placebo) if placebo else None,
            power=_num(power),
            verdict=None,
            verdicts=[],
            encoder_split=self._split(test, df),
            column_cost=cost,
        )

    def _column_cost(self, test: TestSpec, frame: DesignFrame) -> dict[str, int]:
        """Rows removed from ``test`` by columns it does not use: per unused column, the dropped rows
        attributed to it and to none of the test's own columns (target, measure, controls). Attribution is
        by the stage that dropped the row (targets, controls, measures), so this is an upper bound when a
        test column was never computed on that row."""
        used = {test.target, test.measure, *test.controls}
        by_col = frame.dropped_by_column
        own = {eid for c in used for eid in by_col.get(c, [])}
        cost = {c: len([e for e in ids if e not in own]) for c, ids in by_col.items() if c not in used}
        return {c: n for c, n in sorted(cost.items()) if n}

    # --- whole run ---------------------------------------------------------------------------

    def execute(self) -> Result:
        spec = self.spec
        self._check_sources()
        self._check_placebo_trim()
        for t in spec.tests:
            null_seed, fl_seed = _seed_pair(spec.seed, t.id)
            self.seeds[t.id] = {"null": null_seed, "freedman_lane": fl_seed}
        snap = create_snapshot(self.catalog, self.out / "snapshot")
        view = PointInTimeView(self.catalog, spec.as_of)
        every, kept, sample = self._events(view)
        frame = self.design.rows(
            view,
            kept,
            self.measures,
            self.targets if not self.panel else next(iter(self.targets.values())),
            self.controls,
        )
        events = {e.event_id: e for e in kept}
        frame = self._observed_frame(frame, events, view)
        records = [self._test(t, frame, events, every, view, snap.snapshot_id) for t in spec.tests]
        by_id = {r.test_id: r for r in records}
        families: dict[str, list[VerdictRecord]] = {}
        for name, fam in spec.families.items():
            direction = spec.test(fam.tests[0]).direction
            rule = DecisionRule(
                direction,
                spec.decision_rule.analytic_alpha,
                spec.decision_rule.null_alpha,
                spec.decision_rule.bh_q,
            )
            outcomes = [
                TestOutcome(i, _nan(by_id[i].estimate), _nan(by_id[i].p_analytic), _nan(by_id[i].p_null))
                for i in fam.tests
            ]
            families[name] = [
                VerdictRecord(
                    family=name,
                    test_id=v.test_id,
                    supported=v.supported,
                    p_max=_num(v.p_max),
                    bh=v.bh,
                    reason=v.reason,
                )
                for v in decide(outcomes, rule)
            ]
            for v in families[name]:
                by_id[v.test_id].verdicts.append(v)
        for r in records:  # a test in several families is supported only if supported in every one
            refused = [v for v in r.verdicts if not v.supported]
            r.verdict = (refused or r.verdicts or [None])[0]
        design = frame.to_dict()
        diagnostics = design.pop("diagnostics")
        design["sample"] = sample
        if "n_members" in frame.df.columns and len(frame.df):
            n = frame.df["n_members"].to_numpy(float)
            design["n_members"] = {"min": int(n.min()), "median": float(np.median(n)), "max": int(n.max())}
        return self._assemble(snap, view, frame, diagnostics, design, records, families)

    def _observed_frame(
        self, frame: DesignFrame, events: dict[str, Event], view: PointInTimeView
    ) -> DesignFrame:
        """The rows the tests are estimated on: the design's frame (the dry run substitutes random text)."""
        return frame

    def _encoders(self) -> list[dict[str, Any]]:
        names = set()
        if self.spec.embedding_set is not None:
            names.add(self.spec.embedding_set.source)
        for col in self.spec.measures:
            src = effective_params(self.spec, col).get("vector_source")
            if isinstance(src, str):
                names.add(src)
        out = []
        for name in sorted(names):
            card = self.catalog.get(name).encoder
            out.append(
                {
                    "source": name,
                    "card": card.to_dict(),
                    "card_hash": card.card_hash,
                    "effective_cutoff": card.effective_cutoff.isoformat(),
                    "cutoff_basis": "training_cutoff" if card.training_cutoff is not None else "release_date",
                }
            )
        return out

    def _measures_info(self) -> dict[str, Any]:
        out = {}
        for col, entry in self.spec.measures.items():
            info = get_measure(entry.measure).info
            out[col] = json_safe(
                {
                    "measure": entry.measure,
                    "family": info.family,
                    "algebra": info.algebra,
                    "stability": info.stability,
                    "references": list(info.references),
                    "requires_baseline": info.requires_baseline,
                    "encoder_based": info.encoder_based,
                    "measured_stability": entry.stability.model_dump() if entry.stability else None,
                    "params": effective_params(self.spec, col),
                }
            )
        return out

    def _assemble(self, snap, view, frame, diagnostics, design, records, families) -> Result:
        spec = self.spec
        per_measure: dict[str, dict[str, Any]] = {}
        anchors: dict[str, list[str | None]] = {}
        completions: list[dict[str, Any]] = []
        for eid, cols in diagnostics.items():
            for col, diag in cols.items():
                per_measure.setdefault(col, {})[eid] = diag
                if isinstance(diag, dict) and "anchors_authored_at" in diag:
                    anchors.setdefault(col, [])
                    if diag["anchors_authored_at"] not in anchors[col]:
                        anchors[col].append(diag["anchors_authored_at"])
                if isinstance(diag, dict) and isinstance(diag.get("reference_selection"), dict):
                    completions.append({"measure": col, "item": eid, **diag["reference_selection"]})
        summaries = {}
        for col, items in per_measure.items():
            hashes: set[str] = set()
            _rule_hashes(items, hashes)
            summaries[col] = {"n_items": len(items), "rule_hashes": sorted(hashes), "items": items}
        graph = None
        if spec.graph_rule is not None:
            rule = GraphRule(**spec.graph_rule)
            graph = {"rule": json_safe(rule.describe()), "rule_hash": rule.rule_hash}
        return Result(
            run_id=uuid.uuid4().hex,
            created_at=datetime.now(UTC).isoformat(),
            label=self.label,
            study={
                "id": spec.id,
                "label": spec.label,
                "question": spec.question,
                "schema": spec.schema_,
                "analysis_hash": self.ahash,
                "as_of": spec.as_of.astimezone(UTC).isoformat(),
                "design": spec.design.type,
                "decision_rule": spec.decision_rule.model_dump(mode="json"),
            },
            snapshot={
                "snapshot_id": snap.snapshot_id,
                "inputs": [
                    {
                        "name": i.name,
                        "sha256": i.sha256,
                        "rows": i.rows,
                        "max_known_at": i.max_known_at.isoformat() if i.max_known_at else None,
                    }
                    for i in snap.inputs
                ],
            },
            environment=run_environment(),
            seeds={"root": spec.seed, "tests": self.seeds},
            encoders=self._encoders(),
            measures=self._measures_info(),
            graph=graph,
            graph_summaries=summaries,
            anchors_authored_at=anchors,
            selector_completions=completions,
            design=design,
            tests=records,
            families=families,
            warnings=[],
            licences={name: str(self.catalog.get(name).licence) for name in sorted(spec.sources)},
            disclosure=disclosure(
                records,
                self._encoders(),
                [t.id for t in spec.tests if unresolved_encoder(spec, t.measure)],
            ),
            ex_post_metadata=view.ex_post_metadata,
            plain=PlainBox(question="", answer="not enough data", confidence="", does_not_show=[]),
        )


# --- generated texts -------------------------------------------------------------------------------


def disclosure(
    records: list[TestRecord], encoders: list[dict[str, Any]], unresolved: list[str] | None = None
) -> str:
    """The generated encoder paragraph: encoder, cutoff basis, share before it, split results.

    ``unresolved`` lists tests whose measure is encoder-based but names no vector source: they are
    disclosed as unsplit, never as encoder-free."""
    split = [r for r in records if r.encoder_split is not None]
    parts = [
        f"Test {t} uses an encoder-based measure with no vector source to date its encoder: no encoder split "
        "was made and its look-ahead is unknown."
        for t in unresolved or []
    ]
    if not split:
        if parts:
            return " ".join(parts)
        return "No test uses an encoder's vectors: no encoder look-ahead to disclose."
    cards = {e["source"]: e for e in encoders}
    for src in sorted({r.encoder_split.source for r in split}):
        e = cards[src]
        basis = (
            "its stated training cutoff"
            if e["cutoff_basis"] == "training_cutoff"
            else "its release date, an upper bound since no training cutoff is stated"
        )
        parts.append(
            f"Encoder {e['card']['model_id']} (revision {e['card']['revision']}, source {src}) has an effective "
            f"cutoff of {e['effective_cutoff']} ({basis}); text it read during training may describe events "
            "on or before that date."
        )
        for r in split:
            s = r.encoder_split
            if s.source != src:
                continue
            share = "n/a" if s.share_pre is None else f"{100 * s.share_pre:.1f} %"
            post = (
                f"estimate {_fmt(s.post.estimate)}, p {_fmt(s.post.p)}"
                if s.post.inference
                else f"estimate {_fmt(s.post.estimate)}, no inference (fewer than {s.min_post} {s.unit})"
            )
            parts.append(
                f"Test {r.test_id}: {share} of its rows are on or before the cutoff. Before: {s.pre.n} {s.unit}, "
                f"estimate {_fmt(s.pre.estimate)}, p {_fmt(s.pre.p)}. After: {s.post.n} {s.unit}, {post}."
            )
    return " ".join(parts)


def plain_box(spec: StudySpec, result: Result, label: str, null_draws: int) -> PlainBox:
    """The plain-language box, generated from the result.

    Primary tests are the tests marked ``primary`` (the study schema requires each to be in a family); with none,
    the tests of the declared families; with no family, every test. A primary test **lacks data** when
    no decision is available for it (no family verdict, or a verdict that is ``missing_estimate`` or
    ``missing_p``), its estimate or analytic p is missing, its encoder split has no inference after the
    cutoff (below 20 events / 12 periods), its power at the declared effect is below the power floor
    (0.5), or (panels) the share of skipped periods exceeds ``max_skipped_share``. Answer:

    - ``"not enough data"`` when any primary test lacks data (a supported test on too little post-cutoff
      data could be the encoder's memory, so it does not give "yes"; with no decision, "no" is never
      said);
    - ``"yes"`` when every primary test is supported by the decision rule;
    - ``"no"`` otherwise: every primary test was decided on adequate data and at least one is not
      supported (the claim as stated does not hold; none supported is the plain case).

    ``confidence`` is ``"<level>: <reasons>"``: ``high`` for a "yes" only when power was computed for
    every primary test, each is >= 0.8, the null has at least 200 usable draws (draws run minus
    missing ones, the fewest over the primary tests: ``usable_null_draws``) and no robustness leg
    contradicts it, else ``moderate``. A leg contradicts a "yes" (``_contradicting_legs``, each with a
    ``does_not_show`` sentence; the decision rule is unchanged) when, for a primary test, the date-shift
    placebo p is >= ``ROBUSTNESS_ALPHA`` (0.05), the post-cutoff side of its encoder split has inference
    and is null (p >= 0.05) or of the wrong sign, or a declared encoder-free sibling (``encoder_free_siblings``)
    is not supported (or in no family). For a
    "no", ``moderate`` when power was computed for every primary test and each is >= 0.8, else ``low``
    (a "no" with unknown power cannot tell a missing effect from a weak test); ``low`` for "not enough
    data". When power is missing for a primary test, ``does_not_show`` says so. Every number in the
    texts comes from the result. The texts are plain-language: the decision rule's legs are described
    in words (no "analytic p"), the tally agrees in number ("1 of 1 primary test passes"), and the
    encoder and short-series sentences cover the primary tests only.
    """
    by_id = {r.test_id: r for r in result.tests}
    in_family = [i for fam in spec.families.values() for i in fam.tests]
    primary_ids = (
        [t.id for t in spec.tests if t.primary]
        or list(dict.fromkeys(in_family))
        or [t.id for t in spec.tests]
    )
    primary = [by_id[i] for i in primary_ids]
    floor = spec.robustness.encoder_split.power_floor
    lacking: list[str] = []
    for r in primary:
        if r.verdict is None or r.verdict.reason in ("missing_estimate", "missing_p"):
            why = "it is in no family" if r.verdict is None else f"its verdict is {r.verdict.reason}"
            lacking.append(f"no decision is available for test {r.test_id} ({why})")
        if r.estimate is None or r.p_analytic is None:
            lacking.append(f"test {r.test_id} has no estimate (n = {r.n})")
        s = r.encoder_split
        if s is not None and not s.post.inference:
            lacking.append(
                f"test {r.test_id} has {s.post.n} {s.unit} after the encoder cutoff, fewer than the {s.min_post} "
                "needed for inference"
            )
        if r.power is not None and r.power < floor:
            lacking.append(f"test {r.test_id} has power {r.power:.2f} at its declared effect, below {floor}")
        skipped = r.analytic.get("skipped_periods")
        if isinstance(skipped, dict) and r.n + sum(skipped.values()):
            share = sum(skipped.values()) / (r.n + sum(skipped.values()))
            if share > spec.robustness.max_skipped_share:
                lacking.append(
                    f"test {r.test_id} skipped {100 * share:.0f} % of its periods, above "
                    f"{100 * spec.robustness.max_skipped_share:.0f} %"
                )
    supported = [r for r in primary if r.verdict is not None and r.verdict.supported]
    usable = usable_null_draws(primary)
    draws = null_draws if usable is None else usable
    powers = [r.power for r in primary if r.power is not None]
    unknown_power = [r.test_id for r in primary if r.power is None]
    well_powered = not unknown_power and all(p >= HIGH_POWER for p in powers)
    rule = spec.decision_rule
    legs = (
        f"the chance of so strong a result if there were no effect is below {rule.analytic_alpha}, fewer than "
        f"{100 * rule.null_alpha:g} % of {draws} runs on random text do as well, and the result survives a "
        f"correction for testing several hypotheses (false discovery rate {rule.bh_q})"
    )
    n_primary, n_supported = len(primary), len(supported)
    tally = (
        f"{n_supported} of {n_primary} primary test{'s' if n_primary != 1 else ''} "
        f"{'passes' if n_supported == 1 else 'pass'} the decision rule ({legs})"
    )
    caveats = _contradicting_legs(spec, result, primary) if not lacking and n_supported == n_primary else []
    if lacking:
        answer, confidence = "not enough data", "low: " + "; ".join(lacking)
    elif n_supported == n_primary:
        high = well_powered and draws >= MIN_CONFIRMATORY_NULL_DRAWS and not caveats
        level = "high" if high else "moderate"
        answer = "yes"
        confidence = f"{level}: {tally}"
    else:
        level = "moderate" if well_powered else "low"
        answer = "no"
        confidence = f"{level}: {tally}" + (
            f"; power was not computed for {', '.join(unknown_power)}" if unknown_power else ""
        )
    question = spec.question or f"Does {primary[0].measure} predict {primary[0].target}?"
    dns = [
        (
            "It shows an association between the text measure and the market target, not that the text "
            "caused the move."
        )
    ]
    if label not in CONFIRMATORY_LABELS:
        article = "an" if label[0] in "aeiou" else "a"
        dns.append(f"This is {article} {label} run, not pre-registered: it cannot confirm the hypothesis.")
    else:
        dns.append(
            "The pre-registration gate proves the order of registration and data, not that the data were "
            "unseen; only a prospective arm cannot be forged."
        )
    for r in primary:
        s = r.encoder_split
        if s is not None:
            if s.share_pre == 0:
                dns.append(
                    f"None of the rows of test {r.test_id} are on or before the encoder's cutoff ({s.cutoff}); "
                    f"after it there are {s.post.n} {s.unit} (inference needs {s.min_post})."
                )
            else:
                share = "n/a" if s.share_pre is None else f"{100 * s.share_pre:.0f} %"
                dns.append(
                    f"{share} of the rows of test {r.test_id} are on or before the encoder's cutoff "
                    f"({s.cutoff}), so its encoder may have read about them; after it there are {s.post.n} "
                    f"{s.unit} (inference needs {s.min_post})."
                )
        if r.analytic_p_oversized:
            unit = "events" if r.method == "ols_hac" else "periods"
            dns.append(
                f"Test {r.test_id} rests on {r.n} {unit}; with so few, the standard test finds effects too "
                "often, so the decision also needs the comparison with random text."
            )
    dns += caveats
    if unknown_power:
        dns.append(
            f"Power was not computed for test(s) {', '.join(unknown_power)}: a negative result there does "
            "not show the absence of an effect."
        )
    if draws < MIN_CONFIRMATORY_NULL_DRAWS:
        if draws < null_draws:
            dns.append(
                f"The random-text null had {draws} usable draws (of {null_draws} run; a draw whose measure is "
                f"missing does not count), below the {MIN_CONFIRMATORY_NULL_DRAWS} a confirmatory decision needs."
            )
        else:
            dns.append(
                f"The random-text null used {null_draws} draws, below the {MIN_CONFIRMATORY_NULL_DRAWS} a "
                "confirmatory decision needs."
            )
    dropped = result.design.get("dropped", {}) if isinstance(result.design, dict) else {}
    ended = dropped.get("series_ended", 0)
    if ended:
        dns.append(
            f"{ended} row{'s were' if ended != 1 else ' was'} left out because the entity's own price series "
            "ended inside the return window (for example a delisting or a merger): the result covers the "
            "entities that survived each window, which can make it look better than it is."
        )
    to_cash = (result.design.get("meta") or {}).get("own_series_to_cash") or []
    if to_cash:
        n = len(to_cash)
        dns.append(
            f"For {n} row{'s' if n != 1 else ''} the entity's own price series ended inside the return window: "
            "its last observed price stands in for the exit price and the money is held as cash afterwards."
        )
    late = dropped.get("item_not_known", 0)
    if late:
        dns.append(
            f"{late} row{'s were' if late != 1 else ' was'} left out because its text was not known at the "
            "row's instant (it was published later): the result covers only rows whose text could be read "
            "when they were decided."
        )
    if result.ex_post_metadata:
        dns.append(f"Some inputs were read with later knowledge: {', '.join(result.ex_post_metadata)}.")
    return PlainBox(question=question, answer=answer, confidence=confidence, does_not_show=dns)


def _contradicting_legs(spec: StudySpec, result: Result, primary: list[TestRecord]) -> list[str]:
    """Sentences for the robustness legs that contradict a "yes" (each caps its confidence at moderate)."""
    by_id = {r.test_id: r for r in result.tests}
    out = []
    for r in primary:
        if r.p_placebo is not None and r.p_placebo >= ROBUSTNESS_ALPHA:
            out.append(
                f"For test {r.test_id}, the same measure on shifted dates does about as well as on the real "
                f"dates (chance {r.p_placebo:.2g}, not below {ROBUSTNESS_ALPHA}): the event date is not "
                "singled out."
            )
        s = r.encoder_split
        if s is not None and s.post.inference and s.post.estimate is not None:
            sign = 1.0 if r.direction == "positive" else -1.0
            if sign * s.post.estimate <= 0:
                out.append(
                    f"After the encoder's cutoff ({s.cutoff}), test {r.test_id} goes the other way (estimate "
                    f"{s.post.estimate:.3g} on {s.post.n} {s.unit}): the result may rest on what the encoder "
                    "read in training."
                )
            elif s.post.p is not None and s.post.p >= ROBUSTNESS_ALPHA:
                out.append(
                    f"After the encoder's cutoff ({s.cutoff}), test {r.test_id} is not clear (chance "
                    f"{s.post.p:.2g} on {s.post.n} {s.unit}, not below {ROBUSTNESS_ALPHA}): the result may "
                    "rest on what the encoder read in training."
                )
        for sid in encoder_free_siblings(spec, r.test_id):
            sib = by_id.get(sid)
            if sib is not None and (sib.verdict is None or not sib.verdict.supported):
                why = "is in no family" if sib.verdict is None else "does not pass the decision rule"
                out.append(
                    f"Test {sid}, the same question measured without the encoder, {why}: the result of test "
                    f"{r.test_id} may depend on the encoder."
                )
    return out


def usable_null_draws(records: list[TestRecord]) -> int | None:
    """The fewest usable random-text null draws (run minus missing) over ``records`` whose null ran (a test
    with a missing estimate runs none); None when no null ran."""
    usable = [int(r.null["n_draws"]) - int(r.null.get("n_nan", 0)) for r in records if r.null.get("n_draws")]
    return min(usable) if usable else None


def _scrub(text: str) -> str:
    """Replace anything that looks like an absolute path by ``<path>`` (warnings from other libraries
    may quote file names)."""
    return _PATH.sub("<path>", text)


def _collect_warnings(caught: list[warnings.WarningMessage]) -> list[WarningRecord]:
    """Every warning of the run, counted per message: ``QuantLabWarning`` under its bracketed code,
    any other warning under ``python_warning`` as ``"<Category>: <message>"`` with paths scrubbed."""
    counts: dict[tuple[str, str], int] = {}
    for w in caught:
        if isinstance(w.message, QuantLabWarning):
            msg = str(w.message)
            m = _CODE.match(msg)
            key = (m.group(1) if m else "warning", msg)
        else:
            key = ("python_warning", _scrub(f"{w.category.__name__}: {w.message}"))
        counts[key] = counts.get(key, 0) + 1
    out = []
    for (code, msg), n in counts.items():
        out.append(WarningRecord(code=code, message=msg, count=n, origin="run"))
    return out


def _check_gate_record(label: str, gate: Mapping[str, Any] | None) -> None:
    """A confirmatory label needs the gate's record; a gate record needs its own confirmatory label."""
    if gate is None:
        if label in CONFIRMATORY_LABELS:
            raise QuantLabError(
                "ungated_confirmatory",
                f"a {label} run needs the gate's record: use run_confirmatory (or quant-lab run PREREG "
                "--confirmatory)",
            )
        return
    if (
        not isinstance(gate, Mapping)
        or not isinstance(gate.get("prereg"), Mapping)
        or not isinstance(gate.get("dryrun_ref"), Mapping)
    ):
        raise QuantLabError("invalid_parameter", "gate must map 'prereg' and 'dryrun_ref' to mappings")
    if gate["prereg"].get("label") != label:
        raise QuantLabError(
            "invalid_parameter", f"the gate labelled the run {gate['prereg'].get('label')!r}, not {label!r}"
        )


def run_study(
    spec: StudySpec,
    catalog: Any,
    out_dir: str | Path,
    *,
    label: str,
    null_draws: int,
    workers: int = 1,
    gate: Mapping[str, Any] | None = None,
) -> Result:
    """Run ``spec`` on ``catalog``; write ``out_dir/result.json``; see the module documentation."""
    if not isinstance(spec, StudySpec):
        raise QuantLabError("bad_study", f"spec must be a StudySpec, got {type(spec).__name__}")
    check_label(label)
    for name, v in (("null_draws", null_draws), ("workers", workers)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise QuantLabError("invalid_parameter", f"{name} must be an int >= 1, got {v!r}")
    problems = validate_study(spec, label=label, null_draws=null_draws)
    if problems and label in CONFIRMATORY_LABELS:
        raise QuantLabError(problems[0].code, "; ".join(f"[{p.code}] {p.message}" for p in problems))
    _check_gate_record(label, gate)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1, user_api="blas"):
        warnings.simplefilter("always")
        result = _Run(spec, catalog, out, label, null_draws, workers).execute()
    records = [WarningRecord(code=p.code, message=p.message, count=1, origin="validator") for p in problems]
    records += _collect_warnings(caught)
    decided_ids = {i for fam in spec.families.values() for i in fam.tests} or {t.id for t in spec.tests}
    usable = usable_null_draws([r for r in result.tests if r.test_id in decided_ids])
    if (
        usable is not None
        and usable < MIN_CONFIRMATORY_NULL_DRAWS
        and (label in CONFIRMATORY_LABELS or usable < null_draws)
    ):
        msg = (
            f"the random-text null of a decided test has {usable} usable draws (of {null_draws} run; a draw "
            f"whose measure is missing does not count), below the {MIN_CONFIRMATORY_NULL_DRAWS} a confirmatory "
            "decision needs"
        )
        if label in CONFIRMATORY_LABELS:
            raise QuantLabError("null_too_small", msg + " (no result written)")
        records.append(
            WarningRecord(code="null_too_small", message=f"[null_too_small] {msg}", count=1, origin="run")
        )
    result.warnings = sorted(records, key=lambda w: (w.origin != "validator", w.code, w.message))
    result.selector_completions += [
        {"warning": w.message, "count": w.count} for w in result.warnings if w.code == "selector_completed"
    ]
    result.plain = plain_box(spec, result, label, null_draws)
    if gate is not None:
        gated = gate["prereg"]["snapshot_id"]
        if result.snapshot["snapshot_id"] != gated:
            raise QuantLabError(
                "snapshot_mismatch",
                f"the run read snapshot {result.snapshot['snapshot_id'][:12]}, the gate checked {gated[:12]}: the "
                "data changed between the gate and the run (no result written)",
            )
        result.prereg = dict(gate["prereg"])
        result.dryrun_ref = dict(gate["dryrun_ref"])
        dry_snap = result.dryrun_ref.get("snapshot_id")
        if dry_snap != gated:
            result.warnings.append(
                WarningRecord(
                    code="dryrun_other_snapshot",
                    message=f"[dryrun_other_snapshot] the dry run read snapshot {str(dry_snap)[:12]}, the run "
                    f"read {gated[:12]}: the data changed between the dry run and the run",
                    count=1,
                    origin="run",
                )
            )
            result.warnings.sort(key=lambda w: (w.origin != "validator", w.code, w.message))
    (out / RESULT_FILE).write_text(result.model_dump_json(by_alias=True, indent=2) + "\n", encoding="utf-8")
    return result
