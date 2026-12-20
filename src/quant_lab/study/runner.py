"""The study runner: executes a ``StudySpec`` on a catalog and writes ``result.json`` (spec §5.6–§5.12).

``run_study(spec, catalog, out_dir, *, label, null_draws, workers=1) -> Result``

1. **Validate** (``validate_study`` with ``null_draws``). Under a confirmatory label (``confirmatory``,
   ``confirmatory-local``, ``prospective``) any problem raises a ``QuantLabError`` with the first problem's
   code; otherwise the problems are recorded as warnings (origin ``validator``).
2. **Data.** Every source the study names must be in the catalog (``[unknown_source]``); the embedding
   set's card must match its ``card_hash`` when one is declared (``[embedding_set_mismatch]``). A data
   snapshot is written under ``out_dir/snapshot`` and its id and inputs go into the result. All reads go
   through one ``PointInTimeView`` at the study's ``as_of``.
3. **Design rows.** Events of the design's type are read through the view and filtered by the sample
   rule; one ``EventDesign`` or ``PanelDesign`` frame holds every measure, target and control (a row a
   measure cannot compute is dropped for every test: the tests share their rows).
4. **Tests.** Per test, the analytic estimate and p: event designs ``partial_spearman`` (rho),
   ``ols_hac`` (slope of the measure in ``y ~ 1 + measure + controls``, Newey–West, ``nw_lags`` or the
   rule-of-thumb default, normal p unless ``p_dist``), ``pesaran_timmermann`` (statistic; ``actual`` is
   the target, ``predicted`` the measure; one-sided p); panels ``fama_macbeth`` (rank slope, NW lags 6,
   ``min_entities`` of the design) and ``quantile_sorts`` (top minus bottom spread).
5. **Random-text null** (``null_draws``): the test's measure and its measure controls are recomputed on
   every kept row with random vectors and shuffled tokens (a fresh view per draw), then the same
   estimator; ``p_null`` is one-sided in the test's direction with its Monte Carlo SE. Seeds: per test,
   ``SeedSequence(root, spawn_key=(k, 0))`` (null) and ``(k, 1)`` (Freedman–Lane) with ``k`` the first
   four bytes of the sha256 of the test id, i.e. ``SeedSequence(root).spawn`` keyed by the test id
   (stable whatever the other tests). Checkpoint: ``out_dir/null/<test id>.jsonl`` with the identity
   ``{"analysis_hash", "snapshot_id", "test_id"}`` (JSON): the analysis hash qualified by the data, so a
   checkpoint is never reused on other data or by another test.
6. **Freedman–Lane** (``robustness.freedman_lane_draws``, 500): the coefficient of the measure in
   ``target ~ measure + controls``, residuals of the reduced model permuted across events (event designs)
   or within periods (panels); on ranks for rank-based methods (within-period ranks for panels), on raw
   values for ``ols_hac``; not applicable to ``pesaran_timmermann``.
7. **Date-shift placebo** (event designs): every row's target recomputed ``s`` sessions away for
   ``s`` in ±``min_abs``…±``max_shift`` (6…60), rows whose shifted day lies within ``exclusion_within``
   (1) sessions of an event of the same type on the same series left out at that shift, the estimator
   rerun with the controls held; two-sided p (``shift_placebo``).
8. **Encoder split** (spec §5.6): every test whose measure is encoder-based is re-estimated on the rows
   on or before the encoder's effective cutoff (event: UTC date of ``event_time``; panel: UTC date of
   ``known_at``) and after it. After the cutoff, inference needs ``min_post_events`` (20) events or
   ``min_post_periods`` (12) kept periods; below that ``p`` is ``None`` (``n`` and the estimate are
   reported). Power (Fisher z, one-sided, at the test's declared ``effect`` with its controls) is
   reported for the full sample and the post side of event designs; below ``power_floor`` (0.5) a
   ``[low_power]`` warning is emitted. A generated paragraph discloses the encoder, the basis of its
   cutoff, the share of rows before it and the split results.
9. **Decision**: ``decide`` over each declared family with ``DecisionRule(direction of the family,
   decision_rule alphas)``.
10. **Plain-language box** (rule documented in ``plain_box``).

BLAS is limited to one thread for the whole run (``threadpoolctl``); ``workers`` threads run the null's
draws, whose values do not depend on ``workers``. ``QuantLabWarning``s emitted during the run are
recorded (code, message, count), sorted, so two runs give the same list.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import uuid
import warnings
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
from quant_lab.designs import DesignFrame, EventDesign
from quant_lab.designs._common import SeriesReader
from quant_lab.errors import QuantLabError, QuantLabWarning
from quant_lab.graph.rule import GraphRule
from quant_lab.measures import bind_measure, get_measure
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
from quant_lab.stats._common import json_safe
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
    validate_study,
)

__all__ = ["RESULT_FILE", "plain_box", "run_study"]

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
HIGH_POWER = 0.8
_CODE = re.compile(r"^\[([A-Za-z0-9_\-]+)\]")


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
        try:
            r = ols_hac(df[y].to_numpy(float), X, test.nw_lags, p_dist=test.p_dist or "normal")
        except QuantLabError as e:
            if e.code not in ("too_few_observations", "singular_design", "invalid_lags"):
                raise
            return Analytic(nan, nan, 0, {"reason": e.code})
        return Analytic(float(r.params[1]), float(r.p[1]), r.n, r.to_dict(), None, r.lags, r.p_dist)
    if test.method == "pesaran_timmermann":
        r = pesaran_timmermann(df[y].to_numpy(float), df[m].to_numpy(float))
        return Analytic(r.stat, r.p, r.n, r.to_dict())
    lags = 6 if test.nw_lags is None else test.nw_lags
    if test.method == "fama_macbeth":
        r = fama_macbeth(
            df, y, [m], cs, "period", min_entities=min_entities or 10, nw_lags=lags, p_dist=test.p_dist or "t"
        )
        return Analytic(r.slope, r.p, r.periods, r.to_dict(), r.analytic_p_oversized, r.lags_used, r.p_dist)
    r = quantile_sorts(
        df,
        m,
        y,
        "period",
        q=test.quantiles,
        overlapping=bool(test.overlapping),
        nw_lags=lags,
        p_dist=test.p_dist or "t",
    )
    return Analytic(r.spread, r.p, r.periods, r.to_dict(), r.analytic_p_oversized, r.lags_used, r.p_dist)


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


def _environment() -> dict[str, Any]:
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
        d = self.spec.design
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

    # --- per test ----------------------------------------------------------------------------

    def _min_entities(self) -> int | None:
        return self.spec.design.min_entities if self.panel else None

    def _estimate(self, test: TestSpec, df: pd.DataFrame) -> Analytic:
        return _analytic(test, df, self._min_entities())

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
        catalog, as_of, basis = self.catalog, self.spec.as_of, "known_at"

        def pipeline(vectors, tokens, rng) -> float:
            view = PointInTimeView(catalog, as_of, basis)
            frame = base.copy()
            for c, ms in specs.items():
                frame[c] = [
                    bind_measure(ms.name, e, ms.params, vectors=lambda _v: vectors, tokens=tokens)(view)
                    for e in events
                ]
            return self._estimate(test, frame).estimate

        ckpt_dir = self.out / "null"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        identity = json.dumps(
            {"analysis_hash": self.ahash, "snapshot_id": snapshot_id, "test_id": test.id}, sort_keys=True
        )
        res = random_text_null(
            pipeline,
            n_draws=self.null_draws,
            seed=seed,
            checkpoint=ckpt_dir / f"{_safe_name(test.id)}.jsonl",
            workers=self.workers,
            dim=dim,
            identity=identity,
        )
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
        first = next(iter(self.targets))
        post_col = "post_row_date" if test.target == first else f"{test.target}_post_row_date"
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
            idx = design._post_index(ss, e.event_time + design.post_after, cal, cache)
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
        days = [pd.Timestamp(t).tz_convert("UTC").date() for t in df[col]]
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
            estimate=_num(a.estimate),
            p_analytic=_num(a.p),
            analytic=json_safe(a.details),
            analytic_p_oversized=a.oversized,
            lags_used=a.lags_used,
            p_dist=a.p_dist,
            p_null=p_null,
            null_draws=null_info["n_draws"],
            null_mc_se=null_info.get("mc_se"),
            null=null_info,
            p_fl=_num(fl.get("p_one_sided")) if fl else None,
            freedman_lane=json_safe(fl) if fl else None,
            p_placebo=_num(placebo.get("p_two_sided")) if placebo else None,
            placebo=json_safe(placebo) if placebo else None,
            power=_num(power),
            verdict=None,
            verdicts=[],
            encoder_split=self._split(test, df),
        )

    # --- whole run ---------------------------------------------------------------------------

    def execute(self) -> Result:
        spec = self.spec
        self._check_sources()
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
        for r in records:
            r.verdict = r.verdicts[0] if r.verdicts else None
        design = frame.to_dict()
        diagnostics = design.pop("diagnostics")
        design["sample"] = sample
        if "n_members" in frame.df.columns and len(frame.df):
            n = frame.df["n_members"].to_numpy(float)
            design["n_members"] = {"min": int(n.min()), "median": float(np.median(n)), "max": int(n.max())}
        return self._assemble(snap, view, frame, diagnostics, design, records, families)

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
            environment=_environment(),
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
            disclosure=disclosure(records, self._encoders()),
            ex_post_metadata=view.ex_post_metadata,
            plain=PlainBox(question="", answer="not enough data", confidence="", does_not_show=[]),
        )


# --- generated texts -------------------------------------------------------------------------------


def disclosure(records: list[TestRecord], encoders: list[dict[str, Any]]) -> str:
    """The generated encoder paragraph (spec §5.6): encoder, cutoff basis, share before it, split results."""
    split = [r for r in records if r.encoder_split is not None]
    if not split:
        return "No test uses an encoder's vectors: no encoder look-ahead to disclose."
    parts = []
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

    Primary tests are the tests marked ``primary``; with none, the tests of the declared families; with
    no family, every test. A primary test **lacks data** when its estimate or analytic p is missing, its
    encoder split has no inference after the cutoff (below 20 events / 12 periods), its power at the
    declared effect is below the power floor (0.5), or (panels) the share of skipped periods exceeds
    ``max_skipped_share``. Answer:

    - ``"not enough data"`` when any primary test lacks data (a supported test on too little post-cutoff
      data could be the encoder's memory, so it does not give "yes");
    - ``"yes"`` when every primary test is supported by the decision rule;
    - ``"no"`` otherwise: the tests ran with adequate data and at least one primary test is not
      supported (the claim as stated does not hold; none supported is the plain case).

    ``confidence`` is ``"<level>: <reasons>"``: ``high`` for a "yes" whose primary tests all have power
    >= 0.8 (when computed) and a null of at least 200 draws, else ``moderate``; for a "no", ``moderate``
    when every primary test has power >= 0.8, else ``low``; ``low`` for "not enough data". Every number
    in the texts comes from the result.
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
    powers = [r.power for r in primary if r.power is not None]
    well_powered = all(p >= HIGH_POWER for p in powers)
    rule = spec.decision_rule
    legs = (
        f"analytic p < {rule.analytic_alpha} and random-text null p < {rule.null_alpha} over {null_draws} draws, "
        f"Benjamini-Hochberg q {rule.bh_q}"
    )
    if lacking:
        answer, confidence = "not enough data", "low: " + "; ".join(lacking)
    elif len(supported) == len(primary):
        level = "high" if well_powered and null_draws >= MIN_CONFIRMATORY_NULL_DRAWS else "moderate"
        answer = "yes"
        confidence = (
            f"{level}: {len(supported)} of {len(primary)} primary tests pass the decision rule ({legs})"
        )
    else:
        level = "moderate" if powers and well_powered else "low"
        answer = "no"
        confidence = (
            f"{level}: {len(supported)} of {len(primary)} primary tests pass the decision rule ({legs})"
            + ("" if powers else "; power was not computed")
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
    for r in result.tests:
        s = r.encoder_split
        if s is not None:
            share = "n/a" if s.share_pre is None else f"{100 * s.share_pre:.0f} %"
            dns.append(
                f"{share} of the rows of test {r.test_id} are on or before the encoder's cutoff ({s.cutoff}), "
                f"so its encoder may have read about them; after it there are {s.post.n} {s.unit} "
                f"(inference needs {s.min_post})."
            )
        if r.analytic_p_oversized:
            dns.append(
                f"The analytic p of test {r.test_id} rests on {r.n} periods, too few for its nominal size; the "
                "decision also needs the random-text null."
            )
    if null_draws < MIN_CONFIRMATORY_NULL_DRAWS:
        dns.append(
            f"The random-text null used {null_draws} draws, below the {MIN_CONFIRMATORY_NULL_DRAWS} a "
            "confirmatory decision needs."
        )
    if result.ex_post_metadata:
        dns.append(f"Some inputs were read with later knowledge: {', '.join(result.ex_post_metadata)}.")
    return PlainBox(question=question, answer=answer, confidence=confidence, does_not_show=dns)


def _collect_warnings(caught: list[warnings.WarningMessage]) -> list[WarningRecord]:
    counts: dict[str, int] = {}
    for w in caught:
        if isinstance(w.message, QuantLabWarning):
            msg = str(w.message)
            counts[msg] = counts.get(msg, 0) + 1
    out = []
    for msg, n in counts.items():
        m = _CODE.match(msg)
        out.append(WarningRecord(code=m.group(1) if m else "warning", message=msg, count=n, origin="run"))
    return out


def run_study(
    spec: StudySpec,
    catalog: Any,
    out_dir: str | Path,
    *,
    label: str,
    null_draws: int,
    workers: int = 1,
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
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1, user_api="blas"):
        warnings.simplefilter("always")
        result = _Run(spec, catalog, out, label, null_draws, workers).execute()
    records = [WarningRecord(code=p.code, message=p.message, count=1, origin="validator") for p in problems]
    records += _collect_warnings(caught)
    result.warnings = sorted(records, key=lambda w: (w.origin != "validator", w.code, w.message))
    result.selector_completions += [
        {"warning": w.message, "count": w.count} for w in result.warnings if w.code == "selector_completed"
    ]
    result.plain = plain_box(spec, result, label, null_draws)
    (out / RESULT_FILE).write_text(result.model_dump_json(by_alias=True, indent=2) + "\n", encoding="utf-8")
    return result
