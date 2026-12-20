"""The study validator: what a study must declare before its results can be read (spec §5.6–§5.10).

``validate_study(spec, *, label, null_draws=None) -> list[Problem]``; ``Problem(code, message)``. The
codes, in the order they are checked:

- ``baseline_missing``: a test whose measure declares ``requires_baseline`` (``"name"`` or
  ``"name[param=value,...]"``) but none of the test's controls is a measure column of that name with
  those parameters (compared as strings), unless ``allow_no_baseline`` gives the test a reason;
- ``encoder_free_missing``: a test whose measure is encoder-based without an encoder-free sibling: another
  test of the study on the same target whose measure is ``novelty.terms`` or ``novelty.tfidf`` with a
  point-in-time IDF (``fit_scope`` absent or ``"point_in_time"``);
- ``prior_control_missing``: the design's event type has priors in ``timeline`` and a test's controls
  hold no prior-event control for one of them, and ``timeline.reason`` states no reason
  (``Timeline.problems``, one problem per message);
- ``reference_selector_missing``: a test declared ``selection: true`` without, for each of the five
  ``REFERENCE_SELECTORS``, a test that is ``sibling_of`` it with that ``reference_selector``, the same
  registered measure and the same target;
- ``measure_audit_only``: a test in a declared family (a confirmatory decision test) whose measure's
  declared measured stability is below ``AUDIT_ONLY_FLOOR`` (0.5), or whose measure is of family
  ``graph`` or ``subspace`` and declares no measured stability (unmeasured counts as audit-only, as in
  ``is_audit_only``). The stability is declared in the study with its source, not recomputed here;
- ``null_too_small``: a label in ``CONFIRMATORY_LABELS`` with ``null_draws`` below
  ``MIN_CONFIRMATORY_NULL_DRAWS`` (200) when a test's measure is a graph, subspace or window measure
  (family ``graph`` or ``subspace``, or a ``window_days`` parameter). Skipped when ``null_draws`` is None.

An unknown label is refused with ``[bad_label]``. The runner raises on any problem for confirmatory
labels and records them as warnings otherwise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from quant_lab.designs import Timeline
from quant_lab.errors import QuantLabError
from quant_lab.graph.reference_selectors import REFERENCE_SELECTORS
from quant_lab.graph.stability import AUDIT_ONLY_FLOOR, is_audit_only
from quant_lab.measures import get_measure
from quant_lab.study._build import build_controls, effective_params
from quant_lab.study.spec import StudySpec

__all__ = [
    "CONFIRMATORY_LABELS",
    "ENCODER_FREE_SIBLINGS",
    "LABELS",
    "MIN_CONFIRMATORY_NULL_DRAWS",
    "Problem",
    "check_label",
    "validate_study",
]

LABELS = ("exploratory", "confirmatory", "confirmatory-local", "prospective", "dryrun")
CONFIRMATORY_LABELS = ("confirmatory", "confirmatory-local", "prospective")
MIN_CONFIRMATORY_NULL_DRAWS = 200  # parameters register
ENCODER_FREE_SIBLINGS = ("novelty.terms", "novelty.tfidf")
_BASELINE = re.compile(r"^([^\[\]]+)(?:\[([^\[\]]*)\])?$")


@dataclass(frozen=True)
class Problem:
    code: str
    message: str


def check_label(label: str) -> str:
    if label not in LABELS:
        raise QuantLabError("bad_label", f"label must be one of {LABELS}, got {label!r}")
    return label


def _parse_baseline(text: str) -> tuple[str, dict[str, str]]:
    m = _BASELINE.match(text.strip())
    if not m:
        return text, {}
    params: dict[str, str] = {}
    for item in (m.group(2) or "").split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            params[k.strip()] = v.strip()
    return m.group(1).strip(), params


def _registry_name(spec: StudySpec, column: str) -> str:
    return spec.measures[column].measure


def _is_encoder_free(spec: StudySpec, column: str) -> bool:
    entry = spec.measures[column]
    if entry.measure == "novelty.terms":
        return True
    if entry.measure == "novelty.tfidf":
        return entry.params.get("fit_scope", "point_in_time") == "point_in_time"
    return False


def _baseline_problems(spec: StudySpec) -> list[Problem]:
    out = []
    for t in spec.tests:
        need = get_measure(_registry_name(spec, t.measure)).info.requires_baseline
        if need is None or t.id in spec.allow_no_baseline:
            continue
        name, params = _parse_baseline(need)
        ok = any(
            c in spec.measures
            and spec.measures[c].measure == name
            and all(str(effective_params(spec, c).get(k)) == v for k, v in params.items())
            for c in t.controls
        )
        if not ok:
            out.append(
                Problem(
                    "baseline_missing",
                    f"test {t.id!r}: its measure requires the baseline {need!r} among the test's controls "
                    "(or a reason in allow_no_baseline)",
                )
            )
    return out


def _encoder_free_problems(spec: StudySpec) -> list[Problem]:
    out = []
    for t in spec.tests:
        if not get_measure(_registry_name(spec, t.measure)).info.encoder_based:
            continue
        if not any(
            s.target == t.target and _is_encoder_free(spec, s.measure) for s in spec.tests if s.id != t.id
        ):
            out.append(
                Problem(
                    "encoder_free_missing",
                    f"test {t.id!r} is encoder-based: declare a sibling test on target {t.target!r} with an "
                    f"encoder-free measure ({' or '.join(ENCODER_FREE_SIBLINGS)} with a point-in-time IDF)",
                )
            )
    return out


def _prior_problems(spec: StudySpec) -> list[Problem]:
    timeline = Timeline(spec.timeline.priors)
    event_type = spec.design.event_type
    out = []
    for t in spec.tests:
        controls = build_controls(spec, [c for c in t.controls if c in spec.controls])
        for msg in timeline.problems(event_type, controls, spec.timeline.reason):
            out.append(Problem("prior_control_missing", f"test {t.id!r}: {msg}"))
    return out


def _selector_problems(spec: StudySpec) -> list[Problem]:
    out = []
    for t in spec.tests:
        if not t.selection:
            continue
        have = {
            s.reference_selector
            for s in spec.tests
            if s.sibling_of == t.id
            and s.target == t.target
            and _registry_name(spec, s.measure) == _registry_name(spec, t.measure)
        }
        missing = [name for name in REFERENCE_SELECTORS if name not in have]
        if missing:
            out.append(
                Problem(
                    "reference_selector_missing",
                    f"test {t.id!r} is built from a selection: declare sibling tests of the same measure and "
                    f"target on the reference selectors {missing}",
                )
            )
    return out


def _audit_problems(spec: StudySpec) -> list[Problem]:
    out = []
    in_family = {i for fam in spec.families.values() for i in fam.tests}
    for t in spec.tests:
        if t.id not in in_family:
            continue
        entry = spec.measures[t.measure]
        family = get_measure(entry.measure).info.family
        if entry.stability is None:
            if family in ("graph", "subspace"):
                out.append(
                    Problem(
                        "measure_audit_only",
                        f"test {t.id!r}: measure {t.measure!r} ({family}) has no measured stability; "
                        "unmeasured counts as audit-only",
                    )
                )
        elif is_audit_only(entry.stability.value):
            out.append(
                Problem(
                    "measure_audit_only",
                    f"test {t.id!r}: measure {t.measure!r} has measured stability {entry.stability.value} "
                    f"below {AUDIT_ONLY_FLOOR}: audit-only, never a confirmatory test",
                )
            )
    return out


def needs_null(spec: StudySpec, column: str) -> bool:
    """Whether a measure column is a graph, subspace or window measure (the null is required)."""
    family = get_measure(spec.measures[column].measure).info.family
    return family in ("graph", "subspace") or "window_days" in effective_params(spec, column)


def validate_study(spec: StudySpec, *, label: str, null_draws: int | None = None) -> list[Problem]:
    check_label(label)
    problems = [
        *_baseline_problems(spec),
        *_encoder_free_problems(spec),
        *_prior_problems(spec),
        *_selector_problems(spec),
        *_audit_problems(spec),
    ]
    if (
        label in CONFIRMATORY_LABELS
        and null_draws is not None
        and null_draws < MIN_CONFIRMATORY_NULL_DRAWS
        and any(needs_null(spec, t.measure) for t in spec.tests)
    ):
        problems.append(
            Problem(
                "null_too_small",
                f"a {label} run of graph, subspace or window measures needs at least "
                f"{MIN_CONFIRMATORY_NULL_DRAWS} random-text null draws, got {null_draws}",
            )
        )
    return problems
