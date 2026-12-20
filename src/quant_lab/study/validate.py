"""The study validator: what a study must declare before its results can be read.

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
  registered measure and the same target, on **another measure column** whose effective ``selector``
  parameter equals its ``reference_selector`` (a label alone does not change what is computed);
- ``measure_audit_only``: a test in a declared family (a confirmatory decision test) whose measure's
  declared measured stability is below ``AUDIT_ONLY_FLOOR`` (0.5), or whose measure is of family
  ``graph`` or ``subspace`` and declares no measured stability (unmeasured counts as audit-only, as in
  ``is_audit_only``). The stability is declared in the study with its source, not recomputed here;
- ``null_too_small``: a label in ``CONFIRMATORY_LABELS`` with ``null_draws`` below
  ``MIN_CONFIRMATORY_NULL_DRAWS`` (200), whatever the measures: the decision rule uses the null p of
  every test. Skipped when ``null_draws`` is None. This counts the draws asked for; after the null has
  run, ``run_study`` checks the usable draws (missing draws excluded) against the same floor;
- ``encoder_unresolved`` (extra): a test whose measure is encoder-based but has no resolvable
  ``vector_source`` (neither its own nor the embedding set's): its encoder cannot be dated, so the
  encoder split cannot be made;
- ``window_straddles_decision`` (extra): a test on a panel window ``(a, b)`` with ``a <= 0 <= b``: its
  return runs from the close before the row's session (``d + a - 1``) to after it, so it mixes moves
  before and after the decision instant (a forward window starts at ``a >= 1``, a pre-event placebo
  window ends at ``b <= -1``). An untested window is not checked.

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
from quant_lab.study.spec import PanelDesignSpec, StudySpec

__all__ = [
    "CONFIRMATORY_LABELS",
    "ENCODER_FREE_SIBLINGS",
    "LABELS",
    "MIN_CONFIRMATORY_NULL_DRAWS",
    "Problem",
    "check_label",
    "encoder_free_siblings",
    "validate_study",
]

LABELS = ("exploratory", "confirmatory", "confirmatory-local", "prospective", "dryrun")
CONFIRMATORY_LABELS = ("confirmatory", "confirmatory-local", "prospective")
MIN_CONFIRMATORY_NULL_DRAWS = 200  # parameters register
ENCODER_FREE_SIBLINGS = ("novelty.terms", "novelty.tfidf")
SELECTOR_PARAM = "selector"
"""The measure parameter naming the selection a measure column uses (a reference sibling's must equal its
``reference_selector``)."""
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


def encoder_free_siblings(spec: StudySpec, test_id: str) -> list[str]:
    """The declared encoder-free siblings of an encoder-based test (other tests on its target whose measure
    is encoder-free); ``[]`` for a test whose measure is not encoder-based."""
    t = spec.test(test_id)
    if not get_measure(_registry_name(spec, t.measure)).info.encoder_based:
        return []
    return [
        s.id
        for s in spec.tests
        if s.id != t.id and s.target == t.target and _is_encoder_free(spec, s.measure)
    ]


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
            and s.measure != t.measure
            and _registry_name(spec, s.measure) == _registry_name(spec, t.measure)
            and effective_params(spec, s.measure).get(SELECTOR_PARAM) == s.reference_selector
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


def unresolved_encoder(spec: StudySpec, column: str) -> bool:
    """An encoder-based measure column with no ``vector_source`` (its own or the embedding set's)."""
    if not get_measure(spec.measures[column].measure).info.encoder_based:
        return False
    src = effective_params(spec, column).get("vector_source")
    return not (isinstance(src, str) and src)


def _encoder_problems(spec: StudySpec) -> list[Problem]:
    return [
        Problem(
            "encoder_unresolved",
            f"test {t.id!r}: measure {t.measure!r} is encoder-based but names no vector_source and the study "
            "declares no embedding_set: its encoder cannot be dated, so no encoder split can be made",
        )
        for t in spec.tests
        if unresolved_encoder(spec, t.measure)
    ]


def _window_problems(spec: StudySpec) -> list[Problem]:
    if not isinstance(spec.design, PanelDesignSpec):
        return []
    out = []
    for t in spec.tests:
        window = spec.design.windows.get(t.target)
        if window is not None and window[0] <= 0 <= window[1]:
            out.append(
                Problem(
                    "window_straddles_decision",
                    f"test {t.id!r}: window {t.target!r} {list(window)} starts at or before the row's session and "
                    "ends at or after it, so its return mixes moves before and after the decision; use a "
                    "window after the decision (a >= 1) or before it (b <= -1)",
                )
            )
    return out


def validate_study(spec: StudySpec, *, label: str, null_draws: int | None = None) -> list[Problem]:
    check_label(label)
    problems = [
        *_baseline_problems(spec),
        *_encoder_free_problems(spec),
        *_prior_problems(spec),
        *_selector_problems(spec),
        *_audit_problems(spec),
        *_encoder_problems(spec),
        *_window_problems(spec),
    ]
    if label in CONFIRMATORY_LABELS and null_draws is not None and null_draws < MIN_CONFIRMATORY_NULL_DRAWS:
        problems.append(
            Problem(
                "null_too_small",
                f"a {label} run needs at least {MIN_CONFIRMATORY_NULL_DRAWS} random-text null draws (the "
                f"decision rule uses the null p of every test), got {null_draws}",
            )
        )
    return problems
