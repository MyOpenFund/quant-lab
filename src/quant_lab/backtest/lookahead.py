"""The look-ahead test: rerun the engine up to sampled decisions on data that cannot hold the future.

``lookahead_test(sheet, catalog, real)`` draws ``k`` cuts stratified over the run's decisions
(``stratified_cuts``, rng ``default_rng([seed, LOOKAHEAD_STREAM])``), adds the ``extra`` ones, and at each
cut ``j`` (instant ``t_j``) reruns the engine twice, up to ``j`` (``stop_after=j``, so the rerun's root view is
at ``t_j`` and per-run state is built from what is known then):

- ``truncated``: on ``catalog.truncated(t_j)``, every row known after ``t_j`` removed;
- ``future``: on ``catalog.with_future_rows(t_j, default_rng([seed, INJECTION_STREAM, j]), n_inject)``,
  adversarial rows known after ``t_j`` added.

Each rerun replays the real run's predictions of the decisions before ``j`` and recomputes prediction ``j``
(never read from the real run), with a cold measure cache, and does not run the look-ahead test itself. It
must give exactly (NaN equals NaN) the real run's prediction ``j``, target ``j``, fit states up to ``j`` and
booking curve up to ``t_j``. A model, a fit or a booking step that reads past ``t_d`` changes one of them
under truncation or injection. A rerun that raises (the real run did not) fails with field ``error``.

The test samples decisions: it is evidence on ``k`` of ``D`` decisions, not a proof.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np

from quant_lab.backtest.models import InputServices
from quant_lab.errors import QuantLabError
from quant_lab.pit.invariance import results_equal

__all__ = ["DETAIL_MAX", "LookaheadFailure", "LookaheadReport", "lookahead_test", "stratified_cuts"]

# A failure's detail is cut to this many characters [OURS: a report line, not a dump].
DETAIL_MAX = 200

Variant = Literal["truncated", "future"]
Field = Literal["prediction", "target", "booking_curve", "fit", "error"]


@dataclass(frozen=True)
class LookaheadFailure:
    decision: int
    variant: Variant
    field: Field
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "variant": self.variant,
            "field": self.field,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class LookaheadReport:
    """``status`` is ``passed`` (every tested decision equal in both variants), ``failed`` or ``not_run``;
    ``tested`` the decisions tested, sorted; ``total`` the run's decisions."""

    status: Literal["passed", "failed", "not_run"]
    tested: tuple[int, ...]
    total: int
    failures: tuple[LookaheadFailure, ...] = ()

    @classmethod
    def not_run(cls, total: int) -> LookaheadReport:
        return cls("not_run", (), total)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "tested": list(self.tested),
            "total": self.total,
            "failures": [f.to_dict() for f in self.failures],
        }

    def box_text(self) -> str:
        if self.status == "not_run":
            return "look-ahead test not run"
        if self.status == "passed":
            return f"look-ahead test passed on {len(self.tested)} of {self.total} decisions"
        bad = len({f.decision for f in self.failures})
        return (
            f"look-ahead test failed on {bad} of {len(self.tested)} tested decisions ({self.total} decisions)"
        )


def stratified_cuts(n: int, k: int, rng: np.random.Generator) -> tuple[int, ...]:
    """One decision drawn uniformly in each of the ``k`` blocks of ``np.array_split(range(n), k)``; every
    decision when ``k >= n``."""
    if k < 1:
        raise QuantLabError("bad_option", f"the look-ahead test needs at least one cut, got k={k}")
    if n <= 0:
        return ()
    if k >= n:
        return tuple(range(n))
    return tuple(int(b[rng.integers(len(b))]) for b in np.array_split(np.arange(n), k))


def _cut(text: str) -> str:
    return text if len(text) <= DETAIL_MAX else text[: DETAIL_MAX - 3] + "..."


def _show(x: Any) -> str:
    return repr(x)


def _mapping_diff(where: str, a: Mapping | None, b: Mapping | None) -> str | None:
    if results_equal(a, b):
        return None
    if a is None or b is None:
        return f"{where}: real {'none' if a is None else 'given'}, rerun {'none' if b is None else 'given'}"
    names = sorted(set(a) | set(b), key=str)
    bad = [e for e in names if e not in a or e not in b or not results_equal(a[e], b[e])]
    e = bad[0]
    return f"{where} differ for {len(bad)} of {len(names)} name(s) (first {e}: real {_show(a.get(e))}, rerun {_show(b.get(e))})"


def _prediction_diff(a, b) -> str | None:
    if a is None or b is None:
        return (
            None
            if a is b
            else f"real {'none' if a is None else 'given'}, rerun {'none' if b is None else 'given'}"
        )
    for where in ("scores", "expected_return", "uncertainty", "meta"):
        d = _mapping_diff(where, getattr(a, where), getattr(b, where))
        if d is not None:
            return d
    return None


def _target_diff(a, b) -> str | None:
    if a is None or b is None:
        return (
            None
            if a is b
            else f"real {'none' if a is None else 'given'}, rerun {'none' if b is None else 'given'}"
        )
    d = _mapping_diff("weights", dict(a.weights), dict(b.weights))
    if d is not None:
        return d
    return None if results_equal(a.cash, b.cash) else f"cash: real {a.cash!r}, rerun {b.cash!r}"


def _fits_diff(a: Mapping, b: Mapping) -> str | None:
    if results_equal(dict(a), dict(b)):
        return None
    keys = sorted(set(a) | set(b))
    i = next(i for i in keys if i not in a or i not in b or not results_equal(a[i], b[i]))
    return f"fit at decision {i}: real {_show(a.get(i))}, rerun {_show(b.get(i))}"


def _curve_diff(a: list, b: list) -> str | None:
    if results_equal(a, b):
        return None
    for (ta, va), (tb, vb) in zip(a, b, strict=False):
        if ta != tb or not results_equal(va, vb):
            return f"first difference at {ta.isoformat()}: real {va!r}, rerun {tb.isoformat()} {vb!r}"
    return f"real has {len(a)} point(s) up to the cut, the rerun {len(b)}"


def _fresh_inputs(inputs: InputServices | Callable[[], InputServices] | None) -> InputServices:
    """Each rerun's input services: a factory's new services, or the run's services with a cold cache."""
    if inputs is None:
        return InputServices()
    if isinstance(inputs, InputServices):
        return replace(inputs, cache=None)
    return inputs()


def lookahead_test(
    sheet,
    catalog,
    real,
    *,
    k: int | None = None,
    extra: Sequence[int] = (),
    n_inject: int = 20,
    inputs: InputServices | Callable[[], InputServices] | None = None,
) -> LookaheadReport:
    """Test ``real`` (the ``BacktestResult`` of ``sheet`` on ``catalog``) for look-ahead (see the module
    docstring). ``k`` defaults to the sheet's ``evaluation.lookahead_cuts``; ``extra`` adds decisions to test
    (refused when out of range); ``n_inject`` rows are injected per observation table; ``inputs`` are the
    run's input services (each rerun gets them with a cold cache) or a factory of fresh ones."""
    from quant_lab.backtest.engine import INJECTION_STREAM, LOOKAHEAD_STREAM, RunOptions, run_backtest

    n = len(real.decisions)
    k = sheet.evaluation.lookahead_cuts if k is None else k
    bad = [j for j in extra if not 0 <= j < n]
    if bad:
        raise QuantLabError("bad_option", f"extra look-ahead cuts out of range 0..{n - 1}: {bad[:5]}")
    cuts = stratified_cuts(n, k, np.random.default_rng([sheet.seed, LOOKAHEAD_STREAM]))
    tested = tuple(sorted(set(cuts) | {int(j) for j in extra}))
    if not tested:
        return LookaheadReport.not_run(n)
    failures: list[LookaheadFailure] = []
    for j in tested:
        t = real.decisions[j].at
        replay = {i: real.predictions[i] for i in range(j)}
        want_curve = [p for p in real.booking_curve if p[0] <= t]
        want_fits = {i: f for i, f in real.fits.items() if i <= j}
        variants: tuple[tuple[Variant, Callable[[], Any]], ...] = (
            ("truncated", lambda t=t: catalog.truncated(t)),
            ("future", lambda t=t, j=j: catalog.with_future_rows(
                t, np.random.default_rng([sheet.seed, INJECTION_STREAM, j]), n_inject)),
        )  # fmt: skip
        for variant, build in variants:
            opts = RunOptions(replay=replay, stop_after=j, inputs=_fresh_inputs(inputs), lookahead=False)
            try:
                rerun = run_backtest(sheet, build(), options=opts)
            except Exception as e:  # noqa: BLE001 - the real run did not raise: any error is a finding
                failures.append(LookaheadFailure(j, variant, "error", _cut(f"{type(e).__name__}: {e}")))
                continue
            checks: tuple[tuple[Field, str | None], ...] = (
                ("prediction", _prediction_diff(real.predictions.get(j), rerun.predictions.get(j))),
                ("target", _target_diff(real.targets.get(j), rerun.targets.get(j))),
                ("fit", _fits_diff(want_fits, rerun.fits)),
                ("booking_curve", _curve_diff(want_curve, list(rerun.booking_curve))),
            )
            failures.extend(LookaheadFailure(j, variant, f, _cut(d)) for f, d in checks if d is not None)
    return LookaheadReport("failed" if failures else "passed", tested, n, tuple(failures))
