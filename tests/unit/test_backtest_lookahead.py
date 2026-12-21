"""The look-ahead test: stratified cuts, truncation and injection reruns, compared fields."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from backtest_world import World, close_at
from quant_lab.backtest.engine import LOOKAHEAD_STREAM, RunOptions, run_backtest
from quant_lab.backtest.instruments import MarkTracker
from quant_lab.backtest.lookahead import LookaheadFailure, LookaheadReport, lookahead_test, stratified_cuts
from quant_lab.backtest.models import ModelInfo, Prediction, model
from quant_lab.data.series import SeriesFrame
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView


class _NoParams(__import__("pydantic").BaseModel):
    pass


CAL = TradingCalendar("XNYS")
DAYS = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 3, 26))
HIST = CAL.sessions_in_range(date(2023, 11, 1), date(2024, 4, 30))  # prints go on after the period


def _full_world() -> World:
    """Two classes (stocks A, B with dividends and a split; an index X on levels), point-in-time members, a cash
    rate, a correction known two weeks late and a late dividend."""
    rng = np.random.default_rng(5)
    w = World(("A", "B", "X"), start=DAYS[0], end=DAYS[-1])
    split = date(2024, 2, 20)
    for e in ("A", "B", "X"):
        p = 100.0
        for d in HIST:
            p *= float(np.exp(rng.normal(0.0005, 0.02)))
            if e == "X":
                w.level(e, d, p)
            else:
                w.price(e, d, p / 2.0 if (e == "A" and d >= split) else p)
    w.split("A", split, 2.0, known=close_at(split) - timedelta(days=7))
    w.dividend("B", date(2024, 1, 17), 0.8, known=close_at(date(2024, 1, 10)))
    w.dividend("B", date(2024, 2, 14), 1.5, known=close_at(date(2024, 2, 20)))  # late
    fix = date(2024, 1, 25)  # A's close corrected two weeks later
    a = next(r for r in w.rows if r["series_id"] == "close" and r["entity"] == "A" and r["valid_date"] == fix)
    w.price("A", fix, a["value"] * 1.03, known=close_at(date(2024, 2, 8)), observed=close_at(fix))
    for e in ("A", "B", "X"):
        w.member(e, date(2023, 12, 1), 1.0, known=close_at(date(2023, 11, 30)))
    w.member("B", date(2024, 2, 1), 0.0)
    w.member("B", date(2024, 2, 15), 1.0)
    for d in HIST:
        w.rate(d, 5.0)
    return w


def _sheet(w: World, name="momentum", params=None, **over):
    kinds = {
        "stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "dividends": "dividends",
                  "splits": "splits"},
        "idx": {"kind": "index", "source": "mkt", "currency": "USD", "level": "level"},
    }  # fmt: skip
    d = {
        "kinds": kinds,
        "signal": {"model": {"name": name, "version": "1",
                             "params": params if params is not None else ({"lookback": 10, "skip": 0}
                                                                          if name == "momentum" else {})}},
        "portfolio": {"quantile": {"n": 3, "long": "top", "short": "bottom"}},
        "universe": {"members": {"source": "mkt", "series_id": "members"}},
        "cash": {"rate": {"source": "mkt", "series_id": "rate", "entity": "cash"}},
        "evaluation": {"lookahead_check": "off"},
    }  # fmt: skip
    d.update(over)
    return w.sheet(**d)


@pytest.fixture(scope="module")
def full():
    w = _full_world()
    s = _sheet(w)
    cat = w.catalog()
    return s, cat, run_backtest(s, cat)


def pairs(rep: LookaheadReport) -> set[tuple[str, str]]:
    return {(f.variant, f.field) for f in rep.failures}


# --- models -------------------------------------------------------------------------------------------------


def _last_closes(df, universe) -> dict[str, float]:
    last = df.sort_values(["valid_date", "known_at"]).groupby("entity")["value"].last()
    return {e: float(last.get(e, 0.0)) for e in universe}


@model
class _Peek:
    info = ModelInfo("la_peek", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return "f"

    def predict(self, ctx):
        later = PointInTimeView(ctx.view._catalog, ctx.at + timedelta(days=30))
        return Prediction(_last_closes(later.series("mkt", "close").df, ctx.universe))


@model
class _Raw:
    info = ModelInfo("la_raw", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return "f"

    def predict(self, ctx):
        df = ctx.view._catalog.get("mkt").series("close").df
        sums = df.groupby("entity")["value"].sum()
        return Prediction({e: float(sums.get(e, 0.0)) for e in ctx.universe})


@model
class _Seeded:
    info = ModelInfo("la_seeded", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return "f"

    def predict(self, ctx):
        return Prediction({e: float(ctx.rng.normal()) for e in ctx.universe})


@model
class _Unseeded:
    info = ModelInfo("la_unseeded", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return "f"

    def predict(self, ctx):
        g = np.random.default_rng()
        return Prediction({e: float(g.normal()) for e in ctx.universe})


@model
class _PeekingFit:
    """Predicts cleanly (a constant), but its fit state is the newest close in the raw source."""

    info = ModelInfo("la_peek_fit", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return str(ctx.view._catalog.get("mkt").series("close").df["known_at"].max())

    def predict(self, ctx):
        return Prediction({e: 1.0 for e in ctx.universe})


_FULL_ROWS: list[int] = []


@model
class _RaisesWhenTruncated:
    """Raises when the raw source holds fewer close rows than the full world: only a rerun raises."""

    info = ModelInfo("la_raises", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return "f"

    def predict(self, ctx):
        n = len(ctx.view._catalog.get("mkt").series("close").df)
        if n < _FULL_ROWS[0]:
            raise QuantLabError("test_refusal", f"only {n} rows")
        return Prediction({e: 1.0 for e in ctx.universe})


# --- the brief's tests --------------------------------------------------------------------------------------


def test_stratified_cuts():
    c = stratified_cuts(12, 3, np.random.default_rng(0))
    assert [x // 4 for x in c] == [0, 1, 2]
    assert c == stratified_cuts(12, 3, np.random.default_rng(0))
    assert stratified_cuts(2, 3, np.random.default_rng(0)) == (0, 1)


def test_clean_model_passes_on_a_full_world(full):
    s, cat, real = full
    rep = lookahead_test(s, cat, real)
    assert rep.status == "passed", rep.failures
    n = len(real.decisions)
    assert rep.box_text() == f"look-ahead test passed on 3 of {n} decisions" and rep.total == n
    assert len(rep.tested) == 3 and rep.failures == ()


def test_injected_garbage_raises_no_error(full):
    s, cat, real = full
    rep = lookahead_test(s, cat, real, k=len(real.decisions))
    assert not [f for f in rep.failures if f.field == "error"]


def test_peeking_model_fails():
    w = _full_world()
    s = _sheet(w, "la_peek")
    cat = w.catalog()
    rep = lookahead_test(s, cat, run_backtest(s, cat))
    assert rep.status == "failed" and ("truncated", "prediction") in pairs(rep)
    assert rep.box_text().startswith("look-ahead test failed")


def test_model_reading_raw_source_fails_under_injection():
    w = _full_world()
    s = _sheet(w, "la_raw")
    cat = w.catalog()
    rep = lookahead_test(s, cat, run_backtest(s, cat))
    assert ("future", "prediction") in pairs(rep)


def test_tested_prediction_is_recomputed(full):
    s, cat, real = full
    (j,) = stratified_cuts(len(real.decisions), 1, np.random.default_rng([s.seed, LOOKAHEAD_STREAM]))
    poisoned = real.predictions[j]
    poisoned = Prediction({e: 1e3 + i for i, e in enumerate(sorted(poisoned.scores))})
    fake = replace(real, predictions={**real.predictions, j: poisoned})
    rep = lookahead_test(s, cat, fake, k=1)
    assert rep.tested == (j,)
    assert pairs(rep) == {("truncated", "prediction"), ("future", "prediction")}


def test_accounting_leak_is_detected(monkeypatch):
    """A tracker that books each row at its latest version (read from the unfiltered catalog) books the late
    correction early: the reruns cut before it is known book another curve."""

    class _Leaky:
        def __init__(self, view):
            self._v = view

        def __getattr__(self, name):
            return getattr(self._v, name)

        def series_since(self, source, series_id, after):
            f = self._v.series_since(source, series_id, after)
            if f.df.empty:
                return f
            raw = self._v._catalog.get(source).series(series_id).df
            last = (
                raw.sort_values("known_at", kind="stable").groupby(["entity", "valid_date"])["value"].last()
            )
            df = f.df.copy()
            df["value"] = [float(last[(e, d)]) for e, d in zip(df["entity"], df["valid_date"], strict=True)]
            return SeriesFrame.from_frame(df, meta=f.meta)

    orig = MarkTracker.advance
    monkeypatch.setattr(MarkTracker, "advance", lambda self, view, after, until=None: orig(self, _Leaky(view), after, until))  # fmt: skip
    w = _full_world()
    s = _sheet(w)
    cat = w.catalog()
    real = run_backtest(s, cat)
    rep = lookahead_test(s, cat, real, k=len(real.decisions))
    assert ("truncated", "booking_curve") in pairs(rep)


def test_off_gives_not_run():
    w = _full_world()
    res = run_backtest(_sheet(w), w.catalog())
    assert res.lookahead.status == "not_run" and res.lookahead.tested == ()
    assert res.lookahead.box_text() == "look-ahead test not run"
    assert "lookahead_not_run" in {d.code for d in res.disclosures}


def test_extra_cuts_are_tested(full):
    s, cat, real = full
    rep = lookahead_test(s, cat, real, k=1, extra=(5, 9))
    assert set(rep.tested) >= {5, 9} and rep.tested == tuple(sorted(rep.tested))


# --- wiring into the run ------------------------------------------------------------------------------------


def test_run_with_the_check_on_carries_the_report(monkeypatch):
    from quant_lab.backtest import engine

    w = _full_world()
    s = _sheet(w, evaluation={})  # the sheet's default: on, 3 cuts
    seen = []
    real_run = engine.run_backtest

    def spy(sheet, catalog, *, options=None):
        seen.append(options)
        return real_run(sheet, catalog, options=options)

    monkeypatch.setattr(engine, "run_backtest", spy)
    res = real_run(s, w.catalog())
    assert res.lookahead.status == "passed" and len(res.lookahead.tested) == 3
    assert "lookahead_not_run" not in {d.code for d in res.disclosures}
    assert len(seen) == 6 and all(o.lookahead is False and o.stop_after is not None for o in seen)
    assert all(o.out_dir is None and o.progress is None for o in seen)
    d = res.lookahead.to_dict()
    assert d["status"] == "passed" and d["total"] == len(res.decisions) and d["failures"] == []


def test_option_overrides_the_sheet():
    w = _full_world()
    on = run_backtest(_sheet(w), w.catalog(), options=RunOptions(lookahead=True))
    assert on.lookahead.status == "passed"
    off = run_backtest(_sheet(w, evaluation={}), w.catalog(), options=RunOptions(lookahead=False))
    assert off.lookahead.status == "not_run"


def test_the_real_result_is_left_untouched(full):
    s, cat, real = full
    before = (real.journal[-1].hash, dict(real.predictions), list(real.booking_curve), dict(real.fits))
    lookahead_test(s, cat, real, k=len(real.decisions))
    assert real.journal[-1].hash == before[0] and real.predictions == before[1]
    assert real.booking_curve == before[2] and real.fits == before[3]


def test_report_to_dict_lists_failures():
    rep = LookaheadReport("failed", (2,), 10, (LookaheadFailure(2, "future", "prediction", "x"),))
    assert rep.to_dict() == {"status": "failed", "tested": [2], "total": 10,
                             "failures": [{"decision": 2, "variant": "future", "field": "prediction", "detail": "x"}]}  # fmt: skip
    assert rep.box_text() == "look-ahead test failed on 1 of 1 tested decisions (10 decisions)"


# --- adversarial ---------------------------------------------------------------------------------------------


def test_cuts_when_k_is_at_least_n():
    rng = np.random.default_rng(1)
    assert stratified_cuts(5, 5, rng) == (0, 1, 2, 3, 4) and stratified_cuts(5, 50, rng) == (0, 1, 2, 3, 4)
    assert stratified_cuts(1, 3, rng) == (0,) and stratified_cuts(0, 3, rng) == ()
    with pytest.raises(QuantLabError, match="bad_option"):
        stratified_cuts(5, 0, rng)


def test_every_decision_tested_when_k_is_large(full):
    s, cat, real = full
    rep = lookahead_test(s, cat, real, k=10 * len(real.decisions))
    assert rep.tested == tuple(range(len(real.decisions))) and rep.status == "passed", rep.failures


def test_a_one_decision_run():
    w = _full_world()
    s = _sheet(w, period={"start": "2024-01-02", "end": "2024-01-02", "as_of": "2030-01-01T00:00:00Z"})
    cat = w.catalog()
    real = run_backtest(s, cat)
    rep = lookahead_test(s, cat, real)
    assert len(real.decisions) == 1 and rep.tested == (0,) and rep.status == "passed", rep.failures
    assert rep.box_text() == "look-ahead test passed on 1 of 1 decisions"


def test_extra_out_of_range_refused(full):
    s, cat, real = full
    with pytest.raises(QuantLabError, match="bad_option"):
        lookahead_test(s, cat, real, extra=(len(real.decisions),))


def test_cut_on_an_equity_depleted_decision():
    w = World(("A",), start=DAYS[0], end=DAYS[-1])
    for i, d in enumerate(DAYS):
        w.price("A", d, 100.0 if i < 10 else 1.0)  # a 99 % crash under 3x leverage
    s = w.sheet(signal={"model": {"name": "constant", "version": "1", "params": {}}},
                portfolio={"score": {}, "long_only": True, "gross": 3.0}, evaluation={"lookahead_check": "off"})  # fmt: skip
    cat = w.catalog()
    real = run_backtest(s, cat)
    skipped = [dl["decision"] for dl in real.decision_lines if dl["skipped"] == "equity_depleted"]
    assert skipped
    rep = lookahead_test(s, cat, real, k=1, extra=skipped)
    assert set(skipped) <= set(rep.tested) and rep.status == "passed", rep.failures


def test_cut_on_a_universe_too_small_decision(full):
    cat = full[1]
    s2 = _sheet(_full_world(), universe={"members": {"source": "mkt", "series_id": "members"}, "min_size": 3})
    real = run_backtest(s2, cat)
    skipped = [dl["decision"] for dl in real.decision_lines if dl["skipped"] == "universe_too_small"]
    assert skipped
    rep = lookahead_test(s2, cat, real, k=1, extra=skipped)
    assert rep.status == "passed", rep.failures


def test_cut_on_a_refit_decision():
    w = _full_world()
    s = _sheet(w, signal={"model": {"name": "momentum", "version": "1", "params": {"lookback": 10, "skip": 0}},
                          "refit": {"every": 3}})  # fmt: skip
    cat = w.catalog()
    real = run_backtest(s, cat)
    refits = [i for i in real.fits if i > 0]
    assert refits
    rep = lookahead_test(s, cat, real, k=1, extra=refits)
    assert rep.status == "passed", rep.failures


def test_a_peeking_fit_fails_on_the_fit():
    w = _full_world()
    s = _sheet(w, "la_peek_fit", signal={"model": {"name": "la_peek_fit", "version": "1", "params": {}},
                                         "refit": {"every": 2}})  # fmt: skip
    cat = w.catalog()
    rep = lookahead_test(s, cat, run_backtest(s, cat))
    assert ("truncated", "fit") in pairs(rep) and ("truncated", "prediction") not in pairs(rep)


def test_a_model_using_the_provided_rng_passes():
    w = _full_world()
    s = _sheet(w, "la_seeded")
    cat = w.catalog()
    rep = lookahead_test(s, cat, run_backtest(s, cat))
    assert rep.status == "passed", rep.failures


def test_a_model_using_an_unseeded_rng_fails():
    w = _full_world()
    s = _sheet(w, "la_unseeded")
    cat = w.catalog()
    rep = lookahead_test(s, cat, run_backtest(s, cat))
    assert rep.status == "failed" and ("truncated", "prediction") in pairs(rep)


def test_a_rerun_that_raises_is_an_error_failure():
    w = _full_world()
    cat = w.catalog()
    _FULL_ROWS[:] = [len(cat.get("mkt").series("close").df)]
    s = _sheet(w, "la_raises")
    rep = lookahead_test(s, cat, run_backtest(s, cat))
    errs = [f for f in rep.failures if f.field == "error"]
    assert rep.status == "failed" and {f.variant for f in errs} == {"truncated"}
    assert all("test_refusal" in f.detail for f in errs)


def test_a_refusal_hidden_past_the_cut_does_not_fail(full):
    """The injected rows hold negative closes and non-session dates: a run that could see them would be refused,
    but each rerun's root view is at its cut, so they never reach the input checks or the entity codes."""
    s, cat, real = full
    t = real.decisions[4].at
    with pytest.raises(QuantLabError):
        run_backtest(s, cat.with_future_rows(t, np.random.default_rng(0), 20))
    rep = lookahead_test(s, cat, real, k=len(real.decisions))
    assert rep.status == "passed", rep.failures
