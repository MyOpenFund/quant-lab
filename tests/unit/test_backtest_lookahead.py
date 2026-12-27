"""The look-ahead test: stratified cuts, truncation and injection reruns, compared fields."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from backtest_world import World, close_at
from quant_lab.backtest.engine import LOOKAHEAD_STREAM, RunOptions, run_backtest
from quant_lab.backtest.instruments import MarkTracker
from quant_lab.backtest.lookahead import (
    STATE_HINT,
    LookaheadFailure,
    LookaheadReport,
    lookahead_test,
    stratified_cuts,
)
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


@pytest.mark.slow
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


def test_a_run_whose_lookahead_test_failed_cannot_answer():
    """Rule 4 of the daily review of 2026-12-24: the result's answer says the model read ahead, before any figure."""
    from quant_lab.backtest.engine import RunOptions

    w = _full_world()
    s = _sheet(w, "la_peek")
    res = run_backtest(s, w.catalog(), options=RunOptions(lookahead=True, ledger=False))
    assert res.lookahead.status == "failed"
    c = res.result.conclusion
    assert c["status"] == "cannot_answer" and c["case"] == "lookahead_failed"
    assert c["gain"]["gains"] is None
    assert res.result.plain.gain_text.startswith("The look-ahead test failed")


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
    # the booking cut replays the (poisoned) real prediction j, so its curve may differ too
    assert {("truncated", "prediction"), ("future", "prediction")} <= pairs(rep)
    assert {f for v, f in pairs(rep) if v == "future"} == {"prediction"}


@pytest.mark.slow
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
    assert len(seen) == 9 and all(o.lookahead is False for o in seen)
    assert sum(o.stop_after is not None for o in seen) == 6 and sum(o.stop_at is not None for o in seen) == 3
    assert all(o.out_dir is None and o.progress is None for o in seen)
    d = res.lookahead.to_dict()
    assert d["status"] == "passed" and d["total"] == len(res.decisions) and d["failures"] == []
    assert d["informative"] == 3


@pytest.mark.slow
def test_option_overrides_the_sheet():
    w = _full_world()
    on = run_backtest(_sheet(w), w.catalog(), options=RunOptions(lookahead=True))
    assert on.lookahead.status == "passed"
    off = run_backtest(_sheet(w, evaluation={}), w.catalog(), options=RunOptions(lookahead=False))
    assert off.lookahead.status == "not_run"


@pytest.mark.slow
def test_the_real_result_is_left_untouched(full):
    s, cat, real = full
    before = (real.journal[-1].hash, dict(real.predictions), list(real.booking_curve), dict(real.fits))
    lookahead_test(s, cat, real, k=len(real.decisions))
    assert real.journal[-1].hash == before[0] and real.predictions == before[1]
    assert real.booking_curve == before[2] and real.fits == before[3]


def test_report_to_dict_lists_failures():
    rep = LookaheadReport("failed", (2,), 10, (LookaheadFailure(2, "future", "prediction", "x"),))
    assert rep.to_dict() == {"status": "failed", "tested": [2], "informative": 0, "total": 10,
                             "failures": [{"decision": 2, "variant": "future", "field": "prediction", "detail": "x"}]}  # fmt: skip
    assert rep.box_text() == "look-ahead test failed on 1 of 1 tested decisions (10 decisions)"


# --- adversarial ---------------------------------------------------------------------------------------------


def test_cuts_when_k_is_at_least_n():
    rng = np.random.default_rng(1)
    assert stratified_cuts(5, 5, rng) == (0, 1, 2, 3, 4) and stratified_cuts(5, 50, rng) == (0, 1, 2, 3, 4)
    assert stratified_cuts(1, 3, rng) == (0,) and stratified_cuts(0, 3, rng) == ()
    with pytest.raises(QuantLabError, match="bad_option"):
        stratified_cuts(5, 0, rng)


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.slow
def test_a_refusal_hidden_past_the_cut_does_not_fail(full):
    """The injected rows hold negative closes and non-session dates: a run that could see them would be refused,
    but each rerun's root view is at its cut, so they never reach the input checks or the entity codes."""
    s, cat, real = full
    t = real.decisions[4].at
    with pytest.raises(QuantLabError):
        run_backtest(s, cat.with_future_rows(t, np.random.default_rng(0), 20))
    rep = lookahead_test(s, cat, real, k=len(real.decisions))
    assert rep.status == "passed", rep.failures


# --- review fixes: execution, anchored injection, informative cuts, more fields, vectors, state ----------------


class _RunCatalog:
    """The catalog of the run in progress, for test components that leak on purpose."""

    cat = None


@pytest.fixture
def track_catalog(monkeypatch):
    from quant_lab.backtest import engine

    real_run = engine.run_backtest

    def tracking(sheet, catalog, *, options=None):
        prev, _RunCatalog.cat = _RunCatalog.cat, catalog
        try:
            return real_run(sheet, catalog, options=options)
        finally:
            _RunCatalog.cat = prev

    monkeypatch.setattr(engine, "run_backtest", tracking)
    return tracking


@pytest.mark.slow
@pytest.mark.parametrize(("peek_days", "lag"), [(4, 0), (1, 0), (3, 2)])
def test_an_executor_peeking_ahead_fails_the_booking_cut(monkeypatch, track_catalog, peek_days, lag):
    """An executor that holds an order when the next session's close (read ``peek_days`` ahead) is better: the
    fills of the tested decision are rerun on data truncated at its first tradable close, so a one-session
    peek and a lagged fill are caught too."""
    from quant_lab.backtest import execution

    def next_close(e, s, known):
        v = PointInTimeView(_RunCatalog.cat, known + timedelta(days=peek_days))
        for sid in ("close", "level"):
            p = v.panel("mkt", sid, entities=[e])
            if e in p.columns:
                col = p[e].dropna()
                cur, nxt = col[col.index == s], col[col.index > s]
                if len(cur) and len(nxt):
                    return float(cur.iloc[-1]), float(nxt.iloc[0])
        return None

    orig = execution.DefaultExecutor.on_marks

    def cherry(self, batch, ledger):
        held = {}
        for e, queue in list(self._pending.items()):
            o = queue[0]  # the oldest pending order of the entity
            if e in batch.index:
                j = batch.index[e]
                pc = next_close(e, batch.sessions[j], batch.known[j])
                if pc and ((o.units > 0 and pc[1] < pc[0]) or (o.units < 0 and pc[1] > pc[0])):
                    held[e] = self._pending.pop(e)
        out = orig(self, batch, ledger)
        self._pending.update(held)
        return out

    monkeypatch.setattr(execution.DefaultExecutor, "on_marks", cherry)
    w = _full_world()
    s = _sheet(w, execution={"availability": {"lag_sessions": lag}})
    cat = w.catalog()
    real = track_catalog(s, cat)
    rep = lookahead_test(s, cat, real, k=len(real.decisions))
    # the rerun cut at u still sees the closes up to u, so the fills part where the peek crosses u: a fill at
    # the mark leaves equity unchanged at that close, so the trades differ first (the curve after it)
    assert ("truncated", "trades") in pairs(rep)


@pytest.mark.slow
@pytest.mark.parametrize("lag", [0, 2])
def test_a_clean_run_passes_the_booking_cut_at_any_lag(lag):
    w = _full_world()
    s = _sheet(w, execution={"availability": {"lag_sessions": lag}})
    cat = w.catalog()
    real = run_backtest(s, cat)
    rep = lookahead_test(s, cat, real, k=len(real.decisions))
    assert rep.status == "passed", rep.failures[:3]


def test_the_booking_cut_options():
    w = _full_world()
    s = _sheet(w)
    cat = w.catalog()
    real = run_backtest(s, cat)
    u = real.decisions[3].at + timedelta(days=1, hours=2)
    cut = run_backtest(
        s, cat, options=RunOptions(replay={i: real.predictions[i] for i in range(4)}, stop_at=u)
    )
    assert len(cut.decisions) == 4 and cut.root_as_of == u
    assert cut.booking_curve == [p for p in real.booking_curve if p[0] <= u]
    fills = [t for rec in cut.intervals for t in rec.trades]
    assert fills and fills == [t for rec in real.intervals for t in rec.trades if t.fill_at <= u]
    with pytest.raises(QuantLabError, match="bad_option"):
        run_backtest(s, cat, options=RunOptions(stop_at=u, stop_after=3))
    with pytest.raises(QuantLabError, match="bad_option"):
        run_backtest(s, cat, options=RunOptions(stop_at=real.decisions[0].at - timedelta(hours=1)))


@model
class _ValidDateMom:
    """Five-session momentum from the raw table filtered on valid_date (not on known_at)."""

    info = ModelInfo("la_validdate", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return "f"

    def predict(self, ctx):
        df = ctx.view._catalog.get("mkt").series("close").df
        df = df[df["valid_date"] <= ctx.at.date()].sort_values("known_at", kind="stable")
        last = df.groupby(["entity", "valid_date"])["value"].last().unstack("entity").sort_index()
        out = {}
        for e in ctx.universe:
            c = last[e].dropna() if e in last else []
            out[e] = float(c.iloc[-1] / c.iloc[-6] - 1.0) if len(c) >= 6 else float("nan")
        return Prediction(out)


@pytest.mark.slow
def test_injection_lands_near_the_cut():
    """30 names, no late print: a model that filters on valid_date only reads re-versions of the last dates
    before the cut, which the injection now places at every cut."""
    rng = np.random.default_rng(3)
    hist = CAL.sessions_in_range(date(2023, 6, 1), date(2024, 4, 30))
    ents = tuple(f"S{i:02d}" for i in range(30))
    w = World(ents, start=DAYS[0], end=DAYS[-1])
    for e in ents:
        p = 100.0
        for d in hist:
            p *= float(np.exp(rng.normal(0.0005, 0.02)))
            w.price(e, d, p)
    s = w.sheet(signal={"model": {"name": "la_validdate", "version": "1", "params": {}}},
                evaluation={"lookahead_check": "off"})  # fmt: skip
    cat = w.catalog()
    rep = lookahead_test(s, cat, run_backtest(s, cat))
    assert {f.decision for f in rep.failures if (f.variant, f.field) == ("future", "prediction")} == set(
        rep.tested
    )


@pytest.mark.slow
def test_cuts_are_drawn_among_informative_decisions():
    w = _full_world()
    s = _sheet(w, "la_peek", universe={"members": {"source": "mkt", "series_id": "members"}, "min_size": 3})
    cat = w.catalog()
    real = run_backtest(s, cat)
    skipped = {dl["decision"] for dl in real.decision_lines if dl["skipped"]}
    assert skipped
    for seed in range(5):
        rep = lookahead_test(s.model_copy(update={"seed": seed}), cat, real)
        assert not skipped & set(rep.tested) and rep.informative == len(rep.tested) == 3


def test_no_informative_cut_is_vacuous_not_passed():
    """Momentum still warming up: every score is NaN, every target empty, so nothing can differ."""
    w = _full_world()
    s = _sheet(w, "momentum", {"lookback": 200, "skip": 21}, evaluation={})
    res = run_backtest(s, w.catalog())
    rep = res.lookahead
    assert rep.status == "vacuous" and rep.informative == 0 and len(rep.tested) == 3
    assert rep.box_text() == (
        f"look-ahead test vacuous: none of the 3 tested of {rep.total} decisions had a finite score"
    )
    assert rep.to_dict()["informative"] == 0
    assert "lookahead_vacuous" in {d.code for d in res.disclosures}


def test_some_uninformative_cuts_are_counted_in_the_box():
    """Momentum over 50 sessions: the first two decisions have no finite score yet."""
    w = _full_world()
    s = _sheet(w, "momentum", {"lookback": 50, "skip": 0})
    cat = w.catalog()
    real = run_backtest(s, cat)
    assert not np.isfinite(list(real.predictions[0].scores.values())).any()
    rep = lookahead_test(s, cat, real, k=1, extra=(0,))
    assert rep.status == "passed" and len(rep.tested) == 2 and rep.informative == 1
    assert rep.box_text() == f"look-ahead test passed on 2 of {rep.total} decisions (1 informative)"


class _Leaky:
    """A tracker view that books each row at its latest version known up to ``peek`` after the view."""

    def __init__(self, view, peek):
        self._v, self._peek = view, peek

    def __getattr__(self, name):
        return getattr(self._v, name)

    def series_since(self, source, series_id, after):
        import pandas as pd

        f = self._v.series_since(source, series_id, after)
        if f.df.empty:
            return f
        raw = self._v._catalog.get(source).series(series_id).df
        raw = raw[raw["known_at"] <= pd.Timestamp(self._v.as_of + self._peek)]
        last = raw.sort_values("known_at", kind="stable").groupby(["entity", "valid_date"])["value"].last()
        df = f.df.copy()
        df["value"] = [float(last[(e, d)]) for e, d in zip(df["entity"], df["valid_date"], strict=True)]
        return SeriesFrame.from_frame(df, meta=f.meta)


def test_a_leak_seen_only_by_the_decision_equity_fails(monkeypatch):
    """Decisions on Mondays at 10:00. Friday's close of A is printed late, on Monday at 09:00, and revised at
    11:00. A tracker peeking three days books the revision at 09:00: no curve point sits between the print and
    the decision, but the decision's equity differs."""
    orig = MarkTracker.advance
    monkeypatch.setattr(MarkTracker, "advance", lambda self, view, after, until=None: orig(self, _Leaky(view, timedelta(days=3)), after, until))  # fmt: skip
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    fri, mon = date(2024, 2, 9), date(2024, 2, 12)
    rng = np.random.default_rng(4)
    for e in ("A", "B"):
        p = 100.0
        for d in HIST:
            p *= float(np.exp(rng.normal(0.0005, 0.02)))
            if e == "A" and d == fri:
                at9 = close_at(mon) - timedelta(hours=7)
                w.price(e, d, p, known=at9, observed=close_at(d))
                w.price(e, d, p * 1.05, known=at9 + timedelta(hours=2), observed=close_at(d))
            else:
                w.price(e, d, p)
    s = w.sheet(signal={"model": {"name": "constant", "version": "1", "params": {}}},
                portfolio={"score": {}, "long_only": True}, schedule={"weekly": "mon", "time": "10:00"},
                evaluation={"lookahead_check": "off"})  # fmt: skip
    cat = w.catalog()
    real = run_backtest(s, cat)
    j = next(d.index for d in real.decisions if d.session == mon)
    rep = lookahead_test(s, cat, real, k=1, extra=(j,))
    assert (j, "truncated", "equity") in {(f.decision, f.variant, f.field) for f in rep.failures}
    assert (j, "truncated", "booking_curve") not in {(f.decision, f.variant, f.field) for f in rep.failures}


@pytest.mark.slow
def test_a_universe_known_early_fails_on_the_universe(monkeypatch):
    from quant_lab.backtest import universe as uni

    orig = uni.UniverseRule.members
    monkeypatch.setattr(uni.UniverseRule, "members", lambda self, view, session: orig(
        self, PointInTimeView(view._catalog, view.as_of + timedelta(days=20)), session))  # fmt: skip
    w = _full_world()
    w.member("A", date(2024, 2, 5), 0.0, known=close_at(date(2024, 2, 12)))  # A leaves, known a week late
    s = _sheet(w, signal={"model": {"name": "constant", "version": "1", "params": {}}},
               portfolio={"score": {}, "long_only": True})  # fmt: skip
    cat = w.catalog()
    real = run_backtest(s, cat)
    rep = lookahead_test(s, cat, real, k=len(real.decisions))
    assert {("truncated", "universe"), ("future", "universe")} <= pairs(rep)


class _Vectors:
    """A vector source with one vector per session and no text source: no chunk is served at any instant."""

    name, licence = "vec", "CC0-1.0 (synthetic)"

    class _Card:
        model_id, dim, effective_cutoff = "m", 2, date(2000, 1, 1)

    encoder = _Card()

    def __init__(self, n):
        self.n = n

    def load(self):
        from types import SimpleNamespace

        return SimpleNamespace(chunk_ids=[f"c{i}" for i in range(self.n)],
                               vectors=np.arange(2 * self.n, dtype=np.float32).reshape(-1, 2))  # fmt: skip

    def fingerprint(self):
        from quant_lab.sources.base import SnapshotInput

        return [SnapshotInput("vec.mem", "0" * 64, self.n, None)]


@model
class _WholeSet:
    info = ModelInfo("la_wholeset", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return "f"

    def predict(self, ctx):
        v = ctx.view._catalog.get("vec").load().vectors  # every vector, also of chunks not served yet
        return Prediction({e: float(v.mean()) + i for i, e in enumerate(ctx.universe)})


def _vector_catalog(w):
    from quant_lab.sources.registry import Catalog

    return Catalog({"mkt": w.catalog().get("mkt"), "vec": _Vectors(len(HIST))})


def test_a_model_reading_the_whole_vector_source_fails():
    w = _full_world()
    s = _sheet(w, "la_wholeset")
    cat = _vector_catalog(w)
    rep = lookahead_test(s, cat, run_backtest(s, cat))
    assert {("truncated", "prediction"), ("future", "prediction")} <= pairs(rep)


def test_a_clean_model_passes_beside_a_vector_source():
    w = _full_world()
    s = _sheet(w)
    cat = _vector_catalog(w)
    assert lookahead_test(s, cat, run_backtest(s, cat)).status == "passed"


def test_variant_vectors_serve_only_known_chunks():
    from quant_lab.backtest.lookahead import _variant_catalog

    w = _full_world()
    cat = _vector_catalog(w)
    t = close_at(date(2024, 2, 1))
    tr = _variant_catalog(cat, "truncated", t, np.random.default_rng(0), 5).get("vec").load()
    fu = _variant_catalog(cat, "future", t, np.random.default_rng(0), 5).get("vec").load()
    assert tr.chunk_ids == [] and tr.vectors.shape == (0, 2)
    assert fu.chunk_ids[: len(HIST)] == cat.get("vec").load().chunk_ids and len(fu.chunk_ids) == len(HIST) + 5


_MEMO: dict = {}


@model
class _PeekMemo:
    """Peeks 30 days ahead, memoised by (instant, universe) in a module global."""

    info = ModelInfo("la_peek_memo", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return "f"

    def predict(self, ctx):
        key = (ctx.at, ctx.universe)
        if key not in _MEMO:
            later = PointInTimeView(ctx.view._catalog, ctx.at + timedelta(days=30))
            _MEMO[key] = _last_closes(later.series("mkt", "close").df, ctx.universe)
        return Prediction(dict(_MEMO[key]))


def test_documented_limit_state_outside_the_run_is_not_caught():
    """A documented limit: a model that memoises a peek in module state replays it in the reruns. The test
    pins the current behaviour; process isolation would close it."""
    _MEMO.clear()
    w = _full_world()
    s = _sheet(w, "la_peek_memo")
    cat = w.catalog()
    assert lookahead_test(s, cat, run_backtest(s, cat)).status == "passed"


@model
class _CleanStateful:
    """Reads only the past, but keeps state across predicts (a running mean of its own inputs)."""

    info = ModelInfo("la_stateful", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        self.hist = {}

    def fit(self, ctx, labels):
        return "f"

    def predict(self, ctx):
        p = ctx.view.panel("mkt", "close")
        out = {}
        for e in ctx.universe:
            x = float(p[e].dropna().iloc[-1]) if e in p else 0.0
            self.hist.setdefault(e, []).append(x)
            out[e] = x - float(np.mean(self.hist[e]))
        return Prediction(out)


def test_a_stateful_predict_fails_with_a_hint():
    w = _full_world()
    s = _sheet(w, "la_stateful")
    cat = w.catalog()
    rep = lookahead_test(s, cat, run_backtest(s, cat))
    pred = [f for f in rep.failures if f.field == "prediction"]
    assert rep.status == "failed" and pred and all(f.detail.endswith(STATE_HINT) for f in pred)


_INSTANCES: list = []


@model
class _Counted:
    info = ModelInfo("la_counted", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        _INSTANCES.append(self)

    def fit(self, ctx, labels):
        return "f"

    def predict(self, ctx):
        return Prediction({e: 1.0 for e in ctx.universe})


def test_each_rerun_builds_its_own_model():
    _INSTANCES.clear()
    w = _full_world()
    run_backtest(_sheet(w, "la_counted", evaluation={}), w.catalog())
    assert len(_INSTANCES) == 1 + 9 and len({id(x) for x in _INSTANCES}) == 10


@model
class _MetaList:
    info = ModelInfo("la_metalist", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return "f"

    def predict(self, ctx):
        return Prediction({e: 1.0 for e in ctx.universe}, meta=[1])


def test_a_meta_that_is_not_a_mapping_is_refused():
    w = _full_world()
    with pytest.raises(QuantLabError, match="bad_prediction"):
        run_backtest(_sheet(w, "la_metalist"), w.catalog())


def test_a_comparison_that_raises_is_a_failure_not_a_lost_result(full):
    s, cat, real = full
    (j,) = stratified_cuts(len(real.decisions), 1, np.random.default_rng([s.seed, LOOKAHEAD_STREAM]))
    forged = replace(real.predictions[j], meta=[1])  # bypasses validate_prediction
    rep = lookahead_test(s, cat, replace(real, predictions={**real.predictions, j: forged}), k=1)
    assert rep.status == "failed" and any(
        f.field == "error" and "comparison" in f.detail for f in rep.failures
    )


@pytest.mark.slow
def test_a_failed_test_is_disclosed():
    w = _full_world()
    res = run_backtest(_sheet(w, "la_peek", evaluation={}), w.catalog())
    assert res.lookahead.status == "failed"
    msg = {d.code: d.message for d in res.disclosures}
    assert msg["lookahead_failed"].startswith("look-ahead test failed on")


@model
class _RaisesWithAPath:
    """Raises naming an absolute path, in the truncated reruns only."""

    info = ModelInfo("la_raises_path", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return "f"

    def predict(self, ctx):
        if len(ctx.view._catalog.get("mkt").series("close").df) < _FULL_ROWS[0]:
            raise RuntimeError("cannot open /home/someone/cache/scores.parquet")
        return Prediction({e: 1.0 for e in ctx.universe})


def test_lookahead_failure_details_name_no_absolute_path(tmp_path):
    w = _full_world()
    cat = w.catalog()
    _FULL_ROWS[:] = [len(cat.get("mkt").series("close").df)]
    s = _sheet(w, "la_raises_path", evaluation={})
    res = run_backtest(s, cat, options=RunOptions(out_dir=tmp_path / "run"))
    errs = [f for f in res.lookahead.failures if f.field == "error"]
    assert errs and all("<path>" in f.detail for f in errs)
    text = (tmp_path / "run" / "result.json").read_text(encoding="utf-8")
    assert "/home/" not in text and "<path>" in text


@pytest.mark.slow
def test_lookahead_progress_is_reported_per_rerun(monkeypatch, tmp_path):
    from quant_lab.backtest import jobs

    seen = []
    real = jobs.write_status

    def spy(directory, state, phase, done, total, error=None):
        seen.append((phase, done, total))
        return real(directory, state, phase, done, total, error)

    monkeypatch.setattr(jobs, "write_status", spy)
    w = _full_world()
    res = run_backtest(_sheet(w, evaluation={}), w.catalog(), options=RunOptions(out_dir=tmp_path / "run"))
    steps = [(d, t) for p, d, t in seen if p == "lookahead"]
    total = 3 * len(res.lookahead.tested)  # truncated, future and the booking cut per tested decision
    assert steps == [(i, total) for i in range(total + 1)]
