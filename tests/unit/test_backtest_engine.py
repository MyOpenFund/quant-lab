"""The engine loop."""

from __future__ import annotations

import dataclasses
from datetime import date, timedelta

import numpy as np
import pytest

from backtest_world import World, badprint_world, close_at, revised_world, truth_of
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.backtest.models import ModelInfo, Prediction, model
from quant_lab.backtest.portfolio import Target
from quant_lab.backtest.validate import validate_sheet
from quant_lab.errors import LookAheadError, QuantLabError
from quant_lab.pit.calendar import TradingCalendar


class _NoParams(__import__("pydantic").BaseModel):
    pass


CAL = TradingCalendar("XNYS")
DAYS = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 3, 29))


def flat_world(entities=("A", "B"), growth=None, days=DAYS) -> World:
    w = World(entities, start=days[0], end=days[-1])
    for e in entities:
        p = 100.0
        for i, d in enumerate(days):
            if growth:
                p *= growth.get(e, 1.0) if i else 1.0
            w.price(e, d, p)
    return w


def constant_sheet(w: World, **over):
    d = {
        "signal": {"model": {"name": "constant", "version": "1", "params": {}}},
        "portfolio": {"score": {}, "long_only": True},
        "schedule": {"weekly": "tue"},
        "evaluation": {"lookahead_check": "off"},
    }
    d.update(over)
    return w.sheet(**d)


def codes(ds):
    return [x.code for x in ds]


def test_small_world_closed_form():
    """One name, constant long-only 100 %, +1 % a day except on Wednesdays: the Tuesday decision fills at the
    Wednesday close at the decision's price, so no rebalancing trade and equity = growth after the first fill."""
    w = World(("A",), start=DAYS[0], end=DAYS[-1])
    p, growths = 100.0, {}
    for i, d in enumerate(DAYS):
        g = 1.0 if (i == 0 or d.weekday() == 2) else 1.01
        p *= g
        growths[d] = g
        w.price("A", d, p)
    res = run_backtest(constant_sheet(w), w.catalog())
    first_fill = res.intervals[0].trades[0].session
    want = float(np.prod([g for d, g in growths.items() if d > first_fill]))
    assert res.booking_curve[-1][1] == pytest.approx(want, rel=1e-9)


def test_late_print_after_decision_end_to_end():
    w = flat_world()
    d1 = date(2024, 1, 3)  # Wed after the first Tue decision: printed late, on Fri
    w.rows = [r for r in w.rows if not (r["entity"] == "A" and r["valid_date"] == d1)]
    w.price("A", d1, 100.0, known=close_at(date(2024, 1, 5)))
    res = run_backtest(constant_sheet(w), w.catalog())
    fills_a = [t for rec in res.intervals for t in rec.trades if t.entity == "A"]
    assert fills_a[0].session == date(2024, 1, 4) and res.counters["late_prints"] == 1


def test_delisting_without_final_price_end_to_end():
    w = flat_world()
    w.rows = [r for r in w.rows if not (r["entity"] == "B" and r["valid_date"] > date(2024, 2, 1))]
    res = run_backtest(constant_sheet(w), w.catalog())
    assert res.counters["delistings"] == 1 and "delisting_return_used" in codes(res.disclosures)


def test_static_survivors_end_to_end_discloses():
    w = flat_world()
    res = run_backtest(constant_sheet(w), w.catalog())
    assert "survivorship_static" in codes(res.disclosures)


@model
class _Peek:
    info = ModelInfo("test_peek", "1", _NoParams, 0, 0, ("prices",))

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return ""

    def predict(self, ctx):
        ctx.view.at(ctx.at + timedelta(days=1))
        return Prediction({})


def test_model_reading_a_later_view_is_refused():
    w = flat_world()
    s = constant_sheet(w, signal={"model": {"name": "test_peek", "version": "1", "params": {}}})
    with pytest.raises(LookAheadError, match="after_as_of"):
        run_backtest(s, w.catalog())


def test_decision_reads_never_after_decision():
    w = flat_world()
    res = run_backtest(constant_sheet(w, signal={"model": {"name": "momentum", "version": "1", "params": {"lookback": 5, "skip": 0}}},
                                      portfolio={"top_k": {"k": 1}}), w.catalog())  # fmt: skip
    for dec, line in zip(res.decisions, res.decision_lines, strict=True):
        assert all(r.max_known_at is None or r.max_known_at <= dec.at for r in line["tree_log"])


def test_equity_depleted_stops_trading():
    w = World(("A",), start=DAYS[0], end=DAYS[-1])
    for i, d in enumerate(DAYS):
        w.price("A", d, 100.0 if i < 10 else 1.0)  # a 99 % crash under 3x leverage
    s = constant_sheet(w, portfolio={"score": {}, "long_only": True, "gross": 3.0})
    res = run_backtest(s, w.catalog())
    assert res.decision_lines[-1]["skipped"] == "equity_depleted"
    assert res.targets[len(res.decisions) - 1] == Target.all_cash()


class _Spy:
    fit_calls = predict_calls = 0


@model
class _SpyModel:
    info = ModelInfo("test_spy", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        _Spy.fit_calls += 1
        return "f"

    def predict(self, ctx):
        _Spy.predict_calls += 1
        return Prediction({e: 1.0 for e in ctx.universe})


def test_replay_replaces_predict_not_fit():
    w = flat_world()
    s = constant_sheet(
        w, signal={"model": {"name": "test_spy", "version": "1", "params": {}}, "refit": {"every": 4}}
    )
    base = run_backtest(s, w.catalog())
    _Spy.fit_calls = _Spy.predict_calls = 0
    run_backtest(s, w.catalog(), options=RunOptions(replay=base.predictions))
    n = len(base.decisions)
    assert _Spy.predict_calls == 0 and _Spy.fit_calls == len(range(0, n, 4))


def test_stop_after_builds_the_root_at_the_cut(monkeypatch):
    from quant_lab.backtest import engine

    built, real = [], engine.PointInTimeView

    def spy(catalog, as_of, *args, **kw):
        built.append(as_of)
        return real(catalog, as_of, *args, **kw)

    monkeypatch.setattr(engine, "PointInTimeView", spy)
    w = flat_world()
    s = constant_sheet(w)
    res = run_backtest(s, w.catalog(), options=RunOptions(stop_after=3))
    assert built == [res.decisions[3].at] and len(res.predictions) == 4
    assert res.booking_curve[-1][0] <= res.decisions[3].at


def test_prepared_rerun_equals_full_rerun():
    from quant_lab.pit.invariance import results_equal

    w = flat_world(growth={"A": 1.002, "B": 0.999})
    s = constant_sheet(w)
    res = run_backtest(s, w.catalog())
    assert results_equal(
        run_backtest(s, w.catalog(), options=RunOptions(prepared=res.prepared)).equity, res.equity
    )


def test_prepared_mismatch_refused():
    w = flat_world()
    res = run_backtest(constant_sheet(w), w.catalog())
    other = constant_sheet(w, universe={"static": {"entities": ["A"]}})
    with pytest.raises(QuantLabError, match="prepared_mismatch"):
        run_backtest(other, w.catalog(), options=RunOptions(prepared=res.prepared))


def test_identity_and_curves():
    w = flat_world(growth={"A": 1.003})
    res = run_backtest(constant_sheet(w), w.catalog())
    eq = res.equity
    assert list(eq.columns) == ["session", "booking", "attribution", "attribution_return", "cash_return",
                                "gross_exposure", "net_exposure"]  # fmt: skip
    assert eq["booking"].iloc[-1] == pytest.approx(eq["attribution"].iloc[-1])
    assert np.isfinite(eq["attribution_return"].iloc[1:]).all()


def _two_class_world():
    rng = np.random.default_rng(3)
    w = World(("A", "B", "C", "D"), start=DAYS[0], end=DAYS[-1])
    hist = CAL.sessions_in_range(date(2023, 11, 1), DAYS[-1])
    for e in ("A", "B", "C", "D"):
        p = 100.0
        for d in hist:
            p *= float(np.exp(rng.normal(0.0005, 0.02)))
            w.price(e, d, p)
    return w


def _two_class_kinds():
    base = {"kind": "price", "source": "mkt", "currency": "USD", "close": "close"}
    return {
        "stock": {**base, "cost_bp": 50.0, "entities": ["A", "B"]},
        "etf": {**base, "cost_bp": 10.0, "entities": ["C", "D"]},
    }


def test_prepared_rerun_keeps_costs_classes_and_counts():
    """A prepared rerun restores the entity classes (costs, market reader) and the tracker counts."""
    w = _two_class_world()
    d1 = date(2024, 1, 10)  # a late print, counted by the tracker
    w.rows = [r for r in w.rows if not (r["entity"] == "C" and r["valid_date"] == d1)]
    w.price("C", d1, 100.0, known=close_at(date(2024, 1, 12)), observed=close_at(d1))
    s = w.sheet(
        kinds=_two_class_kinds(),
        signal={"model": {"name": "momentum", "version": "1", "params": {"lookback": 10, "skip": 0}}},
        portfolio={"quantile": {"n": 2}, "weighting": "inverse_vol", "vol_lookback": 10},
        evaluation={"lookahead_check": "off"},
    )
    full = run_backtest(s, w.catalog())
    again = run_backtest(s, w.catalog(), options=RunOptions(prepared=full.prepared))
    assert sum(r.cash_legs["costs"] for r in full.intervals) < 0
    assert again.equity.equals(full.equity)
    assert again.counters == full.counters and full.counters["late_prints"] == 1
    assert all(again.targets[i] == full.targets[i] for i in full.targets)


def test_a_stale_entity_never_held_leaves_the_universe():
    """B's prices stopped before the period: never held, never delisted, but stale at every decision."""
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    for d in CAL.sessions_in_range(date(2023, 12, 1), DAYS[-1]):
        w.price("A", d, 100.0)
        if d <= date(2023, 12, 8):
            w.price("B", d, 100.0)
    res = run_backtest(constant_sheet(w), w.catalog())
    assert all(line["universe_n"] == 1 for line in res.decision_lines)
    assert all(t.weights == {"A": 1.0} for t in res.targets.values())
    assert res.counters["cancelled_stale"] == 0


def _skip_world():
    """A and B members; B out from Jan 8 to Jan 15, so decision 1 (Jan 9) has one name under min_size 2. A's
    prints for Jan 3 to Jan 9 are known only on Jan 10: decision 0's order on A is still pending at decision 1."""
    w = flat_world()
    for e in ("A", "B"):
        w.member(e, date(2024, 1, 2), 1.0, known=close_at(date(2023, 12, 29)))
    w.member("B", date(2024, 1, 8), 0.0)
    w.member("B", date(2024, 1, 15), 1.0)
    late = [d for d in DAYS if date(2024, 1, 3) <= d <= date(2024, 1, 9)]
    w.rows = [
        r
        for r in w.rows
        if not (r["series_id"] == "close" and r["entity"] == "A" and r["valid_date"] in late)
    ]
    for d in late:
        w.price("A", d, 100.0, known=close_at(date(2024, 1, 10)), observed=close_at(d))
    return w


def test_a_skipped_decision_cancels_pending_orders():
    w = _skip_world()
    s = constant_sheet(
        w,
        universe={"members": {"source": "mkt", "series_id": "members"}, "min_size": 2},
        execution={"unfilled": "cancel"},
    )
    res = run_backtest(s, w.catalog())
    assert res.decision_lines[1]["skipped"] == "universe_too_small"
    assert not [t for rec in res.intervals[1:] for t in rec.trades if t.decision == 0]
    assert res.counters["unfilled_orders"] == 1


def test_a_skipped_decision_keeps_an_order_whose_session_closed():  # its prints known late, its session closed
    w = _skip_world()
    s = constant_sheet(w, universe={"members": {"source": "mkt", "series_id": "members"}, "min_size": 2})
    res = run_backtest(s, w.catalog())
    assert res.decision_lines[1]["skipped"] == "universe_too_small"
    assert [(t.decision, t.session) for t in res.intervals[1].trades if t.entity == "A"] == [
        (0, date(2024, 1, 3))
    ]
    assert res.counters["unfilled_orders"] == 0 and res.counters["orders_carried"] == 1


END = date(2024, 3, 28)  # a Thursday; Mar 29 is Good Friday, the next sessions are Apr 1, Apr 2, ...
AFTER = CAL.sessions_in_range(date(2024, 4, 1), date(2024, 4, 10))


def _end_world():
    """One name, flat at 100, held at 100 % from the first fill; prices go on after the period's end."""
    w = World(("A",), start=DAYS[0], end=END)
    for d in [x for x in DAYS if x <= END] + AFTER:
        w.price("A", d, 100.0)
    return w


def test_a_correction_of_the_end_close_known_after_the_next_print_is_booked():
    w = _end_world()
    w.price("A", END, 110.0, known=close_at(date(2024, 4, 2)), observed=close_at(END))
    res = run_backtest(constant_sheet(w), w.catalog())
    assert res.equity["attribution"].iloc[-1] == pytest.approx(1.1)
    assert "older_corrections" not in res.counters or res.counters["older_corrections"] == 0


def test_a_late_print_of_the_end_session_is_booked():
    w = _end_world()
    w.rows = [r for r in w.rows if r["valid_date"] != END]
    w.price("A", END, 110.0, known=close_at(date(2024, 4, 3)), observed=close_at(END))
    res = run_backtest(constant_sheet(w), w.catalog())
    assert res.equity["attribution"].iloc[-1] == pytest.approx(1.1)
    assert res.counters.get("late_prints", 0) == 0


def test_rows_after_the_period_are_not_counted():
    w = _end_world()
    w.rows = [r for r in w.rows if r["valid_date"] != date(2024, 4, 2)]
    w.price("A", date(2024, 4, 2), 100.0, known=close_at(date(2024, 4, 5)))
    w.dividend("A", date(2024, 4, 4), 1.0, known=close_at(date(2024, 4, 9)))
    res = run_backtest(constant_sheet(w), w.catalog())
    assert res.counters.get("late_prints", 0) == 0 and res.counters.get("late_actions", 0) == 0


def test_final_booking_shows_a_late_dividend_known_after_the_end():
    w = _end_world()
    w.dividend("A", date(2024, 3, 27), 2.0, known=close_at(date(2024, 4, 3)))
    res = run_backtest(constant_sheet(w), w.catalog())
    assert res.booking_curve[-1] == (res.root_as_of, pytest.approx(1.02))
    assert res.equity["booking"].iloc[-1] == pytest.approx(1.02)
    assert res.equity["booking"].iloc[-1] == pytest.approx(res.equity["attribution"].iloc[-1])
    assert res.counters["late_actions"] == 1


def test_skips_are_disclosed_with_their_counts():
    w = World(("A",), start=DAYS[0], end=DAYS[-1])
    for i, d in enumerate(DAYS):
        w.price("A", d, 100.0 if i < 10 else 1.0)
    res = run_backtest(
        constant_sheet(w, portfolio={"score": {}, "long_only": True, "gross": 3.0}), w.catalog()
    )
    dep = {x.code: x for x in res.disclosures}["equity_depleted"]
    assert dep.count == res.counters["skipped_equity_depleted"] > 0
    w = _skip_world()
    s = constant_sheet(w, universe={"members": {"source": "mkt", "series_id": "members"}, "min_size": 2})
    small = {x.code: x for x in run_backtest(s, w.catalog()).disclosures}["universe_too_small"]
    assert small.count == 1


def test_history_before_the_first_decision_is_not_an_interval():
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    for e in ("A", "B"):
        for d in CAL.sessions_in_range(date(2023, 6, 1), DAYS[-1]):
            w.price(e, d, 100.0)
    res = run_backtest(constant_sheet(w), w.catalog())
    first = min(g[0][0] for g in res.intervals[0].growths.values())
    assert first > res.decisions[0].session


def test_a_prepared_run_cut_short_is_refused_for_a_longer_run():
    w = flat_world()
    s = constant_sheet(w)
    part = run_backtest(s, w.catalog(), options=RunOptions(stop_after=3))
    with pytest.raises(QuantLabError, match="prepared_mismatch"):
        run_backtest(s, w.catalog(), options=RunOptions(prepared=part.prepared))
    with pytest.raises(QuantLabError, match="prepared_mismatch"):
        run_backtest(s, w.catalog(), options=RunOptions(prepared=part.prepared, stop_after=4))
    shorter = run_backtest(s, w.catalog(), options=RunOptions(prepared=part.prepared, stop_after=2))
    assert shorter.booking_curve == part.booking_curve[: len(shorter.booking_curve)]


def test_a_replay_missing_a_decision_is_refused():
    w = flat_world()
    s = constant_sheet(w)
    with pytest.raises(QuantLabError, match="bad_replay"):
        run_backtest(s, w.catalog(), options=RunOptions(replay={0: Prediction({"A": 1.0, "B": 1.0})}))


def test_rebalancing_dust_threshold_is_a_named_constant(monkeypatch):
    from quant_lab.backtest import engine

    w = flat_world(growth={"A": 1.002, "B": 0.999})
    base = run_backtest(constant_sheet(w), w.catalog())
    monkeypatch.setattr(engine, "DUST_UNITS", 1e9)  # every trade is dust: nothing is placed
    res = run_backtest(constant_sheet(w), w.catalog())
    assert base.counters["orders_placed"] > 0 and res.counters["orders_placed"] == 0


def test_accrual_at_a_close_uses_the_cash_carried_into_it():
    """Rate 3.65 % (0.01 % a day): the fill at the Jan 3 close does not stop that close's interest on cash 1."""
    w = flat_world()
    for d in DAYS:
        w.rate(d, 3.65)
    res = run_backtest(constant_sheet(w, cash={"rate": {"source": "mkt", "series_id": "rate"}}), w.catalog())
    assert res.intervals[0].trades[0].session == date(2024, 1, 3)
    assert res.intervals[0].cash_legs["interest"] == pytest.approx(1e-4, rel=1e-3)


def test_cash_return_is_the_rate_over_calendar_days():
    w = flat_world()
    for d in DAYS:
        w.rate(d, 3.65)
    res = run_backtest(constant_sheet(w, cash={"rate": {"source": "mkt", "series_id": "rate"}}), w.catalog())
    cr = dict(zip(res.equity["session"], res.equity["cash_return"], strict=True))
    assert cr[date(2024, 1, 2)] == 0.0  # the first close accrues nothing
    assert cr[date(2024, 1, 3)] == pytest.approx(0.0365 / 365)
    assert cr[date(2024, 1, 8)] == pytest.approx(3 * 0.0365 / 365)  # Friday to Monday


def test_resumption_after_delisting_reverses_and_trades_again():
    """B (half the book) stops after Feb 1 and resumes on Feb 20 at 80: exit at -30 % (-0.15), then the reversal
    0.5 x 0.8 - 0.5 x 0.7 = +0.05; B re-enters the universe and is bought again."""
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    for d in DAYS:
        w.price("A", d, 100.0)
        if d <= date(2024, 2, 1):
            w.price("B", d, 100.0)
        elif d >= date(2024, 2, 20):
            w.price("B", d, 80.0)
    res = run_backtest(constant_sheet(w), w.catalog())
    legs = {k: sum(r.cash_legs[k] for r in res.intervals) for k in ("delisting", "reversals")}
    assert legs == {"delisting": pytest.approx(-0.15), "reversals": pytest.approx(0.05)}
    assert res.counters["delistings"] == 1
    assert [t.session for r in res.intervals for t in r.trades if t.entity == "B"][-1] == date(2024, 2, 21)
    assert res.booking_curve[-1][1] == pytest.approx(0.90)


def test_identity_is_checked_at_every_session_close(monkeypatch):
    from quant_lab.backtest.accounting import Ledger

    calls = []
    real = Ledger.check_identity
    monkeypatch.setattr(Ledger, "check_identity", lambda self: (calls.append(1), real(self)))
    w = flat_world(growth={"A": 1.003})
    res = run_backtest(constant_sheet(w), w.catalog())
    assert len(calls) >= len(res.equity) + len(res.decisions)


def test_options_and_the_lookahead_test_are_disclosed(tmp_path):
    w = flat_world()
    off = run_backtest(constant_sheet(w), w.catalog())
    msg = {x.code: x.message for x in off.disclosures}
    assert msg["lookahead_not_run"] == (
        "look-ahead test not run (evaluation.lookahead_check off, or RunOptions.lookahead=False)"
    )
    assert not {"out_dir_ignored", "measure_cache_off"} & set(msg)
    on = run_backtest(constant_sheet(w, evaluation={}), w.catalog())
    assert "lookahead_not_run" not in codes(on.disclosures) and on.lookahead.status == "passed"
    opts = RunOptions(out_dir=tmp_path, lookahead=True, measure_cache=False)
    got = set(codes(run_backtest(constant_sheet(w), w.catalog(), options=opts).disclosures))
    assert "measure_cache_off" in got and not {"lookahead_not_run", "out_dir_ignored"} & got
    assert (tmp_path / "result.json").exists()  # out_dir writes the run directory


def test_a_replay_says_which_decisions_to_recompute():
    """``None`` in a replay asks for ``predict`` at that decision; a missing decision is refused, even the last."""
    w = flat_world()
    s = constant_sheet(w)
    base = run_backtest(s, w.catalog())
    replay = {**{i: base.predictions[i] for i in range(3)}, 3: None}
    cut = run_backtest(s, w.catalog(), options=RunOptions(replay=replay, stop_after=3))
    assert cut.predictions[3] == base.predictions[3] and not cut.decision_lines[3]["replayed"]
    assert cut.decision_lines[2]["replayed"]
    with pytest.raises(QuantLabError, match="bad_replay"):
        run_backtest(s, w.catalog(), options=RunOptions(replay={i: base.predictions[i] for i in range(3)},
                                                        stop_after=3))  # fmt: skip


def test_no_cash_rate_declared_is_not_a_data_gap():
    w = flat_world()
    res = run_backtest(constant_sheet(w), w.catalog())
    c = codes(res.disclosures)
    assert "no_cash_rate" in c and "cash_rate_missing" not in c and res.counters["no_cash_rate_days"] > 0
    for d in DAYS[20:]:  # no rate known for the first sessions
        w.rate(d, 5.0)
    gap = run_backtest(constant_sheet(w, cash={"rate": {"source": "mkt", "series_id": "rate"}}), w.catalog())
    c = codes(gap.disclosures)
    assert "cash_rate_missing" in c and "no_cash_rate" not in c and gap.counters["cash_rate_missing_days"] > 0


RATE = {"source": "mkt", "series_id": "rate", "entity": "cash"}
LONG_DAYS = TradingCalendar("XNYS").sessions_in_range(date(2024, 1, 2), date(2024, 12, 31))


def _rate_run(dates, days=LONG_DAYS, known=None, **rate):
    """An all-cash book earning the rate dated ``dates``, 5 % a year."""
    w = flat_world(("A",), days=days)
    for d in dates:
        w.rate(d, 5.0, known=known(d) if known else None)
    flat = {"model": {"name": "constant", "version": "1", "params": {"value": 0.0}}}
    s = constant_sheet(w, cash={"rate": {**RATE, **rate}}, signal=flat)
    return run_backtest(s, w.catalog())


def _message(res, code):
    return next(x.message for x in res.disclosures if x.code == code)


def test_a_stopped_cash_rate_is_not_carried_for_ever():
    """The rate stops on 28 March: it is used until it is ``max_age_days`` old, then cash earns nothing and the
    result says when the series stopped."""
    stop = date(2024, 3, 28)
    res = _rate_run([d for d in LONG_DAYS if d <= stop], max_age_days=30)
    eq = res.equity.set_index("session")["cash_return"]
    last_used = max(d for d in LONG_DAYS if (d - stop).days <= 30)
    first_without = next(d for d in LONG_DAYS if d > last_used)
    assert eq[last_used] > 0 and (eq[[d for d in eq.index if d > last_used]] == 0).all()
    assert res.counters["cash_rate_missing_days"] == (LONG_DAYS[-1] - last_used).days
    said = _message(res, "cash_rate_missing")
    assert "2024-03-28" in said and first_without.isoformat() in said and "max_age_days (30)" in said


def test_the_rate_age_limit_is_inclusive_and_the_series_can_resume():
    d0, back = LONG_DAYS[0], date(2024, 6, 3)
    res = _rate_run([d0, back], max_age_days=(LONG_DAYS[10] - d0).days)
    eq = res.equity.set_index("session")["cash_return"]
    assert eq[LONG_DAYS[10]] > 0 and eq[LONG_DAYS[11]] == 0
    assert eq[back] > 0
    said = _message(res, "cash_rate_missing")
    assert d0.isoformat() in said and back.isoformat() in said  # both stops: June's value ends too


@pytest.mark.parametrize("months, lag", [(1, 45), (3, 36)])
def test_the_default_age_lets_a_monthly_and_a_quarterly_rate_through(months, lag):
    """A value dated the first day of its month or quarter and published ``lag`` days after its end."""
    days = TradingCalendar("XNYS").sessions_in_range(date(2024, 1, 2), date(2025, 6, 30))
    dates = [date(y, m, 1) for y in (2023, 2024, 2025) for m in range(1, 13, months)]

    def published(d):
        m = d.month + months
        return close_at(date(d.year + (m > 12), (m - 1) % 12 + 1, 1) + timedelta(days=lag))

    res = _rate_run(dates, days=days, known=published)
    assert "cash_rate_missing" not in codes(res.disclosures)
    assert not res.counters.get("cash_rate_missing_days")


def test_a_prepared_rerun_says_when_the_rate_stopped():
    w = flat_world(("A",), days=LONG_DAYS)
    w.rate(LONG_DAYS[0], 5.0)
    s = constant_sheet(w, cash={"rate": {**RATE, "max_age_days": 30}})
    full = run_backtest(s, w.catalog())
    again = run_backtest(s, w.catalog(), options=RunOptions(prepared=full.prepared))
    assert _message(again, "cash_rate_missing") == _message(full, "cash_rate_missing")
    assert again.equity.equals(full.equity) and LONG_DAYS[0].isoformat() in _message(
        full, "cash_rate_missing"
    )


def test_inverse_vol_counts_the_names_with_too_few_returns():
    """B lists ten sessions before the end: every decision that picks it before 20 returns gives it no position."""
    w = World(("A", "B"), start=LONG_DAYS[0], end=LONG_DAYS[59])
    for i, d in enumerate(LONG_DAYS[:60]):
        w.price("A", d, 100.0 * (1.01 if i % 2 else 1.0))
        if i >= 30:
            w.price("B", d, 100.0 * (1.0001 if i % 2 else 1.0))
    s = constant_sheet(w, portfolio={"top_k": {"k": 2}, "weighting": "inverse_vol", "vol_lookback": 40},
                       schedule={"daily": True})  # fmt: skip
    res = run_backtest(s, w.catalog())
    held = {d["session"] for i, d in enumerate(res.decision_lines) if "B" in res.targets[i].weights}
    assert min(held) == LONG_DAYS[50].isoformat()  # its 21st print, the 20th return
    # A is itself short of 20 returns at the first 20 decisions, B at the 20 from its listing
    assert res.counters["vol_short_history"] == 40
    d = next(x for x in res.disclosures if x.code == "vol_short_history")
    assert d.count == 40 and "vol_min_returns" in d.message and "A, B" in d.message


def test_a_model_that_needs_labels_is_refused_before_the_run(tmp_path):
    from quant_lab.backtest.models import base
    from quant_lab.backtest.models.builtin import Constant

    class Needy(Constant):
        info = dataclasses.replace(Constant.info, name="needs-labels-test", needs_labels=True)

    base.model(Needy)
    try:
        w = flat_world()
        s = constant_sheet(w, signal={"model": {"name": "needs-labels-test", "version": "1", "params": {}}})
        with pytest.raises(QuantLabError, match=r"^\[labels_unavailable\]"):
            run_backtest(s, w.catalog(), options=RunOptions(ledger=tmp_path / "ledger"))
        assert not list((tmp_path / "ledger").rglob("*.json*"))  # no trial recorded
        v = validate_sheet(s, catalog=w.catalog())
        got = next(p for p in v.errors if p.code == "labels_unavailable")
        assert got.path == "signal.model.name" and got.fix
    finally:
        del base._REGISTRY["needs-labels-test"]


def test_attribution_lands_on_its_own_session_row():
    """An entry attributed to a middle session shows from that session's row on, not the row after."""
    from datetime import UTC, datetime

    from quant_lab.backtest.engine import _equity_frame

    class _L:
        def __init__(self):
            self.booking_curve = [(datetime(2024, 1, 2 + i, 21, tzinfo=UTC), 100.0) for i in range(4)]
            self.attribution = {DAYS[1]: 5.0}

    df = _equity_frame(_L(), [(d, 0.0, 0.0) for d in DAYS[:4]], [0.0] * 4, 100.0)
    assert df["attribution"].tolist() == [100.0, 105.0, 105.0, 105.0]


@model
class _LongShort:
    info = ModelInfo("test_long_short", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return "s"

    def predict(self, ctx):
        return Prediction({e: (-1.0 if e == "A" else 1.0) for e in ctx.universe})


def test_a_large_long_short_book_through_zero_equity_runs():
    """1e9 long-short, the short A jumps so that equity at a close is within float noise of zero: the
    per-close identity scales on the gross book and does not refuse a valid run."""
    names = ("A", "B", "C", "D", "E", "F")
    w = World(names, start=DAYS[0], end=DAYS[-1])
    rng = np.random.default_rng(1)
    p = dict.fromkeys(names, 100.0)
    for d in DAYS:
        for e in names:
            p[e] *= float(np.exp(rng.normal(0, 0.01)))
            if e == "A" and d == date(2024, 1, 24):
                p[e] *= 2.9580156801048942
            w.price(e, d, p[e])
    s = w.sheet(signal={"model": {"name": "test_long_short", "version": "1", "params": {}}},
                portfolio={"quantile": {"n": 2, "long": "top", "short": "bottom"}},
                cash={"initial_equity": 1e9, "short_borrow_bp": 0.0, "financing_spread_bp": 0.0},
                schedule={"weekly": "tue"}, evaluation={"lookahead_check": "off"})  # fmt: skip
    res = run_backtest(s, w.catalog())
    eq = float(res.equity.loc[res.equity.session == date(2024, 1, 24), "booking"].iloc[0])
    assert abs(eq) < 1e-3


def test_a_return_on_no_equity_is_nan_not_infinite():
    """An attribution return off an equity of exactly zero is undefined: NaN (left out of the statistic and the
    ledger's moments), never an infinite value that refuses the run."""
    from quant_lab.backtest.engine import _attribution_returns

    r = _attribution_returns(np.array([110.0, 0.0, 5.0, -2.0, 3.0]), 100.0)
    assert r[0] == pytest.approx(0.10)
    assert r[1] == pytest.approx(-1.0)  # down to zero: a total loss, a valid return
    assert np.isnan(r[2])  # off 0
    assert r[3] == pytest.approx(-1.4)  # off a positive equity into a negative one: a loss beyond the equity
    assert r[4] == pytest.approx(3.0 / -2.0 - 1.0)  # off a negative equity: the formula (an open question)
    assert not np.isinf(r).any()


def _blas_counts() -> list[int]:
    from threadpoolctl import threadpool_info

    return [i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"]


@pytest.mark.skipif(not _blas_counts(), reason="no BLAS that threadpoolctl can see")
def test_one_blas_thread_holds_across_threads():
    """The limit holds whichever thread enters the block, a block entered on one thread and left on another gives
    the earlier limit back, and OpenMP is left alone (only BLAS is limited)."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from quant_lab.backtest.engine import one_blas_thread

    before = _blas_counts()

    def job(hold: float) -> list[int]:
        with one_blas_thread():
            seen = _blas_counts()
            time.sleep(hold)
            return seen

    with ThreadPoolExecutor(2) as ex:
        assert ex.submit(job, 0).result() == [1] * len(before)
        assert _blas_counts() == before
        with one_blas_thread():  # the main thread, after a pool thread used the helper
            assert _blas_counts() == [1] * len(before)
        assert _blas_counts() == before
        f1 = ex.submit(job, 0.2)
        time.sleep(0.05)
        f2 = ex.submit(job, 0.5)  # entered while f1 holds it, left after f1 left
        assert f1.result() == [1] * len(before) and f2.result() == [1] * len(before)
    assert _blas_counts() == before
    assert threading.active_count() >= 1


def test_one_blas_thread_gives_the_limit_back_after_an_error():
    from quant_lab.backtest.engine import one_blas_thread

    before = _blas_counts()
    with pytest.raises(RuntimeError), one_blas_thread():
        raise RuntimeError("x")
    assert _blas_counts() == before


# --- bankruptcy and the ruin flag ---------------------------------------------------------------------------


def test_engine_floors():
    from backtest_world import levered_crash_world

    r = levered_crash_world().run()
    assert r.bankruptcy.row == 30 and r.bankruptcy.mode == "stop" and r.bankruptcy.raw_final_attribution < 0
    assert r.bankruptcy.session == r.equity["session"].iloc[30]
    assert (r.equity["attribution"].iloc[30:] == 0).all() and r.equity["attribution_return"].iloc[30] == -1.0
    assert (r.equity["attribution_return"].iloc[31:] == 0).all()
    assert (r.equity["booking"].iloc[30:] < 0).all()  # the booking curve keeps its booked values
    d = {x.code: x for x in r.disclosures}["bankrupt"]
    assert r.equity["session"].iloc[30].isoformat() in d.message and r.ruin is None


def test_continue_keeps_the_values():
    from backtest_world import levered_crash_world

    r = levered_crash_world(on_bankrupt="continue").run()
    assert r.equity["attribution"].iloc[30] < 0 and r.bankruptcy.mode == "continue"
    assert "bankrupt" in codes(r.disclosures)
    stop = levered_crash_world().run()
    pd_equal = r.equity.drop(columns=["attribution", "attribution_return"]).equals(
        stop.equity.drop(columns=["attribution", "attribution_return"])
    )
    assert pd_equal and r.equity.iloc[:30].equals(stop.equity.iloc[:30])


def test_no_crash_no_bankruptcy():
    from backtest_world import levered_crash_world

    r = levered_crash_world(crash_row=None).run()
    assert r.bankruptcy is None and r.ruin is None
    assert not {"bankrupt", "ruin_level_reached"} & set(codes(r.disclosures))


def test_gross_returns_zero_after_bankruptcy():
    from backtest_world import levered_crash_world
    from quant_lab.backtest.nulls import gross_returns

    g = gross_returns(levered_crash_world().run())
    assert (g[31:] == 0).all() and np.isfinite(g).all()


def test_replay_floors_like_the_run():  # an identity replay through the prepared run: the same floored frame
    import pandas as pd

    from backtest_world import levered_crash_world

    r = levered_crash_world().run()
    again = run_backtest(r.result_inputs["sheet"], r.result_inputs["catalog"], options=RunOptions(
        replay=r.predictions, prepared=r.prepared, ledger=False, lookahead=False, statistic=False))  # fmt: skip
    pd.testing.assert_frame_equal(again.equity, r.equity)
    assert again.bankruptcy == r.bankruptcy


def test_ruin_flag_alone():
    from backtest_world import levered_crash_world

    r = levered_crash_world(gross=1.0, crash=-0.95, ruin_level=0.9).run()
    assert r.ruin is not None and r.bankruptcy is None and r.ruin.row == 30 and r.ruin.level == 0.9
    assert r.ruin.drawdown < -0.9 and "ruin_level_reached" in codes(r.disclosures)
    assert levered_crash_world(gross=1.0, crash=-0.95).run().ruin is None  # off by default


def test_members_never_priced_are_disclosed():
    """C is a member at every decision and never prints: the run says so with its count and share."""
    w = flat_world()
    for e in ("A", "B", "C"):
        w.member(e, date(2024, 1, 2), 1.0, known=close_at(date(2023, 12, 29)))
    s = constant_sheet(w, universe={"members": {"source": "mkt", "series_id": "members"}})
    res = run_backtest(s, w.catalog())
    d = {x.code: x for x in res.disclosures}["never_priced"]
    n = len(res.decision_lines)
    assert d.count == n == res.counters["never_priced"]
    assert "1 name(s)" in d.message and "33.3 %" in d.message and "C" in d.message


def test_no_never_priced_disclosure_when_every_member_prints():
    w = flat_world()
    for e in ("A", "B"):
        w.member(e, date(2024, 1, 2), 1.0, known=close_at(date(2023, 12, 29)))
    res = run_backtest(
        constant_sheet(w, universe={"members": {"source": "mkt", "series_id": "members"}}), w.catalog()
    )
    assert "never_priced" not in {x.code for x in res.disclosures}


def test_never_priced_counts_a_late_print_but_does_not_name_it():
    w = flat_world()
    for d in DAYS[30:]:
        w.price("C", d, 100.0)
    for e in ("A", "B", "C"):
        w.member(e, date(2024, 1, 2), 1.0, known=close_at(date(2023, 12, 29)))
    res = run_backtest(
        constant_sheet(w, universe={"members": {"source": "mkt", "series_id": "members"}}), w.catalog()
    )
    d = {x.code: x for x in res.disclosures}["never_priced"]
    assert 0 < d.count < len(res.decision_lines) and "0 name(s) never priced over the run" in d.message
    assert "(" not in d.message.split("over the run")[-1]


def test_never_priced_lists_the_first_names_only():
    from quant_lab.backtest.engine import NEVER_PRICED_SHOWN

    w = flat_world()
    ghosts = [f"Z{i}" for i in range(NEVER_PRICED_SHOWN + 2)]
    for e in ("A", "B", *ghosts):
        w.member(e, date(2024, 1, 2), 1.0, known=close_at(date(2023, 12, 29)))
    res = run_backtest(
        constant_sheet(w, universe={"members": {"source": "mkt", "series_id": "members"}}), w.catalog()
    )
    msg = {x.code: x for x in res.disclosures}["never_priced"].message
    assert f"{len(ghosts)} name(s) never priced" in msg and ", ...)" in msg
    assert all(g in msg for g in ghosts[:NEVER_PRICED_SHOWN]) and ghosts[-1] not in msg


# --- decisions at each calendar's close -------------------------------------------------------------------


def world_on(cal: str, start=date(2019, 1, 2), end=date(2019, 12, 31)) -> World:
    """Two names priced on every session of ``cal``, each close known and observed at that session's close,
    drifting apart so that every decision rebalances."""
    c = TradingCalendar(cal)
    days = c.sessions_in_range(start, end)
    w = World(("A", "B"), start=days[0], end=days[-1])
    for e, g in (("A", 1.002), ("B", 0.999)):
        p = 100.0
        for i, d in enumerate(days):
            p *= g if i else 1.0
            k = c.close_utc(d)
            w.price(e, d, p, known=k, observed=k)
    return w


def calendar_sheet(w: World, cal: str, **schedule):
    return constant_sheet(w, schedule={"calendar": cal, **schedule})


CALENDARS = ["XNYS", "XLON", "XPAR", "XETR", "XAMS", "XSWX", "BVMF", "XTKS", "XHKG", "XASX", "XSHG", "XKRX",
             "XNZE", "24/7"]  # fmt: skip


@pytest.mark.slow
@pytest.mark.parametrize("cal", CALENDARS)
def test_defaults_fill_daily_on_every_calendar(
    cal,
):  # at 16:00 the orders off XNYS never reached their session
    w = world_on(cal)
    res = run_backtest(calendar_sheet(w, cal, daily=True), w.catalog(), options=RunOptions(ledger=False))
    sessions = TradingCalendar(cal).sessions_in_range(date(2019, 1, 2), date(2019, 12, 31))
    assert list(res.equity["session"]) == sessions  # one equity row per session, half-days included
    placed = sum(dl["orders"] for dl in res.decision_lines)
    trades = sum(len(i.trades) for i in res.intervals)
    unfilled = sum(1 for i in res.intervals for c in i.cancelled if c[1] == "unfilled")
    assert len(res.decision_lines) > 240 and placed > 240
    assert unfilled == 0 and trades == placed - sum(
        1 for c in res.intervals[-1].cancelled if c[1] == "end_of_run"
    )


def test_weekly_xlon_now_sees_the_decision_days_close():
    w = world_on("XLON", end=date(2019, 3, 29))
    res = run_backtest(calendar_sheet(w, "XLON", weekly="tue"), w.catalog(), options=RunOptions(ledger=False))
    lines = res.decision_lines
    assert len(lines) >= 12
    assert all(dl["mark_known_at"].date() == date.fromisoformat(dl["session"]) for dl in lines)
    old = run_backtest(
        calendar_sheet(w, "XLON", weekly="tue", time="16:00"), w.catalog(), options=RunOptions(ledger=False)
    )
    assert old.decision_lines[0]["mark_known_at"] is None  # 16:00 is before the first close (16:30)
    assert all(
        dl["mark_known_at"].date() < date.fromisoformat(dl["session"]) for dl in old.decision_lines[1:]
    )


def test_xnze_half_days_close_the_previous_utc_day():  # 12:45 NZDT on 24 and 31 December is 23:45 UTC the day before
    cal = TradingCalendar("XNZE")
    for d in (date(2019, 12, 24), date(2019, 12, 31)):
        assert cal.close_utc(d).date() == d - timedelta(days=1)
    w = world_on("XNZE", start=date(2019, 12, 2), end=date(2019, 12, 31))
    res = run_backtest(calendar_sheet(w, "XNZE", daily=True), w.catalog(), options=RunOptions(ledger=False))
    assert list(res.equity["session"]) == cal.sessions_in_range(date(2019, 12, 2), date(2019, 12, 31))


def _stamped_world(stamp, start=date(2019, 1, 2), end=date(2019, 12, 31)) -> World:
    """``world_on("XNYS")`` with each close known at ``stamp(session)`` instead of the close."""
    days = CAL.sessions_in_range(start, end)
    w = World(("A", "B"), start=days[0], end=days[-1])
    for e, g in (("A", 1.002), ("B", 0.999)):
        p = 100.0
        for i, d in enumerate(days):
            p *= g if i else 1.0
            k = stamp(d)
            w.price(e, d, p, known=k, observed=min(k, CAL.close_utc(d)))
    return w


def _unfilled_decisions(res) -> list[date]:
    """The sessions of the decisions that cancelled an order unfilled (one per decision, whatever the names)."""
    session = {dl["t_d"]: date.fromisoformat(dl["session"]) for dl in res.decision_lines}
    return sorted({session[c[2]] for i in res.intervals for c in i.cancelled if c[1] == "unfilled"})


# Closes published after the decision instant: under unfilled: cancel every such order is cancelled unfilled at the
# next decision; at the default (carry_closed) the same orders are carried and fill.
def test_closes_known_a_minute_late_leave_daily_orders_unfilled():
    w = _stamped_world(lambda d: CAL.close_utc(d) + timedelta(minutes=1))
    res = run_backtest(
        constant_sheet(w, schedule={"daily": True}, execution={"unfilled": "cancel"}),
        w.catalog(),
        options=RunOptions(ledger=False),
    )
    n = len(res.decision_lines)
    # the first decision sees no price yet (no order); every later order is replaced unfilled at the next decision
    assert n == 252 and len(_unfilled_decisions(res)) == n - 2
    assert sum(len(i.trades) for i in res.intervals) == 0
    carried = run_backtest(
        constant_sheet(w, schedule={"daily": True}), w.catalog(), options=RunOptions(ledger=False)
    )
    assert _unfilled_decisions(carried) == [] and carried.counters["orders_carried"] == 2 * (n - 2)
    assert sum(len(i.trades) for i in carried.intervals) > 0


def test_closes_stamped_21_utc_go_unfilled_in_summer_time_and_on_early_closes():
    from datetime import UTC, datetime, time

    w = _stamped_world(lambda d: datetime.combine(d, time(21, 0), UTC))
    res = run_backtest(
        constant_sheet(w, schedule={"daily": True}, execution={"unfilled": "cancel"}),
        w.catalog(),
        options=RunOptions(ledger=False),
    )
    sessions = [date.fromisoformat(dl["session"]) for dl in res.decision_lines]
    late = [s for s in sessions[1:] if datetime.combine(s, time(21, 0), UTC) > CAL.close_utc(s)]
    assert date(2019, 3, 11) in late and date(2019, 11, 1) in late and date(2019, 11, 4) not in late
    assert date(2019, 12, 24) in late and date(2019, 12, 31) not in late  # early close 13:00 New York
    assert _unfilled_decisions(res) == late and len(late) == 168
    carried = run_backtest(
        constant_sheet(w, schedule={"daily": True}), w.catalog(), options=RunOptions(ledger=False)
    )
    assert _unfilled_decisions(carried) == [] and carried.counters["orders_carried"] > 0


def _members_world() -> World:
    w = flat_world(growth={"A": 1.002, "B": 0.999})
    for e in ("A", "B"):
        w.member(e, DAYS[0])
    return w


def test_prepared_of_an_ex_post_run_is_refused_for_the_honest_catalog():
    """The roles of the tables enter the data fingerprint: a run prepared on a catalog that reads ``members`` as
    system knowledge is not the honest catalog's run."""
    w = _members_world()
    s = constant_sheet(w)
    ex = run_backtest(
        s, w.catalog(system_knowledge={"members": "ex post"}), options=RunOptions(lookahead=False)
    )
    honest = run_backtest(s, w.catalog(), options=RunOptions(lookahead=False))
    assert ex.data_fingerprint != honest.data_fingerprint
    with pytest.raises(QuantLabError, match=r"^\[prepared_mismatch\]"):
        run_backtest(s, w.catalog(), options=RunOptions(lookahead=False, prepared=ex.prepared))


def test_a_changed_disk_refuses_the_run(tmp_path):
    w = flat_world()
    cat = w.file_catalog(tmp_path)
    s = constant_sheet(w)
    assert run_backtest(s, cat, options=RunOptions(lookahead=False)).data_fingerprint
    p = tmp_path / "series.csv"
    p.write_text(p.read_text(encoding="utf-8") + "close,A,2024-04-01,2024-04-01T20:00:00+00:00,"
                 "2024-04-01T20:00:00+00:00,published,test,100.0\n", encoding="utf-8")  # fmt: skip
    with pytest.raises(QuantLabError, match=r"^\[source_changed\].*series\.csv"):
        run_backtest(s, cat, options=RunOptions(lookahead=False))


SAT = date(2024, 3, 16)
MON = date(2024, 3, 18)


def _split_world(day: date) -> World:
    """A, priced every session, splits 2:1 with ex-date ``day`` (its close halves from Monday 18 March)."""
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    for i, d in enumerate(DAYS):
        w.price("A", d, (100.0 + i) / (2.0 if d >= MON else 1.0))
        w.price("B", d, 100.0)
    return w.split("A", day, 2.0, known=close_at(DAYS[0]))


@pytest.mark.parametrize("mode", ["refuse", "drop"])
def test_a_saturday_split_moves_to_monday(mode):
    kinds = {"stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "splits": "splits",
                       "non_session_rows": mode}}  # fmt: skip
    a = run_backtest(constant_sheet(_split_world(SAT), kinds=kinds), _split_world(SAT).catalog())
    b = run_backtest(constant_sheet(_split_world(MON), kinds=kinds), _split_world(MON).catalog())
    np.testing.assert_array_equal(a.equity["attribution"].to_numpy(), b.equity["attribution"].to_numpy())
    assert a.equity["attribution"].iloc[-1] > 0.99 * a.equity["attribution"].iloc[0]  # no -50 % on the split
    moved = {x.code: x for x in a.disclosures}["actions_moved_to_session"]
    assert moved.count == 1 and "actions_moved_to_session" not in codes(b.disclosures)


def test_a_close_typed_ten_months_later_refuses_the_run():
    w = flat_world()
    w.price("A", date(2024, 12, 2), 101.0, known=close_at(date(2024, 2, 12)))
    with pytest.raises(QuantLabError, match=r"^\[dated_after_known\].*A 2024-12-02"):
        run_backtest(constant_sheet(w), w.catalog())


def _dividend_world(day: date) -> World:
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    for i, d in enumerate(DAYS):
        w.price("A", d, 100.0 + i - (1.0 if d >= MON else 0.0))
        w.price("B", d, 100.0)
    return w.dividend("A", day, 1.0, known=close_at(DAYS[0]))


def test_a_saturday_dividend_moves_to_monday_through_the_engine():
    kinds = {
        "stock": {
            "kind": "price",
            "source": "mkt",
            "currency": "USD",
            "close": "close",
            "dividends": "dividends",
        }
    }
    a = run_backtest(constant_sheet(_dividend_world(SAT), kinds=kinds), _dividend_world(SAT).catalog())
    b = run_backtest(constant_sheet(_dividend_world(MON), kinds=kinds), _dividend_world(MON).catalog())
    np.testing.assert_array_equal(a.equity["attribution"].to_numpy(), b.equity["attribution"].to_numpy())
    assert {x.code: x.count for x in a.disclosures}["actions_moved_to_session"] == 1


# --- costs and cash-rate disclosures of the run -----------------------------------------------------------------


def _priced_world(entities, start=date(2024, 1, 2), end=date(2024, 6, 28)) -> World:
    cal = TradingCalendar("XNYS")
    w = World(tuple(entities), start=start, end=end)
    for i, d in enumerate(cal.sessions_in_range(start, end)):
        for k, e in enumerate(entities):
            w.price(e, d, 100.0 * (1.0 + 0.001 * (k + 1)) ** i)
    return w


def _constant_sheet(w: World, **over):
    d = {
        "signal": {"model": {"name": "constant", "version": "1", "params": {}}},
        "portfolio": {"score": {}, "long_only": True},
        "schedule": {"weekly": "tue"},
        "evaluation": {"lookahead_check": "off"},
    }
    d.update(over)
    return w.sheet(**d)


def test_traded_without_cost_disclosed():
    w = _priced_world(("A", "SPY"))
    kinds = {
        "stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "cost_bp": 5.0,
                  "entities": ["A"]},
        "etf": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "entities": ["SPY"]},
    }  # fmt: skip
    res = run_backtest(_constant_sheet(w, kinds=kinds), w.catalog(), options=RunOptions(ledger=False))
    d = {x.code: x for x in res.disclosures}
    assert (
        "no_costs" not in d
        and "etf" in d["traded_without_cost"].message
        and "stock" not in d["traded_without_cost"].message
    )
    assert d["traded_without_cost"].count > 0  # the class's trades
    costed = {**kinds, "etf": {**kinds["etf"], "cost_bp": 0.0}}  # an explicit zero is declared
    res = run_backtest(_constant_sheet(w, kinds=costed), w.catalog(), options=RunOptions(ledger=False))
    assert "traded_without_cost" not in {x.code for x in res.disclosures}


def test_a_decimal_rate_above_one_is_disclosed_and_warned_by_the_run():
    w = _priced_world(("A", "B"))
    w.rate(date(2024, 1, 2), 1.5)
    rate = {"source": "mkt", "series_id": "rate", "entity": "cash", "units": "decimal"}
    res = run_backtest(_constant_sheet(w, cash={"rate": rate}), w.catalog(), options=RunOptions(ledger=False))
    codes = {x.code for x in res.disclosures}
    assert {"decimal_rate_above_one", "cash_rate_high"} <= codes
    assert "decimal_rate_above_one" in [x.code for x in res.result.warnings]
    pct = {**rate, "units": "percent"}  # 1.5 % a year: neither
    res = run_backtest(_constant_sheet(w, cash={"rate": pct}), w.catalog(), options=RunOptions(ledger=False))
    assert not {"decimal_rate_above_one", "cash_rate_high"} & {x.code for x in res.disclosures}


# --- a fill re-priced when its print is corrected ------------------------------------------------------------


def _repriced(res):
    return [x for rec in res.intervals for x in rec.repriced]


def _units_after(res, w, e="A"):
    """The units held at the end: the last interval's value over the true synthetic level (1 at the first
    mark, the true price ratio since: no actions)."""
    end = res.intervals[-1].positions[e]["end"]
    days = sorted(w.true)
    return end / (w.true[days[-1]] / w.true[days[0]])


@pytest.mark.parametrize("when", ["same_evening", "after_next_print"])
def test_no_phantom_pnl_and_per_session_attribution(when):
    """Half the equity bought at a print ten times too low: 7beb545 booked +45 % of equity when the correction
    came after the next print (and left the fill at the bad price the same evening). Re-priced at constant
    units, every session's attribution is the truth's."""
    bad_w, truth_w = badprint_world(when), badprint_world(None)
    bad, truth = bad_w.run(), truth_w.run()
    np.testing.assert_allclose(bad.equity["attribution"], truth.equity["attribution"], rtol=1e-12)
    np.testing.assert_allclose(bad.equity["attribution_return"], truth.equity["attribution_return"], rtol=1e-10,
                               atol=1e-14)  # fmt: skip
    np.testing.assert_allclose(bad.equity["booking"].iloc[-1], truth.equity["booking"].iloc[-1], rtol=1e-12)
    assert bad.counters["fills_repriced"] == 1 and "fills_on_corrected_prices" not in bad.counters
    assert "fills_repriced" in codes(bad.disclosures) and "fills_repriced" not in codes(truth.disclosures)
    assert truth.counters.get("fills_repriced", 0) == 0


@pytest.mark.parametrize("when", ["same_evening", "after_next_print"])
def test_held_name_through_a_corrected_print(when):
    """A name held into the bad session and not traded there: the attribution of the value held through it is
    the truth's on every session (after the next print, the move goes back from the next session to the bad
    one: no false minus and plus day)."""
    kw = {"held_before": True, "trade": False}
    bad, truth = badprint_world(when, **kw).run(), badprint_world(None, **kw).run()
    np.testing.assert_allclose(bad.equity["attribution"], truth.equity["attribution"], rtol=1e-12)
    np.testing.assert_allclose(bad.equity["attribution_return"], truth.equity["attribution_return"], rtol=1e-10,
                               atol=1e-14)  # fmt: skip
    assert bad.counters.get("fills_repriced", 0) == 0 and not _repriced(bad)


@pytest.mark.parametrize("when", ["same_evening", "after_next_print"])
def test_units_stay_the_ordered_units(when):
    w = badprint_world(when)
    r = w.run()
    ordered = sum(t.units for rec in r.intervals for t in rec.trades)
    assert _units_after(r, w) == pytest.approx(ordered, rel=1e-12)


@pytest.mark.parametrize("when", ["same_evening", "after_next_print"])
def test_cost_difference_is_in_repricing_at_the_fill_session(when):
    bad, truth = badprint_world(when).run(), badprint_world(None).run()
    leg = sum(rec.cash_legs["costs"] for rec in bad.intervals)
    truth_leg = sum(rec.cash_legs["costs"] for rec in truth.intervals)
    (rec,) = _repriced(bad)
    assert rec.session == date(2024, 1, 3) and rec.entity == "A"
    assert leg == pytest.approx(truth_leg / 10, rel=1e-12)
    assert leg - rec.d_cost == pytest.approx(truth_leg, rel=1e-12)
    rep = sum(r.cash_legs["repricing"] for r in bad.intervals)
    assert rep == pytest.approx(-(rec.d_value + rec.d_cost), rel=1e-12)
    assert rec.d_value == pytest.approx(9 * bad.intervals[0].trades[0].value, rel=1e-12)


@pytest.mark.parametrize("when", ["same_evening", "after_next_print"])
def test_two_corrections_compound(when):
    bad = badprint_world(when, fixes=(2.0, 5.0)).run()
    truth = badprint_world(None).run()
    np.testing.assert_allclose(bad.equity["attribution"], truth.equity["attribution"], rtol=1e-12)
    a, b = _repriced(bad)
    tau = bad.intervals[0].trades[0].value
    assert a.d_value == pytest.approx(tau, rel=1e-12) and b.d_value == pytest.approx(2 * tau * 4, rel=1e-12)
    assert bad.counters["fills_repriced"] == 2


@pytest.mark.parametrize("when", ["same_evening", "after_next_print"])
def test_return_class_is_not_repriced(when):
    r = badprint_world(when, kind="return").run()
    assert r.counters.get("fills_repriced", 0) == 0 and not _repriced(r)
    assert sum(rec.cash_legs["repricing"] for rec in r.intervals) == 0.0


BOTH = ["same_evening", "after_next_print"]


def _same_attribution(bad, truth):
    np.testing.assert_allclose(bad.equity["attribution"], truth.equity["attribution"], rtol=1e-12)
    np.testing.assert_allclose(bad.equity["attribution_return"], truth.equity["attribution_return"], rtol=1e-10,
                               atol=1e-14)  # fmt: skip


@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("when", BOTH)
def test_a_dividend_ex_on_the_corrected_session(when, held):
    """A 2 % dividend ex on the bad session: the correction moves the session's growth by ``R_new / R_old``, not
    by the price ratio (7beb545 and the price ratio gave 1.1988 against 1.1140 for the held name)."""
    kw = {"dividend": 0.02, "held_before": held, "trade": not held}
    bad, truth = badprint_world(when, **kw).run(), badprint_world(None, **kw).run()
    _same_attribution(bad, truth)
    assert bad.counters.get("fills_repriced", 0) == (0 if held else 1)


@pytest.mark.parametrize("resume", [None, date(2024, 1, 16)])
def test_a_fill_at_the_last_print_of_a_delisted_name_is_repriced(resume):
    """Bought at a print ten times too low, then no print: delisted at the close of January 8 at the uncorrected
    exit value; the correction comes on January 9, while delisted (prices resume on January 16 or never). The
    exit is scaled and the fill re-priced: every session's attribution is the truth's (7beb545: 1.3029 against
    0.8480 for a print ten times too low)."""
    kw = {"stop_after_bad": True, "resume_on": resume, "known": close_at(date(2024, 1, 9))}
    bad, truth = badprint_world("late", **kw).run(), badprint_world(None, **kw).run()
    assert bad.counters["delistings"] == truth.counters["delistings"] == 1
    _same_attribution(bad, truth)
    assert bad.counters["fills_repriced"] == 1
    from quant_lab.backtest.nulls import gross_returns

    np.testing.assert_allclose(gross_returns(bad), gross_returns(truth), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("fixes", [(10.0,), (0.1,)])
@pytest.mark.parametrize("when", BOTH)
def test_a_cash_rate_and_a_print_too_high(when, fixes):
    """With a cash rate (and a print ten times too high: negative cash, financed at the spread), the only gap to
    the truth is the interest and financing on the phantom cash between the fill and the correction, which is not
    back-accrued: none the same evening, one session's after the next print."""
    bad, truth = badprint_world(when, rate=5.0, fixes=fixes).run(), badprint_world(None, rate=5.0).run()

    def legs(r):
        return sum(rec.cash_legs["interest"] + rec.cash_legs["financing"] for rec in r.intervals)

    gap = bad.equity["attribution"].iloc[-1] - truth.equity["attribution"].iloc[-1]
    assert gap == pytest.approx(legs(bad) - legs(truth), rel=1e-9, abs=1e-15)
    if when == "same_evening":
        assert gap == pytest.approx(0.0, abs=1e-15)
    else:  # one day of 5 % (+ 50 bp on negative cash) on the phantom cash
        assert 0.0 < abs(gap) < 1e-3  # 7 bp for the print ten times too high (financed at 5.5 %)
    assert "repricing_large" in codes(bad.disclosures)


def test_a_small_repricing_is_not_large():
    bad = badprint_world("after_next_print", fixes=(1.001,)).run()
    assert bad.counters["fills_repriced"] == 1 and "repricing_large" not in codes(bad.disclosures)


def test_a_decision_between_the_fill_and_the_correction_sees_the_equity_known_then():
    """Weekly decisions; the bad fill's print is corrected after the January 9 decision: that decision sizes on
    the equity booked then (the phantom gain, point in time), and the run still checks its identity."""
    w = badprint_world("late", known=close_at(date(2024, 1, 10)), schedule={"weekly": "tue"})
    bad, truth = w.run(), badprint_world(None, schedule={"weekly": "tue"}).run()
    t1 = bad.decision_lines[1]["t_d"]
    at_t1 = [e for at, e in bad.booking_curve if at <= t1][-1]  # the last close booked before the decision
    assert bad.decision_lines[1]["equity"] == pytest.approx(at_t1, rel=1e-12)
    assert (
        bad.decision_lines[1]["equity"] > truth.decision_lines[1]["equity"] * 1.3
    )  # the phantom gain, known then
    assert bad.counters["fills_repriced"] == 1


def test_a_benchmark_repricing_reaches_the_strategy_result():
    from quant_lab.backtest import benchmark_run

    w = badprint_world("same_evening")
    s = w.strategy_sheet(hypothesis={"quantity": "alpha", "benchmark": {"instrument": "stock", "entity": "A"},
                                     "direction": "greater"})  # fmt: skip
    b = benchmark_run(s, w.catalog())
    assert "benchmark_fills_repriced" in codes(b.disclosures)
    r = run_backtest(s, w.catalog(), options=RunOptions(ledger=False))
    assert "benchmark_fills_repriced" in codes(r.disclosures)


@pytest.mark.parametrize("when", BOTH)
def test_booked_and_next_period_returns_read_the_correction(when):
    """The registered statistic's returns: 7beb545 gave [0.01, -0.899, 9.1, 0.01, ...] after the next print."""
    from quant_lab.backtest.inference import booked_entity_returns, next_period_returns

    for kw in ({}, {"held_before": True, "trade": False}, {"dividend": 0.02}):
        bad, truth = badprint_world(when, **kw).run(), badprint_world(None, **kw).run()
        np.testing.assert_allclose(booked_entity_returns(bad).to_numpy(), booked_entity_returns(truth).to_numpy(),
                                   rtol=1e-12, atol=1e-14)  # fmt: skip
        np.testing.assert_allclose(next_period_returns(bad).to_numpy(), next_period_returns(truth).to_numpy(),
                                   rtol=1e-12, atol=1e-14)  # fmt: skip


def _J(d):
    return date(2024, 1, d)


H1 = timedelta(hours=1)


@pytest.mark.parametrize("fill", [True, False])
@pytest.mark.parametrize("share", [0.1, 0.9, 0.99])
def test_a_correction_through_a_dividend_known_after_a_later_print(share, fill):
    """A 2 % dividend ex on the bad session, the print corrected after two more prints: the level from the next
    mark on moves too (``after``), so position, fills, attribution and the booked returns are the truth's (the
    level ratio alone gave +0.110 of equity for a print ten times too low)."""
    from quant_lab.backtest.inference import booked_entity_returns, next_period_returns

    s = _J(3) if fill else _J(4)
    w = revised_world({s: [(share, None), (1.0, close_at(_J(8)) + H1)]}, div={s: 0.02})
    bad, truth = w.run(), truth_of(w).run()
    _same_attribution(bad, truth)
    for f in (booked_entity_returns, next_period_returns):
        np.testing.assert_allclose(f(bad).to_numpy(), f(truth).to_numpy(), rtol=1e-12, atol=1e-14)


def test_a_late_dividend_does_not_enter_the_correction_ratio():
    """A dividend known after its ex-date was booked went to cash, not into the level: the correction scales the
    position by the price ratio (the booked ratio with the dividend gave 4.341 against 5.100). The late dividend's
    cash, grown through the bad print when it was booked, is not corrected (documented)."""
    late = {_J(3): (0.02, close_at(_J(4)) + H1)}
    for when in (close_at(_J(4)) + 2 * H1, close_at(_J(8)) + H1):
        w = revised_world({_J(3): [(0.1, None), (1.0, when)]}, late_div=late)
        bad, truth = w.run(), truth_of(w).run()
        held = [rec.positions["A"]["end"] for rec in (bad.intervals[-1], truth.intervals[-1])]
        assert held[0] == pytest.approx(held[1], rel=1e-12)


@pytest.mark.parametrize("when", [close_at(_J(16)) + H1, close_at(_J(18))])
def test_a_corrected_resume_print_corrects_the_reversal(when):
    """Prices stop after the fill (delisted) and resume on January 16 at half the true price, corrected the same
    evening or after the next print: the reversal held the exit value through the resume print, so it moves too
    (7beb545 and an earlier booking: 0.768 against 1.041)."""
    w = revised_world({_J(16): [(0.5, None), (1.0, when)]}, stop=(_J(4), _J(16)))
    bad, truth = w.run(), truth_of(w).run()
    _same_attribution(bad, truth)


def test_a_stale_mark_corrected_after_prices_resumed():
    """The exit mark corrected after the resume: the exit return's share goes to the delisting session, not the
    resume (+0.136 / -0.170 before)."""
    w = revised_world({_J(3): [(0.1, None), (1.0, close_at(_J(17)) + H1)]}, stop=(_J(4), _J(16)))
    bad, truth = w.run(), truth_of(w).run()
    _same_attribution(bad, truth)


@pytest.mark.parametrize("on", [_J(3), _J(4)])
def test_a_delisting_after_a_corrected_print_through_a_dividend(on):
    """A dividend ex on the bad fill print; the stale mark is that print (prices stop after it) or the next one;
    the print is corrected while delisted."""
    w = revised_world({_J(3): [(0.1, None), (1.0, close_at(_J(10)))]}, div={_J(3): 0.02},
                      stop=(on + timedelta(days=1), None))  # fmt: skip
    bad, truth = w.run(), truth_of(w).run()
    _same_attribution(bad, truth)


@pytest.mark.parametrize(
    "case",
    [("fill", 0.1), ("fill", 0.9), ("fill", 2.0), ("held", 0.5)],
)
def test_an_exit_mark_with_a_booked_dividend_corrected_after_the_resume(case):
    """The exit mark holds a 2 % dividend; prices resume; the exit mark's print is corrected after the resume:
    the reversal held the exit value through the resume's growth, which moves by ``after`` (an earlier booking: 1.1406
    against 1.0422 for a fill at a print ten times too low). A print too high leaves only the financing spread on
    the phantom cash between the fill and the correction."""
    kind, share = case
    if kind == "fill":
        s, stop = _J(3), (_J(4), _J(16))
        when = close_at(_J(17)) + H1
    else:  # held from the January 2 decision into the January 9 exit mark
        s, stop = _J(9), (_J(10), _J(22))
        when = close_at(_J(23)) + H1
    w = revised_world({s: [(share, None), (1.0, when)]}, div={s: 0.02}, stop=stop)
    bad, truth = w.run(), truth_of(w).run()
    if share > 1.0:
        gap = bad.equity["attribution"].iloc[-1] - truth.equity["attribution"].iloc[-1]
        fin = sum(r.cash_legs["financing"] for r in bad.intervals) - sum(
            r.cash_legs["financing"] for r in truth.intervals
        )
        assert gap == pytest.approx(fin, rel=1e-9, abs=1e-15) and gap < 0.0
    else:
        _same_attribution(bad, truth)


def test_the_first_release_curve_follows_a_rescale():
    """After a rescale every booked value from the next mark on is recorded again: the first-release curve keeps
    following the attribution (an earlier booking drifted by 1.8e-3)."""
    from quant_lab.backtest.result import first_release_curve

    w = revised_world({_J(3): [(0.1, None), (1.0, close_at(_J(8)) + H1)]}, div={_J(3): 0.02}, cost_bp=0.0)
    r = w.run()
    np.testing.assert_allclose(first_release_curve(r), r.equity["attribution"].to_numpy(), rtol=0, atol=1e-12)


def test_a_late_dividend_through_a_corrected_print_is_disclosed():
    late = {_J(4): (0.02, close_at(_J(5)) + H1)}  # held since the January 3 fill, the January 4 print bad
    bad = revised_world({_J(4): [(0.1, None), (1.0, close_at(_J(8)) + H1)]}, late_div=late).run()
    assert bad.counters["late_dividend_through_bad_print"] == 1
    assert "late_dividend_through_bad_print" in codes(bad.disclosures)
    clean = revised_world(late_div=late).run()
    assert "late_dividend_through_bad_print" not in codes(clean.disclosures)


# --- orders replaced before their session ------------------------------------------------------------------


@pytest.mark.parametrize("cal", ["XLON", "XPAR", "XETR", "24/7"])
def test_explicit_16_daily_after_16_is_refused(cal):
    w = world_on(cal, end=date(2019, 3, 29))
    s = constant_sheet(w, schedule={"calendar": cal, "daily": True, "time": "16:00"},
                       execution={"availability": {"cutoff_local": "16:00"}})  # fmt: skip
    with pytest.raises(QuantLabError, match=r"^\[orders_cannot_fill\].*close"):
        run_backtest(s, w.catalog(), options=RunOptions(ledger=False))


def test_lag_one_daily_is_refused_on_xnys():
    w = world_on("XNYS", end=date(2019, 3, 29))
    s = constant_sheet(w, schedule={"daily": True}, execution={"availability": {"lag_sessions": 1}})
    with pytest.raises(QuantLabError, match=r"^\[orders_cannot_fill\]"):
        run_backtest(s, w.catalog(), options=RunOptions(ledger=False))


def test_refused_before_the_ledger_records(tmp_path):
    w = world_on("XLON", end=date(2019, 3, 29))
    s = constant_sheet(w, schedule={"calendar": "XLON", "daily": True, "time": "16:00"},
                       execution={"availability": {"cutoff_local": "16:00"}})  # fmt: skip
    with pytest.raises(QuantLabError, match=r"^\[orders_cannot_fill\]"):
        run_backtest(s, w.catalog(), options=RunOptions(ledger=tmp_path / "l", out_dir=tmp_path / "run"))
    assert not (tmp_path / "l" / "entries.jsonl").exists()


def test_xkrx_exam_day_is_disclosed_not_refused():
    w = world_on("XKRX", start=date(2019, 10, 1), end=date(2019, 12, 31))
    s = constant_sheet(w, schedule={"calendar": "XKRX", "daily": True, "time": "16:00"},
                       execution={"availability": {"cutoff_local": "16:00"}})  # fmt: skip
    res = run_backtest(s, w.catalog(), options=RunOptions(ledger=False))
    d = {x.code: x for x in res.disclosures}["orders_replaced_before_session"]
    # both names' orders of the one replaced decision
    assert d.count == 2 and "2 order(s) placed at 1 of" in d.message and "schedule.time" in d.message
    # the replaced order is cancelled unfilled at the next decision (2019-11-14), its session still open
    i = next(k for k, dl in enumerate(res.decision_lines) if dl["session"] == "2019-11-13")
    assert any(c[1] == "unfilled" for c in res.intervals[i].cancelled)
    clean = run_backtest(constant_sheet(w, schedule={"calendar": "XKRX", "daily": True}), w.catalog(),
                         options=RunOptions(ledger=False))  # fmt: skip
    assert "orders_replaced_before_session" not in {x.code for x in clean.disclosures}


def test_a_return_known_early_cannot_be_earned_before_its_session():
    """A return class at +0.1 % a session, every row known at the first close plus a minute: the run is refused
    (booked, it would earn two months on the second day)."""
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    early = close_at(DAYS[0]) + timedelta(minutes=1)
    for d in DAYS:
        w.ret("A", d, 0.001, known=early if d > DAYS[1] else None)
        w.ret("B", d, 0.0)
    kinds = {"bill": {"kind": "return", "source": "mkt", "currency": "USD", "returns": "returns"}}
    with pytest.raises(QuantLabError, match=r"^\[dated_after_known\]"):
        run_backtest(constant_sheet(w, kinds=kinds), w.catalog())
