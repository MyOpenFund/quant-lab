"""Carried orders in the engine: an order whose session closed before the next decision stays pending, and the
next orders are sized net of it (``execution.unfilled: carry_closed``); ``cancel`` books as before."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pytest
from pydantic import BaseModel

from backtest_world import World
from carry_world import CAL, RESTRICTED, delayed_sheet, delayed_world, restricted_world
from quant_lab.backtest.accounting import Ledger
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.backtest.execution import DefaultExecutor
from quant_lab.backtest.models import ModelInfo, Prediction, model

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "runs_7beb545" / "booking.json"


class _NoParams(BaseModel):
    pass


SEEN_PENDING: list[dict] = []


@model
class _OnceThenCash:
    """Long ``A`` while nothing is held or pending, else all cash."""

    info = ModelInfo("test_once_then_cash", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return ""

    def predict(self, ctx):
        quiet = not ctx.state.pending and not any(ctx.state.values.values())
        return Prediction({"A": 1.0} if quiet else {})


@model
class _RecordsState:
    """Every name at score 1; records the pending units it was shown."""

    info = ModelInfo("test_records_state", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return ""

    def predict(self, ctx):
        SEEN_PENDING.append(dict(ctx.state.pending))
        return Prediction({e: 1.0 for e in ctx.universe})


def run(sheet, w: World, **opts):
    return run_backtest(sheet, w.catalog(), options=RunOptions(ledger=False, **opts))


@pytest.fixture
def spy(monkeypatch):
    """Every order placed and the entity levels the engine read at each decision."""
    rec: dict[str, list] = {"orders": [], "levels": [], "states": []}
    place0, state0 = DefaultExecutor.place, Ledger.state

    def place(self, orders, at):
        rec["orders"].extend(orders)
        return place0(self, orders, at)

    def state(self, at):
        rec["levels"].append(dict(zip(self.entities, self.levels().tolist(), strict=True)))
        return state0(self, at)

    monkeypatch.setattr(DefaultExecutor, "place", place)
    monkeypatch.setattr(Ledger, "state", state)
    return rec


def hand_world(closes, minutes=1, actions=(), corrections=()) -> World:
    """One name ``A`` on XNYS from 2024-03-01: the first close is history (known at its close), the others are
    the period's sessions, each known ``minutes`` after its close. ``actions`` are ``(kind, index, value)``
    (``split`` or ``dividend`` on the index-th session, known at the previous close); ``corrections`` are
    ``(index, value, minutes after the close)``."""
    days = CAL.sessions_in_range(date(2024, 3, 1), date(2024, 4, 30))[: len(closes)]
    w = World(("A",), start=days[1], end=days[-1])
    for i, (d, p) in enumerate(zip(days, closes, strict=True)):
        c = CAL.close_utc(d)
        w.price("A", d, p, known=c if i == 0 else c + timedelta(minutes=minutes), observed=c)
    for kind, i, v in actions:
        getattr(w, kind)("A", days[i], v, known=CAL.close_utc(days[i - 1]))
    for i, v, m in corrections:
        c = CAL.close_utc(days[i])
        w.price("A", days[i], v, known=c + timedelta(minutes=m), observed=c)
    w.days = days
    return w


def hand_sheet(w: World, **over):
    """``delayed_sheet`` without a financing spread, so the closed forms hold exactly (no cash rate either)."""
    return delayed_sheet(w, cash={"financing_spread_bp": 0.0}, **over)


def trades(res):
    return [t for rec in res.intervals for t in rec.trades]


def cancellations(res):
    return [(c[0], c[1]) for rec in res.intervals for c in rec.cancelled]


def final_units(res, entity):
    return sum(t.units for t in trades(res) if t.entity == entity)


# --- fills and sizing ------------------------------------------------------------------------------------


def test_a_minute_of_delay_now_fills():  # 16:00 decisions, closes known at 16:01: cancelled every time before
    w = delayed_world(minutes=1, end=date(2024, 3, 28))
    res = run(delayed_sheet(w), w)
    assert res.counters["orders_carried"] > 0 and res.counters["unfilled_orders"] == 0
    assert ("unfilled" not in {r for _, r in cancellations(res)}) and len(trades(res)) > 100
    d = {x.code: x for x in res.disclosures}["orders_carried"]
    assert d.count == res.counters["orders_carried"]
    old = run(delayed_sheet(w, execution={"unfilled": "cancel"}), w)
    assert trades(old) == [] and old.counters["unfilled_orders"] > 0


def test_cancel_mode_counts_late_published_fills():
    w = delayed_world(minutes=1, end=date(2024, 3, 28))
    res = run(delayed_sheet(w, execution={"unfilled": "cancel"}), w)
    n = res.counters["cancelled_after_session_closed"]
    assert n == res.counters["unfilled_orders"] > 0 and "orders_carried" not in res.counters
    d = {x.code: x for x in res.disclosures}["cancelled_after_session_closed"]
    assert d.count == n and "execution.unfilled: cancel" in d.message


def test_sizing_net_of_carried_orders(spy):  # A: 100 (history), 105, 110, 121; weight 1, equity 1
    w = hand_world([100.0, 105.0, 110.0, 121.0])
    res = run(hand_sheet(w), w)
    o = spy["orders"]
    assert [x.decision for x in o] == [0, 1, 2]
    assert o[0].units == 1.0  # 1 / L, L = 1 at the first mark
    assert o[1].units == pytest.approx(1 / 1.05 - 1, rel=1e-12)  # net of the carried order: 1 / 1.05 - 0 - 1
    assert o[2].units == pytest.approx(1 / 1.1 - 1 - (1 / 1.05 - 1), rel=1e-12)
    t = trades(res)
    assert [(x.decision, x.session) for x in t] == [(0, w.days[2]), (1, w.days[3])]
    assert final_units(res, "A") == pytest.approx(1 / 1.05, rel=1e-12)  # the second decision's target
    cash = 1.0 - 1.0 * 1.1 - (1 / 1.05 - 1) * 1.21
    assert res.booking_curve[-1][1] == pytest.approx(cash + 1.21 / 1.05, rel=1e-12)
    assert cancellations(res) == [
        ("A", "end_of_run")
    ]  # the last decision's order, its session after the period
    assert res.intervals[0].carried == [] and [(x.entity, x.decision) for x in res.intervals[1].carried] == [
        ("A", 0)
    ]
    assert [c[:4] for c in res.decision_lines[1]["carried"]] == [("A", 0, 1.0, w.days[2])]


def test_turnover_counts_carried_units(spy):
    w = hand_world([100.0, 105.0, 110.0, 121.0])
    res = run(hand_sheet(w), w)
    turnover = [x.turnover for x in res.journal]
    # held with the carried units at the last level: 1.05 at the second decision, 1.1 / 1.05 at the third
    assert turnover == pytest.approx([1.0, 0.05, 1.1 / 1.05 - 1.0], rel=1e-12)
    assert [x.exposure.gross for x in res.journal] == pytest.approx([1.0, 1.0, 1.0], rel=1e-12)


def test_turnover_equals_the_orders_notional_on_a_delayed_world(spy):
    w = delayed_world(minutes=60, end=date(2024, 3, 28))
    res = run(delayed_sheet(w), w)
    assert res.counters["orders_carried"] > 0
    by_decision: dict[int, float] = {}
    for o in spy["orders"]:
        by_decision[o.decision] = (
            by_decision.get(o.decision, 0.0) + abs(o.units) * spy["levels"][o.decision][o.entity]
        )
    for k, line in enumerate(res.journal):
        assert line.turnover * res.decision_equity[k] == pytest.approx(
            by_decision.get(k, 0.0), rel=1e-9, abs=1e-12
        )


def test_units_reach_each_target_net_of_every_earlier_order(spy):  # a day and a minute late: two pending
    w = delayed_world(minutes=24 * 60 + 1, end=date(2024, 3, 28))
    res = run(delayed_sheet(w), w)
    assert max(len([c for c in dl["carried"] if c[0] == "A"]) for dl in res.decision_lines) == 2
    assert not [r for _, r in cancellations(res) if r == "unfilled"]
    for k, dl in enumerate(res.decision_lines):
        tgt = res.targets[k]
        for e in w.entities:
            units = sum(o.units for o in spy["orders"] if o.entity == e and o.decision <= k)
            want = tgt.weights.get(e, 0.0) * res.decision_equity[k]
            assert units * spy["levels"][k][e] == pytest.approx(want, rel=1e-9)
    for e in w.entities:  # fills in decision order, each order once
        ds = [t.decision for t in trades(res) if t.entity == e]
        assert ds == sorted(ds) and len(ds) == len(set(ds))


def test_a_carried_buy_dropped_from_the_target_is_offset():
    w = hand_world([100.0, 105.0, 110.0, 121.0])
    res = run(
        hand_sheet(w, signal={"model": {"name": "test_once_then_cash", "version": "1", "params": {}}}), w
    )
    t = trades(res)
    assert [(x.decision, x.units) for x in t] == [(0, 1.0), (1, -1.0)] and final_units(res, "A") == 0.0
    assert res.booking_curve[-1][1] == pytest.approx(1.0 - 1.1 + 1.21, rel=1e-12)


def test_model_sees_pending_units():
    SEEN_PENDING.clear()
    w = hand_world([100.0, 105.0, 110.0, 121.0])
    run(hand_sheet(w, signal={"model": {"name": "test_records_state", "version": "1", "params": {}}}), w)
    assert (
        SEEN_PENDING[0] == {}
        and SEEN_PENDING[1] == {"A": 1.0}
        and SEEN_PENDING[2] == {"A": pytest.approx(1 / 1.05 - 1, rel=1e-12)}
    )


def test_skipped_decision_keeps_carried():
    w = delayed_world(minutes=1, names=("A", "B"), end=date(2024, 3, 28))
    for e in ("A", "B"):
        w.member(e, date(2023, 11, 1), 1.0, known=CAL.close_utc(date(2023, 11, 1)))
    w.member("B", date(2024, 3, 6), 0.0, known=CAL.close_utc(date(2024, 3, 5)))  # out for one session
    w.member("B", date(2024, 3, 7), 1.0, known=CAL.close_utc(date(2024, 3, 6)))
    s = delayed_sheet(w, universe={"members": {"source": "mkt", "series_id": "members"}, "min_size": 2})
    res = run(s, w)
    k = next(i for i, dl in enumerate(res.decision_lines) if dl["session"] == "2024-03-06")
    assert res.decision_lines[k]["skipped"] == "universe_too_small" and res.decision_lines[k]["orders"] == 0
    assert {c[0] for c in res.decision_lines[k]["carried"]} == {"A", "B"}
    assert not [r for _, r in cancellations(res) if r == "unfilled"]
    assert {t.decision for t in res.intervals[k].trades} == {k - 1}  # the carried orders fill in its interval


def test_a_carried_order_whose_prices_stop_is_cancelled_stale():  # 1 name of 3 stops: no prices_stop
    w = delayed_world(minutes=1, end=date(2024, 6, 28), stop={"B": date(2024, 5, 10)})
    res = run(delayed_sheet(w), w)
    k = next(i for i, dl in enumerate(res.decision_lines) if dl["session"] == "2024-05-13")
    assert "B" in {c[0] for c in res.decision_lines[k]["carried"]}
    assert ("B", "stale") in cancellations(res)
    stale = sum(1 for e, r in cancellations(res) if (e, r) == ("B", "stale"))
    assert stale == res.counters["cancelled_stale"] >= 2  # every pending order of B, one line each
    assert not [t for t in trades(res) if t.entity == "B" and t.session > date(2024, 5, 10)]
    assert res.counters["delistings"] == 1


def test_an_order_carried_through_a_split_fills_at_the_split_level():
    plain = hand_world([100.0, 105.0, 110.0, 121.0])
    split = hand_world([100.0, 105.0, 55.0, 60.5], actions=(("split", 2, 2.0),))
    a, b = run(hand_sheet(plain), plain), run(hand_sheet(split), split)
    assert [t.units for t in trades(a)] == [t.units for t in trades(b)]
    assert [t.price for t in trades(b)] == [55.0, 60.5]
    assert b.booking_curve[-1][1] == pytest.approx(a.booking_curve[-1][1], rel=1e-12)


def test_a_carried_order_fills_once_on_a_corrected_print():
    w = hand_world([100.0, 105.0, 110.0, 121.0], corrections=((2, 111.0, 90),))  # the fill's print corrected
    res = run(hand_sheet(w), w)
    t = trades(res)
    assert [(x.decision, x.session) for x in t] == [(0, w.days[2]), (1, w.days[3])]
    assert cancellations(res) == [("A", "end_of_run")]


def test_a_bankrupt_book_sizes_its_cash_orders_net_of_the_carried_ones(spy):
    w = hand_world([100.0, 100.0, 110.0, 30.0, 30.0, 30.0])
    s = hand_sheet(w, portfolio={"score": {}, "long_only": True, "gross": 3.0})
    res = run(s, w)
    k = next(i for i, dl in enumerate(res.decision_lines) if dl["skipped"] == "equity_depleted")
    o = {x.decision: x.units for x in spy["orders"]}
    assert o[k - 1] == pytest.approx(3 / 1.1 - 3, rel=1e-12)  # carried into the depleted decision
    assert o[k] == pytest.approx(-3 / 1.1, rel=1e-12)  # all cash: minus held, minus carried
    assert final_units(res, "A") == pytest.approx(0.0, abs=1e-12)
    assert all(abs(o.units) <= 3.0 for o in spy["orders"])  # never sold twice


# --- cancel mode as 7beb545 --------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", RESTRICTED)
def test_cancel_mode_reproduces_7beb545(kind):
    want = json.loads(FIXTURE.read_text(encoding="utf-8"))[kind]
    w, blocks = restricted_world(kind)
    blocks["execution"] = {**blocks["execution"], "unfilled": "cancel"}
    res = run(w.sheet(**blocks), w)
    eq = res.equity
    assert [s.isoformat() for s in eq["session"]] == want["sessions"]
    # The fixture was written on one machine: values agree to a few units in the last place on another one
    # (summation order in numpy depends on the CPU), so they are compared at 1e-12, the structure exactly.
    for c in eq.columns:
        if c != "session":
            stored = [float.fromhex(x) for x in want[c]]
            assert eq[c].to_numpy(dtype=float) == pytest.approx(stored, rel=1e-12, abs=1e-15), c
    got = trades(res)
    assert [[t.decision, t.entity, t.session.isoformat()] for t in got] == [
        [x[0], x[1], x[5]] for x in want["trades"]
    ]
    for t, x in zip(got, want["trades"], strict=True):
        for v, h in zip((t.units, t.value, t.cost), x[2:5], strict=True):
            assert v == pytest.approx(float.fromhex(h), rel=1e-12, abs=1e-15)
    assert [[c[0], c[1], c[2].isoformat()] for rec in res.intervals for c in rec.cancelled] == want[
        "cancelled"
    ]
    assert {k: v for k, v in res.counters.items() if k in want["counters"]} == want["counters"]
    assert set(res.counters) - set(want["counters"]) <= {
        "cancelled_after_session_closed",
        "filled_after_first_session",
    }


def test_carry_fills_what_7beb545_cancelled_on_the_delayed_world():
    w, blocks = restricted_world("daily_delayed")
    carried = run(w.sheet(**blocks), w)
    want = json.loads(FIXTURE.read_text(encoding="utf-8"))["daily_delayed"]
    assert carried.counters["orders_carried"] > 0 and len(trades(carried)) > len(want["trades"])
    assert carried.counters["unfilled_orders"] < want["counters"]["unfilled_orders"]


# --- look-ahead -------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_carry_is_truncation_invariant():
    from quant_lab.backtest.lookahead import lookahead_test

    w = delayed_world(minutes=60, end=date(2024, 3, 28))
    s = delayed_sheet(w)
    cat = w.catalog()
    real = run_backtest(s, cat, options=RunOptions(ledger=False, statistic=False))
    assert real.counters["orders_carried"] > 0
    rep = lookahead_test(s, cat, real, k=20)
    assert rep.status == "passed", rep.box_text()


@pytest.mark.slow
def test_weekly_price_example_carries_nothing(tmp_path):
    from examples_util import materialise
    from quant_lab.backtest import build_sheet_catalog, load_sheet

    folder = materialise("price_momentum", tmp_path / "x")
    sheet = load_sheet(folder / "strategy.yaml")
    res = run_backtest(sheet, build_sheet_catalog(sheet, folder),
                       options=RunOptions(ledger=False, lookahead=False, statistic=False))  # fmt: skip
    assert res.counters.get("orders_carried", 0) == 0 and len(trades(res)) > 100


# --- names stale at an early decision; costs on the net; fills after their first session ------------------


@pytest.mark.parametrize("missing", [5, 6])  # exactly stale_sessions, and one more
def test_a_carried_order_on_a_name_stale_at_an_early_decision_is_cancelled(missing):
    """B misses ``missing`` sessions; at 10:00 it is stale before the close's stale check: its carried orders
    are cancelled stale at the decision, so nothing fills on top of a target without it."""
    days = CAL.sessions_in_range(date(2024, 3, 1), date(2024, 4, 30))[:20]
    w = World(("A", "B"), start=days[1], end=days[-1])
    for i, d in enumerate(days):
        w.price("A", d, 100.0)
        if not (1 <= i <= missing):
            w.price("B", d, 100.0)
    s = w.sheet(signal={"model": {"name": "constant", "version": "1", "params": {}}},
                portfolio={"score": {}, "long_only": True}, schedule={"daily": True, "time": "10:00"},
                cash={"financing_spread_bp": 0.0}, evaluation={"lookahead_check": "off"})  # fmt: skip
    res = run(s, w)
    at_decision = {dl["t_d"] for dl in res.decision_lines}
    stale = [c for rec in res.intervals for c in rec.cancelled if c[0] == "B" and c[1] == "stale"]
    assert stale and any(c[2] in at_decision for c in stale)
    assert max(res.equity["gross_exposure"]) <= 1.0 + 1e-9
    for k, dl in enumerate(res.decision_lines):  # B's carried orders only while B is tradable
        if "B" not in dl["universe"]:
            assert not [c for c in dl["carried"] if c[0] == "B"], k


def test_a_halt_books_its_pile_of_orders_at_the_net(spy):
    """A prints nothing for three sessions (fewer than stale_sessions): its orders pile up, carried, and fill on
    one mark: the costs are those of the net units, not of every order."""
    w = delayed_world(minutes=1, names=("A", "B"), end=date(2024, 3, 28))
    halt = {date(2024, 2, 6), date(2024, 2, 7), date(2024, 2, 8)}
    w.rows = [r for r in w.rows if not (r["entity"] == "A" and r["valid_date"] in halt)]
    s = delayed_sheet(w, kinds={"stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close",
                                          "cost_bp": 10.0}})  # fmt: skip
    res = run(s, w)
    fills = [t for t in trades(res) if t.entity == "A" and t.session == date(2024, 2, 9)]
    assert len(fills) >= 3
    net = sum(t.value for t in fills)
    assert sum(t.cost for t in fills) == pytest.approx(abs(net) * 10.0 / 1e4, rel=1e-9)
    legs = sum(rec.cash_legs["costs"] for rec in res.intervals)
    assert -legs == pytest.approx(sum(t.cost for t in trades(res)), rel=1e-12)


def test_a_fill_after_its_first_session_is_disclosed():
    w = hand_world([100.0, 105.0, 110.0, 121.0])
    late = next(r for r in w.rows if r["valid_date"] == w.days[2])
    late["known_at"] = CAL.close_utc(w.days[3]) + timedelta(minutes=5)  # published after the next print
    res = run(hand_sheet(w), w)
    assert res.counters["filled_after_first_session"] >= 1
    d = {x.code: x for x in res.disclosures}["filled_after_first_session"]
    assert d.count == res.counters["filled_after_first_session"]


def test_a_bankrupt_decision_counts_no_carried_value_as_held(spy):
    w = hand_world([100.0, 100.0, 110.0, 30.0, 30.0, 30.0])
    res = run(hand_sheet(w, portfolio={"score": {}, "long_only": True, "gross": 3.0}), w)
    k = next(i for i, dl in enumerate(res.decision_lines) if dl["skipped"] == "equity_depleted")
    dl, line = res.decision_lines[k], res.journal[k]
    assert dl["carried"] and dl["equity"] <= 0  # equity at or below zero: the carried value is not added
    assert dl["held"]["A"] * dl["equity"] == pytest.approx(line.positions["A"].start, rel=1e-12)
    from quant_lab.backtest.journal import check_journal_lines

    assert check_journal_lines(res.journal).ok


def test_a_prepared_rerun_skips_the_refusal_check(monkeypatch):
    from quant_lab.backtest import engine as engine_mod

    w = hand_world([100.0, 105.0, 110.0, 121.0])
    s = hand_sheet(w)
    first = run(s, w)
    monkeypatch.setattr(engine_mod, "check_orders_can_fill", lambda *a, **k: pytest.fail("checked again"))
    again = run(s, w, prepared=first.prepared)
    assert trades(again) == trades(first)
