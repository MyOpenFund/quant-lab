"""Portfolio construction."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from backtest_world import World, close_at, sheet_dict
from quant_lab.backtest import parse_sheet
from quant_lab.backtest.instruments import InstrumentBook
from quant_lab.backtest.models import InputServices, Prediction, make_context
from quant_lab.backtest.portfolio import Target, build_constructor
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView

DAYS = TradingCalendar("XNYS").sessions_in_range(date(2023, 1, 3), date(2023, 6, 30))


def ctx(names, world: World | None = None):
    w = world or World(tuple(names)).price(names[0], DAYS[0], 1.0)
    book = InstrumentBook.from_sheet(w.sheet())
    t = close_at(DAYS[-1])
    return make_context(
        PointInTimeView(w.catalog(), t), t, tuple(names), book, np.random.default_rng(0), InputServices()
    )


def target(portfolio: dict, scores: dict, world=None) -> Target:
    spec = parse_sheet(sheet_dict(portfolio=portfolio)).portfolio
    return build_constructor(spec).construct(ctx(list(scores), world), Prediction(scores))


TEN = {f"E{i}": float(i) for i in range(1, 11)}


def test_quantile_long_top_short_bottom():
    t = target({"quantile": {"n": 5}}, TEN)
    assert t.weights == {"E9": 0.25, "E10": 0.25, "E1": -0.25, "E2": -0.25} and t.cash == pytest.approx(1.0)


def test_long_only_quantile():
    t = target({"quantile": {"n": 5, "short": "none"}}, TEN)
    assert t.weights == {"E9": 0.5, "E10": 0.5} and t.cash == pytest.approx(0.0)


def test_top_k_long_only_invests_gross():
    t = target({"top_k": {"k": 2}}, TEN)
    assert sum(t.weights.values()) == pytest.approx(1.0) and set(t.weights) == {"E9", "E10"}


def test_explicit_net_without_short_leg_refused():
    with pytest.raises(QuantLabError) as e:
        parse_sheet(sheet_dict(portfolio={"top_k": {"k": 2}, "net": 0.0}))
    assert e.value.problems[0].path == "portfolio.net"


def test_rank_weights_are_demeaned():
    t = target({"rank": {}}, TEN)
    assert sum(t.weights.values()) == pytest.approx(0.0) and sum(
        abs(w) for w in t.weights.values()
    ) == pytest.approx(1.0)


def test_top_k_ties_enter_together():  # scores 3, 2, 2, 1 with k=2
    t = target({"top_k": {"k": 2}}, {"A": 3.0, "B": 2.0, "C": 2.0, "D": 1.0})
    assert set(t.weights) in ({"A"}, {"A", "B", "C"}) and t.weights.get("B") == t.weights.get("C")


def test_threshold():  # long_above 0.5, short_below -0.5
    t = target({"threshold": {"long_above": 0.5, "short_below": -0.5}}, {"A": 1.0, "B": 0.0, "C": -1.0})
    assert set(t.weights) == {"A", "C"} and t.weights["A"] > 0 > t.weights["C"]


def test_score_weights():  # scores 3 and 1, long only
    t = target({"score": {}, "long_only": True}, {"A": 3.0, "B": 1.0})
    assert t.weights == {"A": pytest.approx(0.75), "B": pytest.approx(0.25)}


def test_inverse_vol_weighting():  # sigma 0.01 and 0.02
    w = World(("A", "B"))
    pa, pb = 100.0, 100.0
    for i, d in enumerate(DAYS):
        sign = 1 if i % 2 else -1
        pa *= 1 + 0.01 * sign
        pb *= 1 + 0.02 * sign
        w.price("A", d, pa).price("B", d, pb)
    t = target({"top_k": {"k": 2}, "weighting": "inverse_vol", "vol_lookback": 20}, {"A": 1.0, "B": 1.0}, w)
    assert (t.weights["A"], t.weights["B"]) == (
        pytest.approx(2 / 3, rel=0.02),
        pytest.approx(1 / 3, rel=0.04),
    )


def _listing_world(prints_b) -> World:
    """A prints every session (1 % moves); B, as volatile, only on the sessions of ``prints_b``."""
    w = World(("A", "B"))
    for i, d in enumerate(DAYS):
        p = 100.0 * (1.01 if i % 2 else 1.0)
        w.price("A", d, p)
        if i in prints_b:
            w.price("B", d, p)
    return w


def _inverse_vol(w, **kw):
    pf = {"top_k": {"k": 2}, "weighting": "inverse_vol", "vol_lookback": 63, **kw}
    return target(pf, {"A": 1.0, "B": 1.0}, w)


def test_inverse_vol_needs_a_minimum_of_returns():
    n = len(DAYS)
    for prints, enters in ((3, False), (20, False), (21, True)):  # 21 prints, 20 returns
        t = _inverse_vol(_listing_world(range(n - prints, n)))
        assert ("B" in t.weights) is enters, prints
        assert t.short_history == (() if enters else ("B",))
        assert sum(t.weights.values()) == pytest.approx(1.0)
    w = _listing_world(range(n - 3, n))
    assert "B" in _inverse_vol(w, vol_min_returns=2).weights
    assert _inverse_vol(w, vol_min_returns=3).short_history == ("B",)


def test_a_session_without_a_print_is_not_a_return():
    """B prints one session in four: 63 sessions hold about 16 returns, not 63 (the zeros of a carried level)."""
    n = len(DAYS)
    t = _inverse_vol(_listing_world(range(n - 1, 0, -4)))
    assert t.short_history == ("B",) and set(t.weights) == {"A"}


def test_the_minimum_follows_a_short_lookback():
    def least(**kw):
        return parse_sheet(sheet_dict(portfolio={"rank": {}, **kw})).portfolio.min_vol_returns

    assert [least(vol_lookback=k) for k in (2, 3, 10, 11, 39, 40, 63, 252)] == [2, 2, 5, 6, 20, 20, 20, 20]
    assert least(vol_lookback=63, vol_min_returns=40) == 40


def test_a_minimum_above_the_lookback_is_refused():
    with pytest.raises(QuantLabError) as e:
        parse_sheet(sheet_dict(portfolio={"rank": {}, "vol_lookback": 10, "vol_min_returns": 11}))
    (p,) = e.value.problems
    assert (p.path, p.code) == ("portfolio.vol_min_returns", "vol_min_returns_above_lookback")


def test_a_leg_of_short_histories_stays_in_cash():
    n = len(DAYS)
    w = World(("A", "B"))
    for i in range(n - 5, n):
        w.price("A", DAYS[i], 100.0 + i).price("B", DAYS[i], 50.0 + i % 2)
    t = _inverse_vol(w)
    assert t.weights == {} and t.cash == 1.0 and t.short_history == ("A", "B")


def test_max_weight_redistributes_then_cash():  # 3 names long only, max 0.3
    t = target({"top_k": {"k": 3}, "max_weight": 0.3}, {"A": 3.0, "B": 2.0, "C": 1.0})
    assert all(w == pytest.approx(0.3) for w in t.weights.values()) and t.cash == pytest.approx(0.1)


def test_all_nan_scores_hold_cash():
    t = target({"quantile": {"n": 5}}, {"A": float("nan"), "B": float("nan")})
    assert t == Target({}, 1.0)


def test_one_entity_universe():
    assert target({"quantile": {"n": 5}}, {"A": 1.0}).weights == {}
    assert target({"score": {}}, {"A": 1.0}).weights == {
        "A": pytest.approx(0.5)
    }  # the empty short leg stays in cash
    assert target({"score": {}, "long_only": True}, {"A": 1.0}).weights == {"A": pytest.approx(1.0)}


def test_nan_scores_get_no_position():
    t = target({"top_k": {"k": 2}}, {"A": 1.0, "B": float("nan"), "C": 0.5})
    assert "B" not in t.weights


def test_bad_target_refused():
    with pytest.raises(QuantLabError, match="bad_target"):
        Target({"A": 0.7}, 0.5)


def slots(scores: dict, **over) -> Target:
    return target({"slots": {}, **over}, scores)


def test_slots_hold_one_name_whole():
    assert slots({"A": -1.0}) == Target({"A": -1.0}, 2.0)
    assert slots({"A": 1.0}) == Target({"A": 1.0}, 0.0)
    assert slots({"A": 0.0}) == slots({"A": float("nan")}) == Target.all_cash()
    assert slots({"A": -1.0}, gross=0.5) == Target({"A": -0.5}, 1.5)
    # the rule it replaces gives half the capital to each side
    assert target({"threshold": {"long_above": 0.5, "short_below": -0.5}}, {"A": -1.0}).weights == {"A": -0.5}


def test_slots_of_many_names():
    t = slots({"A": 1.0, "B": 0.0, "C": -1.0, "D": float("nan")})
    assert t.weights == {"A": 0.25, "C": -0.25} and t.cash == 1.0
    assert slots({"A": 1.0, "B": 0.5}, gross=2.0) == Target({"A": 1.0, "B": 0.5}, -0.5)


def test_slots_count_the_names_the_model_left_out():
    spec = parse_sheet(sheet_dict(portfolio={"slots": {}})).portfolio
    t = build_constructor(spec).construct(ctx(["A", "B", "C", "D"]), Prediction({"A": 1.0}))
    assert t == Target({"A": 0.25}, 0.75)


def test_slots_long_only_drops_the_negative_scores():
    assert slots({"A": 1.0, "B": -1.0}, long_only=True) == Target({"A": 0.5}, 0.5)


@pytest.mark.parametrize("score", [1.0000001, -2.0])
def test_slots_refuse_a_score_beyond_one(score):
    with pytest.raises(QuantLabError, match="slots_score") as e:
        slots({"A": 0.5, "B": score})
    assert "'B'" in str(e.value) and DAYS[-1].isoformat() in str(e.value)


def test_slots_exposure_and_legs():
    from quant_lab.backtest.portfolio import effective_net, has_short_leg

    both, long_ = (
        parse_sheet(sheet_dict(portfolio={"slots": {}, "gross": 2.0, "long_only": x})).portfolio
        for x in (False, True)
    )
    assert (has_short_leg(both), effective_net(both)) == (True, 0.0)
    assert (has_short_leg(long_), effective_net(long_)) == (False, 2.0)
