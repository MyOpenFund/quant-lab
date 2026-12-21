"""Portfolio construction (plan 2b-1, Task 9)."""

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
