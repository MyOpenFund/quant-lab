"""Point-in-time universe and delisting policy (plan 2b-1, Task 5)."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pytest

from backtest_world import World, close_at
from quant_lab.backtest.instruments import InstrumentBook
from quant_lab.backtest.universe import DelistingPolicy, UniverseRule, members_hash
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.invariance import assert_truncation_invariant
from quant_lab.pit.view import PointInTimeView

END = datetime(2030, 1, 1, tzinfo=UTC)


def utc(*a):
    return datetime(*a, tzinfo=UTC)


def members_world() -> World:
    w = World(("A", "B"))
    w.price("A", date(2024, 1, 2), 10).price("B", date(2024, 1, 2), 20)
    w.member("A", date(2024, 1, 2), 1.0, known=utc(2024, 1, 10, 15))
    w.member("B", date(2024, 1, 2), 1.0)
    w.member("B", date(2024, 2, 1), 0.0)  # B leaves on 2024-02-01
    return w


def members_rule(w: World):
    sheet = w.sheet(universe={"members": {"source": "mkt", "series_id": "members"}})
    root = PointInTimeView(w.catalog(), END)
    return UniverseRule.from_sheet(sheet, InstrumentBook.from_sheet(sheet), root), root


def test_membership_follows_the_clock():
    rule, root = members_rule(members_world())
    assert "A" not in rule.members(root.at(utc(2024, 1, 9, 21)), date(2024, 1, 9))
    assert "A" in rule.members(root.at(utc(2024, 1, 10, 21)), date(2024, 1, 10))


def test_member_row_known_exactly_at_decision_counts():
    rule, root = members_rule(members_world())
    t = utc(2024, 1, 10, 15)
    assert "A" in rule.members(root.at(t), date(2024, 1, 10))


def test_member_leaves_on_value_zero():
    rule, root = members_rule(members_world())
    assert rule.members(root.at(close_at(date(2024, 2, 1))), date(2024, 2, 1)) == ("A",)
    assert rule.members(root.at(close_at(date(2024, 1, 31))), date(2024, 1, 31)) == ("A", "B")


def test_members_are_truncation_invariant():
    w = members_world()
    rule, _ = members_rule(w)
    assert_truncation_invariant(
        lambda v: rule.members(v, date(2024, 1, 31)),
        w.catalog(),
        close_at(date(2024, 1, 31)),
        rng=np.random.default_rng(1),
    )


def test_static_today_survivors_disclosed():
    w = World(("A", "B")).price("A", date(2024, 1, 2), 1).price("B", date(2024, 1, 2), 1)
    sheet = w.sheet()
    rule = UniverseRule.from_sheet(sheet, InstrumentBook.from_sheet(sheet), PointInTimeView(w.catalog(), END))
    assert [d.code for d in rule.disclosures] == ["survivorship_static"]
    assert rule.members(None, date(2024, 3, 1)) == ("A", "B")


def test_static_selected_at_on_or_before_start_not_disclosed():
    w = World(("A",), start=date(2024, 1, 3)).price("A", date(2024, 1, 2), 1)
    sheet = w.sheet(universe={"static": {"entities": ["A"], "selected_at": "2024-01-02T22:00:00Z"}})
    rule = UniverseRule.from_sheet(sheet, InstrumentBook.from_sheet(sheet), PointInTimeView(w.catalog(), END))
    assert rule.disclosures == ()


def test_selected_at_before_first_price_refused():
    w = World(("A", "C")).price("A", date(2024, 1, 2), 1).price("C", date(2024, 6, 3), 1)
    sheet = w.sheet(universe={"static": {"entities": ["A", "C"], "selected_at": "2024-01-02T22:00:00Z"}})
    with pytest.raises(QuantLabError, match=r"selected_at_before_first_price.*'C'"):
        UniverseRule.from_sheet(sheet, InstrumentBook.from_sheet(sheet), PointInTimeView(w.catalog(), END))


def test_stale_after_five_sessions_with_one_session_grace():  # mark 2024-02-05
    p, cal = DelistingPolicy(5, -0.30, 0.0), TradingCalendar("XNYS")
    assert not p.is_stale(cal, date(2024, 2, 5), date(2024, 2, 12))
    assert p.is_stale(cal, date(2024, 2, 5), date(2024, 2, 13))


def test_delisting_return_adverse_to_position():
    p = DelistingPolicy(5, -0.30, 0.0)
    assert p.exit_return(1.0) == -0.30 and p.exit_return(-1.0) == 0.0


def test_members_hash_is_order_free():
    assert members_hash(("B", "A")) == members_hash(("A", "B")) != members_hash(("A",))


# ---------------------------------------------------------------- Task 5 review fixes


def test_non_finite_membership_values_refused():
    w = members_world()
    w.member("A", date(2024, 1, 3), float("nan"))
    sheet = w.sheet(universe={"members": {"source": "mkt", "series_id": "members"}})
    with pytest.raises(QuantLabError, match="bad_member_value"):
        UniverseRule.from_sheet(sheet, InstrumentBook.from_sheet(sheet), PointInTimeView(w.catalog(), END))


def test_revised_member_row_and_reentry():
    w = members_world()
    w.member("B", date(2024, 2, 1), 1.0, known=close_at(date(2024, 2, 5)))  # the exit is withdrawn later
    rule, root = members_rule(w)
    assert rule.members(root.at(close_at(date(2024, 2, 2))), date(2024, 2, 2)) == ("A",)
    assert rule.members(root.at(close_at(date(2024, 2, 5))), date(2024, 2, 5)) == ("A", "B")


def test_selected_at_after_start_is_disclosed():
    w = World(("A",), start=date(2024, 1, 3)).price("A", date(2024, 1, 2), 1)
    sheet = w.sheet(universe={"static": {"entities": ["A"], "selected_at": "2024-01-03T23:30:00Z"}})
    rule = UniverseRule.from_sheet(sheet, InstrumentBook.from_sheet(sheet), PointInTimeView(w.catalog(), END))
    assert [d.code for d in rule.disclosures] == ["survivorship_static"]


def test_stale_counts_on_session_ordinals_fast():
    import time

    p, cal = DelistingPolicy(5, -0.30, 0.0), TradingCalendar("XNYS")
    t0 = time.perf_counter()
    for _ in range(20_000):
        p.is_stale(cal, date(2008, 1, 2), date(2024, 6, 3))
    assert time.perf_counter() - t0 < 0.5
    assert p.is_stale(cal, date(2008, 1, 2), date(2024, 6, 3))


def test_stale_mask_matches_is_stale():
    from datetime import timedelta

    import numpy as np

    from quant_lab.backtest.universe import DelistingPolicy
    from quant_lab.pit.calendar import TradingCalendar

    cal = TradingCalendar("XNYS")
    marks = [date(2024, 1, 2) + timedelta(days=k) for k in range(60)]  # sessions and non-sessions
    arr = np.array(marks + [None], dtype="datetime64[D]")
    for stale in (0, 1, 5, 30):
        pol = DelistingPolicy(stale_sessions=stale)
        for s in (date(2024, 1, 2), date(2024, 1, 15), date(2024, 2, 20), date(2024, 3, 1)):
            want = [m < s and pol.is_stale(cal, m, s) for m in marks] + [False]
            assert pol.stale_mask(cal, arr, s).tolist() == want
