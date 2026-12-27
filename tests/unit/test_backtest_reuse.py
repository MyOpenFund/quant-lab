"""A name that prints again after reuse_after_sessions is a new instrument; shorter gaps reverse the delisting."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pytest

from backtest_world import World, close_at
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.backtest.instruments import FirstMark, InstrumentBook, MarkTracker, NewMark
from quant_lab.backtest.market import MarketReader
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView

CAL = TradingCalendar("XNYS")
START, END = date(2024, 1, 2), date(2024, 12, 31)
LAST = date(2024, 3, 1)  # A's last print before the gap
DAYS = CAL.sessions_in_range(START - timedelta(days=30), END)


def resume_day(between: int) -> date:
    """The session with ``between`` sessions strictly between it and ``LAST``."""
    return DAYS[DAYS.index(LAST) + between + 1]


def gap_world(between: int | None, *, resume_price: float = 50.0, late_old_row: bool = False) -> World:
    """A rises to ``LAST``, prints nothing for ``between`` sessions, then prints flat at ``resume_price`` (never
    again with ``between=None``); B is flat throughout, so a resumed A held flat earns nothing."""
    w = World(("A", "B"), start=START, end=END)
    back = resume_day(between) if between is not None else None
    for i, d in enumerate(DAYS):
        w.price("B", d, 100.0)
        if d <= LAST:
            w.price("A", d, 100.0 * 1.001**i)
        elif back is not None and d >= back:
            w.price("A", d, resume_price)
    if late_old_row and back is not None:
        later = DAYS[DAYS.index(back) + 3]
        w.price(
            "A", DAYS[DAYS.index(LAST) + 2], 99.0, known=close_at(later)
        )  # a row of the old life, typed late
    return w


def sheet(w: World, kinds=None, **delisting):
    over = (
        {"universe": {"static": {"entities": list(w.entities)}, "delisting": delisting}} if delisting else {}
    )
    if kinds is not None:
        over["kinds"] = kinds
    return w.sheet(
        signal={"model": {"name": "constant", "version": "1", "params": {}}},
        portfolio={"score": {}, "long_only": True},
        schedule={"weekly": "tue"},
        evaluation={"lookahead_check": "off"},
        **over,
    )


def run_quiet(w: World, kinds=None, **delisting):
    return run_backtest(
        sheet(w, kinds, **delisting), w.catalog(), options=RunOptions(lookahead=False, statistic=False)
    )


def disclosure(res, code):
    return {d.code: d for d in res.disclosures}.get(code)


def test_a_reused_ticker_books_no_gain():
    """At 7beb545 the resumed price (50 against about 106) was booked as the delisted holding's reversal."""
    reused = run_quiet(gap_world(80))
    never = run_quiet(gap_world(None))
    np.testing.assert_allclose(reused.equity["attribution"].to_numpy(), never.equity["attribution"].to_numpy(),
                               rtol=0, atol=1e-12)  # fmt: skip
    d = disclosure(reused, "prices_resumed_as_new")
    assert d is not None and d.count == 1 and "A" in d.message
    assert disclosure(reused, "delisting_reversed") is None and reused.counters.get("reversals", 0) == 0


@pytest.mark.parametrize(("between", "new"), [(59, False), (60, True)])
def test_reuse_boundary(between, new):
    r = run_quiet(gap_world(between))
    got = (r.counters.get("prices_resumed_as_new", 0), r.counters.get("reversals", 0))
    assert got == ((1, 0) if new else (0, 1))


def test_the_bound_is_the_sheet_parameter():
    r = run_quiet(gap_world(30), reuse_after_sessions=30)
    assert r.counters.get("prices_resumed_as_new", 0) == 1


def test_a_resume_within_the_bound_reverses_and_discloses():
    r = run_quiet(gap_world(10, resume_price=106.0))
    d = disclosure(r, "delisting_reversed")
    assert d is not None and d.count == 1 and "booked back" in d.message
    assert r.counters["reversals"] == 1


def test_a_late_row_of_the_old_life_is_counted_not_booked():
    r = run_quiet(gap_world(70, late_old_row=True))
    assert r.counters["late_after_reuse"] == 1


def _tracker_events(w: World):
    s = sheet(w)
    book = InstrumentBook.from_sheet(s)
    return MarkTracker(book).advance(PointInTimeView(w.catalog(), close_at(END)), None, until=END)


def test_the_tracker_restarts_with_a_first_mark():
    a = [e for e in _tracker_events(gap_world(60)) if e.entity == "A"]
    back = resume_day(60)
    assert [type(e).__name__ for e in a if e.session == back] == ["FirstMark"]
    a = [e for e in _tracker_events(gap_world(59)) if e.entity == "A"]
    assert [type(e).__name__ for e in a if e.session == resume_day(59)] == ["NewMark"]


def _market(w: World, at: date, n: int, kinds=None):
    s = sheet(w, kinds)
    book = InstrumentBook.from_sheet(s)
    view = PointInTimeView(w.catalog(), close_at(at))
    return MarketReader(view, book, book.calendar).total_return(["A"], n)["A"]


def test_models_see_no_growth_across_a_reuse_gap():
    for between, fresh in ((70, True), (10, False)):
        back = resume_day(between)
        at = DAYS[DAYS.index(back) + 5]
        tr = _market(gap_world(between), at, between + 12)
        r = tr / tr.shift(1)
        if fresh:
            assert math.isnan(r.loc[back]) and tr.loc[back] == pytest.approx(1.0)
            assert tr.loc[:LAST].isna().all()  # the old life is another instrument
            assert r.loc[back:].iloc[1:].notna().all()
        else:
            assert r.loc[back] == pytest.approx(50.0 / (100.0 * 1.001 ** DAYS.index(LAST)))


def test_models_and_the_tracker_agree_after_a_reuse():
    w = gap_world(70, resume_price=50.0)
    for i, d in enumerate(DAYS):  # the new life moves
        if d > resume_day(70):
            w.rows = [r for r in w.rows if not (r["entity"] == "A" and r["valid_date"] == d)]
            w.price("A", d, 50.0 * 1.002 ** (i - DAYS.index(resume_day(70))))
    at = DAYS[DAYS.index(resume_day(70)) + 10]
    tr = _market(w, at, 90)
    market = (tr / tr.shift(1)).dropna()
    tracked = {e.session: e.growth for e in _tracker_events(w) if e.entity == "A" and isinstance(e, NewMark)}
    first = [e.session for e in _tracker_events(w) if e.entity == "A" and isinstance(e, FirstMark)]
    assert first[-1] == resume_day(70) and resume_day(70) not in market.index
    for s, g in market.items():
        assert g == pytest.approx(tracked[s], rel=1e-12)


def test_reuse_world_journal_checks_with_data(tmp_path):
    from test_backtest_reference import constant, run_sheet, write_run_dir

    from quant_lab.backtest.journal import check_journal

    path = constant(gap_world(80), tmp_path / "data")
    res = run_sheet(path)
    assert res.counters.get("prices_resumed_as_new") == 1
    c = check_journal(write_run_dir(tmp_path / "run", res, path), sheet_path=path, with_data=True)
    assert c.ok, {k: v for k, v in c.checks.items() if not v.ok}


# --- actions of the new life, arrival order, the bound's choice, implausible growths -----------------------

ACTIONS = {"stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "dividends": "dividends",
                     "splits": "splits"}}  # fmt: skip


def action_world(kind: str, between: int = 70, known_in_gap: bool = True) -> World:
    """A resumes after ``between`` sessions; 8 sessions later an action takes effect: a 1-for-10 consolidation
    (price x10, no gain) or a special dividend of 5 (price 50 -> 45, no loss), announced in the gap or after."""
    w = World(("A", "B"), start=START, end=END)
    li = DAYS.index(LAST)
    back, ex = li + between + 1, li + between + 9
    for i, d in enumerate(DAYS):
        w.price("B", d, 100.0)
        if i <= li:
            w.price("A", d, 100.0)
        elif i >= back:
            w.price("A", d, (5.0 if i < ex else 50.0) if kind == "split" else (50.0 if i < ex else 45.0))
    known = close_at(DAYS[back - 10]) if known_in_gap else close_at(DAYS[back + 2])
    if kind == "split":
        w.split("A", DAYS[ex], 0.1, known=known)
    else:
        w.dividend("A", DAYS[ex], 5.0, known=known)
    return w


@pytest.mark.parametrize("kind", ["split", "dividend"])
@pytest.mark.parametrize("known_in_gap", [True, False])
def test_an_action_announced_in_the_gap_survives_the_restart(kind, known_in_gap):
    w = action_world(kind, known_in_gap=known_in_gap)
    ex = DAYS[DAYS.index(LAST) + 70 + 9]
    growth = {e.session: e.growth for e in _tracker_events_k(w) if e.entity == "A" and isinstance(e, NewMark)}
    assert growth[ex] == pytest.approx(1.0)  # 5 x 10 = 50, or 45 + 5 = 50
    at = DAYS[DAYS.index(ex) + 3]
    tr = _market(w, at, 20, kinds=ACTIONS)
    assert (tr / tr.shift(1)).loc[ex] == pytest.approx(1.0)
    r = run_quiet(w, ACTIONS)
    assert r.equity["attribution"].iloc[-1] == pytest.approx(r.equity["attribution"].iloc[0] * 0.85, rel=2e-2)


def _tracker_events_k(w: World, kinds=ACTIONS, **delisting):
    book = InstrumentBook.from_sheet(sheet(w, kinds, **delisting))
    return MarkTracker(book).advance(PointInTimeView(w.catalog(), close_at(END)), None, until=END)


def test_the_reader_decides_restarts_in_arrival_order():
    """A 70-session hole the vendor fills 5 sessions after the resume: the tracker restarted on arrival (the late
    rows are the old life's, counted), and so does the reader at every view after it."""
    w = World(("A", "B"), start=START, end=END)
    li = DAYS.index(LAST)
    back = li + 71
    for i, d in enumerate(DAYS):
        w.price("B", d, 100.0)
        if i <= li:
            w.price("A", d, 100.0)
        elif i >= back:
            w.price("A", d, 20.0 * 1.001 ** (i - back))
        else:
            w.price("A", d, 100.0 - 80.0 * (i - li) / (back - li), known=close_at(DAYS[back + 5]))
    firsts = [e.session for e in _tracker_events_k(w, None) if e.entity == "A" and isinstance(e, FirstMark)]
    assert firsts[-1] == DAYS[back]
    for off in (2, 8):
        tr = _market(w, DAYS[back + off], 100)
        assert tr.loc[DAYS[back]] == pytest.approx(1.0) and tr.loc[: DAYS[back - 1]].isna().all()
    r = run_quiet(w)
    assert r.counters["late_after_reuse"] == 70
    d = disclosure(r, "late_after_reuse")
    assert d is not None and d.count == 70


def test_resume_beyond_bound_reverse_books_the_reversal():
    kinds = {"stock": {**ACTIONS["stock"], "resume_beyond_bound": "reverse"}}
    w = gap_world(80, resume_price=106.0)
    r = run_quiet(w, kinds)
    assert r.counters.get("prices_resumed_as_new", 0) == 0 and r.counters["reversals"] == 1
    assert [type(e).__name__ for e in _tracker_events_k(w, kinds) if e.entity == "A" and e.session == resume_day(80)] == [
        "NewMark"]  # fmt: skip


def test_a_held_name_resumed_as_new_discloses_the_amount_not_booked_back():
    r = run_quiet(gap_world(80, resume_price=106.0))
    d = disclosure(r, "prices_resumed_as_new")
    assert "held" in d.message and "not booked back" in d.message and "%" in d.message


def test_an_implausible_growth_is_disclosed():
    """A reused ticker inside the bound books another company's price (x20 after 30 sessions): disclosed."""
    r = run_quiet(gap_world(30, resume_price=20 * 106.0))
    d = disclosure(r, "implausible_growth")
    assert d is not None and d.count == 1 and "A" in d.message and str(resume_day(30)) in d.message
    split = gap_world(None)
    li = DAYS.index(LAST)
    split.rows = [x for x in split.rows if not (x["entity"] == "A" and x["valid_date"] > LAST)]
    for i in range(li + 1, li + 20):
        split.price("A", DAYS[i], 100.0 * 1.001**li / 10.0)
    split.split("A", DAYS[li + 1], 10.0, known=close_at(DAYS[0]))
    assert disclosure(run_quiet(split, ACTIONS), "implausible_growth") is None  # a split explains the move


def test_reuse_must_leave_one_session_after_stale():
    from quant_lab.backtest.sheet import parse_sheet
    from quant_lab.errors import QuantLabError

    d = sheet(gap_world(10)).model_dump(mode="json", by_alias=True)
    d["universe"]["delisting"] = {"stale_sessions": 5, "reuse_after_sessions": 6}
    with pytest.raises(QuantLabError) as e:
        parse_sheet(d)
    assert "reuse_not_after_stale" in {p.code for p in e.value.problems}
    d["universe"]["delisting"]["reuse_after_sessions"] = 7
    parse_sheet(d)


def _short_world(between: int) -> World:
    """A rises, B falls (shorted by momentum); B stops at LAST and resumes after ``between`` sessions."""
    w = World(("A", "B"), start=START, end=END)
    li = DAYS.index(LAST)
    for i, d in enumerate(DAYS):
        w.price("A", d, 100.0 * 1.002**i)
        if i <= li or i > li + between:
            w.price("B", d, 100.0 * 0.998**i)
    return w


@pytest.mark.parametrize(("between", "reversals"), [(10, 1), (70, 0)])
def test_a_short_reversal_is_bounded_too(between, reversals):
    s = _short_world(between).sheet(
        signal={"model": {"name": "momentum", "version": "1", "params": {"lookback": 5, "skip": 0}}},
        portfolio={"quantile": {"n": 2, "long": "top", "short": "bottom"}},
        evaluation={"lookahead_check": "off"},
    )
    r = run_backtest(s, _short_world(between).catalog(), options=RunOptions(lookahead=False, statistic=False))
    assert r.counters.get("reversals", 0) == reversals and r.counters["delistings"] >= 1


def test_next_period_returns_end_the_old_life_in_its_exit():
    from quant_lab.backtest.inference import next_period_returns

    r = run_quiet(gap_world(80))
    npr = next_period_returns(r)["A"]
    assert npr.attrs["delisted"] >= 1 or next_period_returns(r).attrs["delisted"] >= 1
    first = resume_day(80)
    exits = [k for k, v in npr.items() if not math.isnan(v) and v < -0.25]
    assert len(exits) == 1  # the old life's exit, -30 % with what the window booked
    fills = [d.at.date() for d in r.decisions]
    after_exit = [k for k in npr.index if k > exits[0] and fills[k] < first]
    assert after_exit and npr.loc[after_exit].isna().all()  # NaN up to the new first mark
    assert npr.loc[[k for k in npr.index if fills[k] > first][1:]].notna().any()


# --- tracker = reader on random worlds (a regression of the restart that dropped the new life's actions) ------


def _random_world(seed: int, basis: str):
    import random

    rnd = random.Random(seed)
    w = World(("A", "B", "C"), start=START, end=END)
    lo, hi = DAYS.index(date(2024, 2, 1)), DAYS.index(date(2024, 9, 30))
    for e in ("A", "B", "C"):
        p, lag = 100.0, rnd.choice([0, 0, 1, 2])
        skip: set[int] = set()
        for _ in range(rnd.randint(1, 4)):
            s0 = rnd.randint(lo, hi)
            skip |= set(range(s0, s0 + rnd.choice([1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 20])))
        for i in range(lo - 10, hi):
            p *= math.exp(rnd.gauss(0, 0.02))
            if i not in skip:
                w.price(e, DAYS[i], round(p, 4), known=close_at(DAYS[i + lag]) if lag else None)
        for _ in range(rnd.randint(2, 6)):
            dd = DAYS[lo] + timedelta(days=rnd.randint(0, (DAYS[hi] - DAYS[lo]).days))
            kn = close_at(DAYS[max(0, DAYS.index(max(x for x in DAYS if x <= dd)) - rnd.randint(1, 5))])
            if rnd.random() < 0.5:
                w.dividend(e, dd, round(rnd.uniform(0.2, 3), 2), known=kn)
            else:
                w.split(e, dd, rnd.choice([2.0, 0.5, 3.0, 1.5]), known=kn)
    return w, {"stock": {**ACTIONS["stock"], "dividend_basis": basis}}, lo, hi


def _disagreements(seed: int, basis: str, world=None) -> int | None:
    from quant_lab.errors import QuantLabError

    w, kinds, lo, hi = world if world is not None else _random_world(seed, basis)
    s = sheet(w, kinds, stale_sessions=3, reuse_after_sessions=8)
    cat, trk, after, state, bad = w.catalog(), MarkTracker(InstrumentBook.from_sheet(s)), None, {}, 0
    try:
        for i in range(lo - 5, hi + 15):
            t = close_at(DAYS[i])
            view = PointInTimeView(cat, t)
            for ev in trk.advance(view, after, until=END):
                st = state.setdefault(ev.entity, {})
                if isinstance(ev, FirstMark):
                    st[ev.session] = "F"
                elif isinstance(ev, NewMark):
                    st[ev.session] = ev.growth
                else:
                    st["corrected"] = True
            after = t
            book = InstrumentBook.from_sheet(s)
            book._class_of.update(trk.book._class_of)
            tr = MarketReader(view, book, book.calendar).total_return(list(w.entities), 40)
            for e in w.entities:
                st = state.get(e, {})
                if "corrected" in st:
                    continue
                g = tr[e] / tr[e].shift(1)
                for sess in g.index[1:]:
                    got, want = g.loc[sess], st.get(sess)
                    if math.isnan(got):
                        continue
                    ok = abs(got - 1) < 1e-9 if want in (None, "F") else abs(got / want - 1) < 1e-9
                    bad += not ok
    except QuantLabError:
        return None
    return bad


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(4))
def test_tracker_and_reader_agree_on_random_worlds(seed):
    for basis in ("post_split", "pre_split"):
        assert _disagreements(seed, basis) in (0, None)


@pytest.mark.slow
def test_tracker_and_reader_agree_on_forty_random_worlds():
    out = [_disagreements(seed, basis) for seed in range(40) for basis in ("post_split", "pre_split")]
    assert all(x in (0, None) for x in out) and sum(x is not None for x in out) >= 40


def test_a_carried_order_never_fills_on_the_new_instrument():
    """A's order of a Tuesday decision is carried (its Wednesday print never comes), A then prints nothing for 70
    sessions and resumes as a new instrument: the carried order is cancelled stale, never filled on the new
    company; only an order of a decision after the resume trades A again."""
    w = World(("A", "B"), start=START, end=END)
    tue = next(d for d in DAYS if d >= date(2024, 2, 27) and d.weekday() == 1)
    li = DAYS.index(tue)
    back = DAYS[li + 71]
    for i, d in enumerate(DAYS):
        w.price("B", d, 100.0)
        if i <= li:
            w.price("A", d, 100.0 * 1.001**i)
        elif d >= back:
            w.price("A", d, 50.0)
    s = w.sheet(
        signal={"model": {"name": "constant", "version": "1", "params": {}}},
        portfolio={"score": {}, "long_only": True},
        schedule={"weekly": "tue"},
        evaluation={"lookahead_check": "off"},
    )
    r = run_backtest(s, w.catalog(), options=RunOptions(lookahead=False, statistic=False))
    assert r.counters.get("orders_carried", 0) >= 1 and r.counters.get("prices_resumed_as_new") == 1
    trades = [t for rec in r.intervals for t in rec.trades if t.entity == "A"]
    for t in trades:
        if t.session >= back:
            assert t.decision_at.date() >= back, t  # placed after the resume, not carried across it
    cancels = [c for rec in r.intervals for c in rec.cancelled if c[0] == "A" and c[1] == "stale"]
    assert cancels and all(c[2].date() < back for c in cancels)


# --- the first-known read is a logged, point-in-time read ------------------------------------------------------


def _fk_world():
    from backtest_world import MemSeries
    from quant_lab.sources.registry import Catalog

    w = gap_world(10)
    early, late = close_at(DAYS[40]), close_at(DAYS[60])
    rows = [dict(r) for r in w.rows if r["entity"] == "A" and r["valid_date"] <= DAYS[40]]
    for r in rows:
        r["series_id"], r["known_at"] = "members", late  # a table known only later
        r["observed_at"] = min(r["observed_at"], late)
    sk = Catalog({"mkt": MemSeries(w.rows + rows, name="mkt", system_knowledge={"members": "ex post list"})})
    return w, sk, early, late


def test_first_known_is_logged_like_panel():
    w, _, early, _ = _fk_world()
    view = PointInTimeView(w.catalog(), early)
    out = view.panel_first_known("mkt", "close", entities=["A"], start=DAYS[30], end=DAYS[40])
    log = [r for r in view.access_log if r.method == "panel_first_known"]
    assert len(log) == 1 and log[0].n_items == int((out.to_numpy() != np.iinfo("int64").max).sum()) > 0
    assert log[0].max_known_at <= early


def test_first_known_on_a_system_knowledge_table_is_disclosed_and_never_after_as_of():
    _, sk, early, _late = _fk_world()
    view = PointInTimeView(sk, early)
    out = view.panel_first_known("mkt", "members", entities=["A"], start=DAYS[0], end=DAYS[40])
    assert out.size and int(out.to_numpy().max()) <= int(
        np.datetime64(early.replace(tzinfo=None), "ns").view("int64")
    )
    assert any("members" in x for x in view.ex_post_metadata)


def test_the_reader_s_first_known_read_enters_the_journal_fingerprint():
    from quant_lab.backtest.journal import _reads

    w, _, early, _ = _fk_world()
    view = PointInTimeView(w.catalog(), early)
    book = InstrumentBook.from_sheet(sheet(w))
    MarketReader(view, book, book.calendar).total_return(["A", "B"], 10)
    log = view.access_log
    assert "panel_first_known" in {r.method for r in log}
    with_fk = _reads(log, early, frozenset(), frozenset({("mkt", "close")}))[2]
    without = _reads([r for r in log if r.method != "panel_first_known"], early, frozenset(),
                     frozenset({("mkt", "close")}))[2]  # fmt: skip
    assert with_fk != without


def test_the_implausible_bound_is_a_sheet_field():
    w = gap_world(30, resume_price=3 * 106.0)
    assert disclosure(run_quiet(w), "implausible_growth") is None  # x3 is within the default x5
    assert disclosure(run_quiet(w, implausible_growth=2.0), "implausible_growth").count == 1


def _holes_world(seed: int, mode: str = "new_instrument"):
    """Returns of three names with holes never filled, repaired after the resume, or printed with a long lag."""
    import random

    rnd = random.Random(1000 + seed)
    w = World(("A", "B", "C"), start=START, end=END)
    lo, hi = DAYS.index(date(2024, 2, 1)), DAYS.index(date(2024, 9, 30))
    for e in ("A", "B", "C"):
        lag = rnd.choice([0, 0, 1, 2, 4])
        skip: dict[int, tuple[str, int]] = {}
        for _ in range(rnd.randint(1, 4)):
            s0, n = rnd.randint(lo, hi), rnd.choice([1, 3, 6, 8, 9, 10, 12, 20, 30])
            fate = rnd.choice(["never", "never", "repair", "longlag"])
            for i in range(s0, s0 + n):
                skip[i] = (fate, s0 + n + rnd.randint(0, 6))
        for i in range(lo - 10, hi):
            rnd.gauss(0, 0.02)  # the price path's draw, kept so the seed gives the world it was found on
            val = round(rnd.gauss(0, 0.02), 5)
            if i in skip:
                fate, at = skip[i]
                if fate == "never":
                    continue
                k = at if fate == "repair" else i + rnd.randint(5, 14)
                w.ret(e, DAYS[i], val, known=close_at(DAYS[min(k, len(DAYS) - 1)]))
                continue
            w.ret(e, DAYS[i], val, known=close_at(DAYS[i + lag]) if lag else None)
    kinds = {"stock": {"kind": "return", "source": "mkt", "currency": "USD", "returns": "returns",
                       "resume_beyond_bound": mode}}  # fmt: skip
    return w, kinds, lo, hi


def test_the_reader_judges_a_restart_whose_previous_print_is_before_its_window():
    """A world where a name's print before a restart falls before the reader's window (seed 18): the reader judges
    the restart on prints reaching reuse sessions before its window, as the tracker did on arrival."""
    assert _disagreements(0, "post_split", world=_holes_world(18)) == 0
