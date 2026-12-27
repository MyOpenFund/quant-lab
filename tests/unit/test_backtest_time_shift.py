"""The time-shift null: the gap in decisions, the circular shift of the scores, the enumerated offsets and the
independent-shift floor."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from backtest_world import World
from null_world import no_effect_world, one_entity_world
from quant_lab.backtest import Prediction, RunOptions, nulls, run_backtest
from quant_lab.backtest.inference import registered_inference, statistic_series
from quant_lab.backtest.nulls import (
    TIME_SHIFT_EXTRA_PERIODS,
    TIME_SHIFT_MARGIN_SESSIONS,
    TIME_SHIFT_MIN_INDEPENDENT,
    ShiftGap,
    run_null,
    shift_gap,
    shift_offsets,
    shift_predictions,
)
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.stats._common import monte_carlo_p

CAL = TradingCalendar("XNYS")
EXCESS = {"quantity": "excess_return", "direction": "greater"}


def codes(disclosures) -> set[str]:
    return {x.code for x in disclosures}


@pytest.fixture(scope="module")
def one():
    w = one_entity_world(5, seed=1)
    return w, w.real()


@pytest.fixture(scope="module")
def ic6():
    w = no_effect_world(6, 2, seed=21, churn=0.2)
    return w, w.real()


@pytest.fixture(scope="module")
def excess5():
    w = no_effect_world(5, 2.2, seed=22, cost_bp=10.0, hypothesis=EXCESS,
                        portfolio={"threshold": {"long_above": 0.0, "short_below": 0.0}})  # fmt: skip
    return w, w.real()


class _Spy:
    def __init__(self):
        self.calls = 0


@pytest.fixture
def spy_run(monkeypatch):
    spy = _Spy()
    orig = nulls.run_backtest

    def counted(*a, **k):
        spy.calls += 1
        return orig(*a, **k)

    monkeypatch.setattr(nulls, "run_backtest", counted)
    return spy


# --- the gap --------------------------------------------------------------------------------------------------


def test_gap_in_decisions():  # momentum lookback 126, horizon 0, weekly: (126 + 20) / 5 sessions -> 30, + 1
    w = World(("A", "B", "C"), start=date(2024, 1, 2), end=date(2024, 12, 31))
    for d in CAL.sessions_in_range(date(2023, 1, 3), date(2024, 12, 31)):
        for i, e in enumerate("ABC"):
            w.price(e, d, 100.0 + i + d.toordinal() % (7 + i))
    s = w.sheet(signal={"model": {"name": "momentum", "version": "1", "params": {"lookback": 126, "skip": 0}}},
                evaluation={"lookahead_check": "off"})  # fmt: skip
    real = run_backtest(s, w.catalog(), options=RunOptions(ledger=False))
    g = shift_gap(s, real)
    assert isinstance(g, ShiftGap) and TIME_SHIFT_MARGIN_SESSIONS == 20
    assert TIME_SHIFT_EXTRA_PERIODS == 1  # ceil(146 / 5) = 30, plus the statistic's own period
    assert (g.g_sessions, g.sessions_per_decision, g.g_decisions) == (146, 5.0, 31)


def test_gap_monthly_one_entity(one):  # lookback 0, horizon 0, monthly: ceil(20 / 21) = 1, + 1
    w, real = one
    g = shift_gap(w.sheet, real)
    assert g.g_sessions == 20 and 20 <= g.sessions_per_decision <= 23 and g.g_decisions == 2


def test_gap_covers_the_statistics_return_window(one):
    """Monthly, lookback 0: the nearest wrapped offset T_d - g gives decision k the score of decision k + g. The
    return the statistic pairs with decision k runs from its fill f_k to the next fill f_{k+1}; with g = 1 the
    source decision k + 1 falls inside that window (before f_{k+1}: fill lag) at every decision, with the extra
    period never."""
    from quant_lab.backtest.inference import _calendar, _fill_sessions

    w, real = one
    cal = _calendar(real, None)
    t = [d.session for d in real.decisions]
    f = _fill_sessions(real, cal)
    D = len(t)

    def overlaps(g: int) -> int:  # the source score's session at or before the end of the return window
        return sum(1 for k in range(D - 1 - g) if t[k + g] <= f[k + 1])

    g = shift_gap(w.sheet, real).g_decisions
    assert overlaps(g - TIME_SHIFT_EXTRA_PERIODS) == D - 1 - (g - TIME_SHIFT_EXTRA_PERIODS)  # every decision
    assert overlaps(g) == 0


def test_shift_offsets():
    assert list(shift_offsets(1, 5)) == [1, 2, 3, 4]
    assert list(shift_offsets(4, 100)) == list(range(4, 97))
    assert list(shift_offsets(3, 5)) == []  # [3, 2] is empty
    assert 0 not in shift_offsets(1, 50) and 50 not in shift_offsets(1, 50)


# --- the shift ------------------------------------------------------------------------------------------------


def test_shift_is_circular_and_universe_restricted(ic6):
    _w, real = ic6
    T_d = len(real.decisions)
    universe = {dl["decision"]: set(dl["universe"]) for dl in real.decision_lines}
    left = 0
    for o in (3, 17):
        p = shift_predictions(real, o)
        assert set(p) == set(real.predictions)
        for d, pd_ in p.items():
            src = real.predictions[(d - o) % T_d].scores
            assert set(pd_.scores) == universe[d]  # kept only for the decision's universe
            for e, v in pd_.scores.items():
                if e in src:
                    assert v == src[e] or (math.isnan(v) and math.isnan(src[e]))
                else:  # absent at the source decision
                    assert math.isnan(v)
            left += len(set(src) - universe[d])
    assert left > 0  # some names of the source decision are outside the target's universe


def test_shift_is_circular_over_a_partial_span():
    """Several names, the first 3 decisions without any score (a warm-up): the shift runs over the span."""
    w = no_effect_world(6, 2, seed=24, churn=0.2)
    w.scores[:3] = np.nan
    real = w.real()
    s0, s1 = 3, len(real.decisions) - 1
    L = s1 - s0 + 1
    universe = {dl["decision"]: set(dl["universe"]) for dl in real.decision_lines}
    p = shift_predictions(real, 4)
    for d, pd_ in p.items():
        if d < s0:
            assert pd_ == real.predictions[d]
            continue
        src = real.predictions[s0 + (d - s0 - 4) % L].scores
        assert set(pd_.scores) == universe[d]
        for e, v in pd_.scores.items():
            assert (v == src[e]) if e in src and math.isfinite(src[e]) else math.isnan(v)


def test_one_entity_shift_is_a_roll(one):
    _w, real = one
    x = np.array([real.predictions[d].scores["A"] for d in range(len(real.decisions))])
    for o in (1, 7, len(x) - 1):
        p = shift_predictions(real, o)
        assert np.array_equal([p[d].scores["A"] for d in range(len(x))], np.roll(x, o))


def test_shift_span_excludes_the_warm_up():
    """Leading decisions without any finite score (a warm-up) keep their real predictions; the circular shift
    runs over the span of scored decisions [OURS]."""
    w = one_entity_world(5, seed=3, lead_nan=6)
    real = w.real()
    D = len(real.decisions)
    x = np.array([real.predictions[d].scores["A"] for d in range(D)])
    p = shift_predictions(real, 5)
    got = np.array([p[d].scores["A"] for d in range(D)])
    assert np.isnan(got[:6]).all()
    assert np.array_equal(got[6:], np.roll(x[6:], 5))
    rep = run_null(w.sheet, w.catalog, real, kind="time_shift")
    disc = {x.code: x for x in rep.disclosures}
    assert disc["shift_span"].count == 6
    g = shift_gap(w.sheet, real).g_decisions
    assert [d.label for d in rep.draws_detail] == [f"offset:{o}" for o in range(g, D - 6 - g + 1)]
    assert rep.n_nan == 0  # no draw got a hole from the warm-up


def test_skipped_decision_replays_empty():
    w = World(("A", "B"), start=date(2024, 1, 2), end=date(2024, 6, 28))
    for d in CAL.sessions_in_range(date(2023, 12, 1), date(2024, 6, 28)):
        w.price("A", d, 100.0)
        w.price("B", d, 500.0 if d >= date(2024, 2, 20) else 100.0)
    s = w.sheet(signal={"model": {"name": "constant", "version": "1", "params": {}}},
                portfolio={"quantile": {"n": 2, "long": "top", "short": "bottom"}},
                cash={"financing_spread_bp": 0.0}, evaluation={"lookahead_check": "off"},
                hypothesis=EXCESS)  # fmt: skip
    cat = w.catalog()
    first = run_backtest(s, cat, options=RunOptions(ledger=False, statistic=False))
    replay = {dl["decision"]: Prediction({"A": 1.0, "B": -1.0}) for dl in first.decision_lines}
    real = run_backtest(s, cat, options=RunOptions(replay=replay, prepared=first.prepared, ledger=False))
    skipped = [dl["decision"] for dl in real.decision_lines if dl["skipped"]]
    assert skipped
    p = shift_predictions(real, 2)
    assert all(p[d] == Prediction({}) for d in skipped)
    live = [dl["decision"] for dl in real.decision_lines if not dl["skipped"]]
    # the skips come last (equity depleted): the scored span ends before them, so no source is a skipped decision
    assert max(live) < min(skipped)
    assert all(p[d].scores == real.predictions[(d - 2) % len(live)].scores for d in live)


def test_skipped_source_inside_the_span_gives_nan():
    from types import SimpleNamespace

    path = {d: Prediction({"A": float(d), "B": float(-d)}) for d in range(6)}
    path[2] = Prediction({})
    lines = [{"decision": d, "skipped": "equity_depleted" if d == 2 else None, "universe": ("A", "B")}
             for d in range(6)]  # fmt: skip
    p = shift_predictions(SimpleNamespace(predictions=path, decision_lines=lines), 1)
    assert p[2] == Prediction({})  # the skipped target replays empty
    assert all(math.isnan(v) for v in p[3].scores.values())  # its source is the skipped decision
    assert p[0].scores == {"A": 5.0, "B": -5.0} and p[4].scores == {"A": 3.0, "B": -3.0}


# --- the runner -----------------------------------------------------------------------------------------------


def test_offsets_enumerated_and_bounded(ic6):
    w, real = ic6
    g = shift_gap(w.sheet, real).g_decisions
    T_d = len(real.decisions)
    rep = run_null(w.sheet, w.catalog, real, kind="time_shift", draws=None)
    assert rep.status == "done" and rep.kind == "time_shift"
    assert [d.label for d in rep.draws_detail] == [f"offset:{o}" for o in range(g, T_d - g + 1)]
    assert [d.draw for d in rep.draws_detail] == list(range(g, T_d - g + 1))
    assert rep.draws == T_d - 2 * g + 1 and rep.n_independent == T_d // g
    stats = [d.statistic for d in rep.draws_detail]
    assert rep.p == monte_carlo_p(stats, rep.observed, "positive")[0]
    hits = sum(1 for s in stats if s >= rep.observed)
    assert rep.p == pytest.approx((1 + hits) / (1 + len(stats)))
    assert rep.mc_se is None  # an enumeration, not a Monte Carlo
    json.dumps(rep.to_dict(), allow_nan=False)


def test_not_enough_independent_shifts():  # weekly, 1 year: T_d about 52, g = 5 -> 10 < 20
    w = no_effect_world(10, 1, seed=23)
    real = w.real()
    g = shift_gap(w.sheet, real).g_decisions
    assert g == 5 and len(real.decisions) // g < TIME_SHIFT_MIN_INDEPENDENT
    rep = run_null(w.sheet, w.catalog, real, kind="time_shift")
    assert rep.status == "not_enough_data" and rep.draws_detail == [] and math.isnan(rep.p)
    assert rep.n_independent == len(real.decisions) // g


def test_too_few_offsets_with_a_t(one, monkeypatch):  # the enumeration needs 20 finite draws
    w, real = one
    orig = nulls._shift_draw

    def mostly_nan(pl, o):
        x = orig(pl, o)
        return x if o < 2 + 19 else replace(x, statistic=math.nan)  # offsets 2..20: 19 finite

    monkeypatch.setattr(nulls, "_shift_draw", mostly_nan)
    rep = run_null(w.sheet, w.catalog, real, kind="time_shift")
    assert rep.n_used == 19 and rep.status == "not_enough_data" and math.isnan(rep.p)
    assert {x.code: x.count for x in rep.disclosures}["shift_too_few_finite"] == 19


def test_too_few_offsets(monkeypatch):  # T_d 20 and g 1 give 20 independent shifts but 19 offsets
    w = one_entity_world(2, seed=5, lead_nan=4)
    real = w.real()
    assert len(real.decisions) == 24
    monkeypatch.setattr(nulls, "shift_gap", lambda s, r: ShiftGap(20, 1, 21.0))
    rep = run_null(w.sheet, w.catalog, real, kind="time_shift")
    assert rep.n_independent == 20 and rep.status == "not_enough_data" and rep.draws_detail == []


def test_run_null_uses_shift_gap(
    tmp_path, ic6, monkeypatch
):  # no offset below g, in the report or checkpoint
    w, real = ic6
    g = shift_gap(w.sheet, real).g_decisions
    assert g > 1
    ck = tmp_path / "a.jsonl"
    rep = run_null(w.sheet, w.catalog, real, kind="time_shift", checkpoint=ck)
    drawn = [json.loads(x)["draw"] for x in ck.read_text().splitlines()[1:]]
    assert min(d.draw for d in rep.draws_detail) == g and min(drawn) == g
    monkeypatch.setattr(nulls, "shift_gap", lambda s, r: ShiftGap(15, 3, 5.0))  # another g: the one used
    rep = run_null(w.sheet, w.catalog, real, kind="time_shift")
    assert (
        min(d.draw for d in rep.draws_detail) == 3
        and max(d.draw for d in rep.draws_detail) == len(real.decisions) - 3
    )


def test_one_entity_signal_link_uses_ah_without_rerun(one, spy_run):
    w, real = one
    rep = run_null(w.sheet, w.catalog, real, kind="time_shift")
    real_ah_t = registered_inference(w.sheet, real, real.statistic).t
    assert spy_run.calls == 0 and rep.reruns is False and rep.observed == real_ah_t
    g = shift_gap(w.sheet, real).g_decisions
    assert rep.status == "done" and rep.n_used == len(real.decisions) - 2 * g + 1
    # each offset is the AH t of the run whose scores are the shifted ones
    for d in rep.draws_detail[::11]:
        fake = replace(real, predictions=shift_predictions(real, d.draw))
        inf = registered_inference(w.sheet, fake, statistic_series(w.sheet, fake, benchmark=None))
        assert inf.method == "amihud_hurvich"
        assert d.statistic == pytest.approx(inf.t, rel=1e-12, abs=1e-12)
        assert d.estimate == pytest.approx(inf.estimate, rel=1e-12, abs=1e-15)


def test_multi_entity_signal_link_shift_needs_no_rerun(ic6, spy_run):  # 6 names, IC statistic
    w, real = ic6
    rep = run_null(w.sheet, w.catalog, real, kind="time_shift")
    assert spy_run.calls == 0 and rep.reruns is False and rep.status == "done"
    for d in rep.draws_detail[::9]:  # the fast path equals statistic_series on the shifted run
        fake = replace(real, predictions=shift_predictions(real, d.draw))
        inf = registered_inference(w.sheet, fake, statistic_series(w.sheet, fake, benchmark=None))
        assert d.statistic == pytest.approx(inf.t, rel=1e-12, abs=1e-12)
        assert d.estimate == pytest.approx(inf.estimate, rel=1e-12, abs=1e-15)


def test_stationarity_disclosed(ic6, one):
    for w, real in (ic6, one):
        rep = run_null(w.sheet, w.catalog, real, kind="time_shift")
        assert "stationarity_assumed" in codes(rep.disclosures)
    w, real = ic6  # coverage 0.8 and churn: the shifted NaN mask is not the real one
    disc = {x.code: x for x in run_null(w.sheet, w.catalog, real, kind="time_shift").disclosures}
    assert disc["shift_mask_differs"].count > 0
    w, real = one
    assert "shift_mask_differs" not in codes(
        run_null(w.sheet, w.catalog, real, kind="time_shift").disclosures
    )


@pytest.mark.slow
def test_strategy_return_reruns_every_offset(excess5, spy_run):
    w, real = excess5
    rep = run_null(w.sheet, w.catalog, real, kind="time_shift")
    assert rep.status == "done" and rep.reruns is True and spy_run.calls == rep.draws
    assert rep.p_net is not None and rep.null_turnover_mean > 0
    assert "null_gross_from_net" in codes(rep.disclosures) and "timing_not_tested" not in codes(
        rep.disclosures
    )
    # each draw is the registered t of a replay of the shifted scores
    d = rep.draws_detail[5]
    res = run_backtest(w.sheet, w.catalog, options=RunOptions(replay=shift_predictions(real, d.draw),
                       prepared=real.prepared, lookahead=False, ledger=False, statistic=False))  # fmt: skip
    assert d.statistic == pytest.approx(registered_inference(w.sheet, res, statistic_series(
        w.sheet, res, benchmark=None)).t, rel=1e-12, abs=1e-12)  # fmt: skip


def test_shifted_runs_are_internal(excess5, monkeypatch):
    w, real = excess5
    seen = []
    orig = nulls.run_backtest

    def spy(sheet, catalog, *, options):
        seen.append(options)
        return orig(sheet, catalog, options=options)

    monkeypatch.setattr(nulls, "run_backtest", spy)
    monkeypatch.setattr(nulls, "shift_offsets", lambda g, n, m=None: list(range(g, g + 3)))
    three = _with_time_shift(w, min_independent=2)  # three offsets are enough here
    real = three.real()
    seen.clear()
    w = three
    eq, preds, stat = real.equity.copy(), dict(real.predictions), real.statistic.values.copy()
    run_null(w.sheet, w.catalog, real, kind="time_shift")
    assert len(seen) == 3
    for o in seen:
        assert (o.ledger, o.statistic, o.lookahead, o.out_dir, o.inputs) == (False, False, False, None, None)
        assert o.prepared is real.prepared and o.replay is not None
    assert (
        real.equity.equals(eq) and real.predictions == preds and np.array_equal(real.statistic.values, stat)
    )


@pytest.mark.slow
@pytest.mark.parametrize("which", ["ic6", "excess5"])
def test_workers_do_not_change_offsets(which, request, monkeypatch):
    w, real = request.getfixturevalue(which)
    if which == "excess5":
        monkeypatch.setattr(nulls, "shift_offsets", lambda g, n, m=None: list(range(g, g + 6)))
        w = _with_time_shift(w, min_independent=2)
        real = w.real()
    a = run_null(w.sheet, w.catalog, real, kind="time_shift", workers=1)
    b = run_null(w.sheet, w.catalog, real, kind="time_shift", workers=2)
    assert a.draws_detail == b.draws_detail and (a.p, a.p_net) == (b.p, b.p_net) and b.workers == 2


@pytest.mark.slow
def test_checkpoint_keyed_by_offset(tmp_path, ic6):
    w, real = ic6
    ck = tmp_path / "shift.jsonl"
    a = run_null(w.sheet, w.catalog, real, kind="time_shift", checkpoint=ck)
    lines = ck.read_text().splitlines()
    assert json.loads(lines[0])["kind"] == "time_shift" and len(lines) == 1 + a.draws
    ck.write_text("\n".join(lines[:4]) + "\n")
    calls = []
    orig = nulls._one_draw

    def counted(pl, b):
        calls.append(b)
        return orig(pl, b)

    import unittest.mock as um

    with um.patch.object(nulls, "_one_draw", counted):
        b = run_null(w.sheet, w.catalog, real, kind="time_shift", checkpoint=ck)
    assert calls == [d.draw for d in a.draws_detail[3:]] and b.draws_detail == a.draws_detail
    with pytest.raises(QuantLabError, match="bad_checkpoint"):  # a relabelling checkpoint is another null
        run_null(w.sheet, w.catalog, real, kind="relabel", draws=3, checkpoint=ck)


def test_checkpoint_from_another_code_version_refused(tmp_path, monkeypatch, ic6):
    w, real = ic6
    ck = tmp_path / "shift.jsonl"
    run_null(w.sheet, w.catalog, real, kind="time_shift", checkpoint=ck)
    assert json.loads(ck.read_text().splitlines()[0])["model_code_version"]
    monkeypatch.setattr(nulls, "model_code_version", lambda m: {"source_sha256": "other"})
    with pytest.raises(QuantLabError, match="bad_checkpoint"):
        run_null(w.sheet, w.catalog, real, kind="time_shift", checkpoint=ck)


def test_torn_tail_healed(tmp_path, ic6):
    w, real = ic6
    ck = tmp_path / "shift.jsonl"
    a = run_null(w.sheet, w.catalog, real, kind="time_shift", checkpoint=ck)
    lines = ck.read_text().splitlines()
    ck.write_text("\n".join(lines[:5]) + "\n" + lines[5][:12])  # a last line cut by a kill, no newline
    b = run_null(w.sheet, w.catalog, real, kind="time_shift", checkpoint=ck)
    assert b.draws_detail == a.draws_detail
    healed = ck.read_text().splitlines()
    assert len(healed) == 1 + a.draws and all(json.loads(x) for x in healed)


def test_status_restored_and_failed_on_a_raising_offset(tmp_path, monkeypatch, ic6):
    from quant_lab.backtest.jobs import read_status, write_status

    w, real = ic6
    write_status(tmp_path, "completed", "done", 7, 7)
    seen = []
    orig = nulls.write_status

    def spy(out_dir, state, phase, *a, **k):
        seen.append((state, phase))
        return orig(out_dir, state, phase, *a, **k)

    monkeypatch.setattr(nulls, "write_status", spy)
    run_null(w.sheet, w.catalog, real, kind="time_shift", out_dir=tmp_path)
    assert ("running", "time_shift") in seen
    st = read_status(tmp_path)
    assert (st["state"], st["phase"], st["done"], st["total"]) == ("completed", "done", 7, 7)
    assert (tmp_path / "nulls" / "time_shift.jsonl").exists()

    def boom(pl, b):
        raise RuntimeError("offset broke")

    monkeypatch.setattr(nulls, "_shift_draw", boom)
    with pytest.raises(RuntimeError, match="offset broke"):
        run_null(w.sheet, w.catalog, real, kind="time_shift", out_dir=tmp_path / "other")
    st = read_status(tmp_path / "other")
    assert (st["state"], st["phase"]) == ("failed", "time_shift") and "offset broke" in st["error"]


def test_time_shift_options(ic6):
    w, real = ic6
    with pytest.raises(QuantLabError, match="bad_option"):  # every offset is enumerated: no draw count
        run_null(w.sheet, w.catalog, real, kind="time_shift", draws=50)
    with pytest.raises(QuantLabError, match="bad_option"):
        run_null(w.sheet, w.catalog, real, kind="relabel", draws=None)
    with pytest.raises(QuantLabError, match="not_yet_supported"):
        run_null(w.sheet, w.catalog, real, kind="bootstrap", draws=2)


def test_less_direction_tail():
    w = one_entity_world(5, seed=4, hypothesis={"quantity": "signal_link", "direction": "less"})
    rep = run_null(w.sheet, w.catalog, w.real(), kind="time_shift")
    assert rep.tail == "negative"
    assert rep.p == monte_carlo_p([d.statistic for d in rep.draws_detail], rep.observed, "negative")[0]


# --- the parameters, the pre-run plan and the thinned offsets -----------------------------------------------------

MA_20_200 = {"name": "moving_average", "version": "1", "params": {"fast": 20, "slow": 200}}
MOM_12_1 = {"name": "momentum", "version": "1", "params": {"lookback": 252, "skip": 21}}


def _sheet_of(model=None, schedule=None, years=20, **ev):
    return one_entity_world(
        years, model=model, schedule=schedule, evaluation=ev or None, first_year=2000
    ).sheet


def test_plan_ma_20_200_monthly_20y_is_reachable_but_tight():  # 240 decisions, g = ceil(220 / 21) + 1 = 12
    from quant_lab.backtest.nulls import ShiftPlan, time_shift_plan

    p = time_shift_plan(_sheet_of(MA_20_200))
    assert isinstance(p, ShiftPlan)
    assert (p.g_sessions, p.g_decisions, p.t_d, p.n_independent, p.spare, p.reachable, p.tight) == (
        220, 12, 240, 20, 0, True, True)  # fmt: skip
    assert (p.min_independent, p.lookback_sessions, p.sessions_per_decision) == (20, 200, 21.0)
    assert p.years_needed == pytest.approx(20 * 12 * p.sessions_per_decision / 252)
    assert p.years_available == pytest.approx(240 * 21 / 252)
    assert (p.offsets, p.offsets_used) == (240 - 24 + 1, 240 - 24 + 1)


def test_tight_plan_fails_when_the_first_score_is_late():
    """No data before the period: the moving average's 200-session warm-up leaves about 10 monthly decisions
    unscored, so the run's span holds 230 decisions and 19 independent shifts, where the plan counted 20."""
    from quant_lab.backtest.nulls import time_shift_plan

    w = one_entity_world(20, model=MA_20_200, lead_nan=10, first_year=2000)
    assert time_shift_plan(w.sheet).reachable
    rep = run_null(w.sheet, w.catalog, w.real(), kind="time_shift")
    assert rep.status == "not_enough_data" and rep.n_independent == 19 and rep.draws == 0


def test_plan_12_1_momentum_monthly_20y_is_unreachable():  # g = ceil(272 / 21) + 1 = 14
    from quant_lab.backtest.nulls import time_shift_plan

    p = time_shift_plan(_sheet_of(MOM_12_1))
    assert (p.g_decisions, p.n_independent, p.spare, p.reachable, p.tight) == (14, 17, -3, False, False)
    assert p.years_needed == pytest.approx(23.3, abs=0.2) and p.years_available == pytest.approx(20.0)


def test_plan_matches_the_run_gap():  # the pre-run plan and the run's shift_gap agree
    from quant_lab.backtest.nulls import time_shift_plan

    w = one_entity_world(3, schedule={"weekly": "tue"})
    real = w.real()
    p, g = time_shift_plan(w.sheet), shift_gap(w.sheet, real)
    assert (p.g_sessions, p.g_decisions, p.sessions_per_decision) == (g.g_sessions, g.g_decisions,
                                                                      g.sessions_per_decision)  # fmt: skip
    assert p.t_d == len(real.decisions)


@pytest.mark.parametrize(
    ("model", "schedule"),
    [(MA_20_200, None), (MOM_12_1, None), (None, {"weekly": "tue"}), (None, {"daily": True}),
     ({"name": "momentum", "version": "1", "params": {"lookback": 126, "skip": 5}}, {"weekly": "fri"})],
)  # fmt: skip
def test_nominal_plan_within_one_decision(model, schedule):
    from quant_lab.backtest.nulls import NOMINAL_SESSIONS_PER_DECISION, time_shift_plan

    s = _sheet_of(model, schedule, years=3)
    nominal = time_shift_plan(s, nominal=True)
    exact = time_shift_plan(s)
    assert abs(nominal.g_decisions - exact.g_decisions) <= 1
    assert nominal.sessions_per_decision in NOMINAL_SESSIONS_PER_DECISION.values()
    assert abs(nominal.t_d - exact.t_d) <= max(2, 0.02 * exact.t_d)


def test_nominal_plan_reads_no_calendar(monkeypatch):
    from quant_lab.backtest.nulls import time_shift_plan

    s = _sheet_of(MA_20_200)

    def no_calendar(*a, **k):
        raise AssertionError("a calendar was read")

    monkeypatch.setattr(nulls, "decision_schedule", no_calendar)
    monkeypatch.setattr("quant_lab.pit.calendar.TradingCalendar.__init__", no_calendar)
    p = time_shift_plan(s, nominal=True)
    assert (p.t_d, p.g_decisions, p.n_independent, p.tight) == (240, 12, 20, True)


def test_plan_reads_the_sheet_parameters():
    from quant_lab.backtest.nulls import time_shift_plan

    p = time_shift_plan(_sheet_of(MA_20_200, nulls={"time_shift": {"min_independent": 10, "margin_sessions": 0,
                                                                     "max_offsets": 100}}))  # fmt: skip
    assert (p.g_sessions, p.g_decisions) == (200, 11)  # ceil(200 / 21) + 1
    assert (p.min_independent, p.n_independent, p.spare, p.tight) == (10, 21, 11, False)
    assert (p.offsets, p.offsets_used) == (240 - 22 + 1, 100)


def test_shift_gap_reads_the_margin(one):
    w, real = one
    s = one_entity_world(5, seed=1, evaluation={"nulls": {"time_shift": {"margin_sessions": 50}}}).sheet
    assert shift_gap(s, real).g_sessions == 50 and shift_gap(w.sheet, real).g_sessions == 20


def test_thinned_offsets_keep_both_ends():
    o = shift_offsets(2, 2400, 500)
    assert len(o) == 500 and (o[0], o[-1]) == (2, 2398) and o == sorted(set(o))
    assert list(shift_offsets(2, 100, 500)) == list(range(2, 99))  # fewer than max_offsets: all of them


def _with_time_shift(w, **ts):
    from dataclasses import replace as dc_replace

    from quant_lab.backtest import parse_sheet

    d = w.sheet.model_dump(mode="json", by_alias=True, exclude_none=True)
    d.setdefault("evaluation", {}).setdefault("nulls", {})["time_shift"] = ts
    return dc_replace(w, sheet=parse_sheet(d))


def test_thinned_p_denominator(ic6):
    w, _ = ic6
    w20 = _with_time_shift(w, max_offsets=20)
    real = w20.real()
    g = shift_gap(w20.sheet, real).g_decisions
    t_d = len(real.decisions)
    full = len(range(g, t_d - g + 1))
    assert full > 20
    rep = run_null(w20.sheet, w20.catalog, real, kind="time_shift")
    assert rep.status == "done" and rep.draws == 20 == len(rep.draws_detail)
    assert [d.draw for d in rep.draws_detail] == list(shift_offsets(g, t_d, 20))
    d = {x.code: x for x in rep.disclosures}
    assert (
        d["time_shift_offsets_thinned"].count == full and f"{full}" in d["time_shift_offsets_thinned"].message
    )
    hits = sum(1 for x in rep.draws_detail if x.statistic >= rep.observed)
    assert rep.p == pytest.approx((1 + hits) / 21)
    assert "time_shift_parameters_changed" in d  # max_offsets is not the default
    assert "time_shift_offsets_thinned" not in codes(
        run_null(w.sheet, w.catalog, ic6[1], kind="time_shift").disclosures
    )


def test_min_independent_parameter_is_read_and_disclosed(ic6):
    w, real0 = ic6
    g = shift_gap(w.sheet, real0).g_decisions
    n_ind = len(real0.decisions) // g
    strict = _with_time_shift(w, min_independent=n_ind + 1, max_offsets=500)
    rep = run_null(strict.sheet, strict.catalog, strict.real(), kind="time_shift")
    assert rep.status == "not_enough_data" and rep.n_independent == n_ind
    d = {x.code: x for x in rep.disclosures}["time_shift_parameters_changed"]
    assert f"min_independent {n_ind + 1}" in d.message
    default = run_null(w.sheet, w.catalog, real0, kind="time_shift")
    assert "time_shift_parameters_changed" not in codes(default.disclosures)


def test_module_defaults_are_the_sheet_defaults():
    from quant_lab.backtest.sheet import TimeShiftSpec

    d = TimeShiftSpec()
    assert (d.min_independent, d.margin_sessions) == (TIME_SHIFT_MIN_INDEPENDENT, TIME_SHIFT_MARGIN_SESSIONS)


@pytest.mark.parametrize(
    ("need", "status", "reasons"),
    [(30, "done", []), (31, "not_enough_data", ["independent_shifts_below_min"])],
)
def test_min_independent_end_to_end_through_the_decision(need, status, reasons):
    """60 monthly decisions with a gap of 2: 30 independent shifts, enough for min_independent 30, one short
    of 31; the decision names it against the leg's own parameter."""
    import importlib

    ev = importlib.import_module("quant_lab.backtest.evaluate")
    w = one_entity_world(5, seed=7, evaluation={"nulls": {"time_shift": {"min_independent": need}}})
    real = w.real()
    rep = run_null(w.sheet, w.catalog, real, kind="time_shift")
    assert rep.status == status and rep.n_independent == 30 and rep.details["min_independent"] == need
    reg = registered_inference(w.sheet, real, real.statistic)
    d = ev._decision(reg, "sidak", 0.001, None, ev.NullsBlock(rep, None))
    assert [x for x in d["not_enough_data"] if x != "null_p_floor_above_level"] == reasons
