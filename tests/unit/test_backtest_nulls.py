"""The relabelling null (the donor map), the null runner on cached predictions and its report."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from backtest_world import World
from null_world import no_effect_world
from quant_lab.backtest import Prediction, RunOptions, SearchLedger, nulls, resolve_ledger, run_backtest
from quant_lab.backtest.engine import RELABEL_STREAM
from quant_lab.backtest.inference import registered_inference
from quant_lab.backtest.nulls import (
    RELABEL_MIN_SCORED,
    NullReport,
    gross_returns,
    relabel_predictions,
    relabel_step,
    run_null,
)
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.stats._common import mc_se, monte_carlo_p

CAL = TradingCalendar("XNYS")
EXCESS = {"quantity": "excess_return", "direction": "greater"}


def _fake(path: dict[int, dict[str, float]], skipped=()) -> SimpleNamespace:
    preds = {d: Prediction(dict(s)) for d, s in path.items()}
    lines = [{"decision": d, "skipped": "equity_depleted" if d in skipped else None} for d in path]
    return SimpleNamespace(predictions=preds, decision_lines=lines)


def _finite(s: dict) -> dict:
    return {e: v for e, v in s.items() if math.isfinite(v)}


NAMES = list("ABCDEF")


@st.composite
def prediction_paths(draw):
    n = draw(st.integers(1, 10))
    path = {}
    k = 0
    for d in range(n):
        s = {}
        for e in NAMES:
            state = draw(st.sampled_from(["absent", "nan", "score", "score"]))
            if state == "nan":
                s[e] = math.nan
            elif state == "score":
                k += 1
                s[e] = float(k)  # distinct values: a donor is read back from its score
        path[d] = s
    return path


# --- the donor map --------------------------------------------------------------------------------------------


@settings(max_examples=200, deadline=None)
@given(prediction_paths(), st.integers(0, 50))
def test_relabel_is_a_bijection_of_real_scores(path, draw):
    out = relabel_predictions(_fake(path), draw=draw, seed=1)
    assert set(out) == set(path)
    for d, p in out.items():
        real = path[d]
        assert set(p.scores) == set(real)  # the keys and the NaN mask are the real ones
        assert {e for e, v in p.scores.items() if math.isnan(v)} == {
            e for e, v in real.items() if math.isnan(v)
        }
        assert sorted(_finite(p.scores).values()) == sorted(_finite(real).values())


def test_relabel_return_case_three_names():  # B2: a receiver that leaves the scored set and comes back
    rank = {"A": 0, "B": 1, "C": 2}
    d0 = {"A": "B", "B": "C", "C": "A"}  # receiver -> donor
    d1 = relabel_step(d0, frozenset("AC"), rank)  # B unscored: its entry is deleted, A loses donor B
    assert d1 == {"A": "C", "C": "A"}
    d2 = relabel_step(d1, frozenset("ABC"), rank)  # B returns without a donor and takes the only free one
    assert d2 == {"A": "C", "B": "B", "C": "A"} and len(set(d2.values())) == 3
    assert d0 == {"A": "B", "B": "C", "C": "A"}  # pure


def test_relabel_step_priority_and_id_order():
    rank = {"A": 2, "B": 0, "C": 1}
    # an empty map: receivers in id order take the free donors by priority (B, then C, then A)
    assert relabel_step({}, frozenset("ABC"), rank) == {"A": "B", "B": "C", "C": "A"}
    # a donor that leaves: its receiver takes the highest-priority free donor
    assert relabel_step({"A": "B", "B": "C", "C": "A"}, frozenset("AB"), rank) == {"A": "B", "B": "A"}


def _donors(real_path, null_preds) -> dict[int, dict[str, str]]:
    out = {}
    for d, p in null_preds.items():
        by_value = {v: e for e, v in _finite(real_path[d]).items()}
        out[d] = {r: by_value[v] for r, v in _finite(p.scores).items()}
    return out


def test_donor_persists_while_both_scored():
    rng = np.random.default_rng(3)
    path, k = {}, 0
    for d in range(40):
        s = {}
        for e in NAMES:
            if rng.random() < 0.8:
                k += 1
                s[e] = float(k)
        path[d] = s
    m = _donors(path, relabel_predictions(_fake(path), draw=4, seed=2))
    changes = 0
    for d in range(1, 40):
        for r, dn in m[d].items():
            prev = m[d - 1].get(r)
            if prev is not None and prev in path[d] and r in path[d - 1]:
                assert dn == prev  # receiver and donor both scored at d-1 and d: the donor stays
            elif prev != dn:
                changes += 1
    assert changes > 0  # entries and exits do reassign


def test_relabel_first_map_is_a_drawn_permutation():
    path = {0: {e: float(i) for i, e in enumerate(NAMES)}}
    firsts = {
        tuple(sorted(_donors(path, relabel_predictions(_fake(path), b, 0))[0].items())) for b in range(30)
    }
    assert len(firsts) > 10  # not the identity, not one fixed map


def test_relabel_is_seeded_by_draw():
    path = {d: {e: float(10 * d + i) for i, e in enumerate(NAMES)} for d in range(5)}
    r = _fake(path)
    assert relabel_predictions(r, 1, 7) == relabel_predictions(r, 1, 7) != relabel_predictions(r, 2, 7)
    assert relabel_predictions(r, 1, 7) != relabel_predictions(r, 1, 8)
    names = sorted(NAMES)
    perm = np.random.default_rng([7, RELABEL_STREAM, 1]).permutation(len(names))
    first = names[perm[0]]  # the receiver A takes the donor of highest priority
    assert relabel_predictions(r, 1, 7)[0].scores["A"] == path[0][first]


def test_relabel_degenerate_decisions():  # one scored name per decision: the identity there
    path = {0: {"A": 1.0, "B": math.nan}, 1: {"A": math.nan, "B": 2.0}, 2: {"B": 3.0}}
    out = relabel_predictions(_fake(path), 0, 0)
    for d, real in path.items():
        assert out[d].scores.keys() == real.keys()
        assert _finite(out[d].scores) == _finite(real)


def test_skipped_decision_replays_empty_and_keeps_the_map():
    path = {
        0: {e: float(i) for i, e in enumerate("ABC")},
        1: {},
        2: {e: float(10 + i) for i, e in enumerate("ABC")},
    }
    out = relabel_predictions(_fake(path, skipped={1}), 5, 0)
    assert out[1] == Prediction({})
    m = _donors(path, out)
    assert m[0] == m[2]  # the skip left the map as it was


def test_expected_return_and_uncertainty_follow_the_map():
    p0 = Prediction({"A": 1.0, "B": 2.0, "C": 3.0}, {"A": 0.1, "B": 0.2, "C": 0.3}, None, {"k": 1})
    real = SimpleNamespace(predictions={0: p0}, decision_lines=[{"decision": 0, "skipped": None}])
    out = relabel_predictions(real, 3, 1)[0]
    for e in "ABC":
        assert out.expected_return[e] == pytest.approx(out.scores[e] / 10)
    assert out.uncertainty is None and out.meta == {"k": 1}


# --- worlds ---------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ic_world():
    w = no_effect_world(10, 1, seed=11)
    return w, w.real()


@pytest.fixture(scope="module")
def excess_world():
    w = no_effect_world(10, 1, seed=12, cost_bp=10.0, hypothesis=EXCESS)
    return w, w.real()


def test_identity_draw_reproduces_the_real_statistic(monkeypatch, ic_world, excess_world):
    def identity_maps(predictions, skipped, names, seed, draw):
        for d in sorted(predictions):
            if skipped.get(d):
                yield d, None, None
                continue
            s = frozenset(e for e, v in predictions[d].scores.items() if math.isfinite(v))
            yield d, s, {e: e for e in s}

    monkeypatch.setattr(nulls, "_donor_maps", identity_maps)
    for w, real in (ic_world, excess_world):
        rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=2)
        expected = registered_inference(w.sheet, real, real.statistic).t
        assert rep.observed == pytest.approx(expected, abs=1e-12)
        assert all(d.statistic == pytest.approx(rep.observed, abs=1e-12) for d in rep.draws_detail)
    w, real = excess_world
    rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=1)
    assert rep.draws_detail[0].statistic_gross == pytest.approx(rep.observed_gross, abs=1e-12)
    assert rep.draws_detail[0].turnover == pytest.approx(rep.real_turnover, abs=1e-12)
    assert rep.draws_detail[0].skipped_differ == 0


def test_ic_fast_path_equals_statistic_series(ic_world):
    """The signal-link draws' rank IC (ranks of the returns computed once) equals statistic_series on a run
    whose predictions are the relabelled ones."""
    w, real = ic_world
    rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=3)
    from quant_lab.backtest.inference import statistic_series

    for b in range(3):
        fake = replace(real, predictions=relabel_predictions(real, b, w.sheet.seed))
        s = statistic_series(w.sheet, fake, benchmark=None)
        inf = registered_inference(w.sheet, fake, s)
        assert rep.draws_detail[b].statistic == pytest.approx(inf.t, rel=1e-12, abs=1e-12)
        assert rep.draws_detail[b].estimate == pytest.approx(inf.estimate, rel=1e-12, abs=1e-15)


def test_avg_ranks_match_scipy():
    from scipy.stats import rankdata

    rng = np.random.default_rng(0)
    for n in (1, 2, 5, 40):
        for x in (rng.normal(size=n), rng.integers(0, 3, n).astype(float), np.zeros(n)):
            assert np.array_equal(nulls._avg_ranks(x), rankdata(x, method="average"))


def test_null_fast_path_equals_slow_path(excess_world):  # replay + prepared == replay alone
    w, real = excess_world
    for b in range(3):
        replay = relabel_predictions(real, b, w.sheet.seed)
        base = {"replay": replay, "lookahead": False, "ledger": False, "statistic": False}
        fast = run_backtest(w.sheet, w.catalog, options=RunOptions(prepared=real.prepared, **base))
        slow = run_backtest(w.sheet, w.catalog, options=RunOptions(**base))
        assert fast.equity.equals(slow.equity)
        assert [t.__dict__ for r in fast.intervals for t in r.trades] == [
            t.__dict__ for r in slow.intervals for t in r.trades
        ]


def test_signal_link_null_needs_no_rerun(monkeypatch, ic_world):
    w, real = ic_world
    calls = []
    monkeypatch.setattr(nulls, "run_backtest", lambda *a, **k: calls.append(1))
    rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=50)
    assert calls == [] and rep.reruns is False and rep.n_used == 50
    assert rep.observed_gross is None and rep.real_turnover is None
    assert all(d.statistic_gross is None and d.turnover is None for d in rep.draws_detail)


def test_null_runs_are_internal(monkeypatch, excess_world):
    """Every null rerun passes ledger=False, statistic=False, lookahead=False, no out_dir and no input services
    (a fresh measure cache, never the real run's), and books through the real run's PreparedRun."""
    w, real = excess_world
    seen = []
    orig = nulls.run_backtest

    def spy(sheet, catalog, *, options):
        seen.append(options)
        return orig(sheet, catalog, options=options)

    monkeypatch.setattr(nulls, "run_backtest", spy)
    run_null(w.sheet, w.catalog, real, kind="relabel", draws=3)
    assert len(seen) == 3
    for o in seen:
        assert (o.ledger, o.statistic, o.lookahead, o.out_dir, o.inputs) == (False, False, False, None, None)
        assert o.measure_cache is True and o.prepared is real.prepared and o.replay is not None


def test_null_runs_write_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    w = no_effect_world(8, 1, seed=13, hypothesis=EXCESS)
    first = run_backtest(w.sheet, w.catalog, options=RunOptions(ledger=False, statistic=False))
    col = {e: j for j, e in enumerate(w.names)}
    replay = {dl["decision"]: Prediction({e: float(w.scores[dl["decision"], col[e]]) for e in dl["universe"]})
              for dl in first.decision_lines}  # fmt: skip
    real = run_backtest(w.sheet, w.catalog, options=RunOptions(replay=replay, prepared=first.prepared))
    book = SearchLedger(resolve_ledger())
    before = [e.dump() for e in book.entries()]
    eq, preds, stat = real.equity.copy(), dict(real.predictions), real.statistic.values.copy()
    rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=3, workers=2)
    assert [e.dump() for e in book.entries()] == before and len(before) == 2  # one run: start and completion
    assert not list(tmp_path.iterdir())
    assert (
        real.equity.equals(eq) and real.predictions == preds and np.array_equal(real.statistic.values, stat)
    )
    assert rep.n_used == 3


@pytest.mark.parametrize("which", ["ic", "excess"])
def test_workers_do_not_change_draws(which, ic_world, excess_world):
    w, real = ic_world if which == "ic" else excess_world
    one = run_null(w.sheet, w.catalog, real, kind="relabel", draws=6, workers=1)
    two = run_null(w.sheet, w.catalog, real, kind="relabel", draws=6, workers=2)
    assert one.draws_detail == two.draws_detail and two.workers == 2 and one.workers == 1
    assert (one.p, one.p_gross, one.null_turnover_mean) == (two.p, two.p_gross, two.null_turnover_mean)


def test_workers_spawn_payload(monkeypatch, ic_world, excess_world):
    """Under spawn the payload (sheet, catalog, PreparedRun, predictions) is pickled once per worker."""
    monkeypatch.setattr(nulls, "NULL_START_METHOD", "spawn")
    for w, real in (ic_world, excess_world):
        one = run_null(w.sheet, w.catalog, real, kind="relabel", draws=2, workers=1)
        two = run_null(w.sheet, w.catalog, real, kind="relabel", draws=2, workers=2)
        assert one.draws_detail == two.draws_detail


def test_gross_and_turnover_reported(excess_world):  # costs 10 bp
    w, real = excess_world
    rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=8)
    assert rep.observed_gross > rep.observed and rep.null_turnover_mean > 0 and rep.real_turnover > 0
    assert all(d.statistic_gross > d.statistic for d in rep.draws_detail)
    assert rep.p_gross is not None and "null_gross_from_net" in {x.code for x in rep.disclosures}
    # gross_returns: the net attribution return plus the session's costs over the previous attribution equity
    g = gross_returns(real)
    eq = real.equity
    prev = np.concatenate([[real.result_inputs["initial_equity"]], eq["attribution"].to_numpy()[:-1]])
    costs = {}
    for r in real.intervals:
        for t in r.trades:
            costs[t.session] = costs.get(t.session, 0.0) + t.cost
    c = np.array([costs.get(s, 0.0) for s in eq["session"]])
    assert c.sum() > 0
    assert g == pytest.approx(eq["attribution_return"].to_numpy() + c / prev, abs=1e-15)


def _skip_world():
    """A long-short of two names, short B; B quintuples in February: the real run's equity goes below zero and
    its later decisions are skipped. A draw that swaps the scores is long B and never depletes."""
    w = World(("A", "B"), start=date(2024, 1, 2), end=date(2024, 6, 28))
    hist = CAL.sessions_in_range(date(2023, 12, 1), date(2023, 12, 29))
    days = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 6, 28))
    for d in hist + days:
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
    return s, cat, real


def test_null_skip_paths_counted():  # Review Focus 1
    s, cat, real = _skip_world()
    assert real.counters.get("skipped_equity_depleted", 0) > 0
    rep = run_null(s, cat, real, kind="relabel", draws=12)
    assert any(d.skipped_differ for d in rep.draws_detail)
    assert any(d.skipped_differ == 0 for d in rep.draws_detail)  # the identity draws skip as the real run
    disc = {x.code: x for x in rep.disclosures}
    assert disc["null_skips_differ"].count == sum(1 for d in rep.draws_detail if d.skipped_differ)


def test_p_and_mc_se(excess_world):
    w, real = excess_world
    rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=9)
    stats = [d.statistic for d in rep.draws_detail]
    assert rep.tail == "positive"
    assert rep.p == monte_carlo_p(stats, rep.observed, "positive")[0]
    assert rep.mc_se == pytest.approx(mc_se(rep.p, rep.n_used))
    gross = [d.statistic_gross for d in rep.draws_detail]
    assert rep.p_gross == monte_carlo_p(gross, rep.observed_gross, "positive")[0]
    d = rep.to_dict()
    json.dumps(d, allow_nan=False)
    assert d["statistic"] == "t" and len(d["draws_detail"]) == 9 and d["kind"] == "relabel"


@pytest.mark.parametrize(("direction", "tail"), [("less", "negative"), ("two_sided", "abs")])
def test_tail_follows_the_direction(direction, tail):
    w = no_effect_world(8, 1, seed=14, hypothesis={"quantity": "signal_link", "direction": direction})
    real = w.real()
    rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=19)
    assert rep.tail == tail
    assert rep.p == monte_carlo_p([d.statistic for d in rep.draws_detail], rep.observed, tail)[0]


def test_progress_and_checkpoint(tmp_path, ic_world):
    w, real = ic_world
    ck = tmp_path / "null.jsonl"
    seen = []
    a = run_null(
        w.sheet,
        w.catalog,
        real,
        kind="relabel",
        draws=5,
        checkpoint=ck,
        progress=lambda i, n: seen.append((i, n)),
    )
    assert seen == [(i, 5) for i in range(1, 6)]
    lines = ck.read_text().splitlines()
    assert len(lines) == 6 and json.loads(lines[0])["schema"] == nulls.NULL_CHECKPOINT_SCHEMA
    ck.write_text("\n".join(lines[:4]) + "\n" + lines[4][:10] + "\n")  # draws 0-2 kept, draw 3 cut by a kill
    calls = []
    orig = nulls._one_draw
    import unittest.mock as um

    def counted(pl, b):
        calls.append(b)
        return orig(pl, b)

    with um.patch.object(nulls, "_one_draw", counted):
        b = run_null(w.sheet, w.catalog, real, kind="relabel", draws=5, checkpoint=ck)
    assert calls == [3, 4] and b.draws_detail == a.draws_detail
    other = no_effect_world(10, 1, seed=99)
    with pytest.raises(QuantLabError, match="bad_checkpoint"):
        run_null(other.sheet, other.catalog, other.real(), kind="relabel", draws=2, checkpoint=ck)


# --- refusals -------------------------------------------------------------------------------------------------


def test_null_identity_refusals():
    # every decision with fewer than RELABEL_MIN_SCORED scored names
    w = World(("A", "B"), start=date(2024, 1, 2), end=date(2024, 3, 28))
    for d in CAL.sessions_in_range(date(2023, 12, 1), date(2024, 3, 28)):
        w.price("A", d, 100.0)
        w.price("B", d, 100.0 + d.day)
    s = w.sheet(signal={"model": {"name": "constant", "version": "1", "params": {}}}, portfolio={"score": {}},
                evaluation={"lookahead_check": "off"})  # fmt: skip
    cat = w.catalog()
    first = run_backtest(s, cat, options=RunOptions(ledger=False, statistic=False))
    replay = {dl["decision"]: Prediction({"A": 1.0, "B": math.nan}) for dl in first.decision_lines}
    real = run_backtest(s, cat, options=RunOptions(replay=replay, prepared=first.prepared, ledger=False))
    assert RELABEL_MIN_SCORED == 2
    with pytest.raises(QuantLabError, match="null_identity"):
        run_null(s, cat, real, kind="relabel", draws=10)
    # one entity
    w1 = World(("A",), start=date(2024, 1, 2), end=date(2024, 3, 28))
    for d in CAL.sessions_in_range(date(2023, 12, 1), date(2024, 3, 28)):
        w1.price("A", d, 100.0)
    s1 = w1.sheet(signal={"model": {"name": "constant", "version": "1", "params": {}}}, portfolio={"score": {}},
                  evaluation={"lookahead_check": "off"})  # fmt: skip
    r1 = run_backtest(s1, w1.catalog(), options=RunOptions(ledger=False))
    with pytest.raises(QuantLabError, match="null_identity"):
        run_null(s1, w1.catalog(), r1, kind="relabel", draws=10)


def test_timing_rule_disclosed():
    w = no_effect_world(8, 1, seed=15, portfolio={"score": {}}, hypothesis=EXCESS)
    rep = run_null(w.sheet, w.catalog, w.real(), kind="relabel", draws=2)
    assert "timing_not_tested" in {x.code for x in rep.disclosures}


def test_bad_options(ic_world):
    w, real = ic_world
    for kind in ("time_shift", "random_text"):
        with pytest.raises(QuantLabError, match="not_yet_supported"):
            run_null(w.sheet, w.catalog, real, kind=kind, draws=2)
    for kw in ({"draws": 0}, {"draws": True}, {"draws": 2, "workers": 0}):
        with pytest.raises(QuantLabError, match="bad_option"):
            run_null(w.sheet, w.catalog, real, kind="relabel", **kw)
    other = no_effect_world(10, 1, seed=11, cost_bp=5.0)
    with pytest.raises(QuantLabError, match="bad_option"):
        run_null(other.sheet, w.catalog, real, kind="relabel", draws=2)
    cut = run_backtest(w.sheet, w.catalog, options=RunOptions(stop_after=3, ledger=False))
    with pytest.raises(QuantLabError, match="bad_option"):
        run_null(w.sheet, w.catalog, cut, kind="relabel", draws=2)


def test_not_enough_data_runs_no_draw(monkeypatch, ic_world):
    w, real = ic_world
    monkeypatch.setattr(nulls, "_t", lambda *a: (math.nan, math.nan))
    rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=5)
    assert isinstance(rep, NullReport) and rep.status == "not_enough_data" and rep.draws_detail == []
    assert math.isnan(rep.p) and rep.n_used == 0
