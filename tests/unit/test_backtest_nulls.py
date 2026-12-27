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

from backtest_world import World, badprint_world
from null_world import no_effect_world
from quant_lab.backtest import Prediction, RunOptions, SearchLedger, nulls, resolve_ledger, run_backtest
from quant_lab.backtest.engine import RELABEL_STREAM
from quant_lab.backtest.inference import registered_inference
from quant_lab.backtest.nulls import (
    RELABEL_MIN_SCORED,
    NullReport,
    _timing_disclosure,
    gross_returns,
    relabel_predictions,
    relabel_step,
    run_null,
)
from quant_lab.backtest.sheet import PortfolioSpec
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
MODES = ("first_return", "circular")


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
    real = _fake(path)
    names = nulls._scored_names(real.predictions)
    for mode in MODES:
        out = nulls._relabel(real.predictions, nulls._skipped(real), names, 1, draw, mode)
        assert set(out) == set(path)
        _check_bijection(path, out)
    assert relabel_predictions(real, draw=draw, seed=1) == nulls._relabel(
        real.predictions, nulls._skipped(real), names, 1, draw, "first_return"
    )


def _check_bijection(path, out):
    for d, p in out.items():
        real = path[d]
        assert set(p.scores) == set(real)  # the keys and the NaN mask are the real ones
        assert {e for e, v in p.scores.items() if math.isnan(v)} == {
            e for e, v in real.items() if math.isnan(v)
        }
        assert sorted(_finite(p.scores).values()) == sorted(_finite(real).values())


@settings(max_examples=200, deadline=None)
@given(prediction_paths(), st.integers(0, 50), st.sets(st.integers(0, 9), max_size=3))
def test_donor_arrays_equal_the_donor_map(path, draw, skipped):
    """The signal-link draws' array map (name indices) is relabel_step's map, decision for decision."""
    real = _fake(path, skipped=skipped)
    names = nulls._scored_names(real.predictions)
    if not names:
        return
    _s, mask, skip, row, _col = nulls._ic_arrays(real)
    perms = np.array([nulls._orders(len(names), 1, b) for b in (draw + 7, draw, draw + 3)])
    for mode in MODES:
        arrays = {k: d[1].copy() for k, d in nulls._donor_arrays(mask, skip, perms, mode)}  # in a batch
        maps = {d: m for d, sc, m in nulls._donor_maps(real.predictions, nulls._skipped(real), names, 1, draw, mode)
                if sc is not None}  # fmt: skip
        assert {row[d] for d in maps} == set(arrays)
        for d, m in maps.items():
            a = arrays[row[d]]
            assert {names[r]: names[a[r]] for r in np.flatnonzero(a >= 0)} == m


def test_relabel_return_case_three_names():  # a name that leaves the scored set and comes back
    rank = {"A": 0, "B": 1, "C": 2}  # the draw's circular order A, B, C
    assert relabel_step(frozenset("ABC"), rank) == {"A": "B", "B": "C", "C": "A"}
    assert relabel_step(frozenset("AC"), rank) == {"A": "C", "C": "A"}  # B unscored: A takes the next, C
    back = relabel_step(frozenset("ABC"), rank)  # B returns: the map is the full cycle again, B not its own
    assert back == {"A": "B", "B": "C", "C": "A"} and len(set(back.values())) == 3
    image = {"A": "B", "B": "A", "C": "C"}
    assert relabel_step(frozenset("AC"), rank, image) == {
        "C": "C",
        "A": "A",
    }  # A's image unscored, (A B) its cycle
    back = relabel_step(frozenset("ABC"), rank, image)  # B returns: the global permutation again
    assert back == image and len(set(back.values())) == 3


def test_relabel_step_first_return():
    image = {"A": "C", "C": "B", "B": "D", "D": "A"}  # the draw's global permutation: one cycle A C B D
    rank = {}
    assert relabel_step(frozenset("ABCD"), rank, image) == image  # every name scored: the permutation itself
    # C unscored: A's first return along the cycle is B (A -> C -> B); the others keep their images
    assert relabel_step(frozenset("ABD"), rank, image) == {"A": "B", "B": "D", "D": "A"}
    assert relabel_step(frozenset("AD"), rank, image) == {"A": "D", "D": "A"}
    assert relabel_step(frozenset("A"), rank, image) == {"A": "A"}  # alone in its cycle: its own donor
    assert relabel_step(frozenset(), rank, image) == {}
    two = {"A": "B", "B": "A", "C": "C"}  # two cycles: (A B) and (C)
    assert relabel_step(frozenset("AC"), rank, two) == {"A": "A", "C": "C"}


def test_relabel_step_circular_order():
    rank = {"A": 2, "B": 0, "C": 1}  # circular order B, C, A
    assert relabel_step(frozenset("ABC"), rank) == {"B": "C", "C": "A", "A": "B"}
    assert relabel_step(frozenset("AB"), rank) == {"B": "A", "A": "B"}
    assert relabel_step(frozenset("A"), rank) == {"A": "A"}  # one scored name: the identity there
    assert relabel_step(frozenset(), rank) == {}


def _donors(real_path, null_preds) -> dict[int, dict[str, str]]:
    out = {}
    for d, p in null_preds.items():
        by_value = {v: e for e, v in _finite(real_path[d]).items()}
        out[d] = {r: by_value[v] for r, v in _finite(p.scores).items()}
    return out


def _random_path(n_dates: int, names, coverage: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    path, k = {}, 0
    for d in range(n_dates):
        s = {}
        for e in names:
            if rng.random() < coverage:
                k += 1
                s[e] = float(k)
        path[d] = s
    return path


def test_donor_persists_while_nothing_between_changes(monkeypatch):
    monkeypatch.setattr(nulls, "RELABEL_MAP", "circular")
    path = _random_path(40, NAMES, 0.8, 3)
    m = _donors(path, relabel_predictions(_fake(path), draw=4, seed=2))
    perm = nulls._orders(len(NAMES), 2, 4)
    order = [sorted(NAMES)[j] for j in perm]
    kept = changes = 0
    for d in range(1, 40):
        for r, dn in m[d].items():
            prev = m[d - 1].get(r)
            if prev is None or prev not in path[d] or len(path[d]) < 2:
                continue
            i, j = order.index(r), order.index(prev)
            between = {order[(i + t) % len(order)] for t in range(1, (j - i) % len(order))}
            if not (between & (set(path[d]) ^ set(path[d - 1]))):
                assert dn == prev  # neither left and no name between them entered or left: the donor stays
                kept += 1
            elif dn != prev:
                changes += 1
    assert kept > 0 and changes > 0


def test_no_self_donors_on_a_high_coverage_path(monkeypatch):
    monkeypatch.setattr(nulls, "RELABEL_MAP", "circular")
    """The stateless circular order never makes a name its own donor once two names are scored (the stateful map
    drifted toward the identity: entering names became their own donors and accumulated)."""
    names = [f"N{i:02d}" for i in range(30)]
    path = _random_path(200, names, 0.99, 5)
    for b in range(10):
        m = _donors(path, relabel_predictions(_fake(path), b, 3))
        last = m[199]
        assert sum(1 for r, dn in last.items() if r == dn) <= 2 / len(names) * len(last)
        assert all(r != dn for d in m for r, dn in m[d].items() if len(m[d]) >= 2)


@pytest.mark.parametrize("mode", MODES)
def test_a_name_back_from_a_one_date_gap_is_not_its_own_donor(monkeypatch, mode):
    """The stateful map made a returning name its own donor in every draw; here it is so only as a uniform
    permutation makes any name (1/6 of the draws on six names), and never under the circular order."""
    monkeypatch.setattr(nulls, "RELABEL_MAP", mode)
    path = {d: {e: float(10 * d + i) for i, e in enumerate(NAMES)} for d in range(6)}
    path[3] = {e: v for e, v in path[3].items() if e != "C"}  # C unscored at decision 3 only
    own = 0
    for b in range(120):
        m = _donors(path, relabel_predictions(_fake(path), b, 9))
        assert m[4] == m[2]  # the full set again: the same map
        own += m[4]["C"] == "C"
    assert own == 0 if mode == "circular" else 0 < own < 40


def test_first_return_self_donor_share_at_high_coverage():
    """At coverage 0.99 the number of names their own donor at the last decision is a uniform permutation's (one
    on average, a share of about 1/|S|; the stateful map reached 97 %)."""
    names = [f"N{i:02d}" for i in range(30)]
    path = _random_path(200, names, 0.99, 5)
    counts = []
    for b in range(200):
        last = _donors(path, relabel_predictions(_fake(path), b, 3))[199]
        counts.append(sum(1 for r, dn in last.items() if r == dn))
    assert abs(np.mean(counts) - 1.0) < 0.25  # 200 draws: the mean of a Poisson(1) count within 3.5 SE
    assert np.mean(counts) / len(path[199]) <= 2 / len(names)


def test_first_return_is_uniform_on_the_scored_set():
    """The map induced on a scored set is a uniform permutation of it: on 3 of 5 names, the 6 maps appear about
    equally often."""
    from collections import Counter

    path = {0: {"A": 1.0, "C": 2.0, "E": 3.0, "B": math.nan, "D": math.nan}}
    seen = Counter(
        tuple(sorted(_donors(path, relabel_predictions(_fake(path), b, 4))[0].items())) for b in range(1200)
    )
    assert len(seen) == 6 and all(150 <= c <= 250 for c in seen.values())


def _first_return(image, r, scored):
    d = image[r]
    while d not in scored:
        d = image[d]
    return d


def test_first_return_donor_while_both_scored():
    """A receiver's donor is its first return along its cycle of the global permutation: its image while that
    is scored, else the next scored name of the cycle."""
    path = _random_path(40, NAMES, 0.8, 3)
    names = sorted(NAMES)
    image = {names[i]: names[j] for i, j in enumerate(nulls._orders(len(NAMES), 2, 4))}
    m = _donors(path, relabel_predictions(_fake(path), draw=4, seed=2))
    for d in range(40):
        for r in path[d]:
            assert m[d][r] == _first_return(image, r, set(path[d]))


def test_patched_receiver_keeps_its_contracted_donor():
    """A name whose image exits keeps the contracted donor (the image's image) at every decision while both stay
    scored, and takes its image back when it returns."""
    names = sorted(NAMES)
    for b in range(50):
        image = {names[i]: names[j] for i, j in enumerate(nulls._orders(len(names), 1, b))}
        r = "A"
        gone = image[r]
        nxt = image[gone]
        if gone == r or nxt == r:
            continue
        path = {d: {e: float(10 * d + i) for i, e in enumerate(names) if not (1 <= d <= 4 and e == gone)}
                for d in range(6)}  # fmt: skip
        m = _donors(path, relabel_predictions(_fake(path), b, 1))
        assert [m[d][r] for d in range(6)] == [gone, nxt, nxt, nxt, nxt, gone]
        return
    raise AssertionError("no draw with a three-name path from A")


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
    image_a = names[perm[names.index("A")]]  # every name scored: A's donor is its image
    assert relabel_predictions(r, 1, 7)[0].scores["A"] == path[0][image_a]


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
    assert m[0] == m[2]  # the map is stateless: the same scored set gives the same map


def test_expected_return_and_uncertainty_follow_the_map():
    p0 = Prediction({"A": 1.0, "B": 2.0, "C": 3.0}, {"A": 0.1, "B": 0.2, "C": 0.3}, None, {"k": 1})
    real = SimpleNamespace(predictions={0: p0}, decision_lines=[{"decision": 0, "skipped": None}])
    out = relabel_predictions(real, 3, 1)[0]
    for e in "ABC":
        assert out.expected_return[e] == pytest.approx(out.scores[e] / 10)
    assert out.uncertainty is None and out.meta == {"k": 1}
    p1 = Prediction({"A": 1.0, "B": 2.0, "C": 3.0}, None, {"A": 10.0, "B": 20.0, "C": 30.0})
    out = relabel_predictions(SimpleNamespace(predictions={0: p1}, decision_lines=[]), 3, 1)[0]
    assert out.scores != p1.scores and out.expected_return is None
    for e in "ABC":
        assert out.uncertainty[e] == pytest.approx(out.scores[e] * 10)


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
    def identity_maps(predictions, skipped, names, seed, draw, mode=None):
        for d in sorted(predictions):
            if skipped.get(d):
                yield d, None, None
                continue
            s = frozenset(e for e, v in predictions[d].scores.items() if math.isfinite(v))
            yield d, s, {e: e for e in s}

    def identity_arrays(mask, skip, perms, mode=None):
        for k in range(mask.shape[0]):
            if not skip[k]:
                yield k, np.tile(np.arange(mask.shape[1]), (perms.shape[0], 1))

    monkeypatch.setattr(nulls, "_donor_maps", identity_maps)
    monkeypatch.setattr(nulls, "_donor_arrays", identity_arrays)
    for w, real in (ic_world, excess_world):
        rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=2)
        expected = registered_inference(w.sheet, real, real.statistic).t
        net = rep.observed if rep.compared_on == "signal" else rep.observed_net
        assert net == pytest.approx(expected, abs=1e-12)
        assert all(d.statistic == pytest.approx(net, abs=1e-12) for d in rep.draws_detail)
    w, real = excess_world
    rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=1)
    assert rep.draws_detail[0].statistic_gross == pytest.approx(rep.observed, abs=1e-12)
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
    assert rep.observed_net is None and rep.p_net is None and rep.real_turnover is None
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
    n = 120 if which == "ic" else 6  # the signal-link draws go in batches of IC_BATCH: several batches
    one = run_null(w.sheet, w.catalog, real, kind="relabel", draws=n, workers=1)
    two = run_null(w.sheet, w.catalog, real, kind="relabel", draws=n, workers=2)
    assert one.draws_detail == two.draws_detail and two.workers == 2 and one.workers == 1
    assert (one.p, one.p_net, one.null_turnover_mean) == (two.p, two.p_net, two.null_turnover_mean)
    if which == "ic":  # a draw's value does not depend on the batch it is computed in
        alone = [
            run_null(w.sheet, w.catalog, real, kind="relabel", draws=b + 1).draws_detail[b] for b in (0, 61)
        ]
        assert alone == [one.draws_detail[0], one.draws_detail[61]]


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
    assert rep.observed > rep.observed_net and rep.null_turnover_mean > 0 and rep.real_turnover > 0
    assert all(d.statistic_gross > d.statistic for d in rep.draws_detail)
    assert rep.p_net is not None and "null_gross_from_net" in {x.code for x in rep.disclosures}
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


def test_null_skip_paths_counted():  # a null run that skips other decisions than the real run is counted
    s, cat, real = _skip_world()
    assert real.counters.get("skipped_equity_depleted", 0) > 0
    rep = run_null(s, cat, real, kind="relabel", draws=12)
    assert any(d.skipped_differ for d in rep.draws_detail)
    assert any(d.skipped_differ == 0 for d in rep.draws_detail)  # draws whose permutation is the identity
    disc = {x.code: x for x in rep.disclosures}
    assert disc["null_skips_differ"].count == sum(1 for d in rep.draws_detail if d.skipped_differ)


def test_p_and_mc_se(excess_world):
    w, real = excess_world
    rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=9)
    stats = [d.statistic for d in rep.draws_detail]
    assert rep.tail == "positive"
    gross = [d.statistic_gross for d in rep.draws_detail]
    assert rep.p == monte_carlo_p(gross, rep.observed, "positive")[0]
    assert rep.mc_se == pytest.approx(mc_se(rep.p, rep.n_used))
    assert rep.p_net == monte_carlo_p(stats, rep.observed_net, "positive")[0]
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
    orig = nulls._draw_chunk
    import unittest.mock as um

    def counted(pl, bs):
        calls.extend(bs)
        return orig(pl, bs)

    with um.patch.object(nulls, "_draw_chunk", counted):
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
    _assert_identity_refused(run_null(s, cat, real, kind="relabel", draws=10))
    # one entity
    w1 = World(("A",), start=date(2024, 1, 2), end=date(2024, 3, 28))
    for d in CAL.sessions_in_range(date(2023, 12, 1), date(2024, 3, 28)):
        w1.price("A", d, 100.0)
    s1 = w1.sheet(signal={"model": {"name": "constant", "version": "1", "params": {}}}, portfolio={"score": {}},
                  evaluation={"lookahead_check": "off"})  # fmt: skip
    r1 = run_backtest(s1, w1.catalog(), options=RunOptions(ledger=False))
    _assert_identity_refused(run_null(s1, w1.catalog(), r1, kind="relabel", draws=10))


def _assert_identity_refused(rep):
    """The relabelling's identity is a refused leg (as the random text's), not an exception: no draw, no p."""
    assert rep.status == "refused" and rep.draws_detail == [] and math.isnan(rep.p)
    assert "null_identity" in {x.code for x in rep.disclosures}


def test_timing_rule_disclosed():
    w = no_effect_world(8, 1, seed=15, portfolio={"score": {}}, hypothesis=EXCESS)
    rep = run_null(w.sheet, w.catalog, w.real(), kind="relabel", draws=2)
    assert "timing_not_tested" in {x.code for x in rep.disclosures}


def test_slots_rule_is_disclosed_as_timing():
    w = no_effect_world(8, 1, seed=15, portfolio={"rank": {}}, hypothesis=EXCESS)
    sheet = w.sheet.model_copy(update={"portfolio": PortfolioSpec(slots={})})
    assert "slots" in _timing_disclosure(sheet, None).message
    assert _timing_disclosure(w.sheet, None) is None


def test_bad_options(ic_world):
    w, real = ic_world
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


# --- review items ---------------------------------------------------------------------------------------------


def test_excess_draws_equal_their_own_rerun(excess_world):
    """Each strategy-return draw is the registered t of its own relabelled replay; the draws differ."""
    from quant_lab.backtest.inference import statistic_series

    w, real = excess_world
    rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=4)
    for b in (0, 3):
        res = run_backtest(w.sheet, w.catalog, options=RunOptions(
            replay=relabel_predictions(real, b, w.sheet.seed), prepared=real.prepared, lookahead=False,
            ledger=False, statistic=False))  # fmt: skip
        inf = registered_inference(w.sheet, res, statistic_series(w.sheet, res, benchmark=None))
        assert rep.draws_detail[b].statistic == inf.t and rep.draws_detail[b].estimate == inf.estimate
    assert len({d.statistic for d in rep.draws_detail}) == 4


@pytest.mark.parametrize("quantity", ["active_return", "alpha"])
def test_benchmark_quantity_null(quantity):
    from quant_lab.backtest.inference import statistic_series

    hyp = {"quantity": quantity, "direction": "greater", "benchmark": {"instrument": "idx", "entity": "BM"}}
    w = no_effect_world(8, 1, seed=21, hypothesis=hyp, benchmark=True)
    real = w.real()
    assert real.benchmark is not None
    rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=3)
    assert rep.observed_net == registered_inference(w.sheet, real, real.statistic, benchmark=real.benchmark).t
    res = run_backtest(w.sheet, w.catalog, options=RunOptions(
        replay=relabel_predictions(real, 1, w.sheet.seed), prepared=real.prepared, lookahead=False, ledger=False,
        statistic=False))  # fmt: skip
    s = statistic_series(w.sheet, res, benchmark=real.benchmark)
    assert rep.draws_detail[1].statistic == registered_inference(w.sheet, res, s, benchmark=real.benchmark).t
    assert all(math.isfinite(d.statistic) for d in rep.draws_detail)


def test_nan_draw_left_out(monkeypatch, ic_world):
    w, real = ic_world
    orig = nulls._draw_chunk

    def chunk(pl, bs):
        return [replace(x, statistic=math.nan) if x.draw == 2 else x for x in orig(pl, bs)]

    monkeypatch.setattr(nulls, "_draw_chunk", chunk)
    rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=20)
    assert (rep.n_used, rep.n_nan) == (19, 1) and 0.0 < rep.p < 1.0
    stats = [d.statistic for d in rep.draws_detail]
    assert rep.p == monte_carlo_p(stats, rep.observed, "positive")[0]
    assert rep.mc_se == pytest.approx(mc_se(rep.p, 19)) and rep.mc_se != pytest.approx(mc_se(rep.p, 20))
    assert {x.code: x.count for x in rep.disclosures}["null_draws_nan"] == 1


def test_turnover_values(excess_world):
    """The real turnover is the journal's: the mean over decisions of half of sum |target - held|."""
    w, real = excess_world
    rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=1)
    lines = [ln for ln in real.journal if ln.target is not None]
    assert rep.real_turnover == pytest.approx(np.mean([ln.turnover for ln in lines]) / 2, rel=1e-12)
    res = run_backtest(w.sheet, w.catalog, options=RunOptions(
        replay=relabel_predictions(real, 0, w.sheet.seed), prepared=real.prepared, lookahead=False, ledger=False,
        statistic=False))  # fmt: skip
    lines = [ln for ln in res.journal if ln.target is not None]
    assert rep.draws_detail[0].turnover == pytest.approx(
        np.mean([ln.turnover for ln in lines]) / 2, rel=1e-12
    )


def test_ic_fast_path_drops_small_decisions():
    """Decisions with fewer than IC_MIN_NAMES names are left out on the fast path as statistic_series leaves
    them out (a low-coverage world on 4 names)."""
    from quant_lab.backtest.inference import IC_MIN_NAMES, statistic_series

    w = no_effect_world(4, 1, seed=23, coverage=0.7)
    real = w.real()
    assert real.statistic.dropped.get("ic_too_few_names", 0) > 0 and IC_MIN_NAMES == 3
    rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=3)
    for b in range(3):
        fake = replace(real, predictions=relabel_predictions(real, b, w.sheet.seed))
        inf = registered_inference(w.sheet, fake, statistic_series(w.sheet, fake, benchmark=None))
        assert rep.draws_detail[b].statistic == pytest.approx(inf.t, rel=1e-12, abs=1e-12)


def _ck_lines(ck):
    return ck.read_text().splitlines()


def test_checkpoint_bound_to_each_header_key(tmp_path, ic_world):
    w, real = ic_world
    ck = tmp_path / "n.jsonl"
    run_null(w.sheet, w.catalog, real, kind="relabel", draws=3, checkpoint=ck)
    good = _ck_lines(ck)
    head = json.loads(good[0])
    assert {"sheet_hash", "data_fingerprint", "predictions_sha256", "observed", "kind", "statistic"} <= set(
        head
    )
    assert head["map"] == "first_return"
    assert head["null_revision"] == nulls.NULL_REVISION and head["numpy"] == np.__version__
    for key in ("sheet_hash", "data_fingerprint", "predictions_sha256", "observed", "kind", "statistic", "map",
                "model_code_version", "null_revision", "numpy"):  # fmt: skip
        bad = dict(head, **{key: "x"})
        ck.write_text("\n".join([json.dumps(bad), *good[1:]]) + "\n")
        with pytest.raises(QuantLabError, match="bad_checkpoint"):
            run_null(w.sheet, w.catalog, real, kind="relabel", draws=3, checkpoint=ck)
    for broken in (good[0][:15], json.dumps({k: v for k, v in head.items() if k != "observed"})):
        ck.write_text("\n".join([broken, *good[1:]]) + "\n")
        with pytest.raises(QuantLabError, match="bad_checkpoint"):
            run_null(w.sheet, w.catalog, real, kind="relabel", draws=3, checkpoint=ck)


@pytest.mark.parametrize("kind", ["relabel", "time_shift"])
def test_checkpoint_bound_to_the_null_code_and_numpy(tmp_path, monkeypatch, ic_world, kind):
    """A resume under another null revision (a change to the draws' semantics) or another numpy (whose generator
    draws the permutations) is refused."""
    if kind == "relabel":
        (w, real), kw = ic_world, {"draws": 3}
    else:
        w = no_effect_world(6, 2, seed=21, churn=0.2)  # enough offsets for the time shift
        real, kw = w.real(), {}
    ck = tmp_path / "n.jsonl"
    run_null(w.sheet, w.catalog, real, kind=kind, checkpoint=ck, **kw)
    before = ck.read_bytes()
    monkeypatch.setattr(nulls, "NULL_REVISION", nulls.NULL_REVISION + 1)
    with pytest.raises(QuantLabError, match="bad_checkpoint"):
        run_null(w.sheet, w.catalog, real, kind=kind, checkpoint=ck, **kw)
    monkeypatch.undo()
    monkeypatch.setattr(np, "__version__", "0.0.0")
    with pytest.raises(QuantLabError, match="bad_checkpoint"):
        run_null(w.sheet, w.catalog, real, kind=kind, checkpoint=ck, **kw)
    assert ck.read_bytes() == before


def test_foreign_checkpoint_refused_untouched(tmp_path, ic_world):
    """A checkpoint of another run with a torn last line is refused before anything is healed: its bytes stay."""
    w, real = ic_world
    ck = tmp_path / "n.jsonl"
    run_null(w.sheet, w.catalog, real, kind="relabel", draws=3, checkpoint=ck)
    good = _ck_lines(ck)
    foreign = (
        "\n".join([json.dumps(dict(json.loads(good[0]), sheet_hash="x")), *good[1:]]) + "\n" + good[1][:9]
    )
    ck.write_text(foreign)
    with pytest.raises(QuantLabError, match="bad_checkpoint"):
        run_null(w.sheet, w.catalog, real, kind="relabel", draws=3, checkpoint=ck)
    assert ck.read_text() == foreign
    ck.write_text('{"schema": "something else')  # a torn head that is not this null's: not erased
    with pytest.raises(QuantLabError, match="bad_checkpoint"):
        run_null(w.sheet, w.catalog, real, kind="relabel", draws=3, checkpoint=ck)
    assert ck.read_text() == '{"schema": "something else'
    ck.write_text(good[0][:20])  # this null's own head, torn: healed, the leg starts afresh
    run_null(w.sheet, w.catalog, real, kind="relabel", draws=3, checkpoint=ck)
    assert _ck_lines(ck) == good[:1] + _ck_lines(ck)[1:] and len(_ck_lines(ck)) == 4


def test_checkpoint_bytes_refused(tmp_path, ic_world):
    """Invalid UTF-8, a malformed line before the last, or one draw written twice with other values is
    ``[bad_checkpoint]``; an unreadable last line (a write cut by a kill) is cut off and its draw reruns."""
    w, real = ic_world
    ck = tmp_path / "n.jsonl"
    full = run_null(w.sheet, w.catalog, real, kind="relabel", draws=3, checkpoint=ck)
    good = _ck_lines(ck)
    x = json.loads(good[2])
    other = json.dumps(dict(x, statistic=x["statistic"] + 1.0), sort_keys=True)
    for body in (
        (good[0] + "\n").encode() + b"\xff\xfe\n",
        b"\xff" + (good[0] + "\n").encode(),
        ("\n".join([good[0], good[1], good[2][:15], good[3]]) + "\n").encode(),
        ("\n".join([good[0], good[1], good[2], other]) + "\n").encode(),
    ):
        ck.write_bytes(body)
        with pytest.raises(QuantLabError, match="bad_checkpoint"):
            run_null(w.sheet, w.catalog, real, kind="relabel", draws=3, checkpoint=ck)
        assert ck.read_bytes() == body
    ck.write_text("\n".join([good[0], good[1], good[2], good[2]]) + "\n")  # the same draw twice: harmless
    assert run_null(w.sheet, w.catalog, real, kind="relabel", draws=3, checkpoint=ck).draws_detail == (
        full.draws_detail
    )
    ck.write_text("\n".join([good[0], good[1], good[2][:15]]) + "\n")  # unreadable last line, newline kept
    assert run_null(w.sheet, w.catalog, real, kind="relabel", draws=3, checkpoint=ck).draws_detail == (
        full.draws_detail
    )
    lines = _ck_lines(ck)
    assert len(lines) == 4 and all(json.loads(ln) for ln in lines)


def test_checkpoint_of_other_predictions_refused(tmp_path):
    """Two real runs of one sheet on one catalog with other predictions: the checkpoint of one is refused."""
    w = no_effect_world(8, 1, seed=24)
    first = run_backtest(w.sheet, w.catalog, options=RunOptions(ledger=False, statistic=False))
    reals = []
    for shift in (0.0, 1.0):
        col = {e: j for j, e in enumerate(w.names)}
        replay = {dl["decision"]: Prediction({e: float(w.scores[dl["decision"], col[e]]) * (1 + shift * (e < "N004"))
                                              for e in dl["universe"]}) for dl in first.decision_lines}  # fmt: skip
        reals.append(run_backtest(w.sheet, w.catalog, options=RunOptions(replay=replay, prepared=first.prepared,
                                                                         ledger=False)))  # fmt: skip
    ck = tmp_path / "n.jsonl"
    run_null(w.sheet, w.catalog, reals[0], kind="relabel", draws=2, checkpoint=ck)
    with pytest.raises(QuantLabError, match="bad_checkpoint"):
        run_null(w.sheet, w.catalog, reals[1], kind="relabel", draws=2, checkpoint=ck)


def test_checkpoint_lines_checked(tmp_path, ic_world):
    w, real = ic_world
    ck = tmp_path / "n.jsonl"
    full = run_null(w.sheet, w.catalog, real, kind="relabel", draws=5, checkpoint=ck)
    good = _ck_lines(ck)
    # fewer draws than the checkpoint holds: only the first ones are reported
    assert (
        run_null(w.sheet, w.catalog, real, kind="relabel", draws=3, checkpoint=ck).draws_detail
        == (full.draws_detail[:3])
    )
    x = json.loads(good[2])
    typed = (dict(x, draw="2"), dict(x, draw=True), dict(x, statistic="1.0"), dict(x, turnover=[0.1]),
             dict(x, skipped_differ=0.5), dict(x, same_as_real=1), dict(x, label=2))  # fmt: skip
    for bad in (dict(x, label="relabel:99"), {k: v for k, v in x.items() if k != "turnover"}, *typed):
        ck.write_text("\n".join([good[0], good[1], json.dumps(bad)]) + "\n")
        with pytest.raises(QuantLabError, match="bad_checkpoint"):
            run_null(w.sheet, w.catalog, real, kind="relabel", draws=5, checkpoint=ck)
    # a last line cut by a kill, without its newline: healed (cut off), and the draw reruns
    ck.write_text("\n".join(good[:3]) + "\n" + good[3][:12])
    again = run_null(w.sheet, w.catalog, real, kind="relabel", draws=5, checkpoint=ck)
    assert again.draws_detail == full.draws_detail
    lines = _ck_lines(ck)
    assert len(lines) == 6 and all(json.loads(ln) for ln in lines)  # the torn tail is cut off, then rewritten


def test_p_floor_disclosed_on_tiny_universes():
    from quant_lab.backtest import NULL_LEVEL, null_p_floor

    assert null_p_floor(4, 199) < NULL_LEVEL <= null_p_floor(3, 199)
    s, cat, real = _skip_world()  # two names: two permutations
    rep = run_null(s, cat, real, kind="relabel", draws=20)
    assert "null_p_floor_above_level" in {x.code for x in rep.disclosures} and NULL_LEVEL == 0.05
    w = no_effect_world(10, 1, seed=11)
    rep = run_null(w.sheet, w.catalog, w.real(), kind="relabel", draws=20)
    assert "null_p_floor_above_level" not in {x.code for x in rep.disclosures}


def test_net_anticonservative_disclosed(excess_world):
    """A rerun quantity whose null turnover is above the real one discloses it for `greater`: the net p is not to
    be trusted, and the message carries both turnovers."""
    w, real = excess_world
    rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=4)
    disc = {x.code: x for x in rep.disclosures}
    if rep.null_turnover_mean > rep.real_turnover:
        msg = disc["null_net_anticonservative"].message
        assert f"{rep.null_turnover_mean:.3f}" in msg and f"{rep.real_turnover:.3f}" in msg
    else:
        assert "null_net_anticonservative" not in disc
    w2, real2 = excess_world
    import unittest.mock as um

    with um.patch.object(nulls, "_turnover", side_effect=lambda res: 1.0 if res is not real2 else 0.5):
        rep = run_null(w2.sheet, w2.catalog, real2, kind="relabel", draws=2)
    assert "null_net_anticonservative" in {x.code for x in rep.disclosures}


@pytest.mark.parametrize(
    ("direction", "null_turnover", "code"),
    [
        ("greater", 1.0, "null_net_anticonservative"),  # more costs push the null t down: small p for greater
        ("less", 1.0, "null_net_conservative"),
        ("greater", 0.2, "null_net_conservative"),  # the side flips with fewer null costs
        ("less", 0.2, "null_net_anticonservative"),
    ],  # two_sided depends on the null's centre: test_net_disclosure_two_sided_follows_the_null_centre
)
def test_net_disclosure_follows_the_direction(direction, null_turnover, code):
    import unittest.mock as um

    w = no_effect_world(
        8, 1, seed=12, cost_bp=10.0, hypothesis={"quantity": "excess_return", "direction": direction}
    )
    real = w.real()
    with um.patch.object(nulls, "_turnover", side_effect=lambda res: 0.5 if res is real else null_turnover):
        rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=2)
    codes = {x.code for x in rep.disclosures}
    other = ({"null_net_anticonservative", "null_net_conservative"} - {code}).pop()
    assert code in codes and other not in codes
    msg = {x.code: x.message for x in rep.disclosures}[code]
    assert "0.500" in msg and f"{null_turnover:.3f}" in msg and direction in msg
    assert math.isfinite(nulls.combined_null_p(rep))  # a net-bias disclosure bears on p_net only


def test_signal_link_has_no_net_disclosure(ic_world):
    w, real = ic_world
    rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=2)
    assert not {"null_net_anticonservative", "null_net_conservative"} & {x.code for x in rep.disclosures}


def test_p_floor_reads_the_median_scored_count():
    from quant_lab.backtest import null_p_floor

    # K = n! maps per decision (first_return), (n - 1)! (circular); the floor is 1/K + 1/(1 + draws)
    assert null_p_floor(4, 199) == pytest.approx(1 / 24 + 1 / 200)
    assert null_p_floor(3, 199) == pytest.approx(1 / 6 + 1 / 200)
    assert null_p_floor(5, 199, "circular") == pytest.approx(1 / 24 + 1 / 200)
    assert null_p_floor(30, 19) == pytest.approx(0.05, abs=1e-12)


def test_p_floor_median_skips_decisions_without_a_score(monkeypatch):
    """The median scored count is taken over the decisions with a scored name: a run whose decisions are mostly
    unscored (a warm-up, skips) is not read as a tiny universe."""
    w = no_effect_world(10, 1, seed=11)
    first = run_backtest(w.sheet, w.catalog, options=RunOptions(ledger=False, statistic=False))
    col = {e: j for j, e in enumerate(w.names)}
    lines = first.decision_lines
    cut = int(0.6 * len(lines))
    replay = {dl["decision"]: Prediction({e: (math.nan if k < cut else float(w.scores[dl["decision"], col[e]]))
                                          for e in dl["universe"]}) for k, dl in enumerate(lines)}  # fmt: skip
    real = run_backtest(
        w.sheet, w.catalog, options=RunOptions(replay=replay, prepared=first.prepared, ledger=False)
    )
    assert sum(1 for p in real.predictions.values() if not _finite(p.scores)) == cut
    seen = []
    orig = nulls.null_p_floor
    monkeypatch.setattr(
        nulls, "null_p_floor", lambda n, draws, mode=None: seen.append(n) or orig(n, draws, mode)
    )
    rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=20)
    full = [sum(1 for v in p.scores.values() if math.isfinite(v)) for p in real.predictions.values()]
    assert seen == [int(np.median([n for n in full if n]))] and seen[0] >= 5
    assert "null_p_floor_above_level" not in {x.code for x in rep.disclosures}


def test_relabel_step_refuses_an_image_that_is_not_a_permutation():
    """A public relabel_step with an image that is not a bijection covering the scored names would never end:
    refused."""
    for image in ({"A": "B", "B": "B"}, {"A": "B"}, {"A": "B", "B": "C", "C": "A"} | {"D": "A"}):
        with pytest.raises(QuantLabError, match="bad_option"):
            relabel_step(frozenset("AB"), {}, image)
    with pytest.raises(QuantLabError, match="bad_option"):
        relabel_step(frozenset("AB"), {"A": 0})  # circular: a scored name without a rank
    assert relabel_step(frozenset("AB"), {}, {"A": "B", "B": "A", "C": "C"}) == {"A": "B", "B": "A"}


def test_first_return_donor_persistence_at_coverage_08():
    """The persistence the docs quote: on 30 names whose scores are present at rate 0.8 each date (the calibration
    worlds' mask), a receiver scored at two consecutive decisions keeps its donor about 68 % of the time, 84 % when
    its earlier donor is still scored. On an infinite cycle these are 0.8 x 5/6 = 2/3 and 0.8 / 0.96 = 5/6 (the
    names between receiver and donor stay unscored); short cycles add a little. The tolerance 0.02 is the spread
    across mask and draw seeds (0.669-0.678 and 0.834-0.839 over three seeds, an SD near 0.005), not a binomial SE:
    the ~100,000 pairs are correlated within a draw's permutation."""
    names = [f"N{i:02d}" for i in range(30)]
    path = _random_path(260, names, 0.8, 0)
    kept = pairs = kept_c = pairs_c = 0
    for b in range(20):
        m = _donors(path, relabel_predictions(_fake(path), b, 0))
        for d in range(1, 260):
            for r in set(path[d]) & set(path[d - 1]):
                same = m[d][r] == m[d - 1][r]
                kept, pairs = kept + same, pairs + 1
                if m[d - 1][r] in path[d]:
                    kept_c, pairs_c = kept_c + same, pairs_c + 1
    assert abs(kept / pairs - 0.68) <= 0.02
    assert abs(kept_c / pairs_c - 0.84) <= 0.02
    assert kept / pairs > 2 / 3 - 0.01 and kept_c / pairs_c > 5 / 6 - 0.01


@pytest.mark.parametrize(
    ("direction", "null_turn", "centre", "code"),
    [
        ("two_sided", 0.55, 1.4, "null_net_anticonservative"),  # more costs pull a positive null toward 0
        ("two_sided", 0.55, -1.4, "null_net_conservative"),  # ... and push a negative one away from 0
        ("two_sided", 0.30, -1.4, "null_net_anticonservative"),  # fewer costs pull a negative null toward 0
        ("two_sided", 0.30, 1.4, "null_net_conservative"),
        ("two_sided", 0.55, math.nan, "null_net_anticonservative"),  # an unknown centre is not trusted
        ("greater", 0.55, -1.4, "null_net_anticonservative"),  # one-sided: the centre does not matter
        ("less", 0.55, 1.4, "null_net_conservative"),
    ],
)
def test_net_disclosure_two_sided_follows_the_null_centre(direction, null_turn, centre, code):
    d = nulls._net_disclosure(null_turn, 0.41, direction, centre)
    assert d is not None and d.code == code


def test_net_disclosure_ignores_a_rounding_gap():
    assert nulls._net_disclosure(0.41 * (1 + 1e-9), 0.41, "greater", 0.0) is None
    assert nulls._net_disclosure(0.41 * (1 + nulls.NET_TURNOVER_RTOL / 2), 0.41, "greater", 0.0) is None
    assert nulls._net_disclosure(0.41 * (1 + 2 * nulls.NET_TURNOVER_RTOL), 0.41, "greater", 0.0) is not None


@pytest.mark.parametrize("when", ["same_evening", "after_next_print"])
def test_gross_returns_read_the_repriced_fills(when):
    """The gross return adds the re-priced cost back on the fill session: it is the truth's."""
    bad, truth = badprint_world(when).run(), badprint_world(None).run()
    np.testing.assert_allclose(nulls.gross_returns(bad), nulls.gross_returns(truth), rtol=1e-12, atol=1e-15)
