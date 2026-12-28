"""The shuffle test stands on the longest series of draws ever made for a seed (decision of 2026-12-28). A seed's draws
are numbered, so the same sheet run again with another ``evaluation.nulls.draws`` reads more or fewer of the same
draws: a count chosen after a first run is not a second look at the test. Invented data only."""

from __future__ import annotations

import importlib
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ledger_game import NOISE_DATES, _Stat, game_sheet, game_world, noise
from quant_lab.backtest import search as search_mod
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.backtest.instruments import Disclosure
from quant_lab.backtest.nulls import NullDraw, NullReport, null_score
from quant_lab.backtest.search import (
    SearchLedger,
    check_ledger,
    entry_hash,
    null_draws_asked,
    null_draws_file,
    same_seed_runs,
    seed_twin_runs,
    write_null_draws,
)
from quant_lab.stats._common import monte_carlo_p

ev = importlib.import_module("quant_lab.backtest.evaluate")
MISSING = "seed_twin_draws_missing"
CODE = "null_longest_series_of_seed"


# --- one leg against stored draws -----------------------------------------------------------------------------


def _leg(n: int, seed: int = 0, observed: float = 1.5, kind: str = "relabel", shift: float = 0.0, **over):
    """A leg of ``n`` draws of ``seed`` (numbered: draw ``b`` never depends on ``n``), gross and net."""
    detail = [
        NullDraw(b, f"{kind}:{b}", float(x) - 0.1 + shift, 0.0, float(x) + shift, 1.0, 0)
        for b, x in enumerate(np.random.default_rng([seed, 7]).normal(size=400)[:n])
    ]
    p, used, nan = monte_carlo_p([d.statistic_gross for d in detail], observed, "positive")
    p_net, _, _ = monte_carlo_p([d.statistic for d in detail], observed - 0.2, "positive")
    r = NullReport(kind, "done", "gross", n, used, nan, observed, observed - 0.2, p, p_net, 0.0, "positive", 1.0, 1.0,
                   None, 0.0, 1, True, (), detail, {})  # fmt: skip
    return replace(r, **over)


def _want(seeds_and_counts, observed: float = 1.5):
    """``(p, p_net)`` over the first ``n`` draws of each seed."""
    legs = [_leg(n, s) for s, n in seeds_and_counts]
    gross = [d.statistic_gross for r in legs for d in r.draws_detail]
    net = [d.statistic for r in legs for d in r.draws_detail]
    return monte_carlo_p(gross, observed, "positive")[0], monte_carlo_p(net, observed - 0.2, "positive")[0]


class _Book:
    """Earlier runs of one setting: their stored draws, and what each asked for."""

    def __init__(self, root):
        self.root, self.earlier, self.twins, self.ask = root, [], [], {}

    def add(self, name, n, seed=0, *, asked="n", series="same", stored=True, own_seed=0, **over):
        r = _leg(n, seed, **over)
        if stored:
            write_null_draws(self.root, name, {r.kind: ev._draws_of(r, seed)})
        self.ask[name] = n if asked == "n" else asked
        if seed == own_seed:
            self.earlier.append((name, series))
        else:
            self.twins.append((name, series == "same", f"seed{seed}"))
        return self

    def edit(self, name, change, kind="relabel"):
        f = self.root / null_draws_file(name)
        body = json.loads(f.read_text(encoding="utf-8"))
        change(body["legs"][kind])
        f.write_text(json.dumps(body), encoding="utf-8")
        return self

    def judge(self, r, seed=0):
        stream = ev._Stream(tuple(self.earlier), lambda rid, kind: self.ask.get(rid))
        return ev._pooled(r, self.root, self.twins, seed, stream)


@pytest.fixture
def book(tmp_path):
    return _Book(tmp_path)


def _missing(r) -> bool:
    return any((r.details.get(k) or {}).get("missing") for k in ("same_seed", "pooled"))


def _said(r) -> str:
    return " ".join(d.message for d in r.disclosures if d.code == CODE)


def test_fewer_draws_than_an_earlier_run_cannot_go_back(book):
    r = book.add("first", 200).judge(_leg(20))
    assert (r.p, r.p_net) == pytest.approx(_want([(0, 200)]))
    assert (r.p, r.p_net) != pytest.approx(_want([(0, 20)]))
    assert r.draws == r.n_used == 200 and not _missing(r)
    info = r.details["same_seed"]
    assert (info["asked"], info["draws"], info["from_run"]) == (20, 200, "first")
    assert (info["p_asked"], info["p_net_asked"]) == pytest.approx(_want([(0, 20)]))
    assert "20" in _said(r) and "200" in _said(r) and "first" in _said(r)


@pytest.mark.parametrize("n", [200, 60])
def test_as_many_or_more_draws_stand_on_the_runs_own(book, n):
    own = _leg(200)
    r = book.add("first", n).judge(own)
    assert (r.p, r.p_net, r.draws) == (own.p, own.p_net, 200) and not _missing(r)
    assert "same_seed" not in r.details and not r.disclosures  # an identical rerun gives an identical result


def test_three_runs_keep_the_longest(book):
    r = book.add("a", 200).add("b", 20).judge(_leg(60))
    assert (r.p, r.p_net) == pytest.approx(_want([(0, 200)]))
    assert r.details["same_seed"]["from_run"] == "a" and r.details["same_seed"]["runs"] == 2


def test_the_observed_value_is_the_runs_own(book):
    r = book.add("first", 200).judge(_leg(20, observed=0.4))
    assert (r.observed, r.observed_net) == (0.4, pytest.approx(0.2))
    assert (r.p, r.p_net) == pytest.approx(_want([(0, 200)], observed=0.4))


def test_the_longest_series_is_pooled_once_with_other_seeds(book):
    book.add("a", 200).add("b", 60).add("c", 40, 1).add("d", 100, 1).add("e", 20, 1).add("f", 30, 2)
    r = book.judge(_leg(20))
    assert (r.p, r.p_net) == pytest.approx(_want([(0, 200), (1, 100), (2, 30)]))
    info = r.details["pooled"]
    assert (info["seed_twins"], info["draws"], info["own_draws"], info["missing"]) == (2, 330, 200, 0)
    assert (info["p_own"], info["p_net_own"]) == pytest.approx(_want([(0, 200)]))


def test_the_random_text_leg_follows_the_same_rule(book):
    r = book.add("first", 200, kind="random_text").judge(_leg(20, kind="random_text"))
    assert r.p == pytest.approx(_want([(0, 200)])[0]) and r.draws == 200


def test_a_run_that_drew_nothing_changes_nothing(book):
    own = _leg(20)
    assert book.add("first", 20, asked=0, stored=False).judge(own) is own


def _cut(leg):  # shorter, and consistent with itself
    leg["draws"] = 30
    for k in ("compared", "net", "no_t", "compared_none"):
        leg[k] = leg[k][:30]


def _empty(leg):
    leg["draws"] = 0
    for k in ("compared", "net", "no_t", "compared_none"):
        leg[k] = []


def _short(leg):
    leg["compared"] = leg["compared"][:-1]


def _strings(leg):
    leg["net"] = ["x"] * len(leg["net"])


def _other_tail(leg):
    leg["tail"] = "negative"


def _other_seed(leg):
    leg["seed"] = 5


def _altered(leg):
    leg["compared"][3] += 0.01


def _altered_net(leg):
    leg["net"][3] = None


DAMAGE = [_cut, _empty, _short, _strings, _other_tail, _other_seed, _altered, _altered_net]


@pytest.mark.parametrize("change", DAMAGE)
def test_unusable_longer_draws_block_and_enough_new_draws_repair(book, change):
    book.add("first", 200).edit("first", change)
    r = book.judge(_leg(20))
    assert _missing(r) and r.p == pytest.approx(_want([(0, 20)])[0])
    assert r.details["same_seed"]["missing_draws"] == 200 and "at least 200 draws" in _said(r)
    assert ev._leg_reasons(r, None) == [MISSING]
    assert not _missing(book.judge(_leg(200)))  # the same draws made again: nothing is missing


def test_a_missing_longer_file_blocks_even_beside_a_shorter_one(book):
    book.add("a", 200, stored=False).add("b", 60)
    r = book.judge(_leg(20))
    assert _missing(r) and r.details["same_seed"]["draws"] == 60
    assert not _missing(book.judge(_leg(200)))


def test_a_missing_shorter_file_is_harmless(book):
    r = book.add("a", 200).add("b", 60, stored=False).judge(_leg(20))
    assert not _missing(r) and r.draws == 200


@pytest.mark.parametrize("series", ["same", "unreadable"])
def test_an_unknown_count_without_a_file_blocks(book, series):
    r = book.add("a", 200, asked=None, stored=False, series=series).judge(_leg(100))
    assert _missing(r) and r.details["same_seed"]["missing_draws"] is None and "unknown" in _said(r)


def test_an_old_run_with_its_file_is_read(book):
    r = book.add("a", 200, asked=None).judge(_leg(20))
    assert r.draws == 200 and not _missing(r)


def test_an_emptied_old_file_blocks(book):
    assert _missing(book.add("a", 200, asked=None).edit("a", _empty).judge(_leg(20)))


@pytest.mark.parametrize("series", ["changed", "unreadable"])
def test_matching_draws_are_the_same_stream_whatever_the_series_file_says(book, series):
    """Another machine moves the last digit of the series: still the same draws, still no way back."""
    book.add("a", 200, series=series, shift=1e-13)
    r = book.judge(_leg(20))
    assert r.draws == 200 and not _missing(r)


def test_changed_data_is_said_and_not_mixed(book):
    r = book.add("a", 200, series="changed", shift=0.3).judge(_leg(20))
    assert r.p == pytest.approx(_want([(0, 20)])[0]) and r.draws == 20 and not _missing(r)
    assert r.details["same_seed"]["changed"] == 1 and "not mixed" in _said(r)


def test_other_draws_under_the_same_series_are_never_mixed(book):
    """The shuffling changed with a version (or the file was edited): fewer draws are blocked, enough stand alone."""
    book.add("a", 200, shift=0.3)
    assert _missing(book.judge(_leg(20)))
    r = book.judge(_leg(200))
    assert not _missing(r) and r.p == pytest.approx(_want([(0, 200)])[0])
    assert r.details["same_seed"]["changed"] == 1 and "not mixed" in _said(r)


def test_a_floor_of_too_few_draws_goes_with_the_longer_series(book):
    """Six names: 20 draws cannot reach the level, 200 can."""
    floor = Disclosure("null_p_floor_above_level", "x")
    own = _leg(20, disclosures=(floor,), details={"floor_names": 6})
    r = book.add("a", 200).judge(own)
    assert ev._leg_reasons(r, None) == []
    few = replace(own, details={"floor_names": 3})  # three names: no draw count can
    assert ev._leg_reasons(book.judge(few), None) == ["null_p_floor_above_level"]


# --- the pool over other seeds --------------------------------------------------------------------------------


@pytest.mark.parametrize("change", [_cut, _empty, _short, _strings, _other_tail])
def test_an_unusable_twin_is_missing(book, change):
    r = book.add("twin", 200, 1).edit("twin", change).judge(_leg(20))
    assert _missing(r) and r.p == pytest.approx(_want([(0, 20)])[0])


def test_a_twin_file_of_the_runs_own_seed_is_not_pooled(book):
    def own_seed(leg):
        leg["seed"] = 0

    r = book.add("twin", 200, 1).edit("twin", own_seed).judge(_leg(20))
    assert _missing(r) and r.draws == 20


def test_a_twin_whose_longest_series_is_gone_is_missing(book):
    r = book.add("a", 200, 1, stored=False).add("b", 20, 1).judge(_leg(20))
    assert r.details["pooled"]["missing"] == 1 and r.draws == 20


def test_the_pass_rate_does_not_depend_on_a_count_chosen_later(tmp_path):
    """A borderline case (8 % of the draws beat the run): the best count between 20 and 200, chosen after a first run
    of 200, passes no more often than the first run."""
    rng = np.random.default_rng(12)
    observed, passes, before, after = 1.4051, 0, 0, 0
    for k in range(60):
        draws = rng.normal(size=200)
        ps = [monte_carlo_p(draws[:n], observed, "positive")[0] for n in range(20, 201)]
        best = 20 + int(np.argmin(ps))

        def leg(n, draws=draws):
            base = _leg(n, observed=observed)
            detail = [replace(d, statistic=float(x), statistic_gross=float(x))
                      for d, x in zip(base.draws_detail, draws, strict=False)]  # fmt: skip
            p = monte_carlo_p([d.statistic_gross for d in detail], observed, "positive")[0]
            return replace(base, draws_detail=detail, p=p)

        b = _Book(tmp_path / str(k))
        write_null_draws(b.root, "first", {"relabel": ev._draws_of(leg(200), 0)})
        b.earlier, b.ask = [("first", "same")], {"first": 200}
        passes += ps[-1] < 0.05
        before += min(ps) < 0.05
        after += b.judge(leg(best)).p < 0.05
    assert after == passes < before


# --- whole runs in a ledger -----------------------------------------------------------------------------------


def _sheet(w, seed, draws, **over):
    nulls = {"kind": "relabel", **({} if draws is None else {"draws": draws})}
    return game_sheet(w, seed, evaluation={"lookahead_check": "off", "nulls": nulls}, **over)


class _Runs:
    def __init__(self, root, **over):
        self.root, self.w, self.n, self.over = root, game_world(), 0, over
        self.cat, self.ledger = self.w.catalog(), root / "ledger"

    def __call__(self, seed, draws, ledger=None, **over):
        self.n += 1
        opts = RunOptions(ledger=self.ledger if ledger is None else ledger, out_dir=self.root / f"r{self.n}")
        return run_backtest(_sheet(self.w, seed, draws, **{**self.over, **over}), self.cat, options=opts)


def _gross(r, n=None):
    main = r.evaluation.nulls.main
    return [null_score(d, main.tail).statistic_gross for d in main.draws_detail][:n]


def _net(r, n=None):
    main = r.evaluation.nulls.main
    return [null_score(d, main.tail).statistic for d in main.draws_detail][:n]


@pytest.fixture(scope="module")
def rerun(tmp_path_factory):
    """Seed 0 with 60 draws, then 20, 40 and 80, then seed 1 with 20."""
    runs = _Runs(tmp_path_factory.mktemp("rerun"))
    return runs, [runs(0, 60), runs(0, 20), runs(0, 40, id="renamed"), runs(0, 80), runs(1, 20)]


def test_a_rerun_with_another_count_stands_on_the_longest_series(rerun):
    _, (first, few, some, more, _) = rerun
    a = first.evaluation.nulls.main
    assert _gross(few) == _gross(first, 20)  # one numbered series
    for r, asked in ((few, 20), (some, 40)):
        m = r.evaluation.nulls.main
        assert (m.p, m.p_net, m.draws) == (a.p, a.p_net, 60)
        assert r.evaluation.decision["null_p"] == a.p
        info = m.details["same_seed"]
        assert (info["asked"], info["draws"], info["from_run"]) == (asked, 60, first.ledger["run_id"])
        assert "pooled" not in m.details
        assert CODE in [d.code for d in r.result.disclosures]
        assert r.evaluation.search.trials.n_eff == 1.0
    assert few.evaluation.search.trials.n == 1  # no new try
    m = more.evaluation.nulls.main
    assert m.draws == 80 and "same_seed" not in m.details
    assert m.p == monte_carlo_p(_gross(more), m.observed, m.tail)[0]


def test_another_seed_pools_the_longest_series_once_gross_and_net(rerun):
    _, (*_, more, twin) = rerun
    m = twin.evaluation.nulls.main
    assert m.details["pooled"]["draws"] == 100 and m.details["pooled"]["missing"] == 0
    assert m.p == pytest.approx(monte_carlo_p(_gross(twin) + _gross(more), m.observed, m.tail)[0])
    assert m.p_net == pytest.approx(monte_carlo_p(_net(twin) + _net(more), m.observed_net, m.tail)[0])


def test_each_run_stores_only_the_draws_it_made(rerun):
    runs, (_, few, *_) = rerun
    body = json.loads((runs.ledger / null_draws_file(few.ledger["run_id"])).read_text(encoding="utf-8"))
    assert body["legs"]["relabel"]["draws"] == 20
    assert check_ledger(runs.ledger).ok


def test_the_start_entry_records_the_draws_asked(rerun):
    runs, _ = rerun
    starts = [e for e in SearchLedger(runs.ledger).entries() if e.kind == "start"]
    assert [e.null_draws for e in starts] == [60, 20, 40, 80, 20]


def test_a_removed_longer_file_gives_the_missing_reason(tmp_path):
    runs = _Runs(tmp_path)
    first = runs(0, 40)
    (runs.ledger / null_draws_file(first.ledger["run_id"])).unlink()
    r = runs(0, 20)
    assert MISSING in r.evaluation.decision["degraded_reasons"]
    assert not r.evaluation.decision["attainable"] and r.result.conclusion["status"] != "significant"
    assert MISSING not in runs(0, 40).evaluation.decision["degraded_reasons"]


def test_the_shuffle_test_added_after_a_run_without_one_is_not_missing_anything(tmp_path):
    runs = _Runs(tmp_path)
    runs(0, None)
    r = runs(0, 20)
    assert MISSING not in r.evaluation.decision["degraded_reasons"]
    assert "same_seed" not in r.evaluation.nulls.main.details


def test_an_unrecorded_run_stands_on_its_own_draws(tmp_path):
    runs = _Runs(tmp_path)
    runs(0, 40)
    m = runs(0, 20, ledger=False).evaluation.nulls.main
    assert m.draws == 20 and "same_seed" not in m.details


def test_a_cut_run_is_neither_a_twin_nor_an_earlier_run(tmp_path):
    w, book = game_world(), SearchLedger(tmp_path)
    ids = []
    for seed, cut in ((0, 5), (1, 5), (0, None), (1, None), (0, None)):
        rid = book.start(_sheet(w, seed, 20), data_fingerprint="fp", model_code_version={}, stop_after=cut)
        v = noise(3)
        stat = _Stat("excess_return", "session", tuple(NOISE_DATES[: v.size]), v)
        book.complete(rid, returns=pd.Series(v, index=list(stat.dates)), statistic=stat)
        ids.append(rid)
    entries = book.entries()
    assert [x[0] for x in seed_twin_runs(entries, ids[-1], tmp_path)] == [ids[3]]
    assert same_seed_runs(entries, ids[-1], tmp_path) == [(ids[2], "same")]


# --- entries written before the count was recorded ------------------------------------------------------------


def test_an_old_entry_keeps_its_hash_and_its_count_is_read_from_its_sheet_hash(tmp_path, monkeypatch):
    w, book = game_world(), SearchLedger(tmp_path)
    with monkeypatch.context() as m:
        m.setattr(search_mod, "_asked_by", lambda sheet, kind: None)
        for draws in (None, 60, 20):
            book.start(_sheet(w, 0, draws), data_fingerprint="fp", model_code_version={})
    none, sixty, twenty = book.entries()
    assert "null_draws" not in none.dump() and entry_hash(none) == none.hash and check_ledger(tmp_path).ok
    now = _sheet(w, 0, 20)
    assert null_draws_asked(none, now, "relabel") == 0
    assert null_draws_asked(sixty, now, "relabel") is None  # neither this sheet nor this sheet without a test
    assert null_draws_asked(twenty, now, "relabel") == null_draws_asked(twenty, now, "random_text") == 20


def test_runs_recorded_before_the_count_are_still_read(tmp_path, monkeypatch):
    runs = _Runs(tmp_path)
    with monkeypatch.context() as m:
        m.setattr(search_mod, "_asked_by", lambda sheet, kind: None)
        runs(0, None)
        first = runs(0, 40)
    r = runs(0, 20)
    assert r.evaluation.nulls.main.draws == 40
    assert MISSING not in r.evaluation.decision["degraded_reasons"]
    (runs.ledger / null_draws_file(first.ledger["run_id"])).unlink()
    assert MISSING in runs(0, 20).evaluation.decision["degraded_reasons"]
