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
from quant_lab.backtest.inference import RegisteredInference
from quant_lab.backtest.instruments import Disclosure
from quant_lab.backtest.nulls import NullDraw, NullReport, null_score
from quant_lab.backtest.search import (
    SearchLedger,
    check_ledger,
    null_draws_asked,
    null_draws_file,
    null_draws_of_sheet,
    same_seed_runs,
    seed_twin_runs,
    write_null_draws,
)
from quant_lab.backtest.validate import PROPOSED_NULL_DRAWS
from quant_lab.stats._common import monte_carlo_p
from text_world import TERMS, panel_catalog, panel_data
from text_world import sheet as text_sheet

ev = importlib.import_module("quant_lab.backtest.evaluate")
engine_mod = importlib.import_module("quant_lab.backtest.engine")
conclusion_mod = importlib.import_module("quant_lab.backtest.conclusion")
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

    def add(self, name, n, seed=0, *, asked="n", stored=True, own_seed=0, **over):
        r = _leg(n, seed, **over)
        if stored:
            write_null_draws(self.root, name, {r.kind: ev._draws_of(r, seed)}, {})
        self.ask[name] = (n, "known") if asked == "n" else asked
        if seed == own_seed:
            self.earlier.append(name)
        else:
            self.twins.append((name, True, f"seed{seed}"))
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
    assert book.add("first", 20, asked=(0, "known"), stored=False).judge(own) is own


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
    assert r.details["same_seed"]["needed"] == 200 and "again with at least 200 draws" in _said(r)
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


def test_an_unknown_count_blocks_with_a_way_out(book):
    """The file was removed since, by nobody knows whom: 200 draws, the number quant-lab proposes, repair it."""
    book.add("a", 300, asked=(None, "unknown"), stored=False)
    r = book.judge(_leg(100))
    assert _missing(r) and r.details["same_seed"]["needed"] == ev.UNKNOWN_DRAWS_NEEDED == PROPOSED_NULL_DRAWS
    assert "run this test again with at least 200 draws" in _said(r)
    again = book.judge(_leg(200))
    assert not _missing(again) and "read as 200" in _said(again)
    assert "may stand on fewer draws than an earlier run" in _said(again)


def test_an_older_run_without_a_file_blocks_nothing_and_is_said(book):
    r = book.add("a", 200, asked=(None, "older"), stored=False).judge(_leg(20))
    assert not _missing(r) and r.draws == 20
    assert r.details["same_seed"]["older"] == 1 and "older version" in _said(r)


def test_a_stored_leg_whose_count_is_unknown_is_read(book):
    r = book.add("a", 200, asked=(None, "unknown")).judge(_leg(20))
    assert r.draws == 200 and not _missing(r)


def test_an_emptied_file_blocks(book):
    book.add("a", 200, asked=(None, "unknown")).edit("a", _empty)
    assert _missing(book.judge(_leg(20))) and not _missing(book.judge(_leg(200)))


def test_the_last_digits_of_another_machine_are_the_same_draws(book):
    r = book.add("a", 200, shift=1e-13).judge(_leg(20))
    assert r.draws == 200 and not _missing(r)


def test_other_draws_are_never_mixed_and_ask_for_as_many(book):
    """The data or the version changed: fewer draws than before are blocked, as many stand alone."""
    book.add("a", 200, shift=0.3)
    r = book.judge(_leg(20))
    assert _missing(r) and r.draws == 20 and "at least 200 draws" in _said(r)
    r = book.judge(_leg(200))
    assert not _missing(r) and r.p == pytest.approx(_want([(0, 200)])[0])
    assert r.details["same_seed"]["changed"] == 1 and "not mixed" in _said(r)


def _flag(key):
    """The same values, one flag turned: a draw that went bankrupt without a t, or whose statistic was None."""

    def change(leg):
        leg[key][3] = not leg[key][3]

    return change


@pytest.mark.parametrize("key", ["no_t", "compared_none"])
def test_equal_values_with_another_flag_are_other_draws(book, key):
    """The p reads a draw without a t as the worst value: the flag is part of the draw."""
    own = _leg(20)
    assert ev._same_draws(ev._draws_of(own, 0), ev._draws_of(_leg(200), 0))
    book.add("first", 200).edit("first", _flag(key))
    r = book.judge(own)
    assert _missing(r) and r.draws == 20 and r.details["same_seed"]["changed"] == 1
    r = book.judge(_leg(200))
    assert not _missing(r) and r.p == pytest.approx(_want([(0, 200)])[0]) and "not mixed" in _said(r)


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
    book.add("a", 200, 1, stored=False).add("b", 20, 1)
    r = book.judge(_leg(20))
    assert (r.details["pooled"]["missing"], r.details["pooled"]["needed"], r.draws) == (1, 200, 20)
    assert not _missing(book.add("c", 200, 1).judge(_leg(20)))  # what the text says repairs it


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
        write_null_draws(b.root, "first", {"relabel": ev._draws_of(leg(200), 0)}, {})
        b.earlier, b.ask = ["first"], {"first": (200, "known")}
        passes += ps[-1] < 0.05
        before += min(ps) < 0.05
        after += b.judge(leg(best)).p < 0.05
    assert after == passes < before


# --- a pass counts from 200 draws (decision of 2026-12-29) -----------------------------------------------------

FEW = "null_draws_too_few_to_pass"


def _decided(main, text=None):
    """The decision of a run whose main test passes, on these shuffle legs."""
    inf = RegisteredInference("excess_return", "greater", 0.0, 0.002, 0.0004, 5.0, None, 1e-6, 2e-6, 500, "ewc_mean", None)  # fmt: skip
    return ev._decision(inf, "sidak", 0.001, None, ev.NullsBlock(main, text))


def _passes(d) -> bool:
    return d["attainable"] and d["null_p"] < ev.DECISION_LEVEL


@pytest.mark.parametrize("n,passes", [(20, False), (199, False), (200, True), (300, True)])
def test_the_shuffle_test_passes_only_from_200_draws(n, passes):
    main = _leg(n, observed=10.0)
    assert main.p < 0.05
    d = _decided(main)
    assert _passes(d) == passes and d["not_enough_data"] == d["degraded_reasons"] == ([] if passes else [FEW])


@pytest.mark.parametrize("n", [20, 199])
def test_a_shuffle_test_that_fails_on_few_draws_fails_as_before(n):
    d = _decided(_leg(n, observed=0.0))
    assert d["null_p"] > 0.05 and d["attainable"] and d["degraded_reasons"] == []
    # the random-text leg fails: more draws of the other leg would change nothing
    d = _decided(_leg(n, observed=10.0), _leg(200, observed=0.0, kind="random_text"))
    assert d["null_p"] > 0.05 and d["attainable"] and d["degraded_reasons"] == []


def test_the_draws_that_count_are_those_the_p_stands_on(book):
    """The longest series of the seed, and the other seeds pooled with it."""
    assert _passes(_decided(book.add("first", 200, observed=10.0).judge(_leg(20, observed=10.0))))


@pytest.mark.parametrize("seeds,passes", [(9, False), (10, True)])
def test_twins_add_up_to_the_draws_a_pass_needs(book, seeds, passes):
    for s in range(1, seeds):
        book.add(f"s{s}", 20, s, observed=10.0)
    r = book.judge(_leg(20, observed=10.0))
    assert r.draws == 20 * seeds and _passes(_decided(r)) == passes


def test_a_draw_without_a_value_does_not_ask_for_the_draws_again():
    """What a person chooses is how many are drawn: 200 with one unusable are 200."""
    assert _passes(_decided(_leg(200, observed=10.0, n_used=199, n_nan=1)))


def test_the_rule_is_for_the_draws_of_a_seed():
    """The time shift enumerates its offsets (``max_offsets`` counts a try); the random-text leg is as it was."""
    assert _passes(_decided(_leg(20, observed=10.0, kind="time_shift")))
    assert _passes(_decided(_leg(200, observed=10.0), _leg(20, observed=10.0, kind="random_text")))


@pytest.mark.parametrize("lost,reasons", [(60, [MISSING, FEW]), (200, [MISSING]), (300, [MISSING])])
def test_one_way_out_when_a_longer_series_is_lost_too(book, lost, reasons):
    """As many draws as the lost series repair both, when they are 200 or more."""
    r = book.add("first", lost, stored=False).judge(_leg(20, observed=10.0))
    assert _decided(r)["degraded_reasons"] == reasons


def test_the_draws_proposed_are_enough_to_pass():
    assert ev.NULL_DRAWS_TOO_FEW_REASON == conclusion_mod.FEW_DRAWS == FEW
    assert ev.NULL_PASS_DRAWS_MIN == PROPOSED_NULL_DRAWS == conclusion_mod.PROPOSED_NULL_DRAWS == 200


def test_stopping_at_the_first_pass_passes_no_more_often_than_200_draws():
    """The borderline case again, the draws raised a few at a time and stopped at the first pass."""
    rng, observed = np.random.default_rng(13), 1.4051
    once = before = after = 0
    for _ in range(200):
        draws = rng.normal(size=200)
        looks = [
            _decided(replace(_LEG, draws=n, n_used=n, p=monte_carlo_p(draws[:n], observed, "positive")[0]))
            for n in range(20, 201, 5)
        ]
        once += looks[-1]["null_p"] < 0.05
        before += any(d["null_p"] < 0.05 for d in looks)
        after += any(_passes(d) for d in looks)
    assert after == once < before / 3


_LEG = _leg(20)

# --- whole runs in a ledger -----------------------------------------------------------------------------------


def _sheet(w, seed, draws, **over):
    nulls = {"kind": "relabel", **({} if draws is None else {"draws": draws})}
    return game_sheet(w, seed, evaluation={"lookahead_check": "off", "nulls": nulls}, **over)


class _Runs:
    def __init__(self, root, **over):
        self.root, self.w, self.n, self.over = root, game_world(), 0, over
        self.cat, self.ledger = self.w.catalog(), root / "ledger"

    def change_prices(self, factor):
        """One day's prices of one instrument times ``factor``, as a refresh of the source would give them."""
        self.w = game_world(price_factor=factor)
        self.cat = self.w.catalog()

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


def test_the_ledger_format_is_unchanged_and_the_count_lies_beside_it(rerun):
    """quant-lab 0.1.1 refuses an entry with a field it does not know: the count is in the draw file."""
    runs, _ = rerun
    starts = [e for e in SearchLedger(runs.ledger).entries() if e.kind == "start"]
    known = {"schema", "kind", "run_id", "at", "prev_hash", "hash", "sheet_id", "sheet_hash", "variant_hash", "inference_hash",
             "seedless_hash", "rename_hash", "family", "hypothesis", "currency", "data_fingerprint", "model_code_version",
             "kind_of_run", "replay_sha256", "stop_after", "stop_at", "prepared", "useful_gain", "series_file",
             "series_sha256", "n", "frequency", "quantity", "sharpe", "skew", "kurt", "estimate", "error_code"}  # fmt: skip
    assert all(set(e.dump()) == known for e in starts)
    assert [_body(runs, e.run_id)["asked"]["relabel"] for e in starts] == [60, 20, 40, 80, 20]


def _body(runs, run_id):
    return json.loads((runs.ledger / null_draws_file(run_id)).read_text(encoding="utf-8"))


@pytest.fixture
def released(monkeypatch):
    """Runs as an installed quant-lab of a given version records them."""

    def as_version(version):
        code = {"distribution": "myopenfund-quant-lab", "version": version, "source_sha256": "a" * 64}
        monkeypatch.setattr(search_mod, "_own_names", lambda: frozenset(["myopenfund-quant-lab"]))
        monkeypatch.setattr(engine_mod, "model_code_version", lambda m: code)

    return as_version


def _forget(runs, r):
    (runs.ledger / null_draws_file(r.ledger["run_id"])).unlink()


def test_a_removed_file_of_a_version_that_always_writes_it_blocks_until_repaired(tmp_path, released):
    released("0.1.2")
    runs = _Runs(tmp_path)
    _forget(runs, runs(0, 40))
    r = runs(0, 20)
    assert MISSING in r.evaluation.decision["degraded_reasons"]
    assert not r.evaluation.decision["attainable"] and r.result.conclusion["status"] != "significant"
    reason = conclusion_mod._reason(MISSING, r.result.model_dump(mode="json", by_alias=True), None)
    assert reason["fix"] == "run this test again with at least 200 draws"
    assert reason["field"] == "evaluation.nulls.draws"
    assert MISSING not in runs(0, 200).evaluation.decision["degraded_reasons"]


@pytest.mark.parametrize("version", ["0.1.1", None])
def test_a_missing_file_of_an_older_version_blocks_nothing(tmp_path, released, version):
    released(version)
    runs = _Runs(tmp_path)
    _forget(runs, runs(0, 40))
    released("0.1.2")
    r = runs(0, 20)
    assert MISSING not in r.evaluation.decision["degraded_reasons"]
    assert "older version" in " ".join(d.message for d in r.result.disclosures if d.code == CODE)


def test_a_run_stopped_during_its_shuffle_test_left_its_count(tmp_path, monkeypatch):
    runs = _Runs(tmp_path)

    def stop(*a, **k):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(ev, "run_null", stop)
        with pytest.raises(KeyboardInterrupt):
            runs(0, 40)
    d = runs(0, 20).evaluation.nulls.main.details["same_seed"]
    assert (d["missing"], d["needed"]) == (1, 40)
    assert MISSING not in runs(0, 40).evaluation.decision["degraded_reasons"]


def test_a_start_that_is_not_recorded_leaves_no_file(tmp_path, monkeypatch):
    book = SearchLedger(tmp_path)

    def refuse(*a, **k):
        raise OSError

    monkeypatch.setattr(book, "_append", refuse)
    with pytest.raises(OSError):
        book.start(_sheet(game_world(), 0, 20), data_fingerprint="fp", model_code_version={})
    assert not list(tmp_path.rglob("*.json"))


def test_changed_data_does_not_reopen_the_second_look(tmp_path):
    """One day's price moved: fewer draws are blocked, as many pass with nothing to do."""
    runs = _Runs(tmp_path)
    runs(0, 40)
    runs.change_prices(1.01)
    few = runs(0, 20)
    assert MISSING in few.evaluation.decision["degraded_reasons"]
    assert few.evaluation.nulls.main.details["same_seed"]["needed"] == 40
    same = runs(0, 40)
    assert MISSING not in same.evaluation.decision["degraded_reasons"]
    assert same.evaluation.nulls.main.details["same_seed"]["from_run"] is None


@pytest.mark.parametrize("factor", [1.0 + 1e-9, 1.0 + 1e-7])
def test_almost_unchanged_data_never_stands_on_the_fewer_draws(tmp_path, factor):
    """The draws agree within the tolerance (the longest series is used) or they do not (blocked)."""
    runs = _Runs(tmp_path)
    runs(0, 40)
    runs.change_prices(factor)
    r = runs(0, 20)
    blocked = MISSING in r.evaluation.decision["degraded_reasons"]
    assert blocked != (r.evaluation.nulls.main.draws == 40)


def test_the_shuffle_test_added_after_a_run_without_one_is_not_missing_anything(tmp_path):
    runs = _Runs(tmp_path)
    first = runs(0, None, question="another wording")  # so that no sheet hash tells
    assert _body(runs, first.ledger["run_id"])["asked"] == {"relabel": 0, "random_text": 0}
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
    assert same_seed_runs(entries, ids[-1]) == [ids[2]]


@pytest.mark.parametrize(
    "main,text,fix,field",
    [
        ({"same_seed": {"needed": 60}}, {"same_seed": {"needed": 30}},
         "run this test again with at least 60 draws and at least 30 random-text draws", "evaluation.nulls.draws"),
        ({}, {"same_seed": {"needed": 30}}, "run this test again with at least 30 random-text draws",
         "evaluation.nulls.random_text_draws"),
        ({"pooled": {"needed": 40}, "same_seed": {"needed": None}}, None,
         "run the earlier seeds of this test again with at least 40 draws, then this one", None),
        ({"pooled": {"missing": 1}}, None,  # a result of 0.1.1
         "run the earlier seeds of this test again, so that their draws are stored, then this one", None),
    ],
)  # fmt: skip
def test_the_reason_says_the_way_out(main, text, fix, field):
    body = {"nulls": {"main": {"details": main}, "random_text": None if text is None else {"details": text}}}
    reason = conclusion_mod._reason(MISSING, body, None)
    assert (reason["fix"], reason["field"]) == (fix, field)


# --- the count of an earlier run ------------------------------------------------------------------------------


def test_where_the_count_of_an_earlier_run_is_read(tmp_path):
    """The draw file, then the leg an older version stored, then the sheet hash, then nothing."""
    w, book = game_world(), SearchLedger(tmp_path)
    old = {"distribution": None, "version": None}
    for draws in (None, 60, 20):
        book.start(_sheet(w, 0, draws), data_fingerprint="fp", model_code_version=old)
    none, sixty, twenty = book.entries()
    now = _sheet(w, 0, 20)

    def asked(e, kind="relabel"):
        return null_draws_asked(tmp_path, e, now, kind)

    assert [asked(e) for e in (none, sixty, twenty)] == [(0, "known"), (60, "known"), (20, "known")]
    f = tmp_path / null_draws_file(sixty.run_id)
    body = json.loads(f.read_text(encoding="utf-8"))
    del body["asked"]
    f.write_text(json.dumps({**body, "legs": {"relabel": {"draws": 60}}}), encoding="utf-8")
    assert asked(sixty) == (60, "known") and asked(sixty, "random_text") == (None, "unknown")
    f.write_text("{", encoding="utf-8")
    assert asked(sixty) == (None, "unknown")
    for e in (none, sixty, twenty):
        (tmp_path / null_draws_file(e.run_id)).unlink()
    assert [asked(e) for e in (none, sixty, twenty)] == [(0, "known"), (None, "older"), (20, "known")]


def test_random_text_draws_have_their_own_count():
    """``random_text_draws`` other than ``draws``: each leg reads its own."""
    sheet = _sheet(game_world(), 0, 60)
    ns = sheet.evaluation.nulls.model_copy(update={"random_text_draws": 25})
    both = sheet.model_copy(update={"evaluation": sheet.evaluation.model_copy(update={"nulls": ns})})
    assert [null_draws_of_sheet(s, k) for s in (sheet, both) for k in ("relabel", "random_text")] == [
        60,
        60,
        60,
        25,
    ]


def test_the_random_text_leg_of_a_run_stands_on_its_own_longest_series(tmp_path):
    cat = panel_catalog(panel_data(tmp_path / "panel"))

    def run(name, draws, text):
        nulls = {"kind": "relabel", "draws": draws, "random_text": "auto", "random_text_draws": text}
        sheet = text_sheet(TERMS, "2023-03-01", "2024-06-30", hypothesis={"quantity": "signal_link", "direction": "greater"},
                           evaluation={"lookahead_check": "off", "nulls": nulls})  # fmt: skip
        return run_backtest(
            sheet, cat, options=RunOptions(ledger=tmp_path / "ledger", out_dir=tmp_path / name)
        )

    first = run("a", 20, 30).evaluation.nulls
    again = run("b", 40, 22).evaluation.nulls
    assert (first.random_text.draws, again.random_text.draws) == (30, 30)
    assert again.random_text.p == first.random_text.p and again.main.draws == 40
    assert again.random_text.details["same_seed"]["asked"] == 22 and "same_seed" not in again.main.details
