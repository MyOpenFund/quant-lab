"""Rule 9 of the daily review of 2026-12-24: the null draws of seed twins (one sheet run again with another seed:
the same statistic series under the same settings, no new trial) are pooled into one p, so another seed is not a
free second draw of the shuffle test. Pure-noise worlds: no strategy here has an edge."""

from __future__ import annotations

import importlib
import json
from dataclasses import replace

import numpy as np
import pytest

from ledger_game import game_sheet, game_world
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.backtest.nulls import null_score
from quant_lab.backtest.search import null_draws_file
from quant_lab.stats._common import monte_carlo_p

DRAWS = 20


def _run(w, cat, ledger, out, seed: int, **over):
    sheet = game_sheet(
        w, seed, evaluation={"lookahead_check": "off", "nulls": {"kind": "relabel", "draws": DRAWS}}, **over
    )
    return run_backtest(sheet, cat, options=RunOptions(ledger=ledger, out_dir=out))


@pytest.fixture(scope="module")
def twins(tmp_path_factory):
    """Seeds 0, 1 and 2 of one pure-noise momentum sheet in one ledger: the second and third are seed twins."""
    root = tmp_path_factory.mktemp("twins")
    w = game_world()
    cat = w.catalog()
    runs = [_run(w, cat, root / "ledger", root / f"run{k}", k) for k in range(3)]
    return root, runs


def _compared(r) -> list[float]:
    """The run's own draws as its p reads them."""
    main = r.evaluation.nulls.main
    return [null_score(d, main.tail).statistic_gross for d in main.draws_detail]


@pytest.mark.slow
def test_each_run_stores_its_draws_in_the_ledger(twins):
    root, runs = twins
    for r in runs:
        f = root / "ledger" / null_draws_file(r.ledger["run_id"])
        body = json.loads(f.read_text(encoding="utf-8"))
        leg = body["legs"]["relabel"]
        assert leg["tail"] == r.evaluation.nulls.main.tail
        assert len(leg["compared"]) == DRAWS
        assert leg["compared"] == pytest.approx(_compared(r), nan_ok=True)


@pytest.mark.slow
def test_the_twins_draws_are_pooled_into_one_p(twins):
    _, runs = twins
    pooled: list[float] = []
    for k, r in enumerate(runs):
        main = r.evaluation.nulls.main
        pooled += _compared(r)
        want, used, _ = monte_carlo_p(np.asarray(pooled), main.observed, main.tail)
        assert r.evaluation.search.trials.seed_variants == k
        assert main.draws == DRAWS * (k + 1)
        assert r.evaluation.decision["null_p"] == pytest.approx(want)
        assert main.p == pytest.approx(want) and main.n_used == used
        if k:
            info = main.details["pooled"]
            assert info["seed_twins"] == k and info["draws"] == DRAWS * (k + 1) and info["missing"] == 0
            assert info["own_draws"] == DRAWS
            own, _, _ = monte_carlo_p(np.asarray(_compared(r)), main.observed, main.tail)
            assert info["p_own"] == pytest.approx(own)
            assert "null_pooled_over_seed_twins" in [d.code for d in main.disclosures]
        else:
            assert "pooled" not in main.details


@pytest.mark.slow
def test_the_seed_variants_disclosure_says_the_draws_are_pooled(twins):
    _, runs = twins
    d = next(d for d in runs[-1].result.disclosures if d.code == "seed_variants")
    assert "pooled" in d.message


@pytest.mark.slow
def test_a_twin_whose_draws_are_not_stored_blocks_significant(tmp_path):
    """A twin recorded before draws were stored (or whose file was removed): the pooled p cannot be formed, a
    shuffle-test reason that blocks only "significant"."""
    w = game_world()
    cat = w.catalog()
    first = _run(w, cat, tmp_path / "ledger", tmp_path / "a", 0)
    (tmp_path / "ledger" / null_draws_file(first.ledger["run_id"])).unlink()
    second = _run(w, cat, tmp_path / "ledger", tmp_path / "b", 1)
    main = second.evaluation.nulls.main
    assert main.details["pooled"]["missing"] == 1
    assert "seed_twin_draws_missing" in second.evaluation.decision["degraded_reasons"]
    c = second.result.conclusion
    assert c["status"] != "significant"
    if c["status"] == "cannot_answer":
        assert any(r["code"] == "seed_twin_draws_missing" for r in c["reasons"])


@pytest.mark.slow
def test_another_sheet_is_not_pooled(tmp_path):
    """Another lookback is another series: its own draws only."""
    w = game_world()
    cat = w.catalog()
    _run(w, cat, tmp_path / "ledger", tmp_path / "a", 0)
    other = {"model": {"name": "momentum", "version": "1", "params": {"lookback": 10, "skip": 0}}}
    r = _run(w, cat, tmp_path / "ledger", tmp_path / "b", 1, signal=other)
    assert "pooled" not in r.evaluation.nulls.main.details


def test_an_unrecorded_run_writes_no_draws(tmp_path):
    w = game_world()
    sheet = game_sheet(
        w, 0, evaluation={"lookahead_check": "off", "nulls": {"kind": "relabel", "draws": DRAWS}}
    )
    run_backtest(sheet, w.catalog(), options=RunOptions(ledger=False, out_dir=tmp_path / "a"))
    assert not list(tmp_path.rglob("nulls/*.json"))


def test_the_time_shift_is_not_pooled(twins):
    """The time shift enumerates offsets no seed moves: two seeds give the same draws, nothing to pool."""
    ev = importlib.import_module("quant_lab.backtest.evaluate")
    root, runs = twins
    r = runs[-1]
    own = replace(r.evaluation.nulls.main, kind="time_shift", details={})
    twins = [(x.ledger["run_id"], True, str(k)) for k, x in enumerate(runs[:-1])]
    assert ev._pooled(own, root / "ledger", twins, 2) is own


def _first_then(tmp_path, first_over: dict, second_over: dict, second_seed: int = 1, between=None):
    w = game_world()
    cat = w.catalog()
    first = _run(w, cat, tmp_path / "ledger", tmp_path / "a", 0, **first_over)
    if between is not None:
        between(tmp_path / "ledger", first)
    return first, _run(w, cat, tmp_path / "ledger", tmp_path / "b", second_seed, **second_over)


@pytest.mark.slow
def test_a_twin_in_another_family_is_pooled(tmp_path):
    """Review of #19: another family name plus another seed is still the same series."""
    _, second = _first_then(tmp_path, {}, {"family": "elsewhere"})
    assert second.evaluation.nulls.main.details["pooled"]["seed_twins"] == 1


@pytest.mark.slow
def test_a_twin_whose_series_file_is_gone_counts_as_missing(tmp_path):
    """Review of #19: removing the earlier seed's series file must not remove the twin."""
    from quant_lab.backtest.search import series_file_of

    def drop(led, first):
        (led / series_file_of(first.ledger["run_id"])).unlink()

    _, second = _first_then(tmp_path, {}, {}, between=drop)
    assert second.evaluation.nulls.main.details["pooled"]["missing"] == 1
    assert "seed_twin_draws_missing" in second.evaluation.decision["degraded_reasons"]


@pytest.mark.slow
def test_the_same_seed_under_another_id_is_not_pooled_twice(tmp_path):
    """Review of #19: the same seed draws the same draws: pooling them would only shrink the p."""
    first, second = _first_then(tmp_path, {}, {"id": "other-id"}, second_seed=0)
    main = second.evaluation.nulls.main
    assert "pooled" not in main.details and main.p == pytest.approx(first.evaluation.nulls.main.p)


@pytest.mark.slow
@pytest.mark.parametrize("damage", ["short", "strings"])
def test_a_damaged_draws_file_counts_as_missing(tmp_path, damage):
    def edit(led, first):
        f = led / null_draws_file(first.ledger["run_id"])
        body = json.loads(f.read_text(encoding="utf-8"))
        leg = body["legs"]["relabel"]
        if damage == "short":
            leg["compared"] = leg["compared"][:-1]
        else:
            leg["compared"] = ["x"] * len(leg["compared"])
        f.write_text(json.dumps(body), encoding="utf-8")

    _, second = _first_then(tmp_path, {}, {}, between=edit)
    assert second.evaluation.nulls.main.details["pooled"]["missing"] == 1


@pytest.mark.slow
def test_a_rerun_of_the_same_seed_is_not_a_missing_twin(tmp_path):
    """Second review of #19: an earlier run of the run's own seed without stored draws (written before them) is no
    twin: the same seed draws the same draws."""

    def forget(led, first):
        (led / null_draws_file(first.ledger["run_id"])).unlink()

    _, again = _first_then(tmp_path, {}, {}, second_seed=0, between=forget)
    main = again.evaluation.nulls.main
    assert "pooled" not in main.details
    assert "seed_twin_draws_missing" not in again.evaluation.decision["degraded_reasons"]


@pytest.mark.slow
def test_one_seed_group_is_pooled_from_its_run_with_draws(tmp_path):
    """An old run of seed 0 without draws, then seed 0 again (draws stored), then seed 1: seed 0 is pooled once."""
    w = game_world()
    cat = w.catalog()
    led = tmp_path / "ledger"
    old = _run(w, cat, led, tmp_path / "a", 0)
    (led / null_draws_file(old.ledger["run_id"])).unlink()
    _run(w, cat, led, tmp_path / "b", 0)
    third = _run(w, cat, led, tmp_path / "c", 1)
    info = third.evaluation.nulls.main.details["pooled"]
    assert (info["seed_twins"], info["missing"], info["draws"]) == (1, 0, 2 * DRAWS)


@pytest.mark.slow
def test_a_dry_run_seed_is_a_twin(tmp_path):
    """Second review of #19: a dry run's real run runs the seeded null too: dry-running seeds is no free draw."""
    w = game_world()
    cat = w.catalog()
    led = tmp_path / "ledger"
    sheet = game_sheet(
        w, 0, evaluation={"lookahead_check": "off", "nulls": {"kind": "relabel", "draws": DRAWS}}
    )
    dry = run_backtest(
        sheet, cat, options=RunOptions(ledger=led, out_dir=tmp_path / "dry", kind_of_run="dryrun")
    )
    assert dry.ledger["recorded"]
    r = _run(w, cat, led, tmp_path / "b", 1)
    assert r.evaluation.nulls.main.details["pooled"]["seed_twins"] == 1


def test_a_no_t_draw_is_scored_as_null_score_does():
    """Second review of #19: the stored draws read back as the p reads them."""
    ev = importlib.import_module("quant_lab.backtest.evaluate")
    from quant_lab.backtest.nulls import WORST_VALUE

    assert ev._scored([None], [True], "positive") == [WORST_VALUE["positive"]]  # a no-t net t: the worst
    assert np.isnan(ev._scored([None], [True], "positive", [True])[0])  # a gross t it never had stays missing
    assert np.isnan(ev._scored([None], [False], "positive")[0])


@pytest.mark.slow
def test_a_twin_drawn_at_another_count_is_pooled(tmp_path):
    """Third check of #19: raising evaluation.nulls.draws (as the pending sentence asks) keeps the earlier seed."""
    w = game_world()
    cat = w.catalog()
    led = tmp_path / "ledger"
    _run(w, cat, led, tmp_path / "a", 0)
    ev = {"lookahead_check": "off", "nulls": {"kind": "relabel", "draws": 2 * DRAWS}}
    r = run_backtest(
        game_sheet(w, 1, evaluation=ev), cat, options=RunOptions(ledger=led, out_dir=tmp_path / "b")
    )
    info = r.evaluation.nulls.main.details["pooled"]
    assert (info["seed_twins"], info["missing"], info["draws"]) == (1, 0, 3 * DRAWS)
