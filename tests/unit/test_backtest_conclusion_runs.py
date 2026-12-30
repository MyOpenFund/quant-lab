"""The conclusion of whole runs: worlds whose truth is known, through ``run_backtest`` and ``evaluate``, each answer
checked against what the world was built to hold. Fixed seeds are pinned with the figure they give."""

from __future__ import annotations

import importlib
import time

import pytest

from backtest_world import index_book_world, levered_crash_world
from conclusion_world import edge_world, hold_world, run
from ledger_game import noise, record_noise
from quant_lab.backtest.conclusion import conclude
from quant_lab.backtest.engine import RunOptions
from quant_lab.backtest.search import SearchLedger
from quant_lab.stats import sidak

ev = importlib.import_module("quant_lab.backtest.evaluate")
Z95 = 1.6448536269514722
Z80 = 0.8416212335729143


def _ledger(tmp_path_factory, name: str):
    return tmp_path_factory.mktemp(f"ledger-{name}")


# --- the worlds, one run each (module scope: the block is checked by several tests) ---------------------------


@pytest.fixture(scope="module")
def small_gain(tmp_path_factory):
    """Sharpe 0.4 over 10 years at 5 % a year: a true gain of 2 % a year, set as the useful gain. Seed 9 observes
    +0.64 % a year, below it."""
    w, s = edge_world(0.4, 10, vol_annual=0.05, seed=9, useful_gain=0.02)
    return run(w, s, ledger=_ledger(tmp_path_factory, "small")).result


@pytest.fixture(scope="module")
def eaten_by_costs(tmp_path_factory):
    """A book that picks five new names of ten each week (the edge follows them), 20 bp a trade: about +5 % a
    year over the matched book before costs, about 10 % a year of costs."""
    w = index_book_world(gross=1.0, years=3, drift_annual=0.0, selection_annual=0.10, cost_bp=20.0, n_names=10,
                         vol_annual=0.05, idio_annual=0.05, seed=0, n_long=5, rotate=True)  # fmt: skip
    return run(w, w.sheet(), ledger=_ledger(tmp_path_factory, "costs")).result


@pytest.fixture(scope="module")
def clear_loss(tmp_path_factory):
    """An edge of -5 % a year over the matched book (Sharpe -1 at 5 % a year), 5 years."""
    w, s = edge_world(-1.0, 5, vol_annual=0.05, seed=0)
    return run(w, s, ledger=_ledger(tmp_path_factory, "loss")).result


@pytest.fixture(scope="module")
def just_below(tmp_path_factory):
    """A true gain of 0.5 % a year at 0.5 % a year of volatility over 10 years: the noise of the average of 1 % a
    year over 40 years, so the best plausible case (about 0.76 % a year) stays below the 1 % useful gain."""
    w, s = edge_world(1.0, 10, vol_annual=0.005, seed=0)
    return run(w, s, ledger=_ledger(tmp_path_factory, "below")).result


@pytest.fixture(scope="module")
def lucky(tmp_path_factory):
    """No edge; 19 noise variants recorded first in the family, then the run of seed 13, whose judged p is 0.0076
    (+7.7 % a year by luck)."""
    led = _ledger(tmp_path_factory, "luck")
    w, s = edge_world(0.0, 3, vol_annual=0.05, seed=13, family="luck")
    book = SearchLedger(led)
    for k in range(1, 20):
        record_noise(book, s.model_copy(update={"seed": 100 + k}), noise(k))
    return run(w, s, ledger=led).result


@pytest.fixture(scope="module")
def bankrupt():
    w = levered_crash_world()
    return w.run().result


@pytest.fixture(scope="module")
def unrecorded(tmp_path_factory):
    w, s = edge_world(0.4, 2, vol_annual=0.05, seed=0)
    return run(w, s, ledger=False).result


@pytest.fixture(scope="module")
def nulls_not_run(tmp_path_factory):
    """Sharpe 2 over 3 years: the main test passes, no null was asked for."""
    w, s = edge_world(2.0, 3, vol_annual=0.05, seed=0)
    return run(w, s, ledger=_ledger(tmp_path_factory, "nonull")).result


@pytest.fixture(scope="module")
def too_few(tmp_path_factory):
    w = levered_crash_world(gross=1.0, crash_row=None, n_sessions=10)
    return w.run(options=RunOptions(ledger=_ledger(tmp_path_factory, "few"))).result


@pytest.fixture(scope="module")
def hold_null_fails(tmp_path_factory):
    """One name bought and held, Sharpe 0.8 over 20 years, judged against cash: the main test passes, but a book
    that holds the same name at other dates (the time shift) gains as much."""
    w, s = hold_world(
        0.8, 20, seed=0, draws=20, evaluation={"nulls": {"draws": 20, "time_shift": {"max_offsets": 20}}}
    )
    return run(w, s, ledger=_ledger(tmp_path_factory, "hold")).result


@pytest.fixture(scope="module")
def long_biased(tmp_path_factory):
    """One name held long (net exposure 1, judged against cash on the plain leg) after two other variants of the
    family: the plain leg is corrected over the three variants, not N_eff."""
    led = _ledger(tmp_path_factory, "biased")
    w, s = hold_world(1.0, 3, seed=1)
    book = SearchLedger(led)
    for k in (1, 2):
        record_noise(book, s.model_copy(update={"seed": 100 + k}), noise(k))
    return run(w, s, ledger=led).result


@pytest.fixture(scope="module")
def signal_link(tmp_path_factory):
    w, _ = edge_world(0.4, 2, vol_annual=0.05, seed=0)
    s = w.sheet(hypothesis={"quantity": "signal_link", "direction": "greater"})
    return run(w, s, ledger=_ledger(tmp_path_factory, "ic")).result


@pytest.fixture(scope="module")
def useful_gain_moved(tmp_path_factory):
    """Two runs of a family at the default useful gain, then a third at 0.005."""
    led = _ledger(tmp_path_factory, "moved")
    for ug in (None, None, 0.005):
        w, s = edge_world(0.4, 2, vol_annual=0.05, seed=0, useful_gain=ug, family="moved")
        r = run(w, s, ledger=led).result
    return r


RUNS = ("small_gain", "eaten_by_costs", "clear_loss", "just_below", "lucky", "bankrupt", "unrecorded",
        "nulls_not_run", "too_few", "hold_null_fails", "long_biased", "signal_link", "useful_gain_moved")  # fmt: skip


# --- the answers ------------------------------------------------------------------------------------------------


def test_small_gain_short_data(small_gain):
    c = small_gain.conclusion
    assert (c["status"], c["case"]) == ("cannot_conclude", "noise")
    n = c["numbers"]
    assert n["observed_annual"] == pytest.approx(0.00639, abs=5e-5)  # seed 9, below the true 2 % a year
    assert n["useful_gain"] == 0.02 and n["gain_to_settle_annual"] == pytest.approx(0.02)
    assert n["years_needed"] == pytest.approx(((Z95 + Z80) / 0.4) ** 2, rel=0.15)  # 38.6; seed 9 gives 37.3
    assert n["volatility_annual"] == pytest.approx(0.05, rel=0.15)
    assert "about 38 years" in c["text"]  # 37.3, rounded up in a sentence


def test_gain_eaten_by_costs(eaten_by_costs):
    g = eaten_by_costs.conclusion["gain"]
    assert g["gains"] == "no" and g["vs_reference_compounded"] < 0.0 and g["vs_reference_annual"] < 0.0
    assert g["compounded"] < 0.0 < g["gross_annual"]
    behind = round(100 * g["reference_compounded"], 1) - round(100 * g["compounded"], 1)
    assert f"No: behind by {behind:.1f} % a year" in g["text"]


def test_gain_eaten_by_costs_says_the_costs_did_it(eaten_by_costs):
    g = eaten_by_costs.conclusion["gain"]
    assert "% a year, put it behind: before them it was ahead." in g["text"]


def test_clear_loss(clear_loss):
    c = clear_loss.conclusion
    assert c["gain"]["gains"] == "no" and c["gain"]["thing"] == "loss"
    assert c["status"] == "no_useful_gain"
    assert c["numbers"]["best_annual"] < 0.01


def test_just_below_useful(just_below):
    c = just_below.conclusion
    assert (c["status"], c["case"]) == (
        "no_useful_gain",
        "plain",
    )  # the nulls are off: never significant_small
    n = c["numbers"]
    assert n["observed_annual"] > 0.0 and n["best_annual"] < n["useful_gain"] == 0.01
    assert c["gain"]["gains"] == "yes"


def test_luck_among_20(lucky):
    p = lucky.net_leg["judged"]["p_one_sided"]
    assert p < 0.05 and p == pytest.approx(0.0076, abs=5e-4)  # seed 13: lucky alone
    c = lucky.conclusion
    assert c["status"] in ("cannot_conclude", "no_useful_gain")
    assert c["numbers"]["tries"] == 20 and c["numbers"]["count_kind"] == "variants"
    assert c["numbers"]["corrected_p"] == pytest.approx(sidak(p, 20), rel=1e-9)


def _reason(c, code):
    found = [r for r in c["reasons"] if r["code"] == code]
    assert found, (code, c["reasons"])
    return found[0]


def test_cannot_answer_reasons(bankrupt, unrecorded, nulls_not_run, too_few):
    c = bankrupt.conclusion
    assert c["status"] == "cannot_answer" and _reason(c, "bankrupt")
    assert c["gain"]["gains"] in ("no", "even")  # the book is its own matched book: a tie, never "yes"
    c = unrecorded.conclusion
    assert c["status"] == "cannot_answer"
    assert "ledger" in _reason(c, "not_recorded")["fix"]
    c = nulls_not_run.conclusion
    assert nulls_not_run.decision["analytic_p_corrected"] < 0.05
    assert (c["status"], c["case"]) == ("cannot_answer", "nulls_not_run")
    assert _reason(c, "nulls_not_run")["field"] == "evaluation.nulls.draws"
    assert c["numbers"]["null_draws_proposed"] == 200
    c = too_few.conclusion
    assert c["status"] == "cannot_answer" and _reason(c, "too_few_observations")


def test_not_recorded_fix_names_the_option(unrecorded):
    assert "--ledger" in _reason(unrecorded.conclusion, "not_recorded")["fix"]


def test_buy_and_hold_null_fails(hold_null_fails):
    c = hold_null_fails.conclusion
    d = hold_null_fails.decision
    assert d["analytic_p_corrected"] < 0.05 and d["null_p"] >= 0.05
    assert (c["status"], c["case"]) == ("cannot_conclude", "shuffle")
    assert c["numbers"]["market_unmeasured"]  # no benchmark is declared: no comparison to look at
    assert "comparisons" not in {x["field"] for x in c["next"]}
    assert c["numbers"]["years_needed"] is None and "years of data" not in c["text"]


def test_buy_and_hold_null_fails_points_at_the_exposure(hold_null_fails):
    assert "exposure" in {x["field"] for x in hold_null_fails.conclusion["next"]}


def test_long_biased_book_counts_variants(long_biased):
    c = long_biased.conclusion
    n = c["numbers"]
    assert n["count_kind"] == "variants" and n["count"] == 3 and n["tries"] == 3
    p = long_biased.registered["p_one_sided"]
    assert n["corrected_p"] == pytest.approx(sidak(p, 3), rel=1e-9)
    assert n["corrected_level"] == pytest.approx(1 - 0.95 ** (1 / 3), rel=1e-9)
    expected = "cannot_conclude" if sidak(p, 3) >= 0.05 else "cannot_answer"  # no nulls: never significant
    if n["best_annual"] is not None and n["best_annual"] < n["useful_gain"]:
        expected = "no_useful_gain"
    assert c["status"] == expected


def test_signal_link_run(signal_link):
    c = signal_link.conclusion
    assert c["gain"]["gains"] == "not_a_return"
    assert "a year" not in c["gain"]["text"]
    assert c["status"] != "no_useful_gain"


def test_useful_gain_changed_disclosed(useful_gain_moved):
    found = [d for d in useful_gain_moved.disclosures if d.code == "useful_gain_changed"]
    assert len(found) == 1 and "0.01" in found[0].message and found[0].count == 1
    assert useful_gain_moved.conclusion["numbers"]["useful_gain"] == 0.005


def test_useful_gain_is_at_least_the_threshold(tmp_path):
    """A threshold above the useful gain a year raises it: no useful gain is measured beyond the threshold."""
    w, s = edge_world(0.4, 2, vol_annual=0.05, seed=0)
    s = w.sheet(threshold=0.02 / 252)
    c = run(w, s, ledger=tmp_path / "ledger").result.conclusion
    assert c["numbers"]["useful_gain"] == pytest.approx(0.02)


@pytest.mark.parametrize("name", RUNS)
def test_block_recomputes_from_stored_body(name, request):
    r = request.getfixturevalue(name)
    body = r.model_dump(mode="json", by_alias=True)
    stored = body.pop("conclusion")
    n = stored["numbers"]
    again = conclude(body, useful_gain=n["useful_gain"], volatility_annual=n["volatility_annual"],
                     net_mean_annual=stored["gain"]["net_annual"],
                     reference_compounded=stored["gain"]["reference_compounded"], shuffle=n["shuffle"])  # fmt: skip
    assert again == stored


@pytest.mark.parametrize("name", RUNS)
def test_plain_box_fields(name, request):
    r = request.getfixturevalue(name)
    c = r.conclusion
    assert r.plain.gain_text == c["gain"]["text"] and r.plain.conclusion_text == c["text"]
    assert r.plain.answer == "indication, not a test"
    assert r.decision is None or r.decision["verdict"] is None
    assert c["label"] == "exploratory" and c["computed_later"] is False


@pytest.mark.slow
def test_real_gain_long_data(tmp_path, monkeypatch):
    """Sharpe 0.8 over 40 years: the main test and the shuffle test on 20 draws pass, and the answer waits for 200 draws;
    were 20 enough, it would be significant. Budget 60 s."""
    t0 = time.perf_counter()
    w, s = edge_world(0.8, 40, vol_annual=0.05, seed=0, draws=20)
    real = run(w, s, ledger=tmp_path / "ledger", workers=4)
    body = real.result.model_dump(mode="json", by_alias=True)
    c, e = body.pop("conclusion"), real.evaluation
    assert (c["status"], c["case"]) == ("cannot_answer", "null_draws_too_few_to_pass"), c["text"]
    assert (
        c["text"].startswith("Cannot answer yet: ")
        and "20 draws here and can pass only from 200" in c["text"]
    )
    assert not e.decision["attainable"] and e.decision["null_p"] < 0.05
    monkeypatch.setattr(ev, "NULL_PASS_DRAWS_MIN", 20)
    body["decision"] = ev._decision(e.registered, e.search.correction, e.search.corrected_p, e.search.dsr, e.nulls, real,
                                    net_leg=e.net_leg)  # fmt: skip
    n = c["numbers"]
    c = conclude(body, useful_gain=n["useful_gain"], volatility_annual=n["volatility_annual"],
                 net_mean_annual=c["gain"]["net_annual"], reference_compounded=c["gain"]["reference_compounded"],
                 shuffle=n["shuffle"])  # fmt: skip
    assert c["status"] == "significant", c["text"]
    assert c["numbers"]["tries_text"] in c["text"] and "period kept aside" in c["text"]
    realised = c["numbers"]["observed_annual"] / c["numbers"]["volatility_annual"]
    assert 0.6 <= realised <= 1.0  # the judged series' appraisal Sharpe: the world is what it says
    print(f"wall time {time.perf_counter() - t0:.1f} s")


# the pinned worlds: their observed figures on the fixed seeds (a change of world or engine moves them)
PINNED = {
    "clear_loss": (-0.03439963001267005, -0.8457866020719613),
    "just_below": (0.005919738404392812, 1.2699045503296031),
    "nulls_not_run": (0.11547902480765726, 2.6943646739233307),
    "hold_null_fails": (0.08369967745728542, 0.5558176719066683),
    "long_biased": (0.12893877684176136, 0.9258494452457379),
    "eaten_by_costs": (-0.03938415647880727, -2.2726067186393433),
}


@pytest.mark.parametrize("name", sorted(PINNED))
def test_worlds_are_pinned(request, name):
    n = request.getfixturevalue(name).conclusion["numbers"]
    observed, sharpe = PINNED[name]
    assert n["observed_annual"] == pytest.approx(observed, rel=1e-9)
    assert n["observed_sharpe"] == pytest.approx(sharpe, rel=1e-9)


# --- a gain that is its market beta (daily reviews 2026-12-23, finding 11, and 2026-12-24, finding 5) ----------

SPX = {"instrument": "idx", "entity": "SPX"}
BETA_HYPOTHESIS = {"quantity": "excess_return", "direction": "greater", "benchmark": SPX}


def _beta_world(seed: int):
    """Ten names, no selection edge; the five held have a market beta of 1.8, the others 0.2; the market gains
    12 % a year at 14 % for 10 years: any gain of a book holding the first five is its beta."""
    return index_book_world(gross=1.0, years=10, drift_annual=0.12, n_names=10, n_long=5, vol_annual=0.14,
                            idio_annual=0.10, seed=seed, betas=[1.8] * 5 + [0.2] * 5)  # fmt: skip


def test_a_long_book_whose_gain_is_its_beta_says_so(tmp_path):
    """Seed 12: the net leg judges against the matched book and the main test passes on beta alone."""
    w = _beta_world(12)
    r = run(w, w.sheet(hypothesis=BETA_HYPOTHESIS), ledger=tmp_path).result
    c = r.conclusion
    assert r.decision["analytic_leg"] == "net_leg"
    assert c["text"].startswith("Cannot answer yet: the main test passes")
    assert r.risk["beta_dimson"] == pytest.approx(1.79, abs=0.01)
    assert r.comparisons["alpha"]["p_one_sided"] > 0.05
    assert (
        "it tends to move by 1.8 %: with that part taken out, what is left of the lead could be luck"
        in c["text"]
    )
    assert "excess_return_carries_beta" not in [
        d.code for d in r.disclosures
    ]  # the net leg is not against cash


def test_a_dollar_neutral_book_on_beta_discloses_its_beta(tmp_path):
    """Seed 1: long the high-beta names, short the low-beta ones, net 0: the plain leg judges it against cash."""
    w = _beta_world(1)
    s = w.sheet(
        hypothesis=BETA_HYPOTHESIS, portfolio={"quantile": {"n": 2, "long": "top", "short": "bottom"}}
    )
    r = run(w, s, ledger=tmp_path).result
    assert r.decision["analytic_leg"] == "registered"
    assert r.conclusion["text"].startswith("Cannot answer yet: the main test passes")
    assert "When the benchmark moves by 1 %, it tends to move by 0.81 %" in r.conclusion["text"]
    d = next(d for d in r.disclosures if d.code == "excess_return_carries_beta")
    assert "0.808" in d.message and "alpha" in d.message
