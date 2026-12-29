"""The conclusion of a backtest result: the figures behind its sentences (bars, bounds, the detectable gain, the
years a smaller gain would need) and the Sharpe a sheet needs before it runs."""

from __future__ import annotations

import json
import math
import re

import pytest

from quant_lab.backtest import conclusion as cm
from quant_lab.backtest.conclusion import Leg, figures, leg_of, sharpe_needed
from quant_lab.stats import sidak_level

Z95 = 1.6448536269514722
Z80 = 0.8416212335729143


def leg(**over) -> Leg:
    base = {
        "kind": "registered",
        "quantity": "excess_return",
        "direction": "greater",
        "threshold": 0.0,
        "estimate": 2e-4,
        "se": 1e-4,
        "nu": None,
        "n": 2520,
        "corrected_p": 0.02,
        "count": 1.0,
        "count_kind": "n_eff",
        "tries": 1,
        "reference": "cash",
        "units": "return per session",
    }
    base.update(over)
    return Leg(**base)


def test_figures_normal_closed_form():
    f = figures(leg(), useful_gain=0.01, volatility_annual=None)
    assert f.corrected_level == pytest.approx(0.05)
    assert f.crit == pytest.approx(1.644854, abs=1e-6)
    assert f.detectable == pytest.approx((Z95 + Z80) * 1e-4)
    assert f.noise_annual == pytest.approx(0.0252)
    assert f.years == 10.0
    assert f.detectable_over_noise == pytest.approx(2.486475, abs=1e-6)
    assert f.bar_annual == pytest.approx(Z95 * 1e-4 * 252)
    assert f.upper_annual == pytest.approx((2e-4 + Z95 * 1e-4) * 252)
    assert f.lower_annual is None
    assert f.sharpe_annual == pytest.approx(2e-4 / (1e-4 * math.sqrt(2520)) * math.sqrt(252))
    assert f.detectable_sharpe == pytest.approx(f.detectable / (1e-4 * math.sqrt(2520)) * math.sqrt(252))


def test_sidak_count_raises_level():
    one = figures(leg(), useful_gain=0.01, volatility_annual=None)
    f = figures(leg(count=12.0), useful_gain=0.01, volatility_annual=None)
    assert f.corrected_level == pytest.approx(sidak_level(0.05, 12))
    assert f.crit > one.crit and f.detectable > one.detectable
    over = figures(leg(count=12.0), useful_gain=0.01, volatility_annual=None, count=1.0)
    assert over.corrected_level == pytest.approx(0.05)


def _leg_for(detectable_annual: float, observed_annual: float, years: float = 10.0) -> Leg:
    """A normal-case leg whose 80 %-power detectable gain is ``detectable_annual`` over ``years``."""
    n = round(years * 252)
    se = detectable_annual / 252 / (Z95 + Z80)
    return leg(estimate=observed_annual / 252, se=se, n=n)


def test_years_needed_scaling():
    f = figures(
        _leg_for(0.06, 0.03), useful_gain=0.01, volatility_annual=0.08
    )  # 0.03 is below the bar (0.040)
    assert f.detectable_annual == pytest.approx(0.06)
    assert f.bar_annual == pytest.approx(0.06 * Z95 / (Z95 + Z80))
    assert f.target_annual == pytest.approx(0.03)
    assert f.years_needed == pytest.approx(40.0)
    assert f.volatility_needed == pytest.approx(0.08 * 0.03 / 0.06)
    assert not f.years_needed_over_cap
    assert figures(_leg_for(0.06, 0.03), useful_gain=0.01, volatility_annual=None).volatility_needed is None
    small = figures(_leg_for(0.06, 0.005), useful_gain=0.01, volatility_annual=0.08)
    assert small.target_annual == pytest.approx(0.01)
    assert small.years_needed is None and small.years_needed_over_cap  # 360 years, beyond the cap
    assert small.volatility_needed is None
    cleared = figures(_leg_for(0.06, 0.07), useful_gain=0.01, volatility_annual=0.08)
    assert cleared.years_needed is None and not cleared.years_needed_over_cap


def test_years_needed_never_at_or_below_the_years_used():
    f = figures(_leg_for(0.06, 0.059), useful_gain=0.01, volatility_annual=0.08)  # clears the bar
    assert f.years_needed is None
    g = figures(
        _leg_for(0.06, 0.03, years=10.0), useful_gain=0.065, volatility_annual=None
    )  # target above detectable
    assert g.years_needed is None and not g.years_needed_over_cap


def test_bounds_by_direction():
    less = figures(leg(direction="less", estimate=-2e-4), useful_gain=0.01, volatility_annual=None)
    assert less.upper_annual is None
    assert less.lower_annual == pytest.approx((-2e-4 - Z95 * 1e-4) * 252)
    assert less.bar_annual == pytest.approx(-Z95 * 1e-4 * 252)
    two = figures(leg(direction="two_sided"), useful_gain=0.01, volatility_annual=None)
    z975 = 1.959963984540054
    assert two.crit == pytest.approx(z975, abs=1e-9)
    assert two.upper_annual == pytest.approx((2e-4 + z975 * 1e-4) * 252)
    assert two.lower_annual == pytest.approx((2e-4 - z975 * 1e-4) * 252)
    shifted = figures(leg(threshold=1e-4), useful_gain=0.01, volatility_annual=None)
    base = figures(leg(), useful_gain=0.01, volatility_annual=None)
    assert shifted.bar_annual - base.bar_annual == pytest.approx(0.0252)
    assert shifted.upper_annual == pytest.approx(base.upper_annual)


def test_signal_link_has_no_year():
    f = figures(leg(quantity="signal_link", reference="not_a_return", units="rank correlation"),
                useful_gain=0.01, volatility_annual=0.08)  # fmt: skip
    for name in ("bar_annual", "upper_annual", "lower_annual", "detectable_annual", "noise_annual",
                 "target_annual", "years_needed", "volatility_needed", "detectable_sharpe", "sharpe_annual"):  # fmt: skip
        assert getattr(f, name) is None, name
    assert f.detectable == pytest.approx((Z95 + Z80) * 1e-4)
    assert not f.years_needed_over_cap


def test_no_figures_without_a_finite_se():
    f = figures(leg(se=0.0, estimate=0.0), useful_gain=0.01, volatility_annual=None)
    assert f.detectable is None and f.bar_annual is None and f.years_needed is None
    assert f.corrected_level == pytest.approx(0.05) and f.years == 10.0


def test_sharpe_needed_values():
    assert sharpe_needed(14, 12, "greater") == pytest.approx(0.92791, abs=1e-3)
    assert sharpe_needed(10, 1, "greater") == pytest.approx((Z95 + Z80) / math.sqrt(10), abs=1e-9)
    assert sharpe_needed(10, 1, "greater") == pytest.approx(0.78629, abs=1e-4)
    assert sharpe_needed(10, 20, "greater") == pytest.approx(1.15133, abs=1e-3)
    assert sharpe_needed(10, 1, "two_sided") > sharpe_needed(10, 1, "greater")
    assert sharpe_needed(10, 12, "greater") > sharpe_needed(10, 1, "greater")


def test_sentence_formatting_constants():
    assert cm.SENTENCE_PCT_DECIMALS == 1 and cm.SENTENCE_SHARPE_DECIMALS == 2
    assert cm.YEARS_NEEDED_CAP == 100


# --- the leg of a stored result -------------------------------------------------------------------------------


def _body(w, s):
    return w.real(s, ledger=None).result.model_dump(by_alias=True, mode="json")


@pytest.fixture(scope="module")
def three_bodies():
    from backtest_world import index_book_world

    w = index_book_world(gross=1.0, years=3, drift_annual=0.08, selection_annual=0.05, n_names=30,
                         idio_annual=0.05)  # fmt: skip
    neutral = _body(w, w.sheet(portfolio={"threshold": {"long_above": 0.5, "short_below": 0.5}}))
    full_n = _body(w, w.sheet(seed=2, evaluation={"net_leg": {"against": "cash"}}))
    net = _body(w, w.sheet(seed=3))
    return {"registered": neutral, "full_n": full_n, "net_leg": net}


def test_figures_match_stored_mde_on_each_leg(three_bodies):
    for kind, b in three_bodies.items():
        lg = leg_of(b)
        assert lg is not None and lg.kind == kind, kind
        q = b["hypothesis"]["quantity"]
        trials = b["search"]["trials"]
        assert lg.count == (trials["n"] if kind != "registered" else trials["n_eff"]), kind
        assert lg.count_kind == ("variants" if kind != "registered" else "n_eff")
        assert lg.tries == b["search"]["counts"]["family_variants"]
        f = figures(lg, useful_gain=0.01, volatility_annual=None)
        stored = b["mde"][q]
        assert f.corrected_level == pytest.approx(stored["level"], rel=1e-12), kind
        if stored["value"] is None:
            assert f.detectable is None, kind
        else:
            assert f.detectable == pytest.approx(stored["value"], rel=1e-12), kind
    q = "excess_return"
    assert all(
        b["mde"][q]["value"] is not None for b in three_bodies.values()
    )  # the comparison is not vacuous
    assert leg_of(three_bodies["net_leg"]).reference == "matched_book"
    assert leg_of(three_bodies["full_n"]).reference == "cash"


def test_leg_of_none_without_hypothesis(three_bodies):
    b = dict(three_bodies["registered"], hypothesis=None)
    assert leg_of(b) is None
    assert leg_of(dict(three_bodies["registered"], registered=None)) is None


def test_result_leg_of_delegates(three_bodies):
    from quant_lab.backtest.result import StrategyResult, _leg_of

    for kind, b in three_bodies.items():
        assert _leg_of(StrategyResult.model_validate(b))[0] == kind == cm.leg_kind(b)


# --- the status, its sentences, explanations and next actions --------------------------------------------------

DAY = 252


def body(*, estimate=0.04 / DAY, se=0.01 / DAY, n=2520, corrected_p=0.01, null="pass", degraded=(),
         quantity="excess_return", direction="greater", threshold=0.0, hypothesis=True, tries=3, n_eff=2.5,
         cagr=0.05, mean_gross=0.05 / DAY):  # fmt: skip
    """A stored result body with the fields the conclusion reads; ``null``: pass, fail, not_run or refused."""
    null_p = {"pass": 0.01, "fail": 0.3, "not_run": None, "refused": None}[null]
    notes = {"not_run": ["nulls_not_run"], "refused": ["null_refused"]}.get(null, [])
    legs = [] if null == "not_run" else [{"kind": "relabel", "status": "refused" if null == "refused" else "done",
                                          "p": null_p, "n_used": 200}]  # fmt: skip
    attainable = null in ("pass", "fail") and not degraded and corrected_p is not None
    reg = {"quantity": quantity, "direction": direction, "threshold": threshold, "estimate": estimate, "se": se,
           "t": 0.0, "nu": None, "p_one_sided": 0.01, "p_two_sided": 0.02, "n": n, "method": "ewc_mean",
           "reason": None, "extra": {}, "disclosures": []}  # fmt: skip
    units = "rank correlation" if quantity == "signal_link" else "return per session"
    return {
        "hypothesis": {"quantity": quantity, "direction": direction, "threshold": threshold}
        if hypothesis
        else None,
        "registered": reg,
        "net_leg": None,
        "decision": {
            "rule": "",
            "correction": "sidak",
            "analytic_p_corrected": corrected_p,
            "null_p": null_p,
            "null_legs": legs,
            "attainable": attainable,
            "not_enough_data": [],
            "degraded_reasons": list(degraded),
            "disclosures": notes,
            "verdict": None,
            "analytic_leg": "registered",
        },
        "search": {"trials": {"n": tries, "n_eff": n_eff}, "counts": {"family_variants": tries}},
        "mde": {quantity: {"units": units}},
        "metrics": {"cagr": cagr},
        "costs": {"mean_gross": mean_gross},
    }


def concl(b, **kw):
    kw.setdefault("useful_gain", 0.01)
    kw.setdefault("volatility_annual", 0.10)
    kw.setdefault("net_mean_annual", 0.045)
    return cm.conclude(b, **kw)


def answers(c):
    """The first word of each question of the gain block."""
    return {x["id"]: x["answer"] for x in c["gain"]["questions"]}


@pytest.mark.parametrize(
    ("analytic", "null", "degraded", "expected"),
    [
        ("pass", "pass", (), ("significant", "plain")),
        ("pass", "fail", (), ("cannot_conclude", "shuffle")),
        ("pass", "not_run", (), ("cannot_answer", "nulls_not_run")),
        ("pass", "refused", (), ("cannot_answer", "null_refused")),
        ("fail", "pass", (), ("cannot_conclude", "noise")),
        ("fail", "fail", (), ("cannot_conclude", "noise")),
        ("fail", "not_run", (), ("cannot_conclude", "noise")),
        ("fail", "refused", (), ("cannot_conclude", "noise")),
        ("pass", "pass", ("bankrupt",), ("cannot_answer", "degraded")),
        ("fail", "not_run", ("bankrupt",), ("cannot_answer", "degraded")),
    ],
)
def test_precedence_grid(analytic, null, degraded, expected):
    b = body(corrected_p=0.01 if analytic == "pass" else 0.3, null=null, degraded=degraded)
    c = concl(b)
    assert (c["status"], c["case"]) == expected
    assert c["status"] != "significant" or b["decision"]["attainable"]
    assert c["label"] == "exploratory"


def test_no_hypothesis_and_cut_run_cannot_answer():
    c = concl(body(hypothesis=False))
    assert c["status"] == "cannot_answer" and [r["code"] for r in c["reasons"]] == ["no_hypothesis"]
    assert c["reasons"][0]["field"] == "hypothesis"
    cut = concl(dict(body(), decision=None))
    assert cut["status"] == "cannot_answer" and [r["code"] for r in cut["reasons"]] == ["evaluation_not_run"]
    gone = concl(body(corrected_p=None))
    assert gone["status"] == "cannot_answer" and gone["reasons"][0]["code"] == "analytic_leg_unavailable"


def test_bankrupt_still_answers_gain():
    c = concl(body(estimate=-0.2 / DAY, degraded=("bankrupt",), cagr=None), net_mean_annual=-0.25)
    assert c["gain"]["gains"] == "no" and c["gain"]["vs_reference_annual"] < 0
    assert c["status"] == "cannot_answer"
    assert c["reasons"][0]["code"] == "bankrupt" and c["reasons"][0]["fix"]
    assert c["text"].startswith("Cannot answer")


def test_every_reason_has_a_fix():
    from quant_lab.backtest.result import REASON_WORDS

    extra = {
        "no_hypothesis",
        "nulls_not_run",
        "null_refused",
        "analytic_leg_unavailable",
        "evaluation_not_run",
    }
    assert set(REASON_WORDS) | extra <= set(cm.REASONS)
    for sentence, _field, fix in cm.REASONS.values():
        assert sentence and fix
    c = concl(body(degraded=("a_new_reason",)))
    assert "a new reason" in c["reasons"][0]["text"]


def test_significant_small():
    # unlikely to be luck (both tests pass) yet even the upper bound stays below the useful gain
    b = body(estimate=0.004 / DAY, se=0.001 / DAY, corrected_p=0.001, null="pass")
    c = concl(b, useful_gain=0.01)
    assert c["numbers"]["best_annual"] < 0.01
    assert (c["status"], c["case"]) == ("no_useful_gain", "significant_small")
    assert "unlikely to be luck" in c["text"] and "+1.0 %" not in c["text"] and "1.0 %" in c["text"]


def test_clear_loss_is_no_useful_gain():
    c = concl(body(estimate=-0.05 / DAY, se=0.01 / DAY, corrected_p=0.99), net_mean_annual=-0.055)
    assert c["gain"]["gains"] == "no" and answers(c)["beats"] == "no"
    assert (c["status"], c["case"]) == ("no_useful_gain", "plain")


def test_signal_link_sentences():
    b = body(quantity="signal_link", estimate=0.02, se=0.01, corrected_p=0.3)
    c = concl(b, net_mean_annual=None)
    assert "a year" not in c["gain"]["text"]
    assert c["gain"]["gains"] == "not_a_return"
    assert "no useful gain" in c["text"].lower() and "not available" in c["text"]
    small = concl(
        body(quantity="signal_link", estimate=0.0001, se=0.01, corrected_p=0.9), net_mean_annual=None
    )
    assert small["status"] != "no_useful_gain"


def test_less_reads_as_hypothesised():
    c = concl(body(direction="less", estimate=-0.03 / DAY, corrected_p=0.01))
    assert c["gain"]["gains"] == "yes"
    assert answers(c)["beats"] == "no"  # the word answers the question, the tail the hypothesis
    assert "The hypothesis says it does worse, and it does." in c["gain"]["text"]
    assert "went below -" in c["text"] and "Sharpe ratio" in c["text"] and "exceed" not in c["text"]
    noisy = concl(body(direction="less", estimate=-0.01 / DAY, corrected_p=0.4))
    assert "fall below -" in noisy["text"] and "% a year" not in noisy["text"]


def test_threshold_names_its_cause():
    c = concl(body(corrected_p=0.3))
    nb = c["numbers"]
    assert c["status"] == "cannot_conclude"
    text = c["text"]
    assert f"Its tested Sharpe ratio is {nb['observed_sharpe']:.2f}" in text
    assert f"it had to exceed {nb['bar_sharpe']:.2f}" in text
    assert f"{round(nb['years'])} years" in text and f"{nb['tries']} tries" in text
    assert f"about {nb['noise_sharpe']:.2f} either way" in c["why"]
    assert "3 tries counted (2.5 independent)" in text  # 3 tries, N_eff 2.5
    same = concl(body(corrected_p=0.3, n_eff=3.0))
    assert "independent" not in same["text"]


def _pct(v: float) -> str:
    return f"{abs(v) * 100:.1f} %"


def test_years_needed_sentence():
    proposed = concl(
        body(estimate=0.02 / DAY, se=0.012 / DAY, corrected_p=0.3, null="fail"), useful_gain=0.01
    )
    assert proposed["case"] == "noise"
    assert proposed["numbers"]["years_needed"] is not None and "about" in proposed["text"]
    tiny = concl(body(estimate=0.001 / DAY, se=0.03 / DAY, corrected_p=0.6), useful_gain=0.0)
    assert tiny["numbers"]["years_needed_over_cap"] and "more than 100 years" in tiny["text"]
    shuffle = concl(body(corrected_p=0.01, null="fail"))
    assert shuffle["case"] == "shuffle" and shuffle["numbers"]["years_needed"] is None
    assert "years of data" not in shuffle["text"]


def test_next_actions():
    by = {
        "cannot_conclude": concl(body(corrected_p=0.3)),
        "significant": concl(body()),
        "no_useful_gain": concl(body(estimate=-0.05 / DAY, corrected_p=0.99)),
        "cannot_answer": concl(body(null="not_run")),
    }
    fields = {s: [a["field"] for a in c["next"]] for s, c in by.items()}
    assert "period.start" in fields["cannot_conclude"]
    assert "period.end" in fields["significant"]
    assert "hypothesis" in fields["no_useful_gain"]
    assert "evaluation.nulls.draws" in fields["cannot_answer"]
    for c in by.values():
        for a in c["next"]:
            assert "until it passes" not in a["action"] + a["why"]
            if a.get("new_try"):
                assert "this counts as a new try" in a["why"]
    assert any(a.get("new_try") for a in by["cannot_conclude"]["next"])


def _texts():
    yield from cm.TEMPLATES.values()
    yield from cm.WHY.values()
    for actions in cm.NEXT.values():
        for a in actions:
            yield a["action"]
            yield a["why"]
    for sentence, _field, fix in cm.REASONS.values():
        yield sentence
        yield fix


def test_templates_lint():
    from quant_lab.report.lint import PLACEHOLDER, lint_narrative

    blocks = [concl(body()), concl(body(corrected_p=0.3)), concl(body(null="fail")),
              concl(body(quantity="signal_link", estimate=0.02, se=0.01)), concl(body(direction="less"))]  # fmt: skip
    for t in _texts():
        assert lint_narrative(t, plain_section=True) == [], t
        low = t.lower()
        for banned in ("must make", "target", "analytic p", "null p"):
            assert banned not in low, (banned, t)
        for m in PLACEHOLDER.finditer(t):
            path = m.group("path").split(".")
            assert any(_has(b, path) for b in blocks), (m.group(0), t)


def _has(block, path) -> bool:
    cur = block
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return False
        cur = cur[p]
    return True


def test_fill_formats():
    block = {"gain": {"net_annual": 0.041, "vs_reference_annual": -0.008}, "numbers": {"tries": 12.0,
             "detectable_sharpe": 0.92791, "years_needed": 38.6, "null_p": 0.2034, "bar_annual": 0.052,
             "noise_annual": None}}  # fmt: skip
    assert cm.fill("{{ gain.net_annual | pct }}", block) == "+4.1 %"
    assert cm.fill("{{ gain.vs_reference_annual | pct }}", block) == "-0.8 %"
    assert cm.fill("{{ numbers.bar_annual | pct }}", block) == "+5.2 %"  # a bar is a level: signed
    assert cm.fill("{{ numbers.noise_annual_x | pct }}", {"numbers": {"noise_annual_x": 0.012}}) == "1.2 %"
    assert cm.fill("{{ numbers.tries | num }}", block) == "12"
    assert cm.fill("{{ numbers.detectable_sharpe | num }}", block) == "0.93"
    assert cm.fill("{{ numbers.years_needed | num }}", block) == "39"
    assert cm.fill("{{ numbers.null_p | pct }}", block) == "20.3 %"
    assert cm.fill("{{ numbers.noise_annual | pct }}", block) == "not available"


def test_conclude_is_deterministic():
    import json

    a, b = concl(body()), concl(body())
    assert a == b
    json.dumps(a, allow_nan=False)
    assert a["computed_later"] is False and concl(body(), computed_later=True)["computed_later"] is True


def test_today_count_overrides():
    c = concl(body(corrected_p=0.01), count=40.0, tries=40, corrected_p=0.3)
    assert c["status"] == "cannot_conclude" and c["numbers"]["tries"] == 40
    assert c["numbers"]["corrected_level"] == pytest.approx(sidak_level(0.05, 40))


# --- inputs a sentence must survive ------------------------------------------------------------------------------


def test_clear_loss_prints_its_best_case_signed():
    c = concl(body(estimate=-0.05 / DAY, se=0.01 / DAY, corrected_p=0.999), net_mean_annual=-0.055)
    assert c["numbers"]["best_annual"] < 0
    assert "best plausible case stays below the 1.0 % a year" in c["text"] and "3.0 %" not in c["text"]


def test_a_loss_is_never_called_a_gain():
    sig = concl(body(direction="two_sided", estimate=-0.04 / DAY, corrected_p=0.01))
    assert (
        sig["status"] == "significant" and "this shortfall against cash is unlikely to be luck" in sig["text"]
    )
    noisy = concl(body(estimate=-0.01 / DAY, se=0.012 / DAY, corrected_p=0.8), useful_gain=-1.0)
    assert noisy["case"] == "noise" and "this gain" not in noisy["text"] and "this shortfall" in noisy["text"]
    less_up = concl(
        body(direction="less", estimate=0.01 / DAY, se=0.012 / DAY, corrected_p=0.8), useful_gain=-1.0
    )
    assert "shortfall could be luck" not in less_up["text"]


def test_years_needed_counts_from_the_threshold():
    # threshold 2 % a year: a 3 % gain is 1 % beyond it; detectable is a distance beyond the threshold
    b = body(threshold=0.02 / DAY, estimate=0.03 / DAY, se=0.012 / DAY, corrected_p=0.3)
    c = concl(b, useful_gain=0.03)
    nb = c["numbers"]
    assert nb["years_needed"] is None and nb["years_needed_over_cap"]  # 10 x (3.5/1)^2 = 122 years
    assert "beyond the threshold" in c["why"]


def test_null_reasons_do_not_block_an_answer_the_main_test_gives():
    c = concl(body(corrected_p=0.6, degraded=("independent_shifts_below_min",)))
    assert (c["status"], c["case"]) == ("cannot_conclude", "noise")
    sig = concl(body(corrected_p=0.01, degraded=("null_draws_below_20",)))
    assert sig["status"] == "cannot_answer" and sig["reasons"][0]["code"] == "null_draws_below_20"
    bk = concl(body(corrected_p=0.6, degraded=("bankrupt", "null_draws_below_20")))
    assert bk["status"] == "cannot_answer" and [r["code"] for r in bk["reasons"]] == ["bankrupt"]


def test_signal_link_never_prints_a_missing_number():
    for b in (body(quantity="signal_link", estimate=0.02, se=0.01, corrected_p=0.01, null="fail"),
              body(quantity="signal_link", estimate=0.02, se=0.01, corrected_p=0.4)):  # fmt: skip
        c = concl(b, net_mean_annual=None)
        for t in (c["text"], c["why"], c["gain"]["text"]):
            assert "not available a year" not in t and "a year" not in t, t
            assert "not available" not in t.replace("is not available for a link", ""), t


def test_a_missing_estimate_is_not_a_missing_hypothesis():
    c = concl(body(estimate=None, corrected_p=None))
    assert "no hypothesis" not in c["gain"]["text"] and "could not be computed" in c["gain"]["text"]
    assert "+5.0 % a year after costs" in c["gain"]["text"]
    cut = concl(dict(body(), decision=None))
    assert "no hypothesis" not in cut["gain"]["text"] and cut["gain"]["gains"] == "yes"


def test_a_book_identical_to_its_reference_has_nothing_to_judge():
    c = concl(body(estimate=0.0, se=0.0, corrected_p=1.0))
    assert c["status"] == "cannot_answer" and c["reasons"][0]["code"] == "nothing_to_judge"
    assert "not available" not in c["text"]


def test_no_scientific_notation_in_sentences():
    block = {"numbers": {"count": 123.4, "small": 1.2e-5, "n": 2.53}}
    assert cm.fill("{{ numbers.count | num }}", block) == "123"
    assert cm.fill("{{ numbers.small | num }}", block) == "0.000012"
    assert cm.fill("{{ numbers.n | num }}", block) == "2.5"


def test_non_finite_inputs_never_reach_a_sentence():
    b = body(corrected_p=0.3)
    b["search"]["trials"]["n_eff"] = float("nan")
    c = concl(b, net_mean_annual=float("nan"), volatility_annual=float("nan"))
    for t in (c["text"], c["why"], c["gain"]["text"]):
        assert "nan" not in t.lower(), t
    assert c["numbers"]["volatility_annual"] is None
    zero_nu = body()
    zero_nu["registered"]["nu"] = 0
    assert "nan" not in concl(zero_nu)["text"].lower()


def test_attainable_guards_significant_on_every_path():
    b = body()
    b["decision"]["attainable"] = False
    assert concl(b)["status"] == "cannot_answer"
    assert concl(b, corrected_p=0.01)["status"] == "cannot_answer"
    small = body(estimate=0.004 / DAY, se=0.001 / DAY, corrected_p=0.001)
    small["decision"]["attainable"] = False
    assert concl(small)["case"] == "plain"


def test_counts_read_as_words():
    one = concl(body(corrected_p=0.3, tries=1, n_eff=1.0))
    assert "1 try counted" in one["text"] and "1 tries" not in one["text"]
    short = concl(body(corrected_p=0.3, n=100))
    assert "over 0 years" not in short["text"] and "0.4 years" in short["text"]


def test_sharpe_needed_refuses_bad_inputs():
    from quant_lab.errors import QuantLabError

    with pytest.raises(QuantLabError):
        sharpe_needed(10, 1, "sideways")
    with pytest.raises(QuantLabError):
        sharpe_needed(10, 0, "greater")


# --- less, two-sided and thresholds ------------------------------------------------------------------------------


def _signed(v: float) -> str:
    return f"{v * 100:+.1f} %"


def test_best_case_is_in_the_frame_of_the_gain_line():
    two = concl(body(direction="two_sided", estimate=-0.004 / DAY, se=0.001 / DAY, corrected_p=0.001))
    assert (
        two["status"] == "no_useful_gain"
        and "the shortfall against cash is unlikely to be luck" in two["text"]
    )
    assert (
        "plausible range stays within 1.0 % a year either way" in two["text"] and "0.6 %" not in two["text"]
    )
    less = concl(body(direction="less", estimate=-0.004 / DAY, se=0.001 / DAY, corrected_p=0.001))
    assert "the shortfall against cash is unlikely to be luck" in less["text"] and "0.6 %" not in less["text"]
    up = concl(body(direction="less", estimate=0.02 / DAY, se=0.002 / DAY, corrected_p=0.99))
    assert up["status"] == "no_useful_gain" and "1.6 %" not in up["text"]


def test_years_needed_names_what_is_settled():
    less = concl(body(direction="less", estimate=-0.03 / DAY, se=0.03 / DAY, corrected_p=0.4))
    assert "To catch a true Sharpe ratio of" in less["text"] and "a gain of" not in less["text"]
    two = concl(body(direction="two_sided", estimate=-0.03 / DAY, se=0.03 / DAY, corrected_p=0.4))
    assert "To catch a true Sharpe ratio of" in two["text"]
    for c in (less, two):
        assert "A gain is measured" not in c["why"] and "true gain" not in c["why"]


def test_thresholds_keep_their_sign():
    c = concl(
        body(threshold=-0.05 / DAY, estimate=-0.04 / DAY, se=0.01 / DAY, corrected_p=0.3), useful_gain=-0.045
    )
    assert c["numbers"]["bar_sharpe"] < 0 and f"exceed {c['numbers']['bar_sharpe']:.2f}" in c["text"]
    assert "beyond the threshold" in c["why"]
    two = concl(body(direction="two_sided", threshold=0.02 / DAY, estimate=-0.03 / DAY, se=0.04 / DAY,
                     corrected_p=0.4))  # fmt: skip
    assert two["numbers"]["years_needed"] is None and not two["numbers"]["years_needed_over_cap"]  # no frame


def test_rounding_and_redundancy():
    zero = concl(body(estimate=0.0, se=0.03 / DAY, corrected_p=0.6))
    assert "this loss" not in zero["text"] and "+0.0 %" not in zero["text"] and "-0.0 %" not in zero["text"]
    near = concl(body(corrected_p=0.3, tries=7, n_eff=6.96))
    assert "(7 independent)" not in near["text"]
    ic = concl(body(quantity="signal_link", estimate=None, se=None, corrected_p=None), net_mean_annual=None)
    assert "gain against the next returns" not in ic["gain"]["text"]


def test_a_body_without_observations_cannot_answer():
    b = body(corrected_p=0.3)
    b["registered"]["n"] = 0
    c = concl(b)
    assert c["status"] == "cannot_answer" and "not available" not in c["why"] + c["text"]


def test_older_decision_without_degraded_reasons_reads_not_enough_data():
    b = body(corrected_p=0.6)
    d = b["decision"]
    del d["degraded_reasons"]
    d["not_enough_data"] = ["too_few_observations"]
    assert concl(b)["status"] == "cannot_answer"


def test_whole_years_under_two_read_without_a_decimal():
    assert cm.fill("{{ numbers.years | num }}", {"numbers": {"years": 1.0}}) == "1"
    assert cm.fill("{{ numbers.years | num }}", {"numbers": {"years": 0.996}}) == "1"
    assert cm.fill("{{ numbers.years | num }}", {"numbers": {"years": 1.4}}) == "1.4"


def test_gain_line_leads_with_the_compounded_return():
    c = concl(body(cagr=0.04, corrected_p=0.3), net_mean_annual=0.045, reference_compounded=0.019)
    g = c["gain"]["text"]
    assert g == (
        "Does it make money? Yes: +4.0 % a year after costs. "
        "Does it beat cash? Yes: by 2.1 % a year (cash gained 1.9 % a year)."
    )
    assert c["gain"]["vs_reference_compounded"] == pytest.approx(1.04 / 1.019 - 1)
    without = concl(body(cagr=0.04, corrected_p=0.3), net_mean_annual=0.045)
    assert answers(without) == {"money": "yes", "beats": "yes"}
    assert "Yes: its average day does better. No return a year can be given" in without["gain"]["text"]
    eaten = concl(body(cagr=0.01, estimate=0.001 / DAY, corrected_p=0.9), reference_compounded=0.02)
    assert eaten["gain"]["gains"] == "no" and answers(eaten) == {"money": "yes", "beats": "no"}
    bankrupt = concl(body(estimate=-0.2 / DAY, degraded=("bankrupt",), cagr=None), net_mean_annual=-0.25)
    assert answers(bankrupt) == {"money": None, "beats": "no"}


@pytest.mark.parametrize(
    ("cagr", "reference", "answer"),
    [
        (0.0104, 0.0096, "even"),  # 1.0 % and 1.0 %: the ratio, 0.08 %, read "yes"
        (0.0106, 0.0104, "yes"),  # 1.1 % and 1.0 %: the ratio, 0.02 %, read "even"
        (0.0104, 0.0106, "no"),
        (0.30, 0.2502, "yes"),
        (-0.0104, -0.0096, "even"),
    ],
)
def test_gains_and_beats_read_one_difference(cagr, reference, answer):
    """Both read the figures a sentence shows, so no rounding sets them apart."""
    c = concl(body(cagr=cagr, estimate=0.001 / DAY, corrected_p=0.9), reference_compounded=reference)
    assert c["gain"]["gains"] == answers(c)["beats"] == answer
    less = concl(
        body(cagr=cagr, estimate=0.001 / DAY, corrected_p=0.9, direction="less"),
        reference_compounded=reference,
    )
    turned = {"yes": "no", "no": "yes", "even": "even"}
    assert less["gain"]["gains"] == turned[answers(less)["beats"]] == turned[answer]


def test_sentences_speak_only_of_compounded_returns_and_sharpe_ratios():
    from quant_lab.report.lint import PLACEHOLDER

    allowed = {"gain.compounded", "numbers.lead_size", "numbers.reference_size", "numbers.costs_annual", "numbers.holding_size",
               "numbers.useful_gain", "numbers.null_p"}  # fmt: skip
    texts = list(cm.TEMPLATES.values()) + list(cm.WHY.values())
    for t in texts:
        if t != cm.TEMPLATES["beats.exposure"]:  # an average position, not an average return
            assert "on average" not in t, t
        for m in PLACEHOLDER.finditer(t):
            if m.group("filter") == "pct":
                assert m.group("path") in allowed, (m.group(0), t)


def test_a_compounded_loss_with_a_positive_mean_is_explained():
    # mean excess +2 % a year, but the swings turn it into a compounded shortfall against cash
    c = concl(body(cagr=0.01, estimate=0.02 / DAY, corrected_p=0.3), reference_compounded=0.02)
    assert (
        c["gain"]["gains"] == "no" and "its swings cost more than that once compounded" in c["gain"]["text"]
    )
    plain = concl(body(cagr=0.05, estimate=0.03 / DAY, corrected_p=0.3), reference_compounded=0.02)
    assert "swing" not in plain["gain"]["text"]


def test_costs_sentence_only_when_the_costs_turn_it():
    turned = "Its trading costs, 3.0 % a year, turned a gain into a loss."
    b = body(cagr=-0.01, estimate=-0.01 / DAY, corrected_p=0.9, mean_gross=0.02 / DAY)
    b["costs"]["mean_cost"] = 0.03 / DAY
    assert (
        concl(b, reference_compounded=0.0)["gain"]["text"]
        == f"Does it make money? No: -1.0 % a year after costs. {turned}"
    )
    b["costs"]["mean_cost"] = 0.005 / DAY  # still a loss with the costs added back
    assert "trading costs" not in concl(b, reference_compounded=0.0)["gain"]["text"]


def test_costs_sentence_is_on_the_basis_of_the_figures_beside_it():
    """Seen in a conversation: +9.5 % a year, 2.3 % behind, and "before costs it gains" with 1.2 % of costs. The average
    day was turned by the costs, the compounded figures shown were not."""
    b = body(cagr=0.095, estimate=-0.005 / DAY, corrected_p=0.9)
    b["costs"]["mean_cost"] = 0.012 / DAY
    c = concl(b, reference_compounded=0.121)
    assert "behind by 2.6 % a year (cash gained 12.1 % a year)" in c["gain"]["text"]
    assert "trading costs" not in c["gain"]["text"]
    b["costs"]["mean_cost"] = 0.03 / DAY
    c = concl(b, reference_compounded=0.121)
    assert "Its trading costs, 3.0 % a year, put it behind: before them it was ahead." in c["gain"]["text"]


def test_a_cut_run_with_a_hypothesis_is_not_a_missing_hypothesis():
    b = dict(body(), decision=None, registered=None)
    c = concl(b)
    assert "no hypothesis" not in c["gain"]["text"] and "cut short" in c["gain"]["text"]


def test_a_tie_is_neither_yes_nor_no():
    c = concl(body(estimate=0.0, se=0.0, corrected_p=1.0, cagr=None))
    assert c["gain"]["gains"] == "even" and answers(c)["beats"] == "even"


def test_one_year_reads_singular():
    c = concl(body(corrected_p=0.3, n=252))
    assert "over 1 year " in c["text"] or "over 1 year," in c["text"] and "1 years" not in c["text"]
    assert "1 years" not in c["why"]


# --- the answers as a person reads them -------------------------------------------------------------------------


def test_a_bankrupt_book_never_gains():
    b = body(estimate=0.02 / DAY, corrected_p=0.3, cagr=None)
    b["decision"]["bankrupt"] = {"session": "2010-09-20", "mode": "stop", "raw_final_attribution": 0.0}
    b["decision"]["degraded_reasons"] = ["bankrupt"]
    g = concl(b)["gain"]
    assert g["gains"] == "no" and g["text"] == "Does it make money? No: the book went bankrupt on 2010-09-20."


def test_signal_link_years_come_from_the_period():
    b = body(quantity="signal_link", estimate=0.02, se=0.01, corrected_p=0.4, n=52)
    b["metrics"]["sessions"] = 252.0
    c = concl(b, net_mean_annual=None)
    assert c["numbers"]["years"] == pytest.approx(1.0) and "0.2 years" not in c["why"]


def test_a_one_entity_slope_is_not_called_a_correlation():
    b = body(quantity="signal_link", estimate=0.0002, se=0.001, corrected_p=0.4)
    b["mde"]["signal_link"]["units"] = "slope per unit of score"
    t = concl(b, net_mean_annual=None)["gain"]["text"]
    assert "correlation" not in t and "slope" in t


def test_sharpe_to_settle_is_in_the_frame_of_the_bar():
    less = concl(body(direction="less", estimate=-0.01 / DAY, se=0.012 / DAY, corrected_p=0.4))
    assert less["numbers"]["sharpe_to_settle"] < 0 and "catch a true Sharpe ratio of -" in less["text"]
    thr = concl(body(threshold=0.02 / DAY, estimate=0.03 / DAY, se=0.03 / DAY, corrected_p=0.4, n=2520 * 4),
                useful_gain=0.0)  # fmt: skip
    nb = thr["numbers"]
    assert (
        nb["sharpe_to_settle"] == pytest.approx(nb["observed_sharpe"], rel=1e-9) or nb["years_needed"] is None
    )
    two = concl(body(direction="two_sided", threshold=0.02 / DAY, estimate=0.06 / DAY, se=0.03 / DAY,
                     corrected_p=0.4))  # fmt: skip
    assert "from the threshold of" in two["text"]


def test_years_needed_must_exceed_the_years_shown():
    b = body(estimate=0.01 / DAY, se=0.02 / DAY, corrected_p=0.4, n=2011)  # 7.98 years, shown as 8
    c = concl(b, useful_gain=0.2)
    yn = c["numbers"]["years_needed"]
    assert yn is None or math.ceil(yn) > 8


def test_period_changes_count_as_new_tries():
    for b in (body(corrected_p=0.3), body()):
        for a in concl(b)["next"]:
            if a["field"] in ("period.start", "period.end"):
                assert a["new_try"] and "this counts as a new try" in a["why"]


def test_a_main_test_that_passes_while_the_shuffle_test_waits_says_so():
    c = concl(body(corrected_p=0.01, null="not_run"))
    assert c["status"] == "cannot_answer"
    assert "the main test passes" in c["text"] and "200 draws" in c["text"]


def test_useful_gain_changed_reaches_the_sentence():
    b = body(corrected_p=0.3)
    b["disclosures"] = [{"code": "useful_gain_changed", "message": "earlier: 0.01", "count": 1}]
    assert "useful gain was changed" in concl(b)["text"]


def test_why_with_one_try_does_not_say_the_bar_rises():
    c = concl(body(tries=1, n_eff=1.0))
    assert c["status"] == "significant" and "bar rises" not in c["why"]


def test_settle_from_the_useful_gain_says_so():
    c = concl(body(estimate=0.001 / DAY, se=0.01 / DAY, corrected_p=0.8), useful_gain=0.02)
    assert c["numbers"]["settle_from_useful"] and "the useful gain" in c["text"]


def test_even_and_a_negative_yes_read_well():
    even = concl(body(estimate=0.0, se=0.01 / DAY, corrected_p=1.0, cagr=None))
    assert answers(even) == {"money": None, "beats": "even"}
    neg = concl(body(cagr=-0.05, estimate=0.01 / DAY, corrected_p=0.4), reference_compounded=-0.08)
    assert neg["gain"]["gains"] == "yes" and answers(neg) == {"money": "no", "beats": "yes"}


def test_sharpe_needed_uses_the_runs_t_and_bar_needed_is_lower():
    from scipy.stats import t as student_t

    from quant_lab.backtest.conclusion import bar_needed

    nu = 15
    a = sidak_level(0.05, 4)
    expect = (student_t.ppf(1 - a, nu) + student_t.ppf(0.8, nu)) / math.sqrt(1.0)
    assert sharpe_needed(1.0, 4, "greater", nu=nu) == pytest.approx(expect, rel=1e-12)
    assert sharpe_needed(1.0, 4, "greater", nu=nu) > sharpe_needed(1.0, 4, "greater")
    assert bar_needed(1.0, 4, "greater", nu=nu) == pytest.approx(student_t.ppf(1 - a, nu), rel=1e-12)
    assert bar_needed(10.0, 1, "greater") < sharpe_needed(10.0, 1, "greater")


def test_a_failed_shuffle_on_a_correlation_offers_no_benchmark():
    c = concl(
        body(quantity="signal_link", estimate=0.02, se=0.01, corrected_p=0.01, null="fail"),
        net_mean_annual=None,
    )
    assert c["case"] == "shuffle"
    assert all(a["field"] not in ("comparisons", "exposure") for a in c["next"])


def test_two_sided_with_a_threshold_proposes_no_years():
    c = concl(body(direction="two_sided", threshold=0.05 / DAY, estimate=0.06 / DAY, se=0.03 / DAY,
                   corrected_p=0.4), useful_gain=0.06)  # fmt: skip
    assert c["numbers"]["years_needed"] is None and not c["numbers"]["years_needed_over_cap"]
    assert "To catch" not in c["text"]


def test_cannot_answer_actions_that_change_the_sheet_are_new_tries():
    c = concl(body(degraded=("bankrupt", "too_few_observations")))
    by = {a["field"]: a for a in c["next"]}
    assert by["portfolio.gross"]["new_try"] and "this counts as a new try" in by["portfolio.gross"]["why"]
    assert by["period.start"]["new_try"]
    pending = concl(body(corrected_p=0.01, null="not_run"))
    assert all(not a["new_try"] for a in pending["next"])  # more draws do not make a new variant


def test_pending_sentence_reads_each_direction():
    c = concl(body(direction="two_sided", estimate=-0.05 / DAY, corrected_p=0.01, null="not_run"))
    assert "further than" in c["text"] and "cleared the bar of" not in c["text"]


def test_less_on_the_wrong_side_names_the_useful_gain():
    c = concl(body(direction="less", estimate=0.02 / DAY, se=0.04 / DAY, corrected_p=0.9), useful_gain=0.05)
    if c["numbers"]["years_needed"] is not None or c["numbers"]["years_needed_over_cap"]:
        assert "the useful gain" in c["text"]


def test_a_slope_is_not_called_a_rank_correlation_anywhere():
    b = body(quantity="signal_link", estimate=0.0002, se=0.001, corrected_p=0.4)
    b["mde"]["signal_link"]["units"] = "slope per unit of score"
    assert "rank correlation" not in concl(b, net_mean_annual=None)["text"]


def test_bar_needed_prints_two_decimals():
    assert cm.fill("{{ bar_needed | num }}", {"bar_needed": 1.7512}) == "1.75"


# --- daily reviews 2026-12-23 and 24, lot D and rules 4 and 9 -------------------------------------------------


def _with(b, **over):
    out = dict(b)
    out.update(over)
    return out


@pytest.mark.parametrize("null", ["pass", "fail", "not_run"])
@pytest.mark.parametrize("degraded", [(), ("bankrupt",)])
def test_a_failed_lookahead_test_cannot_answer_ahead_of_every_other_answer(null, degraded):
    """Rule 4 (2026-12-24): a model that read ahead gives no answer, whatever its tests say."""
    b = _with(body(null=null, degraded=degraded), lookahead_test={"status": "failed"})
    c = concl(b, reference_compounded=0.0)
    assert c["status"] == "cannot_answer" and c["case"] == "lookahead_failed"
    assert c["reasons"][0]["code"] == "lookahead_failed"
    assert c["text"].startswith("Cannot answer: the model read data from after its decisions")
    assert c["gain"]["gains"] is None and c["gain"]["read_ahead"] is True
    assert c["gain"]["text"].startswith(
        "The look-ahead test failed: the model read data from after its decisions"
    )
    assert "the shuffle test" not in c["text"] and "Sharpe" not in c["text"]


def test_a_broken_journal_cannot_answer():
    b = _with(body(), journal={"check": {"ok": False}})
    c = concl(b)
    assert c["status"] == "cannot_answer" and [r["code"] for r in c["reasons"]] == ["journal_check_failed"]
    assert c["gain"]["gains"] is None and "journal" in c["gain"]["text"]
    both = concl(_with(b, lookahead_test={"status": "failed"}))
    assert [r["code"] for r in both["reasons"]] == ["lookahead_failed", "journal_check_failed"]


@pytest.mark.parametrize("status", ["passed", "vacuous", "not_run", None])
def test_a_lookahead_test_that_did_not_fail_leaves_the_answer(status):
    b = _with(
        body(), lookahead_test=None if status is None else {"status": status}, journal={"check": {"ok": True}}
    )
    assert concl(b)["status"] == "significant"
    assert (
        concl(_with(body(), journal=None))["status"] == "significant"
    )  # an older result without a journal block


def test_the_sentences_name_the_tested_sharpe_ratio():
    """Finding 6 (2026-12-24): the figure is the tested one (EWC standard error, against the judged reference), not
    the plain Sharpe ratio of the metrics table."""
    for t in list(cm.TEMPLATES.values()) + list(cm.WHY.values()):
        low = t.lower()
        assert "its sharpe ratio" not in low, t
        assert "a sharpe ratio (the gain a year divided by how much the returns move" not in low, t
    c = concl(body(corrected_p=0.3), reference_compounded=0.0)
    assert "Its tested Sharpe ratio is" in c["text"]
    assert "returns that follow each other" in c["why"] and "against cash" in c["why"]


def _dsr_body(stored_p: float, t: float, n_eff: float = 2.0):
    """A result of the DSR route: its stored corrected p ``1 - DSR`` beside a registered t (normal, so its one-sided
    p is ``1 - Phi(t)``)."""
    from scipy.stats import norm

    b = body(corrected_p=stored_p, n_eff=n_eff, estimate=t * 0.01 / DAY)
    b["decision"]["correction"] = "dsr"
    b["registered"]["p_one_sided"] = float(norm.sf(t))
    return b


@pytest.mark.parametrize(("stored_p", "t"), [(0.06, 4.0), (0.01, 1.0)])
def test_an_older_dsr_route_result_is_restated_by_sidak(stored_p, t):
    """Finding 7 (2026-12-24): the status, the bar and the bound come from one route (a DSR that did not pass
    beside a bar cleared, then a DSR that passed beside a bar not cleared)."""
    from scipy.stats import norm

    from quant_lab.stats import sidak

    p_one_sided = float(norm.sf(t))
    b = _dsr_body(stored_p, t)
    c = cm.conclusion_of(b)
    want = sidak(p_one_sided, 2.0)
    assert c["numbers"]["corrected_p"] == pytest.approx(want)
    assert c["numbers"]["corrected_p_restated_from"] == {"correction": "dsr", "stored_p": stored_p}
    cleared = c["numbers"]["observed_sharpe"] > c["numbers"]["bar_sharpe"]
    assert cleared == (want < 0.05)
    assert (c["status"] == "cannot_conclude") == (not cleared)
    sidak_body = body(corrected_p=want, n_eff=2.0)
    assert cm.conclusion_of(sidak_body)["numbers"]["corrected_p_restated_from"] is None


def test_gross_is_net_with_the_costs_added_back():
    """Finding 8 (2026-12-24): with a cash rate, the gross excess over cash was below the net return in full."""
    day_cost = 0.002 / DAY
    b = body(mean_gross=0.1732 / DAY)  # 17.3 % over a 5 % cash rate
    b["costs"]["mean_cost"] = day_cost
    g = concl(b, net_mean_annual=0.2225)["gain"]
    assert g["gross_annual"] == pytest.approx(0.2225 + 0.002)
    assert g["gross_annual"] >= g["net_annual"]
    assert g["gross_excess_annual"] == pytest.approx(0.1732)
    assert concl(b, net_mean_annual=None)["gain"]["gross_annual"] is None


def _beta(b, beta, alpha_p, reason=None):
    b = dict(b)
    b["risk"] = None if beta is None else {"beta_dimson": beta}
    b["comparisons"] = {"alpha": {"estimate": 1e-5, "p_one_sided": alpha_p, "reason": reason}}
    return b


def test_a_significant_gain_says_its_beta_and_whether_alpha_passes():
    """Finding 5 (2026-12-24) and 11 (2026-12-23): a gain that is its market beta says so."""
    c = concl(_beta(body(), 1.79, 0.81))
    assert c["status"] == "significant"
    assert "When the benchmark moves by 1 %, it tends to move by 1.8 %: with that part taken out, what is left of the " \
           "gain could be luck (p 0.81)." in c["text"]  # fmt: skip
    assert c["numbers"]["beta"] == pytest.approx(1.79) and c["numbers"]["alpha_p"] == pytest.approx(0.81)
    assert any(a["action"] == "look at the benchmark comparison" for a in c["next"])
    passes = concl(_beta(body(), 1.79, 0.01))["text"]
    assert (
        "what is left of the gain is still unlikely to be luck (p 0.01, before counting the tries)" in passes
    )
    pending = concl(_beta(body(null="not_run"), 1.79, 0.81))
    assert pending["text"].startswith("Cannot answer yet") and "could be luck (p 0.81)" in pending["text"]
    unmeasured = concl(_beta(body(), None, None, reason="no_benchmark"))["text"]
    assert "How much of it is the market's was not measured: the test names no benchmark." in unmeasured
    noise = concl(_beta(body(corrected_p=0.3), 1.79, 0.81))["text"]
    assert "the benchmark moves" not in noise  # no claim, nothing to qualify
    older = concl(body())["text"]
    assert (
        "the benchmark moves" not in older and "the market's" not in older
    )  # a result without the blocks says nothing
    alpha = concl(_beta(body(quantity="alpha"), 1.79, 0.81))["text"]
    assert "the benchmark moves" not in alpha  # alpha already removes the market exposure


@pytest.mark.parametrize("null", ["pass", "fail"])
def test_no_benchmark_step_without_a_benchmark(null):
    look = "look at the benchmark comparison"
    status = "significant" if null == "pass" else "cannot_conclude"
    without = concl(_beta(body(null=null), None, None, reason="no_benchmark"))
    declared = concl(_beta(body(null=null), 1.79, 0.01))
    assert without["status"] == declared["status"] == status
    assert look in [a["action"] for a in declared["next"]]
    assert without["next"] == [a for a in declared["next"] if a["action"] != look] != []


def test_a_net_leg_that_cannot_judge_names_cash():
    """m1 of #16: exposure beyond the matched book's bound: no matched book ran."""
    b = body(corrected_p=None)
    b["decision"]["analytic_leg"] = "net_leg"
    b["net_leg"] = {"judged": None, "clamped": True, "against": "equal_weight", "gap": 10.0}
    lg = leg_of(b)
    assert lg.kind == "net_leg" and lg.reference == "cash"
    assert "matched book" not in concl(b)["gain"]["text"]


def test_three_gain_lines_give_the_compounded_return():
    """m6 of #16."""
    assert concl(body(hypothesis=False, cagr=0.051))["gain"]["text"] == (
        "Does it make money? Yes: +5.1 % a year after costs. No question was put to the engine, so it is compared with "
        "nothing."
    )
    none = concl(body(hypothesis=False, cagr=None))["gain"]
    assert "Not known" in none["text"] and none["gains"] is None
    even = concl(body(estimate=0.0, cagr=0.051), reference_compounded=0.051)["gain"]
    assert even["text"].endswith(
        "Does it beat cash? Even: the same return a year (cash gained 5.1 % a year)."
    )
    cut = concl(dict(body(cagr=0.02), registered=None))["gain"]["text"]
    assert cut == (
        "Does it make money? Not measured: the run was cut short; +2.0 % a year after costs over the part run."
    )


def test_a_two_sided_claim_reads_the_alpha_two_sided():
    """Review of #18: the alpha comparison is one-sided ``greater`` for a two-sided hypothesis."""
    b = _beta(body(direction="two_sided", estimate=-0.04 / DAY), 1.2, 0.995)
    c = concl(b)
    assert c["status"] == "significant"
    assert c["numbers"]["alpha_p"] == pytest.approx(0.01)
    assert (
        "what is left of the shortfall is still unlikely to be luck (p 0.01, before counting the tries)"
        in c["text"]
    )
    near = concl(_beta(body(direction="two_sided"), 1.2, 0.04))
    assert (
        near["numbers"]["alpha_p"] == pytest.approx(0.08)
        and "what is left of the gain could be luck" in near["text"]
    )


def test_a_gated_gain_line_gives_no_verdict():
    c = concl(_with(body(), lookahead_test={"status": "failed"}), reference_compounded=0.0)
    rest = c["gain"]["text"].removeprefix(cm.TEMPLATES["gain.read_ahead"])
    assert rest == "Does it make money? As booked: +5.0 % a year after costs."
    assert answers(c) == {"money": None}
    both = concl(_with(body(), lookahead_test={"status": "failed"}), reference_compounded=0.02)["gain"][
        "text"
    ]
    assert "Does it beat cash? As booked: by 3.0 % a year" in both and "Yes" not in both


def test_a_stored_conclusion_is_recomputed_when_the_lookahead_test_failed():
    """Review of #18: a result written before rule 4 keeps no stored answer that ignores a failed test."""
    b = body()
    b["conclusion"] = concl(body())
    assert b["conclusion"]["status"] == "significant"
    assert cm.conclusion_of(b) is b["conclusion"]  # nothing to gate: the stored block
    b["lookahead_test"] = {"status": "failed"}
    c = cm.conclusion_of(b)
    assert c["status"] == "cannot_answer" and c["case"] == "lookahead_failed" and c["computed_later"]


def test_an_alpha_claim_offers_no_benchmark_comparison():
    c = concl(_beta(body(quantity="alpha"), 1.79, 0.01))
    assert c["status"] == "significant" and all(a["field"] != "comparisons" for a in c["next"])


def test_a_two_sided_alpha_of_the_other_sign_does_not_carry_the_gain():
    """Second review of #18: a significantly negative alpha under a positive two-sided gain."""
    c = concl(_beta(body(direction="two_sided"), 1.2, 0.995))
    assert (
        c["numbers"]["alpha_p"] == pytest.approx(1.0)
        and "what is left of the gain could be luck" in c["text"]
    )


def test_an_alpha_hypothesis_never_offers_the_benchmark_comparison():
    c = concl(_beta(body(quantity="alpha", null="fail"), 1.79, 0.01))
    assert c["case"] == "shuffle" and all(a["field"] != "comparisons" for a in c["next"])


@pytest.mark.parametrize("bad", [["failed"], "failed", 3])
def test_conclusion_of_reads_a_damaged_lookahead_block(bad):
    b = body()
    b["conclusion"] = concl(body())
    b["lookahead_test"] = bad
    assert cm.conclusion_of(b) is b["conclusion"]
    assert cm.conclusion_of(dict(b, conclusion="not a block")) == "not a block"


def test_a_gated_line_without_a_verdict_keeps_its_words():
    c = concl(_with(body(hypothesis=False, cagr=0.05), lookahead_test={"status": "failed"}))
    assert (
        "No question was put to the engine" in c["gain"]["text"] and "As booked: +5.0 %" in c["gain"]["text"]
    )


def test_a_two_sided_net_leg_reads_the_alpha_on_its_own_side():
    """Third check of #18: when the net leg judges, the side is the judged estimate's, not the registered one's."""
    b = _beta(body(direction="two_sided"), 1.2, 0.995)  # registered estimate positive
    b["decision"]["analytic_leg"] = "net_leg"
    judged = {**b["registered"], "estimate": -0.04 / DAY, "extra": {"against": "equal_weight"}}
    b["net_leg"] = {"judged": judged, "against": "equal_weight", "gap": 1.0, "clamped": False}
    c = concl(b)
    assert (
        c["numbers"]["alpha_p"] == pytest.approx(0.01) and "is still unlikely to be luck (p 0.01" in c["text"]
    )


def test_conclusion_of_reads_damaged_stored_reasons():
    b = body()
    for bad in (3, [["code"]], [{"code": ["x"]}]):
        b["conclusion"] = {"status": "significant", "reasons": bad}
        assert cm.conclusion_of(b) is b["conclusion"]


# --- the next steps


SHORT = {"kind": "time_shift", "years_needed": 14, "names": 1}


def _every_step():
    """Each step the engine can offer, as a conclusion gives it."""
    for actions in cm.NEXT.values():
        yield from actions
    for shuffle in (
        None,
        SHORT,
        SHORT | {"names": 12},
        SHORT | {"years_needed": None},
        {"kind": "relabel", "years_needed": None, "names": 12},
    ):
        for code in cm.REASONS:
            yield from cm._next("cannot_answer", code, [cm._reason(code, {}, shuffle)], False, shuffle)
        for null in (REFUSED_ONE, REFUSED_FEW, REFUSED_TEXT):
            yield from cm._next(
                "cannot_answer",
                "null_refused",
                [cm._reason("null_refused", {"nulls": null}, shuffle)],
                False,
                shuffle,
            )


def _refusal(leg, message):
    return {
        leg: {"status": "refused", "disclosures": [{"code": "null_identity", "message": message, "count": 0}]}
    }


REFUSED_ONE = _refusal("main", "one entity: the relabelling null is the identity (use time_shift) (refused)")
REFUSED_FEW = _refusal(
    "main", "every decision has fewer than 2 scored names: the relabelling is the identity (refused)"
)
REFUSED_TEXT = _refusal(
    "random_text", "a random-text draw gave the real run's predictions at every decision (refused)"
)


ANOTHER_VALUE = {
    "period": {"start": "2011-01-03", "end": "2018-12-31", "as_of": "2020-01-31T00:00:00Z"},
    "period.start": "2008-01-02",
    "period.end": "2018-12-31",
    "signal": {"model": {"name": "momentum", "version": "1", "params": {"lookback": 63, "skip": 21}}},
    "universe": {"static": {"entities": ["A", "B"]}},
    "hypothesis": {"quantity": "excess_return", "direction": "two_sided"},
    "portfolio.gross": 0.5,
    "evaluation.net_leg": {"against": "cash"},
    "evaluation.nulls.kind": "relabel",
    "evaluation.nulls.draws": 400,
}
"""Another value of each field a step can name: only the change, never whether it counts."""


FEW = "null_draws_too_few_to_pass"


def _few(draws=20, degraded=(FEW,), **kw):
    """A main test that passes, and a shuffle test that would pass on ``draws`` draws."""
    b = body(degraded=degraded, **kw)
    b["decision"]["null_p"] = 1.0 / (1.0 + draws)
    return _with(
        b, nulls={"main": {"kind": "relabel", "status": "done", "draws": draws}, "random_text": None}
    )


def test_a_pass_on_few_draws_waits_for_200():
    """Decision of 2026-12-29: raising the draws one by one and stopping at the first pass is a second look."""
    c = concl(_few(), shuffle={"kind": "relabel", "years_needed": None, "names": 12})
    assert (c["status"], c["case"]) == ("cannot_answer", FEW)
    assert c["text"] == (
        f"Cannot answer yet: the main test passes (its tested Sharpe ratio, {c['numbers']['observed_sharpe']:.2f}, cleared "
        f"the bar of {c['numbers']['bar_sharpe']:.2f}), and the shuffle test must confirm it, but the shuffle test has 20 "
        "draws here and can pass only from 200 (run the shuffle test with 200 draws)."
    )
    assert [(r["code"], r["field"]) for r in c["reasons"]] == [(FEW, "evaluation.nulls.draws")]
    (step,) = c["next"]
    assert step["action"] == "run the shuffle test with 200 draws" and step["new_try"] is False
    assert step["plain"].startswith(
        "run the shuffle test with 200 draws (the same scores given to other instruments"
    )
    assert step["plain"].endswith("; it is not a new try")
    assert "a few more each time" in c["why"]


def test_a_link_whose_shuffle_test_has_few_draws_waits_too():
    c = concl(_few(40, quantity="signal_link", estimate=0.03, se=0.005), net_mean_annual=None)
    assert c["text"].startswith(
        "Cannot answer yet: the shuffle test has 40 draws here and can pass only from 200 (run"
    )


def test_few_draws_change_no_answer_the_main_test_gives_alone():
    noisy = concl(_few(corrected_p=0.3))
    assert (noisy["status"], noisy["case"]) == ("cannot_conclude", "noise")
    small = concl(_few(estimate=0.004 / DAY, se=0.001 / DAY, corrected_p=0.001))
    assert (small["status"], small["case"]) == ("no_useful_gain", "plain")


def test_few_draws_beside_another_reason_give_both_ways_out():
    c = concl(_few(degraded=("seed_twin_draws_missing", FEW)))
    assert (c["status"], c["case"]) == ("cannot_answer", "degraded") and c["text"].startswith(
        "Cannot answer: "
    )
    assert "run the shuffle test with 200 draws" in [a["action"] for a in c["next"]] and len(c["next"]) == 2


def test_new_try_is_what_the_ledger_counts():
    """Every step is applied to a sheet, and the ledger's own key says whether the result is another version."""
    import copy

    from quant_lab.backtest.sheet import SHEET_EXAMPLES, StrategySheet, parse_sheet, variant_hash

    base = variant_hash(parse_sheet(SHEET_EXAMPLES[0]))
    steps = list(_every_step())
    for step in steps:
        raw = copy.deepcopy(dict(SHEET_EXAMPLES[0]))
        if step["field"] is not None and step["field"].split(".")[0] in StrategySheet.model_fields:
            *parents, last = step["field"].split(".")
            node = raw
            for k in parents:
                node = node[k] if k in node else node.setdefault(k, {})
            node[last] = ANOTHER_VALUE[step["field"]]
        assert step["new_try"] is (variant_hash(parse_sheet(raw)) != base), step
    assert {s["new_try"] for s in steps} == {True, False}


def test_a_step_reads_without_knowing_the_sheet():
    for step in _every_step():
        said = step["plain"]
        assert said.startswith(step["action"])
        tails = [
            x
            for x in ("it counts as a new try", "(a new try)", "it is not a new try", "it is the same test")
            if x in said
        ]
        nothing_runs = re.match(r"look|stop|accept|report", step["action"])
        own_words = "different idea" in said  # another idea is not a try of this one
        assert len(tails) == (0 if nothing_runs or own_words else 1), said
        if tails:
            assert (tails[0] in ("it counts as a new try", "(a new try)")) is step["new_try"], said
        assert not (nothing_runs and step["new_try"])
        assert ("this counts as a new try" in step["why"]) is step["new_try"]
        assert not re.search(r"evaluation|_|`|hypothesis|\bnull|disclos|in the report", said), said
        assert not re.search(r"\bbar\b", said), said  # no step tells how to get through it
    for text in cm.TEMPLATES.values():
        assert "evaluation." not in text


def test_what_three_steps_say():
    said = {s["action"]: s["plain"] for actions in cm.NEXT.values() for s in actions}
    assert "it needs prices from after this test" in said["confirm once on a period kept aside"]
    assert said["try a different idea"] == "try a different idea (not a tuned version of this one)"
    # no fix invites another book
    assert not any("change the book" in fix for _, _, fix in cm.REASONS.values())


def test_a_run_off_the_ledger_is_the_same_test():
    (step,) = concl(body(degraded=("not_recorded",)))["next"]
    assert step["plain"] == (
        "run it again without --ledger off: it is the same test, and the count goes up by one because this run was not counted"
    )
    assert step["new_try"] is False


LONGER = "the shuffle test needs about 14 years here: use a longer period (a new try)"


def test_a_period_too_short_for_the_shuffle_test_is_never_offered_the_draws():
    for direction in ("greater", "less", "two_sided"):
        gain = -0.04 / DAY if direction == "less" else 0.04 / DAY
        waiting = body(estimate=gain, corrected_p=0.01, null="not_run", direction=direction)
        c = concl(waiting, shuffle=SHORT)
        assert "the main test passes" in c["text"] and LONGER in c["text"], c["text"]
        (step,) = c["next"]
        assert step["plain"] == LONGER and step["field"] == "period.start" and step["new_try"]
        assert "draws" not in c["text"] + step["plain"]
    for code in ("independent_shifts_below_min", "finite_shifts_below_min"):
        c = concl(body(corrected_p=0.01, degraded=(code,)), shuffle=SHORT)
        assert c["text"] == f"Cannot answer: {LONGER}." and [x["plain"] for x in c["next"]] == [LONGER]
    one = concl(body(corrected_p=0.01, null="not_run"), shuffle=SHORT | {"years_needed": 1})
    assert "about 1 year here" in one["text"] and "about 1 year here" in one["next"][0]["plain"]


def test_the_draws_are_offered_when_the_period_is_long_enough():
    waiting = body(corrected_p=0.01, null="not_run")
    for shuffle, words in ((None, None), (SHORT | {"years_needed": None}, "moved in time"),
                           ({"kind": "relabel", "years_needed": None, "names": 12}, "given to other instruments")):  # fmt: skip
        c = concl(waiting, shuffle=shuffle)
        assert "the shuffle test must confirm it: run the shuffle test with 200 draws." in c["text"]
        (step,) = c["next"]
        assert step["field"] == "evaluation.nulls.draws" and step["plain"].endswith("; it is not a new try")
        assert words is None or words in step["plain"]


@pytest.mark.parametrize(("names", "offered"), [(None, False), (1, False), (2, False), (12, True)])
def test_the_other_shuffle_needs_enough_instruments(names, offered):
    """With one instrument there is nothing to exchange, and with two or three no exchange is rare enough."""
    for b in (
        body(corrected_p=0.01, null="not_run"),
        body(corrected_p=0.01, degraded=("independent_shifts_below_min",)),
    ):
        steps = concl(b, shuffle=SHORT | {"names": names})["next"]
        other = [x for x in steps if x["field"] == "evaluation.nulls.kind"]
        assert bool(other) is offered and steps[0]["plain"] == LONGER
        assert all(x["new_try"] and "to other instruments" in x["plain"] for x in other)


def test_a_refused_shuffle_test_says_why():
    refused = body(corrected_p=0.01, null="refused")
    ready = SHORT | {"kind": "relabel", "years_needed": None}
    c = concl(refused | {"nulls": REFUSED_ONE}, shuffle=ready)
    assert "there is only one instrument, so no other can take its scores" in c["text"]
    assert (
        c["next"][0]["field"] == "evaluation.nulls.kind"
        and "moves positions in time" in c["next"][0]["plain"]
    )
    c = concl(refused | {"nulls": REFUSED_ONE}, shuffle=SHORT | {"kind": "relabel"})
    assert (
        LONGER.split(":")[0].replace("the shuffle test", "that one") in c["text"]
    )  # the way out has its own limit
    c = concl(refused | {"nulls": REFUSED_FEW}, shuffle=ready)
    assert "no decision had two instruments with a score" in c["text"]
    c = concl(refused | {"nulls": REFUSED_TEXT}, shuffle=ready)
    assert "random words gave the same result" in c["text"] and c["next"][0]["field"] == "signal"
    for null in (REFUSED_ONE, REFUSED_FEW, REFUSED_TEXT, {}):
        assert "in the report" not in concl(refused | {"nulls": null}, shuffle=ready)["text"]


# --- does it make money, does it beat what it is compared with

ONE = {"kind": "time_shift", "years_needed": None, "names": 1}
HELD = "the same instrument held all the time at the same average position"


def matched(b):
    """The body with its net leg judged against the matched book."""
    b = _with(b, net_leg={"against": "equal_weight", "gap": 1.0, "judged": dict(b["registered"])})
    b["decision"]["analytic_leg"] = "net_leg"
    return b


@pytest.mark.parametrize(
    ("made", "other", "money", "beats"),
    [
        (0.08, 0.06, "Yes: +8.0 % a year after costs.", "Yes: by 2.0 % a year (holding it at that average position gained 6.0 % a year)."),
        (0.08, -0.03, "Yes: +8.0 % a year after costs.", "Yes: by 11.0 % a year (holding it at that average position lost 3.0 % a year)."),
        (0.014, 0.06, "Yes: +1.4 % a year after costs.", "No: behind by 4.6 % a year (holding it at that average position gained 6.0 % a year)."),
        (0.06, 0.06, "Yes: +6.0 % a year after costs.", "Even: the same return a year (holding it at that average position gained 6.0 % a year)."),
        (0.02, 0.0, "Yes: +2.0 % a year after costs.", "Yes: by 2.0 % a year (holding it at that average position neither gained nor lost)."),
        (-0.021, -0.03, "No: -2.1 % a year after costs.", "Yes: by 0.9 % a year (holding it at that average position lost 3.0 % a year)."),
        (-0.05, -0.03, "No: -5.0 % a year after costs.", "No: behind by 2.0 % a year (holding it at that average position lost 3.0 % a year)."),
        (-0.021, 0.06, "No: -2.1 % a year after costs.", "No: behind by 8.1 % a year (holding it at that average position gained 6.0 % a year)."),
        (-0.03, -0.03, "No: -3.0 % a year after costs.", "Even: the same return a year (holding it at that average position lost 3.0 % a year)."),
        (0.0002, -0.03, "Even: it neither gained nor lost after costs.", "Yes: by 3.0 % a year (holding it at that average position lost 3.0 % a year)."),
        (0.0, 0.03, "Even: it neither gained nor lost after costs.", "No: behind by 3.0 % a year (holding it at that average position gained 3.0 % a year)."),
        (0.0, 0.0, "Even: it neither gained nor lost after costs.", "Even: the same return a year (holding it at that average position neither gained nor lost)."),
        (None, 0.03, "Not known: its return a year cannot be compounded.",
         "Yes: its average day does better. No return a year can be given for this comparison."),
        (0.05, None, "Yes: +5.0 % a year after costs.",
         "Yes: its average day does better. No return a year can be given for this comparison."),
    ],
)  # fmt: skip
def test_the_two_questions(made, other, money, beats):
    """Each has its own first word, and neither hides the other."""
    sign = 1.0 if made is None or other is None or made >= other else -1.0
    b = matched(body(cagr=made, estimate=sign * 0.01 / DAY, corrected_p=0.4))
    for direction in ("greater", "two_sided"):
        b["registered"]["direction"] = b["net_leg"]["judged"]["direction"] = direction
        g = concl(b, reference_compounded=other, shuffle=ONE)["gain"]
        assert [(x["question"], x["text"]) for x in g["questions"]] == [
            ("Does it make money?", money),
            (f"Does it beat {HELD}?", beats),
        ]
        assert g["text"] == f"Does it make money? {money} Does it beat {HELD}? {beats}"
        for x in g["questions"]:
            word = {"Yes": "yes", "No": "no", "Even": "even"}.get(x["text"].split(":")[0])
            assert x["answer"] == word
    b["registered"]["direction"] = b["net_leg"]["judged"]["direction"] = "less"
    less = concl(b, reference_compounded=other, shuffle=ONE)["gain"]["questions"][1]
    assert less["text"].startswith(beats) and "The hypothesis says it does worse, and it does" in less["text"]
    assert less["text"].endswith("it does." if less["answer"] == "no" else "it does not.")


def test_cash_that_earns_nothing_is_one_question():
    g = concl(body(cagr=-0.021, estimate=-0.02 / DAY, corrected_p=0.8), reference_compounded=0.0)["gain"]
    assert g["text"] == "Does it make money? No: -2.1 % a year after costs."
    assert "Does it beat cash?" in concl(body(), reference_compounded=0.01)["gain"]["text"]


def test_what_is_compared_is_said_for_one_and_for_several():
    b = matched(body(corrected_p=0.4))
    several = concl(b, reference_compounded=0.02, shuffle=ONE | {"names": 12})["gain"]
    assert (
        "the same instruments held in equal parts all the time at the same average position"
        in several["text"]
    )
    assert "(holding them at that average position gained 2.0 % a year)" in several["text"]
    older = concl(b, reference_compounded=0.02)["gain"]["text"]  # the result does not say how many
    assert "the same holdings kept all the time at the same average position" in older


def test_the_conclusion_judges_the_lead_it_names():
    b = matched(body(cagr=-0.021, estimate=0.01 / DAY, corrected_p=0.4))
    c = concl(b, reference_compounded=-0.03, shuffle=ONE)
    assert answers(c) == {"money": "no", "beats": "yes"}
    assert f"this lead over {HELD} could be luck" in c["text"] and "this gain" not in c["text"]
    c = concl(body(cagr=0.05, corrected_p=0.4), reference_compounded=0.0)
    assert "this gain over cash could be luck" in c["text"]
    c = concl(body(cagr=-0.01, estimate=0.01 / DAY, corrected_p=0.4), reference_compounded=0.0)
    assert (
        "this lead over cash could be luck" in c["text"] and "Its average day is ahead" in c["gain"]["text"]
    )


@pytest.mark.parametrize("quantity", ["active_return", "alpha"])
def test_a_relative_question_comes_first_and_is_about_the_benchmark(quantity):
    b = body(quantity=quantity, cagr=0.05, estimate=0.01 / DAY, corrected_p=0.4)
    b["hypothesis"]["benchmark"] = {"instrument": "asset", "entity": "SPY"}
    g = concl(b, reference_compounded=None, benchmark_compounded=0.08)["gain"]
    assert [x["question"] for x in g["questions"]] == ["Does it beat SPY?", "Does it make money?"]
    assert g["questions"][0]["text"].startswith("No: behind by 3.0 % a year (SPY gained 8.0 % a year).")
    b = _with(b, net_leg={"against": "scaled_benchmark", "gap": 1.0, "judged": dict(b["registered"])})
    b["decision"]["analytic_leg"] = "net_leg"
    c = concl(b, reference_compounded=0.04, benchmark_compounded=0.08)
    assert c["gain"]["questions"][0]["question"] == "Does it beat SPY?"  # what was asked, not what is judged
    assert "this lead over SPY held at the same average position could be luck" in c["text"]
    # the two comparisons are named when the test judges another one than the question's
    assert c["gain"]["questions"][0]["text"].endswith(
        "The test below reads another comparison: SPY held at the same average position (holding it at that average position gained 4.0 % a year)."
    )
    assert c["gain"]["gains"] == "yes"  # as before: the judged reference


def test_a_stored_gain_block_reads_the_same():
    old = {
        "gains": "yes",
        "text": "Yes: -2.1 % a year compounded after costs, +0.9 % a year against the matched book.",
    }
    b = body()
    b["conclusion"] = {"status": "cannot_conclude", "gain": old, "text": "as written", "reasons": []}
    assert cm.conclusion_of(b) is b["conclusion"]


# --- after "cannot conclude": accept first, never another version


def test_cannot_conclude_offers_no_other_version():
    for key, steps in cm.NEXT.items():
        if key.startswith("cannot_conclude"):
            assert steps[0]["action"] == "accept that these data cannot conclude"
            assert {a["field"] for a in steps if a["new_try"]} <= {"period.start"}


def test_a_longer_period_is_offered_only_when_it_can_settle_it():
    def longer(c):
        assert c["status"] == "cannot_conclude" and c["next"][0]["action"].startswith("accept")
        return [a["plain"] for a in c["next"] if a["action"] == "use a longer period"]

    near = body(estimate=0.04 / DAY, se=0.02 / DAY, corrected_p=0.2)
    c = concl(near)
    assert c["numbers"]["years_needed"] is not None
    years = cm.fill("{{ numbers.years_needed | num }}", c)
    assert longer(c) == [
        f"use a longer period (about {years} years in all, {c['numbers']['years_text']} here); it counts as a new try"
    ]
    assert longer(concl(near, longest_period=True)) == []  # every price is already in the test
    assert len(longer(concl(near, longest_period=False))) == 1
    far = concl(body(estimate=-0.02 / DAY, se=0.03 / DAY, corrected_p=0.9))
    assert (
        far["numbers"]["years_needed_over_cap"] and longer(far) == []
    )  # beside "these data cannot settle it"


def _against(b, spy=True, exposure=None, target=None):
    b = json.loads(json.dumps(b))
    if spy:
        b["hypothesis"]["benchmark"] = {"instrument": "asset", "entity": "SPY"}
    if target is not None:
        b["exposure"] = {"target_mean": target}
    if exposure is not None:
        b["net_leg"]["exposure"] = exposure
    return b


@pytest.mark.parametrize(
    ("held", "said"),
    [
        (2.0, "On average it held 200 % of the money: part of the difference is how much it held, not what it chose."),
        (0.3, "On average it held 30 % of the money: part of the difference is how much it held, not what it chose."),
        (-1.0, ("On average it was short for 100 % of the money: part of the difference is how much it held, not what it "
               "chose.")),
        (0.0, "On average it held 0 % of the money"),
        (1.2, "On average it held 120 % of the money"),
        (0.85, "On average it held 85 % of the money"),
        (1.1, None),
        (0.9, None),
        (None, None),
    ],
)  # fmt: skip
def test_a_lead_that_may_be_only_exposure_says_so(held, said):
    for quantity in ("active_return", "alpha"):
        b = _against(body(quantity=quantity, cagr=0.1, estimate=0.01 / DAY, corrected_p=0.4), target=held)
        first = concl(b, reference_compounded=0.05, benchmark_compounded=0.05)["gain"]["questions"][0]["text"]
        assert ("On average it" in first) is (said is not None)
        assert said is None or said in first
    cash = concl(_against(body(), spy=False, target=0.3), reference_compounded=0.01)["gain"]["text"]
    assert "On average it" not in cash  # cash is held by neither, the net leg judges at the same position


def test_a_short_book_is_compared_with_a_short():
    b = _against(matched(body(corrected_p=0.4)), spy=False, exposure=-0.5)
    c = concl(b, reference_compounded=0.02, shuffle=ONE)
    short = "the same instrument sold short all the time at the same average position"
    assert (
        f"Does it beat {short}? Yes: by 3.0 % a year (selling it short at that average position gained 2.0 % a year)."
        in c["gain"]["text"]
    )
    assert f"this lead over {short} could be luck" in c["text"]
    several = concl(b, reference_compounded=0.02, shuffle=ONE | {"names": 4})["gain"]["text"]
    assert (
        "the same instruments sold short in equal parts all the time" in several
        and "selling them short at that average position" in several
    )


def test_the_alpha_conclusion_has_no_loose_comma():
    b = _against(body(quantity="alpha", cagr=0.05, estimate=0.01 / DAY, corrected_p=0.4))
    c = concl(b, benchmark_compounded=0.08)
    words = "SPY held in proportion to the rule's market exposure"
    assert f"this lead over {words} could be luck" in c["text"]
    assert c["gain"]["questions"][0]["text"].endswith(f"The test below reads another comparison: {words}.")


def _older(c):
    """A block as 0.1.0 wrote it: one gain line."""
    g = {k: v for k, v in c["gain"].items() if k not in ("questions", "judged", "judged_short", "reference_words",
                                                        "subject", "held_words", "benchmark_compounded")}  # fmt: skip
    return c | {
        "gain": g
        | {"text": "Yes: -2.1 % a year compounded after costs, +0.9 % a year against the matched book."}
    }


def test_an_older_gain_line_is_rebuilt_when_its_figures_allow():
    b = matched(body(cagr=-0.021, estimate=0.01 / DAY, corrected_p=0.4))
    old = _older(concl(b, reference_compounded=-0.03, shuffle=ONE))
    b["conclusion"] = old
    kept = json.loads(json.dumps(old))
    questions, said = cm.gain_questions_of(b)
    assert [(x["id"], x["answer"]) for x in questions] == [("money", "no"), ("beats", "yes")]
    assert "by 0.9 % a year (holding it at that average position lost 3.0 % a year)" in questions[1]["text"]
    assert said == ("These answers are rebuilt from the figures this older result stored. It said: "
                    f"\u201c{old['gain']['text']}\u201d")  # fmt: skip
    assert b["conclusion"] == kept  # the block stays as written
    # a figure is missing, or the figures cannot be trusted: the line as written
    for change in ({"reference_compounded": None}, {"compounded": None}):
        c = old | {"gain": old["gain"] | change}
        questions, said = cm.gain_questions_of(
            b | {"conclusion": c, "metrics": {"cagr": c["gain"]["compounded"]}}
        )
        assert said is None and questions == [
            {"id": "gain", "question": "Does it gain?", "answer": None, "text": old["gain"]["text"]}
        ]
    assert cm.gain_questions_of(b | {"lookahead_test": {"status": "failed"}})[1] is None
    # a new block needs nothing
    b["conclusion"] = concl(b, reference_compounded=-0.03, shuffle=ONE)
    assert cm.gain_questions_of(b) == (b["conclusion"]["gain"]["questions"], None)


def _shown_beside(b, cagr, exposure=1.0, **more):
    return b | {
        "baselines": [
            {"name": "equal_weight", "exposure": exposure, "metrics": {"cagr": cagr}, "bankrupt": None} | more
        ]
    }


def test_the_plain_holding_is_told_beside_the_matched_one():
    """Seen in conversations: "simply holding QQQ gained 4.5 % a year" of the return at the rule's average position."""
    b = _shown_beside(
        _against(matched(body(cagr=-0.009, estimate=0.01 / DAY, corrected_p=0.4)), spy=False, exposure=0.23),
        -0.03,
    )
    g = concl(b, reference_compounded=-0.019, shuffle=ONE)["gain"]
    assert g["holding_compounded"] == -0.03
    assert g["questions"][1]["text"] == (
        "Yes: by 1.0 % a year (holding it at that average position lost 1.9 % a year; simply holding it lost 3.0 % a year)."
    )
    several = concl(b, reference_compounded=-0.019, shuffle=ONE | {"names": 3})["gain"]["text"]
    assert (
        "holding them at that average position lost 1.9 % a year; simply holding them in equal parts lost 3.0 %"
        in several
    )
    up, flat = (
        concl(_shown_beside(b, x), reference_compounded=-0.019, shuffle=ONE)["gain"]["text"]
        for x in (0.067, 0.0)
    )
    assert (
        "; simply holding it gained 6.7 % a year)." in up
        and "; simply holding it neither gained nor lost)." in flat
    )
    short = _against(b, spy=False, exposure=-0.5)
    said = concl(short, reference_compounded=0.02, shuffle=ONE)["gain"]["text"]
    assert (
        "(selling it short at that average position gained 2.0 % a year; simply holding it lost 3.0 % a year)"
        in said
    )
    # not measured, held at another size, gone bankrupt or cut: nothing is said
    for other in (_shown_beside(b, None), _shown_beside(b, 0.05, exposure=0.5), b | {"baselines": []},
                  _shown_beside(b, 0.05, bankrupt="2015-01-05"), {k: v for k, v in b.items() if k != "baselines"}):  # fmt: skip
        g = concl(other, reference_compounded=-0.019, shuffle=ONE)["gain"]
        assert g["holding_compounded"] is None and "simply holding" not in g["text"]
    # the two are one when the rule held all of the money, and cash or a benchmark has no other figure
    full = concl(_against(b, spy=False, exposure=1.0), reference_compounded=-0.03, shuffle=ONE)["gain"][
        "text"
    ]
    assert "simply holding" not in full
    assert (
        "simply holding" not in concl(_shown_beside(body(), 0.05), reference_compounded=0.01)["gain"]["text"]
    )


def test_the_conclusion_of_a_rebuilt_result_says_no_gain_under_a_no():
    b = matched(body(cagr=-0.021, estimate=0.01 / DAY, corrected_p=0.4))
    c = concl(b, reference_compounded=-0.03, shuffle=ONE)
    old = _older(c) | {"text": c["text"].replace(f"this lead over {HELD}", "this gain")}
    assert "this gain could be luck" in old["text"]
    b["conclusion"] = old
    assert cm.conclusion_text_of(b) == c["text"]  # as a new result says it
    b["conclusion"] = old | {"text": "No useful gain: the gain is unlikely to be luck, but even its best"}
    assert (
        cm.conclusion_text_of(b)
        == f"No useful gain: the lead over {HELD} is unlikely to be luck, but even its best"
    )
    # nothing rebuilt: as written
    b["conclusion"] = old | {"gain": old["gain"] | {"reference_compounded": None}}
    assert cm.conclusion_text_of(b) == old["text"]
    b["conclusion"] = c
    assert cm.conclusion_text_of(b) == c["text"]


def test_a_damaged_result_keeps_its_line():
    b = body()
    old = _older(concl(b, reference_compounded=0.01))
    for change in (
        {"metrics": "x"},
        {"net_leg": "x"},
        {"hypothesis": "x"},
        {"registered": 3},
        {"exposure": [1]},
    ):
        questions, said = cm.gain_questions_of(b | {"conclusion": old} | change)
        assert said is None and questions[0]["text"] == old["gain"]["text"], change
    for gain in ("x", None, 3, {"questions": ["x", {}]}):
        assert cm.gain_questions_of(b | {"conclusion": old | {"gain": gain}}) == ([], None)
