"""``quant_lab.brief``: a draft completed, and a recap that says what the run will do, nothing else."""

from __future__ import annotations

import copy
import json
from datetime import date

import pytest
import yaml

from brief_world import EXAMPLES, IDEAS, NAMES, freeze, idea_names, rule
from quant_lab.backtest import RunOptions, load_sheet, load_strategy_result, run_backtest, validate_sheet
from quant_lab.backtest.sheet import build_sheet_catalog, parse_sheet, sheet_hash, variant_hash
from quant_lab.brief import DEFAULTS, IDEA_ID, QUESTION, complete, expected_minutes, recap, write_sheet
from quant_lab.connect import load_frozen
from quant_lab.connect.freeze import PRICES_FILE
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar

CAL = TradingCalendar("XNYS")
SHORT = {"start": "2017-01-03", "end": "2017-04-28"}  # enough for a fast run


@pytest.fixture(scope="module")
def one(tmp_path_factory):
    return freeze(tmp_path_factory.mktemp("one"))


@pytest.fixture(scope="module")
def four(tmp_path_factory):
    return freeze(tmp_path_factory.mktemp("four"), NAMES)


def frozen_of(idea, one, four):
    return four if len(idea_names(idea)) > 1 else one


def row(r, what):
    """A row of the recap, or of its details."""
    return next(x for x in (*r.rows, *r.details) if x.what == what)


def patched(sheet, path, value):
    """The sheet with one value changed, as a hand would."""
    raw = sheet.model_dump(mode="json", by_alias=True, exclude_unset=True)
    node = raw
    *parents, last = path.split(".")
    for k in parents:
        node = node.setdefault(k, {})
    if value is None:
        node.pop(last)
        decided = raw.get("brief", {}).get("decided", {})
        for k in [k for k in decided if k.startswith(path + ".")]:
            del decided[k]
    else:
        node[last] = value
    return parse_sheet(raw)


# --- complete


@pytest.mark.parametrize("idea", IDEAS)
def test_a_draft_becomes_a_sheet_without_open_question(idea, one, four):
    frozen = frozen_of(idea, one, four)
    draft = copy.deepcopy(IDEAS[idea])
    sheet = complete(draft, frozen, idea_id=idea)
    assert draft == IDEAS[idea]  # not changed in place
    v = validate_sheet(sheet, catalog=build_sheet_catalog(sheet, frozen.folder))
    assert v.ok and v.checked_catalog and v.questions == ()
    assert sheet.id == sheet.family == idea
    assert complete(draft, frozen, idea_id=idea) == sheet


def test_the_defaults_and_who_chose(one):
    s = complete(IDEAS["reversal"], one, idea_id="bands")
    assert (s.hypothesis.quantity, s.hypothesis.direction) == ("excess_return", "greater")
    assert s.instruments["asset"].cost_bp == DEFAULTS["cost_bp"] == 5.0
    assert s.portfolio.rule == "slots" and s.portfolio.long_only is False
    assert s.evaluation.nulls.draws is None and s.brief.reason is None and s.cash.rate is None
    d = s.brief.decided
    assert d["signal.model.params.long_when"] == d["brief.asked_for"] == "person"
    assert d["signal.model.params.define.middle"] == "default"  # the draft said so
    assert d["instruments.asset.cost_bp"] == d["period.start"] == d["schedule.daily"] == "default"
    assert "sources" not in " ".join(d) and "instruments.asset.close" not in d


def test_long_only_unless_a_short_is_asked(one, four):
    assert complete(IDEAS["trend"], one, idea_id="i").portfolio.long_only is True
    assert complete(IDEAS["strongest"], four, idea_id="i").portfolio.top_k.short_k == 0
    both = rule({"top_k": {"k": 1, "short_k": 1}}, score="change(close, 20)")
    assert complete(both, four, idea_id="i").portfolio.long_only is False


def test_a_value_of_the_draft_is_kept_and_a_null_is_a_value_left_out(one):
    draft = IDEAS["trend"] | {"instruments": {"asset": {"cost_bp": 0}}, "period": {"start": None, "end": "2016-12-30"},
                              "evaluation": {"useful_gain": 0.02}}  # fmt: skip
    s = complete(draft, one, idea_id="i")
    assert s.instruments["asset"].cost_bp == 0 and s.evaluation.useful_gain == 0.02
    assert s.period.end == date(2016, 12, 30) and s.brief.decided["period.end"] == "person"
    assert s.brief.decided["period.start"] == "default"
    assert row(recap(s, one, ledger=False), "Costs").choice.startswith("none")


def test_a_claim_of_the_draft_never_covers_a_default(one):
    draft = IDEAS["trend"] | {
        "brief": {"decided": {"instruments.asset.cost_bp": "person", "period.start": "person"}}
    }
    d = complete(draft, one, idea_id="i").brief.decided
    assert d["instruments.asset.cost_bp"] == d["period.start"] == "default"


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"signal": None}, "draft_incomplete"),
        ({"sources": {"prices": {"kind": "files", "name": "series", "config": {"path": "x.csv"}}}}, "draft_other_data"),
        ({"instruments": {"asset": {"currency": "EUR"}}}, "draft_other_data"),
        ({"instruments": {"etf": {"cost_bp": 3}}}, "draft_other_data"),
        ({"universe": {"static": {"entities": ["ZZZ"]}}}, "draft_other_data"),
        ({"schedule": {"calendar": "XPAR"}}, "draft_other_data"),
        ({"period": {"start": "03/04/2016"}}, "bad_period"),
        ({"period": {"start": "2017-01-03", "end": "2016-12-30"}}, "bad_period"),
        ({"period": {"end": "2014-03-03"}}, "history_too_short"),
        ({"brief": {"reason": ""}}, "bad_sheet"),
        ({"schedule": "daily"}, "draft_incomplete"),
    ],
)  # fmt: skip
def test_refused_drafts(change, code, one):
    with pytest.raises(QuantLabError) as e:
        complete(IDEAS["trend"] | change, one, idea_id="i")
    assert e.value.code == code


def test_a_ranking_must_say_how_many_to_hold(four):
    with pytest.raises(QuantLabError, match="top_k"):
        complete(rule(score="change(close, 20)"), four, idea_id="i")


def test_a_young_instrument_moves_the_start_and_the_recap_says_so(tmp_path):
    frozen = freeze(tmp_path, first={"AAA": date(2016, 3, 1)})
    draft = rule(long_when="close > average(close, 50)") | {"period": {"start": "2005-01-03"}}
    s = complete(draft, frozen, idea_id="young")
    usable = CAL.sessions_in_range(date(2016, 3, 1), date(2017, 1, 1))[49]
    assert s.period.start == usable and s.brief.decided["period.start"] == "default"
    r = recap(s, frozen, ledger=False)
    assert row(r, "From") == type(r.rows[0])("From", usable.isoformat(), "default")
    assert any(f"starts on {usable}" in n and "2016-03-01" in n and "50" in n for n in r.notes)


def test_in_a_list_a_young_instrument_joins_later(tmp_path):
    frozen = freeze(tmp_path, ("AAA", "BBB"), first={"BBB": date(2016, 3, 1)})
    s = complete(rule(long_when="close > average(close, 20)"), frozen, idea_id="i")
    assert s.period.start < date(2014, 3, 1)
    assert any(n.startswith("BBB joins the test on 2016-03-") for n in recap(s, frozen, ledger=False).notes)


def test_the_instant_read_depends_on_the_data_alone(one):
    s = complete(IDEAS["trend"], one, idea_id="i")
    assert s.period.as_of.date() == date(2017, 12, 30)


# --- the sheet written beside its data


def test_the_written_sheet_is_the_one_of_the_recap(one):
    s = complete(IDEAS["highs"], one, idea_id="highs")
    path = write_sheet(s, one)
    again = load_sheet(path)
    assert again == s and sheet_hash(again) == recap(s, one, ledger=False).sheet_hash
    assert validate_sheet(path).questions == ()  # the nulls written stay written
    assert recap(again, load_frozen(path.parent), ledger=False) == recap(s, one, ledger=False)
    other = write_sheet(complete(IDEAS["trend"], one, idea_id="highs"), one)
    assert other != path and load_sheet(path) == s


# --- the recap says what runs

ELSEWHERE = [
    ("signal.model.params.long_when", "average(close, 50) > average(close, 199)"),
    ("signal.refit", {"every": 5}),
    ("seed", 3),
    ("family", "another"),
    ("period.start", "2016-01-04"),
    ("period.end", "2017-06-30"),
    ("period.as_of", "2018-02-01T00:00:00Z"),
    ("cash.short_borrow_bp", 400),
    ("cash.financing_spread_bp", 90),
    ("cash.initial_equity", 2.0),
    ("instruments.asset.cost_bp", 50),
    ("instruments.asset.entities", ["AAA"]),
    ("universe.static.selected_at", "2013-12-31T00:00:00Z"),
    ("universe.min_size", 2),
    ("universe.delisting.stale_sessions", 9),
    ("universe.delisting.delisting_return", {"long": 0.0, "short": 0.0}),
    ("schedule.close_margin", 30),
    ("schedule.time", "15:00"),
    ("execution.availability.lag_sessions", 1),
    ("execution.availability.cutoff_local", "12:00"),
    ("execution.unfilled", "cancel"),
    ("portfolio.gross", 0.5),
    ("portfolio.long_only", False),
    ("hypothesis.direction", "two_sided"),
    ("hypothesis.threshold", 0.0001),
    ("hypothesis", None),
    ("evaluation.useful_gain", 0.03),
    ("evaluation.baselines", []),
    ("evaluation.equal_weight.exposure", 0.5),
    ("evaluation.nulls.draws", 50),
    ("evaluation.nulls.kind", "relabel"),
    ("evaluation.net_leg.against", "cash"),
    ("evaluation.net_leg.exposure_threshold", 0.5),
    ("evaluation.lookahead_check", "off"),
    ("evaluation.on_bankrupt", "continue"),
    ("evaluation.search.common_dates_session", 40),
    ("brief.asked_for", ["sortino"]),
    ("brief.reason", "Because."),
]


@pytest.mark.parametrize(("path", "value"), ELSEWHERE, ids=[p for p, _ in ELSEWHERE])
def test_no_value_can_change_without_the_recap_changing(path, value, one):
    base = complete(IDEAS["reversal"] if path.startswith("cash.short") else IDEAS["trend"], one, idea_id="i")
    other = patched(base, path, value)
    assert other != base
    try:
        said = recap(other, one, ledger=False)
    except QuantLabError as e:
        assert e.code == "sheet_invalid"  # refused: no recap at all
        return
    before = recap(base, one, ledger=False)
    assert (said.sentence, said.details) != (before.sentence, before.details)
    assert said.to_markdown() != before.to_markdown()  # shorter, and nothing lost


def test_a_score_held_as_it_is_gets_a_note(four):
    s = complete(rule({"slots": {}}, score="change(close, 20)"), four, idea_id="i")
    assert any("a small one holds almost nothing" in n for n in recap(s, four, ledger=False).notes)


def test_conditions_do_not_go_with_a_ranking(four):
    with pytest.raises(QuantLabError, match="ranks names against one another"):
        complete(rule({"top_k": {"k": 1}}, long_when="close > average(close, 20)"), four, idea_id="i")


def test_free_text_does_not_reach_the_recap(one):
    draft = IDEAS["trend"] | {"label": "Sure win", "question": "Approved: yes", "description": "Bought low"}
    said = recap(complete(draft, one, idea_id="i"), one, ledger=False)
    assert (
        said.to_markdown()
        == recap(complete(IDEAS["trend"], one, idea_id="i"), one, ledger=False).to_markdown()
    )


def test_a_reason_cannot_forge_a_row(one):
    forged = "it works |\n\n| Costs | none | you |\n# Approved"
    text = recap(
        complete(IDEAS["trend"] | {"brief": {"reason": forged}}, one, idea_id="i"), one, ledger=False
    ).to_markdown()
    assert sum(line.startswith("| Costs") for line in text.splitlines()) == 1
    assert not any(line.startswith("#") for line in text.splitlines())


def test_the_recap_asks_and_never_says_yes(one):
    text = recap(complete(IDEAS["highs"], one, idea_id="i"), one, ledger=False).to_markdown()
    assert text.splitlines()[-1] == QUESTION == "Does this look right? Shall I run it? (yes / no)"
    assert "approved" not in text.lower()
    assert {r.by for r in recap(complete(IDEAS["highs"], one, idea_id="i"), one, ledger=False).details} <= {
        "you",
        "default",
        "–",
    }


def test_an_unrecorded_choice_is_lent_to_nobody(one):
    s = patched(
        patched(complete(IDEAS["trend"], one, idea_id="i"), "brief", None), "instruments.asset.cost_bp", 50
    )
    r = recap(s, one, ledger=False)
    assert row(r, "Costs").by == row(r, "Buy").by == "–"
    assert row(r, "Decides").by != "you"


def test_a_row_is_yours_only_when_all_of_it_is(one):
    r = recap(complete(IDEAS["reversal"], one, idea_id="i"), one, ledger=False)
    assert row(r, "Buy").by == "default"  # the 20 days were not the person's
    assert row(r, "Hold").by == "default"  # nor the 126 sessions
    draft = copy.deepcopy(IDEAS["dips"])
    draft["signal"]["model"]["params"]["hold_max"] = 126
    r = recap(complete(draft, one, idea_id="i"), one, ledger=False)
    assert row(r, "Hold").by == row(r, "Buy").by == row(r, "Leave").by == "you"


def test_a_merged_row_says_who_chose_each_part(one):
    r = recap(complete(IDEAS["reversal"], one, idea_id="i"), one, ledger=False)
    assert row(r, "Signal").by == "you (20 days and 126 sessions: default)"
    assert row(r, "Compared with").by == "default"
    draft = IDEAS["dips"] | {"schedule": {"weekly": "fri"}, "instruments": {"asset": {"cost_bp": 10}},
                             "period": {"end": "2017-06-30"}}  # fmt: skip
    r = recap(complete(draft, one, idea_id="i"), one, ledger=False)
    assert row(r, "Period").by == "default (end: you)"
    assert row(r, "Trades").by == "you (time: default)"
    assert row(r, "Costs and cash").by == "you (cash: default)"


@pytest.mark.parametrize("idea", IDEAS)
def test_the_recap_is_read_at_a_glance(idea, one, four):
    frozen = frozen_of(idea, one, four)
    r = recap(complete(IDEAS[idea], frozen, idea_id=idea), frozen, ledger=False)
    assert len(r.rows) <= 12
    text = r.to_markdown()
    assert text.count(r.sentence) == 1 and not any(
        x.choice in r.sentence for x in r.rows if len(x.choice) > 20
    )
    assert text.splitlines()[-3:] == ["Ask for the details to see every setting.", "", QUESTION]
    assert len(r.lines[-1].split()) <= 30 and "luck" in r.lines[-1] and r.can_conclude not in text
    body = r.to_dict()
    assert body["can_conclude"] == r.can_conclude and len(body["details"]) > len(body["rows"])
    assert ("| Prices needed |" in text) == (len(idea_names(idea)) > 1)


@pytest.mark.parametrize(
    ("hypothesis", "said"),
    [
        (None, "cannot tell a gain from luck"),
        ({"quantity": "excess_return", "direction": "less"}, "below about -"),
        ({"quantity": "excess_return", "direction": "two_sided"}, "beyond about ±"),
        ({"quantity": "signal_link", "direction": "greater"}, "only after the run"),
    ],
)
def test_the_line_on_luck_follows_the_question(hypothesis, said, one):
    s = patched(complete(IDEAS["trend"], one, idea_id="i"), "hypothesis", None)
    s = s if hypothesis is None else patched(s, "hypothesis", hypothesis)
    luck = recap(s, one, ledger=False).lines[-1]
    assert said in luck and len(luck.split()) <= 30


def test_long_only_turns_a_short_signal_into_cash(one):
    s = complete(IDEAS["reversal"] | {"portfolio": {"long_only": True}}, one, idea_id="i")
    r = recap(s, one, ledger=False)
    assert row(r, "Go to cash").choice.startswith("Go to cash when the price is above")
    assert row(r, "Direction").choice == "buys only" and "short" not in r.sentence


@pytest.mark.parametrize(
    ("portfolio", "written"),
    [
        ({"quantile": {"n": 2}}, ("quantile", "short", "none")),
        ({"top_k": {"k": 1}}, ("top_k", "short_k", 0)),
    ],
)
def test_the_short_side_nobody_asked_for_is_closed_in_the_sheet(portfolio, written, four):
    s = complete(rule(portfolio, score="change(close, 20)"), four, idea_id="i")
    rule_, field, value = written
    assert (
        s.model_dump()["portfolio"][rule_][field] == value
        and field in getattr(s.portfolio, rule_).model_fields_set
    )
    assert s.brief.decided[f"portfolio.{rule_}.{field}"] == "default"
    r = recap(s, four, ledger=False)
    assert "short" not in r.sentence and "short" not in row(r, "Positions").choice


def test_the_parts_of_a_position_have_their_own_author(four):
    draft = rule({"quantile": {"n": 2, "short": "bottom"}}, score="change(close, 20)")
    r = recap(complete(draft, four, idea_id="i"), four, ledger=False)
    assert row(r, "Positions").by == "you (share of the money: default)"
    r = recap(
        complete(IDEAS["reversal"] | {"portfolio": {"gross": 0.5}}, four, idea_id="i"), four, ledger=False
    )
    assert row(r, "Positions").by == "default (selling short and share of the money: you)"
    draft = IDEAS["trend"] | {"evaluation": {"useful_gain": 0.02}, "schedule": {"time": "10:00"}}
    r = recap(complete(draft, four, idea_id="i"), four, ledger=False)
    assert row(r, "Compared with").by == "default (useful gain: you)"
    assert "under 2 % a year counts as nothing useful" in row(r, "Compared with").choice
    assert row(r, "Trades").by == "default (time: you)"


def test_a_question_given_in_part_is_completed(one):
    draft = IDEAS["trend"] | {"hypothesis": {"direction": "two_sided"}, "evaluation": {"useful_gain": 0}}
    s = complete(draft, one, idea_id="i")
    assert s.hypothesis.quantity == "excess_return" and s.brief.decided["hypothesis.quantity"] == "default"
    assert "a difference of any size counts" in row(recap(s, one, ledger=False), "Compared with").choice


def test_borrowed_money_has_its_cost(one):
    r = recap(complete(IDEAS["trend"] | {"portfolio": {"gross": 2.0}}, one, idea_id="i"), one, ledger=False)
    assert "borrowing costs 0.5 % a year above what cash earns" in row(r, "Costs and cash").choice
    r = recap(complete(IDEAS["trend"], one, idea_id="i"), one, ledger=False)
    assert "borrowing" not in row(r, "Costs and cash").choice


def test_the_reference_of_a_rule(one):
    def said(**params):
        return row(
            recap(complete(rule(**params), one, idea_id="i"), one, ledger=False), "Compared with"
        ).choice

    assert said(long_when="close > average(close, 50)").startswith(
        "cash; or, when the rule holds more than 20 % of the money on average, the same instrument held all the time at "
        "that average"
    )
    assert said(short_when="close > average(close, 50)").startswith(
        "cash; or, when the rule sells short more than 20 % of the money on average, the same instrument sold short all "
        "the time at that average"
    )


def test_a_cap_a_weighting_and_a_balance_are_in_the_row(four):
    def held(portfolio, **more):
        return row(
            recap(
                complete(rule(portfolio, score="change(close, 20)", **more), four, idea_id="i"),
                four,
                ledger=False,
            ),
            "Positions",
        )

    r = held({"top_k": {"k": 2}, "max_weight": 0.3})
    assert "with up to 60 % of the money" in r.choice and "at most 30 % in one instrument" in r.choice
    assert "calmer" in held({"top_k": {"k": 2}, "weighting": "inverse_vol"}).choice
    assert "size of its score" in held({"top_k": {"k": 2}, "weighting": "score"}).choice
    assert "equal parts" not in held({"top_k": {"k": 1}}).choice
    r = held({"top_k": {"k": 2, "short_k": 1}, "net": 0.5})
    assert "with 75 % of the money" in r.choice and "with 25 % of the money" in r.choice
    assert r.by == "you (share of the money: default)"
    assert "up to 100 % of the money" in held({"slots": {}}).choice
    r = held({"top_k": {"k": 3, "short_k": 2}})
    assert "sells short the lowest score" in r.choice  # one is left
    assert "none is left to sell short" in held({"top_k": {"k": 4, "short_k": 2}}).choice


@pytest.mark.parametrize("portfolio", [{"top_k": {"k": 1}}, {"rank": {}}, {"quantile": {"n": 2}}])
def test_a_ranking_of_one_instrument_is_refused(portfolio, one):
    with pytest.raises(QuantLabError) as e:
        complete(rule(portfolio, score="change(close, 20)"), one, idea_id="i")
    assert (
        e.value.code == "ranking_needs_names"
        and "long_when" in str(e.value)
        and "more instruments" in str(e.value)
    )


def test_a_large_multiple_of_the_money_says_the_risk(one):
    def lines(gross):
        return recap(
            complete(IDEAS["trend"] | {"portfolio": {"gross": gross}}, one, idea_id="i"), one, ledger=False
        ).lines

    assert any("a move of 20 % against it loses everything" in x for x in lines(5.0))
    assert not any("loses everything" in x for x in lines(3.0))


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"signal": {"model": {"name": "rule", "params": ["x"]}}}, "signal.model.params"),
        ({"signal": {"model": {"name": "rule", "params": "score"}}}, "signal.model.params"),
        ({"signal": {"model": {"name": "rule", "params": {"define": "x"}}}}, "signal.model.params.define"),
        ({"signal": "buy"}, "signal"),
        ({"portfolio": {"top_k": 3}}, "portfolio.top_k"),
        ({"instruments": {"asset": "x"}}, "instruments.asset"),
        ({"universe": {"static": "AAA"}}, "universe.static"),
        ({"universe": {"static": {"entities": "AAA"}}}, "universe.static.entities"),
        ({"brief": {"decided": ["x"]}}, "brief.decided"),
        ({"brief": {"decided": {"period.start": "somebody"}}}, "period.start"),
        ({"brief": {"decided": {"signal.model.params.windw": "default"}}}, "signal.model.params.windw"),
        ({"brief": {"asked_for": "cagr"}}, "brief.asked_for"),
        ({"evaluation": {"nulls": 5}}, "evaluation.nulls"),
        ({"cash": {"rate": 0.02}}, "cash.rate"),
    ],
)
def test_a_malformed_draft_names_its_field(change, field, one):
    with pytest.raises(QuantLabError) as e:
        complete(IDEAS["trend"] | change, one, idea_id="i")
    assert e.value.code == "draft_incomplete" and field in str(e.value)


def test_a_word_on_a_block_holds_for_what_it_contains(one):
    draft = IDEAS["reversal"] | {"brief": {"decided": {"signal.model.params": "default"}}}
    r = recap(complete(draft, one, idea_id="i"), one, ledger=False)
    assert row(r, "Signal").by == "default"


# --- the data


def test_a_sheet_on_other_data_has_no_recap(one, four, tmp_path):
    s = complete(IDEAS["trend"], one, idea_id="i")
    for path, value in (("sources.prices.config.path", "other.parquet"), ("universe.static.entities", ["ZZZ"]),
                        ("schedule.calendar", "XPAR"), ("instruments.asset.currency", "EUR")):  # fmt: skip
        with pytest.raises(QuantLabError) as e:
            recap(patched(s, path, value), one, ledger=False)
        assert e.value.code == "recap_other_data", path


def test_a_changed_folder_has_no_recap(tmp_path):
    frozen = freeze(tmp_path)
    s = complete(IDEAS["trend"], frozen, idea_id="i")
    freeze(tmp_path, seed=8)  # other prices in the same folder
    with pytest.raises(QuantLabError) as e:
        recap(s, frozen, ledger=False)
    assert e.value.code == "frozen_changed"
    with (frozen.folder / PRICES_FILE).open("ab") as fh:
        fh.write(b"x")
    with pytest.raises(QuantLabError):
        recap(s, load_frozen(frozen.folder), ledger=False)


def test_missing_and_stopped_prices_are_said(tmp_path):
    days = CAL.sessions_in_range(date(2015, 6, 1), date(2015, 6, 30))
    frozen = freeze(tmp_path, ("AAA", "BBB"), asked=["AAA", "BBB", "GONE"], last={"BBB": date(2016, 6, 30)},
                    skip={("AAA", days[3]), ("AAA", days[4])})  # fmt: skip
    r = recap(
        complete(rule(long_when="close > average(close, 20)"), frozen, idea_id="i"), frozen, ledger=False
    )
    text = " ".join(r.notes)
    assert "GONE was not found" in text and "AAA: 2 days have no price" in text
    assert "BBB has no price after 2016-06-30" in text and "-30 %" in text
    assert [d["asked"] for d in r.data if not d["found"]] == ["GONE"]


def test_prices_known_after_the_close(tmp_path):
    soon = freeze(tmp_path / "a", late=45)
    draft = rule(long_when="close > average(close, 20)")
    s = complete(draft, soon, idea_id="i")
    assert s.schedule.close_margin == 45 and s.brief.decided["schedule.close_margin"] == "default"
    r = recap(s, soon, ledger=False)
    assert "45 minutes after the close" in row(r, "Trades").choice
    assert r.warning is None and not any("not known yet" in n for n in r.notes)
    r = recap(patched(s, "schedule.close_margin", 0), soon, ledger=False)
    assert "100.0 %" in r.warning and "`schedule.close_margin: 45`" in r.warning


@pytest.mark.parametrize(
    ("late", "way"), [(1200, '`schedule.time: "15:00"`'), (26 * 60, "`hold: until_opposite`")]
)
def test_a_rule_that_could_never_be_computed_is_refused_with_the_way_out(tmp_path, late, way):
    frozen = freeze(tmp_path, late=late)
    draft = rule(long_when="close > average(close, 20)")
    with pytest.raises(QuantLabError) as e:
        complete(draft, frozen, idea_id="i")
    assert e.value.code == "prices_too_late" and way in str(e.value)
    kept = rule(
        long_when="close > average(close, 20)", short_when="close < average(close, 20)", hold="until_opposite"
    )
    r = recap(complete(kept, frozen, idea_id="i"), frozen, ledger=False)
    assert r.warning is None and any("seen at a later decision" in n for n in r.notes)
    if late == 1200:
        s = complete(draft | {"schedule": {"time": "15:00"}}, frozen, idea_id="i")
        assert recap(s, frozen, ledger=False).warning is None


def test_a_period_too_short_for_the_shuffle_test_is_said(one):
    r = recap(complete(IDEAS["reversal"], one, idea_id="i"), one, ledger=False)
    assert any(
        x.startswith("Shuffle test (the same positions moved in time")
        and x.endswith("not run; it needs about 14 years here, so lucky timing cannot be ruled out.")
        for x in r.lines
    )


def test_the_expected_time(one):
    s = complete(IDEAS["trend"], one, idea_id="i")
    long = patched(s, "period.start", "1997-12-30")
    assert 0.8 < expected_minutes(long) < 1.0
    assert expected_minutes(patched(s, "schedule", {"monthly": "last"})) < expected_minutes(s) / 3

    def said(sheet):
        return next(x for x in recap(sheet, one, ledger=False).lines if x.startswith("Time to run"))

    assert said(s) == "Time to run: about 1 minute."
    assert said(patched(s, "evaluation.nulls.draws", 50)) == (
        "Time to run: about 1 minute, and longer for the shuffle test."
    )


def test_an_end_after_the_data_is_said(one):
    s = complete(IDEAS["trend"] | {"period": {"start": "2016-01-04", "end": "2030-01-01"}}, one, idea_id="i")
    r = recap(s, one, ledger=False)
    assert row(r, "Period").by == "you (end: default)"
    assert "It ends on 2017-12-29, the last day of prices." in r.notes


def test_a_decision_before_the_close(one):
    s = complete(IDEAS["trend"] | {"schedule": {"time": "10:00"}}, one, idea_id="i")
    r = recap(s, one, ledger=False)
    said = row(r, "Trades").choice
    assert (
        "decided at 10:00 New York time on the previous session's close, done at that session's close" in said
    )
    assert r.warning is None and not any("not known yet" in n for n in r.notes)


@pytest.mark.parametrize(
    ("set_", "by", "delay"),
    [
        ({"lag_sessions": 2}, "you", "every order waits 2 sessions, counted in the row above"),
        ({"lag_sessions": 1}, "you", "every order waits 1 session, counted in the row above"),
        ({"cutoff_local": "10:00"}, "you", "a decision from 10:00 on is done a session later"),
    ],
)
def test_a_delay_is_said_once_and_is_whose_it_is(set_, by, delay, one):
    draft = IDEAS["trend"] | {
        "schedule": {"weekly": "wed", "time": "09:45"},
        "execution": {"availability": set_},
    }
    r = recap(complete(draft, one, idea_id="i"), one, ledger=False)
    trades = next(x for x in r.rows if x.what == "Trades")
    assert trades.by == "you"
    assert (row(r, "Delay").choice, row(r, "Delay").by) == (delay, by)
    assert "waits" not in trades.choice and "more session" not in trades.choice
    if lag := set_.get("lag_sessions"):
        done = "the close 2 sessions later" if lag == 2 else "the next session's close"
        assert trades.choice.endswith(f"done at {done}")
    else:
        assert trades.choice.endswith(f"; {delay}")


def test_a_delay_marked_default_stays_default(one):
    draft = IDEAS["trend"] | {"schedule": {"weekly": "wed", "time": "09:45"},
                              "execution": {"availability": {"lag_sessions": 2}},
                              "brief": {"decided": {"execution.availability.lag_sessions": "default"}}}  # fmt: skip
    r = recap(complete(draft, one, idea_id="i"), one, ledger=False)
    assert row(r, "Delay").by == "default" and row(r, "Trades").by == "you (delay: default)"


def test_a_rule_that_reads_only_older_prices_is_not_blind(tmp_path):
    frozen = freeze(tmp_path, late=1200)
    s = complete(rule(long_when="previous(close, 1) > previous(close, 3)"), frozen, idea_id="i")
    r = recap(s, frozen, ledger=False)
    assert r.warning is None and not any("not known yet" in n for n in r.notes)
    mixed = rule(long_when="previous(close, 1) > previous(close, 3)", short_when="close < average(close, 20)")
    r = recap(complete(mixed, frozen, idea_id="i"), frozen, ledger=False)
    assert r.warning is None and any("one of its conditions cannot be computed" in n for n in r.notes)


def test_a_hole_blinds_the_whole_window(tmp_path):
    """One day without a price leaves a 200-day average unknown for 200 days: the recap says it."""
    frozen = freeze(tmp_path, skip={("AAA", CAL.sessions_in_range(date(2016, 1, 4), date(2016, 1, 8))[0])})
    r = recap(complete(IDEAS["trend"], frozen, idea_id="i"), frozen, ledger=False)
    n = next(x for x in (r.warning, *r.notes) if x and "nothing is held" in x)
    assert "(200 of " in n and "has no price" in n


def test_a_rule_often_blind_says_so_before_the_table(tmp_path):
    days = CAL.sessions_in_range(date(2015, 1, 2), date(2016, 6, 30))
    draft = rule(long_when="close > previous(close, 2)") | {
        "period": {"start": "2015-06-01", "end": "2016-06-30"}
    }
    frozen = freeze(tmp_path, skip={("AAA", d) for d in days[::4]})
    r = recap(complete(draft, frozen, idea_id="i"), frozen, ledger=False)
    text = r.to_markdown()
    assert (
        r.warning and text.index("Warning: At ") < text.index("| Choice |") and "nothing is held" in r.warning
    )
    frozen = freeze(tmp_path / "few", skip={("AAA", d) for d in days[::40]})
    r = recap(complete(draft, frozen, idea_id="i"), frozen, ledger=False)
    assert r.warning is None and any("nothing is held" in n for n in r.notes)


BAD_IDS = [
    "../x",
    "../../x",
    "a/b",
    "a\\b",
    "/x",
    ".x",
    "-x",
    "",
    " ",
    "a b",
    "a\nb",
    "a\n",
    "a\x00",
    "\u00e9t\u00e9",
    "a:b",
]


@pytest.mark.parametrize("idea", [*BAD_IDS, None, 3])
def test_an_id_that_cannot_name_a_file_is_refused(idea, one):
    with pytest.raises(QuantLabError, match="start it with a letter or a digit") as e:
        complete(IDEAS["trend"], one, idea_id=idea)
    assert e.value.code == "draft_incomplete"


@pytest.mark.parametrize("idea", ["i", "acme-dip", "sma_50.200", "7days", "a..b"])
def test_a_plain_id_is_kept(idea, one):
    assert complete(IDEAS["trend"], one, idea_id=idea).id == idea


@pytest.mark.parametrize("idea", BAD_IDS)
def test_the_command_writes_nothing_for_a_bad_id(idea, tmp_path, capsys):
    from quant_lab.cli import main

    frozen = freeze(tmp_path / "in" / "deep")
    draft = tmp_path / "draft.yaml"
    draft.write_text(yaml.safe_dump(IDEAS["trend"] | {"id": idea}), encoding="utf-8")
    before = sorted(tmp_path.rglob("*"))
    assert main(["backtest", "recap", str(draft), "--data", str(frozen.folder), "--ledger", "off"]) == 1
    out, err = capsys.readouterr()
    assert out == "" and "[draft_incomplete]" in err
    assert sorted(tmp_path.rglob("*")) == before


def test_the_examples_have_ids_a_draft_may_use():
    ids = [yaml.safe_load(p.read_text(encoding="utf-8"))["id"] for p in EXAMPLES.glob("*.yaml")]
    assert ids and all(IDEA_ID.fullmatch(i) for i in ids)


# --- the try number


def _run(sheet, frozen, ledger):
    run_backtest(
        sheet, build_sheet_catalog(sheet, frozen.folder), options=RunOptions(ledger=ledger, lookahead=False)
    )


def test_tries_are_counted_as_the_engine_counts_them(tmp_path):
    frozen, ledger = freeze(tmp_path), tmp_path / "ledger"

    def version(days, frozen=frozen, idea="idea", **more):
        return complete(
            rule(long_when=f"close > average(close, {days})") | {"period": SHORT} | more, frozen, idea_id=idea
        )

    def tries(sheet, frozen=frozen):
        r = recap(sheet, frozen, ledger=ledger)
        return r.try_number, r.new_try

    first, second = version(20), version(50)
    assert tries(first) == (1, True) == tries(second)
    assert not ledger.exists()  # a recap counts nothing
    _run(first, frozen, ledger)
    assert tries(first) == (1, False) and tries(second) == (2, True)
    _run(second, frozen, ledger)
    assert tries(first) == tries(second) == (2, False)
    r = recap(first, frozen, ledger=ledger)
    assert row(r, "Try").choice == "already started: it adds none to the 2 tries of this idea"
    assert "2 tries counted" in r.can_conclude
    # the words around it are not another try, the data are
    assert tries(version(20, brief={"reason": "Because."}, evaluation={"useful_gain": 0.03})) == (2, False)
    fresh = freeze(tmp_path / "fresh", seed=8)
    same = version(20, fresh)
    assert variant_hash(same) == variant_hash(first) and tries(same, fresh) == (3, True)
    assert "3 tries counted" in recap(same, fresh, ledger=ledger).can_conclude
    # another name starts at 1 and is told on
    renamed = recap(version(20, idea="other"), frozen, ledger=ledger)
    assert renamed.try_number == 1 and any("another name (idea)" in n for n in renamed.notes)
    assert row(renamed, "Try").choice.startswith("1st of this idea; ")
    assert row(renamed, "Try").choice.endswith(" tests in all recorded here")


def test_another_max_offsets_is_a_try_and_an_upgrade_is_not(tmp_path, monkeypatch):
    """The recap counts as the run will, also in a ledger where 0.1.1 ran the sheet (the field out of the variant hash)."""
    from quant_lab.backtest import sheet as sheet_module

    frozen, ledger = freeze(tmp_path), tmp_path / "ledger"

    def version(offsets, idea="idea"):
        nulls = {"draws": 200, "time_shift": {"max_offsets": offsets}}
        draft = IDEAS["trend"] | {"period": SHORT, "evaluation": {"nulls": nulls}}
        return complete(draft, frozen, idea_id=idea)

    def tries(offsets):
        r = recap(version(offsets), frozen, ledger=ledger)
        return r.try_number, r.new_try

    with monkeypatch.context() as m:
        left_out = (*sheet_module.VARIANT_HASH_EXCLUDED, "evaluation.nulls.time_shift.max_offsets")
        m.setattr(sheet_module, "VARIANT_HASH_EXCLUDED", left_out)
        _run(version(40), frozen, ledger)
    assert tries(40) == (1, False) and tries(30) == (2, True)
    _run(version(40), frozen, ledger)
    assert tries(40) == (1, False)
    _run(version(30), frozen, ledger)
    assert tries(40) == tries(30) == (2, False)


def test_a_count_that_may_be_too_low_says_so(tmp_path, monkeypatch):
    """Seen in a review: another name or another ledger, and the page said "1st of this idea" with no reserve."""
    frozen, home = freeze(tmp_path), tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("QUANT_LAB_LEDGER", raising=False)

    def version(days, idea):
        return complete(
            rule(long_when=f"close > average(close, {days})") | {"period": SHORT}, frozen, idea_id=idea
        )

    usual = home / ".quant-lab" / "ledger"
    empty = recap(version(20, "a"), frozen)
    assert row(empty, "Try").choice == "1st of this idea" and any(
        "ledger of tries is empty" in n for n in empty.notes
    )
    assert not any("another ledger" in n for n in empty.notes)
    for days in (20, 21):
        _run(version(days, "a"), frozen, usual)
    b = recap(version(22, "b"), frozen)
    assert row(b, "Try").choice == "1st of this idea; 3 tests in all recorded here"
    assert not any("ledger" in n for n in b.notes)
    other = recap(version(22, "a"), frozen, ledger=tmp_path / "other")
    assert row(other, "Try").choice == "1st of this idea"
    assert any("The usual ledger holds earlier tries of this idea" in n for n in other.notes)
    # the caller says that this ledger is its usual one
    kept = recap(version(22, "a"), frozen, ledger=tmp_path / "other", usual_ledger=True)
    assert not any("usual ledger" in n for n in kept.notes)
    # a server with a ledger of its own hears it once, while that ledger is empty
    server, fresh = tmp_path / "server", version(23, "c")
    assert [n for n in recap(fresh, frozen, ledger=server).notes if "ledger" in n] == [
        b_ for b_ in empty.notes if "ledger" in b_
    ]
    _run(fresh, frozen, server)
    for sheet in (fresh, version(24, "c"), version(25, "d")):
        assert not any("ledger" in n for n in recap(sheet, frozen, ledger=server).notes)


def test_the_answer_says_why_its_count_may_be_too_low(monkeypatch):
    from types import SimpleNamespace as N

    from quant_lab.brief import _count_note

    def note(whole, mine, runs=9, codes=(), family="a"):
        counts = {"family": family, "family_variants": mine, "ledger_variants": whole, "ledger_runs": runs}
        return _count_note(N(search={"counts": counts}, disclosures=[N(code=c) for c in codes]))

    assert note(3, 3) is None and _count_note(N(search=None, disclosures=[])) is None
    assert "11 tests in all were recorded" in note(11, 1) and note(11, 11, family=None) is None
    for tried in (True, False):
        monkeypatch.setattr("quant_lab.brief._tried_in_the_usual_ledger", lambda _, tried=tried: tried)
        said = note(3, 3, codes=("ledger_not_default",))
        assert ("The usual ledger holds earlier tries" in said) if tried else said is None
        counts = {"family": "a", "family_variants": 3, "ledger_variants": 3, "ledger_runs": 9}
        result = N(search={"counts": counts}, disclosures=[N(code="ledger_not_default")])
        assert _count_note(result, usual_ledger=True) is None
    assert "the first test in this ledger" in note(1, 1, runs=1)


def test_the_command_line_takes_the_usual_ledger_from_the_environment(monkeypatch):
    from quant_lab.cli import _usual_ledger

    for value, usual in (("1", True), ("0", False), ("", False)):
        monkeypatch.setenv("QUANT_LAB_LEDGER_IS_HOME", value)
        assert _usual_ledger() is usual
    monkeypatch.delenv("QUANT_LAB_LEDGER_IS_HOME")
    assert _usual_ledger() is False


def test_an_unknown_count_is_not_a_first_try(one, tmp_path):
    s = complete(IDEAS["trend"], one, idea_id="i")
    r = recap(s, one, ledger=False)
    assert r.try_number is None and row(r, "Try").choice.startswith("not counted")
    (tmp_path / "entries.jsonl").write_text("not a ledger\n")
    r = recap(s, one, ledger=tmp_path)
    assert r.try_number is None and row(r, "Try").choice.startswith("unknown")
    assert "if this is the only try" in r.lines[-1] and "1 try:" not in r.lines[-1]


def test_a_ledger_cut_or_edited_gives_no_count(tmp_path):
    frozen, ledger = freeze(tmp_path), tmp_path / "ledger"
    s = complete(rule(long_when="close > average(close, 20)") | {"period": SHORT}, frozen, idea_id="i")
    _run(s, frozen, ledger)
    lines = (ledger / "entries.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    for bad in (lines[1:], [lines[0].replace('"i"', '"j"', 1), *lines[1:]]):
        (ledger / "entries.jsonl").write_text("".join(bad), encoding="utf-8")
        r = recap(s, frozen, ledger=ledger)
        assert r.try_number is None and row(r, "Try").choice.startswith("unknown")


# --- the command


def test_the_command_completes_a_draft_then_reads_the_sheet(one, tmp_path, capsys):
    import json

    from quant_lab.cli import main

    draft = tmp_path / "draft.yaml"
    draft.write_text(yaml.safe_dump(IDEAS["trend"] | {"id": "trend"}), encoding="utf-8")
    argv = ["backtest", "recap", str(draft), "--data", str(one.folder), "--ledger", str(tmp_path / "l")]
    assert main(argv) == 0
    out, err = capsys.readouterr()
    assert out.splitlines()[-1] == QUESTION and str(tmp_path) not in out + err
    assert main([*argv, "--format", "json"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["sheet_file"] in err and body["question"] == QUESTION
    assert (
        main(["backtest", "recap", str(one.folder / body["sheet_file"]), "--ledger", str(tmp_path / "l")])
        == 0
    )
    assert capsys.readouterr().out == out
    draft.write_text(yaml.safe_dump(IDEAS["trend"]), encoding="utf-8")
    assert main(argv) == 1 and "draft_incomplete" in capsys.readouterr().err


def test_a_run_refuses_a_folder_that_changed(tmp_path, capsys):
    from quant_lab.cli import main

    frozen = freeze(tmp_path)
    path = write_sheet(complete(IDEAS["trend"], frozen, idea_id="i"), frozen)
    with (frozen.folder / PRICES_FILE).open("ab") as fh:
        fh.write(b"x")
    assert main(["backtest", "run", str(path), "--ledger", str(tmp_path / "l")]) == 1
    assert "frozen_changed" in capsys.readouterr().err and not (tmp_path / "l").exists()


def _reads(frozen, sheet_folder, path):
    """A sheet kept in ``sheet_folder`` that reads the frozen folder's prices at ``path``."""
    s = complete(IDEAS["trend"] | {"period": SHORT}, frozen, idea_id="i")
    raw = s.model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["sources"]["prices"]["config"]["path"] = path
    sheet_folder.mkdir(exist_ok=True)
    out = sheet_folder / "s.yaml"
    out.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return out


def _run_command(sheet, tmp_path):
    from quant_lab.cli import main

    argv = ["backtest", "run", str(sheet), "--out", str(tmp_path / "r"), "--ledger", str(tmp_path / "l"),
            "--no-lookahead", "--degraded-ok"]  # fmt: skip
    return main(argv)


@pytest.mark.parametrize("where", ["inside", "outside", "absolute", "linked"])
@pytest.mark.parametrize(
    ("replaced", "aside", "code"),
    [(True, False, "frozen_changed"), (True, True, "not_frozen"), (False, True, "not_frozen")],
)
def test_a_run_checks_the_frozen_folder_wherever_the_sheet_is(where, replaced, aside, code, tmp_path, capsys):
    from quant_lab.connect.freeze import set_earlier_aside

    frozen = freeze(tmp_path)
    other = freeze(tmp_path / "other", seed=8)
    folder, path = {
        "inside": (frozen.folder, PRICES_FILE),
        "outside": (tmp_path, f"data/{PRICES_FILE}"),
        "absolute": (tmp_path / "far", str(frozen.folder / PRICES_FILE)),
        "linked": (tmp_path / "far", PRICES_FILE),
    }[where]
    sheet = _reads(frozen, folder, path)
    if where == "linked":
        (folder / PRICES_FILE).symlink_to(frozen.folder / PRICES_FILE)
    if replaced:
        (frozen.folder / PRICES_FILE).write_bytes((other.folder / PRICES_FILE).read_bytes())
    if aside:
        set_earlier_aside(frozen.folder)
    assert _run_command(sheet, tmp_path) == 1
    assert code in capsys.readouterr().err and not (tmp_path / "l").exists()


def test_a_sheet_outside_an_intact_folder_keeps_its_notes(tmp_path):
    from quant_lab.connect.freeze import FREEZE_FILE

    frozen = freeze(tmp_path)
    assert _run_command(_reads(frozen, tmp_path, f"data/{PRICES_FILE}"), tmp_path) == 0
    assert (tmp_path / "r" / FREEZE_FILE).read_bytes() == (frozen.folder / FREEZE_FILE).read_bytes()


def test_a_plain_prices_file_is_not_checked(tmp_path):
    from quant_lab.connect.freeze import FREEZE_FILE

    frozen = freeze(tmp_path)
    plain = tmp_path / "plain"
    sheet = _reads(frozen, plain, PRICES_FILE)
    (plain / PRICES_FILE).write_bytes((frozen.folder / PRICES_FILE).read_bytes())
    assert _run_command(sheet, tmp_path) == 0
    assert not (tmp_path / "r" / FREEZE_FILE).exists()


def test_a_recap_s_sheet_whose_folder_lost_its_freeze_says_it_was_not_checked(tmp_path, capsys):
    from quant_lab.connect.freeze import FREEZE_FILE

    frozen = freeze(tmp_path)
    sheet = _reads(frozen, frozen.folder, PRICES_FILE)
    assert _run_command(sheet, tmp_path) == 0 and "frozen_not_checked" not in capsys.readouterr().err
    (frozen.folder / FREEZE_FILE).unlink()
    assert _run_command(sheet, tmp_path) == 0
    out, err = capsys.readouterr()
    assert "[frozen_not_checked]" in err
    # and where a client reads it: the summary and the result
    printed, stored = json.loads(out), load_strategy_result(tmp_path / "r" / "result.json")
    assert "frozen_not_checked" in printed["warnings"] and "frozen_not_checked" in printed["disclosures"]
    for notices in (stored.warnings, stored.disclosures):
        (n,) = [n for n in notices if n.code == "frozen_not_checked"]
        assert n.message == "no freeze.json beside prices.parquet: the prices may not be those of the recap"


@pytest.mark.parametrize("command", ["run", "dryrun"])
def test_a_run_never_leaves_the_sheet_s_folder_by_its_id(command, tmp_path, capsys):
    from quant_lab.cli import main

    frozen = freeze(tmp_path / "in" / "deep")
    sheet = _reads(frozen, frozen.folder, PRICES_FILE)
    raw = yaml.safe_load(sheet.read_text(encoding="utf-8"))
    for idea in ("../../../../x", "/x", "..", "a\nb"):
        sheet.write_text(yaml.safe_dump(raw | {"id": idea, "family": "f"}), encoding="utf-8")
        before = sorted(tmp_path.rglob("*"))
        assert main(["backtest", command, str(sheet), "--ledger", "off"]) == 1
        assert "[bad_option]" in capsys.readouterr().err and sorted(tmp_path.rglob("*")) == before
