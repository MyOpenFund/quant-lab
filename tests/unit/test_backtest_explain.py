"""``explain_sheet`` and the strategy schemas."""

from __future__ import annotations

import builtins
import copy
import fnmatch
import functools
import inspect
import re
import socket
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from explain_sheets import SHEET_DICTS, alpha_dict, example_sheet, one_entity_dict, price_dict, text_dict
from quant_lab.backtest import (
    EXPLAIN_SILENT,
    HYPOTHESIS_TEMPLATES,
    Explanation,
    canonical_sheet,
    explain_sheet,
    load_sheet,
    parse_sheet,
    sheet_hash,
    strategy_schemas,
)
from quant_lab.backtest.explain import BLOCKS, EXPLORATORY_SENTENCE, fmt_number
from quant_lab.errors import QuantLabError

# The sheet hashes of the fixtures, recomputed when the schedule, execution, delisting, search and instrument
# blocks gained their defaulted fields (close, close_margin, unfilled, prices_stop_share, reuse_after_sessions,
# ledger_family_ratio, implausible_growth, names_stopped_together, sparse_share, the classes' resume_beyond_bound
# and prices_stop_share) and model params became hashed as the model validates them (a defaulted field enters
# every sheet hash once), and again for the price example when it moved to ten years in the family
# price-momentum, and again when the evaluation block gained useful_gain. A description or an example never
# enters ``model_dump``, so it never changes a hash.
GOLDEN_HASHES = {
    "price": "436183f71eaeaf2ca65091071d8c46aa6e54496237362df99b9a9e5881f27ca2",
    "text": "781bc6d63e76820e89ea6de18d4073b813d2e0fae76ba418ed8c1b96048ae101",
    "alpha": "5d0e26a04fe280c4d472a968b5830f037ef153b28eddcb2a2e513ca80e7e2de4",
    "less": "a6e666da75167295c1e8112c09fcc4a0fb44ba11abe03f001eb928c557154a3a",
    "one_entity": "d27fdfa5a7bef46b3a5f81229deb73f251f75d61c43cfb45c866967a5878dfa6",
    "active": "3f938605699a48e57dc3e26edb7a0be5ac2ced8ac0ee1a6218f59ac876fa750b",
    "no_hypothesis": "c8ec3b320520f6c86d30b9623a480469543704a0180c0e187a343db4ea9187f6",
}

# The same fixtures' sheet hashes as quant-lab 0b08185 wrote them (sheet-hash revision 3, before
# cash.rate.max_age_days and portfolio.vol_min_returns).
REVISION_3_HASHES = {
    "price": "c53e5442ff89a8024390ad65164b1533f7f55c6954617369cbfc92bc63419003",
    "text": "2d1c797772d28d9cc853dcdbae1975e5dfa108d7ceddb4a9c1f92c3460ea980a",
    "alpha": "b5e80e5a7fae593143cb31e87f289afd6957d9d32b9dcb287bb46f858d1e2913",
    "less": "b5b9255fb72db02b6332cacda891e29f72eada1c7dbc0ed68f648f520df009cb",
    "one_entity": "59d1395df71c3805d4fbe976c6e1fd30d08d0edcec579b1fcd092d297476801a",
    "active": "cf6176eaa725f9a7aadc7712b8aadc85774008bc376300b1693e240e0e749743",
    "no_hypothesis": "e71f51616d0f21dd3caf39d8ac1a56add607624c1c0e3d443bd2283745e94c90",
}

# The same fixtures' sheet hashes as quant-lab 8063f1a wrote them (sheet-hash revision 2, before
# evaluation.useful_gain): ``earlier_sheet_hash(sheet, revision=2)`` recognises each.
EARLIER_HASHES = {
    "price": "48ce8392771628e9941c8423831b8a6ca814241a3ab0593a7b2484fb4b33d91a",
    "text": "13de44fc235e275892bb9f90530daedd4077bbf36ac45971b1ad24d39344ee3f",
    "alpha": "a1a83e9d4be829f49b4ad31c36c36d9c5397cbba36194292b61f23663a6a564e",
    "less": "87daa5967991b458f6b2d527ea6b8406cd0625f86c0310168458ccaa9f59f3a4",
    "one_entity": "c19f7d72201f39bbdc96ac74dd30e2fcecc4f601de1776bbd4f4d8ff750fab3a",
    "active": "0a5241dcea711a4676228d0b50f7950ceb6322450f8ed6a5f9c959e78ded8e66",
    "no_hypothesis": "6995f095e0bbb0df0e33ac37413a349324cf785b659ca0e4a67c77d5eed044a9",
}


# --- field mutations ----------------------------------------------------------------------------------------


def _schema_literals() -> list[str]:
    """Every string an enum or a const of the strategy schema allows: the candidates of a literal field."""
    out: set[str] = set()

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "enum":
                    out.update(s for s in v if isinstance(s, str))
                elif k == "const" and isinstance(v, str):
                    out.add(v)
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(strategy_schemas()["quant-lab/strategy/v1"])
    return sorted(out)


LITERALS = _schema_literals()
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATETIME = re.compile(r"^\d{4}-\d{2}-\d{2}T")
_HHMM = re.compile(r"^\d{2}:\d{2}$")


_ANY = [{"every": 2}, {"quantity": "excess_return", "direction": "greater"}]


def _candidates(v, names=()):
    """Other values for a leaf (``names``: the sheet's own strings, e.g. another declared source); the ones
    the sheet refuses are dropped by the caller."""
    return [*_typed_candidates(v), *[n for n in names if n != v], *_ANY]


def _typed_candidates(v):
    if isinstance(v, bool):
        return [not v]
    if isinstance(v, int):
        return [v + 1, v + 2, max(v - 1, 0), 2]
    if isinstance(v, float):
        return [v * 2 if v else 0.5, v + 0.5, v / 2, -0.25, 0.75]
    if v is None:
        return ["x", 0.5, 3, True, "2019-06-03T00:00:00Z", ["A"], {"instrument": "idx", "entity": "spx"},
                {"every": 2}, {"source": "mkt", "series_id": "rate"}, *LITERALS]  # fmt: skip
    if isinstance(v, str):
        if _DATE.match(v):
            d = date.fromisoformat(v)
            return [(d + timedelta(days=1)).isoformat(), (d - timedelta(days=1)).isoformat()]
        if _DATETIME.match(v):
            t = datetime.fromisoformat(v)
            return [(t + timedelta(days=1)).isoformat(), (t - timedelta(days=1)).isoformat()]
        if _HHMM.match(v):
            return ["15:30", "09:45"]
        return [s for s in LITERALS if s != v] + [v + "x"]
    if isinstance(v, list):
        return [v + ["equal_weight"], v + ["Z"], ["equal_weight"], v[:-1] if v else ["x"]]
    if isinstance(v, dict):
        return [{**v, "k": 1}]
    return []


def _leaves(obj, path=()):
    if isinstance(obj, dict) and obj:
        for k, v in obj.items():
            yield from _leaves(v, (*path, k))
    elif isinstance(obj, list) and obj:
        yield path, obj  # the list as a whole (append, shorten)
        for i, v in enumerate(obj):
            yield from _leaves(v, (*path, i))
    else:
        yield path, obj


def _set(d, path, value):
    cur = d
    for k in path[:-1]:
        cur = cur[k]
    cur[path[-1]] = value


def _dotted(path) -> str:
    return ".".join(str(p) for p in path)


def _silent(path) -> bool:
    return any(fnmatch.fnmatchcase(_dotted(path), pat) for pat in EXPLAIN_SILENT)


def field_mutations(name: str):
    """Every valid one-leaf change of the canonical sheet ``name``: (dotted path, before, after)."""
    # before and after both come from the dump with every default written out, so no "(default)" marker
    # differs between them: only the changed value can change the text
    raw = example_sheet(name).model_dump(mode="json", by_alias=True, warnings=False)
    before = parse_sheet(copy.deepcopy(raw))
    base = canonical_sheet(before)
    names = sorted(
        {v for _, v in _leaves(base) if isinstance(v, str)} | set(base["instruments"]) | set(base["sources"])
    )
    out = []
    for path, value in _leaves(base):
        for cand in _candidates(value, names):
            d = copy.deepcopy(raw)
            try:
                _set(d, path, copy.deepcopy(cand))
                after = parse_sheet(d)
                changed = canonical_sheet(after) != base  # refused model params raise here
            except (QuantLabError, KeyError, IndexError, TypeError):
                continue
            if changed:
                out.append((_dotted(path), before, after))
    return out


@functools.cache
def mutations() -> tuple:
    """Every valid one-leaf change of every fixture sheet (built once, on first use)."""
    return tuple(m for name in SHEET_DICTS for m in field_mutations(name))


@pytest.mark.slow
def test_mutations_reach_every_block():
    paths = {p for p, _, _ in mutations()}
    assert len(mutations()) > 300
    for block in ("period", "sources", "instruments", "cash", "universe", "schedule", "signal", "portfolio",
                  "execution", "hypothesis", "evaluation", "seed", "family", "id", "question"):  # fmt: skip
        assert any(p == block or p.startswith(block + ".") for p in paths), block


@pytest.mark.slow
def test_explain_mentions_every_field_the_engine_reads():
    """The exhaustive form: every valid change of one canonical leaf changes the text."""
    silent_seen, missed = 0, []
    for path, before, after in mutations():
        if _silent(path.split(".")):
            silent_seen += 1
            continue
        if explain_sheet(before).text == explain_sheet(after).text:
            missed.append(path)
    assert not missed, sorted(set(missed))


@pytest.mark.slow
@settings(max_examples=200, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(st.deferred(lambda: st.sampled_from(mutations())))
def test_explain_mentions_every_field_property(mut):
    path, before, after = mut
    if _silent(path.split(".")):
        return
    assert explain_sheet(before).text != explain_sheet(after).text


def test_silent_fields_are_the_declared_ones():
    assert set(EXPLAIN_SILENT) == {"schema", "sources.*.kind"}


# --- text and structure ---------------------------------------------------------------------------------


def test_blocks_in_fixed_order():
    ex = explain_sheet(example_sheet("alpha"))
    assert isinstance(ex, Explanation)
    assert [s.block for s in ex.sections] == list(BLOCKS)
    assert BLOCKS == ("header", "period", "universe", "schedule", "signal", "portfolio", "execution",
                      "cash and costs", "hypothesis", "evaluation")  # fmt: skip


def test_text_ends_with_the_exploratory_sentence():
    for name in SHEET_DICTS:
        ex = explain_sheet(example_sheet(name))
        assert ex.text.rstrip().endswith(EXPLORATORY_SENTENCE)
    assert EXPLORATORY_SENTENCE == (
        "Every run of this version is exploratory: its conclusion is to be confirmed once on a period kept aside."
    )


def test_explain_is_deterministic_and_ignores_key_order():
    a = price_dict()
    b = dict(reversed(list(price_dict().items())))
    b["signal"]["model"]["params"] = dict(reversed(list(b["signal"]["model"]["params"].items())))
    assert explain_sheet(parse_sheet(a)) == explain_sheet(parse_sheet(b))
    assert explain_sheet(parse_sheet(a)).text == explain_sheet(parse_sheet(price_dict())).text


def test_hypothesis_sentence_for_alpha():
    ex = explain_sheet(example_sheet("alpha"))
    assert ex.hypothesis_sentence.startswith(
        "Judged on whether its return above cash, after removing its exposure to spx"
    )
    assert "(same-day and one-day-lagged)" in ex.hypothesis_sentence
    assert ex.hypothesis_sentence in ex.text


@pytest.mark.parametrize(
    "name, expected",
    [
        ("less", "Judged on whether its return above cash is less than 0.0002 a session."),
        ("active", "Judged on whether it beats spx in class idx by more than 0.0001 a session."),
        (
            "text",
            "Judged on whether its scores rank the next period's returns: a mean rank correlation greater than 0.",
        ),
        (
            "one_entity",
            (
                "Judged on whether its score predicts the next period's return (a slope corrected for the "
                "score's persistence) different from 0."
            ),
        ),
        ("no_hypothesis", "No hypothesis: every quantity is reported as an indication, not a test."),
    ],
)
def test_hypothesis_sentences(name, expected):
    assert explain_sheet(example_sheet(name)).hypothesis_sentence == expected


def test_hypothesis_templates_cover_every_quantity():
    assert set(HYPOTHESIS_TEMPLATES) == {
        "excess_return", "alpha", "active_return", "signal_link", "signal_link_one_entity", "none",
    }  # fmt: skip


def test_defaults_are_said():
    no_costs = example_sheet("less")
    ex = explain_sheet(no_costs)
    assert "No cost declared: results are gross of costs." in ex.text
    assert "costs" in ex.defaults_applied
    assert "No cash rate declared: cash earns nothing" in ex.text and "cash.rate" in ex.defaults_applied
    assert "seed" not in ex.defaults_applied  # sheet_dict writes seed 7
    assert "schedule.time" in ex.defaults_applied


def test_no_defaults_left_on_the_full_sheet():
    d = alpha_dict()  # its hashes are pinned: the fields added since are written here
    d["cash"]["rate"]["max_age_days"] = 100
    d["portfolio"]["vol_min_returns"] = 30
    ex = explain_sheet(parse_sheet(d))
    assert "costs" not in ex.defaults_applied
    assert not [p for p in ex.defaults_applied if p.startswith(("cash", "portfolio", "universe", "signal"))]


def test_numbers_and_dates_formatted():
    assert fmt_number(5.0) == "5" and fmt_number(5) == "5" and fmt_number(0.0002) == "0.0002"
    assert fmt_number(1e-6) == "1e-06" and fmt_number(-0.3) == "-0.3"
    assert fmt_number(0.123456789) == "0.123456789"  # {:g} would round: never shown rounded
    ex = explain_sheet(example_sheet("alpha"))
    assert "5 bp" in ex.text and "1.5 bp" in ex.text
    assert "2020-01-02" in ex.text and "2021-01-31T00:00:00Z" in ex.text


def test_explain_reads_only_the_sheet(monkeypatch):
    s = example_sheet("text")
    params = inspect.signature(explain_sheet).parameters
    assert list(params) == ["sheet", "catalog"] and params["catalog"].default is None  # data only when given

    def refuse(*a, **k):
        raise AssertionError("explain touched a file or the network")

    monkeypatch.setattr(builtins, "open", refuse)
    monkeypatch.setattr(Path, "open", refuse)
    monkeypatch.setattr(Path, "read_text", refuse)
    monkeypatch.setattr(socket, "socket", refuse)
    explain_sheet(s)


def test_to_dict_is_json_ready():
    import json

    d = explain_sheet(example_sheet("price")).to_dict()
    assert set(d) == {"text", "sections", "defaults_applied", "hypothesis_sentence"}
    assert d["sections"][0] == {"block": "header", "sentences": d["sections"][0]["sentences"]}
    json.dumps(d)


def test_one_entity_null_is_the_time_shift():
    ex = explain_sheet(example_sheet("one_entity"))
    assert "time shift" in ex.text and "relabelling null when" not in ex.text


# --- schemas ----------------------------------------------------------------------------------------------


def undocumented(schema: dict) -> list[str]:
    """The properties without a description, as ``<object>.<property>``."""
    out = []

    def walk(x, where):
        if isinstance(x, dict):
            for name, prop in (x.get("properties") or {}).items():
                if not isinstance(prop, dict) or not prop.get("description"):
                    out.append(f"{where}.{name}")
            for k, v in x.items():
                walk(v, f"{where}.{k}")
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{where}[{i}]")

    walk(schema, "$")
    return out


def test_schemas_carry_their_ids():
    sch = strategy_schemas()
    assert set(sch) == {"quant-lab/strategy/v1", "quant-lab/backtest-result/v1", "quant-lab/journal/v1"}
    for name, body in sch.items():
        assert body["$id"] == name


def test_every_schema_property_has_a_description():
    assert not undocumented(strategy_schemas()["quant-lab/strategy/v1"])


def test_schema_examples_parse():
    examples = strategy_schemas()["quant-lab/strategy/v1"]["examples"]
    assert len(examples) >= 2
    for ex in examples:
        parse_sheet(ex)


def test_schema_example_is_the_price_example():
    (first, *_) = strategy_schemas()["quant-lab/strategy/v1"]["examples"]
    assert sheet_hash(parse_sheet(first)) == sheet_hash(parse_sheet(price_dict()))


@pytest.mark.parametrize("name", sorted(GOLDEN_HASHES))
def test_descriptions_do_not_change_hashes(name):
    assert sheet_hash(example_sheet(name)) == GOLDEN_HASHES[name]


@pytest.mark.parametrize("name", sorted(EARLIER_HASHES))
def test_the_earlier_hashes_are_recognised(name):
    from quant_lab.backtest.sheet import earlier_sheet_hash

    assert earlier_sheet_hash(example_sheet(name), revision=2) == EARLIER_HASHES[name]
    assert earlier_sheet_hash(example_sheet(name), revision=3) == REVISION_3_HASHES[name]


def test_price_example_file_hash_unchanged():
    from explain_sheets import PRICE_EXAMPLE

    assert sheet_hash(load_sheet(PRICE_EXAMPLE)) == GOLDEN_HASHES["price"]


def test_text_example_parses_with_an_encoder_free_baseline_added():
    d = text_dict()
    d["evaluation"]["baselines"].append({"encoder_free": {"measure": "novelty.terms", "measure_params": {}}})
    assert parse_sheet(d).evaluation.baselines[1].encoder_free.measure == "novelty.terms"
    assert parse_sheet(alpha_dict()).hypothesis.quantity == "alpha"


def test_family_sentence_follows_the_family_default(monkeypatch):
    from quant_lab.backtest import search

    s = example_sheet("price").model_copy(update={"family": None})  # the example declares its family
    assert "counts the variants of the sheet id price-momentum" in explain_sheet(s).text
    monkeypatch.setattr(search, "FAMILY_DEFAULT", "ledger")
    assert "counts every variant in the search ledger" in explain_sheet(s).text


def test_family_star_sentence():
    d = price_dict()
    d["family"] = "*"
    assert "counts every variant in the search ledger" in explain_sheet(parse_sheet(d)).text


# --- the evaluation's rules stated before a run ------------------------------------------------------------


def _text(d: dict) -> str:
    return explain_sheet(parse_sheet(d)).text


def test_explain_states_bankruptcy_policy():
    t = explain_sheet(example_sheet("price")).text
    assert "On a bankruptcy: stop (default)" in t
    assert "In both modes a bankruptcy is disclosed and degrades the decision (bankrupt)" in t
    d = price_dict()
    d["evaluation"]["on_bankrupt"] = "continue"
    d["evaluation"]["ruin_level"] = 0.5
    t = _text(d)
    assert "On a bankruptcy: continue" in t and "A ruin flag at a fall of 0.5" in t


def test_explain_states_the_net_leg_for_a_2x_book():
    d = price_dict()
    d["portfolio"] = {"quantile": {"n": 5, "long": "top", "short": "none"}, "gross": 2.0}
    t = _text(d)
    assert "The declared net exposure 2 is 2 from the reference exposure 0 of excess_return" in t
    assert "judged against an equal-weight book at its mean target net exposure" in t
    assert "the threshold 0 is then the required margin over that book, a return per session" in t
    t = explain_sheet(example_sheet("price")).text
    assert "The declared net exposure 0 is within the threshold" in t


def test_explain_states_time_shift_years():
    d = one_entity_dict()
    d["signal"] = {"model": {"name": "momentum", "version": "1", "params": {"lookback": 252, "skip": 21}}}
    d["period"] = {"start": "2000-01-01", "end": "2019-12-31", "as_of": "2020-01-31T00:00:00Z"}
    d["schedule"] = {"monthly": "last"}
    t = _text(d)
    assert "gap is 14 decisions" in t and "about 23.3 years" in t and "about 20.0 years" in t
    assert "cannot run" in t


def test_explain_time_shift_plan_not_stated_under_relabel():
    t = explain_sheet(example_sheet("alpha")).text  # nulls.kind relabel
    assert "independent shifts need about" not in t
    assert "independent shifts need about" in explain_sheet(example_sheet("less")).text  # forced time shift


def test_explain_states_thinned_offsets():
    d = one_entity_dict()
    d["schedule"] = {"daily": True}
    d["period"] = {"start": "2000-01-01", "end": "2019-12-31", "as_of": "2020-01-31T00:00:00Z"}
    t = _text(d)
    assert "evenly spaced, both ends kept" in t


def test_explain_threshold_sentence():
    t = explain_sheet(example_sheet("less")).text
    assert (
        "The null leg tests that a signal exists (no effect at all under the null); the analytic leg tests the "
        "threshold 0.0002." in t
    )
    assert "The null leg tests that a signal exists" not in explain_sheet(example_sheet("price")).text


def test_explain_uses_the_plain_null_text():
    from quant_lab.backtest.nulls import NULL_PLAIN_TEXT

    assert NULL_PLAIN_TEXT["relabel"] in explain_sheet(example_sheet("price")).text
    assert NULL_PLAIN_TEXT["time_shift"] in explain_sheet(example_sheet("one_entity")).text
    assert NULL_PLAIN_TEXT["random_text"] in explain_sheet(example_sheet("text")).text
    assert NULL_PLAIN_TEXT["random_text"] not in explain_sheet(example_sheet("price")).text


def test_explain_one_entity_both_legs():
    t = explain_sheet(example_sheet("one_entity")).text
    assert "Both legs are required: the Amihud-Hurvich slope and the time shift." in t
    assert "Both legs are required" not in explain_sheet(example_sheet("text")).text


def test_explain_states_gross_nulls_comparisons_and_costs():
    t = explain_sheet(example_sheet("price")).text
    assert "compare the HAR t on returns before costs (gross), with the net p beside it" in t
    assert "Beside the registered test, the result shows as uncorrected indications" in t
    assert "break-even cost" in t and "2 and 5 times the declared trading costs" in t
    assert "Two signal_link variants" in t and "count as one trial" in t
    t = explain_sheet(example_sheet("one_entity")).text
    assert "compares the signal itself" in t


def test_explain_states_the_rate_age_and_the_minimum_returns():
    t = explain_sheet(example_sheet("price")).text
    assert "A value dated more than 220 days before a close is not used (default)" in t
    d = price_dict()
    d["portfolio"] |= {"weighting": "inverse_vol", "vol_lookback": 42}
    t = _text(d)
    assert "A name with fewer than 20 returns in them gets no position (default)" in t
    d["portfolio"]["vol_min_returns"] = 30
    assert "A name with fewer than 30 returns in them gets no position." in _text(d)


def test_explain_family_star_says_whole_ledger():
    d = price_dict()
    d["family"] = "*"
    assert "Family * (the whole ledger)" in _text(d)


def test_explain_benchmark_explains_little():
    d = alpha_dict()
    d["portfolio"]["net"] = 0.0
    assert "the benchmark likely explains little" in _text(d)
    assert "the benchmark likely explains little" not in explain_sheet(example_sheet("alpha")).text


def test_explain_defers_a_plugin_models_time_shift_to_validate(monkeypatch):
    from quant_lab.backtest.models import base

    monkeypatch.setattr(base, "builtin_model_info", lambda *a, **k: None)
    t = explain_sheet(example_sheet("one_entity")).text
    assert "which its plugin declares: validate states the history it needs." in t


def test_explain_promises_the_net_leg_not_the_dsr_to_a_long_biased_book():
    d = price_dict()
    d["portfolio"] = {"quantile": {"n": 5, "long": "top", "short": "none"}, "gross": 2.0}
    hyp = next(sec for sec in explain_sheet(parse_sheet(d)).sections if sec.block == "hypothesis").sentences
    text = " ".join(hyp)
    assert (
        "deflated Sharpe" not in text
        and "Šidák correction over the family's variants, on the net leg" in text
    )
    d["evaluation"]["net_leg"] = {"against": "cash"}
    hyp = " ".join(
        next(sec for sec in explain_sheet(parse_sheet(d)).sections if sec.block == "hypothesis").sentences
    )
    assert "the deflated Sharpe ratio is shown as an indication" in hyp  # the plain leg stands
    assert "Šidák-corrected over the family's full variant count (net_leg_sidak_full_n)" in hyp
    assert "after the Šidák correction over the family's full variant count" in hyp
    assert "over the family's effective trials" not in hyp
    price = explain_sheet(example_sheet("price")).text  # market-neutral: Šidák over N_eff, the DSR beside it
    assert (
        "Šidák correction over the family's effective trials (the deflated Sharpe ratio is shown as an "
        in price
    )
    assert "a deflated Sharpe ratio above 0.95" not in price


def test_explain_names_the_net_leg_fallbacks_once():
    d = price_dict()
    d["portfolio"] = {"quantile": {"n": 5, "long": "top", "short": "none"}, "gross": 2.0}
    t = explain_sheet(parse_sheet(d)).text
    assert t.count("beyond ±10 the net leg cannot judge") == 1 and "below cash_below 0.05" in t


# --- the period's mean cash rate ----------------------------------------------------------------------------


def _rate_world(pct: float):
    from backtest_world import World

    w = World(("A", "B", "C"))
    w.rate(w.start, pct)
    return w


def _rate_sheet(w, **cash):
    return w.sheet(cash={"rate": {"source": "mkt", "series_id": "rate", "entity": "cash"}, **cash})


def _cash_block(ex) -> tuple[str, ...]:
    return next(s.sentences for s in ex.sections if s.block == "cash and costs")


def test_mean_cash_rate_printed_with_the_data():
    w = _rate_world(1.5)
    ex = explain_sheet(_rate_sheet(w), catalog=w.catalog())
    (said,) = [x for x in _cash_block(ex) if "on average" in x]
    assert "1.50 % a year" in said and "2024-01-02 to 2024-12-31" in said and said in ex.text


def test_mean_cash_rate_not_read_without_the_data():
    w = _rate_world(1.5)
    (said,) = [x for x in _cash_block(explain_sheet(_rate_sheet(w))) if "mean cash rate" in x]
    assert "not read" in said and "%" not in said


def test_no_rate_declared_says_nothing_of_a_mean():
    w = _rate_world(1.5)
    sentences = _cash_block(explain_sheet(w.sheet(), catalog=w.catalog()))
    assert not [x for x in sentences if "mean cash rate" in x or "on average" in x]
    assert any("cash earns nothing" in x for x in sentences)


def test_mean_cash_rate_on_data_that_cannot_be_read_is_not_read():
    from quant_lab.sources.registry import Catalog

    w = _rate_world(1.5)
    (said,) = [
        x for x in _cash_block(explain_sheet(_rate_sheet(w), catalog=Catalog({}))) if "mean cash rate" in x
    ]
    assert "not read" in said and "[" in said  # a catalog without the rate's source names the refusal code
    sheet = w.sheet(cash={"rate": {"source": "mkt", "series_id": "no_rate", "entity": "cash"}})
    (said,) = [x for x in _cash_block(explain_sheet(sheet, catalog=w.catalog())) if "No cash rate known" in x]
    assert "No cash rate known over the period" in said  # a series without rows: cash earns nothing


def test_explain_with_data_changes_only_the_mean_rate_sentence():
    w = _rate_world(1.5)
    bare, read = explain_sheet(_rate_sheet(w)), explain_sheet(_rate_sheet(w), catalog=w.catalog())
    a, b = bare.text.splitlines(), read.text.splitlines()
    assert len(a) == len(b) and sum(x != y for x, y in zip(a, b, strict=True)) == 1
    assert bare.defaults_applied == read.defaults_applied


def test_explain_useful_gain_sentence():
    gain = "A gain below 1 % a year (default) above the reference counts as no useful gain."
    for name in ("price", "alpha"):
        assert gain in explain_sheet(example_sheet(name)).text
    # a threshold above the useful gain a year raises it: the conclusion uses the larger
    raised = ("A gain below 2.52 % a year above the reference counts as no useful gain: the hypothesis threshold "
              "a year, above the useful gain of 1 % (default).")  # fmt: skip
    assert raised in explain_sheet(example_sheet("active")).text
    # a less hypothesis with a threshold above zero is a margin on the other side: it does not raise the useful gain
    less = "A shortfall smaller than 1 % a year (default) below the reference counts as no useful gain."
    assert less in explain_sheet(example_sheet("less")).text
    d = price_dict()
    d["hypothesis"]["direction"] = "two_sided"
    two = "A difference within 1 % a year (default) either way of the reference counts as no useful gain."
    assert two in explain_sheet(parse_sheet(d)).text
    d = price_dict()
    d["evaluation"]["useful_gain"] = 0.035
    text = explain_sheet(parse_sheet(d)).text
    assert "A gain below 3.5 % a year above the reference counts as no useful gain." in text
    for name in ("text", "one_entity", "no_hypothesis"):
        text = explain_sheet(example_sheet(name)).text
        assert "% a year" not in text and "counts as no useful gain" not in text
        assert "useful gain" in text  # stated as unused
