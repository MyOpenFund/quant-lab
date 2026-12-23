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

from explain_sheets import SHEET_DICTS, alpha_dict, example_sheet, price_dict, text_dict
from quant_lab.backtest import (
    EXPLAIN_SILENT,
    HYPOTHESIS_TEMPLATES,
    Explanation,
    SheetError,
    canonical_sheet,
    explain_sheet,
    load_sheet,
    parse_sheet,
    sheet_hash,
    strategy_schemas,
)
from quant_lab.backtest.explain import BLOCKS, EXPLORATORY_SENTENCE, fmt_number

# The sheet hashes of the fixtures, recomputed when the evaluation block gained its defaulted fields (on_bankrupt,
# ruin_level, equal_weight, net_leg, search, nulls.time_shift: a defaulted field enters every sheet hash once). A
# description or an example never enters ``model_dump``, so it never changes a hash.
GOLDEN_HASHES = {
    "price": "5a95402ace462f30e90cf147df5010d79bfa39b359921b535b34293f83833c53",
    "text": "bbc85934694b06c3721384d35ac5d99f39fc9db0c54946a5f697e7da66de7ab8",
    "alpha": "34639a044a1e151eb7df95f26be72098c390951c79394f380d70b613397e69fe",
    "less": "efdf15855b4f2c6afbd47c20624cad7d21ff2e4de105b5b502ce4defe6410733",
    "one_entity": "7ef9e3b200b7335dfdb73ee4fb1a3d8c06e05d19c302a6c4b5781e9f4e658b84",
    "active": "f8049d60608434b53c6239beee4cc4876d5f228eb55ad673f92755bfb45c96c5",
    "no_hypothesis": "d8edc97b21f6b77d88bd607c3e5068d980af1704b4d7dcdb876a5d2666ac37ec",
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
            except (SheetError, KeyError, IndexError, TypeError):
                continue
            if canonical_sheet(after) != base:
                out.append((_dotted(path), before, after))
    return out


@functools.cache
def mutations() -> tuple:
    """Every valid one-leaf change of every fixture sheet (built once, on first use)."""
    return tuple(m for name in SHEET_DICTS for m in field_mutations(name))


def test_mutations_reach_every_block():
    paths = {p for p, _, _ in mutations()}
    assert len(mutations()) > 300
    for block in ("period", "sources", "instruments", "cash", "universe", "schedule", "signal", "portfolio",
                  "execution", "hypothesis", "evaluation", "seed", "family", "id", "question"):  # fmt: skip
        assert any(p == block or p.startswith(block + ".") for p in paths), block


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
    assert EXPLORATORY_SENTENCE == "Every run is exploratory until pre-registration exists: no yes or no."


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
    ex = explain_sheet(example_sheet("alpha"))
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
    assert list(inspect.signature(explain_sheet).parameters) == ["sheet"]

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

    s = example_sheet("price")
    assert s.family is None
    assert "counts the variants of the sheet id price-momentum" in explain_sheet(s).text
    monkeypatch.setattr(search, "FAMILY_DEFAULT", "ledger")
    assert "counts every variant in the search ledger" in explain_sheet(s).text


def test_family_star_sentence():
    d = price_dict()
    d["family"] = "*"
    assert "counts every variant in the search ledger" in explain_sheet(parse_sheet(d)).text
