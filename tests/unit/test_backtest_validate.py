"""``validate_sheet``: errors in one list, warnings, the questions and the confirmatory checks."""

from __future__ import annotations

import copy
import dataclasses
import math
from datetime import date, timedelta

import pytest

from backtest_world import World, close_at, sheet_dict
from examples_util import materialise
from quant_lab.backtest import Validation, load_sheet, parse_sheet, required_baselines, validate_sheet
from quant_lab.backtest.validate import MIN_CONFIRMATORY_NULL_DRAWS, QUESTIONS
from quant_lab.pit.calendar import TradingCalendar
from text_world import TERMS


def ids(qs) -> list[str]:
    return [q.id for q in qs]


def codes(ps) -> set[str]:
    return {p.code for p in ps}


def at(ps, code: str):
    return [p for p in ps if p.code == code]


def patch(raw: dict, value: dict) -> dict:
    """``raw`` with each dotted path of ``value`` written (the client's answer to a question)."""
    out = copy.deepcopy(raw)
    for path, v in value.items():
        cur = out
        *head, last = path.split(".")
        for k in head:
            cur = cur.setdefault(k, {})
        cur[last] = v
    return out


def placeholders(v) -> bool:
    if isinstance(v, str):
        return v.startswith("<")
    if isinstance(v, dict):
        return any(placeholders(x) for x in v.values())
    return False


# --- sheets -------------------------------------------------------------------------------------------------

BARE = sheet_dict()


def members_sheet(**over) -> dict:
    return sheet_dict(universe={"members": {"source": "mkt", "series_id": "members"}}, **over)


def text_sheet(**over) -> dict:
    d = sheet_dict(signal={"model": {"name": "measure_score", "version": "1", "params": dict(TERMS)}}, **over)
    d["sources"]["text"] = {"kind": "mem", "name": "mem", "config": {}}
    return d


EMBEDDING = {
    **TERMS,
    "measure": "novelty.embedding",
    "measure_params": {"part": "text", "vector_source": "vec"},
}


def embedding_sheet(d: dict) -> dict:
    """``d`` scored by the encoder-based ``novelty.embedding`` over an in-memory vector source."""
    d["signal"] = {"model": {"name": "measure_score", "version": "1", "params": dict(EMBEDDING)}}
    d["sources"]["text"] = {"kind": "mem", "name": "mem", "config": {}}
    d["sources"]["vec"] = {"kind": "mem", "name": "mem", "config": {}}
    return d


def complete(**over) -> dict:
    """A sheet that answers every question and passes the confirmatory checks without a catalog."""
    d = sheet_dict(
        instruments={"stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "cost_bp": 5}},
        cash={"rate": {"source": "mkt", "series_id": "rate", "entity": "cash"}, "short_borrow_bp": 25},
        universe={"static": {"entities": ["A", "B", "C"], "selected_at": "2020-01-01T00:00:00Z"}},
        schedule={"weekly": "tue", "time": "16:00"},
        execution={"availability": {"cutoff_local": "16:00"}},
        hypothesis={"quantity": "excess_return", "direction": "greater"},
        evaluation={"baselines": ["equal_weight"], "nulls": {"draws": 200, "kind": "relabel"}},
        family="momentum-test",
    )  # fmt: skip
    d.update(over)
    return d


# --- errors -------------------------------------------------------------------------------------------------


def test_all_problems_in_one_list():
    raw = sheet_dict(schedule={"weekly": "tue", "on_events": {"source": "ev"}})  # a later feature
    del raw["question"]  # a schema error
    raw["instruments"]["stock"]["source"] = "nope"  # a bad cross reference
    raw["portfolio"] = {"quantile": {"n": 1}}  # a second schema error
    v = validate_sheet(raw)
    assert {"not_yet_supported", "missing", "unknown_source", "greater_than_equal"} <= codes(v.errors)
    assert not v.ok and v.questions == ()
    # the later feature is reported once, not also as an unknown key
    assert [p.path for p in v.errors if p.path == "schedule.on_events"] == ["schedule.on_events"]


def test_parse_sheet_raises_every_problem_at_once():
    raw = sheet_dict(execution={"fill": "next_open"})
    raw["cash"] = {"rate": {"source": "ghost", "series_id": "r"}}
    raw["seed"] = -1
    from quant_lab.backtest import SheetError

    with pytest.raises(SheetError) as e:
        parse_sheet(raw)
    got = [(p.path, p.code) for p in e.value.problems]
    assert got[0] == ("execution.fill", "not_yet_supported")  # later features first
    assert ("seed", "greater_than_equal") in got and ("cash.rate.source", "unknown_source") in got
    assert ("execution.fill", "literal_error") not in got


def test_cross_checks_beside_a_valid_schema_all_reported():
    raw = sheet_dict(portfolio={"top_k": {"k": 1}, "net": 0.5})
    raw["instruments"]["stock"]["source"] = "nope"
    v = validate_sheet(raw)
    assert {"net_without_short_leg", "unknown_source"} <= codes(v.errors)


def test_missing_env_is_a_problem_not_a_crash(monkeypatch):
    monkeypatch.delenv("QL_NOPE", raising=False)
    v = validate_sheet(sheet_dict(mkt_path="${QL_NOPE}/p.csv"))
    assert [(p.path, p.code) for p in v.errors] == [("sources.mkt.config", "missing_env")]


def test_unreadable_file_is_an_error(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("a: [unclosed", encoding="utf-8")
    v = validate_sheet(p)
    assert codes(v.errors) == {"unreadable"} and str(tmp_path) not in str(v.to_dict())


def test_not_a_mapping():
    assert codes(validate_sheet(["a"]).errors) == {"bad_type"}


@pytest.mark.parametrize(
    ("model", "path", "code"),
    [
        ({"name": "momentum", "version": "1", "params": {"lookbak": 10}}, "signal.model.params", "bad_model_params"),
        ({"name": "momentum", "version": "1", "params": {"lookback": 10, "skip": 20}}, "signal.model.params",
         "bad_model_params"),
        ({"name": "momentum", "version": "9", "params": {}}, "signal.model.version", "model_version_mismatch"),
        ({"name": "no_such_model", "version": "1", "params": {}}, "signal.model.name", "unknown_model"),
    ],
)  # fmt: skip
def test_model_that_cannot_be_built_is_an_error(model, path, code):
    v = validate_sheet(sheet_dict(signal={"model": model}))
    assert [(p.path, p.code) for p in v.errors] == [(path, code)]
    assert at(v.errors, code)[0].fix


def test_text_model_without_its_text_source():
    d = text_sheet()
    del d["sources"]["text"]
    v = validate_sheet(d)
    assert [(p.path, p.code) for p in v.errors] == [("signal.model.params.text_source", "unknown_source")]


def test_text_model_vector_source_undeclared():
    d = text_sheet()
    d["signal"]["model"]["params"].update(
        measure="novelty.embedding", measure_params={"vector_source": "vec"}
    )
    paths = [p.path for p in validate_sheet(d).errors if p.code == "unknown_source"]
    assert paths == ["signal.model.params.measure_params.vector_source"]


# --- confirmatory -------------------------------------------------------------------------------------------


def test_confirmatory_requirements():
    v = validate_sheet(BARE, confirmatory=True)
    assert {"hypothesis_required", "null_draws_too_few", "baseline_missing"} <= codes(v.errors)
    assert "nulls_off" not in codes(v.warnings) and "baseline_missing" not in codes(v.warnings)


def test_complete_sheet_passes_confirmatory_and_asks_nothing():
    v = validate_sheet(complete(), confirmatory=True)
    assert v.ok and v.errors == () and v.questions == ()
    assert codes(v.warnings) == {"catalog_not_checked", "hard_to_conclude"}  # one year of data


def test_confirmatory_cash_rate_for_excess_return_and_alpha():
    d = complete(cash={})
    assert "cash_rate_required" in codes(validate_sheet(d, confirmatory=True).errors)
    d = complete(cash={}, hypothesis={"quantity": "signal_link", "direction": "greater"})
    assert "cash_rate_required" not in codes(validate_sheet(d, confirmatory=True).errors)


@pytest.mark.parametrize("draws", [None, 20, MIN_CONFIRMATORY_NULL_DRAWS - 1])
def test_confirmatory_too_few_draws(draws):
    nulls = {} if draws is None else {"draws": draws}
    v = validate_sheet(
        complete(evaluation={"baselines": ["equal_weight"], "nulls": nulls}), confirmatory=True
    )
    assert [(p.path, p.code) for p in v.errors] == [("evaluation.nulls.draws", "null_draws_too_few")]


def test_confirmatory_lookahead_off():
    ev = {"baselines": ["equal_weight"], "nulls": {"draws": 200}, "lookahead_check": "off"}
    v = validate_sheet(complete(evaluation=ev), confirmatory=True)
    assert codes(v.errors) == {"lookahead_off"}
    assert "lookahead_off" in codes(validate_sheet(complete(evaluation=ev)).warnings)


def test_confirmatory_encoder_based_model_needs_the_encoder_free_sibling_and_text_draws():
    ev = {"baselines": ["equal_weight"], "nulls": {"draws": 200, "random_text_draws": 50}}
    v = validate_sheet(embedding_sheet(complete(evaluation=ev)), confirmatory=True)
    got = sorted((p.path, p.code) for p in v.errors)
    assert got == [
        ("evaluation.baselines", "baseline_missing"),
        ("evaluation.nulls.random_text_draws", "null_draws_too_few"),
    ]
    assert "encoder_free" in at(v.errors, "baseline_missing")[0].message


def test_confirmatory_encoder_free_text_model_needs_no_encoder_free_sibling():
    ev = {"baselines": ["equal_weight"], "nulls": {"draws": 200}}
    d = complete(
        signal={"model": {"name": "measure_score", "version": "1", "params": dict(TERMS)}}, evaluation=ev
    )
    d["sources"]["text"] = {"kind": "mem", "name": "mem", "config": {}}
    assert validate_sheet(d, confirmatory=True).ok


def test_one_entity_needs_no_equal_weight_baseline():
    """A score rule on one entity is not cross-sectional (``evaluate.required_baselines``); a quantile rule
    is, whatever the universe's size."""
    d = complete(
        universe={"static": {"entities": ["A"], "selected_at": "2020-01-01T00:00:00Z"}},
        portfolio={"score": {}, "long_only": True},
        evaluation={"nulls": {"draws": 200}},
    )
    assert validate_sheet(d, confirmatory=True).ok


# --- warnings -----------------------------------------------------------------------------------------------


def test_explicit_zero_costs_closes_the_question_keeps_the_warning():
    d = sheet_dict(cash={"short_borrow_bp": 0})
    d["instruments"]["stock"]["cost_bp"] = 0
    v = validate_sheet(d)
    assert "costs" not in ids(v.questions) and "no_costs" in codes(v.warnings)


def test_one_class_with_costs_closes_the_question_and_the_warning():
    d = sheet_dict(instruments={
        "stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "cost_bp": 5},
        "idx": {"kind": "index", "source": "mkt", "currency": "USD", "level": "level", "entities": ["SPX"]},
    }, cash={"short_borrow_bp": 25})  # fmt: skip
    v = validate_sheet(d)  # idx lists no universe name: never traded
    assert "costs" not in ids(v.questions) and "no_costs" not in codes(v.warnings)
    del d["instruments"]["idx"]["entities"]  # unrestricted: without the data it counts as traded
    v = validate_sheet(d)
    assert question(v, "costs").default == {"instruments.idx.cost_bp": None} and "no_costs" not in codes(
        v.warnings
    )


def test_costs_question_writes_every_class():
    d = sheet_dict(instruments={
        "stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close"},
        "idx": {"kind": "index", "source": "mkt", "currency": "USD", "level": "level"},
    })  # fmt: skip
    q = next(q for q in validate_sheet(d).questions if q.id == "costs")
    assert set(q.options[0].value) == {
        "instruments.stock.cost_bp",
        "instruments.idx.cost_bp",
        "cash.short_borrow_bp",
    }
    assert q.field == "instruments.stock.cost_bp" and "stock, idx" in q.question


def test_random_text_draws_on_a_model_without_text_warns():
    d = sheet_dict(evaluation={"nulls": {"draws": 50, "random_text_draws": 40}})
    w = at(validate_sheet(d).warnings, "random_text_without_text")
    assert [p.path for p in w] == ["evaluation.nulls.random_text_draws"]
    d = text_sheet(evaluation={"nulls": {"draws": 50, "random_text_draws": 40}})
    assert "random_text_without_text" not in codes(validate_sheet(d).warnings)


@pytest.mark.parametrize(("ret", "path"), [({"long": 0.1}, "long"), ({"short": -0.2}, "short")])
def test_favourable_delisting_return_warns(ret, path):
    d = members_sheet()
    d["universe"]["delisting"] = {"delisting_return": ret}
    w = at(validate_sheet(d).warnings, "delisting_return_favourable")
    assert [p.path for p in w] == [f"universe.delisting.delisting_return.{path}"]


def _missing(v: Validation) -> set[str]:
    return {p.message.split(" ")[1] for p in at(v.warnings, "baseline_missing")}


def test_nulls_off_and_text_baseline_warnings():
    v = validate_sheet(text_sheet())
    assert "nulls_off" in codes(v.warnings)
    assert _missing(v) == {"equal_weight"}  # novelty.terms is encoder-free: no encoder-free sibling asked
    assert _missing(validate_sheet(embedding_sheet(sheet_dict()))) == {"equal_weight", "encoder_free"}


@pytest.mark.parametrize(
    ("example", "name", "expected"),
    [
        ("price_momentum", "strategy.yaml", set()),
        ("text_novelty", "strategy.yaml", set()),
        ("text_novelty", "strategy_embedding.yaml", {"equal_weight", "encoder_free"}),
    ],
)
def test_validate_warns_the_baselines_the_evaluation_requires(tmp_path, example, name, expected):
    """validate and the evaluation never disagree on the baselines a sheet misses (the benchmark baseline is
    added by the evaluation itself, never declared)."""
    path = materialise(example, tmp_path / example) / name
    sheet = load_sheet(path)
    declared = {b if isinstance(b, str) else "encoder_free" for b in sheet.evaluation.baselines}
    required = set(required_baselines(sheet)) - {"benchmark"}
    v = validate_sheet(path)
    assert v.checked_catalog
    assert _missing(v) == required - declared == expected


# --- questions ----------------------------------------------------------------------------------------------


def test_questions_on_a_bare_sheet():
    assert ids(validate_sheet(BARE).questions) == [
        "hypothesis",
        "costs",
        "cash",
        "selected_at",
        "fill_time",
        "family",
        "nulls",
        "timing",
    ]  # fmt: skip  (the time shift cannot run on a year: relabel is the only patch that runs)


def test_members_universe_asks_for_the_delisting_return():
    assert "delisting_return" in ids(validate_sheet(members_sheet()).questions)
    d = members_sheet()
    d["universe"]["delisting"] = {"stale_sessions": 5}  # the block, without the return: still open
    assert "delisting_return" in ids(validate_sheet(d).questions)
    assert "selected_at" not in ids(validate_sheet(d).questions)


def test_question_shape():
    for q in validate_sheet(members_sheet()).questions:
        assert q.why and q.question and len(q.options) >= 2 and q.default_consequence
        assert isinstance(q.default, dict) and all(
            isinstance(o.value, dict) and o.consequence for o in q.options
        )
        assert q.id in QUESTIONS
    assert validate_sheet(BARE).questions[0].default == {"hypothesis": None}


def test_every_answer_closes_its_question():
    """Writing any option (placeholders aside) or the default closes the question and leaves a valid sheet."""
    for raw in (BARE, members_sheet()):
        for q in validate_sheet(raw).questions:
            answers = [o.value for o in q.options if not placeholders(o.value)] + [q.default]
            assert answers
            for value in answers:
                v = validate_sheet(patch(raw, value))
                assert v.ok, (q.id, value, v.errors)
                assert q.id not in ids(v.questions), (q.id, value)


def test_questions_tied_to_sheet_paths():
    for q in validate_sheet(members_sheet()).questions:
        for o in (*q.options,):
            for path in o.value:
                assert path.split(".")[0] in parse_sheet(BARE).model_fields or path.startswith("schema")


def test_fill_time_open_until_both_declared():
    d = sheet_dict(schedule={"weekly": "tue", "time": "16:00"})
    assert "fill_time" in ids(validate_sheet(d).questions)
    d["execution"] = {"availability": {"cutoff_local": "16:00"}}
    assert "fill_time" not in ids(validate_sheet(d).questions)


def test_explicit_null_hypothesis_closes_the_question():
    assert "hypothesis" not in ids(validate_sheet(sheet_dict(hypothesis=None)).questions)


def test_selected_at_default_is_midnight_in_the_exchange_time_zone():
    q = next(q for q in validate_sheet(BARE).questions if q.id == "selected_at")
    assert q.options[0].value == {"universe.static.selected_at": "2020-01-02T05:00:00Z"}  # New York, EST


def test_model_without_card_asks(monkeypatch):
    from dataclasses import replace

    from quant_lab.backtest.models.builtin import Momentum

    monkeypatch.setattr(Momentum, "info", replace(Momentum.info, card=None))
    monkeypatch.setattr(Momentum, "__init__", lambda self, p: setattr(self, "params", p))
    q = question(validate_sheet(BARE), "model_card")
    assert ids(validate_sheet(BARE).questions)[-4] == "model_card" and "'momentum'" in q.question


def test_deterministic():
    a = validate_sheet(members_sheet()).to_dict()
    assert a == validate_sheet(members_sheet()).to_dict()
    ws = [(w["path"], w["code"], w["message"]) for w in a["warnings"]]
    assert ws == sorted(ws)


def test_accepts_a_parsed_sheet():
    s = parse_sheet(BARE)
    assert isinstance(validate_sheet(s), Validation)
    assert validate_sheet(s).to_dict() == validate_sheet(BARE).to_dict()


# --- with a catalog -----------------------------------------------------------------------------------------


def priced(world: World, entities, start: date, end: date, step: int = 7) -> World:
    d = start
    while d <= end:
        if d.weekday() < 5:
            for e in entities:
                world.price(e, d, 100.0)
        d += timedelta(days=step)
    return world


def world_sheet(w: World, **over) -> dict:
    d = sheet_dict(
        period={"start": w.start.isoformat(), "end": w.end.isoformat(), "as_of": "2030-01-01T00:00:00Z"},
        universe={"static": {"entities": list(w.entities)}},
    )
    d["sources"] = {"mkt": {"kind": "mem", "name": "mem", "config": {}}}
    d.update(over)
    return d


def tuesdays(start: date, end: date) -> date:
    return start + timedelta(days=(1 - start.weekday()) % 7)


def test_static_never_leaves_warns():  # 6 years, no entity stops printing
    w = World(("A", "B", "C"), date(2015, 1, 6), date(2020, 12, 29))
    priced(w, w.entities, tuesdays(w.start, w.end), w.end)
    v = validate_sheet(world_sheet(w), catalog=w.catalog())
    assert v.checked_catalog and "static_never_leaves" in codes(v.warnings)


def test_static_with_a_leaver_or_short_period_does_not_warn():
    w = World(("A", "B", "C"), date(2015, 1, 6), date(2020, 12, 29))
    priced(w, ("A", "B"), tuesdays(w.start, w.end), w.end)
    priced(w, ("C",), tuesdays(w.start, w.end), date(2018, 6, 1))
    assert "static_never_leaves" not in codes(validate_sheet(world_sheet(w), catalog=w.catalog()).warnings)
    w = World(("A", "B"), date(2017, 1, 3), date(2020, 12, 29))
    priced(w, w.entities, tuesdays(w.start, w.end), w.end)
    assert "static_never_leaves" not in codes(validate_sheet(world_sheet(w), catalog=w.catalog()).warnings)


def test_members_never_leave_warns():
    w = World(("A", "B"), date(2014, 1, 7), date(2020, 12, 29))
    priced(w, w.entities, w.start, w.end, step=28)
    for e in w.entities:
        w.member(e, w.start)
    d = world_sheet(w, universe={"members": {"source": "mkt", "series_id": "members"}})
    assert "members_never_leave" in codes(validate_sheet(d, catalog=w.catalog()).warnings)
    w.member("B", date(2018, 1, 2), 0.0)
    assert "members_never_leave" not in codes(validate_sheet(d, catalog=w.catalog()).warnings)


def test_unknown_series_and_entities():
    w = priced(World(("A", "B")), ("A", "B"), date(2024, 1, 2), date(2024, 12, 31))
    d = world_sheet(w, universe={"static": {"entities": ["A", "ZZ"]}})
    d["instruments"]["stock"].update(dividends="divs", entities=["A", "B", "Q"])
    d["cash"] = {"rate": {"source": "mkt", "series_id": "no_rate"}}
    v = validate_sheet(d, catalog=w.catalog())
    got = {(p.path, p.code) for p in v.errors}
    assert got == {
        ("instruments.stock.dividends", "unknown_series"),
        ("instruments.stock.entities.2", "unknown_entity"),
        ("universe.static.entities.1", "unknown_entity"),
        ("cash.rate.series_id", "unknown_series"),
    }


def test_missing_main_series():
    w = priced(World(("A",)), ("A",), date(2024, 1, 2), date(2024, 3, 1))
    d = world_sheet(w)
    d["instruments"]["stock"]["close"] = "px"
    got = {(p.path, p.code) for p in validate_sheet(d, catalog=w.catalog()).errors}
    assert got == {("instruments.stock.close", "unknown_series")}


def benchmark_world():
    w = priced(World(("A", "B", "C")), ("A", "B", "C", "SPX"), date(2024, 1, 2), date(2024, 12, 31))
    w.rate(date(2024, 1, 2), 5.0)
    return w


def test_benchmark_absent_is_a_question_and_with_confirmatory_an_error():
    w = benchmark_world()
    hyp = {"quantity": "alpha", "direction": "greater", "benchmark": {"instrument": "stock", "entity": "NDX"}}
    s = world_sheet(w, hypothesis=hyp)
    cat = w.catalog()
    v = validate_sheet(s, catalog=cat)
    assert "benchmark" in ids(v.questions) and v.ok
    q = next(q for q in v.questions if q.id == "benchmark")
    assert q.field == "hypothesis.benchmark.entity"
    assert {"hypothesis.benchmark.entity": "SPX"} in [o.value for o in q.options]
    assert "benchmark_absent" in codes(validate_sheet(s, catalog=cat, confirmatory=True).errors)
    for o in q.options:
        if not placeholders(o.value):
            assert "benchmark" not in ids(validate_sheet(patch(s, o.value), catalog=cat).questions)


def test_benchmark_outside_its_class_entities_is_absent():
    w = benchmark_world()
    hyp = {
        "quantity": "active_return",
        "direction": "greater",
        "benchmark": {"instrument": "stock", "entity": "SPX"},
    }
    s = world_sheet(w, hypothesis=hyp)
    assert "benchmark" not in ids(validate_sheet(s, catalog=w.catalog()).questions)
    s["instruments"]["stock"]["entities"] = ["A", "B", "C"]
    assert "benchmark" in ids(validate_sheet(s, catalog=w.catalog()).questions)


def test_benchmark_known_only_after_as_of_is_absent():
    w = benchmark_world()
    s = world_sheet(w, evaluation={"benchmark": {"instrument": "stock", "entity": "SPX"}})
    s["period"]["as_of"] = "2023-12-31T00:00:00Z"
    v = validate_sheet(s, catalog=w.catalog())
    assert [q.field for q in v.questions if q.id == "benchmark"] == ["evaluation.benchmark.entity"]


def test_catalog_not_checked_when_sources_cannot_be_built(tmp_path):
    import yaml

    p = tmp_path / "s.yaml"
    d = sheet_dict(mkt_path="missing.csv")
    p.write_text(yaml.safe_dump(d), encoding="utf-8")
    v = validate_sheet(p)
    assert not v.checked_catalog and "catalog_not_checked" in codes(v.warnings)
    assert str(tmp_path) not in str(v.to_dict())


def test_catalog_lacking_a_declared_source():
    from quant_lab.sources.registry import Catalog

    v = validate_sheet(sheet_dict(), catalog=Catalog({}))
    assert ("instruments.stock.source", "unknown_source") in {(p.path, p.code) for p in v.errors}


def test_a_vectors_only_model_reads_text(monkeypatch):
    """A model reading vectors and no documents still gets the random-text leg: no ``random_text_without_text``,
    and its random-text draws are checked under ``confirmatory``."""
    import dataclasses
    import importlib

    vmod = importlib.import_module("quant_lab.backtest.validate")
    real = vmod._model_info

    def vectors_only(s, errors):
        info = real(s, errors)
        return None if info is None else dataclasses.replace(info, inputs=("vectors",))

    monkeypatch.setattr(vmod, "_model_info", vectors_only)
    d = sheet_dict(evaluation={"nulls": {"draws": 50, "random_text_draws": 40}})
    assert "random_text_without_text" not in codes(validate_sheet(d).warnings)
    ev = {"baselines": ["equal_weight"], "nulls": {"draws": 200, "random_text_draws": 50}}
    v = validate_sheet(complete(evaluation=ev), confirmatory=True)
    assert ("evaluation.nulls.random_text_draws", "null_draws_too_few") in {
        (p.path, p.code) for p in v.errors
    }


def test_confirmatory_data_that_cannot_be_checked_is_an_error(tmp_path):
    import yaml

    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump(sheet_dict(mkt_path="missing.csv")), encoding="utf-8")
    v = validate_sheet(p, confirmatory=True)
    assert not v.ok and "catalog_not_checked" in codes(v.errors)
    assert "catalog_not_checked" not in codes(v.warnings)
    assert "catalog_not_checked" in codes(validate_sheet(p).warnings) and validate_sheet(p).ok


# --- family, null draws, timing, borrow and the pre-run reach of the nulls ----------------------------------


def question(v: Validation, qid: str):
    return next(q for q in v.questions if q.id == qid)


def warning(v: Validation, code: str):
    (w,) = at(v.warnings, code)
    return w


def one_entity_raw(model=None, monthly=False, years=1, **over) -> dict:
    """One entity held long by its score, ``years`` calendar years from 2000-01-01."""
    d = sheet_dict(
        universe={"static": {"entities": ["A"]}},
        portfolio={"score": {}, "long_only": True},
        schedule={"monthly": "last"} if monthly else {"weekly": "tue"},
        period={
            "start": "2000-01-01",
            "end": f"{1999 + years}-12-31",
            "as_of": f"{2000 + years}-01-31T00:00:00Z",
        },
        **over,
    )
    if model is not None:
        d["signal"] = {"model": {"version": "1", **model}}
    return d


def static_raw(n: int, rule: str = "threshold", **over) -> dict:
    pf = (
        {"threshold": {"long_above": 0.0}}
        if rule == "threshold"
        else {"quantile": {"n": 5, "long": "top", "short": "bottom"}}
    )
    # 10 years and a 60-session momentum: a time shift that can run
    over.setdefault("period", {"start": "2010-01-01", "end": "2019-12-31", "as_of": "2020-01-31T00:00:00Z"})
    over.setdefault("model_params", {"lookback": 60})
    return sheet_dict(universe={"static": {"entities": [f"E{i}" for i in range(n)]}}, portfolio=pf, **over)


def _costed(d: dict, cost_bp) -> dict:
    if cost_bp is not None:
        d["instruments"]["stock"]["cost_bp"] = cost_bp
    return d


def long_only_raw(gross: float = 1.0, cost_bp=None, hypothesis="excess_return") -> dict:
    d = sheet_dict(
        portfolio={"quantile": {"n": 3, "long": "top", "short": "none"}, "gross": gross},
        hypothesis={"quantity": hypothesis, "direction": "greater"},
    )
    return _costed(d, cost_bp)


BENCH = {"instrument": "stock", "entity": "SPX"}


def long_short_raw(cost_bp=None, hypothesis="excess_return") -> dict:
    h = {"quantity": hypothesis, "direction": "greater"}
    if hypothesis in ("alpha", "active_return"):
        h["benchmark"] = BENCH
    return _costed(sheet_dict(hypothesis=h), cost_bp)


def qids(v: Validation) -> list[str]:
    return ids(v.questions)


def wcodes(v: Validation) -> set[str]:
    return codes(v.warnings)


def test_family_question_proposes_the_id_and_offers_the_whole_ledger():
    from quant_lab.backtest.sheet import FAMILY_WHOLE_LEDGER

    q = question(validate_sheet(BARE), "family")
    assert q.field == "family"
    assert q.options[0].value == {"family": "momentum-test"} and q.default == {"family": "momentum-test"}
    assert {"family": FAMILY_WHOLE_LEDGER} in [o.value for o in q.options]
    assert {"family": None} not in [o.value for o in q.options]
    assert "family" not in qids(validate_sheet(sheet_dict(family="mom")))


def test_family_question_default_follows_the_family_default(monkeypatch):
    from quant_lab.backtest import search

    monkeypatch.setattr(search, "FAMILY_DEFAULT", "ledger")
    assert question(validate_sheet(BARE), "family").default == {"family": "*"}


def test_nulls_question_has_plain_words_and_200():
    from quant_lab.backtest.nulls import NULL_PLAIN_TEXT
    from quant_lab.backtest.validate import PROPOSED_NULL_DRAWS

    q = question(validate_sheet(static_raw(500, rule="quantile")), "nulls")
    assert q.field == "evaluation.nulls.draws"
    assert (
        q.options[0].value
        == {"evaluation.nulls.draws": PROPOSED_NULL_DRAWS}
        == {"evaluation.nulls.draws": 200}
    )
    assert NULL_PLAIN_TEXT["relabel"] in q.why and "one replay of the run per draw" in q.why
    assert "--null-estimate" in q.why
    assert q.default == {"evaluation.nulls.draws": None}
    assert "nulls" not in qids(validate_sheet(sheet_dict(evaluation={"nulls": {"draws": 50}})))


def test_nulls_question_on_a_time_shift_says_it_enumerates():
    from quant_lab.backtest.nulls import NULL_PLAIN_TEXT

    q = question(
        validate_sheet(one_entity_raw(model={"name": "momentum", "params": {"lookback": 60}}, years=10)),
        "nulls",
    )
    assert NULL_PLAIN_TEXT["time_shift"] in q.why and "enumerates" in q.options[0].consequence


def test_unreachable_time_shift_warned_and_not_offered():  # 12-1 momentum, one entity, monthly, 20 y
    v = validate_sheet(
        one_entity_raw(
            model={"name": "momentum", "params": {"lookback": 252, "skip": 21}}, monthly=True, years=20
        )
    )
    w = warning(v, "time_shift_unreachable")
    assert w.path == "evaluation.nulls.time_shift"
    assert "23.3 years" in w.message and "20.0 years" in w.message
    assert "timing" not in qids(
        v
    )  # neither null can run here: nothing to choose, the warning names the remedies
    c = question(v, "nulls").options[0].consequence
    assert "time_shift_unreachable" in c and "min_independent" in c


@pytest.mark.parametrize(
    "raw, asked",
    [(static_raw(500, rule="quantile"), False), (static_raw(5), True), (one_entity_raw(), False),
     (static_raw(500, rule="threshold"), False), (members_sheet(), False)],
)  # fmt: skip
def test_timing_question_only_on_few_names(raw, asked):
    assert ("timing" in qids(validate_sheet(raw))) is asked


def test_timing_question_options():
    q = question(validate_sheet(static_raw(5)), "timing")
    assert q.field == "evaluation.nulls.kind" and q.default == {"evaluation.nulls.kind": "auto"}
    assert {"evaluation.nulls.kind": "relabel"} in [o.value for o in q.options]
    assert {"evaluation.nulls.kind": "time_shift"} in [o.value for o in q.options]
    reachable = one_entity_raw(model={"name": "momentum", "params": {"lookback": 60}}, years=10)
    assert "timing" not in qids(validate_sheet(reachable))  # time_shift alone: auto takes it, nothing to ask
    few = static_raw(
        5,
        period={"start": "2020-01-02", "end": "2020-12-31", "as_of": "2021-01-31T00:00:00Z"},
        model_params={"lookback": 252},
    )  # unreachable: relabel alone is the only patch that runs, so it is asked
    q = question(validate_sheet(few), "timing")
    assert [o.value for o in q.options] == [
        {"evaluation.nulls.kind": "relabel"},
        {"evaluation.nulls.kind": "auto"},
    ]
    assert "cannot run" in q.options[-1].consequence
    d = static_raw(5)
    d["evaluation"] = {"nulls": {"kind": "relabel"}}
    assert "timing" not in qids(validate_sheet(d))


def test_costs_question_asks_borrow_for_a_short_book():
    q = question(validate_sheet(long_short_raw(cost_bp=10)), "costs")  # cost declared, borrow not
    assert all(set(o.value) == {"cash.short_borrow_bp"} for o in q.options)
    assert q.field == "cash.short_borrow_bp"
    q = question(validate_sheet(long_short_raw()), "costs")
    from quant_lab.backtest.validate import COST_TIERS

    assert [o.value for o in q.options] == [
        {"instruments.stock.cost_bp": c, "cash.short_borrow_bp": b} for c, b, _ in COST_TIERS
    ]
    assert "liquid large caps" in q.options[0].consequence


def test_costs_question_closed_for_long_only_with_costs():
    assert "costs" not in qids(validate_sheet(long_only_raw(cost_bp=10)))
    q = question(validate_sheet(long_only_raw()), "costs")
    assert all(set(o.value) == {"instruments.stock.cost_bp"} for o in q.options)
    d = long_short_raw(cost_bp=10)
    d["cash"] = {"short_borrow_bp": 40}
    assert "costs" not in qids(validate_sheet(d))


def test_tight_time_shift_warned():  # MA 20/200 monthly, 20 y, one entity: zero spare shifts
    raw = one_entity_raw(
        model={"name": "moving_average", "params": {"fast": 20, "slow": 200}}, monthly=True, years=20
    )
    w = warning(validate_sheet(raw), "time_shift_tight")
    assert "200 sessions of data before the period start" in w.message and "20.0 years" in w.message
    assert "time_shift_unreachable" not in wcodes(validate_sheet(raw))


def test_time_shift_warnings_only_when_it_is_the_main_null():
    raw = one_entity_raw(
        model={"name": "momentum", "params": {"lookback": 252, "skip": 21}}, monthly=True, years=20
    )
    assert "time_shift_unreachable" not in wcodes(validate_sheet(static_raw(500, rule="quantile")))
    forced = static_raw(
        500,
        rule="quantile",
        evaluation={"nulls": {"kind": "time_shift"}},
        model_params={"lookback": 252},
        period={"start": "2020-01-02", "end": "2020-12-31", "as_of": "2021-01-31T00:00:00Z"},
    )
    assert "time_shift_unreachable" in wcodes(validate_sheet(forced))
    raw["evaluation"] = {"nulls": {"kind": "relabel"}}
    assert "time_shift_unreachable" not in wcodes(validate_sheet(raw))


def test_long_biased_and_low_beta_warnings():
    w = warning(validate_sheet(long_only_raw(gross=2.0)), "net_leg_will_judge")
    assert w.path == "evaluation.net_leg" and "equal-weight" in w.message
    assert "net_leg_will_judge" not in wcodes(validate_sheet(long_short_raw()))
    assert "net_leg_will_judge" not in wcodes(validate_sheet(long_only_raw(hypothesis="signal_link")))
    w = warning(validate_sheet(long_short_raw(hypothesis="alpha")), "benchmark_explains_little")
    assert w.path == "hypothesis.benchmark"
    assert "benchmark_explains_little" not in wcodes(validate_sheet(long_short_raw()))
    d = long_only_raw(hypothesis="alpha")
    d["hypothesis"]["benchmark"] = BENCH
    assert "benchmark_explains_little" not in wcodes(validate_sheet(d))


def test_changed_null_and_search_parameters_warned():
    d = sheet_dict(
        evaluation={"nulls": {"time_shift": {"min_independent": 10}}, "search": {"common_dates_decision": 40}}
    )
    v = validate_sheet(d)
    assert warning(v, "time_shift_parameters_changed").path == "evaluation.nulls.time_shift"
    assert warning(v, "search_parameters_changed").path == "evaluation.search"
    assert not {"time_shift_parameters_changed", "search_parameters_changed"} & wcodes(validate_sheet(BARE))


def test_question_order_is_fixed():  # static 5 names, threshold rule, nothing declared
    ids_ = qids(validate_sheet(static_raw(5)))
    assert {"family", "nulls", "timing"} <= set(ids_) and ids_ == sorted(ids_, key=list(QUESTIONS).index)
    assert list(QUESTIONS)[-3:] == ["family", "nulls", "timing"]


# --- validate builds what the run builds first ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("over", "path", "code"),
    [
        ({"period": {"start": "2020-01-02", "end": "2020-12-31", "as_of": "2020-06-01T00:00:00Z"}},
         "period.as_of", "decision_after_as_of"),
        ({"schedule": {"weekly": "tue", "calendar": "XXXX"}}, "schedule.calendar", "unknown_calendar"),
        ({"execution": {"executor": "foo"}}, "execution.executor", "unknown_executor"),
    ],
)  # fmt: skip
def test_validate_reports_what_the_run_refuses_before_it_starts(over, path, code):
    v = validate_sheet(sheet_dict(**over))
    assert not v.ok and (path, code) in {(p.path, p.code) for p in v.errors}


def test_validate_runs_the_input_checks_on_the_catalog():
    w = priced(World(("A", "B")), ("A", "B"), date(2024, 1, 2), date(2024, 12, 31))
    w.price("A", date(2024, 3, 2), 100.0)  # a Saturday
    v = validate_sheet(world_sheet(w), catalog=w.catalog())
    assert ("instruments", "not_a_session") in {(p.path, p.code) for p in v.errors}
    w = priced(World(("A", "B")), ("A", "B"), date(2024, 1, 2), date(2024, 12, 31))
    w.price("B", date(2024, 3, 6), 0.0)  # a Wednesday, between the weekly prints
    v = validate_sheet(world_sheet(w), catalog=w.catalog())
    assert ("instruments", "bad_price") in {(p.path, p.code) for p in v.errors}


# --- what a null compares, the net leg in the hypothesis, the timing and borrow answers --------------------


def test_null_plain_texts_name_no_compared_object():
    from quant_lab.backtest.nulls import NULL_PLAIN_TEXT

    for text in NULL_PLAIN_TEXT.values():
        assert "before costs" not in text and "gross" not in text and "books" not in text


def test_nulls_question_says_what_is_compared_per_quantity():
    sig = one_entity_raw(model={"name": "momentum", "params": {"lookback": 60}}, years=10,
                         hypothesis={"quantity": "signal_link", "direction": "greater"})  # fmt: skip
    q = question(validate_sheet(sig), "nulls")
    assert "the signal itself" in q.why and "before costs" not in q.why
    assert q.question.startswith("Should the run test its result against the time-shift null?")
    q = question(validate_sheet(static_raw(500, rule="quantile")), "nulls")
    assert "returns before costs (gross)" in q.why and "random draws" in q.question


def test_hypothesis_option_names_the_net_leg():
    q = question(validate_sheet(BARE), "hypothesis")
    first = q.options[0].consequence
    assert (
        "deflated Sharpe ratio is shown as an indication" in first
        and "or, for a long-biased book, the net leg against its matched reference" in first
    )
    assert "tested by the EWC t, corrected by Šidák over the family's effective trials" in first
    assert "judged by the deflated Sharpe" not in " ".join(o.consequence for o in q.options)


def test_a_short_only_book_is_read_at_the_net_the_constructor_builds():
    """long: none leaves the long half of the gross in cash: the book's net is -gross/2, not 0."""
    from quant_lab.backtest.portfolio import effective_net

    d = sheet_dict(portfolio={"quantile": {"n": 3, "long": "none", "short": "bottom"}},
                   hypothesis={"quantity": "excess_return", "direction": "greater"})  # fmt: skip
    assert effective_net(parse_sheet(d).portfolio) == -0.5
    assert "declared net exposure -0.5" in warning(validate_sheet(d), "net_leg_will_judge").message
    assert effective_net(parse_sheet(BARE).portfolio) == 0.0
    assert effective_net(parse_sheet(long_only_raw(gross=2.0)).portfolio) == 2.0


def test_the_zero_tier_says_what_is_warned():
    q = question(validate_sheet(long_short_raw()), "costs")
    zero = q.options[-1].consequence
    assert "no_costs warning stays" in zero and "borrowing is free" in zero and "(warned)" not in zero
    q = question(validate_sheet(long_short_raw(cost_bp=10)), "costs")
    assert "borrowing is free" in q.options[-1].consequence and "no_costs" not in q.options[-1].consequence


def test_star_is_refused_as_a_sheet_id():
    v = validate_sheet(sheet_dict(id="*"))
    assert ("id", "reserved_id") in {(p.path, p.code) for p in v.errors}


def test_input_errors_land_at_universe_and_no_decisions_at_period(monkeypatch):
    from quant_lab.backtest import universe
    from quant_lab.errors import QuantLabError

    w = priced(World(("A", "B")), ("A", "B"), date(2024, 1, 2), date(2024, 12, 31))

    def refuse(*a, **k):
        raise QuantLabError("bad_members", "the members table cannot be read")

    monkeypatch.setattr(universe.UniverseRule, "from_sheet", staticmethod(refuse))
    v = validate_sheet(world_sheet(w), catalog=w.catalog())
    assert ("universe", "bad_members") in {(p.path, p.code) for p in v.errors}
    d = sheet_dict(period={"start": "2020-01-04", "end": "2020-01-05", "as_of": "2021-01-31T00:00:00Z"})
    assert ("period", "no_decisions") in {(p.path, p.code) for p in validate_sheet(d).errors}


def test_the_unreachable_time_shift_names_the_relabel_patch():
    few = static_raw(5, period={"start": "2020-01-02", "end": "2020-12-31", "as_of": "2021-01-31T00:00:00Z"},
                     model_params={"lookback": 252})  # fmt: skip
    v = validate_sheet(few)
    assert "evaluation.nulls.kind: relabel" in warning(v, "time_shift_unreachable").fix
    assert "evaluation.nulls.kind: relabel" in question(v, "nulls").options[0].consequence
    one = one_entity_raw()  # one name: no relabel patch to name
    assert "evaluation.nulls.kind: relabel" not in warning(validate_sheet(one), "time_shift_unreachable").fix


def _fill_time(d: dict):
    return next(q for q in validate_sheet(d).questions if q.id == "fill_time")


def test_fill_time_default_follows_the_calendars_close():
    q = _fill_time(sheet_dict(schedule={"weekly": "tue", "calendar": "XLON"}))
    assert q.default == {"schedule.time": "close", "execution.availability.cutoff_local": "close"}
    assert "16:30 London" in q.default_consequence and "next session's close" in q.default_consequence
    values = [o.value for o in q.options]
    assert values[0] == q.default
    assert values[1] == {**q.default, "schedule.close_margin": 15} and "16:45" in q.options[1].consequence
    assert values[2] == {"schedule.time": "15:30", "execution.availability.cutoff_local": "close"}
    assert "that day's close" in q.options[2].consequence
    ny = _fill_time(sheet_dict(schedule={"weekly": "tue"}))
    assert "16:00 New York" in ny.default_consequence and ny.options[2].value["schedule.time"] == "15:00"
    tokyo = _fill_time(sheet_dict(schedule={"weekly": "tue", "calendar": "XTKS"}))
    assert "15:00 Tokyo" in tokyo.default_consequence  # early closes on 24 or 31 December never set the close


@pytest.mark.parametrize(
    "model", [{"name": "no_such_model", "version": "1"}, {"name": "momentum", "version": "9"}]
)
def test_model_not_installed_says_the_hash_is_provisional(model):
    v = validate_sheet(sheet_dict(signal={"model": {**model, "params": {}}}))
    assert "hash provisional: model" in v.errors[0].message and "not installed" in v.errors[0].message


def _stamped(stamp, start=date(2019, 11, 25), end=date(2019, 12, 31)) -> World:
    cal = TradingCalendar("XNYS")
    w = World(("A", "B"), start, end)
    for d in cal.sessions_in_range(start, end):
        for e in w.entities:
            k = stamp(d)
            w.price(e, d, 100.0, known=k, observed=min(k, cal.close_utc(d)))
    return w


def test_decisions_that_do_not_see_their_own_close_warn():
    from datetime import UTC, datetime, time

    from quant_lab.backtest.validate import OWN_CLOSE_UNSEEN_MIN

    # fixed 21:00 UTC stamps: on time at the 16:00 EST close, 8 hours late on the 13:00 early closes
    w = _stamped(lambda d: datetime.combine(d, time(21, 0), UTC))
    v = validate_sheet(world_sheet(w, schedule={"daily": True}), catalog=w.catalog())
    p = at(v.warnings, "decisions_without_own_close")[0]
    assert OWN_CLOSE_UNSEEN_MIN == 1 and p.path == "schedule.close_margin"
    assert p.message.startswith("2 of 25 decisions do not see their own session's close (known a median of 180 "
                                "minutes later)") and "close_margin" in p.fix  # fmt: skip
    on_time = _stamped(lambda d: TradingCalendar("XNYS").close_utc(d))
    v = validate_sheet(world_sheet(on_time, schedule={"daily": True}), catalog=on_time.catalog())
    assert "decisions_without_own_close" not in codes(v.warnings)
    v = validate_sheet(world_sheet(w, schedule={"daily": True, "time": "16:00"}), catalog=w.catalog())
    assert "decisions_without_own_close" not in codes(v.warnings)  # an explicit time decides before the close


def test_fill_time_on_24_7_is_the_end_of_the_session_day():
    q = _fill_time(sheet_dict(schedule={"weekly": "tue", "calendar": "24/7"}))
    assert "the end of the session day (00:00 UTC)" in q.default_consequence


def test_fill_time_earlier_option_says_when_it_misses_the_close():
    # XNYS 2020 has two 13:00 early closes (27 November, 24 December): 15:00 is after them
    q = _fill_time(sheet_dict(schedule={"weekly": "tue"}))
    c = q.options[2].consequence
    assert "fill at that day's close" in c and "2 sessions" in c and "next session's close" in c
    tokyo = _fill_time(sheet_dict(schedule={"weekly": "tue", "calendar": "XTKS"}))
    assert "next session" not in tokyo.options[2].consequence  # no early close in 2020 before 14:00
    # BVMF closes at 17:00 or 18:00 across the year: an hour before its regular close is not always before
    period = {"start": "2019-10-01", "end": "2020-12-31", "as_of": "2021-01-31T00:00:00Z"}
    bvmf = _fill_time(sheet_dict(schedule={"weekly": "tue", "calendar": "BVMF"}, period=period))
    assert bvmf.options[2].value["schedule.time"] == "17:00"  # 286 closes at 18:00, 24 at 17:00
    assert (
        "24 sessions" in bvmf.options[2].consequence and "next session's close" in bvmf.options[2].consequence
    )


def test_calendar_places():
    from quant_lab.backtest.schedule import calendar_place

    assert [calendar_place(c) for c in ("XETR", "XNYS", "XLON", "XNZE", "24/7")] == [
        "Frankfurt", "New York", "London", "Wellington", "UTC"]  # fmt: skip


def test_validate_reports_dated_after_known_and_action_collisions():
    """One refusal per series: a close dated after it was known, and two dividends landing on one session."""
    w = priced(World(("A", "B")), ("A", "B"), date(2024, 1, 2), date(2024, 12, 31))
    w.price("A", date(2024, 12, 2), 100.0, known=close_at(date(2024, 2, 12)))
    w.dividend("B", date(2024, 3, 16), 0.5).dividend("B", date(2024, 3, 18), 0.4)
    kinds = {
        "stock": {
            "kind": "price",
            "source": "mkt",
            "currency": "USD",
            "close": "close",
            "dividends": "dividends",
        }
    }
    v = validate_sheet(world_sheet(w, instruments=kinds), catalog=w.catalog())
    got = {(p.path, p.code) for p in v.errors}
    assert {("instruments", "dated_after_known"), ("instruments", "action_session_collision")} <= got


def test_validate_refuses_a_dividend_moved_across_a_split():
    w = priced(World(("A", "B")), ("A", "B"), date(2024, 1, 2), date(2024, 12, 31))
    w.dividend("A", date(2024, 3, 16), 1.0).split("A", date(2024, 3, 18), 2.0)
    kinds = {"stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "dividends": "dividends",
                       "splits": "splits"}}  # fmt: skip
    v = validate_sheet(world_sheet(w, instruments=kinds), catalog=w.catalog())
    assert ("instruments", "dividend_crosses_split") in {(p.path, p.code) for p in v.errors}


# --- cash-rate warnings and the period's mean cash rate -----------------------------------------------------


def rate_world(*rates, as_of_rows=()) -> World:
    """Prices for A, B, C over 2024 and a cash rate: each ``(date, value)`` of ``rates`` known at its close;
    ``as_of_rows`` are rows known only after ``period.as_of``."""
    w = priced(World(("A", "B", "C")), ("A", "B", "C"), date(2024, 1, 2), date(2024, 12, 31))
    for d, v in rates:
        w.rate(d, v)
    for d, v in as_of_rows:
        w.rate(d, v, known=close_at(date(2031, 1, 2)))
    return w


def rate_sheet(w: World, units: str | None = None, max_age_days: int | None = None, **over) -> dict:
    rate = {"source": "mkt", "series_id": "rate", "entity": "cash"}
    if units is not None:
        rate["units"] = units
    if max_age_days is not None:
        rate["max_age_days"] = max_age_days
    return world_sheet(w, cash={"rate": rate}, **over)


def test_decimal_rate_above_one_warned():  # 1.5 declared decimal: 150 % a year
    w = rate_world((date(2024, 1, 2), 1.5))
    v = validate_sheet(rate_sheet(w, "decimal"), catalog=w.catalog())
    got = warning(v, "decimal_rate_above_one")
    assert got.path == "cash.rate" and "units: percent" in got.fix and "1.5" in got.message
    assert "cash_rate_high" in wcodes(v)  # 150 % a year is also above the high mark
    v = validate_sheet(rate_sheet(w, "percent"), catalog=w.catalog())  # 1.5 % a year: neither
    assert not {"decimal_rate_above_one", "cash_rate_high"} & wcodes(v)


def test_decimal_rate_reads_the_absolute_value():
    w = rate_world((date(2024, 1, 2), -1.2))
    assert "decimal_rate_above_one" in wcodes(validate_sheet(rate_sheet(w, "decimal"), catalog=w.catalog()))
    w = rate_world((date(2024, 1, 2), 1.0))  # exactly at the mark: not above
    assert "decimal_rate_above_one" not in wcodes(
        validate_sheet(rate_sheet(w, "decimal"), catalog=w.catalog())
    )


@pytest.mark.parametrize(
    ("rate", "units", "high"),
    [(0.25, "decimal", True), (20.0, "percent", True), (5.0, "percent", False), (0.05, "decimal", False),
     (15.0, "percent", False), (0.15, "decimal", False)],
)  # fmt: skip
def test_cash_rate_high_in_both_units(rate, units, high):
    w = rate_world((date(2024, 1, 2), rate))
    v = validate_sheet(rate_sheet(w, units), catalog=w.catalog())
    assert high == ("cash_rate_high" in wcodes(v))
    if high:
        got = warning(v, "cash_rate_high")
        assert got.path == "cash.rate" and "cash.rate.units" in got.fix


def test_cash_rate_high_reads_the_whole_series_known_at_as_of():
    # a 20 % print in 2019, long before the period, is warned; a print known only after as_of is not
    w = rate_world((date(2019, 6, 3), 20.0), (date(2024, 1, 2), 2.0))
    assert "cash_rate_high" in wcodes(validate_sheet(rate_sheet(w), catalog=w.catalog()))
    w = rate_world((date(2024, 1, 2), 2.0), as_of_rows=[(date(2024, 6, 3), 30.0)])
    assert "cash_rate_high" not in wcodes(validate_sheet(rate_sheet(w), catalog=w.catalog()))


def test_cash_rate_warnings_read_the_rate_entity_only():
    w = rate_world((date(2024, 1, 2), 2.0))
    w._add("rate", "other", date(2024, 1, 2), 40.0)  # another entity of the same series
    v = validate_sheet(rate_sheet(w), catalog=w.catalog())
    assert "cash_rate_high" not in wcodes(v) and "2.00 % a year" in v.checked["cash_rate"]


def test_mean_cash_rate_printed():
    w = rate_world((date(2024, 1, 2), 1.5))
    v = validate_sheet(rate_sheet(w), catalog=w.catalog())
    assert "cash earns 1.50 % a year on average over the period" in v.checked["cash_rate"]
    assert v.to_dict()["checked"]["cash_rate"] == v.checked["cash_rate"]
    w = rate_world((date(2024, 1, 2), 0.015))
    assert (
        "1.50 % a year" in validate_sheet(rate_sheet(w, "decimal"), catalog=w.catalog()).checked["cash_rate"]
    )


def engine_mean_pct(d: dict, w: World) -> float:
    """The run's own mean annual cash rate in percent: its cash returns over the calendar days it accrued."""
    from quant_lab.backtest import parse_sheet, run_backtest

    eq = run_backtest(parse_sheet(d), w.catalog()).equity
    days = (eq["session"].iloc[-1] - eq["session"].iloc[0]).days
    return 100.0 * float(eq["cash_return"].sum()) * 365.0 / days


def test_mean_cash_rate_weights_the_days_each_close_accrues():
    # 1 % from 2 January, 3 % from Monday 1 July 2024: the closes accrue 178 days at 1 % (2 January to Friday 28
    # June), then 186 at 3 % (the weekend before 1 July included); none at the first close
    w = rate_world((date(2024, 1, 2), 1.0), (date(2024, 7, 1), 3.0))
    d = rate_sheet(w)
    got = validate_sheet(d, catalog=w.catalog()).checked["cash_rate"]
    assert f"{(178 * 1.0 + 186 * 3.0) / 364:.2f} % a year" in got  # 2.02: not the 2.01 of calendar dates
    assert f"{engine_mean_pct(d, w):.2f} % a year" in got


def test_mean_cash_rate_reads_the_rate_known_at_each_close():
    # 3 % dated 1 July but published 1 October: the run earns 1 % until the 1 October close
    w = rate_world((date(2024, 1, 2), 1.0))
    w.rate(date(2024, 7, 1), 3.0, known=close_at(date(2024, 10, 1)))
    d = rate_sheet(w, max_age_days=400)  # one value held for nine months or more
    got = validate_sheet(d, catalog=w.catalog()).checked["cash_rate"]
    assert f"{(272 * 1.0 + 92 * 3.0) / 364:.2f} % a year" in got
    assert f"{engine_mean_pct(d, w):.2f} % a year" in got


def test_mean_cash_rate_without_an_entity_follows_the_run():
    # no cash.rate.entity: the run reads the first entity visible at each close ("aaa" from 2 September)
    w = rate_world((date(2024, 1, 2), 2.0))
    w._add("rate", "aaa", date(2024, 9, 2), 40.0)
    d = rate_sheet(w, max_age_days=400)  # one value held for nine months or more
    del d["cash"]["rate"]["entity"]
    v = validate_sheet(d, catalog=w.catalog())
    assert f"{engine_mean_pct(d, w):.2f} % a year" in v.checked["cash_rate"]
    assert "cash_rate_high" in wcodes(v)  # the whole series: any entity the run may read


def test_mean_cash_rate_starts_at_the_last_value_before_the_period():
    w = rate_world((date(2023, 6, 1), 4.0), (date(2024, 7, 1), 2.0))  # 4 % holds into the period
    got = validate_sheet(rate_sheet(w, max_age_days=400), catalog=w.catalog()).checked["cash_rate"]
    assert f"{(178 * 4.0 + 186 * 2.0) / 364:.2f} % a year" in got


def test_mean_cash_rate_says_the_days_without_a_rate():
    w = rate_world((date(2024, 7, 1), 2.0))  # nothing known before July: cash earns nothing then
    got = validate_sheet(rate_sheet(w), catalog=w.catalog()).checked["cash_rate"]
    assert "2.00 % a year" in got and "186 day(s)" in got and "178 day(s)" in got and "earns nothing" in got
    w = rate_world((date(2025, 3, 3), 2.0))  # after the period only
    got = validate_sheet(rate_sheet(w), catalog=w.catalog()).checked["cash_rate"]
    assert "no cash rate known over the period" in got


def test_mean_cash_rate_says_when_the_series_stopped():
    w = rate_world((date(2024, 1, 2), 2.0))
    d = rate_sheet(w)
    d["cash"]["rate"]["max_age_days"] = 30
    got = validate_sheet(d, catalog=w.catalog()).checked["cash_rate"]
    assert "2.00 % a year" in got and "30 day(s)" in got and "334 day(s)" in got
    assert "2024-01-02" in got and "max_age_days (30)" in got
    d["cash"]["rate"]["max_age_days"] = 1  # the only value is already too old at the first close that accrues
    w = rate_world((date(2023, 6, 1), 2.0))
    d = {**rate_sheet(w), "cash": d["cash"]}
    got = validate_sheet(d, catalog=w.catalog()).checked["cash_rate"]
    assert "no cash rate known over the period" in got and "2023-06-01" in got


def test_mean_cash_rate_on_a_nan_rate():
    w = rate_world((date(2024, 1, 2), float("nan")))
    v = validate_sheet(rate_sheet(w), catalog=w.catalog())
    assert "no cash rate known over the period" in v.checked["cash_rate"] and "cash_rate_high" not in wcodes(
        v
    )


def test_mean_cash_rate_on_a_rate_with_errors():
    w = rate_world((date(2024, 1, 2), 1.5))
    for key, value in (("series_id", "nope"), ("entity", "nope")):
        d = rate_sheet(w)
        d["cash"]["rate"][key] = value
        v = validate_sheet(d, catalog=w.catalog())
        assert v.checked_catalog and v.checked["cash_rate"].endswith("not read (cash.rate has errors)")


def test_validation_stays_hashable():
    w = rate_world((date(2024, 1, 2), 1.5))
    v = validate_sheet(rate_sheet(w), catalog=w.catalog())
    hash(dataclasses.replace(v, questions=()))  # a frozen record: checked is compared, not hashed
    assert v == validate_sheet(rate_sheet(w), catalog=w.catalog())


def test_mean_cash_rate_without_data_or_without_a_rate():
    w = rate_world((date(2024, 1, 2), 1.5))
    assert "not read" in validate_sheet(rate_sheet(w)).checked["cash_rate"]  # no catalog
    v = validate_sheet(world_sheet(w), catalog=w.catalog())
    assert "no cash rate declared" in v.checked["cash_rate"]
    raw = sheet_dict()
    del raw["question"]  # a sheet with errors still says it
    assert "not read" in validate_sheet(raw).checked["cash_rate"]


# --- the costs question: every traded class ------------------------------------------------------------------


STOCK = {"kind": "price", "source": "mkt", "currency": "USD", "close": "close"}
INDEX = {"kind": "index", "source": "mkt", "currency": "USD", "level": "level"}


def classes_sheet(classes: dict, universe: dict | None = None, **over) -> dict:
    return sheet_dict(
        instruments=copy.deepcopy(classes),
        universe=universe or {"static": {"entities": ["A", "B"]}},
        cash={"short_borrow_bp": 25},
        **over,
    )


def test_costs_question_open_while_a_traded_class_lacks_cost():
    d = classes_sheet(
        {"stock": {**STOCK, "cost_bp": 5, "entities": ["A"]}, "etf": {**STOCK, "close": "etf_close"}},
        {"static": {"entities": ["A", "SPY"]}},
    )
    q = question(validate_sheet(d), "costs")
    assert q.field == "instruments.etf.cost_bp"
    assert all(set(o.value) == {"instruments.etf.cost_bp"} for o in q.options)
    assert q.default == {"instruments.etf.cost_bp": None} and "(etf)" in q.question
    assert "stock" not in q.question and "etf" in q.why
    for o in q.options:  # every answer closes it
        assert "costs" not in qids(validate_sheet(patch(d, o.value)))


def test_benchmark_only_index_class_does_not_keep_it_open():
    d = classes_sheet(
        {"stock": {**STOCK, "cost_bp": 5}, "idx": {**INDEX, "entities": ["spx"]}},
        hypothesis={"quantity": "alpha", "direction": "greater", "benchmark": {"instrument": "idx", "entity": "spx"}},
    )  # fmt: skip
    assert "costs" not in qids(validate_sheet(d))


def test_unrestricted_index_class_counts_as_traded_without_catalog():
    d = classes_sheet(
        {"stock": {**STOCK, "cost_bp": 5}, "idx": INDEX},
        {"members": {"source": "mkt", "series_id": "members"}},
        evaluation={"benchmark": {"instrument": "idx", "entity": "spx"}},
    )
    q = question(validate_sheet(d), "costs")
    assert [*q.default] == ["instruments.idx.cost_bp"] and "entities" in q.why


def idx_world() -> World:
    """Members A and B priced; an index series holding spx only."""
    w = priced(World(("A", "B")), ("A", "B"), date(2024, 1, 2), date(2024, 12, 31))
    for e in ("A", "B"):
        w.member(e, date(2024, 1, 2))
    d = date(2024, 1, 2)
    while d <= date(2024, 12, 31):
        if d.weekday() < 5:
            w.level("spx", d, 1000.0)
        d += timedelta(days=7)
    return w


def idx_sheet(w: World, universe: dict | None = None) -> dict:
    stock = {**STOCK, "cost_bp": 5, "entities": ["A", "B"]}
    return world_sheet(
        w,
        instruments={"stock": stock, "idx": dict(INDEX)},
        universe=universe or {"members": {"source": "mkt", "series_id": "members"}},
        cash={"short_borrow_bp": 25},
        evaluation={"benchmark": {"instrument": "idx", "entity": "spx"}},
    )


def test_catalog_shows_the_class_unreachable():
    w = idx_world()
    d = idx_sheet(w)
    assert "costs" in qids(validate_sheet(d))  # without the data the class counts as traded
    v = validate_sheet(d, catalog=w.catalog())
    assert v.checked_catalog and "costs" not in qids(v)


def test_catalog_shows_the_class_reachable():
    w = idx_world()
    w.member("spx", date(2024, 1, 2))  # a member the index class prices: it can be traded
    q = question(validate_sheet(idx_sheet(w), catalog=w.catalog()), "costs")
    assert [*q.default] == ["instruments.idx.cost_bp"]
    d = idx_sheet(w, {"static": {"entities": ["A", "spx"]}})  # a static universe naming it, too
    assert "costs" in qids(validate_sheet(d, catalog=w.catalog()))


def test_explicit_zero_closes_it():
    d = classes_sheet(
        {"stock": {**STOCK, "cost_bp": 5}, "etf": {**STOCK, "close": "etf_close", "cost_bp": 0}}
    )
    assert "costs" not in qids(validate_sheet(d))


def test_short_book_borrow_half_unchanged():
    d = classes_sheet({"stock": {**STOCK, "cost_bp": 5}})
    del d["cash"]
    q = question(validate_sheet(d), "costs")
    assert q.field == "cash.short_borrow_bp" and all(
        set(o.value) == {"cash.short_borrow_bp"} for o in q.options
    )


def test_an_empty_members_table_keeps_the_classes_traded():
    w = idx_world()
    w.rows = [r for r in w.rows if r["series_id"] != "members"]
    w.member("A", date(2026, 1, 2))  # members only after the period: no reachable name
    d = idx_sheet(w)
    q = question(validate_sheet(d, catalog=w.catalog()), "costs")
    assert [*q.default] == ["instruments.idx.cost_bp"]


def test_no_reachable_class_keeps_every_class_traded():
    d = classes_sheet({"stock": {**STOCK, "entities": ["X"]}}, {"static": {"entities": ["A", "B"]}})
    assert [*question(validate_sheet(d), "costs").default] == ["instruments.stock.cost_bp"]


def test_a_class_the_data_lacks_counts_as_traded():
    w = idx_world()
    d = idx_sheet(w)
    d["instruments"]["idx"]["level"] = "no_level"  # unknown series: its reach cannot be read
    v = validate_sheet(d, catalog=w.catalog())
    assert "unknown_series" in codes(v.errors) and [*question(v, "costs").default] == [
        "instruments.idx.cost_bp"
    ]


def test_the_why_names_several_open_classes_in_the_plural():
    d = classes_sheet(
        {"stock": {**STOCK, "cost_bp": 5}, "etf": {**STOCK, "close": "e"}, "idx": INDEX},
        {"static": {"entities": ["A", "B"]}},
    )
    q = question(validate_sheet(d), "costs")
    assert "Classes etf, idx can be traded and declare no cost_bp" in q.why
    assert "Classes etf, idx list no entities" in q.why


# --- orders replaced before their session; fills waiting for publication -------------------------------------


def test_orders_cannot_fill_is_an_error_at_schedule_time():
    d = sheet_dict(schedule={"daily": True, "calendar": "XLON", "time": "16:00"},
                   execution={"availability": {"cutoff_local": "16:00"}})  # fmt: skip
    v = validate_sheet(d)
    (p,) = at(v.errors, "orders_cannot_fill")
    assert p.path == "schedule.time" and "16:30 London" in p.message
    ok = sheet_dict(schedule={"daily": True, "calendar": "XLON"})
    assert "orders_cannot_fill" not in codes(validate_sheet(ok).errors)
    weekly = sheet_dict(schedule={"weekly": "tue", "calendar": "XLON", "time": "16:00"},
                        execution={"availability": {"cutoff_local": "16:00"}})  # fmt: skip
    assert "orders_cannot_fill" not in codes(validate_sheet(weekly).errors)


def delayed_validation_world(share: float, minutes: int = 1) -> World:
    """XNYS 2024-01-02..2024-03-28, two names, every close known at the close except one in ``1 / share``
    (rounded), known ``minutes`` after it."""
    from quant_lab.pit.calendar import TradingCalendar

    cal = TradingCalendar("XNYS")
    days = cal.sessions_in_range(date(2024, 1, 2), date(2024, 3, 28))
    w = World(("A", "B"), days[0], days[-1])
    every = round(1 / share)
    for i, d in enumerate(days):
        for e in ("A", "B"):
            k = cal.close_utc(d) + timedelta(minutes=minutes if i % every == 0 else 0)
            w.price(e, d, 100.0 + i, known=k, observed=cal.close_utc(d))
    return w


@pytest.mark.parametrize("share,warned", [(0.05, False), (0.2, True)])
def test_fills_wait_for_publication_on_a_share(share, warned):
    from quant_lab.backtest.validate import FILLS_WAIT_WARN_SHARE

    assert FILLS_WAIT_WARN_SHARE == 0.1
    w = delayed_validation_world(share)
    v = validate_sheet(world_sheet(w, schedule={"daily": True, "time": "16:00"}), catalog=w.catalog())
    got = at(v.warnings, "fills_wait_for_publication")
    assert bool(got) == warned
    if warned:
        assert "1 minute" in got[0].message and "% of" in got[0].message and got[0].path == "schedule.time"


def test_fills_wait_reads_the_next_decision_not_the_close():  # weekly: a minute late is before next Tuesday
    w = delayed_validation_world(0.5)
    v = validate_sheet(world_sheet(w, schedule={"weekly": "tue"}), catalog=w.catalog())
    assert "fills_wait_for_publication" not in codes(v.warnings)


def test_fills_wait_counts_first_prints_not_corrections():
    from quant_lab.pit.calendar import TradingCalendar

    w = delayed_validation_world(0.05)
    cal = TradingCalendar("XNYS")
    for d in cal.sessions_in_range(date(2024, 1, 2), date(2024, 3, 28)):  # every close corrected a day later
        w.price("A", d, 99.0, known=cal.close_utc(d) + timedelta(days=1), observed=cal.close_utc(d))
    v = validate_sheet(world_sheet(w, schedule={"daily": True}), catalog=w.catalog())
    assert "fills_wait_for_publication" not in codes(v.warnings)


def test_a_lagged_refusal_lands_on_lag_sessions():
    d = sheet_dict(schedule={"daily": True}, execution={"availability": {"lag_sessions": 1}})
    (p,) = at(validate_sheet(d).errors, "orders_cannot_fill")
    assert p.path == "execution.availability.lag_sessions"


@pytest.mark.parametrize("time_, fix", [("16:00", "set schedule.time to close and schedule.close_margin"),
                                        ("close", "set schedule.close_margin")])  # fmt: skip
def test_fills_wait_names_a_fix_the_sheet_accepts(time_, fix):
    w = delayed_validation_world(0.5)
    v = validate_sheet(world_sheet(w, schedule={"daily": True, "time": time_}), catalog=w.catalog())
    (p,) = at(v.warnings, "fills_wait_for_publication")
    assert p.fix.startswith(fix) and "about 1 minute)" in p.fix


def test_a_delay_beyond_the_margin_cap_is_not_offered_as_a_margin():
    w = delayed_validation_world(0.5, minutes=1500)  # a day late
    v = validate_sheet(world_sheet(w, schedule={"daily": True}), catalog=w.catalog())
    (p,) = at(v.warnings, "fills_wait_for_publication")
    assert "cannot cover" in p.fix and "carry_closed" in p.fix and "close_margin to" not in p.fix


def test_the_fills_wait_warning_is_dropped_beside_orders_cannot_fill():
    w = delayed_validation_world(0.5)
    v = validate_sheet(world_sheet(w, schedule={"daily": True}, execution={"availability": {"lag_sessions": 1}}),
                       catalog=w.catalog())  # fmt: skip
    assert "orders_cannot_fill" in codes(v.errors) and "fills_wait_for_publication" not in codes(v.warnings)


def test_an_own_close_delay_beyond_the_cap_says_the_margin_cannot_cover_it():
    from datetime import timedelta as td

    cal = TradingCalendar("XNYS")
    w = _stamped(lambda d: cal.close_utc(d) + td(hours=14))
    v = validate_sheet(world_sheet(w, schedule={"daily": True}), catalog=w.catalog())
    (p,) = at(v.warnings, "decisions_without_own_close")
    assert "cannot cover" in p.fix


@pytest.mark.parametrize(
    ("over", "code"),
    [({"execution": {"availability": {"lag_sessions": 1}}}, "orders_cannot_fill"),
     ({"period": {"start": "2020-01-02", "end": "2020-12-31", "as_of": "2020-06-01T00:00:00Z"}},
      "decision_after_as_of")],
)  # fmt: skip
def test_refusals_of_the_run_s_steps_carry_a_fix(over, code):
    d = sheet_dict(schedule={"daily": True}, **over)
    (p,) = at(validate_sheet(d).errors, code)
    assert p.fix


@pytest.mark.parametrize("code", ["not_a_session", "dated_after_known"])
def test_input_refusals_carry_a_fix(code):
    w = priced(World(("A", "B")), ("A", "B"), date(2024, 1, 2), date(2024, 12, 31))
    if code == "not_a_session":
        w.price("A", date(2024, 3, 2), 100.0)  # a Saturday
    else:
        w.price("B", date(2024, 12, 2), 100.0, known=close_at(date(2024, 2, 12)))
    (p,) = at(validate_sheet(world_sheet(w), catalog=w.catalog()).errors, code)
    assert p.fix


@pytest.mark.parametrize("schedule", [{"daily": True}, {"weekly": "tue"}])
def test_every_fix_of_fills_at_the_same_close_validates(schedule):
    d = sheet_dict(
        schedule={**schedule, "time": "10:00"}, execution={"availability": {"cutoff_local": "close"}}
    )
    (p,) = at(validate_sheet(d).warnings, "fills_at_the_same_close")
    fixed = sheet_dict(schedule={"weekly": "tue", "time": "10:00"} if "daily" in schedule else {**schedule,
                       "time": "10:00"}, execution={"availability": {"cutoff_local": "10:00"}})  # fmt: skip
    assert '"10:00"' in p.fix and "orders_cannot_fill" not in codes(validate_sheet(fixed).errors)
    if (
        "daily" in schedule
    ):  # the cutoff alone on a daily schedule is refused: the fix names deciding less often
        assert "decide less often" in p.fix
        alone = sheet_dict(schedule={**schedule, "time": "10:00"},
                           execution={"availability": {"cutoff_local": "10:00"}})  # fmt: skip
        assert "orders_cannot_fill" in codes(validate_sheet(alone).errors)


# --- what the data can conclude on --------------------------------------------------------------------------


def years_sheet(start: str, end: str, **over) -> dict:
    as_of = (date.fromisoformat(end) + timedelta(days=31)).isoformat() + "T00:00:00Z"
    return sheet_dict(period={"start": start, "end": end, "as_of": as_of}, **over)


def recorded_variants(path, d: dict, seeds) -> None:
    """One start entry per seed of ``d`` (each seed is another variant of its family)."""
    from quant_lab.backtest import SearchLedger

    led = SearchLedger(path)
    for seed in seeds:
        led.start(parse_sheet({**d, "seed": seed}), data_fingerprint="fp", model_code_version={})


def test_can_conclude_example_values(tmp_path):
    from quant_lab.backtest.conclusion import fill
    from quant_lab.backtest.metrics import PERIODS_PER_YEAR

    d = years_sheet("2005-01-03", "2018-12-31")
    recorded_variants(tmp_path / "led", d, range(100, 111))  # 11 other variants of the family
    cc = validate_sheet(d, ledger=tmp_path / "led").can_conclude
    sessions = len(TradingCalendar("XNYS").sessions_in_range(date(2005, 1, 3), date(2018, 12, 31)))
    assert cc.years == pytest.approx(sessions / PERIODS_PER_YEAR) and sessions != 14 * PERIODS_PER_YEAR
    assert cc.tries == 12 and cc.tries_source == "ledger" and cc.recorded is False
    from quant_lab.backtest.conclusion import bar_needed, sharpe_needed
    from quant_lab.stats.hac import ewc_nu

    nu = ewc_nu(sessions)
    assert cc.sharpe_needed == pytest.approx(sharpe_needed(cc.years, 12, "greater", nu=nu), rel=1e-12)
    assert cc.bar_needed == pytest.approx(bar_needed(cc.years, 12, "greater", nu=nu), rel=1e-12)
    assert cc.bar_needed < cc.sharpe_needed and cc.sharpe_needed == pytest.approx(0.92791, abs=0.02)
    assert cc.level == 0.05 and cc.corrected_level == pytest.approx(1 - 0.95 ** (1 / 12))
    out = cc.to_dict()
    assert set(out) == {"years", "tries", "tries_source", "recorded", "level", "corrected_level",
                        "sharpe_needed", "bar_needed", "text", "note"}  # fmt: skip
    for path in ("years", "tries", "sharpe_needed"):
        assert fill("{{ " + path + " | num }}", out) in cc.text
    assert (
        fill("{{ sharpe_needed | num }}", out) == "0.95"
    )  # the t on 3,523 sessions: a little above the normal 0.93
    assert "will have to clear a Sharpe ratio of about" in cc.text and "caught most of the time" in cc.text
    assert "first run" not in cc.text
    assert cc.note is not None and "pessimistic" not in cc.note
    assert validate_sheet(d, ledger=tmp_path / "led").to_dict()["can_conclude"] == out


def test_tries_from_ledger(tmp_path):
    d = years_sheet("2005-01-03", "2018-12-31")
    led = tmp_path / "led"
    recorded_variants(led, d, [7, 8, 9])  # this variant (seed 7) and two others
    recorded_variants(led, {**d, "id": "another-family"}, [1, 2, 3, 4])
    cc = validate_sheet(d, ledger=led).can_conclude
    assert cc.tries == 3 and cc.recorded is True  # already recorded: no +1; the other family is ignored
    cc = validate_sheet({**d, "seed": 10}, ledger=led).can_conclude
    assert cc.tries == 4 and cc.recorded is False
    none = validate_sheet(d).can_conclude
    assert none.tries == 1 and none.tries_source == "no_ledger" and none.recorded is False
    assert none.note == "no ledger read: counted as one try"
    off = validate_sheet(d, ledger=False).can_conclude
    assert off.tries == 1 and off.tries_source == "no_ledger" and off.note == none.note
    missing = validate_sheet(d, ledger=tmp_path / "nowhere").can_conclude
    assert missing.tries == 1 and missing.tries_source == "ledger" and missing.note is None
    assert not (tmp_path / "nowhere").exists()  # reading creates nothing


def test_hard_to_conclude(tmp_path):
    from quant_lab.backtest.validate import CAN_CONCLUDE_WARN_SHARPE

    d = years_sheet("2015-01-02", "2019-12-31")
    recorded_variants(tmp_path / "led", d, range(100, 119))  # 19 others: 20 tries
    v = validate_sheet(d, ledger=tmp_path / "led")
    assert v.can_conclude.tries == 20 and v.can_conclude.sharpe_needed == pytest.approx(1.70, abs=0.01)
    assert v.can_conclude.sharpe_needed > CAN_CONCLUDE_WARN_SHARPE == 1.0
    (w,) = at(v.warnings, "hard_to_conclude")
    assert w.path == "period.start" and "longer period" in w.fix and v.ok
    long = validate_sheet(years_sheet("1990-01-02", "2019-12-31"))
    assert long.can_conclude.sharpe_needed < 1.0 and not at(long.warnings, "hard_to_conclude")
    short = validate_sheet(years_sheet("2020-01-02", "2020-06-30"))
    assert short.can_conclude.years < 1.0 and math.isfinite(short.can_conclude.sharpe_needed)
    assert at(short.warnings, "hard_to_conclude") and "under a year" in short.can_conclude.text


def test_signal_link_can_conclude():
    d = years_sheet(
        "2005-01-03", "2018-12-31", hypothesis={"quantity": "signal_link", "direction": "greater"}
    )
    cc = validate_sheet(d).can_conclude
    assert cc.sharpe_needed is None and "rank correlation" in cc.text
    assert not at(validate_sheet(d).warnings, "hard_to_conclude")


def test_two_sided_needs_more():
    one = validate_sheet(years_sheet("2005-01-03", "2018-12-31")).can_conclude
    two = validate_sheet(years_sheet("2005-01-03", "2018-12-31", hypothesis={
        "quantity": "excess_return", "direction": "two_sided"})).can_conclude  # fmt: skip
    assert two.sharpe_needed > one.sharpe_needed


def test_bad_sheet_has_no_can_conclude():
    bad = sheet_dict(schedule={"weekly": "someday"})
    v = validate_sheet(bad)
    assert not v.ok and v.can_conclude is None and v.to_dict()["can_conclude"] is None
    unknown = sheet_dict(schedule={"weekly": "tue", "calendar": "NOPE"})
    v = validate_sheet(unknown)
    assert "unknown_calendar" in codes(v.errors) and v.can_conclude is None


def test_can_conclude_sentences_lint():
    from quant_lab.backtest.validate import CAN_CONCLUDE_TEXT
    from quant_lab.report.lint import lint_narrative

    for t in CAN_CONCLUDE_TEXT.values():
        assert lint_narrative(t, plain_section=True) == [], t


def test_can_conclude_reads_each_direction():
    hyp = {"quantity": "excess_return"}
    less = validate_sheet(years_sheet("2015-01-02", "2019-12-31", hypothesis={**hyp, "direction": "less"}))
    assert "below zero" in less.can_conclude.text and "above about" not in less.can_conclude.text
    (w,) = at(less.warnings, "hard_to_conclude")
    assert "below zero" in w.message
    two = validate_sheet(
        years_sheet("2015-01-02", "2019-12-31", hypothesis={**hyp, "direction": "two_sided"})
    )
    assert (
        "either way" in two.can_conclude.text
        and "either way" in at(two.warnings, "hard_to_conclude")[0].message
    )
    none = validate_sheet(years_sheet("2005-01-03", "2018-12-31", hypothesis=None))
    assert "once a hypothesis is declared" in none.can_conclude.text


def test_can_conclude_speaks_of_the_period_not_the_data():
    cc = validate_sheet(years_sheet("2005-01-03", "2018-12-31")).can_conclude
    assert cc.text.startswith("With a period of 14 years") and "of data" not in cc.text
    short = validate_sheet(years_sheet("2020-01-02", "2020-06-30")).can_conclude
    assert short.text.startswith("With a period under a year")


@pytest.mark.parametrize("content", [b"garbage\n", b"\xff\xfe\n", "dir"])
def test_an_unreadable_ledger_is_warned_and_never_crashes(tmp_path, content):
    led = tmp_path / "led"
    led.mkdir()
    if content == "dir":
        (led / "entries.jsonl").mkdir()
    else:
        (led / "entries.jsonl").write_bytes(content)
    v = validate_sheet(years_sheet("2005-01-03", "2018-12-31"), ledger=led)
    cc = v.can_conclude
    assert cc.tries == 1 and cc.tries_source == "ledger_unreadable"
    (w,) = at(v.warnings, "ledger_unreadable")
    assert w.path == "family" and "one try" in w.message


def test_a_score_formula_in_slots_is_warned_about():
    def codes(params, **portfolio):
        model = {"name": "rule", "version": "1", "params": params}
        v = validate_sheet(sheet_dict(signal={"model": model}, portfolio=portfolio))
        return {w.code: w for w in v.warnings}

    w = codes({"score": "rsi(14)"}, slots={})["score_in_slots"]
    assert w.path == "portfolio.slots" and "top_k" in w.fix
    assert "score_in_slots" not in codes({"score": "rsi(14)"}, rank={})
    assert "score_in_slots" not in codes({"long_when": "rsi(14) < 30"}, slots={})
