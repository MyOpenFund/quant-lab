"""The strategy sheet quant-lab/strategy/v1."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from backtest_world import sheet_dict
from quant_lab.backtest import SheetError, booking_hash, build_sheet_catalog, parse_sheet, sheet_hash
from quant_lab.errors import QuantLabError


def raises_sheet(d: dict) -> QuantLabError:
    with pytest.raises(QuantLabError) as info:
        parse_sheet(d)
    return info.value


def alpha_on(instrument: str, entity: str) -> dict:
    return {
        "quantity": "alpha",
        "direction": "greater",
        "benchmark": {"instrument": instrument, "entity": entity},
    }


LATER_FEATURES = [
    {"instruments": {"bond": {"kind": "yield", "source": "mkt", "currency": "USD", "yield": "y"}}},
    {"schedule": {"on_events": {"source": "ev", "type": "filing"}}},
    {"universe": {"documents": {"source": "docs", "doc_type": "10-K"}}},
    {"target": {"fwd_return": 5}},
    {"signal": {"model": {"name": "momentum", "version": "1", "params": {}}, "train_window": 252}},
    {"execution": {"fill": "next_open"}},
    {"portfolio": {"rank": {}, "vol_target": 0.1}},
    {"portfolio": {"rank": {}, "turnover_cap": 0.2}},
    {
        "instruments": {
            "us": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close"},
            "eu": {"kind": "price", "source": "mkt", "currency": "EUR", "close": "close_eu"},
        }
    },
]


def test_minimal_sheet_loads_frozen():
    s = parse_sheet(sheet_dict())
    with pytest.raises(ValidationError):
        s.id = "x"


def test_unknown_key_refused_with_path():
    e = raises_sheet(sheet_dict(portfolio={"quantile": {"n": 5, "nn": 1}}))
    assert (
        isinstance(e, SheetError) and e.code == "bad_sheet" and e.problems[0].path == "portfolio.quantile.nn"
    )
    assert e.problems[0].fix


def test_env_only_in_source_config(monkeypatch):
    monkeypatch.setenv("QL_DATA", "/d")
    s = parse_sheet(sheet_dict(label="${QL_DATA}", mkt_path="${QL_DATA}/p.csv"))
    assert s.label == "${QL_DATA}" and s.sources["mkt"].config["path"] == "/d/p.csv"
    monkeypatch.delenv("QL_DATA")
    assert raises_sheet(sheet_dict(mkt_path="${QL_DATA}")).code == "missing_env"


def test_hash_ignores_label_description_and_source_config():
    a = parse_sheet(sheet_dict())
    b = parse_sheet(sheet_dict(label="b", description="c", mkt_path="other.csv"))
    assert sheet_hash(a) == sheet_hash(b) and len(sheet_hash(a)) == 64


def test_hash_same_for_omitted_and_explicit_defaults():
    assert sheet_hash(parse_sheet(sheet_dict())) == sheet_hash(
        parse_sheet(sheet_dict(cash={"short_borrow_bp": 25}))
    )


def test_hash_changes_with_model_params():
    assert sheet_hash(parse_sheet(sheet_dict())) != sheet_hash(
        parse_sheet(sheet_dict(model_params={"lookback": 126}))
    )


def test_booking_hash_ignores_signal_and_portfolio():
    a = parse_sheet(sheet_dict())
    other = sheet_dict(
        signal={"model": {"name": "moving_average", "version": "1", "params": {}}}, portfolio={"rank": {}}
    )
    assert booking_hash(a) == booking_hash(parse_sheet(other))
    assert booking_hash(a) != booking_hash(parse_sheet(sheet_dict(universe={"static": {"entities": ["A"]}})))


@pytest.mark.parametrize("override", LATER_FEATURES)
def test_later_version_features_refused(override):
    p = raises_sheet(sheet_dict(**override)).problems[0]
    assert p.code == "not_yet_supported" and "later version" in p.fix


def test_spec_defaults():
    s = parse_sheet(sheet_dict())
    d = s.universe.delisting
    assert (d.stale_sessions, d.delisting_return.long, d.delisting_return.short) == (5, -0.30, 0.0)
    assert (
        s.cash.short_borrow_bp,
        s.cash.financing_spread_bp,
        s.schedule.time,
        s.schedule.roll,
        s.execution.fill,
        s.evaluation.lookahead_check,
        s.evaluation.lookahead_cuts,
    ) == (25, 50, "16:00", "next", "next_close", "on", 3)


def test_alpha_hypothesis_needs_a_declared_benchmark():
    assert raises_sheet(sheet_dict(hypothesis={"quantity": "alpha", "direction": "greater"})).problems[
        0
    ].path == ("hypothesis.benchmark")
    assert raises_sheet(sheet_dict(hypothesis=alpha_on("nope", "SPX"))).problems[0].path == (
        "hypothesis.benchmark.instrument"
    )
    assert parse_sheet(sheet_dict(hypothesis=alpha_on("stock", "SPX"))).hypothesis.benchmark.entity == "SPX"


def test_exactly_one_rule_and_schedule():
    assert raises_sheet(sheet_dict(portfolio={"rank": {}, "score": {}})).code == "bad_sheet"
    assert raises_sheet(sheet_dict(schedule={"daily": True, "weekly": "mon"})).code == "bad_sheet"
    assert raises_sheet(sheet_dict(universe={})).code == "bad_sheet"


def test_build_sheet_catalog_resolves_relative_paths(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "p.csv").write_text(
        "series_id,entity,valid_date,observed_at,known_at,known_at_kind,known_at_basis,value\n"
        "close,A,2020-01-02,2020-01-02T21:00:00Z,2020-01-02T21:00:00Z,published,test,10\n"
    )
    assert build_sheet_catalog(parse_sheet(sheet_dict(mkt_path="data/p.csv")), tmp_path).names() == ["mkt"]


# ---------------------------------------------------------------- error paths, YAML spellings, edge values


def test_paths_through_the_instruments_union_and_user_names():
    d = sheet_dict(instruments={"index": {"kind": "index", "source": "mkt", "currency": "USD"}})
    assert raises_sheet(d).problems[0].path == "instruments.index.level"
    e = raises_sheet(sheet_dict(signal={"model": {"name": "m", "version": "1"}, "refit": {"every": 0}}))
    assert e.problems[0].path == "signal.refit.every"


def test_natural_yaml_spellings(tmp_path):
    import yaml

    d = sheet_dict(evaluation={"lookahead_check": False}, signal={"model": {"name": "m", "version": 1}})
    s = parse_sheet(d)
    assert s.evaluation.lookahead_check == "off" and s.signal.model.version == "1"
    p = raises_sheet(sheet_dict(schedule={"weekly": "tue", "time": 960})).problems[0]
    assert p.path == "schedule.time" and "quote" in p.fix
    p = raises_sheet(
        sheet_dict(period={"start": "2020-01-02", "end": "2020-12-31", "as_of": "2021-01-31"})
    ).problems[0]
    assert p.path == "period.as_of" and "Z" in p.fix
    assert yaml  # the YAML forms map to these values


def test_hash_is_offset_independent():
    a = sheet_dict(period={"start": "2020-01-02", "end": "2020-12-31", "as_of": "2021-01-31T00:00:00Z"})
    b = sheet_dict(period={"start": "2020-01-02", "end": "2020-12-31", "as_of": "2021-01-31T01:00:00+01:00"})
    assert sheet_hash(parse_sheet(a)) == sheet_hash(parse_sheet(b))
    assert parse_sheet(b).period.as_of.utcoffset().total_seconds() == 0


def test_non_finite_numbers_and_bad_times_refused():
    assert raises_sheet(sheet_dict(portfolio={"rank": {}, "gross": float("inf")})).code == "bad_sheet"
    assert raises_sheet(sheet_dict(model_params={"x": float("nan")})).code == "bad_sheet"
    assert (
        raises_sheet(sheet_dict(schedule={"weekly": "tue", "time": "99:99"})).problems[0].path
        == "schedule.time"
    )


def test_every_source_reference_is_checked():
    e = raises_sheet(sheet_dict(cash={"rate": {"source": "nope", "series_id": "r"}}))
    assert e.problems[0].path == "cash.rate.source"
    e = raises_sheet(sheet_dict(universe={"members": {"source": "nope", "series_id": "m"}}))
    assert e.problems[0].path == "universe.members.source"
    hyp = {
        "quantity": "excess_return",
        "direction": "greater",
        "benchmark": {"instrument": "nope", "entity": "X"},
    }
    assert raises_sheet(sheet_dict(hypothesis=hyp)).problems[0].path == "hypothesis.benchmark.instrument"


# ---------------------------------------------------------------- hypothesis, nulls, baselines, benchmark


def codes(e: QuantLabError) -> set[str]:
    return {p.code for p in e.problems}


def problem(e: QuantLabError, code: str):
    return next(p for p in e.problems if p.code == code)


def with_nulls(**nulls) -> dict:
    return sheet_dict(evaluation={"nulls": nulls})


def test_metric_hypothesis_not_yet_supported():
    hyp = {"quantity": "metric", "direction": "less", "metric": "volatility"}
    p = raises_sheet(sheet_dict(hypothesis=hyp)).problems[0]
    assert p.code == "not_yet_supported" and p.path == "hypothesis.quantity" and "later version" in p.fix
    hyp = {"quantity": "excess_return", "direction": "greater", "metric": "volatility"}
    p = raises_sheet(sheet_dict(hypothesis=hyp)).problems[0]
    assert p.code == "not_yet_supported" and p.path == "hypothesis.metric"


def test_signal_link_with_benchmark_refused():
    hyp = {**alpha_on("stock", "SPX"), "quantity": "signal_link"}
    p = problem(raises_sheet(sheet_dict(hypothesis=hyp)), "benchmark_unused")
    assert p.path == "hypothesis.benchmark" and p.fix
    s = parse_sheet(sheet_dict(hypothesis={"quantity": "signal_link", "direction": "two_sided"}))
    assert s.hypothesis.benchmark is None


@pytest.mark.parametrize("quantity", ["alpha", "active_return"])
def test_benchmark_quantities_need_the_hypothesis_benchmark(quantity):
    hyp = {"quantity": quantity, "direction": "greater"}
    p = raises_sheet(sheet_dict(hypothesis=hyp)).problems[0]
    assert (p.path, p.code) == ("hypothesis.benchmark", "missing") and "benchmark:" in p.fix
    # a benchmark under evaluation does not stand in for the hypothesis's own
    d = sheet_dict(hypothesis=hyp, evaluation={"benchmark": {"instrument": "stock", "entity": "SPX"}})
    assert "missing" in codes(raises_sheet(d))


def test_baselines_and_nulls_parse():
    s = parse_sheet(
        sheet_dict(
            evaluation={
                "baselines": ["equal_weight", {"encoder_free": {"measure": "novelty.terms"}}],
                "nulls": {"draws": 200},
            }
        )
    )
    n = s.evaluation.nulls
    assert (n.draws, n.kind, n.random_text, n.random_text_draws) == (200, "auto", "auto", None)
    assert s.evaluation.baselines[0] == "equal_weight"
    assert s.evaluation.baselines[1].encoder_free.measure == "novelty.terms"
    assert s.evaluation.baselines[1].encoder_free.measure_params == {}
    assert s.evaluation.predictive_se == "ols" and s.evaluation.benchmark is None


def test_evaluation_defaults():
    e = parse_sheet(sheet_dict()).evaluation
    assert (e.baselines, e.nulls.draws, e.nulls.kind, e.nulls.random_text, e.predictive_se, e.benchmark) == (
        [],
        None,
        "auto",
        "auto",
        "ols",
        None,
    )


@pytest.mark.parametrize("key", ["draws", "random_text_draws"])
@pytest.mark.parametrize("value", [19, 1, 0, -5])
def test_null_draws_below_twenty_refused(key, value):
    nulls = {"draws": 200, key: value}
    p = raises_sheet(with_nulls(**nulls)).problems[0]
    assert (p.path, p.code) == (f"evaluation.nulls.{key}", "null_draws_too_few") and "20" in p.fix


def test_twenty_null_draws_accepted():
    assert parse_sheet(with_nulls(draws=20, random_text_draws=20)).evaluation.nulls.draws == 20


@pytest.mark.parametrize(
    ("nulls", "path", "code"),
    [
        ({"draws": "many"}, "evaluation.nulls.draws", "int_parsing"),
        ({"draws": 200.5}, "evaluation.nulls.draws", "int_from_float"),
        ({"draws": True}, "evaluation.nulls.draws", "int_type"),
        ({"draws": 200, "random_text_draws": True}, "evaluation.nulls.random_text_draws", "int_type"),
        ({"draws": False}, "evaluation.nulls.draws", "int_type"),
        ({"kind": "shuffle"}, "evaluation.nulls.kind", "literal_error"),
        ({"random_text": "on"}, "evaluation.nulls.random_text", "literal_error"),
        ({"random_text": True}, "evaluation.nulls.random_text", "literal_error"),
        ({"draws": 200, "seed": 3}, "evaluation.nulls.seed", "extra_forbidden"),
    ],
)
def test_bad_null_values_refused_with_path_and_fix(nulls, path, code):
    p = raises_sheet(with_nulls(**nulls)).problems[0]
    assert (p.path, p.code) == (path, code) and p.fix


def test_random_text_off_reads_the_yaml_bool():
    assert parse_sheet(with_nulls(draws=200, random_text=False)).evaluation.nulls.random_text == "off"


@pytest.mark.parametrize(
    "nulls", [{"draws": 200, "random_text": "off", "random_text_draws": 50}, {"random_text_draws": 50}]
)
def test_random_text_draws_that_cannot_run_refused(nulls):
    p = problem(raises_sheet(with_nulls(**nulls)), "random_text_draws_unused")
    assert p.path == "evaluation.nulls.random_text_draws" and p.fix


def test_random_text_draws_without_a_text_model_parse():
    # whether the model reads text is in its ModelInfo, not in the sheet: validate warns, parsing accepts
    s = parse_sheet(with_nulls(draws=200, random_text_draws=50))
    assert s.signal.model.name == "momentum" and s.evaluation.nulls.random_text_draws == 50


@pytest.mark.parametrize(
    ("baselines", "path", "code"),
    [
        (["equal"], "evaluation.baselines.0", "literal_error"),
        ([{"encoder_free": {}}], "evaluation.baselines.0.encoder_free.measure", "missing"),
        (
            [{"encoder_free": {"measure": ""}}],
            "evaluation.baselines.0.encoder_free.measure",
            "string_too_short",
        ),
        (
            [{"encoder_free": {"measure": "novelty.terms", "params": {}}}],
            "evaluation.baselines.0.encoder_free.params",
            "extra_forbidden",
        ),
        ([{"encoder_free": {"measure": "m"}, "x": 1}], "evaluation.baselines.0.x", "extra_forbidden"),
        (["equal_weight", "equal_weight"], "evaluation.baselines.1", "duplicate_baseline"),
        (
            [{"encoder_free": {"measure": "m", "measure_params": {"w": float("nan")}}}],
            "evaluation.baselines.0.encoder_free.measure_params",
            "finite_number",
        ),
    ],
)
def test_bad_baselines_refused_with_path_and_fix(baselines, path, code):
    e = raises_sheet(sheet_dict(evaluation={"baselines": baselines}))
    p = problem(e, code)
    assert p.path == path and p.fix


@pytest.mark.parametrize(
    ("evaluation", "path", "code"),
    [
        ({"predictive_se": "nw"}, "evaluation.predictive_se", "literal_error"),
        ({"benchmark": {"instrument": "stock"}}, "evaluation.benchmark.entity", "missing"),
        ({"benchmark": {"instrument": "nope", "entity": "SPX"}}, "evaluation.benchmark.instrument", "unknown_instrument"),
        ({"benchmark": {"instrument": "stock", "entity": "SPX", "lag": 1}}, "evaluation.benchmark.lag", "extra_forbidden"),
        ({"bootstrap": 1}, "evaluation.bootstrap", "extra_forbidden"),
    ],
)  # fmt: skip
def test_bad_evaluation_values_refused_with_path_and_fix(evaluation, path, code):
    p = problem(raises_sheet(sheet_dict(evaluation=evaluation)), code)
    assert p.path == path and p.fix


def test_evaluation_benchmark_for_runs_without_a_hypothesis():
    bench = {"instrument": "stock", "entity": "SPX"}
    s = parse_sheet(sheet_dict(evaluation={"benchmark": bench, "predictive_se": "ewc"}))
    assert s.evaluation.benchmark.entity == "SPX" and s.evaluation.predictive_se == "ewc"
    d = sheet_dict(
        hypothesis={"quantity": "excess_return", "direction": "greater"}, evaluation={"benchmark": bench}
    )
    p = problem(raises_sheet(d), "benchmark_misplaced")
    assert p.path == "evaluation.benchmark" and "hypothesis.benchmark" in p.fix


def test_evaluation_fields_enter_the_hash():  # an evaluation-only edit is a variant
    assert sheet_hash(parse_sheet(with_nulls(draws=200))) != sheet_hash(parse_sheet(with_nulls(draws=400)))
    a = parse_sheet(sheet_dict(evaluation={"baselines": ["equal_weight"]}))
    assert sheet_hash(a) != sheet_hash(parse_sheet(sheet_dict()))


def test_booking_hash_ignores_evaluation_and_hypothesis():
    a = parse_sheet(with_nulls(draws=200))
    b = parse_sheet(sheet_dict(hypothesis=alpha_on("stock", "SPX"), evaluation={"predictive_se": "ewc"}))
    assert booking_hash(a) == booking_hash(b) == booking_hash(parse_sheet(sheet_dict()))
