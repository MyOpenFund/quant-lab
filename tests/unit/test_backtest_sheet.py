"""The strategy sheet quant-lab/strategy/v1."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from backtest_world import sheet_dict
from quant_lab.backtest import (
    SheetError,
    booking_hash,
    build_sheet_catalog,
    canonical_sheet,
    parse_sheet,
    sheet_hash,
    variant_fields,
    variant_hash,
)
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
    ) == (25, 50, "close", "next", "next_close", "on", 3)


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


def test_evaluation_fields_enter_the_hash():  # the sheet hash covers every evaluation field
    assert sheet_hash(parse_sheet(with_nulls(draws=200))) != sheet_hash(parse_sheet(with_nulls(draws=400)))
    a = parse_sheet(sheet_dict(evaluation={"baselines": ["equal_weight"]}))
    assert sheet_hash(a) != sheet_hash(parse_sheet(sheet_dict()))


def test_booking_hash_ignores_evaluation_and_hypothesis():
    a = parse_sheet(with_nulls(draws=200))
    b = parse_sheet(sheet_dict(hypothesis=alpha_on("stock", "SPX"), evaluation={"predictive_se": "ewc"}))
    assert booking_hash(a) == booking_hash(b) == booking_hash(parse_sheet(sheet_dict()))


# --- the evaluation parameters and the variant hash ------------------------------------------------------


def with_eval(**ev) -> dict:
    return sheet_dict(evaluation=ev)


def with_ew(exposure) -> dict:
    return with_eval(equal_weight={"exposure": exposure})


def test_new_evaluation_defaults():
    ev = parse_sheet(sheet_dict()).evaluation
    assert (ev.on_bankrupt, ev.ruin_level) == ("stop", 0.0)
    assert ev.equal_weight.exposure == "target_mean" and ev.equal_weight.cash_below == 0.05
    assert (ev.equal_weight.realised, ev.equal_weight.target_gap) == ("equity_weighted", 0.05)
    assert (ev.net_leg.against, ev.net_leg.exposure_threshold) == ("equal_weight", 0.2)
    ts = ev.nulls.time_shift
    assert (ts.min_independent, ts.margin_sessions, ts.max_offsets) == (20, 20, 500)
    assert (ev.search.common_dates_session, ev.search.common_dates_decision) == (252, 60)


def test_equal_weight_exposure_number_bool_and_bound():
    from quant_lab.backtest.sheet import EW_EXPOSURE_MAX

    assert parse_sheet(with_ew(-0.5)).evaluation.equal_weight.exposure == -0.5
    assert parse_sheet(with_ew(2)).evaluation.equal_weight.exposure == 2.0
    assert parse_sheet(with_ew("declared")).evaluation.equal_weight.exposure == "declared"
    p = problem(raises_sheet(with_ew(True)), "float_type")
    assert p.path == "evaluation.equal_weight.exposure" and p.fix
    p = problem(raises_sheet(with_ew(EW_EXPOSURE_MAX + 0.5)), "exposure_out_of_range")
    assert p.path == "evaluation.equal_weight.exposure" and p.fix
    assert parse_sheet(with_ew(-EW_EXPOSURE_MAX)).evaluation.equal_weight.exposure == -EW_EXPOSURE_MAX
    assert problem(raises_sheet(with_ew("mean")), "literal_error").path == "evaluation.equal_weight.exposure"
    assert problem(raises_sheet(with_eval(equal_weight={"cash_below": -0.1})), "greater_than_equal")


def test_ruin_level_bounds():  # 1.0 would flag every path
    p = problem(raises_sheet(with_eval(ruin_level=1.0)), "less_than")
    assert p.path == "evaluation.ruin_level" and p.fix
    assert problem(raises_sheet(with_eval(ruin_level=-0.1)), "greater_than_equal")
    assert parse_sheet(with_eval(ruin_level=0.5)).evaluation.ruin_level == 0.5


def test_common_dates_floor():  # at a few common dates every correlation is about +-1
    from quant_lab.backtest.sheet import COMMON_DATES_FLOOR

    assert COMMON_DATES_FLOOR == 30
    for field in ("common_dates_session", "common_dates_decision"):
        p = problem(raises_sheet(with_eval(search={field: COMMON_DATES_FLOOR - 1})), "greater_than_equal")
        assert p.path == f"evaluation.search.{field}"
        assert (
            getattr(parse_sheet(with_eval(search={field: COMMON_DATES_FLOOR})).evaluation.search, field) == 30
        )


def test_max_offsets_at_least_min_independent():
    e = raises_sheet(with_eval(nulls={"time_shift": {"min_independent": 30, "max_offsets": 25}}))
    assert e.problems[0].path == "evaluation.nulls.time_shift"
    assert parse_sheet(with_eval(nulls={"time_shift": {"min_independent": 30, "max_offsets": 30}}))


@pytest.mark.parametrize(
    ("evaluation", "path"),
    [
        ({"nulls": {"time_shift": {"min_independent": True}}}, "evaluation.nulls.time_shift.min_independent"),
        ({"nulls": {"time_shift": {"margin_sessions": -1}}}, "evaluation.nulls.time_shift.margin_sessions"),
        ({"nulls": {"time_shift": {"max_offsets": 19}}}, "evaluation.nulls.time_shift.max_offsets"),
        ({"search": {"common_dates_session": 1}}, "evaluation.search.common_dates_session"),
        ({"search": {"common_dates_decision": True}}, "evaluation.search.common_dates_decision"),
        ({"net_leg": {"exposure_threshold": -0.1}}, "evaluation.net_leg.exposure_threshold"),
        ({"net_leg": {"against": "benchmark"}}, "evaluation.net_leg.against"),
        ({"on_bankrupt": "halt"}, "evaluation.on_bankrupt"),
    ],
)
def test_bad_new_evaluation_values_refused_with_path(evaluation, path):
    p = raises_sheet(with_eval(**evaluation)).problems[0]
    assert p.path == path and p.fix


def test_alpha_net_leg_needs_a_benchmark():
    p = problem(raises_sheet(with_eval(net_leg={"against": "alpha"})), "benchmark_missing")
    assert p.path == "evaluation.net_leg.against" and p.fix
    bench = {"instrument": "stock", "entity": "SPX"}
    assert parse_sheet(with_eval(net_leg={"against": "alpha"}, benchmark=bench))
    assert parse_sheet(
        sheet_dict(hypothesis=alpha_on("stock", "SPX"), evaluation={"net_leg": {"against": "alpha"}})
    )


@pytest.mark.parametrize(
    "patch",
    [
        {"nulls": {"draws": 200}},
        {"nulls": {"draws": 200, "random_text_draws": 40}},
        {"baselines": ["equal_weight"]},
        {"lookahead_cuts": 5},
        {"equal_weight": {"exposure": "declared"}},
        {"ruin_level": 0.9},
        {"metrics": ["sharpe_lo"]},
    ],
)
def test_evaluation_only_edits_keep_the_variant_hash(patch):
    a, b = parse_sheet(sheet_dict()), parse_sheet(with_eval(**patch))
    assert variant_hash(a) == variant_hash(b) and sheet_hash(a) != sheet_hash(b)


@pytest.mark.parametrize(
    "patch",
    [
        {"nulls": {"kind": "time_shift"}},
        {"nulls": {"random_text": "off"}},
        {"predictive_se": "ewc"},
        {"on_bankrupt": "continue"},
        {"net_leg": {"exposure_threshold": 0.3}},
        {"net_leg": {"against": "cash"}},
        {"search": {"common_dates_decision": 40}},
        {"search": {"common_dates_session": 300}},
        {"nulls": {"time_shift": {"min_independent": 10}}},
        {"nulls": {"time_shift": {"margin_sessions": 5}}},
        {"nulls": {"time_shift": {"max_offsets": 300}}},  # another subset of the shifts, another p
        {"lookahead_check": "off"},
        {"benchmark": {"instrument": "stock", "entity": "SPX"}},
        {"equal_weight": {"cash_below": 0.1}},  # the matched book of the net leg can be cash
        {"equal_weight": {"realised": "mean_of_ratios"}},  # the matched book's exposure
    ],
)
def test_edits_that_change_a_test_change_the_variant_hash(patch):
    assert variant_hash(parse_sheet(sheet_dict())) != variant_hash(parse_sheet(with_eval(**patch)))


@pytest.mark.parametrize(
    "over",
    [
        {"hypothesis": alpha_on("stock", "SPX")},
        {"hypothesis": {"quantity": "excess_return", "direction": "greater"}},
        {"model_params": {"lookback": 126}},
        {"seed": 8},
        {"portfolio": {"rank": {}}},
        {"portfolio": {"score": {}}},
        {"cash": {"short_borrow_bp": 30}},
        {"universe": {"static": {"entities": ["A", "B"]}}},
    ],
)
def test_strategy_edits_change_the_variant_hash(over):
    assert variant_hash(parse_sheet(sheet_dict())) != variant_hash(parse_sheet(sheet_dict(**over)))


def test_declared_empty_blocks_are_told_apart():  # rank: {} and score: {} carry no leaf of their own
    a = parse_sheet(sheet_dict(portfolio={"rank": {}}))
    b = parse_sheet(sheet_dict(portfolio={"score": {}}))
    assert variant_hash(a) != variant_hash(b)


def test_hypothesis_threshold_written_at_its_default_is_the_same_variant():
    h = {"quantity": "excess_return", "direction": "greater"}
    a = parse_sheet(sheet_dict(hypothesis=h))
    b = parse_sheet(sheet_dict(hypothesis={**h, "threshold": 0.0}))
    assert variant_hash(a) == variant_hash(b)  # the same sheet: the default is filled in either way
    c = parse_sheet(sheet_dict(hypothesis={**h, "threshold": 0.001}))
    assert variant_hash(a) != variant_hash(c)


def test_variant_hash_ignores_label_description_and_source_config():
    a = parse_sheet(sheet_dict())
    b = parse_sheet(sheet_dict(label="b", description="c", mkt_path="other.csv"))
    assert variant_hash(a) == variant_hash(b) and len(variant_hash(a)) == 64


def test_variant_hash_binds_its_revision(monkeypatch):
    from quant_lab.backtest import sheet as sheet_mod

    before = variant_hash(parse_sheet(sheet_dict()))
    monkeypatch.setattr(sheet_mod, "VARIANT_REVISION", sheet_mod.VARIANT_REVISION + 1)
    assert variant_hash(parse_sheet(sheet_dict())) != before


def _sheet_with_extra_field(default):
    """A sheet model whose evaluation block gains a defaulted field, as a later schema addition would."""
    from pydantic import Field

    from quant_lab.backtest.sheet import EvaluationSpec, StrategySheet

    class LaterEvaluation(EvaluationSpec):
        future_knob: int = Field(default=default, description="A later knob.")

    class LaterSheet(StrategySheet):
        evaluation: LaterEvaluation = Field(default_factory=LaterEvaluation, description="Evaluation.")

    return LaterSheet


def test_a_new_defaulted_field_keeps_variant_hashes():
    before = variant_hash(parse_sheet(sheet_dict()))
    later = _sheet_with_extra_field(7)
    s = later.model_validate(sheet_dict())
    assert sheet_hash(s) != sheet_hash(parse_sheet(sheet_dict()))
    assert variant_hash(s) == before
    assert variant_hash(later.model_validate(with_eval(future_knob=8))) != before


def test_declaring_a_default_value_is_not_a_new_variant():
    base = parse_sheet(sheet_dict())
    assert variant_hash(base) == variant_hash(parse_sheet(with_eval(on_bankrupt="stop")))
    assert variant_hash(base) == variant_hash(parse_sheet(sheet_dict(cash={"short_borrow_bp": 25})))
    assert variant_hash(base) == variant_hash(
        parse_sheet(with_eval(nulls={"time_shift": {"min_independent": 20}}))
    )


def test_booking_hash_ignores_the_new_fields():
    assert booking_hash(parse_sheet(sheet_dict())) == booking_hash(
        parse_sheet(with_eval(on_bankrupt="continue", ruin_level=0.5, search={"common_dates_decision": 40}))
    )


def _has_path(tree: dict, dotted: str) -> bool:
    cur = tree
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return False
        cur = cur[k]
    return True


def test_variant_hash_excluded_paths_exist():  # a renamed field cannot silently stay hashed
    from quant_lab.backtest.sheet import VARIANT_HASH_EXCLUDED

    c = canonical_sheet(parse_sheet(sheet_dict()))
    assert VARIANT_HASH_EXCLUDED and all(_has_path(c, p) for p in VARIANT_HASH_EXCLUDED)


def _later(block_cls, field_owner_cls, owner_field, sheet_field, default):
    """A sheet model where ``block_cls`` gains a defaulted field ``future_knob``, reached through
    ``field_owner_cls.owner_field`` and ``StrategySheet.sheet_field``."""
    from pydantic import Field

    from quant_lab.backtest.sheet import StrategySheet

    later_block = type("Later" + block_cls.__name__, (block_cls,), {
        "__annotations__": {"future_knob": int},
        "future_knob": Field(default=default, description="A later knob."),
    })  # fmt: skip
    if field_owner_cls is StrategySheet:
        return type("LaterSheet", (StrategySheet,), {
            "__annotations__": {sheet_field: later_block | None},
            sheet_field: Field(default=None, description="Later."),
        })  # fmt: skip
    later_owner = type("Later" + field_owner_cls.__name__, (field_owner_cls,), {
        "__annotations__": {owner_field: later_block | None},
        owner_field: Field(default=None, description="Later."),
    })  # fmt: skip
    return type("LaterSheet", (StrategySheet,), {
        "__annotations__": {sheet_field: later_owner},
        sheet_field: Field(description="Later."),
    })  # fmt: skip


def test_a_new_defaulted_field_in_the_hypothesis_keeps_variant_hashes():
    from quant_lab.backtest.sheet import HypothesisSpec, StrategySheet

    h = {"quantity": "excess_return", "direction": "greater"}
    before = variant_hash(parse_sheet(sheet_dict(hypothesis=h)))
    later = _later(HypothesisSpec, StrategySheet, None, "hypothesis", 7)
    assert variant_hash(later.model_validate(sheet_dict(hypothesis=h))) == before
    assert variant_hash(later.model_validate(sheet_dict(hypothesis={**h, "future_knob": 8}))) != before


def test_a_new_defaulted_field_in_a_portfolio_rule_keeps_variant_hashes():
    from quant_lab.backtest.sheet import PortfolioSpec, QuantileRule

    before = variant_hash(parse_sheet(sheet_dict()))
    later = _later(QuantileRule, PortfolioSpec, "quantile", "portfolio", 7)
    assert variant_hash(later.model_validate(sheet_dict())) == before
    rule = {"quantile": {"n": 3, "long": "top", "short": "bottom", "future_knob": 8}}
    assert variant_hash(later.model_validate(sheet_dict(portfolio=rule))) != before


def test_declared_all_default_block_is_not_an_absent_block():
    from quant_lab.backtest.sheet import variant_fields

    a = parse_sheet(sheet_dict(execution={"availability": {}}))
    assert variant_hash(a) == variant_hash(parse_sheet(sheet_dict()))  # a default block, written or not
    assert variant_fields(parse_sheet(sheet_dict(portfolio={"rank": {}})))["portfolio.rank"] == {}


def test_question_wording_is_not_a_new_variant():
    a, b = parse_sheet(sheet_dict()), parse_sheet(sheet_dict(question="Do the winners keep winning?"))
    assert sheet_hash(a) != sheet_hash(b) and variant_hash(a) == variant_hash(b)


def test_variant_fields_of_a_small_sheet():
    from quant_lab.backtest.sheet import variant_fields

    assert variant_fields(parse_sheet(sheet_dict())) == {
        "schema": "quant-lab/strategy/v1",
        "id": "momentum-test",
        "seed": 7,
        "period.start": "2020-01-02",
        "period.end": "2020-12-31",
        "period.as_of": "2021-01-31T00:00:00Z",
        "sources.mkt.kind": "files",
        "sources.mkt.name": "series",
        "instruments.stock.source": "mkt",
        "instruments.stock.currency": "USD",
        "instruments.stock.kind": "price",
        "instruments.stock.close": "close",
        "universe.static.entities": ["A", "B", "C"],
        "schedule.weekly": "tue",
        "signal.model.name": "momentum",
        "signal.model.version": "1",
        "portfolio.quantile.n": 3,
    }


# The variant hashes of the explain fixtures (variant revision 2): a refactor of the variant hash cannot move them
# silently.
VARIANT_HASHES = {
    "price": "428f2b62b5c0f096dc754ce037e09b1c9b1d84e18d08a94cc7c138fb2ebe49f8",  # the ten-year example
    "text": "84ff7e0fbab251cc002ec1c70f40f790dd6a8920f4c6ac3a66b58c211138d53b",
    "alpha": "dcfce3f37da3f9f4b8ed1c3bc5f1269b972af4eb2275ea271f8c3673963fa4b8",
    "less": "65b9863a933b0fbfa0ee1efaa444eaac42c9c120bca59c3bfc1d313bcf82585f",
    "one_entity": "d3b35bfe8e17774fb6bce9a56b2ca8865a07043a044b7e17212439bc26af6f3b",
    "active": "24ec181393c4e16556b8c38891c74ad19cf845d0b39945917cc26887984e88c9",
    "no_hypothesis": "b949f7e354c10ceb9818e986aa3e001ee0867c971d2696c3d63cbf7c2d8fee36",
}


@pytest.mark.parametrize("name", ["price", "text", "alpha", "less", "one_entity", "active", "no_hypothesis"])
def test_variant_hashes_are_pinned(name):
    from explain_sheets import example_sheet

    assert variant_hash(example_sheet(name)) == VARIANT_HASHES[name]


# --- bounds and bools of the new numbers -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("evaluation", "path", "code"),
    [
        ({"equal_weight": {"exposure": "100"}}, "evaluation.equal_weight.exposure", "literal_error"),
        ({"equal_weight": {"exposure": "0.5"}}, "evaluation.equal_weight.exposure", "literal_error"),
        ({"equal_weight": {"exposure": "nan"}}, "evaluation.equal_weight.exposure", "literal_error"),
        ({"equal_weight": {"exposure": float("nan")}}, "evaluation.equal_weight.exposure", "finite_number"),
        ({"equal_weight": {"exposure": float("inf")}}, "evaluation.equal_weight.exposure", "finite_number"),
        ({"equal_weight": {"exposure": None}}, "evaluation.equal_weight.exposure", "float_type"),
        ({"equal_weight": {"exposure": [1]}}, "evaluation.equal_weight.exposure", "float_type"),
        ({"equal_weight": {"cash_below": True}}, "evaluation.equal_weight.cash_below", "float_type"),
        ({"net_leg": {"exposure_threshold": True}}, "evaluation.net_leg.exposure_threshold", "float_type"),
        ({"ruin_level": True}, "evaluation.ruin_level", "float_type"),
        ({"ruin_level": False}, "evaluation.ruin_level", "float_type"),
        ({"equal_weight": {"cash_below": "0.5"}}, "evaluation.equal_weight.cash_below", "float_type"),
        ({"net_leg": {"exposure_threshold": "0.3"}}, "evaluation.net_leg.exposure_threshold", "float_type"),
        ({"ruin_level": "0.5"}, "evaluation.ruin_level", "float_type"),
    ],
)
def test_one_problem_per_bad_number_at_its_path(evaluation, path, code):
    e = raises_sheet(with_eval(**evaluation))
    assert [(p.path, p.code) for p in e.problems] == [(path, code)] and e.problems[0].fix


# --- the family -------------------------------------------------------------------------------------------


def test_family_is_stripped_and_never_empty():
    assert parse_sheet(sheet_dict(family="  mom ")).family == "mom"
    assert parse_sheet(sheet_dict(family="Mom")).family == "Mom"  # case-sensitive
    for bad in ("", "   "):
        assert problem(raises_sheet(sheet_dict(family=bad)), "string_too_short").path == "family"


def test_family_star_is_the_whole_ledger():
    from quant_lab.backtest.sheet import FAMILY_WHOLE_LEDGER

    assert FAMILY_WHOLE_LEDGER == "*"
    assert parse_sheet(sheet_dict(family="*")).family == "*"


def test_family_is_not_in_the_variant_hash():  # counts are scoped by family at read time
    a = parse_sheet(sheet_dict())
    for fam in ("momentum-test", "*", "other"):
        assert variant_hash(parse_sheet(sheet_dict(family=fam))) == variant_hash(a)
    assert variant_hash(parse_sheet(sheet_dict(id="other-id"))) != variant_hash(a)  # the id stays hashed


# --- the close, carried orders, prices stop, reuse, the ledger ratio; params hashed as validated ---------


def with_schedule(**sc) -> dict:
    return sheet_dict(schedule={"weekly": "tue", **sc})


def with_delisting(**dl) -> dict:
    return sheet_dict(universe={"static": {"entities": ["A", "B", "C"]}, "delisting": dl})


def with_model(name: str, params: dict) -> dict:
    return sheet_dict(signal={"model": {"name": name, "version": "1", "params": params}})


def test_close_carry_prices_stop_reuse_and_ratio_defaults():
    s = parse_sheet(sheet_dict())
    assert (s.schedule.time, s.schedule.close_margin, s.execution.availability.cutoff_local) == (
        "close",
        0,
        "close",
    )
    assert s.execution.unfilled == "carry_closed"
    assert (s.universe.delisting.prices_stop_share, s.universe.delisting.reuse_after_sessions) == (0.9, 60)
    assert s.evaluation.search.ledger_family_ratio == 5.0


def test_explicit_time_kept():
    s = parse_sheet(with_schedule(time="16:00"))
    assert s.schedule.time == "16:00"
    assert (
        parse_sheet(
            sheet_dict(execution={"availability": {"cutoff_local": "16:30"}})
        ).execution.availability.cutoff_local
        == "16:30"
    )


def test_close_margin_bounds_and_needs_close():
    assert parse_sheet(with_schedule(close_margin=15)).schedule.close_margin == 15
    assert (
        problem(raises_sheet(with_schedule(close_margin=-1)), "greater_than_equal").path
        == "schedule.close_margin"
    )
    assert (
        problem(raises_sheet(with_schedule(close_margin=721)), "less_than_equal").path
        == "schedule.close_margin"
    )
    p = problem(raises_sheet(with_schedule(time="16:00", close_margin=5)), "margin_without_close")
    assert p.path == "schedule.close_margin" and p.fix
    assert parse_sheet(with_schedule(time="16:00", close_margin=0)).schedule.close_margin == 0


def test_unfilled_values():
    assert parse_sheet(sheet_dict(execution={"unfilled": "cancel"})).execution.unfilled == "cancel"
    assert (
        problem(raises_sheet(sheet_dict(execution={"unfilled": "keep"})), "literal_error").path
        == "execution.unfilled"
    )


def test_prices_stop_share_bounds_and_off():
    assert parse_sheet(with_delisting(prices_stop_share=None)).universe.delisting.prices_stop_share is None
    assert parse_sheet(with_delisting(prices_stop_share=1.0)).universe.delisting.prices_stop_share == 1.0
    for bad, code in ((0.0, "greater_than"), (1.1, "less_than_equal")):
        p = problem(raises_sheet(with_delisting(prices_stop_share=bad)), code)
        assert p.path == "universe.delisting.prices_stop_share"


def test_reuse_must_exceed_stale():
    p = problem(
        raises_sheet(with_delisting(stale_sessions=60, reuse_after_sessions=60)), "reuse_not_after_stale"
    )
    assert p.path == "universe.delisting.reuse_after_sessions" and p.fix
    assert problem(raises_sheet(with_delisting(reuse_after_sessions=1)), "greater_than_equal")
    assert (
        parse_sheet(
            with_delisting(stale_sessions=21, reuse_after_sessions=23)
        ).universe.delisting.reuse_after_sessions
        == 23
    )


def test_ledger_family_ratio_leaves_the_variant_hash():
    a, b = parse_sheet(sheet_dict()), parse_sheet(with_eval(search={"ledger_family_ratio": 9}))
    assert variant_hash(a) == variant_hash(b) and sheet_hash(a) != sheet_hash(b)
    assert problem(raises_sheet(with_eval(search={"ledger_family_ratio": 0.5})), "greater_than_equal")


@pytest.mark.parametrize(
    "over",
    [
        {"execution": {"unfilled": "cancel"}},
        {"universe": {"static": {"entities": ["A", "B", "C"]}, "delisting": {"prices_stop_share": None}}},
        {"universe": {"static": {"entities": ["A", "B", "C"]}, "delisting": {"reuse_after_sessions": 90}}},
        {"schedule": {"weekly": "tue", "close_margin": 15}},
        {"schedule": {"weekly": "tue", "time": "16:00"}},
        {"execution": {"availability": {"cutoff_local": "16:00"}}},
    ],
)
def test_booking_fields_change_the_variant_and_booking_hashes(over):
    a, b = parse_sheet(sheet_dict()), parse_sheet(sheet_dict(**over))
    assert variant_hash(a) != variant_hash(b) and booking_hash(a) != booking_hash(b)


def test_default_params_written_or_not_hash_alike():
    a, b, c = (
        parse_sheet(with_model("momentum", p))
        for p in ({}, {"lookback": 252, "skip": 21}, {"lookback": 252.0, "skip": 21})
    )
    assert sheet_hash(a) == sheet_hash(b) == sheet_hash(c) and variant_hash(a) == variant_hash(
        b
    ) == variant_hash(c)
    assert canonical_sheet(a)["signal"]["model"]["params"] == {"lookback": 252, "skip": 21}


def test_declaring_a_default_param_keeps_both_hashes():
    a, b = parse_sheet(with_model("momentum", {"skip": 21})), parse_sheet(with_model("momentum", {}))
    assert variant_hash(a) == variant_hash(b) and sheet_hash(a) == sheet_hash(b)


def test_a_non_default_param_is_a_variant():
    from quant_lab.backtest.sheet import variant_fields

    a = parse_sheet(with_model("momentum", {"lookback": 126}))
    assert variant_hash(a) != variant_hash(parse_sheet(with_model("momentum", {})))
    assert variant_fields(a)["signal.model.params"] == {"lookback": 126, "skip": 21}
    assert "signal.model.params" not in variant_fields(parse_sheet(with_model("momentum", {"lookback": 252})))


def test_required_param_model():  # measure_score has required params: its default dump cannot be built
    base = {"measure": "novelty.terms", "text_source": "text", "doc_type": "news"}
    a = parse_sheet(with_model("measure_score", base))
    b = parse_sheet(with_model("measure_score", {**base, "measure_params": {}}))
    c = parse_sheet(with_model("measure_score", {**base, "measure": "novelty.tfidf"}))
    assert variant_hash(a) == variant_hash(b) != variant_hash(c)
    assert sheet_hash(a) == sheet_hash(b) != sheet_hash(c)


def test_bad_params_refused_before_hashing():
    for params in ({"lookback": 0}, {"lookback": 5, "skip": 5}, {"nope": 1}):
        s = parse_sheet(with_model("momentum", params))
        for f in (sheet_hash, variant_hash):
            with pytest.raises(QuantLabError, match=r"^\[bad_model_params\]"):
                f(s)
        assert booking_hash(s) == booking_hash(parse_sheet(sheet_dict()))  # the booking blocks hold no model


def test_unknown_model_or_version_hashes_params_as_written():
    assert canonical_sheet(parse_sheet(with_model("nope", {"x": 1})))["signal"]["model"]["params"] == {"x": 1}
    d = sheet_dict(signal={"model": {"name": "momentum", "version": "99", "params": {"skip": 3}}})
    assert canonical_sheet(parse_sheet(d))["signal"]["model"]["params"] == {"skip": 3}


def test_registered_model_never_reads_entry_points(monkeypatch):
    from quant_lab.backtest.models import base as base_mod

    monkeypatch.setattr(base_mod, "_plugins", lambda name=None: pytest.fail("entry points read"))
    s = parse_sheet(with_model("momentum", {}))
    sheet_hash(s), variant_hash(s), booking_hash(s)


def test_variant_revision_two():
    from quant_lab.backtest.sheet import VARIANT_REVISION

    assert VARIANT_REVISION == 2


def _plugin(tmp_path, monkeypatch, name: str, version: str, default: int = 3):
    mod = f"pl_{name}_{version.replace('.', '_')}"
    (tmp_path / f"{mod}.py").write_text(
        "from pydantic import BaseModel\n"
        "from quant_lab.backtest.models import ModelInfo\n"
        f"class P(BaseModel):\n    k: int = {default}\n"
        "class M:\n"
        f"    info = ModelInfo(name={name!r}, version={version!r}, params=P, lookback=0, horizon=0,"
        " inputs=('prices',))\n"
        "    def __init__(self, params):\n        self.params = params\n"
    )
    dist = tmp_path / f"{mod}-{version}.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {mod}\nVersion: {version}\n")
    (dist / "entry_points.txt").write_text(f"[quant_lab.models]\n{name} = {mod}:M\n")
    monkeypatch.syspath_prepend(str(tmp_path))


def test_a_plugin_version_of_a_registered_name_is_dumped(tmp_path, monkeypatch):
    from quant_lab.backtest.models.base import params_dump

    _plugin(tmp_path, monkeypatch, "momentum", "7")
    assert params_dump("momentum", "7", {}) == {"k": 3}
    assert params_dump("momentum", "1", {}) == {"lookback": 252, "skip": 21}


def test_hash_status_names_a_model_not_installed_and_refused_params():
    from quant_lab.backtest.sheet import sheet_hash_status

    h, note = sheet_hash_status(parse_sheet(with_model("momentum", {})))
    assert h == sheet_hash(parse_sheet(with_model("momentum", {}))) and note is None
    h, note = sheet_hash_status(parse_sheet(with_model("nope", {"x": 1})))
    assert h is not None and note == "hash provisional: model 'nope' version '1' not installed"
    h, note = sheet_hash_status(parse_sheet(with_model("momentum", {"lookback": 0})))
    assert h is None and note.startswith("[bad_model_params]")


def test_verified_sheet_hash_refuses_a_model_not_installed():
    from quant_lab.backtest.sheet import verified_sheet_hash

    s = parse_sheet(with_model("momentum", {}))
    assert verified_sheet_hash(s) == sheet_hash(s)
    with pytest.raises(
        QuantLabError,
        match=r"^\[model_not_installed\] model 'nope' version '1' not installed: "
        "cannot verify the sheet hash",
    ):
        verified_sheet_hash(parse_sheet(with_model("nope", {})))


@pytest.mark.parametrize("bad", ["99:99", "16h00", 960, "Close", "4pm"])
@pytest.mark.parametrize("where", ["schedule", "availability"])
def test_a_mistyped_time_is_one_problem(bad, where):
    d = (with_schedule(time=bad) if where == "schedule"
         else sheet_dict(execution={"availability": {"cutoff_local": bad}}))  # fmt: skip
    e = raises_sheet(d)
    path = "schedule.time" if where == "schedule" else "execution.availability.cutoff_local"
    assert [(p.path, p.code) for p in e.problems] == [(path, "time_or_close")]
    assert "use close or a quoted HH:MM" in e.problems[0].message and "quote" in e.problems[0].fix


# --- the useful gain ---------------------------------------------------------------------------------------


def test_useful_gain_default():
    assert parse_sheet(sheet_dict()).evaluation.useful_gain == 0.01


def test_useful_gain_negative_refused():
    e = raises_sheet(with_eval(useful_gain=-0.01))
    assert [(p.path, p.code) for p in e.problems] == [("evaluation.useful_gain", "greater_than_equal")]
    assert e.problems[0].fix


def _with_threshold(quantity: str, threshold: float, useful_gain: float) -> dict:
    h = {"quantity": quantity, "direction": "greater", "threshold": threshold}
    return sheet_dict(hypothesis=h, evaluation={"useful_gain": useful_gain})


def test_useful_gain_below_threshold():
    # a threshold of 0.0001 a session is 0.0252 a year (252 sessions)
    e = raises_sheet(_with_threshold("excess_return", 0.0001, 0.02))
    p = problem(e, "useful_gain_below_threshold")
    assert p.path == "evaluation.useful_gain" and p.fix and "0.0252" in p.message
    assert parse_sheet(_with_threshold("excess_return", 0.0001, 0.03)).evaluation.useful_gain == 0.03
    assert parse_sheet(_with_threshold("excess_return", -0.0001, 0.03)).evaluation.useful_gain == 0.03
    e = raises_sheet(_with_threshold("excess_return", -0.0001, 0.02))
    assert problem(e, "useful_gain_below_threshold")
    for ug in (0.0, 0.02, 5.0):
        assert parse_sheet(_with_threshold("signal_link", 0.05, ug)).evaluation.useful_gain == ug
    # at its default, written or not, the useful gain is never refused: a sheet written before the field, or a
    # run directory's sheet.yaml (every default written out), keeps loading
    h = {"quantity": "excess_return", "direction": "greater", "threshold": 0.001}
    assert parse_sheet(sheet_dict(hypothesis=h)).evaluation.useful_gain == 0.01
    assert parse_sheet(_with_threshold("excess_return", 0.001, 0.01)).evaluation.useful_gain == 0.01


def test_useful_gain_leaves_variant_hashes():
    from explain_sheets import SHEET_DICTS
    from quant_lab.backtest.search import inference_hash, rename_hash, seedless_hash
    from quant_lab.backtest.sheet import VARIANT_REVISION

    assert VARIANT_REVISION == 2
    for name, pinned in VARIANT_HASHES.items():
        s = parse_sheet(SHEET_DICTS[name]())
        d = SHEET_DICTS[name]()
        d.setdefault("evaluation", {})["useful_gain"] = (
            0.06  # above the less example's threshold, 0.0504 a year
        )
        t = parse_sheet(d)
        assert t.evaluation.useful_gain == 0.06
        assert variant_hash(t) == variant_hash(s) == pinned
        for f in (inference_hash, rename_hash, seedless_hash):
            assert f(t) == f(s), (name, f.__name__)
        assert sheet_hash(t) != sheet_hash(s)


def test_sheet_hash_changes_once():
    from explain_sheets import example_sheet, price_dict
    from quant_lab.backtest.sheet import earlier_sheet_hash

    s = example_sheet("price")
    earlier = earlier_sheet_hash(s, revision=2)
    assert earlier is not None and sheet_hash(s) != earlier
    for ug in (0.01, 0.02):
        d = price_dict()
        d.setdefault("evaluation", {})["useful_gain"] = ug
        assert earlier_sheet_hash(parse_sheet(d), revision=2) is None  # written, even at its default
        assert earlier_sheet_hash(parse_sheet(d), revision=1) is None


@pytest.mark.parametrize(
    "block, field, value", [("cash", "max_age_days", 220), ("portfolio", "vol_min_returns", 20)]
)
def test_the_rate_age_and_the_minimum_returns_entered_the_hash(block, field, value):
    """Revision 3 (before both fields) is recognised for a sheet that writes neither; both move the variant hash
    only away from their defaults."""
    from explain_sheets import example_sheet, price_dict
    from quant_lab.backtest.sheet import earlier_sheet_hash

    s = example_sheet("price")
    assert earlier_sheet_hash(s, revision=3) not in (None, sheet_hash(s), earlier_sheet_hash(s, revision=2))
    d = price_dict()
    (d["cash"]["rate"] if block == "cash" else d["portfolio"])[field] = value
    for r in (1, 2, 3):
        assert earlier_sheet_hash(parse_sheet(d), revision=r) is None  # written, even at its default
    assert (variant_hash(parse_sheet(d)) == variant_hash(s)) is (
        block == "cash"
    )  # 20 is written, not the default
    (d["cash"]["rate"] if block == "cash" else d["portfolio"])[field] = value + 1
    assert variant_hash(parse_sheet(d)) != variant_hash(s)


def test_earlier_sheet_hash_refuses_another_revision():
    from quant_lab.backtest.sheet import earlier_sheet_hash

    for r in (0, 4):
        with pytest.raises(QuantLabError, match=r"^\[bad_option\]"):
            earlier_sheet_hash(parse_sheet(sheet_dict()), revision=r)


def test_effective_useful_gain_raises_only_on_the_hypothesis_side():
    from quant_lab.backtest.sheet import effective_useful_gain

    def eff(direction, threshold):
        d = sheet_dict(
            hypothesis={"quantity": "excess_return", "direction": direction, "threshold": threshold}
        )
        return effective_useful_gain(parse_sheet(d))

    assert eff("greater", 2e-4) == pytest.approx(2e-4 * 252)
    assert eff("greater", -2e-4) == pytest.approx(0.01)  # non-inferiority: the threshold is below zero
    assert eff("less", -2e-4) == pytest.approx(2e-4 * 252)
    assert eff("less", 2e-4) == pytest.approx(0.01)
    assert eff("two_sided", -2e-4) == pytest.approx(2e-4 * 252)


# --- the slots rule and the brief ---------------------------------------------------------------------------

# sheet, booking and variant hashes of the example sheets before slots and brief existed (quant-lab a248abd)
EXAMPLE_HASHES = {
    "price_momentum/strategy.yaml": (
        "436183f71eaeaf2ca65091071d8c46aa6e54496237362df99b9a9e5881f27ca2",
        "ba7a478bb896d9ff44cc309f5bb214c235607107926a66597798f1769d25225f",
        "428f2b62b5c0f096dc754ce037e09b1c9b1d84e18d08a94cc7c138fb2ebe49f8",
    ),
    "price_momentum/strategy_costly.yaml": (
        "94b6fe4fd3fa6f504ba259525b0aef293dab42b20ad0de79f67c38c61e41a1b8",
        "f6ea86b8c24652e9307885f8df988420d4464eba0e31e9f533e1560374178369",
        "2251d90ffdc89b428084ba2f484d79d0b53111fd8b1e1d80e1d3c625054d65ec",
    ),
    "text_novelty/strategy.yaml": (
        "781bc6d63e76820e89ea6de18d4073b813d2e0fae76ba418ed8c1b96048ae101",
        "320b5bdbb21e748c9816f532ba87c5d0249dbce486e88c45214efd2e4df1313a",
        "84ff7e0fbab251cc002ec1c70f40f790dd6a8920f4c6ac3a66b58c211138d53b",
    ),
    "text_novelty/strategy_embedding.yaml": (
        "265a23210e3f8eb1c55a644cceb9a1e4f76c9367ebe9bae45eb8317e44a6f00a",
        "f54e15edbbdf000be7f7863bb4b1b34b8c9f7bf6588003b094900fbe09ecd1b8",
        "03a34f711002f4998f7576dc0c09714cb54ef8f0736f95b05ad7e4833de9b625",
    ),
}  # fmt: skip
BRIEF = {
    "reason": "Falls are overdone.",
    "asked_for": ["max_drawdown", "cagr"],
    "decided": {
        "period.start": "person",
        "instruments.stock.cost_bp": "default",
        "signal.model.params.lookback": "person",
        "signal.model.params.skip": "default",  # left out of the sheet: the model's own default
        "portfolio.quantile": "person",
        "cash.rate": "default",  # not declared
        "hypothesis": "default",
        "brief.asked_for": "person",
        "schema": "default",
    },
}


def three_hashes(sheet) -> tuple[str, str, str]:
    return sheet_hash(sheet), booking_hash(sheet), variant_hash(sheet)


@pytest.mark.parametrize("name", EXAMPLE_HASHES)
def test_the_example_sheets_keep_their_three_hashes(name):
    import yaml

    from explain_sheets import ROOT

    raw = yaml.safe_load((ROOT / "examples" / name).read_text(encoding="utf-8"))
    assert three_hashes(parse_sheet(raw)) == EXAMPLE_HASHES[name]
    raw["brief"] = {"reason": "Because."}
    raw["portfolio"]["slots"] = None
    assert three_hashes(parse_sheet(raw)) == EXAMPLE_HASHES[name]


def test_a_brief_is_in_no_hash_and_in_the_run_directory():
    from quant_lab.backtest.jobs import sheet_document

    plain, briefed = parse_sheet(sheet_dict()), parse_sheet(sheet_dict(brief=BRIEF))
    assert three_hashes(plain) == three_hashes(briefed)
    assert briefed.brief.asked_for == ("max_drawdown", "cagr")
    doc = sheet_document(briefed)
    assert doc["brief"] == BRIEF and "brief" not in sheet_document(plain)
    assert "slots" not in sheet_document(plain)["portfolio"]


def test_brief_defaults_and_metric_names():
    from typing import get_args

    from quant_lab.backtest.metrics import METRIC_KEYS
    from quant_lab.backtest.sheet import Metric

    b = parse_sheet(sheet_dict(brief={})).brief
    assert (b.reason, b.asked_for, b.decided) == (None, ("cagr", "volatility"), {})
    assert parse_sheet(sheet_dict()).brief is None
    assert set(get_args(Metric)) <= set(METRIC_KEYS)


@pytest.mark.parametrize(
    "path",
    ["portfolio.slot", "period.start.day", "instruments.bond", "signal.model.params.window", "cash.rate.source",
     "", "period.", ".period", "_strict", "signal.model.model_fields", "sources.mkt.config.path.x"],
)  # fmt: skip
def test_a_brief_names_fields_of_the_sheet(path):
    e = raises_sheet(sheet_dict(brief={"decided": {path: "person"}}))
    assert problem(e, "unknown_path").path == "brief.decided"


@pytest.mark.parametrize(
    "brief",
    [
        {"asked_for": ["profit"]},
        {"asked_for": []},
        {"reason": " "},
        {"decided": {"seed": "assistant"}},
        {"x": 1},
    ],
)
def test_bad_briefs_refused(brief):
    assert all(p.path.startswith("brief") for p in raises_sheet(sheet_dict(brief=brief)).problems)


def test_slots_is_a_variant_of_its_own():
    s = parse_sheet(sheet_dict(portfolio={"slots": {}}))
    assert s.portfolio.rule == "slots" and variant_fields(s)["portfolio.slots"] == {}
    same = parse_sheet(sheet_dict(portfolio={"slots": {}, "weighting": "equal", "net": None}))
    assert three_hashes(s) == three_hashes(same)
    assert variant_hash(s) != variant_hash(parse_sheet(sheet_dict(portfolio={"score": {}})))


@pytest.mark.parametrize(
    "extra",
    [{"weighting": "inverse_vol"}, {"weighting": "score"}, {"net": 0.0}, {"max_weight": 0.5}, {"vol_lookback": 20},
     {"vol_min_returns": 5}, {"rank": {}}],
)  # fmt: skip
def test_slots_refuse_what_they_do_not_read(extra):
    e = raises_sheet(sheet_dict(portfolio={"slots": {}, **extra}))
    assert next(iter(extra)) in str(e)


# --- the rule model and the portfolio that holds what it says -----------------------------------------------

BUY, SELL = {"long_when": "close > average(close, 5)"}, {"short_when": "close < average(close, 5)"}


def rule_sheet(params: dict, **portfolio) -> dict:
    return sheet_dict(
        signal={"model": {"name": "rule", "version": "1", "params": params}}, portfolio=portfolio
    )


@pytest.mark.parametrize(
    "portfolio",
    [
        {"rank": {}},
        {"rank": {}, "long_only": True},
        {"quantile": {"n": 2}},
        {"top_k": {"k": 1}},
        {"threshold": {"long_above": -0.5, "short_below": -0.7}},  # a score of 0 would be bought
        {"threshold": {"long_above": 1.0}},  # a buy would never pass
        {"threshold": {"short_below": -0.5}},  # nothing is ever bought
        {"threshold": {"long_above": 0.5, "short_below": 0.5}},  # a score of 0 would be sold
        {"threshold": {"long_above": 0.5, "short_below": -1.0}},
    ],
)
def test_a_position_rule_needs_a_portfolio_that_holds_it(portfolio):
    p = problem(raises_sheet(rule_sheet({**BUY, **SELL}, **portfolio)), "rule_not_held")
    assert p.path == "portfolio" and "slots" in p.fix and "score" in p.fix


@pytest.mark.parametrize(
    "portfolio",
    [
        {"slots": {}},
        {"score": {}},
        {"score": {}, "long_only": True},
        {"threshold": {"long_above": 0.0, "short_below": 0.0}},
        {"threshold": {"long_above": 0.5, "short_below": -0.5}},
        {"threshold": {"long_above": 0.5}},
        {"threshold": {"long_above": 0.5, "short_below": 0.5}, "long_only": True},
    ],
)
def test_portfolios_that_hold_a_position_rule(portfolio):
    from quant_lab.backtest.explain import rule_sentences
    from quant_lab.backtest.portfolio import has_short_leg

    s = parse_sheet(rule_sheet({**BUY, **SELL}, **portfolio))
    assert rule_sentences(s)[1].startswith("Sell short" if has_short_leg(s.portfolio) else "Go to cash")


def test_a_ranking_rule_takes_the_ranking_portfolios():
    for portfolio in ({"rank": {}}, {"quantile": {"n": 2}}, {"top_k": {"k": 1}}):
        parse_sheet(rule_sheet({"score": "change(close, 5)"}, **portfolio))


@pytest.mark.parametrize("portfolio", [{"slots": {}, "long_only": True}, {"score": {}, "long_only": True},
                                       {"threshold": {"long_above": 0.5}}])  # fmt: skip
def test_a_sheet_that_can_never_trade_is_refused(portfolio):
    p = problem(raises_sheet(rule_sheet(SELL, **portfolio)), "never_trades")
    assert "long_when" in p.fix
    parse_sheet(rule_sheet(SELL, slots={}))
    parse_sheet(rule_sheet(SELL, threshold={"short_below": -0.5}))


def test_brief_bounds_and_a_model_not_installed():
    from quant_lab.backtest import sheet as sheet_mod

    assert "BriefSpec" in sheet_mod.__all__
    e = raises_sheet(sheet_dict(brief={"asked_for": ["cagr", "cagr"]}))
    assert "cagr" in str(e) and e.problems[0].path.startswith("brief.asked_for")
    parse_sheet(sheet_dict(brief={"reason": "x" * 1000}))
    assert raises_sheet(sheet_dict(brief={"reason": "x" * 1001})).problems[0].path == "brief.reason"
    d = sheet_dict(brief={"decided": {"signal.model.params.window": "person"}},
                   signal={"model": {"name": "not_here", "version": "1", "params": {}}})  # fmt: skip
    assert parse_sheet(d).brief.decided


@pytest.mark.parametrize("rule", [{"score": {}}, {"threshold": {"long_above": 0.5, "short_below": -0.5}}])
@pytest.mark.parametrize("gross", [1.0, 2.0])
def test_a_net_that_empties_a_side_the_signal_uses_is_refused(rule, gross):
    for net, word in ((gross, "sell"), (-gross, "buy"), (gross + 0.5, "sell"), (-gross - 0.5, "buy")):
        p = problem(raises_sheet(rule_sheet({**BUY, **SELL}, **rule, gross=gross, net=net)), "rule_not_held")
        assert word in p.message and "net" in p.fix and "slots" in p.fix
    parse_sheet(rule_sheet({**BUY, **SELL}, **rule, gross=gross, net=0.5 * gross))
    # the side left empty is one the signal never uses
    parse_sheet(rule_sheet(BUY, **rule, gross=gross, net=gross))
    parse_sheet(rule_sheet(SELL, **rule, gross=gross, net=-gross))
    parse_sheet(rule_sheet({**BUY, **SELL}, **rule, gross=gross, net=gross, long_only=True))
