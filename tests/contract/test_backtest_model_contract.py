"""Public model contract suite on the built-ins, and what the suite itself refuses."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pytest
from pydantic import BaseModel

from backtest_world import World, close_at
from quant_lab.backtest.instruments import InstrumentBook
from quant_lab.backtest.models import InputServices, ModelInfo, Prediction, build_model, make_context, model
from quant_lab.backtest.models import base as base_mod
from quant_lab.backtest.models.contract import check_model
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView

DAYS = TradingCalendar("XNYS").sessions_in_range(date(2023, 1, 3), date(2023, 12, 29))
GAPS = {30, 31, 32, 61, 100}  # sessions with no print (the split and a dividend fall in gaps)


def world() -> World:
    w = World(("A", "B"))
    rng = np.random.default_rng(3)
    a, b = 100.0, 50.0
    for i, d in enumerate(DAYS[:130]):
        a *= float(np.exp(rng.normal(0, 0.01)))
        b *= float(np.exp(rng.normal(0, 0.01)))
        if i == 61:
            a /= 2.0  # 2:1 split on a session with no print
        if i not in GAPS:
            w.price("A", d, a).price("B", d, b)
    w.split("A", DAYS[61], 2.0, known=close_at(DAYS[40]))
    w.dividend("B", DAYS[31], 0.4, known=close_at(DAYS[20])).dividend(
        "A", DAYS[90], 0.3, known=close_at(DAYS[70])
    )
    return w


INSTANTS = [close_at(DAYS[i]) for i in (61, 62, 90, 101, 129)]
PARAMS = {
    "constant": {},
    "momentum": {"lookback": 20, "skip": 5},
    "moving_average": {"fast": 5, "slow": 20},
}
RULES = {
    "position": {"define": {"mid": "average(close, 5)"}, "long_when": "close < mid", "short_when": "close > mid",
                 "exit_when": "crosses_above(close, mid)", "hold": "until_opposite", "hold_max": 40},
    "today": {"long_when": "close > average(close, 3)"},
    "score": {"score": "change(close, 5) / volatility(5)"},
}  # fmt: skip


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setattr(base_mod, "_REGISTRY", {k: dict(v) for k, v in base_mod._REGISTRY.items()})


def _run(name, params=None, *, w=None, instants=INSTANTS, **kw):
    w = w or world()
    book = InstrumentBook.from_sheet(w.sheet())
    check_model(name, "1", params or {}, w.catalog(), book, instants=instants, universe=("A", "B"),
                rng=np.random.default_rng(0), **kw)  # fmt: skip
    return w, book


@pytest.mark.parametrize("name", sorted(PARAMS))
def test_builtin_contract(name):
    w, book = _run(name, PARAMS[name])
    m = build_model(name, "1", PARAMS[name])
    for t in INSTANTS:
        view = PointInTimeView(w.catalog(), t)
        scores = m.predict(make_context(view, t, ("A", "B"), book, np.random.default_rng(0))).scores
        assert all(math.isfinite(v) for v in scores.values()), (name, t, scores)


@pytest.mark.parametrize("form", sorted(RULES))
def test_rule_contract(form):
    """The world has gaps, and the rule is blind on them (NaN), so its scores are not all finite."""
    _run("rule", RULES[form])


def test_no_instants_refused():
    with pytest.raises(QuantLabError, match="bad_contract_check"):
        _run("constant", instants=[])


def test_a_model_that_is_nan_at_every_instant_is_refused():
    with pytest.raises(QuantLabError, match="vacuous_prediction"):
        _run("momentum", {"lookback": 252, "skip": 21})


def _register(name: str, predict):
    class P(BaseModel):
        pass

    cls = type(name.title(), (), {
        "info": ModelInfo(name, "1", P, 0, 0, ("prices",)),
        "__init__": lambda self, params: setattr(self, "params", params),
        "fit": lambda self, ctx, labels: "",
        "predict": predict,
    })  # fmt: skip
    model(cls)


def test_leak_outside_the_scores_is_caught(registry):
    def predict(self, ctx):
        rows = len(ctx.view._catalog.get("mkt").series("close").df)  # reads around the view
        return Prediction(dict.fromkeys(ctx.universe, 1.0), meta={"rows": rows})

    _register("leaky_meta", predict)
    with pytest.raises(AssertionError, match="not truncation-invariant"):
        _run("leaky_meta")


def test_each_variant_gets_a_fresh_model_and_fresh_inputs(registry):
    def predict(self, ctx):
        self.calls = getattr(self, "calls", 0) + 1  # per-instance state: fine on a fresh model
        ctx.inputs.cache.setdefault("n", 0)
        ctx.inputs.cache["n"] += 1
        return Prediction(dict.fromkeys(ctx.universe, float(self.calls + 10 * ctx.inputs.cache["n"])))

    _register("stateful", predict)
    made = []

    def factory():
        made.append(1)
        return InputServices(cache={})

    _run("stateful", inputs=factory)
    assert len(made) >= 3 * len(INSTANTS)


def test_predicts_on_random_prices(registry):
    seen: list[float] = []

    def predict(self, ctx):
        p = ctx.view.panel("mkt", "close")
        seen.extend(p.stack().tolist())
        return Prediction(dict.fromkeys(ctx.universe, 1.0))

    _register("probe", predict)
    w, _ = _run("probe")
    real = {r["value"] for r in w.rows if r["series_id"] == "close"}
    assert any(v not in real for v in seen)


def test_check_model_guesses_the_class_of_unassigned_names_and_refuses_ambiguity():
    w = world()
    price = {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "dividends": "dividends",
             "splits": "splits"}  # fmt: skip
    split = {"a": {**price, "entities": ["A"]}, "b": {**price, "entities": ["B"]}}
    book = InstrumentBook.from_sheet(w.sheet(kinds=split))
    check_model("momentum", "1", PARAMS["momentum"], w.catalog(), book, instants=INSTANTS, universe=("A", "B"),
                rng=np.random.default_rng(0))  # fmt: skip
    assert book.class_of("A") is None  # nothing assigned: every class came from the guess
    both = InstrumentBook.from_sheet(w.sheet(kinds={"a": price, "b": dict(price)}))
    with pytest.raises(QuantLabError, match="ambiguous_class"):
        check_model("momentum", "1", PARAMS["momentum"], w.catalog(), both, instants=INSTANTS,
                    universe=("A", "B"), rng=np.random.default_rng(0))  # fmt: skip


def test_check_model_on_two_unrestricted_classes_on_different_series():
    w = World(("A", "B"))
    for d in DAYS[:60]:
        w.price("A", d, 100.0 + d.day % 5).level("B", d, 50.0 + d.day % 3)
    kinds = {"stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close"},
             "idx": {"kind": "index", "source": "mkt", "currency": "USD", "level": "level"}}  # fmt: skip
    book = InstrumentBook.from_sheet(w.sheet(kinds=kinds))
    check_model("momentum", "1", {"lookback": 5, "skip": 0}, w.catalog(), book, instants=[close_at(DAYS[40])],
                universe=("A", "B"), rng=np.random.default_rng(0))  # fmt: skip
