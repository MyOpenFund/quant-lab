"""Model protocol, registry, market reader and price built-ins."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from backtest_world import World, close_at
from quant_lab.backtest.instruments import InstrumentBook
from quant_lab.backtest.models import (
    InputServices,
    Prediction,
    build_model,
    list_models,
    make_context,
    model_code_version,
    validate_prediction,
)
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.pit.view import PointInTimeView

CAL = TradingCalendar("XNYS")
DAYS = CAL.sessions_in_range(date(2023, 1, 3), date(2023, 12, 29))


def ctx_for(world: World, at_session: date, universe=("A",)):
    sheet = world.sheet()
    book = InstrumentBook.from_sheet(sheet)
    t = close_at(at_session)
    view = PointInTimeView(world.catalog(), t)
    return make_context(view, t, universe, book, np.random.default_rng(0), InputServices())


def test_momentum_closed_form():  # TR 100 -> 121 over the lookback, skip 0
    w = World(("A",))
    for i, d in enumerate(DAYS[:11]):
        w.price("A", d, 100 + 2.1 * i)
    pred = build_model("momentum", "1", {"lookback": 10, "skip": 0}).predict(ctx_for(w, DAYS[10]))
    assert pred.scores["A"] == pytest.approx(0.21)


def test_split_is_not_momentum():  # raw halves at a 2:1 split, TR flat
    w = World(("A",))
    for i, d in enumerate(DAYS[:11]):
        w.price("A", d, 100 if i < 5 else 50)
    w.split("A", DAYS[5], 2.0)
    pred = build_model("momentum", "1", {"lookback": 10, "skip": 0}).predict(ctx_for(w, DAYS[10]))
    assert pred.scores["A"] == pytest.approx(0.0)


def test_moving_average_closed_form():  # TR linear 1..200; fast 2, slow 4 on the last values 197..200
    w = World(("A",))
    for i, d in enumerate(DAYS[:200]):
        w.price("A", d, float(i + 1))
    pred = build_model("moving_average", "1", {"fast": 2, "slow": 4}).predict(ctx_for(w, DAYS[199]))
    assert pred.scores["A"] == pytest.approx(199.5 / 198.5 - 1)


def test_constant_scores_every_member():
    w = World(("A", "B")).price("A", DAYS[0], 1).price("B", DAYS[0], 1)
    ctx = ctx_for(w, DAYS[1], ("A", "B"))
    assert build_model("constant", "1", {}).predict(ctx).scores == {e: 1.0 for e in ctx.universe}


def test_prediction_outside_universe_refused():
    with pytest.raises(QuantLabError, match="prediction_outside_universe"):
        validate_prediction(Prediction({"Z": 1.0}), ("A",))
    with pytest.raises(QuantLabError, match="bad_prediction"):
        validate_prediction(Prediction({"A": float("inf")}), ("A",))
    validate_prediction(Prediction({"A": float("nan")}), ("A",))


def test_version_is_pinned():
    with pytest.raises(QuantLabError, match=r"model_version_mismatch.*'1'"):
        build_model("momentum", "2", {})
    with pytest.raises(QuantLabError, match="unknown_model"):
        build_model("nope", "1", {})


def test_bad_params_refused():
    with pytest.raises(QuantLabError, match="bad_model_params"):
        build_model("momentum", "1", {"lookback": 5, "skip": 5})


def test_third_party_model_from_entry_point(tmp_path, monkeypatch):
    (tmp_path / "tp_model.py").write_text(
        "from pydantic import BaseModel\n"
        "from quant_lab.backtest.models import ModelInfo, Prediction\n"
        "class P(BaseModel):\n    pass\n"
        "class TP:\n"
        "    info = ModelInfo(name='tp', version='0.1', params=P, lookback=0, horizon=0, inputs=('prices',))\n"
        "    def __init__(self, params):\n        self.params = params\n"
        "    def fit(self, ctx, labels):\n        return ''\n"
        "    def predict(self, ctx):\n        return Prediction({e: 0.5 for e in ctx.universe})\n"
    )
    dist = tmp_path / "tp_model-0.1.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: tp-model\nVersion: 0.1\n")
    (dist / "entry_points.txt").write_text("[quant_lab.models]\ntp = tp_model:TP\n")
    (dist / "top_level.txt").write_text("tp_model\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    w = World(("A",)).price("A", DAYS[0], 1)
    m = build_model("tp", "0.1", {})
    assert m.predict(ctx_for(w, DAYS[1])).scores and model_code_version(m)["distribution"] == "tp-model"


def test_model_code_version_of_a_non_installed_model():
    from pydantic import BaseModel

    from quant_lab.backtest.models import ModelInfo

    class P(BaseModel):
        pass

    class LocalModel:
        info = ModelInfo(name="local", version="0", params=P, lookback=0, horizon=0, inputs=())

        def __init__(self, params):
            self.params = params

    v = model_code_version(LocalModel(P()))
    assert v["distribution"] is None and len(v["source_sha256"]) == 64


def test_info_lookback_follows_the_params():
    assert build_model("momentum", "1", {"lookback": 504, "skip": 21}).info.lookback == 504
    assert build_model("moving_average", "1", {"fast": 10, "slow": 120}).info.lookback == 120
    from quant_lab.backtest.models.builtin import Momentum

    assert Momentum.info.lookback == 252  # the class declaration keeps the defaults


def _plugin(
    tmp_path, monkeypatch, module: str, ep_name: str, info_name: str, version: str, *, body: str = ""
):
    """A third-party distribution exposing ``ep_name = module:TP`` in ``quant_lab.models``."""
    (tmp_path / f"{module}.py").write_text(
        body
        or (
            "from pydantic import BaseModel\n"
            "from quant_lab.backtest.models import ModelInfo, Prediction\n"
            "class P(BaseModel):\n    pass\n"
            "class TP:\n"
            f"    info = ModelInfo(name={info_name!r}, version={version!r}, params=P, lookback=0, horizon=0,"
            " inputs=())\n"
            "    def __init__(self, params):\n        self.params = params\n"
            "    def fit(self, ctx, labels):\n        return ''\n"
            "    def predict(self, ctx):\n        return Prediction({e: 0.5 for e in ctx.universe})\n"
        )
    )
    dist = tmp_path / f"{module}-0.1.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {module.replace('_', '-')}\nVersion: 0.1\n")
    (dist / "entry_points.txt").write_text(f"[quant_lab.models]\n{ep_name} = {module}:TP\n")
    (dist / "top_level.txt").write_text(f"{module}\n")
    monkeypatch.syspath_prepend(str(tmp_path))


def test_entry_point_colliding_with_a_builtin_is_refused(tmp_path, monkeypatch):
    _plugin(tmp_path, monkeypatch, "tp_collide", "momentum", "momentum", "1")
    with pytest.raises(QuantLabError, match=r"model_conflict.*momentum"):
        build_model("momentum", "1", {})
    with pytest.raises(QuantLabError, match="model_conflict"):
        list_models()


def test_entry_point_named_differently_from_its_info_is_refused(tmp_path, monkeypatch):
    _plugin(tmp_path, monkeypatch, "tp_misnamed", "alias", "real_name", "0.1")
    with pytest.raises(QuantLabError, match=r"bad_model_plugin.*'alias'.*'real_name'"):
        build_model("alias", "0.1", {})


def test_broken_plugin_is_refused(tmp_path, monkeypatch):
    _plugin(
        tmp_path, monkeypatch, "tp_broken", "broken", "broken", "0.1", body="raise ImportError('no numpy')\n"
    )
    with pytest.raises(QuantLabError, match=r"bad_model_plugin.*broken.*no numpy"):
        build_model("broken", "0.1", {})
    with pytest.raises(QuantLabError, match="bad_model_plugin"):
        list_models()


def test_second_registration_of_a_name_and_version_is_refused():
    from quant_lab.backtest.models import ModelInfo, model
    from quant_lab.backtest.models.builtin import ConstantParams

    class Again:
        info = ModelInfo("constant", "1", ConstantParams, 0, 0, ())

    with pytest.raises(QuantLabError, match=r"model_conflict.*'constant'.*'1'"):
        model(Again)
    assert build_model("constant", "1", {}).predict  # the built-in is untouched


def test_list_models_has_no_duplicates(tmp_path, monkeypatch):
    _plugin(tmp_path, monkeypatch, "tp_listed", "listed", "listed", "0.1")
    copy = tmp_path / "copy"
    copy.mkdir()
    (copy / "tp_listed-0.1.dist-info").mkdir()
    for f in ("METADATA", "entry_points.txt", "top_level.txt"):
        src = tmp_path / "tp_listed-0.1.dist-info" / f
        (copy / "tp_listed-0.1.dist-info" / f).write_text(src.read_text())
    monkeypatch.syspath_prepend(str(copy))  # the same distribution reached twice
    found = list_models()
    assert found["listed"] == ["0.1"] and found["momentum"] == ["1"]
    assert all(len(v) == len(set(v)) for v in found.values())


def test_two_plugins_with_one_name_and_version_are_refused(tmp_path, monkeypatch):
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        _plugin(tmp_path / d, monkeypatch, f"tp_twin_{d}", "twin", "twin", "0.1")
    with pytest.raises(QuantLabError, match=r"model_conflict.*'twin'"):
        build_model("twin", "0.1", {})


def test_model_code_version_records_the_source_of_installed_models(tmp_path, monkeypatch):
    _plugin(tmp_path, monkeypatch, "tp_hashed", "hashed", "hashed", "0.1")
    v = model_code_version(build_model("hashed", "0.1", {}))
    assert v["distribution"] == "tp-hashed" and v["version"] == "0.1" and len(v["source_sha256"]) == 64
    b = model_code_version(build_model("momentum", "1", {}))
    assert b["source_sha256"] is not None and len(b["source_sha256"]) == 64


@pytest.mark.parametrize(
    "bad",
    [
        Prediction({"A": float("-inf")}),
        Prediction({"A": np.float32("inf")}),
        Prediction({"A": "1.5"}),
        Prediction({"A": 1 + 2j}),
        Prediction({"A": None}),
        Prediction({"A": 1.0}, expected_return={"A": float("inf")}),
        Prediction({"A": 1.0}, uncertainty={"A": np.float32("-inf")}),
        Prediction({"A": 1.0}, expected_return={"A": "x"}),
        Prediction({"A": 1.0}, uncertainty={"A": 1j}),
    ],
)
def test_validate_prediction_refuses_non_finite_and_non_numeric(bad):
    with pytest.raises(QuantLabError, match="bad_prediction"):
        validate_prediction(bad, ("A",))


def test_validate_prediction_coerces_to_float():
    p = validate_prediction(
        Prediction(
            {"A": np.float32(0.5), "B": 2}, expected_return={"A": np.int64(1)}, uncertainty={"B": np.nan}
        ),
        ("A", "B"),
    )
    assert type(p.scores["A"]) is float and p.scores == {"A": 0.5, "B": 2.0}
    assert type(p.expected_return["A"]) is float and np.isnan(p.uncertainty["B"])
    with pytest.raises(QuantLabError, match="prediction_outside_universe"):
        validate_prediction(Prediction({"A": 1.0}, expected_return={"Z": 1.0}), ("A",))


def test_make_context_refuses_a_view_at_another_instant():
    w = World(("A",)).price("A", DAYS[0], 1)
    book = InstrumentBook.from_sheet(w.sheet())
    view = PointInTimeView(w.catalog(), close_at(DAYS[2]))
    with pytest.raises(QuantLabError, match="bad_context"):
        make_context(view, close_at(DAYS[1]), ("A",), book, np.random.default_rng(0))


def test_plugin_that_also_registers_itself_is_accepted(tmp_path, monkeypatch):
    from quant_lab.backtest.models import base

    monkeypatch.setattr(base, "_REGISTRY", {k: dict(v) for k, v in base._REGISTRY.items()})
    body = (
        "from pydantic import BaseModel\n"
        "from quant_lab.backtest.models import ModelInfo, Prediction, model\n"
        "class P(BaseModel):\n    pass\n"
        "@model\n"
        "class TP:\n"
        "    info = ModelInfo(name='selfreg', version='0.1', params=P, lookback=0, horizon=0, inputs=())\n"
        "    def __init__(self, params):\n        self.params = params\n"
        "    def predict(self, ctx):\n        return Prediction({})\n"
    )
    _plugin(tmp_path, monkeypatch, "tp_selfreg", "selfreg", "selfreg", "0.1", body=body)
    assert type(build_model("selfreg", "0.1", {})).__name__ == "TP"
    assert list_models()["selfreg"] == ["0.1"]


def test_model_helpers_are_public():
    import quant_lab.backtest as bt

    for name in ("LabelSet", "make_context", "validate_prediction", "MarketReader"):
        assert name in bt.__all__ and hasattr(bt, name)


def test_params_dump_registry_plugins_and_unknowns(tmp_path, monkeypatch):
    from quant_lab.backtest.models.base import params_dump

    assert params_dump("momentum", "1", {}) == {"lookback": 252, "skip": 21}
    assert params_dump("momentum", "1", {"lookback": 126.0}) == {"lookback": 126, "skip": 21}
    assert params_dump("nope", "1", {"x": 1}) is None and params_dump("momentum", "9", {}) is None
    with pytest.raises(QuantLabError, match=r"^\[bad_model_params\]"):
        params_dump("momentum", "1", {"skip": 300})
    (tmp_path / "tq_model.py").write_text(
        "from pydantic import BaseModel\n"
        "from quant_lab.backtest.models import ModelInfo, Prediction\n"
        "class P(BaseModel):\n    k: int = 3\n"
        "class TQ:\n"
        "    info = ModelInfo(name='tq', version='0.1', params=P, lookback=0, horizon=0, inputs=('prices',))\n"
        "    def __init__(self, params):\n        self.params = params\n"
    )
    dist = tmp_path / "tq_model-0.1.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: tq-model\nVersion: 0.1\n")
    (dist / "entry_points.txt").write_text("[quant_lab.models]\ntq = tq_model:TQ\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert params_dump("tq", "0.1", {}) == {"k": 3} and params_dump("tq", "0.2", {}) is None
