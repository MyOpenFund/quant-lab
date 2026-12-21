"""Model protocol, registry, market reader and price built-ins (plan 2b-1, Task 8)."""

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
