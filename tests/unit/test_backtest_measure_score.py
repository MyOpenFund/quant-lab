"""The ``measure_score`` model: item selection, combine rules, the evaluation clock and the contract."""

from __future__ import annotations

import dataclasses
import math
import warnings
from datetime import date

import numpy as np
import pytest
from pydantic import BaseModel

from backtest_world import close_at
from quant_lab.backtest.instruments import InstrumentBook
from quant_lab.backtest.models import ModelInfo, Prediction, build_model, make_context, model
from quant_lab.backtest.models import base as base_mod
from quant_lab.backtest.models.builtin import (
    MEASURE_SCORE_MAX_AGE_DAYS,
    MEASURE_SCORE_MAX_DAYS,
    measure_score_lookback,
)
from quant_lab.backtest.models.contract import check_model
from quant_lab.errors import LookAheadError, QuantLabError, QuantLabWarning
from quant_lab.measures import list_measures
from quant_lab.pit.view import PointInTimeView
from text_world import (
    AT,
    CARD,
    ENTITIES,
    TERMS,
    MemText,
    days,
    doc,
    panel_catalog,
    panel_data,
    register_doc_value,
    sheet,
)

BOOK = InstrumentBook.from_sheet(sheet(TERMS))


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return panel_data(tmp_path_factory.mktemp("panel"))


@pytest.fixture
def doc_value(monkeypatch):
    return register_doc_value(monkeypatch)


def predict(cat, params, at=AT, universe=ENTITIES, inputs=None) -> Prediction:
    ctx = make_context(PointInTimeView(cat, at), at, universe, BOOK, np.random.default_rng(0), inputs)
    return build_model("measure_score", "1", params).predict(ctx)


def value_params(name, **over):
    return {"measure": name, "text_source": "text", "doc_type": "filing", **over}


def score(data, docs, name, entity="E01", **over) -> float:
    return predict(panel_catalog(data, MemText(docs)), value_params(name, **over)).scores[entity]


# --- the item -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("age, finite", [(399, True), (401, False)])
def test_latest_document_within_max_age(data, doc_value, age, finite):
    assert MEASURE_SCORE_MAX_AGE_DAYS == 400
    s = score(data, [doc("E01", AT - days(age), "7")], doc_value)
    assert math.isfinite(s) is finite and (not finite or s == 7.0)


def test_max_age_is_inclusive_at_the_boundary(data, doc_value):
    assert score(data, [doc("E01", AT - days(10), "3")], doc_value, max_age_days=10) == 3.0


def test_a_document_known_exactly_at_the_decision_is_used(data, doc_value):
    docs = [doc("E01", AT - days(5), "1"), doc("E01", AT, "2")]
    assert score(data, docs, doc_value) == 2.0


def test_a_document_known_after_the_decision_is_not_used(data, doc_value):
    docs = [doc("E01", AT - days(5), "1"), doc("E01", AT + days(1e-6), "2")]
    assert score(data, docs, doc_value) == 1.0


def test_known_at_ties_go_to_the_later_released_at_then_the_larger_doc_id(data, doc_value):
    k = AT - days(3)
    docs = [doc("E01", k, "1", "E01-a", released=k - days(2)), doc("E01", k, "2", "E01-b", released=k - days(1)),
            doc("E01", k, "3", "E01-0", released=k - days(1))]  # fmt: skip
    assert score(data, docs, doc_value) == 2.0  # E01-b and E01-0 tie on both clocks: "E01-b" > "E01-0"
    docs = [
        doc("E01", k, "1", "E01-z", released=k - days(2)),
        doc("E01", k, "2", "E01-a", released=k - days(1)),
    ]
    assert score(data, docs, doc_value) == 2.0  # released_at before doc_id


def test_an_entity_with_no_document_scores_nan(data, doc_value):
    p = predict(panel_catalog(data, MemText([doc("E01", AT - days(5), "1")])), value_params(doc_value))
    assert p.scores["E01"] == 1.0 and all(math.isnan(p.scores[e]) for e in ENTITIES[1:])
    assert set(p.scores) == set(ENTITIES) and set(p.meta["items"]) == {"E01"}


def test_doc_type_and_entity_scheme_filter_the_documents(data, doc_value):
    docs = [doc("E01", AT - days(9), "1"), doc("E01", AT - days(2), "5", doc_type="memo"),
            doc("E01", AT - days(1), "6", scheme="ticker")]  # fmt: skip
    assert score(data, docs, doc_value) == 6.0  # any scheme by default
    assert score(data, docs, doc_value, entity_scheme="code") == 1.0
    assert score(data, docs, doc_value, doc_type="memo") == 5.0


def test_mean_window(data, doc_value):
    docs = [doc("E01", AT - days(40), "100"), doc("E01", AT - days(20), "2"), doc("E01", AT - days(10), "nan"),
            doc("E01", AT - days(1), "5"), doc("E01", AT + days(1), "1000")]  # fmt: skip
    v1, v2 = 2.0, 5.0
    s = score(data, docs, doc_value, combine="mean_window", window_days=30)
    assert s == pytest.approx(np.nanmean([v1, v2]))


def test_mean_window_is_open_at_its_start(data, doc_value):
    docs = [doc("E01", AT - days(30), "100"), doc("E01", AT - days(1), "4")]
    assert score(data, docs, doc_value, combine="mean_window", window_days=30) == 4.0


def test_mean_window_with_every_value_nan_is_nan(data, doc_value):
    docs = [doc("E01", AT - days(20), "nan"), doc("E01", AT - days(1), "nan")]
    assert math.isnan(score(data, docs, doc_value, combine="mean_window", window_days=30))
    assert math.isnan(score(data, [], doc_value, combine="mean_window", window_days=30))


def test_items_recorded_in_meta(data):
    pred = predict(panel_catalog(data), TERMS)
    visible = [d for d in PointInTimeView(panel_catalog(data), AT).documents("text", "filing")
               if d.entity.value == "E01"]  # fmt: skip
    k = max(visible, key=lambda d: (d.known_at.at, d.released_at, d.doc_id))
    assert pred.meta["items"]["E01"] == {"doc_id": k.doc_id, "known_at": k.known_at.at.isoformat()}
    assert k.doc_id.startswith("E01_") and math.isfinite(pred.scores["E01"])


def test_mean_window_items_list_every_document(data, doc_value):
    docs = [doc("E01", AT - days(20), "2", "a"), doc("E01", AT - days(1), "5", "b")]
    p = predict(
        panel_catalog(data, MemText(docs)), value_params(doc_value, combine="mean_window", window_days=30)
    )
    assert [x["doc_id"] for x in p.meta["items"]["E01"]] == ["a", "b"]


def test_a_document_id_seen_twice_is_refused(data, doc_value):
    docs = [doc("E01", AT - days(20), "1", "E01-x"), doc("E01", AT - days(2), "2", "E01-x")]
    with pytest.raises(QuantLabError, match="duplicate_doc_id"):
        score(data, docs, doc_value)


def test_a_revision_published_later_is_used_once_known(data, doc_value):
    # a source refuses one id under two versions: a revision is a new document, known later
    docs = [doc("E01", AT - days(20), "1", "E01-x"), doc("E01", AT + days(7), "2", "E01-x-rev1")]
    cat = panel_catalog(data, MemText(docs))
    assert predict(cat, value_params(doc_value)).scores["E01"] == 1.0
    later = close_at((AT + days(14)).date())
    assert predict(cat, value_params(doc_value), at=later).scores["E01"] == 2.0


# --- params and info ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "params",
    [
        {"combine": "mean_window"},  # window_days missing
        {"window_days": 30},  # only with mean_window
        {"measure": "no.such.measure"},
        {"evaluate_at": "never"},
        {"max_age_days": -1},
        {"measure_params": {"text_source": "other"}},
        {"max_age_days": MEASURE_SCORE_MAX_DAYS + 1},  # past the named bound
        {"combine": "mean_window", "window_days": MEASURE_SCORE_MAX_DAYS + 1},
        {"measure_params": {"part": "text", "x": float("nan")}},  # no canonical JSON form
        {"measure_params": {"part": "text", "x": {1: "a"}}},  # a non-string key
        {"measure_params": {"part": "text", "x": date(2020, 1, 1)}},
        {"measure_params": {"part": "text", "x": np.arange(3.0)}},
        {"measure_params": {"part": "text", "x": object()}},
    ],
)
def test_bad_params_are_refused(params):
    with pytest.raises(QuantLabError, match="bad_model_params"):
        build_model("measure_score", "1", {**TERMS, **params})


def test_info():
    m = build_model("measure_score", "1", TERMS)
    assert m.info.inputs == ("documents", "vectors") and m.info.horizon == 0
    assert m.info.lookback == measure_score_lookback(400, None) == math.ceil(400 * 252 / 365)
    w = build_model("measure_score", "1", {**TERMS, "combine": "mean_window", "window_days": 500})
    assert w.info.lookback == math.ceil(500 * 252 / 365)
    assert "vector source" not in m.info.card.cutoff_source
    e = build_model("measure_score", "1", {**TERMS, "measure": "novelty.embedding",
                                           "measure_params": {"part": "text", "vector_source": "vec"}})  # fmt: skip
    assert "'vec'" in e.info.card.cutoff_source and "encoder" in e.info.card.disclosure


# --- the evaluation clock -----------------------------------------------------------------------------

BASE = {"part": "text", "vector_source": "vec", "window_days": 45, "scope": "all"}
GRAPH = {
    "graph.spectral_distance": {**BASE, "rule": {"rule": "quantile", "q": 0.9, "centring": "mean"}},
    "graph.betti0_distance": BASE,
    "graph.h0_shock": BASE,
    "subspace.novelty": {**BASE, "r": 2},
    "graph.residual": {k: v for k, v in BASE.items() if k != "scope"},
    "graph.bridge_similarity": {**BASE, "rule": {"rule": "quantile", "q": 0.9, "centring": "mean"}},
}
CLOCK_MEASURES = [m.info.name for m in list_measures() if not m.info.name.startswith("graph.subgraph")]


def _measure_params(name):
    return GRAPH.get(name, {"part": "text", "vector_source": "vec"})


@pytest.mark.parametrize("name", CLOCK_MEASURES)
def test_document_clock_equals_decision_clock(data, name):  # the phase 1 measure contract, on the panel
    cat = panel_catalog(data)
    params = {**TERMS, "measure": name, "measure_params": _measure_params(name)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", QuantLabWarning)
        a = predict(cat, {**params, "evaluate_at": "document"})
        b = predict(cat, {**params, "evaluate_at": "decision"})
    assert a.meta == b.meta and set(a.scores) == set(ENTITIES)
    assert all(a.scores[e] == b.scores[e] or (math.isnan(a.scores[e]) and math.isnan(b.scores[e]))
               for e in ENTITIES), name  # fmt: skip


def test_the_clock_measures_cover_every_phase_1_measure():
    assert {"novelty.terms", "novelty.tfidf", "novelty.embedding", "graph.residual"} <= set(CLOCK_MEASURES)


def test_baselines_score_finite_on_the_panel(data):
    for name in ("novelty.terms", "novelty.tfidf", "novelty.embedding"):
        p = predict(panel_catalog(data), {**TERMS, "measure": name, "measure_params": _measure_params(name)})
        assert np.isfinite(list(p.scores.values())).all(), name


INSTANTS = [close_at(d) for d in (AT.date(), (AT + days(28)).date(), (AT + days(91)).date())]


def test_measure_score_contract(data):
    check_model("measure_score", "1", TERMS, panel_catalog(data), BOOK, instants=INSTANTS, universe=ENTITIES,
                rng=np.random.default_rng(0))  # fmt: skip


def test_measure_score_contract_decision_clock(data):
    check_model("measure_score", "1", {**TERMS, "evaluate_at": "decision", "combine": "mean_window",
                "window_days": 60}, panel_catalog(data), BOOK, instants=INSTANTS[:1], universe=ENTITIES,
                rng=np.random.default_rng(0))  # fmt: skip


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setattr(base_mod, "_REGISTRY", {k: dict(v) for k, v in base_mod._REGISTRY.items()})


def test_the_contract_checks_the_evaluate_at_equivalence(data, registry):
    class P(BaseModel):
        evaluate_at: str = "document"

    @model
    class ClockLeak:  # its score is the age of the view's clock: it moves with evaluate_at
        info = ModelInfo("clock_leak", "1", P, 0, 0, ("documents",))

        def __init__(self, params):
            self.params = params

        def fit(self, ctx, labels):
            return ""

        def predict(self, ctx):
            shift = 0.0 if self.params.evaluate_at == "document" else 1.0
            return Prediction(dict.fromkeys(ctx.universe, shift))

    with pytest.raises(AssertionError, match="evaluate_at"):
        check_model("clock_leak", "1", {}, panel_catalog(data), BOOK, instants=INSTANTS[:1], universe=ENTITIES,
                    rng=np.random.default_rng(0))  # fmt: skip


# --- the encoder under either clock -------------------------------------------------------------------

EMB = {**TERMS, "measure": "novelty.embedding", "measure_params": {"part": "text", "vector_source": "vec"}}


def _late_encoder(data, release):
    cat = panel_catalog(data)
    vec = cat.get("vec")
    vec.encoder = dataclasses.replace(CARD, release_date=release)
    vec._set = dataclasses.replace(vec._set, card=vec.encoder)
    return cat


def _clock_outcome(cat, mode, strict):
    v = PointInTimeView(cat, AT, strict_encoder=strict)
    ctx = make_context(v, AT, ENTITIES, BOOK, np.random.default_rng(0), None)
    try:
        p = build_model("measure_score", "1", {**EMB, "evaluate_at": mode}).predict(ctx)
    except LookAheadError as e:
        return ("refused", e.code)
    return ("ok", v.ex_post_metadata, dict(p.scores))


@pytest.mark.parametrize("strict", [False, True])
def test_an_encoder_released_between_the_documents_and_the_decision_is_seen_by_both_clocks(data, strict):
    cat = _late_encoder(data, AT.date() - days(3))  # after the items' clocks, before the decision
    doc_mode, dec_mode = _clock_outcome(cat, "document", strict), _clock_outcome(cat, "decision", strict)
    assert str(doc_mode) == str(dec_mode)  # NaN scores compare as text
    if strict:
        assert doc_mode == ("refused", "encoder_after_as_of")
    else:
        assert doc_mode[0] == "ok" and any(":encoder:test/encoder@" in x for x in doc_mode[1])


def test_an_encoder_released_before_every_document_is_disclosed_by_neither(data):
    cat = _late_encoder(data, date(2020, 1, 1))
    assert _clock_outcome(cat, "decision", True)[1] == [] == _clock_outcome(cat, "document", True)[1]


def test_the_contract_compares_the_disclosures_of_both_clocks(data, registry):
    class P(BaseModel):
        evaluate_at: str = "document"

    @model
    class DisclosureLeak:  # the same scores, but only the decision clock discloses a read
        info = ModelInfo("disclosure_leak", "1", P, 0, 0, ("documents",))

        def __init__(self, params):
            self.params = params

        def fit(self, ctx, labels):
            return ""

        def predict(self, ctx):
            if self.params.evaluate_at == "decision":
                ctx.view.encoder_card("vec")
                ctx.view._disclose("vec:encoder:x@2030-01-01")
            return Prediction(dict.fromkeys(ctx.universe, 1.0))

    with pytest.raises(AssertionError, match="evaluate_at"):
        check_model("disclosure_leak", "1", {}, panel_catalog(data), BOOK, instants=INSTANTS[:1],
                    universe=ENTITIES, rng=np.random.default_rng(0))  # fmt: skip


def test_the_contract_runs_measure_score_with_a_late_encoder(data):
    cat = _late_encoder(data, AT.date() - days(3))
    check_model("measure_score", "1", EMB, cat, BOOK, instants=INSTANTS[:1], universe=ENTITIES,
                rng=np.random.default_rng(0))  # fmt: skip
