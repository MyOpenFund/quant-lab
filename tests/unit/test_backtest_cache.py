"""The per-run measure cache: keys, fingerprint, re-logged reads, on / off equality and the look-ahead test."""

from __future__ import annotations

import numpy as np
import pytest

from quant_lab.backtest import cache as cache_mod
from quant_lab.backtest.cache import MeasureCache, MeasureKey
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.backtest.instruments import InstrumentBook
from quant_lab.backtest.models import InputServices, build_model, make_context
from quant_lab.data.snapshot import catalog_fingerprint
from quant_lab.errors import LookAheadError, QuantLabError
from quant_lab.pit.invariance import results_equal
from quant_lab.pit.view import AccessRecord, PointInTimeView
from text_world import AT, CARD, ENTITIES, TERMS, MemText, days, doc, panel_catalog, panel_data, sheet


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return panel_data(tmp_path_factory.mktemp("panel"))


@pytest.fixture(scope="module")
def cat(data):
    return panel_catalog(data)


def key(**over) -> MeasureKey:
    base = {"measure": "novelty.terms", "params_hash": "p", "rule_hash": "", "card_hash": "", "data_fingerprint": "fp",
            "source": "text", "doc_id": "E01_03", "eval_at": AT.isoformat(), "variant": "real"}  # fmt: skip
    return MeasureKey(**{**base, **over})


# --- the cache ----------------------------------------------------------------------------------------


def test_get_or_compute_counts_hits_and_misses():
    c = MeasureCache("fp")
    calls = []
    assert c.get_or_compute(key(), lambda: calls.append(1) or 0.5) == 0.5
    assert c.get_or_compute(key(), lambda: calls.append(1) or 0.7) == 0.5
    assert calls == [1] and c.stats == {"hits": 1, "misses": 1} and c.keys() == (key(),) and len(c) == 1


@pytest.mark.parametrize("change", ["params", "rule", "card", "fingerprint", "variant", "eval_at"])
def test_cache_key_components_miss(change):
    over = {"params": {"params_hash": "q"}, "rule": {"rule_hash": "r"}, "card": {"card_hash": "c"},
            "fingerprint": {"data_fingerprint": "other"}, "variant": {"variant": "draw-1"},
            "eval_at": {"eval_at": (AT + days(1)).isoformat()}}[change]  # fmt: skip
    fp = over.get("data_fingerprint", "fp")
    c = MeasureCache("fp")
    c.get_or_compute(key(), lambda: 1.0)
    c.get_or_compute(key(), lambda: 1.0)
    if change == "fingerprint":  # another fingerprint is another cache: this one refuses the key
        with pytest.raises(QuantLabError, match="cache_fingerprint_mismatch"):
            c.get_or_compute(key(**over), lambda: 2.0)
        c2 = MeasureCache(fp)
        c2.get_or_compute(key(**over), lambda: 2.0)
        assert c2.stats["misses"] == 1 and c.stats["misses"] == 1
        return
    assert c.get_or_compute(key(**over), lambda: 2.0) == 2.0
    assert c.stats["misses"] == 2


def test_a_cache_refuses_a_bad_fingerprint_or_key():
    with pytest.raises(QuantLabError, match="bad_cache"):
        MeasureCache("")
    with pytest.raises(QuantLabError, match="bad_cache_key"):
        MeasureCache("fp").get_or_compute(("not", "a", "key"), lambda: 1.0)


def test_poison_replaces_a_value():
    c = MeasureCache("fp")
    c.get_or_compute(key(), lambda: 1.0)
    c.poison(key(), 9.0)
    c.poison(key(doc_id="new"), 3.0)
    assert (
        c.get_or_compute(key(), lambda: 1.0) == 9.0
        and c.get_or_compute(key(doc_id="new"), lambda: 1.0) == 3.0
    )


def test_a_hit_relogs_the_reads_of_the_miss(cat):
    fp = catalog_fingerprint(cat)
    c = MeasureCache(fp)
    t = AT - days(30)

    def fn(view):
        return float(len(view.documents("text", "filing")) + len(view.chunks("text", ["E01_00"])))

    logs = []
    for _ in range(2):
        root = PointInTimeView(cat, AT).at(AT, track=True)
        v = root.at(t)
        assert c.get_or_compute(key(data_fingerprint=fp, eval_at=t.isoformat()), fn, view=v) > 0
        logs.append(root.tree_access_log)
    assert c.stats == {"hits": 1, "misses": 1}
    assert logs[0] == logs[1] and [r.method for r in logs[0]] == ["documents", "chunks"]
    assert all(r.max_known_at is None or r.max_known_at <= t for r in logs[0])


def test_a_view_at_another_instant_than_the_key_is_refused(cat):
    v = PointInTimeView(cat, AT)
    with pytest.raises(QuantLabError, match="bad_cache_key"):
        MeasureCache("fp").get_or_compute(key(eval_at=(AT - days(1)).isoformat()), lambda view: 1.0, view=v)


def test_relog_refuses_a_read_after_as_of(cat):
    v = PointInTimeView(cat, AT)
    late = AccessRecord("documents", ("text", None), 1, AT + days(1))
    with pytest.raises(LookAheadError):
        v.relog([late])
    v.relog([AccessRecord("documents", ("text", None), 1, AT)], ["text:encoder:x@2020-01-01"])
    assert len(v.access_log) == 1 and v.ex_post_metadata == ["text:encoder:x@2020-01-01"]


def test_encoder_card_is_metadata_and_not_logged(cat):
    v = PointInTimeView(cat, AT)
    assert v.encoder_card("vec") == CARD and v.access_log == []
    with pytest.raises(QuantLabError, match="wrong_source_kind"):
        v.encoder_card("text")


# --- the model with a cache ---------------------------------------------------------------------------

BOOK = InstrumentBook.from_sheet(sheet(TERMS))


def predict(cat, params, inputs, at=AT):
    ctx = make_context(PointInTimeView(cat, at), at, ENTITIES, BOOK, np.random.default_rng(0), inputs)
    return build_model("measure_score", "1", params).predict(ctx)


def test_evaluate_at_keys_on_the_document_or_on_the_decision(cat):
    fp = catalog_fingerprint(cat)
    doc_c, dec_c = MeasureCache(fp), MeasureCache(fp)
    p = predict(cat, TERMS, InputServices(cache=doc_c))
    q = predict(cat, {**TERMS, "evaluate_at": "decision"}, InputServices(cache=dec_c))
    known = {x["doc_id"]: x["known_at"] for x in p.meta["items"].values()}
    assert {k.doc_id: k.eval_at for k in doc_c} == known
    assert {k.eval_at for k in dec_c} == {AT.isoformat()} and len(dec_c) == len(ENTITIES)
    assert results_equal(dict(p.scores), dict(q.scores))
    assert all(
        k.data_fingerprint == fp and k.variant == "real" and k.measure == "novelty.terms" for k in doc_c
    )


def test_the_cache_is_used_across_decisions_with_the_document_clock(cat):
    c = MeasureCache(catalog_fingerprint(cat))
    a = predict(cat, TERMS, InputServices(cache=c))
    b = predict(cat, TERMS, InputServices(cache=c), at=AT + days(1))  # no new filing between
    assert c.stats["hits"] > 0 and c.stats["misses"] == len(ENTITIES)
    assert a.meta == b.meta and results_equal(dict(a.scores), dict(b.scores))


def test_params_card_and_rule_enter_the_key(cat):
    c = MeasureCache(catalog_fingerprint(cat))
    emb = {
        **TERMS,
        "measure": "novelty.embedding",
        "measure_params": {"part": "text", "vector_source": "vec"},
    }
    predict(cat, emb, InputServices(cache=c))
    k = c.keys()[0]
    assert k.card_hash == CARD.card_hash and k.rule_hash == "" and len(k.params_hash) == 64
    c2 = MeasureCache(catalog_fingerprint(cat))
    rule = {"rule": "quantile", "q": 0.9, "centring": "mean"}
    g = {**TERMS, "measure": "graph.spectral_distance",
         "measure_params": {"part": "text", "vector_source": "vec", "window_days": 45, "rule": rule}}  # fmt: skip
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        predict(cat, g, InputServices(cache=c2))
    from quant_lab.graph.rule import GraphRule

    assert c2.keys()[0].rule_hash == GraphRule(**rule).rule_hash


def test_a_cache_that_is_not_a_measure_cache_is_refused(cat):
    with pytest.raises(QuantLabError, match="bad_cache"):
        predict(cat, TERMS, InputServices(cache={}))


def test_substituted_vectors_reach_the_measure(cat):
    emb = {
        **TERMS,
        "measure": "novelty.embedding",
        "measure_params": {"part": "text", "vector_source": "vec"},
    }
    fp = catalog_fingerprint(cat)
    cache = MeasureCache(fp)
    pred_real = predict(cat, emb, InputServices(cache=cache))

    def random_vectors(view):
        def lookup(ids):
            return np.random.default_rng([len(i) for i in ids][:1] + [7]).normal(size=(len(ids), CARD.dim))

        return lookup

    pred_random = predict(cat, emb, InputServices(cache=cache, vectors=random_vectors, variant="draw-1"))
    assert pred_random.scores != pred_real.scores and "draw-1" in {k.variant for k in cache}
    assert cache.stats["hits"] == 0  # the draw never reads the real values


# --- in the engine ------------------------------------------------------------------------------------


def run(cat, inputs=None, **opts):
    return run_backtest(sheet(TERMS), cat, options=RunOptions(inputs=inputs, **opts))


def test_cache_on_off_equality(cat):  # the cache changes nothing but the work done
    on = run(cat)
    off = run(cat, measure_cache=False)
    assert on.journal == off.journal and results_equal(on.equity, off.equity)
    assert results_equal({k: dict(p.scores) for k, p in on.predictions.items()},
                         {k: dict(p.scores) for k, p in off.predictions.items()})  # fmt: skip
    assert on.cache_stats["hits"] > 0 and on.cache_stats["enabled"] is True
    assert off.cache_stats == {"enabled": False, "hits": 0, "misses": 0}
    assert "measure_cache_off" in {d.code for d in off.disclosures}
    assert "measure_cache_off" not in {d.code for d in on.disclosures}


def test_each_run_gets_a_fresh_cache(cat, monkeypatch):
    made = _spy(monkeypatch)
    a, b = run(cat), run(cat)
    assert len(made) == 2 and made[0] is not made[1]
    assert a.cache_stats == b.cache_stats and a.cache_stats["misses"] > 0


def test_a_cache_given_to_a_run_must_carry_its_fingerprint(cat, data):
    other = panel_catalog(data, MemText([doc("E01", AT - days(5), "a b")]))
    with pytest.raises(QuantLabError, match="cache_fingerprint_mismatch"):
        run(cat, InputServices(cache=MeasureCache(catalog_fingerprint(other))))
    with pytest.raises(QuantLabError, match="bad_option"):
        run(cat, InputServices(cache={}))


def _spy(monkeypatch) -> list:
    made: list = []
    init = MeasureCache.__init__

    def spy(self, *a, **kw):
        init(self, *a, **kw)
        made.append(self)

    monkeypatch.setattr(cache_mod.MeasureCache, "__init__", spy)
    return made


def test_lookahead_uses_a_cold_cache(cat, monkeypatch):
    made = _spy(monkeypatch)
    real_cache = MeasureCache(catalog_fingerprint(cat))
    made.clear()
    res = run(cat, InputServices(cache=real_cache), lookahead=True)
    assert res.lookahead.status == "passed" and real_cache.stats["hits"] > 0
    reruns = [c for c in made if c is not real_cache]
    assert len(reruns) == 2 * len(res.lookahead.tested)  # one per cut and variant, none shared
    assert len({id(c) for c in reruns}) == len(reruns)
    assert all(c.stats["hits"] == 0 and c.stats["misses"] > 0 for c in reruns)  # cold: computed afresh
    assert all(c.data_fingerprint != real_cache.data_fingerprint for c in reruns)


def test_poisoned_real_cache_fails_lookahead(cat):
    cache = MeasureCache(catalog_fingerprint(cat))
    run(cat, InputServices(cache=cache))
    for k in cache:
        cache.poison(k, 0.5 + 0.01 * len(k.doc_id) + hash(k.eval_at) % 7)
    rep = run(cat, InputServices(cache=cache), lookahead=True).lookahead
    assert rep.status == "failed" and {f.field for f in rep.failures} >= {"prediction"}


def test_lookahead_strips_a_cache_from_a_factory(cat):
    from quant_lab.backtest.lookahead import lookahead_test

    fp = catalog_fingerprint(cat)  # a factory's cache would carry the real fingerprint: the rerun drops it
    rep = lookahead_test(sheet(TERMS), cat, run(cat), inputs=lambda: InputServices(cache=MeasureCache(fp)))
    assert rep.status == "passed"


def test_the_variant_enters_the_run_cache_keys(cat):
    c = MeasureCache(catalog_fingerprint(cat))
    res = run(cat, InputServices(cache=c, variant="draw-3"))
    assert res.cache_stats["misses"] > 0 and {k.variant for k in c} == {"draw-3"}
