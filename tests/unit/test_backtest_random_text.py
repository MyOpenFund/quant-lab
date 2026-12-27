"""The random-text null leg: per-draw inputs (variant, fresh cache), prepared booking, the runner's random-text path,
its checkpoint and status, the unigram pool shared with phase 1, and the combined null p (the larger of the two legs' p)."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from null_world import no_effect_world
from quant_lab.backtest import nulls
from quant_lab.backtest.cache import MeasureCache
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.backtest.jobs import read_status, write_status
from quant_lab.backtest.models import InputServices
from quant_lab.backtest.nulls import (
    NullReport,
    combined_null_p,
    needs_random_text,
    random_text_inputs,
    run_null,
)
from quant_lab.data.snapshot import catalog_fingerprint
from quant_lab.errors import QuantLabError
from quant_lab.pit.invariance import results_equal
from quant_lab.pit.view import PointInTimeView
from quant_lab.stats.random_null import random_text_lookups, unigram_pool
from text_world import TERMS, panel_catalog, panel_data, sheet

IC = {"quantity": "signal_link", "direction": "greater"}
EXCESS = {"quantity": "excess_return", "direction": "greater"}
EMB = {**TERMS, "measure": "novelty.embedding", "measure_params": {"part": "text", "vector_source": "vec"}}
SPAN = ("2023-03-01", "2024-06-30")  # the panel's documents run 2023-03 to 2024-06
INTERNAL = {"lookahead": False, "ledger": False, "statistic": False}


@pytest.fixture(scope="module")
def cat(tmp_path_factory):
    return panel_catalog(panel_data(tmp_path_factory.mktemp("panel")))


@pytest.fixture(scope="module")
def s_text():
    return sheet(TERMS, *SPAN, hypothesis=IC)


@pytest.fixture(scope="module")
def real(s_text, cat):
    return run_backtest(s_text, cat, options=RunOptions(ledger=False))


@pytest.fixture(scope="module")
def s_excess():
    return sheet(TERMS, *SPAN, hypothesis=EXCESS)


@pytest.fixture(scope="module")
def real_excess(s_excess, cat):
    return run_backtest(s_excess, cat, options=RunOptions(ledger=False))


def _scored(real) -> int:
    """A decision with at least three finite real scores."""
    return next(d for d in sorted(real.predictions)
                if sum(math.isfinite(v) for v in real.predictions[d].scores.values()) >= 3)  # fmt: skip


def _draw(s, cat, real, b, **over):
    return run_backtest(s, cat, options=RunOptions(inputs=random_text_inputs(s, cat, b), prepared=real.prepared,
                                                   **{**INTERNAL, **over}))  # fmt: skip


# --- the inputs of a draw -------------------------------------------------------------------------------------


def test_needs_random_text(s_text):
    assert needs_random_text(s_text)
    off = sheet(
        TERMS, *SPAN, hypothesis=IC, evaluation={"lookahead_check": "off", "nulls": {"random_text": "off"}}
    )
    assert not needs_random_text(off)
    assert not needs_random_text(no_effect_world(6, 1, seed=1).sheet)  # constant model: no text input


def test_random_text_inputs(s_text, cat):
    inp = random_text_inputs(s_text, cat, 3)
    assert inp.variant == "random-text:3" and inp.cache is None and inp.data_fingerprint is None
    pool = unigram_pool(PointInTimeView(cat, s_text.period.as_of), ["text"])
    _, tok, _ = random_text_lookups(s_text.seed, 3, vocabulary=pool)
    assert inp.tokens("a b c", "c1") == tok("a b c", "c1")
    assert inp.vectors is None or callable(inp.vectors)


def test_random_text_inputs_vectors_have_the_source_dim(cat):
    s = sheet(EMB, *SPAN, hypothesis=IC)
    inp = random_text_inputs(s, cat, 0)
    v = inp.vectors(None)(["x", "y"])
    assert v.shape == (2, cat.get("vec").encoder.dim)
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)


def test_random_text_reaches_the_measure(s_text, cat, real):
    r = _draw(s_text, cat, real, 0)
    d = _scored(real)
    assert r.predictions[d].scores != real.predictions[d].scores
    assert set(r.predictions[d].scores) == set(real.predictions[d].scores)  # the same names, other values


def test_random_vectors_reach_the_measure(cat):
    s = sheet(EMB, *SPAN, hypothesis=IC)
    real = run_backtest(s, cat, options=RunOptions(ledger=False))
    r = _draw(s, cat, real, 0)
    d = _scored(real)
    assert r.predictions[d].scores != real.predictions[d].scores


# --- variants and caches --------------------------------------------------------------------------------------


@pytest.fixture
def spy_cache(monkeypatch):
    """Every MeasureCache the engine creates, in order."""
    from quant_lab.backtest import engine

    created = []

    class Spy(MeasureCache):
        def __init__(self, fp):
            super().__init__(fp)
            created.append(self)

    monkeypatch.setattr(engine, "MeasureCache", Spy)
    return created


def test_each_draw_has_its_variant_and_a_fresh_cache(s_text, cat, real, spy_cache):
    run_null(s_text, cat, real, kind="random_text", draws=3)
    assert len(spy_cache) == 3  # one fresh cache per draw
    variants = [{k.variant for k in c} for c in spy_cache]
    assert variants == [{"random-text:0"}, {"random-text:1"}, {"random-text:2"}]
    assert all(c.stats["hits"] + c.stats["misses"] > 0 for c in spy_cache)


def test_null_never_served_real_values(s_text, cat):  # ONE cache for the real run and 2 draws: keys distinct
    cache = MeasureCache(catalog_fingerprint(cat))
    real = run_backtest(s_text, cat, options=RunOptions(inputs=InputServices(cache=cache), ledger=False))
    real_keys = set(cache.keys())
    for k in real_keys:
        cache.poison(k, 1e9)
    clean = run_null(s_text, cat, real, kind="random_text", draws=2)
    rep = run_null(s_text, cat, real, kind="random_text", draws=2, shared_cache=cache)
    draw_keys = set(cache.keys()) - real_keys
    assert real_keys and draw_keys
    assert {k.variant for k in real_keys} == {"real"}
    assert {k.variant for k in draw_keys} == {"random-text:0", "random-text:1"}
    docs = {(k.doc_id, k.eval_at) for k in real_keys}  # the same documents, under another variant
    assert docs == {(k.doc_id, k.eval_at) for k in draw_keys if k.variant == "random-text:0"}
    assert all(abs(d.estimate) < 1e6 for d in rep.draws_detail)  # no poisoned value reached a draw
    assert [d.statistic for d in rep.draws_detail] == [d.statistic for d in clean.draws_detail]


def test_shared_cache_is_serial_only(s_text, cat, real):
    with pytest.raises(QuantLabError, match="bad_option"):
        run_null(s_text, cat, real, kind="random_text", draws=2, workers=2,
                 shared_cache=MeasureCache(catalog_fingerprint(cat)))  # fmt: skip


# --- the booking and the draws ---------------------------------------------------------------------------------


def test_prepared_booking_equals_a_fresh_booking(s_excess, cat, real_excess):
    fast = _draw(s_excess, cat, real_excess, 1)
    slow = run_backtest(
        s_excess, cat, options=RunOptions(inputs=random_text_inputs(s_excess, cat, 1), **INTERNAL)
    )
    assert results_equal(fast.equity, slow.equity)
    assert fast.predictions == slow.predictions


def test_draws_are_internal(monkeypatch, s_excess, cat, real_excess):
    seen = []
    orig = nulls.run_backtest

    def spy(sheet_, catalog, *, options):
        seen.append(options)
        return orig(sheet_, catalog, options=options)

    monkeypatch.setattr(nulls, "run_backtest", spy)
    before = (real_excess.equity.copy(), dict(real_excess.predictions))
    rep = run_null(s_excess, cat, real_excess, kind="random_text", draws=2)
    assert len(seen) == 2
    for b, o in enumerate(seen):
        assert (o.ledger, o.statistic, o.lookahead, o.out_dir, o.replay) == (False, False, False, None, None)
        assert o.prepared is real_excess.prepared and o.measure_cache is True
        assert o.inputs.variant == f"random-text:{b}" and o.inputs.cache is None
    assert real_excess.equity.equals(before[0]) and real_excess.predictions == before[1]
    assert rep.reruns and rep.p_net is not None and rep.null_turnover_mean is not None


def test_draw_statistic_is_the_registered_t(s_text, cat, real):
    from quant_lab.backtest.inference import registered_inference, statistic_series

    rep = run_null(s_text, cat, real, kind="random_text", draws=2)
    r = _draw(s_text, cat, real, 1)
    inf = registered_inference(s_text, r, statistic_series(s_text, r, benchmark=None))
    assert rep.draws_detail[1].statistic == pytest.approx(inf.t, abs=1e-12)
    assert rep.draws_detail[1].label == "random-text:1"
    assert rep.kind == "random_text" and rep.status == "done" and rep.n_used == 2
    assert rep.observed == pytest.approx(registered_inference(s_text, real, real.statistic).t, abs=1e-12)


def test_draws_are_reproducible(s_text, cat, real):
    a = run_null(s_text, cat, real, kind="random_text", draws=2)
    b = run_null(s_text, cat, real, kind="random_text", draws=2)
    assert a.draws_detail == b.draws_detail
    assert len({d.statistic for d in a.draws_detail}) == 2  # draws differ from each other


@pytest.mark.slow
def test_workers_do_not_change_draws(s_text, cat, real):
    one = run_null(s_text, cat, real, kind="random_text", draws=4, workers=1)
    two = run_null(s_text, cat, real, kind="random_text", draws=4, workers=2)
    assert one.draws_detail == two.draws_detail and two.workers == 2 and one.p == two.p


@pytest.mark.slow
def test_workers_spawn(monkeypatch, s_text, cat, real):
    monkeypatch.setattr(nulls, "NULL_START_METHOD", "spawn")
    one = run_null(s_text, cat, real, kind="random_text", draws=2, workers=1)
    two = run_null(s_text, cat, real, kind="random_text", draws=2, workers=2)
    assert one.draws_detail == two.draws_detail


def test_one_entity_is_not_refused(cat):  # the identity refusal is the relabelling's, not the random text's
    s = sheet(TERMS, *SPAN, hypothesis=IC, universe={"static": {"entities": ["E01"]}},
              portfolio={"threshold": {"long_above": 0.0}})  # fmt: skip
    real = run_backtest(s, cat, options=RunOptions(ledger=False))
    rel = run_null(s, cat, real, kind="relabel", draws=2)
    assert rel.status == "refused" and "null_identity" in {x.code for x in rel.disclosures}
    rep = run_null(s, cat, real, kind="random_text", draws=2)
    assert rep.kind == "random_text" and rep.status == "done" and rep.n_used == 2


def test_price_sheet_has_no_random_text_leg():
    w = no_effect_world(6, 1, seed=1)
    rep = run_null(w.sheet, w.catalog, w.real(), kind="random_text", draws=5)
    assert rep.status == "not_run" and rep.draws_detail == [] and math.isnan(rep.p)
    assert {x.code for x in rep.disclosures} == {"random_text_not_applicable"}


def test_random_text_off_is_not_run(cat):
    s = sheet(
        TERMS, *SPAN, hypothesis=IC, evaluation={"lookahead_check": "off", "nulls": {"random_text": "off"}}
    )
    real = run_backtest(s, cat, options=RunOptions(ledger=False))
    rep = run_null(s, cat, real, kind="random_text", draws=5)
    assert rep.status == "not_run" and {x.code for x in rep.disclosures} == {"random_text_off"}


# --- checkpoint and status ------------------------------------------------------------------------------------


def test_checkpoint_lines(tmp_path, s_text, cat, real):
    seen = []
    a = run_null(s_text, cat, real, kind="random_text", draws=3, out_dir=tmp_path,
                 progress=lambda i, n: seen.append((i, n)))  # fmt: skip
    path = tmp_path / "nulls" / "random_text.jsonl"
    lines = path.read_text().splitlines()
    head, rows = json.loads(lines[0]), [json.loads(x) for x in lines[1:]]
    assert head["schema"] == nulls.NULL_CHECKPOINT_SCHEMA and head["kind"] == "random_text"
    assert len(rows) == 3 and [r["draw"] for r in rows] == [0, 1, 2]
    assert all(
        r["schema"] == nulls.NULL_DRAW_SCHEMA and r["label"] == f"random-text:{r['draw']}" for r in rows
    )
    assert all(r["seconds"] > 0 for r in rows)
    assert seen == [(1, 3), (2, 3), (3, 3)]
    st = read_status(tmp_path)  # no status before: done when the leg ends
    assert (st["state"], st["phase"], st["done"], st["total"]) == ("completed", "done", 3, 3)
    # a resume after a kill: draws 0 and 1 kept, draw 2 cut mid-line without its newline (a torn tail)
    path.write_text("\n".join(lines[:3]) + "\n" + lines[3][:12])
    calls = []
    orig = nulls._one_draw

    def counted(pl, b):
        calls.append(b)
        return orig(pl, b)

    import unittest.mock as um

    with um.patch.object(nulls, "_one_draw", counted):
        b = run_null(s_text, cat, real, kind="random_text", draws=3, out_dir=tmp_path)
    assert calls == [2] and b.draws_detail == a.draws_detail
    healed = path.read_text().splitlines()  # the torn tail was cut before the new line was appended
    assert len(healed) == 4 and all(json.loads(x) for x in healed)
    # a relabelling checkpoint is not a random-text one
    with pytest.raises(QuantLabError, match="bad_checkpoint"):
        run_null(s_text, cat, real, kind="relabel", draws=2, checkpoint=path)


def test_status_restored_after_the_leg(tmp_path, s_text, cat, real):
    write_status(tmp_path, "running", "lookahead", 2, 5)
    seen = []
    run_null(s_text, cat, real, kind="random_text", draws=2, out_dir=tmp_path,
             progress=lambda i, n: seen.append(read_status(tmp_path)["phase"]))  # fmt: skip
    assert seen == ["random_text", "random_text"]
    st = read_status(tmp_path)
    assert (st["state"], st["phase"], st["done"], st["total"]) == ("running", "lookahead", 2, 5)


def test_a_failing_draw_writes_failed_status(monkeypatch, tmp_path, s_text, cat, real):
    def boom(pl, b):
        raise RuntimeError(f"draw {b} broke in /home/x/y")

    monkeypatch.setattr(nulls, "_random_text_draw", boom)
    with pytest.raises(RuntimeError, match="draw 0 broke"):
        run_null(s_text, cat, real, kind="random_text", draws=2, out_dir=tmp_path)
    st = read_status(tmp_path)
    assert (st["state"], st["phase"], st["done"], st["total"]) == ("failed", "random_text", 0, 2)
    assert "draw 0 broke" in st["error"] and "/home" not in st["error"]


def test_checkpoint_head_carries_the_model_code_version(monkeypatch, tmp_path, s_text, cat, real):
    ck = tmp_path / "ck.jsonl"
    run_null(s_text, cat, real, kind="random_text", draws=1, checkpoint=ck)
    head = json.loads(ck.read_text().splitlines()[0])
    assert head["model_code_version"]["source_sha256"]
    monkeypatch.setattr(nulls, "model_code_version", lambda m: {"source_sha256": "other"})
    with pytest.raises(QuantLabError, match="bad_checkpoint"):
        run_null(s_text, cat, real, kind="random_text", draws=1, checkpoint=ck)


def test_unreadable_checkpoint_head_is_refused(tmp_path, s_text, cat, real):
    ck = tmp_path / "ck.jsonl"
    ck.write_text('{"schema": "quant-lab/null-chec\n')
    with pytest.raises(QuantLabError, match="bad_checkpoint"):
        run_null(s_text, cat, real, kind="random_text", draws=1, checkpoint=ck)


# --- a leg that would be void ---------------------------------------------------------------------------------


@pytest.fixture
def plugin_models(monkeypatch):
    """Two test models that declare text inputs: ``test.named_source`` (its source under ``source``) and
    ``test.reads_view`` (``text_source``, but it reads the view's documents and ignores the input services)."""
    from pydantic import BaseModel

    from quant_lab.backtest.models import ModelInfo, Prediction, base

    monkeypatch.setattr(base, "_REGISTRY", {k: dict(v) for k, v in base._REGISTRY.items()})

    class SourceP(BaseModel):
        source: str = "text"

    class TextP(BaseModel):
        text_source: str = "text"

    class _M:
        def __init__(self, params):
            self.params = params

        def fit(self, ctx, labels):
            return ""

        def predict(self, ctx):
            src = getattr(self.params, "source", None) or self.params.text_source
            n = {}
            for d in ctx.view.documents(src):
                n[d.entity.value] = n.get(d.entity.value, 0) + len(d.parts["text"])
            return Prediction({e: float(n.get(e, 0)) for e in ctx.universe})

    @base.model
    class NamedSource(_M):
        info = ModelInfo("test.named_source", "1", SourceP, 0, 0, ("documents",))

    @base.model
    class ReadsView(_M):
        info = ModelInfo("test.reads_view", "1", TextP, 0, 0, ("documents",))

    return NamedSource, ReadsView


def _plugin_sheet(name):
    return sheet({}, *SPAN, hypothesis=IC, signal={"model": {"name": name, "version": "1", "params": {}}})


def test_text_model_without_a_named_source_is_refused(plugin_models, cat):
    s = _plugin_sheet("test.named_source")
    real = run_backtest(s, cat, options=RunOptions(ledger=False))
    assert needs_random_text(s)
    with pytest.raises(QuantLabError, match="random_text_no_source"):
        run_null(s, cat, real, kind="random_text", draws=2)
    with pytest.raises(QuantLabError, match="random_text_no_source"):
        random_text_inputs(s, cat, 0)


def test_a_draw_equal_to_the_real_run_refuses_the_leg(plugin_models, cat):
    s = _plugin_sheet("test.reads_view")
    real = run_backtest(s, cat, options=RunOptions(ledger=False))
    rep = run_null(s, cat, real, kind="random_text", draws=3)
    assert rep.status == "refused" and math.isnan(rep.p) and len(rep.draws_detail) == 0 and rep.n_used == 0
    assert "null_identity" in {x.code for x in rep.disclosures}


@pytest.mark.slow
def test_a_refused_leg_does_not_depend_on_workers(plugin_models, cat):
    """Which identical draw finishes first under a pool is chance: the refused report names none of them, so
    the result is the same serial and with workers."""
    from quant_lab.backtest.evaluate import NullsBlock

    s = _plugin_sheet("test.reads_view")
    real = run_backtest(s, cat, options=RunOptions(ledger=False))
    one = run_null(s, cat, real, kind="random_text", draws=4, workers=1)
    two = run_null(s, cat, real, kind="random_text", draws=4, workers=2)
    assert one.status == two.status == "refused" and len(one.draws_detail) == len(two.draws_detail) == 0
    assert NullsBlock(None, one).to_dict(timings=False) == NullsBlock(None, two).to_dict(timings=False)


def test_draws_that_differ_are_checked_and_disclosed(s_text, cat, real):
    rep = run_null(s_text, cat, real, kind="random_text", draws=2)
    assert rep.status == "done" and not any(d.same_as_real for d in rep.draws_detail)


def test_a_named_vector_source_that_is_not_one_is_refused(cat):
    bad = {**EMB, "measure_params": {"part": "text", "vector_source": "text"}}  # a text source
    s = sheet(bad, *SPAN, hypothesis=IC)
    with pytest.raises(QuantLabError, match="bad_model_params") as e:
        random_text_inputs(s, cat, 0)
    assert "'text'" in str(e.value) and "vector source" in str(e.value)


def test_an_empty_pool_names_itself(cat):
    from quant_lab.sources.registry import Catalog
    from text_world import MemText

    empty = Catalog({"text": MemText([]), "mkt": cat.get("mkt"), "vec": cat.get("vec")})
    s = sheet(TERMS, *SPAN, hypothesis=IC)
    inp = random_text_inputs(s, empty, 0)
    with pytest.raises(QuantLabError, match="random_text_empty_pool") as e:
        inp.tokens("a b", "c1")
    assert "'text'" in str(e.value)


def test_null_draw_seconds_do_not_enter_equality(s_text, cat, real):
    d = run_null(s_text, cat, real, kind="random_text", draws=1).draws_detail[0]
    assert replace(d, seconds=d.seconds + 5.0) == d


# --- the pool and the combined p ------------------------------------------------------------------------------


def test_unigram_pool_unchanged_for_phase1(tmp_path):
    from collections import Counter

    from quant_lab.measures.base import default_tokenizer
    from text_world import MemText, doc

    a = MemText([doc("E01", real_t(1), "alpha beta beta"), doc("E02", real_t(2), "gamma")], name="a")
    b = MemText([doc("E01", real_t(3), "beta delta")], name="b")
    from quant_lab.sources.registry import Catalog

    c = Catalog({"a": a, "b": b})
    view = PointInTimeView(c, real_t(10))
    assert unigram_pool(view, ["a"]) == {"alpha": 1, "beta": 2, "gamma": 1}
    assert unigram_pool(view, ["b", "a"]) == {"alpha": 1, "beta": 3, "gamma": 1, "delta": 1}
    assert unigram_pool(view, []) is None
    assert unigram_pool(PointInTimeView(c, real_t(0)), ["a"]) is None  # nothing visible yet
    expected = Counter(t for ch in a.chunks() for t in default_tokenizer(ch.text))
    assert unigram_pool(view, ["a"]) == dict(expected)


def real_t(day: int):
    from datetime import UTC, datetime

    return datetime(2023, 1, 1 + day, 12, tzinfo=UTC)


def _rep(kind, status, p) -> NullReport:
    return NullReport(
        kind, status, "gross", 99, 99, 0, 1.0, None, p, None, 0.0, "positive", None, None, None, 0.0, 1, False
    )


def test_combined_null_p():  # both legs must pass, so the larger p
    assert combined_null_p(_rep("relabel", "done", 0.01), _rep("random_text", "done", 0.04)) == 0.04
    assert combined_null_p(_rep("relabel", "done", 0.03), _rep("random_text", "not_run", math.nan)) == 0.03
    assert math.isnan(
        combined_null_p(_rep("relabel", "done", 0.01), _rep("random_text", "refused", math.nan))
    )
    assert math.isnan(combined_null_p(_rep("relabel", "not_run", math.nan)))


def test_combined_null_p_reads_a_leg_with_a_net_bias_disclosure():
    """The legs compare on gross returns: a net-bias disclosure (anti-conservative or conservative) is information
    on the net p beside it and does not block the leg's p."""
    from dataclasses import replace

    from quant_lab.backtest.instruments import Disclosure

    anti = replace(_rep("relabel", "done", 0.01), disclosures=(Disclosure("null_net_anticonservative", "x"),))
    cons = replace(_rep("relabel", "done", 0.01), disclosures=(Disclosure("null_net_conservative", "x"),))
    assert combined_null_p(anti, _rep("random_text", "done", 0.02)) == 0.02
    assert combined_null_p(_rep("random_text", "done", 0.002), anti) == 0.01
    assert combined_null_p(cons, _rep("random_text", "done", 0.02)) == 0.02
