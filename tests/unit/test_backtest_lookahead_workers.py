"""The look-ahead test in several processes: the same report as in one, whatever a process can or cannot run."""

from __future__ import annotations

import os

import pytest
from pydantic import BaseModel
from test_backtest_lookahead import _full_world, _sheet

from quant_lab.backtest import lookahead as mod
from quant_lab.backtest import nulls
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.backtest.lookahead import RERUNS_PER_CUT, lookahead_test
from quant_lab.backtest.models import InputServices, ModelInfo, Prediction, model
from quant_lab.measures import base as measures_base
from quant_lab.measures import get_measure


class _NoParams(BaseModel):
    pass


class _LastClosePeek:
    """Reads the source past the view. Registered by a fixture, not on import: a started process has not run it."""

    info = ModelInfo("law_peek", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return "f"

    def predict(self, ctx):
        df = ctx.view._catalog.get("mkt").series("close").df
        last = df.groupby("entity")["known_at"].max()
        return Prediction({e: float(last[e].value) if e in last else 0.0 for e in ctx.universe})


@model
class _UsesAMeasure:
    """Known to a started process (registered on import), but not the measure it reads."""

    info = ModelInfo("law_measure", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return "f"

    def predict(self, ctx):
        value = get_measure("law.runtime").compute(None)
        return Prediction({e: value * i for i, e in enumerate(sorted(ctx.universe))})


@pytest.fixture(scope="module", autouse=True)
def _registered():
    model(_LastClosePeek)


@pytest.fixture(scope="module")
def clean():
    w = _full_world()
    s = _sheet(w)
    cat = w.catalog()
    return s, cat, run_backtest(s, cat)


@pytest.fixture(scope="module")
def peeking():
    w = _full_world()
    s = _sheet(w, "law_peek")
    cat = w.catalog()
    real = run_backtest(s, cat)
    return s, cat, real, lookahead_test(s, cat, real).to_dict()


@pytest.fixture
def here(monkeypatch):
    """The reruns this process ran itself."""
    ran = []
    real = mod._cut_failures

    def spy(job, j, which):
        ran.append((os.getpid(), j, which))
        return real(job, j, which)

    monkeypatch.setattr(mod, "_cut_failures", spy)
    return ran


@pytest.mark.parametrize("name", ["momentum", "law_peek"])
def test_a_run_does_not_depend_on_workers(monkeypatch, name):
    seen = []
    real = mod.lookahead_test
    monkeypatch.setattr(mod, "lookahead_test", lambda *a, **k: seen.append(k["workers"]) or real(*a, **k))
    w = _full_world()
    s = _sheet(w, name, evaluation={})
    one, four = (run_backtest(s, w.catalog(), options=RunOptions(workers=n)) for n in (1, 4))
    assert seen == [1, 4]
    assert one.lookahead.to_dict() == four.lookahead.to_dict()
    assert one.lookahead.status == ("passed" if name == "momentum" else "failed")
    assert [x.hash for x in one.journal] == [x.hash for x in four.journal]
    assert one.disclosures == four.disclosures and one.equity_parquet == four.equity_parquet


def test_every_rerun_leaves_this_process(clean, here):
    s, cat, real = clean
    steps = []
    rep = lookahead_test(s, cat, real, workers=4, progress=lambda d, n: steps.append((d, n)))
    total = RERUNS_PER_CUT * len(rep.tested)
    assert rep.status == "passed" and here == []  # a forked process appends to its own copy
    assert steps == [(i, total) for i in range(total + 1)]


@pytest.mark.slow
def test_started_processes_run_a_model_they_know(monkeypatch, clean, here):
    monkeypatch.setattr(nulls, "NULL_START_METHOD", "spawn")
    s, cat, real = clean
    assert lookahead_test(s, cat, real, workers=2).to_dict() == lookahead_test(s, cat, real).to_dict()
    assert len(here) == RERUNS_PER_CUT * 3  # the second call's only


@pytest.mark.slow
def test_a_model_a_started_process_does_not_know_runs_here(monkeypatch, peeking, here):
    monkeypatch.setattr(nulls, "NULL_START_METHOD", "spawn")
    s, cat, real, want = peeking
    assert lookahead_test(s, cat, real, workers=2).to_dict() == want and want["status"] == "failed"
    assert not any(f["field"] == "error" for f in want["failures"])
    assert len(here) == RERUNS_PER_CUT * 3


@pytest.mark.slow
def test_a_failure_only_a_started_process_sees_is_not_kept(monkeypatch, here):
    """A measure registered at run time (in ``main()`` or a notebook) is missing in a started process: its reruns
    raise there and pass here, so the clean run must read ``passed``."""

    class Runtime:
        def compute(self, ctx):
            return 1.0

    monkeypatch.setitem(measures_base._REGISTRY, "law.runtime", Runtime())
    monkeypatch.setattr(nulls, "NULL_START_METHOD", "spawn")
    w = _full_world()
    s = _sheet(w, "law_measure")
    cat = w.catalog()
    real = run_backtest(s, cat)
    steps = []
    rep = lookahead_test(s, cat, real, workers=2, progress=lambda d, n: steps.append(d))
    assert rep.status == "passed", rep.failures
    ran = [x[1:] for x in here]
    assert {(j, which) for j in rep.tested for which in ("truncated", "future")} <= set(ran)
    assert len(ran) == len(set(ran)) and steps == list(range(RERUNS_PER_CUT * 3 + 1))


def test_an_input_that_cannot_be_sent_runs_here(monkeypatch, clean, here):
    monkeypatch.setattr(nulls, "NULL_START_METHOD", "spawn")
    s, cat, real = clean
    steps = []
    rep = lookahead_test(s, cat, real, workers=2, inputs=lambda: InputServices(),
                         progress=lambda d, n: steps.append(d))  # fmt: skip
    assert rep.status == "passed" and len(here) == RERUNS_PER_CUT * 3
    assert steps == list(range(RERUNS_PER_CUT * 3 + 1))


def _dies(j, which):
    if which == "booking":
        os._exit(1)
    return mod._cut_failures(mod._G["job"], j, which)


def test_reruns_of_a_process_that_died_run_here(monkeypatch, peeking, here):
    monkeypatch.setattr(mod, "_worker_cut", _dies)
    s, cat, real, want = peeking
    steps = []
    rep = lookahead_test(s, cat, real, workers=2, progress=lambda d, n: steps.append(d))
    assert rep.to_dict() == want and here
    assert steps == list(range(RERUNS_PER_CUT * 3 + 1))


def test_an_error_of_the_caller_is_raised(clean):
    s, cat, real = clean

    def progress(done, total):
        if done:
            raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        lookahead_test(s, cat, real, workers=2, progress=progress)
