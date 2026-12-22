"""The null runner across its three kinds: the status it leaves in a run directory (after a failed or killed leg),
the checkpoint head bound to the real predictions, per-draw checkpointing in the pool, the run lock, and the
disclosure of a non-zero threshold."""

from __future__ import annotations

import json
import os
import sys

import pytest

from null_world import no_effect_world
from quant_lab.backtest import Prediction, RunOptions, nulls, run_backtest
from quant_lab.backtest.jobs import LOCK_FILE, read_status, run_lock, write_status
from quant_lab.backtest.nulls import NULL_CHECKPOINT_SCHEMA, run_null
from quant_lab.errors import QuantLabError
from text_world import TERMS, panel_catalog, panel_data, sheet

EXCESS = {"quantity": "excess_return", "direction": "greater"}
IC = {"quantity": "signal_link", "direction": "greater"}
SPAN = ("2023-03-01", "2024-06-30")


@pytest.fixture(scope="module")
def ic6():
    w = no_effect_world(6, 2, seed=21, churn=0.2)
    return w, w.real()


@pytest.fixture(scope="module")
def excess8():
    w = no_effect_world(8, 1, seed=31, cost_bp=10.0, hypothesis=EXCESS)
    return w, w.real()


@pytest.fixture(scope="module")
def text(tmp_path_factory):
    cat = panel_catalog(panel_data(tmp_path_factory.mktemp("panel")))
    s = sheet(TERMS, *SPAN, hypothesis=IC)
    return s, cat, run_backtest(s, cat, options=RunOptions(ledger=False))


def _other_real(sheet_, catalog, real):
    """A real run of the same sheet on the same data and code, with other predictions (a replay)."""
    replay = {}
    for d, p in real.predictions.items():
        sc = dict(p.scores)
        for e in list(sc)[:1]:
            sc[e] = sc[e] + 1.0
        replay[d] = Prediction(sc)
    return run_backtest(
        sheet_, catalog, options=RunOptions(replay=replay, prepared=real.prepared, ledger=False)
    )


def _status(d):
    st = read_status(d)
    return st["state"], st["phase"], st["done"], st["total"]


# --- the status a leg leaves ----------------------------------------------------------------------------------


def test_rerun_after_a_failed_leg_is_not_failed(tmp_path, monkeypatch, ic6):
    w, real = ic6
    orig = nulls._shift_draw

    def boom(pl, b):
        raise RuntimeError("offset broke")

    monkeypatch.setattr(nulls, "_shift_draw", boom)
    with pytest.raises(RuntimeError):
        run_null(w.sheet, w.catalog, real, kind="time_shift", out_dir=tmp_path)
    assert _status(tmp_path)[:2] == ("failed", "time_shift")
    monkeypatch.setattr(nulls, "_shift_draw", orig)
    rep = run_null(w.sheet, w.catalog, real, kind="time_shift", out_dir=tmp_path)
    assert rep.status in ("done", "not_enough_data") and _status(tmp_path)[:2] == ("completed", "done")


def test_resume_after_a_killed_leg_is_not_running(tmp_path, ic6):
    w, real = ic6
    write_status(tmp_path, "running", "time_shift", 3, 50)  # a leg killed after 3 of 50 offsets
    run_null(w.sheet, w.catalog, real, kind="time_shift", out_dir=tmp_path)
    assert _status(tmp_path)[:2] == ("completed", "done")


def test_an_earlier_status_of_another_phase_is_restored(tmp_path, ic6):
    w, real = ic6
    write_status(tmp_path, "completed", "done", 7, 7)
    run_null(w.sheet, w.catalog, real, kind="time_shift", out_dir=tmp_path)
    assert _status(tmp_path) == ("completed", "done", 7, 7)


# --- the head binds the real predictions, for every kind ------------------------------------------------------


def test_relabel_head_binds_the_real_predictions(tmp_path, excess8):
    w, real = excess8
    ck = tmp_path / "n.jsonl"
    run_null(w.sheet, w.catalog, real, kind="relabel", draws=1, checkpoint=ck)
    with pytest.raises(QuantLabError, match="bad_checkpoint"):
        run_null(
            w.sheet, w.catalog, _other_real(w.sheet, w.catalog, real), kind="relabel", draws=1, checkpoint=ck
        )


def test_time_shift_head_binds_the_real_predictions(tmp_path, ic6):
    w, real = ic6
    ck = tmp_path / "n.jsonl"
    run_null(w.sheet, w.catalog, real, kind="time_shift", checkpoint=ck)
    assert json.loads(ck.read_text().splitlines()[0])["schema"] == NULL_CHECKPOINT_SCHEMA
    with pytest.raises(QuantLabError, match="bad_checkpoint"):
        run_null(w.sheet, w.catalog, _other_real(w.sheet, w.catalog, real), kind="time_shift", checkpoint=ck)


def test_random_text_head_binds_the_real_predictions(tmp_path, text):
    s, cat, real = text
    ck = tmp_path / "n.jsonl"
    run_null(s, cat, real, kind="random_text", draws=1, checkpoint=ck)
    with pytest.raises(QuantLabError, match="bad_checkpoint"):
        run_null(s, cat, _other_real(s, cat, real), kind="random_text", draws=1, checkpoint=ck)


def test_schema_does_not_collide_with_the_study_checkpoint():
    from quant_lab.stats import random_null

    assert NULL_CHECKPOINT_SCHEMA == "quant-lab/backtest-null-checkpoint/v1"
    assert NULL_CHECKPOINT_SCHEMA not in json.dumps({k: str(v) for k, v in vars(random_null).items()})


@pytest.mark.parametrize("kind", ["time_shift", "random_text"])
def test_malformed_draw_lines_refused_for_every_kind(tmp_path, kind, ic6, text):
    if kind == "time_shift":
        w, real = ic6
        args, kw = (w.sheet, w.catalog, real), {}
    else:
        args, kw = text, {"draws": 2}
    ck = tmp_path / "n.jsonl"
    run_null(*args, kind=kind, checkpoint=ck, **kw)
    good = ck.read_text().splitlines()
    x = json.loads(good[1])
    for bad in ({k: v for k, v in x.items() if k != "estimate"}, dict(x, extra=1), dict(x, label=7)):
        ck.write_text("\n".join([good[0], json.dumps(bad)]) + "\n")
        with pytest.raises(QuantLabError, match="bad_checkpoint"):
            run_null(*args, kind=kind, checkpoint=ck, **kw)


# --- the pool checkpoints each draw as it finishes ------------------------------------------------------------


class _Stop(Exception):
    pass


def test_pool_checkpoints_each_finished_draw(tmp_path, excess8):
    """With workers=2, an interruption after k draws leaves k draw lines: a finished draw reaches the checkpoint
    when it finishes, not with its chunk."""
    w, real = excess8
    ck = tmp_path / "n.jsonl"
    k = 3

    def progress(done, total):
        if done == k:
            raise _Stop

    with pytest.raises(_Stop):
        run_null(
            w.sheet, w.catalog, real, kind="relabel", draws=40, workers=2, checkpoint=ck, progress=progress
        )
    assert len(ck.read_text().splitlines()) == 1 + k


def test_a_finished_draw_is_written_before_a_slower_earlier_one(tmp_path, monkeypatch, excess8):
    """Rerun kinds hand the pool one draw at a time and take them as they complete: a slow draw 0 does not hold
    back the lines of the draws that finish before it. The report is still ordered by draw."""
    import time

    w, real = excess8
    orig = nulls._one_draw

    def slow_first(pl, b):
        if b == 0:
            time.sleep(3.0)
        return orig(pl, b)

    monkeypatch.setattr(nulls, "_one_draw", slow_first)  # a forked worker inherits it
    ck = tmp_path / "n.jsonl"
    rep = run_null(w.sheet, w.catalog, real, kind="relabel", draws=4, workers=2, checkpoint=ck)
    first = json.loads(ck.read_text().splitlines()[1])
    assert first["draw"] != 0
    assert [d.draw for d in rep.draws_detail] == [0, 1, 2, 3]
    monkeypatch.setattr(nulls, "_one_draw", orig)
    assert rep.draws_detail == run_null(w.sheet, w.catalog, real, kind="relabel", draws=4).draws_detail


# --- the run lock ---------------------------------------------------------------------------------------------


def test_out_dir_takes_the_run_lock(tmp_path, ic6):
    w, real = ic6
    with run_lock(tmp_path):
        with pytest.raises(QuantLabError, match="run_in_progress"):
            run_null(w.sheet, w.catalog, real, kind="time_shift", out_dir=tmp_path)
        rep = run_null(w.sheet, w.catalog, real, kind="time_shift", out_dir=tmp_path, lock_held=True)
    assert rep.kind == "time_shift" and not (tmp_path / ".run.lock").exists()


# --- a non-zero threshold -------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["relabel", "time_shift"])
def test_non_zero_threshold_disclosed(kind):
    hyp = {**EXCESS, "threshold": 0.0001}
    w = no_effect_world(6, 2, seed=33, hypothesis=hyp)
    real = w.real()
    rep = run_null(w.sheet, w.catalog, real, kind=kind, **({"draws": 2} if kind == "relabel" else {}))
    d = {x.code: x for x in rep.disclosures}
    assert "0.0001" in d["null_tests_zero_not_threshold"].message
    w0 = no_effect_world(6, 2, seed=33, hypothesis=EXCESS)
    rep0 = run_null(w0.sheet, w0.catalog, w0.real(), kind=kind, **({"draws": 2} if kind == "relabel" else {}))
    assert "null_tests_zero_not_threshold" not in {x.code for x in rep0.disclosures}


_FORK_PARENT = r"""
import os, sys, time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from quant_lab.backtest import nulls
from quant_lab.backtest.jobs import run_lock

def hold(_):
    time.sleep(120)

with run_lock(sys.argv[1]):
    ex = ProcessPoolExecutor(2, mp_context=mp.get_context("fork"), initializer=nulls._init, initargs=(None,))
    fs = [ex.submit(hold, i) for i in range(2)]
    time.sleep(1.0)
    print(" ".join(str(p) for p in ex._processes), flush=True)
    time.sleep(120)
"""


def _alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(") ")[-1][:1] not in ("Z", "X")
    except OSError:
        return False


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="fork workers on Linux only")
def test_a_killed_parent_does_not_leave_the_lock_to_its_workers(tmp_path):
    """Forked workers do not keep the run lock: after the parent is killed (SIGKILL, no cleanup), the lock is free
    within seconds, and the orphaned workers exit on their own."""
    import signal
    import subprocess
    import time

    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    parent = subprocess.Popen([sys.executable, "-c", _FORK_PARENT, str(tmp_path)], stdout=subprocess.PIPE,
                              env=env, text=True)  # fmt: skip
    pids: list[int] = []
    try:
        pids = [int(x) for x in parent.stdout.readline().split()]
        assert len(pids) == 2
        with pytest.raises(QuantLabError, match="run_in_progress"), run_lock(tmp_path):
            pass
        parent.send_signal(signal.SIGKILL)
        parent.wait(10)
        deadline = time.monotonic() + 5.0
        while True:
            try:
                with run_lock(tmp_path):
                    break
            except QuantLabError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.1)
        deadline = time.monotonic() + 5.0
        while any(_alive(p) for p in pids) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not any(_alive(p) for p in pids)
    finally:
        parent.kill()
        for p in pids:
            if _alive(p):
                os.kill(p, signal.SIGKILL)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_forked_child_closes_its_copy_of_the_lock(tmp_path):
    """The child of a fork made while the lock is held has no copy of its descriptor (the lock stays the
    parent's): a worker that outlives its parent cannot keep the directory locked, watchdog or not."""
    from quant_lab.backtest import jobs

    with run_lock(tmp_path):
        (fd,) = jobs._HELD_LOCKS
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:  # the child: report whether the descriptor is still open, then leave without cleanup
            try:
                os.fstat(fd)
                kept = b"1"
            except OSError:
                kept = b"0"
            os.write(w, kept + (b"1" if jobs._HELD_LOCKS else b"0"))
            os._exit(0)
        os.close(w)
        out = os.read(r, 2)
        os.close(r)
        os.waitpid(pid, 0)
        assert out == b"00"
        with pytest.raises(QuantLabError, match="run_in_progress"), run_lock(tmp_path):
            pass
    assert not jobs._HELD_LOCKS


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_leaving_the_lock_block_keeps_the_parents_lock(tmp_path):
    """A child forked inside ``run_lock`` that unwinds the block (not a pool worker, which ends with ``os._exit``)
    neither removes the lock file nor closes a descriptor of the parent's: the parent still holds the directory."""
    with run_lock(tmp_path):
        pid = os.fork()
        if pid == 0:  # the child leaves the with block below, then ends without running the parent's code
            child = True
        else:
            child = False
            os.waitpid(pid, 0)
            assert (tmp_path / LOCK_FILE).exists()
            with pytest.raises(QuantLabError, match="run_in_progress"), run_lock(tmp_path):
                pass
    if child:
        os._exit(0)


# --- null draws that go bankrupt -----------------------------------------------------------------------------


def test_null_draws_bankrupt_counted():  # the real run never goes bankrupt; draws that short C do
    import math

    from backtest_world import crash_universe_world

    s, cat, real = crash_universe_world(jump_row=60)
    assert real.bankruptcy is None
    rep = run_null(s, cat, real, kind="relabel", draws=20)
    disc = {d.code: d for d in rep.disclosures}
    bankrupt = [d for d in rep.draws_detail if d.bankrupt is not None]
    assert rep.status == "done" and rep.n_used == 20 and rep.n_nan == 0
    assert bankrupt and disc["null_draws_bankrupt"].count == len(bankrupt)
    assert all(d.bankrupt == "truncated" and math.isfinite(d.statistic) for d in bankrupt)  # 61 sessions: a t
    assert rep.to_dict()["draws_detail"][bankrupt[0].draw]["bankrupt"] == "truncated"


_WORST = {"greater": -float("inf"), "less": float("inf"), "two_sided": 0.0}


@pytest.mark.parametrize("direction", ["greater", "less", "two_sided"])
def test_early_bankrupt_draw_is_the_worst_value(direction):  # bankrupt at its 4th session: no t
    from backtest_world import crash_universe_world

    s, cat, real = crash_universe_world(jump_row=3, direction=direction)
    rep = run_null(s, cat, real, kind="relabel", draws=20)
    early = [d for d in rep.draws_detail if d.bankrupt == "no_t"]
    assert early and rep.n_nan == 0 and rep.n_used == rep.draws == 20
    for d in early:
        assert d.statistic == _WORST[direction] and d.statistic_gross == _WORST[direction]
    assert {d.code: d for d in rep.disclosures}["null_draws_bankrupt"].count == len(early)
    others = [
        d.statistic for d in rep.draws_detail if d.bankrupt != "no_t"
    ]  # by hand: the early ones never count
    obs = rep.observed
    if direction == "greater":
        k = sum(1 for x in others if x >= obs)
    elif direction == "less":
        k = sum(1 for x in others if x <= obs)
    else:
        k = sum(1 for x in others if abs(x) >= abs(obs))
    assert rep.p == pytest.approx((1 + k) / (1 + 20), rel=1e-12)
    json.dumps(rep.to_dict(), allow_nan=False)


def test_early_bankrupt_draw_survives_the_checkpoint(tmp_path):
    from backtest_world import crash_universe_world

    s, cat, real = crash_universe_world(jump_row=3)
    path = tmp_path / "relabel.jsonl"
    first = run_null(s, cat, real, kind="relabel", draws=20, checkpoint=path)
    again = run_null(s, cat, real, kind="relabel", draws=20, checkpoint=path)
    assert [d.statistic for d in again.draws_detail] == [d.statistic for d in first.draws_detail]
    assert again.p == first.p and again.n_nan == 0


def test_continue_keeps_an_early_bankrupt_draw_out_of_the_p():  # the earlier behaviour, flagged
    import math

    from backtest_world import crash_universe_world

    s, cat, real = crash_universe_world(jump_row=3, on_bankrupt="continue")
    rep = run_null(s, cat, real, kind="relabel", draws=20)
    flagged = [d for d in rep.draws_detail if d.bankrupt is not None]
    assert flagged and all(d.bankrupt == "continued" for d in flagged)
    assert all(not math.isinf(d.statistic) for d in rep.draws_detail)
    assert {d.code: d for d in rep.disclosures}["null_draws_bankrupt"].count == len(flagged)


def test_null_revision_is_2():
    assert nulls.NULL_REVISION == 2


def test_time_shift_on_a_bankrupt_real_run():  # the scored span stops at the bankruptcy session
    from backtest_world import levered_crash_world

    r = levered_crash_world().run()
    rep = run_null(r.result_inputs["sheet"], r.result_inputs["catalog"], r, kind="time_shift")
    disc = {d.code: d for d in rep.disclosures}
    assert rep.status == "not_enough_data" and rep.n_independent == 1 and not rep.draws_detail
    assert disc["shift_span"].count == 30  # the decisions from the bankruptcy session's close on
