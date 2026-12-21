"""The search ledger: locked, hash-chained, an entry at start, stored statistic series, counts and trials."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import socket
import sys
import time
from dataclasses import dataclass
from datetime import date
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from backtest_world import World
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.backtest.models import ModelInfo, Prediction, model
from quant_lab.backtest.search import (
    COMMON_DATES_MIN,
    LEDGER_SCHEMA,
    SearchLedger,
    _locked,
    check_ledger,
    effective_trials,
    ledger_prefix,
    resolve_ledger,
    rho_bar_matrix,
    search_counts,
)
from quant_lab.backtest.sheet import sheet_hash
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.stats.sharpe import deflated_sharpe, psr, sharpe_moments

CAL = TradingCalendar("XNYS")
DAYS = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 3, 29))


@dataclass(frozen=True)
class Stat:
    quantity: str
    frequency: str
    dates: tuple
    values: np.ndarray
    benchmark: str | None = None


def world(entities=("A", "B")) -> World:
    w = World(entities, start=DAYS[0], end=DAYS[-1])
    for i, e in enumerate(entities):
        p = 100.0
        for k, d in enumerate(DAYS):
            p *= 1.0 + 0.001 * (i + 1) * (1 if k % 3 else -1)
            w.price(e, d, p)
    return w


def run_sheet(w: World, **over):
    d = {
        "signal": {"model": {"name": "constant", "version": "1", "params": {}}},
        "portfolio": {"score": {}, "long_only": True},
        "schedule": {"weekly": "tue"},
        "evaluation": {"lookahead_check": "off"},
    }
    d.update(over)
    return w.sheet(**d)


def sheet(seed=0, family=None, hypothesis=None, evaluation=None):
    """A parsed sheet; ``seed`` makes a distinct variant."""
    return run_sheet(world(), seed=seed, family=family, hypothesis=hypothesis,
                     evaluation=evaluation or {"lookahead_check": "off"})  # fmt: skip


def alpha(entity="A"):
    return {
        "quantity": "alpha",
        "benchmark": {"instrument": "stock", "entity": entity},
        "direction": "greater",
    }


DATES = tuple(pd.bdate_range("2010-01-01", periods=600).date)


def record(led: SearchLedger, s, values, *, dates=DATES, quantity=None, frequency="session", kind="run",
           returns=None) -> str:  # fmt: skip
    """A start and a completion with a synthetic statistic series; returns the run id."""
    q = quantity or (s.hypothesis.quantity if s.hypothesis is not None else "excess_return")
    rid = led.start(s, data_fingerprint="fp", model_code_version={"source_sha256": "x"}, kind_of_run=kind)
    vals = np.asarray(values, dtype=float)
    r = returns if returns is not None else pd.Series(vals, index=list(dates[: vals.size]))
    led.complete(rid, returns=r, statistic=Stat(q, frequency, tuple(dates[: vals.size]), vals))
    return rid


def codes(ds):
    return [x.code for x in ds]


# --- the engine hook ------------------------------------------------------------------------------------


class _NoParams(__import__("pydantic").BaseModel):
    pass


class _Seen:
    entries: ClassVar[list] = []
    fail_at: int | None = None
    calls = 0


@model
class _LedgerSpy:
    info = ModelInfo("test_ledger_spy", "1", _NoParams, 0, 0, ())

    def __init__(self, params):
        pass

    def fit(self, ctx, labels):
        return ""

    def predict(self, ctx):
        if _Seen.calls == 0:
            _Seen.entries.append(SearchLedger().entries())
        if _Seen.fail_at is not None and _Seen.calls == _Seen.fail_at:
            _Seen.calls += 1
            raise RuntimeError("the model broke")
        _Seen.calls += 1
        return Prediction({e: 1.0 for e in ctx.universe})


@pytest.fixture
def spy():
    _Seen.entries, _Seen.fail_at, _Seen.calls = [], None, 0
    yield _Seen
    _Seen.entries, _Seen.fail_at, _Seen.calls = [], None, 0


def spy_sheet(**over):
    return run_sheet(
        world(), signal={"model": {"name": "test_ledger_spy", "version": "1", "params": {}}}, **over
    )


def test_start_entry_is_written_before_the_first_decision(spy):
    res = run_backtest(spy_sheet(), world().catalog())
    seen = spy.entries[0]
    assert [e.kind for e in seen] == ["start"] and seen[-1].run_id == res.ledger["run_id"]
    assert [e.kind for e in SearchLedger().entries()] == ["start", "complete"]
    assert res.ledger["recorded"] and res.ledger["prefix_hash"] == SearchLedger().entries()[-1].hash


def test_killed_run_counts_without_series(spy, tmp_path):
    spy.fail_at = 5
    s = spy_sheet()
    with pytest.raises(RuntimeError):
        run_backtest(s, world().catalog())
    led = SearchLedger()
    entries = led.entries()
    assert [e.kind for e in entries] == ["start", "fail"] and entries[-1].error_code == "RuntimeError"
    c = search_counts(entries, s)
    assert c.ledger_runs == 1 and c.killed_or_failed == 1
    killed = led.start(sheet(seed=3), data_fingerprint="fp", model_code_version={})  # no completion: killed
    s2 = sheet(seed=1)
    rid = record(led, s2, np.random.default_rng(0).normal(size=300))
    t = effective_trials(led.entries(), s2, current_run_id=rid, path=led.path)
    assert t.n == 3 and t.n_comparable == 1 and t.n_eff == 3.0 and t.not_comparable == {"no_series": 2}
    assert search_counts(led.entries(), s2).killed_or_failed == 2 and killed


def test_rerun_of_a_hash_is_a_run_not_a_variant():
    w = world()
    s = run_sheet(w)
    a, b = run_backtest(s, w.catalog()), run_backtest(s, w.catalog())
    assert a.ledger["run_id"] != b.ledger["run_id"]
    c = search_counts(SearchLedger().entries(), s)
    assert (c.ledger_runs, c.ledger_variants, c.killed_or_failed) == (2, 1, 0)


def test_evaluation_only_edit_adds_a_variant():  # Decision 18
    s1 = sheet()
    s2 = sheet(evaluation={"lookahead_check": "off", "nulls": {"draws": 20}})
    assert sheet_hash(s1) != sheet_hash(s2)
    led = SearchLedger()
    record(led, s1, np.ones(10))
    rid = record(led, s2, np.ones(10))
    c = search_counts(ledger_prefix(led.entries(), rid), s2)
    assert (c.ledger_runs, c.ledger_variants) == (2, 2)


def test_family_narrows_and_both_counts_shown():
    led = SearchLedger()
    rng = np.random.default_rng(1)
    for k in range(3):
        record(led, sheet(seed=k), rng.normal(size=50))
    sx = sheet(seed=10, family="x")
    record(led, sheet(seed=11, family="x"), rng.normal(size=50))
    record(led, sx, rng.normal(size=50))
    record(led, sx, rng.normal(size=50))
    c = search_counts(led.entries(), sx)
    assert c.family == "x" and (c.family_runs, c.family_variants) == (3, 2)
    assert (c.ledger_runs, c.ledger_variants) == (6, 5) and c.family_variants < c.ledger_variants
    assert c.first_entry_at == led.entries()[0].at
    t = effective_trials(led.entries(), sx, current_run_id=led.entries()[-1].run_id, path=led.path)
    assert t.n == 2
    whole = search_counts(led.entries(), sheet(seed=0))
    assert whole.family is None and whole.family_runs == whole.ledger_runs == 6


def test_rho_bar_uses_statistic_series_not_returns():
    """Two alpha variants share a beta: returns correlate about 0.9, the residual statistic about 0."""
    rng = np.random.default_rng(2)
    bench = rng.normal(0, 0.01, 600)
    led = SearchLedger()
    rids = []
    for k in range(2):
        resid = rng.normal(0, 0.0033, 600)
        rets = pd.Series(1.0 * bench + resid, index=list(DATES))
        rids.append(record(led, sheet(seed=k, hypothesis=alpha()), resid, returns=rets))
    df = [pd.read_parquet(led.path / "series" / f"{r}.parquet") for r in rids]
    assert np.corrcoef(df[0]["attribution_return"], df[1]["attribution_return"])[0, 1] > 0.85
    t = effective_trials(
        led.entries(), sheet(seed=1, hypothesis=alpha()), current_run_id=rids[1], path=led.path
    )
    assert t.n_comparable == 2 and t.pairs_used == 1 and t.rho_bar < 0.1 and t.n_eff > 1.9


def test_pairs_need_252_common_dates():
    """Fewer than COMMON_DATES_MIN common dates: no pair, rho_bar 0, every variant independent."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=600)
    led = SearchLedger()
    record(led, sheet(seed=0), x[:400], dates=DATES[:400])
    rid = record(led, sheet(seed=1), x[200:], dates=DATES[200:])  # 200 common dates, identical values
    t = effective_trials(led.entries(), sheet(seed=1), current_run_id=rid, path=led.path)
    assert COMMON_DATES_MIN == 252
    assert t.pairs_used == 0 and t.rho_bar == 0.0 and t.n_eff == 2.0 and not t.rho_clipped


def test_negative_correlation_is_clipped():
    x = np.random.default_rng(4).normal(size=300)
    led = SearchLedger()
    record(led, sheet(seed=0), x)
    rid = record(led, sheet(seed=1), -x)
    t = effective_trials(led.entries(), sheet(seed=1), current_run_id=rid, path=led.path)
    assert t.rho_bar == 0.0 and t.rho_clipped and t.pairs_used == 1 and t.n_eff == 2.0


def test_non_comparable_variants_are_independent():
    x = np.random.default_rng(5).normal(size=300)
    led = SearchLedger()
    record(led, sheet(seed=0, hypothesis=alpha("B")), x)  # another benchmark
    hyp = {
        "quantity": "active_return",
        "benchmark": {"instrument": "stock", "entity": "A"},
        "direction": "greater",
    }
    record(led, sheet(seed=1, hypothesis=hyp), x)  # another quantity
    s = sheet(seed=2, hypothesis=alpha("A"))
    rid = record(led, s, x)
    t = effective_trials(led.entries(), s, current_run_id=rid, path=led.path)
    assert t.not_comparable == {"benchmark": 1, "quantity": 1} and t.n == 3 and t.n_comparable == 1
    assert t.n_eff == 3.0 and t.trial_sharpe_var is None


def test_frequency_and_currency_split_comparability():
    x = np.random.default_rng(6).normal(size=300)
    led = SearchLedger()
    record(led, sheet(seed=0), x, frequency="decision")
    s = sheet(seed=1)
    rid = record(led, s, x)
    assert effective_trials(led.entries(), s, current_run_id=rid, path=led.path).not_comparable == {
        "frequency": 1
    }


def _writer(path: str, k: int, n: int) -> None:
    led = SearchLedger(path)
    s = sheet(seed=k)
    for i in range(n):
        record(led, s, np.arange(5, dtype=float) + i)


def test_concurrent_writers_keep_the_chain(tmp_path):
    """Review Focus 3: two processes, 20 runs each (start and complete), interleaved under the lock."""
    ctx = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
    procs = [ctx.Process(target=_writer, args=(str(tmp_path), k, 20)) for k in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
        assert p.exitcode == 0
    chk = check_ledger(tmp_path)
    assert chk.ok and chk.chain and chk.series_hashes and chk.n_entries == 80, chk.detail
    entries = SearchLedger(tmp_path).entries()
    assert search_counts(entries, sheet()).ledger_runs == 40


def test_lock_held_gives_ledger_locked(tmp_path):
    led = SearchLedger(tmp_path, lock_timeout=0.05)
    with _locked(tmp_path):
        t0 = time.monotonic()
        with pytest.raises(QuantLabError, match="ledger_locked"):
            led.start(sheet(), data_fingerprint="fp", model_code_version={})
        assert time.monotonic() - t0 < 5
    led.start(sheet(), data_fingerprint="fp", model_code_version={})  # released
    assert len(led.entries()) == 1


class _FakeMsvcrt:
    """``msvcrt.locking`` stand-in: one byte per file, refused while held (by inode)."""

    LK_NBLCK, LK_UNLCK = 2, 0

    def __init__(self):
        self.held: set[int] = set()
        self.calls: list[int] = []

    def locking(self, fd, mode, nbytes):
        assert nbytes == 1 and os.lseek(fd, 0, os.SEEK_CUR) == 0
        self.calls.append(mode)
        ino = os.fstat(fd).st_ino
        if mode == self.LK_NBLCK:
            if ino in self.held:
                raise OSError("locked")
            self.held.add(ino)
        else:
            self.held.discard(ino)


def test_windows_lock_fallback(tmp_path, monkeypatch):
    from quant_lab.backtest import search

    fake = _FakeMsvcrt()
    monkeypatch.setattr(search, "_WINDOWS", True)
    monkeypatch.setitem(sys.modules, "msvcrt", fake)
    led = SearchLedger(tmp_path, lock_timeout=0.05)
    rid = record(led, sheet(), np.ones(4))
    assert fake.calls and set(fake.calls) == {fake.LK_NBLCK, fake.LK_UNLCK} and not fake.held
    with _locked(tmp_path), pytest.raises(QuantLabError, match="ledger_locked"):
        led.fail(rid, "x")
    assert check_ledger(tmp_path).ok


def test_tampered_entry_breaks_the_chain(tmp_path):
    led = SearchLedger(tmp_path)
    for k in range(3):
        record(led, sheet(seed=k), np.ones(5))
    p = tmp_path / "entries.jsonl"
    lines = p.read_text().splitlines()
    d = json.loads(lines[1])
    d["n"] = 4  # a plausible edit: the JSON stays valid
    lines[1] = json.dumps(d, sort_keys=True, separators=(",", ":"))
    p.write_text("\n".join(lines) + "\n")
    chk = check_ledger(tmp_path)
    assert not chk.ok and not chk.chain and "line 2" in chk.detail
    lines = p.read_text().splitlines()
    del lines[1]
    p.write_text("\n".join(lines) + "\n")
    assert not check_ledger(tmp_path).chain


def test_rehashed_edit_still_breaks_the_chain(tmp_path):
    """An edit with its own hash recomputed breaks the next entry's prev_hash."""
    from quant_lab.backtest.search import _parse, entry_hash

    led = SearchLedger(tmp_path)
    for k in range(2):
        record(led, sheet(seed=k), np.ones(5))
    p = tmp_path / "entries.jsonl"
    lines = p.read_text().splitlines()
    e = _parse(lines[1]).model_copy(update={"n": 3})
    e = e.model_copy(update={"hash": entry_hash(e)})
    lines[1] = json.dumps(e.dump(), sort_keys=True, separators=(",", ":"))
    p.write_text("\n".join(lines) + "\n")
    chk = check_ledger(tmp_path)
    assert not chk.chain and "line 3: prev_hash" in chk.detail


def test_tampered_series_detected(tmp_path):
    led = SearchLedger(tmp_path)
    rid = record(led, sheet(), np.random.default_rng(7).normal(size=300))
    f = tmp_path / "series" / f"{rid}.parquet"
    b = bytearray(f.read_bytes())
    b[len(b) // 2] ^= 0xFF
    f.write_bytes(bytes(b))
    chk = check_ledger(tmp_path)
    assert chk.chain and not chk.series_hashes and not chk.ok
    # the run's own series no longer checks: it is not comparable, so every variant counts as independent
    t = effective_trials(led.entries(), sheet(), current_run_id=rid, path=tmp_path)
    assert t.n_comparable == 0 and t.not_comparable == {"series_hash": 1} and t.n_eff == 1.0


def test_crash_mid_append_leaves_a_readable_ledger(tmp_path):
    led = SearchLedger(tmp_path)
    rid = record(led, sheet(), np.ones(5))
    p = tmp_path / "entries.jsonl"
    with open(p, "ab") as f:
        f.write(b'{"kind":"start","run_id":"half')  # the process died inside the write
    assert [e.kind for e in led.entries()] == ["start", "complete"]
    chk = check_ledger(tmp_path)
    assert not chk.ok and chk.chain and chk.n_entries == 2 and "partial last line" in chk.detail
    assert effective_trials(led.entries(), sheet(), current_run_id=rid, path=tmp_path).n == 1
    led.start(sheet(seed=1), data_fingerprint="fp", model_code_version={})  # the next write removes it
    chk = check_ledger(tmp_path)
    assert chk.ok and chk.n_entries == 3 and p.read_bytes().endswith(b"\n")


def test_unreadable_middle_line_is_refused(tmp_path):
    led = SearchLedger(tmp_path)
    record(led, sheet(), np.ones(5))
    p = tmp_path / "entries.jsonl"
    lines = p.read_text().splitlines()
    lines.insert(1, "{not json")
    p.write_text("\n".join(lines) + "\n")
    with pytest.raises(QuantLabError, match="ledger_corrupt"):
        led.entries()
    assert not check_ledger(tmp_path).chain


def test_a_run_closes_once(tmp_path):
    led = SearchLedger(tmp_path)
    rid = record(led, sheet(), np.ones(5))
    with pytest.raises(QuantLabError, match="ledger_run_closed"):
        led.fail(rid, "late")
    with pytest.raises(QuantLabError, match="ledger_unknown_run"):
        led.fail("nope", "x")
    with pytest.raises(QuantLabError, match="ledger_run_not_complete"):
        ledger_prefix(led.entries(), "nope")


def test_internal_reruns_never_record():
    """The look-ahead test's reruns and a replayed prepared rerun (as nulls and baselines run) record nothing."""
    w = world()
    s = run_sheet(w, evaluation={"lookahead_check": "on", "lookahead_cuts": 2})
    real = run_backtest(s, w.catalog())
    assert real.lookahead.status != "not_run"
    assert search_counts(SearchLedger().entries(), s).ledger_runs == 1
    rerun = run_backtest(s, w.catalog(), options=RunOptions(replay=real.predictions, prepared=real.prepared,
                                                             lookahead=False, ledger=False))  # fmt: skip
    assert search_counts(SearchLedger().entries(), s).ledger_runs == 1
    assert not rerun.ledger["recorded"] and rerun.ledger["run_id"] is None


def test_env_and_default_resolution(monkeypatch, tmp_path):
    monkeypatch.setenv("QUANT_LAB_LEDGER", str(tmp_path))
    assert resolve_ledger() == tmp_path
    assert resolve_ledger(tmp_path / "x") == tmp_path / "x"
    monkeypatch.delenv("QUANT_LAB_LEDGER")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert resolve_ledger() == tmp_path / "home" / ".quant-lab" / "ledger"
    assert not (tmp_path / "home").exists()  # created on first write only


def test_explicit_ledger_option(tmp_path):
    w = world()
    res = run_backtest(run_sheet(w), w.catalog(), options=RunOptions(ledger=tmp_path / "mine"))
    assert [e.run_id for e in SearchLedger(tmp_path / "mine").entries()] == [res.ledger["run_id"]] * 2
    assert SearchLedger().entries() == []


def test_not_recorded_is_disclosed():
    w = world()
    res = run_backtest(run_sheet(w), w.catalog(), options=RunOptions(ledger=False))
    assert "not_recorded" in codes(res.disclosures) and not res.ledger["recorded"]
    assert SearchLedger().entries() == []
    assert "not_recorded" not in codes(run_backtest(run_sheet(w), w.catalog()).disclosures)


def test_out_dir_run_is_recorded(tmp_path):
    w = world()
    res = run_backtest(run_sheet(w), w.catalog(), options=RunOptions(out_dir=tmp_path / "run"))
    assert res.ledger["recorded"] and [e.kind for e in SearchLedger().entries()] == ["start", "complete"]


def test_ledger_has_no_absolute_paths(tmp_path):
    w = world()
    res = run_backtest(run_sheet(w), w.catalog(), options=RunOptions(ledger=tmp_path))
    text = (tmp_path / "entries.jsonl").read_text()
    assert str(tmp_path) not in text and os.path.expanduser("~") not in text
    host = socket.gethostname()
    assert len(host) < 6 or host not in text
    done = SearchLedger(tmp_path).entries()[-1]
    assert done.series_file == f"series/{res.ledger['run_id']}.parquet"
    df = pd.read_parquet(tmp_path / done.series_file)
    assert list(df.columns) == ["date", "attribution_return", "statistic"] and len(df) == len(res.equity)
    excess = res.equity["attribution_return"] - res.equity["cash_return"]
    assert df["statistic"].to_numpy() == pytest.approx(excess.to_numpy())
    first = json.loads(text.splitlines()[0])
    assert first["schema"] == LEDGER_SCHEMA and first["kind_of_run"] == "run" and first["currency"] == "USD"
    assert first["sheet_hash"] == res.sheet_hash and first["data_fingerprint"] == res.data_fingerprint


def test_series_frame_joins_sessions_and_statistic_dates(tmp_path):
    led = SearchLedger(tmp_path)
    s = sheet()
    rid = led.start(s, data_fingerprint="fp", model_code_version={})
    rets = pd.Series([0.01, 0.02, 0.03], index=list(DATES[:3]))
    led.complete(rid, returns=rets, statistic=Stat("signal_link", "decision", (DATES[1], DATES[5]),
                                                   np.array([0.5, -0.5])))  # fmt: skip
    df = pd.read_parquet(tmp_path / "series" / f"{rid}.parquet")
    assert list(df["date"]) == [DATES[0], DATES[1], DATES[2], DATES[5]]
    assert (
        np.isnan(df["statistic"][0]) and df["statistic"][1] == 0.5 and np.isnan(df["attribution_return"][3])
    )
    e = led.entries()[-1]
    assert (e.n, e.frequency, e.quantity, e.estimate) == (2, "decision", "signal_link", 0.0)


def test_counts_are_bound_to_the_run_prefix():
    rng = np.random.default_rng(8)
    led = SearchLedger()
    record(led, sheet(seed=0), rng.normal(size=300))
    s1 = sheet(seed=1)
    rid_a = record(led, s1, rng.normal(size=300))
    at_completion = effective_trials(led.entries(), s1, current_run_id=rid_a, path=led.path)
    counts_a = search_counts(ledger_prefix(led.entries(), rid_a), s1)
    pending = led.start(sheet(seed=5), data_fingerprint="fp", model_code_version={})
    for k in range(2, 5):
        record(led, sheet(seed=k), rng.normal(size=300))
    led.complete(
        pending, returns=pd.Series(dtype=float), statistic=Stat("excess_return", "session", (), np.zeros(0))
    )
    later = effective_trials(led.entries(), s1, current_run_id=rid_a, path=led.path)
    assert later == at_completion and at_completion.n == 2
    assert search_counts(ledger_prefix(led.entries(), rid_a), s1) == counts_a
    assert search_counts(led.entries(), s1).ledger_runs == 6


def _pairwise_rho(cols: list[pd.Series]) -> float:
    rs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            both = pd.concat([cols[i], cols[j]], axis=1).dropna()
            if len(both) >= COMMON_DATES_MIN:
                rs.append(float(np.corrcoef(both.iloc[:, 0], both.iloc[:, 1])[0, 1]))
    return min(1.0, max(0.0, float(np.mean(rs)))) if rs else 0.0


def test_rho_matrix_equals_pairwise_oracle():
    rng = np.random.default_rng(9)
    f = rng.normal(size=600)
    led = SearchLedger()
    spans = [(0, 600), (100, 500), (250, 600)]  # pairwise overlaps 400, 350, 250 (the last pair is dropped)
    cols, rid = [], None
    for k, (a, b) in enumerate(spans):
        v = 0.5 * f[a:b] + rng.normal(size=b - a) * (1 + k)
        cols.append(pd.Series(v, index=list(DATES[a:b])))
        rid = record(led, sheet(seed=k), v, dates=DATES[a:b])
    t = effective_trials(led.entries(), sheet(seed=2), current_run_id=rid, path=led.path)
    assert t.pairs_used == 2
    assert t.rho_bar == pytest.approx(_pairwise_rho(cols), abs=1e-12)
    assert t.n_eff == pytest.approx(t.rho_bar + (1 - t.rho_bar) * 3)


def test_rho_matrix_skips_constant_series():
    x = np.random.default_rng(10).normal(size=(300, 3))
    x[:, 2] = 1.0
    rho, pairs, _ = rho_bar_matrix(pd.DataFrame(x))
    assert pairs == 1 and rho == pytest.approx(max(0.0, np.corrcoef(x[:, 0], x[:, 1])[0, 1]), abs=1e-12)


@pytest.mark.slow
def test_rho_matrix_5000_variants_is_fast():
    """5,000 variants on 1,260 dates (5 years of sessions), each missing a random 10 % of dates."""
    rng = np.random.default_rng(11)
    x = rng.normal(size=(1260, 5000)) + rng.normal(size=(1260, 1))
    x[rng.random(x.shape) < 0.1] = np.nan
    t0 = time.perf_counter()
    rho, pairs, _ = rho_bar_matrix(pd.DataFrame(x))
    elapsed = time.perf_counter() - t0
    assert pairs == 5000 * 4999 // 2 and rho == pytest.approx(0.5, abs=0.03)
    assert elapsed < 60, elapsed
    sub = pd.DataFrame(x[:, :30])
    oracle = _pairwise_rho([sub[c].dropna() for c in sub.columns])
    assert rho_bar_matrix(sub)[0] == pytest.approx(oracle, abs=1e-10)


def test_n_eff_unreliable_when_trials_exceed_observations():
    rng = np.random.default_rng(12)
    led = SearchLedger()
    rid = None
    for k in range(5):
        rid = record(led, sheet(seed=k), rng.normal(size=3))
    t = effective_trials(led.entries(), sheet(seed=4), current_run_id=rid, path=led.path)
    assert t.n_comparable == 5 and t.n_eff_unreliable and t.n_eff == 5.0 and t.pairs_used == 0


def test_dryrun_real_run_is_recorded_as_a_run():  # Decision 13, B3
    s = sheet()
    led = SearchLedger()
    record(led, s, np.ones(5), kind="dryrun")
    record(led, s, np.ones(5))
    c = search_counts(led.entries(), s)
    assert (c.ledger_runs, c.ledger_variants) == (2, 1)
    assert [e.kind_of_run for e in led.entries() if e.kind == "start"] == ["dryrun", "run"]


def test_near_identical_variants_do_not_pass_dsr():
    """Spec §8: momentum 126 versus 127 days, a modest true Sharpe: V about 0 and N_eff about 1 must not let
    the DSR pass, the 1/T floor applies and SR0 is never negative."""
    rng = np.random.default_rng(13)
    base = 0.0003 + rng.normal(0, 0.01, 1000)
    near = base + rng.normal(0, 0.0002, 1000)
    led = SearchLedger()
    record(led, sheet(seed=0), base, dates=tuple(pd.bdate_range("2010-01-01", periods=1000).date))
    rid = record(led, sheet(seed=1), near, dates=tuple(pd.bdate_range("2010-01-01", periods=1000).date))
    t = effective_trials(led.entries(), sheet(seed=1), current_run_id=rid, path=led.path)
    assert t.rho_bar > 0.99 and t.n_eff < 1.01 and t.trial_sharpe_var < 1e-4 and t.trial_var_n == 2
    m = sharpe_moments(near)
    r = deflated_sharpe(m, trial_var=t.trial_sharpe_var, n_eff=t.n_eff)
    assert r.floor_applied and r.sr0 >= 0.0 and r.dsr <= psr(m, 0.0) and math.isfinite(r.dsr)
