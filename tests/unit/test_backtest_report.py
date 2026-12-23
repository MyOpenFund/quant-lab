"""The backtest report (``quant_lab.report.backtest``): reading a run directory, the curves, the sections and the
renderers, on real run directories written by small synthetic runs and on adversarial copies of them."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtest_world import index_book_world, levered_crash_world
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.backtest.nulls import gross_returns
from quant_lab.errors import QuantLabError
from quant_lab.report import backtest as rb

# --- fixtures: real run directories --------------------------------------------------------------------


COSTS = {"stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "cost_bp": 10.0}}


def _costly_world():
    w = index_book_world(gross=1.0, years=2, drift_annual=0.08, n_names=10, idio_annual=0.2, cost_bp=10.0)
    s = w.sheet(portfolio={"quantile": {"n": 3, "long": "top", "short": "bottom"}},
                signal={"model": {"name": "momentum", "version": "1", "params": {"lookback": 20, "skip": 0}}},
                evaluation={"nulls": {"draws": 20}, "baselines": ["equal_weight"]})  # fmt: skip
    return w, s


@pytest.fixture(scope="module")
def costly(tmp_path_factory):
    """A dollar-neutral momentum book with costs, 20 relabelling draws and the equal-weight baseline (the DSR
    route, a null leg compared on gross): (run directory, BacktestResult)."""
    w, s = _costly_world()
    out = tmp_path_factory.mktemp("costly") / "run"
    res = run_backtest(s, w.catalog(), options=RunOptions(ledger=False, out_dir=out))
    return out, res


@pytest.fixture(scope="module")
def long_book(tmp_path_factory):
    """A long-only book at 1x: the net leg judges it against the matched equal-weight book."""
    w = index_book_world(gross=1.0, years=2, drift_annual=0.08, n_names=4, idio_annual=0.2, cost_bp=10.0)
    out = tmp_path_factory.mktemp("long") / "run"
    res = w.real(w.sheet(), out_dir=out)
    return out, res


@pytest.fixture(scope="module")
def crash(tmp_path_factory):
    """A 3x book with costs, bankrupt at row 30 under ``on_bankrupt: stop`` (the liquidation trades at row 31)."""
    out = tmp_path_factory.mktemp("crash") / "run"
    res = levered_crash_world().run(options=RunOptions(ledger=False, out_dir=out), kinds=COSTS)
    return out, res


@pytest.fixture(scope="module")
def crash_continue(tmp_path_factory):
    out = tmp_path_factory.mktemp("crashc") / "run"
    res = levered_crash_world(on_bankrupt="continue").run(
        options=RunOptions(ledger=False, out_dir=out), kinds=COSTS
    )
    return out, res


def _copy(src: Path, tmp_path: Path) -> Path:
    dst = tmp_path / "run"
    shutil.copytree(src, dst)
    return dst


def _edit_result(d: Path, fn) -> None:
    r = json.loads((d / "result.json").read_text(encoding="utf-8"))
    fn(r)
    (d / "result.json").write_text(json.dumps(r), encoding="utf-8")


# --- T1: loading the run directory ---------------------------------------------------------------------


def test_get_is_defensive():
    d = {"a": {"b": {"c": 1}, "l": [1]}, "n": None}
    assert rb._get(d, "a.b.c") == 1
    assert rb._get(d, "a.b.x") is None
    assert rb._get(d, "a.l.x", "z") == "z"
    assert rb._get(d, "n.x") is None
    assert rb._get("not a mapping", "a") is None


def test_loads_a_real_run_directory(costly):
    d, res = costly
    rd = rb._load_run_dir(d)
    assert rd.result["run_id"] == res.result.run_id
    assert rd.result_sha256 == hashlib.sha256((d / "result.json").read_bytes()).hexdigest()
    assert rd.missing == {}
    assert len(rd.sessions) == len(res.equity) and rd.sessions[0] == str(res.equity["session"].iloc[0])
    assert rd.initial_equity == pytest.approx(1.0) and rd.initial_source == "row0"
    assert rd.orphan_trades == 0
    trades = sum(t.cost for i in res.intervals for t in i.trades)
    assert rd.costs.sum() == pytest.approx(trades, rel=1e-12)


def test_missing_or_foreign_result_is_bad_result(costly, tmp_path):
    d = _copy(costly[0], tmp_path)
    _edit_result(d, lambda r: r.update(schema="quant-lab/result/v1"))
    with pytest.raises(QuantLabError) as e:
        rb._load_run_dir(d)
    assert e.value.code == "bad_result"
    (d / "result.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(QuantLabError, match="bad_result"):
        rb._load_run_dir(d)
    (d / "result.json").unlink()
    with pytest.raises(QuantLabError, match="bad_result"):
        rb._load_run_dir(d)


@pytest.mark.parametrize("state", ["running", "failed"])
def test_a_run_not_completed_is_refused(costly, tmp_path, state):
    d = _copy(costly[0], tmp_path)
    st = json.loads((d / "status.json").read_text())
    st["state"] = state
    (d / "status.json").write_text(json.dumps(st))
    with pytest.raises(QuantLabError) as e:
        rb._load_run_dir(d)
    assert e.value.code == "run_not_completed"


def test_a_directory_without_status_loads(costly, tmp_path):
    d = _copy(costly[0], tmp_path)
    (d / "status.json").unlink()
    assert rb._load_run_dir(d).missing == {}


def test_an_unbound_equity_file_drops_the_curves_only(costly, tmp_path):
    d = _copy(costly[0], tmp_path)
    eq = pd.read_parquet(d / "equity.parquet")
    eq.loc[3, "attribution"] += 1e-3
    eq.to_parquet(d / "equity.parquet")
    rd = rb._load_run_dir(d)
    assert rd.equity is None and rd.missing["equity"] == "equity_unbound"
    assert rb._curves(rd) is None


def _rewrite_journal(d: Path, fn) -> None:
    lines = (d / "journal.jsonl").read_text(encoding="utf-8").splitlines()
    (d / "journal.jsonl").write_text("\n".join(fn(lines)) + "\n", encoding="utf-8")


@pytest.mark.parametrize(
    "breakage",
    [
        lambda lines: lines[:-1],  # a line short: its last hash no longer matches
        lambda lines: lines[:-1] + [lines[-1][: len(lines[-1]) // 2]],  # a cut line
        lambda lines: lines[:-1] + [json.dumps({**json.loads(lines[-1]), "hash": "0" * 64})],
    ],
)
def test_a_broken_journal_drops_the_gross_curve_only(costly, tmp_path, breakage):
    d = _copy(costly[0], tmp_path)
    _rewrite_journal(d, breakage)
    rd = rb._load_run_dir(d)
    assert rd.costs is None and "gross_curve" in rd.missing and "equity" not in rd.missing
    c = rb._curves(rd)
    assert c is not None and c.gross is None and c.net is not None


def test_a_missing_journal_drops_the_gross_curve_only(costly, tmp_path):
    d = _copy(costly[0], tmp_path)
    (d / "journal.jsonl").unlink()
    rd = rb._load_run_dir(d)
    assert rd.costs is None and rd.missing["gross_curve"] == "no journal.jsonl"


def test_a_trade_on_a_session_without_a_row_lands_on_the_last_row(costly, tmp_path):
    d = _copy(costly[0], tmp_path)
    base = rb._load_run_dir(d)

    def move(lines):
        first = json.loads(lines[0])
        first["trades"][0]["session"] = "1999-01-04"
        return [json.dumps(first)] + lines[1:]

    _rewrite_journal(d, move)  # the last line's hash is kept: the binding reads the last hash only
    rd = rb._load_run_dir(d)
    cost = json.loads((costly[0] / "journal.jsonl").open().readline())["trades"][0]["cost"]
    first_row = base.sessions.index(
        json.loads((costly[0] / "journal.jsonl").open().readline())["trades"][0]["session"]
    )
    assert rd.orphan_trades == 1
    assert rd.costs[-1] == pytest.approx(base.costs[-1] + cost, rel=1e-12)
    assert rd.costs[first_row] == pytest.approx(base.costs[first_row] - cost, rel=1e-9, abs=1e-18)


def test_initial_equity_falls_back_to_the_sheet_then_drops_the_curves(costly, tmp_path):
    d = _copy(costly[0], tmp_path)
    eq = pd.read_parquet(d / "equity.parquet")
    eq.loc[0, "attribution_return"] = np.nan
    eq.to_parquet(d / "equity.parquet")
    _edit_result(
        d,
        lambda r: r["curves"].update(
            equity_sha256=hashlib.sha256((d / "equity.parquet").read_bytes()).hexdigest()
        ),
    )
    rd = rb._load_run_dir(d)
    assert rd.initial_source == "sheet" and rd.initial_equity == pytest.approx(1.0)
    (d / "sheet.yaml").unlink()
    rd = rb._load_run_dir(d)
    assert rd.initial_equity is None and "initial_equity" in rd.missing and rb._curves(rd) is None


# --- T2: curves ------------------------------------------------------------------------------------------


def test_the_gross_curve_compounds_the_engines_gross_returns(costly):
    d, res = costly
    c = rb._curves(rb._load_run_dir(d))
    g = gross_returns(res)
    assert np.abs(g).sum() > 0 and c.gross_ends_at is None
    prev = np.concatenate([[1.0], c.gross[:-1]])
    np.testing.assert_allclose(c.gross / prev - 1.0, g, rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(c.net, res.equity["attribution"].to_numpy(), rtol=0, atol=0)
    cash = np.cumprod(1.0 + res.equity["cash_return"].to_numpy())
    np.testing.assert_allclose(c.cash, cash, rtol=1e-12)
    assert c.gross[-1] > c.net[-1]  # costs were paid
    assert c.bankrupt_row is None and c.nonfinite_rows == 0


def test_bankrupt_under_stop(crash):
    d, res = crash
    rd = rb._load_run_dir(d)
    c = rb._curves(rd)
    assert (
        rd.costs[30] > 0 and rd.costs[31] > 0
    )  # costs on the bankruptcy session and the liquidation after it
    assert c.bankrupt_row == 30 == res.bankruptcy.row and c.bankrupt_mode == "stop"
    assert np.all(c.net[30:] == 0.0) and c.nonfinite_rows == 0
    assert c.gross[30] > 0 == c.net[30] and np.all(c.gross[30:] == c.gross[30])
    g = gross_returns(res)
    np.testing.assert_allclose(
        c.gross[:30] / np.concatenate([[1.0], c.gross[:29]]) - 1.0, g[:30], rtol=1e-10, atol=1e-13
    )
    assert c.gross[30] / c.gross[29] - 1.0 == pytest.approx(g[30], rel=1e-9) and np.all(g[31:] == 0.0)
    assert any("stays above zero" in n for n in c.notes)


def test_bankrupt_under_continue_ends_the_gross_line(crash_continue):
    d, _res = crash_continue
    c = rb._curves(rb._load_run_dir(d))
    assert c.bankrupt_mode == "continue" and c.bankrupt_row == 30 and c.gross_ends_at == 30
    assert np.isfinite(c.gross[:31]).all() and np.isnan(c.gross[31:]).all() and c.gross[30] < 0
    assert any("ends at the bankruptcy" in n for n in c.notes)


def test_an_unreadable_status_is_bad_status(costly, tmp_path):
    d = _copy(costly[0], tmp_path)
    (d / "status.json").write_text("{", encoding="utf-8")
    with pytest.raises(QuantLabError) as e:
        rb._load_run_dir(d)
    assert e.value.code == "bad_status"
