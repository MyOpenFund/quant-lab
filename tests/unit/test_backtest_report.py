"""The backtest report (``quant_lab.report.backtest``): reading a run directory, the curves, the sections and the
renderers, on real run directories written by small synthetic runs and on adversarial copies of them."""

import copy
import dataclasses
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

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


@pytest.mark.slow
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


# --- T3: sections ----------------------------------------------------------------------------------------


def _text(blocks) -> str:
    return rb.to_markdown(blocks)


def _report(d) -> tuple[str, dict]:
    blocks, missing = rb._build_report(rb._load_run_dir(d))
    return _text(blocks), missing


def _variant(d: Path, tmp_path: Path, fn) -> Path:
    v = _copy(d, tmp_path)
    _edit_result(v, fn)
    return v


def test_the_decision_in_plain_words_on_the_sidak_route(costly):
    md, missing = _report(costly[0])
    r = json.loads((costly[0] / "result.json").read_text())
    dec, main = r["decision"], r["nulls"]["main"]
    assert dec["correction"] == "sidak" and r["search"]["dsr"]["label"] == "psr"
    assert dec["rule"] in md
    assert "by Šidák over N_eff 1 (the run is in no search ledger)" in md
    assert f"the probabilistic Sharpe ratio {rb.fmt_num(dec['dsr'])} is shown as an indication" in md
    assert "Why it cannot answer:" in md and "not recorded: the run went to no search ledger" in md
    assert rb.fmt_num(dec["analytic_p_corrected"]) in md and rb.fmt_num(dec["null_p"]) in md
    assert "compared on gross returns (before costs)" in md
    assert f"net p {rb.fmt_num(main['p_net'])}" in md
    assert "no verdict: exploratory" in md
    assert "as stored at the run" in md and "backtest show" in md
    section = md[md.index("## The decision") : md.index("## Equity curves")]
    for word in ("below 0.05", "passes", "fails", "rejected"):  # the engine withholds the verdict
        assert word not in section
    assert missing == {}


def test_the_sidak_route_counts_variants_on_the_net_leg(long_book):
    md, _ = _report(long_book[0])
    r = json.loads((long_book[0] / "result.json").read_text())
    assert r["decision"]["correction"] == "sidak" and r["decision"]["analytic_leg"] == "net_leg"
    assert f"Šidák over {r['net_leg']['n_trials']} variant" in md
    assert "judged against the matched book" in md
    assert "the net leg judges" in md.lower() and "net_leg_identical_to_baseline" in md


def test_the_sidak_route_on_the_registered_leg_names_n_eff(costly, tmp_path):
    def recorded(r):
        r["search"]["trials"] = {"n": 4, "n_eff": 3.25}
        r["search"]["ledger_wide"] = {"n_eff": 40.0, "corrected_p": 0.5, "counts": "n_eff"}
        r["ledger"] = {"run_id": "20261223T000000-abc", "prefix_hash": "f" * 64}

    md, _ = _report(_variant(costly[0], tmp_path, recorded))
    assert "Šidák over N_eff 3.25" in md and "an indication" in md
    assert "over the whole ledger: N_eff 40, corrected p 0.5" in md
    assert "20261223T000000-abc" in md and "f" * 64 in md  # the run's ledger identity in the run facts


def test_the_dsr_route_of_an_older_result_is_named(costly, tmp_path):
    def old(r):
        r["decision"]["correction"] = "dsr"

    md, _ = _report(_variant(costly[0], tmp_path, old))
    assert "1 − the probabilistic Sharpe ratio" in md and "written before the Šidák route" in md


def test_a_long_biased_plain_leg_names_its_variant_count(costly, tmp_path):
    def plain(r):
        r["disclosures"].append({"code": "net_leg_sidak_full_n", "message": "m", "count": 3})
        r["net_leg"]["n_trials"] = 3

    md, _ = _report(_variant(costly[0], tmp_path, plain))
    assert "Šidák over the family's 3 variants (the plain leg of a long-biased book)" in md


def test_unknown_codes_are_printed_as_codes(costly, tmp_path):
    def odd(r):
        r["decision"]["correction"] = "holm"
        r["decision"]["attainable"] = False
        r["decision"]["degraded_reasons"] = ["bankrupt", "brand_new_reason"]
        r["nulls"]["block_bootstrap"] = {"kind": "block", "status": "done", "p": 0.25, "compared_on": "gross"}

    md, _ = _report(_variant(costly[0], tmp_path, odd))
    assert "holm" in md and "brand_new_reason" in md and "block_bootstrap" in md
    assert rb.REASON_TEXT["bankrupt"] in md


@pytest.mark.parametrize(
    ("net_leg", "analytic_leg", "phrase"),
    [
        ({"gap": -3.0, "threshold": 0.2, "against": "cash", "judged": None}, "registered", "does not judge"),
        ({"gap": 12.0, "threshold": 0.2, "against": "equal_weight", "judged": None, "clamped": True}, "net_leg",
         "cannot judge"),
    ],
)  # fmt: skip
def test_the_net_leg_sentence_reads_stored_fields(costly, tmp_path, net_leg, analytic_leg, phrase):
    def edit(r):
        r["net_leg"].update(net_leg)
        r["decision"]["analytic_leg"] = analytic_leg

    md, _ = _report(_variant(costly[0], tmp_path, edit))
    assert phrase in md.lower()


def test_a_bankrupt_run_says_so(crash):
    md, _ = _report(crash[0])
    assert "bankrupt on 2024-02-14" in md and rb.REASON_TEXT["bankrupt"] in md
    assert "stays above zero" in md


def test_a_result_with_only_its_schema_renders(costly, tmp_path):
    d = _copy(costly[0], tmp_path)
    (d / "result.json").write_text(json.dumps({"schema": rb.RESULT_SCHEMA}))
    md, missing = _report(d)
    assert "not reported by this run" in md
    assert {"decision", "plain", "costs", "net_leg", "comparisons"} <= set(missing)
    assert missing.get("equity") == "equity_unbound" or "equity" not in missing  # no sha: the file is read


def test_no_baseline_is_said(crash):
    md, _ = _report(crash[0])
    assert "no baseline reported" in md.lower()


_LEAVES = st.one_of(st.none(), st.just("text"), st.just([1, 2]), st.just({"x": 1}), st.just(float("nan")),
                   st.just(10**400), st.just(["gross"]), st.just(True))  # fmt: skip


@settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(data=st.data())
def test_any_damaged_result_renders(costly, data):
    base = json.loads((costly[0] / "result.json").read_text())
    rd = rb._load_run_dir(costly[0])
    r = copy.deepcopy(base)
    paths = []

    def walk(node, path):
        if isinstance(node, dict):
            for k, v in node.items():
                paths.append((*path, k))
                walk(v, (*path, k))

    walk(r, ())
    for path in data.draw(st.lists(st.sampled_from(paths), max_size=25)):
        node = r
        for k in path[:-1]:
            node = node.get(k) if isinstance(node, dict) else None
        if isinstance(node, dict) and path[-1] in node and path[-1] != "schema":
            if data.draw(st.booleans()):
                del node[path[-1]]
            else:
                node[path[-1]] = data.draw(_LEAVES)
    blocks, missing = rb._build_report(dataclasses.replace(rd, result=r))
    assert isinstance(rb.to_markdown(blocks), str) and isinstance(rb.to_html(blocks, "t"), str)
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in missing.items())


# --- T4: renderers ---------------------------------------------------------------------------------------


def test_html_is_self_contained_and_escaped(costly, tmp_path):
    d = _variant(costly[0], tmp_path, lambda r: r["sheet"].update(question="<b>x</b> https://example.org"))
    page = rb.render_backtest_report(d, fmt="html")
    for banned in ("<script", "src=", "href=", "<link"):
        assert banned not in page
    assert "&lt;b&gt;x&lt;/b&gt;" in page and "<b>x</b>" not in page
    assert page.count("<polyline") == 3 and "prefers-color-scheme: dark" in page


def test_without_a_journal_the_chart_has_two_lines(costly, tmp_path):
    d = _copy(costly[0], tmp_path)
    (d / "journal.jsonl").unlink()
    page = rb.render_backtest_report(d, fmt="html")
    assert page.count("<polyline") == 2 and "No gross curve: no journal.jsonl" in page


@pytest.mark.parametrize("fmt", ["md", "html"])
def test_a_bankrupt_run_marks_its_session_in_both_formats(crash, fmt):
    text = rb.render_backtest_report(crash[0], fmt=fmt)
    assert "bankrupt on 2024-02-14" in text.lower()
    if fmt == "html":
        assert "bankrupt 2024-02-14</text>" in text


def test_markdown_tables_are_rectangular(costly):
    md = rb.render_backtest_report(costly[0], fmt="md")
    for block in md.split("\n\n"):
        lines = [x for x in block.splitlines() if x.startswith("|")]
        if lines:
            widths = {x.replace("\\|", "").count("|") for x in lines}
            assert len(widths) == 1, block


def test_curve_points_take_each_years_last_session(costly):
    c = rb._curves(rb._load_run_dir(costly[0]))
    pts = rb.curve_points(c)
    assert [p[0] for p in pts] == [c.sessions[0], "2010-12-31", c.sessions[-1]]


def test_an_unknown_format_is_refused(costly):
    with pytest.raises(QuantLabError) as e:
        rb.render_backtest_report(costly[0], fmt="pdf")
    assert e.value.code == "bad_option"


# --- T5: writing and the command line ----------------------------------------------------------------------


def test_write_names_the_files_by_run_id(costly, tmp_path):
    d = _copy(costly[0], tmp_path)
    run_id = json.loads((d / "result.json").read_text())["run_id"]
    paths = rb.write_backtest_report(d)
    assert [p.name for p in paths] == [
        f"backtest-report-{run_id[:12]}.md",
        f"backtest-report-{run_id[:12]}.html",
    ]
    assert all(p.parent == d and p.stat().st_size > 1000 for p in paths)
    assert not [p for p in d.iterdir() if p.name.startswith(".") or p.suffix == ".tmp"]
    assert rb.backtest_report_name(None, "md") == "backtest-report.md"
    other = tmp_path / "elsewhere"
    (p,) = rb.write_backtest_report(d, out_dir=other, formats=("html",))
    assert p.parent == other and p.suffix == ".html"


def test_the_command_writes_both_files_and_prints_no_path(costly, tmp_path, capsys):
    from quant_lab.cli import main

    d = _copy(costly[0], tmp_path)
    assert main(["backtest", "report", str(d)]) == 0
    out = capsys.readouterr().out
    body = json.loads(out)
    assert body["run_dir"] == "run" and len(body["files"]) == 2 and body["missing"] == {}
    assert body["run_id"] == json.loads((d / "result.json").read_text())["run_id"]
    assert str(tmp_path) not in out
    assert main(["backtest", "report", str(d), "--format", "md", "--out", str(tmp_path / "o")]) == 0
    body = json.loads(capsys.readouterr().out)
    assert len(body["files"]) == 1 and (tmp_path / "o" / body["files"][0]).is_file()


def test_the_command_lists_what_is_missing(costly, tmp_path, capsys):
    from quant_lab.cli import main

    d = _copy(costly[0], tmp_path)
    (d / "journal.jsonl").unlink()
    assert main(["backtest", "report", str(d), "--format", "md"]) == 0
    assert json.loads(capsys.readouterr().out)["missing"] == {"gross_curve": "no journal.jsonl"}


def test_the_command_refuses_a_run_not_completed(costly, tmp_path, capsys):
    from quant_lab.cli import main

    d = _copy(costly[0], tmp_path)
    st = json.loads((d / "status.json").read_text())
    (d / "status.json").write_text(json.dumps({**st, "state": "failed"}))
    assert main(["backtest", "report", str(d)]) == 1
    err = capsys.readouterr().err
    assert "[run_not_completed]" in err and str(tmp_path) not in err


def test_the_report_names_are_public():
    import quant_lab.report as qr

    for name in (
        "render_backtest_report",
        "write_backtest_report",
        "write_backtest_report_summary",
        "backtest_report_name",
    ):
        assert name in qr.__all__ and callable(getattr(qr, name))


# --- review fixes: bindings, initial equity, continue mode ---------------------------------------------------


def _rebind_equity(d: Path) -> None:
    sha = hashlib.sha256((d / "equity.parquet").read_bytes()).hexdigest()
    _edit_result(d, lambda r: r["curves"].update(equity_sha256=sha))


def _lines_edit(fn):
    return lambda lines: fn([json.loads(x) for x in lines])


@pytest.mark.parametrize(
    ("breakage", "reason"),
    [
        (lambda lines: lines[-1:], "journal_unbound"),  # the last line alone: its hash binds, the count does not
        (_lines_edit(lambda recs: [json.dumps({**r, "prev_hash": "0" * 64}) if i == 5 else json.dumps(r)
                                   for i, r in enumerate(recs)]), "journal_unbound"),
        (_lines_edit(lambda recs: [json.dumps({**r, "trades": []}) if i < len(recs) - 1 else json.dumps(r)
                                   for i, r in enumerate(recs)]), "journal_costs_differ"),
    ],
)  # fmt: skip
def test_the_journal_binding_follows_the_chain_and_the_costs(costly, tmp_path, breakage, reason):
    d = _copy(costly[0], tmp_path)
    _rewrite_journal(d, breakage)
    rd = rb._load_run_dir(d)
    assert rd.costs is None and rd.missing["gross_curve"] == reason


def test_a_cost_that_is_not_a_number_drops_the_gross_curve(costly, tmp_path):
    d = _copy(costly[0], tmp_path)

    def bad(recs):
        recs[0]["trades"][0]["cost"] = "0.5"
        return [json.dumps(r) for r in recs]

    _rewrite_journal(d, _lines_edit(bad))
    assert rb._load_run_dir(d).missing["gross_curve"].startswith("unreadable journal")


def test_a_deeply_nested_result_is_bad_result(costly, tmp_path):
    d = _copy(costly[0], tmp_path)
    (d / "result.json").write_text("[" * 100000 + "]" * 100000)
    with pytest.raises(QuantLabError) as e:
        rb._load_run_dir(d)
    assert e.value.code == "bad_result"


def test_a_non_numeric_equity_column_drops_the_curves(costly, tmp_path):
    d = _copy(costly[0], tmp_path)
    eq = pd.read_parquet(d / "equity.parquet")
    eq["cash_return"] = eq["cash_return"].astype(str)
    eq.loc[2, "cash_return"] = "x"
    eq.to_parquet(d / "equity.parquet")
    _rebind_equity(d)
    rd = rb._load_run_dir(d)
    assert rd.equity is None and rd.missing["equity"] == "columns"


def test_an_unbound_equity_is_drawn_and_said(costly, tmp_path):
    d = _copy(costly[0], tmp_path)
    _edit_result(d, lambda r: r["curves"].update(equity_sha256=None))
    rd = rb._load_run_dir(d)
    assert rd.equity is not None and "equity_binding" in rd.missing and rb._curves(rd) is not None


def test_the_initial_equity_is_divided_back_from_the_first_row(costly, tmp_path):
    d = _copy(costly[0], tmp_path)
    eq = pd.read_parquet(d / "equity.parquet")
    eq.loc[0, "attribution_return"] = 0.01
    eq.loc[0, "attribution"] = 2.02
    eq.loc[0, "cash_return"] = 0.001
    eq.to_parquet(d / "equity.parquet")
    _rebind_equity(d)
    rd = rb._load_run_dir(d)
    assert rd.initial_source == "row0" and rd.initial_equity == pytest.approx(2.0, rel=1e-14)
    assert rb._curves(rd).cash[0] == pytest.approx(2.0 * 1.001, rel=1e-14)


def test_a_run_from_another_initial_equity(tmp_path):
    w, s = _costly_world()
    s = w.sheet(portfolio={"quantile": {"n": 3, "long": "top", "short": "bottom"}},
                signal={"model": {"name": "momentum", "version": "1", "params": {"lookback": 20, "skip": 0}}},
                cash={"financing_spread_bp": 0.0, "initial_equity": 2.5})  # fmt: skip
    out = tmp_path / "run"
    res = run_backtest(s, w.catalog(), options=RunOptions(ledger=False, out_dir=out))
    rd = rb._load_run_dir(out)
    c = rb._curves(rd)
    assert rd.initial_equity == pytest.approx(2.5, rel=1e-12) and rd.missing == {}
    np.testing.assert_allclose(
        c.cash, 2.5 * np.cumprod(1.0 + res.equity["cash_return"].to_numpy()), rtol=1e-12
    )
    prev = np.concatenate([[2.5], c.gross[:-1]])
    np.testing.assert_allclose(c.gross / prev - 1.0, gross_returns(res), rtol=1e-10, atol=1e-13)


def test_continue_mode_gross_matches_the_engine_up_to_the_bankruptcy(crash_continue):
    d, res = crash_continue
    c = rb._curves(rb._load_run_dir(d))
    g = gross_returns(res)[:31]
    prev = np.concatenate([[1.0], c.gross[:30]])
    np.testing.assert_allclose(c.gross[:31] / prev - 1.0, g, rtol=1e-10, atol=1e-13)


# --- final review fixes -------------------------------------------------------------------------------------


def test_the_net_leg_route_shows_no_registered_sharpe(long_book):
    md, _ = _report(long_book[0])
    line = next(x for x in md.splitlines() if x.startswith("- corrected analytic p"))
    assert "Sharpe" not in line and "the net leg" in line


def test_the_sidak_route_names_the_indication_from_its_label(costly, tmp_path):
    def sidak(r):
        r["decision"]["correction"] = "sidak"
        r["decision"]["dsr"] = None  # 2b-4 may keep it in search only

    md, _ = _report(_variant(costly[0], tmp_path, sidak))
    assert "the probabilistic Sharpe ratio" in md and "deflated" not in md.split("## Equity")[0]


def test_a_clamped_net_leg_is_not_said_to_judge(costly, tmp_path):
    def clamp(r):
        r["decision"].update(analytic_leg="net_leg", correction="sidak", analytic_p_corrected=None)
        r["net_leg"].update(judged=None, clamped=True, gap=12.0, n_trials=3)

    md, _ = _report(_variant(costly[0], tmp_path, clamp))
    line = next(x for x in md.splitlines() if x.startswith("- corrected analytic p"))
    assert "cannot judge" in line and "judged against" not in line


def test_the_gap_is_printed_as_its_absolute_value(costly, tmp_path):
    def short(r):
        r["net_leg"].update(gap=-0.9, judged=None)

    md, _ = _report(_variant(costly[0], tmp_path, short))
    assert (
        "|gap| 0.9" in md
        and "-0.9" not in md.split("## Exposure")[1].split("## Bankruptcy")[0].split("|gap|")[1]
    )


def test_hostile_sessions_are_escaped_in_the_svg(costly, tmp_path):
    d = _copy(costly[0], tmp_path)
    eq = pd.read_parquet(d / "equity.parquet")
    eq["session"] = eq["session"].astype(str)
    eq.loc[300, "session"] = "<!--x"
    eq.to_parquet(d / "equity.parquet")
    _rebind_equity(d)
    page = rb.render_backtest_report(d, fmt="html")
    assert "<!--" not in page and "&lt;!--" in page


def test_the_run_id_cannot_steer_the_file_name(costly, tmp_path):
    assert rb.backtest_report_name("/../../esc/x", "md") == "backtest-report-escx.md"
    assert rb.backtest_report_name("../..", "html") == "backtest-report.html"
    d = _copy(costly[0], tmp_path)
    _edit_result(d, lambda r: r.update(run_id="/../../esc/x"))
    (d / "backtest-report-").mkdir()
    paths = rb.write_backtest_report(d)
    assert all(p.parent == d for p in paths)


def test_unhashable_and_huge_values_render(costly, tmp_path):
    def odd(r):
        r["nulls"]["main"]["compared_on"] = ["gross"]
        r["decision"]["null_p"] = 10**400
        r["metrics"]["cagr"] = -(10**400)

    md, _ = _report(_variant(costly[0], tmp_path, odd))
    assert "n/a" in md


def test_attainable_is_explained_and_tied_to_its_disclosures(long_book):
    md, _ = _report(long_book[0])
    assert "the data can answer, not that the rule is met" in md
    assert "no null draws were run" in md


def test_markdown_user_text_cannot_open_blocks(costly, tmp_path):
    d = _variant(
        costly[0],
        tmp_path,
        lambda r: r["sheet"].update(label="x\n\n# Injected\n\n<script>", question="q\n- y"),
    )
    md = rb.render_backtest_report(d, fmt="md")
    assert "\n# Injected" not in md and "<script>" not in md and "\n- y" not in md


def test_a_stored_verdict_is_printed_without_the_no_verdict_sentence(costly, tmp_path):
    md, _ = _report(_variant(costly[0], tmp_path, lambda r: r["decision"].update(verdict="reject")))
    assert "verdict: reject" in md and "gives no verdict" not in md


def test_a_signal_leg_prints_no_net_p(costly, tmp_path):
    md, _ = _report(
        _variant(costly[0], tmp_path, lambda r: r["nulls"]["main"].update(compared_on="signal", p_net=None))
    )
    line = next(x for x in md.splitlines() if x.startswith("- main"))
    assert "net p" not in line


def test_a_loss_before_costs_has_no_break_even(crash):
    md, _ = _report(crash[0])
    assert "none (loses to cash before costs)" in md and "not compounded" in md


def test_the_command_names_the_current_directory(costly, tmp_path, capsys, monkeypatch):
    from quant_lab.cli import main

    d = _copy(costly[0], tmp_path)
    monkeypatch.chdir(d)
    assert main(["backtest", "report", ".", "--format", "md"]) == 0
    assert json.loads(capsys.readouterr().out)["run_dir"] == "run"


@pytest.mark.parametrize("payload", ["# HEAD", "- item", "> quote", "``` fence", "---", "* x", "+ y"])
def test_a_stored_string_cannot_open_a_markdown_block(payload):
    assert rb._md_text(payload).startswith("\\")
    md = rb.to_markdown([rb.Para(payload), rb.Bullets([payload]), rb.Table(["a"], [[payload]])])
    for line in md.splitlines():
        assert line not in (payload, f"- {payload}", f"| {payload} |")


def test_links_and_images_are_escaped():
    out = rb._md_text("see ![i](http://evil/t.png) and [ok](http://evil)")
    assert "![" not in out and "](" not in out.replace("\\](", "") and "\\[ok\\]" in out
    assert rb._md_text("p < 0.05") == "p < 0.05"


@pytest.mark.parametrize(
    "text", ["2.274 a year", "-0.5 of the equity", "`excess_return` registered", "#3 run"]
)
def test_numbers_and_code_spans_are_not_escaped(text):
    assert rb._md_text(text) == text


def test_a_rendered_report_has_no_stray_backslash(costly):
    import re

    md, _ = _report(costly[0])
    full = rb.to_markdown(rb._build_report(rb._load_run_dir(costly[0]))[0])
    assert not re.search(r"\\\d", full) and not re.search(r"\\`", full)
    assert "`" in md  # code spans stay


def test_the_whole_ledger_count_names_variants_on_the_net_leg_count(costly, tmp_path):
    def wide(r):
        r["search"]["trials"] = {"n": 4, "n_eff": 3.25}
        r["search"]["ledger_wide"] = {"n_eff": 40.0, "corrected_p": 0.5, "counts": "variants"}

    md, _ = _report(_variant(costly[0], tmp_path, wide))
    assert "over the whole ledger: variants 40, corrected p 0.5" in md


@pytest.mark.parametrize(("text", "want"), [("1. a", "1\\. a"), ("12) b", "12\\) b"), ("3.", "3\\.")])
def test_an_ordered_list_marker_is_escaped_before_its_delimiter(text, want):
    assert rb._md_text(text) == want
    md = rb.to_markdown([rb.Para(text), rb.Bullets([text])])
    assert text not in md.splitlines() and f"- {text}" not in md.splitlines()


# --- the answer first ------------------------------------------------------------------------------------

RUNDIR_8063F1A = Path(__file__).resolve().parents[1] / "fixtures" / "rundir_8063f1a"


def _section(md: str, heading: str) -> str:
    start = md.index(f"## {heading}\n")
    end = md.find("\n## ", start + 1)
    return md[start : end if end != -1 else len(md)]


def _lines(section: str) -> list[str]:
    return [x for x in section.splitlines()[1:] if x.strip()]


def test_report_answer_first(costly):
    md, missing = _report(costly[0])
    r = json.loads((costly[0] / "result.json").read_text(encoding="utf-8"))
    c = r["conclusion"]
    assert next(x for x in md.splitlines() if x.startswith("## ")) == "## The answer"
    answer = _section(md, "The answer")
    lines = _lines(answer)
    assert lines[0] == rb._md_text(r["plain"]["gain_text"]) and lines[1] == rb._md_text(
        r["plain"]["conclusion_text"]
    )
    assert rb._md_text(f"Why: {c['why']}") in lines
    for action in c["next"]:
        assert any(x.startswith(f"- {rb._md_text(action['action'])}") for x in lines)
    assert "computed later" not in answer.lower()
    from quant_lab.report.lint import lint_markdown

    assert [i for i in lint_markdown(answer) if "jargon" in i] == []
    assert "conclusion" not in missing


def test_report_plain_lists_the_two_sentences_first(costly):
    md, _ = _report(costly[0])
    r = json.loads((costly[0] / "result.json").read_text(encoding="utf-8"))
    lines = [x for x in _lines(_section(md, "In plain words")) if x.startswith("- ")]
    assert lines[0] == f"- gain: {rb._md_text(r['plain']['gain_text'])}"
    assert lines[1] == f"- conclusion: {rb._md_text(r['plain']['conclusion_text'])}"


def test_report_old_result(tmp_path):
    d = tmp_path / "run"
    shutil.copytree(RUNDIR_8063F1A / "run", d)
    r = json.loads((d / "result.json").read_text(encoding="utf-8"))
    assert "conclusion" not in r
    md, missing = _report(d)
    answer = _section(md, "The answer")
    assert "computed later from the stored fields" in answer
    from quant_lab.backtest import conclude
    from quant_lab.backtest.sheet import USEFUL_GAIN_DEFAULT

    want = conclude(r, useful_gain=USEFUL_GAIN_DEFAULT, useful_gain_source="default", volatility_annual=None,
                    net_mean_annual=None, computed_later=True)  # fmt: skip
    lines = _lines(answer)
    assert lines[0] == rb._md_text(want["gain"]["text"]) and lines[1] == rb._md_text(want["text"])
    assert "conclusion" not in missing


@pytest.mark.slow
@pytest.mark.parametrize("bad", ["significant", [1, 2], 3])
def test_report_a_conclusion_that_is_not_a_mapping_is_missing(costly, tmp_path, bad):
    md, missing = _report(_variant(costly[0], tmp_path, lambda r: r.update(conclusion=bad)))
    assert "conclusion" in missing
    assert "The answer: not reported by this run." in _section(md, "The answer")


def test_report_a_result_the_conclusion_cannot_read_is_missing(costly, tmp_path):
    def broken(r):
        del r["conclusion"]
        r["decision"] = "not a mapping"
        r["registered"] = [1]

    md, missing = _report(_variant(costly[0], tmp_path, broken))
    assert "## The answer" in md
    assert isinstance(missing, dict)


# --- daily reviews 2026-12-23 and 24, lot D ----------------------------------------------------------------------


def _status_line(md: str) -> str:
    lines = [x for x in md.splitlines() if x.strip()]
    assert lines[0].startswith("# Backtest report")
    return lines[1]


def _failed_lookahead(r):
    r["lookahead_test"] = {**(r.get("lookahead_test") or {}), "status": "failed"}
    r.pop("conclusion", None)  # as a result whose conclusion predates rule 4: computed from the stored fields


def test_a_status_line_heads_a_run_whose_lookahead_test_failed(costly, tmp_path):
    """Finding 13 (2026-12-23): the failure is said under the title, before any figure."""
    md, _ = _report(_variant(costly[0], tmp_path, _failed_lookahead))
    line = _status_line(md)
    assert line.startswith("Status: cannot answer") and "the look-ahead test failed" in line
    assert "Cannot answer: the model read data from after its decisions" in _section(md, "The answer")


def test_a_status_line_heads_a_broken_journal_and_a_bankrupt_run(costly, crash, tmp_path):
    md, _ = _report(_variant(costly[0], tmp_path, lambda r: r["journal"]["check"].update(ok=False)))
    assert "the journal fails its own check" in _status_line(md)
    line = _status_line(_report(crash[0])[0])
    assert line.startswith("Status: cannot answer") and "bankrupt on" in line


def test_a_clean_run_status_line_says_exploratory(costly, long_book, tmp_path):
    def recorded(r):
        r["decision"]["degraded_reasons"] = []

    line = _status_line(_report(_variant(long_book[0], tmp_path, recorded))[0])
    assert line.startswith("Status: exploratory, no verdict") and "look-ahead test" in line
    degraded = _status_line(_report(costly[0])[0])  # not recorded in a search ledger: degraded
    assert degraded.startswith("Status: cannot answer") and "not recorded" in degraded


def test_the_report_names_a_command_that_exists_with_its_directory(costly, tmp_path):
    """Finding 14 (2026-12-23) and m3 of #16: `backtest show` with the run directory, and the ledger when the run's
    is not the home one."""
    from quant_lab.cli import _parser

    md, _ = _report(costly[0])
    assert "`quant-lab backtest show RUN_DIR`" in md and "show RUN_DIR --ledger" not in md
    args = _parser().parse_args(["backtest", "show", "RUN_DIR", "--ledger", "PATH"])
    assert args.dir.name == "RUN_DIR"

    def elsewhere(r):
        r["disclosures"] = [*r["disclosures"], {"code": "ledger_not_default", "message": "x", "count": None}]

    md2, _ = _report(_variant(costly[0], tmp_path, elsewhere))
    assert "`quant-lab backtest show RUN_DIR --ledger PATH`" in md2


def test_the_old_lines_are_headed_as_kept_for_the_audit(costly):
    """m4 of #16: the run's older plain lines sit apart from the answer, named for what they are."""
    md, _ = _report(costly[0])
    plain = _section(md, "In plain words")
    assert "Older technical lines, kept for the audit (the answer above replaces them):" in plain
    lines = _lines(plain)
    k = lines.index("Older technical lines, kept for the audit (the answer above replaces them):")
    assert all(x.startswith(("- gain:", "- conclusion:")) for x in lines[:k] if x.startswith("- "))
    assert any(x.startswith("- answer:") for x in lines[k:])


def test_an_older_dsr_route_result_says_its_p_was_restated(tmp_path):
    """Finding 7 (2026-12-24)."""
    from quant_lab.backtest.conclusion import conclusion_of

    d = tmp_path / "run"
    shutil.copytree(Path(__file__).resolve().parents[1] / "fixtures" / "run_7beb545", d)
    r = json.loads((d / "result.json").read_text(encoding="utf-8"))
    assert r["decision"]["correction"] == "dsr" and "conclusion" not in r
    md, _ = _report(d)
    assert "restates it by Šidák" in _section(md, "The answer")
    c = conclusion_of(r)
    assert c["numbers"]["corrected_p_restated_from"]["correction"] == "dsr"


@pytest.mark.parametrize("bad", [[1], {"a": 1}])
def test_the_status_line_survives_unhashable_fields(long_book, tmp_path, bad):
    def damage(r):
        r["decision"]["degraded_reasons"] = []
        r["lookahead_test"]["status"] = bad
        r["journal"]["check"]["ok"] = bad

    line = _status_line(_report(_variant(long_book[0], tmp_path, damage))[0])
    assert line.startswith("Status: exploratory") and "not reported" in line


def test_the_status_line_reads_an_older_decision_and_a_cut_run(long_book, tmp_path):
    def older(r):
        r["decision"].pop("degraded_reasons")
        r["decision"]["not_enough_data"] = ["too_few_observations"]

    line = _status_line(_report(_variant(long_book[0], tmp_path / "a", older))[0])
    assert line.startswith("Status: cannot answer")
    cut = _status_line(_report(_variant(long_book[0], tmp_path / "b", lambda r: r.update(decision=None)))[0])
    assert cut.startswith("Status: cannot answer")


def test_a_bankruptcy_is_said_once(long_book, tmp_path):
    def broke(r):
        r["decision"]["bankrupt"] = {}
        r["decision"]["degraded_reasons"] = ["bankrupt"]

    line = _status_line(_report(_variant(long_book[0], tmp_path, broke))[0])
    assert line.count("bankrupt") + line.count("capital fell to zero") == 1
