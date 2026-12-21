"""The journal check with data: an independent reference re-derives the growths and the fills from the rows."""

from __future__ import annotations

import ast
import json
import shutil
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from backtest_world import NY, World, close_at
from quant_lab.backtest import execution, instruments
from quant_lab.backtest.engine import run_backtest
from quant_lab.backtest.journal import CancelLine, check_journal, line_hash, write_journal
from quant_lab.backtest.reference import GROWTH_TOL, reference_fill, reference_growths
from quant_lab.backtest.sheet import build_sheet_catalog, load_sheet
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar

CAL = TradingCalendar("XNYS")
DAYS = CAL.sessions_in_range(date(2024, 1, 2), date(2024, 3, 29))
HIST = CAL.sessions_in_range(date(2023, 11, 1), DAYS[-1])
DATA_CHECKS = ("growths_rederived", "fills_rederived", "max_known_at_le_decision")
SRC = Path(__file__).resolve().parents[2] / "src" / "quant_lab"


def prev_session(d: date) -> date:
    return CAL.sessions_in_range(d - timedelta(days=10), d - timedelta(days=1))[-1]


# --- a run directory written by hand (the layout of the run directory) -------------------------------------


def write_files_sheet(w: World, folder: Path, name: str = "sheet.yaml", **over) -> Path:
    """The world's rows as a Parquet file and a sheet reading it through the ``files`` source."""
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(w.rows).to_parquet(folder / "data.parquet")
    d = w.sheet(**over).model_dump(mode="json", by_alias=True)
    d["sources"] = {"mkt": {"kind": "files", "name": "series", "config": {"path": "data.parquet"}}}
    path = folder / name
    path.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    return path


def run_sheet(sheet_path: Path):
    sheet = load_sheet(sheet_path)
    return run_backtest(sheet, build_sheet_catalog(sheet, sheet_path.parent))


def write_run_dir(folder: Path, res, sheet_path: Path, lines=None) -> Path:
    """``journal.jsonl``, a minimal ``result.json`` and a copy of the sheet."""
    lines = res.journal if lines is None else lines
    folder.mkdir(parents=True, exist_ok=True)
    write_journal(lines, folder / "journal.jsonl")
    result = {
        "sheet": {"sheet_hash": res.sheet_hash},
        "data_fingerprint": {"snapshot_id": res.data_fingerprint},
        "journal": {"last_hash": lines[-1].hash if lines else None},
    }
    (folder / "result.json").write_text(json.dumps(result), encoding="utf-8")
    shutil.copy(sheet_path, folder / "sheet.yaml")
    return folder


def rehash(lines):
    """Re-chain edited lines, as a forger would."""
    out = [x.model_copy(deep=True) for x in lines]
    prev = out[0].prev_hash
    for x in out:
        x.prev_hash = prev
        x.hash = line_hash(x)
        prev = x.hash
    return out


def momentum(w: World, folder: Path, **over) -> Path:
    d = {
        "signal": {"model": {"name": "momentum", "version": "1", "params": {"lookback": 10, "skip": 0}}},
        "portfolio": {"quantile": {"n": 2, "long": "top", "short": "bottom"}},
        "evaluation": {"lookahead_check": "off"},
    }
    d.update(over)
    return write_files_sheet(w, folder, **d)


def constant(w: World, folder: Path, **over) -> Path:
    d = {
        "signal": {"model": {"name": "constant", "version": "1", "params": {}}},
        "portfolio": {"score": {}, "long_only": True},
        "evaluation": {"lookahead_check": "off"},
    }
    d.update(over)
    return write_files_sheet(w, folder, **d)


# --- the rich world -------------------------------------------------------------------------------------------

SPLIT_B = date(2024, 2, 7)  # B splits 2:1, its close halves
DIV_A = date(2024, 2, 14)  # A pays 1.0, known at the ex-date close (the mark formula)
LATE_DIV_B = date(2024, 2, 21)  # B pays 0.5, known on Feb 26 (booked to cash)
FIX_A = date(2024, 2, 6)  # A's close corrected +1 % an hour after the close
LATE_C = date(2024, 1, 17)  # C's close known on Jan 19, after Jan 18's: a late print, never booked
EARLY_D = date(2024, 1, 24)  # D's close known at 10:00 the next day, before the next close: a mark
NOPRINT_C = date(2024, 2, 28)  # C prints nothing that day and splits 3:1
DELIST_D = date(2024, 3, 1)  # D's last print


def rich_world() -> World:
    rng = np.random.default_rng(5)
    w = World(("A", "B", "C", "D"), start=DAYS[0], end=DAYS[-1])
    for e in ("A", "B", "C", "D"):
        p = 100.0
        for d in HIST:
            p *= float(np.exp(rng.normal(0.0005, 0.02)))
            if e == "B" and d == SPLIT_B:
                p /= 2.0
            if e == "C" and d == NOPRINT_C:
                p /= 3.0
                continue
            if e == "D" and d > DELIST_D:
                continue
            if e == "C" and d == LATE_C:
                w.price(e, d, p, known=close_at(date(2024, 1, 19)), observed=close_at(d))
            elif e == "D" and d == EARLY_D:
                w.price(e, d, p, known=close_at(d) + timedelta(hours=18), observed=close_at(d))
            else:
                w.price(e, d, p)
    a = next(r for r in w.rows if r["entity"] == "A" and r["valid_date"] == FIX_A)
    w.price(
        "A", FIX_A, a["value"] * 1.01, known=close_at(FIX_A) + timedelta(hours=1), observed=close_at(FIX_A)
    )
    w.split("B", SPLIT_B, 2.0, known=close_at(SPLIT_B) - timedelta(days=5))
    w.dividend("A", DIV_A, 1.0)
    w.dividend("B", LATE_DIV_B, 0.5, known=close_at(date(2024, 2, 26)))
    w.split("C", NOPRINT_C, 3.0, known=close_at(NOPRINT_C) - timedelta(days=3))
    w.dividend("C", NOPRINT_C, 0.2, known=close_at(NOPRINT_C) - timedelta(days=3))  # per post-split share
    for i, d in enumerate(HIST):  # E is priced but outside the universe: marked, never held
        w.price("E", d, 50.0 + 0.1 * i)
    return w


@pytest.fixture(scope="module")
def rich(tmp_path_factory):
    folder = tmp_path_factory.mktemp("rich")
    w = rich_world()
    sheet_path = momentum(w, folder / "data")
    res = run_sheet(sheet_path)
    run = write_run_dir(folder / "run", res, sheet_path)
    sheet = load_sheet(sheet_path)
    return {"w": w, "sheet_path": sheet_path, "res": res, "run": run, "sheet": sheet,
            "catalog": build_sheet_catalog(sheet, sheet_path.parent)}  # fmt: skip


def _price(w: World, sid: str, e: str, d: date, latest: bool = True) -> float:
    rows = sorted((r for r in w.rows if r["series_id"] == sid and r["entity"] == e and r["valid_date"] == d),
                  key=lambda r: r["known_at"])  # fmt: skip
    return rows[-1 if latest else 0]["value"]


def _ref(rich, e: str, d: date) -> float:
    for line in rich["res"].journal:
        got = reference_growths(rich["catalog"], rich["sheet"], line)
        for s, g in got.get(e, ()):
            if s == d:
                return g
    raise AssertionError(f"no reference growth for {e} at {d}")


def _engine(rich, e: str, d: date) -> float:
    for line in rich["res"].journal:
        for s, g in line.growths.get(e, ()):
            if s == d:
                return g
    raise AssertionError(f"no engine growth for {e} at {d}")


# --- the brief's tests -------------------------------------------------------------------------------------------


def test_reference_matches_a_clean_run(rich):
    """A split, a dividend, a late dividend, a correction, a late print, an early mark and a delisting: the
    reference re-derives every growth and every fill of the engine's journal."""
    res = rich["res"]
    assert res.counters["late_prints"] >= 1 and res.counters["delistings"] == 1
    assert res.counters["late_actions"] == 1
    assert sum(len(x.trades) for x in res.journal) > 0
    c = check_journal(rich["run"], sheet_path=rich["sheet_path"], with_data=True)
    assert c.ok, {k: v.detail for k, v in c.checks.items() if not v.ok}
    for name in DATA_CHECKS:
        assert c.checks[name].ok
    assert c.checks["growths_rederived"].ok


def test_reference_catches_a_wrong_growth(monkeypatch, tmp_path):
    """The engine's growth patched to drop dividends; the journal it writes is hashed as usual."""
    orig = instruments.MarkTracker._growth

    def no_dividends(self, st, m, s):
        saved, st.dividends = st.dividends, {}
        try:
            return orig(self, st, m, s)
        finally:
            st.dividends = saved

    w = rich_world()
    sheet_path = momentum(w, tmp_path / "data")
    monkeypatch.setattr(instruments.MarkTracker, "_growth", no_dividends)
    bad = run_sheet(sheet_path)
    monkeypatch.undo()
    run = write_run_dir(tmp_path / "run", bad, sheet_path)
    c = check_journal(run, sheet_path=sheet_path, with_data=True)
    assert c.checks["chain"].ok and c.checks["last_hash_bound"].ok
    assert not c.checks["growths_rederived"].ok and not c.ok
    assert "A" in c.checks["growths_rederived"].detail and str(DIV_A) in c.checks["growths_rederived"].detail


def _early_world() -> World:
    """A, B flat; every close after the first decision is observed at the previous decision instant (16:00
    on the Tuesday), so a Wednesday close is observed exactly at the decision."""
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    for e in ("A", "B"):
        for d in HIST:
            prev = prev_session(d)
            observed = close_at(prev) if prev.weekday() == 1 and d > DAYS[0] else None
            w.price(e, d, 100.0 + (1.0 if e == "A" else 0.5) * HIST.index(d), observed=observed)
    return w


def test_reference_catches_an_early_fill(monkeypatch, tmp_path):
    """The executor patched to accept ``observed_at == t_d``: it fills on Wednesday's close, the rule on
    Thursday's."""
    w = _early_world()
    sheet_path = constant(w, tmp_path / "data")
    clean = run_sheet(sheet_path)
    assert clean.journal[0].trades and all(t.session.weekday() == 3 for t in clean.journal[0].trades)
    monkeypatch.setattr(
        execution, "_fills", lambda k, o, s, order: k > order.placed_at and o >= order.placed_at and s >= order.first_session
    )  # fmt: skip
    bad = run_sheet(sheet_path)
    monkeypatch.undo()
    assert bad.journal[0].trades[0].session.weekday() == 2
    run = write_run_dir(tmp_path / "run", bad, sheet_path)
    c = check_journal(run, sheet_path=sheet_path, with_data=True)
    assert not c.checks["fills_rederived"].ok and not c.ok
    good = write_run_dir(tmp_path / "good", clean, sheet_path)
    assert check_journal(good, sheet_path=sheet_path, with_data=True).ok


def test_sheet_mismatch_refused(rich, tmp_path):
    other = momentum(rich_world(), tmp_path / "other", seed=8)
    with pytest.raises(QuantLabError, match="sheet_mismatch"):
        check_journal(rich["run"], sheet_path=other, with_data=True)


def imported_backtest_modules(module: str) -> set[str]:
    """The ``quant_lab.backtest`` modules ``module`` imports, followed through the backtest modules it
    imports (read from the source, so the package ``__init__`` is never loaded)."""
    seen: set[str] = set()
    todo = [module]
    while todo:
        name = todo.pop()
        path = SRC.parent / Path(*name.split(".")).with_suffix(".py")
        if not path.exists():
            path = SRC.parent / Path(*name.split(".")) / "__init__.py"
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            mods = []
            if isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            for m in mods:
                if m.startswith("quant_lab.backtest."):
                    short = m.split(".")[2]
                    full = f"quant_lab.backtest.{short}"
                    exists = (SRC / "backtest" / f"{short}.py").exists() or (
                        SRC / "backtest" / short
                    ).is_dir()
                    if exists and short not in seen:
                        seen.add(short)
                        todo.append(full)
    return seen


def test_reference_is_independent():
    assert not {"instruments", "accounting", "execution", "engine"} & imported_backtest_modules(
        "quant_lab.backtest.reference"
    )
    # the helper sees through a chain: the journal reaches the ledger
    assert "accounting" in imported_backtest_modules("quant_lab.backtest.journal")


# --- adversarial cases ------------------------------------------------------------------------------------------


def test_a_late_dividend_is_a_cash_leg_not_a_growth(rich):
    """B's dividend known five sessions after its ex-date: the growth of the ex-date is the raw ratio, and the
    late entry is a cash leg."""
    w = rich["w"]
    prev = prev_session(LATE_DIV_B)
    raw = _price(w, "close", "B", LATE_DIV_B) / _price(w, "close", "B", prev)
    assert _ref(rich, "B", LATE_DIV_B) == pytest.approx(raw, abs=GROWTH_TOL)
    assert _engine(rich, "B", LATE_DIV_B) == pytest.approx(raw, abs=GROWTH_TOL)
    assert sum(x.cash.legs["segment_deltas"] for x in rich["res"].journal) != 0.0


def test_a_dividend_known_with_its_close_is_in_the_growth(rich):
    w = rich["w"]
    prev = prev_session(DIV_A)
    want = (_price(w, "close", "A", DIV_A) + 1.0) / _price(w, "close", "A", prev)
    assert _ref(rich, "A", DIV_A) == pytest.approx(want, abs=GROWTH_TOL)


def test_a_correction_of_the_current_mark_moves_the_next_growth(rich):
    """A's Feb 6 close corrected before Feb 7's print: the Feb 7 growth runs from the corrected close."""
    w = rich["w"]
    nxt = CAL.next_session(FIX_A)
    want = _price(w, "close", "A", nxt) / _price(w, "close", "A", FIX_A, latest=True)
    first = _price(w, "close", "A", FIX_A, latest=False)
    assert _ref(rich, "A", nxt) == pytest.approx(want, abs=GROWTH_TOL)
    assert abs(_ref(rich, "A", nxt) - _price(w, "close", "A", nxt) / first) > 1e-4


def test_a_late_print_is_never_booked_and_an_early_one_is_a_mark(rich):
    """C's Jan 17 close known after Jan 18's never becomes a mark (Jan 18 grows from Jan 16); D's Jan 24
    close known before Jan 25's close is a mark at its known_at."""
    w = rich["w"]
    booked_c = [s for line in rich["res"].journal for s, _ in
                reference_growths(rich["catalog"], rich["sheet"], line).get("C", ())]  # fmt: skip
    assert LATE_C not in booked_c
    nxt = CAL.next_session(LATE_C)
    want = _price(w, "close", "C", nxt) / _price(w, "close", "C", prev_session(LATE_C))
    assert _ref(rich, "C", nxt) == pytest.approx(want, abs=GROWTH_TOL)
    want_d = _price(w, "close", "D", EARLY_D) / _price(w, "close", "D", prev_session(EARLY_D))
    assert _ref(rich, "D", EARLY_D) == pytest.approx(want_d, abs=GROWTH_TOL)
    assert _engine(rich, "D", EARLY_D) == pytest.approx(want_d, abs=GROWTH_TOL)


def test_a_split_on_a_session_without_a_print(rich):
    """C prints nothing on its 3:1 ex-date, which also pays 0.2 per post-split share: the next growth carries
    the factor and the three shares' dividend from the last close."""
    w = rich["w"]
    nxt = CAL.next_session(NOPRINT_C)
    want = (_price(w, "close", "C", nxt) * 3.0 + 0.6) / _price(w, "close", "C", prev_session(NOPRINT_C))
    assert _ref(rich, "C", nxt) == pytest.approx(want, abs=GROWTH_TOL)
    assert 0.9 < want < 1.1


def test_a_split_on_a_printed_ex_date(rich):
    w = rich["w"]
    want = _price(w, "close", "B", SPLIT_B) * 2.0 / _price(w, "close", "B", prev_session(SPLIT_B))
    assert _ref(rich, "B", SPLIT_B) == pytest.approx(want, abs=GROWTH_TOL)


def test_a_delisting_keeps_growths_and_fills_rederived(rich):
    """D stops after Mar 1 and is delisted; no reference mark after it, and the run still checks."""
    booked_d = [s for line in rich["res"].journal for s, _ in
                reference_growths(rich["catalog"], rich["sheet"], line).get("D", ())]  # fmt: skip
    assert max(booked_d) == DELIST_D
    assert rich["res"].counters["delistings"] == 1


def test_a_rebased_series_is_refused_by_the_reference(rich, tmp_path):
    """A re-base (25 past sessions rewritten by one factor at one known_at) is refused by the reference's own
    detection, on a catalog the engine never ran."""
    w = rich_world()
    at = close_at(date(2024, 3, 5)) + timedelta(hours=2)
    for d in HIST[-60:-35]:
        w.price("A", d, _price(w, "close", "A", d) * 0.5, known=at, observed=close_at(d))
    path = momentum(w, tmp_path / "rebased")
    sheet = load_sheet(path)
    with pytest.raises(QuantLabError, match="rebased_series"):
        reference_growths(build_sheet_catalog(sheet, path.parent), sheet, rich["res"].journal[0])


def test_a_fill_at_the_first_session_on_or_after_the_first_tradable_one(tmp_path):
    """A lag of two sessions: the order fills at the close of the second session after the decision, and the
    reference agrees."""
    w = _early_world()
    for r in w.rows:  # every close observed at its close
        r["observed_at"] = r["known_at"]
    path = constant(w, tmp_path / "data", execution={"availability": {"lag_sessions": 2}})
    res = run_sheet(path)
    sheet = load_sheet(path)
    cat = build_sheet_catalog(sheet, path.parent)
    line = res.journal[0]
    t_d = line.t_d
    want = CAL.next_session(CAL.next_session(CAL.next_session(t_d.astimezone(NY).date())))
    for t in line.trades:
        fill = reference_fill(cat, sheet, t)
        assert fill.session == want == t.session
        assert (fill.fill_at, fill.observed_at, fill.price) == (t.fill_at, t.observed_at, t.price)
    run = write_run_dir(tmp_path / "run", res, path)
    assert check_journal(run, sheet_path=path, with_data=True).ok


def test_a_row_known_exactly_at_the_decision_does_not_fill(tmp_path):
    """Wednesday's close is published at the Tuesday decision instant: the decision sees it, the order cannot
    fill on it (not known after the decision) and fills on Thursday's close."""
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    first_tue = next(d for d in DAYS if d.weekday() == 1)
    wed = CAL.next_session(first_tue)
    for e in ("A", "B"):
        for i, d in enumerate(HIST):
            if d == wed:
                w.price(e, d, 100.0 + i, known=close_at(first_tue), observed=close_at(first_tue))
            else:
                w.price(e, d, 100.0 + i)
    path = constant(w, tmp_path / "data")
    res = run_sheet(path)
    sheet = load_sheet(path)
    cat = build_sheet_catalog(sheet, path.parent)
    line = res.journal[0]
    assert line.t_d == close_at(first_tue)
    assert line.trades
    for t in line.trades:
        fill = reference_fill(cat, sheet, t)
        assert fill.session == CAL.next_session(wed) == t.session
    run = write_run_dir(tmp_path / "run", res, path)
    assert check_journal(run, sheet_path=path, with_data=True).ok


def _three_class_world() -> World:
    rng = np.random.default_rng(9)
    w = World(("A", "B", "X", "Y"), start=DAYS[0], end=DAYS[-1])
    for e in ("A", "B", "X"):
        p = 100.0
        for d in HIST:
            p *= float(np.exp(rng.normal(0.0005, 0.02)))
            if e == "X":
                w.level(e, d, p)
            else:
                w.price(e, d, p)
    for d in HIST:
        w.ret("Y", d, float(rng.normal(0.0005, 0.01)))
    late = date(2024, 2, 13)  # Y's return of Feb 13 known two sessions later: a late return (cash)
    w.rows = [r for r in w.rows if not (r["entity"] == "Y" and r["valid_date"] == late)]
    w.ret("Y", late, 0.02, known=close_at(date(2024, 2, 15)))
    fix = date(2024, 2, 20)  # X's level corrected before the next print
    x = next(r for r in w.rows if r["entity"] == "X" and r["valid_date"] == fix)
    w.level("X", fix, x["value"] * 0.99, known=close_at(fix) + timedelta(hours=3), observed=close_at(fix))
    return w


def test_price_index_and_return_classes(tmp_path):
    w = _three_class_world()
    kinds = {
        "stock": {
            "kind": "price",
            "source": "mkt",
            "currency": "USD",
            "close": "close",
            "entities": ["A", "B"],
        },
        "idx": {"kind": "index", "source": "mkt", "currency": "USD", "level": "level", "entities": ["X"]},
        "fund": {
            "kind": "return",
            "source": "mkt",
            "currency": "USD",
            "returns": "returns",
            "entities": ["Y"],
        },
    }
    path = momentum(w, tmp_path / "data", kinds=kinds)
    res = run_sheet(path)
    assert {t.entity for line in res.journal for t in line.trades} >= {"X", "Y"}
    run = write_run_dir(tmp_path / "run", res, path)
    c = check_journal(run, sheet_path=path, with_data=True)
    assert c.ok, {k: v.detail for k, v in c.checks.items() if not v.ok}
    sheet = load_sheet(path)
    cat = build_sheet_catalog(sheet, path.parent)
    line = res.journal[3]
    got = reference_growths(cat, sheet, line)
    for s, g in got["Y"]:
        r = next(x["value"] for x in w.rows if x["entity"] == "Y" and x["valid_date"] == s)
        assert g == 1.0 + r


def test_a_forged_growth_off_by_1e_8_fails(rich, tmp_path):
    """One growth of a name not held moved by 1e-8 and the journal rehashed: every check without data passes,
    the reference does not."""
    lines = [x.model_copy(deep=True) for x in rich["res"].journal]
    i, e = next(
        (i, e)
        for i, x in enumerate(lines)
        for e, gs in sorted(x.growths.items())
        if gs and e not in x.positions
    )
    gs = lines[i].growths[e]
    gs[0] = (gs[0][0], gs[0][1] + 1e-8)
    lines[i].growths = {**lines[i].growths, e: gs}
    forged = rehash(lines)
    run = write_run_dir(tmp_path / "run", rich["res"], rich["sheet_path"], lines=forged)
    c = check_journal(run, sheet_path=rich["sheet_path"], with_data=True)
    assert all(v.ok for k, v in c.checks.items() if k not in DATA_CHECKS)
    assert not c.checks["growths_rederived"].ok and not c.ok
    assert f"line {i}" in c.checks["growths_rederived"].detail


def test_a_dropped_mark_fails(rich, tmp_path):
    """A mark taken out of a line (a name only marked, never held) fails the re-derivation."""
    lines = [x.model_copy(deep=True) for x in rich["res"].journal]
    i, e = next((i, e) for i, x in enumerate(lines) for e, gs in sorted(x.growths.items())
                if len(gs) > 1 and e not in x.positions)  # fmt: skip
    lines[i].growths = {**lines[i].growths, e: lines[i].growths[e][1:]}
    run = write_run_dir(tmp_path / "run", rich["res"], rich["sheet_path"], lines=rehash(lines))
    assert (
        not check_journal(run, sheet_path=rich["sheet_path"], with_data=True).checks["growths_rederived"].ok
    )


def test_an_unfilled_cancellation_the_rule_would_have_filled_fails(rich, tmp_path):
    """A trade removed from the journal and listed as cancelled unfilled: the reference fills it."""
    lines = [x.model_copy(deep=True) for x in rich["res"].journal]
    i = next(i for i, x in enumerate(lines[:-1]) if x.trades)
    t = lines[i].trades[0]
    lines[i].trades = lines[i].trades[1:]
    lines[i].cancelled = [
        *lines[i].cancelled,
        CancelLine(entity=t.entity, reason="unfilled", at=lines[i + 1].t_d),
    ]
    run = write_run_dir(tmp_path / "run", rich["res"], rich["sheet_path"], lines=rehash(lines))
    c = check_journal(run, sheet_path=rich["sheet_path"], with_data=True)
    assert not c.checks["fills_rederived"].ok
    assert t.entity in c.checks["fills_rederived"].detail


def test_a_read_after_the_decision_fails_with_data(rich, tmp_path):
    lines = [x.model_copy(deep=True) for x in rich["res"].journal]
    lines[1].max_known_at = {**lines[1].max_known_at, "mkt": lines[1].t_d + timedelta(seconds=1)}
    run = write_run_dir(tmp_path / "run", rich["res"], rich["sheet_path"], lines=rehash(lines))
    c = check_journal(run, sheet_path=rich["sheet_path"], with_data=True)
    assert (
        not c.checks["max_known_at_le_decision"].ok
        and "line 1" in c.checks["max_known_at_le_decision"].detail
    )


def test_without_data_the_check_reads_the_run_directory(rich):
    c = check_journal(rich["run"])
    assert c.ok and not set(DATA_CHECKS) & set(c.checks)
    assert c.last_hash == rich["res"].journal[-1].hash


def test_with_data_needs_the_sheet_and_the_run_data(rich, tmp_path):
    with pytest.raises(QuantLabError, match="sheet_required"):
        check_journal(rich["run"], with_data=True)
    w = rich_world()
    w.price("A", DAYS[-1], 1.0, known=close_at(DAYS[-1]) + timedelta(days=1))
    other = momentum(w, tmp_path / "moved")
    with pytest.raises(QuantLabError, match="data_mismatch"):
        check_journal(rich["run"], sheet_path=other, with_data=True)
    with pytest.raises(QuantLabError, match="bad_run_dir"):
        check_journal(tmp_path / "nowhere")
