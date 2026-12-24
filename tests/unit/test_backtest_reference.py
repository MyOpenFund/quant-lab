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
        "period": {"root_as_of": res.root_as_of.isoformat()},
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


def _imports(module: str, source: str) -> list[str]:
    """The absolute names a module's imports reach (relative imports resolved), submodules included."""
    package = module.rsplit(".", 1)[0]
    out = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.rsplit(".", node.level - 1)[0] if node.level > 1 else package
                mod = f"{base}.{node.module}" if node.module else base
            else:
                mod = node.module or ""
            out += [mod] + [f"{mod}.{a.name}" for a in node.names]
        elif isinstance(node, ast.Import):
            out += [a.name for a in node.names]
    return out


def imported_backtest_modules(module: str, source: str | None = None) -> set[str]:
    """The ``quant_lab.backtest`` modules ``module`` imports, followed through the backtest modules it
    imports (read from the source, so the package ``__init__`` is never loaded; relative imports resolved).
    ``source`` replaces the module's own text."""
    seen: set[str] = set()
    todo = [(module, source)]
    while todo:
        name, text = todo.pop()
        if text is None:
            path = SRC.parent / Path(*name.split(".")).with_suffix(".py")
            if not path.exists():
                path = SRC.parent / Path(*name.split(".")) / "__init__.py"
            text = path.read_text(encoding="utf-8")
        for m in _imports(name, text):
            if m.startswith("quant_lab.backtest."):
                short = m.split(".")[2]
                exists = (SRC / "backtest" / f"{short}.py").exists() or (SRC / "backtest" / short).is_dir()
                if exists and short not in seen:
                    seen.add(short)
                    todo.append((f"quant_lab.backtest.{short}", None))
    return seen


def test_reference_is_independent():
    assert not {"instruments", "accounting", "execution", "engine", "universe"} & imported_backtest_modules(
        "quant_lab.backtest.reference"
    )
    text = (SRC / "backtest" / "reference.py").read_text(encoding="utf-8")
    assert not [
        m
        for m in _imports("quant_lab.backtest.reference", text)
        if m.startswith("quant_lab.pit.availability")
    ]
    # the helper sees through a chain: the journal reaches the ledger
    assert "accounting" in imported_backtest_modules("quant_lab.backtest.journal")
    # and through relative imports
    rel = "from .instruments import MarkTracker\nfrom . import engine\nfrom ..backtest import execution\n"
    assert {"instruments", "engine", "execution"} <= imported_backtest_modules(
        "quant_lab.backtest.reference", rel
    )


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


# --- the bookkeeping ties positions to growths and trades (no data) ---------------------------------------


def _plant_trade_before_growth(monkeypatch):
    """The fill booked before its session's growth (the buyer earns the fill day's return)."""
    from quant_lab.backtest import accounting

    state = {"ex": None, "stash": []}
    place0 = execution.DefaultExecutor.place
    am0 = accounting.Ledger.apply_marks
    om0 = execution.DefaultExecutor.on_marks

    def place(self, orders, at):
        state["ex"] = self
        return place0(self, orders, at)

    def apply_marks(self, batch):
        ex = state["ex"]
        if ex is not None and ex._pending:
            for j, e in enumerate(batch.entities):
                queue = ex._pending.get(e)
                o = queue[0] if queue and len(queue) == 1 else None
                if o is not None and execution._fills(
                    batch.known[j], batch.observed[j], batch.sessions[j], o
                ):
                    b = self.trade(e, o.units, batch.known[j], batch.sessions[j], None)
                    del ex._pending[e]
                    state["stash"].append(execution.TradeRecord(
                        o.decision, e, o.units, b.value, float(batch.values[j]), b.cost, batch.sessions[j],
                        o.placed_at, batch.known[j], batch.observed[j]))  # fmt: skip
        return am0(self, batch)

    def on_marks(self, batch, ledger):
        out = state["stash"] + om0(self, batch, ledger)
        state["stash"] = []
        return out

    monkeypatch.setattr(execution.DefaultExecutor, "place", place)
    monkeypatch.setattr(accounting.Ledger, "apply_marks", apply_marks)
    monkeypatch.setattr(execution.DefaultExecutor, "on_marks", on_marks)


def test_a_trade_booked_before_its_session_growth_fails(monkeypatch, tmp_path):
    sheet_path = momentum(rich_world(), tmp_path / "data")
    _plant_trade_before_growth(monkeypatch)
    bad = run_sheet(sheet_path)
    monkeypatch.undo()
    run = write_run_dir(tmp_path / "run", bad, sheet_path)
    c = check_journal(run)
    assert (
        not c.checks["positions_recompute"].ok
        and "before the growth" in c.checks["positions_recompute"].detail
    )


def test_a_held_position_skipping_a_growth_fails(rich, tmp_path):
    """A held position drops a losing growth step; its end and the equity recomputed, the journal rehashed."""
    lines = [x.model_copy(deep=True) for x in rich["res"].journal]
    x = lines[-1]
    e, p = next((e, p) for e, p in sorted(x.positions.items())
                if p.start > 0 and any(k == "g" and v < 1 for k, v in p.steps))  # fmt: skip
    j = min((v, j) for j, (k, v) in enumerate(p.steps) if k == "g")[1]
    steps = p.steps[:j] + p.steps[j + 1 :]
    v = p.start
    for k, val in steps:
        v = v * val if k == "g" else v + val
    x.positions = {**x.positions, e: p.model_copy(update={"steps": steps, "end": v})}
    x.equity_end = x.equity_end + (v - p.end)
    run = write_run_dir(tmp_path / "run", rich["res"], rich["sheet_path"], lines=rehash(lines))
    c = check_journal(run)
    assert c.checks["equity_recomputes"].ok and c.checks["chain"].ok
    assert not c.checks["positions_recompute"].ok and not c.ok


# --- the first tradable session, staleness and delisting, re-derived ----------------------------------------


def _late_world() -> World:
    """Every close known and observed one hour after the close."""
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    for e in ("A", "B"):
        for i, d in enumerate(HIST):
            k = close_at(d) + timedelta(hours=1)
            w.price(e, d, 100.0 + (1.0 if e == "A" else 0.5) * i, known=k, observed=k)
    return w


def test_reference_catches_a_same_session_fill_from_a_broken_availability_rule(monkeypatch, tmp_path):
    """The shared availability rule broken during the run and the check: a cutoff compared with ``>`` (a
    16:00 decision trades its own session) and an ignored lag. The reference derives the first tradable
    session itself."""
    from quant_lab.pit.availability import AvailabilityRule

    def cutoff_gt(self, known_at):
        cal = TradingCalendar(self.calendar)
        day = known_at.astimezone(cal.tz).date()
        if not cal.is_session(day) or known_at > self.cutoff_instant(day):
            day = cal.next_session(day)
        for _ in range(self.lag_sessions):
            day = cal.next_session(day)
        return day

    orig = AvailabilityRule.first_tradable_session

    def no_lag(self, known_at):
        return orig(AvailabilityRule(self.calendar, self.cutoff_local, 0), known_at)

    lagged = _early_world()
    for r in lagged.rows:
        r["observed_at"] = r["known_at"]
    cases = [
        ("cutoff", _late_world(), {}),
        ("lag", lagged, {"execution": {"availability": {"lag_sessions": 2}}}),
    ]
    for name, w, over in cases:
        path = constant(w, tmp_path / name, **over)
        clean = run_sheet(path)
        assert check_journal(
            write_run_dir(tmp_path / f"{name}-ok", clean, path), sheet_path=path, with_data=True
        ).ok
        monkeypatch.setattr(
            AvailabilityRule, "first_tradable_session", cutoff_gt if name == "cutoff" else no_lag
        )
        bad = run_sheet(path)
        assert [t.session for t in bad.journal[0].trades] != [t.session for t in clean.journal[0].trades]
        c = check_journal(write_run_dir(tmp_path / f"{name}-bad", bad, path), sheet_path=path, with_data=True)
        monkeypatch.undo()
        assert not c.checks["fills_rederived"].ok, name


def _never_stale(monkeypatch):
    from quant_lab.backtest.universe import DelistingPolicy

    monkeypatch.setattr(
        DelistingPolicy, "stale_mask", lambda self, cal, marks, session: np.zeros(marks.shape, bool)
    )


def test_reference_catches_a_missed_delisting(monkeypatch, rich, tmp_path):
    _never_stale(monkeypatch)
    bad = run_sheet(rich["sheet_path"])
    monkeypatch.undo()
    assert bad.counters.get("delistings", 0) == 0
    run = write_run_dir(tmp_path / "run", bad, rich["sheet_path"])
    c = check_journal(run, sheet_path=rich["sheet_path"], with_data=True)
    assert not c.checks["delistings_rederived"].ok and "'D'" in c.checks["delistings_rederived"].detail


def test_a_wrong_exit_return_fails(monkeypatch, rich, tmp_path):
    from quant_lab.backtest.universe import DelistingPolicy

    monkeypatch.setattr(DelistingPolicy, "exit_return", lambda self, value: 0.30)
    bad = run_sheet(rich["sheet_path"])
    monkeypatch.undo()
    run = write_run_dir(tmp_path / "run", bad, rich["sheet_path"])
    c = check_journal(run, sheet_path=rich["sheet_path"], with_data=True)
    assert not c.checks["delistings_rederived"].ok and "exit" in c.checks["delistings_rederived"].detail


def _gap_world():
    """A misses three sessions after a Tuesday decision: with ``stale_sessions: 2`` its order goes stale."""
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    tue = next(d for d in DAYS if d.weekday() == 1 and d > date(2024, 1, 8))
    gap = [CAL.next_session(tue)]
    gap += [CAL.next_session(gap[-1])]
    gap += [CAL.next_session(gap[-1])]
    for e in ("A", "B"):
        for i, d in enumerate(HIST):
            if not (e == "A" and d in gap):
                w.price(e, d, 100.0 + (1.0 if e == "A" else 0.5) * i)
    return w, tue


def test_a_fill_on_an_order_that_went_stale_fails(monkeypatch, tmp_path):
    """A's order is cancelled as stale in the clean run; with staleness turned off in the engine it fills when
    A prints again, and the reference refuses that fill."""
    w, tue = _gap_world()
    over = {"universe": {"static": {"entities": ["A", "B"]}, "delisting": {"stale_sessions": 2}}}
    path = constant(w, tmp_path / "data", **over)
    clean = run_sheet(path)
    assert check_journal(write_run_dir(tmp_path / "ok", clean, path), sheet_path=path, with_data=True).ok
    line = next(x for x in clean.journal if x.t_d.date() == tue)
    _never_stale(monkeypatch)
    bad = run_sheet(path)
    monkeypatch.undo()
    bad_line = next(x for x in bad.journal if x.t_d.date() == tue)
    assert len(bad_line.trades) > len(line.trades)
    c = check_journal(write_run_dir(tmp_path / "bad", bad, path), sheet_path=path, with_data=True)
    assert not c.checks["fills_rederived"].ok and "stale" in c.checks["fills_rederived"].detail


def test_a_stale_cancellation_of_a_live_name_fails(rich, tmp_path):
    lines = [x.model_copy(deep=True) for x in rich["res"].journal]
    i = next(i for i, x in enumerate(lines[:-1]) if x.trades)
    t = lines[i].trades[0]
    lines[i].trades = lines[i].trades[1:]
    lines[i].cancelled = [*lines[i].cancelled, CancelLine(entity=t.entity, reason="stale", at=t.fill_at)]
    run = write_run_dir(tmp_path / "run", rich["res"], rich["sheet_path"], lines=rehash(lines))
    c = check_journal(run, sheet_path=rich["sheet_path"], with_data=True)
    assert not c.checks["fills_rederived"].ok and "not stale" in c.checks["fills_rederived"].detail


# --- the schedule, the bound hash, cut runs ------------------------------------------------------------------


def test_decisions_off_the_schedule_fail_with_data(monkeypatch, rich, tmp_path):
    from quant_lab.backtest import engine, schedule

    ds0 = engine.decision_schedule

    def shifted(sheet):
        out = ds0(sheet)
        return tuple(schedule.Decision(d.index, CAL.next_session(d.session),
                                       close_at(CAL.next_session(d.session))) for d in out[:-1])  # fmt: skip

    monkeypatch.setattr(engine, "decision_schedule", shifted)
    bad = run_sheet(rich["sheet_path"])
    monkeypatch.undo()
    run = write_run_dir(tmp_path / "run", bad, rich["sheet_path"])
    c = check_journal(run, sheet_path=rich["sheet_path"], with_data=True)
    assert not c.checks["decisions_on_schedule"].ok
    clean = check_journal(rich["run"], sheet_path=rich["sheet_path"], with_data=True)
    assert clean.checks["decisions_on_schedule"].ok


def test_a_null_last_hash_does_not_unbind_the_journal(rich, tmp_path):
    run = tmp_path / "run"
    shutil.copytree(rich["run"], run)
    r = json.loads((run / "result.json").read_text())
    (run / "result.json").write_text(json.dumps(dict(r, journal={"last_hash": None})))
    lines = (run / "journal.jsonl").read_text().splitlines()
    (run / "journal.jsonl").write_text("\n".join(lines[:4]) + "\n")
    c = check_journal(run)
    assert not c.checks["last_hash_bound"].ok and not c.ok
    (run / "journal.jsonl").write_text("")
    assert check_journal(run).checks["last_hash_bound"].ok


@pytest.mark.parametrize("cut", ["stop_after", "stop_at"])
def test_a_run_cut_by_stop_after_checks_with_data(rich, tmp_path, cut):
    from quant_lab.backtest.engine import RunOptions
    from quant_lab.backtest.schedule import decision_schedule

    sheet = rich["sheet"]
    dec = decision_schedule(sheet)
    opts = (
        RunOptions(stop_after=5) if cut == "stop_after" else RunOptions(stop_at=dec[5].at + timedelta(days=2))
    )
    res = run_backtest(sheet, rich["catalog"], options=opts)
    run = write_run_dir(tmp_path / "run", res, rich["sheet_path"])
    c = check_journal(run, sheet_path=rich["sheet_path"], with_data=True)
    assert c.ok, {k: v.detail for k, v in c.checks.items() if not v.ok}
    assert c.n_lines == 6


# --- run directory reading ------------------------------------------------------------------------------------


def test_a_journal_that_is_not_utf8_is_a_bad_run_dir(rich, tmp_path):
    run = tmp_path / "run"
    shutil.copytree(rich["run"], run)
    (run / "journal.jsonl").write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(QuantLabError, match="bad_run_dir"):
        check_journal(run)


def test_a_sheet_copy_checks_with_a_data_dir(rich):
    """The run directory's copy of the sheet resolves its data against ``data_dir`` (by default its own
    folder, where the data is not)."""
    run = rich["run"]
    with pytest.raises(QuantLabError, match="source_not_found"):
        check_journal(run, sheet_path=run / "sheet.yaml", with_data=True)
    c = check_journal(run, sheet_path=run / "sheet.yaml", data_dir=rich["sheet_path"].parent, with_data=True)
    assert c.ok


def test_a_prebuilt_reference_path_is_reused(rich):
    from quant_lab.backtest.reference import ReferencePath

    path = ReferencePath(rich["catalog"], rich["sheet"])
    line = rich["res"].journal[2]
    got = reference_growths(rich["catalog"], rich["sheet"], line, path=path)
    assert got == reference_growths(rich["catalog"], rich["sheet"], line)
    t = next(t for x in rich["res"].journal for t in x.trades)
    assert reference_fill(rich["catalog"], rich["sheet"], t, path=path) == reference_fill(
        rich["catalog"], rich["sheet"], t
    )


# --- a delisting pinned among the growths, the calendar's end, the run's root ------------------------------


def _crash_world() -> World:
    """A falls 50 % on Jan 10, its last print before a halt (stale at the Jan 17 close with
    ``stale_sessions: 3``), and resumes on Feb 12."""
    w = World(("A", "B", "C"), start=DAYS[0], end=DAYS[-1])
    rng = np.random.default_rng(1)
    for e in ("A", "B", "C"):
        p = 100.0
        for d in HIST:
            p *= float(np.exp(rng.normal(0.0, 0.01)))
            if e == "A" and d == date(2024, 1, 10):
                p *= 0.5
            if e == "A" and date(2024, 1, 10) < d < date(2024, 2, 12):
                continue
            w.price(e, d, p)
    return w


CRASH = {"schedule": {"monthly": "first"},
         "universe": {"static": {"entities": ["A", "B", "C"]}, "delisting": {"stale_sessions": 3}}}  # fmt: skip


def _refit(lines):
    """Make the data-free recomputations consistent again after an edit of steps or legs, and rehash."""
    from quant_lab.backtest.journal import PositionRecord, _exposure_and_turnover, _walk

    prev_cash, prev_pos = None, {}
    for i, x in enumerate(lines):
        if prev_cash is not None:
            x.cash.start = prev_cash
        for e, p in list(x.positions.items()):
            if i > 0:
                p.start = prev_pos.get(e, 0.0)
            p.end = _walk(p.start, p.steps)[0]
        for e, v in prev_pos.items():
            if e not in x.positions and v != 0.0:
                x.positions[e] = PositionRecord(start=v, steps=[], end=v)
        moves = sum((-v if k == "t" else v) for p in x.positions.values() for k, v in p.steps if k in "td")
        x.cash.end = x.cash.start + sum(x.cash.legs.values()) + moves
        x.equity_at_decision = sum(p.start for p in x.positions.values()) + x.cash.start
        x.equity_end = sum(p.end for p in x.positions.values()) + x.cash.end
        eq0 = x.equity_at_decision
        held = {e: (p.start / eq0 if eq0 else 0.0) for e, p in x.positions.items()}
        g, n, t = _exposure_and_turnover(None if x.target is None else x.target.weights, held)
        x.exposure.gross, x.exposure.net, x.turnover = g, n, t
        prev_cash, prev_pos = x.cash.end, {e: p.end for e, p in x.positions.items()}
    return rehash(lines)


def test_a_delisting_step_before_the_last_growth_fails(tmp_path):
    """A's delisting moved before its crash growth, at the pre-crash value, the legs and the chain made
    consistent: every check without data passes, the reference finds the crash mark before the stale close."""
    path = constant(_crash_world(), tmp_path / "data", **CRASH)
    res = run_sheet(path)
    assert check_journal(write_run_dir(tmp_path / "ok", res, path), sheet_path=path, with_data=True).ok
    lines = [x.model_copy(deep=True) for x in res.journal]
    p = lines[0].positions["A"]
    steps = list(p.steps)
    di = next(i for i, s in enumerate(steps) if s[0] == "d")
    assert steps[di - 1][0] == "g"
    v = p.start
    for k, val in steps[: di - 1]:
        v = v * val if k == "g" else v + val
    old = steps[di][1]
    p.steps = steps[: di - 1] + [("d", v)]
    lines[0].cash.legs["delisting"] = v * -0.3
    if "reversals" in lines[1].cash.legs:
        lines[1].cash.legs["reversals"] *= v / old
    forged = _refit(lines)
    run = write_run_dir(tmp_path / "bad", res, path, lines=forged)
    assert check_journal(run).ok
    c = check_journal(run, sheet_path=path, with_data=True)
    assert not c.checks["delistings_rederived"].ok and "2024-01-10" in c.checks["delistings_rederived"].detail


@pytest.mark.parametrize("unfilled", ["carry_closed", "cancel"])
@pytest.mark.parametrize("lag", [0, 2])
def test_a_period_ending_near_the_calendars_end_checks(tmp_path, lag, unfilled):
    end = date(2028, 12, 15)
    hist = CAL.sessions_in_range(date(2028, 7, 1), end)
    w = World(("A", "B", "C"), start=date(2028, 9, 1), end=end)
    for e, slope in (("A", 1.0), ("B", 0.5), ("C", -0.2)):
        for i, d in enumerate(hist):
            w.price(e, d, 100 + i * slope)
    # daily with a lag of two sessions replaces every order before its session ([orders_cannot_fill]): weekly
    schedule = {"daily": True} if lag == 0 else {"weekly": "wed"}
    # the world's prints are known at 16:00 on early closes too, after the early close's decision: carried, or
    # cancelled unfilled under cancel
    execution = {"availability": {"lag_sessions": lag}, "unfilled": unfilled}
    path = momentum(w, tmp_path / "data", execution=execution, schedule=schedule)
    res = run_sheet(path)
    c = check_journal(write_run_dir(tmp_path / "run", res, path), sheet_path=path, with_data=True)
    assert c.ok, {k: v.detail for k, v in c.checks.items() if not v.ok}


@pytest.mark.parametrize(
    "root", ["2030-01-01T00:00:00", "2031-01-01T00:00:00+00:00", "2023-06-01T00:00:00+00:00", 5]
)
def test_a_root_instant_outside_the_run_is_a_bad_run_dir(rich, tmp_path, root):
    run = tmp_path / "run"
    shutil.copytree(rich["run"], run)
    r = json.loads((run / "result.json").read_text())
    r["period"]["root_as_of"] = root
    (run / "result.json").write_text(json.dumps(r))
    with pytest.raises(QuantLabError, match="bad_run_dir"):
        check_journal(run, sheet_path=rich["sheet_path"], with_data=True)


@pytest.mark.parametrize("mode", ["refuse", "drop"])
def test_a_moved_split_checks_with_data(tmp_path, mode):
    """A Saturday split moves to Monday in the run and in the reference alike."""
    w = World(("A", "B"), start=DAYS[0], end=DAYS[-1])
    mon = date(2024, 3, 18)
    for e in ("A", "B"):
        for i, d in enumerate(HIST):
            w.price(e, d, (100.0 + i) / (2.0 if e == "A" and d >= mon else 1.0))
    w.split("A", date(2024, 3, 16), 2.0, known=close_at(DAYS[0]))
    kinds = {"stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "splits": "splits",
                       "non_session_rows": mode}}  # fmt: skip
    path = constant(w, tmp_path / "data", kinds=kinds)
    res = run_sheet(path)
    assert "actions_moved_to_session" in {d.code for d in res.disclosures}
    run = write_run_dir(tmp_path / "run", res, path)
    c = check_journal(run, sheet_path=path, with_data=True)
    assert c.ok, {k: v for k, v in c.checks.items() if not v.ok}


# --- a re-priced fill, checked with the data -------------------------------------------------------------------


@pytest.mark.parametrize("fixes", [(10.0,), (2.0, 5.0)])
@pytest.mark.parametrize("when", ["same_evening", "after_next_print"])
def test_repricing_rederived_with_data(tmp_path, when, fixes):
    from backtest_world import badprint_world

    w = badprint_world(when, fixes=fixes)
    path = write_files_sheet(w, tmp_path / "data", **w.sheet_kw)
    res = run_sheet(path)
    assert sum(len(x.repriced) for x in res.journal) == len(fixes)
    c = check_journal(write_run_dir(tmp_path / "run", res, path), sheet_path=path, with_data=True)
    assert c.ok and "repricing_rederived" in c.checks, {k: v.detail for k, v in c.checks.items() if not v.ok}


@pytest.mark.parametrize("field", ["d_value", "d_cost"])
def test_a_forged_repricing_is_caught_with_data(tmp_path, field):
    """Both the record and the leg forged alike: the check without data passes, the re-derivation does not."""
    from backtest_world import badprint_world

    w = badprint_world("after_next_print")
    path = write_files_sheet(w, tmp_path / "data", **w.sheet_kw)
    res = run_sheet(path)
    lines = [x.model_copy(deep=True) for x in res.journal]
    x = lines[0]
    setattr(x.repriced[0], field, getattr(x.repriced[0], field) + 1e-3)
    legs = dict(x.cash.legs)
    legs["repricing"] -= 1e-3
    x.cash.legs = legs
    x.cash.end -= 1e-3
    x.equity_end -= 1e-3
    c = check_journal(write_run_dir(tmp_path / "run", res, path, lines=rehash(lines)), sheet_path=path,
                      with_data=True)  # fmt: skip
    assert c.checks["cash_recomputes"].ok and not c.checks["repricing_rederived"].ok


def _bad_run(tmp_path, when="after_next_print", **kw):
    from backtest_world import badprint_world

    w = badprint_world(when, **kw)
    path = write_files_sheet(w, tmp_path / "data", **w.sheet_kw)
    return run_sheet(path), path


def test_a_missing_repricing_is_caught_with_data(tmp_path):
    """The record dropped, the leg zeroed and its amount put back into cash and equity (the +45 % of 7beb545):
    the check without data passes, the re-derivation names the missing re-pricing."""
    res, path = _bad_run(tmp_path)
    lines = [x.model_copy(deep=True) for x in res.journal]
    x = lines[0]
    (r,) = x.repriced
    paid = r.d_value + r.d_cost
    x.repriced = []
    legs = dict(x.cash.legs)
    legs["repricing"] = 0.0
    x.cash.legs = legs
    x.cash.end += paid
    x.equity_end += paid
    c = check_journal(write_run_dir(tmp_path / "run", res, path, lines=rehash(lines)), sheet_path=path,
                      with_data=True)  # fmt: skip
    assert c.checks["cash_recomputes"].ok and not c.checks["repricing_rederived"].ok
    assert "no re-pricing" in c.checks["repricing_rederived"].detail


@pytest.mark.parametrize("fix", [1 + 1e-8, 1 + 1e-10, 1 + 1e-12])
def test_a_tiny_correction_rederives(tmp_path, fix):
    res, path = _bad_run(tmp_path, fixes=(fix,))
    assert sum(len(x.repriced) for x in res.journal) == 1
    c = check_journal(write_run_dir(tmp_path / "run", res, path), sheet_path=path, with_data=True)
    assert c.ok, {k: v.detail for k, v in c.checks.items() if not v.ok}


@pytest.mark.parametrize("extra", [{"dividend": 0.02}, {"stop_after_bad": True, "known": None}])
@pytest.mark.parametrize("when", ["same_evening", "after_next_print"])
def test_a_repricing_with_a_dividend_or_a_delisting_rederives(tmp_path, when, extra):
    if "known" in extra:  # corrected while delisted (stale at the close of January 8)
        extra = {"stop_after_bad": True, "known": close_at(date(2024, 1, 9))}
        when = "late"
    res, path = _bad_run(tmp_path, when, **extra)
    assert sum(len(x.repriced) for x in res.journal) == 1
    c = check_journal(write_run_dir(tmp_path / "run", res, path), sheet_path=path, with_data=True)
    assert c.ok, {k: v.detail for k, v in c.checks.items() if not v.ok}


def _J(d):
    return date(2024, 1, d)


H1 = timedelta(hours=1)
WEEKLY = {"weekly": "tue"}


def _check_world(tmp_path, w, lines=None):
    path = write_files_sheet(w, tmp_path / "data", **w.sheet_kw)
    res = run_sheet(path)
    run = write_run_dir(tmp_path / "run", res, path, lines=None if lines is None else lines(res.journal))
    return res, check_journal(run, sheet_path=path, with_data=True)


REVISED = {
    "held, dividend on s, fill at the next mark": {"bad": {_J(9): [(0.9, None), (1.0, close_at(_J(10)) + H1)]},
                                                      "div": {_J(9): 0.02}, "schedule": WEEKLY},
    "dividend on the next mark": {"bad": {_J(9): [(0.7, None), (1.0, close_at(_J(10)) + H1)]},
                                      "div": {_J(10): 0.013}, "schedule": WEEKLY},
    "dividend on the next mark, no fill": {"bad": {_J(4): [(0.7, None), (1.0, close_at(_J(5)) + H1)]},
                                               "div": {_J(5): 0.013}},
    "after the period's end": {"bad": {_J(3): [(0.5, None), (1.0, close_at(date(2024, 2, 5)))]}},
    "back to the first value later": {"bad": {_J(3): [(1.0, None), (0.5, close_at(_J(5)) + H1),
                                                       (1.0, close_at(_J(8)) + 2 * H1)]}},
    "many versions": {"bad": {_J(3): [(0.5, None), (0.6, close_at(_J(3)) + H1), (0.6, close_at(_J(3)) + 2 * H1),
                                       (0.8, close_at(_J(4)) + H1), (1.0, close_at(_J(9)) + H1)]}},
    "dividend on s, corrected after two prints": {"bad": {_J(3): [(0.1, None), (1.0, close_at(_J(8)) + H1)]},
                                                      "div": {_J(3): 0.02}},
    "dividend on s, weekly, fills after the next mark": {
        "bad": {_J(3): [(0.5, None), (1.0, close_at(_J(17)) + H1)]}, "div": {_J(3): 0.02}, "schedule": WEEKLY},
    "dividend on the stale mark, corrected while delisted": {
        "bad": {_J(3): [(0.1, None), (1.0, close_at(_J(9)))]}, "div": {_J(3): 0.02}, "stop": (_J(4), None)},
    "dividend on s, the next mark stale, corrected while delisted": {
        "bad": {_J(3): [(0.1, None), (1.0, close_at(_J(10)))]}, "div": {_J(3): 0.02}, "stop": (_J(5), None)},
    "resume print corrected the same evening": {"bad": {_J(16): [(0.5, None), (1.0, close_at(_J(16)) + H1)]},
                                                    "stop": (_J(4), _J(16))},
    "resume print corrected after the next print": {"bad": {_J(16): [(0.5, None), (1.0, close_at(_J(18)))]},
                                                        "stop": (_J(4), _J(16))},
    "stale mark corrected after the resume": {"bad": {_J(3): [(0.1, None), (1.0, close_at(_J(17)) + H1)]},
                                                  "stop": (_J(4), _J(16))},
    "dividend on the exit mark, corrected after the resume": {
        "bad": {_J(3): [(0.1, None), (1.0, close_at(_J(17)) + H1)]}, "div": {_J(3): 0.02}, "stop": (_J(4), _J(16))},
    "dividend on s, corrected after the resume": {"bad": {_J(3): [(0.1, None), (1.0, close_at(_J(18)))]},
                                                      "div": {_J(3): 0.02}, "stop": (_J(5), _J(16))},
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(REVISED))
def test_honest_revised_runs_check_with_data(tmp_path, name):
    from backtest_world import revised_world

    _, c = _check_world(tmp_path, revised_world(**REVISED[name]))
    assert c.ok, {k: v.detail for k, v in c.checks.items() if not v.ok}


def test_a_forged_rescale_record_is_caught(tmp_path):
    """The record of a fill after the next mark re-priced through a dividend, forged with its leg, cash and
    equity: the re-derivation catches it (it was skipped)."""
    from backtest_world import revised_world

    w = revised_world(**REVISED["held, dividend on s, fill at the next mark"])

    def forge(lines):
        out = [x.model_copy(deep=True) for x in lines]
        i = next(k for k, x in enumerate(out) if x.repriced)
        x = out[i]
        x.repriced[0].d_value += 1e-3
        legs = dict(x.cash.legs)
        legs["repricing"] -= 1e-3
        x.cash.legs = legs
        for y in out[i:]:
            y.cash.end -= 1e-3
            y.equity_end -= 1e-3
            if y is not x:
                y.cash.start -= 1e-3
                y.equity_at_decision -= 1e-3
        return rehash(out)

    res, c = _check_world(tmp_path, w, forge)
    assert res.journal[1].repriced and res.journal[1].repriced[0].session == _J(10)
    assert c.checks["cash_recomputes"].ok and not c.checks["repricing_rederived"].ok


@pytest.mark.parametrize("equity", [1e-6, 1e6])
def test_the_repricing_tolerance_is_scale_free(tmp_path, equity):
    from backtest_world import revised_world

    w = revised_world({_J(3): [(1 / (1 + 1e-12), None), (1.0, close_at(_J(4)) + H1)]}, initial_equity=equity)
    res, c = _check_world(tmp_path, w)
    assert sum(len(x.repriced) for x in res.journal) == 1
    assert c.ok, {k: v.detail for k, v in c.checks.items() if not v.ok}
