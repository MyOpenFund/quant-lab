"""Small in-memory worlds for backtest tests: rows, an in-memory market source, session closes."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from quant_lab.data.series import REQUIRED, SeriesFrame
from quant_lab.errors import QuantLabError
from quant_lab.sources.base import SnapshotInput

NY = ZoneInfo("America/New_York")


def close_at(d: date, calendar: str = "XNYS") -> datetime:
    """The regular close of a session as an aware UTC datetime (16:00 New York for XNYS)."""
    if calendar != "XNYS":
        raise ValueError(calendar)
    return datetime.combine(d, time(16, 0), NY).astimezone(UTC)


def row(series_id: str, entity: str, valid: date, value: float, known: datetime | None = None,
        observed: datetime | None = None, kind: str = "published", basis: str = "test") -> dict:  # fmt: skip
    """One series row; ``observed`` defaults to the session close, ``known`` to ``observed``."""
    observed = observed or close_at(valid)
    return {
        "series_id": series_id,
        "entity": entity,
        "valid_date": valid,
        "observed_at": observed,
        "known_at": known or observed,
        "known_at_kind": kind,
        "known_at_basis": basis,
        "value": float(value),
    }


class MemSeries:
    """A market source over a list of rows (``row`` dicts), with optional system-knowledge tables."""

    licence = "CC0-1.0 (synthetic)"

    def __init__(self, rows: list[dict], *, name: str = "m", system_knowledge: dict[str, str] | None = None):
        self.name = name
        df = pd.DataFrame(rows, columns=list(REQUIRED)) if rows else pd.DataFrame({c: [] for c in REQUIRED})
        self._frames = {
            sid: SeriesFrame.from_frame(g.reset_index(drop=True))
            for sid, g in df.groupby("series_id", sort=True)
        }
        self._sk = dict(system_knowledge or {})

    def fingerprint(self) -> list[SnapshotInput]:
        import hashlib

        out = []
        for sid, f in sorted(self._frames.items()):
            df = f.df
            digest = hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
            top = df["known_at"].max().to_pydatetime() if len(df) else None
            out.append(SnapshotInput(f"{sid}.mem", digest, len(df), top))
        return out

    def series_ids(self) -> list[str]:
        return sorted(self._frames)

    def series(self, series_id: str) -> SeriesFrame:
        if series_id not in self._frames:
            raise QuantLabError("unknown_series", f"{self.name}: no series {series_id!r}")
        return self._frames[series_id]

    def table_roles(self) -> dict[str, str]:
        return {sid: "system_knowledge" for sid in self._sk}

    def system_knowledge_reasons(self) -> dict[str, str]:
        return dict(self._sk)


def sheet_dict(**over) -> dict:
    """A minimal valid strategy sheet as a dict. Keywords: ``mkt_path`` (the market source's file),
    ``model_params`` (the signal model's params); any other keyword replaces that top-level block."""
    d = {
        "schema": "quant-lab/strategy/v1",
        "id": "momentum-test",
        "label": "Momentum test",
        "question": "Do past winners keep winning?",
        "seed": 7,
        "period": {"start": "2020-01-02", "end": "2020-12-31", "as_of": "2021-01-31T00:00:00Z"},
        "sources": {
            "mkt": {"kind": "files", "name": "series", "config": {"path": over.pop("mkt_path", "p.csv")}}
        },
        "instruments": {"stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close"}},
        "universe": {"static": {"entities": ["A", "B", "C"]}},
        "schedule": {"weekly": "tue"},
        "signal": {
            "model": {
                "name": "momentum",
                "version": "1",
                "params": over.pop("model_params", {"lookback": 252}),
            }
        },
        "portfolio": {"quantile": {"n": 3, "long": "top", "short": "bottom"}},
        "execution": {},
        "evaluation": {},
    }
    d.update(over)
    return d


class World:
    """A synthetic market for engine tests: raw closes, actions, levels, returns, members and a cash rate, all
    in one in-memory source ``mkt``. ``known`` defaults to the session close, ``observed`` to ``known``
    (a close observed at the close)."""

    def __init__(
        self, entities=("A", "B", "C"), start: date = date(2024, 1, 2), end: date = date(2024, 12, 31)
    ):
        self.entities, self.start, self.end = tuple(entities), start, end
        self.rows: list[dict] = []

    def _add(self, sid, e, d, v, known=None, observed=None):
        k = known or close_at(d)
        self.rows.append(row(sid, e, d, v, known=k, observed=observed or min(k, close_at(d))))
        return self

    def price(self, e, d, v, known=None, observed=None):
        return self._add("close", e, d, v, known, observed)

    def dividend(self, e, ex, amount, known=None):
        return self._add("dividends", e, ex, amount, known)

    def split(self, e, ex, f, known=None):
        return self._add("splits", e, ex, f, known)

    def level(self, e, d, v, known=None, observed=None):
        return self._add("level", e, d, v, known, observed)

    def ret(self, e, d, r, known=None, observed=None):
        return self._add("returns", e, d, r, known, observed)

    def member(self, e, d, v=1.0, known=None):
        return self._add("members", e, d, v, known)

    def rate(self, d, pct, known=None):
        return self._add("rate", "cash", d, pct, known)

    def catalog(self, system_knowledge: dict[str, str] | None = None):
        from quant_lab.sources.registry import Catalog

        return Catalog({"mkt": MemSeries(self.rows, name="mkt", system_knowledge=system_knowledge)})

    def write_csv(self, path):
        """The world's rows as a ``FileSeries`` CSV at ``path`` (times in UTC ISO 8601)."""
        df = pd.DataFrame(self.rows, columns=list(REQUIRED))
        for c in ("observed_at", "known_at"):
            df[c] = [t.astimezone(UTC).isoformat() for t in df[c]]
        df["valid_date"] = [d.isoformat() for d in df["valid_date"]]
        df.to_csv(path, index=False, lineterminator="\n")
        return path

    def file_catalog(self, directory):
        """The world as a catalog over a CSV file ``directory/series.csv`` (source ``mkt``)."""
        from quant_lab.sources.files import FileSeries
        from quant_lab.sources.registry import Catalog

        return Catalog({"mkt": FileSeries(self.write_csv(directory / "series.csv"), name="mkt")})

    def sheet(self, **over):
        from quant_lab.backtest import parse_sheet

        kinds = over.pop("kinds", None)
        d = sheet_dict(
            period={
                "start": self.start.isoformat(),
                "end": self.end.isoformat(),
                "as_of": "2030-01-01T00:00:00Z",
            },
            universe={"static": {"entities": list(self.entities)}},
        )
        d["sources"] = {"mkt": {"kind": "mem", "name": "mem", "config": {}}}
        d["instruments"] = kinds or {
            "stock": {
                "kind": "price",
                "source": "mkt",
                "currency": "USD",
                "close": "close",
                "dividends": "dividends",
                "splits": "splits",
            }
        }
        d.update(over)
        return parse_sheet(d)


class CrashWorld(World):
    """``levered_crash_world``'s world: ``sessions`` (the run's sessions), ``sheet_kw`` (the sheet's blocks) and
    ``run`` (one run, recorded in the test's search ledger unless ``options`` say otherwise: an unrecorded run is
    degraded, ``not_recorded``)."""

    def __init__(self, sessions, **sheet_kw):
        super().__init__(("A",), start=sessions[0], end=sessions[-1])
        self.sessions = list(sessions)
        self.sheet_kw = sheet_kw

    def strategy_sheet(self, **over):
        return self.sheet(**{**self.sheet_kw, **over})

    def write(self, folder, **over):
        """The world on disk: ``data/series.csv`` (a ``files.series`` source) and ``strategy.yaml``; returns the
        sheet's path."""
        import csv
        import json
        from pathlib import Path

        folder = Path(folder)
        (folder / "data").mkdir(parents=True, exist_ok=True)
        with (folder / "data" / "series.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(REQUIRED), lineterminator="\n")
            w.writeheader()
            for r in self.rows:
                iso = {k: r[k].isoformat() for k in ("valid_date", "observed_at", "known_at")}
                w.writerow({**r, **iso, "value": repr(r["value"])})
        d = sheet_dict(
            mkt_path="data/series.csv",
            period={
                "start": self.start.isoformat(),
                "end": self.end.isoformat(),
                "as_of": "2030-01-01T00:00:00Z",
            },
            universe={"static": {"entities": list(self.entities)}},
        )
        d["instruments"] = {"stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close"}}
        d.update({**self.sheet_kw, **over})
        path = folder / "strategy.yaml"
        path.write_text(json.dumps(d, indent=1), encoding="utf-8")  # JSON is YAML
        return path

    def run(self, options=None, **over):
        from quant_lab.backtest.engine import RunOptions, run_backtest

        return run_backtest(self.strategy_sheet(**over), self.catalog(), options=options or RunOptions())


def levered_crash_world(
    gross: float = 3.0,
    crash: float = -0.40,
    crash_row: int | None = 30,
    n_sessions: int = 60,
    on_bankrupt: str = "stop",
    ruin_level: float = 0.0,
    hypothesis: dict | None = None,
) -> CrashWorld:
    """One price entity ``A`` held long by the ``constant`` model at ``gross`` (``{score: {}, long_only: true}``),
    decided every session from 2024-01-02: +0.1 % a session, ``crash`` at session ``crash_row`` (``None``: no
    crash). The book is invested from row 1 (the first decision fills at its own close), so under 3x a fall of
    40 % takes the attribution equity below zero at ``crash_row``. ``hypothesis`` defaults to the excess return,
    greater."""
    from quant_lab.pit.calendar import TradingCalendar

    days = TradingCalendar("XNYS").sessions_in_range(date(2024, 1, 2), date(2024, 12, 31))[:n_sessions]
    w = CrashWorld(
        days,
        signal={"model": {"name": "constant", "version": "1", "params": {}}},
        portfolio={"score": {}, "long_only": True, "gross": gross},
        schedule={"daily": True},
        evaluation={"lookahead_check": "off", "on_bankrupt": on_bankrupt, "ruin_level": ruin_level},
        hypothesis=hypothesis or {"quantity": "excess_return", "direction": "greater"},
    )
    p = 100.0
    for i, d in enumerate(days):
        if i:
            p *= 1.0 + (crash if i == crash_row else 0.001)
        w.price("A", d, p)
    return w


def crash_universe_world(
    jump_row: int = 60,
    n_sessions: int = 120,
    direction: str = "greater",
    seed: int = 3,
    on_bankrupt: str = "stop",
    quantity: str = "excess_return",
    scores: dict | None = None,
):
    """Five names ``A``..``E`` with small seeded daily moves; ``C`` jumps +150 % at session ``jump_row``. The real
    run replays fixed scores (``A`` 5 down to ``E`` 1) into a 2x long-short of the top and bottom fifths (long
    ``A``, short ``E``): it never goes bankrupt. A relabelling draw that gives ``C`` the lowest score shorts it
    and goes bankrupt at ``jump_row``. ``scores`` replaces the real run's scores (``C`` lowest: the real run goes
    bankrupt). Returns ``(sheet, catalog, real)``."""
    import numpy as np

    from quant_lab.backtest.engine import RunOptions, run_backtest
    from quant_lab.backtest.models import Prediction
    from quant_lab.pit.calendar import TradingCalendar

    days = TradingCalendar("XNYS").sessions_in_range(date(2024, 1, 2), date(2024, 12, 31))[:n_sessions]
    w = World(tuple("ABCDE"), start=days[0], end=days[-1])
    rng = np.random.default_rng(seed)
    for e in w.entities:
        p = 100.0
        for i, d in enumerate(days):
            if i:
                p *= 2.5 if (e == "C" and i == jump_row) else 1.0 + 0.01 * rng.standard_normal()
            w.price(e, d, p)
    s = w.sheet(signal={"model": {"name": "constant", "version": "1", "params": {}}},
                portfolio={"quantile": {"n": 5, "long": "top", "short": "bottom"}, "gross": 2.0},
                schedule={"daily": True}, cash={"financing_spread_bp": 0.0},
                evaluation={"lookahead_check": "off", "on_bankrupt": on_bankrupt},
                hypothesis={"quantity": quantity, "direction": direction})  # fmt: skip
    cat = w.catalog()
    first = run_backtest(s, cat, options=RunOptions(ledger=False, statistic=False))
    scores = scores or {"A": 5.0, "B": 4.0, "C": 3.0, "D": 2.0, "E": 1.0}
    replay = {dl["decision"]: Prediction(dict(scores)) for dl in first.decision_lines}
    real = run_backtest(s, cat, options=RunOptions(replay=replay, prepared=first.prepared, ledger=False))
    return s, cat, real


class IndexBookWorld(World):
    """``index_book_world``'s world: ``names``, ``long`` (the names the strategy holds), ``scores`` (per decision
    index, when the held set changes: rotation or timing), ``sheet(**over)`` (its blocks merged over the
    defaults, ``evaluation`` merged into the evaluation block), ``real(sheet)`` (the run, its scores replayed: 1
    on the held names, 0 elsewhere) and ``evaluate(**over)``."""

    def __init__(self, names, long, start, end, gross, cost_bp):
        super().__init__(tuple(names), start=start, end=end)
        self.names, self.long, self.gross, self.cost_bp = list(names), set(long), float(gross), float(cost_bp)
        self.scores: dict[int, dict[str, float]] = {}

    def sheet(self, *, hypothesis=None, evaluation=None, threshold=None, **over):
        hyp = dict(hypothesis or {"quantity": "excess_return", "direction": "greater"})
        if threshold is not None:
            hyp["threshold"] = threshold
        blocks = {
            "kinds": {
                "stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close",
                          "cost_bp": self.cost_bp},
                "idx": {"kind": "index", "source": "mkt", "currency": "USD", "level": "level"},
            },
            "universe": {"static": {"entities": self.names}},
            "schedule": {"weekly": "fri"},
            "signal": {"model": {"name": "constant", "version": "1", "params": {}}},
            "portfolio": {"score": {}, "long_only": True, "gross": self.gross},
            "cash": {"financing_spread_bp": 0.0},
            "evaluation": {"lookahead_check": "off", **(evaluation or {})},
            "hypothesis": hyp,
        }  # fmt: skip
        blocks.update(over)
        return super().sheet(**blocks)

    def _scores(self, d: int, universe) -> dict[str, float]:
        held = self.scores.get(d)
        held = {e: 1.0 if e in self.long else 0.0 for e in universe} if held is None else held
        return {e: float(held.get(e, 0.0)) for e in universe}

    def real(self, sheet=None, **options):
        from quant_lab.backtest.engine import RunOptions, run_backtest
        from quant_lab.backtest.models import Prediction

        s = sheet if sheet is not None else self.sheet()
        cat = self.catalog()
        first = run_backtest(s, cat, options=RunOptions(ledger=False, statistic=False))
        replay = {dl["decision"]: Prediction(self._scores(dl["decision"], dl["universe"]))
                  for dl in first.decision_lines}  # fmt: skip
        return run_backtest(s, cat, options=RunOptions(replay=replay, prepared=first.prepared,
                                                       **{"ledger": False, **options}))  # fmt: skip

    def evaluate(self, **over):
        from quant_lab.backtest import evaluate

        s = self.sheet(**over)
        return evaluate(s, self.catalog(), self.real(s))


def index_book_world(
    gross: float,
    years: int,
    drift_annual: float,
    selection_annual: float = 0.0,
    cost_bp: float = 0.0,
    n_names: int = 1,
    vol_annual: float = 0.05,
    idio_annual: float = 0.0,
    seed: int = 0,
    n_long: int | None = None,
    rotate: bool = False,
    timing: bool = False,
    start_year: int = 2010,
    betas: list[float] | None = None,
) -> IndexBookWorld:
    """A one-factor market: every name earns the market return (``drift_annual``, ``vol_annual``) plus its own noise
    (``idio_annual``). The strategy holds ``n_long`` names (default: every name without a selection edge, the first
    half with one) at ``gross`` (``{score: {}, long_only: true}``, weekly decisions); the held names earn
    ``selection_annual`` more a year while held. ``rotate``: a new random set of ``n_long`` names at every decision
    (the edge follows it, so the book trades about its whole long leg each week); ``timing``: at each decision the
    book holds its names or stays in cash, a coin flip independent of the returns. An index ``SPX`` follows the
    market. Costs ``cost_bp`` a trade. The run starts on the first session of ``start_year`` (a month of history
    before it). ``betas``: each name's exposure to the market return (default 1 for every name), for a book whose
    gain is its beta."""
    from quant_lab.backtest.schedule import decision_schedule
    from quant_lab.pit.calendar import TradingCalendar

    cal = TradingCalendar("XNYS")
    start = cal.sessions_in_range(date(start_year, 1, 1), date(start_year, 1, 31))[0]
    end = date(start_year + years - 1, 12, 31)
    hist = cal.sessions_in_range(date(start_year - 1, 12, 1), date(start_year - 1, 12, 31))
    days = hist + cal.sessions_in_range(start, end)
    names = [f"N{i:02d}" for i in range(n_names)]
    if n_long is None:
        n_long = n_names if selection_annual == 0.0 or n_names == 1 else max(1, n_names // 2)
    w = IndexBookWorld(names + ["SPX"], names[:n_long], start, end, gross, cost_bp)
    w.names = names
    rng = np.random.default_rng([seed, 20261223])
    m = rng.normal(drift_annual / 252, vol_annual / np.sqrt(252), len(days))
    e = rng.normal(0.0, idio_annual / np.sqrt(252), (len(days), n_names))
    held = np.zeros((len(days), n_names), dtype=bool)  # the names held over each session's return
    pos = {d: i for i, d in enumerate(days)}
    sched = decision_schedule(w.sheet())
    for k, dec in enumerate(sched):
        if rotate:
            pick = set(rng.choice(names, size=n_long, replace=False).tolist())
        else:
            pick = set(names[:n_long])
        if timing and rng.random() < 0.5:
            pick = set()
        if rotate or timing:
            w.scores[dec.index] = {n: 1.0 if n in pick else 0.0 for n in names}
        lo = pos[dec.session] + 2  # filled at the next close: held over the returns after it
        hi = pos[sched[k + 1].session] + 2 if k + 1 < len(sched) else len(days)
        cols = [j for j, n in enumerate(names) if n in pick]
        held[lo:hi, cols] = True
    edge = selection_annual / 252 if n_long < n_names or rotate else 0.0
    b = np.ones(n_names) if betas is None else np.asarray(betas, dtype=float)
    px = 100.0 * np.cumprod(1.0 + m[:, None] * b[None, :] + e + edge * held, axis=0)
    lv = 100.0 * np.cumprod(1.0 + m)
    for i, d in enumerate(days):
        for j, n in enumerate(names):
            w.price(n, d, float(px[i, j]))
        w.level("SPX", d, float(lv[i]))
    w.selection_per_session = selection_annual / 252
    w.market = m
    return w


class BadPrintWorld(World):
    """``badprint_world``'s world: ``sheet_kw`` (the sheet's blocks), ``true`` (the true prices by session),
    ``fill_session`` and ``bad_session``, ``run()`` (one run, not recorded in a ledger)."""

    def __init__(self, entities, start, end, sheet_kw):
        super().__init__(entities, start=start, end=end)
        self.sheet_kw = sheet_kw
        self.true: dict[date, float] = {}

    def strategy_sheet(self, **over):
        return self.sheet(**{**self.sheet_kw, **over})

    def run(self, **options):
        from quant_lab.backtest.engine import RunOptions, run_backtest

        return run_backtest(
            self.strategy_sheet(), self.catalog(), options=RunOptions(**{"ledger": False, **options})
        )


def badprint_world(
    when: str | None,
    *,
    held_before: bool = False,
    trade: bool = True,
    fixes: tuple[float, ...] = (10.0,),
    cost_bp: float = 10.0,
    kind: str = "price",
    dividend: float = 0.0,
    rate: float | None = None,
    stop_after_bad: bool = False,
    resume_on: date | None = None,
    known: datetime | None = None,
    schedule: dict | None = None,
) -> BadPrintWorld:
    """One name ``A`` on a +1 % a session path over January 2024, bought at half the equity by one decision
    (Tuesday 2024-01-02, monthly; ``schedule`` replaces it), the ``constant`` model at ``gross`` 0.5, filled at the
    Wednesday close; ``cost_bp`` on every trade. The print of the bad session (the fill session with ``trade``, the
    next session with ``held_before`` and not ``trade``: a name held into it, not traded there) is published at the
    true price divided by the product of ``fixes``, then corrected by each factor of ``fixes`` in turn, an hour
    apart from: the close (``when="same_evening"``), the next session's close (``"after_next_print"``) or
    ``known``; ``when=None`` is the oracle (the true price from the start). ``kind="return"``: a return class, the
    bad session's return printed as ``(1 + r) / prod(fixes) - 1`` and corrected the same way. ``dividend``: a
    dividend of that share of the true price, ex on the bad session, known in December. ``rate``: a cash rate (%
    a year). ``stop_after_bad``: no print after the bad session (``stale_sessions`` 2: delisted at the close of
    January 8) until ``resume_on``."""
    from quant_lab.pit.calendar import TradingCalendar

    cal = TradingCalendar("XNYS")
    days = cal.sessions_in_range(date(2023, 12, 1), date(2024, 1, 31))
    start, end = date(2024, 1, 2), date(2024, 1, 31)
    fill = date(2024, 1, 3)
    bad = fill if trade or not held_before else date(2024, 1, 4)
    cls = {"kind": kind, "source": "mkt", "currency": "USD", "cost_bp": cost_bp}
    cls.update({"close": "close", "dividends": "dividends"} if kind == "price" else {"returns": "returns"})
    kw = {
        "kinds": {"stock": cls},
        "signal": {"model": {"name": "constant", "version": "1", "params": {}}},
        "portfolio": {"score": {}, "long_only": True, "gross": 0.5},
        "schedule": schedule or {"monthly": "first"},
        "evaluation": {"lookahead_check": "off"},
    }
    if rate is not None:
        kw["cash"] = {"rate": {"source": "mkt", "series_id": "rate", "entity": "cash"}}
    if stop_after_bad:
        # a one-name class that stops is a price stop: off, so the name is delisted
        kw["universe"] = {
            "static": {"entities": ["A"]},
            "delisting": {"stale_sessions": 2, "prices_stop_share": None},
        }
    w = BadPrintWorld(("A",), start, end, kw)
    w.fill_session, w.bad_session = fill, bad
    p = 100.0
    for i, d in enumerate(days):
        if i:
            p *= 1.01
        w.true[d] = p
        if rate is not None:
            w.rate(d, rate)
        if dividend and d == bad:
            w.dividend("A", d, dividend * p, known=close_at(days[0]))
        if stop_after_bad and d > bad and (resume_on is None or d < resume_on):
            continue
        k = close_at(d)
        if kind == "return":
            r = 0.01 if i else 0.0
            if when is None or d != bad:
                w.ret("A", d, r)
                continue
            g = (1.0 + r) / float(np.prod(fixes))
            w.ret("A", d, g - 1.0)
        else:
            if when is None or d != bad:
                w.price("A", d, p)
                continue
            g = p / float(np.prod(fixes))
            w.price("A", d, g)
        if known is not None:
            base = known
        else:
            base = k if when == "same_evening" else close_at(cal.next_session(d))
        for j, f in enumerate(fixes):
            g *= f
            at = base + timedelta(hours=1 + j)
            if kind == "return":
                w.ret("A", d, g - 1.0, known=at, observed=k)
            else:
                w.price("A", d, g, known=at, observed=k)
    return w


def revised_world(
    bad: dict | None = None,
    *,
    div: dict | None = None,
    stop: tuple | None = None,
    late_div: dict | None = None,
    schedule: dict | None = None,
    cost_bp: float = 10.0,
    stale: int = 2,
    initial_equity: float | None = None,
) -> BadPrintWorld:
    """``A`` on a +1 % a session path over January 2024, bought at half the equity by the ``constant`` model
    (monthly from 2024-01-02, or ``schedule``). ``bad``: ``{session: [(share of the true price, known_at or None
    for the close), ...]}``, the versions of that session's print in order; ``div``: ``{ex-date: share of the
    true price}``, known in December; ``late_div``: ``{ex-date: (share, known_at)}``; ``stop``: ``(first session
    without a print, resume session or None)``, with ``stale_sessions`` ``stale``. The oracle of a world is the
    same call with every ``bad`` session at ``[(1.0, None)]`` (``truth_of``)."""
    from quant_lab.pit.calendar import TradingCalendar

    days = TradingCalendar("XNYS").sessions_in_range(date(2023, 12, 1), date(2024, 1, 31))
    bad, div, late_div = bad or {}, div or {}, late_div or {}
    cls = {"kind": "price", "source": "mkt", "currency": "USD", "cost_bp": cost_bp, "close": "close",
           "dividends": "dividends"}  # fmt: skip
    kw = {"kinds": {"stock": cls}, "signal": {"model": {"name": "constant", "version": "1", "params": {}}},
          "portfolio": {"score": {}, "long_only": True, "gross": 0.5}, "schedule": schedule or {"monthly": "first"},
          "evaluation": {"lookahead_check": "off"}}  # fmt: skip
    if stop:
        kw["universe"] = {"static": {"entities": ["A"]},
                          "delisting": {"stale_sessions": stale, "prices_stop_share": None}}  # fmt: skip
    if initial_equity is not None:
        kw["cash"] = {"initial_equity": initial_equity}
    w = BadPrintWorld(("A",), date(2024, 1, 2), date(2024, 1, 31), kw)
    w.bad, w.args = bad, {"div": div, "stop": stop, "late_div": late_div, "schedule": schedule, "cost_bp": cost_bp,
                          "stale": stale, "initial_equity": initial_equity}  # fmt: skip
    p = 100.0
    for i, d in enumerate(days):
        if i:
            p *= 1.01
        w.true[d] = p
        if d in div:
            w.dividend("A", d, div[d] * p, known=close_at(days[0]))
        if d in late_div:
            w.dividend("A", d, late_div[d][0] * p, known=late_div[d][1])
        if stop and d >= stop[0] and (stop[1] is None or d < stop[1]):
            continue
        for f, k in bad.get(d, [(1.0, None)]):
            w.price("A", d, p * f, known=k, observed=close_at(d))
    return w


def truth_of(w: BadPrintWorld) -> BadPrintWorld:
    """The oracle of a ``revised_world``: the true price from the start on every revised session."""
    return revised_world({d: [(1.0, None)] for d in w.bad}, **w.args)
