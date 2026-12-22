"""Small in-memory worlds for backtest tests: rows, an in-memory market source, session closes."""

from __future__ import annotations

from datetime import UTC, date, datetime, time
from zoneinfo import ZoneInfo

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

    def catalog(self):
        from quant_lab.sources.registry import Catalog

        return Catalog({"mkt": MemSeries(self.rows, name="mkt")})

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
    ``run`` (one run, not recorded in a ledger unless ``options`` say so)."""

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

        return run_backtest(
            self.strategy_sheet(**over), self.catalog(), options=options or RunOptions(ledger=False)
        )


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
