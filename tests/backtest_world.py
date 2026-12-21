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
        return []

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
