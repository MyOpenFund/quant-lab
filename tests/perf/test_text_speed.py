"""Opt-in text-path timing (QUANT_LAB_PERF=1): ``measure_score`` with ``novelty.terms`` on 100 entities, monthly
documents over 10 years and weekly decisions, without the look-ahead test."""

from __future__ import annotations

import time
from datetime import UTC, date, datetime
from datetime import time as clock

import numpy as np
import pandas as pd
import pytest

from quant_lab.backtest import parse_sheet
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.data.records import Document, EntityRef, KnownAt
from quant_lab.data.series import SeriesFrame
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.sources.base import SnapshotInput
from quant_lab.sources.files import chunk_document
from quant_lab.sources.registry import Catalog

pytestmark = pytest.mark.perf
N_ENT, START, END = 100, date(2015, 1, 2), date(2024, 12, 31)
BOUND_S = 120.0  # [OURS]: the spec sets no text-path budget


class _Mkt:
    licence, name = "synthetic", "mkt"

    def __init__(self, frame):
        self._f = frame

    def fingerprint(self):
        return [SnapshotInput("tr.perf", "x" * 64, len(self._f.df), None)]

    def series_ids(self):
        return ["tr"]

    def series(self, sid):
        if sid != "tr":
            raise QuantLabError("unknown_series", sid)
        return self._f

    def table_roles(self):
        return {}

    def system_knowledge_reasons(self):
        return {}


class _Text:
    licence, name = "synthetic", "text"

    def __init__(self, docs):
        self._docs = docs
        self._chunks = {d.doc_id: chunk_document(d) for d in docs}

    def documents(self):
        return list(self._docs)

    def chunks(self, doc_ids=None):
        ids = list(self._chunks) if doc_ids is None else doc_ids
        return [c for i in ids for c in self._chunks.get(i, ())]

    def fingerprint(self):
        return [SnapshotInput("docs.perf", "y" * 64, len(self._docs), None)]


def build(start: date = START, period_start: str = "2016-01-04"):
    """The sheet and catalog: documents and levels from ``start``, decisions from ``period_start``."""
    cal = TradingCalendar("XNYS")
    days = cal.sessions_in_range(start, END)
    close = pd.to_datetime([cal.close_utc(d) for d in days], utc=True)
    rng = np.random.default_rng(0)
    names = [f"E{i:03d}" for i in range(N_ENT)]
    levels = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, size=(len(days), N_ENT)), axis=0))
    df = pd.DataFrame(
        {
            "series_id": "tr",
            "entity": np.repeat(names, len(days)),
            "valid_date": days * N_ENT,
            "observed_at": np.tile(close, N_ENT),
            "known_at": np.tile(close, N_ENT),
            "known_at_kind": "published",
            "known_at_basis": "perf",
            "value": levels.T.ravel(),
        }
    )
    vocab = [f"w{i}" for i in range(400)]
    docs = []
    for e in names:
        for y in range(start.year, END.year + 1):
            for m in range(1, 13):
                at = datetime.combine(date(y, m, int(rng.integers(3, 25))), clock(12, 0), tzinfo=UTC)
                words = rng.choice(vocab, size=40)
                text = " ".join(words[:20]) + ".\n\n" + " ".join(words[20:]) + "."
                docs.append(Document(f"{e}_{y}_{m:02d}", EntityRef("code", e), "filing", at,
                                     KnownAt(at, "published", "perf"), {"text": text}))  # fmt: skip
    sheet = parse_sheet(
        {
            "schema": "quant-lab/strategy/v1", "id": "perf-text", "label": "perf", "question": "speed", "seed": 1,
            "period": {"start": period_start, "end": "2024-12-31", "as_of": "2025-01-31T00:00:00Z"},
            "sources": {"mkt": {"kind": "mem", "name": "mem", "config": {}},
                        "text": {"kind": "mem", "name": "mem", "config": {}}},
            "instruments": {"idx": {"kind": "index", "source": "mkt", "currency": "USD", "level": "tr"}},
            "universe": {"static": {"entities": names}},
            "schedule": {"weekly": "tue"},
            "signal": {"model": {"name": "measure_score", "version": "1", "params": {
                "measure": "novelty.terms", "measure_params": {"part": "text"}, "text_source": "text",
                "doc_type": "filing"}}},
            "portfolio": {"quantile": {"n": 5}},
            "evaluation": {"lookahead_check": "off"},
        }
    )  # fmt: skip
    return sheet, Catalog({"mkt": _Mkt(SeriesFrame.from_frame(df)), "text": _Text(docs)})


@pytest.fixture(scope="module")
def world():
    return build()


def test_measure_score_text_path(world):
    sheet, cat = world
    t0 = time.perf_counter()
    res = run_backtest(sheet, cat, options=RunOptions(lookahead=False))
    took = time.perf_counter() - t0
    print(f"\ntext path: {took:.1f} s, {len(res.decisions)} decisions, cache {res.cache_stats}")
    assert res.cache_stats["hits"] > 0
    assert took < BOUND_S


def test_random_text_draw_cost(world):
    """One random-text null draw (predictions recomputed on random tokens, booking reused) against a text run."""
    from quant_lab.backtest.nulls import run_null

    sheet, cat = world
    real = run_backtest(sheet, cat, options=RunOptions(lookahead=False, ledger=False))
    rep = run_null(sheet, cat, real, kind="random_text", draws=2)
    per_draw = [d.seconds for d in rep.draws_detail]
    print(f"\nrandom-text draw: {per_draw[0]:.1f} s, {per_draw[1]:.1f} s ({len(real.decisions)} decisions); "
          f"200 draws at 4 workers about {200 * max(per_draw) / 4 / 60:.0f} min")  # fmt: skip
    assert rep.status == "done" and max(per_draw) < BOUND_S
