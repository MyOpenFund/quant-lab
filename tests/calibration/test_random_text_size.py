"""Size of the random-text null leg on uninformative text worlds (each null leg is calibrated), opt-in (marker
``calibration``, QUANT_LAB_CALIBRATION=1); there is no reduced ``slow`` copy: one draw is a full text run.

The world draws its text the way the null does (i.i.d. words from one vocabulary), so the real run is
exchangeable with the draws: this validates the leg's machinery (inputs, variants, booking, p), not its
robustness to a per-name persistent vocabulary, which the relabelling leg covers through the max rule.

A world: 10 names, monthly documents whose words are drawn i.i.d. from one Zipf vocabulary (each name with its
own permanent document length, so lengths carry a per-name component the null keeps), daily returns with a
common factor, heterogeneous betas and no link to the text; weekly decisions over 2 years, ``measure_score`` with
``novelty.terms``, the rank IC (``signal_link``). 99 draws per world (the largest attainable p below 0.05 is 0.04),
150 worlds. Size is P(p < 0.05) over all worlds, "not enough data" counted as no rejection; the bound is the
attainable 4 % plus 2 Monte Carlo SE at 150 worlds: 0.075; the rate must also be at least 0.01, at least 90 % of
the worlds tested, and the mean p in [0.4, 0.6]. The worlds run in a process pool
(``WORLD_PROCESSES``, override with QUANT_LAB_CALIBRATION_PROCESSES); the rate depends on the seeds only.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, date, datetime
from datetime import time as clock

import numpy as np
import pandas as pd
import pytest

from calibration_record import record
from quant_lab.backtest import parse_sheet
from quant_lab.backtest.engine import RunOptions, run_backtest
from quant_lab.backtest.nulls import run_null
from quant_lab.data.records import Document, EntityRef, KnownAt
from quant_lab.data.series import SeriesFrame
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.sources.base import SnapshotInput
from quant_lab.sources.files import chunk_document
from quant_lab.sources.registry import Catalog

DRAWS = 99
WORLDS = 150
ALPHA = 0.05
BOUND = 0.075  # the attainable 4 % plus 2 MC SE at 150 worlds (sqrt(0.04 * 0.96 / 150) = 0.016)
SEED0 = 20261223
WORLD_PROCESSES = int(os.environ.get("QUANT_LAB_CALIBRATION_PROCESSES", max(1, min(4, os.cpu_count() or 1))))
N_NAMES, VOCAB = 10, 300
START, END = date(2022, 1, 3), date(2023, 12, 29)
DOCS_FROM = date(2021, 7, 1)  # half a year of earlier documents: novelty has a history at the start
CAL = TradingCalendar("XNYS")


class _Mkt:
    licence, name = "synthetic", "mkt"

    def __init__(self, frame, tag):
        self._f, self._tag = frame, tag

    def fingerprint(self):
        return [SnapshotInput("tr.cal", self._tag, len(self._f.df), None)]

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

    def __init__(self, docs, tag):
        self._docs, self._tag = docs, tag
        self._chunks = {d.doc_id: chunk_document(d) for d in docs}

    def documents(self):
        return list(self._docs)

    def chunks(self, doc_ids=None):
        ids = list(self._chunks) if doc_ids is None else doc_ids
        return [c for i in ids for c in self._chunks.get(i, ())]

    def fingerprint(self):
        return [SnapshotInput("docs.cal", self._tag, len(self._docs), None)]


def text_world(seed: int):
    """The sheet and catalog of one uninformative text world."""
    rng = np.random.default_rng([seed, 9])
    tag = f"{seed:064d}"[-64:]
    days = CAL.sessions_in_range(DOCS_FROM, END)
    close = pd.to_datetime([CAL.close_utc(d) for d in days], utc=True)
    names = [f"T{i:02d}" for i in range(N_NAMES)]
    beta = rng.normal(1.0, 0.3, N_NAMES)
    f = rng.normal(0.0003, 0.01, len(days))
    r = np.outer(f, beta) + rng.normal(0.0, 0.015, (len(days), N_NAMES))
    levels = 100 * np.exp(np.cumsum(r, axis=0))
    df = pd.DataFrame({"series_id": "tr", "entity": np.repeat(names, len(days)), "valid_date": days * N_NAMES,
                       "observed_at": np.tile(close, N_NAMES), "known_at": np.tile(close, N_NAMES),
                       "known_at_kind": "published", "known_at_basis": "cal", "value": levels.T.ravel()})  # fmt: skip
    vocab = np.array([f"w{i}" for i in range(VOCAB)])
    weights = 1.0 / np.arange(1, VOCAB + 1)
    weights /= weights.sum()
    mean_len = rng.integers(20, 80, N_NAMES)  # a permanent per-name length
    docs = []
    for k, e in enumerate(names):
        for y in range(DOCS_FROM.year, END.year + 1):
            for m in range(1, 13):
                day = date(y, m, int(rng.integers(3, 25)))
                if day < DOCS_FROM or day > END:
                    continue
                at = datetime.combine(day, clock(12, 0), tzinfo=UTC)
                n = max(4, int(rng.poisson(mean_len[k])))
                words = rng.choice(vocab, size=n, p=weights)
                text = " ".join(words[: n // 2]) + ".\n\n" + " ".join(words[n // 2 :]) + "."
                docs.append(Document(f"{e}_{y}_{m:02d}", EntityRef("code", e), "filing", at,
                                     KnownAt(at, "published", "cal"), {"text": text}))  # fmt: skip
    sheet = parse_sheet(
        {
            "schema": "quant-lab/strategy/v1", "id": "cal-text", "label": "cal", "question": "size", "seed": int(seed),
            "period": {"start": START.isoformat(), "end": END.isoformat(), "as_of": "2024-03-01T00:00:00Z"},
            "sources": {"mkt": {"kind": "mem", "name": "mem", "config": {}},
                        "text": {"kind": "mem", "name": "mem", "config": {}}},
            "instruments": {"idx": {"kind": "index", "source": "mkt", "currency": "USD", "level": "tr"}},
            "universe": {"static": {"entities": names}},
            "schedule": {"weekly": "tue"},
            "signal": {"model": {"name": "measure_score", "version": "1", "params": {
                "measure": "novelty.terms", "measure_params": {"part": "text"}, "text_source": "text",
                "doc_type": "filing"}}},
            "portfolio": {"quantile": {"n": 3}},
            "hypothesis": {"quantity": "signal_link", "direction": "greater"},
            "evaluation": {"lookahead_check": "off"},
        }
    )  # fmt: skip
    return sheet, Catalog({"mkt": _Mkt(SeriesFrame.from_frame(df), tag), "text": _Text(docs, tag)})


def _world_p(seed: int) -> float:
    sheet, cat = text_world(seed)
    real = run_backtest(sheet, cat, options=RunOptions(lookahead=False, ledger=False))
    rep = run_null(sheet, cat, real, kind="random_text", draws=DRAWS)
    return rep.p if rep.status == "done" else math.nan


def _pool_map(fn, items):
    if WORLD_PROCESSES <= 1:
        return [fn(x) for x in items]
    ctx = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
    with ProcessPoolExecutor(WORLD_PROCESSES, mp_context=ctx) as ex:
        return list(ex.map(fn, items))


@pytest.mark.calibration
def test_random_text_size_on_an_uninformative_text_world():
    ps = np.asarray(_pool_map(_world_p, [SEED0 + i for i in range(WORLDS)]), dtype=float)
    tested = ps[~np.isnan(ps)]
    rate = float(np.sum(np.nan_to_num(ps, nan=1.0) < ALPHA) / ps.size)
    conditional = float(np.mean(tested < ALPHA)) if tested.size else math.nan
    record("random_text_size", rate, worlds=int(ps.size), tested=int(tested.size), conditional=conditional,
           mean_p=float(np.mean(tested)) if tested.size else math.nan, draws=DRAWS, seed0=SEED0)  # fmt: skip
    assert tested.size >= 0.9 * WORLDS  # the leg tests almost every world
    assert 0.4 <= float(np.mean(tested)) <= 0.6  # p roughly uniform under the null
    assert 0.01 <= rate <= BOUND  # neither oversized nor dead
