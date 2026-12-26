"""Search families for the calibrations of the Sidak route and of the conclusion: equicorrelated AR(1) series,
the ledger entries and series files a family's trials are read from (``search._trial_set``), and the Wilson
interval the full-size bounds are asserted on."""

from __future__ import annotations

import hashlib
import io
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.signal import lfilter

from quant_lab.backtest.search import LedgerEntry, LedgerHypothesis, series_file_of

AR = 0.3
RHO = 0.5
T = 1250
BURN = 200
SCALE = 0.01
"""The innovations' standard deviation, a return per session."""

HYP = LedgerHypothesis(quantity="excess_return", benchmark=None, direction="greater", threshold=0.0)
AT = datetime(2026, 1, 1, tzinfo=UTC)


def dates(n: int) -> tuple:
    """``n`` consecutive UTC days from 2000-01-03."""
    return tuple(pd.Timestamp("2000-01-03", tz="UTC") + pd.Timedelta(days=i) for i in range(n))


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """The 95 % Wilson score interval of ``k`` hits in ``n``."""
    p = k / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    d = 1 + z * z / n
    return (centre - half) / d, (centre + half) / d


def equicorrelated(n: int, rng: np.random.Generator, drift: float = 0.0, *,
                   t: int = T, rho: float = RHO) -> list[tuple[tuple, np.ndarray]]:  # fmt: skip
    """``n`` AR(1) ``AR`` series of ``t`` values whose innovations (sd ``SCALE``) share a common factor
    (correlation ``rho``, default ``RHO``); the first one drifts by ``drift`` a session, so its true mean is exactly
    ``drift``."""
    common = rng.standard_normal(t + BURN)
    own = rng.standard_normal((n, t + BURN))
    shocks = math.sqrt(rho) * common + math.sqrt(1.0 - rho) * own
    x = lfilter([1.0], [1.0, -AR], shocks, axis=1)[:, BURN:] * SCALE
    x[0] += drift
    d = dates(t)
    return [(d, v) for v in x]


def entries(series: list[tuple[tuple, np.ndarray]], root: Path) -> list[tuple[LedgerEntry, LedgerEntry]]:
    """A start and a completion per series (one variant each, one family), its series file written under ``root``."""
    out = []
    keys: dict[int, pa.Array] = {}  # one formatting per dates tuple: the series of a family share theirs
    for k, (ds, v) in enumerate(series):
        rid = f"r{k:04d}"
        f = root / series_file_of(rid)
        f.parent.mkdir(parents=True, exist_ok=True)
        if id(ds) not in keys:
            keys[id(ds)] = pa.array([d.isoformat() for d in ds])
        buf = io.BytesIO()
        col = pa.array(np.asarray(v, dtype=float))
        pq.write_table(pa.table({"date": keys[id(ds)], "attribution_return": col, "statistic": col}), buf)
        raw = buf.getvalue()
        f.write_bytes(raw)
        h = hashlib.sha256(str(k).encode()).hexdigest()
        start = LedgerEntry(kind="start", run_id=rid, at=AT, prev_hash="g", sheet_id="cal", sheet_hash=h,
                            variant_hash=h, family="cal", hypothesis=HYP, currency="USD", data_fingerprint="fp",
                            model_code_version={}, kind_of_run="run", prepared=False)  # fmt: skip
        done = LedgerEntry(kind="complete", run_id=rid, at=AT, prev_hash="g", series_file=series_file_of(rid),
                           series_sha256=hashlib.sha256(raw).hexdigest(), n=int(v.size), frequency="session",
                           quantity="excess_return")  # fmt: skip
        out.append((start, done))
    return out
