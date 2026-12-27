"""Generate made-up prices for a first idea (seed 7): one CSV, as a person would have it.

``prices.csv`` has three columns, ``date``, ``instrument`` and ``close``, and two instruments: ``FUND``, which the idea
trades, and ``INDEX``, which it must beat. ``FUND`` follows ``INDEX`` with noise of its own, and both swing around a slow
rise. Everything here is made up: a result on it says nothing of the idea. Usage::

    python generate.py            # writes data/ next to this script
    python generate.py --out DIR

The same seed gives the same bytes.
"""

from __future__ import annotations

import argparse
import csv
from datetime import date
from pathlib import Path

import numpy as np

from quant_lab.pit.calendar import TradingCalendar

SEED = 7
DATA_START, DATA_END = date(2015, 1, 2), date(2024, 12, 31)
DRIFT, NOISE, OWN_NOISE = 0.0003, 0.009, 0.004  # a day
CYCLE, SWING = 90, 0.04  # sessions, log points


def generate(out: Path, seed: int = SEED) -> None:
    rng = np.random.default_rng(seed)
    sessions = TradingCalendar("XNYS").sessions_in_range(DATA_START, DATA_END)
    n = len(sessions)
    swing = SWING * np.sin(2 * np.pi * np.arange(n) / CYCLE)
    index = np.cumsum(DRIFT + NOISE * rng.standard_normal(n)) + swing
    fund = index + np.cumsum(OWN_NOISE * rng.standard_normal(n))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "prices.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(("date", "instrument", "close"))
        for name, path in (("FUND", fund), ("INDEX", index)):
            writer.writerows(
                (d.isoformat(), name, f"{100.0 * np.exp(x):.4f}") for d, x in zip(sessions, path, strict=True)
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    generate(args.out, args.seed)


if __name__ == "__main__":
    main()
