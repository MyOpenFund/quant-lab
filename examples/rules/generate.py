"""Generate the synthetic prices of the formula examples (seed 7).

Two small files, so that each sheet reads only what it trades:

- ``index.csv``: one fund, ``IDX``. Its total return drifts up slowly, swings with a period of ``CYCLE`` sessions
  and adds daily noise, so trends, falls, rebounds and new highs all happen within a year. It pays a dividend each
  quarter and splits 2 for 1 on ``SPLIT_DATE``, inside the backtest period: the formulas read the adjusted level.
- ``etfs.csv``: ten funds, ``E01`` to ``E10``, all with the same steady drift plus noise, no
  dividend and no split. None is better than another, so past winners say nothing of the next week.

Prices start in June 2022, a year before the backtest period (July 2023 to March 2024), so a one-year window is
full at the first decision. Every price is known at its session's close. Everything here is made up. The swing of
``IDX`` repeats, so a gain on it is a gain on a drawn curve and says nothing of a rule's worth. Usage::

    python generate.py            # writes data/ next to this script
    python generate.py --out DIR

The same seed gives the same bytes.
"""

from __future__ import annotations

import argparse
import csv
from datetime import UTC, date
from pathlib import Path

import numpy as np

from quant_lab.pit.calendar import TradingCalendar

SEED = 7
DATA_START, DATA_END = date(2022, 6, 1), date(2024, 4, 12)
CYCLE, SWING = 60, 0.05  # sessions, log points
DRIFT, NOISE = 0.0006, 0.007  # a day
ETF_DRIFT = 0.0003  # a day, the same for the ten funds: no fund is better than another
SPLIT_DATE, ANNOUNCED = date(2023, 11, 15), 10  # actions are known this many sessions before
DIVIDEND, DIVIDEND_EVERY = 0.6, 63  # an amount per share after the split, and sessions between two
FIELDS = (
    "series_id",
    "entity",
    "valid_date",
    "observed_at",
    "known_at",
    "known_at_kind",
    "known_at_basis",
    "value",
)


def _write(path: Path, rows: list[dict]) -> None:
    rows.sort(key=lambda r: (r["series_id"], r["entity"], r["valid_date"]))
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(FIELDS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def generate(out: Path, seed: int = SEED) -> None:
    rng = np.random.default_rng(seed)
    cal = TradingCalendar("XNYS")
    sessions = cal.sessions_in_range(DATA_START, DATA_END)
    n = len(sessions)
    split = sessions.index(SPLIT_DATE)

    def row(series_id: str, entity: str, t: int, known: int, value: float) -> dict:
        at = cal.close_utc(sessions[known]).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        return {
            "series_id": series_id, "entity": entity, "valid_date": sessions[t].isoformat(), "observed_at": at,
            "known_at": at, "known_at_kind": "published", "known_at_basis": "synthetic", "value": f"{value:.6f}",
        }  # fmt: skip

    swing = SWING * np.sin(2 * np.pi * np.arange(n) / CYCLE)
    ret = np.exp(DRIFT + np.diff(swing, prepend=swing[0]) + NOISE * rng.standard_normal(n)) - 1.0
    price, index = 200.0, []
    for t in range(n):
        if t:
            pays = DIVIDEND * (1 if t >= split else 2) if t % DIVIDEND_EVERY == 0 else 0.0
            price = price * (1.0 + ret[t]) - pays
            if t == split:
                price /= 2.0
                index.append(row("splits", "IDX", t, t - ANNOUNCED, 2.0))
            if pays:
                index.append(row("dividends", "IDX", t, t - ANNOUNCED, pays))
        index.append(row("close", "IDX", t, t, price))

    etfs = []
    for i in range(1, 11):
        path = 100.0 * np.exp(np.cumsum(ETF_DRIFT + 0.01 * rng.standard_normal(n)))
        etfs += [row("close", f"E{i:02d}", t, t, path[t]) for t in range(n)]

    out.mkdir(parents=True, exist_ok=True)
    _write(out / "index.csv", index)
    _write(out / "etfs.csv", etfs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    generate(args.out, args.seed)


if __name__ == "__main__":
    main()
