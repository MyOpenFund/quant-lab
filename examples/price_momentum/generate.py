"""Generate the synthetic data of the price momentum example (seed 7).

Thirty entities trade on XNYS. Each entity's daily total return is ``DRIFT * z + NOISE * eps``: ``z`` is a
persistent AR(1) (``RHO``, unit variance) and ``eps`` standard normal noise. That is the planted effect: an
entity whose ``z`` is high has drifted up over the past months and keeps drifting up, so the past winners of
a momentum sort earn more over the next week than the past losers.

The closes are raw, as an exchange prints them:

- ``DIVIDEND_ENTITIES`` pay a quarterly dividend (``DIVIDEND_YIELD`` of the close on the announcement day),
  announced ``ANNOUNCE_SESSIONS`` sessions before the ex-date; the close drops by the amount on the ex-date;
- ``SPLITS`` lists three splits (entity, ex-date, factor), announced the same way; the close is divided by the
  factor on the ex-date.

Prices start at ``DATA_START``, half a year before the backtest period (2010-01-01 to 2019-12-31), so the
momentum look-back is filled at the first decision. The universe (series ``members``) holds every entity from
the start but two: ``ENTRANT`` lists and joins on ``ENTRY_DATE``; ``DELISTED`` prints its last close on
``LAST_PRINT`` and then nothing more, no final price and no exit row (the engine's delisting policy closes it).
``LAST_PRINT`` falls where the strategy holds ``DELISTED`` (a past winner, held long), so the run books the
delisting return.

Two data incidents: ``LATE_PRINT`` (entity, session) is first published ``LATE_SESSIONS`` sessions after its
session, in the evening; ``CORRECTION`` (entity, session, factor) is printed wrong (true close times the
factor) at the close, then corrected the same evening (``CORRECTION_HOUR`` New York), before the next session;
the strategy holds that entity then, so the correction is booked.

A monthly cash rate (series ``rate``, entity ``cash``) is ``CASH_RATE`` percent, published on the first session
of each month before the open.

Every price row is known at its session close (the calendar's close, 13:00 on early-close days). Everything
here is made up. Usage::

    python generate.py            # writes data/ next to this script
    python generate.py --out DIR

File written: ``series.csv`` (series ``close``, ``dividends``, ``splits``, ``members`` and ``rate``). The same
seed gives the same bytes.
"""

from __future__ import annotations

import argparse
import csv
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from quant_lab.pit.calendar import TradingCalendar

SEED = 7
CALENDAR = "XNYS"
DATA_START = date(2009, 6, 1)
DATA_END = date(2019, 12, 31)
N_ENTITIES = 30
DRIFT = 0.0006  # daily drift per unit of z: the planted effect (chosen on a grid, docs/BACKTEST.md, Examples)
RHO = 0.999  # persistence of z
NOISE = 0.015  # daily noise
START_PRICE = (20.0, 120.0)  # first close drawn uniformly in this range
DIVIDEND_ENTITIES = tuple(f"E{i:02d}" for i in range(1, 11))
DIVIDEND_YIELD = 0.005  # per quarter, of the close on the announcement day
DIVIDEND_MONTHS = (2, 5, 8, 11)  # ex-date: the first session on or after the 15th of these months
ANNOUNCE_SESSIONS = 10  # actions are known at the close this many sessions before their ex-date
SPLITS = (("E11", date(2016, 6, 15), 2.0), ("E12", date(2017, 9, 13), 3.0), ("E13", date(2018, 11, 14), 2.0))
ENTRANT, ENTRY_DATE = "E30", date(2017, 3, 1)
DELISTED, LAST_PRINT = "E29", date(2018, 6, 13)
LATE_PRINT, LATE_SESSIONS = ("E05", date(2016, 9, 14)), 2
CORRECTION, CORRECTION_HOUR = ("E07", date(2018, 5, 17), 1.03), 19
CASH_RATE = 1.5  # percent a year
NY = ZoneInfo("America/New_York")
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


def iso(t: datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def series_row(
    series_id: str, entity: str, d: date, observed: datetime, known: datetime, value: float
) -> dict:
    return {
        "series_id": series_id,
        "entity": entity,
        "valid_date": d.isoformat(),
        "observed_at": iso(observed),
        "known_at": iso(known),
        "known_at_kind": "published",
        "known_at_basis": "synthetic",
        "value": f"{value:.6f}",
    }


def _ex_dates(cal: TradingCalendar, sessions: list[date]) -> list[date]:
    out = []
    for year in range(sessions[0].year, sessions[-1].year + 1):
        for month in DIVIDEND_MONTHS:
            d = date(year, month, 15)
            x = d if cal.is_session(d) else cal.next_session(d)
            if sessions[ANNOUNCE_SESSIONS] <= x <= sessions[-1]:
                out.append(x)
    return out


def generate(out: Path, seed: int = SEED) -> None:
    rng = np.random.default_rng(seed)
    cal = TradingCalendar(CALENDAR)
    sessions = cal.sessions_in_range(DATA_START, DATA_END)
    index = {d: i for i, d in enumerate(sessions)}
    n = len(sessions)
    close = [cal.close_utc(d) for d in sessions]
    entities = [f"E{i:02d}" for i in range(1, N_ENTITIES + 1)]
    ex_dates = _ex_dates(cal, sessions)
    splits = {(e, x): k for e, x, k in SPLITS}
    late_e, late_s = LATE_PRINT
    corr_e, corr_s, corr_f = CORRECTION
    rows: list[dict] = []
    for e in entities:
        z = np.empty(n)
        z[0] = rng.standard_normal()
        shocks = rng.standard_normal(n) * np.sqrt(1.0 - RHO**2)
        for t in range(1, n):
            z[t] = RHO * z[t - 1] + shocks[t]
        ret = DRIFT * z + NOISE * rng.standard_normal(n)
        p0 = float(rng.uniform(*START_PRICE))
        first = index[ENTRY_DATE] if e == ENTRANT else 0
        last = index[LAST_PRINT] if e == DELISTED else n - 1
        pending: dict[int, float] = {}  # ex-date index -> dividend amount, once announced
        price = p0
        for t in range(first, last + 1):
            d = sessions[t]
            if t > first:
                k = splits.get((e, d), 1.0)
                div = pending.pop(t, 0.0)
                price = (1.0 + ret[t]) * price / k - div  # total return (P_t k + D k) / P_{t-1} = 1 + ret
            if e in DIVIDEND_ENTITIES:
                for x in ex_dates:
                    if index[x] - ANNOUNCE_SESSIONS == t and index[x] <= last:
                        amount = round(price * DIVIDEND_YIELD, 4)
                        pending[index[x]] = amount
                        rows.append(series_row("dividends", e, x, close[t], close[t], amount))
            for se, x, k in SPLITS:
                if se == e and index[x] - ANNOUNCE_SESSIONS == t:
                    rows.append(series_row("splits", e, x, close[t], close[t], k))
            if (e, d) == (late_e, late_s):
                known = datetime.combine(sessions[t + LATE_SESSIONS], time(20, 0), NY)
                rows.append(series_row("close", e, d, close[t], known, price))
            elif (e, d) == (corr_e, corr_s):
                rows.append(series_row("close", e, d, close[t], close[t], price * corr_f))
                fixed = datetime.combine(d, time(CORRECTION_HOUR, 0), NY)
                rows.append(series_row("close", e, d, close[t], fixed, price))
            else:
                rows.append(series_row("close", e, d, close[t], close[t], price))
        if e == ENTRANT:
            joined = datetime.combine(ENTRY_DATE, time(8, 0), NY)
            rows.append(series_row("members", e, ENTRY_DATE, joined, joined, 1.0))
        else:
            start = datetime.combine(DATA_START - timedelta(days=1), time(12, 0), NY)
            rows.append(series_row("members", e, DATA_START, start, start, 1.0))
    month = None
    for d in sessions:
        if d.month != month:
            month = d.month
            at = datetime.combine(d, time(8, 0), NY)
            rows.append(series_row("rate", "cash", d, at, at, CASH_RATE))
    rows.sort(key=lambda r: (r["series_id"], r["entity"], r["valid_date"], r["known_at"]))

    out.mkdir(parents=True, exist_ok=True)
    with (out / "series.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(FIELDS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    generate(args.out, args.seed)


if __name__ == "__main__":
    main()
