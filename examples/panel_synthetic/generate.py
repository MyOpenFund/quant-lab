"""Generate the synthetic data of the panel example (seed 7).

Ten entities each publish a monthly filing for sixteen months. Each filing reuses part of the entity's
previous filing's words and replaces the rest with new ones (the filing's *novelty*, drawn uniformly).
Each entity's total return index is a random walk; after a filing becomes tradable, the entity drifts
over the following month by an amount that grows with the filing's novelty, centred so that the average
filing adds nothing. That is the planted effect: a more novel filing comes with a higher return over
the next month than the other entities' returns.

Everything here is made up: no real text or price is involved. Usage::

    python generate.py            # writes data/ next to this script
    python generate.py --out DIR

Files written: ``documents.jsonl``, ``events.jsonl`` and ``series.csv`` (series ``tr``, the total return
indexes, and ``members``, the universe: every entity a member from the start). The same seed gives the
same files.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from quant_lab.pit.availability import AvailabilityRule
from quant_lab.pit.calendar import TradingCalendar

SEED = 7
N_ENTITIES = 10
N_MONTHS = 16
WORDS_PER_PARAGRAPH = 20
DRIFT = 0.12  # abnormal log return over the month after a filing, per unit of centred novelty
NY = ZoneInfo("America/New_York")
SYLLABLES = ["ba", "de", "ki", "lo", "mu", "na", "pe", "ri", "so", "tu", "va", "ze"]


def vocabulary(rng: np.random.Generator, size: int = 600) -> list[str]:
    words: set[str] = set()
    while len(words) < size:
        words.add("".join(rng.choice(SYLLABLES, size=int(rng.integers(2, 4)))))
    return sorted(words)


def iso(t: datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def series_row(series_id: str, entity: str, d: date, observed: datetime, value: float) -> dict:
    return {
        "series_id": series_id,
        "entity": entity,
        "valid_date": d.isoformat(),
        "observed_at": iso(observed),
        "known_at": iso(observed + timedelta(hours=1)),
        "known_at_kind": "published",
        "known_at_basis": "synthetic",
        "value": f"{value:.6f}",
    }


def generate(out: Path, seed: int = SEED) -> None:
    rng = np.random.default_rng(seed)
    cal = TradingCalendar("XNYS")
    rule = AvailabilityRule()
    sessions = cal.sessions_in_range(date(2022, 12, 1), date(2024, 12, 31))
    index = {d: i for i, d in enumerate(sessions)}
    vocab = vocabulary(rng)
    entities = [f"E{i:02d}" for i in range(1, N_ENTITIES + 1)]
    docs, events, rows = [], [], []
    for e in entities:
        log_tr = np.cumsum(rng.normal(0.0002, 0.01, len(sessions)))
        words = list(rng.choice(vocab, size=2 * WORDS_PER_PARAGRAPH))
        for m in range(N_MONTHS):
            year, month = 2023 + (2 + m) // 12, (2 + m) % 12 + 1
            day = date(year, month, int(rng.integers(3, 25)))
            at = datetime.combine(day, time(int(rng.integers(8, 19)), 0), tzinfo=NY)
            s = float(rng.uniform(0.05, 1.0))
            if m:
                replace = rng.random(len(words)) < s
                for half in (0, WORDS_PER_PARAGRAPH):  # no paragraph repeats the previous one verbatim
                    if not replace[half : half + WORDS_PER_PARAGRAPH].any():
                        replace[half + int(rng.integers(WORDS_PER_PARAGRAPH))] = True
                words = [str(rng.choice(vocab)) if r else w for w, r in zip(words, replace, strict=True)]
            text = (
                " ".join(words[:WORDS_PER_PARAGRAPH]) + ".\n\n" + " ".join(words[WORDS_PER_PARAGRAPH:]) + "."
            )
            doc_id = f"{e}_{m:02d}"
            docs.append(
                {
                    "doc_id": doc_id,
                    "entity": {"scheme": "code", "value": e},
                    "doc_type": "filing",
                    "released_at": iso(at),
                    "known_at": iso(at),
                    "known_at_kind": "published",
                    "known_at_basis": "synthetic",
                    "text": text,
                }
            )
            events.append(
                {
                    "event_type": "filing",
                    "event_id": doc_id,
                    "entity": {"scheme": "code", "value": e},
                    "event_time": iso(at),
                    "doc_ids": [doc_id],
                    "attrs": {},
                }
            )
            if m:  # the planted drift over sessions 2..22 after the filing becomes tradable
                first = index[rule.first_tradable_session(at)]
                steps = np.clip(np.arange(len(sessions)) - first, 0, 21)  # 1 at session 2 ... 21 at 22
                log_tr += DRIFT * (s - 0.525) * steps / 21
        for d, v in zip(sessions, 100.0 * np.exp(log_tr), strict=True):
            rows.append(series_row("tr", e, d, datetime.combine(d, time(16, 0), tzinfo=NY), float(v)))
        start = datetime(2022, 11, 30, 12, 0, tzinfo=UTC)
        rows.append(series_row("members", e, date(2022, 12, 1), start, 1.0))

    out.mkdir(parents=True, exist_ok=True)
    with (out / "documents.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for row in docs:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    with (out / "events.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for row in events:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    with (out / "series.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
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
