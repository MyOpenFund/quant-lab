"""Generate the synthetic data of the event example (seed 7).

One entity publishes a note every 8 to 14 trading sessions. Each note reuses part of the previous note's
words and replaces the rest with new ones; its synthetic embedding moves away from the previous one by
the same amount (the note's *novelty*, drawn uniformly). On the note's session a series jumps by an
amount that grows with that novelty, in a random direction. That is the planted effect: a more novel
note comes with a larger move on its day.

Everything here is made up: no real text, price or encoder is involved. Usage::

    python generate.py            # writes data/ next to this script
    python generate.py --out DIR

Files written: ``documents.jsonl``, ``events.jsonl``, ``series.csv`` and ``vectors/`` (an embedding set
with its encoder card). The same seed gives the same files.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from quant_lab.data.records import Document, EntityRef, KnownAt
from quant_lab.encode.cards import EncoderCard
from quant_lab.encode.embed import text_sha256
from quant_lab.encode.store import EmbeddingSet, save_embedding_set
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.sources.files import chunk_document

SEED = 7
N_EVENTS = 60
DIM = 16
WORDS_PER_PARAGRAPH = 20
NY = ZoneInfo("America/New_York")
SYLLABLES = ["ba", "de", "ki", "lo", "mu", "na", "pe", "ri", "so", "tu", "va", "ze"]


def vocabulary(rng: np.random.Generator, size: int = 600) -> list[str]:
    words: set[str] = set()
    while len(words) < size:
        words.add("".join(rng.choice(SYLLABLES, size=int(rng.integers(2, 4)))))
    return sorted(words)


def iso(t: datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def generate(out: Path, seed: int = SEED) -> None:
    rng = np.random.default_rng(seed)
    cal = TradingCalendar("XNYS")
    sessions = cal.sessions_in_range(date(2022, 9, 1), date(2025, 12, 31))
    start = sessions.index(date(2023, 2, 1))
    pos = start + np.concatenate([[0], np.cumsum(rng.integers(8, 15, N_EVENTS - 1))])
    days = [sessions[int(k)] for k in pos]
    vocab = vocabulary(rng)
    novelty = rng.uniform(0.05, 1.0, N_EVENTS)

    docs, events, rows = [], [], []
    words = list(rng.choice(vocab, size=2 * WORDS_PER_PARAGRAPH))
    direction = rng.standard_normal(DIM)
    direction /= np.linalg.norm(direction)
    doc_dirs = []
    for i, d in enumerate(days):
        s = float(novelty[i])
        if i:  # keep a share 1 - s of the previous words, replace the rest
            replace = rng.random(len(words)) < s
            for half in (0, WORDS_PER_PARAGRAPH):  # no paragraph repeats the previous one verbatim
                if not replace[half : half + WORDS_PER_PARAGRAPH].any():
                    replace[half + int(rng.integers(WORDS_PER_PARAGRAPH))] = True
            words = [str(rng.choice(vocab)) if r else w for w, r in zip(words, replace, strict=True)]
            fresh = rng.standard_normal(DIM)
            fresh -= fresh @ direction * direction
            fresh /= np.linalg.norm(fresh)
            direction = np.cos(s * np.pi / 2) * direction + np.sin(s * np.pi / 2) * fresh
        doc_dirs.append(direction.copy())
        text = (
            " ".join(words[:WORDS_PER_PARAGRAPH])
            + ".\n\n"
            + " ".join(words[WORDS_PER_PARAGRAPH:])
            + "."
        )
        at = datetime.combine(d, time(14, 0), tzinfo=NY)
        released, known = at - timedelta(hours=2), at - timedelta(hours=1)
        doc_id, event_id = f"note_{i:03d}", f"ev_{i:03d}"
        docs.append(
            {
                "doc_id": doc_id,
                "entity": {"scheme": "code", "value": "A"},
                "doc_type": "note",
                "released_at": iso(released),
                "known_at": iso(known),
                "known_at_kind": "published",
                "known_at_basis": "synthetic",
                "text": text,
            }
        )
        events.append(
            {
                "event_type": "note",
                "event_id": event_id,
                "entity": {"scheme": "code", "value": "A"},
                "event_time": iso(at),
                "doc_ids": [doc_id],
                "attrs": {},
            }
        )

    # the series: a random walk with a jump on each note's session, its size growing with the novelty
    values = 4.0 + np.cumsum(rng.normal(0.0, 0.01, len(sessions)))
    for i, d in enumerate(days):
        jump = (0.005 + 0.03 * novelty[i]) * rng.choice([-1.0, 1.0])
        values[sessions.index(d) :] += jump
    for d, v in zip(sessions, values, strict=True):
        observed = datetime.combine(d, time(16, 0), tzinfo=NY)
        rows.append(
            {
                "series_id": "y",
                "entity": "Y",
                "valid_date": d.isoformat(),
                "observed_at": iso(observed),
                "known_at": iso(observed + timedelta(hours=1)),
                "known_at_kind": "published",
                "known_at_basis": "synthetic",
                "value": f"{v:.6f}",
            }
        )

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

    # synthetic embeddings: each chunk near its note's direction
    card = EncoderCard(
        model_id="example/synthetic-encoder",
        revision="seed-7",
        dim=DIM,
        release_date=date(2022, 6, 1),
        release_source="synthetic example: generated with the data",
        training_cutoff=None,
        cutoff_source=None,
        licence="MIT",
    )
    chunk_ids, hashes, vectors = [], [], []
    for row, base in zip(docs, doc_dirs, strict=True):
        doc = Document(
            row["doc_id"],
            EntityRef("code", "A"),
            "note",
            datetime.fromisoformat(row["released_at"]),
            KnownAt(datetime.fromisoformat(row["known_at"]), "published", "synthetic"),
            {"text": row["text"]},
        )
        for c in chunk_document(doc):
            chunk_ids.append(c.chunk_id)
            hashes.append(text_sha256(c.text))
            vectors.append(base + rng.normal(0.0, 0.05, DIM))
    save_embedding_set(EmbeddingSet(np.array(vectors), chunk_ids, hashes, card), out / "vectors")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    generate(args.out, args.seed)


if __name__ == "__main__":
    main()
