"""Generate the synthetic data of the text novelty strategy example (seed 7).

The data are the phase 1 panel example's (``examples/panel_synthetic/generate.py``, run as is, no copy of its
logic): ten entities file monthly from March 2023 to June 2024, each filing reuses part of the entity's previous
filing's words, and after a filing becomes tradable the entity drifts over the following month by
``DRIFT * (novelty - 0.525)`` (the panel generator's ``DRIFT``, the planted effect; this script does not change
it). The series ``tr`` (total return indexes) and ``members`` (every entity a member from the start) are the
panel's. On top of them this script adds, each from its own named constant:

- a monthly cash rate (series ``rate``, entity ``cash``): ``CASH_RATE`` percent a year, known on the first
  session of each month before the open;
- ``LATE_DOCS``: filings (entity, panel month index) first known ``LATE_DAYS`` days after their release (a late
  feed). The panel planted their drift from the release, so a strategy reading the known-at clock misses part of
  it, as it would on real data;
- ``REVISED``: filings amended ``REVISION_DAYS`` days after their release by a new document (``<doc_id>_rev1``,
  same entity and type) that replaces ``REVISION_SHARE`` of the words. The amendment becomes the entity's latest
  filing, and it carries no drift of its own;
- ``vectors/``: an embedding set of every chunk, from a hashing encoder: each token maps to a fixed standard
  normal vector of ``DIM`` dimensions (seeded by the token's sha256), a chunk's vector is the sum over its tokens,
  so ``novelty.embedding`` tracks ``novelty.terms``. The encoder card states a training cutoff,
  ``ENCODER_CUTOFF``, inside the backtest period (2023-01-01 to 2024-12-31): an encoder-based variant of the
  strategy has decisions on both sides of the card split, and its documents known on or before the cutoff are
  disclosed as read by an encoder that may know them.

The panel's ``events.jsonl`` is removed: the strategy reads the documents, not the events.

The panel generator is found beside this example's folder (``../panel_synthetic/generate.py``), else in the
repository that holds the ``quant_lab`` package (``examples/panel_synthetic/generate.py``), so a copy of this
folder elsewhere still generates. Everything here is made up. Usage::

    python generate.py            # writes data/ next to this script
    python generate.py --out DIR

Files written: ``documents.jsonl``, ``series.csv`` (``tr``, ``members``, ``rate``) and ``vectors/``. The same
seed gives the same bytes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import runpy
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np

import quant_lab
from quant_lab.data.records import Document, EntityRef, KnownAt
from quant_lab.encode.cards import EncoderCard
from quant_lab.encode.embed import text_sha256
from quant_lab.encode.store import EmbeddingSet, save_embedding_set
from quant_lab.measures.base import default_tokenizer
from quant_lab.pit.calendar import TradingCalendar
from quant_lab.sources.files import chunk_document

SEED = 7
CASH_RATE = 2.0  # percent a year
LATE_DOCS = (("E02", 4), ("E06", 9), ("E09", 13))  # (entity, panel month index): known LATE_DAYS late
LATE_DAYS = 9
REVISED = (("E04", 6), ("E08", 11))  # (entity, panel month index): amended REVISION_DAYS later
REVISION_DAYS = 5
REVISION_SHARE = 0.1  # share of the words an amendment replaces
DIM = 64  # hashing encoder width
ENCODER_CUTOFF = date(2023, 12, 31)  # inside the backtest period
ENCODER_RELEASE = date(2024, 2, 15)
PANEL = Path("panel_synthetic") / "generate.py"


def panel_module() -> dict:
    """The panel example's generator module (its globals), found beside this folder, in the package or in the repository."""
    for root in (
        Path(__file__).resolve().parents[1],
        Path(quant_lab.__file__).resolve().parent / "examples",  # an installed package
        Path(quant_lab.__file__).resolve().parents[2] / "examples",  # a source checkout
    ):
        if (root / PANEL).is_file():
            return runpy.run_path(str(root / PANEL), run_name="panel_generate")
    raise FileNotFoundError(f"the panel example's generator {PANEL.as_posix()} was not found")


def _token_vector(token: str) -> np.ndarray:
    seed = int(hashlib.sha256(token.encode("utf-8")).hexdigest()[:16], 16)
    return np.random.default_rng(seed).standard_normal(DIM)


def encode(text: str) -> np.ndarray:
    """The hashing encoder: the sum of the token vectors of ``text`` (default tokenizer)."""
    tokens = default_tokenizer(text)
    if not tokens:
        raise ValueError("a chunk with no token has no vector")
    return np.sum([_token_vector(t) for t in tokens], axis=0)


def _document(row: dict) -> Document:
    return Document(
        row["doc_id"],
        EntityRef(row["entity"]["scheme"], row["entity"]["value"]),
        row["doc_type"],
        datetime.fromisoformat(row["released_at"]),
        KnownAt(datetime.fromisoformat(row["known_at"]), row["known_at_kind"], row["known_at_basis"]),
        {"text": row["text"]},
    )


def _amend(text: str, rng: np.random.Generator, vocab: list[str]) -> str:
    paragraphs = []
    for para in text.split("\n\n"):
        words = para.rstrip(".").split(" ")
        replace = rng.random(len(words)) < REVISION_SHARE
        paragraphs.append(
            " ".join(str(rng.choice(vocab)) if r else w for w, r in zip(words, replace, strict=True))
        )
    return ".\n\n".join(paragraphs) + "."


def generate(out: Path, seed: int = SEED) -> None:
    panel = panel_module()
    panel["generate"](out, seed)
    (out / "events.jsonl").unlink()
    iso, series_row = panel["iso"], panel["series_row"]
    vocab = panel["vocabulary"](np.random.default_rng(seed))  # the panel's vocabulary (its first draw)
    rng = np.random.default_rng([seed, 1])  # this script's own stream: the panel's draws are untouched

    docs = [json.loads(line) for line in (out / "documents.jsonl").read_text(encoding="utf-8").splitlines()]
    late = {f"{e}_{m:02d}" for e, m in LATE_DOCS}
    revised = {f"{e}_{m:02d}" for e, m in REVISED}
    rows = []
    for row in docs:
        if row["doc_id"] in late:
            row["known_at"] = iso(datetime.fromisoformat(row["known_at"]) + timedelta(days=LATE_DAYS))
        rows.append(row)
        if row["doc_id"] in revised:
            at = iso(datetime.fromisoformat(row["released_at"]) + timedelta(days=REVISION_DAYS))
            rows.append({**row, "doc_id": row["doc_id"] + "_rev1", "released_at": at, "known_at": at,
                         "text": _amend(row["text"], rng, vocab)})  # fmt: skip
    with (out / "documents.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    with (out / "series.csv").open(encoding="utf-8", newline="") as fh:
        series = list(csv.DictReader(fh))
    cal = TradingCalendar("XNYS")
    month = None
    ny = panel["NY"]
    for d in cal.sessions_in_range(date(2022, 12, 1), date(2024, 12, 31)):
        if d.month != month:
            month = d.month
            series.append(
                series_row("rate", "cash", d, datetime.combine(d, time(7, 0), tzinfo=ny), CASH_RATE)
            )
    with (out / "series.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(series[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(series)

    card = EncoderCard(
        model_id="example/hashing-encoder",
        revision=f"seed-{seed}",
        dim=DIM,
        release_date=ENCODER_RELEASE,
        release_source="synthetic example: generated with the data",
        training_cutoff=ENCODER_CUTOFF,
        cutoff_source="synthetic example: stated with the data",
        licence="MIT",
    )
    chunk_ids, hashes, vectors = [], [], []
    for row in rows:
        for c in chunk_document(_document(row)):
            chunk_ids.append(c.chunk_id)
            hashes.append(text_sha256(c.text))
            vectors.append(encode(c.text))
    save_embedding_set(EmbeddingSet(np.array(vectors), chunk_ids, hashes, card), out / "vectors")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    generate(args.out, args.seed)


if __name__ == "__main__":
    main()
