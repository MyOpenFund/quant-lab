"""Generate every synthetic fixture deterministically (seed 1).

Run ``python tests/fixtures/make_fixtures.py`` to rewrite ``tests/fixtures/data/``. Text outputs are
byte-stable; Parquet outputs are content-stable (their footer names the writing pyarrow version).
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from quant_lab.encode.cards import EncoderCard
from quant_lab.encode.embed import text_sha256
from quant_lab.encode.store import INDEX_FILE, META_FILE, VECTORS_FILE, EmbeddingSet, save_embedding_set
from quant_lab.sources.files import FileDocuments

SEED = 1
OUT = Path(__file__).resolve().parent / "data"
ENTITIES = ["E1", "E2", "E3"]
WORDS = [
    "growth",
    "inflation",
    "rates",
    "demand",
    "supply",
    "outlook",
    "risk",
    "guidance",
    "margin",
    "cost",
    "price",
    "volume",
    "credit",
    "policy",
    "forecast",
    "revenue",
    "capacity",
    "orders",
    "labour",
    "energy",
]
CATALOGUE_KNOWN = datetime(2026, 12, 20, 0, 0, tzinfo=UTC)
VECTOR_CARD = EncoderCard(
    model_id="synthetic/fixture-encoder",
    revision="fixture-1",
    dim=8,
    release_date=date(2024, 1, 1),
    release_source="synthetic fixture",
    training_cutoff=None,
    cutoff_source=None,
    licence="MIT",
    prefixes={},
)


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _text(rng: np.random.Generator, paragraphs: int = 2) -> str:
    paras = []
    for _ in range(paragraphs):
        n = int(rng.integers(6, 12))
        paras.append(" ".join(rng.choice(WORDS, size=n)) + ".")
    return "\n\n".join(paras)


def _doc_row(rng, doc_id, k, *, kind=None, precision=None, released=None, known=None):
    released = released or datetime(2025, 1, 6, 13, 0, tzinfo=UTC) + timedelta(days=30 * k)
    kind = kind or ("estimated" if k % 4 == 3 else "published")
    if known is None:
        known = released + (timedelta(days=1) if kind == "estimated" else timedelta(hours=2))
    row = {
        "doc_id": doc_id,
        "entity": {"scheme": "code", "value": ENTITIES[k % len(ENTITIES)]},
        "doc_type": "report" if k % 2 == 0 else "note",
        "released_at": _iso(released),
        "known_at": _iso(known),
        "known_at_kind": kind,
        "known_at_basis": "default_delay_1d" if kind == "estimated" else "stamped_by_producer",
    }
    if k % 3 == 2:
        row["parts"] = {"summary": _text(rng, 1), "body": _text(rng, 2)}
    else:
        row["text"] = _text(rng, 2)
    if precision is not None:
        row["date_precision"] = precision
    return row


TEXT_ENTITIES = ["E1", "E2", "E3", "E4"]
TEXT_TYPES = ["report", "note"]


def _text_catalog_rows(rng: np.random.Generator) -> list[dict]:
    """Several entities, each with repeated doc types every 90 days from mid-2024 to early 2026 (around
    T0 = 2025-06-30), single-part ``text`` documents known two hours after release. One extra document,
    ``late_E1_report``, is released before T0 but known only after it (a late-known reference)."""
    rows = []
    start = datetime(2024, 7, 1, 13, 0, tzinfo=UTC)
    for e, ent in enumerate(TEXT_ENTITIES):
        for t, doc_type in enumerate(TEXT_TYPES):
            for k in range(7):
                released = start + timedelta(days=90 * k + 7 * e + 3 * t)
                rows.append(
                    {
                        "doc_id": f"{ent}_{doc_type}_{k}",
                        "entity": {"scheme": "code", "value": ent},
                        "doc_type": doc_type,
                        "released_at": _iso(released),
                        "known_at": _iso(released + timedelta(hours=2)),
                        "known_at_kind": "published",
                        "known_at_basis": "stamped_by_producer",
                        "text": _text(rng, 2),
                    }
                )
    released = datetime(2025, 6, 20, 13, 0, tzinfo=UTC)
    rows.append(
        {
            "doc_id": "late_E1_report",
            "entity": {"scheme": "code", "value": "E1"},
            "doc_type": "report",
            "released_at": _iso(released),
            "known_at": _iso(released + timedelta(days=20)),
            "known_at_kind": "estimated",
            "known_at_basis": "late_publication_20d",
            "text": _text(rng, 2),
        }
    )
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    text = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8", newline="\n")


def _write_parquet(path: Path, df: pd.DataFrame) -> None:
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, path, compression="snappy")


def _level_frame(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    start = date(2025, 1, 3)
    for ent in ("E1", "E2"):
        level = 100.0
        for w in range(52):
            valid = start + timedelta(weeks=w)
            observed = datetime(valid.year, valid.month, valid.day, 21, 0, tzinfo=UTC)
            level += float(rng.normal(0, 1))
            estimated = w % 2 == 1
            rows.append(
                {
                    "series_id": "level",
                    "entity": ent,
                    "valid_date": valid,
                    "observed_at": observed,
                    "known_at": observed + timedelta(hours=1),
                    "known_at_kind": "estimated" if estimated else "published",
                    "known_at_basis": "close_plus_default_delay" if estimated else "stamped_by_producer",
                    "value": round(level, 6),
                }
            )
    revised = rng.choice(len(rows), size=5, replace=False)
    for i in sorted(int(x) for x in revised):
        r = dict(rows[i])
        r["known_at"] = r["known_at"] + timedelta(days=7)
        r["known_at_kind"] = "published"
        r["known_at_basis"] = "revision"
        r["value"] = round(r["value"] + float(rng.normal(0, 0.5)), 6)
        rows.append(r)
    return pd.DataFrame(rows)


def _catalogue_frame() -> pd.DataFrame:
    rows = [
        {
            "series_id": "catalogue",
            "entity": ent,
            "valid_date": date(2020, 1, 1),
            "observed_at": CATALOGUE_KNOWN,
            "known_at": CATALOGUE_KNOWN,
            "known_at_kind": "published",
            "known_at_basis": "catalogue_release",
            "value": 1.0,
        }
        for ent in ENTITIES
    ]
    return pd.DataFrame(rows)


def _utc_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("observed_at", "known_at"):
        out[col] = pd.to_datetime(list(out[col]), utc=True)
    return out


def generate(out: Path = OUT) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    written: list[Path] = []

    def target(name: str) -> Path:
        p = out / name
        written.append(p)
        return p

    _write_jsonl(target("docs.jsonl"), [_doc_row(rng, f"doc_{k:02d}", k) for k in range(12)])

    mixed = [_doc_row(rng, f"good_{k}", k) for k in range(3)]
    mixed.append(_doc_row(rng, "excluded_1", 3))
    mixed.append(_doc_row(rng, "month_precision", 4, precision="month"))
    mixed.append(_doc_row(rng, "year_precision", 5, precision="year"))
    mixed.append(_doc_row(rng, "undated_1", 6, precision="undated"))
    mixed.append(
        _doc_row(
            rng,
            "placeholder_jan1",
            7,
            precision="placeholder",
            released=datetime(2025, 1, 1, 0, 0, tzinfo=UTC),
        )
    )
    mixed.append(_doc_row(rng, "day_explicit", 8, precision="day"))
    _write_jsonl(target("docs_mixed.jsonl"), mixed)

    exclusions = [{"doc_id": "excluded_1", "reason": "duplicate of good_0", "reference": "fixture note 1"}]
    target("exclusions.yaml").write_text(yaml.safe_dump(exclusions, sort_keys=True), encoding="utf-8")

    bad = [
        _doc_row(rng, "good_1", 1),
        _doc_row(
            rng,
            "bad_1",
            2,
            kind="published",
            released=datetime(2025, 3, 2, 13, 0, tzinfo=UTC),
            known=datetime(2025, 3, 1, 13, 0, tzinfo=UTC),
        ),
    ]
    _write_jsonl(target("bad_released.jsonl"), bad)

    level = _level_frame(rng)
    catalogue = _catalogue_frame()
    _write_parquet(target("mixed.parquet"), _utc_frame(pd.concat([level, catalogue], ignore_index=True)))
    _write_parquet(target("catalogue.parquet"), _utc_frame(catalogue))

    csv = level.copy()
    csv["valid_date"] = [d.isoformat() for d in csv["valid_date"]]
    for col in ("observed_at", "known_at"):
        csv[col] = [_iso(t) for t in csv[col]]
    target("series.csv").write_text(csv.to_csv(index=False, lineterminator="\n"), encoding="utf-8")

    events = []
    for k in range(10):
        t = datetime(2025, 1, 15, 14, 0, tzinfo=UTC) + timedelta(days=36 * k)
        events.append(
            {
                "event_type": "announcement" if k % 2 == 0 else "meeting",
                "event_id": f"ev_{k:02d}",
                "entity": {"scheme": "code", "value": ENTITIES[k % len(ENTITIES)]},
                "event_time": _iso(t),
                "doc_ids": [],
                "attrs": {"size": round(float(rng.normal()), 6)},
            }
        )
    _write_jsonl(target("events.jsonl"), events)

    # Vectors for the chunks of docs.jsonl, in the save_embedding_set format.
    chunks = FileDocuments(out / "docs.jsonl").chunks()
    vectors = rng.normal(size=(len(chunks), VECTOR_CARD.dim))
    vec_dir = out / "vectors"
    save_embedding_set(
        EmbeddingSet(
            vectors, [c.chunk_id for c in chunks], [text_sha256(c.text) for c in chunks], VECTOR_CARD
        ),
        vec_dir,
    )
    written.extend(vec_dir / n for n in (INDEX_FILE, META_FILE, VECTORS_FILE))

    # Text catalog for the measures (drawn after everything above, so earlier fixtures stay identical).
    _write_jsonl(target("docs_text.jsonl"), _text_catalog_rows(rng))
    text_chunks = FileDocuments(out / "docs_text.jsonl").chunks()
    text_vectors = rng.normal(size=(len(text_chunks), VECTOR_CARD.dim))
    text_vec_dir = out / "vectors_text"
    save_embedding_set(
        EmbeddingSet(
            text_vectors,
            [c.chunk_id for c in text_chunks],
            [text_sha256(c.text) for c in text_chunks],
            VECTOR_CARD,
        ),
        text_vec_dir,
    )
    written.extend(text_vec_dir / n for n in (INDEX_FILE, META_FILE, VECTORS_FILE))
    return written


if __name__ == "__main__":
    for p in generate(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT):
        print(p.name)
