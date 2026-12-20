"""Shared point-in-time contract suite for every source (spec §5.5).

``check_source(src)`` returns a list of problems, each starting with a code (``"<code>: <detail>"``);
an empty list means the source passes. It checks: the reader's own refused rows (``problems()``),
aware times, ``released_at <= known_at``, a stable fingerprint, declared table roles and a reason for
every system-knowledge table, and ``observed_at <= known_at`` for series rows. ``estimated_share(src)`` reports the share of rows whose known_at is
estimated.

Vector sources: an ``EncoderCard`` as ``encoder``, equal to the loaded set's card; float32 vectors of the
card's width and unit norm; unique chunk ids aligned with the vector rows and text hashes.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime
from typing import Any

import numpy as np

from quant_lab.encode.cards import EncoderCard
from quant_lab.errors import QuantLabError
from quant_lab.pit.knownat import KNOWN_AT_KINDS
from quant_lab.sources.base import (
    TABLE_ROLES,
    EventSource,
    MarketSource,
    SnapshotInput,
    TextSource,
    VectorSource,
    event_known_at,
)

_SHA = re.compile(r"^[0-9a-f]{64}$")


def _aware(dt: Any) -> bool:
    return isinstance(dt, datetime) and dt.tzinfo is not None and dt.utcoffset() is not None


def _kind(src: Any) -> str | None:
    for kind, proto in (
        ("text", TextSource),
        ("market", MarketSource),
        ("events", EventSource),
        ("vectors", VectorSource),
    ):
        if isinstance(src, proto):
            return kind
    return None


def _guard(problems: list[str], fn, *args):
    """Call a read; a coded refusal is recorded unless the reader already listed it."""
    try:
        return fn(*args)
    except QuantLabError as e:
        if not any(p.startswith(f"{e.code}:") for p in problems):
            problems.append(f"{e.code}: {e.message}")
        return None


def _check_text(src: Any, problems: list[str]) -> None:
    docs = _guard(problems, src.documents)
    if docs is None:
        return
    counts = Counter(d.doc_id for d in docs)
    dup = sorted(k for k, v in counts.items() if v > 1)
    if dup:
        problems.append(f"duplicate_doc_id: document ids appear more than once: {dup[:5]}")
    for d in docs:
        if not _aware(d.released_at) or not _aware(d.known_at.at):
            problems.append(f"naive_datetime: document {d.doc_id!r}")
            continue
        if d.released_at > d.known_at.at:
            problems.append(f"released_after_known: document {d.doc_id!r}")
        if d.known_at.kind not in KNOWN_AT_KINDS:
            problems.append(f"bad_known_at_kind: document {d.doc_id!r}")
    chunks = _guard(problems, src.chunks, [d.doc_id for d in docs])
    if chunks is not None:
        stray = sorted({c.doc_id for c in chunks} - {d.doc_id for d in docs})
        if stray:
            problems.append(f"stray_chunks: chunks for unknown documents {stray}")


def _check_market(src: Any, problems: list[str]) -> None:
    ids = src.series_ids()
    roles = src.table_roles()
    reasons = src.system_knowledge_reasons()
    for sid in ids:
        role = roles.get(sid)
        if role is None:
            problems.append(f"missing_role: table {sid!r} declares no role")
        elif role not in TABLE_ROLES:
            problems.append(f"bad_role: table {sid!r} has role {role!r}")
        elif role == "system_knowledge" and not str(reasons.get(sid) or "").strip():
            problems.append(f"system_knowledge_without_reason: table {sid!r}")
    for sid in sorted(set(reasons) - set(ids)):
        problems.append(f"unknown_system_knowledge_table: {sid!r} is not a table of the source")
    for sid in ids:
        frame = _guard(problems, src.series, sid)
        if frame is None:
            continue
        df = frame.df
        naive = [col for col in ("observed_at", "known_at") if not all(_aware(v) for v in df[col])]
        problems.extend(f"naive_datetime: table {sid!r} column {col}" for col in naive)
        if naive:
            continue
        early = int((df["known_at"] < df["observed_at"]).sum()) if len(df) else 0
        if early:
            problems.append(f"observed_after_known: table {sid!r} ({early} rows)")


def _check_events(src: Any, problems: list[str]) -> None:
    types = _guard(problems, src.event_types)
    for et in types or []:
        for e in _guard(problems, src.events, et) or []:
            if not _aware(e.event_time):
                problems.append(f"naive_datetime: event {e.event_id!r}")
                continue
            try:
                event_known_at(e)
            except QuantLabError as err:
                problems.append(f"{err.code}: {err.message}")


def _check_vectors(src: Any, problems: list[str]) -> None:
    card = src.encoder
    if not isinstance(card, EncoderCard):
        problems.append(f"missing_card: encoder is {type(card).__name__}, not an EncoderCard")
        card = None
    es = _guard(problems, src.load)
    if es is None:
        return
    if card is not None and es.card != card:
        problems.append("card_mismatch: loaded set has another encoder card than the source")
    v = es.vectors
    if not isinstance(v, np.ndarray) or v.ndim != 2:
        problems.append(f"bad_shape: vectors have shape {np.shape(v)}")
        return
    if v.dtype != np.float32:
        problems.append(f"bad_dtype: vectors are {v.dtype}, expected float32")
    if v.shape[1] != es.card.dim:
        problems.append(f"bad_shape: width {v.shape[1]}, card dim {es.card.dim}")
    norms = np.linalg.norm(v.astype(np.float64), axis=1)
    off = int(np.sum(~np.isclose(norms, 1.0, atol=1e-5)))
    if off:
        problems.append(f"not_unit_norm: {off} rows")
    if len(set(es.chunk_ids)) != len(es.chunk_ids):
        problems.append("duplicate_chunk_id: chunk ids repeat")
    if not (len(es.chunk_ids) == len(es.text_sha256) == v.shape[0]):
        problems.append(
            f"misaligned: {v.shape[0]} vectors, {len(es.chunk_ids)} ids, {len(es.text_sha256)} hashes"
        )


def _check_fingerprint(src: Any, problems: list[str]) -> None:
    first = _guard(problems, src.fingerprint)
    if first is None:
        return
    if not first:
        problems.append("missing_fingerprint: fingerprint() is empty")
    for s in first:
        if not isinstance(s, SnapshotInput):
            problems.append(f"bad_fingerprint: {s!r} is not a SnapshotInput")
            continue
        if not _SHA.match(s.sha256) or s.rows < 0:
            problems.append(f"bad_fingerprint: {s.name!r}")
        if s.max_known_at is not None and not _aware(s.max_known_at):
            problems.append(f"naive_datetime: fingerprint {s.name!r}")
    if _guard(problems, src.fingerprint) != first:
        problems.append("unstable_fingerprint")


def check_source(src: Any) -> list[str]:
    problems: list[str] = []
    for attr in ("name", "licence"):
        if not str(getattr(src, attr, "") or "").strip():
            problems.append(f"missing_attribute: {attr}")
    kind = _kind(src)
    if kind is None:
        problems.append(f"unknown_kind: {type(src).__name__} implements no source protocol")
        return problems
    if hasattr(src, "problems"):
        problems.extend(src.problems())
    checks = {
        "text": _check_text,
        "market": _check_market,
        "events": _check_events,
        "vectors": _check_vectors,
    }
    checks[kind](src, problems)
    _check_fingerprint(src, problems)
    return problems


def estimated_share(src: Any) -> float:
    """Share of rows whose known_at kind is ``estimated`` (0.0 for a source without known_at kinds)."""
    kinds: list[str] = []
    if isinstance(src, TextSource):
        kinds = [d.known_at.kind for d in src.documents()]
    elif isinstance(src, MarketSource):
        for sid in src.series_ids():
            kinds.extend(src.series(sid).df["known_at_kind"])
    if not kinds:
        return 0.0
    return sum(k == "estimated" for k in kinds) / len(kinds)
