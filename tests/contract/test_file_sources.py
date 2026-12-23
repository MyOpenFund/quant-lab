"""File sources, registry, catalog views and the shared source contract suite."""

import filecmp
import json
import shutil
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from contract.source_contract import check_source, estimated_share
from fixtures import DATA, T0, fixture
from fixtures.make_fixtures import generate
from quant_lab.data.records import Document, EntityRef, Event, KnownAt
from quant_lab.errors import LookAheadError, QuantLabError
from quant_lab.sources.base import (
    EventSource,
    MarketSource,
    SnapshotInput,
    TextSource,
    VectorSource,
    event_known_at,
)
from quant_lab.sources.files import FileDocuments, FileEvents, FileSeries, FileVectors
from quant_lab.sources.registry import Catalog, get_source, register_source

SK = {"catalogue": "universe definition"}

ALL_FILE_SOURCES = [
    pytest.param(FileDocuments(fixture("docs.jsonl")), id="documents"),
    pytest.param(
        FileDocuments(fixture("docs_mixed.jsonl"), exclusions=fixture("exclusions.yaml")),
        id="documents-mixed",
    ),
    pytest.param(FileSeries(fixture("mixed.parquet"), system_knowledge=SK), id="series-parquet"),
    pytest.param(FileSeries(fixture("series.csv")), id="series-csv"),
    pytest.param(FileEvents(fixture("events.jsonl")), id="events-jsonl"),
    pytest.param(
        FileEvents(None, from_documents=FileDocuments(fixture("docs.jsonl"))), id="events-from-docs"
    ),
    pytest.param(FileVectors(fixture("vectors/meta.json").parent), id="vectors"),
]


def _catalog():
    return Catalog(
        {
            "d": FileDocuments(fixture("docs.jsonl")),
            "m": FileSeries(fixture("mixed.parquet"), system_knowledge=SK),
            "e": FileEvents(fixture("events.jsonl")),
        }
    )


# --- brief tests ---------------------------------------------------------------------------------


@pytest.mark.parametrize("src", ALL_FILE_SOURCES)
def test_file_source_passes_contract(src):
    assert check_source(src) == []


def test_contract_flags_released_after_known():
    assert "released_after_known" in " ".join(check_source(FileDocuments(fixture("bad_released.jsonl"))))


def test_system_knowledge_needs_reason():
    s = FileSeries(fixture("catalogue.parquet"), system_knowledge={"catalogue": ""})
    assert any("system_knowledge_without_reason" in p for p in check_source(s))


def test_exclusions_and_imprecise_dates_dropped_unless_opted_in():
    d = FileDocuments(fixture("docs_mixed.jsonl"), exclusions=fixture("exclusions.yaml"))
    ids = {x.doc_id for x in d.documents()}
    assert "excluded_1" not in ids and "month_precision" not in ids and "placeholder_jan1" not in ids
    assert "month_precision" in {
        x.doc_id for x in FileDocuments(fixture("docs_mixed.jsonl"), allow_imprecise=True).documents()
    }


def test_truncation_keeps_system_knowledge():
    c = Catalog(
        {"m": FileSeries(fixture("mixed.parquet"), system_knowledge={"catalogue": "universe definition"})}
    )
    assert len(c.truncated(T0).get("m").series("catalogue").df) == len(c.get("m").series("catalogue").df)


# --- documents ---------------------------------------------------------------------------------


def test_documents_fields_and_drop_counts():
    d = FileDocuments(fixture("docs_mixed.jsonl"), exclusions=fixture("exclusions.yaml"))
    ids = {x.doc_id for x in d.documents()}
    assert ids == {"good_0", "good_1", "good_2", "day_explicit"}
    assert d.dropped() == {"excluded": 1, "imprecise": 4}
    doc = next(x for x in d.documents() if x.doc_id == "day_explicit")
    assert doc.meta["date_precision"] == "day"
    assert doc.released_at.tzinfo is not None and doc.known_at.at.utcoffset() == timedelta(0)
    imprecise = FileDocuments(fixture("docs_mixed.jsonl"), allow_imprecise=True)
    assert {"month_precision", "year_precision", "undated_1", "placeholder_jan1", "excluded_1"} <= {
        x.doc_id for x in imprecise.documents()
    }


def test_documents_text_becomes_one_part_and_parts_are_kept():
    docs = {x.doc_id: x for x in FileDocuments(fixture("docs.jsonl")).documents()}
    assert set(docs["doc_00"].parts) == {"text"}
    assert set(docs["doc_02"].parts) == {"summary", "body"}


def test_bad_released_row_is_reported_and_reads_refuse():
    d = FileDocuments(fixture("bad_released.jsonl"))
    assert [p.split(":")[0] for p in d.problems()] == ["released_after_known"]
    with pytest.raises(QuantLabError, match=r"^\[released_after_known\]"):
        d.documents()


def _write_docs(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _row(**kw):
    r = {
        "doc_id": "x",
        "entity": {"scheme": "code", "value": "E1"},
        "doc_type": "note",
        "released_at": "2025-01-02T13:00:00Z",
        "known_at": "2025-01-02T14:00:00Z",
        "known_at_kind": "published",
        "known_at_basis": "b",
        "text": "a b c",
    }
    r.update(kw)
    return r


def test_naive_times_are_contract_problems(tmp_path):
    p = _write_docs(tmp_path / "d.jsonl", [_row(known_at="2025-01-02T14:00:00")])
    assert any(x.startswith("naive_datetime") for x in check_source(FileDocuments(p)))


def test_unknown_date_precision_is_a_coded_error(tmp_path):
    p = _write_docs(tmp_path / "d.jsonl", [_row(date_precision="week")])
    d = FileDocuments(p)
    assert any(x.startswith("bad_date_precision") for x in d.problems())
    with pytest.raises(QuantLabError, match=r"^\[bad_date_precision\]"):
        d.documents()


def test_duplicate_doc_id_and_missing_text_are_problems(tmp_path):
    p = _write_docs(
        tmp_path / "d.jsonl", [_row(), _row(), {k: v for k, v in _row(doc_id="y").items() if k != "text"}]
    )
    codes = sorted(x.split(":")[0] for x in FileDocuments(p).problems())
    assert codes == ["duplicate_doc_id", "missing_field"]


def test_bad_exclusions_file_refused(tmp_path):
    p = tmp_path / "ex.yaml"
    p.write_text("- doc_id: a\n  reason: ''\n  reference: r\n", encoding="utf-8")
    with pytest.raises(QuantLabError, match=r"^\[bad_exclusions\]"):
        FileDocuments(fixture("docs.jsonl"), exclusions=p)


def test_missing_file_refused(tmp_path):
    with pytest.raises(QuantLabError, match=r"^\[source_not_found\]"):
        FileDocuments(tmp_path / "nope.jsonl")


def test_chunks_are_stable_and_filtered():
    d = FileDocuments(fixture("docs.jsonl"))
    all_chunks = d.chunks()
    assert all_chunks == FileDocuments(fixture("docs.jsonl")).chunks()
    assert {c.doc_id for c in all_chunks} == {x.doc_id for x in d.documents()}
    only = d.chunks(["doc_02"])
    assert {c.part for c in only} == {"summary", "body"} and {c.doc_id for c in only} == {"doc_02"}
    assert [c.index for c in only if c.part == "body"] == [0, 1]
    with pytest.raises(QuantLabError, match=r"^\[unknown_doc_id\]"):
        d.chunks(["nope"])


def test_estimated_share_reported():
    docs = FileDocuments(fixture("docs.jsonl")).documents()
    expected = sum(x.known_at.kind == "estimated" for x in docs) / len(docs)
    assert 0 < expected < 1
    assert estimated_share(FileDocuments(fixture("docs.jsonl"))) == pytest.approx(expected)
    df = FileSeries(fixture("series.csv")).series("level").df
    assert estimated_share(FileSeries(fixture("series.csv"))) == pytest.approx(
        (df["known_at_kind"] == "estimated").mean()
    )
    assert estimated_share(FileEvents(fixture("events.jsonl"))) == 0.0


# --- series -------------------------------------------------------------------------------------


def test_series_roles_and_reasons():
    s = FileSeries(fixture("mixed.parquet"), system_knowledge=SK)
    assert s.series_ids() == ["catalogue", "level"]
    assert s.table_roles() == {"catalogue": "system_knowledge", "level": "observations"}
    assert s.system_knowledge_reasons() == SK
    with pytest.raises(QuantLabError, match=r"^\[unknown_series\]"):
        s.series("nope")


def test_csv_and_parquet_give_the_same_frame():
    a = FileSeries(fixture("series.csv")).series("level").df
    b = FileSeries(fixture("mixed.parquet"), system_knowledge=SK).series("level").df
    pd.testing.assert_frame_equal(a, b)


def test_unknown_system_knowledge_table_is_a_problem():
    s = FileSeries(fixture("catalogue.parquet"), system_knowledge={"catalogue": "x", "ghost": "y"})
    assert any(p.startswith("unknown_system_knowledge_table") for p in check_source(s))


def test_bad_series_rows_reported(tmp_path):
    df = pd.read_csv(fixture("series.csv"), dtype=str)
    df.loc[0, "known_at"] = "2025-01-03T22:00:00"
    df.to_csv(tmp_path / "s.csv", index=False)
    s = FileSeries(tmp_path / "s.csv")
    assert any(p.startswith("naive_datetime") for p in check_source(s))
    with pytest.raises(QuantLabError, match=r"^\[naive_datetime\]"):
        s.series("level")


# --- events ------------------------------------------------------------------------------------


def test_events_from_jsonl():
    e = FileEvents(fixture("events.jsonl"))
    assert e.event_types() == ["announcement", "meeting"]
    ev = e.events("meeting")
    assert len(ev) == 5 and all(x.event_type == "meeting" for x in ev)
    assert [x.event_time for x in ev] == sorted(x.event_time for x in ev)
    with pytest.raises(QuantLabError, match=r"^\[unknown_event_type\]"):
        e.events("nope")


def test_events_from_documents():
    docs = FileDocuments(fixture("docs.jsonl"))
    e = FileEvents(None, from_documents=docs)
    assert e.event_types() == sorted({d.doc_type for d in docs.documents()})
    by_id = {d.doc_id: d for d in docs.documents()}
    for ev in e.events("report"):
        d = by_id[ev.doc_ids[0]]
        assert ev.doc_ids == (d.doc_id,) and ev.event_time == d.released_at and ev.entity == d.entity
    assert e.fingerprint() == docs.fingerprint()


def test_events_need_exactly_one_input():
    with pytest.raises(QuantLabError, match=r"^\[bad_config\]"):
        FileEvents(None)
    with pytest.raises(QuantLabError, match=r"^\[bad_config\]"):
        FileEvents(fixture("events.jsonl"), from_documents=FileDocuments(fixture("docs.jsonl")))


# --- fingerprint -------------------------------------------------------------------------------


def test_fingerprint_stable_across_instances_and_sensitive_to_bytes(tmp_path):
    a = FileDocuments(fixture("docs_mixed.jsonl"), exclusions=fixture("exclusions.yaml")).fingerprint()
    b = FileDocuments(fixture("docs_mixed.jsonl"), exclusions=fixture("exclusions.yaml")).fingerprint()
    assert a == b and len(a) == 2 and all(isinstance(x, SnapshotInput) for x in a)
    assert a[0].name == "docs_mixed.jsonl" and a[0].rows == 4 and a[0].max_known_at.tzinfo is not None
    assert a[1].name == "exclusions.yaml" and a[1].rows == 1 and a[1].max_known_at is None
    copy = tmp_path / "docs.jsonl"
    shutil.copy(fixture("docs.jsonl"), copy)
    before = FileDocuments(copy).fingerprint()[0].sha256
    copy.write_text(copy.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert FileDocuments(copy).fingerprint()[0].sha256 != before
    s1 = FileSeries(fixture("mixed.parquet"), system_knowledge=SK).fingerprint()
    assert s1 == FileSeries(fixture("mixed.parquet"), system_knowledge=SK).fingerprint()
    assert s1[0].rows == len(pd.read_parquet(fixture("mixed.parquet")))


# --- contract suite catches broken sources ------------------------------------------------------


class _Market:
    name = "fake"
    licence = "MIT"

    def __init__(self, roles, fps):
        self._roles, self._fps = roles, iter(fps)

    def fingerprint(self):
        return [next(self._fps)]

    def series_ids(self):
        return ["a", "b"]

    def series(self, series_id):
        return FileSeries(fixture("series.csv")).series("level")

    def table_roles(self):
        return self._roles

    def system_knowledge_reasons(self):
        return {}


def _fp(sha):
    return SnapshotInput("f", sha * 64, 1, None)


def test_contract_flags_missing_role_and_unstable_fingerprint():
    probs = check_source(_Market({"a": "observations"}, [_fp("a"), _fp("b")]))
    codes = {p.split(":")[0] for p in probs}
    assert {"missing_role", "unstable_fingerprint"} <= codes


def test_contract_flags_unknown_kind():
    assert any(p.startswith("unknown_kind") for p in check_source(object()))


def test_file_sources_satisfy_protocols():
    assert isinstance(FileDocuments(fixture("docs.jsonl")), TextSource)
    assert isinstance(FileSeries(fixture("series.csv")), MarketSource)
    assert isinstance(FileEvents(fixture("events.jsonl")), EventSource)


# --- catalog -----------------------------------------------------------------------------------


def test_truncation_filters_observations_and_keeps_originals():
    c = _catalog()
    t = c.truncated(T0)
    level = t.get("m").series("level").df
    full = c.get("m").series("level").df
    assert 0 < len(level) < len(full) and (level["known_at"] <= pd.Timestamp(T0)).all()
    assert len(level) == (full["known_at"] <= pd.Timestamp(T0)).sum()  # all versions, not asof
    docs = t.get("d").documents()
    assert 0 < len(docs) < len(c.get("d").documents()) and all(x.known_at.at <= T0 for x in docs)
    ev = [x for et in t.get("e").event_types() for x in t.get("e").events(et)]
    assert 0 < len(ev) < 10 and all(x.event_time <= T0 for x in ev)
    assert len(c.get("m").series("level").df) == len(full)  # original untouched
    assert (
        check_source(t.get("d")) == [] and check_source(t.get("m")) == [] and check_source(t.get("e")) == []
    )


def test_truncated_chunks_refuse_future_documents():
    t = _catalog().truncated(T0)
    kept = {x.doc_id for x in t.get("d").documents()}
    assert {c.doc_id for c in t.get("d").chunks()} == kept
    with pytest.raises(LookAheadError):
        t.get("d").chunks(["doc_11"])


def test_future_rows_are_injected_after_t_and_truncation_removes_them():
    c = _catalog()
    f = c.with_future_rows(T0, np.random.default_rng(7), n=20)
    docs = f.get("d").documents()
    future = [x for x in docs if x.doc_id not in {y.doc_id for y in c.get("d").documents()}]
    assert len(future) == 20 and all(x.known_at.at > T0 for x in future)
    assert {c_.doc_id for c_ in f.get("d").chunks([future[0].doc_id])} == {future[0].doc_id}
    lv = f.get("m").series("level").df
    base = c.get("m").series("level").df
    n_new = int((lv["known_at_basis"] == "adversarial_future_row").sum())  # n, plus the rows anchored on t
    assert n_new > 20 and len(lv) == len(base) + n_new
    assert (lv["known_at"] > pd.Timestamp(T0)).sum() == (base["known_at"] > pd.Timestamp(T0)).sum() + n_new
    assert len(f.get("m").series("catalogue").df) == len(c.get("m").series("catalogue").df)
    n_ev = sum(len(f.get("e").events(et)) for et in f.get("e").event_types())
    assert n_ev == 10 + 20 * len(c.get("e").event_types())  # n per event type, like n per table
    # truncating the poisoned catalog at t gives exactly the truncated clean catalog
    tf, tc = f.truncated(T0), c.truncated(T0)
    assert tf.get("d").documents() == tc.get("d").documents()
    pd.testing.assert_frame_equal(tf.get("m").series("level").df, tc.get("m").series("level").df)
    assert tf.get("e").events("meeting") == tc.get("e").events("meeting")
    for name in ("d", "m", "e"):
        assert check_source(f.get(name)) == []


def test_future_rows_reach_a_table_its_source_does_not_list():
    """A source that lists only its system-knowledge tables in ``table_roles`` still gets future rows in the
    others (the view reads an unlisted table as observations), with the base dtypes and fingerprints that tell
    two injections apart."""
    from backtest_world import MemSeries, row
    from quant_lab.data.snapshot import catalog_fingerprint

    base = Catalog({"m": MemSeries([row("close", "A", date(2024, 1, 2), 100.0)], name="m")})
    f = base.with_future_rows(T0, np.random.default_rng(1), n=4)
    df, bdf = f.get("m").series("close").df, base.get("m").series("close").df
    # 4 rows, plus A's last date re-versioned and one recent backfill (anchored on t)
    assert len(df) == 7 and df.dtypes.to_dict() == bdf.dtypes.to_dict()
    other = base.with_future_rows(T0, np.random.default_rng(2), n=4)
    fps = {catalog_fingerprint(x) for x in (base, f, other)}
    assert len(fps) == 3
    # the truncated view of the injected catalog is the base again
    pd.testing.assert_frame_equal(f.truncated(T0).get("m").series("close").df, bdf)


def test_future_rows_deterministic_for_a_seed():
    a = _catalog().with_future_rows(T0, np.random.default_rng(3)).get("d").documents()
    b = _catalog().with_future_rows(T0, np.random.default_rng(3)).get("d").documents()
    assert a == b


def test_catalog_refuses_naive_t_and_unknown_names():
    c = _catalog()
    with pytest.raises(QuantLabError, match=r"^\[naive_datetime\]"):
        c.truncated(datetime(2025, 6, 30))
    with pytest.raises(QuantLabError, match=r"^\[unknown_source\]"):
        c.get("nope")
    with pytest.raises(QuantLabError, match=r"^\[unsupported_source\]"):
        Catalog({"x": object()}).truncated(T0)


# --- registry ----------------------------------------------------------------------------------


def test_registry_builtins_and_unknown():
    d = get_source("files", "documents", path=fixture("docs.jsonl"))
    assert isinstance(d, FileDocuments)
    assert isinstance(get_source("files", "series", path=fixture("series.csv")), FileSeries)
    assert isinstance(get_source("files", "events", path=fixture("events.jsonl")), FileEvents)
    vec_dir = fixture("vectors/meta.json").parent
    assert isinstance(get_source("files", "vectors", directory=vec_dir), FileVectors)
    with pytest.raises(QuantLabError, match=r"^\[unknown_source\]"):
        get_source("files", "nope")


def test_register_source_and_entry_point_fallback(monkeypatch):
    import quant_lab.sources.registry as reg

    register_source("test", "custom", lambda **kw: ("custom", kw))
    assert get_source("test", "custom", a=1) == ("custom", {"a": 1})

    class _EP:
        name = "plugin.thing"

        def load(self):
            return lambda **kw: ("plugin", kw)

    seen = {}

    def fake_entry_points(group):
        seen["group"] = group
        return [_EP()]

    monkeypatch.setattr(reg, "entry_points", fake_entry_points)
    assert get_source("plugin", "thing", b=2) == ("plugin", {"b": 2})
    assert seen["group"] == "quant_lab.sources"


# --- fixtures ----------------------------------------------------------------------------------


def test_fixtures_regenerate_identically(tmp_path):
    written = generate(tmp_path)
    rel = sorted(str(p.relative_to(tmp_path)) for p in written)
    assert rel == sorted(str(p.relative_to(DATA)) for p in DATA.rglob("*") if p.is_file())
    for name in rel:
        p, committed = tmp_path / name, DATA / name
        if p.suffix == ".parquet":  # footer names the pyarrow version: compare content
            pd.testing.assert_frame_equal(pd.read_parquet(p), pd.read_parquet(committed))
        else:
            assert filecmp.cmp(p, committed, shallow=False), name


def test_t0_is_aware():
    assert T0.tzinfo is UTC


# --- fix round 1 -------------------------------------------------------------------------------


def test_contract_flags_known_before_observed(tmp_path):
    df = pd.read_csv(fixture("series.csv"), dtype=str)
    df["known_at"] = [(datetime.fromisoformat(v) - timedelta(hours=5)).isoformat() for v in df["known_at"]]
    df.to_csv(tmp_path / "s.csv", index=False)
    probs = check_source(FileSeries(tmp_path / "s.csv"))
    early = sum(
        datetime.fromisoformat(k) < datetime.fromisoformat(o)
        for k, o in zip(df["known_at"], df["observed_at"], strict=True)
    )
    assert early == 104  # every first release; the 5 revisions stay after their observation
    assert f"observed_after_known: table 'level' ({early} rows)" in probs


def test_derived_events_wait_for_their_document():
    t = datetime(2025, 4, 6, 20, 0, tzinfo=UTC)
    docs = FileDocuments(fixture("docs.jsonl"))
    doc03 = next(d for d in docs.documents() if d.doc_id == "doc_03")
    assert doc03.released_at <= t < doc03.known_at.at
    c = Catalog({"d": docs, "e": FileEvents(None, from_documents=docs)}).truncated(t)
    assert "doc_03" not in {d.doc_id for d in c.get("d").documents()}
    served = {e.event_id for et in c.get("e").event_types() for e in c.get("e").events(et)}
    assert "doc_03" not in served and served == {d.doc_id for d in c.get("d").documents()}
    later = Catalog({"e": FileEvents(None, from_documents=docs)}).truncated(doc03.known_at.at)
    assert "doc_03" in {e.event_id for e in later.get("e").events(doc03.doc_type)}


def test_jsonl_events_may_not_use_the_reserved_known_at_attr(tmp_path):
    row = json.loads(fixture("events.jsonl").read_text(encoding="utf-8").splitlines()[0])
    row["attrs"] = {"known_at": "2025-01-01T00:00:00Z"}
    p = tmp_path / "e.jsonl"
    p.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert any(x.startswith("reserved_attr") for x in FileEvents(p).problems())


def test_null_series_id_is_a_problem_and_reads_refuse(tmp_path):
    df = pd.read_parquet(fixture("mixed.parquet"))
    df.loc[df.index[:10], "series_id"] = None
    df.to_parquet(tmp_path / "m.parquet", index=False)
    s = FileSeries(tmp_path / "m.parquet", system_knowledge=SK)
    assert any(p.startswith("missing_key") for p in check_source(s))
    with pytest.raises(QuantLabError, match=r"^\[missing_key\]"):
        s.series("level")
    assert s.fingerprint()[0].rows == len(df)


EARLY = datetime(2000, 1, 1, tzinfo=UTC)


def test_fully_future_truncation_for_each_kind():
    t = _catalog().truncated(EARLY)
    assert t.get("d").documents() == [] and t.get("d").chunks() == []
    assert t.get("m").series("level").df.empty
    assert len(t.get("m").series("catalogue").df) == 3
    assert t.get("e").event_types() == []
    with pytest.raises(QuantLabError, match=r"^\[unknown_event_type\]"):
        t.get("e").events("meeting")
    for name in ("d", "m", "e"):
        assert check_source(t.get(name)) == []


def test_truncated_event_types_follow_the_clock():
    first = min(
        e.event_time
        for et in ("announcement", "meeting")
        for e in FileEvents(fixture("events.jsonl")).events(et)
    )
    t = _catalog().truncated(first)
    assert t.get("e").event_types() == ["announcement"]


def test_future_market_rows_add_new_keys_and_entities():
    c = _catalog()
    f = c.with_future_rows(T0, np.random.default_rng(5), n=20)
    base = c.get("m").series("level").df
    lv = f.get("m").series("level").df
    new = lv[lv["known_at_basis"] == "adversarial_future_row"]
    assert len(new) > 20 and (new["known_at"] > pd.Timestamp(T0)).all()
    old_keys = set(zip(base["entity"], base["valid_date"], strict=True))
    new_keys = set(zip(new["entity"], new["valid_date"], strict=True))
    assert new_keys - old_keys and new_keys & old_keys  # both backfills/new dates and re-versions
    assert set(new["entity"]) - set(base["entity"])  # at least one new entity
    pd.testing.assert_frame_equal(
        f.truncated(T0).get("m").series("level").df, c.truncated(T0).get("m").series("level").df
    )


def test_future_rows_anchor_on_t():
    """Every entity visible at t gets new versions of its last valid dates on or before t, and one backfill
    of a free date just before t, all known within a week after t."""
    from quant_lab.sources.registry import FUTURE_ANCHOR_DATES, FUTURE_ANCHOR_SECONDS, FUTURE_BACKFILL_DAYS

    c = _catalog()
    base = c.get("m").series("level").df
    new = c.with_future_rows(T0, np.random.default_rng(5), n=20).get("m").series("level").df
    new = new[new["known_at_basis"] == "adversarial_future_row"]
    day, t = T0.date(), pd.Timestamp(T0)
    vis = base[(base["known_at"] <= t) & (base["valid_date"] <= day)]
    assert not vis.empty
    near = new[new["known_at"] <= t + pd.Timedelta(seconds=FUTURE_ANCHOR_SECONDS)]
    keys = set(zip(near["entity"], near["valid_date"], strict=True))
    old = set(zip(base["entity"], base["valid_date"], strict=True))
    for e, g in vis.groupby("entity"):
        want = sorted(set(g["valid_date"]))[-FUTURE_ANCHOR_DATES:]
        assert {(e, d) for d in want} <= keys
        backfill = [d for (x, d) in keys - old if x == e]
        assert backfill and all(day - timedelta(days=FUTURE_BACKFILL_DAYS) <= d <= day for d in backfill)


def test_future_times_are_cheap():
    import tracemalloc

    from quant_lab.sources.registry import _future_times

    tracemalloc.start()
    times = _future_times(T0, np.random.default_rng(1), 20)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(set(times)) == 20 and all(x > T0 for x in times)
    assert peak < 5_000_000


# --- fix round 2 -------------------------------------------------------------------------------


class _MemEvents:
    name = "mem"
    licence = "MIT"

    def __init__(self, known):
        self._ev = [
            Event(
                "x", "e1", EntityRef("code", "E1"), datetime(2025, 1, 1, tzinfo=UTC), (), {"known_at": known}
            )
        ]

    def fingerprint(self):
        return [SnapshotInput("mem", "0" * 64, 1, None)]

    def event_types(self):
        return ["x"]

    def events(self, event_type):
        return list(self._ev)


@pytest.mark.parametrize(
    ("known", "code"),
    [("2030-01-01T00:00:00+00:00", "bad_attrs"), (datetime(2030, 1, 1), "naive_datetime")],
    ids=["iso-string", "naive"],
)
def test_malformed_event_clock_is_refused_not_leaked(known, code):
    src = _MemEvents(known)
    t = Catalog({"e": src}).truncated(datetime(2025, 1, 2, tzinfo=UTC)).get("e")
    with pytest.raises(QuantLabError, match=rf"^\[{code}\]"):
        t.events("x")
    with pytest.raises(QuantLabError, match=rf"^\[{code}\]"):
        event_known_at(src.events("x")[0])
    assert any(p.startswith(f"{code}:") for p in check_source(src))


def test_event_known_at_returns_utc():
    from zoneinfo import ZoneInfo

    ev = _MemEvents(datetime(2030, 1, 1, 9, tzinfo=ZoneInfo("America/New_York"))).events("x")[0]
    assert event_known_at(ev) == datetime(2030, 1, 1, 14, tzinfo=UTC) and event_known_at(ev).tzinfo is UTC


def test_injected_events_include_one_known_after_its_time():
    c = Catalog({"e": FileEvents(fixture("events.jsonl"))})
    f = c.with_future_rows(T0, np.random.default_rng(2), n=5)
    injected = [
        e for et in f.get("e").event_types() for e in f.get("e").events(et) if e.attrs.get("adversarial")
    ]
    late = [e for e in injected if e.event_time <= T0]
    assert late and all(event_known_at(e) > T0 for e in late)
    assert all(event_known_at(e) > T0 for e in injected)
    assert check_source(f.get("e")) == []
    assert f.truncated(T0).get("e").events("meeting") == c.truncated(T0).get("e").events("meeting")


# --- vector sources (Task 7) ----------------------------------------------------------------------


def _vec_dir():
    return fixture("vectors/meta.json").parent


def test_file_vectors_satisfy_protocol_and_read_the_fixture():
    v = FileVectors(_vec_dir())
    assert isinstance(v, VectorSource)
    assert not isinstance(v, (TextSource, MarketSource, EventSource))
    es = v.load()
    assert es.card == v.encoder and v.encoder.dim == es.vectors.shape[1]
    docs_chunks = {c.chunk_id for c in FileDocuments(fixture("docs.jsonl")).chunks()}
    assert set(es.chunk_ids) == docs_chunks


def test_file_vectors_fingerprint_one_input_per_file(tmp_path):
    fp = FileVectors(_vec_dir()).fingerprint()
    assert [x.name for x in fp] == ["index.parquet", "meta.json", "vectors.npy"]
    assert all(x.max_known_at is None for x in fp)
    shutil.copytree(_vec_dir(), tmp_path / "v")
    copy = FileVectors(tmp_path / "v")
    assert copy.fingerprint() == fp
    meta = tmp_path / "v" / "meta.json"
    meta.write_text(meta.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert copy.disk_fingerprint()[1].sha256 != fp[1].sha256
    with pytest.raises(QuantLabError, match=r"^\[source_changed\]"):  # the set read is no longer the disk's
        copy.fingerprint()


def test_file_vectors_refuses_missing_or_tampered_sets(tmp_path):
    with pytest.raises(QuantLabError, match=r"^\[source_not_found\]"):
        FileVectors(tmp_path / "nope")
    shutil.copytree(_vec_dir(), tmp_path / "v")
    vec = np.load(tmp_path / "v" / "vectors.npy")
    np.save(tmp_path / "v" / "vectors.npy", vec[::-1].copy())
    with pytest.raises(QuantLabError, match=r"^\[embedding_mismatch\]"):
        FileVectors(tmp_path / "v")


def test_catalog_passes_vector_sources_through_views():
    v = FileVectors(_vec_dir())
    c = Catalog({"d": FileDocuments(fixture("docs.jsonl")), "v": v})
    for view in (c.truncated(T0), c.with_future_rows(T0, 3)):
        got = view.get("v").load()
        assert np.array_equal(got.vectors, v.load().vectors) and got.chunk_ids == v.load().chunk_ids
        assert view.get("v").encoder == v.encoder and check_source(view.get("v")) == []


class _Vectors:
    name = "fake"
    licence = "MIT"

    def __init__(self, es, encoder=None):
        self._es = es
        self.encoder = es.card if encoder is None else encoder

    def load(self):
        return self._es

    def fingerprint(self):
        return [SnapshotInput("v", "a" * 64, len(self._es.chunk_ids), None)]


def test_contract_flags_broken_vector_sources():
    from quant_lab.encode.store import EmbeddingSet

    good = FileVectors(_vec_dir()).load()
    raw = EmbeddingSet(good.vectors * 2.0, good.chunk_ids, good.text_sha256, good.card, {})
    codes = {p.split(":")[0] for p in check_source(_Vectors(raw))}
    assert "not_unit_norm" in codes
    f64 = EmbeddingSet(good.vectors.astype(np.float64), good.chunk_ids, good.text_sha256, good.card, {})
    assert "bad_dtype" in {p.split(":")[0] for p in check_source(_Vectors(f64))}
    assert "missing_card" in {p.split(":")[0] for p in check_source(_Vectors(good, encoder="x"))}
    other = _Vectors(good, encoder=replace_card(good.card))
    assert "card_mismatch" in {p.split(":")[0] for p in check_source(other)}


def replace_card(card):
    from dataclasses import replace

    return replace(card, revision=card.revision + "-other")


# --- follow-up after Task 6: duplicate doc ids --------------------------------------------------


class _TwoVersions:
    """Text source holding two versions of document X: one known before T0, one after."""

    name = "two_versions"
    licence = "MIT"

    def __init__(self, ignore_ids: bool = False, extra: bool = False):
        def doc(doc_id, when, text):
            return Document(
                doc_id, EntityRef("code", "E1"), "note", when, KnownAt(when, "published", "b"), {"text": text}
            )

        self._docs = [
            doc("X", T0 - timedelta(days=1), "old words"),
            doc("X", T0 + timedelta(days=1), "future words"),
        ]
        if extra:  # unique ids, one visible and one not
            self._docs = [
                doc("A", T0 - timedelta(days=1), "old words"),
                doc("B", T0 + timedelta(days=1), "future words"),
            ]
        self._ignore = ignore_ids

    def documents(self):
        return list(self._docs)

    def chunks(self, doc_ids=None):
        from quant_lab.sources.files import chunk_document

        wanted = None if (doc_ids is None or self._ignore) else set(doc_ids)
        return [c for d in self._docs if wanted is None or d.doc_id in wanted for c in chunk_document(d)]

    def fingerprint(self):
        return [SnapshotInput("two_versions", "0" * 64, len(self._docs), None)]


def test_truncated_text_refuses_duplicate_doc_ids():
    t = Catalog({"d": _TwoVersions()}).truncated(T0).get("d")
    for read in (t.documents, t.chunks, lambda: t.chunks(["X"])):
        with pytest.raises(QuantLabError, match=r"^\[duplicate_doc_id\]"):
            read()
    assert any(p.startswith("duplicate_doc_id") for p in check_source(_TwoVersions()))


def test_truncated_chunks_never_serve_hidden_documents():
    t = Catalog({"d": _TwoVersions(ignore_ids=True, extra=True)}).truncated(T0).get("d")
    assert [c.text for c in t.chunks(["A"])] == ["old words"]
    assert [c.text for c in t.chunks()] == ["old words"]


def test_future_text_refuses_duplicates_and_never_reuses_visible_ids():
    with pytest.raises(QuantLabError, match=r"^\[duplicate_doc_id\]"):
        Catalog({"d": _TwoVersions()}).with_future_rows(T0, np.random.default_rng(1))
    c = Catalog({"d": FileDocuments(fixture("docs.jsonl"))})
    f = c.with_future_rows(T0, np.random.default_rng(1))
    ids = [d.doc_id for d in f.get("d").documents()]
    assert len(ids) == len(set(ids))
    tf = f.truncated(T0).get("d")
    visible = {d.doc_id for d in tf.documents()}
    assert {ch.doc_id for ch in tf.chunks()} == visible
    assert tf.chunks() == c.truncated(T0).get("d").chunks()
