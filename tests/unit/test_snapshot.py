"""Data snapshots: a manifest of every catalog input, and its verification."""

import hashlib
import json
import shutil
from datetime import UTC, date
from pathlib import Path

import pytest

from fixtures import DATA, fixture
from quant_lab.data.snapshot import (
    DataSnapshot,
    catalog_fingerprint,
    collect_inputs,
    create_snapshot,
    read_snapshot,
    verify_snapshot,
)
from quant_lab.errors import QuantLabError
from quant_lab.sources.base import SnapshotInput
from quant_lab.sources.files import FileDocuments, FileEvents, FileSeries, FileVectors
from quant_lab.sources.registry import Catalog

SK = {"catalogue": "universe definition"}


@pytest.fixture
def work(tmp_path):
    """A tmp copy of the fixtures: tests mutate the copy, never the committed files."""
    d = tmp_path / "data"
    shutil.copytree(DATA, d)
    return d


def catalog(d):
    return Catalog(
        {
            "docs": FileDocuments(d / "docs_mixed.jsonl", exclusions=d / "exclusions.yaml"),
            "series": FileSeries(d / "mixed.parquet", system_knowledge=SK),
            "events": FileEvents(d / "events.jsonl"),
            "vectors": FileVectors(d / "vectors"),
        }
    )


def mutate_fixture(d):
    p = d / "events.jsonl"
    p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")


# --- brief test ----------------------------------------------------------------------------------


def test_snapshot_verify_detects_changed_input(work, tmp_path):
    cat = catalog(work)
    snap = create_snapshot(cat, tmp_path / "snap")
    mutate_fixture(work)
    with pytest.raises(QuantLabError, match=r"^\[snapshot_mismatch\]") as e:
        verify_snapshot(snap, cat)
    assert "events/events.jsonl" in str(e.value) and "docs/" not in str(e.value)


# --- more ----------------------------------------------------------------------------------------


def test_verify_passes_on_unchanged_catalog(work, tmp_path):
    cat = catalog(work)
    verify_snapshot(create_snapshot(cat, tmp_path / "snap"), cat)


def test_snapshot_id_is_deterministic_and_ignores_created_at(work, tmp_path):
    a = create_snapshot(catalog(work), tmp_path / "a")
    b = create_snapshot(catalog(work), tmp_path / "b")
    assert a.snapshot_id == b.snapshot_id and len(a.snapshot_id) == 64
    assert a.created_at.tzinfo is UTC
    mutate_fixture(work)
    assert create_snapshot(catalog(work), tmp_path / "c").snapshot_id != a.snapshot_id


def test_inputs_named_by_source_and_sorted(work, tmp_path):
    snap = create_snapshot(catalog(work), tmp_path / "snap")
    names = [i.name for i in snap.inputs]
    assert names == sorted(names)
    assert {
        "docs/docs_mixed.jsonl",
        "docs/exclusions.yaml",
        "series/mixed.parquet",
        "events/events.jsonl",
        "vectors/vectors.npy",
        "vectors/index.parquet",
        "vectors/meta.json",
    } == set(names)
    assert all(isinstance(i, SnapshotInput) for i in snap.inputs)


def test_manifest_round_trip_without_absolute_paths(work, tmp_path):
    out = tmp_path / "snap"
    snap = create_snapshot(catalog(work), out)
    text = (out / "manifest.json").read_text(encoding="utf-8")
    assert str(tmp_path) not in text and str(DATA) not in text
    body = json.loads(text)
    assert set(body) == {"format", "snapshot_id", "created_at", "inputs"}
    back = read_snapshot(out)
    assert isinstance(back, DataSnapshot) and back == snap
    verify_snapshot(back, catalog(work))


def test_verify_names_added_and_missing_inputs(work, tmp_path):
    cat = catalog(work)
    snap = create_snapshot(cat, tmp_path / "snap")
    smaller = Catalog({"docs": cat.get("docs"), "extra": FileSeries(work / "series.csv")})
    with pytest.raises(QuantLabError, match=r"^\[snapshot_mismatch\]") as e:
        verify_snapshot(snap, smaller)
    msg = str(e.value)
    assert "extra/series.csv" in msg and "vectors/vectors.npy" in msg and "docs/" not in msg


def test_snapshot_of_truncated_catalog_records_the_view(work, tmp_path):
    from fixtures import T0

    snap = create_snapshot(catalog(work).truncated(T0), tmp_path / "snap")
    assert any(i.name.startswith("docs/truncated@") for i in snap.inputs)


def test_absolute_input_names_refused(tmp_path):
    class Abs:
        name = "abs"
        licence = "MIT"

        def fingerprint(self):
            return [SnapshotInput(str(tmp_path / "x.csv"), "0" * 64, 1, None)]

    with pytest.raises(QuantLabError, match=r"^\[absolute_path\]"):
        create_snapshot(Catalog({"a": Abs()}), tmp_path / "snap")


def test_duplicate_inputs_refused(tmp_path):
    class Dup:
        name = "dup"
        licence = "MIT"

        def fingerprint(self):
            return [SnapshotInput("x.csv", "0" * 64, 1, None)] * 2

    with pytest.raises(QuantLabError, match=r"^\[duplicate_input\]"):
        create_snapshot(Catalog({"a": Dup()}), tmp_path / "snap")


def test_naive_created_at_refused():
    from datetime import datetime

    with pytest.raises(QuantLabError, match=r"^\[naive_datetime\]"):
        DataSnapshot("x" * 64, datetime(2025, 1, 1), [])


def test_committed_fixture_unchanged_by_these_tests():
    # Guard: the fixtures directory has the vector set and nothing written by the snapshot tests.
    assert not (DATA / "manifest.json").exists()
    assert fixture("vectors/meta.json").is_file()


# --- fix round 1 ---------------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", [None, "quant-lab/snapshot/v0"])
def test_manifest_format_id_required(work, tmp_path, fmt):
    out = tmp_path / "snap"
    create_snapshot(catalog(work), out)
    body = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert body["format"] == "quant-lab/snapshot/v1"
    if fmt is None:
        del body["format"]
    else:
        body["format"] = fmt
    (out / "manifest.json").write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(QuantLabError, match=r"^\[bad_format\]"):
        read_snapshot(out)


# --- table roles, hash at load, a changed disk ---------------------------------------------------

SNAPSHOT_7BEB545 = Path(__file__).resolve().parents[1] / "fixtures" / "snapshot_7beb545"
SNAPSHOT_7BEB545_ID = "25154e90ea6a9d007a3761c55b352465c839fd30704c5a06bbc2a6ba3213b9a3"
MIXED_SK_FINGERPRINT_7BEB545 = "4ff1f23d7504c1f1278dfe0535b4c9f79accff36dfa7ed597f37a0af598b9946"


def plain_catalog(d=DATA):
    """The catalog of the 7beb545 manifest fixture: no system-knowledge table."""
    return Catalog(
        {
            "docs": FileDocuments(d / "docs_mixed.jsonl", exclusions=d / "exclusions.yaml"),
            "series": FileSeries(d / "series.csv"),
            "events": FileEvents(d / "events.jsonl"),
            "vectors": FileVectors(d / "vectors"),
        }
    )


def test_roles_absent_keep_the_7beb545_fingerprint():
    assert catalog_fingerprint(plain_catalog()) == SNAPSHOT_7BEB545_ID
    assert all(i.roles == () for i in collect_inputs(plain_catalog()))


def test_manifest_without_roles_reads_and_verifies(tmp_path):
    shutil.copytree(SNAPSHOT_7BEB545, tmp_path / "snap")
    snap = read_snapshot(tmp_path / "snap")
    assert snap.snapshot_id == SNAPSHOT_7BEB545_ID
    verify_snapshot(snap, plain_catalog())
    body = json.loads((tmp_path / "snap" / "manifest.json").read_text(encoding="utf-8"))
    assert all("roles" not in i for i in body["inputs"])


def test_system_knowledge_enters_the_fingerprint():
    sk = Catalog({"series": FileSeries(DATA / "mixed.parquet", system_knowledge=SK)})
    plain = Catalog({"series": FileSeries(DATA / "mixed.parquet")})
    assert catalog_fingerprint(sk) != catalog_fingerprint(plain)
    assert catalog_fingerprint(sk) != MIXED_SK_FINGERPRINT_7BEB545  # roles were not hashed at 7beb545
    assert [i.roles for i in collect_inputs(sk)] == [(("catalogue", "system_knowledge"),)]
    assert [i.roles for i in collect_inputs(plain)] == [()]


def test_roles_round_trip_through_the_manifest(work, tmp_path):
    out = tmp_path / "snap"
    snap = create_snapshot(catalog(work), out)
    body = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    series = [i for i in body["inputs"] if i["name"] == "series/mixed.parquet"]
    assert series[0]["roles"] == [["catalogue", "system_knowledge"]]
    assert sum("roles" in i for i in body["inputs"]) == 1
    assert read_snapshot(out) == snap


def test_roles_of_a_non_file_source():
    from backtest_world import MemSeries, row

    rows = [row("close", "A", date(2024, 1, 2), 100.0), row("members", "A", date(2024, 1, 2), 1.0)]
    honest = Catalog({"m": MemSeries(rows, name="m")})
    ex_post = Catalog({"m": MemSeries(rows, name="m", system_knowledge={"members": "ex post"})})
    assert {i.roles for i in collect_inputs(ex_post)} == {(("members", "system_knowledge"),)}
    assert catalog_fingerprint(honest) != catalog_fingerprint(ex_post)


def test_a_source_without_table_roles_has_none(tmp_path):
    class Plain:
        name = "plain"
        licence = "MIT"

        def fingerprint(self):
            return [SnapshotInput("x.csv", "0" * 64, 1, None)]

    assert collect_inputs(Catalog({"a": Plain()}))[0].roles == ()


def test_loaded_bytes_are_the_hashed_bytes(work):
    p = work / "series.csv"
    fs = FileSeries(p)
    assert fs.fingerprint()[0].sha256 == hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.mark.parametrize("which", ["docs", "exclusions", "series", "events", "derived_events"])
def test_a_changed_disk_is_refused_by_the_fingerprint(work, which):
    docs = FileDocuments(work / "docs_mixed.jsonl", exclusions=work / "exclusions.yaml")
    src, path = {
        "docs": (docs, work / "docs_mixed.jsonl"),
        "exclusions": (docs, work / "exclusions.yaml"),
        "series": (FileSeries(work / "series.csv"), work / "series.csv"),
        "events": (FileEvents(work / "events.jsonl"), work / "events.jsonl"),
        "derived_events": (FileEvents(from_documents=docs), work / "docs_mixed.jsonl"),
    }[which]
    before = src.fingerprint()
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(QuantLabError, match=r"^\[source_changed\]") as e:
        src.fingerprint()
    assert path.name in str(e.value) and str(work) not in str(e.value)
    assert src.disk_fingerprint() != before
    assert [i.name for i in src.disk_fingerprint()] == [i.name for i in before]


def test_vectors_pinned_at_load(work):
    v = FileVectors(work / "vectors")
    pinned = v.fingerprint()
    meta = work / "vectors" / "meta.json"
    meta.write_text(meta.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(QuantLabError, match=r"^\[source_changed\].*meta\.json"):
        v.load()
    with pytest.raises(QuantLabError, match=r"^\[source_changed\]"):
        v.fingerprint()
    assert v.disk_fingerprint()[1].sha256 != pinned[1].sha256


def test_vectors_loaded_bytes_are_the_hashed_bytes(work):
    fp = FileVectors(work / "vectors").fingerprint()
    assert {i.name: i.sha256 for i in fp} == {
        n: hashlib.sha256((work / "vectors" / n).read_bytes()).hexdigest()
        for n in ("index.parquet", "meta.json", "vectors.npy")
    }


def test_a_run_catalog_refuses_a_changed_disk(work):
    cat = catalog(work)
    mutate_fixture(work)
    with pytest.raises(QuantLabError, match=r"^\[source_changed\].*events\.jsonl"):
        catalog_fingerprint(cat)


def test_verify_reads_the_disk_and_names_the_input(work, tmp_path):
    # verify_snapshot hashes the disk as it stands: a changed file is [snapshot_mismatch], not [source_changed]
    cat = catalog(work)
    snap = create_snapshot(cat, tmp_path / "snap")
    p = work / "mixed.parquet"
    p.write_bytes(p.read_bytes() + b"\0")
    with pytest.raises(QuantLabError, match=r"^\[snapshot_mismatch\]") as e:
        verify_snapshot(snap, cat)
    assert "series/mixed.parquet" in str(e.value)
    assert collect_inputs(cat, basis="disk") != snap.inputs


def test_collect_inputs_basis_is_checked(work):
    with pytest.raises(QuantLabError, match=r"^\[bad_option\]"):
        collect_inputs(catalog(work), basis="cache")


# --- stale catalogs, views, single reads -------------------------------------------------------------------


def test_verify_refuses_a_catalog_that_serves_other_bytes_than_the_disk(work, tmp_path):
    """A value edited on disk with the same row count, then a snapshot of the new bytes: the catalog still serves
    the old value, so verify refuses it."""
    import pandas as pd

    cat = Catalog({"series": FileSeries(work / "series.csv")})
    p = work / "series.csv"
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    df.loc[0, "value"] = "123.456"
    df.to_csv(p, index=False, lineterminator="\n")
    fresh = Catalog({"series": FileSeries(p)})
    snap = create_snapshot(fresh, tmp_path / "snap")
    verify_snapshot(snap, fresh)
    with pytest.raises(QuantLabError, match=r"^\[snapshot_mismatch\].*series/series\.csv.*rebuild"):
        verify_snapshot(snap, cat)


def test_vectors_load_stores_the_stat_after_a_matching_rehash(work, monkeypatch):
    import os

    from quant_lab.sources import files

    v = FileVectors(work / "vectors")
    meta = work / "vectors" / "meta.json"
    st = meta.stat()
    os.utime(meta, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))  # touched, same bytes
    calls = []
    real = files._check_disk
    monkeypatch.setattr(files, "_check_disk", lambda p, s: calls.append(p.name) or real(p, s))
    v.load()
    v.load()
    assert calls == ["meta.json"]


def test_views_forward_the_disk_fingerprint(work, tmp_path):
    from fixtures import T0

    cat = catalog(work)
    for view in (cat.truncated(T0), cat.with_future_rows(T0, __import__("numpy").random.default_rng(1), 3)):
        snap = create_snapshot(view, tmp_path / f"snap{id(view)}")
        verify_snapshot(snap, view)
    view = cat.truncated(T0)
    snap = create_snapshot(view, tmp_path / "s2")
    mutate_fixture(work)
    with pytest.raises(QuantLabError, match=r"^\[snapshot_mismatch\].*events/events\.jsonl"):
        verify_snapshot(snap, view)


def test_the_model_contract_wrapper_forwards_the_disk_fingerprint(work):
    from quant_lab.backtest.models.contract import _RandomPrices

    fs = FileSeries(work / "series.csv")
    wrapped = _RandomPrices(fs, {"level": "index"}, 1)
    assert wrapped.disk_fingerprint() == fs.disk_fingerprint()


def test_each_file_is_read_once_at_load(work, monkeypatch):
    reads = []
    real = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda self: reads.append(self.name) or real(self))
    FileSeries(work / "series.csv")
    FileDocuments(work / "docs_mixed.jsonl", exclusions=work / "exclusions.yaml")
    FileEvents(work / "events.jsonl")
    FileVectors(work / "vectors")
    assert sorted(reads) == sorted(["series.csv", "docs_mixed.jsonl", "exclusions.yaml", "events.jsonl",
                                    "index.parquet", "meta.json", "vectors.npy"])  # fmt: skip


def test_a_file_deleted_during_the_check_is_source_not_found(work, monkeypatch):
    fs = FileSeries(work / "series.csv")
    real = Path.read_bytes

    def gone(self):
        if self.name == "series.csv":
            raise FileNotFoundError(self.name)
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", gone)
    for f in (fs.fingerprint, fs.disk_fingerprint):
        with pytest.raises(QuantLabError, match=r"^\[source_not_found\].*series\.csv"):
            f()
