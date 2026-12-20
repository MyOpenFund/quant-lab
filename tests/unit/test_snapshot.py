"""Data snapshots: a manifest of every catalog input, and its verification (spec §5.4)."""

import json
import shutil
from datetime import UTC

import pytest

from fixtures import DATA, fixture
from quant_lab.data.snapshot import DataSnapshot, create_snapshot, read_snapshot, verify_snapshot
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
