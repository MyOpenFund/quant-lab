"""The text novelty example end to end: its generator is deterministic and adds the late filings, the amendments,
the cash rate and the hashing encoder's vectors to the panel data; the backtest of each sheet (``strategy.yaml``,
encoder-free; ``strategy_embedding.yaml``, its encoder-based twin) passes the look-ahead test, serves measure
values from the cache and writes a journal that checks with the data; the encoder-based run splits the sessions
on both sides of the encoder's training cutoff and discloses the encoder.
"""

from __future__ import annotations

import hashlib
import json
import runpy
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from examples_util import EXAMPLES, materialise
from quant_lab.backtest import RunOptions, build_sheet_catalog, check_journal, load_sheet, run_backtest
from quant_lab.encode.store import load_embedding_set

EXAMPLE = "text_novelty"
SHEETS = ("strategy.yaml", "strategy_embedding.yaml")


def _module() -> dict:
    return runpy.run_path(str(EXAMPLES / EXAMPLE / "generate.py"), run_name="example_generate")


def _digest(folder: Path) -> dict[str, str]:
    return {
        p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def test_generator_is_deterministic(tmp_path):
    generate = _module()["generate"]
    generate(tmp_path / "a")
    generate(tmp_path / "b")
    digest = _digest(tmp_path / "a")
    assert digest == _digest(tmp_path / "b")
    assert set(digest) == {
        "documents.jsonl",
        "series.csv",
        "vectors/index.parquet",
        "vectors/meta.json",
        "vectors/vectors.npy",
    }


def test_materialise_copies_every_file_but_data(tmp_path):
    folder = materialise(EXAMPLE, tmp_path / "x")
    tracked = {p.name for p in (EXAMPLES / EXAMPLE).iterdir() if p.name not in ("data", "__pycache__")}
    assert {p.name for p in folder.iterdir()} == tracked | {"data"}
    assert set(SHEETS) <= tracked
    for sheet in SHEETS:
        load_sheet(folder / sheet)


def test_generated_incidents_and_encoder(tmp_path):
    m = _module()
    data = materialise(EXAMPLE, tmp_path / "x") / "data"
    docs = [json.loads(line) for line in (data / "documents.jsonl").read_text(encoding="utf-8").splitlines()]
    by_id = {d["doc_id"]: d for d in docs}
    for e, k in m["LATE_DOCS"]:
        d = by_id[f"{e}_{k:02d}"]
        lag = datetime.fromisoformat(d["known_at"]) - datetime.fromisoformat(d["released_at"])
        assert lag == timedelta(days=m["LATE_DAYS"])
    late = sum(d["known_at"] != d["released_at"] for d in docs)
    assert late == len(m["LATE_DOCS"])
    for e, k in m["REVISED"]:
        orig, rev = by_id[f"{e}_{k:02d}"], by_id[f"{e}_{k:02d}_rev1"]
        assert rev["entity"] == orig["entity"] and rev["doc_type"] == orig["doc_type"]
        lag = datetime.fromisoformat(rev["released_at"]) - datetime.fromisoformat(orig["released_at"])
        assert lag == timedelta(days=m["REVISION_DAYS"])
        assert rev["text"] != orig["text"]
    assert not (data / "events.jsonl").exists()
    rates = [
        line
        for line in (data / "series.csv").read_text(encoding="utf-8").splitlines()
        if line.startswith("rate,")
    ]
    assert len(rates) == 25  # December 2022 to December 2024
    es = load_embedding_set(data / "vectors")
    assert date(2023, 1, 1) < es.card.effective_cutoff < date(2024, 12, 31)
    assert es.card.training_cutoff == m["ENCODER_CUTOFF"]
    assert len(es.chunk_ids) == 2 * len(docs)  # two paragraphs per filing, each a chunk


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    folder = materialise(EXAMPLE, tmp_path_factory.mktemp("text"))
    out = {}
    for name in SHEETS:
        sheet = load_sheet(folder / name)
        run_dir = folder / "runs" / Path(name).stem
        res = run_backtest(
            sheet, build_sheet_catalog(sheet, folder), options=RunOptions(lookahead=True, out_dir=run_dir)
        )
        out[name] = (res, folder / name, run_dir)
    return out


@pytest.mark.slow
@pytest.mark.parametrize("name", SHEETS)
def test_text_example_end_to_end(runs, name):
    r, sheet_path, run_dir = runs[name]
    assert r.lookahead.status == "passed"
    assert r.cache_stats["enabled"] and r.cache_stats["hits"] > 0
    excess = r.equity["attribution_return"] - r.equity["cash_return"]
    assert excess.mean() > 0  # the planted drift (panel DRIFT), not tuned here
    assert check_journal(run_dir).ok
    with_data = check_journal(run_dir, sheet_path=sheet_path, with_data=True)
    assert with_data.ok, {k: v.detail for k, v in with_data.checks.items() if not v.ok}
    result = r.result
    assert result.lookahead_test["status"] == "passed"
    assert result.diagnostics.cache["hits"] > 0


@pytest.mark.slow
def test_text_example_encoder_split_and_disclosure(runs):
    terms = runs["strategy.yaml"][0].result
    assert terms.card_split is None and "no_card_cutoff" in {d.code for d in terms.disclosures}
    assert terms.encoders == [] and terms.ex_post_metadata == []
    emb = runs["strategy_embedding.yaml"][0].result
    split = emb.card_split
    assert split is not None and split.basis == "encoder_training_cutoff" and split.source == "vec"
    assert split.cutoff == "2023-12-31" and split.before.n > 0 and split.after.n > 0
    assert "card_split_one_sided" not in {d.code for d in emb.disclosures}
    assert [e["source"] for e in emb.encoders] == ["vec"]
    assert "vec:encoder:example/hashing-encoder@2023-12-31" in emb.ex_post_metadata
