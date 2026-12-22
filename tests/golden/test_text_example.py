"""The text novelty example end to end: its generator is deterministic and adds the late filings, the amendments,
the cash rate and the hashing encoder's vectors to the panel data; the backtest of each sheet (``strategy.yaml``,
encoder-free; ``strategy_embedding.yaml``, its encoder-based twin) passes the look-ahead test, serves measure
values from the cache and writes a journal that checks with the data; the encoder-based run splits the sessions
on both sides of the encoder's training cutoff and discloses the encoder. ``strategy.yaml`` goes through the
whole path (validate, explain, dry run, run, journal check): the dry run is clean, the registered rank IC is
positive and the random-text leg is done, within ``TEXT_EXAMPLE_BOUND_S``.
"""

from __future__ import annotations

import hashlib
import json
import runpy
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from examples_util import EXAMPLES, materialise
from quant_lab.backtest import (
    RunOptions,
    build_sheet_catalog,
    check_journal,
    dry_run_sheet,
    explain_sheet,
    load_sheet,
    run_backtest,
    validate_sheet,
)
from quant_lab.encode.store import load_embedding_set

EXAMPLE = "text_novelty"
SHEETS = ("strategy.yaml", "strategy_embedding.yaml")
TEXT_EXAMPLE_BOUND_S = 150.0  # [OURS] the whole path of strategy.yaml: twice its first measured time (74 s)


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
    """Each sheet's run with the look-ahead test; ``strategy.yaml`` after its validation, explanation and dry
    run, all in one search ledger of the fixture's own, the path timed."""
    tmp = tmp_path_factory.mktemp("text")
    folder = materialise(EXAMPLE, tmp)
    ledger = tmp / "ledger"
    out = {}
    for name in SHEETS:
        t0 = time.perf_counter()
        path = folder / name
        sheet = load_sheet(path)
        catalog = build_sheet_catalog(sheet, folder)
        steps = {}
        if name == "strategy.yaml":
            steps["validation"] = validate_sheet(path, catalog=catalog)
            steps["explanation"] = explain_sheet(sheet)
            steps["dry"] = dry_run_sheet(sheet, catalog, folder / "dry", sheet_path=path, ledger=ledger)
        run_dir = folder / "runs" / Path(name).stem
        res = run_backtest(sheet, catalog, options=RunOptions(lookahead=True, out_dir=run_dir, ledger=ledger))
        steps["journal"] = check_journal(run_dir, sheet_path=path, with_data=True)
        steps["seconds"] = time.perf_counter() - t0
        out[name] = (res, path, run_dir, steps)
    return out


@pytest.mark.slow
def test_text_example_validate_explain_dryrun_run(runs):
    r, _, _, steps = runs["strategy.yaml"]
    assert steps["validation"].ok, steps["validation"].to_dict()["errors"]
    assert steps["explanation"].text.endswith("\n")
    dry = steps["dry"]
    assert dry.verdict == "clean", dry.failing
    assert dry.ledger["recorded"] and dry.ledger["kind_of_run"] == "dryrun"
    result = r.result
    assert result.lookahead_test["status"] == "passed"
    assert result.hypothesis["quantity"] == "signal_link"
    assert result.registered["quantity"] == "signal_link" and result.registered["estimate"] > 0
    assert result.nulls["main"]["status"] == "done" and result.nulls["main"]["draws"] == 200
    rt = result.nulls["random_text"]
    assert rt["status"] == "done" and rt["draws"] == 20
    assert [b["name"] for b in result.baselines] == ["equal_weight"]
    assert result.decision["verdict"] is None
    assert result.search["counts"]["ledger_runs"] == 2  # the dry run's real run, then the run
    assert steps["journal"].ok, {k: v.detail for k, v in steps["journal"].checks.items() if not v.ok}
    print(
        f"text example path: {steps['seconds']:.1f} s; null p {result.nulls['main']['p']:.4f}, "
        f"random text p {rt['p']:.4f}, dry run legs {[(k, v['status']) for k, v in dry.legs.items()]}"
    )
    assert steps["seconds"] < TEXT_EXAMPLE_BOUND_S


@pytest.mark.slow
@pytest.mark.parametrize("name", SHEETS)
def test_text_example_end_to_end(runs, name):
    r, sheet_path, run_dir, _ = runs[name]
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
