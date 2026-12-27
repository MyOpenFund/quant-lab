"""Both synthetic examples with documents published after their rows' instants.

A row's measures are computed in a view at the row's own instant (panel: the decision instant; event: the
aligned instant). A document known only later cannot be read there: its row is dropped under
``item_not_known``, disclosed (warning, limitation, plain box) and the dry run calls the study suspect.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest

from examples_util import materialise
from quant_lab.report import render_report
from quant_lab.study import build_catalog, dry_run, load_study, run_study

DRAWS = 20


def _delay_documents(folder, delay: timedelta, every: int) -> set[str]:
    """Move every ``every``-th document's ``known_at`` ``delay`` later; returns their ids."""
    path = folder / "data" / "documents.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    late = set()
    for i, row in enumerate(rows):
        if i % every == 0:
            known = datetime.fromisoformat(row["known_at"]) + delay
            row["known_at"] = known.isoformat()
            late.add(row["doc_id"])
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    return late


CASES = [
    ("panel_synthetic", timedelta(days=45), 1),  # every document after its 22-session window
    ("panel_synthetic", timedelta(days=45), 4),  # a quarter of them
    ("event_synthetic", timedelta(days=5), 1),
    ("event_synthetic", timedelta(days=5), 4),
]


@pytest.mark.docs
@pytest.mark.slow
@pytest.mark.parametrize("example, delay, every", CASES, ids=[f"{c[0]}-every{c[2]}" for c in CASES])
def test_late_documents_are_dropped_disclosed_and_flag_the_dry_run(tmp_path, example, delay, every):
    folder = materialise(example, tmp_path / example)
    late = _delay_documents(folder, delay, every)
    spec = load_study(folder / "study.yaml")
    catalog = build_catalog(spec, folder)
    result = run_study(spec, catalog, tmp_path / "run", label="exploratory", null_draws=DRAWS)

    events = [
        json.loads(x) for x in (folder / "data" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    late = {e["event_id"] for e in events if set(e["doc_ids"]) & late}  # from documents to their events
    dropped = result.design["dropped_ids"].get("item_not_known", [])
    assert dropped and set(dropped) <= late
    assert result.design["dropped"]["item_not_known"] == len(dropped)
    assert not late & set(result.design["dropped_ids"].get("measure_nan", []))  # never a silent NaN
    codes = [w.code for w in result.warnings]
    assert "item_not_known" in codes
    assert any("not known at the row's instant" in s for s in result.plain.does_not_show)
    md = render_report(result)
    assert "`item_not_known`" in md.split("## Limitations", 1)[1].split("## Disclosure", 1)[0]
    if every == 1:
        assert result.design["n_rows"] == 0 and result.plain.answer == "not enough data"
    else:
        assert 0 < result.design["n_rows"]

    dry = dry_run(spec, catalog, tmp_path / "dry", null_draws=DRAWS)
    assert dry.verdict == "suspect"
    assert any(": look_ahead (" in f and "not known at" in f for f in dry.failing)
    visibility = [x for x in dry.lookahead if x.get("check") == "item_visibility"]
    assert visibility and all(x["outcome"] == "look_ahead" for x in visibility)
    assert {e for x in visibility for e in x["event_ids"]} <= late
