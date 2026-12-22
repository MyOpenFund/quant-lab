"""Regenerate the golden results and expected reports of the synthetic examples.

Each example is materialised at the root of a scratch git repository (so its pre-registration path is
``prereg.yaml``), dry-run, committed at a fixed date and pushed to a local bare remote, snapshotted and
run through the confirmatory gate with 200 null draws. Its ``result.json`` is copied to ``data/`` and its
report, without and with the example's narrative, written to ``expected/``.

Run it only when a report or result change is intended, then review the diff::

    python tests/golden/make_golden.py                 # rerun the examples and render
    python tests/golden/make_golden.py --reports-only  # re-render the stored results
    python tests/golden/make_golden.py --backtest      # only the backtest validate outputs
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from examples_util import ScratchRepo, materialise
from quant_lab.cli import main
from quant_lab.report import render_report
from quant_lab.study import load_result

REGISTERED_AT = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)
EXAMPLES = ("event_synthetic", "panel_synthetic")


def run(example: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        repo = ScratchRepo(Path(tmp))
        folder = materialise(example, repo.work)
        assert main(["dryrun", str(folder / "prereg.yaml")]) == 0
        repo.commit_and_push("study.yaml", "prereg.yaml", "dryrun/dryrun.json", when=REGISTERED_AT)
        assert main(["snapshot", "create", str(folder / "prereg.yaml")]) == 0
        assert main(["run", str(folder / "prereg.yaml"), "--confirmatory"]) == 0
        src = folder / "runs" / "confirmatory" / "result.json"
        (HERE / "data").mkdir(exist_ok=True)
        shutil.copy2(src, HERE / "data" / f"{example}.result.json")


def render(example: str) -> None:
    result = load_result(HERE / "data" / f"{example}.result.json")
    narrative = (HERE.parents[1] / "examples" / example / "narrative.md").read_text(encoding="utf-8")
    (HERE / "expected").mkdir(exist_ok=True)
    (HERE / "expected" / f"{example}.md").write_text(render_report(result), encoding="utf-8", newline="\n")
    (HERE / "expected" / f"{example}.narrative.md").write_text(
        render_report(result, narrative), encoding="utf-8", newline="\n"
    )


def backtest() -> None:
    from test_backtest_validate_golden import CASES, render

    for name, case in CASES.items():
        (HERE / "expected" / f"validate_{name}.json").write_text(
            render(case()), encoding="utf-8", newline="\n"
        )
        print(f"golden validate_{name} written")


if __name__ == "__main__":
    if "--backtest" in sys.argv:
        sys.path.insert(0, str(HERE))
        backtest()
        sys.exit(0)
    for name in EXAMPLES:
        if "--reports-only" not in sys.argv:
            run(name)
        render(name)
        print(f"golden {name} written")
