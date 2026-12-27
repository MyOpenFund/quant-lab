"""A change to what a shipped model computes is never released by accident as "the same try".

The search ledger does not count an unchanged sheet again after an upgrade of quant-lab, unless the release is in
``search.SIGNAL_CHANGED_IN``. Nothing can tell from the outside whether an edit changes a signal, so this test keeps
the hash of every source a shipped model computes with, and fails on any edit until someone decides:

1. the same data can now give another score, target or fit: add the release's version to ``SIGNAL_CHANGED_IN`` (and
   say it in the changelog);
2. in both cases, record the new hashes: ``python tests/contract/test_signal_sources.py``.
"""

import ast
import hashlib
import json
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "quant_lab"
RECORD = Path(__file__).with_name("signal_sources.json")
SOURCES = (
    "backtest/models", "backtest/rules.py", "backtest/market.py", "backtest/metrics.py", "backtest/cache.py",
    "backtest/engine.py", "backtest/schedule.py", "backtest/universe.py", "backtest/instruments.py", "backtest/exits.py",
    "backtest/portfolio.py",
    "measures", "graph", "pit", "data", "sources",
)  # fmt: skip
"""From the rows of a file to a score: the readers, the point-in-time view, the returns, the measures, the models; and what
decides what a model is given and when: the decision dates, the members, the marks, the vanished names, the engine that
calls it, and the targets made from its scores."""
EXEMPT = {
    "errors.py": "messages and codes",
    "backtest/accounting.py": "books fills after a decision; no shipped model reads the portfolio state (tested below)",
    "backtest/execution.py": "fills an order once the targets are set",
    "backtest/ruin.py": "ends or floors a book that lost everything, after the decision",
    "backtest/journal.py": "writes down what was decided",
    "backtest/jobs.py": "the run directory and its status",
    "backtest/sheet.py": "the settings: another value read from a sheet is another variant hash",
    "backtest/search.py": "the ledger, written around the run",
    "backtest/validate.py": "refuses or warns; the engine takes the cash rate from it, which no model is given",
    "backtest/result.py": "writes a finished run",
    "backtest/evaluate.py": "judges a finished run",
    "backtest/inference.py": "judges a finished run",
    "backtest/lookahead.py": "runs the engine again to test it, after the run",
    "stats/hac.py": "the inference on a finished run (metrics.py takes it for the results, not for a score)",
    "encode/cards.py": "describes an encoder: part of the data",
    "encode/store.py": "reads stored vectors, checked against their hash",
}
"""Imported by a guarded source, and left out on purpose: why an edit there cannot change a score on the same data."""


def current() -> dict[str, str]:
    files = [
        p for s in SOURCES for p in ([SRC / s] if s.endswith(".py") else sorted((SRC / s).rglob("*.py")))
    ]
    return {p.relative_to(SRC).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def test_a_changed_signal_source_has_been_decided():
    recorded, now = json.loads(RECORD.read_text(encoding="utf-8")), current()
    assert "backtest/rules.py" in now and len(now) > 15
    changed = sorted(k for k in recorded.keys() | now.keys() if recorded.get(k) != now.get(k))
    assert not changed, f"signal sources changed: {changed}\n{__doc__}"


def test_the_shipped_models_live_in_the_recorded_sources():
    from quant_lab.backtest.models.base import _REGISTRY as registry

    own = {
        c.__module__ for v in registry.values() for c in v.values() if c.__module__.startswith("quant_lab.")
    }
    assert own and {m.removeprefix("quant_lab.").replace(".", "/") + ".py" for m in own} <= current().keys()


def _module_file(name: str) -> str | None:
    base = SRC / Path(*name.split(".")[1:])
    for f in (base.with_suffix(".py"), base / "__init__.py"):
        if f.is_file():
            return f.relative_to(SRC).as_posix()
    return None


def test_what_a_signal_source_imports_is_recorded_or_exempt():
    guarded, missing, used = current().keys(), set(), set()
    for source in guarded:
        for node in ast.walk(ast.parse((SRC / source).read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("quant_lab"):
                names = [node.module, *(f"{node.module}.{a.name}" for a in node.names)]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names if a.name.startswith("quant_lab")]
            else:
                continue
            for f in filter(None, map(_module_file, names)):
                used.add(f)
                if f not in guarded and f not in EXEMPT and not f.endswith("__init__.py"):
                    missing.add(f"{source} imports {f}")
    assert sorted(missing) == []
    assert EXEMPT.keys() <= used, "an exemption nobody needs any more"


def test_no_shipped_model_reads_the_portfolio_state():
    for path in (SRC / "backtest" / "models").glob("*.py"):
        if path.name != "base.py":  # it builds the context
            tree = ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            assert not [n for n in tree if isinstance(n, ast.Attribute) and n.attr == "state"], path.name


def test_the_listed_releases_are_plain_versions_in_order():
    from quant_lab.backtest.search import SIGNAL_CHANGED_IN

    parts = [tuple(map(int, v.split("."))) for v in SIGNAL_CHANGED_IN]
    assert all(len(p) == 3 for p in parts) and parts == sorted(set(parts))


if __name__ == "__main__":
    RECORD.write_text(json.dumps(current(), indent=2) + "\n", encoding="utf-8", newline="\n")
