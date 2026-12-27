"""Genericity contract: the core names no institution, form, pilot or data store."""

import importlib
import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "quant_lab"
EXCLUDED = {
    SRC / "sources" / "ods.py",
    SRC / "sources" / "qdrant.py",
    SRC / "sources" / "corpora.py",
}
SUFFIXES = {".py", ".j2", ".jinja", ".yaml", ".yml", ".json", ".md", ".txt", ".toml"}
FORBIDDEN = (
    r"\b(fomc|ecb|bank of england|10-k|10-q|sec|edgar|myopenfund|open-data-store|qdrant|massive|tiingo)\b"
)


def offending_lines(pattern: str) -> list[str]:
    rx = re.compile(pattern, re.IGNORECASE)
    assert SRC.is_dir()
    hits = []
    for path in sorted(SRC.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUFFIXES or path in EXCLUDED:
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if rx.search(line):
                hits.append(f"{path.relative_to(SRC)}:{n}: {line.strip()}")
    return hits


def test_src_is_generic():
    assert offending_lines(FORBIDDEN) == []


def test_detector_catches_a_violation(tmp_path, monkeypatch):
    import sys

    mod = sys.modules[__name__]
    (tmp_path / "x.py").write_text("# uses EDGAR here\n", encoding="utf-8")
    monkeypatch.setattr(mod, "SRC", tmp_path)
    assert len(offending_lines(FORBIDDEN)) == 1


# --- the public surface -------------------------------------------------------------------------------

TOP_LEVEL = [
    "KnownAt",
    "PointInTimeView",
    "LookAheadError",
    "AvailabilityRule",
    "Document",
    "Chunk",
    "Event",
    "SeriesFrame",
    "DataSnapshot",
    "Catalog",
    "register_source",
    "EncoderCard",
    "EmbeddingSet",
    "measure",
    "MeasureInfo",
    "StudySpec",
    "Prereg",
    "run_study",
    "dry_run",
    "check_gate",
    "Result",
    "write_report",
]
STATS = [
    "partial_spearman",
    "ols_hac",
    "fama_macbeth",
    "quantile_sorts",
    "shift_placebo",
    "freedman_lane",
    "random_text_null",
    "benjamini_hochberg",
    "power_at",
    "n_required",
]
BACKTEST = [
    "StrategySheet",
    "parse_sheet",
    "load_sheet",
    "sheet_hash",
    "booking_hash",
    "SheetError",
    "run_backtest",
    "RunOptions",
    "PreparedRun",
    "BacktestResult",
    "lookahead_test",
    "stratified_cuts",
    "LookaheadReport",
    "LookaheadFailure",
    "JournalLine",
    "check_journal_lines",
    "MeasureCache",
    "MeasureKey",
    "StrategyResult",
    "load_strategy_result",
    "performance_metrics",
    "RUN_FILES",
    "read_status",
    "write_status",
    "explain_sheet",
    "strategy_schemas",
]
GRAPH = [
    "mutual_knn",
    "quantile_graph",
    "laplacian_spectrum",
    "betti0_curve",
    "h0_heights",
    "subspace_novelty",
    "graph_residual",
]


def test_public_surface_importable():
    from quant_lab import PointInTimeView, check_gate, dry_run, run_study, write_report  # noqa: F401


@pytest.mark.parametrize(
    "module, names",
    [
        ("quant_lab", TOP_LEVEL),
        ("quant_lab.stats", STATS),
        ("quant_lab.graph", GRAPH),
        ("quant_lab.backtest", BACKTEST),
    ],
)
def test_every_documented_name_is_exported(module, names):
    mod = importlib.import_module(module)
    missing = [n for n in names if n not in mod.__all__ or not hasattr(mod, n)]
    assert missing == []


def test_public_api_doc_lists_every_exported_name():
    doc = (Path(__file__).resolve().parents[2] / "docs" / "PUBLIC_API.md").read_text(encoding="utf-8")
    for module in (
        "quant_lab",
        "quant_lab.stats",
        "quant_lab.graph",
        "quant_lab.backtest",
        "quant_lab.connect",
    ):
        for name in importlib.import_module(module).__all__:
            if not name.startswith("_"):
                assert f"`{name}`" in doc, f"{module}.{name}"


def test_graph_aliases_build_the_documented_rules():
    import numpy as np

    from quant_lab.graph import GraphRule, build_graph, mutual_knn, quantile_graph

    v = np.random.default_rng(0).standard_normal((40, 6))
    a, b = mutual_knn(v), build_graph(v, GraphRule(rule="mutual_knn", k=10))
    assert a.summary["rule_hash"] == b.summary["rule_hash"] and np.array_equal(a.W, b.W)
    a, b = (
        quantile_graph(v, q=0.9, centring="none"),
        build_graph(v, GraphRule(rule="quantile", q=0.9, centring="none")),
    )
    assert a.summary["rule_hash"] == b.summary["rule_hash"] and np.array_equal(a.W, b.W)
    assert quantile_graph(v).summary["rule_hash"] == GraphRule(rule="quantile", q=0.97).rule_hash


def test_src_names_no_private_document():
    assert (
        offending_lines(
            r"spec §|\blesson L\d|\bplan 2b|\b2b-\d|\bTask \d+|chantier|\b2c gate\b|\bphase 2[a-c]\b"
        )
        == []
    )


PHASE_LABEL = r"\bphase[ _-]?\d"
"""A process phase ("phase 1", "phase 2a") is private to the project's plans; outputs name the method."""
PHASE_SCOPE_EXCLUDED = ("backtest", "cli.py")
"""Changed elsewhere for now; to join the scan once that work lands (with ``docs/BACKTEST.md``)."""


def phase_label_lines(root: Path, extra: list[Path]) -> list[str]:
    rx = re.compile(PHASE_LABEL, re.IGNORECASE)
    files = [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in SUFFIXES
        and p.relative_to(root).parts[0] not in PHASE_SCOPE_EXCLUDED
    ]
    hits = []
    for path in [*files, *extra]:
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if rx.search(line):
                where = path.relative_to(root) if root in path.parents else path.name
                hits.append(f"{where}:{n}: {line.strip()}")
    return hits


def test_outputs_and_docs_name_no_process_phase():
    repo = SRC.parents[1]
    docs = [p for p in sorted((repo / "docs").glob("*.md")) if p.name != "BACKTEST.md"]
    assert phase_label_lines(SRC, [repo / "README.md", *docs]) == []


def test_phase_detector_catches_a_label(tmp_path):
    root = tmp_path / "src"
    (root / "stats").mkdir(parents=True)
    (root / "stats" / "x.py").write_text('LABEL = "Newey-West (phase 1)"\n', encoding="utf-8")
    (root / "backtest").mkdir()
    (root / "backtest" / "y.py").write_text("# phase 2a\n", encoding="utf-8")
    (root / "cli.py").write_text("# phase 2\n", encoding="utf-8")
    readme = tmp_path / "README.md"
    readme.write_text("Version 0.1.0, Phase 2: backtests\n", encoding="utf-8")
    hits = phase_label_lines(root, [readme])
    assert len(hits) == 2 and hits[0].startswith("stats/x.py:1:")


def test_backtest_is_imported_only_by_cli_brief_and_report():
    import ast

    src = Path(__file__).resolve().parents[2] / "src" / "quant_lab"
    allowed = {src / "cli.py", src / "brief.py"}
    offenders = []
    for f in src.rglob("*.py"):
        if (src / "backtest") in f.parents or f in allowed or (src / "report") in f.parents:
            continue
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            if any(n == "quant_lab.backtest" or n.startswith("quant_lab.backtest.") for n in names):
                offenders.append(str(f.relative_to(src)))
    assert offenders == []
    import quant_lab

    assert not any(n.startswith("backtest") for n in getattr(quant_lab, "__all__", []))


def test_no_private_name_is_imported_across_packages():
    """A module imports public names only from another ``quant_lab`` package (``backtest`` from ``data``, say),
    and reads no private attribute of a calendar outside ``pit``."""
    import ast

    src = Path(__file__).resolve().parents[2] / "src" / "quant_lab"
    offenders = []
    for f in sorted(src.rglob("*.py")):
        rel = f.relative_to(src)
        own = rel.parts[0] if len(rel.parts) > 1 else None
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("quant_lab."):
                pkg = node.module.split(".")[1]
                private = [a.name for a in node.names if a.name.startswith("_")]
                if pkg != own and private:
                    offenders.append(f"{rel}: {node.module} {private}")
            if isinstance(node, ast.Attribute) and node.attr == "_cal" and own != "pit":
                offenders.append(f"{rel}: ._cal")
    assert offenders == []
