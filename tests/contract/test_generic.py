"""Genericity contract: the core names no institution, form, pilot or data store."""

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "quant_lab"
EXCLUDED = {
    SRC / "sources" / "ods.py",
    SRC / "sources" / "qdrant.py",
    SRC / "sources" / "corpora.py",
}
SUFFIXES = {".py", ".j2", ".jinja", ".yaml", ".yml", ".json", ".md", ".txt", ".toml"}
FORBIDDEN = r"\b(fomc|ecb|bank of england|10-k|10-q|sec|edgar|myopenfund|open-data-store|qdrant|massive|tiingo)\b"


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
