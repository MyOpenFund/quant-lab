"""Register contract: every module constant an [OURS] comment names is in the parameters register.

An off-spec choice is a sheet parameter or a module constant named in the register of ``docs/BACKTEST.md``.
The scan covers ``backtest/`` and ``stats/``. A module-level constant is caught when its own comment (the
comment lines just above it, or on its line) or its docstring carries ``[OURS]``, or when a comment block or a
string marked ``[OURS]`` names it.
"""

import ast
import io
import re
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "quant_lab"
PACKAGES = ("backtest", "stats")
DOC = ROOT / "docs" / "BACKTEST.md"
MARK = "[OURS]"
CONSTANT = re.compile(r"^_?[A-Z][A-Z0-9_]*$")
TOKEN = re.compile(r"\b_?[A-Z][A-Z0-9_]{2,}\b")


def register_text() -> str:
    text = DOC.read_text(encoding="utf-8")
    start = text.index("## Parameters register")
    end = text.find("\n## ", start + 1)
    return text[start:] if end < 0 else text[start:end]


def module_constants(source: str) -> dict[str, str]:
    """Each module-level UPPER_CASE name with the text attached to it (comments above and on its line, docstring)."""
    lines = source.splitlines()
    body = ast.parse(source).body
    found: dict[str, str] = {}
    for i, stmt in enumerate(body):
        if isinstance(stmt, ast.Assign):
            targets = stmt.targets
        elif isinstance(stmt, ast.AnnAssign):
            targets = [stmt.target]
        else:
            continue
        names = [t.id for t in targets if isinstance(t, ast.Name) and CONSTANT.match(t.id)]
        if not names:
            continue
        attached = [lines[stmt.lineno - 1]]
        j = stmt.lineno - 2
        while j >= 0 and lines[j].lstrip().startswith("#"):
            attached.append(lines[j])
            j -= 1
        nxt = body[i + 1] if i + 1 < len(body) else None
        if (
            isinstance(nxt, ast.Expr)
            and isinstance(nxt.value, ast.Constant)
            and isinstance(nxt.value.value, str)
        ):
            attached.append(nxt.value.value)
        for name in names:
            found[name] = "\n".join(attached)
    return found


def marked_blocks(source: str) -> list[str]:
    """Comment blocks (consecutive comment lines) and string literals that carry the mark."""
    blocks: list[str] = []
    current: list[str] = []
    last = -2
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.COMMENT:
            if tok.start[0] == last + 1:
                current.append(tok.string)
            else:
                if current:
                    blocks.append(" ".join(current))
                current = [tok.string]
            last = tok.start[0]
        elif tok.type == tokenize.STRING:
            blocks.append(tok.string)
    if current:
        blocks.append(" ".join(current))
    return [b for b in blocks if MARK in b]


def ours_constants() -> dict[str, str]:
    """Constant name -> the module that marks it."""
    sources = {
        p: p.read_text(encoding="utf-8") for pkg in PACKAGES for p in sorted((SRC / pkg).rglob("*.py"))
    }
    constants = {p: module_constants(s) for p, s in sources.items()}
    every = {name for names in constants.values() for name in names}
    wanted: dict[str, str] = {}
    for path, source in sources.items():
        where = str(path.relative_to(SRC))
        for name, attached in constants[path].items():
            if MARK in attached:
                wanted.setdefault(name, where)
        for block in marked_blocks(source):
            for token in TOKEN.findall(block):
                if token in every:
                    wanted.setdefault(token, where)
    return wanted


def test_the_scan_finds_marked_constants():
    wanted = ours_constants()
    # one caught by its docstring, one by its comment above, one named in another constant's comment
    assert {"AH_MIN_N", "LOCK_FILE", "WEIGHTS_TOL"} <= set(wanted)


@pytest.mark.docs
def test_every_ours_constant_is_in_the_register():
    register = register_text()
    missing = sorted(
        f"{where}: {name}"
        for name, where in ours_constants().items()
        if not re.search(rf"\b{name}\b", register)
    )
    assert not missing, "constants marked [OURS] without a row in docs/BACKTEST.md's register:\n" + "\n".join(
        missing
    )
