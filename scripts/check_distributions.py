"""Check what the built wheel and source distribution hold, before anything is published.

    python scripts/check_distributions.py dist/

- the wheel holds exactly the files of ``src/quant_lab`` (templates, tables and the guide included), the examples as
  ``quant_lab/examples/`` and its metadata: no test, no generated data;
- the source distribution holds only the listed top-level entries, and no folder an example or a run generates;
- no file of either names a private place (a home folder, a mounted volume, a private network address).

Standard library only; exit 1 with one line per problem.
"""

from __future__ import annotations

import re
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SDIST_TOP = {
    ".github", ".gitignore", "CHANGELOG.md", "LICENSE", "PKG-INFO", "README.md", "constraints.txt", "docs",
    "examples", "hatch_build.py", "pyproject.toml", "scripts", "src", "tests", "tools",
}  # fmt: skip
GENERATED = re.compile(r"^examples/[^/]+/[^/]+/|(^|/)(__pycache__|\.venv|\.superpowers)/")
PRIVATE = re.compile(
    rb"/home/(?!someone/|x/)[a-z][\w.-]*/|/Users/\w|/root/|/volume\d|[A-Za-z]:\\\\?Users"
    rb"|\.ts\.net\b|\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"
)
"""Private places. ``/home/someone/`` and ``/home/x/`` are the made-up paths of the path-scrubbing tests."""


def expected_wheel() -> set[str]:
    package = {
        f"quant_lab/{p.relative_to(ROOT / 'src' / 'quant_lab').as_posix()}"
        for p in (ROOT / "src" / "quant_lab").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    examples = {
        f"quant_lab/examples/{p.relative_to(ROOT / 'examples').as_posix()}"
        for p in (ROOT / "examples").glob("*/*")
        if p.is_file()
    }
    return package | examples


def private(files: dict[str, bytes]) -> list[str]:
    here = "scripts/check_distributions.py"  # its own patterns
    return [
        f"{name}: names a private place: {m.group().decode(errors='replace')}"
        for name, data in files.items()
        if name != here and (m := PRIVATE.search(data))
    ]


def check_wheel(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as z:
        files = {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
    code = {n for n in files if ".dist-info/" not in n.split("/", 1)[0] + "/"}
    expected = expected_wheel()
    problems = [f"wheel: missing {n}" for n in sorted(expected - code)]
    problems += [f"wheel: unexpected {n}" for n in sorted(code - expected)]
    return problems + [f"wheel: {p}" for p in private(files)]


def check_sdist(path: Path) -> list[str]:
    with tarfile.open(path) as t:
        files = {m.name.split("/", 1)[1]: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
    problems = [f"sdist: unexpected {n}" for n in sorted(files) if n.split("/", 1)[0] not in SDIST_TOP]
    problems += [f"sdist: generated file {n}" for n in sorted(files) if GENERATED.search(n)]
    return problems + [f"sdist: {p}" for p in private(files)]


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    wheels, sdists = (sorted(Path(argv[0]).glob(g)) for g in ("*.whl", "*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        print(f"expected one wheel and one source distribution in {argv[0]}: {wheels + sdists}")
        return 1
    problems = check_wheel(wheels[0]) + check_sdist(sdists[0])
    print("\n".join(problems) or f"{wheels[0].name} and {sdists[0].name} hold what they should")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
