"""Run the README's quick start as a new user would, from an installed quant-lab, outside any checkout.

    python scripts/readme_quick_start.py --python VENV/bin/python [--readme README.md]

The commands are the ``bash`` blocks of the README's "Quick start" section, copied word for word, so the page
and the check cannot drift apart. The first block copies the examples out of the package; the others start from
the same folder, do not depend on one another and run at the same time. Everything happens in a temporary folder
with a home of its own. It fails when a command fails, when the package or the command is not the given environment's, or when a file of ``EXPECTED`` is missing. Standard library only.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HEADING = "## Quick start"
EXPECTED = (
    "quant-lab-examples/first_idea/frozen/runs/backtest/buy-the-dips/result.json",
    "quant-lab-examples/first_idea/frozen/runs/backtest/buy-the-dips/backtest-report-*.html",
    "quant-lab-examples/price_momentum/runs/backtest/price-momentum/result.json",
    "quant-lab-examples/price_momentum/runs/backtest/price-momentum/backtest-report-*.html",
    "quant-lab-examples/event_synthetic/runs/confirmatory/result.json",
    "quant-lab-examples/event_synthetic/runs/confirmatory/report.md",
)
TIMEOUT_S = 1800
WHERE = "import pathlib, shutil, sys, quant_lab; p = pathlib.Path(quant_lab.__file__).resolve(); print(p); \
\
command = shutil.which('quant-lab') or ''; print(command); \
sys.exit(pathlib.Path(sys.prefix).resolve() not in p.parents or not command.startswith(sys.prefix))"


def blocks(readme: str) -> list[str]:
    """The ``bash`` blocks of the quick start section, in order."""
    start = readme.index(f"\n{HEADING}\n") + 1
    end = readme.find("\n## ", start)
    section = readme[start:] if end < 0 else readme[start:end]
    return re.findall(r"^```bash\n(.*?)^```$", section, re.DOTALL | re.MULTILINE)


def environment(python: Path, home: Path) -> dict[str, str]:
    """The user's environment: the installed commands first on the path, a private home, a git identity."""
    drop = ("GIT_", "PYTHON", "QUANT_LAB_", "VIRTUAL_ENV")
    env = {k: v for k, v in os.environ.items() if not k.startswith(drop)}
    return env | {
        "PATH": f"{python.parent}{os.pathsep}{env['PATH']}",
        "HOME": str(home),
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Quick Start",
        "GIT_AUTHOR_EMAIL": "quick-start@example.invalid",
        "GIT_COMMITTER_NAME": "Quick Start",
        "GIT_COMMITTER_EMAIL": "quick-start@example.invalid",
    }


def run(block: str, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-e", "-x", "-o", "pipefail", "-c", block],
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=TIMEOUT_S,
        check=False,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--python", type=Path, required=True, help="the interpreter of the fresh environment")
    parser.add_argument("--readme", type=Path, default=Path(__file__).resolve().parents[1] / "README.md")
    args = parser.parse_args(argv)
    python = args.python.absolute()  # not resolved: a venv's interpreter is a link
    first, *others = blocks(args.readme.read_text(encoding="utf-8"))
    if not others:
        raise SystemExit("the quick start needs its copy block and at least one block to run")

    with tempfile.TemporaryDirectory(prefix="quick-start-") as tmp:
        home, work = Path(tmp) / "home", Path(tmp) / "work"
        home.mkdir()
        work.mkdir()
        env = environment(python, home)
        where = subprocess.run(
            [str(python), "-c", WHERE], cwd=work, env=env, capture_output=True, text=True, check=False
        )
        print(f"package and command:\n{where.stdout.strip()}", flush=True)
        if where.returncode:
            print(
                f"the quant_lab package or the quant-lab command is not the one installed in {python.parent.parent}\n{where.stderr}"
            )
            return 1
        done = [run(first, work, env)]
        if done[0].returncode == 0:
            with ThreadPoolExecutor(len(others)) as pool:
                done += pool.map(lambda block: run(block, work, env), others)
        for n, result in enumerate(done, 1):
            print(f"--- block {n}: exit {result.returncode}\n{result.stdout}", flush=True)
        failed = [n for n, result in enumerate(done, 1) if result.returncode]
        missing = [] if failed else [name for name in EXPECTED if not list(work.glob(name))]
    if failed or missing:
        print(f"quick start FAILED: blocks {failed}, missing files {missing}")
        return 1
    print(f"quick start passed: {len(done)} blocks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
