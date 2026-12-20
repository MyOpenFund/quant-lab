"""Helpers for tests that use the synthetic examples: copy an example, generate its data, and drive a
scratch git repository with a local bare remote.

Git identity and dates come only from the environment of each git subprocess (never ``git config`` on
any repository), as in the gate's own tests.
"""

from __future__ import annotations

import os
import runpy
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
EXAMPLE_FILES = ("generate.py", "study.yaml", "prereg.yaml", "narrative.md")


def materialise(example: str, dest: Path) -> Path:
    """Copy the example's files to ``dest`` and generate its data there (seed 7); returns ``dest``."""
    dest.mkdir(parents=True, exist_ok=True)
    for name in EXAMPLE_FILES:
        shutil.copy2(EXAMPLES / example / name, dest / name)
    module = runpy.run_path(str(dest / "generate.py"), run_name="example_generate")
    module["generate"](dest / "data")
    return dest


def git_env(home: Path, when: datetime | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        {
            "HOME": str(home),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "Test Author",
            "GIT_AUTHOR_EMAIL": "author@example.invalid",
            "GIT_COMMITTER_NAME": "Test Author",
            "GIT_COMMITTER_EMAIL": "author@example.invalid",
        }
    )
    if when is not None:
        stamp = when.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S+0000")
        env["GIT_AUTHOR_DATE"] = env["GIT_COMMITTER_DATE"] = stamp
    return env


class ScratchRepo:
    """A work tree ``root/work`` on branch ``main`` with a bare remote ``root/remote.git`` as origin."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.work = root / "work"
        self.remote = root / "remote.git"
        subprocess.run(["git", "init", "-q", "--bare", str(self.remote)], env=git_env(root), check=True)
        subprocess.run(["git", "init", "-q", "-b", "main", str(self.work)], env=git_env(root), check=True)
        self.git("remote", "add", "origin", str(self.remote))

    def git(self, *args: str, when: datetime | None = None) -> str:
        out = subprocess.run(
            ["git", "-C", str(self.work), *args],
            env=git_env(self.root, when),
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout

    def commit_and_push(self, *paths: str, when: datetime, message: str = "register") -> None:
        self.git("add", *paths)
        self.git("commit", "-q", "-m", message, when=when)
        self.git("push", "-q", "origin", "main")
