"""Decide which tests a CI run starts: the mode (docs, fast or full) and the Pythons.

- docs: the change touches documentation only; run the tests marked ``docs`` on one Python.
- fast: a draft pull request with code changes; the tests not marked ``slow``, on one Python.
- full: everything else (a ready pull request, a push to the default branch, a release, a schedule,
  any event this script does not know): every test on every supported Python.

A workflow called from release.yml sees the caller's event (a tag push or a dispatch), so the
caller passes the mode as an input (INPUT_MODE); when set, it wins. Standard library only.
"""

import argparse
import json
import os
import subprocess
import sys

MODES = ("docs", "fast", "full")
FAST_PYTHONS = ["3.13"]


def is_docs_path(path: str) -> bool:
    """Documentation: anything under docs/, and Markdown outside src/ (shipped in the package)
    and tests/ (test fixtures). Both count as code."""
    if path.startswith("docs/"):
        return True
    if path.startswith(("src/", "tests/")):
        return False
    return path.endswith(".md")


def resolve_mode(event: str, draft: bool | None, changed: list[str] | None, input_mode: str | None) -> str:
    if input_mode:
        if input_mode not in MODES:
            raise ValueError(f"unknown mode input {input_mode!r}: expected one of {', '.join(MODES)}")
        return input_mode
    if event != "pull_request":
        return "full"
    if changed and all(is_docs_path(p) for p in changed):
        return "docs"
    return "fast" if draft else "full"


def changed_files() -> list[str]:
    """The pull request's whole diff against its base: the checkout is GitHub's merge commit,
    whose first parent is the base branch (needs fetch-depth: 2)."""
    out = subprocess.run(
        ["git", "diff", "--name-only", "HEAD^1", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [line for line in out.splitlines() if line]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full-pythons", required=True, help='JSON list, e.g. ["3.11","3.12","3.13"]')
    args = parser.parse_args(argv)
    try:
        full_pythons = json.loads(args.full_pythons)
        event = os.environ["GITHUB_EVENT_NAME"]
        draft = changed = None
        if event == "pull_request":
            with open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8") as f:
                draft = bool(json.load(f)["pull_request"]["draft"])
            changed = changed_files()
        mode = resolve_mode(event, draft, changed, os.environ.get("INPUT_MODE", ""))
    except (
        KeyError,
        ValueError,
        OSError,
        subprocess.CalledProcessError,
    ) as exc:  # fails the plan job, so ci-ok
        print(f"ci_plan: {exc}", file=sys.stderr)
        return 1
    pythons = full_pythons if mode == "full" else FAST_PYTHONS
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
        f.write(f"mode={mode}\n")
        f.write(f"pythons={json.dumps(pythons)}\n")
    print(
        f"mode {mode} on {', '.join(pythons)} (event {event}, draft {draft}, "
        f"{len(changed or [])} files changed)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
