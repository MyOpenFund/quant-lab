"""Judge a CI run for the fast-ok and ci-ok jobs.

Both jobs need every other job and run always (a skipped required check counts as passed on GitHub,
so they must never be skipped). A run fails when any job failed or was cancelled, when a job its mode
requires did not succeed, or when the mode is unknown (the plan job failed). ci-ok (--gate) is also
red in fast mode: a draft has not run the full suite, and a green ci-ok would open the merge button.
Standard library only.
"""

import argparse
import json
import os
import sys

DRAFT_MESSAGE = "draft: the full suite has not run yet"


def verdict(
    mode: str, results: dict[str, str], required: dict[str, list[str]], gate: bool
) -> tuple[bool, str]:
    if mode not in required:
        return False, f"mode {mode!r} is unknown: the plan job failed or gave no mode"
    broken = sorted(name for name, result in results.items() if result in ("failure", "cancelled"))
    if broken:
        return False, "failed or cancelled: " + ", ".join(f"{n} ({results[n]})" for n in broken)
    missing = [name for name in required[mode] if results.get(name) != "success"]
    if missing:
        return False, f"required in {mode} mode but did not succeed: " + ", ".join(
            f"{n} ({results.get(n, 'absent')})" for n in missing
        )
    if gate and mode == "fast":
        return False, DRAFT_MESSAGE
    return True, f"{mode} mode: every required job succeeded"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", required=True)
    parser.add_argument("--required", required=True, help='JSON: mode -> job ids, e.g. {"full": ["test"]}')
    parser.add_argument("--gate", action="store_true", help="ci-ok: red in fast mode")
    args = parser.parse_args(argv)
    needs = json.loads(os.environ["NEEDS"])
    results = {name: job["result"] for name, job in needs.items()}
    ok, message = verdict(args.mode, results, json.loads(args.required), args.gate)
    print(message)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
