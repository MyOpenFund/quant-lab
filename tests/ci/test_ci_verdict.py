"""The verdict of the fast-ok and ci-ok jobs (.github/scripts/ci_verdict.py)."""

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "ci_verdict.py"


def _load():
    spec = importlib.util.spec_from_file_location("ci_verdict", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ci_verdict = _load()
verdict = ci_verdict.verdict

REQ = {
    "docs": ["lint", "test"],
    "fast": ["lint", "test", "build"],
    "full": ["lint", "test", "build"],
}
OK = {"plan": "success", "lint": "success", "test": "success", "build": "success"}


def test_full_green():
    assert verdict("full", OK, REQ, gate=True)[0] is True


def test_fast_is_red_for_ci_ok():
    assert verdict("fast", OK, REQ, gate=True) == (False, "draft: the full suite has not run yet")


def test_fast_is_green_for_fast_ok():
    assert verdict("fast", OK, REQ, gate=False)[0] is True


def test_fast_failure_is_named_for_ci_ok():
    ok, msg = verdict("fast", OK | {"test": "failure"}, REQ, gate=True)
    assert not ok and "test" in msg


def test_required_skipped_fails():
    ok, msg = verdict("full", OK | {"test": "skipped"}, REQ, gate=True)
    assert not ok and "test" in msg


def test_required_missing_fails():
    results = {k: v for k, v in OK.items() if k != "build"}
    ok, msg = verdict("full", results, REQ, gate=True)
    assert not ok and "build" in msg


def test_cancelled_job_fails():
    assert verdict("full", OK | {"lint": "cancelled"}, REQ, gate=True)[0] is False
    assert verdict("fast", OK | {"lint": "cancelled"}, REQ, gate=False)[0] is False


def test_any_failure_fails_even_if_not_required():
    assert verdict("docs", OK | {"stack": "failure"}, REQ, gate=True)[0] is False


def test_unrequired_skip_is_fine():
    assert verdict("docs", OK | {"build": "skipped", "store-main": "skipped"}, REQ, gate=True)[0] is True


@pytest.mark.parametrize("mode", ["", "weird"])
def test_unknown_mode_fails(mode):
    assert verdict(mode, OK, REQ, gate=True)[0] is False
    assert verdict(mode, OK, REQ, gate=False)[0] is False


def test_plan_failure_fails():
    assert verdict("full", OK | {"plan": "failure"}, REQ, gate=True)[0] is False


def test_cli(monkeypatch, capsys):
    needs = {name: {"result": result, "outputs": {}} for name, result in OK.items()}
    monkeypatch.setenv("NEEDS", json.dumps(needs))
    assert ci_verdict.main(["--mode", "full", "--required", json.dumps(REQ), "--gate"]) == 0
    assert ci_verdict.main(["--mode", "fast", "--required", json.dumps(REQ), "--gate"]) == 1
    assert "draft: the full suite has not run yet" in capsys.readouterr().out
    assert ci_verdict.main(["--mode", "fast", "--required", json.dumps(REQ)]) == 0
