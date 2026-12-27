"""Shared pytest fixtures. Network access is disabled by pytest options (--disable-socket)."""

import pytest

# CI guards for the docs and slow markers (tests/ci_guards.py); off unless CI sets their variables.
pytest_plugins = ["ci_guards"]


@pytest.fixture(scope="session", autouse=True)
def _session_search_ledger(tmp_path_factory):
    """A search ledger for the runs of module- and session-scoped fixtures, which start before any
    function-scoped fixture: no run ever records in the user's home."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("QUANT_LAB_LEDGER", str(tmp_path_factory.mktemp("ledger-session")))
        yield


@pytest.fixture(autouse=True)
def _private_search_ledger(tmp_path_factory, monkeypatch):
    """Every test records its runs in a fresh search ledger of its own (``QUANT_LAB_LEDGER``): one test's
    runs never change another's counts, whatever the order. Subprocesses inherit it."""
    monkeypatch.setenv("QUANT_LAB_LEDGER", str(tmp_path_factory.mktemp("ledger")))
