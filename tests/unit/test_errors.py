from quant_lab import LookAheadError, QuantLabError


def test_error_message_carries_code():
    e = QuantLabError("naive_datetime", "released_at has no time zone")
    assert str(e) == "[naive_datetime] released_at has no time zone" and e.code == "naive_datetime"


def test_lookahead_error_code():
    assert LookAheadError("row known after as_of").code == "lookahead"


def test_quant_lab_error_pickles():
    import pickle

    e = pickle.loads(pickle.dumps(QuantLabError("a", "b")))
    assert type(e) is QuantLabError and e.code == "a" and str(e) == "[a] b"


def test_lookahead_error_pickles():
    import pickle

    e = pickle.loads(pickle.dumps(LookAheadError("m")))
    assert type(e) is LookAheadError and e.code == "lookahead" and str(e) == "[lookahead] m"


def test_lookahead_error_code_is_keyword_only():
    import pickle

    import pytest

    with pytest.raises(TypeError):
        LookAheadError("m", "unserved_chunk")
    e = pickle.loads(pickle.dumps(LookAheadError("m", code="unserved_chunk")))
    assert type(e) is LookAheadError and e.code == "unserved_chunk" and str(e) == "[unserved_chunk] m"


def test_an_error_keeps_its_fix_through_pickling():
    import pickle

    from quant_lab.errors import LookAheadError, QuantLabError

    e = QuantLabError("prices_stop", "stopped")
    e.fix = "raise universe.delisting.stale_sessions to 9"
    back = pickle.loads(pickle.dumps(e))
    assert (back.code, back.message, back.fix) == ("prices_stop", "stopped", e.fix)
    la = LookAheadError("peek", code="unserved_chunk")
    la.fix = "read less"
    back = pickle.loads(pickle.dumps(la))
    assert (back.code, back.message, back.fix) == ("unserved_chunk", "peek", "read less")
    assert not hasattr(pickle.loads(pickle.dumps(QuantLabError("x", "y"))), "fix")
