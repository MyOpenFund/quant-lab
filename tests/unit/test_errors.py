from quant_lab import LookAheadError, QuantLabError


def test_error_message_carries_code():
    e = QuantLabError("naive_datetime", "released_at has no time zone")
    assert str(e) == "[naive_datetime] released_at has no time zone" and e.code == "naive_datetime"


def test_lookahead_error_code():
    assert LookAheadError("row known after as_of").code == "lookahead"
