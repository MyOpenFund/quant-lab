from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from quant_lab.data.records import Chunk, Document, EntityRef, Event, KnownAt, chunk_id_for
from quant_lab.errors import QuantLabError
from quant_lab.pit.knownat import ensure_utc


def T(hour: int, day: int = 2) -> datetime:
    return datetime(2020, 1, day, hour, tzinfo=UTC)


def _doc(**kw):
    base = {
        "doc_id": "d",
        "entity": EntityRef("issuer", "A"),
        "doc_type": "note",
        "released_at": T(13),
        "known_at": KnownAt(T(14), "published", "x"),
    }
    base.update(kw)
    return Document(**base)


def test_naive_datetime_refused():
    with pytest.raises(QuantLabError, match=r"^\[naive_datetime\]"):
        KnownAt(datetime(2020, 1, 2, 14), "published", "x")


def test_naive_in_document_and_event_refused():
    with pytest.raises(QuantLabError, match=r"^\[naive_datetime\]"):
        _doc(released_at=datetime(2020, 1, 2, 13))
    with pytest.raises(QuantLabError, match=r"^\[naive_datetime\]"):
        Event("t", "e", EntityRef("issuer", "A"), datetime(2020, 1, 2), ("d",), {})
    with pytest.raises(QuantLabError, match=r"^\[naive_datetime\]"):
        ensure_utc(datetime(2020, 1, 2), "x")


def test_released_after_known_refused():
    with pytest.raises(QuantLabError, match=r"^\[released_after_known\]"):
        _doc(released_at=T(14), known_at=KnownAt(T(13), "published", "x"))


def test_released_equal_known_allowed():
    assert _doc(released_at=T(14)).known_at.at == T(14)


def test_aware_non_utc_is_converted():
    k = KnownAt(datetime(2020, 3, 6, 16, 0, tzinfo=ZoneInfo("America/New_York")), "published", "x")
    assert k.at == datetime(2020, 3, 6, 21, 0, tzinfo=UTC)
    assert k.at.utcoffset().total_seconds() == 0


def test_chunk_id_stable():
    a = chunk_id_for("d", "body", 0, "abc")
    assert a == chunk_id_for("d", "body", 0, "abc") and len(a) == 24
    assert a != chunk_id_for("d", "body", 1, "abc")
    assert a != chunk_id_for("d", "body", 0, "abd")
    assert a != chunk_id_for("d", "bod", 0, "yabc")  # field boundaries are unambiguous


def test_frozen_slotted_and_no_shared_defaults():
    d1, d2 = _doc(), _doc()
    assert d1.meta == {} and d1.meta is not d2.meta
    with pytest.raises(AttributeError):
        d1.doc_id = "z"
    assert not hasattr(d1, "__dict__")
    e1 = Event("t", "e1", EntityRef("issuer", "A"), T(14), ("d",))
    e2 = Event("t", "e2", EntityRef("issuer", "A"), T(14), ("d",))
    assert e1.attrs == {} and e1.attrs is not e2.attrs
    c = Chunk("c", "d", "body", 0, "txt")
    assert c.text == "txt"
    with pytest.raises(AttributeError):
        e1.event_id = "x"


def test_bad_known_at_kind_refused():
    with pytest.raises(QuantLabError, match=r"^\[bad_known_at_kind\]"):
        KnownAt(T(14), "bogus", "x")


def test_document_and_event_times_converted_to_utc():
    ny = ZoneInfo("America/New_York")
    local = datetime(2020, 3, 6, 8, 0, tzinfo=ny)
    expected = datetime(2020, 3, 6, 13, 0, tzinfo=UTC)
    d = _doc(released_at=local, known_at=KnownAt(datetime(2020, 3, 7, 14, tzinfo=UTC), "published", "x"))
    assert d.released_at == expected and d.released_at.utcoffset() == timedelta(0)
    e = Event("t", "e", EntityRef("issuer", "A"), local, ("d",))
    assert e.event_time == expected and e.event_time.utcoffset() == timedelta(0)
