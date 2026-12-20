from datetime import UTC, date, datetime, timedelta, timezone

import pandas as pd
import pytest

from quant_lab.data.series import SeriesFrame, derive
from quant_lab.errors import QuantLabError

COLS = [
    "series_id",
    "entity",
    "valid_date",
    "observed_at",
    "known_at",
    "known_at_kind",
    "known_at_basis",
    "value",
]


def D(y, m, d):
    return date(y, m, d)


def K(y, m, d, h=12):
    return datetime(y, m, d, h, tzinfo=UTC)


def frame(rows, kind="published", basis="release", sid_entity="e", meta=None):
    recs = [
        {
            "series_id": sid,
            "entity": sid_entity,
            "valid_date": vd,
            "observed_at": K(vd.year, vd.month, vd.day, 0),
            "known_at": ka,
            "known_at_kind": kind,
            "known_at_basis": basis,
            "value": v,
        }
        for sid, vd, ka, v in rows
    ]
    return SeriesFrame.from_frame(
        pd.DataFrame(recs, columns=COLS) if not recs else pd.DataFrame(recs), meta=meta
    )


def test_asof_keeps_last_version_known_at_t():
    s = frame([("x", D(2020, 1, 31), K(2020, 2, 5), 1.0), ("x", D(2020, 1, 31), K(2020, 3, 5), 1.2)])
    assert s.asof(K(2020, 2, 20)).values("x").iloc[0] == 1.0
    assert s.asof(K(2020, 3, 6)).values("x").iloc[0] == 1.2
    assert s.asof(K(2020, 3, 5)).values("x").iloc[0] == 1.2  # inclusive


def test_asof_empty_and_naive_and_non_utc():
    s = frame([("x", D(2020, 1, 31), K(2020, 2, 5), 1.0)], meta={"tier": "a"})
    e = s.asof(K(2020, 1, 1))
    assert len(e.df) == 0 and list(e.df.columns) == list(s.df.columns) and e.meta == {"tier": "a"}
    with pytest.raises(QuantLabError, match=r"^\[naive_datetime\]"):
        s.asof(datetime(2020, 3, 1))
    tz = timezone(timedelta(hours=-5))
    assert len(s.asof(datetime(2020, 2, 5, 7, tzinfo=tz)).df) == 1  # 12:00 UTC


def test_duplicate_version_with_different_values_refused():
    with pytest.raises(QuantLabError, match=r"^\[duplicate_version\]"):
        frame([("x", D(2020, 1, 31), K(2020, 2, 5), 1.0), ("x", D(2020, 1, 31), K(2020, 2, 5), 2.0)])


def test_identical_duplicate_deduplicated():
    s = frame([("x", D(2020, 1, 31), K(2020, 2, 5), 1.0), ("x", D(2020, 1, 31), K(2020, 2, 5), 1.0)])
    assert len(s.df) == 1


def test_validation_errors():
    base = frame([("x", D(2020, 1, 31), K(2020, 2, 5), 1.0)]).df
    with pytest.raises(QuantLabError, match=r"^\[missing_column\]"):
        SeriesFrame.from_frame(base.drop(columns=["value"]))
    with pytest.raises(QuantLabError, match=r"^\[bad_known_at_kind\]"):
        SeriesFrame.from_frame(base.assign(known_at_kind="guess"))
    with pytest.raises(QuantLabError, match=r"^\[naive_datetime\]"):
        SeriesFrame.from_frame(base.assign(known_at=datetime(2020, 2, 5)))
    with pytest.raises(QuantLabError, match=r"^\[naive_datetime\]"):
        SeriesFrame.from_frame(base.assign(observed_at=datetime(2020, 2, 5)))
    est = SeriesFrame.from_frame(base.assign(known_at_kind="estimated", known_at=K(2020, 1, 1)))
    assert len(est.df) == 1  # known before observed is not refused


def test_non_utc_converted():
    tz = timezone(timedelta(hours=2))
    base = frame([("x", D(2020, 1, 31), K(2020, 2, 5), 1.0)]).df
    s = SeriesFrame.from_frame(base.assign(known_at=datetime(2020, 2, 5, 14, tzinfo=tz)))
    assert s.max_known_at() == K(2020, 2, 5, 12)


def test_values_requires_asof_and_unknown_id():
    s = frame([("x", D(2020, 1, 31), K(2020, 2, 5), 1.0), ("x", D(2020, 1, 31), K(2020, 3, 5), 1.2)])
    with pytest.raises(QuantLabError, match=r"^\[multiple_versions\]"):
        s.values("x")
    assert len(s.values("nope")) == 0
    assert s.max_known_at() == K(2020, 3, 5)
    assert frame([]).max_known_at() is None


def test_values_sorted():
    s = frame([("x", D(2020, 3, 31), K(2020, 4, 5), 3.0), ("x", D(2020, 1, 31), K(2020, 2, 5), 1.0)])
    assert list(s.values("x").index) == [D(2020, 1, 31), D(2020, 3, 31)]


def test_df_is_a_copy():
    s = frame([("x", D(2020, 1, 31), K(2020, 2, 5), 1.0)])
    d = s.df
    d["value"] = 99.0
    assert s.values("x").iloc[0] == 1.0
    src = s.df
    s2 = SeriesFrame.from_frame(src)
    src["value"] = 5.0
    assert s2.values("x").iloc[0] == 1.0


def _pair():
    nominal = frame(
        [("nom", D(2020, 1, 31), K(2020, 2, 5), 3.0), ("nom", D(2020, 2, 29), K(2020, 3, 5), 3.1)]
    )
    real = frame(
        [("real", D(2020, 1, 31), K(2020, 2, 7), 1.0), ("real", D(2020, 3, 31), K(2020, 4, 7), 1.0)],
        kind="estimated",
        basis="model",
    )
    return nominal, real


def test_derived_known_at_is_max_of_inputs():
    nominal, real = _pair()
    d = derive(nominal, real, lambda a, b: a - b, "be")
    assert len(d.df) == 1
    assert d.df.known_at.iloc[0] == max(nominal.df.known_at.iloc[0], real.df.known_at.iloc[0])
    assert "observed_mismatch" in d.df.columns
    r = d.df.iloc[0]
    assert r.value == 2.0 and r.series_id == "be" and r.known_at_kind == "estimated"
    assert r.known_at_basis == "derived:max(release,model)"
    assert d.meta == {"derived_from": ["nom", "real"]}
    assert d.values("be").iloc[0] == 2.0


def test_derive_kind_and_mismatch():
    nominal, _ = _pair()
    a = nominal
    b = frame([("o", D(2020, 1, 31), K(2020, 2, 6), 1.0)], kind="collected", basis="c")
    d = derive(a, b, lambda x, y: x + y, "s")
    assert d.df.known_at_kind.iloc[0] == "collected"
    assert bool(d.df.observed_mismatch.iloc[0]) is False
    b2 = SeriesFrame.from_frame(b.df.assign(observed_at=K(2020, 1, 30, 0)))
    assert bool(derive(a, b2, lambda x, y: x + y, "s").df.observed_mismatch.iloc[0]) is True


def test_derive_refuses_multiple_versions():
    a = frame([("x", D(2020, 1, 31), K(2020, 2, 5), 1.0), ("x", D(2020, 1, 31), K(2020, 3, 5), 1.2)])
    b = frame([("y", D(2020, 1, 31), K(2020, 2, 5), 1.0)])
    with pytest.raises(QuantLabError, match=r"^\[multiple_versions\]"):
        derive(a, b, lambda p, q: p - q, "z")
