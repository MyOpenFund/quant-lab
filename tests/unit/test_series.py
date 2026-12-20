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


def _panel():
    rows = []
    for sid in ("x", "y"):
        for ent in ("a", "b"):
            for vd in (D(2020, 1, 31), D(2020, 2, 29)):
                for rev, (m, val) in enumerate([(3, 1.0), (5, 2.0)]):
                    base = {"x": 0, "y": 100}[sid] + {"a": 0, "b": 10}[ent] + vd.month
                    rows.append((sid, ent, vd, K(2020, m + vd.month - 1, 10 + rev), base + val))
    recs = [
        {
            "series_id": s,
            "entity": e,
            "valid_date": vd,
            "observed_at": K(vd.year, vd.month, vd.day, 0),
            "known_at": ka,
            "known_at_kind": "published",
            "known_at_basis": "r",
            "value": v,
        }
        for s, e, vd, ka, v in rows
    ]
    return SeriesFrame.from_frame(pd.DataFrame(recs))


def test_asof_groups_per_key():
    p = _panel()
    # Jan values: v1 known 2020-03-10, v2 known 2020-05-11; Feb values: v1 2020-04-10, v2 2020-06-11
    mid = p.asof(K(2020, 4, 30)).df
    assert len(mid) == 8
    got = {(r.series_id, r.entity, r.valid_date): r.value for r in mid.itertuples()}
    assert got[("x", "a", D(2020, 1, 31))] == 2.0 and got[("y", "b", D(2020, 2, 29))] == 113.0
    late = p.asof(K(2020, 7, 1)).df
    assert len(late) == 8
    assert {(r.series_id, r.entity, r.valid_date): r.value for r in late.itertuples()}[
        ("y", "a", D(2020, 2, 29))
    ] == 104.0
    early = p.asof(K(2020, 3, 15)).df
    assert len(early) == 4 and set(early.valid_date) == {D(2020, 1, 31)}


def test_same_known_at_different_entities_not_duplicate():
    s = SeriesFrame.from_frame(
        pd.DataFrame(
            [
                {
                    "series_id": "x",
                    "entity": e,
                    "valid_date": D(2020, 1, 31),
                    "observed_at": K(2020, 1, 31, 0),
                    "known_at": K(2020, 2, 5),
                    "known_at_kind": "published",
                    "known_at_basis": "r",
                    "value": v,
                }
                for e, v in (("a", 1.0), ("b", 2.0))
            ]
        )
    )
    assert len(s.df) == 2
    with pytest.raises(QuantLabError, match=r"^\[multiple_entities\]"):
        s.values("x")
    assert s.values("x", "b").iloc[0] == 2.0
    assert len(s.values("x", "zzz")) == 0


def test_values_entity_with_versions():
    p = _panel()
    with pytest.raises(QuantLabError, match=r"^\[multiple_versions\]"):
        p.values("x", "a")


def test_missing_keys_refused():
    base = frame([("x", D(2020, 1, 31), K(2020, 2, 5), 1.0)]).df
    for col, bad in (("entity", None), ("series_id", float("nan")), ("valid_date", pd.NaT)):
        with pytest.raises(QuantLabError, match=r"^\[missing_key\]"):
            SeriesFrame.from_frame(base.assign(**{col: bad}))


def test_malformed_values_coded():
    base = frame([("x", D(2020, 1, 31), K(2020, 2, 5), 1.0)]).df
    with pytest.raises(QuantLabError, match=r"^\[bad_value\]"):
        SeriesFrame.from_frame(base.assign(value="abc"))
    with pytest.raises(QuantLabError, match=r"^\[bad_valid_date\]"):
        SeriesFrame.from_frame(base.assign(valid_date="not a date"))
    mixed = pd.concat([base, base.assign(known_at_kind=float("nan"), valid_date=D(2020, 2, 29))])
    with pytest.raises(QuantLabError, match=r"^\[bad_known_at_kind\]"):
        SeriesFrame.from_frame(mixed)


@pytest.mark.parametrize("col", ["known_at", "observed_at"])
@pytest.mark.parametrize("missing", [None, float("nan"), pd.NaT])
def test_missing_time_is_its_own_code(col, missing):
    base = frame([("x", D(2020, 1, 31), K(2020, 2, 5), 1.0), ("x", D(2020, 2, 28), K(2020, 3, 5), 2.0)]).df
    base[col] = base[col].astype(object)
    base.loc[1, col] = missing
    with pytest.raises(QuantLabError, match=rf"^\[missing_time\] column '{col}' has 1 missing value"):
        SeriesFrame.from_frame(base)
