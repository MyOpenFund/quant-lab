"""Prices through market-data, with a fake ``price_history`` (its documented contract), then with the real one
when the installed market-data has it."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pytest

from backtest_world import close_at
from frozen_world import engine_total_return
from quant_lab.connect import freeze_market, live_estimate, load_frozen
from quant_lab.connect import market as market_mod
from quant_lab.errors import QuantLabError
from quant_lab.pit.calendar import TradingCalendar

CAL = TradingCalendar("XNYS")
START, END = date(2024, 6, 3), date(2024, 6, 28)
DAYS = CAL.sessions_in_range(START, END)
KEY = "synthetic-key-0000"
UTC_TIME = pa.timestamp("us", tz="UTC")
ID, IN = pa.field("instrument_id", pa.string()), pa.field("input", pa.string())
MONEY = [
    pa.field("currency", pa.string()),
    pa.field("source_code", pa.string()),
    pa.field("known_at", UTC_TIME),
]
PRICES = pa.schema([ID, IN, pa.field("session_date", pa.date32()), pa.field("close", pa.float64()), *MONEY])
ACTIONS = pa.schema([ID, IN, pa.field("ex_date", pa.date32()), pa.field("kind", pa.string()),
                     pa.field("value", pa.float64()), *MONEY, pa.field("amount_basis", pa.string())])  # fmt: skip
LEFT_OUT = pa.schema([ID, IN, pa.field("ex_date", pa.date32()), pa.field("action_type", pa.string()),
                      pa.field("source_code", pa.string()), pa.field("reason", pa.string())])  # fmt: skip


class ApiError(ValueError): ...


class MissingKeyError(ApiError): ...


class Absent(ApiError): ...


class QuotaError(RuntimeError): ...


class RefusedKeyError(RuntimeError): ...


class Series:
    """One instrument's rows in one place."""

    def __init__(self, days=DAYS, closes=None, *, code="feed", currency="USD", iid=None) -> None:
        self.code, self.iid, self.currency = code, iid, currency
        closes = closes or [100.0 + i for i in range(len(days))]
        self.prices = [
            {
                "session_date": d,
                "close": c,
                "currency": currency,
                "source_code": code,
                "known_at": close_at(d),
            }
            for d, c in zip(days, closes, strict=True)
        ]
        self.actions: list[dict] = []
        self.left: list[dict] = []

    def act(self, ex, kind, value, known=None, currency="USD"):
        known = known or close_at(ex if CAL.is_session(ex) else CAL.next_session(ex)) - timedelta(hours=6.5)
        self.actions.append({"ex_date": ex, "kind": kind, "value": value, "source_code": self.code,
                             "currency": currency if kind == "dividend" else None, "known_at": known})  # fmt: skip
        return self


class Market:
    """``market_data.api`` over two dicts; ``calls`` lists each read ``(profile, input)``."""

    def __init__(self, live=None, store=None, key=True) -> None:
        self.live, self.store, self.key = live or {}, store or {}, key
        self.calls: list[tuple[str, str]] = []
        self.fail: dict[str, Exception] = {}
        self.price_history = self._history
        self.ApiError, self.MissingKeyError, self.absent = ApiError, MissingKeyError, (Absent,)

    def _history(self, instruments, start, end, *, profile="none", store=None, api_key=None, adapter=None):
        (name,) = instruments
        self.calls.append((profile, name))
        if profile == "none" and not (self.key or api_key or adapter):
            raise MissingKeyError("no feed API key: pass api_key= or set FEED_API_KEY to your own token")
        if name in self.fail:
            raise self.fail[name]
        held = (self.live if profile == "none" else self.store).get(name)
        if held is None:
            raise Absent(f"1 unknown instrument(s) (feed knows no such symbol): ['{name}']")
        label = {"instrument_id": held.iid or f"live:{held.code}:{name}", "input": name}

        def table(rows, day, schema):
            return pa.Table.from_pylist([label | r for r in rows if start <= r[day] <= end], schema=schema)

        return SimpleNamespace(prices=table(held.prices, "session_date", PRICES),
                               actions=table(held.actions, "ex_date", ACTIONS),
                               left_out=table(held.left, "ex_date", LEFT_OUT),
                               missing=() if any(start <= r["session_date"] <= end for r in held.prices)
                               else (name,))  # fmt: skip


@pytest.fixture
def market(monkeypatch):
    """``market(live=..., store=...)`` installs a fake market-data; a store exists when ``store`` is given."""

    def install(live=None, store=None, key=True, *, problem=None) -> Market:
        m = Market(live, store, key)

        def open_store():
            if store is None:
                raise problem or market_mod._NoStore("missing environment variables", shown=False)
            return SimpleNamespace(close=lambda: m.calls.append(("closed", "store")))

        monkeypatch.setattr(market_mod, "_api", lambda: m)
        monkeypatch.setattr(market_mod, "_open_store", open_store)
        return m

    return install


def freeze(tmp_path, names, start=START, end=END, **kw):
    return freeze_market(names, start, end, tmp_path / "out", **kw)


def refused(code: str, tmp_path, names, **kw) -> str:
    with pytest.raises(QuantLabError) as e:
        freeze(tmp_path, names, **kw)
    assert e.value.code == code
    return e.value.message


# --- the conversion ----------------------------------------------------------------------------------


def test_live_prices_are_frozen_with_their_dates(tmp_path, market):
    market(live={"SPY": Series()})
    f = freeze(tmp_path, ["SPY"])
    (c,) = f.coverage
    assert (c.origin, c.first, c.last, c.sessions, c.missing_sessions, c.note) == (
        "live:feed", DAYS[0], DAYS[-1], len(DAYS), 0, None)  # fmt: skip
    assert f.notes == ("prices as the provider gives them today; past corrections are not visible",)
    df = pd.read_parquet(f.folder / "prices.parquet")
    assert df["known_at"].tolist() == [close_at(d) for d in DAYS]
    assert f.entities == ("SPY",) and load_frozen(f.folder) == f
    assert sorted(p.name for p in f.folder.iterdir()) == ["freeze.json", "prices.parquet"]


def test_total_return_across_a_split_and_dividends_in_one_week(tmp_path, market):
    # the 10th: an ordinary dividend; the 12th: a 2:1 split and two dividends; Saturday 15th: a dividend, and a
    # reverse split on Sunday, both felt on Monday
    closes = [100.0 + 3 * (i % 4) for i in range(len(DAYS))]
    at = {d: i for i, d in enumerate(DAYS)}
    for i in range(at[date(2024, 6, 12)], len(DAYS)):
        closes[i] /= 2
    for i in range(at[date(2024, 6, 17)], len(DAYS)):
        closes[i] *= 10
    s = Series(closes=closes)
    s.act(date(2024, 6, 10), "dividend", 0.8)
    s.act(date(2024, 6, 12), "split", 2.0).act(date(2024, 6, 12), "dividend", 0.25)
    s.act(date(2024, 6, 12), "dividend", 0.1)
    s.act(date(2024, 6, 15), "dividend", 0.3).act(date(2024, 6, 16), "split", 0.1)
    market(live={"SPY": s})
    level = engine_total_return(freeze(tmp_path, ["SPY"]), "SPY", START, END)

    shares, value = 1.0, [1.0]  # one share followed by hand, its cash reinvested at the close
    for d, c in zip(DAYS[1:], closes[1:], strict=True):
        cash = 0.0
        if d == date(2024, 6, 10):
            cash = shares * 0.8
        if d == date(2024, 6, 12):
            shares *= 2
            cash = shares * 0.35
        if d == date(2024, 6, 17):
            cash, shares = shares * 0.3, shares * 0.1
        shares += cash / c
        value.append(shares * c / closes[0])
    assert level.tolist() == pytest.approx(value, rel=1e-12)


def test_an_action_known_later_joins_the_day_when_it_is_known(tmp_path, market):
    ex = date(2024, 6, 12)
    late = close_at(date(2024, 6, 20))
    market(live={"SPY": Series().act(ex, "dividend", 0.25).act(ex, "dividend", 0.1, known=late)})
    df = pd.read_parquet(freeze(tmp_path, ["SPY"]).folder / "prices.parquet")
    df = df[df["series_id"] == "dividends"]
    assert df["value"].tolist() == pytest.approx([0.25, 0.35])
    assert df["known_at"].iloc[1] == late and (df["observed_at"] <= df["known_at"]).all()


def test_what_market_data_would_not_apply_is_left_out_and_said(tmp_path, market):
    s = Series().act(date(2024, 6, 10), "dividend", 5.0, currency="EUR")
    s.prices[3]["close"] = float("nan")
    s.prices[5]["known_at"] = close_at(DAYS[9])
    s.prices.append(s.prices[-1] | {"session_date": date(2024, 6, 19)})  # a holiday
    s.left += [{"ex_date": ex, "action_type": "split", "source_code": "feed", "reason": "action_invalid"}
               for ex in (DAYS[4], DAYS[0])]  # fmt: skip
    market(live={"SPY": s})
    f = freeze(tmp_path, ["SPY"])
    note = f.coverage[0].note
    assert "1 price left out: not a positive number" in note
    assert "1 price dropped: dated on days that are not XNYS sessions" in note
    assert "1 price known only after that day's close: the close itself was corrected later" in note
    assert "1 dividend left out: not in USD" in note
    assert note.count("false jump") == 1 and f"a split of {DAYS[4]} is left out (action invalid)" in note
    assert f.coverage[0].missing_sessions == 1 and "dividends" not in f.instruments["asset"]


def test_an_action_changed_later_is_counted_and_said(tmp_path, market):
    late = close_at(DAYS[13])
    s = Series(closes=[100.0] * 5 + [50.0] * (len(DAYS) - 5))
    s.act(DAYS[0], "dividend", 0.1, known=late)  # on the first price: it enters no return
    s.act(DAYS[5], "split", 2.0, known=late).act(DAYS[7], "dividend", 0.1, known=late).act(
        DAYS[8], "dividend", 0.1
    )
    market(live={"SPY": s})
    note = freeze(tmp_path, ["SPY"]).coverage[0].note
    assert "2 splits or dividends of 'SPY' known only after their day's close" in note
    assert f"first: the split of {DAYS[5]}, known on {DAYS[13]}" in note and "false jump until then" in note


def test_a_session_not_closed_yet_is_dropped(tmp_path, market, monkeypatch):
    noon = close_at(DAYS[-1]) - timedelta(hours=4)
    monkeypatch.setattr(market_mod, "utc_now", lambda: noon)
    market(live={"SPY": Series().act(DAYS[-1], "split", 2.0)})
    f = freeze(tmp_path, ["SPY"])
    assert f.coverage[0].last == DAYS[-2] and "splits" not in f.instruments["asset"]
    assert "1 price dropped: that session has not closed yet" in f.coverage[0].note


# --- where each instrument comes from ----------------------------------------------------------------


def test_auto_takes_the_store_when_it_covers_the_period_else_live(tmp_path, market):
    m = market(live={"QQQ": Series()}, store={"SPY": Series(code="lake", iid="mof:1")})
    f = freeze(tmp_path, ["SPY", "QQQ"])
    assert [c.origin for c in f.coverage] == ["store:lake", "live:feed"]
    assert m.calls == [("server", "SPY"), ("server", "QQQ"), ("none", "QQQ"), ("closed", "store")]
    assert f.entities == ("SPY", "QQQ")


def test_a_store_holding_a_part_is_never_stitched(tmp_path, market):
    part = Series(DAYS[10:], [110.0 + i for i in range(len(DAYS) - 10)], code="lake")
    market(live={"SPY": Series()}, store={"SPY": part})
    (c,) = freeze(tmp_path, ["SPY"]).coverage
    assert (c.origin, c.sessions) == ("live:feed", len(DAYS)) and "a part of the period only" in c.note

    market(live={"SPY": Series(closes=[7.0] * len(DAYS))}, store={"SPY": part})  # another company's ticker
    (c,) = freeze(tmp_path, ["SPY"]).coverage
    assert (c.origin, c.sessions) == ("store:lake", len(DAYS) - 10) and "another series" in c.note

    market(live={"SPY": part}, store={"SPY": part})  # listed late: live has no more
    assert freeze(tmp_path, ["SPY"]).coverage[0].origin == "store:lake"

    market(store={"SPY": part}, key=False)
    (c,) = freeze(tmp_path, ["SPY"]).coverage
    assert c.origin == "store:lake" and "no key to look further" in c.note


def test_store_and_live_modes_read_one_place_only(tmp_path, market):
    m = market(live={"SPY": Series()}, store={"QQQ": Series(code="lake")})
    f = freeze(tmp_path, ["SPY", "QQQ"], mode="store")
    assert [c.found for c in f.coverage] == [False, True] and {p for p, _ in m.calls} == {"server", "closed"}
    m.calls.clear()
    f = freeze(tmp_path, ["SPY", "QQQ"], mode="live")
    assert [c.found for c in f.coverage] == [True, False] and {p for p, _ in m.calls} == {"none"}
    market(live={"SPY": Series()})
    assert "missing environment variables" in refused("no_store", tmp_path, ["SPY"], mode="store")
    refused("bad_mode", tmp_path, ["SPY"], mode="files")


def test_a_store_that_cannot_be_opened_is_said(tmp_path, market):
    market(
        live={"SPY": Series()},
        problem=market_mod._NoStore("the store cannot be opened (IOError)", shown=True),
    )
    f = freeze(tmp_path, ["SPY"])
    assert f.coverage[0].found and "the store was not read: the store cannot be opened (IOError)" in f.notes


def test_an_ambiguous_name_is_not_settled_by_a_live_read(tmp_path, market):
    m = market(live={"SPY": Series()}, store={"SPY": Series()})
    m.fail["SPY"] = ApiError("1 input(s) name several instruments; pass a qualified ticker")
    (c,) = freeze(tmp_path, ["SPY"]).coverage
    assert not c.found and "several instruments" in c.note and ("none", "SPY") not in m.calls


def test_store_names_are_one_only_when_the_store_says_so(tmp_path, market):
    held = {"SPY": Series(code="lake", iid="mof:1"), "spy": Series(code="lake", iid="mof:2")}
    m = market(store=held)
    assert freeze(tmp_path, ["SPY", "spy"]).entities == ("SPY", "spy")
    assert m.calls[:2] == [("server", "SPY"), ("server", "spy")]


def test_a_live_series_read_under_another_case_keeps_the_name_asked(tmp_path, market):
    held = Series(DAYS[:5], [7.0] * 5, code="lake", iid="mof:9")  # another company: "spy" stays in the store
    m = market(live={"spy": Series(), "SPY": Series()}, store={"spy": held})
    f = freeze(tmp_path, ["spy", "SPY"])
    assert [(c.entity, c.origin) for c in f.coverage] == [("spy", "store:lake"), ("SPY", "live:feed")]
    assert [n for p, n in m.calls if p == "none"] == ["spy"]
    df = pd.read_parquet(f.folder / "prices.parquet")
    assert (df["entity"] == "SPY").sum() == len(DAYS)


def test_two_names_of_one_instrument_are_held_once(tmp_path, market):
    s = Series(code="lake", iid="mof:1")
    market(store={"SPY": s, "BBG1": s})
    f = freeze(tmp_path, ["SPY", "BBG1"], mode="store")
    assert f.entities == ("SPY",) and [c.entity for c in f.coverage] == ["SPY", "SPY"]
    assert "the same instrument as 'SPY'" in f.coverage[1].note


def test_a_store_with_holes_is_compared_with_live(tmp_path, market):
    holes = Series([DAYS[0], DAYS[1], DAYS[-1]], [100.0, 101.0, 100.0 + len(DAYS) - 1], code="lake")
    market(live={"SPY": Series()}, store={"SPY": holes})
    assert freeze(tmp_path, ["SPY"]).coverage[0].origin == "live:feed"


def test_no_common_day_keeps_the_store_and_says_so(tmp_path, market):
    held = Series(DAYS[:5], [10.0] * 5, code="lake")
    market(live={"SPY": Series(DAYS[8:])}, store={"SPY": held})
    (c,) = freeze(tmp_path, ["SPY"]).coverage
    assert (
        c.origin == "store:lake" and "no common day to compare" in c.note and "another series" not in c.note
    )


def test_names_that_differ_by_case_are_one_instrument(tmp_path, market):
    m = market(live={"SPY": Series(), "spy": Series()})
    f = freeze(tmp_path, ["SPY", "spy", "Nope", "NOPE"], mode="live")
    assert f.entities == ("SPY",) and m.calls == [("none", "SPY"), ("none", "Nope")]
    assert [(c.asked, c.entity) for c in f.coverage] == [
        ("SPY", "SPY"), ("spy", "SPY"), ("Nope", None), ("NOPE", None)]  # fmt: skip
    assert "the same instrument as 'SPY'" in f.coverage[1].note


# --- what stops, what goes on ------------------------------------------------------------------------


def test_no_price_and_no_usable_price_are_two_reasons(tmp_path, market):
    broken = Series(DAYS[:3], [0.0, float("nan"), -1.0], code="lake")
    holiday = Series([date(2024, 6, 19)], [5.0], code="lake")
    market(store={"SPY": Series(), "OLD": Series([date(2020, 1, 2)], [1.0]), "BAD": broken, "OFF": holiday})
    f = freeze(tmp_path, ["SPY", "OLD", "BAD", "OFF"], mode="store")
    assert [c.found for c in f.coverage] == [True, False, False, False] and f.entities == ("SPY",)
    assert [c.note for c in f.coverage[1:]] == [
        "no price over the period",
        "no usable price over the period: 3 not a positive number",
        "no usable price over the period: 1 on days that are not XNYS sessions",
    ]


def test_an_unknown_ticker_does_not_stop_the_others(tmp_path, market):
    market(live={"SPY": Series(), "QQQ": Series()})
    done = []
    f = freeze(tmp_path, ["SPY", "NOPE", "QQQ"], progress=lambda *p: done.append(p))
    assert [c.found for c in f.coverage] == [True, False, True] and f.entities == ("SPY", "QQQ")
    assert "no such symbol" in f.coverage[1].note and f.coverage[1].entity is None
    assert done == [(1, 3), (2, 3), (3, 3)]
    f = freeze(tmp_path, ["NOPE"])
    assert f.entities == () and load_frozen(f.folder) == f


def test_a_missing_key_is_one_refusal_naming_the_variable(tmp_path, market):
    market(key=False)
    assert "set FEED_API_KEY to your own key" in refused("missing_key", tmp_path, ["SPY", "QQQ"])
    market(store={"SPY": Series()}, key=False)
    assert "unknown instrument" in refused("missing_key", tmp_path, ["SPY", "QQQ"])


@pytest.mark.parametrize(
    ("error", "code", "said"),
    [
        (QuotaError("per_day (1000) reached"), "provider_limit", "per_day (1000) reached"),
        (LookupError("Feed answered HTTP 429; gave up after 5 retries"), "provider_limit", "HTTP 429"),
        (RefusedKeyError(f"HTTP 401 for {KEY}"), "bad_key", "HTTP 401 for <key>"),
        (RuntimeError(f"GET /x?token={KEY}"), "live_read_failed", "stopped: RuntimeError"),
    ],
)
def test_a_failed_live_read_is_coded_without_the_key(tmp_path, market, error, code, said):
    m = market(live={"SPY": Series()})
    if isinstance(error, LookupError):
        error = type("FeedError", (RuntimeError,), {})(*error.args)
    if code != "live_read_failed":  # raised by market-data's own code: its text is shown
        type(error).__module__ = "market_data.adapters.feed"
    m.fail["QQQ"] = error
    message = refused(code, tmp_path, ["SPY", "QQQ"], api_key=KEY)
    assert said in message and KEY not in message
    assert not any(KEY.encode() in p.read_bytes() for p in (tmp_path / "out").rglob("*") if p.is_file())


def test_a_stopped_read_resumes_without_asking_again(tmp_path, market):
    s = Series().act(DAYS[4], "split", 2.0)
    m = market(live={"SPY": s, "QQQ": Series()})
    whole = freeze_market(["SPY", "NOPE", "QQQ"], START, END, tmp_path / "whole")
    m.calls.clear()
    m.fail["QQQ"] = QuotaError("stop")
    refused("provider_limit", tmp_path, ["SPY", "NOPE", "QQQ"])
    with pytest.raises(QuantLabError, match="not_frozen"):
        load_frozen(tmp_path / "out")
    m.fail.clear()
    done = []
    f = freeze(tmp_path, ["SPY", "NOPE", "QQQ"], progress=lambda *p: done.append(p))
    assert [n for _, n in m.calls] == ["SPY", "NOPE", "QQQ", "QQQ"] and done[-1] == (3, 3)
    assert f.sha256 == whole.sha256 and not (f.folder / "parts").exists()
    freeze(tmp_path, ["SPY"])  # a finished folder keeps no part: asking again reads again
    assert m.calls[-1] == ("none", "SPY")


def test_a_part_settled_without_a_key_is_asked_again(tmp_path, market):
    part = Series(DAYS[10:], [110.0 + i for i in range(len(DAYS) - 10)], code="lake")
    market(store={"SPY": part}, key=False)
    refused("missing_key", tmp_path, ["SPY", "QQQ"])
    m = market(live={"SPY": Series(), "QQQ": Series()}, store={"SPY": part})
    assert [c.origin for c in freeze(tmp_path, ["SPY", "QQQ"]).coverage] == ["live:feed"] * 2
    assert ("none", "SPY") in m.calls


def test_a_part_read_without_the_store_is_asked_again_once_it_opens(tmp_path, market):
    down = market_mod._NoStore("the store cannot be opened (IOError)", shown=True)
    m = market(live={"SPY": Series(), "QQQ": Series()}, problem=down)
    m.fail["QQQ"] = QuotaError("stop")
    refused("provider_limit", tmp_path, ["SPY", "QQQ"])
    refused("provider_limit", tmp_path, ["SPY", "QQQ"])  # still down: the request is not spent twice
    assert m.calls.count(("none", "SPY")) == 1
    market(live={"QQQ": Series()}, store={"SPY": Series(code="lake")})
    assert [c.origin for c in freeze(tmp_path, ["SPY", "QQQ"]).coverage] == ["store:lake", "live:feed"]


def test_parts_from_before_another_close_are_read_again(tmp_path, market, monkeypatch):
    now = [close_at(DAYS[-3]) + timedelta(hours=1)]
    monkeypatch.setattr(market_mod, "utc_now", lambda: now[0])
    m = market(live={"SPY": Series(), "QQQ": Series()})

    def stop():
        m.fail["QQQ"] = QuotaError("stop")
        refused("provider_limit", tmp_path, ["SPY", "QQQ"])
        m.fail.clear()
        m.calls.clear()

    stop()
    now[0] = close_at(DAYS[-2]) - timedelta(hours=6)  # the next day, before its close: the same last session
    refused_again = m.calls
    m.fail["QQQ"] = QuotaError("stop")
    refused("provider_limit", tmp_path, ["SPY", "QQQ"])
    assert refused_again == [("none", "QQQ")]  # nothing changed: SPY is not asked twice
    m.fail.clear()
    m.calls.clear()
    now[0] = close_at(DAYS[-2]) + timedelta(hours=1)  # the same day, one session more
    f = freeze(tmp_path, ["SPY", "QQQ"])
    assert m.calls == [("none", "SPY"), ("none", "QQQ")]
    assert [c.last for c in f.coverage] == [DAYS[-2]] * 2


def test_a_read_that_crosses_a_close_keeps_one_end(tmp_path, market, monkeypatch):
    now = [close_at(DAYS[-2]) - timedelta(hours=1)]
    monkeypatch.setattr(market_mod, "utc_now", lambda: now[0])
    market(live={"SPY": Series(), "QQQ": Series()})

    def progress(done, total):
        now[0] = close_at(DAYS[-1]) + timedelta(hours=1)

    f = freeze(tmp_path, ["SPY", "QQQ"], progress=progress)
    assert [c.last for c in f.coverage] == [DAYS[-3]] * 2


def test_a_new_freeze_that_stops_leaves_no_earlier_one(tmp_path, market):
    m = market(live={"SPY": Series(), "QQQ": Series()})
    freeze(tmp_path, ["SPY"], end=DAYS[5])
    m.fail["QQQ"] = QuotaError("stop")
    for _ in range(2):  # and the folder is still ours to write to
        refused("provider_limit", tmp_path, ["SPY", "QQQ"])
        with pytest.raises(QuantLabError, match="not_frozen"):
            load_frozen(tmp_path / "out")
    m.fail.clear()
    f = freeze(tmp_path, ["SPY", "QQQ"])
    assert load_frozen(f.folder) == f and f.coverage[0].last == DAYS[-1]
    assert sorted(p.name for p in f.folder.iterdir()) == ["freeze.json", "prices.parquet"]


def test_a_market_read_refused_before_its_first_part_leaves_the_earlier_freeze(tmp_path, market):
    m = market(live={"SPY": Series()})
    f = freeze(tmp_path, ["SPY"])
    part = Series(DAYS[10:], [110.0 + i for i in range(len(DAYS) - 10)], code="lake")

    def intact():
        assert load_frozen(f.folder) == f
        assert sorted(p.name for p in f.folder.iterdir()) == ["freeze.json", "prices.parquet"]

    m.fail["SPY"] = QuotaError("stop")
    refused("provider_limit", tmp_path, ["SPY"])
    intact()
    refused("no_store", tmp_path, ["SPY"], mode="store")
    refused("bad_period", tmp_path, ["SPY"], start=END, end=START)
    intact()
    market(store={"SPY": part}, key=False)
    refused("missing_key", tmp_path, ["QQQ"])
    refused("missing_key", tmp_path, ["SPY", "QQQ"])  # SPY was settled without a key: not saved
    intact()


def test_a_refused_first_read_creates_nothing(tmp_path, market):
    market(key=False)
    refused("missing_key", tmp_path, ["SPY"])
    assert not (tmp_path / "out").exists()


def test_a_damaged_or_other_part_is_read_again(tmp_path, market):
    m = market(live={"SPY": Series(), "QQQ": Series()})
    m.fail["QQQ"] = QuotaError("stop")
    refused("provider_limit", tmp_path, ["SPY", "QQQ"])
    (part,) = (tmp_path / "out" / "parts").glob("*.parquet")
    part.write_bytes(part.read_bytes()[:-9])
    m.fail.clear()
    freeze(tmp_path, ["SPY", "QQQ"])
    assert [n for _, n in m.calls] == ["SPY", "QQQ", "SPY", "QQQ"]
    m.fail["QQQ"] = QuotaError("stop")
    refused("provider_limit", tmp_path, ["SPY", "QQQ"])
    m.calls.clear()
    m.fail.clear()
    assert freeze(tmp_path, ["SPY"], end=DAYS[5]).coverage[0].last == DAYS[5]  # another period: not that part
    assert m.calls == [("none", "SPY")]


def test_one_currency(tmp_path, market):
    m = market(live={"SPY": Series(), "SAP": Series(currency="EUR"), "QQQ": Series()})
    assert "'SPY' is in USD and 'SAP' in EUR" in refused("mixed_currencies", tmp_path, ["SPY", "SAP", "QQQ"])
    assert ("none", "QQQ") not in m.calls  # said at once, before more requests
    assert freeze(tmp_path, ["SAP"]).instruments["asset"]["currency"] == "EUR"
    s = Series()
    s.prices[4]["currency"] = "EUR"
    market(live={"SPY": s})
    assert "no single currency: EUR, USD" in refused("mixed_currencies", tmp_path / "b", ["SPY"])


def test_the_call_is_checked_before_any_read(tmp_path, market):
    m = market(live={"SPY": Series()})
    refused("bad_period", tmp_path, ["SPY"], start=END, end=START)
    refused("bad_period", tmp_path, ["SPY"], end=None)
    refused("bad_instruments", tmp_path, [])
    refused("bad_instruments", tmp_path, ["SPY", " "])
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "prices.parquet").write_bytes(b"mine")
    refused("bad_out_dir", tmp_path, ["SPY"])
    assert m.calls == []


def test_live_estimate():
    assert (live_estimate(40).fits_now, live_estimate(40).minutes) == (40, 1)
    assert (live_estimate(120).fits_now, live_estimate(120).minutes) == (50, 120)
    assert live_estimate(50).minutes == 1 and live_estimate(51).minutes == 60
    assert (live_estimate(520).beyond_month, live_estimate(520).minutes) == (20, 540)
    assert (live_estimate(0).fits_now, live_estimate(0).minutes) == (0, 0)
    with pytest.raises(QuantLabError, match="bad_count"):
        live_estimate(-1)


# --- the real market-data ----------------------------------------------------------------------------


@pytest.fixture
def real():
    api = pytest.importorskip("market_data.api")
    if not hasattr(api, "price_history"):
        pytest.skip("this market-data has no price_history")
    return api


def bar(day: date, close: float, div: float = 0.0, split: float = 1.0) -> dict:
    return {"date": f"{day}T00:00:00.000Z", "open": close, "high": close, "low": close, "close": close,
            "volume": 1000, "adjClose": close, "divCash": div, "splitFactor": split}  # fmt: skip


def payload() -> list[dict]:
    """A dividend, then a split two sessions later, a day with both, a missing session, a reverse split."""
    acts = {4: (0.7, 1.0), 6: (0.0, 2.0), 9: (0.31, 3.0), 13: (0.05, 1.0), 15: (0.0, 0.1)}
    out, factor = [], 1.0
    for i, d in enumerate(DAYS):
        div, split = acts.get(i, (0.0, 1.0))
        factor /= split
        if i != 12:
            out.append(bar(d, round((90 + 7 * (i * i % 5)) * factor, 4), div, split))
    return out


def test_the_published_limits_are_market_datas(real):
    from market_data.adapters import tiingo

    assert (
        market_mod.FREE_REQUESTS_PER_HOUR,
        market_mod.FREE_REQUESTS_PER_DAY,
        market_mod.FREE_SYMBOLS_PER_MONTH,
    ) == (
        tiingo.FREE_PLAN_PER_HOUR,
        tiingo.FREE_PLAN_PER_DAY,
        tiingo.FREE_PLAN_UNIQUE_SYMBOLS_PER_MONTH,
    )


def test_the_real_missing_key_names_its_variable(real, tmp_path, monkeypatch):
    monkeypatch.delenv("TIINGO_API_KEY", raising=False)
    assert "set TIINGO_API_KEY to your own key" in refused("missing_key", tmp_path, ["SPY"], mode="live")


def test_the_engine_total_return_equals_market_datas(real, tmp_path):
    import httpx
    from market_data.adapters.tiingo import TiingoAdapter

    def answer(request):
        if "/SPY/" not in request.url.path:
            return httpx.Response(404, json={"detail": "Error: Ticker 'X' not found"})
        return httpx.Response(200, content=json.dumps(payload()).encode())

    adapter = TiingoAdapter(KEY, transport=httpx.MockTransport(answer), state_dir=None, min_spacing_s=0,
                            sleep=lambda s: None, now=lambda: datetime(2024, 7, 10, tzinfo=UTC))  # fmt: skip
    f = freeze(tmp_path, ["SPY", "NOPE"], mode="live", adapter=adapter)
    assert [c.found for c in f.coverage] == [True, False] and f.coverage[0].missing_sessions == 1
    # the provider does not say whether that dividend is per old or new share: market-data leaves it out
    assert f"cash dividend regular of {DAYS[9]} is left out" in f.coverage[0].note
    mine = engine_total_return(f, "SPY", START, END)
    theirs = real.prices(["SPY"], START, END, adjust="total_return", adapter=adapter).to_pydict()
    printed = [mine[d] for d in theirs["session_date"]]
    assert len(printed) == len(DAYS) - 1
    assert printed == pytest.approx(theirs["tr_index"], rel=1e-9, abs=1e-9)


def real_store(tmp_path):
    """A store with one instrument: a dividend declared per old share on the day of a split, another the same week,
    a close corrected months later, and a volume revised with its close unchanged."""
    from market_data.sources import sources
    from open_data_store.config import StoreConfig
    from open_data_store.contracts.standard import market as contracts
    from open_data_store.contracts.standard.sources import SOURCES
    from open_data_store.publisher import approve_contract, publish_pending
    from open_data_store.reader import Store
    from open_data_store.sources import sources_table
    from open_data_store.writer.batch import write_batch

    cfg = StoreConfig(data_root=tmp_path / "store", catalog=str(tmp_path / "meta.ducklake"))
    tables = (contracts.PRICES, contracts.CORPORATE_ACTIONS, contracts.INSTRUMENT_IDENTIFIERS)
    for c in (*tables, SOURCES):
        approve_contract(cfg, c, "test")
    loaded = datetime(2024, 7, 5, tzinfo=UTC)

    def row(contract, day, known, basis, **values):
        blank = dict.fromkeys(contract.schema.names)
        return blank | {"valid_date": day, "known_at": known, "known_at_kind": "published",
                        "known_at_basis": basis, "source_code": "tiingo", "source_symbol": "SPY"} | values  # fmt: skip

    def price(day, close, known=None):
        return row(contracts.PRICES, day, known or close_at(day), "session_close", close=close, volume=10, currency="USD",
                   price_basis="raw")  # fmt: skip

    def action(day, kind, **values):
        return row(contracts.CORPORATE_ACTIONS, day, close_at(day) - timedelta(hours=7), "ex_date_assumed", action_type=kind,
                   action_seq=0, source_action_type=kind, **values)  # fmt: skip

    def name(scheme, value):
        return row(contracts.INSTRUMENT_IDENTIFIERS, date(2000, 1, 1), loaded, "load_time", instrument_id="mof:" + "1" * 32,
                   id_scheme=scheme, id_value=value)  # fmt: skip

    closes = [100.0 + i if i < 6 else 52.0 + i for i in range(len(DAYS))]
    prices = [price(d, c) for d, c in zip(DAYS, closes, strict=True)]
    prices.append(
        price(DAYS[8], 61.5, known=loaded) | {"known_at_kind": "collected", "known_at_basis": "fetch_time"}
    )
    prices.append(price(DAYS[10], closes[10], known=loaded) | {"known_at_kind": "collected", "volume": 11,
                                                               "known_at_basis": "fetch_time"})  # fmt: skip
    actions = [
        action(DAYS[3], "cash_dividend_regular", amount=0.4, currency="USD"),
        action(DAYS[6], "split", ratio_old=1.0, ratio_new=2.0),
        action(DAYS[6], "cash_dividend_regular", amount=1.0, currency="USD", per_share_basis="old_share"),
    ]
    declared = {i.code: i for i in sources()}
    batches = [(SOURCES, sources_table([declared["tiingo"], declared["openfigi"]], known_at=loaded))]
    rows = (prices, actions, [name("source_symbol", "tiingo:SPY"), name("ticker", "SPY")])
    batches += [
        (
            c,
            pa.Table.from_pylist(
                [{k: v for k, v in r.items() if k in c.schema.names} for r in rs], schema=c.schema
            ),
        )
        for c, rs in zip(tables, rows, strict=True)
    ]
    for contract, table in batches:
        write_batch(contract, table, landing_root=cfg.landing, run_id="t", producer="test")
    assert publish_pending(cfg).exit_code == 0
    return Store.open(cfg)


def test_the_engine_total_return_equals_market_datas_from_a_store(real, tmp_path):
    with real_store(tmp_path) as store:
        earlier = freeze_market(
            ["SPY"], date(2023, 6, 1), date(2023, 6, 30), tmp_path / "b", mode="store", store=store
        )
        f = freeze(tmp_path, ["SPY"], store=store)
        theirs = real.prices(
            ["SPY"], START, END, adjust="total_return", profile="server", store=store
        ).to_pydict()
    assert (
        f.coverage[0].origin == "store:tiingo" and "1 price known only after" in f.coverage[0].note
    )  # not the volume's
    assert (earlier.coverage[0].found, earlier.coverage[0].note) == (False, "no price over the period")
    df = pd.read_parquet(f.folder / "prices.parquet")
    assert df.loc[df["series_id"] == "dividends", "value"].tolist() == [0.4, 0.5]  # 1.0 on an old share
    mine = engine_total_return(f, "SPY", START, END, root=datetime(2024, 7, 9, tzinfo=UTC))
    assert list(mine.index) == theirs["session_date"]
    assert mine.tolist() == pytest.approx(theirs["tr_index"], rel=1e-9, abs=1e-9)
