"""The calendar's date look-ups answer as the exchange calendar behind them, bounds and refusals included."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone

import pandas as pd
import pytest

from quant_lab.errors import QuantLabError
from quant_lab.pit._series_index import to_ns
from quant_lab.pit.calendar import TradingCalendar


@pytest.mark.parametrize("name", ["XNYS", "XNZE", "24/7"])
def test_look_ups_equal_the_exchange_calendar(name):
    cal = TradingCalendar(name)
    index = cal._cal.sessions
    first, last = cal.first_session, cal.last_session
    around = [
        d + timedelta(days=k)
        for d in (first, date(2001, 9, 10), date(2024, 1, 12), last)
        for k in range(-9, 10)
    ]
    for d in around:
        if not first <= d <= last:
            for call in (cal.is_session, cal.next_session, lambda x: cal.sessions_in_range(x, x)):
                with pytest.raises(QuantLabError, match="calendar_out_of_range"):
                    call(d)
            continue
        ts = pd.Timestamp(d)
        assert cal.is_session(d) is bool(cal._cal.is_session(ts))
        later = index[index > ts]
        if len(later):
            got = cal.next_session(d)
            assert got == later[0].date() and type(got) is date
        else:
            with pytest.raises(QuantLabError, match="no .* session after"):
                cal.next_session(d)
        end = min(d + timedelta(days=11), last)
        got = cal.sessions_in_range(d, end)
        assert got == [x.date() for x in index[(index >= ts) & (index <= pd.Timestamp(end))]]
        assert cal.sessions_in_range(end, d) == ([] if end > d else got)
        got.clear()  # the caller's own list
        assert cal.is_session(d) is bool(cal._cal.is_session(ts))


def test_to_ns_equals_the_timestamp():
    zones = (UTC, timezone(timedelta(hours=-5, minutes=-30)))
    for y in (1500, 1677, 1699, 1700, 1969, 1970, 2024, 2200, 2201, 2262, 2263, 9000):
        for tz in zones:
            for t in (datetime(y, 1, 1, tzinfo=tz), datetime(y, 12, 30, 23, 59, 59, 999_999, tzinfo=tz)):
                try:
                    want = pd.Timestamp(t).as_unit("ns").value
                except pd.errors.OutOfBoundsDatetime:
                    continue
                assert to_ns(t) == want
    assert to_ns(datetime(1500, 1, 1, tzinfo=UTC)) < 0 < to_ns(datetime(9000, 1, 1, tzinfo=UTC))
    assert to_ns(pd.Timestamp("2024-01-02T00:00:00.000000007Z")) % 1000 == 7
