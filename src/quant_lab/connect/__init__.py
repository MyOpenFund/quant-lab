"""Prices found once, then frozen: a folder the backtest engine reads without the network.

``freeze_file`` reads a person's own CSV or Parquet file; ``freeze_market`` reads prices through market-data
(extra ``[market]``: a store, or live with the reader's own key). Both write ``prices.parquet`` (the
``SeriesFrame`` columns; series ``close``, ``dividends``, ``splits``) and ``freeze.json`` (what was asked, found
and left out, with the sha256 of the data), and return a ``Frozen``. ``load_frozen`` reads a folder back and
refuses one that changed. ``live_estimate`` says how long a live read of ``n`` instruments takes on a free key.

Importing this package needs neither market-data nor a store: only ``freeze_market`` does.
"""

from quant_lab.connect.files import freeze_file
from quant_lab.connect.freeze import CoverageRow, Frozen, load_frozen
from quant_lab.connect.market import LiveEstimate, freeze_market, live_estimate

__all__ = [
    "CoverageRow",
    "Frozen",
    "LiveEstimate",
    "freeze_file",
    "freeze_market",
    "live_estimate",
    "load_frozen",
]
