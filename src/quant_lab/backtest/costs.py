"""Cost sensitivity from the booked costs of a run, without a rerun.

Per equity row ``s`` (``session_cost_terms``): ``k_s`` the booked trading costs and ``v_s`` the traded value
(``sum |trade.value|``), each over the previous attribution equity, as ``nulls.gross_returns`` adds the costs
back; with ``g_s`` the gross excess return (the gross return minus the cash return), ``cost_sensitivity`` gives:

- ``break_even_bp = 1e4 mean(g) / mean(v)``: the flat one-way cost, in basis points of the traded value, that takes
  the mean gross excess to 0 (``None`` without trading). A non-positive gross mean is reported as computed: the
  strategy does not beat cash before costs (``loses_before_costs``, read against cash whatever the hypothesis'
  direction) and no cost level breaks even;
- ``break_even_multiple = mean(g) / mean(k)``: the multiple of the declared costs that does it (``None`` without
  declared or booked costs);
- ``net_at``: for each multiple ``m`` of ``COST_MULTIPLES``, the series ``g - m k`` with its mean, its annualised
  mean, its EWC t and one-sided p, with ``direction`` ``greater`` (the side tested: does the book still beat cash,
  whatever the hypothesis' direction), ``None`` without declared costs.

Scaling is first order: the sizing of the run does not follow the scaled costs (``costs_scaled_first_order``).
Borrow and financing are cash legs, not trading costs: they stay in ``g`` and are not scaled.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from quant_lab.backtest.engine import BacktestResult
from quant_lab.backtest.inference import _p_values, bankruptcy_cut
from quant_lab.backtest.metrics import PERIODS_PER_YEAR
from quant_lab.stats._common import json_safe
from quant_lab.stats.hac import hac_mean

__all__ = ["COST_MULTIPLES", "cost_sensitivity", "costs_text", "session_cost_terms"]

COST_MULTIPLES = (2.0, 5.0)
"""The multiples of the declared trading costs the net excess return is shown at."""


def session_cost_terms(res: BacktestResult) -> tuple[np.ndarray, np.ndarray]:
    """Per row of ``res.equity``: the booked trading costs and the traded value (``sum |trade.value|``, the
    orders of one name filling on one print counted at their net value; a fill
    re-priced at a corrected print adds its cost and traded value differences on its fill session), each over
    the previous attribution equity (the initial equity for the first row). A trade of a session without an equity
    row joins the last row, as ``nulls.gross_returns`` places it. A row whose previous attribution equity is not
    above 0 (``on_bankrupt: continue`` after a fall to zero) is NaN in both, so ``cost_sensitivity`` drops it. Cut
    at the bankruptcy row under ``on_bankrupt: stop`` (the rows the statistics read)."""
    eq = res.equity
    n = len(eq)
    if not n:
        return np.zeros(0), np.zeros(0)
    pos = {s: i for i, s in enumerate(eq["session"])}
    cost = np.zeros(n)
    traded = np.zeros(n)
    for rec in res.intervals:
        net: dict[tuple, float] = {}  # the orders of one name filling on one print trade their net value
        for tr in rec.trades:
            i = pos.get(tr.session, n - 1)
            cost[i] += tr.cost
            key = (tr.entity, tr.session, tr.fill_at)
            net[key] = net.get(key, 0.0) + tr.value
        for (_, s, _), v in net.items():
            traded[pos.get(s, n - 1)] += abs(v)
        for rp in getattr(rec, "repriced", ()):  # a fill re-priced at a corrected print, on its fill session
            i = pos.get(rp.session, n - 1)
            cost[i] += rp.d_cost
            traded[i] += rp.d_traded
    lv = eq["attribution"].to_numpy(dtype=float)
    prev = np.concatenate([[float(res.result_inputs["initial_equity"])], lv[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        k, v = cost / prev, traded / prev
    dead = ~(np.isfinite(prev) & (prev > 0.0))  # no equity to scale by (after a fall to zero under continue)
    k[dead], v[dead] = np.nan, np.nan
    b = bankruptcy_cut(res)
    if b is not None:
        k, v = k[: b + 1], v[: b + 1]
    return k, v


def _ratio(a: float, b: float) -> float | None:
    return None if b == 0.0 or not math.isfinite(a / b) else float(a / b)


def _net(x: np.ndarray, m: float, periods_per_year: int) -> dict[str, Any]:
    mt = hac_mean(x)
    t = float(mt[1])
    return json_safe({
        "multiple": m, "mean": float(x.mean()), "annual": float(x.mean()) * periods_per_year, "t": t,
        "direction": "greater",
        "p_one_sided": _p_values(t, mt.nu, "greater")[0] if math.isfinite(t) else math.nan,
        "reason": mt.reason,
    })  # fmt: skip


def cost_sensitivity(
    gross_excess: np.ndarray,
    cost_drag: np.ndarray,
    traded_drag: np.ndarray,
    *,
    has_costs: bool,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> dict[str, Any]:
    """The cost sensitivity of a run (see the module docstring): ``n`` (the rows kept: a row with a NaN in any of
    the three series leaves all three), ``mean_gross``, ``mean_cost``, ``mean_traded``, ``break_even_bp``,
    ``break_even_multiple``, ``net_at`` (``{"2x": {...}, "5x": {...}}``: ``multiple``, ``mean``, ``annual``,
    ``t``, ``p_one_sided``, ``reason``) and ``loses_before_costs`` (``mean(g) <= 0``; ``None`` without a row)."""
    g = np.asarray(gross_excess, dtype=float)
    k = np.asarray(cost_drag, dtype=float)
    v = np.asarray(traded_drag, dtype=float)
    ok = np.isfinite(g) & np.isfinite(k) & np.isfinite(v)
    g, k, v = g[ok], k[ok], v[ok]
    n = int(g.size)
    if not n:
        return {"n": 0, "mean_gross": None, "mean_cost": None, "mean_traded": None, "break_even_bp": None,
                "break_even_multiple": None, "net_at": None, "loses_before_costs": None}  # fmt: skip
    mg, mk, mv = float(g.mean()), float(k.mean()), float(v.mean())
    bp = _ratio(1e4 * mg, mv)
    multiple = _ratio(mg, mk) if has_costs else None
    net_at = None
    if has_costs:
        net_at = {f"{m:g}x": _net(g - m * k, m, periods_per_year) for m in COST_MULTIPLES}
    return json_safe({
        "n": n, "mean_gross": mg, "mean_cost": mk, "mean_traded": mv, "break_even_bp": bp,
        "break_even_multiple": multiple, "net_at": net_at, "loses_before_costs": mg <= 0.0,
    })  # fmt: skip


def costs_text(costs: dict[str, Any]) -> str | None:
    """The plain words of a cost sensitivity: "the strategy does not beat cash before costs: no cost level breaks
    even" for a
    non-positive gross mean, else the break-even cost and, with declared costs, the annual mean excess at twice and
    five times them; ``None`` without a row or without trading."""
    if costs.get("loses_before_costs"):
        return "the strategy does not beat cash before costs: no cost level breaks even"
    bp = costs.get("break_even_bp")
    if bp is None:
        return None
    head = f"break-even cost {bp:.3g} bp of the traded value"
    at = costs.get("net_at")
    if not at:
        return f"{head}; no costs declared"
    two, five = at.get("2x"), at.get("5x")
    return (f"{head}; at twice the declared costs the mean excess is {two['annual']:.2%} a year, at five times "
            f"{five['annual']:.2%}")  # fmt: skip
