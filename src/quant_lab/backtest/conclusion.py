"""The conclusion of a backtest result: does it gain, and can we conclude. Every figure here is a function of the
fields a result stores, so a fresh result and an older one read later get the same numbers.

The figures (``figures``) come from the analytic leg the evaluation used (``leg_of``): the registered inference, or
the net leg's judged inference, at the Sidak level over the count that leg's correction used (N_eff, or the
family's full variant count for the net leg and a long-biased book's plain leg).

- ``bar``: what the observed gain had to clear to be told apart from luck, the critical value times the standard
  error of the mean, beyond the threshold.
- ``upper`` / ``lower``: the bound of the effect at the same level, in the registered direction (both two-sided).
- ``detectable``: the true gain the test would catch with power ``evaluate.MDE_POWER`` (``stats.mde_t``), the same
  figure as the result's ``mde``.
- ``noise``: the standard error of the mean, a year (the HAC standard error, so it matches the tests).
- ``years_needed``: the years at this noise for the target gain ``max(observed, useful gain)`` to be detectable,
  ``years x (detectable / target)^2`` (the detectable gain falls as one over the square root of the years at a fixed
  noise) [OURS: a planning figure]. None when it would not exceed the years already used, or when the observed gain
  already clears the bar; beyond ``YEARS_NEEDED_CAP`` it is None and ``years_needed_over_cap`` is true.

``sharpe_needed`` is the planning figure before a run: the annual Sharpe ratio the data could show with its years
and tries, ``(z(1 - a*) + z(power)) / sqrt(years)`` [OURS: the independent-returns approximation; the run's own
figure uses the EWC t and N_eff].
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from scipy.stats import norm
from scipy.stats import t as student_t

from quant_lab.backtest.metrics import PERIODS_PER_YEAR
from quant_lab.errors import QuantLabError
from quant_lab.stats.multiple import sidak_level
from quant_lab.stats.power import mde_t

__all__ = [
    "SENTENCE_PCT_DECIMALS",
    "SENTENCE_SHARPE_DECIMALS",
    "YEARS_NEEDED_CAP",
    "Figures",
    "Leg",
    "figures",
    "leg_kind",
    "leg_of",
    "sharpe_needed",
]

YEARS_NEEDED_CAP = 100
"""Years beyond which a sentence says these data cannot settle the question, instead of a number [OURS]."""

SENTENCE_PCT_DECIMALS = 1
"""Decimals of a return a year in a sentence ("+4.1 % a year"); the ``numbers`` keep full precision [OURS]."""

SENTENCE_SHARPE_DECIMALS = 2
"""Decimals of a Sharpe ratio in a sentence ("Sharpe 0.93") [OURS]."""

_RETURN_REFERENCE = {"excess_return": "cash", "alpha": "alpha", "active_return": "benchmark"}
_NET_REFERENCE = {"equal_weight": "matched_book", "scaled_benchmark": "scaled_benchmark", "alpha": "alpha"}


@dataclass(frozen=True)
class Leg:
    """The analytic leg a result's decision used, from its stored fields."""

    kind: Literal["registered", "net_leg", "full_n"]
    quantity: str
    direction: Literal["greater", "less", "two_sided"]
    threshold: float
    estimate: float | None
    se: float | None
    nu: int | None
    n: int
    corrected_p: float | None
    count: float
    count_kind: Literal["n_eff", "variants"]
    tries: int
    reference: Literal["cash", "benchmark", "alpha", "matched_book", "scaled_benchmark", "not_a_return"]
    units: str


@dataclass(frozen=True)
class Figures:
    level: float
    corrected_level: float
    crit: float
    bar_annual: float | None
    lower_annual: float | None
    upper_annual: float | None
    detectable: float | None
    detectable_annual: float | None
    detectable_sharpe: float | None
    detectable_over_noise: float | None
    noise_annual: float | None
    sharpe_annual: float | None
    years: float
    target_annual: float | None
    years_needed: float | None
    years_needed_over_cap: bool
    volatility_needed: float | None


def leg_kind(body: Mapping[str, Any]) -> Literal["registered", "net_leg", "full_n"]:
    """``net_leg`` when the net leg judged the analytic leg, ``full_n`` for a long-biased book's plain leg (beyond
    ``evaluate.FULL_N_GAP``, the net leg neither judging nor clamped), else ``registered``."""
    from quant_lab.backtest.evaluate import FULL_N_GAP

    if ((body.get("decision") or {}).get("analytic_leg")) == "net_leg":
        return "net_leg"
    nl = body.get("net_leg") or {}
    gap = nl.get("gap")
    if gap is not None and abs(float(gap)) > FULL_N_GAP and not nl.get("clamped"):
        return "full_n"
    return "registered"


def _num(v: Any) -> float | None:
    if v is None:
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def leg_of(body: Mapping[str, Any]) -> Leg | None:
    """The leg of a result body (``StrategyResult`` dumped by alias); None without a hypothesis or a registered
    block."""
    if body.get("hypothesis") is None or body.get("registered") is None:
        return None
    kind = leg_kind(body)
    reg = body["registered"]
    inf = reg
    if kind == "net_leg":
        inf = (body.get("net_leg") or {}).get("judged") or reg
    q = str(inf.get("quantity") or reg.get("quantity"))
    search = body.get("search") or {}
    trials = search.get("trials") or {}
    counts = search.get("counts") or {}
    if kind == "registered":
        count, count_kind = trials.get("n_eff"), "n_eff"
    else:
        count, count_kind = trials.get("n"), "variants"
    if q == "signal_link":
        reference = "not_a_return"
    elif kind == "net_leg":
        against = ((inf.get("extra") or {}).get("against")) or (body.get("net_leg") or {}).get("against")
        reference = _NET_REFERENCE.get(str(against), "matched_book")
    else:
        reference = _RETURN_REFERENCE.get(q, "cash")
    mde = (body.get("mde") or {}).get(q) or {}
    return Leg(
        kind=kind, quantity=q, direction=inf.get("direction") or reg.get("direction") or "greater",
        threshold=float(inf.get("threshold") or 0.0), estimate=_num(inf.get("estimate")), se=_num(inf.get("se")),
        nu=inf.get("nu"), n=int(inf.get("n") or 0),
        corrected_p=_num((body.get("decision") or {}).get("analytic_p_corrected")),
        count=float(count) if count is not None else 1.0, count_kind=count_kind,
        tries=int(counts.get("family_variants") or 1), reference=reference, units=str(mde.get("units") or ""),
    )  # fmt: skip


def _quantile(p: float, nu: int | None) -> float:
    return float(norm.ppf(p) if nu is None else student_t.ppf(p, nu))


def figures(leg: Leg, *, useful_gain: float, volatility_annual: float | None,
            count: float | None = None) -> Figures:  # fmt: skip
    """The figures of ``leg`` (``count`` overrides ``leg.count``: today's count for a result read later)."""
    from quant_lab.backtest.evaluate import DECISION_LEVEL, MDE_POWER

    c = max(float(leg.count if count is None else count), 1.0)
    a = sidak_level(DECISION_LEVEL, c)
    two = leg.direction == "two_sided"
    crit = _quantile(1.0 - (a / 2.0 if two else a), leg.nu)
    years = leg.n / PERIODS_PER_YEAR
    is_return = leg.quantity != "signal_link"
    est, se = leg.estimate, leg.se
    if est is None or se is None or not se > 0.0:
        return Figures(DECISION_LEVEL, a, crit, None, None, None, None, None, None, None, None, None, years,
                       None, None, False, None)  # fmt: skip
    k = PERIODS_PER_YEAR

    def yr(v: float | None) -> float | None:
        return None if v is None or not is_return else v * k

    sign = -1.0 if leg.direction == "less" else 1.0
    bar = leg.threshold + sign * crit * se
    upper = est + crit * se if leg.direction in ("greater", "two_sided") else None
    lower = est - crit * se if leg.direction in ("less", "two_sided") else None
    try:
        detectable = mde_t(se, leg.nu, a, power=MDE_POWER, sided="two" if two else "one")
    except QuantLabError:
        detectable = math.nan
    detectable = detectable if math.isfinite(detectable) else None
    root_n = se * math.sqrt(leg.n) if leg.n > 0 else math.nan
    per_year = math.sqrt(k)
    sharpe = est / root_n * per_year if is_return and root_n > 0 else None
    det_sharpe = (
        detectable / root_n * per_year if is_return and detectable is not None and root_n > 0 else None
    )
    target = years_needed = vol_needed = None
    over = False
    det_a = yr(detectable)
    if is_return:
        observed = abs(est) if two else sign * est
        target = max(observed * k, float(useful_gain))
        cleared = abs(est - leg.threshold) > crit * se if two else sign * (est - bar) > 0.0
        if det_a is not None and target > 0.0 and not cleared:
            yn = years * (det_a / target) ** 2
            if yn > YEARS_NEEDED_CAP:
                over = True
            elif yn > years:
                years_needed = yn
                if volatility_annual is not None:
                    vol_needed = float(volatility_annual) * target / det_a
    return Figures(
        level=DECISION_LEVEL, corrected_level=a, crit=crit, bar_annual=yr(bar), lower_annual=yr(lower),
        upper_annual=yr(upper), detectable=detectable, detectable_annual=det_a, detectable_sharpe=det_sharpe,
        detectable_over_noise=None if detectable is None else detectable / se, noise_annual=yr(se),
        sharpe_annual=sharpe, years=years, target_annual=target, years_needed=years_needed,
        years_needed_over_cap=over, volatility_needed=vol_needed,
    )  # fmt: skip


def sharpe_needed(years: float, tries: int, direction: str) -> float:
    """The annual Sharpe ratio a sheet's data could show before it runs (see the module docstring)."""
    from quant_lab.backtest.evaluate import DECISION_LEVEL, MDE_POWER

    if not years > 0.0:
        raise QuantLabError("invalid_parameter", f"years must be positive, got {years!r}")
    a = sidak_level(DECISION_LEVEL, max(float(tries), 1.0))
    if direction == "two_sided":
        a /= 2.0
    return float((norm.ppf(1.0 - a) + norm.ppf(MDE_POWER)) / math.sqrt(years))
