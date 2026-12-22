"""No-effect worlds for the null calibrations: a common factor, heterogeneous betas and persistent means, and
scores with a permanent per-entity component, so that a chance cross-sectional correlation between scores and
means persists over the whole sample (the structure a wrong null mistakes for an effect).

- Returns per session: ``r_is = mu_i / P + beta_i f_s + e_is`` with ``f_s ~ N(0.002 / P, 0.02 / sqrt(P))`` and
  ``e_is ~ N(0, 0.03 / sqrt(P))``, ``P = 5`` sessions a decision period (so a period has a factor of mean 0.002
  and sd 0.02, idiosyncratic sd 0.03), ``beta_i ~ N(1, 0.5)``, ``mu_i ~ N(0, 0.002)`` a period.
- Scores per decision: ``s_id = a_i + u_id``, ``a_i ~ N(0, 1)`` independent of ``mu_i`` and ``beta_i``, ``u`` an
  AR(``rho_score``) with unit innovations started at its stationary law; NaN at rate ``1 - coverage``.
- A members universe of ``n_entities`` names with ``churn`` swaps a name a year (one exits, a new one enters);
  every name prints every session, so nobody is delisted.
- ``effect`` plants a signal: each name's sessions in the period after decision ``d`` gain ``effect * sd * z_id``
  spread over the period, ``z`` the standardised score and ``sd`` the cross-sectional sd of a period return, so
  the period IC is about ``effect``.

The real run is the engine's: a first run (model ``constant``) gives the universes, then the world's scores
replay through its ``PreparedRun``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from backtest_world import MemSeries, World
from quant_lab.backtest import Prediction, RunOptions, run_backtest
from quant_lab.backtest.schedule import decision_schedule
from quant_lab.pit.calendar import TradingCalendar

CAL = TradingCalendar("XNYS")
PERIOD = 5  # sessions a decision period (weekly decisions)
F_MEAN, F_SD, E_SD, BETA_SD, MU_SD = 0.002, 0.02, 0.03, 0.5, 0.002
START = date(2010, 1, 4)


class _FixedMem(MemSeries):
    """A ``MemSeries`` that hashes its rows once (a calibration reruns the engine thousands of times)."""

    def fingerprint(self):
        fp = self.__dict__.get("_fp")
        if fp is None:
            fp = self.__dict__["_fp"] = super().fingerprint()
        return fp


@dataclass
class NullWorld:
    sheet: object
    catalog: object
    scores: np.ndarray  # decisions x entities
    names: list[str]

    def real(self, **options):
        first = run_backtest(self.sheet, self.catalog, options=RunOptions(ledger=False, statistic=False))
        replay = {}
        for dl in first.decision_lines:
            d = dl["decision"]
            col = {e: j for j, e in enumerate(self.names)}
            replay[d] = Prediction({e: float(self.scores[d, col[e]]) for e in dl["universe"]})
        opts = {"ledger": False, **options}
        return run_backtest(self.sheet, self.catalog, options=RunOptions(replay=replay, prepared=first.prepared,
                                                                         **opts))  # fmt: skip


def no_effect_world(
    n_entities: int = 30,
    years: float = 5,
    *,
    coverage: float = 0.8,
    churn: float = 0.10,
    rho_score: float = 0.95,
    cost_bp: float = 0.0,
    seed: int = 0,
    factor: bool = True,
    effect: float = 0.0,
    hypothesis: dict | None = None,
    portfolio: dict | None = None,
    benchmark: bool = False,
) -> NullWorld:
    """``benchmark`` adds an index ``BM`` (class ``idx``, level ``100 prod(1 + f + noise)``) for the alpha and
    active-return hypotheses (``hypothesis.benchmark`` ``{instrument: idx, entity: BM}``)."""
    rng = np.random.default_rng([seed, 20261222])
    end = CAL.sessions_in_range(START, date(START.year + int(years) + 2, 12, 31))[int(years * 252) - 1]
    hist = CAL.sessions_in_range(date(START.year - 1, 12, 1), date(START.year - 1, 12, 31))
    days = hist + CAL.sessions_in_range(START, end)
    n_swaps = round(churn * n_entities * years)
    n_total = n_entities + n_swaps
    names = [f"N{i:03d}" for i in range(n_total)]
    w = World(tuple(names), start=START, end=end)
    cost_bp = float(cost_bp)
    sheet = w.sheet(
        universe={"members": {"source": "mkt", "series_id": "members"}, "min_size": 1},
        signal={"model": {"name": "constant", "version": "1", "params": {}}},
        portfolio=portfolio or {"quantile": {"n": 5, "long": "top", "short": "bottom"}},
        cash={"financing_spread_bp": 0.0},
        kinds={
            "stock": {
                "kind": "price",
                "source": "mkt",
                "currency": "USD",
                "close": "close",
                "cost_bp": cost_bp,
            },
            **(
                {
                    "idx": {
                        "kind": "index",
                        "source": "mkt",
                        "currency": "USD",
                        "level": "level",
                        "entities": ["BM"],
                    }
                }
                if benchmark
                else {}
            ),
        },
        evaluation={"lookahead_check": "off"},
        hypothesis=hypothesis or {"quantity": "signal_link", "direction": "greater"},
        seed=int(seed),
    )
    decisions = decision_schedule(sheet)
    D = len(decisions)
    # membership: the first n_entities from before the start; each swap retires a random member
    active = list(range(n_entities))
    for i in active:
        w.member(names[i], hist[0], 1.0)
    swap_days = sorted(rng.choice(np.arange(len(hist) + 1, len(days)), size=n_swaps, replace=False).tolist())
    for k, si in enumerate(swap_days):
        out = active.pop(int(rng.integers(len(active))))
        new = n_entities + k
        w.member(names[out], days[si], 0.0)
        w.member(names[new], days[si], 1.0)
        active.append(new)
    # scores
    a = rng.standard_normal(n_total)
    u = np.empty((D, n_total))
    u[0] = rng.standard_normal(n_total) / np.sqrt(1.0 - rho_score**2)
    for d in range(1, D):
        u[d] = rho_score * u[d - 1] + rng.standard_normal(n_total)
    scores = a + u
    scores[rng.random((D, n_total)) > coverage] = np.nan
    # returns
    S = len(days)
    beta = rng.normal(1.0, BETA_SD, n_total) if factor else np.zeros(n_total)
    mu = rng.normal(0.0, MU_SD, n_total) if factor else np.zeros(n_total)
    f = rng.normal(F_MEAN / PERIOD, F_SD / np.sqrt(PERIOD), S) if factor else np.zeros(S)
    r = mu / PERIOD + np.outer(f, beta) + rng.normal(0.0, E_SD / np.sqrt(PERIOD), (S, n_total))
    if effect:
        sd_period = np.sqrt(E_SD**2 + (BETA_SD * F_SD) ** 2 + MU_SD**2) if factor else E_SD
        z = (scores - np.nanmean(scores)) / np.nanstd(scores)
        pos = {s: i for i, s in enumerate(days)}
        for k, dc in enumerate(decisions):
            lo = pos[dc.session] + 2  # after the fill session (the session after the decision)
            hi = pos[decisions[k + 1].session] + 2 if k + 1 < D else S
            if hi > lo:
                r[lo:hi] += np.nan_to_num(effect * sd_period * z[k]) / (hi - lo)
    prices = 100.0 * np.cumprod(1.0 + r, axis=0)
    for j, e in enumerate(names):
        for i, d in enumerate(days):
            w.price(e, d, prices[i, j])
    if benchmark:
        lv = 100.0 * np.cumprod(1.0 + f + rng.normal(0.0, 0.002, S))
        for i, d in enumerate(days):
            w.level("BM", d, lv[i])
    from quant_lab.sources.registry import Catalog

    return NullWorld(sheet, Catalog({"mkt": _FixedMem(w.rows, name="mkt")}), scores, names)


def per_date_shuffle_predictions(real, draw: int, seed: int) -> dict[int, Prediction]:
    """The v1 bug, a negative control: an independent permutation of the scored names' scores at every
    decision (no persistence)."""
    out = {}
    for d in sorted(real.predictions):
        p = real.predictions[d]
        fin = [e for e, v in p.scores.items() if np.isfinite(v)]
        perm = np.random.default_rng([seed, 99, draw, d]).permutation(len(fin))
        sc = dict(p.scores)
        for e, j in zip(fin, perm.tolist(), strict=True):
            sc[e] = p.scores[fin[j]]
        out[d] = Prediction(sc)
    return out


def one_entity_world(
    years: int = 5,
    *,
    rho_score: float = 0.5,
    seed: int = 0,
    lead_nan: int = 0,
    hypothesis: dict | None = None,
    portfolio: dict | None = None,
    cost_bp: float = 0.0,
    model: dict | None = None,
    schedule: dict | None = None,
    evaluation: dict | None = None,
    first_year: int = 2010,
) -> NullWorld:
    """One entity ``A``, monthly decisions (last session; ``schedule`` another), iid daily returns of sd 1 %, an
    AR(``rho_score``) score independent of them; the first ``lead_nan`` decisions have no score (a model's warm-up).
    ``model`` replaces the sheet's ``constant`` model (its look-back sets the time shift's gap; ``real()`` still
    replays the AR scores); ``evaluation`` is merged into the sheet's evaluation block. The period runs from the first
    session of ``first_year``; the prices start one month before it."""
    rng = np.random.default_rng([seed, 20261223])
    start = CAL.sessions_in_range(date(first_year, 1, 1), date(first_year, 1, 31))[0]
    end = date(first_year + years - 1, 12, 31)
    hist = CAL.sessions_in_range(date(first_year - 1, 12, 1), date(first_year - 1, 12, 31))
    days = hist + CAL.sessions_in_range(start, end)
    w = World(("A",), start=start, end=end)
    sheet = w.sheet(
        schedule=schedule or {"monthly": "last"},
        signal={"model": model or {"name": "constant", "version": "1", "params": {}}},
        portfolio=portfolio or {"score": {}},
        cash={"financing_spread_bp": 0.0},
        kinds={
            "stock": {
                "kind": "price",
                "source": "mkt",
                "currency": "USD",
                "close": "close",
                "cost_bp": float(cost_bp),
            }
        },
        evaluation={"lookahead_check": "off", **(evaluation or {})},
        hypothesis=hypothesis or {"quantity": "signal_link", "direction": "greater"},
        seed=int(seed),
    )
    D = len(decision_schedule(sheet))
    x = np.empty(D)
    x[0] = rng.standard_normal() / np.sqrt(1.0 - rho_score**2)
    for d in range(1, D):
        x[d] = rho_score * x[d - 1] + rng.standard_normal()
    x[:lead_nan] = np.nan
    prices = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, len(days)))
    for i, d in enumerate(days):
        w.price("A", d, prices[i])
    from quant_lab.sources.registry import Catalog

    return NullWorld(sheet, Catalog({"mkt": _FixedMem(w.rows, name="mkt")}), x[:, None], ["A"])
