"""Portfolio construction: a prediction's scores become target weights.

Rules (on scores without NaN): ``quantile`` (the core's bucket ``floor(n (rank - 0.5) / m)`` on average
ranks; long the top / bottom bucket as declared), ``rank`` (weights proportional to demeaned average ranks;
the ranks themselves when long only), ``top_k`` / ``short_k`` (largest and smallest scores; names tied at the
boundary enter together or not at all), ``threshold`` (long above ``long_above``, short below
``short_below``) and ``score`` (raw scores split by sign, weights proportional to them). Inside a leg,
``weighting`` is ``equal``, ``score`` (proportional to the absolute score) or ``inverse_vol`` (1 / sigma of the
returns over ``vol_lookback`` sessions; a NaN sigma, or fewer than ``min_vol_returns`` returns, means no
position, and the target names the short histories in ``short_history``).

``slots`` has no legs: each name of the universe at the decision has the same slot, and gets its score, between -1
and 1 (``[slots_score]`` beyond), times ``gross / number of names``. A name without a score, or with a negative one
when long only, leaves its slot in cash, so one name at -1 is held at ``-gross``, where a rule with two legs would
hold it at ``-gross / 2``.

The long leg gets ``(gross + net) / 2`` and the short leg ``(gross - net) / 2``; ``net`` defaults to ``gross``
for a rule without a short leg and to 0 otherwise. An empty leg leaves its total in cash. ``max_weight`` caps
names and redistributes proportionally to the uncapped ones, iteratively; the remainder goes to cash.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from scipy.stats import rankdata

from quant_lab.errors import QuantLabError

__all__ = [
    "CAP_EPS",
    "WEIGHTS_TOL",
    "Constructor",
    "RuleConstructor",
    "Target",
    "build_constructor",
    "has_short_leg",
]

# a target's weights plus cash sum to 1 within this (the journal checks the same) [OURS]
WEIGHTS_TOL = 1e-12
# a name counts as over max_weight above cap + CAP_EPS, so the iteration stops on float noise [OURS]
CAP_EPS = 1e-15


@dataclass(frozen=True)
class Target:
    weights: dict[str, float] = field(default_factory=dict)
    cash: float = 1.0
    # names the rule chose that got no position for want of returns (inverse_vol); not part of the target's identity
    short_history: tuple[str, ...] = field(default=(), compare=False)

    def __post_init__(self) -> None:
        total = sum(self.weights.values()) + self.cash
        if not math.isfinite(total) or abs(total - 1.0) > WEIGHTS_TOL:
            raise QuantLabError("bad_target", f"weights and cash sum to {total!r}, not 1")
        if any(w == 0.0 for w in self.weights.values()):
            raise QuantLabError("bad_target", "a target lists only non-zero weights")

    @classmethod
    def all_cash(cls) -> Target:
        return cls({}, 1.0)


class Constructor(Protocol):
    def construct(self, ctx, prediction) -> Target: ...


def has_long_leg(spec) -> bool:
    """Whether the rule can hold a long position (``rank`` and ``score`` can)."""
    rule = spec.rule
    if rule == "quantile":
        return spec.quantile.long != "none"
    if rule == "top_k":
        return spec.top_k.k > 0
    if rule == "threshold":
        return spec.threshold.long_above is not None
    return True


def effective_net(spec) -> float:
    """The net exposure the constructor builds when both legs fill (``slots``: as many long as short, or every slot
    long when long only): the long leg ``(gross + net) / 2`` and the short
    leg ``(gross - net) / 2`` (``net`` defaulting to 0 with a short leg, else the gross), a leg the rule cannot hold
    leaving its share in cash (a short-only book reads ``-gross / 2`` by default)."""
    short = has_short_leg(spec)
    net = spec.net if spec.net is not None else (0.0 if short else spec.gross)
    long_ = (spec.gross + net) / 2.0 if has_long_leg(spec) else 0.0
    return float(long_ - ((spec.gross - net) / 2.0 if short else 0.0))


def has_short_leg(spec) -> bool:
    if spec.long_only:
        return False
    rule = spec.rule
    if rule == "quantile":
        return spec.quantile.short != "none"
    if rule == "top_k":
        return spec.top_k.short_k > 0
    if rule == "threshold":
        return spec.threshold.short_below is not None
    return True


def _cap(weights: dict[str, float], total: float, cap: float | None) -> dict[str, float]:
    """Scale a leg to ``total`` (absolute), capping names at ``cap`` and redistributing to the others."""
    if not weights or total <= 0:
        return {}
    w = {k: abs(v) for k, v in weights.items()}
    s = sum(w.values())
    w = {k: v / s * total for k, v in w.items()}
    if cap is None:
        return w
    fixed: dict[str, float] = {}
    free = dict(w)
    for _ in range(len(w) + 1):
        over = {k: v for k, v in free.items() if v > cap + CAP_EPS}
        if not over:
            break
        for k in over:
            fixed[k] = cap
            free.pop(k)
        left = total - sum(fixed.values())
        s = sum(free.values())
        free = {k: (v / s * left if s > 0 else 0.0) for k, v in free.items()}
    out = {**free, **fixed}
    return {k: min(v, cap) for k, v in out.items()}


class RuleConstructor:
    def __init__(self, spec) -> None:
        self.spec = spec
        self.short = has_short_leg(spec)
        self.net = spec.net if spec.net is not None else (0.0 if self.short else spec.gross)

    def _legs(self, names: list[str], scores: np.ndarray) -> tuple[dict[str, float], dict[str, float]]:
        sp, rule = self.spec, self.spec.rule
        m = len(names)
        if rule == "quantile":
            q = sp.quantile
            bucket = np.floor(q.n * (rankdata(scores, method="average") - 0.5) / m).astype(int)
            pick = {"top": q.n - 1, "bottom": 0}
            long = {
                n: 1.0 for n, b in zip(names, bucket, strict=True) if q.long != "none" and b == pick[q.long]
            }
            short = {
                n: 1.0 for n, b in zip(names, bucket, strict=True) if q.short != "none" and b == pick[q.short]
            }
            return long, (short if self.short else {})
        if rule == "rank":
            r = rankdata(scores, method="average")
            if not self.short:
                return dict(zip(names, r, strict=True)), {}
            d = r - r.mean()
            return ({n: v for n, v in zip(names, d, strict=True) if v > 0},
                    {n: -v for n, v in zip(names, d, strict=True) if v < 0})  # fmt: skip
        if rule == "top_k":
            k = sp.top_k

            def top(vals: np.ndarray, kk: int) -> set[int]:
                if kk <= 0:
                    return set()
                order = np.sort(vals)[::-1]
                if kk >= len(vals):
                    return set(range(len(vals)))
                cut = order[kk - 1]
                above = {i for i, v in enumerate(vals) if v > cut}
                tied = {i for i, v in enumerate(vals) if v == cut}
                return (
                    above | tied if len(above) + len(tied) <= kk else above
                )  # ties enter together or not at all

            lo = top(scores, k.k)
            sh = top(-scores, k.short_k) - lo if self.short else set()
            return {names[i]: 1.0 for i in lo}, {names[i]: 1.0 for i in sh}
        if rule == "threshold":
            t = sp.threshold
            long = {
                n: 1.0
                for n, v in zip(names, scores, strict=True)
                if t.long_above is not None and v > t.long_above
            }
            short = {
                n: 1.0
                for n, v in zip(names, scores, strict=True)
                if t.short_below is not None and v < t.short_below
            }
            return long, (short if self.short else {})
        long = {n: float(v) for n, v in zip(names, scores, strict=True) if v > 0}
        short = {n: float(-v) for n, v in zip(names, scores, strict=True) if v < 0} if self.short else {}
        return long, short

    def _weigh(
        self, leg: dict[str, float], score_of: dict[str, float], ctx, short_history: list[str]
    ) -> dict[str, float]:
        sp = self.spec
        if not leg:
            return {}
        if sp.rule in ("rank", "score"):
            return leg
        if sp.weighting == "equal":
            return dict.fromkeys(leg, 1.0)
        if sp.weighting == "score":
            return {k: abs(score_of[k]) for k in leg}
        rets, counts = ctx.market.counted_returns(list(leg), sp.vol_lookback)
        out = {}
        for k in leg:
            if counts.get(k, 0) < sp.min_vol_returns:
                short_history.append(k)
                continue
            sd = float(rets[k].std(ddof=1)) if k in rets.columns else math.nan
            if math.isfinite(sd) and sd > 0:
                out[k] = 1.0 / sd
        return out

    def _slots(self, scores: dict[str, float], ctx) -> Target:
        beyond = sorted(e for e, v in scores.items() if abs(v) > 1.0)
        if beyond:
            raise QuantLabError(
                "slots_score",
                f"portfolio.slots holds a name at its score times its slot, so scores lie between -1 and 1; got "
                f"{scores[beyond[0]]:g} for {beyond[0]!r} at the decision of {ctx.at.date().isoformat()} ({len(beyond)} name(s)): use rank, top_k or score for them",
            )
        size = self.spec.gross / len(ctx.universe)
        weights = {e: v * size for e, v in scores.items() if v > 0 or (v < 0 and self.short)}
        return Target(weights, 1.0 - sum(weights.values()))

    def construct(self, ctx, prediction) -> Target:
        items = [
            (e, float(v)) for e, v in prediction.scores.items() if v is not None and math.isfinite(float(v))
        ]
        if not items:
            return Target.all_cash()
        if self.spec.rule == "slots":
            return self._slots(dict(items), ctx)
        names = [e for e, _ in items]
        scores = np.array([v for _, v in items])
        score_of = dict(items)
        long, short = self._legs(names, scores)
        sp = self.spec
        few: list[str] = []
        lw = _cap(self._weigh(long, score_of, ctx, few), (sp.gross + self.net) / 2.0, sp.max_weight)
        sw = _cap(self._weigh(short, score_of, ctx, few), (sp.gross - self.net) / 2.0, sp.max_weight)
        weights = {k: v for k, v in lw.items() if v}
        for k, v in sw.items():
            if v:
                weights[k] = weights.get(k, 0.0) - v
        weights = {k: v for k, v in weights.items() if v}
        return Target(weights, 1.0 - sum(weights.values()), tuple(sorted(few)))


def build_constructor(spec) -> Constructor:
    return RuleConstructor(spec)
