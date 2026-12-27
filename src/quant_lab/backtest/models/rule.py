"""The ``rule`` model, version "1": a signal written as formulas (``quant_lab.backtest.rules``), no training.

**Two forms, exactly one.** *Position*: ``long_when`` and ``short_when`` (at least one), conditions; the score is
+1, -1 or 0. *Ranking*: ``score``, a number per name, for ``rank``, ``quantile`` and ``top_k``. ``define`` names
formulas the others use. The validated params hold the canonical texts with the names written out and ``define``
empty, so another spelling or other names are the same params, hence the same sheet and variant hashes.

**What a day says**, the first line that applies:

- both sides true: flat;
- ``long_when`` true: long; ``short_when`` true: short;
- ``exit_when`` true: flat;
- otherwise nothing, whether the conditions are false or cannot be computed (NaN).

``hold: none`` reads the decision's day alone: nothing is 0, and NaN when a condition could not be computed.
``hold: until_opposite`` keeps a position: a model has no memory between decisions, so the days are replayed at
each decision, one by one whatever the schedule, from flat ``hold_max`` sessions ago. A day that says nothing
changes nothing, so the position is the last day's that said something, and a signal older than ``hold_max``
sessions has expired. The score is NaN when no day of the replay could be computed.

``meta`` lists, for the decision's own day, the names with both sides true (``both_sides``) and the names with a
condition or a score that could not be computed (``unknown``: a price missing or not known yet, or too little
history); the engine counts them in ``rule_both_sides`` and ``rule_unknown``.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from quant_lab.backtest.models.base import ModelInfo, Prediction, model
from quant_lab.backtest.models.builtin import _P, _Base, _card
from quant_lab.backtest.rules import (
    MAX_WINDOW,
    RuleError,
    canonical,
    evaluate,
    lookback,
    parse_rule,
    read_definitions,
    reads_price,
    unit,
)

__all__ = ["Rule", "RuleParams"]

_CONDITIONS = ("long_when", "short_when", "exit_when")
_HOLD_MAX = 126


class RuleParams(_P):
    define: dict[str, str] = Field(default_factory=dict)
    long_when: str | None = None
    short_when: str | None = None
    exit_when: str | None = None
    score: str | None = None
    hold: Literal["none", "until_opposite"] = "none"
    hold_max: int = Field(default=_HOLD_MAX, ge=1, le=MAX_WINDOW)

    @model_validator(mode="after")
    def _check(self):
        position = self.long_when is not None or self.short_when is not None
        if position == (self.score is not None):
            raise ValueError("write either long_when, short_when or both, or score alone")
        if self.score is not None and (self.exit_when is not None or self.hold != "none"):
            raise ValueError("exit_when and hold go with long_when and short_when, not with score")
        if self.hold != "until_opposite":
            if self.exit_when is not None:
                raise ValueError(
                    "exit_when needs hold: until_opposite; without it a position ends with its condition"
                )
            if self.hold_max != _HOLD_MAX:
                raise ValueError("hold_max is read only with hold: until_opposite")
        names = read_definitions(self.define)
        written = {}
        for field in (*_CONDITIONS, "score"):
            text = getattr(self, field)
            if text is None:
                continue
            try:
                node = parse_rule(text, names)
            except RuleError as e:
                raise ValueError(f"{field}: {e}") from None
            kind = unit(node)
            if field == "score" and kind != "number":
                fix = "a level is not comparable between names; divide it, as in close / average(close, 200)"
                raise ValueError(f"{field}: [bad_rule] a score is a number, not a {kind}"
                                 + (f": {fix}" if kind == "level" else ": use long_when for a condition"))  # fmt: skip
            if field != "score" and kind != "condition":
                raise ValueError(f"{field}: [bad_rule] this is a {kind}; a condition is needed, such as "
                                 "close > average(close, 20)")  # fmt: skip
            if not reads_price(node):
                raise ValueError(f"{field}: [bad_rule] this reads no price: it says the same every day")
            written[field] = canonical(node)
        # the model is frozen for its users; its own validation writes the one form back
        for field, value in {**written, "define": {}}.items():
            object.__setattr__(self, field, value)
        return self


@model
class Rule(_Base):
    info = ModelInfo("rule", "1", RuleParams, 1, 0, ("prices",), _card("rule"))

    def __init__(self, params) -> None:
        super().__init__(params)
        texts = {f: getattr(params, f) for f in (*_CONDITIONS, "score")}
        self._nodes = {f: parse_rule(t) for f, t in texts.items() if t is not None}
        # the days replayed: a signal exactly hold_max sessions old still holds, and today is one more
        self._days = params.hold_max + 1 if params.hold == "until_opposite" else 1
        longest = max(lookback(node) for node in self._nodes.values())
        self.info = replace(type(self).info, lookback=longest + self._days - 1)

    def predict(self, ctx) -> Prediction:
        names = list(ctx.universe)
        level, printed = ctx.market.total_return_printed(names, self.info.lookback)
        if not len(level):
            return self._prediction(names, np.full(len(names), math.nan), np.zeros(len(names)), None)
        values = level.to_numpy(dtype=float)
        days = {f: evaluate(node, values, printed)[-self._days :] for f, node in self._nodes.items()}
        if "score" in days:
            today = days["score"][-1]
            return self._prediction(names, today, np.zeros(len(names)), np.isnan(today))
        long, short, leave = (days.get(f, np.zeros((1, len(names)))) == 1.0 for f in _CONDITIONS)
        blind = np.logical_or.reduce(
            [np.isnan(v) for v in days.values()]
        )  # a condition that cannot be computed
        said = np.where(long & short, 0.0, np.where(long, 1.0, np.where(short, -1.0, 0.0)))
        speaks = long | short | leave
        last = len(speaks) - 1 - np.argmax(speaks[::-1], axis=0)  # the last day that said something
        state = np.where(speaks.any(axis=0), said[last, np.arange(len(names))], 0.0)
        known = (speaks | ~blind).any(axis=0)
        return self._prediction(names, np.where(known, state, np.nan), (long & short)[-1], blind[-1])

    def _prediction(self, names, scores, both, blind) -> Prediction:
        """``blind`` None: nothing could be computed for any name."""
        meta = {
            "both_sides": [e for e, b in zip(names, both, strict=True) if b],
            "unknown": names if blind is None else [e for e, b in zip(names, blind, strict=True) if b],
        }
        return Prediction(dict(zip(names, scores.tolist(), strict=True)), meta=meta)
