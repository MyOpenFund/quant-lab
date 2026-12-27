"""The recap's row of positions against the real constructor, on random portfolio blocks, names and scores: what the
row states is the most a run can hold, on each side, in money and in names."""

from __future__ import annotations

import math
import random
import re
from datetime import UTC, datetime
from types import SimpleNamespace

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from quant_lab.backtest.models.base import Prediction
from quant_lab.backtest.portfolio import build_constructor
from quant_lab.backtest.sheet import SHEET_EXAMPLES, collect_sheet
from quant_lab.brief import positions, positions_words

NAMES = tuple("ABCDEFGH")
SCORE = {"score": "change(close, 20)"}
BUY, SELL = "close > average(close, 20)", "close < average(close, 20)"


class Market:
    """Returns of one volatility per name, so that inverse_vol has something to read."""

    def counted_returns(self, names, n):
        rows = [[(1 + i) * 0.01 * (-1) ** k for i, _ in enumerate(names)] for k in range(40)]
        return pd.DataFrame(rows, columns=list(names)), dict.fromkeys(names, 40)


def _rules():
    small = st.integers(0, 9)
    side = st.sampled_from(["top", "bottom", "none"])
    level = st.sampled_from([None, -0.5, 0.0, 0.3])
    return st.one_of(
        st.just({"slots": {}}),
        st.just({"rank": {}}),
        st.just({"score": {}}),
        st.builds(lambda k, s: {"top_k": {"k": k + 1, "short_k": s}}, small, small),
        st.builds(lambda n, a, b: {"quantile": {"n": n + 2, "long": a, "short": b}}, small, side, side),
        st.builds(lambda a, b: {"threshold": {"long_above": a, "short_below": b}}, level, level),
    )


BLOCKS = st.builds(
    lambda rule, extra: rule | {k: v for k, v in extra.items() if v is not None},
    _rules(),
    st.fixed_dictionaries(
        {
            "gross": st.sampled_from([None, 0.5, 1.0, 2.0]),
            "net": st.sampled_from([None, None, -0.4, 0.0, 0.3]),
            "max_weight": st.sampled_from([None, None, 0.1, 0.3]),
            "weighting": st.sampled_from([None, "equal", "score", "inverse_vol"]),
            "long_only": st.sampled_from([None, True, False]),
        }
    ),
)
SIGNALS = st.sampled_from(
    [SCORE, SCORE, {"long_when": BUY}, {"short_when": SELL}, {"long_when": BUY, "short_when": SELL}]
)


def _sheet(block, params, n):
    raw = {k: v for k, v in SHEET_EXAMPLES[0].items() if k != "cash"}
    raw |= {
        "portfolio": block,
        "universe": {"static": {"entities": list(NAMES[:n])}},
        "signal": {"model": {"name": "rule", "version": "1", "params": params}},
    }
    try:
        return collect_sheet(raw)[0]  # None when the sheet refuses it
    except ValidationError:
        return None


def _scores(rng, names, params):
    """Scores as the signal can give them: ties, missing names, and equal sizes included."""
    if "score" not in params:
        can = [0.0, *([1.0] if "long_when" in params else []), *([-1.0] if "short_when" in params else [])]
        one = rng.choice(can)  # often every name at once, the most a side can hold
        return {e: one if rng.random() < 0.8 else rng.choice(can) for e in names}
    draw = rng.choice([lambda: rng.uniform(-1, 1), lambda: rng.choice([-0.8, 0.8]), lambda: rng.uniform(0.4, 1),
                       lambda: rng.choice([0.9, 0.9, 0.95]), lambda: rng.uniform(-1, -0.6)])  # fmt: skip
    return {e: math.nan if rng.random() < 0.05 else draw() for e in names}


@settings(max_examples=250, deadline=None)
@given(block=BLOCKS, params=SIGNALS, n=st.integers(1, 8), seed=st.integers(0, 10**6))
def test_the_row_states_the_most_a_run_can_hold(block, params, n, seed):
    sheet = _sheet(block, params, n)
    if sheet is None:
        return
    said, words = positions(sheet), positions_words(sheet)
    rng = random.Random(seed)
    build = build_constructor(sheet.portfolio)
    long = short = 0.0
    n_long = n_short = 0
    for _ in range(150):
        names = NAMES[: rng.choice([n, n, n, rng.randint(1, n)])]
        ctx = SimpleNamespace(universe=names, at=datetime(2020, 1, 2, tzinfo=UTC), market=Market())
        scores = _scores(rng, names, params)
        if sheet.portfolio.rule in ("rank", "quantile", "top_k") and len(set(scores.values())) < len(scores):
            continue  # what is stated of a ranking is stated without ties
        w = build.construct(ctx, Prediction(scores)).weights.values()
        long, short = max(long, sum(x for x in w if x > 0)), max(short, -sum(x for x in w if x < 0))
        n_long, n_short = max(n_long, sum(x > 0 for x in w)), max(n_short, sum(x < 0 for x in w))
    assert long <= said.long + 1e-9 and short <= said.short + 1e-9
    assert n_long == said.long_names and n_short == said.short_names
    assert (long > 0, short > 0) == (said.long > 0, said.short > 0)
    slots_score = sheet.portfolio.rule == "slots" and "score" in params
    if not slots_score:  # there the size of the scores decides, and the row says "up to"
        assert long == pytest.approx(said.long) and short == pytest.approx(said.short)
    stated = [float(x) / 100 for x in re.findall(r"([\d.]+) % of the money", words)]
    both = max(said.long, said.short) if sheet.portfolio.rule == "slots" else None
    if both is not None:
        assert stated[:1] == ([] if not both else [pytest.approx(both)])
    else:
        held = [x for x in (said.long, said.short) if x > 0]
        assert stated[: len(held)] == pytest.approx(held)
    sold = "sells short" in words or "sold short" in words.replace("can be sold short", "")
    assert sold == (said.short > 0)
    assert ("equal parts" in words) <= (max(said.long_names, said.short_names) > 1)
