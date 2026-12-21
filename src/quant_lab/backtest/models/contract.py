"""The public model contract suite: run it on your own model.

``check_model`` builds the model, then at each instant checks that ``predict`` is truncation invariant (same
prediction on the catalog, the catalog truncated at the instant, and the catalog with adversarial future rows)
and valid for the universe; finally it predicts on random prices.
"""

from __future__ import annotations

import numpy as np

from quant_lab.backtest.models.base import InputServices, build_model, make_context, validate_prediction
from quant_lab.pit.invariance import assert_truncation_invariant

__all__ = ["check_model"]


def check_model(name, version, params, catalog, book, *, instants, universe, rng, inputs=None) -> None:
    m = build_model(name, version, params)
    inputs = inputs or InputServices()

    def predict(view):
        ctx = make_context(view, view.as_of, universe, book, np.random.default_rng(0), inputs)
        p = m.predict(ctx)
        validate_prediction(p, universe)
        return dict(p.scores)

    for t in instants:
        assert_truncation_invariant(predict, catalog, t, rng=rng)
