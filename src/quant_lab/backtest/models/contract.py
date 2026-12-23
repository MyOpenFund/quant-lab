"""The public model contract suite: run it on your own model.

``check_model(name, version, params, catalog, book, *, instants, universe, rng, inputs=None)``:

- at each instant, ``predict`` is truncation invariant: the whole prediction (scores, expected returns,
  uncertainties, meta; NaN equals NaN) is the same on the catalog, the catalog truncated at the instant and
  the catalog with adversarial future rows, each run on a freshly built model with fresh ``InputServices``
  (``inputs`` is an ``InputServices``, copied for each run, or a factory called for each run: pass a
  factory when the services hold a cache; a ``MeasureCache`` is never carried into a run: each gets none), and
  it is a valid prediction for the universe;
- a model whose params have an ``evaluate_at`` field (``measure_score``) predicts the same at each instant with
  ``evaluate_at: document`` and ``evaluate_at: decision``: the measure is computed at the document's clock or at
  the decision, and a measure that reads past its document's clock tells them apart; the ex-post disclosures
  and the refusals (with and without ``strict_encoder``) must be the same too;
- the model predicts, validly, at each instant on the same catalog with random prices (the rows, dates and
  clocks of every price, level and return series of the book kept, the values drawn at random);
- refused: no instant (``[bad_contract_check]``) and a prediction with no finite score at every instant
  (``[vacuous_prediction]``: such a check proves nothing; choose instants with enough history).
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from quant_lab.backtest.cache import MeasureCache
from quant_lab.backtest.models.base import InputServices, build_model, make_context, validate_prediction
from quant_lab.data.series import SeriesFrame
from quant_lab.errors import QuantLabError
from quant_lab.pit.invariance import assert_truncation_invariant, results_equal
from quant_lab.pit.view import PointInTimeView
from quant_lab.sources.base import source_inputs
from quant_lab.sources.registry import Catalog

__all__ = ["check_model"]


class _RandomPrices:
    """A market source whose value series of the book carry random values (same rows and clocks)."""

    def __init__(self, inner, kinds: dict[str, str], seed: int) -> None:
        self._inner, self._kinds, self._seed = inner, kinds, seed
        self.name, self.licence = inner.name, inner.licence
        self._memo: dict[str, SeriesFrame] = {}

    def series_ids(self):
        return self._inner.series_ids()

    def table_roles(self):
        return self._inner.table_roles()

    def system_knowledge_reasons(self):
        return self._inner.system_knowledge_reasons()

    def fingerprint(self):
        return self._inner.fingerprint()

    def disk_fingerprint(self):
        return source_inputs(self._inner, "disk")

    def read_fingerprint(self):
        return source_inputs(self._inner, "read")

    def series(self, series_id: str) -> SeriesFrame:
        frame = self._inner.series(series_id)
        kind = self._kinds.get(series_id)
        if kind is None:
            return frame
        if series_id not in self._memo:  # the same object each time, so a view keeps its series index
            df = frame.df
            g = np.random.default_rng([self._seed, zlib.crc32(series_id.encode())])
            if kind == "return":
                df["value"] = g.normal(0.0, 0.02, len(df))
            else:
                df["value"] = 100.0 * np.exp(g.normal(0.0, 0.3, len(df)))
            self._memo[series_id] = SeriesFrame.from_frame(df, meta=frame.meta)
        return self._memo[series_id]


def _random_catalog(catalog: Catalog, book, seed: int) -> Catalog:
    kinds: dict[str, dict[str, str]] = {}
    for spec in book.classes.values():
        sid = spec.close if spec.kind == "price" else spec.level if spec.kind == "index" else spec.returns
        kinds.setdefault(spec.source, {})[sid] = spec.kind
    return Catalog(
        {
            n: _RandomPrices(catalog.get(n), kinds[n], seed) if n in kinds else catalog.get(n)
            for n in catalog.names()
        }
    )


def check_model(
    name,
    version,
    params,
    catalog,
    book,
    *,
    instants,
    universe,
    rng,
    inputs: InputServices | Callable[[], InputServices] | None = None,
) -> None:
    instants = list(instants)
    if not instants:
        raise QuantLabError("bad_contract_check", "no instants: give at least one decision instant")
    universe = tuple(universe)
    first = build_model(name, version, params)  # unknown model, version or params are refused up front

    def fresh_inputs() -> InputServices:
        if inputs is None:
            return InputServices()
        made = replace(inputs) if isinstance(inputs, InputServices) else inputs()
        # a measure cache holds one catalog's values: carried into a truncated or injected run it would
        # serve them there and hide a read past the instant
        return replace(made, cache=None) if isinstance(made.cache, MeasureCache) else made

    def predict(view, p=params):
        m = build_model(name, version, p)
        ctx = make_context(view, view.as_of, universe, book, np.random.default_rng(0), fresh_inputs())
        p = validate_prediction(m.predict(ctx), universe)
        return {
            "scores": dict(p.scores),
            "expected_return": None if p.expected_return is None else dict(p.expected_return),
            "uncertainty": None if p.uncertainty is None else dict(p.uncertainty),
            "meta": dict(p.meta),
        }

    finite = False
    for t in instants:
        assert_truncation_invariant(predict, catalog, t, rng=rng)
        scores = predict(PointInTimeView(catalog, t))["scores"]
        finite = finite or bool(np.isfinite(np.fromiter(scores.values(), float, len(scores))).any())
    if not finite:
        raise QuantLabError(
            "vacuous_prediction",
            f"model {name!r} has no finite score at any of the {len(instants)} instant(s): the check would "
            "prove nothing; choose instants with enough history for its look-back",
        )
    if "evaluate_at" in first.info.params.model_fields:
        clocks = {c: {**dict(params or {}), "evaluate_at": c} for c in ("document", "decision")}

        def outcome(t, p, strict):
            view = PointInTimeView(catalog, t, strict_encoder=strict)
            try:
                return ("ok", predict(view, p), view.ex_post_metadata)
            except Exception as e:  # noqa: BLE001 - a refusal is part of the outcome compared across clocks
                return ("error", type(e).__name__, getattr(e, "code", None))

        for t in instants:
            for strict in (False, True):
                got = {c: outcome(t, p, strict) for c, p in clocks.items()}
                if not results_equal(got["document"], got["decision"]):
                    raise AssertionError(
                        f"evaluate_at is not equivalent at {t.isoformat()} (strict_encoder={strict}): document "
                        f"{got['document']!r:.200}, decision {got['decision']!r:.200}"
                    )
    random = _random_catalog(catalog, book, int(rng.integers(2**63 - 1)))
    for t in instants:
        predict(PointInTimeView(random, t))
