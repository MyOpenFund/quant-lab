"""Calibration of the permutation and random-text nulls under true null hypotheses (fixed seeds).

A test is calibrated when, with no effect at all, it rejects at its nominal level (5 % one-sided here).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from quant_lab.stats import freedman_lane, naive_permutation, random_text_null

pytestmark = pytest.mark.slow

ALPHA = 0.05


# ---------------------------------------------------------------- permutation with a collinear nuisance


@dataclass(frozen=True)
class Panel:
    periods: int = 10
    entities: int = 20
    rho: float = 0.9  # correlation between the tested regressor and the nuisance
    seed: int = 20261220


def collinear_null_panel() -> Panel:
    return Panel()


def _panel_draw(panel: Panel, rng: np.random.Generator):
    n = panel.periods * panel.entities
    groups = np.repeat(np.arange(panel.periods), panel.entities)
    z = rng.normal(size=n) + rng.normal(size=panel.periods)[groups]
    x = panel.rho * z + np.sqrt(1 - panel.rho**2) * rng.normal(size=n) * z.std()
    scale = rng.uniform(0.5, 2.0, size=panel.periods)[groups]  # error variance differs by period
    y = 2.0 * z + scale * rng.normal(size=n)  # no effect of x
    X = np.column_stack([np.ones(n), x, z])
    return y, X, groups


def rejection_rates(panel: Panel, n_rep: int) -> dict[str, float]:
    hits = {"naive": 0, "freedman_lane": 0}
    for child in np.random.SeedSequence(panel.seed).spawn(n_rep):
        data_rng, perm_rng = (np.random.default_rng(s) for s in child.spawn(2))
        y, X, groups = _panel_draw(panel, data_rng)
        fl = freedman_lane(y, X, 1, groups, n=500, rng=perm_rng)
        nv = naive_permutation(y, X, 1, groups, n=500, rng=perm_rng)
        hits["freedman_lane"] += fl.p_one_sided < ALPHA
        hits["naive"] += nv.p_one_sided < ALPHA
    return {k: v / n_rep for k, v in hits.items()}


def test_naive_permutation_fails_and_freedman_lane_holds_with_collinear_nuisance():
    # Permuting the tested regressor ignores its correlation with the nuisance (naive, oversized);
    # permuting residuals of the reduced model keeps it (Freedman-Lane, at nominal size).
    rates = rejection_rates(collinear_null_panel(), n_rep=200)
    assert rates["naive"] > 0.10 and 0.02 <= rates["freedman_lane"] <= 0.09


# ---------------------------------------------------------------- random-text null on pure noise


@dataclass(frozen=True)
class NoiseStudy:
    docs: int = 30
    chunks: int = 4
    dim: int = 16
    anisotropy: float = 1.5  # real vectors share a common direction, unlike the null's
    seed: int = 7


def noise_study() -> NoiseStudy:
    return NoiseStudy()


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def _pipeline(study: NoiseStudy, target: np.ndarray):
    ids = [f"d{d}c{c}" for d in range(study.docs) for c in range(study.chunks)]
    iu = np.triu_indices(study.chunks, 1)

    def pipeline(vectors, tokens, rng) -> float:
        v = vectors(ids).reshape(study.docs, study.chunks, study.dim)
        sims = np.einsum("dik,djk->dij", v, v)[:, iu[0], iu[1]]
        dispersion = 1.0 - sims.mean(axis=1)
        return _spearman(dispersion, target)

    return ids, pipeline


def null_rejection_rate(study: NoiseStudy, n_rep: int, n_draws: int) -> float:
    hits = 0
    for r, child in enumerate(np.random.SeedSequence(study.seed).spawn(n_rep)):
        rng = np.random.default_rng(child)
        target = rng.normal(size=study.docs)  # unrelated to the text
        ids, pipeline = _pipeline(study, target)
        raw = rng.normal(size=(len(ids), study.dim))
        raw[:, 0] += study.anisotropy
        real = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        rows = {cid: i for i, cid in enumerate(ids)}

        def real_lookup(chunk_ids, real=real, rows=rows):
            return real[[rows[c] for c in chunk_ids]]

        observed = pipeline(real_lookup, str.split, rng)
        null = random_text_null(pipeline, n_draws=n_draws, seed=study.seed * 1000 + r, reference=real_lookup)
        hits += null.p_one_sided(observed, "positive") < ALPHA
    return hits / n_rep


def test_random_text_null_calibrated_on_pure_noise():
    assert 0.02 <= null_rejection_rate(noise_study(), n_rep=100, n_draws=200) <= 0.09
