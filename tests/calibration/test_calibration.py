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
    rates = rejection_rates(collinear_null_panel(), n_rep=2000)
    assert rates["naive"] > 0.10 and 0.035 <= rates["freedman_lane"] <= 0.065


# ---------------------------------------------------------------- random-text null on pure noise
#
# Two studies on the same layout (documents of a few chunks, a target unrelated to the text):
# - "rank": Spearman correlation of per-document dispersion with the target. It is distribution-free, so it
#   checks the null machinery (draw seeds, lookups, p) but not the law of the random vectors;
# - "max_cosine": the largest within-document mean cosine. It depends on the law of the vectors, so it is
#   calibrated only if the null's vectors have the law of the real ones: here the real text is noise made
#   of isotropic unit vectors drawn with numpy, and a wrong generator (e.g. anisotropic or confined to a
#   subspace) gives a rate far from 5 %.


@dataclass(frozen=True)
class NoiseStudy:
    statistic: str = "rank"  # "rank" | "max_cosine"
    docs: int = 30
    chunks: int = 4
    dim: int = 16
    seed: int = 7


def noise_study(statistic: str = "rank") -> NoiseStudy:
    return NoiseStudy(statistic=statistic)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def _pipeline(study: NoiseStudy, target: np.ndarray):
    ids = [f"d{d}c{c}" for d in range(study.docs) for c in range(study.chunks)]
    iu = np.triu_indices(study.chunks, 1)

    def pipeline(vectors, tokens, rng) -> float:
        v = vectors(ids).reshape(study.docs, study.chunks, study.dim)
        mean_cos = np.einsum("dik,djk->dij", v, v)[:, iu[0], iu[1]].mean(axis=1)
        if study.statistic == "max_cosine":
            return float(mean_cos.max())
        return _spearman(1.0 - mean_cos, target)

    return ids, pipeline


def null_rejection_rate(study: NoiseStudy, n_rep: int, n_draws: int) -> float:
    hits = 0
    for r, child in enumerate(np.random.SeedSequence(study.seed).spawn(n_rep)):
        rng = np.random.default_rng(child)
        target = rng.normal(size=study.docs)  # unrelated to the text
        ids, pipeline = _pipeline(study, target)
        raw = rng.normal(size=(len(ids), study.dim))
        real = raw / np.linalg.norm(raw, axis=1, keepdims=True)  # the real text is isotropic noise
        rows = {cid: i for i, cid in enumerate(ids)}

        def real_lookup(chunk_ids, real=real, rows=rows):
            return real[[rows[c] for c in chunk_ids]]

        observed = pipeline(real_lookup, str.split, rng)
        null = random_text_null(
            pipeline, n_draws=n_draws, seed=study.seed * 10_000 + r, reference=real_lookup
        )
        hits += null.p_one_sided(observed, "positive") < ALPHA
    return hits / n_rep


def test_random_text_null_calibrated_on_pure_noise():
    assert 0.035 <= null_rejection_rate(noise_study("rank"), n_rep=1000, n_draws=200) <= 0.065


def test_random_text_null_calibrated_on_a_statistic_that_depends_on_the_vector_law():
    assert 0.035 <= null_rejection_rate(noise_study("max_cosine"), n_rep=1000, n_draws=200) <= 0.065
