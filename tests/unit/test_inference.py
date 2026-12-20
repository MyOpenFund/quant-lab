"""Inference: date-shift placebo, Freedman-Lane permutation, random-text null, decision rule."""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest

from quant_lab.errors import QuantLabError, QuantLabWarning
from quant_lab.stats import (
    DecisionRule,
    NullResult,
    TestOutcome,
    decide,
    exclusion_mask,
    freedman_lane,
    naive_permutation,
    random_text_lookups,
    random_text_null,
    shift_placebo,
)

VOCAB = ("alpha", "beta", "gamma", "delta", "alpha")


def PIPE(vectors, tokens, rng):
    """A pipeline that reads only the token lookup and the draw's rng."""
    return float(rng.normal()) + 0.01 * len(tokens("alpha beta gamma delta", "c0"))


def VEC_PIPE(vectors, tokens, rng):
    """A pipeline that reads vectors: mean cosine of chunk pairs."""
    v = vectors([f"c{i}" for i in range(6)])
    s = v @ v.T
    return float(s[np.triu_indices(6, 1)].mean())


# ---------------------------------------------------------------- brief tests


def test_null_checkpoint_resumes(tmp_path):
    a = random_text_null(PIPE, vocabulary=VOCAB, n_draws=20, seed=1, checkpoint=tmp_path / "n.jsonl")
    b = random_text_null(PIPE, vocabulary=VOCAB, n_draws=40, seed=1, checkpoint=tmp_path / "n.jsonl")
    assert b.values[:20].tolist() == a.values.tolist()


def test_decision_requires_both_p_and_bh():
    v = decide(
        [TestOutcome("H1", 0.2, 0.01, 0.30), TestOutcome("H2", 0.2, 0.01, 0.01)], DecisionRule("positive")
    )
    assert [x.supported for x in v] == [False, True]


def test_placebo_excludes_shifted_days_near_events():
    assert exclusion_mask(np.array([100]), 30, {131}, within=1).tolist() == [True]


# ---------------------------------------------------------------- placebo


def test_placebo_p_counts_shifts_at_least_as_extreme_by_absolute_value():
    stats = {0: 2.0, 6: -3.0, -6: 1.0, 7: 2.0, -7: float("nan"), 8: 0.5}
    res = shift_placebo(lambda s: stats[s], shifts=[-7, -6, 6, 7, 8], min_abs=6)
    assert res.observed == 2.0
    assert res.n_nan == 1 and res.n_used == 4
    assert sorted(res.null.tolist()) == [-3.0, 0.5, 1.0, 2.0]
    # |-3| and |2| are at least as extreme as 2: (1 + 2) / (1 + 4)
    assert res.p_two_sided == pytest.approx(3 / 5)
    assert res.mc_se == pytest.approx(math.sqrt(0.6 * 0.4 / 4))
    json.dumps(res.to_dict(), allow_nan=False)


def test_placebo_default_shifts_skip_inner_band_and_zero():
    seen = []

    def stat(s):
        seen.append(s)
        return float(s)

    res = shift_placebo(stat)
    assert seen[0] == 0 and sorted(seen[1:]) == [s for s in range(-60, 61) if abs(s) >= 6]
    assert res.n_used == 110


def test_placebo_nan_observed_or_no_shift_gives_nan_with_reason():
    r = shift_placebo(lambda s: float("nan") if s == 0 else 1.0, shifts=[6, 7])
    assert math.isnan(r.p_two_sided) and r.reason == "observed_nan"
    r = shift_placebo(lambda s: 1.0 if s == 0 else float("nan"), shifts=[6, 7])
    assert math.isnan(r.p_two_sided) and r.reason == "no_placebo" and r.n_nan == 2


def test_placebo_refuses_bad_parameters():
    with pytest.raises(QuantLabError, match=r"^\[invalid_parameter\]"):
        shift_placebo(lambda s: 0.0, min_abs=0)
    with pytest.raises(QuantLabError, match=r"^\[invalid_parameter\]"):
        shift_placebo(lambda s: 0.0, shifts=[6, 6])
    with pytest.raises(QuantLabError, match=r"^\[bad_placebo_value\]"):
        shift_placebo(lambda s: "x", shifts=[6])


def test_exclusion_mask_window_and_far_events():
    rows = np.array([100, 100, 200, 10])
    assert exclusion_mask(rows, 30, {129}, within=1).tolist() == [True, True, False, False]
    assert exclusion_mask(rows, 30, {128}, within=1).tolist() == [False, False, False, False]
    assert exclusion_mask(rows, -10, {0, 190}, within=0).tolist() == [False, False, True, True]
    assert exclusion_mask(np.array([], dtype=int), 6, {1}).tolist() == []
    assert exclusion_mask(rows, 6, set()).tolist() == [False] * 4
    with pytest.raises(QuantLabError, match=r"^\[invalid_parameter\]"):
        exclusion_mask(rows, 6, {1}, within=-1)
    with pytest.raises(QuantLabError, match=r"^\[invalid_input\]"):
        exclusion_mask(np.array([1.5]), 6, {1})


# ---------------------------------------------------------------- Freedman-Lane


def _design(rng, n=120, rho=0.8):
    z = rng.normal(size=n)
    x = rho * z + math.sqrt(1 - rho**2) * rng.normal(size=n)
    return x, z


def test_freedman_lane_detects_a_real_effect_and_is_reproducible():
    rng = np.random.default_rng(0)
    x, z = _design(rng)
    y = 1.0 * x + z + rng.normal(size=x.size)
    X = np.column_stack([np.ones_like(x), x, z])
    a = freedman_lane(y, X, 1, None, n=200, rng=np.random.default_rng(5))
    b = freedman_lane(y, X, 1, None, n=200, rng=np.random.default_rng(5))
    assert a.p_one_sided == pytest.approx(1 / 201)
    assert a.null.tolist() == b.null.tolist() and a.n_draws == 200
    neg = freedman_lane(y, X, 1, None, n=200, rng=np.random.default_rng(5), direction="negative")
    assert neg.p_one_sided == pytest.approx(1.0)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    assert a.observed == pytest.approx(beta[1])
    json.dumps(a.to_dict(), allow_nan=False)


def test_freedman_lane_adds_an_intercept_only_when_missing():
    rng = np.random.default_rng(1)
    x, z = _design(rng)
    y = 3.0 + z + rng.normal(size=x.size)
    with_c = freedman_lane(y, np.column_stack([np.ones_like(x), x, z]), 1, None, n=50, rng=1)
    without = freedman_lane(y, np.column_stack([x, z]), 0, None, n=50, rng=1)
    assert not with_c.intercept_added and without.intercept_added
    assert without.observed == pytest.approx(with_c.observed)


def test_freedman_lane_permutes_only_within_groups():
    # one group per row: nothing can move, every draw equals the observed coefficient
    rng = np.random.default_rng(2)
    x, z = _design(rng, n=30)
    y = z + rng.normal(size=30)
    with pytest.warns(QuantLabWarning, match=r"^\[col_constant_within_groups\]"):
        res = freedman_lane(y, np.column_stack([x, z]), 0, np.arange(30), n=20, rng=3)
    assert np.allclose(res.null, 0.0, atol=1e-12) or np.allclose(res.null, res.null[0])
    assert res.p_one_sided == pytest.approx(1.0)


def test_freedman_lane_drops_nan_rows_and_refuses_bad_designs():
    rng = np.random.default_rng(4)
    x, z = _design(rng, n=40)
    y = z + rng.normal(size=40)
    y[3] = np.nan
    res = freedman_lane(y, np.column_stack([x, z]), 0, None, n=10, rng=0)
    assert res.dropped == 1 and res.n_obs == 39 and res.n_draws == 10
    with pytest.raises(QuantLabError, match=r"^\[singular_design\]"):
        freedman_lane(y, np.column_stack([x, z, 2 * z]), 0, None, n=10, rng=0)
    with pytest.raises(QuantLabError, match=r"^\[singular_design\]"):
        freedman_lane(y, np.column_stack([x, z, x + z]), 0, None, n=10, rng=0)
    with pytest.raises(QuantLabError, match=r"^\[length_mismatch\]"):
        freedman_lane(y[:-1], np.column_stack([x, z]), 0, None, n=10, rng=0)
    with pytest.raises(QuantLabError, match=r"^\[invalid_parameter\]"):
        freedman_lane(y, np.column_stack([x, z]), 5, None, n=10, rng=0)
    with pytest.raises(QuantLabError, match=r"^\[invalid_parameter\]"):
        freedman_lane(y, np.column_stack([x, z]), 0, None, n=10, rng=0, direction="up")
    with pytest.raises(QuantLabError, match=r"^\[invalid_parameter\]"):
        freedman_lane(y, np.column_stack([x, z]), 0, None, n=10, rng=None)


def test_naive_permutation_runs_and_reports_its_kind():
    rng = np.random.default_rng(6)
    x, z = _design(rng)
    y = z + rng.normal(size=x.size)
    res = naive_permutation(y, np.column_stack([x, z]), 0, None, n=50, rng=1)
    assert res.method == "naive" and res.null.shape == (50,)
    assert freedman_lane(y, np.column_stack([x, z]), 0, None, n=50, rng=1).method == "freedman_lane"


# ---------------------------------------------------------------- random-text null


def test_draw_seeds_come_from_spawned_children_whatever_n_draws():
    def pipe(vectors, tokens, rng):
        return float(rng.random())

    a = random_text_null(pipe, n_draws=5, seed=7)
    b = random_text_null(pipe, n_draws=9, seed=7)
    assert b.values[:5].tolist() == a.values.tolist()
    children = np.random.SeedSequence(7).spawn(5)
    assert a.values.tolist() == [float(np.random.default_rng(c).random()) for c in children]


def test_random_vectors_are_unit_stable_within_a_draw_and_order_free():
    seen = {}

    def pipe(vectors, tokens, rng):
        a = vectors(["x", "y", "z"])
        b = vectors(["z", "x"])
        assert a.shape == (3, 8)
        assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
        assert a[2].tolist() == b[0].tolist() and a[0].tolist() == b[1].tolist()
        seen.setdefault("x", []).append(a[0].tolist())
        return float(a[0] @ a[1])

    res = random_text_null(pipe, n_draws=6, seed=3, dim=8)
    assert len({tuple(v) for v in seen["x"]}) == 6  # a new vector in every draw
    assert res.n_nan == 0


def test_vector_dimension_from_a_reference_lookup():
    def ref(ids):
        return np.ones((len(ids), 5))

    def pipe(vectors, tokens, rng):
        return float(vectors(["a"]).shape[1])

    assert random_text_null(pipe, n_draws=2, seed=0, reference=ref).values.tolist() == [5.0, 5.0]
    with pytest.raises(QuantLabError, match=r"^\[missing_param\]"):
        random_text_null(pipe, n_draws=2, seed=0)


def test_random_tokens_are_unigram_draws_with_lengths_kept():
    text = "one two three four five six seven eight nine ten"
    pool = ("red", "green", "blue", "red")
    out = []

    def pipe(vectors, tokens, rng):
        a, b = tokens(text, "d1:c0"), tokens(text, "d1:c0")
        assert a == b and len(a) == 10 and set(a) <= set(pool)  # same chunk, same tokens within a draw
        assert tokens(text, "d2:c0") != a  # the same text in another chunk gets independent tokens
        assert len(tokens("Short, text.", "s")) == 2 and tokens("...", "e") == []
        with pytest.raises(QuantLabError, match=r"^\[missing_param\]"):
            tokens(text)  # random tokens are keyed by chunk id
        out.append(a)
        return 0.0

    random_text_null(pipe, n_draws=4, seed=11, vocabulary=pool)
    assert len({tuple(t) for t in out}) > 1  # new tokens in every draw
    # a bag-of-words statistic changes (a within-text shuffle would leave it fixed)
    assert len({tuple(sorted(t)) for t in out}) > 1


def test_random_tokens_follow_the_pool_frequencies_and_are_order_free():
    pool = ("a",) * 3 + ("b",)
    counts = []

    def pipe(vectors, tokens, rng):
        later = tokens("w " * 400, "long")
        first = tokens("x y", "short")
        assert tokens("x y", "short") == first  # order of calls does not matter
        counts.append(later.count("a") / len(later))
        return 0.0

    random_text_null(pipe, n_draws=5, seed=2, vocabulary=pool)
    assert abs(np.mean(counts) - 0.75) < 0.05
    a, b = (
        random_text_null(PIPE, n_draws=8, seed=3, vocabulary=VOCAB, workers=1),
        random_text_null(PIPE, n_draws=8, seed=3, vocabulary=VOCAB, workers=3),
    )
    assert a.values.tolist() == b.values.tolist()


def test_token_lookup_without_vocabulary_is_refused():
    with pytest.raises(QuantLabError, match=r"^\[missing_param\]"):
        random_text_null(PIPE, n_draws=2, seed=0)
    with pytest.raises(QuantLabError, match=r"^\[invalid_parameter\]"):
        random_text_null(PIPE, n_draws=2, seed=0, vocabulary=())
    with pytest.raises(QuantLabError, match=r"^\[invalid_parameter\]"):
        random_text_null(PIPE, n_draws=2, seed=0, vocabulary="abc")


def test_lookup_factory_gives_the_draws_lookups():
    seen = {}

    def pipe(vectors, tokens, rng):
        seen.setdefault("v", []).append(vectors(["c1", "c2"]).tolist())
        seen.setdefault("t", []).append(tokens("one two three", "c1"))
        seen.setdefault("r", []).append(float(rng.random()))
        return 0.0

    random_text_null(pipe, n_draws=3, seed=9, dim=4, vocabulary=VOCAB)
    for i in range(3):
        v, t, r = random_text_lookups(9, i, dim=4, vocabulary=VOCAB)
        assert v(["c1", "c2"]).tolist() == seen["v"][i]
        assert t("one two three", "c1") == seen["t"][i]
        assert float(r.random()) == seen["r"][i]


def test_checkpoint_refuses_another_vocabulary(tmp_path):
    path = tmp_path / "n.jsonl"
    random_text_null(PIPE, n_draws=2, seed=1, checkpoint=path, vocabulary=VOCAB)
    with pytest.raises(QuantLabError, match=r"^\[checkpoint_mismatch\]"):
        random_text_null(PIPE, n_draws=3, seed=1, checkpoint=path, vocabulary=("other",))


def test_workers_give_bitwise_identical_values():
    one = random_text_null(VEC_PIPE, n_draws=30, seed=5, dim=4, workers=1)
    four = random_text_null(VEC_PIPE, n_draws=30, seed=5, dim=4, workers=4)
    assert one.values.tolist() == four.values.tolist()


def test_checkpoint_resume_computes_only_missing_draws(tmp_path):
    calls = []

    def pipe(vectors, tokens, rng):
        calls.append(1)
        return float(rng.random())

    path = tmp_path / "n.jsonl"
    random_text_null(pipe, n_draws=10, seed=2, checkpoint=path)
    calls.clear()
    res = random_text_null(pipe, n_draws=15, seed=2, checkpoint=path)
    assert len(calls) == 5 and res.n_draws == 15
    lines = path.read_text().splitlines()
    assert len(lines) == 1 + 15
    assert {json.loads(x)["draw"] for x in lines[1:]} == set(range(15))
    fresh = random_text_null(pipe, n_draws=15, seed=2)
    assert fresh.values.tolist() == res.values.tolist()


def test_checkpoint_refuses_another_seed_and_bad_indices(tmp_path):
    path = tmp_path / "n.jsonl"
    random_text_null(PIPE, vocabulary=VOCAB, n_draws=3, seed=1, checkpoint=path)
    with pytest.raises(QuantLabError, match=r"^\[checkpoint_mismatch\]"):
        random_text_null(PIPE, vocabulary=VOCAB, n_draws=3, seed=2, checkpoint=path)
    with path.open("a") as fh:
        fh.write(json.dumps({"draw": 1, "value": 0.5}) + "\n")
    with pytest.raises(QuantLabError, match=r"^\[checkpoint_mismatch\]"):
        random_text_null(PIPE, vocabulary=VOCAB, n_draws=3, seed=1, checkpoint=path)
    bad = tmp_path / "b.jsonl"
    random_text_null(PIPE, vocabulary=VOCAB, n_draws=3, seed=1, checkpoint=bad)
    with bad.open("a") as fh:
        fh.write(json.dumps({"draw": -1, "value": 0.5}) + "\n")
    with pytest.raises(QuantLabError, match=r"^\[checkpoint_mismatch\]"):
        random_text_null(PIPE, vocabulary=VOCAB, n_draws=3, seed=1, checkpoint=bad)


def test_checkpoint_drops_a_torn_last_line(tmp_path):
    path = tmp_path / "n.jsonl"
    full = random_text_null(PIPE, vocabulary=VOCAB, n_draws=4, seed=9)
    random_text_null(PIPE, vocabulary=VOCAB, n_draws=2, seed=9, checkpoint=path)
    with path.open("a") as fh:
        fh.write('{"draw": 2, "val')
    res = random_text_null(PIPE, vocabulary=VOCAB, n_draws=4, seed=9, checkpoint=path)
    assert res.values.tolist() == full.values.tolist()
    assert all(json.loads(x) for x in path.read_text().splitlines())


def test_nan_draws_are_dropped_and_counted_in_p():
    def pipe(vectors, tokens, rng):
        u = float(rng.random())
        return float("nan") if u < 0.3 else u

    res = random_text_null(pipe, n_draws=50, seed=4)
    valid = res.values[~np.isnan(res.values)]
    assert res.n_nan == 50 - valid.size > 0
    p = res.p_one_sided(0.9, "positive")
    assert p == pytest.approx((1 + (valid >= 0.9).sum()) / (1 + valid.size))
    assert res.p_one_sided(0.9, "negative") == pytest.approx((1 + (valid <= 0.9).sum()) / (1 + valid.size))
    assert res.mc_se(p) == pytest.approx(math.sqrt(p * (1 - p) / valid.size))
    assert math.isnan(res.p_one_sided(float("nan"), "positive"))
    json.dumps(res.to_dict(), allow_nan=False)


def test_null_refuses_bad_values_and_parameters():
    with pytest.raises(QuantLabError, match=r"^\[bad_null_value\]"):
        random_text_null(lambda v, t, r: "x", n_draws=1, seed=0)
    with pytest.raises(QuantLabError, match=r"^\[bad_null_value\]"):
        random_text_null(lambda v, t, r: float("inf"), n_draws=1, seed=0)
    with pytest.raises(QuantLabError, match=r"^\[invalid_parameter\]"):
        random_text_null(PIPE, vocabulary=VOCAB, n_draws=0, seed=0)
    with pytest.raises(QuantLabError, match=r"^\[invalid_parameter\]"):
        random_text_null(PIPE, vocabulary=VOCAB, n_draws=2, seed=-1)
    with pytest.raises(QuantLabError, match=r"^\[invalid_parameter\]"):
        random_text_null(PIPE, vocabulary=VOCAB, n_draws=2, seed=0, workers=0)
    with pytest.raises(QuantLabError, match=r"^\[invalid_parameter\]"):
        NullResult(np.array([1.0]), seed=0).p_one_sided(0.0, "both")


# ---------------------------------------------------------------- decision rule


def test_decision_reasons_and_nan_handling():
    rule = DecisionRule("negative")
    v = decide(
        [
            TestOutcome("a", -0.3, 0.001, 0.002),
            TestOutcome("b", 0.3, 0.001, 0.002),
            TestOutcome("c", -0.3, 0.20, 0.002),
            TestOutcome("d", -0.3, 0.001, 0.06),
            TestOutcome("e", -0.3, float("nan"), 0.001),
            TestOutcome("f", float("nan"), 0.001, 0.001),
        ],
        rule,
    )
    assert [x.reason for x in v] == [
        None,
        "wrong_direction",
        "analytic",
        "null",
        "missing_p",
        "missing_estimate",
    ]
    assert [x.supported for x in v] == [True, False, False, False, False, False]
    assert math.isnan(v[4].p_max) and v[0].p_max == 0.002
    json.dumps([x.to_dict() for x in v], allow_nan=False)


def test_decision_bh_counts_every_test_in_the_family():
    # alone, 0.04 passes BH at q = 0.10; with 5 tests whose p is NaN, 0.04 > 0.10 / 6
    alone = decide([TestOutcome("a", 1.0, 0.04, 0.04)], DecisionRule("positive"))
    assert alone[0].supported
    family = [TestOutcome("a", 1.0, 0.04, 0.04)] + [
        TestOutcome(f"n{i}", 1.0, float("nan"), 0.5) for i in range(5)
    ]
    v = decide(family, DecisionRule("positive"))
    assert not v[0].supported and v[0].reason == "bh" and not v[0].bh


def test_decision_refuses_bad_rules_and_duplicates():
    with pytest.raises(QuantLabError, match=r"^\[invalid_parameter\]"):
        DecisionRule("up")
    with pytest.raises(QuantLabError, match=r"^\[invalid_parameter\]"):
        DecisionRule("positive", bh_q=1.5)
    with pytest.raises(QuantLabError, match=r"^\[duplicate_test\]"):
        decide([TestOutcome("a", 1, 0.01, 0.01), TestOutcome("a", 1, 0.01, 0.01)], DecisionRule("positive"))
    with pytest.raises(QuantLabError, match=r"^\[invalid_p_value\]"):
        decide([TestOutcome("a", 1, 1.2, 0.01)], DecisionRule("positive"))
    assert decide([], DecisionRule("positive")) == []


# ---------------------------------------------------------------- fix round 1


def test_constant_within_group_column_warns_and_varying_column_does_not():
    rng = np.random.default_rng(8)
    groups = np.repeat(np.arange(8), 10)
    x = rng.normal(size=8)[groups]  # a group-level regressor
    z = rng.normal(size=80)
    y = z + rng.normal(size=80)
    with pytest.warns(QuantLabWarning, match=r"^\[col_constant_within_groups\]"):
        freedman_lane(y, np.column_stack([x, z]), 0, groups, n=10, rng=0)
    with pytest.warns(QuantLabWarning, match=r"^\[col_constant_within_groups\]"):
        naive_permutation(y, np.column_stack([x, z]), 0, groups, n=10, rng=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        freedman_lane(y, np.column_stack([z, x]), 0, groups, n=10, rng=0)
        freedman_lane(y, np.column_stack([x, z]), 0, None, n=10, rng=0)


def test_random_vectors_have_isotropic_moments_and_independent_directions():
    d, n_ids, n_draws = 8, 500, 4
    ids = [f"id{i}" for i in range(n_ids)]
    draws = []

    def pipe(vectors, tokens, rng):
        draws.append(vectors(ids))
        return 0.0

    random_text_null(pipe, n_draws=n_draws, seed=12, dim=d)
    V = np.vstack(draws)  # 2000 unit vectors
    assert np.abs(V.mean(axis=0)).max() < 4 / np.sqrt(V.shape[0] * d)  # E[v] = 0, sd 1/sqrt(n d)
    cov = d * (V.T @ V) / V.shape[0]  # d * E[v v'] = I
    assert np.abs(cov - np.eye(d)).max() < 0.15
    # cosines between ids within a draw, and of the same id across draws: mean 0, variance 1/d
    within = (draws[0] @ draws[0].T)[np.triu_indices(n_ids, 1)]
    across = np.einsum("ij,ij->i", draws[0], draws[1])
    # bounds of 4 standard errors (E[c^4] = 3 / (d (d + 2)) for a cosine of independent unit vectors)
    sd_c2 = np.sqrt(3 / (d * (d + 2)) - 1 / d**2)
    for cos in (within, across):
        n = min(cos.size, n_ids)  # pairs within a draw share vectors: count them as n_ids samples only
        assert abs(cos.mean()) < 4 / np.sqrt(d * n)
        assert abs(cos.var() * d - 1) < 4 * d * sd_c2 / np.sqrt(n)


def test_checkpoint_identity_is_recorded_and_checked(tmp_path):
    path = tmp_path / "n.jsonl"
    random_text_null(PIPE, vocabulary=VOCAB, n_draws=3, seed=1, checkpoint=path, identity="hash-a")
    assert json.loads(path.read_text().splitlines()[0])["identity"] == "hash-a"
    assert (
        random_text_null(
            PIPE, vocabulary=VOCAB, n_draws=5, seed=1, checkpoint=path, identity="hash-a"
        ).n_draws
        == 5
    )
    with pytest.raises(QuantLabError, match=r"^\[checkpoint_mismatch\]"):
        random_text_null(PIPE, vocabulary=VOCAB, n_draws=5, seed=1, checkpoint=path, identity="hash-b")
    with pytest.raises(QuantLabError, match=r"^\[checkpoint_mismatch\]"):
        random_text_null(PIPE, vocabulary=VOCAB, n_draws=5, seed=1, checkpoint=path)
    with pytest.raises(QuantLabError, match=r"^\[invalid_parameter\]"):
        random_text_null(PIPE, vocabulary=VOCAB, n_draws=5, seed=1, identity=3)


def test_checkpoint_records_reference_dimension_and_refuses_another(tmp_path):
    path = tmp_path / "n.jsonl"

    def ref(width):
        return lambda ids: np.zeros((len(ids), width))

    a = random_text_null(VEC_PIPE, n_draws=3, seed=1, checkpoint=path, reference=ref(4))
    assert {"dim": 4} in [json.loads(x) for x in path.read_text().splitlines()]
    b = random_text_null(VEC_PIPE, n_draws=6, seed=1, checkpoint=path, reference=ref(4))
    assert b.values[:3].tolist() == a.values.tolist()
    assert b.values.tolist() == random_text_null(VEC_PIPE, n_draws=6, seed=1, dim=4).values.tolist()
    with pytest.raises(QuantLabError, match=r"^\[checkpoint_mismatch\]"):
        random_text_null(VEC_PIPE, n_draws=8, seed=1, checkpoint=path, reference=ref(5))
    with pytest.raises(QuantLabError, match=r"^\[checkpoint_mismatch\]"):
        random_text_null(VEC_PIPE, n_draws=8, seed=1, checkpoint=path, dim=5)


def test_failing_draw_with_workers_cancels_pending_draws(tmp_path):
    started = []

    def pipe(vectors, tokens, rng):
        started.append(1)
        if len(started) == 1:
            raise QuantLabError("boom", "first draw fails")
        return 0.0

    with pytest.raises(QuantLabError, match=r"^\[boom\]"):
        random_text_null(pipe, n_draws=500, seed=0, workers=2, checkpoint=tmp_path / "n.jsonl")
    assert len(started) < 500


def test_wrong_direction_tests_cannot_loosen_bh_for_the_others():
    def family(p_wrong):
        return [
            TestOutcome("ok", 1.0, 0.04, 0.04),
            TestOutcome("nan", 1.0, float("nan"), 0.01),
            *(TestOutcome(f"w{i}", -1.0, p_wrong, p_wrong) for i in range(3)),
            TestOutcome("weak", 1.0, 0.2, 0.2),
        ]

    rule = DecisionRule("positive")
    small, large = decide(family(0.001), rule), decide(family(0.9), rule)
    assert small[0] == large[0]
    assert [v.reason for v in small[2:5]] == ["wrong_direction"] * 3
    assert small[2].p_max == 0.001 and not small[2].bh
    nan_est = decide([TestOutcome("ok", 1.0, 0.04, 0.04), TestOutcome("x", float("nan"), 0.001, 0.001)], rule)
    assert (
        nan_est[0] == decide([TestOutcome("ok", 1.0, 0.04, 0.04), TestOutcome("x", 1.0, 0.9, 0.9)], rule)[0]
    )


def test_vocabulary_as_counts_is_the_same_pool():
    seq = ("b", "a", "a", "c", "a")
    counts = {"a": 3, "c": 1, "b": 1}
    _, s_t, _ = random_text_lookups(4, 2, vocabulary=seq)
    _, m_t, _ = random_text_lookups(4, 2, vocabulary=counts)
    text = "w " * 50
    assert s_t(text, "c") == m_t(text, "c")
    with pytest.raises(QuantLabError, match=r"^\[invalid_parameter\]"):
        random_text_lookups(4, 2, vocabulary={"a": 0})
    with pytest.raises(QuantLabError, match=r"^\[invalid_parameter\]"):
        random_text_lookups(4, 2, vocabulary={"": 2})


def test_checkpoint_vocabulary_hash_ignores_pool_order(tmp_path):
    path = tmp_path / "n.jsonl"
    a = random_text_null(PIPE, n_draws=2, seed=1, checkpoint=path, vocabulary=("x", "y", "x"))
    b = random_text_null(PIPE, n_draws=3, seed=1, checkpoint=path, vocabulary={"y": 1, "x": 2})
    assert b.values[:2].tolist() == a.values.tolist()


def test_a_text_keyed_checkpoint_is_refused(tmp_path):
    """Checkpoints written when random tokens were keyed by the text carry the bare pool hash: refused."""
    import hashlib
    import json

    path = tmp_path / "n.jsonl"
    random_text_null(PIPE, n_draws=2, seed=1, checkpoint=path, vocabulary=VOCAB)
    lines = path.read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])
    pairs = [["alpha", 2], ["beta", 1], ["delta", 1], ["gamma", 1]]
    old = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode("utf-8")).hexdigest()
    assert header["vocabulary"] != old
    header["vocabulary"] = old
    path.write_text("\n".join([json.dumps(header), *lines[1:]]) + "\n", encoding="utf-8")
    with pytest.raises(QuantLabError, match=r"^\[checkpoint_mismatch\]"):
        random_text_null(PIPE, n_draws=3, seed=1, checkpoint=path, vocabulary=VOCAB)


def test_verbatim_duplicates_are_broken_by_the_term_null():
    """Two chunks with the same text get independent random tokens, as they get independent vectors."""
    _, tokens, _ = random_text_lookups(5, 0, vocabulary=("a", "b", "c", "d"))
    text = "one two three four five six seven eight"
    assert tokens(text, "doc1:p0") != tokens(text, "doc2:p0")
    assert tokens(text, "doc1:p0") == tokens("other words of the same length here ok", "doc1:p0")
