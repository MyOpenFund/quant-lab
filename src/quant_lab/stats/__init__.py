"""Inference statistics: ranks, partial Spearman, HAC OLS and the Newey-West mean,
Fama-MacBeth, quantile sorts, BH and Holm, Sidak with an effective number of trials, the probabilistic and
deflated Sharpe ratios, Fisher-z power and the minimum detectable effect, Pesaran-Timmermann, specification curve,
the Amihud-Hurvich reduced-bias predictive slope; the date-shift placebo, Freedman-Lane permutation, the random-text
null and the decision rule.

Every function validates its inputs and refuses bad ones with a coded ``QuantLabError``. Missing values
(NaN) are dropped and the count is reported on the result; degenerate data (a constant variable, too few
rows or periods) gives NaN with a ``reason`` instead of an exception. Result objects have ``to_dict()``
(JSON-safe, NaN -> None). Analytic p-values from a Newey-West t over few periods are oversized: see
``newey_west_mean``.
"""

from quant_lab.stats.decision import DecisionRule, TestOutcome, Verdict, decide
from quant_lab.stats.direction import PTResult, pesaran_timmermann
from quant_lab.stats.fama_macbeth import FMResult, fama_macbeth
from quant_lab.stats.hac import (
    MeanT,
    OLSResult,
    default_lags,
    ewc_lrv,
    ewc_nu,
    hac_mean,
    newey_west_mean,
    nw_truncation,
    ols_hac,
)
from quant_lab.stats.multiple import benjamini_hochberg, effective_n, holm, sidak, sidak_level
from quant_lab.stats.partial import PartialResult, partial_spearman
from quant_lab.stats.permutation import PermResult, freedman_lane, naive_permutation
from quant_lab.stats.placebo import PlaceboResult, exclusion_mask, shift_placebo
from quant_lab.stats.power import mde_t, n_required, power_at, power_noncentral_t
from quant_lab.stats.predictive import AH_MIN_N, PredictiveResult, ah_statistic_series, amihud_hurvich
from quant_lab.stats.random_null import NullResult, random_text_lookups, random_text_null, unigram_pool
from quant_lab.stats.ranks import rank_scaled
from quant_lab.stats.sharpe import (
    DSRResult,
    SharpeMoments,
    deflated_sharpe,
    expected_max_sharpe,
    mde_sharpe,
    psr,
    sharpe_moments,
    sharpe_se,
)
from quant_lab.stats.sorts import SortResult, quantile_sorts
from quant_lab.stats.speccurve import spec_curve

__all__ = [
    "AH_MIN_N",
    "DSRResult",
    "DecisionRule",
    "FMResult",
    "MeanT",
    "NullResult",
    "OLSResult",
    "PTResult",
    "PartialResult",
    "PermResult",
    "PlaceboResult",
    "PredictiveResult",
    "SharpeMoments",
    "SortResult",
    "TestOutcome",
    "Verdict",
    "ah_statistic_series",
    "amihud_hurvich",
    "benjamini_hochberg",
    "decide",
    "default_lags",
    "deflated_sharpe",
    "effective_n",
    "ewc_lrv",
    "ewc_nu",
    "exclusion_mask",
    "expected_max_sharpe",
    "fama_macbeth",
    "freedman_lane",
    "hac_mean",
    "holm",
    "mde_sharpe",
    "mde_t",
    "n_required",
    "naive_permutation",
    "newey_west_mean",
    "nw_truncation",
    "ols_hac",
    "partial_spearman",
    "pesaran_timmermann",
    "power_at",
    "power_noncentral_t",
    "psr",
    "quantile_sorts",
    "random_text_lookups",
    "random_text_null",
    "rank_scaled",
    "sharpe_moments",
    "sharpe_se",
    "shift_placebo",
    "sidak",
    "sidak_level",
    "spec_curve",
    "unigram_pool",
]
