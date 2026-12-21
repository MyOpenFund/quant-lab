"""Inference statistics: ranks, partial Spearman, HAC OLS and the Newey-West mean,
Fama-MacBeth, quantile sorts, BH and Holm, Fisher-z power, Pesaran-Timmermann, specification curve;
the date-shift placebo, Freedman-Lane permutation, the random-text null and the decision rule.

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
from quant_lab.stats.multiple import benjamini_hochberg, holm
from quant_lab.stats.partial import PartialResult, partial_spearman
from quant_lab.stats.permutation import PermResult, freedman_lane, naive_permutation
from quant_lab.stats.placebo import PlaceboResult, exclusion_mask, shift_placebo
from quant_lab.stats.power import n_required, power_at
from quant_lab.stats.random_null import NullResult, random_text_lookups, random_text_null
from quant_lab.stats.ranks import rank_scaled
from quant_lab.stats.sorts import SortResult, quantile_sorts
from quant_lab.stats.speccurve import spec_curve

__all__ = [
    "DecisionRule",
    "FMResult",
    "MeanT",
    "NullResult",
    "OLSResult",
    "PTResult",
    "PartialResult",
    "PermResult",
    "PlaceboResult",
    "SortResult",
    "TestOutcome",
    "Verdict",
    "benjamini_hochberg",
    "decide",
    "default_lags",
    "ewc_lrv",
    "ewc_nu",
    "exclusion_mask",
    "fama_macbeth",
    "freedman_lane",
    "hac_mean",
    "holm",
    "n_required",
    "naive_permutation",
    "newey_west_mean",
    "nw_truncation",
    "ols_hac",
    "partial_spearman",
    "pesaran_timmermann",
    "power_at",
    "quantile_sorts",
    "random_text_lookups",
    "random_text_null",
    "rank_scaled",
    "shift_placebo",
    "spec_curve",
]
