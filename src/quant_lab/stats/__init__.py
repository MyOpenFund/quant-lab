"""Inference statistics: ranks, partial Spearman, HAC OLS and the Newey-West mean,
Fama-MacBeth, quantile sorts, BH and Holm, Fisher-z power, Pesaran-Timmermann, specification curve.

Every function validates its inputs and refuses bad ones with a coded ``QuantLabError``. Missing values
(NaN) are dropped and the count is reported on the result; degenerate data (a constant variable, too few
rows or periods) gives NaN with a ``reason`` instead of an exception. Result objects have ``to_dict()``
(JSON-safe, NaN -> None). Analytic p-values from a Newey-West t over few periods are oversized: see
``newey_west_mean``.
"""

from quant_lab.stats.direction import PTResult, pesaran_timmermann
from quant_lab.stats.fama_macbeth import FMResult, fama_macbeth
from quant_lab.stats.hac import MeanT, OLSResult, default_lags, newey_west_mean, ols_hac
from quant_lab.stats.multiple import benjamini_hochberg, holm
from quant_lab.stats.partial import PartialResult, partial_spearman
from quant_lab.stats.power import n_required, power_at
from quant_lab.stats.ranks import rank_scaled
from quant_lab.stats.sorts import SortResult, quantile_sorts
from quant_lab.stats.speccurve import spec_curve

__all__ = [
    "FMResult",
    "MeanT",
    "OLSResult",
    "PTResult",
    "PartialResult",
    "SortResult",
    "benjamini_hochberg",
    "default_lags",
    "fama_macbeth",
    "holm",
    "n_required",
    "newey_west_mean",
    "ols_hac",
    "partial_spearman",
    "pesaran_timmermann",
    "power_at",
    "quantile_sorts",
    "rank_scaled",
    "spec_curve",
]
