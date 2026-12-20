"""The graph rule: a frozen, hashed description of how a graph is built from vectors.

The threshold is the main researcher degree of freedom on a similarity graph: embedding cosines are
anisotropic, so a small change of quantile can turn one giant component into a dust of isolates. A study
therefore fixes its rule in advance; ``rule_hash`` identifies it in every snapshot and result, and it
covers the version of the graph library, so a library change also changes the hash.

Rules (all graphs are built through eigenmind's ``graph_construction``):

* ``quantile`` (``q`` in (0, 1)): strict threshold at the ``q``-quantile of off-diagonal cosines;
* ``mutual_knn`` (``k`` >= 1): mutual k-nearest-neighbour graph;
* ``fixed`` (``tau`` in [0, 1)): strict threshold at ``tau``;
* ``adaptive_cogmaps`` (no parameter): the first quantile in ``ADAPTIVE_QUANTILES`` whose threshold is
  at least ``ADAPTIVE_FLOOR`` and whose graph has at least ``ADAPTIVE_MIN_COMPONENTS`` components of two
  or more nodes, none holding more than ``ADAPTIVE_MAX_SHARE`` of the nodes; otherwise the fallback
  threshold ``max(quantile ADAPTIVE_FALLBACK_QUANTILE, ADAPTIVE_FLOOR)``, flagged in the summary.

Centring before the cosines: ``none`` (rows normalised only), ``mean`` (mean-centred), ``all_but_top``
(mean-centred, then the top ``top_d`` principal directions removed; ``top_d`` >= 1).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from importlib.metadata import version
from typing import Any, Literal

from quant_lab.errors import QuantLabError

__all__ = [
    "ADAPTIVE_FALLBACK_QUANTILE",
    "ADAPTIVE_FLOOR",
    "ADAPTIVE_MAX_SHARE",
    "ADAPTIVE_MIN_COMPONENTS",
    "ADAPTIVE_QUANTILES",
    "EIGENMIND_VERSION",
    "GRAPH_MAX_NODES",
    "GraphRule",
]

# Parameter register, used verbatim.
ADAPTIVE_QUANTILES: tuple[float, ...] = (0.88, 0.90, 0.92, 0.94, 0.95, 0.96)
ADAPTIVE_FLOOR = 0.65
ADAPTIVE_FALLBACK_QUANTILE = 0.88
ADAPTIVE_MIN_COMPONENTS = 3  # components of at least two nodes
ADAPTIVE_MAX_SHARE = 0.85  # no component may hold more than this share of the nodes
GRAPH_MAX_NODES = 6000  # dense graph limit

EIGENMIND_VERSION = version("eigenmind")

RULES = ("quantile", "mutual_knn", "fixed", "adaptive_cogmaps")
CENTRINGS = ("none", "mean", "all_but_top")


def _int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _real(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class GraphRule:
    """How a graph is built. Refused with ``[bad_rule]``: an unknown rule or centring, a parameter the
    rule does not take, a missing or out-of-range parameter, ``top_d`` other than 0 outside
    ``all_but_top`` or below 1 with it."""

    rule: Literal["quantile", "mutual_knn", "fixed", "adaptive_cogmaps"]
    centring: Literal["none", "mean", "all_but_top"] = "mean"
    top_d: int = 0
    q: float | None = None
    k: int | None = None
    tau: float | None = None

    def __post_init__(self) -> None:
        def bad(msg: str) -> QuantLabError:
            return QuantLabError("bad_rule", f"graph rule {self.rule!r}: {msg}")

        if self.rule not in RULES:
            raise bad(f"rule must be one of {RULES}")
        if self.centring not in CENTRINGS:
            raise bad(f"centring must be one of {CENTRINGS}, got {self.centring!r}")
        if not _int(self.top_d):
            raise bad(f"top_d must be an int, got {self.top_d!r}")
        if self.centring == "all_but_top" and self.top_d < 1:
            raise bad("centring 'all_but_top' needs top_d >= 1")
        if self.centring != "all_but_top" and self.top_d != 0:
            raise bad(f"top_d is only used with centring 'all_but_top' (got top_d={self.top_d})")
        takes = {"quantile": "q", "mutual_knn": "k", "fixed": "tau", "adaptive_cogmaps": None}[self.rule]
        for name in ("q", "k", "tau"):
            if name != takes and getattr(self, name) is not None:
                raise bad(f"does not take {name}")
        if self.rule == "quantile" and not (_real(self.q) and 0 < self.q < 1):
            raise bad(f"q must be a number in (0, 1), got {self.q!r}")
        if self.rule == "mutual_knn" and not (_int(self.k) and self.k >= 1):
            raise bad(f"k must be an int >= 1, got {self.k!r}")
        if self.rule == "fixed" and not (_real(self.tau) and 0 <= self.tau < 1):
            raise bad(f"tau must be a number in [0, 1), got {self.tau!r}")

    def describe(self) -> dict[str, Any]:
        """Every field, the graph library version and, for ``adaptive_cogmaps``, its fixed constants."""
        out: dict[str, Any] = {**asdict(self), "eigenmind": EIGENMIND_VERSION}
        for name in ("q", "tau"):  # 0 and 0.0 are the same rule, so they hash the same
            if out[name] is not None:
                out[name] = float(out[name])
        if self.rule == "adaptive_cogmaps":
            out["adaptive"] = {
                "quantiles": list(ADAPTIVE_QUANTILES),
                "floor": ADAPTIVE_FLOOR,
                "fallback_quantile": ADAPTIVE_FALLBACK_QUANTILE,
                "min_components": ADAPTIVE_MIN_COMPONENTS,
                "max_share": ADAPTIVE_MAX_SHARE,
            }
        return out

    @property
    def rule_hash(self) -> str:
        """First 16 hex digits of the SHA-256 of ``describe()`` as canonical JSON."""
        blob = json.dumps(self.describe(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
