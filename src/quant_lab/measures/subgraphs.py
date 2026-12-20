"""Registered thematic sub-graph measure: the movement score of a theme's sub-graph at an item.

``graph.subgraph_movement`` (``requires_baseline="graph.subgraph_movement[selector=seed]"``: a diffusion
score is read next to the same score on the seed selector, its simple-text control).

**Documents.** Let ``t`` be the item document's view clock, ``w = window_days`` and ``nd = new_days``.
Documents of the item's ``doc_type`` (and, with ``scope="entity"``, the item's entity; ``scope="all"`` is
the default here, since a theme spans entities) that the view shows:

- **new**: with ``nd = 0`` (default) those with a view clock equal to ``t`` (the item and any document
  released with it); with ``nd > 0`` those with a view clock in ``(t - nd, t]``;
- **old**: those with a view clock in ``(t - w, t)`` that are not new (``nd < w`` is required).

**Nodes** (``node_unit``). ``"chunk"`` (default, as the method is defined): one node per chunk of
``part`` (``None``: every chunk), its unit vector; the new set is then as many nodes as the new documents
have chunks, and the null adds as many held-out old chunks. ``"document"``: one node per document, the
mean of the unit vectors of its chunks (as the other graph measures), so a single new document is a single
node. Vectors are read only through ``ctx.vectors``. Every window ends at ``t``, so the value is pinned to
the item's clock: a later ``as_of`` gives the same value.

**Theme.** ``anchors`` is a mapping from an anchor-set id to that set's anchor vectors (a non-empty list of
rows, in the vector space of ``vector_source``); ``anchors_id`` names the set the measure uses. Several
themes can share one ``anchors`` mapping. The relevance of a node is its cosine to the anchors' centroid
(the normalised mean of the unit anchors). The anchors are the question and stay fixed: the random-text
null substitutes document vectors (through the vector lookup), never the anchors. ``anchors_authored_at``
(optional, a timezone-aware datetime) is when the anchor set was written; it is recorded, and an anchor set
written after the item's clock draws a ``[anchor_after_item]`` warning (the theme was chosen with
hindsight).

**Value.** ``summarise(ids)`` builds the graph of the nodes ``ids`` under ``rule`` (default: mutual k-NN
``k = 10`` with mean centring), selects the theme's members on it (``selector="seed"``: the top ``q_seed``
by relevance; ``"diffusion"``, the default: the top ``q_mem`` of the diffused seed indicator) and returns
the ``k`` smallest eigenvalues of the members' sub-graph Laplacian. The value is
``quant_lab.graph.subgraph.movement_score(old, new, summarise, spectral_distance)`` with ``B`` draws of a
``frac`` base, drawn from ``numpy.random.default_rng(seed)``, and ``min_base`` old nodes at least.

**Calibration.** ``z`` is not N(0, 1) (``B`` null draws; mean and sd of skewed distances co-vary). On a
synthetic fixture: fixed old window with fresh new draws, grand mean z +0.34 and P(z > 1.645) 7.1 %;
random split of one pool, -0.03 and 2.9 %. ``MOVEMENT_THRESHOLD`` (1.645) is a reporting threshold, not a
5 % test. Events with overlapping old windows share part of their base, so z over events is serially
correlated (HAC or clustering needed). The random-text null calibrates the exchangeable case only: a
decision rests on the null p-value, never on ``z > 1.645`` alone.

**Parameters**: ``text_source``, ``vector_source``, ``part``, ``window_days`` (required), ``scope``,
``rule`` as for the other graph measures; ``anchors`` and ``anchors_id`` (required),
``anchors_authored_at``; ``selector``; ``node_unit`` (``"chunk"``); ``new_days`` (0); ``q_seed`` (0.10),
``q_mem`` (0.25), ``alpha`` (0.85), ``T`` (10), ``B`` (10), ``frac`` (0.8), ``k`` (spectrum length, 20),
``seed`` (draws, int >= 0, default 0), ``min_base`` (int >= 0, default 0). Unknown or malformed parameters
are refused with ``[bad_params]`` (including an ``anchors_id`` missing from ``anchors``, anchor rows of
the wrong dimension, zero or non-finite, a zero centroid, ``q_seed > q_mem``, ``new_days >= window_days``
and an ``anchors_authored_at`` that is not a datetime); a naive ``anchors_authored_at`` with
``[naive_datetime]``; a missing ``window_days``, ``anchors`` or ``anchors_id`` with ``[missing_param]``.

**Diagnostics** (the value never depends on them), on the graph of every node (old and new):
``event_graph`` (its summary and rule hash), ``nodes`` (``{"old", "new"}`` counts), ``node_unit``,
``seed_size``, ``member_size``, ``beyond_seed_members`` and ``beyond_seed_share`` (members that are not
seeds, ``members \\ seed``, and their share of the members: the hidden-channel share), ``hidden_members``
and ``hidden_share`` (members at >= 2 hops from every seed, and their share of the members),
``anchors_authored_at`` (ISO string or None); and ``movement``, the score's components (``z``, means, null
sd, per-draw distances, non-finite counts, base and pool sizes).

**NaN, never an error:** with a ``[graph_degenerate]`` warning when fewer than three nodes are in play or
the event graph has fewer than three non-isolated nodes, and once (aggregated) when some draws' member
sub-graphs were degenerate; with ``[movement_skipped]`` when the held-out pool is smaller than the new set
or the old nodes are fewer than ``min_base``; with ``[movement_degenerate]`` when the null does not vary.
NaN without a warning when the item has no chunk of ``part``.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from quant_lab.data.records import Document
from quant_lab.errors import QuantLabError, QuantLabWarning
from quant_lab.graph._checks import MIN_NODES, warn_degenerate
from quant_lab.graph.build import build_graph
from quant_lab.graph.spectral import SPECTRUM_LENGTH, laplacian_spectrum, spectral_distance
from quant_lab.graph.subgraph import (
    ALPHA,
    DIFFUSION_STEPS,
    MOVEMENT_DRAWS,
    MOVEMENT_FRAC,
    Q_MEMBERS,
    Q_SEED,
    diffusion_members,
    hidden_members,
    movement_details,
    seed_members,
)
from quant_lab.measures.base import MeasureContext, MeasureInfo, check_params, measure, record
from quant_lab.measures.graphs import (
    _WINDOW,
    DEFAULT_KNN_RULE,
    _bad,
    _doc_chunks,
    _doc_vectors,
    _int,
    _item,
    _lookup,
    _part,
    _plain,
    _rule,
    _window_days,
)
from quant_lab.measures.novelty import _clock

__all__ = ["NODE_UNITS", "SELECTORS", "SubgraphMovement"]

NAN = float("nan")
SELECTORS = ("seed", "diffusion")
NODE_UNITS = ("chunk", "document")
NAME = "graph.subgraph_movement"

_REF_PPR = (
    "Andersen, R., Chung, F. and Lang, K. (2006), Local graph partitioning using PageRank vectors, "
    "Proceedings of the 47th IEEE Symposium on Foundations of Computer Science, 475-486"
)
_REF_SEEDS = (
    "Kloumann, I. M., Ugander, J. and Kleinberg, J. (2017), Block models and personalized PageRank, "
    "Proceedings of the National Academy of Sciences 114(1), 33-38"
)
_REF_NCP = (
    "Gleich, D. F. and Seshadhri, C. (2012), Vertex neighborhoods, low conductance cuts, and good seeds "
    "for local community methods, Proceedings of the 18th ACM SIGKDD Conference, 597-605"
)
_REF_SPECTRAL = (
    "Chung, F. R. K. (1997), Spectral Graph Theory, CBMS Regional Conference Series in Mathematics 92, "
    "American Mathematical Society"
)


def _number(
    params: Mapping[str, Any],
    name: str,
    default: float,
    lo: float,
    hi: float,
    *,
    lo_open: bool,
    hi_open: bool,
) -> float:
    v = params.get(name, default)
    ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    ok = ok and (v > lo if lo_open else v >= lo) and (v < hi if hi_open else v <= hi)
    if not ok:
        lb, rb = "(" if lo_open else "[", ")" if hi_open else "]"
        raise _bad(f"{name} must be a number in {lb}{lo}, {hi}{rb}, got {v!r}")
    return float(v)


def _nonneg_int(params: Mapping[str, Any], name: str, default: int) -> int:
    v = params.get(name, default)
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise _bad(f"{name} must be an int >= 0, got {v!r}")
    return v


def _authored_at(params: Mapping[str, Any]) -> datetime | None:
    v = params.get("anchors_authored_at")
    if v is None:
        return None
    if not isinstance(v, datetime):
        raise _bad(f"anchors_authored_at must be a timezone-aware datetime, got {v!r}")
    if v.tzinfo is None or v.utcoffset() is None:
        raise QuantLabError("naive_datetime", f"anchors_authored_at must be timezone-aware, got {v!r}")
    return v


def _centroid(params: Mapping[str, Any]) -> np.ndarray:
    for name in ("anchors", "anchors_id"):
        if name not in params:
            raise QuantLabError("missing_param", f"set params[{name!r}] (the theme's anchor set)")
    anchors, key = params["anchors"], params["anchors_id"]
    if not isinstance(anchors, Mapping):
        raise _bad(f"anchors must map an anchor-set id to its anchor vectors, got {type(anchors).__name__}")
    if not isinstance(key, str) or key not in anchors:
        raise _bad(f"anchors_id {key!r} is not an anchor set in anchors {sorted(map(str, anchors))}")
    try:
        A = np.asarray(anchors[key], dtype=float)
    except (TypeError, ValueError):
        raise _bad(f"anchor set {key!r} must be a non-empty list of equal-length numeric rows") from None
    if A.ndim != 2 or A.shape[0] == 0 or A.shape[1] == 0 or not np.isfinite(A).all():
        raise _bad(f"anchor set {key!r} must be a non-empty 2-D array of finite numbers, got {A.shape}")
    norms = np.linalg.norm(A, axis=1)
    if np.any(norms == 0):
        raise _bad(f"anchor set {key!r} holds a zero vector")
    c = (A / norms[:, None]).mean(axis=0)
    if np.linalg.norm(c) < 1e-12:
        raise _bad(f"anchor set {key!r} has a zero centroid (its anchors cancel out)")
    return c / np.linalg.norm(c)


@measure(
    MeasureInfo(
        name=NAME,
        family="graph",
        algebra=(
            "movement z of a theme's sub-graph: spectral distance between the members' normalised-Laplacian "
            "spectra on a base of old nodes (chunks by default) and on the base plus the new nodes, against "
            "the base plus as many held-out old nodes; members are the top-q seeds by cosine to the anchor "
            "centroid, or the top-q of their truncated personalised PageRank diffusion"
        ),
        stability=(
            "a z-score (not N(0, 1); decide on the random-text null p-value) against an old-text null of B "
            "subsamples, membership recomputed in every graph; spectra follow Weyl for a fixed member set; "
            "hidden channel shares and z components are recorded in the diagnostics"
        ),
        references=(_REF_PPR, _REF_SEEDS, _REF_NCP, _REF_SPECTRAL),
        requires_baseline="graph.subgraph_movement[selector=seed]",
        encoder_based=True,
    )
)
class SubgraphMovement:
    PARAMS = _WINDOW | {
        "rule",
        "anchors",
        "anchors_id",
        "anchors_authored_at",
        "selector",
        "node_unit",
        "new_days",
        "q_seed",
        "q_mem",
        "alpha",
        "T",
        "B",
        "frac",
        "k",
        "seed",
        "min_base",
    }

    def compute(self, ctx: MeasureContext) -> float:
        p = ctx.params
        check_params(p, self.PARAMS, NAME)
        _part(p)
        scope = p.get("scope", "all")
        if scope not in ("entity", "all"):
            raise _bad(f"scope must be one of ('entity', 'all'), got {scope!r}")
        w = _window_days(p)
        new_w = _number(p, "new_days", 0, 0, math.inf, lo_open=False, hi_open=True)
        if timedelta(days=new_w) >= w:
            raise _bad(f"new_days ({new_w}) must be below window_days ({w.total_seconds() / 86400})")
        rule = _rule(p, DEFAULT_KNN_RULE)
        selector = p.get("selector", "diffusion")
        if selector not in SELECTORS:
            raise _bad(f"selector must be one of {SELECTORS}, got {selector!r}")
        unit = p.get("node_unit", "chunk")
        if unit not in NODE_UNITS:
            raise _bad(f"node_unit must be one of {NODE_UNITS}, got {unit!r}")
        q_seed = _number(p, "q_seed", Q_SEED, 0, 1, lo_open=True, hi_open=False)
        q_mem = _number(p, "q_mem", Q_MEMBERS, 0, 1, lo_open=True, hi_open=False)
        if q_seed > q_mem:
            raise _bad(f"q_seed ({q_seed}) must not exceed q_mem ({q_mem})")
        alpha = _number(p, "alpha", ALPHA, 0, 1, lo_open=False, hi_open=False)
        T = _nonneg_int(p, "T", DIFFUSION_STEPS)
        B = _int(p, "B", MOVEMENT_DRAWS)
        if B < 2:
            raise _bad(f"B must be an int >= 2, got {B!r}")
        frac = _number(p, "frac", MOVEMENT_FRAC, 0, 1, lo_open=True, hi_open=True)
        k = _int(p, "k", SPECTRUM_LENGTH)
        seed = _nonneg_int(p, "seed", 0)
        min_base = _nonneg_int(p, "min_base", 0)
        centroid = _centroid(p)
        authored = _authored_at(p)

        source, item, visible = _item(ctx)
        clock = _clock(ctx)
        t = clock(item)
        record(ctx, "anchors_authored_at", authored.isoformat() if authored is not None else None)
        if authored is not None and authored > t:
            warnings.warn(
                f"[anchor_after_item] anchor set {p['anchors_id']!r} was written at {authored.isoformat()}, "
                f"after the item's clock {t.isoformat()}: the theme was chosen with hindsight",
                QuantLabWarning,
                stacklevel=2,
            )
        same = [
            d for d in visible if d.doc_type == item.doc_type and (scope == "all" or d.entity == item.entity)
        ]
        key = lambda d: (clock(d), d.released_at, d.doc_id)

        def is_new(d) -> bool:
            c = clock(d)
            return c == t or (new_w > 0 and t - timedelta(days=new_w) < c <= t)

        new_docs = sorted((d for d in same if is_new(d)), key=key)
        old_docs = sorted((d for d in same if t - w < clock(d) < t and not is_new(d)), key=key)
        owners_new, Vn = self._nodes(ctx, source, new_docs, unit)
        if item.doc_id not in owners_new:
            return NAN
        _, Vo = self._nodes(ctx, source, old_docs, unit)
        n_old, n_new = len(Vo), len(Vn)
        record(ctx, "node_unit", unit)
        record(ctx, "nodes", {"old": n_old, "new": n_new})
        if n_old + n_new < MIN_NODES:
            warn_degenerate(f"{NAME}: {n_old + n_new} node(s), need {MIN_NODES}")
            return NAN
        V = np.vstack([Vo, Vn]) if n_old else Vn
        if V.shape[1] != centroid.shape[0]:
            raise _bad(f"anchor dimension {centroid.shape[0]} differs from the vector dimension {V.shape[1]}")
        U = V / np.linalg.norm(V, axis=1, keepdims=True)
        a = U @ centroid

        def select(W: np.ndarray, rel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            s = seed_members(rel, q_seed)
            if selector == "seed":
                return s, s
            return s, diffusion_members(W, rel, q_seed, q_mem, alpha, T)

        g = build_graph(V, rule)
        record(ctx, "event_graph", _plain(g.summary))
        if g.summary["graph_degenerate"]:
            warn_degenerate(f"{NAME}: the event graph has fewer than {MIN_NODES} non-isolated nodes")
            return NAN
        s_all, m_all = select(g.W, a)
        beyond = np.setdiff1d(m_all, s_all)
        hid = hidden_members(g.W, m_all, s_all, min_hops=2)
        n_mem = len(m_all)
        record(ctx, "seed_size", len(s_all))
        record(ctx, "member_size", n_mem)
        record(ctx, "beyond_seed_members", len(beyond))
        record(ctx, "beyond_seed_share", len(beyond) / n_mem if n_mem else None)
        record(ctx, "hidden_members", len(hid))
        record(ctx, "hidden_share", len(hid) / n_mem if n_mem else None)

        def summarise(ids: np.ndarray) -> np.ndarray:
            if len(ids) < MIN_NODES:
                return np.full(k, np.nan)
            sub = build_graph(V[ids], rule)
            _, mem = select(sub.W, a[ids])
            return laplacian_spectrum(sub.W[np.ix_(mem, mem)], k)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            details = movement_details(
                np.arange(n_old),
                np.arange(n_old, n_old + n_new),
                summarise,
                spectral_distance,
                rng=np.random.default_rng(seed),
                B=B,
                frac=frac,
                min_base=min_base,
            )
        degenerate = 0
        for wm in caught:
            if issubclass(wm.category, QuantLabWarning) and str(wm.message).startswith("[graph_degenerate]"):
                degenerate += 1
            else:
                warnings.warn_explicit(wm.message, wm.category, wm.filename, wm.lineno)
        if degenerate:
            warn_degenerate(f"{NAME}: {degenerate} member sub-graph(s) of {3 * B} summaries were degenerate")
        record(ctx, "movement", _plain(details))
        return float(details["z"])

    @staticmethod
    def _nodes(
        ctx: MeasureContext, source: str, docs: Sequence[Document], unit: str
    ) -> tuple[list[str], np.ndarray]:
        """(owning doc_id of each node, node rows): one row per chunk (unit vector) or per document."""
        if unit == "document":
            kept, V = _doc_vectors(ctx, source, docs)
            return [d.doc_id for d in kept], V
        by_doc = _doc_chunks(ctx, source, docs)
        chunks = [c for d in docs for c in by_doc.get(d.doc_id, [])]
        if not chunks:
            return [], np.zeros((0, 0))
        rows = _lookup(ctx, chunks)
        if not np.isfinite(rows).all():
            raise QuantLabError("bad_vector", "the vector lookup returned non-finite values")
        norms = np.linalg.norm(rows, axis=1)
        if np.any(norms == 0):
            raise QuantLabError("bad_vector", "the vector lookup returned a zero vector")
        return [c.doc_id for c in chunks], rows / norms[:, None]
