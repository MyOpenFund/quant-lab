"""Registered node-free graph measures: a current window graph against the previous one (spec §5.7).

Six measures, registered on import, each with ``requires_baseline="novelty.embedding"`` (a graph measure is
read next to the plain embedding novelty of the same documents):

- ``graph.spectral_distance``: L2 distance between the spectra (``k`` smallest eigenvalues of the
  normalised Laplacian, isolates dropped) of the two window graphs;
- ``graph.betti0_distance``: L1 distance between the two windows' Betti-0 curves (``quantiles``);
- ``graph.h0_shock``: max |difference| between the two windows' top-``m`` H0 merge heights;
- ``subspace.novelty``: energy of the current window's vectors outside the top-``r`` subspace of the
  previous window's (the eigengap is recorded in the diagnostics);
- ``graph.residual``: the item entity's ``novelty.embedding`` minus the weighted mean of its neighbours'
  on a mutual k-NN network of the entities active in the current window;
- ``graph.bridge_similarity``: single-linkage merge height (bridges through eigenmind) between the item
  document's chunks and a comparison window's chunks (``against``: the previous window, default, or the
  current window's documents known strictly before the item).

**Windows.** Let ``t`` be the item document's view clock (``known_at`` or ``released_at``, the view's
``basis``) and ``w = window_days``. The current window holds the visible documents of the item's
``doc_type`` with a view clock in ``(t - w, t]``, the previous window those in ``(t - 2w, t - w]``.
``scope="entity"`` (default) keeps only the item's entity, ``scope="all"`` every entity (``graph.residual``
always uses every entity and takes no ``scope``). One node per document: the mean of the unit vectors of
its chunks of ``part`` (``None``: every chunk); a document with no such chunk, or whose mean has zero
length, is not a node.

**Pinned to the item's clock.** Both windows end at ``t``, and every document with a view clock at or
before ``t`` is visible whenever the item is, so a value depends only on what was known at the item's
availability time: a later ``as_of`` gives the same value.

**Graphs** are built by ``quant_lab.graph.build_graph`` under ``rule`` (a mapping of ``GraphRule``
fields). Defaults (parameter register): quantile 0.97 with mean centring; mutual k-NN ``k = 10`` with mean
centring for ``graph.residual``. ``graph.betti0_distance`` and ``graph.h0_shock`` read only the cosine
matrix ``C`` (so only the rule's centring matters: the filtration and the merge heights sweep their own
thresholds).

**Parameters**: ``text_source``, ``vector_source``, ``part`` as for the novelty baselines; ``window_days``
(required, a number > 0: there is no register value); ``scope``; ``rule``; ``k`` (spectrum length,
default 20); ``quantiles`` (default the register's filtration quantiles); ``m`` (default 10); ``r``
(required for ``subspace.novelty``, an int in [1, dimension)); ``centring`` (``subspace.novelty``:
``"none"`` default or ``"mean"``); ``against`` (``graph.bridge_similarity``); ``reference``
(``graph.residual``, passed to ``novelty.embedding``). Unknown or malformed parameters are refused with
``[bad_params]``; a missing ``window_days`` or ``r`` with ``[missing_param]``.

**Diagnostics.** Beside the float value, measures record (``quant_lab.measures.base.record``, a no-op
without a sink) each built graph's summary with its rule hash (``current_graph``, ``previous_graph``,
``item_and_against_graph``), ``eigengap`` and ``nodes`` (``subspace.novelty``), ``nodes``
(``graph.residual``), ``bridge_count`` and ``set_sizes`` (``graph.bridge_similarity``). The value never
depends on the sink.

**NaN with a ``[graph_degenerate]`` warning, never an error**, when a window graph is degenerate: fewer
than three nodes, or (for measures reading ``W``) fewer than three non-isolated nodes. NaN without a
warning when the item has no chunk of the part (bridges) or no novelty value (residual).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import timedelta
from typing import Any

import numpy as np

from quant_lab.data.records import Chunk, Document
from quant_lab.errors import LookAheadError, QuantLabError
from quant_lab.graph._checks import MIN_NODES, warn_degenerate
from quant_lab.graph.bridges import bridge_count, bridge_similarity
from quant_lab.graph.build import Graph, build_graph
from quant_lab.graph.filtration import (
    FILTRATION_QUANTILES,
    betti0_curve,
    betti0_distance,
    check_quantiles,
    h0_heights,
)
from quant_lab.graph.residual import graph_residual
from quant_lab.graph.rule import GraphRule
from quant_lab.graph.spectral import SPECTRUM_LENGTH, laplacian_spectrum, spectral_distance
from quant_lab.graph.subspace import subspace_novelty
from quant_lab.measures.base import (
    MeasureContext,
    MeasureInfo,
    check_params,
    compute,
    make_context,
    measure,
    record,
)
from quant_lab.measures.novelty import _clock, _item_ref, _mean_unit, _part_chunks

__all__ = [
    "BettiDistance",
    "BridgeSimilarity",
    "GraphResidual",
    "H0Shock",
    "SpectralDistance",
    "SubspaceNovelty",
]

NAN = float("nan")
SCOPES = ("entity", "all")
AGAINST = ("previous", "current_before_item")
SUBSPACE_CENTRINGS = ("none", "mean")
DEFAULT_RULE = {"rule": "quantile", "q": 0.97, "centring": "mean"}  # register: graph quantile 0.97
DEFAULT_KNN_RULE = {"rule": "mutual_knn", "k": 10, "centring": "mean"}  # register: mutual k-NN k = 10
H0_TOP = 10
_SOURCES = frozenset({"text_source", "vector_source", "part"})
_WINDOW = _SOURCES | {"scope", "window_days"}

_REF_SPECTRAL = (
    "Chung, F. R. K. (1997), Spectral Graph Theory, CBMS Regional Conference Series in Mathematics 92, "
    "American Mathematical Society"
)
_REF_WEYL = (
    "Weyl, H. (1912), Das asymptotische Verteilungsgesetz der Eigenwerte linearer partieller "
    "Differentialgleichungen, Mathematische Annalen 71, 441-479"
)
_REF_PERSISTENCE = (
    "Cohen-Steiner, D., Edelsbrunner, H. and Harer, J. (2007), Stability of persistence diagrams, "
    "Discrete & Computational Geometry 37(1), 103-120"
)
_REF_SINGLE_LINKAGE = (
    "Carlsson, G. and Memoli, F. (2010), Characterization, stability and convergence of hierarchical "
    "clustering methods, Journal of Machine Learning Research 11, 1425-1470"
)
_REF_MST = (
    "Gower, J. C. and Ross, G. J. S. (1969), Minimum spanning trees and single linkage cluster analysis, "
    "Journal of the Royal Statistical Society C 18(1), 54-64"
)
_REF_DAVIS_KAHAN = (
    "Davis, C. and Kahan, W. M. (1970), The rotation of eigenvectors by a perturbation. III, "
    "SIAM Journal on Numerical Analysis 7(1), 1-46"
)
_REF_GSP = (
    "Shuman, D. I., Narang, S. K., Frossard, P., Ortega, A. and Vandergheynst, P. (2013), The emerging "
    "field of signal processing on graphs, IEEE Signal Processing Magazine 30(3), 83-98"
)


# --- parameters --------------------------------------------------------------------------------


def _bad(msg: str) -> QuantLabError:
    return QuantLabError("bad_params", msg)


def _window_days(params: Mapping[str, Any]) -> timedelta:
    if "window_days" not in params:
        raise QuantLabError("missing_param", "set params['window_days'] (the length of a window, in days)")
    w = params["window_days"]
    if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w <= 0:
        raise _bad(f"window_days must be a number > 0, got {w!r}")
    return timedelta(days=float(w))


def _scope(params: Mapping[str, Any]) -> str:
    scope = params.get("scope", "entity")
    if scope not in SCOPES:
        raise _bad(f"scope must be one of {SCOPES}, got {scope!r}")
    return scope


def _rule(params: Mapping[str, Any], default: Mapping[str, Any]) -> GraphRule:
    value = params.get("rule", default)
    if not isinstance(value, Mapping):
        raise _bad(f"rule must be a mapping of GraphRule fields, got {value!r}")
    try:
        return GraphRule(**value)
    except TypeError as exc:
        raise _bad(f"rule: {exc}") from None
    except QuantLabError as exc:
        raise _bad(f"rule: {exc}") from None


def _int(params: Mapping[str, Any], name: str, default: int | None) -> int:
    if name not in params and default is None:
        raise QuantLabError("missing_param", f"set params[{name!r}]")
    v = params.get(name, default)
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise _bad(f"{name} must be an int >= 1, got {v!r}")
    return v


def _part(params: Mapping[str, Any]) -> None:
    part = params.get("part")
    if part is not None and not (isinstance(part, str) and part):
        raise _bad(f"part must be a non-empty string or None, got {part!r}")


# --- windows and vectors -----------------------------------------------------------------------


def _item(ctx: MeasureContext) -> tuple[str, Document, list[Document]]:
    """(text source, item document, documents visible in the view)."""
    source, doc_id = _item_ref(ctx)
    visible = ctx.view.documents(source)
    item = next((d for d in visible if d.doc_id == doc_id), None)
    if item is None:
        raise LookAheadError(
            f"{source}: item document {doc_id!r} is not visible at {ctx.view.as_of.isoformat()}"
        )
    return source, item, visible


def _windows(
    ctx: MeasureContext, item: Document, visible: Sequence[Document], scope: str, w: timedelta
) -> tuple[list[Document], list[Document]]:
    """(current, previous) windows, each sorted by (clock, released_at, doc_id)."""
    clock = _clock(ctx)
    t = clock(item)
    same = [d for d in visible if d.doc_type == item.doc_type and (scope == "all" or d.entity == item.entity)]
    key = lambda d: (clock(d), d.released_at, d.doc_id)
    current = sorted((d for d in same if t - w < clock(d) <= t), key=key)
    previous = sorted((d for d in same if t - 2 * w < clock(d) <= t - w), key=key)
    return current, previous


def _lookup(ctx: MeasureContext, chunks: Sequence[Chunk]) -> np.ndarray:
    rows = np.asarray(ctx.vectors([c.chunk_id for c in chunks]), dtype=np.float64)
    if rows.ndim != 2 or rows.shape[0] != len(chunks):
        raise QuantLabError(
            "bad_vector", f"the vector lookup returned shape {rows.shape} for {len(chunks)} ids"
        )
    return rows


def _doc_chunks(ctx: MeasureContext, source: str, docs: Sequence[Document]) -> dict[str, list[Chunk]]:
    if not docs:
        return {}
    chunks = _part_chunks(ctx.view.chunks(source, [d.doc_id for d in docs]), ctx.params.get("part"))
    out: dict[str, list[Chunk]] = {}
    for c in chunks:
        out.setdefault(c.doc_id, []).append(c)
    return out


def _doc_vectors(
    ctx: MeasureContext, source: str, docs: Sequence[Document]
) -> tuple[list[Document], np.ndarray]:
    """(documents kept as nodes, one mean-of-unit-vectors row per kept document)."""
    by_doc = _doc_chunks(ctx, source, docs)
    order = [d for d in docs if by_doc.get(d.doc_id)]
    chunks = [c for d in order for c in by_doc[d.doc_id]]
    if not chunks:
        return [], np.zeros((0, 0))
    rows = _lookup(ctx, chunks)
    kept, means, start = [], [], 0
    for d in order:
        n = len(by_doc[d.doc_id])
        v = _mean_unit(rows[start : start + n], n)
        start += n
        if np.linalg.norm(v) > 0:
            kept.append(d)
            means.append(v)
    return kept, (np.vstack(means) if means else np.zeros((0, rows.shape[1])))


def _plain(value: Any) -> Any:
    """``value`` with numpy scalars turned into Python ones and non-finite floats into None (JSON-safe)."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _graph(
    ctx: MeasureContext, V: np.ndarray, rule: GraphRule, name: str, what: str, *, needs_edges: bool
) -> Graph | None:
    """The graph of ``V``, or None (with a warning) when it is degenerate for this measure. The built
    graph's summary (with its ``rule_hash``) is recorded as ``f"{what}_graph"``, degenerate or not."""
    if len(V) < MIN_NODES:
        warn_degenerate(f"{name}: the {what} window has {len(V)} node(s), need {MIN_NODES}")
        return None
    g = build_graph(V, rule)
    record(ctx, f"{what}_graph", _plain(g.summary))
    if needs_edges and g.summary["graph_degenerate"]:
        warn_degenerate(f"{name}: the {what} window graph has fewer than {MIN_NODES} non-isolated nodes")
        return None
    return g


def _two_graphs(ctx: MeasureContext, name: str, rule: GraphRule, *, needs_edges: bool):
    scope, w = _scope(ctx.params), _window_days(ctx.params)
    source, item, visible = _item(ctx)
    current, previous = _windows(ctx, item, visible, scope, w)
    _, Vc = _doc_vectors(ctx, source, current)
    _, Vp = _doc_vectors(ctx, source, previous)
    gc = _graph(ctx, Vc, rule, name, "current", needs_edges=needs_edges)
    if gc is None:
        return None
    gp = _graph(ctx, Vp, rule, name, "previous", needs_edges=needs_edges)
    if gp is None:
        return None
    return gc, gp


# --- measures ----------------------------------------------------------------------------------


@measure(
    MeasureInfo(
        name="graph.spectral_distance",
        family="graph",
        algebra=(
            "L2 distance between the k smallest eigenvalues of the normalised Laplacian of the current and "
            "the previous window graphs (isolates dropped, common length)"
        ),
        stability="Weyl: each eigenvalue is 1-Lipschitz in ||dL||_2 (same non-isolated nodes)",
        references=(_REF_SPECTRAL, _REF_WEYL),
        requires_baseline="novelty.embedding",
        encoder_based=True,
    )
)
class SpectralDistance:
    PARAMS = _WINDOW | {"rule", "k"}

    def compute(self, ctx: MeasureContext) -> float:
        check_params(ctx.params, self.PARAMS, "graph.spectral_distance")
        _part(ctx.params)
        rule, k = _rule(ctx.params, DEFAULT_RULE), _int(ctx.params, "k", SPECTRUM_LENGTH)
        graphs = _two_graphs(ctx, "graph.spectral_distance", rule, needs_edges=True)
        if graphs is None:
            return NAN
        gc, gp = graphs
        return spectral_distance(laplacian_spectrum(gc.W, k), laplacian_spectrum(gp.W, k))


@measure(
    MeasureInfo(
        name="graph.betti0_distance",
        family="graph",
        algebra=(
            "L1 distance between the Betti-0 curves (components / n along a quantile filtration of the "
            "cosine matrix) of the current and the previous windows"
        ),
        stability="persistence stability (bottleneck distance at most the sup norm of the cosine change)",
        references=(_REF_PERSISTENCE,),
        requires_baseline="novelty.embedding",
        encoder_based=True,
    )
)
class BettiDistance:
    PARAMS = _WINDOW | {"rule", "quantiles"}

    def compute(self, ctx: MeasureContext) -> float:
        check_params(ctx.params, self.PARAMS, "graph.betti0_distance")
        _part(ctx.params)
        rule = _rule(ctx.params, DEFAULT_RULE)
        qs = check_quantiles(ctx.params.get("quantiles", FILTRATION_QUANTILES))
        graphs = _two_graphs(ctx, "graph.betti0_distance", rule, needs_edges=False)
        if graphs is None:
            return NAN
        gc, gp = graphs
        return betti0_distance(betti0_curve(gc.C, qs), betti0_curve(gp.C, qs))


@measure(
    MeasureInfo(
        name="graph.h0_shock",
        family="graph",
        algebra=(
            "max |difference| between the top-m single-linkage merge heights (H0 death times) of the "
            "cosine matrices of the current and the previous windows"
        ),
        stability="each merge height moves at most ||dC||_inf, so the shock moves at most 2 ||dC||_inf",
        references=(_REF_SINGLE_LINKAGE, _REF_PERSISTENCE),
        requires_baseline="novelty.embedding",
        encoder_based=True,
    )
)
class H0Shock:
    PARAMS = _WINDOW | {"rule", "m"}

    def compute(self, ctx: MeasureContext) -> float:
        check_params(ctx.params, self.PARAMS, "graph.h0_shock")
        _part(ctx.params)
        rule, m = _rule(ctx.params, DEFAULT_RULE), _int(ctx.params, "m", H0_TOP)
        graphs = _two_graphs(ctx, "graph.h0_shock", rule, needs_edges=False)
        if graphs is None:
            return NAN
        hc, hp = h0_heights(graphs[0].C), h0_heights(graphs[1].C)
        top = min(m, len(hc), len(hp))
        return float(np.max(np.abs(hc[:top] - hp[:top])))


@measure(
    MeasureInfo(
        name="subspace.novelty",
        family="subspace",
        algebra=(
            "energy share of the current window's document vectors outside the top-r subspace (uncentred "
            "second moment) of the previous window's"
        ),
        stability=(
            "Davis-Kahan: the subspace moves at most ||d(second moment)||_2 / eigengap; the eigengap is "
            "recorded in the diagnostics"
        ),
        references=(_REF_DAVIS_KAHAN,),
        requires_baseline="novelty.embedding",
        encoder_based=True,
    )
)
class SubspaceNovelty:
    """``centring="none"`` (default): unit document vectors as they are (uncentred second moment).
    ``centring="mean"``: the previous window's mean unit vector is subtracted from both windows' rows, so
    the subspace is the previous window's principal directions around its centre. The eigengap is recorded
    as ``eigengap``."""

    PARAMS = _WINDOW | {"r", "centring"}

    def compute(self, ctx: MeasureContext) -> float:
        check_params(ctx.params, self.PARAMS, "subspace.novelty")
        _part(ctx.params)
        r = _int(ctx.params, "r", None)
        centring = ctx.params.get("centring", "none")
        if centring not in SUBSPACE_CENTRINGS:
            raise _bad(f"centring must be one of {SUBSPACE_CENTRINGS}, got {centring!r}")
        scope, w = _scope(ctx.params), _window_days(ctx.params)
        source, item, visible = _item(ctx)
        current, previous = _windows(ctx, item, visible, scope, w)
        _, Vc = _doc_vectors(ctx, source, current)
        _, Vp = _doc_vectors(ctx, source, previous)
        if len(Vc) == 0 or len(Vp) < MIN_NODES:
            warn_degenerate(f"subspace.novelty: {len(Vp)} previous and {len(Vc)} current node(s)")
            return NAN
        Up = Vp / np.linalg.norm(Vp, axis=1, keepdims=True)
        Uc = Vc / np.linalg.norm(Vc, axis=1, keepdims=True)
        if centring == "mean":
            mu = Up.mean(axis=0)
            Up, Uc = Up - mu, Uc - mu
        value, gap = subspace_novelty(Up, Uc, r)
        record(ctx, "eigengap", _plain(gap))
        record(ctx, "nodes", {"current": len(Uc), "previous": len(Up)})
        return value


@measure(
    MeasureInfo(
        name="graph.residual",
        family="graph",
        algebra=(
            "x - D^-1 A x at the item's entity: x is each entity's novelty.embedding over the current "
            "window, A a point-in-time mutual k-NN network of the entities' document vectors"
        ),
        stability=(
            "linear in x for a fixed graph; the graph summary (with its rule hash) and the node count are "
            "recorded in the diagnostics"
        ),
        references=(_REF_GSP,),
        requires_baseline="novelty.embedding",
        encoder_based=True,
    )
)
class GraphResidual:
    """Entities active in the current window (every entity, the item's ``doc_type``): each contributes
    its latest document there (the item for the item's entity), its ``novelty.embedding`` (computed with
    the same view, lookups, ``part`` and ``reference``) and its document vector. Entities whose novelty is
    NaN are not nodes. NaN when the item's own novelty is NaN or the item's entity is isolated.

    With the default mutual k-NN rule (k = 10) the rule needs k < n - 1, so the value is NaN (with a
    ``[graph_degenerate]`` warning) until at least 12 entities have a non-NaN novelty in the window.
    Records ``current_graph`` (the summary) and ``nodes`` (the number of entities in the network); the
    nested novelty computations get no diagnostics sink."""

    PARAMS = _SOURCES | {"window_days", "rule", "reference"}

    def compute(self, ctx: MeasureContext) -> float:
        name = "graph.residual"
        check_params(ctx.params, self.PARAMS, name)
        _part(ctx.params)
        rule, w = _rule(ctx.params, DEFAULT_KNN_RULE), _window_days(ctx.params)
        source, item, visible = _item(ctx)
        current, _ = _windows(ctx, item, visible, "all", w)
        latest: dict[Any, Document] = {}
        for d in current:  # sorted by clock: the last one wins
            latest[d.entity] = d
        latest[item.entity] = item
        nov_params = {
            k: ctx.params[k] for k in ("text_source", "vector_source", "part", "reference") if k in ctx.params
        }
        docs, x = [], []
        for d in sorted(latest.values(), key=lambda d: d.doc_id):
            nctx = make_context(
                ctx.view,
                {"source": source, "doc_id": d.doc_id},
                nov_params,
                vectors=ctx.vectors,
                tokens=ctx.tokens,
                diagnostics=None,
            )
            v = compute("novelty.embedding", nctx)
            if not math.isnan(v):
                docs.append(d)
                x.append(v)
        if item not in docs:
            return NAN
        kept, V = _doc_vectors(ctx, source, docs)
        xs = np.array([x[docs.index(d)] for d in kept])
        if item not in kept:
            return NAN
        record(ctx, "nodes", len(kept))
        g = _graph(ctx, V, rule, name, "current", needs_edges=True)
        if g is None:
            return NAN
        return float(graph_residual(xs, g.W)[kept.index(item)])


@measure(
    MeasureInfo(
        name="graph.bridge_similarity",
        family="graph",
        algebra=(
            "highest cosine of a maximum-spanning-tree bridge path between the item document's chunks and "
            "a comparison window's chunks, cosine matrix, isolates excluded: the H0 merge height between "
            "the sets on a threshold graph; under a mutual k-NN rule a lower bound of it"
        ),
        stability=(
            "moves at most ||dC||_inf for a fixed graph (single-linkage stability); bootstrap stability "
            "measured by the runner; bridge count and set sizes recorded in the diagnostics"
        ),
        references=(_REF_MST, _REF_SINGLE_LINKAGE),
        requires_baseline="novelty.embedding",
        encoder_based=True,
    )
)
class BridgeSimilarity:
    """Nodes are chunks, not documents: the item document is one theme (its chunks of ``part``) and the
    comparison window another (all its documents' chunks). One node per document would make the item a
    single node, an isolate in most graphs, and isolates are never bridged. The graph is built under
    ``rule`` on the union of both chunk sets.

    ``against`` chooses the comparison window: ``"previous"`` (default, the previous window
    ``(t - 2w, t - w]``) or ``"current_before_item"`` (the current window's documents with a view clock
    strictly before the item's). With ``scope="all"`` a chunk graph can exceed the dense graph limit:
    ``build_graph`` then refuses it with ``[graph_too_large]``, by design (narrow the window or the scope).
    Records ``item_and_against_graph`` (the summary), ``bridge_count`` and ``set_sizes``."""

    PARAMS = _WINDOW | {"rule", "against"}

    def compute(self, ctx: MeasureContext) -> float:
        name = "graph.bridge_similarity"
        check_params(ctx.params, self.PARAMS, name)
        _part(ctx.params)
        rule = _rule(ctx.params, DEFAULT_RULE)
        scope, w = _scope(ctx.params), _window_days(ctx.params)
        against = ctx.params.get("against", "previous")
        if against not in AGAINST:
            raise _bad(f"against must be one of {AGAINST}, got {against!r}")
        source, item, visible = _item(ctx)
        current, previous = _windows(ctx, item, visible, scope, w)
        if against == "previous":
            others = previous
        else:
            clock = _clock(ctx)
            others = [d for d in current if clock(d) < clock(item)]
        mine = _doc_chunks(ctx, source, [item]).get(item.doc_id, [])
        if not mine:
            return NAN
        by_doc = _doc_chunks(ctx, source, others)
        theirs = [c for d in others for c in by_doc.get(d.doc_id, [])]
        record(ctx, "set_sizes", {"item": len(mine), "against": len(theirs)})
        if not theirs:
            warn_degenerate(f"{name}: the {against} window has no chunk")
            return NAN
        V = _lookup(ctx, [*mine, *theirs])
        g = _graph(ctx, V, rule, name, "item_and_against", needs_edges=True)
        if g is None:
            return NAN
        a = list(range(len(mine)))
        b = list(range(len(mine), len(mine) + len(theirs)))
        if ctx.diagnostics is not None:
            record(ctx, "bridge_count", _plain(bridge_count(g.C, g.W, a, b)))
        return bridge_similarity(g.C, g.W, a, b)
