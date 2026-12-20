# Methods

What each measure computes, as an algebraic object, and how it moves when its inputs move. Reports print
the same text for every measure a study uses, next to the measure's **measured** stability when the study
declares one.

## The measure contract

A measure is a pure function of a point-in-time view and two substitutable lookups:

- documents and chunks come only through the view (see [POINT_IN_TIME.md](POINT_IN_TIME.md));
- vectors come only through a vector lookup, and tokens only through a token lookup.

Because vectors and tokens go through lookups, the random-text null can rerun any measure with random
vectors and random tokens and nothing else changed (see [INFERENCE.md](INFERENCE.md)). An item's value
depends only on what was known at the item's availability time. A measure returns NaN, never zero and
never an error, when there is nothing to compare (no previous document, no chunk, a degenerate graph);
the designs count those rows. Diagnostics a measure computes beside its value (graph summaries with their
rule hash, eigengaps, bridge counts, sub-graph shares) are recorded per item in the result and summarised
over time in the report.

Each measure declares a `MeasureInfo`: its family (`baseline`, `graph`, `subspace` or `custom`), its
algebraic object, a stated stability, references, the baseline it requires among a test's controls, and
whether it is encoder-based. A graph or subspace measure in a confirmatory family needs a measured
stability of at least 0.5 (below, or unmeasured, it is audit-only: it may be read, never tested). New
measures are registered with the `@measure(MeasureInfo(...))` decorator.

**Simple first.** A graph measure must be tested with its baseline (embedding novelty) as a control, and
an encoder-based measure needs an encoder-free sibling (word counts or a point-in-time TF-IDF) on the
same target: a sophisticated measure only counts if it adds something to a simple one.

## Registered measures

This section is generated from the registry (`quant_lab.report.methods_markdown`; regenerate it with
`quant_lab.report.methods.update_methods_doc("docs/METHODS.md")`); a test keeps it in sync.

<!-- measures:start -->

### `graph.betti0_distance`

- Family: graph, encoder-based
- Requires the baseline: `novelty.embedding`
- Algebra: L1 distance between the Betti-0 curves (components / n along a quantile filtration of the cosine matrix) of the current and the previous windows
- Stability: persistence stability (bottleneck distance at most the sup norm of the cosine change)
- Parameters: `part`, `quantiles`, `rule`, `scope`, `text_source`, `vector_source`, `window_days`
- References:
  - Cohen-Steiner, D., Edelsbrunner, H. and Harer, J. (2007), Stability of persistence diagrams, Discrete & Computational Geometry 37(1), 103-120

### `graph.bridge_similarity`

- Family: graph, encoder-based
- Requires the baseline: `novelty.embedding`
- Algebra: highest cosine of a maximum-spanning-tree bridge path between the item document's chunks and a comparison window's chunks, cosine matrix, isolates excluded: the H0 merge height between the sets on a threshold graph; under a mutual k-NN rule a lower bound of it
- Stability: moves at most ||dC||_inf for a fixed graph (single-linkage stability); bootstrap stability measured by the runner; bridge count and set sizes recorded in the diagnostics
- Parameters: `against`, `part`, `rule`, `scope`, `text_source`, `vector_source`, `window_days`
- References:
  - Gower, J. C. and Ross, G. J. S. (1969), Minimum spanning trees and single linkage cluster analysis, Journal of the Royal Statistical Society C 18(1), 54-64
  - Carlsson, G. and Memoli, F. (2010), Characterization, stability and convergence of hierarchical clustering methods, Journal of Machine Learning Research 11, 1425-1470

### `graph.h0_shock`

- Family: graph, encoder-based
- Requires the baseline: `novelty.embedding`
- Algebra: max |difference| between the top-m single-linkage merge heights (H0 death times) of the cosine matrices of the current and the previous windows
- Stability: each merge height moves at most ||dC||_inf, so the shock moves at most 2 ||dC||_inf
- Parameters: `m`, `part`, `rule`, `scope`, `text_source`, `vector_source`, `window_days`
- References:
  - Carlsson, G. and Memoli, F. (2010), Characterization, stability and convergence of hierarchical clustering methods, Journal of Machine Learning Research 11, 1425-1470
  - Cohen-Steiner, D., Edelsbrunner, H. and Harer, J. (2007), Stability of persistence diagrams, Discrete & Computational Geometry 37(1), 103-120

### `graph.residual`

- Family: graph, encoder-based
- Requires the baseline: `novelty.embedding`
- Algebra: x - D^-1 A x at the item's entity: x is each entity's novelty.embedding over the current window, A a point-in-time mutual k-NN network of the entities' document vectors
- Stability: linear in x for a fixed graph; the graph summary (with its rule hash) and the node count are recorded in the diagnostics
- Parameters: `part`, `reference`, `rule`, `text_source`, `vector_source`, `window_days`
- References:
  - Shuman, D. I., Narang, S. K., Frossard, P., Ortega, A. and Vandergheynst, P. (2013), The emerging field of signal processing on graphs, IEEE Signal Processing Magazine 30(3), 83-98

### `graph.spectral_distance`

- Family: graph, encoder-based
- Requires the baseline: `novelty.embedding`
- Algebra: L2 distance between the k smallest eigenvalues of the normalised Laplacian of the current and the previous window graphs (isolates dropped, common length)
- Stability: Weyl: each eigenvalue is 1-Lipschitz in ||dL||_2 (same non-isolated nodes)
- Parameters: `k`, `part`, `rule`, `scope`, `text_source`, `vector_source`, `window_days`
- References:
  - Chung, F. R. K. (1997), Spectral Graph Theory, CBMS Regional Conference Series in Mathematics 92, American Mathematical Society
  - Weyl, H. (1912), Das asymptotische Verteilungsgesetz der Eigenwerte linearer partieller Differentialgleichungen, Mathematische Annalen 71, 441-479

### `graph.subgraph_movement`

- Family: graph, encoder-based
- Requires the baseline: `graph.subgraph_movement[selector=seed]`
- Algebra: movement z of a theme's sub-graph: spectral distance between the members' normalised-Laplacian spectra on a base of old nodes (chunks by default) and on the base plus the new nodes, against the base plus as many held-out old nodes; members are the top-q seeds by cosine to the anchor centroid, or the top-q of their truncated personalised PageRank diffusion
- Stability: a z-score (not N(0, 1); decide on the random-text null p-value) against an old-text null of B subsamples, membership recomputed in every graph; spectra follow Weyl for a fixed member set; hidden channel shares and z components are recorded in the diagnostics
- Parameters: `B`, `T`, `alpha`, `anchors`, `anchors_authored_at`, `anchors_id`, `frac`, `k`, `min_base`, `new_days`, `node_unit`, `part`, `q_mem`, `q_seed`, `rule`, `scope`, `seed`, `selector`, `text_source`, `vector_source`, `window_days`
- References:
  - Andersen, R., Chung, F. and Lang, K. (2006), Local graph partitioning using PageRank vectors, Proceedings of the 47th IEEE Symposium on Foundations of Computer Science, 475-486
  - Kloumann, I. M., Ugander, J. and Kleinberg, J. (2017), Block models and personalized PageRank, Proceedings of the National Academy of Sciences 114(1), 33-38
  - Gleich, D. F. and Seshadhri, C. (2012), Vertex neighborhoods, low conductance cuts, and good seeds for local community methods, Proceedings of the 18th ACM SIGKDD Conference, 597-605
  - Chung, F. R. K. (1997), Spectral Graph Theory, CBMS Regional Conference Series in Mathematics 92, American Mathematical Society

### `novelty.embedding`

- Family: baseline, encoder-based
- Requires the baseline: none
- Algebra: 1 - cos(mean of the unit vectors of the item's chunks of a part, the same mean for the same entity's previous document of the same type, or the one within a gap window)
- Stability: Lipschitz in the vectors (a mean of unit vectors, then a cosine)
- Parameters: `part`, `reference`, `text_source`, `vector_source`

### `novelty.terms`

- Family: baseline, encoder-free
- Requires the baseline: none
- Algebra: 1 - cos of term-count vectors of the item and its reference, vocabulary fitted on the pair only
- Stability: no look-ahead by construction: it reads only the item and its reference
- Parameters: `part`, `reference`, `text_source`, `vector_source`

### `novelty.tfidf`

- Family: baseline, encoder-free
- Requires the baseline: none
- Algebra: 1 - cos of TF-IDF vectors of the item and its reference: raw term counts times the smooth IDF ln((1 + N) / (1 + df)) + 1 over a corpus of documents
- Stability: point-in-time IDF (fit_scope='point_in_time': documents known at as_of) is truncation-invariant; fit_scope='full_sample' is deliberate look-ahead (IDF over every document, including those known after as_of) and fails truncation invariance; it exists only to show that the check catches it
- Parameters: `fit_scope`, `idf_doc_type`, `part`, `reference`, `text_source`, `vector_source`
- References:
  - Salton, G. and Buckley, C. (1988), Term-weighting approaches in automatic text retrieval, Information Processing & Management 24(5), 513-523

### `subspace.novelty`

- Family: subspace, encoder-based
- Requires the baseline: `novelty.embedding`
- Algebra: energy share of the current window's document vectors outside the top-r subspace (uncentred second moment) of the previous window's
- Stability: Davis-Kahan: the subspace moves at most ||d(second moment)||_2 / eigengap; the eigengap is recorded in the diagnostics
- Parameters: `centring`, `part`, `r`, `scope`, `text_source`, `vector_source`, `window_days`
- References:
  - Davis, C. and Kahan, W. M. (1970), The rotation of eigenvectors by a perturbation. III, SIAM Journal on Numerical Analysis 7(1), 1-46

<!-- measures:end -->

## Graph rules

The threshold that turns a similarity matrix into a graph is the main free choice on a similarity graph:
embedding cosines are anisotropic, so a small change of quantile can turn one giant component into a dust
of isolated nodes. A study therefore fixes its `GraphRule` in advance:

- `quantile` (`q`): keep cosines strictly above their `q`-quantile (default 0.97);
- `mutual_knn` (`k`): keep an edge when each node is among the other's `k` nearest neighbours (default 10);
- `fixed` (`tau`): keep cosines strictly above `tau`;
- `adaptive_cogmaps` (no parameter; the name is kept for compatibility with earlier studies): an
  adaptive quantile threshold for "maps" of themes. It tries the quantiles 0.88, 0.90, 0.92, 0.94, 0.95
  and 0.96 of the off-diagonal cosines in that order and keeps the first whose threshold is at least 0.65
  and whose graph has at least three components of two or more nodes, none holding more than 85 % of the
  nodes, so the graph shows several themes rather than one giant component or isolated dust. When no
  quantile qualifies it uses the larger of the 0.88 quantile and 0.65, and flags the fallback in the
  graph summary (`rule_fallback`). The constants are fixed and covered by the rule hash.

Before the cosines, vectors are mean-centred (default), left as they are, or centred with their top
principal directions removed. Graphs are built only through eigenmind 0.2.0 (exact pin); the
`rule_hash` covers every field and the eigenmind version, and is stored in every graph summary. Graphs
with fewer than three connected nodes are degenerate: their measures are NaN with a `graph_degenerate`
warning. Dense graphs are limited to 6,000 nodes.

`compare_rules` scores candidate rules on stability and structure only, never on an outcome: the edge
Jaccard index between the graph rebuilt on subsamples (80 % of nodes) and the full graph restricted to
the same nodes, the giant component's share, the isolates' share and the components per 100 nodes.
`quant-lab graph-rule compare` aggregates it over several vector sets.

## Measured stability

`bootstrap_stability(fn, n, B, frac)` asks: would the selection (or the per-row score) have been the
same had some rows been missing? Over subsamples of 80 % of the rows it compares the subsample's output
with the full output on the same rows: the Jaccard index for a selection, the Spearman correlation for a
score. A rule that decides each row on its own scores 1; a fixed-size top-k scores about the subsample
share; a rule that depends on the whole sample (a principal axis, a spectral embedding, a quantile)
moves with it, which is what the score measures. Below 0.5 a measure is audit-only. Selections of single
chunks are typically far below that floor and themes far above, so single-row picks
(`audit_picks`: Spectral Attention restricted to rows whose degree reaches the component's 0.25 quantile,
and Supported Diversity) are records to read, never measures.

## Reference selectors

Any measure built from a graph-based selection is compared with eigenmind's reference selectors at the
same budget: maximal marginal relevance, facility location, greedy k-DPP, farthest-first and Gaussian
diverse coverage. A study that declares a test `selection: true` must declare a sibling test for each of
the five on the same measure and target. When a selector stops early (a rank-deficient matrix, no
positive gain), its selection is completed deterministically and the completion is disclosed.

## Thematic sub-graphs and the movement score

The seeds ask the question, the graph decides the members. The seeds are the top 10 % of nodes by
relevance to a theme (their cosine to the theme's anchors); the members are the top 25 % of a truncated
personalised PageRank diffusion of the seeds (damping 0.85, 10 steps). The hidden channel is the members
at least two hops from every seed: what a keyword search would miss.

The movement score asks whether new text moved the theme's sub-graph more than old text of the same size
would have: over 10 subsamples of 80 % of the old nodes, the spectral distance between the members'
spectra on the base and on the base plus the new nodes is compared with the distance on the base plus as
many held-out old nodes; z is the standardised difference. z is not standard normal (few draws, skewed
distances): the threshold 1.645 is a reporting threshold, and a decision rests on the random-text null.
Its anchors are hand-written, so it requires `anchors_authored_at` (researcher look-ahead, see
[POINT_IN_TIME.md](POINT_IN_TIME.md)).
