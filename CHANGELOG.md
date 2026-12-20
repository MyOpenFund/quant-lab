# Changelog

## 0.1.0 (unreleased)

Phase 1: the generic, point-in-time core, tested on synthetic data only.

- **Data and point in time.** Records with two clocks (`Document`, `Chunk`, `Event`, `KnownAt`),
  bitemporal series (`SeriesFrame`), the `PointInTimeView` as the only door to data, availability rules
  (16:00 local cutoff, next session, daylight saving and early closes), truncation-invariance testing
  with truncated and adversarial future catalogs, and data snapshots.
- **Sources.** File sources for documents, series, events and embedding sets, a registry with entry
  points, and a shared point-in-time contract suite.
- **Encoders.** Encoder cards with their effective cutoff, embedding sets with hash-checked storage, and
  the `[embed]` extra for sentence-transformers.
- **Measures and graphs.** Novelty baselines (embedding, word counts, point-in-time TF-IDF); node-free
  graph measures (Laplacian spectra, Betti-0 curves, merge heights, subspace novelty, graph residual,
  bridge similarity) built through eigenmind 0.2.0 under a hashed graph rule; rule comparison, measured
  bootstrap stability and the audit-only floor, reference selectors, audit picks, thematic sub-graphs and
  the movement score.
- **Designs.** Event studies (close-to-close and event-time-aware alignment, derived trim, prior-event
  controls) and point-in-time panels (forward abnormal returns against the point-in-time universe).
- **Inference.** Partial Spearman, OLS with Newey–West, Fama–MacBeth, quantile sorts,
  Pesaran–Timmermann, the date-shift placebo, Freedman–Lane permutations, the random-text null (random
  vectors and a unigram token pool), Benjamini–Hochberg and Holm, Fisher-z power, the decision rule, and
  the `analytic_p_oversized` flag for short Newey–West series.
- **Studies.** Declarative study and pre-registration files with an analysis hash, a validator, the
  runner and its result file, the dry run on random text (null location, placebo, look-ahead and sample
  drift legs), the confirmatory gate (committed, pushed, ordered before the data snapshot, clean bound dry
  run, null size, prospective arm, anchor dates) and the gated confirmatory run.
- **Reports.** Academic reports that open with a generated plain-language box, with limitations and
  disclosures generated from the result; narratives whose numbers come from placeholders; the
  numbers-in-prose and jargon lint.
- **Command line.** `quant-lab` with `sources check`, `snapshot create|verify`, `embed`, `dryrun`, `run`
  (`--confirmatory`), `null`, `prereg check|hash`, `report`, `report lint`, `power`, `schema` and
  `graph-rule compare`; exit codes 0, 1 and 3.
- **Examples and documentation.** Two synthetic examples with a planted effect (event and panel), run
  end to end in the tests; README with the plain-language opening and the five rules;
  `docs/PUBLIC_API.md`, `docs/METHODS.md` (generated from the measure registry), `docs/POINT_IN_TIME.md`
  and `docs/INFERENCE.md`.
