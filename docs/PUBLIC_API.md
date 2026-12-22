# Public API

Everything listed here is a stable name of the 0.1 series. Anything else (modules and names starting
with an underscore, internal helpers) may change without notice. Each object's docstring is its full
reference; this page says what exists and how the parts fit.

Every error is a `QuantLabError` whose message starts with a bracketed code, for example
`[naive_datetime] ...`; `str(e) == f"[{e.code}] {e.message}"`. Recoverable conditions are
`QuantLabWarning`s with the same bracketed code. Datetimes are timezone-aware UTC everywhere: a naive
datetime is refused with `[naive_datetime]`.

## `quant_lab`

### Records and clocks

| Name | What it is |
|---|---|
| `KnownAt` | When a value became known: the instant, its kind and its basis (how the instant was established). |
| `Document` | A dated text with two clocks: `released_at` and `known_at` (a `KnownAt`). |
| `Chunk` | One paragraph of a document part, with a stable `chunk_id`. |
| `Event` | A dated event (a decision, a filing), optionally derived from a document. |
| `EntityRef` | The entity a record is about (`scheme`, `value`). |
| `SeriesFrame` | A bitemporal series table: every value carries its valid date and when it became known. |
| `AvailabilityRule` | Maps a `known_at` instant to the first trading session that may use it (16:00 local cutoff by default, then the next session). |

### Reading without hindsight

| Name | What it is |
|---|---|
| `PointInTimeView` | The only door to data: documents, chunks, series, events and vectors as known at `as_of`; `at(t, track=)` gives the view at an earlier instant (with a `tree_access_log` when tracked), `table_role` a table's declared role and `encoder_card` a vector source's card (metadata, not logged); `series_since` and `panel` are the fast incremental series reads. See [POINT_IN_TIME.md](POINT_IN_TIME.md). |
| `LookAheadError` | Raised when a read would use information not yet known. |
| `Catalog` | Named sources; `truncated(t)` and `with_future_rows(t, rng)` give the views used by the look-ahead tests. |
| `register_source` | Registers a source factory under `"<kind>.<name>"` (plugins can also use the `quant_lab.sources` entry point group). Built in: `files.documents`, `files.series`, `files.events`, `files.vectors`. |
| `build_catalog` | Builds the catalog a study's `sources` block describes; relative paths in source configs are resolved from a base folder (the study file's). |
| `DataSnapshot`, `create_snapshot`, `read_snapshot`, `verify_snapshot` | A manifest of every input a catalog reads (names, sha256, rows, latest known-at), to pin a run and re-check the data. No host path is ever written. `quant_lab.data.snapshot.catalog_fingerprint` gives the same snapshot id without writing a manifest (a backtest records it); `collect_inputs`, `inputs_snapshot_id` and `input_dict` are its pieces (the inputs, their id, one input as the manifest writes it). |

### Encoders

| Name | What it is |
|---|---|
| `EncoderCard` | Which model, which revision, and from when it may know things (training cutoff, else release date). |
| `EmbeddingSet` | Vectors aligned with chunk ids and text hashes, with the card that made them. |
| `save_embedding_set`, `load_embedding_set` | The on-disk format (`vectors.npy`, `index.parquet`, `meta.json`), hash-checked on load. |

### Measures

| Name | What it is |
|---|---|
| `measure` | Class decorator registering a measure under a `MeasureInfo`. |
| `MeasureInfo` | A measure's name, family, algebraic object, stated stability, references, required baseline and whether it is encoder-based. Reports print it; [METHODS.md](METHODS.md) lists every registered measure. |

A measure is a pure function of a point-in-time view and two substitutable lookups (vectors and tokens),
which is what lets the random-text null rerun it on noise. `quant_lab.measures` holds the registry
(`get_measure`, `list_measures`, `bind_measure`, `make_context`).

### Studies

| Name | What it is |
|---|---|
| `StudySpec`, `load_study` | The study file (`quant-lab/study/v1`): sources, design, measures, targets, controls, tests, families, decision rule, robustness. Unknown keys are refused at every level. |
| `Prereg`, `load_prereg` | The pre-registration file (`quant-lab/prereg/v1`): the study, the decision rule, power assumptions and an optional prospective arm; `analysis_hash`. |
| `run_study` | Runs a study on a catalog with a label (`exploratory`, `confirmatory`, `confirmatory-local`, `prospective`, `dryrun`) and writes `result.json`. Confirmatory labels refuse any validation problem and need the gate's record (`[ungated_confirmatory]`): use `run_confirmatory`. |
| `dry_run`, `dry_run_prereg` | The rehearsal on random text with the real market data; writes `dryrun.json` with a `clean` or `suspect` verdict. |
| `check_gate` | The pre-registration gate: ordering of registration, data snapshot and dry run, checked in git. |
| `run_confirmatory` | `check_gate`, then `run_study` with the gate's label, then the gate's and dry run's records attached to the result. |
| `Result`, `load_result` | The result file (`quant-lab/result/v1`), JSON-safe, with the plain-language box. |

### Reports

| Name | What it is |
|---|---|
| `write_report`, `render_report` | The academic report, a pure function of a result and an optional narrative; it opens with the plain-language box. |
| `lint_narrative` | Flags hand-typed numbers, placeholders outside the narrative grammar (`{{ dotted.path }}`, with an optional `num` or `pct` filter) or glued to digits, hiding places, and jargon in plain-language sections. |

`quant_lab.report` also exports `lint_markdown` (a whole document, plain parts as plain sections),
`methods_markdown` (the measures section of METHODS.md), `JARGON`, `NARRATIVE_SECTIONS` and `REPORT_FILE`.

### Errors and version

`QuantLabError`, `QuantLabWarning`, `LookAheadError` (above) and `__version__`.

## `quant_lab.stats`

Every function validates its inputs and refuses bad ones with a coded error; missing values are dropped
and counted; degenerate data gives NaN with a `reason`. Result objects have `to_dict()`.

| Name | What it is |
|---|---|
| `rank_scaled` | Ranks scaled to [0, 1]. |
| `partial_spearman`, `PartialResult` | Spearman correlation after partialling out controls (on ranks). |
| `ols_hac`, `OLSResult` | OLS with HAC standard errors; `lrv="ewc"` by default (EWC long-run variance, Student's t(ν) p), `"nw"` or `"nw_legacy"`. |
| `hac_mean`, `MeanT` | The HAC t of a mean, `lrv="ewc"` by default; results record `lrv` and `nu`. |
| `ewc_lrv`, `ewc_nu` | The EWC long-run variance (Lazarus, Lewis, Stock and Watson 2018, eq. (10)) and its number of cosine terms, ν = ⌊0.4·T^(2/3)⌋. |
| `nw_truncation` | The Newey–West truncation rule S = ⌈1.3·T^(1/2)⌉ (LLSW 2018, eq. (3)). |
| `quant_lab.stats.fixed_b`: `nw_fixed_b_p`, `load_fixed_b_table` | Fixed-b p-values of the Newey–West (Bartlett) t from the simulated table, and the table. |
| `newey_west_mean`, `default_lags` | The legacy Newey–West t of a mean (`lrv="nw_legacy"`), with `analytic_p_oversized`; the Newey–West (1994) rule-of-thumb lag count. |
| `fama_macbeth`, `FMResult` | Per-period rank regressions, mean slope with a HAC t over the periods (`lrv="ewc"` by default; at least 10 entities per period by default). |
| `quantile_sorts`, `SortResult` | Top-minus-bottom quantile spread per period with a HAC t (`lrv="ewc"` by default), overlapping windows flagged. |
| `pesaran_timmermann`, `PTResult` | Direction-of-change test. |
| `amihud_hurvich`, `PredictiveResult`, `AH_MIN_N` | The Amihud–Hurvich (2004) reduced-bias predictive slope of y_t on a persistent x_{t−1}, its SE (eq. (10)) and N(0, 1) p, two-sided and per tail; `se="ols"` (default) or `"ewc"`; `not_enough_data` when ρ̂ᶜ outside (−1, 1); at least `AH_MIN_N` = 20 pairs. |
| `ah_statistic_series` | The per-period series whose mean is the Amihud–Hurvich slope (Frisch–Waugh). |
| `shift_placebo`, `PlaceboResult`, `exclusion_mask` | The date-shift placebo for event designs. |
| `freedman_lane`, `naive_permutation`, `PermResult` | Permutation tests of one coefficient with nuisance regressors; the naive version only as a comparison. |
| `random_text_null`, `random_text_lookups`, `NullResult` | The random-text null: the whole measure pipeline rerun on random vectors and random tokens. |
| `unigram_pool` | `unigram_pool(view, text_sources) -> dict[str, int] | None`: the random-text null's unigram pool, the token counts of every chunk of the documents the view shows in those sources (`None` without a source or a token); the study runner and the backtest's random-text leg share it. |
| `benjamini_hochberg`, `holm` | Multiple-testing corrections. |
| `decide`, `DecisionRule`, `TestOutcome`, `Verdict` | The decision rule over a family of tests. |
| `power_at`, `n_required` | Fisher-z power of a (partial) correlation test, and the sample size for a target power. |
| `mde_t` | The minimum detectable effect of a t test, (t₁₋α*,ν + t_power,ν)·SE, at a corrected level α*. |
| `sidak`, `sidak_level`, `effective_n` | Šidák correction of the best of N_eff trials and its per-trial level; the effective number of trials ρ̄ + (1 − ρ̄)·M (warns `[n_eff_unreliable]` when M > T). |
| `sharpe_moments`, `SharpeMoments`, `psr`, `sharpe_se` | The non-annualised Sharpe ratio with its skewness and non-excess kurtosis; the probabilistic Sharpe ratio (Bailey and López de Prado 2012) and its standard error. |
| `deflated_sharpe`, `DSRResult`, `expected_max_sharpe`, `mde_sharpe` | The deflated Sharpe ratio (Bailey and López de Prado 2014) with the 1/T trial-variance floor and SR₀ ≥ 0; the expected maximum Sharpe SR₀; the minimum detectable Sharpe at SR₀. |
| `spec_curve` | Specification-curve summary for exploratory grids. |

See [INFERENCE.md](INFERENCE.md).

## `quant_lab.backtest`

The backtest engine (see [BACKTEST.md](BACKTEST.md)); `quant_lab` does not re-export it.

| Name | What it is |
|---|---|
| `STRATEGY_SCHEMA`, `StrategySheet` | The strategy sheet `quant-lab/strategy/v1`: one frozen, strictly validated model per variant. Its `hypothesis` (`excess_return`, `alpha`, `active_return`, `signal_link`) and `evaluation` blocks (`baselines`: `equal_weight`, `{encoder_free: {measure, measure_params}}`; `nulls`: `draws`, `kind`, `random_text`, `random_text_draws`, `time_shift`; `predictive_se`; `benchmark`; `lookahead_check`, `lookahead_cuts`; `on_bankrupt`, `ruin_level`; `equal_weight`; `net_leg`; `search`) are listed in [BACKTEST.md](BACKTEST.md#the-strategy-sheet). |
| `TimeShiftSpec`, `EqualWeightSpec`, `EW_EXPOSURE_MAX`, `NetLegSpec`, `SearchSpec` | The evaluation's parameter blocks: `evaluation.nulls.time_shift` (`min_independent` 20, `margin_sessions` 20, `max_offsets` 500, `max_offsets >= min_independent`), `evaluation.equal_weight` (`exposure`: `realised_mean`, `declared` or a number within ±`EW_EXPOSURE_MAX` (10); `cash_below` 0.05), `evaluation.net_leg` (`against`: `equal_weight`, `alpha` (needs a benchmark, else `[benchmark_missing]`) or `cash`; `exposure_threshold` 0.2), `evaluation.search` (`common_dates_session` 252, `common_dates_decision` 60). |
| `parse_sheet`, `load_sheet`, `load_sheet_raw` | Validate a sheet from a mapping or a YAML file (`${ENV}` resolved in source configs only), every problem raised at once in one `SheetError`; read a sheet file's raw mapping unvalidated (`[bad_sheet]` `unreadable`). |
| `validate_sheet`, `Validation`, `Question`, `Option` | Every error, warning and open question of a sheet (path, mapping or `StrategySheet`), with an optional catalog (else built against `base_dir`) and the `confirmatory` checks; never raises on a bad sheet. A question names its sheet field, why it matters, its options (patches of dotted paths with their consequence) and the default (see [BACKTEST.md](BACKTEST.md#validate)). `to_dict()` is deterministic. |
| `SheetError`, `SheetProblem` | `[bad_sheet]` with one problem per field: dotted path, code, message, fix. |
| `canonical_sheet`, `sheet_hash`, `booking_hash` | The hashed content (no label, description or source configs) and the sheet hash, the identity of a run's full sheet (run directory, journal, null checkpoints); the hash of the blocks that decide the booked event stream. |
| `variant_hash`, `VARIANT_HASH_EXCLUDED`, `VARIANT_REVISION` | `variant_hash(sheet) -> str`: what makes the search ledger count another trial, the sha256 of `{"revision": VARIANT_REVISION, "fields": {dotted path: value}}` over the canonical sheet's leaves that differ from their field's default, without the `VARIANT_HASH_EXCLUDED` subtrees (null and random-text draws, the time shift's `max_offsets`, baselines, `equal_weight`, look-ahead cuts, `ruin_level`, metrics). See [BACKTEST.md](BACKTEST.md#the-search-ledger). |
| `build_sheet_catalog` | Build the sheet's sources, relative paths against a base directory. |
| `Model`, `ModelInfo`, `ModelCard`, `model` | The model protocol (`fit(ctx, labels)`, `predict(ctx)`; state only through `fit`, `predict` a function of the context and the fit state), its declaration (name, version, params model, look-back and horizon in sessions, inputs, card) and the registering decorator. |
| `build_model`, `list_models`, `model_code_version` | Build a model by name, pinned version and params (registry, then `quant_lab.models` entry points; a plugin colliding with a registered name and version, named otherwise than its model, or broken is refused); list them; the code version a result records (distribution, version and always the source sha256). |
| `DecisionContext`, `InputServices`, `Prediction`, `PortfolioState` | What a model sees at a decision (view, universe, state, generator, market reader, input services: the measure cache, the variant naming the inputs, substituted vector and token lookups, and the data fingerprint the engine sets) and returns (scores, optional expected returns and uncertainty). |
| `make_context`, `validate_prediction`, `LabelSet` | Build the context a model sees at an instant (the view must be at that instant, else `[bad_context]`); check and coerce a prediction to floats (keys outside the universe, non-numbers, infinities and a `meta` that is not a mapping refused; NaN allowed); the labels passed to `fit` (empty until labels exist). |
| `MarketReader` | Total returns and returns as known at the view's instant, in the sheet's instrument conventions: print-to-print growth as the mark (actions wait for the next print, a session with no print carries the close), a margin of `BASE_MARGIN_SESSIONS` sessions read before the window; a name with no mark yet takes the class that admits it or, when several do, the one whose price series has a visible row for it (`[ambiguous_class]` when several have, NaN when none). |
| `run_backtest`, `RunOptions` | Run a sheet on a catalog: book what became known, decide, fill, at each decision of the schedule. Options: `replay` (an entry for every decision the run reaches: the prediction that replaces `predict` there, or `None` to predict; `fit` still runs; a missing decision is `[bad_replay]`), `prepared`, `stop_after` (the root view at that decision), `stop_at` (decide up to that instant and book until it; not with `stop_after`), `inputs`, `progress`, `lookahead` (run the look-ahead test after the run; default the sheet's `evaluation.lookahead_check`; a run discloses `lookahead_not_run` when it does not run, `lookahead_failed` or `lookahead_vacuous` by its result); `measure_cache` (on by default: a fresh `MeasureCache` per run unless `inputs.cache` holds one on the run's data; off discloses `measure_cache_off`; `BacktestResult.cache_stats` counts the run's hits and misses); `out_dir` writes the run directory (`RUN_FILES`, removing an earlier run's first) with its status through the run's phases, and a run that raises writes a `failed` status, then raises; an `out_dir` that is a file is `[bad_out_dir]`; `statistic` (on by default) gives a complete run `BacktestResult.statistic` (the series the search ledger stores) and, when the sheet declares a benchmark, `BacktestResult.benchmark`. Internal reruns (look-ahead, benchmark, nulls) pass `ledger=False` and `statistic=False`. `kind_of_run` (`run`, or `dryrun` for a dry run's real run) goes to the ledger entry. A run holds one BLAS thread from start to end (`threadpool_limits(1)`), as its evaluation, the look-ahead test, the null legs and the dry run do, so reruns compared exactly with it share its arithmetic. |
| `benchmark_run`, `benchmark_sheet`, `benchmark_session_flags`, `BenchmarkSessions` | The benchmark's engine run (see [BACKTEST.md](BACKTEST.md#the-benchmark)): the sheet's benchmark (`hypothesis.benchmark`, else `evaluation.benchmark`) alone in its class at zero cost, held long at gross 1 by the `constant` model from a static universe selected at `period.start` (or at its first known price), on the sheet's period, cash, schedule, execution and delisting policy, so it is booked first release as the strategy is; `[benchmark_missing]`, `[benchmark_absent]` (no price known at `period.as_of`), `[benchmark_delisted]` (the run booked a delisting), `[benchmark_never_held]`, `[benchmark_return_gap]` (a return-class session never received); with `real`, `[bad_option]` on another sheet's or a partial run and `[data_mismatch]` on other data. `benchmark_sheet(sheet, catalog=None)` is the derived sheet (with `catalog`, the one `benchmark_run` runs). `benchmark_session_flags(res)` gives a benchmark run's `BenchmarkSessions`: stale sessions, catch-up sessions, first fill and uninvested sessions, behind `counters["benchmark_stale_sessions"]` and `counters["benchmark_uninvested_sessions"]` and the disclosures `benchmark_stale_sessions` and `benchmark_held_late`. |
| `statistic_series`, `StatisticSeries`, `IC_MIN_NAMES` | The registered quantity's series (see [INFERENCE.md](INFERENCE.md#the-registered-statistic-of-a-backtest)): `quantity`, `frequency` (`session` or `decision`), `dates` (aware UTC instants: a session's close, a decision's instant), `values`, `benchmark`, `dropped` (the nonzero counts of what was left out, never filled) and `meta`; `to_frame()`. Excess return; Dimson alpha residual (mean = alpha); active return; per-decision rank IC over at least `IC_MIN_NAMES` (3) names; the Amihud-Hurvich z series on one entity. `[benchmark_missing]` for alpha or active return without the benchmark run. |
| `registered_inference`, `RegisteredInference`, `INFERENCE_MIN_N`, `NO_HYPOTHESIS` | The analytic leg: `estimate`, `se`, `t` on `estimate - threshold`, `nu` (EWC; `None` for the standard normal of Amihud-Hurvich), `p_one_sided` in the registered direction, `p_two_sided`, `n`, `method` (`ewc_mean`, `dimson_ewc`, `amihud_hurvich`), `reason` (`not_enough_data` below `INFERENCE_MIN_N` = 20 observations, the deflated Sharpe ratio's small-T gate too), `extra` (Dimson betas; `rho_c`, `phi`, `beta_ols`, `se_method` for Amihud-Hurvich) and `disclosures` (`ah_one_sided_oversized_near_unit_root`); `to_dict()`. A run without a hypothesis registers `NO_HYPOTHESIS` (excess return, `greater`, 0). |
| `series_disclosures` | What a statistic series discloses: `ic_delisting_return` when a scored name's next-period return ends in the delisting policy's return (the engine adds it to the run's disclosures, `registered_inference` to its own). |
| `benchmark_risk` | Beta (plain and Dimson) and the Pearson correlation of the strategy's and the benchmark's attribution returns, on the paired observations. |
| `booked_entity_returns`, `next_period_returns` | Sessions x entities: the first-release growths the run booked for each entity, placed as the attribution curve places them, as returns (NaN where nothing is booked); decisions x entities: their compounding from the session after decision d's first tradable session to the next decision's (the last decision to the run's last session), a name's window starting at its first print on or after the fill session; the delisting policy's long return booked once per name, in the window holding the delisting close (later windows NaN); NaN when its prints stop with no delisting; counts in `attrs` (`return_spans_fill`, `delisted`, `after_delisting`, `partial_window`). |
| `lookahead_test`, `stratified_cuts` | The look-ahead test of a run (see [BACKTEST.md](BACKTEST.md#the-look-ahead-test)): at `k` cuts drawn among the informative decisions, one per block of `np.array_split` (all when `k` is at least their count), plus `extra` ones, rerun up to the cut on the catalog truncated there and on the catalog with future rows injected (vector sources wrapped alike), replaying the earlier predictions with a fresh model and a cold cache, and once more through the cut to an instant inside its interval on data truncated there; prediction and target at the cut, fit states, decision equities and universes up to it, the held weights at it, and the booking curve and trades must be equal. `run_backtest` calls it when `lookahead` is on. `workers` (default 1) tests the cuts in the null runner's process pool, the report independent of it; `progress(done, total)` counts reruns (by 3 per finished cut with workers). |
| `LookaheadReport`, `LookaheadFailure` | Its result: `status` (`passed`, `failed`, `vacuous` when no tested decision was informative, `not_run`), the decisions tested, how many were informative, the run's decision count and the failures (decision, variant `truncated` or `future`, field `prediction`, `target`, `fit`, `equity`, `universe`, `booking_curve`, `trades` or `error`, detail); `to_dict()` and `box_text()` ("look-ahead test passed on k of D decisions"). `BacktestResult.lookahead` holds it. |
| `BacktestResult` | A run: identity (sheet hash, data fingerprint, decisions), per-decision intervals, lines, the journal, predictions, targets and equity, the booking curve (its last point at the root's instant), the equity frame (booking, attribution, cash return, exposures per session; floored at the bankruptcy session under `on_bankrupt: stop`), `bankruptcy` and `ruin` (or `None`), counters, disclosures, ex-post metadata, its `PreparedRun` and its look-ahead report (`lookahead`). Its journal is built on first access from copies taken when the run ended, so editing the result (or `dataclasses.replace`) never changes it. `result` (the `StrategyResult`, whose journal hash is the last hash of `journal`), `first_release` (the first-release curve) and `result_equity()` (the equity frame with it, as `equity.parquet` holds it) are built on first access too. |
| `STRATEGY_RESULT_SCHEMA`, `StrategyResult`, `load_strategy_result` | The exploratory result `quant-lab/backtest-result/v1` (see [BACKTEST.md](BACKTEST.md#the-result-and-the-run-directory)): identity (run id, created at, sheet, data fingerprint), model (params, code version, card), environment, seeds, encoders, period, metrics, inference (EWC t of the mean excess return, both Sharpe ratios), `card_split` (before and after the model card's training cutoff or the encoder's effective cutoff), curves (booking, attribution, their gap, the first-release gap, the sha256 of `equity.parquet`), the look-ahead report, the journal (last hash, lines, check), diagnostics, disclosures, ex-post metadata, warnings, licences and the plain box ("indication, not a test"). Strict (`extra="forbid"`, no NaN: missing numbers are `None`); no host or absolute path. `load_strategy_result` reads `result.json` (`[bad_result]`). |
| `LEDGER_SCHEMA`, `SearchLedger`, `LedgerEntry`, `resolve_ledger` | The search ledger `quant-lab/ledger/v1` (see [BACKTEST.md](BACKTEST.md#the-search-ledger)): a directory (`RunOptions.ledger`, else `QUANT_LAB_LEDGER`, else `~/.quant-lab/ledger/`) of hash-chained entries written under an exclusive lock (`[ledger_locked]` after 30 s). `start(sheet, data_fingerprint=, model_code_version=, kind_of_run=)` returns the run id; `complete(run_id, returns=, statistic=)` stores the attribution returns and the statistic series; `fail(run_id, error_code)`; `entries()`. Entries are `start`, `complete` or `fail` (`[ledger_unknown_run]`, `[ledger_run_closed]`, `[ledger_corrupt]`, `[ledger_partial_line_valid]`, `[ledger_lock_unsupported]`, `[ledger_unwritable]`); a start records `replay_sha256`, `stop_after`, `stop_at` and `prepared`. A recorded replay discloses `replayed_run_recorded`, a ledger other than the shared one `private_ledger`. `run_backtest` records every run unless `RunOptions(ledger=False)` (disclosed `not_recorded`); `BacktestResult.ledger` holds `run_id`, `recorded` and `prefix_hash`. |
| `check_ledger`, `LedgerCheck` | Check a ledger: the chain, completions after their start, the series files against their sha256, orphan series files, a partial last line left by an interrupted write, and with `expect_hash` (a result's `prefix_hash`) that the hash is in the chain, which alone catches a full rewrite (`ok`, `chain`, `series_hashes`, `orphan_series`, `expect_found`, `n_entries`, `first_at`, `detail`). The lines are read under the lock and the files hashed after it. |
| `search_counts`, `SearchCounts`, `ledger_prefix` | Runs (start entries) and variants (distinct `variant_key`: variant hash, else the sheet hash of an entry written before it, data fingerprint, model code version and replay hash) in the whole ledger and in the sheet's family (`quant_lab.backtest.search.effective_family`: its `family`, else its sheet id under `search.FAMILY_DEFAULT = "id"`, else the whole ledger), runs killed or failed, the first entry's date; the ledger up to a run's completion entry, on which a run's counts are computed (`[ledger_run_not_complete]`). |
| `effective_trials`, `TrialSet` | The trials behind a run's correction, on its prefix and within its family: N, the comparable variants, ρ̄ of their statistic series over pairs with at least 252 common dates (one matrix product, clipped to [0, 1]), `n_measured` (the variants in a qualifying pair), N_eff (the unmeasured variants independent), `n_eff_unreliable`, the trial-Sharpe variance from the chained entries and the non-comparable variants by reason; the prefix's chain is verified first (`[ledger_chain_broken]`, `[ledger_sheet_mismatch]`). |
| `run_null`, `NullReport`, `NullDraw`, `NULL_STATISTIC`, `NULL_START_METHOD`, `NULL_CHECKPOINT_SCHEMA`, `NULL_DRAW_SCHEMA`, `NULL_REVISION` (in `nulls`) | The null leg of a complete run (see [BACKTEST.md](BACKTEST.md#nulls)): `run_null(sheet, catalog, real, *, kind, draws=None, workers=1, progress=None, checkpoint=None, out_dir=None, shared_cache=None, lock_held=False)`, `kind` `relabel` (`draws` draws, seeded by index), `random_text` (`draws` draws) or `time_shift` (every offset in `[g, T_d - g]` a draw labelled `offset:<o>`, `draws` left unset; fewer than `TIME_SHIFT_MIN_INDEPENDENT` independent shifts, offsets or offsets with a finite t give `not_enough_data`; `p` from the enumeration, `mc_se` None). A strategy-return quantity reruns construction and accounting per draw (the null predictions replayed through `real.prepared`, as internal runs: `ledger=False`, `statistic=False`, no look-ahead test, a fresh measure cache, nothing written); `signal_link` needs no rerun (the rank IC of the null scores on the real next-period returns; for the time shift on one entity, the Amihud-Hurvich t of the shifted score path). The statistic is the registered HAR t (`NULL_STATISTIC = "t"`), the estimate stored beside it. `NullReport`: `kind`, `status` (`done`, `not_run`, `refused`, `not_enough_data`), `draws`, `n_used`, `n_nan`, `observed`, `observed_gross`, `p` (Phipson-Smyth, the registered direction's tail), `p_gross`, `mc_se`, `tail`, `real_turnover`, `null_turnover_mean`, `n_independent` (the time shift's `T_d // g`), `seconds`, `workers`, `reruns`, `disclosures` (`timing_not_tested`, `relabel_identity_decisions`, `null_p_floor_above_level`, `null_gross_from_net`, `null_net_anticonservative` (the null's turnover makes the net p anti-conservative in the registered direction: not to be trusted pending a ruling, and `combined_null_p` gives NaN), `null_net_conservative` (the other side), `null_skips_differ`, `null_draws_nan`; for the time shift `stationarity_assumed`, `shift_span`, `shift_mask_differs`, `shift_nan_cells`, `shift_too_few_finite`), `details` (the time shift's `shift_mask_differs`, `shift_nan_cells`, `shift_nan_share`), `draws_detail` (`NullDraw`: `draw`, `label`, `statistic`, `estimate`, `statistic_gross`, `turnover`, `skipped_differ`, `same_as_real`, `seconds`, the last outside equality); `to_dict()`. `kind="random_text"`: one internal run per draw on `random_text_inputs` (predictions recomputed, booking through `real.prepared`); a sheet without the leg is `not_run` (`random_text_not_applicable`, `random_text_off`); a draw equal to the real run at every decision refuses the leg (`status="refused"`, `null_identity`); a text model naming no `text_source` or `vector_source` is `[random_text_no_source]`; with `out_dir`, the earlier status is restored at the end and a raising draw writes `failed`. `workers > 1` runs a process pool (`NULL_START_METHOD`: fork on Linux, spawn elsewhere), the draws independent of `workers`; `checkpoint` (or `out_dir/nulls/<kind>.jsonl`) keeps a `quant-lab/backtest-null-checkpoint/v1` head and one `quant-lab/null-draw/v1` line per finished draw, and a rerun reuses them; with `out_dir` the random-text draws write the status phase `random_text` (the head bound to the sheet, data, model code, real predictions, map, null, observed value, `NULL_REVISION` and numpy's version; `[bad_checkpoint]` otherwise, on a cut head, bytes that are not UTF-8, a malformed draw line, an unreadable line before the last or a draw written twice with other values; the file is checked whole before a torn tail is healed). A relabelling that is the identity (one entity, or every decision with fewer than `RELABEL_MIN_SCORED` scored names) is `status="refused"` with `null_identity`; a non-zero threshold is disclosed (`null_tests_zero_not_threshold`); with `out_dir` the leg holds `jobs.run_lock` unless `lock_held=True` (taken on trust); a `checkpoint` without `out_dir` takes no lock; forked workers do not keep the lock and exit when their parent dies. Refused: `[not_yet_supported]` (another kind), `[bad_option]`. |
| `needs_random_text`, `random_text_inputs`, `RANDOM_TEXT_INPUTS`, `combined_null_p` | The random-text leg: `needs_random_text(sheet)` (the model's `ModelInfo.inputs` include one of `RANDOM_TEXT_INPUTS`, `documents` or `vectors`, and `evaluation.nulls.random_text` is not `off`); `random_text_inputs(sheet, catalog, draw) -> InputServices` (draw `draw`'s random vectors and tokens from `random_text_lookups(sheet.seed, draw)`, the vector source's dimension and `unigram_pool` of the model's text sources at `period.as_of`, variant `random-text:<draw>`, no cache); `combined_null_p(*reports)` (both legs must pass: the largest p of the legs run, NaN when a leg was refused or had no data, or discloses `null_net_anticonservative`, pending a ruling on the fallback to gross). |
| `shift_gap`, `ShiftGap`, `shift_offsets`, `shift_predictions`, `TIME_SHIFT_MARGIN_SESSIONS`, `TIME_SHIFT_EXTRA_PERIODS`, `TIME_SHIFT_MIN_INDEPENDENT` | The time-shift null's pieces (see [BACKTEST.md](BACKTEST.md#nulls)): `shift_gap(sheet, real)` gives `ShiftGap(g_sessions, g_decisions, sessions_per_decision)` with `g_sessions` the model's lookback plus horizon plus `TIME_SHIFT_MARGIN_SESSIONS` (20), `sessions_per_decision` the median count of sessions between decision sessions and `g_decisions` its rounded-up ratio, at least 1, plus `TIME_SHIFT_EXTRA_PERIODS` (1, the statistic's own return window); `shift_offsets(g, t_d)` is `range(g, t_d - g + 1)`; `shift_predictions(real, offset)` the circularly shifted predictions over the scored span (a replay keyed by decision: a name absent at the source decision gets NaN, a skipped real decision maps to `Prediction({})`, a decision outside the span keeps its real prediction). |
| `relabel_predictions`, `relabel_step`, `RELABEL_MAP`, `RELABEL_MIN_SCORED`, `null_p_floor`, `NULL_LEVEL` | The relabelling null's predictions of a draw (a replay keyed by decision; a skipped real decision maps to `Prediction({})`) and one decision's donor map (`relabel_step(scored, rank, image=None)`: with `image`, the `first_return` map, each scored receiver's first return along its cycle of the global permutation; without, the `circular` map, each name in `rank` order taking the next one's score; `[bad_option]` for an `image` that is not a permutation covering `scored`, or a scored name without a rank). `RELABEL_MAP` picks the map (`first_return` by default, or `circular`). An approximate floor of the null's p, `1/K + 1/(1 + draws)` with n the median scored names a decision (over the decisions with a scored name) and K its maps (n!, or (n − 1)! circular orders), and the level below which it must reach (`null_p_floor_above_level` otherwise). Each decision's null scores are a permutation of its real scores with the real NaN mask. |
| `gross_returns` | Per session: the net attribution return plus that session's trading costs over the previous attribution equity (the null's gross statistic; not a zero-cost rerun). 0 after a bankruptcy under `on_bankrupt: stop`. |
| `Bankruptcy`, `Ruin`, `bankruptcy_row`, `ruin_row`, `floor_equity` | Bankruptcy and the ruin flag (module `quant_lab.backtest.ruin`; see [BACKTEST.md](BACKTEST.md#bankruptcy)): `bankruptcy_row(attribution) -> int \| None` (the first row at or below zero), `ruin_row(attribution, initial, level) -> int \| None` (the first row at or below `(1 - level)` of the running peak from the initial equity; `None` when `level` is 0), `floor_equity(eq, row)` (a copy with the attribution 0 from `row`, its return -1 at `row` and 0 after). `BacktestResult.bankruptcy` is a `Bankruptcy(row, session, mode, raw_final_attribution, raw_min_attribution)` or `None`; `BacktestResult.ruin` a `Ruin(row, session, drawdown, level)` or `None`. |
| `evaluate`, `Evaluation`, `run_baseline`, `BaselineResult`, `required_baselines` | The evaluation of a complete run (see [BACKTEST.md](BACKTEST.md#evaluation)): `evaluate(sheet, catalog, real, *, workers=1, out_dir=None, progress=None) -> Evaluation` with `registered` (`RegisteredInference`), `risk` (`benchmark_risk`, or `None` without a benchmark), `search` (`counts`, `trials` on the run's ledger prefix, `correction` `dsr`, `sidak` or `none`, `corrected_p`, `dsr` (`DSRResult`), `ledger_check`, `by_quantity`, `n_eff`), `baselines` (`BaselineResult`), `nulls` (`main`, `random_text`: `NullReport` or `None`), `mde` (per quantity: `value`, `units`, `level`, `power`, `se` (`se_sharpe` in the Sharpe form), `nu`, `method`, `sided`, `reason`), `decision` (the rule's components, `verdict` None), `disclosures`, `warnings`, `degraded`, `to_dict()`; `progress(phase, done, total)`. `BacktestResult.evaluation` is the same, lazy (or computed during a run with `out_dir`; `None` for a cut run). `run_baseline(sheet, catalog, real, which, *, benchmark=None) -> BaselineResult(name, metrics, registered, sheet_hash, reused_prepared, note)` (`benchmark`: a benchmark run already made), `which` `equal_weight`, `encoder_free` (both through `real.prepared`) or `benchmark`. `required_baselines(sheet, real=None)` the baselines a run should report. The module is `quant_lab.backtest.evaluate` (the package's `evaluate` is the function: import the module with `importlib`). |
| `dry_run_sheet`, `BacktestDryRun`, `dry_run_verdict`, `DEFAULT_CRITERIA`, `DRYRUN_SCHEMA` | The dry run of a sheet (see [BACKTEST.md](BACKTEST.md#the-dry-run)): `dry_run_sheet(sheet, catalog, out_dir, *, sheet_path, workers=1, lookahead_cuts=20, fast_path_draws=3, random_text_draws=20, null_draws=None, z_location=3.29, min_finite_draws=20, ledger=None) -> BacktestDryRun` writes the real run into `out_dir/run/` (recorded in the search ledger as `kind_of_run: "dryrun"`) and `out_dir/dryrun.json` (`quant-lab/backtest-dryrun/v1`), with `out_dir/status.json` through `dryrun_run`, `dryrun_lookahead`, `dryrun_nulls`, `dryrun_journal` and `done`. `BacktestDryRun`: `sheet_hash`, `data_fingerprint`, `criteria`, `legs` (`lookahead`, `journal`, `null_fast_path`, `random_text_effect`: `status` `pass`, `fail` or `not_applicable`, `causes`, `detail` and the leg's fields; `null_inputs`: `status` `info`, information only), `verdict` (`clean` or `suspect`), `failing` (`"<leg>: <code> (<detail>)"` per cause), `seed`, `created_at`, `timings`, `ledger` (`recorded`, `run_id`, `kind_of_run`); `to_dict()`. `dry_run_verdict(legs)` is the verdict rule (`[bad_dryrun]` on a missing leg, an unknown status or a failure without a cause). `DEFAULT_CRITERIA`: the criteria a gate compares a dry run's with (fewer cuts or draws, or a larger `z_location`, weaken it). Refused: `[bad_option]`, `[run_in_progress]`, `[bad_out_dir]`. |
| `performance_metrics` | The metrics of an equity frame on its attribution curve: CAGR, volatility, Sharpe (naive and Lo with the EWC long-run variance), Sortino, max drawdown, Calmar, hit rate, turnover (one-way per decision and annualised, from the journal's turnover), mean gross and net exposure, costs, financing, borrow and interest over the initial equity; `None` where undefined (a flat curve, one session, a non-positive equity for CAGR). |
| `RUN_FILES`, `STATUS_SCHEMA`, `write_status`, `read_status` | The run directory (`status.json`, `journal.jsonl`, `result.json`, `equity.parquet`, `sheet.yaml`) and its status `quant-lab/backtest-status/v1` (state, phase, done, total, error, updated at; progress only, never P&L), written atomically (a temporary file, then `os.replace`); `[bad_status]` on a bad state or an unreadable file. |
| `explain_sheet`, `Explanation`, `EXPLAIN_SILENT`, `HYPOTHESIS_TEMPLATES` | The deterministic plain-language restatement of a sheet (see [BACKTEST.md](BACKTEST.md#explain-and-the-schemas)): it reads only the sheet; `Explanation` has `text`, `sections` (block and sentences, in a fixed order), `defaults_applied` (dotted paths, and `costs`) and `hypothesis_sentence` (from `HYPOTHESIS_TEMPLATES`), and `to_dict()`; every canonical field is stated except `EXPLAIN_SILENT`. |
| `strategy_schemas` | The JSON schemas `quant-lab/strategy/v1` (descriptions on every property, examples that parse), `quant-lab/backtest-result/v1` and `quant-lab/journal/v1`, each with its name as `$id`. |
| `JOURNAL_SCHEMA`, `JournalLine` | One line of `journal.jsonl` (`quant-lab/journal/v1`) per decision: the decision (instant, view), its reads (per source the newest observation clock, child views included; system-knowledge tables listed apart; the access-log fingerprint; the age of the newest price read; the age of the newest mark booked), universe (count, hash, names up to 500), refit, model and state fingerprint, `replayed`, prediction (hash, count, NaN count, top and bottom 5), target, equity, exposure, turnover, skip; then its interval: trades, cancelled orders, cash legs, each position held or stepped as start, steps and end, the growths, the end equity; and `prev_hash`, `hash`. Lines validate strictly (construction, assignment, read); required floats are finite (`[journal_not_finite]`; other invalid values `[journal_invalid]`). `BacktestResult.journal` builds the lines on first access. |
| `journal_genesis`, `line_hash`, `write_journal`, `read_journal` | The chain: the first `prev_hash` binds the sheet hash and the data fingerprint; a line's hash is the sha256 of its canonical JSON without `hash` (sorted keys, no whitespace, an optional NaN as null, UTC ISO datetimes to the microsecond). Write and read JSONL (`[bad_journal]` names an unreadable or loosely typed line). |
| `check_journal_lines`, `JournalCheck`, `CheckItem` | The check without data: `chain`, `monotone_decisions`, `reads_before_decision`, `universe_and_prediction`, `fills_after_decisions`, `weights_reconcile`, `positions_recompute`, `cash_recomputes`, `equity_recomputes`, `last_hash_bound`; each with `ok` and a detail naming the failing lines. It certifies bookkeeping, not the absence of look-ahead. |
| `check_journal` | Check a run directory (`journal.jsonl`, the hashes bound in `result.json`): `check_journal_lines` with the genesis and last hash; with `with_data=True` and the run's `sheet_path`, also `growths_rederived`, `fills_rederived`, `delistings_rederived`, `decisions_on_schedule` and `max_known_at_le_decision` through the reference path (`data_dir` resolves the sheet's data elsewhere; a null `last_hash` binds only an empty journal) (`[sheet_required]`, `[sheet_mismatch]`, `[data_mismatch]`, `[bad_run_dir]`, `[run_not_completed]` when its `status.json` is not `completed`; `sheet_bound` and `equity_bound` bind `sheet.yaml` and `equity.parquet` to the result; see [BACKTEST.md](BACKTEST.md#the-check-with-data)). |
| `reference_growths`, `reference_fill`, `ReferenceFill` | The independent reference path the check with data uses: the marks and growths of a line's interval re-derived from the rows by their own rule, and the fill `(session, fill_at, observed_at, price)` of a trade's order by a scan for the first row that meets the fill rule (`None` when none does); a re-based series is `[rebased_series]`. |
| `PreparedRun` | The event stream of a run per booking window, with the universes, the entity classes and the tracker counts it produced: a rerun on the same data and booking skips reading and classifying rows (`[prepared_mismatch]` otherwise, or when it stops before the rerun's last decision). |
| `check_model` | The public contract suite: at each instant, the whole prediction is truncation invariant (fresh model and input services per variant, never a `MeasureCache`) and valid; a model whose params have `evaluate_at` predicts the same with `document` and `decision`; a valid predict on random prices; no instant or a prediction with no finite score anywhere is refused. |
| `MeasureCache`, `MeasureKey` | The per-run measure cache (see [BACKTEST.md](BACKTEST.md#measure_score-and-the-measure-cache)): `MeasureCache(data_fingerprint)` with `get_or_compute(key, fn, view=)` (with the view at the key's instant, a hit re-logs the reads that computed the value), `stats` (`hits`, `misses`), `keys()` and `poison(key, value)` for tests (a key it holds); a key on another fingerprint is `[cache_fingerprint_mismatch]`. `MeasureKey` is (measure, params hash, rule hash, card hash, data fingerprint, source, doc id, `eval_at`, variant, basis, `strict_encoder`). The built-in `measure_score` model uses it. |

## `quant_lab.graph`

| Name | What it is |
|---|---|
| `GraphRule` | A frozen, hashed description of how a graph is built: `quantile` (keep cosines above their `q`-quantile), `mutual_knn` (mutual `k` nearest neighbours), `fixed` (above `tau`), `adaptive_cogmaps` (the first quantile from 0.88 to 0.96 giving at least three components of two or more nodes, none above 85 % of the nodes, with a threshold of at least 0.65, else a flagged fallback; see [METHODS.md](METHODS.md)); centring before the cosines. |
| `Graph`, `build_graph` | Builds a graph from vectors through eigenmind under a rule; the summary carries the `rule_hash`. |
| `mutual_knn`, `quantile_graph` | Shorthands: `build_graph` with `GraphRule(rule="mutual_knn", k=10)` or `GraphRule(rule="quantile", q=0.97)` (defaults from the parameters register). |
| `mutual_knn_rowwise` | Mutual k-NN neighbours of selected rows of a cosine matrix. |
| `compare_rules` | Scores candidate rules on stability and structure only (no outcome). |
| `normalized_laplacian`, `laplacian_spectrum`, `spectral_distance` | Spectra of graphs and their distance. |
| `betti0_curve`, `betti0_distance`, `h0_heights` | Connected components along a filtration, and single-linkage merge heights. |
| `subspace_novelty` | Energy of new vectors outside the previous window's principal subspace. |
| `graph_residual` | A signal minus its graph average (high-pass). |
| `bridge_count`, `bridge_similarity` | Bridges between two sets of nodes on a spanning tree. |
| `bootstrap_stability`, `bootstrap_stability_details`, `is_audit_only`, `AUDIT_ONLY_FLOOR` | Measured stability under resampling; below 0.5 a measure is audit-only. |
| `REFERENCE_SELECTORS`, `select_reference`, `select_reference_details` | eigenmind's reference selectors, the comparators any graph-based selection must beat at the same budget. |
| `audit_picks`, `VERTEX_MIN_DEGREE_QUANTILE` | Rows to read, never to measure. |
| `seed_members`, `diffusion_members`, `hidden_members` | Thematic sub-graphs: seeds, diffusion members and the hidden channel. |
| `movement_score`, `movement_details`, `MOVEMENT_THRESHOLD` | Did new text move a theme's sub-graph more than old text would have? |

See [METHODS.md](METHODS.md).

## Files

| File | Schema | Written by |
|---|---|---|
| `study.yaml` | `quant-lab/study/v1` | you |
| `prereg.yaml` | `quant-lab/prereg/v1` | you |
| `dryrun.json` | `quant-lab/dryrun/v1` | `dry_run`, `quant-lab dryrun` |
| `snapshot/manifest.json` | `quant-lab/snapshot/v1` | `create_snapshot`, `quant-lab snapshot create` |
| `result.json` | `quant-lab/result/v1` | `run_study`, `quant-lab run` |
| `report.md` | | `write_report`, `quant-lab report` |
| `strategy.yaml` | `quant-lab/strategy/v1` | you (`load_sheet`) |
| `journal.jsonl` | `quant-lab/journal/v1` | `run_backtest` with `out_dir`, `quant-lab backtest run` |
| `result.json` (run directory) | `quant-lab/backtest-result/v1` | `run_backtest` with `out_dir`, `quant-lab backtest run` |
| `status.json` | `quant-lab/backtest-status/v1` | `run_backtest` with `out_dir` (`write_status`), read by `quant-lab backtest status` |
| `equity.parquet` | | `run_backtest` with `out_dir`: per session the booking and attribution equity, attribution and cash returns, exposures and the first-release curve |
| `entries.jsonl` (search ledger) | `quant-lab/ledger/v1` | `run_backtest` (`SearchLedger`): one hash-chained entry per run start, completion or failure |
| `series/<run_id>.parquet` (search ledger) | | `run_backtest` (`SearchLedger.complete`): `date`, `attribution_return`, `statistic` |
| `ledger.lock` (search ledger) | | `SearchLedger`: the exclusive lock every read and write takes (`[ledger_locked]` after 30 s) |
| `entries.partial-<instant>` (search ledger) | | `SearchLedger`: an interrupted last line, moved aside by the next write (its run counts as killed) |
| `nulls/<kind>.jsonl` (run directory) | `quant-lab/null-checkpoint/v1` head, then `quant-lab/null-draw/v1` lines | `evaluate`, `run_null` with `out_dir` or `checkpoint`: one line per finished draw or offset, reused on resume |
| `nulls/<kind>.stale.jsonl` (run directory) | as above | `evaluate`: a checkpoint of another sheet, data, model code or null, moved aside (`null_checkpoint_discarded`) |
| `sheet.yaml` (run directory) | `quant-lab/strategy/v1` | `run_backtest` with `out_dir`: the sheet as hashed |
| `dryrun.json` (backtest dry run) | `quant-lab/backtest-dryrun/v1` | `dry_run_sheet`: the legs, the verdict and the criteria of a sheet's dry run; its real run in `run/` beside it |

`quant-lab schema` prints the JSON schemas of the study, pre-registration and result files and the three
strategy backtest schemas, each with its schema id as `$id` (`quant-lab/study/v1`, `quant-lab/prereg/v1`,
`quant-lab/result/v1`; `quant-lab schema strategy`: `quant-lab/strategy/v1`, `quant-lab/backtest-result/v1`,
`quant-lab/journal/v1`). A backtest run
directory (`runs/backtest/<sheet id>/` by default) holds `status.json`, `journal.jsonl`, `result.json`,
`equity.parquet`, `sheet.yaml` and, when null legs ran, `nulls/`; see
[BACKTEST.md](BACKTEST.md#the-result-and-the-run-directory). The search ledger (`~/.quant-lab/ledger/` unless
`QUANT_LAB_LEDGER` or `RunOptions.ledger` names another) holds `entries.jsonl`, `series/` and `ledger.lock`; see
[BACKTEST.md](BACKTEST.md#the-search-ledger).

Source configs in a study take host paths through `${ENV}` placeholders or paths relative to the study
file; neither reaches the analysis hash or the result. Results name sources by their catalog names and
data inputs by file names only.

## Command line

`quant-lab <command> --help` gives every option. A study or pre-registration argument may be a file or a
folder (its `prereg.yaml`, else its `study.yaml`).

| Command | Does |
|---|---|
| `sources check STUDY` | Builds every source, lists refused rows, reads each through the point-in-time view; JSON summary. |
| `snapshot create STUDY` / `snapshot verify STUDY` | Writes `snapshot/manifest.json`, or checks the sources against it. |
| `embed STUDY --source NAME --card CARD --out DIR` | Embeds a text source with the model of an encoder card (needs the `[embed]` extra). |
| `dryrun STUDY` or `dryrun PREREG` | The rehearsal on random text; writes `dryrun/dryrun.json`. With a pre-registration it is bound to it, as the gate requires. |
| `run STUDY` | Exploratory run into `runs/exploratory/`. |
| `run PREREG --confirmatory` | The gate (`snapshot/`, `dryrun/dryrun.json` by default), then the run into `runs/confirmatory/`; `--allow-unpushed` labels it `confirmatory-local`. |
| `null STUDY --draws N` | The random-text null of every test (resumable from its checkpoints, `--workers` threads); JSON summary. |
| `prereg check PREREG` / `prereg hash PREREG` | The gate without the run / the analysis hash. |
| `report RESULT [--narrative FILE]` / `report lint FILE [--plain]` | The academic report / the numbers-in-prose lint. |
| `power` | `--effect R --n N` (power), `--effect R --target P` (sample size), or `--prereg PREREG`. |
| `schema [study\|prereg\|result\|strategy]` | JSON schemas (`strategy`: `strategy_schemas()`, the sheet, backtest result and journal line; bare: every one). |
| `backtest run SHEET [--out DIR] [--no-lookahead] [--ledger PATH\|off] [--workers N]` | Runs a strategy sheet into a run directory (default `runs/backtest/<sheet id>/` next to the sheet), checks the written journal and prints a JSON summary (run directory, files, state, run id, sheet id and hash, data fingerprint, decisions, look-ahead status and box, journal check, answer, final curves, search ledger `{dir, recorded, prefix_hash}`, warning and disclosure codes). `--ledger PATH` records the run in that search ledger (`private_ledger` disclosed), `--ledger off` records nothing (`not_recorded`); the default is `QUANT_LAB_LEDGER`, else `~/.quant-lab/ledger/`. `--workers N` (at least 1) is `RunOptions.workers` for the null draws, default `min(4, os.cpu_count())` (the library's is 1); the summary also gives `workers` and `not_enough_data`. Exit 1 after writing on `[lookahead_failed]` or `[journal_check_failed]`; exit 3 after writing, with `[degraded_data]` on stderr, when the decision lists `not_enough_data` (exploratory runs included); a vacuous look-ahead test exits 0 with a warning. A run first removes an earlier run's files from the directory; an error before the run starts, with the directory known, writes a `failed` status there; an unexpected exception is `[run_failed]` (paths scrubbed); `--out` on a file, a directory holding run files without a quant-lab status, or an input sheet among the run files is `[bad_out_dir]`; a second run into a directory being written is `[run_in_progress]`. |
| `backtest validate SHEET [--confirmatory] [--json]` | `validate_sheet` (with the data checks on the sources the sheet names) as JSON: `ok`, `confirmatory`, `checked_catalog`, `errors` and `warnings` (`{path, code, message, fix}`), `questions` (`{id, field, question, why, options, default, default_consequence}`). Exit 0 with warnings or questions only; exit 1 with `[sheet_invalid]` after printing the JSON when there is an error. |
| `backtest dryrun SHEET [--out DIR] [--workers N] [--ledger PATH\|off] [--json]` | `dry_run_sheet` with the default criteria into `DIR` (default `runs/dryrun/<sheet id>/` next to the sheet; `--workers` default `min(4, CPU count)`; `--ledger` the real run's search ledger, as for `run`); prints `dir`, `files`, `sheet`, `data_fingerprint`, `verdict`, `failing`, `legs` (statuses), `criteria`, `workers`, `not_enough_data`, `ledger` (`recorded`, `run_id`, `kind_of_run`, `dir`), `timings`. A `DIR` holding a run's files beside its status is `[bad_out_dir]`. Exit 1 with `[dryrun_suspect]` after `dryrun.json` is written when the verdict is `suspect`; 3 with `[degraded_data]` when the real run's decision lists `not_enough_data`; else 0. |
| `backtest explain SHEET [--json\|--text]` | `explain_sheet` as JSON: `sheet` (`id`, `sheet_hash`), `text`, `sections`, `defaults_applied`, `hypothesis_sentence`; `--text` prints the text alone. A sheet that does not parse is `[bad_sheet]` with its problems. |
| `backtest status DIR` | Prints the run directory's `status.json`. |
| `backtest journal check DIR [--with-data --sheet SHEET]` | `check_journal` on the run directory; prints `ok`, `with_data`, `n_lines`, `last_hash`, `checks` and `failed`; exit 1 with `[journal_check_failed]` when a check fails (an unreadable line fails `readable`), with `[run_not_completed]` when the directory's status is not `completed`. |
| `graph-rule compare VECTORS... --rule JSON ...` | `compare_rules` on each vector set (an embedding-set folder or a `.npy` array) and, per rule, the aggregation over the sets: median, minimum and maximum `edge_jaccard` (sets where it is undefined are counted in `jaccard_nan_sets`, not averaged), mean `giant_share`, `isolates_share` and `components_per_100`, and the number of sets whose rule fell back. |

**Exit codes.**

- `0`: done.
- `1`: an error or a refusal, with `quant-lab: [code] message` on stderr: a gate refusal (for example
  `[uncommitted_changes]`, `[not_pushed]`, `[dryrun_suspect]`, `[null_too_small]`), a validation problem
  in a confirmatory run, a suspect dry run, a source with refused rows (`[sources_invalid]`), a lint
  finding (`[lint_failed]`), a usage error (`[usage]`).
- `3`: degraded data. The run finished and wrote its result, but the plain answer is "not enough data":
  a primary test has no decision or no estimate, too few events (20) or periods (12) after its encoder's
  cutoff for inference, power below the floor (0.5) at its declared effect, or more than the allowed
  share of skipped periods. Power that was not computed (panel methods have no closed-form power) is not
  degraded data on its own: the report lists it under limitations.

The `backtest` commands always print JSON (`--json` is accepted for clients), name no absolute path, and on an
error add a JSON object `{code, message, problems}` on stderr after the coded line (`problems`: a sheet
error's `{path, code, message, fix}`). Only `backtest run` uses code `3`: a run whose decision lists
`not_enough_data`, after its files are written. See
[BACKTEST.md](BACKTEST.md#command-line).
