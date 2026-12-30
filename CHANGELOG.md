# Changelog

## Unreleased

- **The shuffle test that gives the scores to other instruments passes only from 200 draws.** Raising the draws one by one
  and stopping at the first pass was a free second look: near the limit it passed 33 times in 100 instead of 4. On fewer
  draws (the longest series of the seed and the other seeds pooled with it count), a run that would have passed now says
  "Cannot answer yet" and what to do: run the shuffle test with 200 draws, which is no new try (new reason
  `null_draws_too_few_to_pass`; `backtest run` then exits 3). A shuffle test that fails on fewer draws reads as before. No
  sheet field lowers the 200. The random-text test is unchanged. Results already written keep their answer.
- **Another `evaluation.nulls.time_shift.max_offsets` counts as a new try.** Each value takes other shifts and gives another
  p, and it cost no try. A sheet that does not set it keeps its variant hash. A sheet that sets it, run again in a ledger
  where 0.1.0 or 0.1.1 already recorded it, is no new try; ledgers and results already written read and count the same.
- **Prices that could not be checked are said in the result.** Without its `freeze.json`, a recap's sheet ran with a warning
  on stderr only. `frozen_not_checked` is now also in the `warnings` and `disclosures` that `backtest run` prints and
  that the result keeps. New option `RunOptions.data_disclosures`, for a caller that builds the data itself.
- `backtest dryrun` refuses an `id` that cannot name a folder before anything is written, as `backtest run` does.
- `conclusion.gain.gains` reads the difference the sentence shows, as "Does it beat …?" does: a rounding could give
  `gains: yes` beside "Even".
- **Fewer shuffles cannot undo a shuffle test.** The same sheet and seed run again with another number of draws was a free
  second look: near the limit, the best number between 20 and 200 passed 33 times in 100 instead of 4. The test now stands on
  the longest series of draws already made for that seed, and the result says how many the run asked for, how many
  were used and from which run (`details.same_seed`). More draws extend the test. If the longer series is missing or
  damaged, or the data changed since, the shuffle test cannot pass with fewer draws than before: the reason says how many to
  run again with. Refreshed data with the same number of draws needs nothing. Another seed is pooled over its longest
  series too.
- **The search ledger keeps the draws each run asked for**, in the run's draw file (`nulls/<run_id>.json`), now written for every
  recorded run. The ledger's entries are unchanged: quant-lab 0.1.0, 0.1.1 and this version can share a ledger. A run of
  0.1.0 or 0.1.1 without a draw file blocks no later run of its seed; the result says that it left no count.
- **What the rule cannot see**, when a run's draw file is deleted or edited by hand: a deleted file is not noticed for a
  plugin's model or a checkout, nor for a run of 0.1.0 or 0.1.1; a deleted file of a run with more than 200 draws is read as 200, so a
  rerun at 200 can pass (the result says that the test may stand on fewer draws than an earlier run); draws cut out of a
  file are not noticed either.

## 0.1.1 (2026-12-28)

- **Making money and beating the reference are two questions.** A result said "Does it gain? Yes" of a strategy that lost
  money but less than what it was compared with. It now answers "Does it make money?" and "Does it beat …?", each with its own
  yes or no, then "Can we conclude?", which names what it judges ("this lead over SPY", not "this gain"). The benchmark question
  comes first when the hypothesis is about one; against cash that earns nothing the money question stands alone. New
  fields: `conclusion.gain.questions`, `judged`, `reference_words`, `benchmark_compounded`, and `questions` in the short
  answer. `gains`, the status and every other stored field keep their meaning; results already written keep their words, and the
  short answer and the report work the two questions out again from their stored figures, saying so.
- **A lead that is only a bigger position says so.** Beside a benchmark, an average position far from 100 % is told ("On average
  it held 200 % of the money"), a comparison at the rule's average position also gives what simply holding the instrument
  made (`conclusion.gain.holding_compounded`), and what the market explains is said without beta or alpha.
- **Beat a benchmark from a draft.** `hypothesis: {benchmark: SPY}` is enough: the question becomes whether the idea beats SPY,
  which is compared with and not traded ("SPY: only to compare"). The test judges the lead over SPY
  itself. The recap has a row that says which question the test answers. The guide from an idea to a test asks "make money, or
  beat something?" when the person's words leave it open.
- **The sentence on costs** ("the costs turn it into a loss") was decided on average days and shown beside compounded figures:
  it appeared when the costs were too small to explain the gap shown. It now uses the figures shown, and gives the costs.
- "The matched book" is now said in plain words: the same instrument held all the time at the same average position.
- **Two packages fewer to install.** `statsmodels` and `scikit-learn` are no longer required: quant-lab does not import
  them (the tests still check the inference against statsmodels). quant-lab now installs beside any version of either. New
  results and reports no longer list their versions in `environment.packages`; results already written keep them. No figure
  changes.
- **A count of tries that may be too low says so.** The recap gives the whole ledger's count beside the idea's ("1st of this
  idea; 11 tests in all recorded here") and says when the ledger is empty, or when the usual one holds other tries of the idea; the
  short answer has it in `count_note`.
- **After "cannot conclude", no step invites another version.** Accepting comes first; "try a calmer version" and "try other
  instruments" are gone. A longer period is offered with the years it takes, and only when there are more prices and they
  could settle it.
- **From a review of 0.1.0.** An idea's `id` that cannot name a file is refused before anything is written. `backtest run`
  checks the frozen prices wherever the sheet lies, and prints a `run_dir` the next command can take. A delay is said once
  and is the person's when they set it. The short answer warns before every "cannot answer", except a run that only waits for
  its shuffle test, and tells a killed run from one still running. No step points to a benchmark comparison without a
  benchmark. The guide's commands work as written.
- **A server's own ledger.** `recap` and `short_answer` take `usual_ledger=True` (`QUANT_LAB_LEDGER_IS_HOME=1` for the command
  line): nothing is then said of the home directory's.
- The README starts with one idea, from a price file to an answer; new example `examples/first_idea`.
- **An upgrade is no longer a try.** With an installed package, running an unchanged sheet again after an upgrade of
  quant-lab counted as one more variant in the search ledger, disclosed as "another seed or another sheet id", and could
  move the deflated Sharpe ratio. An upgrade now counts only when a release in between changed what
  the shipped models compute (`search.SIGNAL_CHANGED_IN`, none yet; a test asks at every edit of their sources) or the
  model's own source; a model of a plugin still counts again when its package version changes. Existing ledgers are read
  with the new rule, nothing in them is rewritten: a sheet run under several versions may count fewer variants, also when
  an earlier result is read again.

## 0.1.0 (2026-12-27)

The first version on PyPI. Three parts: from an idea to an answer, the backtest engine, then the generic core it is built on.

### From an idea to an answer

- **Plainer first words after a run.** Each step of `conclusion.next` has `plain`, a sentence without a field name that says
  whether it counts as a new try; the short answer and the report use it, and the conclusion says "run the shuffle test with
  200 draws". `new_try` is now what the search ledger counts: another kind of shuffle test is a new try, and it said it was
  not. A period too short for the shuffle test is offered a longer period, never the draws; a refused shuffle test says why.
  The `field` of some steps changed with them: `signal` for a calmer version or a different signal (none before),
  `period.start` for a shuffle test short of time shifts (`evaluation.nulls.kind` before) and for a main test that could not
  be computed (none before), `evaluation.net_leg` when there is nothing to judge (none before), and none for a run cut short
  (`period` before). Results already written keep the sentence and the steps they were written with. The short answer, and the report of
  a run with a `brief`, show the two questions above the two answers; that report ends with its ids and hashes.
- **Prices frozen before a run** (`quant_lab.connect`; `quant-lab data freeze`): a person's own CSV or Parquet file
  (`freeze_file`), or a store or a live provider through market-data (`freeze_market`, new extra `[market]`),
  written once in the format the engine reads, with what was asked, found and left out. `load_frozen` refuses a
  folder that changed; `live_estimate` says how long a live read takes on a free key.
- **A guide from an idea to a test** (`quant-lab guide --topic idea`, package data
  `quant_lab/guides/from_idea_to_test.md`), for a language model that helps someone test a trading idea: what to ask and
  what to leave to the defaults, how to turn words into a signal written as a formula, one recap and one yes before
  anything runs, one warning and then the person decides, six worked examples. `quant-lab guide` still prints the guide
  to results, whose part on what to do before a run now points to the new one.
- **From a draft to a recap** (`quant_lab.brief`; `quant-lab backtest recap`): a draft with a signal becomes a sheet, the
  defaults filled and marked, then one page that says what would run, on which prices, chosen by whom and as which try. It
  ends with a question and runs nothing. `backtest run` refuses a frozen folder that changed.
  A rule that could be computed at no decision is refused with what to change; one that often cannot be says so first.
- **The short answer** (`brief.short_answer`; `quant-lab backtest answer`): the figures asked for, the worst fall, the
  engine's two sentences, the try number and what to do next, as stored; it says when the rule never traded.
  A failed look-ahead test, a bankruptcy or a run off the ledger is a `warning`, before any figure.
- The report of a run whose sheet has a `brief` opens with what was tested, who chose what, and the notes on its data
  (`backtest run` keeps the `freeze.json` of its data in the run directory). Without a `brief` it does not change.
- **A run on one instrument takes about a third of the time** (20 years of daily decisions, look-ahead test
  included), with the same files byte for byte. Each decision's new rows are read from arrays
  (`PointInTimeView.rows_since`), the calendar answers from plain dates, and `RunOptions.workers` (`backtest run
  --workers`) now also runs the look-ahead reruns side by side.
- **Signals written as formulas** (model `rule`, `quant_lab.backtest.rules`): `long_when`, `short_when`, `exit_when` or
  a `score`, from a small set of bricks on daily prices (averages, highs and lows, changes, volatility, RSI,
  crossings). A formula is read, never run; a refusal gives the place, the word and what to write. Two spellings of
  one formula are one variant. `explain` says the signal in plain words, made from the formulas. A position can be
  kept until the opposite signal, `hold_max` sessions at most after the last signal. Disclosures `rule_unknown` and
  `rule_both_sides`. A portfolio that would hold something else than the formulas say is refused
  (`[rule_not_held]`), and so is a sheet that can never trade (`[never_trades]`); `validate` warns of a `score`
  formula held in slots (`score_in_slots`).
- **`portfolio.slots`**: one equal slot per name, so one instrument is held at +100 %, -100 % or in cash.
- **`brief`** in the sheet: why, which figures first, and who chose each field; in no hash. Existing sheets keep
  their three hashes.
- `MarketReader.total_return_printed`: the total returns and which sessions hold a price.
- `examples/rules`: six sheets, one per family of ideas.

### The backtest engine

The backtest engine, its command line and a price example; its honesty layer (the registered quantity, the
benchmark run, the search ledger, the nulls, the evaluation) and its surface.

- **Packaging for PyPI.** A release workflow with its guards (docs/RELEASING.md); complete package metadata, the
  version written once (`quant_lab.__version__`); the synthetic examples ship in the wheel as `quant_lab/examples/`,
  and the README's quick start, which copies them from there, is run from a fresh install in CI on Python 3.11 to
  3.13. New page docs/STABILITY.md: what is stable from one release to the next. No output, default or name changes.
- **Daily reviews of 2026-12-23 and 24, lot D.** A run whose look-ahead test failed or whose journal fails its own
  check reads "cannot answer" ahead of every other answer, and its gain line says why the figures are not a gain
  (`conclusion.INTEGRITY_REASONS`). The report opens with a status line from stored fields (a failed look-ahead
  test, a broken journal, a bankruptcy, the degraded reasons; else exploratory, no verdict), names `quant-lab
  backtest show RUN_DIR` (with `--ledger PATH` for a run recorded off the home ledger) and heads the older plain
  lines as kept for the audit. The sentences name the tested Sharpe ratio, and `why` says what it is. A claim of a
  gain says its beta to the benchmark and whether the alpha also passes, or that the market exposure was not
  measured; `significant` offers the benchmark comparison; the plain leg of an excess return with a beta of at
  least 0.2 discloses `excess_return_carries_beta`, and the relabelling's plain text no longer says it removes the
  market. A result of the DSR route read later is restated by Šidák (`numbers.corrected_p_restated_from`).
  `gain.gross_annual` is now on the basis of `net_annual` (the net return with the costs added back);
  `gain.gross_excess_annual` keeps the gross return over cash. A net leg that could not judge names cash, not the
  matched book; the no-hypothesis, even and cut-run gain lines give the compounded return. `backtest show` reads a
  ledger whose later entries were cut as `ledger_changed` (notice `ledger_entries_removed`) and heads the result's
  old confidence line as kept for the audit. A calibration cell for a few close variants (N 5, correlation 0.9).
- **Seed twins share one shuffle test** (rule 9 of the daily review of 2026-12-24). A recorded run keeps the draws
  of its relabelling and random-text legs in its ledger (`nulls/<run_id>.json`, `search.write_null_draws`); a run
  whose sheet was run before with another seed, in any family (`search.seed_twin_runs`), takes the leg's p over
  its own draws and its twins', one run per seed (`details.pooled`, disclosure `null_pooled_over_seed_twins`), so a new seed no longer redraws the shuffle
  test for free; a twin without stored draws is the degraded reason `seed_twin_draws_missing` (blocks
  `significant` only).

- **Backtest report** (`quant_lab.report.render_backtest_report`, `write_backtest_report`; `quant-lab backtest
  report RUN_DIR [--out DIR] [--format md|html|both]`): one completed run directory in Markdown and a
  self-contained HTML page: the net, gross (costs added back) and cash curves, the decision in plain words (the
  corrected p and its route, the null p on gross with the net beside, the degraded reasons), the side by side
  comparisons and baselines, costs, exposure and the net leg, bankruptcy; it reads the run's fields defensively and
  adds no statistic.
- **Exits by reason** (`universe.delisting.exits`, source `files.exits`, `quant_lab.backtest.exits`): a sheet may
  name a table saying why each share left the market (takeover, move, failure, unknown). A return measured from the
  last price is booked as it is, for a long and a short alike; everything else stays an assumption of the sheet
  (`takeover_return`, `delisting_return`), counted as a guess. With a table, prices
  that stop while a later price or row shows that the share had not left refuse the run (`[false_exit]`), unless
  `unexplained_stops: disclose`. The ledger, the signal link and the journal check
  book the same return; the point-in-time view
  does not serve the table; the result's `exits` block shows the gain with every exit
  at the single value beside. A sheet without a table keeps its hashes, numbers and journal. Journal lines gain an
  optional `exits` field: an earlier version refuses a journal that carries it. *Migration:* a sheet that wrote
  failures into its prices as one more session (with `delisting_return` at 0) can drop those rows, put the
  failures in the table and set `delisting_return` back.
- **What the data can conclude on, before a run.** `validate_sheet(..., ledger=None)` returns `can_conclude`
  (`CanConclude`: `years`, `tries`, `tries_source`, `recorded`, `level`, `corrected_level`, `sharpe_needed`,
  `bar_needed`, `text`, `note`): the annual Sharpe ratio a result will have to clear and the one from which a true
  effect is caught most of the time, for the period and the family's recorded tries, in one plain sentence; the warning `hard_to_conclude` when it is above `CAN_CONCLUDE_WARN_SHARPE` (1.0).
  `quant-lab backtest validate --ledger PATH|off` (default: the search ledger of `run`).
- **Point-in-time view.** Fast, vectorised `series`, and new incremental `series_since` and `panel` reads
  shared by a view family; `at(t, track=True)` with a `tree_access_log` of every derived view's reads.
- **Strategy sheet** `quant-lab/strategy/v1` (`quant_lab.backtest`): strict validation with one problem per
  field (path, code, message, fix), variant and booking hashes, decision schedule (daily, weekly with
  holiday roll, monthly first or last).
- **Calendars** start in 1980 (was 1990), so a 40-year test from 1986 runs.
- **Data identity.** `catalog_fingerprint` (in `quant_lab.data.snapshot`, with its pieces `collect_inputs`,
  `inputs_snapshot_id` and `input_dict`) identifies a catalog's data for the journal genesis and prepared reruns; `build_sources` (in `quant_lab.study.catalog`) builds a sheet's
  or a study's sources against a base directory.
- **Engine pieces** (`quant_lab.backtest`): instruments with raw closes plus corporate actions and a mark
  tracker (corrections, late prints, late actions and returns, re-based series refused), the point-in-time
  universe and delisting policy, one cash ledger (interest, financing, borrow, costs, delisting, late entries
  booked to cash and grown) with an identity check, the `next_close` executor, the model protocol and
  registry (`quant_lab.models` entry points) with `constant`, `momentum` and `moving_average`, portfolio
  construction rules, and `run_backtest` (decision-date loop, replay and prepared reruns).
- **Journal** `quant-lab/journal/v1` (`quant_lab.backtest`): one hash-chained line per decision (its reads,
  child views included, with system-knowledge tables apart, the model-side price age and the booking-side
  mark age; universe; model, and whether the prediction was replayed; prediction, its hash covering expected
  returns and uncertainties when given; target; and what its interval booked: trades, cancelled orders, cash
  legs, the steps of each position held or stepped, growths), bound to the sheet hash and the data
  fingerprint, built on first access from copies taken at the end of the run, strictly validated, with
  finite required floats. The universe is read as a booking read, so a prepared rerun writes the same
  journal. `check_journal_lines` checks, without the data, the chain, the order of decisions, reads before
  the decision, the universe and prediction summaries, fills and cancellations inside their interval,
  weights, exposure and turnover, and positions, cash and equity recomputed from the lines; the journal does
  not depend on the hash seed.
- **Journal check with data** (`check_journal`, `reference_growths`, `reference_fill`): a run directory's
  journal checked with its genesis and bound last hash and, with the run's sheet and data, every growth and
  fill re-derived through an independent reference path (`growths_rederived` within 1e-10,
  `fills_rederived` exact, `max_known_at_le_decision`).
- **Journal check with data, stronger.** Positions tied to their growths and trades without data; with data,
  the schedule, the first tradable session, staleness and delistings re-derived, cut runs checked at their
  root, a null last hash binding only an empty journal, and `data_dir` for a sheet copy.
- **Look-ahead test** (`lookahead_test`, `stratified_cuts`, `LookaheadReport`, `LookaheadFailure`): on by
  default (`evaluation.lookahead_check`, `RunOptions.lookahead`), at `k` cuts (3) stratified over the
  informative decisions plus any extra ones, the engine reruns up to the cut on the catalog truncated there
  and with future rows injected (vector sources wrapped alike), replaying earlier predictions and recomputing
  the tested one with a fresh model and a cold cache, and once more through the cut to an instant inside its
  interval (`RunOptions.stop_at`) to rebook its fills; it requires the same prediction, target, fit states,
  decision equities, universes, held weights, booking curve and trades. `BacktestResult.lookahead` carries
  the report ("look-ahead test passed on k of D decisions", with the informative count; `vacuous` when no
  tested decision was informative); a run discloses `lookahead_not_run`, `lookahead_failed` or
  `lookahead_vacuous`. A `replay` maps a decision to `None` to recompute it; a missing decision is refused.
  The model protocol states its contract (state only through `fit`), and `validate_prediction` refuses a
  `meta` that is not a mapping.
- **`measure_score` and the measure cache.** The built-in `measure_score` model scores each member with a
  registered measure of its latest document of a type within `max_age_days` (400), or the mean over a window
  (`combine: mean_window`), computed at the document's clock (`evaluate_at: document`, default) or at the
  decision; `check_model` checks the two clocks agree. Each run gets a fresh `MeasureCache` on its data
  fingerprint (`MeasureKey`: measure, params, graph rule, encoder card, data, document, evaluation instant,
  input variant); a hit re-logs the reads that computed the value, so the journal is the same with the cache on
  and off; each look-ahead rerun gets a cold cache. `RunOptions.measure_cache=False` turns it off
  (`measure_cache_off`, no longer `measure_cache_ignored`); `BacktestResult.cache_stats` counts hits and misses.
  The engine sets `InputServices.data_fingerprint`, which the key takes; substituted vectors or tokens with a
  cache need their own variant. `PointInTimeView.encoder_card` (metadata); documents and chunks are read
  faster (the same refusals).
- **Injected and truncated catalogs.** `Catalog.with_future_rows` injects into a table its source does not
  list in `table_roles` (read as observations, as the view does; it used to be skipped) and adds rows
  anchored on `t` (re-versions of each visible entity's last valid dates before `t` and a recent backfill);
  its fingerprint digests the injected rows on top of the source's own fingerprint; both views are faster on
  large tables.
- **Disclosures.** A sheet without a cash rate discloses `no_cash_rate` (a data gap stays
  `cash_rate_missing`); `RunOptions.measure_cache=False` is disclosed (`out_dir_ignored` is gone: `out_dir`
  writes the run directory). The ledger identity is
  checked at every session close; the market reader gives a name with no mark the class whose price series has a row for it,
  refusing a name priced in two classes (`[ambiguous_class]`).
- **Exploratory result and run directory.** `BacktestResult.result` is a `StrategyResult`
  (`quant-lab/backtest-result/v1`, `load_strategy_result`): metrics on the attribution curve
  (`performance_metrics`: CAGR, volatility, Sharpe naive and Lo with the EWC long-run variance, Sortino, max
  drawdown, Calmar, hit rate, turnover, exposures, costs, financing, borrow, interest; `None` where undefined),
  the EWC t of the mean excess return, the split before and after the model card's or the encoder's cutoff, the
  booking, attribution and first-release gaps, the look-ahead report, the journal's last hash and check,
  diagnostics (with the new `corrections_booked` counter and `delistings`), disclosures (`excess_is_raw`, `no_card_cutoff`, `card_split_one_sided`, `equity_not_positive`),
  warnings (`all_decisions_skipped`, `most_orders_cancelled`) and a plain box answering "indication, not a
  test". `RunOptions.out_dir` writes `RUN_FILES` (`status.json`, `journal.jsonl`, `result.json`,
  `equity.parquet`, `sheet.yaml`) with no host or absolute path; `write_status` / `read_status` keep an atomic,
  progress-only status (`quant-lab/backtest-status/v1`) through the phases (the look-ahead phase one step per
  rerun), `failed` with the error when a run raises. The first-release curve keys positions by mark session, so
  closes known after their close instant leave it aligned; look-ahead failure details and the
  `first_release_gap_unavailable` note name no absolute path.
- **Engine speed.** The marks of one instant are booked as a batch (array arithmetic equal to booking them one
  by one, to the bit) and fills of one instant in one ledger call; a prepared rerun with replayed predictions
  of 20 years x 500 entities takes about 5 s (was 24 s).
- **Command line.** `quant-lab backtest run SHEET [--out DIR] [--no-lookahead]` writes the run directory
  (default `runs/backtest/<sheet id>/` next to the sheet), checks the written journal and prints a JSON summary;
  `backtest status DIR` prints the status file; `backtest journal check DIR [--with-data --sheet SHEET]`
  prints the checks. Output is always JSON with no absolute path (`--json` is accepted). Exit 1 on an error
  (with `{code, message, problems}` as JSON on stderr, a sheet error's problems included), and after writing
  the outputs on a failed look-ahead test (`[lookahead_failed]`) or a journal that does not check
  (`[journal_check_failed]`, an unreadable line included); a vacuous look-ahead test exits 0 with a warning.
  A run removes an earlier run's files from its directory first, and an error before the run starts writes a
  `failed` status into a known run directory, so a failed run never leaves older files that still check;
  `check_journal` and `journal check` refuse a directory whose status is not `completed`
  (`[run_not_completed]`), and bind `sheet.yaml` and `equity.parquet` (`sheet_bound`, `equity_bound`; the
  result carries `curves.equity_sha256`). A run holds the directory's lock (`[run_in_progress]` for a second),
  clears only a directory with no run file or a quant-lab status, and never an input sheet that is one of its
  run files (`[bad_out_dir]`). An unexpected exception in `run` is `[run_failed]`; every stderr line of a
  backtest command has its paths scrubbed; `--out` on a file is `[bad_out_dir]`.
- **Price momentum example** (`examples/price_momentum`): 30 synthetic entities on XNYS from 2015 to 2019 with
  a planted persistent drift, raw closes with dividends and splits, an entrant, a name that stops printing, a
  late print, a correction and a cash rate; a weekly momentum sheet whose run passes the look-ahead test and
  the journal check with data.
- **Text novelty example** (`examples/text_novelty`): the panel example's filings and total return indexes
  (its generator reused as is), with a cash rate, late and amended filings and a hashing encoder whose training
  cutoff falls inside the period; a weekly `measure_score` sheet on `novelty.terms` and its twin on
  `novelty.embedding`, whose runs pass the look-ahead test and the journal check with data, hit the measure
  cache, and (the twin) split the sessions on both sides of the encoder's cutoff and disclose the encoder.
- **Sheet hypothesis and evaluation blocks.** `hypothesis.quantity` is `excess_return`, `alpha`,
  `active_return` or `signal_link` (`metric` and `hypothesis.metric` are refused `not_yet_supported`; a
  `signal_link` with a benchmark is `[benchmark_unused]`). `evaluation.nulls` gains `kind` (`auto`, `relabel`,
  `time_shift`), `random_text` (`auto`, `off`) and `random_text_draws`; draws are at least 20 when set
  (`[null_draws_too_few]`, was 1; a YAML bool is `[int_type]`), and `random_text_draws` that no leg can use is
  `[random_text_draws_unused]`. `evaluation.baselines` takes `equal_weight` and
  `{encoder_free: {measure, measure_params}}` (was a list of names; a repeat is `[duplicate_baseline]`);
  `evaluation.predictive_se` (`ols`, `ewc`) and `evaluation.benchmark` (runs without a hypothesis;
  `[benchmark_misplaced]` beside one) are new. Seed streams `RELABEL_STREAM` (3) and `DRYRUN_STREAM` (4).
  **Every sheet hash changes** (the hash dumps defaults, and the new fields have some): this version is unreleased,
  so no hash was published.
- **`explain` and the schemas** (`explain_sheet`, `Explanation`, `strategy_schemas`): a deterministic
  plain-language restatement of a sheet that reads only the sheet, states every field the engine reads (a
  property test changes each one) and every default it applies, with the hypothesis sentence and the
  closing "exploratory" line; golden-tested. Every sheet field carries a description (many an example) and the
  strategy schema has two examples that parse; hashes do not change. A sheet's sources are `SheetSource`
  (a `SourceSpec` with descriptions).
- **Benchmark run** (`benchmark_run`, `benchmark_sheet`, `benchmark_session_flags`): the sheet's benchmark
  run through the engine alone in its class at zero cost, held long at gross 1, so it is booked first release
  as the strategy is; `[benchmark_missing]`, `[benchmark_absent]` (both refused before a recorded run starts,
  so no ledger entry), `[benchmark_delisted]` (a print gap reaching
  the stale check would book the delisting return), `[benchmark_never_held]`, `[benchmark_return_gap]`; the
  stale, catch-up and uninvested sessions and the first fill given per session, counted and disclosed
  (`benchmark_stale_sessions`, `benchmark_held_late`).
- **Registered statistic series and inference** (`statistic_series`, `registered_inference`, `benchmark_risk`,
  `booked_entity_returns`, `next_period_returns`, `StatisticSeries`, `RegisteredInference`): the series whose
  mean is the registered quantity (excess return; Dimson alpha residual with one lag; active return; rank IC
  per decision on first-release booked returns, a name's window starting at its first print after the fill and
  taking the delisting return once, in the window of the delisting; the Amihud-Hurvich z series on one entity), dated at aware
  UTC instants, with what was dropped counted; its EWC, Dimson or Amihud-Hurvich t in the registered direction
  and threshold, `not_enough_data` below 20 observations (an alpha or one-entity `signal_link` series that is not
  the run's own is `[bad_option]`); beta and correlation to the benchmark. A complete
  top-level run carries `BacktestResult.statistic` and, when a benchmark is declared, `BacktestResult.benchmark`
  (`RunOptions.statistic`, on by default; internal reruns pass `False` with `ledger=False`; the search ledger stores this series).
- **Search ledger** `quant-lab/ledger/v1` (`quant_lab.backtest`): every top-level `run_backtest` is recorded
  (`RunOptions.ledger`: a path, else `QUANT_LAB_LEDGER`, else `~/.quant-lab/ledger/`; `False` records nothing
  and discloses `not_recorded`) with a start entry before its first booking window, then a completion with its
  stored attribution returns and statistic series, or a failure. Entries are hash-chained and written under an
  exclusive lock (`[ledger_locked]` after 30 s; a directory that cannot be written is `[ledger_unwritable]`);
  `check_ledger` finds an edit, a missing or changed series file and an interrupted write. `search_counts` (runs, variants, family, killed or failed, first entry),
  `ledger_prefix` and `effective_trials` (N, comparable variants, ρ̄ of the statistic series over pairs with at
  least 252 common dates as one matrix product, N_eff, the trial-Sharpe variance), each on the run's own prefix.
  A variant is a distinct sheet hash, data fingerprint, model code version and replay hash (a recorded replay
  discloses `replayed_run_recorded`). Look-ahead reruns record nothing. Tests record in a ledger of their own.
- **Validate** (`validate_sheet`, `Validation`, `Question`, `Option`, `load_sheet_raw`): a sheet's errors in one
  list (`parse_sheet` too now raises later-version, schema and cross-check problems together), the model that
  cannot be built, an undeclared text source, and with a catalog unknown series and entities; warnings
  (`no_costs`, `nulls_off`, `baseline_missing`, `lookahead_off`, `random_text_without_text`,
  `delisting_return_favourable`, `static_never_leaves`, `members_never_leave`, `catalog_not_checked`); the
  questions (eleven with the evaluation's) with their options as sheet patches; and with `confirmatory` what the gate will require.
- **Command line**: `quant-lab schema strategy` (the bare `schema` prints every schema),
  `quant-lab backtest validate SHEET [--confirmatory]` (the validation as JSON, exit 1 with `[sheet_invalid]`
  on an error, 0 with warnings and questions only), `quant-lab backtest explain SHEET [--text]` (JSON with the
  sheet's id and hash, or the plain text), and `--ledger PATH|off` and `--workers N` on `backtest run` (its
  summary gains `ledger`, `workers` and `not_enough_data`; the command's default is `min(4, os.cpu_count())`
  workers, the library's 1). A run whose decision lists `not_enough_data` exits 3 with `[degraded_data]` on
  stderr after writing its files, exploratory runs included. `quant-lab backtest dryrun SHEET [--out DIR]
  [--workers N]` writes the dry run (default `runs/dryrun/<sheet id>/`) and exits 1 with `[dryrun_suspect]` on a
  suspect verdict, 3 with `[degraded_data]` when its real run cannot answer, else 0.
- **Relabelling null** (`run_null`, `relabel_predictions`, `relabel_step`, `gross_returns`, `null_p_floor`,
  `NullReport`, `NullDraw`): the null leg of a cross-sectional run on its cached predictions. A stateless map per draw
  reassigns each date's real scores (a global permutation contracted to each date's scored set; or a circular
  order, `RELABEL_MAP`), replacing the specification's stateful donor map, which drifts toward the identity; the statistic is the registered HAR t,
  compared on gross returns for a strategy-return quantity with the net p beside it, and the null's turnover. Strategy-return quantities replay through the real run's
  `PreparedRun` as internal runs (no ledger entry, no statistic, nothing written); `signal_link` needs no rerun
  and is computed in batches. Draws are seeded by index, run in a process pool (`workers`, fork on Linux, spawn
  elsewhere) independent of the worker count, and resume from a checkpoint bound to the real run. On factor worlds with
  persistent means and permanent score components, the rank-IC size is in its band (4.0 % at the attainable 4.5 %)
  with no slope of the null on the observed t, and power is above 90 %; on net excess returns the null is
  anti-conservative for `greater` (its reassignments add turnover: 9.50 %), so every leg compares on gross returns
  (3.50 % `greater`, 6.00 % `less` on the same worlds) and the calibration accepts on the gross p. The net bias
  is disclosed on the net p by the registered direction (`null_net_anticonservative` or `null_net_conservative`,
  information beside the compared p; two-sided by the null's centre; a gap within `NET_TURNOVER_RTOL` is not
  disclosed). A relabelling
  that is the identity is a refused leg; a non-zero threshold is disclosed (`null_tests_zero_not_threshold`). The
  checkpoint head (`quant-lab/backtest-null-checkpoint/v1`) binds the real predictions for every kind, the null's
  revision (`NULL_REVISION`) and numpy's version; a checkpoint is checked whole (UTF-8, every line, no draw
  written twice with other values) before a torn tail is healed. Forked pool workers do not keep the run lock and
  exit when their parent dies. `relabel_step` refuses an image that is not a permutation covering the scored set.
  `TradingCalendar.close_utc` is memoised per calendar.
- **Attribution returns off a zero equity** are NaN, not infinite: a book that goes through zero equity no longer
  refuses its statistic and its ledger entry.
- **Time-shift null** (`run_null(kind="time_shift")`, `shift_gap`, `shift_offsets`, `shift_predictions`): each
  name's score path shifted circularly over the scored span, every offset in [g, T_d − g] enumerated (g the
  model's lookback and horizon plus 20 sessions, in decisions, plus one decision period), `not_enough_data` below
  20 independent shifts, offsets or offsets with a t,
  the enumeration's p. `signal_link` needs no rerun (the Amihud–Hurvich t on one entity, the rank IC t on
  several); strategy-return quantities rerun each offset. Calibrated on Stambaugh's fixture (the conjunction
  with the Amihud–Hurvich test), without an effect, with a planted effect, and on a 5-name cost-bearing world.
- **Random-text null leg** (`run_null(kind="random_text")`, `needs_random_text`, `random_text_inputs`,
  `combined_null_p`; `quant_lab.stats.unigram_pool`, factored out of the study runner unchanged): for models
  that read text, each draw recomputes the predictions on random vectors and tokens from the unigram pool,
  under its own cache variant (`random-text:<b>`) with a fresh cache, and books through the real run's
  `PreparedRun`; a per-draw checkpoint (`nulls/random_text.jsonl`, `quant-lab/null-draw/v1` lines) and the
  status phase `random_text`. The null leg of the decision rule takes the larger p of the two legs.
- **Evaluation and the result blocks** (`evaluate`, `Evaluation`, `run_baseline`, `BaselineResult`,
  `required_baselines`; `BacktestResult.evaluation`, `RunOptions.workers`): every complete run is evaluated in a
  fixed order: the registered inference, the search on the run's own ledger prefix (Sidak with the effective number of trials, the
  deflated Sharpe ratio beside it for `excess_return` and `alpha` with `greater` against 0, see "The Šidák route"
  below; a run without a hypothesis reports each quantity it can compute with its own Sidak p), the declared baselines
  (`equal_weight` and `encoder_free` rerun through the real run's `PreparedRun`, then the benchmark), the main
  null (relabelling or time shift) and the random-text leg, the minimum detectable effect at the corrected level
  with 80 % power, and the decision rule's components with `verdict: null` (`degraded` when the data cannot
  answer). The result `quant-lab/backtest-result/v1` (still unreleased) gains `hypothesis`, `registered`, `risk`,
  `search` (no ledger path), `baselines`, `nulls` (without timings), `mde` and `decision`; the plain box gains
  `n_variants`, `mde_text` and `confidence`. With a run directory the status passes through `baselines`, `nulls`
  and `random_text` before `writing`, and the null checkpoints go to `nulls/`.
- **Dry run** (`dry_run_sheet`, `BacktestDryRun`, `dry_run_verdict`, `DEFAULT_CRITERIA`; `RunOptions.kind_of_run`,
  `lookahead_test(workers=, progress=)`): the rehearsal of a sheet into a directory: the real run into `run/`,
  recorded in the search ledger as `kind_of_run: "dryrun"` (a run, not a variant), then the look-ahead test with
  20 cuts plus the refit and universe-change decisions (at most 10, stratified), the journal check with data,
  the null fast path (3 draws of the main null replayed with and without the `PreparedRun`, equal), the
  random-text location criterion on the rank IC t (or the gross t) and an information-only leg on the null's
  first draw taken as real; `verdict` `clean` or `suspect` with one `failing` line per cause, in `dryrun.json`
  (`quant-lab/backtest-dryrun/v1`, no path). The look-ahead cuts run in the null runner's process pool and the
  report does not depend on the worker count. Status phases `dryrun_run`, `dryrun_lookahead`, `dryrun_nulls`,
  `dryrun_journal`.
- **Evaluation and dry run, tightened.** The rule is attainable only with a finite corrected analytic p (else
  `analytic_leg_unavailable`, with its reason) and a null whose p floor is
  below the level (`null_p_floor_above_level` in `not_enough_data`); a null without an observed t because the
  series does not vary is `zero_variance`. A run directory's null checkpoint the leg refuses
  (`[bad_checkpoint]`, e.g. a head that differs only in the observed value) is moved aside and the leg rerun.
  A refused random-text leg reports no draw, so `result.json` does not depend on `workers`. A run, its
  evaluation, the look-ahead test, a null leg and a dry run each hold one BLAS thread. `validate_sheet` treats
  a model reading vectors as reading text, and under `confirmatory` sources that cannot be built or read are an
  error. `backtest dryrun` takes `--ledger PATH|off` and refuses a run directory as `--out` (`[bad_out_dir]`);
  a refused main null makes the random-text comparison `no_comparison`. The decision's `reason` reads
  "exploratory: no confirmatory gate yet".
- **Docs.** `docs/BACKTEST.md`: the sheet reference, clocks, marks and the two curves, fills, the ledger, the
  input services, the journal and its checks, the look-ahead test, the result, the command line and the
  parameters register.
- **Docs.** `docs/BACKTEST.md`: the registered quantity and its checks, the benchmark run, the
  registered statistic, the nulls and their performance design, the evaluation, the search ledger, validate,
  `explain` and the schemas; a contract test (`tests/contract/test_docs_register.py`) requires every module
  constant an `[OURS]` comment names in `backtest/` and `stats/` to have its register row. `docs/INFERENCE.md`:
  the Amihud–Hurvich slope, the Dimson alpha, Šidák, PSR and DSR (the paper's example), the effective number of
  trials and the minimum detectable effect, the time-shift null, the backtest decision rule and the calibration
  of the backtest legs. `docs/PUBLIC_API.md`: the search ledger's and the null checkpoints' files.
- **Evaluation parameters and the variant hash.** The sheet's `evaluation` gains `on_bankrupt` (`stop`),
  `ruin_level` (0, off), `equal_weight` (`exposure` `target_mean` by default, `realised_mean`, `declared` or a
  number within ±`EW_EXPOSURE_MAX`; `cash_below` 0.05), `net_leg` (`against` `equal_weight`, `alpha` with a benchmark, or
  `cash`; `exposure_threshold` 0.2), `search` (`common_dates_session` 252, `common_dates_decision` 60) and
  `nulls.time_shift` (`min_independent` 20, `margin_sessions` 20, `max_offsets` 500), with their blocks
  `EqualWeightSpec`, `NetLegSpec`, `SearchSpec` and `TimeShiftSpec`. `variant_hash` (with
  `VARIANT_HASH_EXCLUDED`, `VARIANT_REVISION` and `variant_fields`) hashes the sheet's leaves that differ from
  their own field's default, at every depth, without the question's wording, the family and the fields that change only a
  result's precision or display (null and random-text draws, `max_offsets`, baselines, the equal-weight
  baseline's `exposure`, look-ahead cuts, `ruin_level`, metrics). Every sheet hash changes once (the new fields have
  defaults, and defaults are hashed); the goldens carrying one are regenerated.
- **Search ledger variants.** A start entry records `variant_hash`; `variant_key` reads it (the sheet hash
  for an entry written before it), so an evaluation-only edit of a precision field is the same variant run
  again. `LedgerEntry.dump()` leaves an absent `variant_hash` out, so older ledgers keep their chain. A sheet
  without a `family` is counted in the family of its sheet id (`search.FAMILY_DEFAULT = "id"`, `"ledger"` for
  the whole ledger; `effective_family`), disclosed `family_defaulted`; both counts are printed. `family: "*"`
  (`FAMILY_WHOLE_LEDGER`) counts the whole ledger; a declared `family` is stripped and never empty.
- **N_eff per frequency and identical series.** A ρ̄ pair needs the sheet's common dates for the run's frequency:
  `evaluation.search.common_dates_session` (252) or `common_dates_decision` (60), so monthly and weekly decision
  series pair; `search.COMMON_DATES_MIN` is now `{"session": 252, "decision": 60}` (was 252), and a non-default
  `evaluation.search` is disclosed `search_parameters_changed` on a recorded run. Comparable variants whose read,
  hash-checked `signal_link` series are identical (`statistic_key`, exact equality, at least 2 distinct finite
  values) and that are put to the same test are one trial in N, ρ̄ and the DSR trial-Sharpe variance, disclosed
  `identical_series_merged` and named on the plain box's N_eff line; strategy-return series and a variant without a
  readable series never merge. A start entry records `inference_hash` (the variant fields of the hypothesis, the
  evaluation and the seed, `search.inference_hash`), left out of the dump when absent; an older entry never merges.
  `result.json`'s `search.trials` gains `merged_identical` and `min_common` (the minimum used). `evaluation.search`
  minimums are at least `COMMON_DATES_FLOOR` (30).
- **Bankruptcy.** Under `evaluation.on_bankrupt: stop` the engine floors the equity frame at the first session
  whose attribution equity is at or below zero (attribution 0, its return -1 there and 0 after; the null's gross
  return 0 after it), on every run and rerun; `continue` keeps the booked path. `BacktestResult.bankruptcy`
  (`Bankruptcy`) and the disclosure `bankrupt` in both modes; `evaluation.ruin_level` flags a fall below the
  running peak (`BacktestResult.ruin`, `Ruin`, disclosure `ruin_level_reached`). Module `quant_lab.backtest.ruin`
  (`bankruptcy_row`, `ruin_row`, `floor_equity`).
- **After a bankruptcy.** Under `stop` the registered series stops at the bankruptcy session (a decision series at
  the decisions up to its close; `dropped["after_bankruptcy"]`), benchmark pairs at the earlier bankruptcy of the
  two, and the metrics read the sessions up to and including it. The decision gains `degraded_reasons` (the
  `not_enough_data` reasons, then `bankrupt` in either mode), `bankrupt` and `ruin`; a bankrupt run is not
  attainable and `Evaluation.degraded` reads `degraded_reasons`. `backtest run` and `backtest dryrun` exit 3 on
  any degraded reason, `[degraded_data]` for data reasons and `[bankrupt]` for a bankruptcy, and print
  `degraded_reasons`. A null draw records `bankrupt` (`truncated`, `no_t`, `continued`); a draw bankrupt before
  it has a t scores as the worst value in the tested direction (`nulls.WORST_VALUE`, `null_score`), never dropped;
  `null_draws_bankrupt` counts them. `NULL_REVISION` is 2. The result's inference and card split, the
  turnover (decisions strictly before the bankruptcy session's close), the cash legs (their intervals up to it)
  and the ledger's fallback series stop there too; the curve gaps and `equity_not_positive` read the attribution
  as booked (`BacktestResult.raw_attribution`). A benchmark bankrupt first is disclosed `benchmark_bankrupt`.
  `cash_below`, `exposure_threshold` and `ruin_level` refuse a quoted number.

- **The net leg of long-biased books.** Beyond `evaluation.net_leg.exposure_threshold` (0.2) from the registered
  quantity's reference exposure (`evaluate.REFERENCE_EXPOSURE`), the decision's analytic leg judges the book
  against the equal-weight book at its exposure (`net_leg.match`: the mean target net exposure by default, or the
  realised one), the scaled benchmark for the active return, or the registered alpha (`net_leg.against`),
  corrected by Šidák over the family's variants (`net_leg_sidak_full_n`): `decision.analytic_leg`,
  `Evaluation.net_leg` (`NetLeg`, with `exposure_raw` and `clamped`), the result's `net_leg` block; `decision.dsr`
  is null then. A book identical to its matched book answers t 0, p 1 (`net_leg_identical_to_baseline`). A
  reference bankrupt first degrades the decision (`net_leg_reference_bankrupt`); a matched book beyond ±10 cannot
  judge (`net_leg_exposure_clamped`). A benchmark bankrupt first or on the strategy's session ends the plain legs'
  pairs strictly before its session.
- **The equal-weight baseline at the book's exposure, and comparisons.** `evaluation.equal_weight.exposure`
  (`target_mean` by default, `realised_mean`, `declared` or a number within ±`EW_EXPOSURE_MAX`;
  `evaluation.equal_weight.realised` `equity_weighted` or `mean_of_ratios`; a target-realised gap above
  `target_gap` disclosed); short only below 0, held at cash below `cash_below` (no sheet built, `sheet_hash` null);
  measured up to the strategy's bankruptcy session under `stop`. `BaselineResult` gains `exposure` and `bankrupt`,
  `Evaluation` and the result `exposure`. `Evaluation.comparisons` (`evaluate.COMPARISONS`) reports, uncorrected and
  against 0, the excess return over cash, over the matched equal-weight book, the active return and the Dimson
  alpha (each with its `reason` when it cannot be measured). `benchmark_explains_little` is disclosed when the
  Dimson beta is below `evaluate.BENCHMARK_LOW_BETA` (0.2).
- **Null legs on gross returns.** Every null leg (relabelling, time shift, random text) compares the HAR t on gross
  returns for a strategy-return quantity (`nulls.NULL_COMPARED_ON`), the net p beside it: `NullReport` gains
  `compared_on`, `observed_net` and `p_net`. `timing_not_tested` reads the realised variation of the net exposure
  (`nulls.NET_EXPOSURE_VARIES_SD`, `run_null(..., exposure_sd=)`). The time shift reads
  `evaluation.nulls.time_shift`; more offsets than `max_offsets` are thinned evenly, both ends kept
  (`time_shift_offsets_thinned`); `time_shift_plan(sheet)` gives its reach before a run (`ShiftPlan`).
  `ah_one_sided_oversized_near_unit_root` is disclosed only for `rho_c` at or above `inference.AH_PERSISTENT_RHO`
  (0.95). `nulls.NULL_PLAIN_TEXT` holds the plain words of each null.
- **Costs.** `Evaluation.costs` and the result's `costs` (`quant_lab.backtest.costs`): the break-even cost in bp of
  the traded value, the break-even multiple of the declared costs and the net excess at 2x and 5x them (each
  `net_at` entry with its `direction`), from the booked costs, no rerun; disclosed `costs_scaled_first_order`. A
  non-positive gross mean reads "the strategy does not beat cash before costs".
- **The null run-time estimate**, opt-in (`evaluate(null_estimate=True)`, `RunOptions.null_estimate`,
  `backtest run --null-estimate`): one timed draw (`nulls.time_one_draw`) scaled to `validate.PROPOSED_NULL_DRAWS`
  (200) or the time shift's offsets, held as `Evaluation.null_estimate` and printed, never written to a result.
  Every minimum detectable effect gains `annualised`.
- **`validate` and `explain`.** `validate` asks `family`, `nulls` (the plain words of the main null, 200 draws
  proposed) and `timing` (a static universe below 10 names) after `model_card`; the `costs` answer writes
  `validate.COST_TIERS` (cost and borrow) and stays open for a book with a short leg until `cash.short_borrow_bp`
  is declared. New warnings: `time_shift_unreachable`, `time_shift_tight`, `time_shift_parameters_changed`,
  `search_parameters_changed`, `net_leg_will_judge`, `benchmark_explains_little`. `explain` states the
  bankruptcy policy, the net leg on the declared exposure, the null's plain words and gross comparison, the time
  shift's reach with the sheet's numbers, the threshold sentence, the comparisons and the cost sensitivity.
- **Result, plain box and command line.** The result gains `comparisons` and `costs`; the plain box gains
  `costs_text` and `null_text`, its `confidence` names the net leg ("judged against an equal-weight book at <x>x
  exposure: t <t>, Šidák p <p> over <n> trials", or "the net leg cannot judge" beyond the bound) and a bankruptcy
  ("bankrupt on <date>"), and `mde_text` the annualised figure. `backtest run` and `backtest dryrun` print one
  stderr line per degraded reason (`[degraded_data]`, `[bankrupt]`, `[reference_bankrupt]`, `[exposure_clamped]`)
  and take `--degraded-ok` (exit 0, the lines as warnings); the run summary gains `search` (`ledger_variants`,
  `family`, `family_variants`, `n_eff`) and `costs.break_even_bp`. `docs/BACKTEST.md` gains "For MCP clients".
- **Fewer silent runs.** `validate` refuses what the run refuses first (an unknown calendar, a decision after
  `period.as_of`, an unknown executor, and with a catalog the input checks and the universe rule:
  `validate.BUILD_PATHS`); a universe (members or static) naming entities without any price discloses
  `never_priced` (count, share, names); `backtest status` reads a `running` status whose run lock nobody holds as `failed`,
  "interrupted" (`jobs.observed_status`); a statistic series with a hole gives the reason `series_hole`, not
  `zero_variance` (kept by the decision when a null leg ran). `docs/INFERENCE.md` states what the deflated Sharpe route
  assumes, with its measured rates.
- **Surface consistency.** The null's plain words (`nulls.NULL_PLAIN_TEXT`) no longer name what is compared:
  `nulls.null_compared_text(quantity)` says it per quantity (the signal itself for `signal_link`). `explain` and
  the `hypothesis` answer promise a long-biased book the net leg, not the deflated Sharpe ratio. The declared net
  exposure is the one the constructor builds (`portfolio.effective_net`, read by `evaluate.declared_exposure`,
  `validate` and `explain` alike: a short-only book declares `-gross / 2`, so its `exposure.declared` and its
  equal-weight baseline under `exposure: declared` move from 0). The warning `long_biased_net_leg` is now
  `net_leg_will_judge` (it fires for a short book too).
  The `timing` question is asked only with two real choices; the zero cost tier says what is warned; `*` is
  refused as a sheet id (`reserved_id`). The plain box's `confidence` ends with "cannot answer: <reasons>" and
  names a bankrupt reference; `n_variants` writes "1 variant"; the annualised MDE is a percentage. The run summary's
  `search` gains `recorded` (`family` `"*"` for the whole ledger) and its `costs` `loses_before_costs`.
  `run_lock` retries for `jobs.LOCK_RETRY_SECONDS` (a status probe never refuses a starting run) and
  `observed_status` re-reads a status the probe found unlocked.
- **The Šidák route.** Every hypothesis is corrected by Šidák on the registered EWC p with N_eff
  (`correction: sidak`); for `excess_return` and `alpha`, `greater`, threshold 0 the deflated Sharpe ratio is
  computed beside it as an indication only (`evaluate.dsr_indicated`), never in `attainable` or `not_enough_data`.
  A long-biased book whose plain leg stands (`net_leg.against: cash`, or a matched book held at cash) is corrected
  over the family's full variant count (`net_leg_sidak_full_n`, `evaluate.plain_leg_full_n`). `stats.mde_t` solves
  the noncentral t for its stated power (new `stats.power_noncentral_t`). A calibration measures the route's size on
  autocorrelated families (`tests/calibration/test_sidak_route.py`: 6.1 % at N 5, 5.7 % at N 20).
- **An unrecorded run is never attainable.** `decision.degraded_reasons` gains `not_recorded`
  (`evaluate.NOT_RECORDED_REASON`) for a run recorded in no search ledger; the command line prints `[not_recorded]`
  and exits 3 (`--degraded-ok` for 0).
- **Search guards.** ρ̄ is the correlation of the trials' sample means (each pair scaled by its overlap share), so
  windows of one series on shifted periods no longer count as one trial, and a pair too short to measure enters
  at 0; identical series are one column; any other setting on an identical series (a direction, a threshold, an
  evaluation field: the seedless hash) is a trial of its own (`TrialSet.test_variants`, disclosed
  `test_variants`); a pure seed change is no trial, disclosed `seed_variants`. N_eff never exceeds N. A long-biased book's plain leg is corrected
  over the family's variants beyond the default gap 0.2 whatever its threshold (`evaluate.FULL_N_GAP`; a raised
  threshold is disclosed `net_leg_threshold_raised`; the field is capped at 1). `sidak_passes_dsr_does_not` flags
  a Šidák pass the DSR indication does not share. `mde_t` refuses an effect it did not solve.
- **Family and ledger changes disclosed.** `ledger_not_default` (the ledger's route, first entry, runs and
  variants; replaces `private_ledger`), `family_small_ledger_large` at `evaluation.search.ledger_family_ratio` with
  `search.ledger_wide` (`{n_eff, corrected_p, counts}`), `variant_in_other_family` (an exact rename) and
  `seed_twin_in_other_family` (another seed of the sheet in another family: start entries record `seedless_hash`;
  `rename_hash` keys the rename without the sheet id).
  Nothing is blocked. `effective_trials(..., family=)`; `search.ledger_route`, `is_home_ledger`.
- **Run-side cost and cash-rate disclosures.** A run discloses `traded_without_cost` (the classes that traded with
  no `cost_bp` declared, with their trade counts, beside `no_costs`), and `decimal_rate_above_one` and
  `cash_rate_high` from `validate.cash_rate_warnings` on the rate known at `period.as_of`; the three are also the
  result's warnings (`result.RUN_WARNED`). The backtest report names the Šidák route (N_eff, or the family's
  variants; the whole ledger's count; the DSR as an indication), `not_recorded` in words and the run's ledger
  identity.
- **The price example on ten years.** `examples/price_momentum` runs 2010-2019 (data from 2009-06-01) in the family
  `price-momentum` with `DRIFT` 0.0006, chosen on a grid recorded in `docs/BACKTEST.md` (Examples): net Sharpe
  1.02, break-even 41.8 bp, gross null p 1/201 with no draw above, Šidák p 0.0007; `strategy_costly.yaml` is the
  same sheet at 55 bp (significant gross, not net). The null's expected failure is gone.
- **Reading a result later.** `read_result` / `ReadResult` and `quant-lab backtest show RUN_DIR [--ledger
  PATH|off]`: the result with the runs recorded after it (`search.since_run`, `SinceRun`: family and ledger-wide
  runs and new variants, the corrected p then and now, a renamed variant), from the recorded hashes only; the plain
  line starts "Šidák p on today's count X (on the count then Y; at the run: recorded Z by <route>)". `effective_trials(..., through="ledger")`. A recorded run's result
  gains `ledger` (`{run_id, prefix_hash}`).
- **Sheet fields for closes, carried orders, stopped prices and reused ids.** `schedule.time` and
  `execution.availability.cutoff_local` default to `close`, with `schedule.close_margin` (0 minutes);
  `execution.unfilled` (`carry_closed`, or `cancel`); `universe.delisting.prices_stop_share` (0.9, none: off) and
  `reuse_after_sessions` (60, at least `stale_sessions + 2`); `evaluation.search.ledger_family_ratio` (5, out of the
  variant hash). Model params are hashed as the model validates them (`models.base.params_dump`).
- **Decisions and the price cutoff at each calendar's close.** At the defaults a decision is taken at its
  session's close (`close_utc`, early closes included, plus `close_margin`) and a price known before the
  session's close trades at it; `AvailabilityRule` compares instants (its `cutoff_local` accepts `close`, its
  default; `cutoff_instant(day)`), which fixes `24/7`, where every decision went to the next session. Daily
  sheets off XNYS at the defaults now fill (at 16:00 their orders were replaced before their session).
  `validate`'s `fill_time` question is worded from the calendar's close.
- **The data fingerprint identifies the data.** Snapshot inputs carry their source's table roles other than
  `observations` (`SnapshotInput.roles`), so reading a table as system knowledge changes the fingerprint (a prepared
  run of the other reading is `[prepared_mismatch]`). File sources hash the bytes they parse; a file changed on disk
  after it was read refuses the run (`[source_changed]`); `collect_inputs(basis="disk")` and the sources'
  `disk_fingerprint()` hash the disk as it stands, `read_fingerprint()` and `basis="read"` the bytes read
  (`sources.base.source_inputs`; every catalog view forwards both); `verify_snapshot` refuses a changed disk and a
  catalog that read other bytes than the disk holds. `load_embedding_set` takes `files=` (bytes
  already read).
- **Dates of input rows.** A close, level or return dated more than one session after the local date of its
  `known_at` is refused (`[dated_after_known]`, `instruments.DATED_AFTER_KNOWN_SLACK_SESSIONS`). A dividend or split
  dated on a day that is not a session moves to the next session in both `non_session_rows` modes
  (`actions_moved_to_session`), in the tracker, `MarketReader` and the reference path; two landing on one session
  are refused (`[action_session_collision]`), and so is a post-split dividend moved across a split
  (`[dividend_crosses_split]`); both read the latest non-neutral value of each date up to the period's end. Rows known
  before their session's close are counted (`value_rows_known_before_close`). `validate` lists the first refusal of
  each series (`InstrumentBook.input_problems`).
- **Run status, cash rate and costs checks.** `backtest status` exits 1 when the observed state is `failed` (an
  interrupted run included), 0 otherwise. With the data, `validate` warns `decimal_rate_above_one` (a decimal rate
  above 1.0 in absolute value: "did you mean units: percent?") and `cash_rate_high` (a rate above 15 % a year in
  either unit, on the whole series known at `period.as_of`), and `Validation.checked["cash_rate"]` always states
  the period's mean annual cash rate; `explain_sheet(sheet, catalog=...)` and `backtest explain --with-data` state
  it too ("not read" without the data). The `costs` question stays open while any traded class leaves `cost_bp`
  undeclared (`validate.traded_classes`: a class no universe name can reach, such as an index class only the
  benchmark reads, does not count).
- **Corrected fills re-priced.** A fill at a print corrected later (the same evening or after the next print) is
  re-priced at constant units: cash pays the value and cost differences in a new `repricing` leg at the fill
  session, the value held through a print corrected after the next one is attributed back to that session, and
  the counter and disclosure `fills_repriced` replace the counter `fills_on_corrected_prices`. The journal lines
  gain `repriced` (omitted when empty), read by the cash recompute, `nulls.gross_returns` and
  `costs.session_cost_terms`; the check with data gains `repricing_rederived` (both ways). `OlderCorrection` gains
  `ratio`, `carried_to` and `after`; a correction's ratio is the level's (a dividend booked in the corrected
  session's growth does not scale), and through such a dividend the level from the next mark on is rescaled by
  `after`. A corrected resume print moves its reversal. `late_dividend_through_bad_print` discloses a late
  action's cash grown through a print corrected later (not redone); a rescale that leaves a flow unattributed is
  `[ledger_rescale]`. A delisted holding's fill at its corrected stale mark is re-priced too, and its exit-return change goes
  to the delisting session. The registered statistic's booked returns place an older correction on its session.
  `repricing_large` and `benchmark_fills_repriced` are disclosed.
- **Orders replaced before their session.** A schedule whose orders mostly go to a session that closes after the
  next decision (an explicit 16:00 daily off XNYS, `lag_sessions: 1` daily) is refused, `[orders_cannot_fill]`,
  before the ledger records it: at least `execution.ORDERS_REPLACED_REFUSE_SHARE` (0.5) of the decisions and at
  least `ORDERS_REPLACED_REFUSE_MIN` (5) of them. The refusal names its fixes (a lag of 0 first, `cutoff_local:
  close` to trade the same session, the defaults, deciding less often); below it the run discloses
  `orders_replaced_before_session` with the orders cancelled. `validate` reports it at `schedule.time` (at
  `execution.availability.lag_sessions` for a lagged schedule) and, with a catalog, warns
  `fills_wait_for_publication` (`FILLS_WAIT_WARN_SHARE`, 0.1) with a fix the sheet accepts.
- **Carried orders** (`execution.unfilled: carry_closed`, the default). An order still unfilled at the next
  decision whose session has closed (its price published late, or the name did not trade) is kept pending, and
  the next orders are sized net of it (`w E / L - u_held - u_carried`, over the target's names, the held names and
  the names with a carried order); `orders_carried` counts and discloses them. `cancel` cancels them as before
  (`cancelled_after_session_closed`) and reproduces the `7beb545` booking. A carried order on a name stale at a
  decision taken before the close is cancelled `stale` at the decision. Several orders of one name filling on one
  print book one trade of their net units, one cost on the net value (each order keeps its record, the cost split
  by `|units|`); `filled_after_first_session` discloses a fill at a session after the order's first. Turnover and
  exposure at a decision count carried units as held at the last level (none at an equity at or below zero);
  `PortfolioState.pending` shows them to a model. The executor protocol is `settle(at) -> (cancelled, carried)`,
  `place`, `on_mark` (a list of trades), `cancel` (a count) and `pending()` (a list of orders per entity, oldest
  first); `DefaultExecutor` and `get_executor` take the required keywords `calendar` and `unfilled`.
- **The journal of carried and netted orders.** Journal lines gain `carried` (omitted when empty: `{entity,
  decision, units, first_session, value}`) and each cancellation its order's `decision` (omitted when unknown), so
  a journal written before hashes as written. Without data, each order is followed from its decision to its one
  fill or cancellation (carried once per line at every decision between, constant units and first session; a
  carried trade is its carried value grown to the fill; a cancellation of an earlier decision's order has its
  carried line); a decision without a target holds trades of carried orders only; a moved target name has an order
  (`journal.ORDER_WEIGHT_TOL`); exposure and turnover add the carried values; a name's fills on one print tie to
  one trade step at their net value, share one level and split the cost by `|units|`. With data: a carried
  order's session had closed by the carrying decision and its fill was not known then; under `carry_closed` an
  `unfilled` cancellation's session had not closed; a netted cost is the net value at the class's `cost_bp`.
  `costs.session_cost_terms` counts a netted fill at its net value as traded.
  The check with data re-derives the lines' `levels` from the revisions of booked prints both ways
  (`levels_rederived`); the reference records a revision of a reused id's first print, as the ledger books one.
- **A price file that stops, sparse prints.** When a share of at least the class's `prices_stop_share` (its own,
  `off` to disable it, else the universe's 0.9) of the names live at the start of a window of `stale_sessions + 1`
  closes goes stale in it (a staggered stop, renamed ids), the run is refused (`[prices_stop]`). The rule is replayed
  before the run close by close on the prints known then (publication lags), so a refused run records no ledger
  entry; a class whose prices all stop before the period is refused too, and so are names printing sparsely, each
  name's spacing at or above `stale_sessions` (`[sparse_prints]`); `validate` reports both. `names_stopped_together`
  (3), `sparse_names` and `constant_prints_at_end` are disclosed (`universe.pre_run_checks`, `StopWindow`,
  `prices_stop_check`, `class_share`; `universe.delisting.names_stopped_together` and `sparse_share` are sheet
  fields). `PointInTimeView.panel_first_known` is a logged read.
- **Reused ids and bounded reversals.** A name that prints again after at least `reuse_after_sessions` sessions
  without a price is a new instrument (tracker, `MarketReader`, ledger, reference, journal check and
  `next_period_returns` alike): the restart keeps the actions dated after it, `MarketReader` decides it on the
  prints in arrival order, and a class sets `resume_beyond_bound: reverse` for permanent ids. Shorter gaps book the
  reversal. Disclosed: `delisting_reversed` (and the counter `reversals`), `prices_resumed_as_new` (the amount not
  booked back for a held name, from `FirstMark.across`), `late_after_reuse` and `implausible_growth`
  (`universe.delisting.implausible_growth`, 5). `MarkTracker(book, reuse_after_sessions=)`,
  `InstrumentBook(..., reuse_after_sessions=)`.
- **Useful gain.** `evaluation.useful_gain` (default 0.01, a return a year above the reference; at least 0; for a
  return quantity, a value moved from the default below `abs(hypothesis.threshold)` × 252 is refused,
  `[useful_gain_below_threshold]`) says what gain is worth having; `explain` states it. It leaves the variant hash
  and enters the sheet hash; ledger start entries record it (`search.useful_gain_changed`).
- **Every result concludes.** `result.json` gains `conclusion` (does it gain, can we conclude: status, sentences,
  numbers, why, next actions) and `plain.gain_text`, `plain.conclusion_text`; the conclusion's useful gain is
  `evaluation.useful_gain` raised to the hypothesis threshold a year (`sheet.effective_useful_gain`), which `explain`
  now states (shortfall and either-way wordings for `less` and `two_sided`). A run whose family recorded another
  useful gain discloses `useful_gain_changed`. `Evaluation.gain_inputs` holds the judged series' volatility, the
  arithmetic mean net return and the reference's compounded return.
- **`backtest show` concludes.** `ReadResult.conclusion` (`conclusion_of`: the stored block, or one computed from an
  older result's stored fields and its own sheet's useful gain, `computed_later: true`) and
  `ReadResult.conclusion_now` (the same block on today's count and tries, `None` without a count now); `backtest
  show` prints both, and its `plain` line starts with the status at the run and today ("At the run: significant
  after 1 try; today: cannot conclude after 31 tries.").
- **The answer first.** The backtest report opens with "The answer" (the gain line, the conclusion sentence,
  `why` and the `next` actions); for a result written before results carried a `conclusion` it computes the block
  from the stored fields (`computed_later`, the default useful gain) and says so, and a `conclusion` that is not a
  block joins `missing`. Its plain box lists `gain_text` and `conclusion_text` first. The `backtest run` summary
  gains `conclusion` (`label`, `status`, `gain`, `text`).
- **A guide for language-model clients.** `quant-lab guide` prints a one-page guide shipped in the package
  (`quant_lab/guides/for_llm_clients.md`): what to ask before a run (`validate`'s questions and `can_conclude`),
  what to show after it (the two sentences first, `why` on request), what to offer (`next` only), and three rules
  with their reason. "For MCP clients" in `docs/BACKTEST.md` points to it first and stays the field reference.
- **Three silent errors.** A cash rate whose series stopped is no longer carried for ever: past
  `cash.rate.max_age_days` (220) a day counts as one without a known rate, and `cash_rate_missing` says when the
  series stopped. `inverse_vol` needs `portfolio.vol_min_returns` returns inside `vol_lookback` (20, or half of the
  lookback when that is less): a name below gets no position, counted in `vol_short_history`. A model that declares
  `needs_labels` is refused before the run (`[labels_unavailable]`) instead of being trained on an empty set.

**Migration notes.** Nothing published changes; these are for code and data written against the development tree
before the backtest engine. Reinstall a source checkout (`pip install -e .`) after pulling: results name
the version recorded at installation:

- `stats.random_null.unigram_pool` (also `quant_lab.stats.unigram_pool`) is factored out of the study runner,
  with the same output; the runner calls it.
- The strategy sheet schema adds `evaluation.nulls.kind`, `evaluation.nulls.random_text`,
  `evaluation.nulls.random_text_draws`, the baseline objects (`{encoder_free: {measure, measure_params}}`; a
  baseline was a name), `evaluation.benchmark` and `evaluation.predictive_se`; `evaluation.nulls.draws` is at
  least 20 when set (was 1).
- **Every sheet hash changes**: the hash dumps defaults, and the evaluation parameters (`on_bankrupt`,
  `ruin_level`, `equal_weight`, `net_leg`, `search`, `nulls.time_shift`) have some. A run directory written before
  is bound to its old sheet hash, its journal still checks, but its evaluation is not upgraded (its `result.json`
  carries `p_gross`): **rerun the sheet**.
- **`NULL_REVISION` 2**: a null checkpoint written before it is refused by its head (a run directory's is moved
  aside, `null_checkpoint_discarded`, and the leg reruns).
- **Ledger start entries gain `variant_hash` and `inference_hash`**, both left out of the dump when absent, so an
  older ledger keeps its chain and counts its entries by sheet hash (they never merge). A sheet rerun under this
  version is one more variant there: start a fresh ledger, or declare a family. An earlier install refuses a ledger
  with the new entries: do not share a ledger between versions. `family` leaves the variant hash, and a sheet
  without `family` is counted in its sheet id's family, not the whole ledger (`search.FAMILY_DEFAULT`; `"*"` for
  the whole ledger).
- **Renamed and removed result fields**: `NullReport.observed_gross` and `p_gross` are gone (`observed` and `p` are
  the compared statistic, gross for a strategy-return quantity; `observed_net` and `p_net` beside, `compared_on`
  says which), so `nulls.*.p` and `decision["null_p"]` change meaning under the same schema id. The time-shift
  reasons are `independent_shifts_below_min` (was `independent_shifts_below_20`) and `finite_shifts_below_min`
  (was `null_draws_below_20`). The `equal_weight_levered` baseline is gone (the equal-weight baseline is held at
  the book's exposure). `combined_null_p` no longer gives NaN for a leg disclosing `null_net_anticonservative`.
- **New exit-3 reasons**: `decision["degraded_reasons"]` (the `not_enough_data` reasons, then `bankrupt`,
  `net_leg_reference_bankrupt`, `net_leg_exposure_clamped`) is what a client reads for exit 3; `not_enough_data`
  alone misses them. `--degraded-ok` gives exit 0.
- A run whose attribution equity reaches zero has a floored equity frame by default (`on_bankrupt: stop`): its
  `equity.parquet`, the returns the ledger stores and every figure read from them stop at the bankruptcy session.
  `on_bankrupt: continue` gives the earlier frame.
- `search.COMMON_DATES_MIN` is a dict by frequency (was the int 252; `rho_bar_matrix` keeps 252 as its default): a
  ledger re-read can give a smaller N_eff for per-decision series. `evaluation.search` minimums are at least
  `COMMON_DATES_FLOOR` (30): a stored sheet that set one between 2 and 29 is refused.
- `shift_offsets` returns a list; a long daily run's time-shift p has another denominator (`max_offsets`).
- `jobs.PHASES` grows (`baselines`, `nulls`, `random_text`, `time_shift` between `lookahead` and `writing`): a
  client that polls `status.json` must accept the new phases.
- A long-only or levered book's `decision.analytic_p_corrected` and minimum detectable effect change (the net
  leg); the `costs` question of a short book now asks the borrow fee.
- `decision.correction` and `search.correction` are `sidak` where they were `dsr`, and
  `decision.analytic_p_corrected` is the Šidák p, not `1 − DSR`; `decision.dsr` and `search.dsr` keep their values
  as an indication. `mde[q]` is the t form (`method: t`, with `se`); `mde.sharpe`, `mde.sharpe_annualised`,
  `mde.se_sharpe` and the DSR form's `value` and `level` move under `mde[q].dsr_form`. `mde_t` values change
  slightly (exact power: smaller on few degrees of freedom); a `mde_t` call with a power not above the level is
  refused. A result written before still loads (`correction: dsr` stays valid).
- **`evaluation.useful_gain` moves every sheet hash once.** It made the sheet hash revision 3
  (revision 1: the hash of quant-lab `7beb545`; revision 2: the hash of quant-lab `8063f1a`, the canonical sheet
  without `useful_gain`); variant, inference, rename and seedless hashes do not move. A run directory written by
  `8063f1a` still checks, with and without data: `earlier_sheet_hash(sheet, revision=2)` recognises its sheet
  (`earlier_sheet_hash` takes `revision`, default 1), and so does `effective_trials` for a ledger start written then;
  such a start ran at the default useful gain (0.01) and `useful_gain_changed` counts it as such. A null checkpoint
  written before it is bound to the old sheet hash: a run directory's own checkpoint (`nulls/<kind>.jsonl`) is moved aside on resume
  (`null_checkpoint_discarded`) and the leg reruns; a checkpoint given explicitly (`run_null(checkpoint=...)`) is
  refused (`[bad_checkpoint]`). Older code refuses
  a sheet that writes `useful_gain` and a ledger whose start entries record it (entries forbid unknown fields): do
  not share a ledger between versions.
- **`cash.rate.max_age_days` and `portfolio.vol_min_returns` move every sheet hash once more**: this version writes
  revision 4 (revision 3: the hash of quant-lab `0b08185`, the canonical sheet without both). Variant hashes do
  not move at the defaults, so a rerun is not another trial, but its result can: a run whose cash rate had
  stopped, or whose `inverse_vol` book held names with fewer than 20 returns, differs from the one recorded.
  Run directories and ledger starts of revision 3 are still recognised (`earlier_sheet_hash(sheet, revision=3)`);
  null checkpoints written before are discarded on resume, as above.
- **New result fields** `conclusion`, `plain.gain_text` and `plain.conclusion_text`: code before this version
  refuses a result that carries them (records forbid unknown fields); a result written before loads with them
  absent (`None`). `conclusion.gain.gains` is `yes`, `no`, `even` (a tie at the precision shown) or
  `not_a_return`; a bankrupt book always reads `no`. Exit codes are unchanged: `3` still means a degraded run, and
  its `conclusion.status` may still be `cannot_conclude` when the main test settles it alone.
- `validate`'s `can_conclude` gives two figures, `bar_needed` (the Sharpe ratio a result will have to clear) and
  `sharpe_needed` (the one from which a true effect is caught most of the time), both on Student's t with the
  run's EWC degrees of freedom, so `sharpe_needed` moves up slightly from the normal figure. `explain` ends with
  "Every run of this version is exploratory: its conclusion is to be confirmed once on a period kept aside."; the
  `explain_*` and `validate_*` goldens change with it.
- `--ledger off` runs (and runs of the library with `RunOptions(ledger=False)`) are degraded (`not_recorded`)
  and exit 3.
- Annual figures read 252 sessions as a year on every calendar (`metrics.PERIODS_PER_YEAR`): on a `24/7` calendar
  they are not a calendar year's.
- `private_ledger` is now `ledger_not_default`, and it fires for a `QUANT_LAB_LEDGER` ledger too (a run recorded
  in any ledger other than `~/.quant-lab/ledger/` carries it). Start entries gain `seedless_hash` and `rename_hash`
  (the variant fields without the seed and the sheet id, and without the sheet id; left out of the dump when absent,
  so older entries keep their hashes; earlier code refuses a ledger holding new entries). A sheet whose id alone
  changed on an identical series adds no trial (`seed_variants`), and an id and family rename is detected. Across
  the upgrade, an entry written before these hashes is matched by its variant hash: a family rename is detected, an
  id and family rename is not (only `backtest show` finds it, by its identical stored series), and a seed or id twin
  counts as a trial until the old variant is rerun.
- `result.json` gains `ledger` (absent in older results, which `read_result` matches by content). The schema id
  stays `backtest-result/v1` and its records forbid unknown fields, so code before this version refuses a new
  `result.json` (`[bad_result]`): read new results with this version.
- N_eff moves: each pair's correlation is scaled by its overlap share (partly overlapping series count as more
  trials), and an identical series under another setting than the seed or the sheet id adds a trial
  (`test_variants`); a ledger re-read gives a larger N_eff for such families.
  `evaluation.net_leg.exposure_threshold` is at most 1: a stored sheet above it is refused.
- **Sheet, booking and variant hashes change once more**: the new defaulted fields (`schedule.time` and
  `close_margin`, `execution.availability.cutoff_local` and `unfilled`, `universe.delisting.prices_stop_share`,
  `reuse_after_sessions`, `implausible_growth`, `names_stopped_together` and `sparse_share`,
  `evaluation.search.ledger_family_ratio`, each class's `resume_beyond_bound` and `prices_stop_share`) enter every
  sheet hash and every booking hash (a prepared run built before is `[prepared_mismatch]`: rerun), model params
  are hashed as validated (a default written or left out is one sheet; refused params raise `[bad_model_params]`
  before hashing), and `VARIANT_REVISION` is 2, so every variant hash changes: a family that spans the change
  counts its old and new entries as different variants (start a new ledger, or accept the larger N). A sheet that
  wrote `time: "16:00"` or `cutoff_local: "16:00"` is now a non-default leaf, another variant than the default.
- **Decision instants move**: an XNYS sheet at the defaults keeps its decisions except on early-close days
  (16:00 becomes 13:00 local); a sheet off XNYS at the defaults decides at its exchange's close, so a weekly or
  monthly sheet on XLON sees the decision day's close when that close is known at the close (plus the margin);
  it saw the previous one. Write `time: "16:00"` and `cutoff_local: "16:00"` to keep the earlier instants.
  `AvailabilityRule()` defaults to `cutoff_local="close"` (the same answers on XNYS); `PanelDesign`'s default
  rule keeps a 16:00 cutoff.
- **Now `[decision_after_as_of]`**: a `24/7` sheet whose `as_of` is 23:59:59 of `period.end` (its last decision
  is at 00:00 the next day), and an XNYS sheet whose `as_of` is the last close plus a margin shorter than
  `close_margin`. Move `as_of` later.
- **Explicit earlier times off XNYS**: a sheet off XNYS that wrote only an earlier `time` (say 16:00 on XLON)
  and left `cutoff_local` at its default now fills at the same session's close (the cutoff is the close, not
  16:00); before it filled at the next session's.
- **Studies keep 16:00**: a study's `availability.cutoff_local` still defaults to "16:00", so off XNYS a
  study's effect can include the move from a session to the next one, which a default backtest (deciding at the
  close) does not earn; `schedule.time: "16:00"` and `cutoff_local: "16:00"` restore the alignment.
- **Model authors**: sheet hashes read the params as the model validates them, so adding a defaulted parameter
  to a model without a version bump moves the sheet hash of every sheet naming that model and version; bump
  the version. A sheet whose model is not installed hashes its params as written (`sheet_hash_status` says
  the hash is provisional); a check against a recorded hash refuses it (`[model_not_installed]`).
- **Data fingerprints change only for a catalog with a `system_knowledge` table** (its roles enter the fingerprint);
  a manifest without `roles` reads and keeps its id. A file source edited after it was built is `[source_changed]`
  (it gave the new hash before, over data parsed from the old bytes): rebuild the catalog after editing its files.
- `non_session_rows` applies to closes, levels and returns only: a weekend or holiday dividend or split, refused or
  dropped before, now moves to the next session (a `drop` run that lost a split books it). Data with a value row
  dated more than one session after it was known, or two actions on one session, is refused: fix the rows (a value
  fixed in advance is still earned at its session: stamp `known_at` at that session's close).
- `backtest status` exits 1 on a failed or interrupted run (a client that read only the JSON is unchanged). The
  `validate` JSON gains `checked` (`cash_rate`); `explain` with a cash rate gains one sentence (the mean rate,
  "not read" without the data); a sheet whose other classes declare costs reopens the `costs` question for a
  traded class without one.
- A run with a fill at a corrected print books other P&L (no phantom gain or loss) and every journal line carries
  the `repricing` leg: an earlier reader refuses these journals (unknown leg); journals written before read and
  check unchanged (the missing leg reads as 0).
- **Refused schedules and carried orders change bookings**: a daily sheet that wrote `time: "16:00"` off XNYS, or
  daily with `lag_sessions` above 0, is refused (`[orders_cannot_fill]`); a sheet whose closes are known after its
  next decision now carries those orders and fills them (it cancelled them); write `execution.unfilled: cancel` for
  the earlier booking. Code that called `DefaultExecutor(rule, book)` or `get_executor(name, rule, book)` passes
  `calendar=` and `unfilled=`; code that read `pending()[entity]` as one `Order`, `on_mark` as one trade or `cancel`
  as a bool reads a list, a list and a count.
- **New refusals for stopping and sparse data**: a sheet whose class has every name (or 90 %) of those live at
  the start of a window of `stale_sessions + 1` closes stop in it, a one-name class included, is `[prices_stop]`
  (it booked delistings), and so is a class whose prices all stop before the period; monthly or quarterly prints are
  `[sparse_prints]` (they booked churn at -30 %). Raise `stale_sessions`, extend or cut the data, or set
  `prices_stop_share: null`.
- **A name back after 60 sessions is a new instrument**: a delisting whose prices resume that late keeps its exit
  (it booked a reversal at the resumed price, a gain when a ticker was reused). Use permanent ids, or set
  `resume_beyond_bound: reverse` on the class. `reuse_after_sessions` must now be at least `stale_sessions + 2`
  (was above `stale_sessions`): a stored sheet with `reuse_after_sessions = stale_sessions + 1` is refused
  (`[reuse_not_after_stale]`).
- **Run directories written before**: their sheets hash otherwise now. `journal check` recognises a run of variant
  revision 1 by the hash its sheet had then (`sheet.earlier_sheet_hash`): the check without data holds; the check
  with data is refused `[earlier_version]` (its re-derivation follows this version's rules): check such a run
  with the version that wrote it.
- **Renamed and changed for clients**: the counter `fills_on_corrected_prices` is now `fills_repriced` (a re-priced
  fill, disclosed with the same name); the `fill_time` question's options are now `close` for both
  fields (the default), the same with `schedule.close_margin: 15`, and an explicit time an hour before the
  calendar's close with the cutoff at the close; they were `16:00`/`16:00`, `15:30`/`16:00` and `09:00`/`16:00`: a
  client that stored an option's patch reads it again from `validate`. `validate` adds the warning `fills_at_the_same_close` (an explicit
  time before the close with the cutoff at the close fills that same session).
- **Refusal codes added** (each message names its fix; see "For MCP clients" in `docs/BACKTEST.md`):
  `[orders_cannot_fill]`, `[margin_without_close]`, `[prices_stop]`, `[sparse_prints]`, `[dated_after_known]`,
  `[action_session_collision]`, `[dividend_crosses_split]`, `[source_changed]`, `[reuse_not_after_stale]`,
  `[bad_model_params]`, `[model_not_installed]`, `[earlier_version]`. The data and schedule refusals come before the search ledger's
  start entry, so a refused run records no trial.
- `Validation.to_dict()` adds `can_conclude`, and `validate` may warn `hard_to_conclude`; the CLI's `validate`
  now reads the search ledger by default (`--ledger off` reads none). The golden `validate_*.json` outputs change.

### The generic core

The generic, point-in-time core, tested on synthetic data only.

- **Changed before release: long-run variance.** Every HAC test (`ols_hac`, `fama_macbeth`,
  `quantile_sorts`, new `hac_mean`) defaults to the EWC estimator of Lazarus, Lewis, Stock and Watson (2018)
  with Student's t(ν) p-values, ν = ⌊0.4·T^(2/3)⌋: the size of the t of a mean is 4.8–5.8 % from 12 to 120
  periods (it was 19.6 % at 12 periods with Newey–West 6 lags). New `lrv` option and study key: `ewc`, `nw`
  (S = ⌈1.3·T^(1/2)⌉ with simulated fixed-b p-values, `tools/fixed_b_bartlett.py`) and `nw_legacy` (the
  earlier method). `nw_lags` and `p_dist` now require `lrv: nw_legacy`; a study that sets them otherwise is
  refused with the fix. Results record `lrv`, `nu`, `df` and `p_bound`; `analytic_p_oversized` is raised
  for `nw_legacy` below 60 periods and for every `ols_hac` test below 60 rows; a short time-symmetric series returns `degenerate_lrv`. Analysis hashes of studies change
  (the new key is part of every test). No result had been published.

- **Data and point in time.** Records with two clocks (`Document`, `Chunk`, `Event`, `KnownAt`),
  bitemporal series (`SeriesFrame`), the `PointInTimeView` as the only door to data, availability rules
  (16:00 local cutoff, next session, daylight saving and early closes), truncation-invariance testing
  with truncated and adversarial future catalogs, and data snapshots. `PointInTimeView.at(t)` gives a
  view at an earlier instant and `table_role` the role a source declares for a table; a series row with
  no clock is refused with `[missing_time]`.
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
  controls) and point-in-time panels (forward abnormal returns against the point-in-time universe). Each
  row's measures are computed in a view at the row's own instant (a panel row's decision instant, an
  event row's aligned instant); a row whose document was published later is dropped as
  `item_not_known` and disclosed. A panel row whose own series ends inside a window is dropped
  (`own_series_ended: drop`, a disclosed survivorship choice) or held as cash (`to_cash`).
- **Inference.** Partial Spearman, OLS with Newey–West, Fama–MacBeth, quantile sorts,
  Pesaran–Timmermann, the date-shift placebo, Freedman–Lane permutations, the random-text null (random
  vectors and a unigram token pool), Benjamini–Hochberg and Holm, Fisher-z power, the decision rule, and
  the `analytic_p_oversized` flag for short Newey–West series (Fama–MacBeth and sorts below 60 periods,
  OLS with Newey–West below 60 events, all with a Student's t p by default).
- **Studies.** Declarative study and pre-registration files with an analysis hash, a validator, the
  runner and its result file, the dry run on random text (null location, placebo, look-ahead and sample
  drift legs; look-ahead checks every kept event's document at its row's instant, and a measure without
  look-ahead evidence makes the dry run suspect), the confirmatory gate (committed, pushed, ordered before
  the data snapshot, clean bound dry run, null size, prospective arm, anchor dates; the dry run's snapshot
  recorded next to the run's) and the gated confirmatory run. A test in several families is supported
  only if every family supports it; the null's size counts usable draws; a tested panel window that
  straddles the decision is a validator problem.
- **Reports.** Academic reports that open with a generated plain-language box, with limitations and
  disclosures generated from the result; a "yes" capped at moderate confidence when a robustness leg
  contradicts it (placebo, post-cutoff side, encoder-free sibling); narratives whose numbers come from
  placeholders; the numbers-in-prose and jargon lint.
- **Command line.** `quant-lab` with `sources check`, `snapshot create|verify`, `embed`, `dryrun`, `run`
  (`--confirmatory`), `null`, `prereg check|hash`, `report`, `report lint`, `power`, `schema` and
  `graph-rule compare`; exit codes 0, 1 and 3. The printed JSON schemas carry their `$id`.
- **Examples and documentation.** Two synthetic examples with a planted effect (event and panel), run
  end to end in the tests; README with the plain-language opening and the five rules;
  `docs/PUBLIC_API.md`, `docs/METHODS.md` (generated from the measure registry), `docs/POINT_IN_TIME.md`
  and `docs/INFERENCE.md`.
