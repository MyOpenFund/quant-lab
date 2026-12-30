# Backtest engine

The decision-date engine of `quant_lab.backtest`: the strategy sheet and its validation, the clocks, marks and
fills, the ledger, the input services, the journal and its checks, the look-ahead test, the registered quantity
and its checks (the benchmark run, the registered statistic, the nulls, the evaluation), the result and the run
directory, the search ledger, `explain` and the schemas, the command line, and the parameters register.

## The strategy sheet

A strategy variant is one YAML file, schema `quant-lab/strategy/v1` (`StrategySheet`, `load_sheet`). Unknown
keys are refused at every level; each refusal is a `SheetError` (`[bad_sheet]`) with one `SheetProblem` per
field (dotted path, code, message, fix), and a feature of a later version is refused with `not_yet_supported`.
`examples/price_momentum/strategy.yaml` is a complete sheet.

| Block | Keys (default) |
|---|---|
| top level | `schema`, `id`, `label`, `question`, `family`, `seed` (0), `description` |
| `period` | `start`, `end` (dates, the decisions' range), `as_of` (aware UTC: the root view's instant; booking runs to it) |
| `sources` | the core's source specs (`kind`, `name`, `config`); relative paths resolve from the sheet's folder, `${ENV}` in `config` only |
| `instruments.<class>` | `kind`: `price` (`close`, `dividends`, `splits`, `dividend_basis` `post_split`), `index` (`level`) or `return` (`returns`); `source`, `currency` (one currency per sheet), `cost_bp` (none), `entities`, `rebase_min_sessions` (20), `rebase_tolerance` (1e-6), `non_session_rows` (`refuse`, or `drop`; closes, levels and returns only), `resume_beyond_bound` (`new_instrument`, or `reverse`), `prices_stop_share` (none: the universe's; a share; `off`) |
| `cash` | `rate` (`source`, `series_id`, `entity`, `units` `percent` or `decimal`, `max_age_days` 220; none), `short_borrow_bp` (25), `financing_spread_bp` (50), `initial_equity` (1.0) |
| `universe` | exactly one of `static` (`entities`, `selected_at`) and `members` (`source`, `series_id`); `min_size` (1); `delisting` (`stale_sessions` 5, `delisting_return` long -0.30, short 0.0, `prices_stop_share` 0.9 (in (0, 1]; none: off), `reuse_after_sessions` 60 (at least `stale_sessions + 2`, else `[reuse_not_after_stale]`), `implausible_growth` 5.0, `names_stopped_together` 3, `sparse_share` 0.9, `exits` (none; `source`, `match_sessions` 5, `takeover_return` 0 and 0, `unexplained_stops` `refuse`: [exits by reason](#exits-by-reason))) |
| `schedule` | `calendar` (`XNYS`), exactly one of `daily: true`, `weekly: mon..fri`, `monthly: first\|last`; `roll` (`next`), `time` (`close`, or a local `"HH:MM"`), `close_margin` (0 minutes, at most 720; with `time: close` only, else `[margin_without_close]`) |
| `signal` | `model` (`name`, `version`, `params`; [`rule`](#signals-written-as-formulas) writes a signal as formulas), `inputs`, `refit` (`never`, or `{every: n}` decisions) |
| `portfolio` | exactly one rule of `rank`, `quantile` (`n`, `long`, `short`), `top_k` (`k`, `short_k`), `threshold` (`long_above`, `short_below`), `score`, `slots` (one equal slot per name: [formulas](#signals-written-as-formulas)); `weighting` (`equal`, `score`, `inverse_vol` with `vol_lookback` 63 and `vol_min_returns`: 20, or half of `vol_lookback` when that is less; at most `vol_lookback`, else `[vol_min_returns_above_lookback]`), `max_weight`, `gross` (1.0), `net`, `long_only` |
| `execution` | `availability` (`cutoff_local` `close`, or a local `"HH:MM"`; `lag_sessions` 0), `fill` (`next_close`), `executor` (`default`), `unfilled` (`carry_closed`, or `cancel`) |
| `hypothesis` | `quantity` (`excess_return`, `alpha`, `active_return`, `signal_link`; `metric` is a later version), `benchmark` (`instrument`, `entity`: required by `alpha` and `active_return`, refused on `signal_link` with `[benchmark_unused]`), `direction` (`greater`, `less`, `two_sided`), `threshold` (0) (recorded; an exploratory run judges nothing) |
| `evaluation` | `metrics`, `baselines` (none; `equal_weight` and `{encoder_free: {measure, measure_params}}`, each once), `nulls` (`draws` none, at least 20 when set; `kind` `auto`, `relabel` or `time_shift`; `random_text` `auto` or `off`; `random_text_draws`, default `draws`, at least 20; `time_shift`: `min_independent` 20, `margin_sessions` 20, `max_offsets` 500, at least `min_independent`), `predictive_se` (`ols`, or `ewc`), `benchmark` (none; for runs without a hypothesis, refused beside one with `[benchmark_misplaced]`), `lookahead_check` (`on`), `lookahead_cuts` (3), `on_bankrupt` (`stop`, or `continue`), `ruin_level` (0: off; in [0, 1)), `equal_weight` (`exposure` `target_mean`, `realised_mean`, `declared` or a number within ±10; `cash_below` 0.05; `realised`; `target_gap` 0.05), `net_leg` (`against` `equal_weight`, `alpha` (needs a benchmark: `[benchmark_missing]`) or `cash`; `exposure_threshold` 0.2, at most 1), `search` (`common_dates_session` 252, `common_dates_decision` 60, `ledger_family_ratio` 5, at least 1), `useful_gain` (0.01: the smallest gain worth having, a return a year above the reference; at least 0; for a return quantity, a value moved from 0.01 below `abs(hypothesis.threshold)` × 252 is refused, `[useful_gain_below_threshold]`; not used by `signal_link`) |

`random_text_draws` is refused (`[random_text_draws_unused]`) when no random-text leg can run: `random_text: off`,
or no `nulls.draws`. Whether the model reads text is in its `ModelInfo`, not in the sheet, so a
`random_text_draws` on a model that reads no text parses; `validate_sheet` warns about it
(`random_text_without_text`).

`sheet_hash` identifies the sheet: the canonical JSON of the sheet with its defaults filled, without `label`,
`description` and the sources' `config` (a host path never identifies a sheet; the data fingerprint
identifies the data); `signal.model.params` enters as the model validates them (`models.base.params_dump`:
defaults filled, values coerced, so `{}`, `{lookback: 252, skip: 21}` and `{lookback: 252.0}` are one sheet;
a plugin is imported only for a model and version the registry lacks; an unknown model or version keeps its
params as written and the hash is provisional (`sheet_hash_status`, `backtest explain`'s `sheet_hash_note`);
refused params raise `[bad_model_params]` before the sheet and variant hashes; `booking_hash` holds no model).
A check against a recorded hash (`check_journal`, the ledger, the dry run, the null and evaluation entry points)
uses `verified_sheet_hash`, refused `[model_not_installed]` where the model is not installed rather than a
false mismatch. It covers `hypothesis` and `evaluation`, and binds the run directory, the journal, the
null checkpoints and the result; a new defaulted field changes every sheet hash once. `variant_hash` is what
makes the search ledger count another trial: the sha256 of `{"revision": VARIANT_REVISION, "fields": ...}`
over the canonical sheet's leaves that differ from their own field's default, at every depth (inside a
declared hypothesis, rule or rate block too), as dotted paths; a declared block without a leaf of its own, as
`rank: {}`, counts as present (`path: {}`). `variant_fields(sheet)` returns that mapping. It leaves out the
subtrees of `VARIANT_HASH_EXCLUDED`: `question` (its wording), `family` (the counts are scoped by family when
the ledger is read: declaring the default family, or moving a sheet to `*` and back, is not another trial; the
`id` stays hashed), `evaluation.nulls.draws`,
`nulls.random_text_draws`, `baselines`, `equal_weight.exposure`,
`lookahead_cuts`, `ruin_level`, `metrics`, `search.ledger_family_ratio` and `useful_gain`. They change the wording, a result's precision or what is shown
beside it, not the test: 20 and then 200 null draws of one sheet are one variant run twice, on one series of draws (the longest). Every other field
stays (`hypothesis`, `nulls.kind`, the benchmark, `predictive_se`, `on_bankrupt`, `net_leg`, `search`,
`lookahead_check`, `equal_weight.cash_below` (the net leg's matched book can be held at cash), the time shift's
`min_independent`, `margin_sessions` and `max_offsets`: lowering `min_independent` to get a p is a forking path, and each
`max_offsets` takes another subset of the shifts, so another p).
Equivalent cutoffs are not normalised: on XNYS `close`, `"16:00"`, `"17:00"` and `"23:59"` give the same
fills but are four sheet and variant hashes (conservative: the written choice is the identity).
`signal.model.params` is one leaf, compared with the model's own default dump (`{}` for a model with required
params or an unknown one). Hashing only non-default leaves keeps a variant hash when a later version adds a
defaulted field anywhere in the sheet; `VARIANT_REVISION` (2) is bumped only when a default's meaning changes
(2: carried orders, decisions at the close, params hashed as validated). `booking_hash` covers the blocks that decide the booked event stream (period, sources,
instruments, cash, universe, schedule, execution).

**Data identity.** A run records its data fingerprint (`data.snapshot.catalog_fingerprint`): the sorted inputs of
every source (name, sha256 of the bytes the source read, rows, latest known-at) with the roles of the tables other
than `observations` (`SnapshotInput.roles`), so a catalog that reads a table as system knowledge is other data (a
prepared run of it is `[prepared_mismatch]` for the honest catalog). File sources read each file once, hash those
bytes and parse them; a file changed on disk after its source read it refuses the run (`[source_changed]`:
rebuild the catalog), a file deleted since is `[source_not_found]`. The fingerprint binds the journal's genesis,
the measure cache and prepared reruns; see [POINT_IN_TIME.md](POINT_IN_TIME.md#snapshots).

## Validate

`validate_sheet(source, *, catalog=None, base_dir=None, confirmatory=False, ledger=None)` reads a sheet (a YAML
path, a raw mapping or a `StrategySheet`) and returns a `Validation`: `errors`, `warnings` (each a
`SheetProblem`: path, code, message, fix), `questions`, `checked_catalog`, `confirmatory` and `can_conclude`
(see [What the data can conclude on](#what-the-data-can-conclude-on)); `to_dict()` is its JSON form, with `ok`
(no error). It never raises on a bad sheet. Errors and warnings are sorted by (path, code, message), so
the output is deterministic.

**Errors** stop a run.
- Every sheet problem, in one list: later-version features first, then the schema (a problem that only
  restates a later feature is dropped), then the cross checks. When the schema fails, the source references
  of the raw mapping are still checked. `parse_sheet` raises the same list in one `SheetError`; an unset
  `${ENV}` is `missing_env` at `sources.<name>.config` (`parse_sheet` still raises `[missing_env]`).
- The model that cannot be built: `unknown_model`, `model_version_mismatch`, `bad_model_params` (unknown
  parameters included), at `signal.model.name`, `.version` or `.params`; and a model that declares
  `needs_labels` (`labels_unavailable`, at `signal.model.name`): this version builds no labels, so `fit` would
  train on an empty set. The run refuses it too, before the search ledger records a trial.
- A `text_source` or `measure_params.vector_source` the model reads but the sheet does not declare
  (`unknown_source`).
- What the run builds before its first decision, refused as the run would refuse it (`validate.BUILD_PATHS`): an
  unknown calendar (`unknown_calendar` at `schedule.calendar`; the data checks and the questions are then
  skipped, `catalog_not_checked`), the decision schedule (`decision_after_as_of` at `period.as_of`,
  `no_decisions`), and the executor (`unknown_executor` at `execution.executor`). With a catalog whose declared
  series all exist, the run's input checks (`InstrumentBook.input_problems`, the first refusal of each series:
  `not_a_session`, `bad_price`, `observed_after_known`, `dated_after_known`, `action_session_collision`, ... at
  `instruments`) and its universe rule (`UniverseRule.from_sheet`, at `universe`)
  on the data known at `period.as_of`.
- With a catalog (given, or built from the sources against `base_dir`, by default the sheet's folder): a
  source the catalog lacks (`unknown_source`), a class, rate or members series it lacks (`unknown_series`),
  and an entity of `instruments.<class>.entities`, `universe.static.entities` or `cash.rate.entity` with no row
  known at `period.as_of` (`unknown_entity`).
- With `confirmatory` (what the confirmatory gate will require): `hypothesis_required`; `cash_rate_required`
  for `excess_return` and `alpha`; `null_draws_too_few` below `MIN_CONFIRMATORY_NULL_DRAWS` (200) null draws,
  or random-text draws, on a text model; `baseline_missing` per required baseline; `lookahead_off`; and
  `benchmark_absent` when the named benchmark has no price known at `period.as_of` (its class's main series,
  within the class's `entities` when listed).

The required baselines are the evaluation's (`evaluate.required_baselines`, before a run), so `validate` and
the run never disagree: `equal_weight` for a `rank`, `quantile` or `top_k` rule or a universe of at least 10
names (a members universe counts), and an `encoder_free` sibling for an encoder-based measure; the benchmark
baseline is never declared (the evaluation adds it).

**Warnings** are accepted and disclosed: `no_costs` (every `cost_bp` none or 0), `nulls_off`,
`decimal_rate_above_one` and `cash_rate_high` (path `cash.rate`, with the data: see below),
`baseline_missing` and `lookahead_off` (exploratory), `score_in_slots` (a `score` formula held in `portfolio.slots`), `random_text_without_text` (`random_text_draws` on a
model that reads no text: neither documents nor vectors, `nulls.RANDOM_TEXT_INPUTS`, as the evaluation decides), `delisting_return_favourable` (a long return above 0 or a short return below 0),
`static_never_leaves` and `members_never_leave` (with the catalog, over a period longer than
`UNIVERSE_TURNOVER_MIN_YEARS` years: no static entity's last print is stale against the latest one, by the
sheet's stale rule, or no members row is 0 or below), `decisions_without_own_close` (with the catalog, at
`time: close`: at least `OWN_CLOSE_UNSEEN_MIN` decisions whose session's prices are known after them, with the
count and the median delay; set `close_margin`), and `catalog_not_checked` (the sheet has errors, no
catalog or base directory was given, or the sources cannot be built or read; the message names the error
code, never a path). With `confirmatory`, sources that cannot be built or read are a `catalog_not_checked`
error instead (a confirmatory run needs its data checked); without a catalog or a base directory it stays a
warning (the caller chose a check of the sheet alone) [OURS].

Before a run, `validate` also warns about what the run will disclose:
- `time_shift_unreachable` and `time_shift_tight` (path `evaluation.nulls.time_shift`) when the time shift is the
  main null (`nulls.kind: time_shift`, or `auto` on a static universe below `RELABEL_MEDIAN_MIN` names; a members
  universe is taken as relabelled before a run [OURS]): from `nulls.time_shift_plan(sheet, nominal=True)`, which
  reads no calendar. Unreachable: "the time shift needs <y> years of decisions for <n> independent shifts (a gap
  of <g> decisions); the period gives <a> years", one decimal. Tight (reachable with spare shifts covering less
  than the look-back): the same, then "reachable only if the first decision is scored, which needs <lookback>
  sessions of data before the period start".
- `time_shift_parameters_changed` and `search_parameters_changed` when `evaluation.nulls.time_shift` or
  `evaluation.search` holds a non-default value (the run discloses them under the same codes).
- `net_leg_will_judge` (path `evaluation.net_leg`; a long-biased or a short book) when the declared net exposure
  (`evaluate.declared_exposure`, `portfolio.effective_net`: `portfolio.net`, else the gross without a short leg,
  else 0, a leg the rule cannot hold leaving its share in cash, so a short-only book declares `-gross / 2`) is
  more than `evaluation.net_leg.exposure_threshold` from the registered
  quantity's reference exposure (`evaluate.REFERENCE_EXPOSURE`): the net leg will judge the book against the
  matched reference (the run measures the gap on the exposure `net_leg.match` names, which can differ).
- `benchmark_explains_little` (path `hypothesis.benchmark`) when an `alpha` or `active_return` hypothesis is
  tested on a book whose declared net exposure is within the threshold of 0: the pre-run proxy; the measured
  low beta is the evaluation's disclosure.

**The cash rate.** With the data, `validate` reads the cash rate as known at `period.as_of` (the latest version
of each valid date, for `cash.rate.entity`, else the series' first entity, as the run reads it;
`validate.cash_rate_series`) and warns, on the whole series:
- `decimal_rate_above_one` under `units: decimal` when a rate's absolute value is above `DECIMAL_RATE_WARN_ABOVE`
  (1.0): "did you mean units: percent?";
- `cash_rate_high` when a rate is above `CASH_RATE_WARN_ABOVE` (0.15 a year), read in the declared units:
  "check cash.rate.units and the series".

`Validation.checked["cash_rate"]` (in the JSON, `checked.cash_rate`) always states the period's mean annual cash
rate as the run accrues it (`validate.cash_accrual`): at each session close from `period.start` to `period.end`
the rate known at that close (the engine's reader, so a rate published late counts from its publication, and
without `cash.rate.entity` the first entity visible then) earns over the calendar days since the previous close
(none at the first close); the mean is over the days accrued at a known rate ("cash earns 1.50 % a year on
average over the period (2010-01-01 to 2019-12-31)"), and the days accrued with no known rate are counted apart
(cash earns nothing on them), with the date of the last value when it had grown older than
`cash.rate.max_age_days`. Without a declared rate it says "no cash rate declared: cash earns nothing";
without the data, "not read"; with a `cash.rate` error, "not read (cash.rate has errors)". The warnings read
every entity of the series when the sheet names none. `explain` states the same sentence when given the data
(`explain_sheet(sheet, catalog=...)`, `backtest explain --with-data`; data that cannot be read is said, with its
error code), else "not read".

**What the data can conclude on.** `can_conclude` (a `CanConclude`, None when the sheet does not parse, its
calendar is unknown or the period holds no session) is information shown before a run, not a question:
- `years`: the sessions of `schedule.calendar` from `period.start` to `period.end` over `PERIODS_PER_YEAR`
  (252); no data is read beyond the calendar, so the sentence speaks of the period, not of the data (prices that
  start later give the run fewer years than this).
- `tries`: the variants of the sheet's family recorded in the search ledger (`search_counts(...).family_variants`)
  plus one, unless a family start entry already has this sheet's `variant_hash` (`recorded: true`). Without a
  ledger (`ledger=None`, the library default, or `False`) it is one try, `tries_source: "no_ledger"`, with the
  note "no ledger read: counted as one try"; a ledger directory that does not exist reads as empty
  (`tries_source: "ledger"`); a ledger that cannot be read (damaged lines, bytes that are not text, a directory in place of the file) counts
  one try, `tries_source: "ledger_unreadable"`, with a note naming its error and the warning `ledger_unreadable`
  (path `family`): the figure may then be too hopeful.
  With more than one try the note says the run's own figures may differ a little: every variant counts as a
  whole try here, while the run counts similar variants as fewer (its N_eff).
- `level` (`evaluate.DECISION_LEVEL`, 0.05) and `corrected_level`, its Šidák level over `tries`.
- `sharpe_needed`: `conclusion.sharpe_needed(years, tries, direction, nu=ewc_nu(sessions))`,
  `(q(1 − a*) + q(0.80)) / √years` with `q` Student's t on the run's EWC degrees of freedom: the Sharpe ratio from
  which a true effect is caught most of the time; `bar_needed`: `q(1 − a*) / √years`, the Sharpe ratio a result
  will have to clear to be told apart from luck (lower: a result can clear the bar without power) [OURS: the
  independent-returns approximation; the run's own figures use the EWC t and N_eff, so the sentence says "about"];
  `a*` is halved for `two_sided`; `greater` without a hypothesis (whose sentence says a hypothesis must be declared
  first); None for `signal_link`, whose sentence says the test is on a rank correlation. A `less` sentence speaks
  of a shortfall below zero, a `two_sided` one of a Sharpe ratio further than the figure from zero, either way.
- `text`: the sentence ("With a period of 14 years and 12 tries counted, a result will have to clear a Sharpe
  ratio of about 0.72 to be told apart from luck, and a true Sharpe ratio is caught most of the time only from
  about 0.95 ..."), every number a placeholder on the block's fields (`validate.CAN_CONCLUDE_TEXT`, formatted by
  `conclusion.fill`: one decimal under two years); a period under a year reads "under a year".
- `note`: what the count leaves out, or None.

When `sharpe_needed` is above `CAN_CONCLUDE_WARN_SHARPE` (1.0 [OURS]), the warning `hard_to_conclude` (path
`period.start`) states the figure and asks whether a longer period is available.

**Questions** are the decisions a sheet leaves to a default and that change the result, in this order:
`hypothesis`, `costs` (a traded class leaves `cost_bp` undeclared, or a book with a short leg leaves
`cash.short_borrow_bp` undeclared), `cash` (no `cash.rate`), `selected_at` (a static universe), `delisting_return` (a members universe),
`benchmark` (the named benchmark absent from the catalog), `fill_time` (`schedule.time` or
`execution.availability.cutoff_local` not declared; worded from the calendar's regular close, with the options
`close`, `close` plus a 15-minute margin and an hour before the close), `model_card` (a model whose `ModelInfo.card` is none),
`family` (no `family`), `nulls` (no `evaluation.nulls.draws`) and `timing` (no `evaluation.nulls.kind` on a
static universe below `RELABEL_MEDIAN_MIN` names, one entity included). A question is open while its field is
not declared in the sheet: writing any answer, the default or an explicit null included, closes it. Each
`Question` has `id`, `field` (the sheet path), `question`, `why`, `options` (each an `Option(value,
consequence)`), `default` and `default_consequence`. An option's `value` and the `default` are patches: a
mapping of dotted sheet paths to the value to write; a string in angle brackets (`<rate series id>`) is a
placeholder the user supplies. The wording lives in `validate.QUESTIONS`.

- `costs`: one option per `COST_TIERS` row (`cost_bp`, `short_borrow_bp`, what), written to the undeclared fields
  only: the `cost_bp` of every traded class that leaves it undeclared (an explicit 0 closes it), and
  `cash.short_borrow_bp` for a book with a short leg. A class is traded unless no universe name can reach it
  (`validate.traded_classes`): its `entities` list is declared and disjoint from a static universe's list, or,
  with the data, none of the entities its main series prints at `period.as_of` (within its `entities`) is a
  universe name (a static list, or a members entity with a row above 0 dated on or before `period.end`). So an
  index class that only a benchmark reads does not keep the question open; without the data an unrestricted
  class counts as traded, and the question's `why` says so when the sheet has several classes. A class whose
  series cannot be read counts as traded, an empty members table tells nothing of reach, and when no class is
  reachable every class counts as traded (the universe matches no class).
- `family`: the sheet id first ("count only the variants of this idea; keep this name across every variant of
  it"), a project name, and `"*"` (`sheet.FAMILY_WHOLE_LEDGER`, the whole ledger); the default is the sheet id
  (`search.FAMILY_DEFAULT = "id"`; `"*"` under `"ledger"`), disclosed `family_defaulted` by the run.
- `nulls`: its `why` is the plain words of the main null (`nulls.NULL_PLAIN_TEXT`, the random-text text too for
  a model that reads text) and the cost rule, "about one replay of the run per draw (per offset for the time
  shift)": a number comes only from a first run with `--null-estimate`. Options: `PROPOSED_NULL_DRAWS` (200)
  draws, whose consequence says that the time shift enumerates its offsets and, when it is the main null and
  unreachable, that it cannot run and how to reach it (among the remedies the `evaluation.nulls.kind: relabel`
  patch, on a universe of at least two names; also in `time_shift_unreachable`'s fix); or none.
- `timing`: `time_shift` only when the nominal plan is reachable, `relabel` only with at least
  `nulls.RELABEL_MIN_SCORED` names, and `auto` (the default). It is not asked when neither can run (the warning
  names the remedies) or when the only choice is a reachable time shift (what `auto` does anyway); a lone
  `relabel` is asked, since `auto` would take the unreachable time shift. The rule name is not a condition; after
  the run, `timing_not_tested` covers a larger book whose realised exposure varies.

## Prices frozen before a run

`quant_lab.connect` finds the prices once and writes them into a folder; the run then needs no network, and a rerun
reads the same bytes. `freeze_file` reads a person's own CSV or Parquet file, `freeze_market` a store or a live
provider through market-data (extra `[market]`); `quant-lab data freeze` calls both.

The folder holds `prices.parquet` (the `SeriesFrame` columns; series `close`, `dividends`, `splits`) and
`freeze.json` (the sheet's `sources` and `instruments` blocks, the entities, the coverage, the notes and the
hashes). `load_frozen` refuses the folder with `[frozen_changed]` when a byte of either moved. A new
freeze refused before it saves anything leaves the earlier one whole; a market read that stops midway sets the earlier
`freeze.json` aside, so `load_frozen` refuses the folder (`[not_frozen]`) instead of giving the earlier data. `backtest run` makes
the same check on the folder of any `prices.parquet` the sheet reads, wherever the sheet lies. A folder without a `freeze.json` is not checked, and a sheet written by
a recap then says so (`frozen_not_checked`: a warning on stderr, in the summary `backtest run` prints and in the result, with
its disclosures). The path in the
`sources` block is relative: write the sheet in that folder, or build its catalog with that folder as the base. No
path of the machine and no reading time is written, so the same data gives the same `sha256`.

**What the rows mean**, whatever the origin:

- A close is raw (as traded) and dated by its session. A row on a day without a session is dropped and counted.
- A split is the number of new shares for one old share. A dividend is cash per share held on its ex-date, after
  that day's split: `dividend_basis: post_split`.
- An action dated on a day without a session takes effect at the next one. A dividend that crosses a split on the
  way is divided by the split's factor; dividends of one session are summed and splits multiplied. So a frozen
  folder never meets `[action_session_collision]` or `[dividend_crosses_split]`.
- `observed_at` is the session's close, or `known_at` when earlier (an action announced before its ex-date).

**A person's file.** Columns `date` and `close`, then optionally `instrument`, `dividend`, `split`, `currency` and
`known_at`; `columns` maps other names. Dates are `2024-04-03`, decimals use a point, columns are separated by
commas: anything else is `[bad_price_file]` with the line, the value and what to write. Also refused: two rows for
one day and instrument, a close at or below 0, a `known_at` without a time zone, before the price's day or in the
future, two currencies. Without `known_at`, a price is known at its session's close (basis `file_close_rule`).
Dividends and splits are applied to the closes as written, so the closes must be as traded, which a note says. A
split `f` outside 0.67 to 1.5 is compared with the prices around it when they are on adjacent sessions: a move within
10 % of none (closes already adjusted) or of `f` (the split upside down), and not nearer `1 / f`, refuses the file.
`trust_splits=True` (`--trust-splits`) takes such a split as written. Any move above 25 % once the split is counted is
said in a note.

**From market-data.** `mode: store` or `live` reads that place only. `auto` takes the store when its first and last
prices are within 5 sessions of the period's and at most 2 % of the period's sessions are missing between them; else
it reads live too, and takes whole the one with more sessions. A live series whose closes differ from the store's by
more than 1 % (median over the common sessions) is another company under the same ticker: the store's is kept, as it
is when the two share no session. An instrument is never stitched from two places. `known_at` is
the instant market-data computes: the session's close, or the day a correction of the close itself was collected (counted in
the coverage note; a revised volume moves no date). A dividend or a split whose own terms changed later is counted and
named too: until it is known, the engine sees the jump
in the closes without its cause. Live prices are today's version of the past, which a note says. An action market-data could not
apply is named in the coverage note; a split among them leaves a false jump in the closes. Each instrument is saved
in `parts/` as it arrives, so a read that stops resumes; the parts go once the folder is complete. A resumed read asks
again for a part from before another session closed, and for one settled without the key or the store that is there now. A session not closed when the read started is left out.

`tests/unit/test_connect_market.py` checks that the engine's total return on a frozen folder equals market-data's, live
and from a store, to 1e-9. It runs only where the installed market-data has `price_history`, and is skipped elsewhere
(the `[dev]` extra does not install it).

## From a draft to a recap

`quant_lab.brief` turns a short draft into a sheet, and the sheet into one page a person can say yes or no to.

- `complete(draft, frozen, idea_id=...)` needs only `signal`. The data blocks come from the frozen folder; `id` and
  `family` are both `idea_id`, so every version of an idea is counted together. It names files, so one that is not
  `[A-Za-z0-9][A-Za-z0-9._-]*` is `[draft_incomplete]`. What the draft leaves out is filled from
  `brief.DEFAULTS` and recorded as `default` in `brief.decided`; what the draft gives is recorded as `person`, unless its
  own `brief.decided` says `default` (a choice the client made). After it, `validate_sheet` has no open question.
  `hypothesis: {benchmark: SPY}` asks whether the idea beats SPY: a frozen name alone is enough, the quantity becomes
  `active_return`, and SPY is compared with, not traded (the recap says "SPY: only to compare"; and, when the draft lists no instrument, that
  it can be listed to be bought too), unless the draft lists it among its instruments or it is the only
  one frozen. The test judges the lead over SPY itself, as asked: `evaluation.net_leg.against` is `cash`
  (the plain leg), so a lead that comes from holding more than the money, or a shortfall from holding less, is part of the
  answer; a draft that sets `equal_weight` is judged against SPY held at the rule's average position. The period stays inside SPY's prices too. A name without a frozen price is `[draft_other_data]`.
  A start before the first day the signal can be computed is moved to that day. When prices are known some minutes after
  the close, `schedule.close_margin` waits for them (`sheet.MARGIN_MAX_MINUTES` at most). A short side nobody asked for is
  closed in the sheet itself (`quantile.short: none`, `top_k.short_k: 0`, else `long_only`). A block of the wrong kind is
  `[draft_incomplete]` with its field; a rule that can be computed at no decision is `[prices_too_late]` (or
  `[prices_missing]`), with what makes it computable, tried on the data first. A ranking of one instrument is
  `[ranking_needs_names]`, a portfolio that can hold nothing `[never_trades]`.
- `write_sheet(sheet, frozen)` writes the sheet in the frozen folder, where its relative source path resolves. The file
  name carries a hash of its content, so another version never replaces it.
- `recap(sheet, frozen, ledger=...)` gives the sentences, a table (the choice, and whether `you` or a `default` decided it),
  the prices found, notes, and what the data can conclude. The page is short: related settings share a row, which
  names the parts another one chose (`you (cash: default)`), and `Recap.details` (in `--format json` too) has every setting
  in a row of its own. It ends with "Does this look right? Shall I run it? (yes / no)".
  It is a question: nothing records a yes, and `backtest run` asks for none.

The recap says what runs. It is written from the sheet, never from a text about it: the words of a signal are those of
`explain`, the exact formulas are beside them, and any value away from its default without a row of its own is listed as
"Also set". A sheet that reads other data than the folder (`[recap_other_data]`), that the engine would refuse
(`[sheet_invalid]`) or whose folder changed (`[frozen_changed]`, which `backtest run` checks too) has no recap. `–` in the
last column means that nobody is on record for the choice.

The try number is the one the run will count: the variant hash, the data and the model's code, in the family's ledger. A
first run is 1, a new version adds one, a version already started adds none (a run that was stopped counts). Without a readable ledger, or with one whose chain is
broken, it is unknown, never 1. The count is per idea, so the page says what may make it too low: "1st of this idea; 11 tests in
all recorded here" when the ledger holds more, a note when the ledger holds nothing yet, or when it is not
`~/.quant-lab/ledger` and that one holds earlier tries of the same idea. A server whose own ledger is the usual
one says so: `recap(..., usual_ledger=True)` and `short_answer(..., usual_ledger=True)`, or `QUANT_LAB_LEDGER_IS_HOME=1` for
the command line. The run's own disclosure `ledger_not_default` does not change. The
short answer says the same of the run (`count_note`).

The row of positions states the most a run can hold, on each side, in money and in instruments. The figures are read off the
run's own portfolio constructor (`positions`), caps and names that run out included.

`Recap.warning` comes before the table: a rule that cannot be computed at 20 % of the decisions or more. Every session a
formula reads counts (`rules.sessions_read`), not the last one alone: a day without a price leaves every window over it
unknown.

`short_answer(run_dir)` is the first thing to say of a completed run: a `warning` when the look-ahead test failed, the book
went bankrupt, or the run cannot be judged (any `cannot_answer`, except one that only waits for its shuffle test) or was not recorded (to say before any figure); the figures of `brief.asked_for`, the worst fall, the
engine's `questions` and its conclusion, the try number and `conclusion.next`, each as stored; and `never_traded` when no order was ever
filled. A run whose journal fails its check gives no answer (`[journal_check_failed]`).

The report of a run whose sheet has a `brief` opens with the same table, under "What was tested",
and with the notes on its data, read from the `freeze.json` that `backtest run` copies into the run directory.
Its ids and hashes come last, under "How to find this run again", and each question stands above its answer.

## Clocks

- **Decisions.** Each decision is a session of the schedule; its instant `t_d` is, by default
  (`schedule.time: close`), that session's close on its calendar (`close_utc`: 16:00 New York, 16:30 London,
  17:30 Paris; an early close decides at its early close) plus `schedule.close_margin` minutes (0); with an
  `HH:MM` time, that local time on the session date in the calendar's time zone. A weekly day that is not a
  session rolls to the next session (`roll: next`). A schedule whose last instant is after `period.as_of` is
  refused.
- **Prices.** A price row is known at its session close (`known_at`; 13:00 local on early-close days) and
  observed then (`observed_at`). The lag lives in `AvailabilityRule`: on a session day, a row known at or
  after the cutoff instant (`cutoff_local`: the session's close by default, or a local time, the close when
  earlier) is usable from the next session, plus `lag_sessions`. Instants are compared, not times of day, so a
  `24/7` calendar (its close at 00:00 of the next day) trades a row known before its close the same session.
  At the defaults a decision sees its own session's close and its orders fill at the next session's close,
  which is known at or before the next decision on every calendar.
- **Views.** The model sees `view.at(t_d)`: every row with `known_at <= t_d`. The root view is at
  `period.as_of`, and every per-run structure (entity codes, classes, refusals) is built from what it can see.
- **Booking.** Between two decisions the engine books, in instant order, every session close and every row
  that became known in `(t_{d-1}, t_d]`; after the last decision it books on to `period.as_of`.

## Marks, corrections and the two curves

Each entity has a **mark**: the last session whose price is booked. The mark tracker turns the rows that
became known into data events (within one instant, actions first, then prices in session and entity order):

- a first price is a `FirstMark` (the entity gets its code then); a price for a newer session is a `NewMark`
  with the total-return growth from the mark (price: raw close with splits and dividends of the segment;
  index: level ratio; return: `1 + r`);
- a new value for the mark's own session is a `MarkCorrection`: the position is revalued (`V <- V ratio`),
  `ratio` the level's, `R_new / R_old` of the segment ending at the mark with the actions its growth booked:
  `(new F + D) / (old F + D)`, the price ratio `new / old` unless that growth held a dividend (the dividend
  does not scale with the print; one known later went to cash, so it is not in the ratio);
- a first print for an older session is a `LatePrint` (counted, books nothing) and a revision of an older
  session an `OlderCorrection` (counted; the next growth already used the corrected chain, so the value held
  through it telescoped: its move is attributed back to the corrected session, from the session that carried
  it, with no cash). When the corrected session's growth held a dividend the level does not telescope: from the
  next mark on it moves by `after = ratio x old / new`, and the ledger rescales the position, the booked
  history, the fills from that mark on (re-priced at constant units), the exit values and resumes of later
  delistings, each session's attribution by `after - 1` of its booked growth;
- a fill at a corrected print is **re-priced at constant units**, whether the correction comes the same evening
  or after the next print: its units stay the ordered units, and cash pays the difference `d = tau (ratio - 1)`
  plus the cost difference `dc = |tau| (ratio - 1) cost_bp / 1e4` (`tau` the signed value traded at that
  session, `|tau|` the sum of the trades' absolute values) in the `repricing` cash leg. The cost difference is
  P&L of the fill session; after the next print the value difference is P&L of the session that carried the
  phantom gain, which it cancels. Corrections compound; a full sale stays closed. Counted and disclosed as
  `fills_repriced`. A delisted holding's corrected stale mark scales its exit value (the change P&L of the
  mark, its exit-return share P&L of the delisting session) and re-prices a fill there the same way. Not
  re-priced: a return class (a return correction is a late-entry delta on its segment, and the synthetic level
  a fill uses is not a print). Interest, financing and borrow on the cash difference between the fill and the
  correction are not back-accrued, nor are the decisions in between resized (they saw the equity known then):
  a re-pricing above 1 % of the equity (`accounting.REPRICING_LARGE_SHARE`) is disclosed `repricing_large`
  (one session of a print ten times too high financed at 5.5 % is about 7 bp of equity). A corrected print of
  the session where a delisted holding's prices resumed moves the reversal booked there, and a corrected exit
  mark known after the resume moves the exit return's share back to the delisting session. Known limit: the
  cash of a late action (a dividend known after its ex-date was booked) is grown from its segment's end to the
  mark when it becomes known; a later correction of the segment's end print, or of a print it was grown through,
  does not regrow it, nor the level adjustment it sized on the segment's prints: counted and disclosed
  `late_dividend_through_bad_print` when a print from its segment's start to that mark is corrected after it
  (conservative: it also counts a correction that changes nothing). A rescale's flows must all be attributed:
  what is left above `accounting.RESCALE_DUST_REL` of their scale is `[ledger_rescale]`, except after a late
  entry of the entity (its growth is in the booked history, its value in cash): then the remainder joins the
  mark and is counted `late_dividend_through_bad_print`;
- an action known (or revised) after its ex-date was booked, and a return row below the mark, are a
  `SegmentDelta`, booked to cash grown to the current mark (see [booking notes](#booking-notes)).

Raw closes are never re-based: a series where one `known_at` rewrites at least `rebase_min_sessions` past
sessions by a common factor is refused (`[rebased_series]`), and so are rows observed after they were known and
impossible prices (`[bad_price]`). Rows are checked on their dates:

- **Dated after they were known.** A close, level or return dated more than
  `instruments.DATED_AFTER_KNOWN_SLACK_SESSIONS` (1) session after the local date (calendar time zone) of its
  `known_at` is refused (`[dated_after_known]`): Monday evening → Tuesday passes, Wednesday is refused; Friday or
  Saturday → Monday passes. A value fixed in advance, such as a bill bought at a declared rate, is still earned at
  its session: stamp its `known_at` at that session's close and publish the declared rate as a separate series for
  the model. Actions are exempt (an action is announced before its ex-date). **Residual:** the session of slack
  lets a close known before its own session's close through (a Tuesday close stamped known Monday at 16:01
  passes); a decision between the two instants could read it. The run counts such rows
  (`value_rows_known_before_close`, a disclosure, no refusal).
- **Days that are not sessions.** A close, level or return dated on a day that is not a session is refused
  (`[not_a_session]`), or dropped and disclosed with `non_session_rows: drop` (`non_session_rows_dropped`). A
  dividend or split so dated takes effect at the next session, its economic ex-date, in both modes
  (`actions_moved_to_session`, counting the rows booked): the tracker, the reference path and the models'
  `MarketReader` keep it on its own date, and every growth between two sessions sees it exactly as at the next
  one, before a split dated after it and after one dated before it.
- **Collisions.** Two action rows of one entity and series with different dates taking effect at one session are
  refused (`[action_session_collision]`; the fix: correct the date or remove the superseded row, a zero dividend
  or a split factor of 1 withdrawing one; if both are real, one row on the session with the summed dividend or
  the product of the split factors), and so is a post-split dividend moved across a split of its entity dated
  after it, up to its session (`[dividend_crosses_split]`: date it on the session in post-split units, or
  correct the date). Both checks read the latest value of each date and leave out neutral rows and rows taking
  effect after the period's end. The collision refusal is conservative: every path would book two dividends of
  one session as their sum (and two splits as their product), but two rows on one session are more often a date
  typed twice than two actions, so the run asks.

`validate` (with a catalog) reports the first refusal of each series (`InstrumentBook.input_problems`); the run
stops at the first.

The run keeps **two curves**. The **booking** curve is the equity as booked at each instant: a correction or a
late entry moves it when it becomes known. The **attribution** curve adds every P&L entry to the session it
belongs to (a late dividend to its ex-date session), so its returns are the strategy's per-session returns;
metrics and inference use it. Both end at the same equity at `period.as_of` (up to rounding; the result
reports their gap). The first-release gap ([the result](#the-result-and-the-run-directory)) shows how much revisions
moved the attribution curve.

### Bankruptcy

The **bankruptcy session** `b` is the first row of the equity frame whose attribution equity is at or below zero
(`ruin.bankruptcy_row`). `evaluation.on_bankrupt` says what happens there:

- `stop` (the default): the engine floors the frame where it builds it (`ruin.floor_equity`), so every rerun (null
  draws, baselines, look-ahead and dry-run reruns) is floored on its own path: from `b` the attribution equity is
  0, its return is -1 at `b` (the fall to zero, also when the equity lands exactly on zero) and 0 after, and the
  null's gross return (`nulls.gross_returns`) is 0 after `b`. The booking curve, the cash returns, the exposures,
  the journal and the decision lines keep their booked values (the book's own accounts do not change). The
  attribution as booked stays in `BacktestResult.raw_attribution`: the result's curve gaps (booking and first
  release) and its `equity_not_positive` count read it, so the floor never shows as a correction;
- `continue`: the frame keeps the booked path (returns off a negative equity keep their formula).

Both modes record `BacktestResult.bankruptcy` (`row`, `session`, `mode`, the raw final and minimum attribution
equity) and disclose `bankrupt` ("bankrupt: the capital fell to zero on <date>; raw final attribution equity
<x>"). The booking side is unchanged: a decision whose booking equity is at or below zero still sends the book to
cash (`equity_depleted`).

Under `stop` every statistic stops at `b`: the registered series keeps the sessions up to `b` (a decision series,
the signal link, the decisions at or before `b`'s close), counted in `dropped["after_bankruptcy"]`; the metrics
read the sessions up to and including `b`, and so do the result's inference and card split ([the
result](#the-result-and-the-run-directory)); the search ledger stores the cut series; a null draw is cut at its
own bankruptcy ([nulls](#nulls)). A benchmark that goes bankrupt first or on the strategy's session, in either
mode, ends the paired series strictly before its bankruptcy session (its fall to zero would read as a +100 %
active return), the same rule as the net leg's reference; one that went first is disclosed
(`benchmark_bankrupt`, not a degraded reason of the plain leg). In both modes the decision lists
`bankrupt` in `degraded_reasons` (never in `not_enough_data`), the rule is not attainable and the command line
exits 3 with `[bankrupt]` ([evaluation](#evaluation)). A bankrupt run is never attainable: the null's worst value
for draws bankrupt before they have a t leans towards the strategy, and is sound only because of this.

`evaluation.ruin_level` (0, off; in [0, 1)) flags the first session whose attribution equity is at or below
`(1 - ruin_level)` times its running peak, the peak starting at the initial equity (`ruin.ruin_row`):
`BacktestResult.ruin` (`row`, `session`, `drawdown`, `level`) and the disclosure `ruin_level_reached` (a fall past
zero, a drawdown below -1, is worded "lost more than its running peak"). A flag
only: nothing is floored.

## Fills

The executor `next_close` (`execution.fill`) applies the fill rule: an order placed at `t_d` fills at the
first price that becomes known after `t_d`, for a session newer than the entity's mark, on or after
`AvailabilityRule.first_tradable_session(t_d)`, with `observed_at` strictly after `t_d`; it is booked at that
price's `known_at`, after the session's growth. A row known exactly at `t_d` is seen by the decision but cannot
fill it. Orders are sized `w E(t_d) / L_e - u_e - c_e` (target weight, booking equity, synthetic level, units held,
units of the entity's carried orders) over the target's names, the names held and the names with a carried
order (a carried first buy dropped from the next target gets an offsetting order); orders below `DUST_UNITS` are
not placed. Costs are `cost_bp` of the traded value; a sheet without costs discloses `no_costs`, and a run whose classes declare costs but one that traded does not discloses
`traded_without_cost` (the classes and their trades; also a warning of the result, with the cash rate's
`decimal_rate_above_one` and `cash_rate_high`, which the run discloses as `validate` warns them).

**Carried orders** (`execution.unfilled`). At each decision, before sizing, the executor settles what is pending.
An unfilled order whose first session closed at or before the decision (its close at or before `t_d`) executed
in reality, only its price is not known yet: under `carry_closed` (the default) it is carried, kept pending with
its units and its fill rule (`orders_carried`, each order counted once, and the disclosure of the same name);
under `cancel` it is cancelled unfilled as before (`cancelled_after_session_closed`, disclosed). Any other
unfilled order is cancelled and replaced (`unfilled_orders`). The test reads the calendar and the order, no price;
sizing reads units. An entity can hold several pending orders (a delay longer than a decision gap): a mark fills
every one the fill rule allows, oldest first, booked as one trade of their net units with one cost on the net
value (each order keeps its record, its value `units L` and the cost split in proportion to `|units|`); an order
filled at a session after its first tradable session (a print published after a later one's) is counted and
disclosed (`filled_after_first_session`). A skipped decision keeps the carried
orders; `equity_depleted` sizes its all-cash orders net of them. A carried order on a name that goes stale or is
delisted is cancelled (`cancelled_stale`, one line per order: its price never came), at the close where it goes
stale or, when the name is already stale at a decision taken before the close, at that decision; every order still pending
when the run ends is cancelled `end_of_run`. Turnover and exposure at a decision count the carried units as held,
valued at the entity's last level, so the turnover is the new orders' value over the equity (at an equity at or
below zero they are not added). A model sees the
carried units in `ctx.state.pending`; `ctx.state.weights` stay the booked ones. `cancel` books as `7beb545` did
(`tests/fixtures/runs_7beb545`).

**Orders replaced before their session.** A decision's order is *replaced before its session* when the close of
its first tradable session comes strictly after the next decision's instant (`execution.replaced_before_session`,
which reads the calendar only; a close at the next decision counts as closed). When that holds for at least
`ORDERS_REPLACED_REFUSE_SHARE` (0.5) of the decisions but the last, and for at least `ORDERS_REPLACED_REFUSE_MIN`
(5) of them, the run is refused (`[orders_cannot_fill]`,
before the search ledger's start entry; `validate` reports it at `schedule.time`, at
`execution.availability.lag_sessions` for a lagged schedule); below, the run discloses
`orders_replaced_before_session` with the orders cancelled unfilled before their session. The refusal names its
fixes: a lag of 0, `cutoff_local: close` to trade the same session, the defaults, deciding less often. Daily, explicit `time: "16:00"` and
`cutoff_local: "16:00"`, 2015-2019:

| Calendar | Replaced / decisions | Result |
|---|---|---|
| XNYS, XTKS, XHKG, XASX, XSHG, XTSE, XBOM (close at or before 16:00) | 0 | not replaced |
| XKRX (the exam day closes at 16:30) | 5 / 1226 | disclosed |
| XLON, XSWX | 1253 / 1263, 1253 / 1253 | refused |
| XPAR, XAMS, XMAD | 1271 / 1277 | refused |
| XETR | 1256 / 1261 | refused |
| BVMF, `24/7` | every one | refused |
| any calendar at the defaults (`close`) | 0 | not replaced |
| XNYS daily, `lag_sessions: 1` | every one | refused |
| weekly or monthly, any calendar, 16:00 | 0 | not replaced |

With a catalog, `validate` warns `fills_wait_for_publication` when at least `FILLS_WAIT_WARN_SHARE` (0.1) of the
closes the orders fill at (each decision's first tradable session, per name, first prints only) are known after
the next decision, with the median delay after the close.

## The ledger

One cash ledger holds every position as a value `V`, a synthetic level `L` (1.0 at the first mark) and units
`u = V / L`:

- a mark grows `V` and `L` by the growth; a correction revalues the value held into the mark;
- a trade of `units` costs `tau = units L` plus `|tau| cost_bp / 1e4` from cash;
- at each session close, before that close's events, cash accrues on the balances carried into it over
  calendar days (actual/365): positive cash earns the rate known then, negative cash pays the rate plus
  `financing_spread_bp`, shorts pay `short_borrow_bp` on `|V|`;
- an entity whose prices stop (at least `stale_sessions` sessions without a price strictly between its mark and
  a close; one `universe.delisting.stale_sessions` for every class of the sheet) is closed at its mark times `1 + delisting_return` (long -30 %, short 0 %, disclosed
  `delisting_return_used`), or at the return a [table of exits](#exits-by-reason) gives it; prices that resume within `reuse_after_sessions` (60) sessions book the reversal
  (`delisting_reversed`: the count and the amount booked back as a share of equity);
- **reused ids.** Prices that resume after at least `reuse_after_sessions` sessions without a price are a **new
  instrument**: the tracker restarts the name with a first mark and keeps the actions dated after it, the exit
  stands and no reversal is booked (`prices_resumed_as_new`, with the names and, for a name held when delisted,
  the amount not booked back as a share of equity); an order still pending on the old instrument is cancelled
  stale before (the bound is at least `stale_sessions + 2`) and never fills on the new one. The models'
  `MarketReader` (deciding on the prints in the order they arrived, back to `reuse_after_sessions` sessions before
  its window), the reference path, the journal check and `next_period_returns` (each earlier life ends in its
  exit) restart at the same gap; a late row of the old life is counted and disclosed (`late_after_reuse`), never
  booked. Entity ids must be permanent (a PERMNO-like id, never a ticker); a class whose source keeps permanent
  ids sets `resume_beyond_bound: reverse`, and a long halt then resumes the old instrument and books the
  reversal, as a suspension. 60 sessions are about 12 weeks on XNYS, XLON or XTKS and 8.6 weeks on `24/7`. With
  the default a halt longer than that keeps its -30 % exit whatever the resume price: it can understate (a name
  that resumes higher) or overstate (lower) the holding's value; the disclosure gives the amount;
- **implausible growths.** A single booked growth beyond `universe.delisting.implausible_growth` (x5) or its
  inverse with no split in its segment (a reused id inside the bound, a missing split, a bad print) is disclosed
  (`implausible_growth`, with the entity, the session and the growth), never refused;
- **a price file that stops** is not a wave of delistings. When, within a window of `stale_sessions + 1` closes
  (a name printing on its last session goes stale that many closes later: derived from the stale rule), a share
  of at least the class's price-stop share of the names live at the window's start (a mark, not delisted, not
  stale; a name first printed or first known since is not counted) goes stale, the run is refused
  (`[prices_stop]`). The share is the class's own `prices_stop_share` (`off` disables it), else
  `universe.delisting.prices_stop_share` (0.9; null books every stop as delistings); it divides by the names of
  the instrument class of the table, not by the universe, and every class counts (a benchmark-only index class
  too) whatever its size: a one-name class is refused by its own stop. The message names the class, `k of n`, the
  newest session with their prices and the benign causes with their fixes: another calendar's holiday, a
  publication lag (it adds to the sessions without a price: raise `stale_sessions`), names printing sparsely for
  part of the period (monthly, then daily: raise `stale_sessions` to that spacing), else extend the data, end the
  period earlier or set the share to null. A stop staggered over a few sessions falls in one window, and so do ids
  renamed with no gap or with their history backfilled after the stop (the new ids were not live at the window's
  start). Not caught: a rename whose new ids were live before the stop (their history known all along, or a
  session of overlap): both sets count, and half of the class stopping looks like a wave of delistings; it is
  disclosed (`names_stopped_together`). The same rule is replayed before the run, before the search ledger's start
  entry (no trial recorded), on the root view close by close with the prints known by each close (a publication
  lag included), and `validate` reports it at `period.end`; it also refuses a class none of whose names has a price
  within `stale_sessions` of any close of the period (data that ends before the period). Archetypes at
  `stale_sessions` 5: 27 of 30 names stale in one window refuse, 26 of 30 book 26 delistings; data ending 5
  sessions or fewer before the period's end is not refused (the marks are carried). Disclosed, never refused: at
  least `universe.delisting.names_stopped_together` (3) names of a class going stale with one last price on one
  close (`names_stopped_together`), and live names whose prices, after moving, print one identical value for more
  than `stale_sessions` sessions to the end (`constant_prints_at_end`: a forward fill?);
- **sparse prints.** A name is sparse when its own median print spacing leaves at least `stale_sessions` sessions
  without a price between prints (monthly or quarterly data). A share of sparse names of at least the class's
  price-stop share (or `universe.delisting.sparse_share`, 0.9, when it has none) is refused before the run
  (`[sparse_prints]`, naming them; `validate` at `universe.delisting.stale_sessions`): raise `stale_sessions` to
  at least the longest spacing (a publication lag adds to it) and `reuse_after_sessions` to at least 2 above it;
  fewer sparse names are disclosed (`sparse_names`);
- at a decision whose booking equity is at or below zero the engine trades to all cash and journals `skipped:
  equity_depleted`; a universe below `min_size` skips the decision and keeps the holdings;
- a universe name (members or static) with no price known yet at a decision is left out; the run discloses `never_priced`
  with the member-decisions concerned, their share of all member-decisions and the names never priced over the
  run (the first `engine.NEVER_PRICED_SHOWN`, sorted): a members table naming entities the price store lacks.

A separate tally adds every P&L entry, and the ledger identity `cash + sum V = tally` is checked at every
session close and every decision (`[ledger_identity]` is a ledger bug).

### Exits by reason

A share that stops printing is closed at one return, a published average for failures, although most shares leave
because they are bought at about their last price. A sheet can name a table that says why each share left:

```yaml
sources:
  exits: {kind: files, name: exits, config: {path: data/exits.csv}}
universe:
  delisting:
    exits: {source: exits, match_sessions: 5, takeover_return: {long: 0.0, short: 0.0}}
```

One row per exit, in CSV or Parquet (`sources.files.FileExits`):

| Column | Meaning |
|---|---|
| `entity` | the prices' permanent id: one share, never a company (two share classes are two rows) |
| `exit_day` | the last session the share traded (ISO date), not the legal delisting date, which comes days later |
| `reason` | `takeover`, `move` (it went on trading on another market), `failure` or `unknown` |
| `return` | what a holder got after that day's price, as a decimal (-1: everything lost); empty when not known |
| `basis` | `measured` or `assumed` |
| `source` | where the row comes from (required) |

A malformed row is refused by name (`[bad_exit_row]`, `[duplicate_exit]`): the usual ones are a percent for a
decimal, `measured` without a return, a `move` with a return.

The table changes the return of an exit, never its day, for a held share as for one the signal link only scores:

| Case | Long | Short |
|---|---|---|
| `takeover_measured`, `failure_measured`: the row was measured from the last price's own session | the row's return | the same: a short pays what the holder gains |
| `takeover_assumed`: any other takeover | `takeover_return.long` | `takeover_return.short` |
| `move` | 0 | 0 |
| `failure_assumed`: any other failure; `unknown`; `no_row` | `delisting_return.long` | `delisting_return.short` |

- **A guess in the table is never booked.** An `assumed` return is counted as a guess and the sheet's assumption
  is booked: one visible number, not hundreds in a file.
- **Matching.** A row serves the exit of its entity whose last price is within `match_sessions` sessions of its
  `exit_day` (a day that is not a session is the session before it), for its reason only: its return needs the
  exact session, since it starts from that session's price (`exit_day_differs` names the others).
  `match_sessions` is at most `stale_sessions` (`match_beyond_stale`), so a row is always dated before the close
  that books it; two rows of one entity that one exit could both match are refused (`[exit_rows_too_close]`).
  Each life of a reused id has its own row.
- **A stop of the prices is not always an exit.** With a table, a stop that no row explains while the data show the
  share later is an outage of the data or a suspension: a price comes back, or a row dates its last trade after the
  stop. Booking it shows a loss that never happened, for good or until the prices come back. A complete run is then
  refused before it starts and before its search-ledger entry (`[false_exit]`, with the shares and days; `validate`
  says it too). The stale rule is replayed on the prices known at each close, so a price published or repaired late
  counts as missing until it came. A stop counts for a share that was a member at one of the `MEMBER_DECISIONS`
  decisions before its last price, or at one before the exit's close. For true suspensions,
  `unexplained_stops: disclose` books `delisting_return`, and its reversal when the prices come back in time, and
  names the shares (`false_exit`). The check does not know the book: it can refuse a stop at which the share was not
  held. A run cut short, as the look-ahead reruns are, does not ask. Two cases stay: an
  outage of the whole file is refused without a table too (`[prices_stop]`), and a share that stops alone and that
  nothing shows later cannot be told from an exit: it is booked at `delisting_return` and counted in `no_row`.
- **A move is not an exit.** While prices go on under the id nothing is booked. When they stop, the data lost the
  share: it is closed at its last price (`exit_moved`), and prices that come back book the usual reversal.
- **The table is not for decisions.** It says today what became of each share and has no clock. The point-in-time view
  serves no such source, so a model, a measure or the universe cannot read it; the engine asks it only at the
  close where it closes the position anyway. The look-ahead test cuts it at the last session closed by the decision,
  that session's rows included, and changes them, so a model reaching behind the view fails. It is in the data fingerprint, and disclosed
  (`exit_table_used`). After the booking the proceeds are in the equity, as they were for a holder. A return
  measured long after the exit is still booked at the exit, as a published delisting return is.
- **What the result says.** `exits`: the count of each case, how many rest on an assumption, each share with its
  return and source, and `gain` beside `single_value`: the compounded gain a year with the same predictions and
  every exit at `delisting_return` (a replay on the run's own events, recorded nowhere, run only on a complete run with
  its statistic, when the table changed a booked return; a model that reads its portfolio might have predicted otherwise). `exits.text`, also
  `plain.exits_text`, says it in words. Other disclosures: `exit_takeover_assumed`, `exit_return_large` (a measured
  takeover return beyond `EXIT_RETURN_LARGE`), `exit_rows_unmatched` (a takeover or failure row for a share whose
  prices do not stop near that day, held or not) and `exit_not_booked_yet` (the data end before the exit).
- **The journal** lists the exits of each interval (`exits`: entity, last price's session, return, case), and the
  check with data re-derives each through its own reading of the table.

A known limit, with or without a table: a last price published after its exit was booked undoes the exit, and the
share, no longer held, is not closed a second time. With a table the run is refused, unless a row matches the stop too.

A sheet without `exits` keeps its hashes, its numbers and its journal.

## Signals written as formulas

The built-in model `rule` reads its signal as formulas on daily prices, so an idea needs no code. A formula is
never run as code: it is read into a tree of the bricks below, and anything else is refused (`[bad_rule]`) with
its place, the word and what to write instead. `examples/rules` holds six sheets, one per family of ideas.

```yaml
signal:
  model:
    name: rule
    version: "1"
    params:
      define:
        middle: average(close, 20)
        width: 2 * stdev(close, 20)
      long_when: close < middle - width
      short_when: close > middle + width
      hold: until_opposite
portfolio:
  slots: {}
```

`explain` says it in plain words, made from the formulas: "Buy when the price is below its 20-day average minus 2
times its 20-day standard deviation. Sell short when the price is above its 20-day average plus 2 times its 20-day
standard deviation. Keep the position until the opposite signal, 126 sessions at most after the last signal."

**The bricks**

| Brick | Value on a day |
|---|---|
| `close` | the total-return level, splits and dividends counted |
| `average(x, n)`, `stdev(x, n)`, `highest(x, n)`, `lowest(x, n)` | over the last `n` sessions, that day included (`stdev` with ddof 1) |
| `change(x, n)` | `x` over its value `n` sessions ago, minus 1 |
| `volatility(n)` | the standard deviation of the last `n` daily returns, times √252 |
| `rsi(n)` | Wilder's index over the last `5 n` changes: 100 without a fall, 50 without a move |
| `previous(x, n)` | `x`, a condition too, as it was `n` sessions ago |
| `crosses_above(a, b)`, `crosses_below(a, b)` | true on the day of the crossing only |
| `+ - * /`, `< <= > >=`, `and or not`, `abs(x)`, `min(a, b)`, `max(a, b)`, numbers, brackets | as written |

- **`close` is a level, not a price in dollars.** It is rebased in every window, so `close < 400` means nothing and
  is refused, as is any sum or comparison of a level with a plain number, the literal 0 in a comparison aside.
  Compare it with another level, or divide it by one: `close / average(close, 200) - 1`.
- **Only the past.** No brick reads a later session, and a value reads its own look-back alone, whatever history
  the run holds.
- **What cannot be computed is unknown, never false.** A session without a price, or not known yet at the decision,
  makes every window that holds it unknown, and so does too short a history; `and` and `or` with an unknown side
  are unknown.
- **Equal prices are equal**: two levels closer than 1e-9 of their size do not cross and are not above one another.

**Positions** (`long_when`, `short_when`, at least one). The score is 1, -1 or 0. Each day the first line that
applies speaks: both sides true, flat; `long_when`, long; `short_when`, short; `exit_when`, flat; otherwise nothing.

So `exit_when` acts only on a day when neither side is true: a buy on the same day wins over it.

- `hold: none` (the default) reads the decision's day alone: in position while the condition is true. A day when
  neither side is true and one cannot be computed gives **no position**, so one missing price closes what was held.
- `hold: until_opposite` **keeps the position held** through days that say nothing or cannot be computed, until the
  other side, `exit_when`, or `hold_max` sessions (126) after the last signal. A model has no memory between
  decisions, so the days are replayed at each decision, one by one whatever the schedule, starting flat
  `hold_max` sessions back: a weekly sheet sees a signal of mid-week. The look-back is the longest window plus
  `hold_max`, and the time-shift null needs about 20 times that much history, so a longer `hold_max` asks for more
  years.

The result says what was not a plain answer: `rule_unknown` counts the name-decisions with a condition or a score
that could not be computed, `rule_both_sides` those with both sides true. Both read the decision's own day; days
between two decisions are not counted. A model of one's own that lists names under `both_sides` and `unknown` in its
prediction's `meta` gets the same two disclosures.

A position rule needs a portfolio that holds what it says: `slots`, `score`, or a `threshold` between the signals
(`long_above` from 0 to below 1, `short_below` from above -1 to 0). `rank`, `quantile` and `top_k` would hold names
the formulas say to sell, and are refused (`[rule_not_held]`), as is a `net` of plus or minus `gross` or beyond,
which leaves nothing for a side the signal uses; so is a signal that only sells in a portfolio without
short positions (`[never_trades]`).

**Ranking** (`score`, alone): a number per name, for `rank`, `quantile` or `top_k`, as `change(close, 126)`. In
`slots`, `validate` warns (`score_in_slots`).

**One idea, one text.** The sheet is hashed with the formulas in one form: names of `define` written out, single
spaces, the fewest brackets, the shortest numbers. Another spelling is the same variant in the search ledger;
another window is not. Algebra is left alone: `a < b` and `b > a` count as two tries.

**`portfolio.slots`** gives each name of the universe an equal slot, `gross` over their number, held at the score
(between -1 and 1, else `[slots_score]`); unused slots stay in cash. One name at -1 is held at -100 %, where a rule
with a long and a short leg gives each leg half the capital. `long_only` drops the negative scores: a short signal
then only ends the long position. `weighting`, `net`, `max_weight` and the volatility fields are refused.

**`brief`** (optional) records what the person asked for: `reason` (at most 1,000 characters), `asked_for` (the figures shown first) and
`decided` (who chose each field, by its path). It is in the run directory's `sheet.yaml` and in no hash.

## Input services

A model reads the view and, beside it, `ctx.market` (a `MarketReader`: total returns in the sheet's
instrument conventions as known at `t_d`) and `ctx.inputs` (`InputServices`): the run's `MeasureCache`, the
`variant` naming the inputs (`"real"`), substituted `vectors` and `tokens` lookups, and the
`data_fingerprint` the engine sets. Substituted lookups are how a random-text null reruns a text model on
noise; the variant enters the cache key, so a value computed on other inputs is never served. The cache
key and why (fingerprint, `eval_at`) is enough are in
[`measure_score` and the measure cache](#measure_score-and-the-measure-cache); a look-ahead rerun always starts
with a cold cache.

## The journal

`journal.jsonl` holds one line per decision, schema `quant-lab/journal/v1` (`JournalLine`). A line records:

- **the decision:** `decision_id`, `t_d`, `view_as_of`;
- **its reads**, from the decision view's tree log (reads in views derived from it, such as `view.at(doc
  clock)`, included):
  - `max_known_at`: per source, the newest observation clock read (`null` for a source read with no row);
  - `system_knowledge_reads`: the system-knowledge tables read (`source:series_id`), listed apart and never
    counted as observation clocks;
  - `access_fingerprint`: the sha256 of the canonical JSON of the log (method, arguments, items, clock);
  - `newest_price_age_hours`: `t_d` minus the newest clock read in an instrument price table (close, level or
    returns), in hours; `null` when the decision read no price (a model-side age);
  - `mark_age_hours`: `t_d` minus the `known_at` of the newest mark the engine had booked by `t_d`, in hours
    (a booking-side age, set whatever the model read; `null` before any mark);
- **the universe:** `{count, hash, entities}`, names listed only up to 500;
- **the model:** `refit`, `model {name, version}`, `state_fingerprint` (what the latest `fit` returned),
  `replayed` (the prediction came from `RunOptions.replay`, not from `predict`: the line's reads are those of
  the rest of the decision, not of the replayed computation; a cached measure must re-log its reads in the
  view that uses it, so its line still shows them);
- **the prediction:** `{hash, count, nan_count, top5, bottom5}`; the hash covers every score sorted by
  entity, NaN written as null (and, when the prediction carries them, the expected returns and uncertainties:
  the hash is then over `{scores, expected_return, uncertainty}`, each sorted by entity); the top and bottom
  lists rank the finite scores, ties by entity;
- **the portfolio:** `target {weights, cash}` (`null` for a decision skipped with holdings kept),
  `equity_at_decision`, `exposure {gross, net}` of the target (of the holdings when there is no target),
  `turnover` (sum of `|target weight - held weight|`, held weights being the positions' starts over
  `equity_at_decision`), `skipped`; the sums are exact (`math.fsum`), so they do not depend on the order of
  the names;
- **its interval**, from `t_d` to the next decision (to the root's instant after the last one):
  - `trades` (decision instant, fill instant, `observed_at`, units, value, price, cost);
  - `cancelled`: orders cancelled on a stale entity (`stale`), still pending at the next decision
    (`unfilled`, at that decision) or pending when the run ends (`end_of_run`), one line per order, with the
    order's `decision` (omitted when unknown, as in a journal written before it);
  - `carried` (omitted when empty): the orders of earlier decisions carried at this decision,
    `{entity, decision, units, first_session, value}`, `value` being the units at the entity's last level, the
    value counted as held in the exposure and the turnover;
  - `cash {start, legs, end}`, the legs being interest, financing, borrow, costs, late entries
    (`segment_deltas`), delisting, reversals and `repricing` (a journal written before that leg reads it as 0);
  - `repriced` (omitted when empty, so an older journal hashes as written): the fills re-priced at a corrected
    print, `{entity, session, d_value, d_cost}`, the value and cost differences the `repricing` leg paid;
  - `exits` (omitted when empty; under a table of exits): `{entity, session, return, case}` for each exit
    booked, `session` being the last price's;
  - `levels` (omitted when empty): the level changes booked without a growth in the interval (a correction, a
    rescale), per entity `[[n, ratio], ...]` with `n` the entity's growths booked before it, so a carried order's
    value is grown to its fill through them;
  - `positions {entity: {start, steps, end}}` for every position held at the start or the end of the interval
    or with a step (a name only marked, never held, is in `growths` alone), with steps applied in order:
    `["g", R]` multiplies by a mark's growth, `["t", tau]` adds a trade value, `["c", x]` adds a
    correction's change of the position's value, `["d", V]` closes the position at a delisting (its value goes to cash);
  - `growths {entity: [[session, R], ...]}`, every mark booked, held or not;
  - `equity_end`;
- **the chain:** `prev_hash` and `hash`.

The universe is a booking read: the engine reads the members in an untracked view at `t_d`, in a fresh run
and a prepared rerun alike, so the decision's reads are the model's and the two journals are the same.

`hash` is the sha256 of the line's canonical JSON without `hash`: sorted keys, no whitespace, UTF-8, an
optional non-finite float (a price age, a NaN score) as null, datetimes as aware UTC ISO strings, dates as ISO
dates. Clocks are Python datetimes: a nanosecond clock in the data is truncated to the microsecond in the
journal. Required floats (values, weights, steps, growths) are finite: a non-finite one is refused when the
journal is built, with `[journal_not_finite]` (any other invalid value is `[journal_invalid]`). Lines validate strictly on construction, on assignment and on
read: a numeric string or a float where an integer is due is refused (`[bad_journal]` on read). The first line's
`prev_hash` is `journal_genesis(sheet_hash, data_fingerprint)` = sha256 of
`quant-lab/journal/v1|<sheet_hash>|<data_fingerprint>`, so a journal is bound to its variant and its data;
the last hash is bound into the result.

`BacktestResult.journal` builds the lines on first access, so a run that never reads its journal (a replay,
a look-ahead rerun, a null draw) does not pay for it. It builds them from `journal_inputs`, copies of the
decision lines, intervals, predictions, targets and fits taken when the run ended: editing the result's
fields afterwards, or `dataclasses.replace`, never changes the journal. On 20 years x 500 entities x weekly
decisions the journal holds about 197 MB of JSON (every mark's growth, and only the positions held or
stepped): building it takes about 18 s, writing it about 8 s, checking it about 9 s.

### The check without data

`check_journal_lines(lines, *, last_hash=None, genesis=None)` re-derives the bookkeeping from the lines
alone and returns a `JournalCheck` with one `CheckItem` per check; a detail names the failing lines
(`line 2: ...`, the first five, then a count):

| Check | What it requires |
|---|---|
| `chain` | every hash matches its line; every `prev_hash` is the previous hash (the genesis, when given, for line 0) |
| `monotone_decisions` | decision ids follow each other, instants strictly increase, the view is at the decision instant; the first line is decision 0 when the genesis is given |
| `reads_before_decision` | no source's newest clock is after `t_d`; system-knowledge reads are a sorted list of distinct `source:series` names; the price and mark ages are not negative |
| `universe_and_prediction` | a listed universe has `count` names and the hash of those names; a universe of up to 500 names is listed; `0 <= nan_count <= count`; no more top or bottom names than finite scores; no more scores or target names than the universe has; top and bottom names are in the listed universe, sorted (score down, score up, ties by entity), and no bottom score is above the top one |
| `fills_after_decisions` | each trade belongs to its line's decision, or to an earlier decision through a carried line of the same units; it fills after the line's decision and no later than the next one, and is observed after its own decision; its session is not before its decision's date (no upper bound: a print may be known before its session's UTC date); a decision without a target has trades of carried orders only; no order is both filled and cancelled (no name, in a journal whose cancellations do not name their decision); a carried order fills in its interval, is carried on at the next decision or is cancelled; an order is live from its decision to its one fill or cancellation, carried on every decision between (once per line, its units and first session constant), its trade its carried value grown by the entity's growths to the fill session and not before its first session; a cancellation of an earlier decision's order has its carried line; the records of one name and print share its level and split the net cost by `|units|`; a name whose target moves more than `ORDER_WEIGHT_TOL` of a positive equity has an order of that decision; an `unfilled` cancellation is at the next decision, a `stale` one inside the interval, an `end_of_run` one on the last line |
| `weights_reconcile` | target weights plus cash sum to 1 within 1e-12; only a skipped decision has no target; target names are in the listed universe; exposure and turnover recompute from the target and the positions' starts plus the carried values over `equity_at_decision` |
| `positions_recompute` | a listed position is held or stepped; each `end` is `start` with the steps applied; a `d` step is the running value it closes; the `g` steps are, in order, among the entity's growths; each `start` is the previous line's `end`, and a position the previous line ended non-zero is listed; with the genesis given, line 0 holds nothing at its start (its cash start is the equity); a held position takes every booked growth in order, a `t` step follows the mark of its trades' session, one per fill (a name's trades on one print, netted: the step is their net value), a flat one takes none |
| `cash_recomputes` | `end = start + legs - trade values + delisted values - (d_value + d_cost)` of each re-priced fill, the `repricing` leg standing for those; the `repricing` leg equals `-(d_value + d_cost)` summed; the start is the previous end; the legs are the ledger's; trade values match the trade steps, costs (trade costs only) the costs leg, and no cost is negative |
| `equity_recomputes` | positions plus cash equal `equity_end` and, at the start, `equity_at_decision`; the next line's `equity_at_decision` equals `equity_end` |
| `last_hash_bound` | the last hash (the genesis for an empty journal) equals `last_hash`, when given |
| `sheet_bound` | `check_journal` only: the run directory's `sheet.yaml` loads and hashes to the result's `sheet.sheet_hash` |
| `equity_bound` | `check_journal` only, when the result binds one: `equity.parquet` has the sha256 of `curves.equity_sha256` |

Value checks pass within `1e-10` times a scale: `max(1, |V|)` for a position, `max(1, |start|, sum |legs|,
sum |trade and delisting moves|)` for cash, and the gross book (`sum |V| + |cash|`) for equity, so a large
book with little cash left checks as well as a small one. The check certifies bookkeeping, not the absence of
look-ahead. Without the data it cannot re-derive the cash legs (interest, financing, borrow, late entries,
delisting and reversals), a correction's P&L (a rescale through a booked dividend included), a growth's value or a trade's `units x price`: it checks that
they add up, not that they are right. Nor can it verify an unlisted universe (over 500 names: only its count binds), the `replayed` flag or `mark_age_hours`. Neither check, with or without the data, ties a trade's `units` to an absolute level: units scaled alike on
a carried line and its trade, values kept, pass (the money booked is unchanged; only the units label is
wrong).

### The check with data

`check_journal(run_dir, *, sheet_path=None, data_dir=None, with_data=False)` checks a run directory: it reads
`journal.jsonl` and, from `result.json`, the sheet hash (`sheet.sheet_hash`), the data fingerprint
(`data_fingerprint`), the bound last hash (`journal.last_hash`) and the run's root instant
(`period.root_as_of`; `period.as_of` when absent), and runs `check_journal_lines` with the genesis and the last
hash. A null last hash binds an empty journal only (the genesis); with lines it fails `last_hash_bound`. A
missing, unreadable or non-UTF-8 file is `[bad_run_dir]`. A run written by an earlier version (variant revision
1) hashed its sheet otherwise: `sheet_bound` recognises it by that hash (`sheet.earlier_sheet_hash`, which holds
only for a sheet at the defaults of every field added since), and the check with data is refused
(`[earlier_version]`: its re-derivation follows this version's rules; check it with the version that wrote it).
A run written before `evaluation.useful_gain` (sheet-hash revision 2) is recognised the same way
(`earlier_sheet_hash(sheet, revision=2)`: the sheet without `useful_gain`, which it must leave out), the
`sheet_bound` detail naming the revision; its check with data runs, since the field changes no booking. So is a
run written before `cash.rate.max_age_days` and `portfolio.vol_min_returns` (revision 3): the check with data
re-derives neither cash interest nor target weights.

`positions_recompute` (without data) also ties each position to its own line: a held position takes every
growth the line books for its entity, in order, and a flat one takes none; a trade step comes right after the
mark of its trade's session (the fill books after that session's growth), one step per trade.

With `with_data=True` it needs the run's sheet (`[sheet_required]`; a sheet whose hash is not the run's is
`[sheet_mismatch]`). It builds the sheet's catalog with relative data paths resolved against `data_dir`, by
default the sheet's own folder (so a copy of the sheet elsewhere, such as in the run directory, needs
`data_dir`; the run directory's `sheet.yaml` has no source configs and cannot build a catalog); data with
another fingerprint is `[data_mismatch]`. It builds one reference path at the run's root and adds six
checks:

| Check | What it requires |
|---|---|
| `decisions_on_schedule` | the lines are the sheet's schedule up to the run's root: as many lines as decisions at or before it, each with its decision's index and instant |
| `growths_rederived` | every line's `growths` are, entity by entity and in order, the marks the reference path books in the line's interval (`(t_d, next t_d]`, the root after the last decision), each growth within `1e-10 * max(1, |R|)` of the reference; an entity the reference marks and the line omits fails too |
| `fills_rederived` | every trade's session, fill instant, `observed_at` and price equal the reference fill of its order, exactly, and its entity did not go stale between the decision and the fill; a `stale` cancellation is at a close where the entity is stale, or at a decision where it is stale already; an `unfilled` or `end_of_run` cancellation has no reference fill at or before it, and its entity did not go stale before it; the fills of one name and print cost the net value at its class's `cost_bp`; a carried order's reference fill was not known at the decision that carries it; a name the decision moves, not stale then, has an order; under `carry_closed` an `unfilled` cancellation's session had not closed; a carried order's first session is the reference's first tradable session of its decision and had closed by the carrying decision |
| `delistings_rederived` | a held entity is closed (a `d` step) at the first close where it is stale, and only then, with no mark of the entity known between its last booked step and that close; the `delisting` leg is the exit values times the sheet's exit return (long, short), plus a correction of a delisted entity's stale mark scaling its exit; the `reversals` leg is `V_exit R - V_exit (1 + exit return)` at the mark where prices resume, `R` the reference growth |
| `repricing_rederived` | both ways: every revision of a traded print known after its fill has its record in the line whose interval holds its `known_at`, and every record is such a revision, in `known_at` order: `d_value = tau (ratio - 1)` and `d_cost = sum |tau| (ratio - 1)` times the trades' cost rate, within `1e-10 * max(|equity_at_decision|, |tau| (ratio + 1))` (`tau` the value the journal's trades booked at that session scaled by the earlier re-pricings, `ratio` the reference's level ratio); a revision through a booked dividend also re-prices the fills from the next mark on by its `after` ratio, re-derived the same way |
| `levels_rederived` | both ways: each line's `levels` are the reference's revisions of booked prints that move a level (a revision of the then current mark by its level ratio, an older one through a booked dividend by its `after` ratio) known in the line's interval, in `known_at` order, each at its ratio within `1e-10` and after the entity's growths booked before it |
| `max_known_at_le_decision` | every source a decision read is a source of the sheet, and its newest observation clock is at or before `t_d` (bookkeeping, not a look-ahead test) |

**The reference path** (`quant_lab.backtest.reference`) is a second, deliberately naive reading of the
rules, written from their text and not from the engine's code, so that it can disagree with the engine. Of
the backtest modules it imports only the decision schedule: none of the instruments, ledger, executor or
engine modules (a test asserts it, relative imports included), nor the availability rule. It reads every row
the root view can see through `PointInTimeView.series`:

- rows of each class's series for the entities it admits, dated on or before the period's last session (a
  dividend or split on a non-session is first moved to the next session); a non-session close, level or return
  is dropped (`non_session_rows: drop`) or refused (`[not_a_session]`); a re-based price or
  level (one `known_at` rewriting at least `rebase_min_sessions` sessions by a common factor: the median
  ratio, within `rebase_tolerance`) is refused with `[rebased_series]` by its own detection;
- per entity, rows in `known_at` order, actions before prices within an instant, prices in session order; the
  first price is the first mark, a price for a newer session is a new mark whose growth uses the latest
  values known at its `known_at`; a print for the mark's session or an older one moves no mark;
- `price` growth from `m` to `s`: one share at `m` walked through the ex-dates in `(m, s]` (a split multiplies
  the shares, a dividend adds cash per share then, or per share at `m` with `dividend_basis: pre_split`, the
  cash held to `s`), `(shares x raw(s) + cash) / raw(m)`; reinvesting at an ex-date close inside the gap
  never applies, since a close known after `m` would itself be the mark; `index` `level(s)/level(m)`;
  `return` `1 + r(s)`;
- the first tradable session of `t_d`: the first session whose close and whose cutoff (`cutoff_local` that
  day; the close for `close`) are after `t_d`, then `lag_sessions` sessions later;
- a fill is the first mark known after `t_d`, on or after that session, observed after `t_d`, at its
  `known_at`; its price is the raw close, the level or the synthetic level of a `return` instrument (1 at the
  first mark, times every growth since);
- at a period session's close (up to the root), an entity is stale when at least `stale_sessions` sessions
  lie strictly between its mark (the newest known at that close) and the session.

`ReferencePath(catalog, sheet, root)` builds it once; `reference_growths(catalog, sheet, line)` and
`reference_fill(catalog, sheet, trade)` take a prebuilt one as `path=`.

The reference shares semantics with the engine, not code: the calendar's sessions and closes
(`TradingCalendar`), the view's visibility (`known_at <= as_of`) and the sheet's defaults. It shares one piece
of code: `decisions_on_schedule` and the intervals read the decision schedule from `decision_schedule`, the
engine's own function, so a bug there reaches both. What stays unverified with the data: the cash legs other
than delisting and reversals (interest, financing, borrow, costs, late entries), a correction's P&L (its
attribution per session, a rescale through a booked dividend included: its cash legs are re-derived), order
sizing (units, the target, `equity_at_decision`), a trade's value against its units and price, the
cancellation of an order that the journal does not list (orders are not journaled), and which close inside
an interval a delisting happened at: a `d` step carries no instant, so the check requires a stale close
after the position's last booked step with no mark of the entity in between, not the instant itself.
The run's root (`period.root_as_of`) must be an aware instant from the first decision to `period.as_of`,
else `[bad_run_dir]`.

## Booking notes

- A late action or a late return (an entry first known after its session) is booked to cash at its
  `known_at`, grown to the current mark, and attributed whole to its own session in the attribution curve; it
  is not split between the session and the growth that followed.
- The ledger identity (`cash + sum V` equals the P&L tally) is checked at every session close and at every
  decision; a breach is `[ledger_identity]`, a ledger bug.
- A sheet without a cash rate discloses `no_cash_rate` (cash earns nothing, negative cash pays the spread
  only); a declared rate with no value known on a day discloses `cash_rate_missing` with the day count.
- A cash rate is carried from its last value (by `valid_date`) for at most `cash.rate.max_age_days` calendar days
  (220). Past that the day counts as one without a known rate: cash earns nothing, negative cash pays the spread
  only, and `cash_rate_missing` adds the date of the last value and the first close that did not use it. The
  default lets a quarterly series through when its values are dated the first day of their quarter: each is
  replaced two quarters later (184 days at most), plus about five weeks to publish. An annual series needs a higher
  value; for a daily series, whose stop would go unsaid for up to 220 days, set a few days or weeks.
- `inverse_vol` weighs a name only on at least `portfolio.vol_min_returns` returns inside `vol_lookback` (20, or
  half of the lookback, rounded up, when that is less). A return counts when its session holds a print of the name and
  the window holds an earlier one; a session without a print carries the level and is not counted. A name below
  the minimum gets no position, as one whose volatility cannot be computed; its share goes to the leg's other
  names, or to cash when none is left (or `max_weight` binds): a long-short book with one leg emptied so is no longer at
  its declared net. The run discloses `vol_short_history`: the count
  of name-decisions left out, and the names.
- `RunOptions.out_dir` writes the run directory (see [the result and the run directory](#the-result-and-the-run-directory)).

## `measure_score` and the measure cache

`measure_score` (version `"1"`, inputs documents and vectors) turns a registered measure into scores. At each
decision `t_d`, for each member:

- **Item.** The latest document of `doc_type` visible in the view (matched on the entity's value, and on its
  scheme when `entity_scheme` is set) with `known_at >= t_d - max_age_days` (400 by default; the bound is
  inclusive). Ties on `known_at` go to the later `released_at`, then the larger `doc_id`. A document known
  exactly at `t_d` is used; one known after is not. No document gives NaN. Without `entity_scheme`, documents
  of every scheme whose value matches the member are merged into one candidate set (a `code` and a `ticker`
  document for `E01` compete as `E01`'s); set `entity_scheme` to keep one scheme. `max_age_days` and
  `window_days` above `MEASURE_SCORE_MAX_DAYS` (36,500) are refused.
- **Combine.** `latest` (default) scores the item. `mean_window` (needs `window_days`) scores the mean of the
  non-NaN values of the documents known in `(t_d - window_days, t_d]`; none, or all NaN, gives NaN.
- **Evaluation clock.** Each value is the measure in `view.at(eval_at)`: the document's `known_at`
  (`evaluate_at: document`, the default) or `t_d` (`decision`). The core's measure contract (a value depends
  only on what was known at its item's clock) makes the two equal; `check_model` checks it for any model whose
  params have `evaluate_at` (the predictions, the ex-post disclosures and the refusals, with and without
  `strict_encoder`), and the tests check it for every core measure on the panel example. With `document`,
  each document is computed once per run. At the decision clock, the encoder is held to the document's clock:
  an encoder whose cutoff is on or after the date of the item's `known_at` is disclosed (refused under
  `strict_encoder`) as at the document clock.
- **Inputs.** Vectors and tokens come from `ctx.inputs` when substituted (the random-text null's route). The
  variant names the inputs and enters the cache key: `"real"` is the real inputs, so substituted vectors or
  tokens with a cache under the variant `"real"` are `[bad_option]` (in `measure_score` and when a run builds
  its cache), and a substitution must carry its own variant (a draw's name). `Prediction.meta["items"]` names each member's item (`doc_id`, `known_at`; a
  list with `mean_window`), so the look-ahead test compares the selection too.
- **Info.** The declared look-back is `ceil(max(max_age_days, window_days) * 252 / 365)` sessions, the horizon
  0. It covers the item selection only, not the measure's own reach: `novelty`'s `previous_event` reference
  or a graph measure's `window_days` read further back. A null that shifts time by the look-back (a later version) must
  add that reach. The card names the vector source when the measure reads vectors: the encoder card itself lives in the
  catalog, so it is read in the view (`PointInTimeView.encoder_card`, metadata, not logged) and its hash
  enters the cache key.
- A source holding two documents under one id is refused (`[duplicate_doc_id]`): a revision is a new document,
  known later, and becomes the item once it is known.

**The cache.** A run gives the model a fresh `MeasureCache` on its data fingerprint (`RunOptions.measure_cache`,
on by default; off, every value is computed and the run discloses `measure_cache_off`); `BacktestResult.cache_stats`
holds `enabled`, `hits` and `misses` of the run. The engine sets `InputServices.data_fingerprint` from the
catalog, and the key takes it: a cache on other data refuses the key (`[cache_fingerprint_mismatch]`), and so
does a run given a cache or a data fingerprint of other data. Outside a run, a model given a cache without a
data fingerprint is refused (`[bad_option]`); without a cache it computes. Each look-ahead rerun gets a cold
cache on its own data.

- **Key.** `MeasureKey(measure, params_hash, rule_hash, card_hash, data_fingerprint, source, doc_id, eval_at,
  variant, basis, strict_encoder)`: the measure, the sha256 of its parameters' canonical JSON (a parameter with
  no exact JSON form, such as NaN, a non-string key, a date or an array, is refused at `build_model`), the
  graph rule hash (when the parameters name a rule), the encoder card hash (when they name a vector source and
  the vectors are not substituted), the data, the document, the evaluation instant, the input variant, and the
  evaluation view's basis and `strict_encoder`.
- **Key equivalence.** Within one data fingerprint, the rows a computation can read are exactly those visible
  at `eval_at`. So (fingerprint, `eval_at`) determines the (id, `known_at`) of every row the computation read,
  from every table, and `eval_at` is the time dependence (`max_age`, windows) of the value. There is no
  separate graph cache: a graph is built inside its measure, so caching the value caches the build.
- **Reads on a hit.** A miss computes in a tracked child of the view at `eval_at` with its own disclosure list
  and keeps the reads and every disclosure of the computation; the disclosures are merged into the view on the
  miss, and the reads and disclosures re-logged into it on a hit (an internal path of the view; a
  system-knowledge read, legitimately known after `eval_at`, is re-logged as read). A decision's reads, their
  newest clocks, the access-log fingerprint, the ex-post disclosures and so the journal are the same with the
  cache on and off, and from a cache another run filled (tested).

## The look-ahead test

A run with the test on (`RunOptions.lookahead`, else the sheet's `evaluation.lookahead_check`, on by
default) ends with `lookahead_test(sheet, catalog, result)`; its `LookaheadReport` is `result.lookahead`.
A run with it off carries a `not_run` report and discloses `lookahead_not_run`; a failed test discloses
`lookahead_failed`, a vacuous one `lookahead_vacuous` (both with the box text).

- **Cuts.** `stratified_cuts(D, k, rng)` draws one index uniformly in each block of
  `np.array_split(range(D), k)`, every index when `k >= D`. The test draws among the run's informative
  decisions (not skipped, at least one finite score; among all decisions when none is); `k` is
  `evaluation.lookahead_cuts` (3), the rng `default_rng([seed, LOOKAHEAD_STREAM])`. `extra` adds decisions
  (the dry run's refit and universe-change instants), informative or not; one out of range is `[bad_option]`.
  `workers` (1) tests the cuts in a process pool (`nulls.NULL_START_METHOD`), the report independent of it.
- **Three reruns per cut `j`**:
  - `truncated`, with `stop_after=j` (its root view at `t_j`, so the entity codes, classes and input
    refusals are built from what is known then), on `catalog.truncated(t_j)`;
  - `future`, with `stop_after=j`, on `catalog.with_future_rows(t_j, default_rng([seed, INJECTION_STREAM,
    j]), 20)`: extreme values, new versions and backfills, later dates and a new entity, all known after
    `t_j`; rows anchored on `t_j` re-version the last valid dates before it of up to 50 entities visible
    then and backfill one recent free date each, known within a week;
  - the booking cut (variant `truncated`), with `stop_at=u` on `catalog.truncated(u)`: `u` is the close of
    the first tradable session of decision `j` (`AvailabilityRule.first_tradable_session(t_j)`, where its
    orders can first fill, whatever the lag), or just before the next decision (or the run's root) when that
    comes first. It replays the predictions through `j`, so the fills of decision `j` are booked without what is
    known after them. No injected variant: it would double the cost for the same reads.
- **Vector sources.** In each rerun a vector source's `load()` serves only the chunks of documents the
  truncated text sources serve (`truncated`), or every vector plus 20 junk vectors (`future`).
- **What a rerun does.** The first two replay the real run's predictions before `j` and recompute
  prediction `j` (the replay maps `j` to `None`), so a prediction is never read back from the run it tests.
  Each rerun builds a fresh model; its input services are the run's (or new ones from a factory passed as
  `inputs`) without their cache, so the rerun's engine gives it a cold `MeasureCache` on the rerun's data: a
  poisoned real cache fails the test (tested). It does not run the look-ahead test itself, and it never writes to the real
  result.
- **What must be equal**, exactly (NaN equals NaN), field by field:
  - `prediction`: prediction `j`, its scores, expected returns, uncertainties and `meta` (compared exactly:
    a timing or a counter in `meta` fails);
  - `target`: target `j`, or its absence on a skipped decision;
  - `fit`: the fit states of decisions `0..j`;
  - `equity`: the decision equities of `0..j` and the held weights at `j` (a decision off the close books
    rows no curve point shows);
  - `universe`: the universe hashes of `0..j`;
  - `booking_curve`: every point up to `t_j` (at the booking cut, up to `u`);
  - `trades`: at the booking cut, every trade filled up to `u`.

  A difference is a `LookaheadFailure` with a detail naming the first one. A prediction failure ends with a
  hint that state kept outside `fit` also shows there. A rerun that raises (the real run did not), or a
  comparison that raises, is field `error`; the real result is kept.
- **Status.** `passed`, `failed`, `vacuous` (nothing differed, but no tested decision was informative, so
  there was nothing to compare) or `not_run`. The box says "look-ahead test passed on k of D decisions",
  with "(m informative)" when some tested decisions were not; failed: "look-ahead test failed on m of k
  tested decisions (D decisions)"; vacuous: "look-ahead test vacuous: none of the k tested of D decisions
  had a finite score".
- **What it catches.** A model or a fit that reads past `t_d` (a later view built on the view's catalog,
  the raw source, the whole vector set) changes under truncation or injection; a model that reads rows by
  valid date only sees the anchored re-versions; a booking step, a universe read or an executor that reads
  past its instant changes the equities, the universe, the curve or the trades. A model drawing from an
  unseeded generator differs between the run and the rerun; one drawing from the context's `rng` passes,
  since its seed depends only on the sheet seed and the decision.
- **The model contract.** A model keeps state only through `fit`: `predict` is a function of the context
  and the latest fit state (see `Model`). A rerun builds a fresh instance and replays the earlier
  predictions, so a `predict` that carries state from one call to the next fails the test, by design.
- **What it is not.** It is evidence on the tested decisions, not a proof. It cannot see:
  - state kept outside the run: module or class attributes (a model that memoises a peek in a global
    replays it in the reruns and passes);
  - files or services read outside the catalog;
  - lookups the caller passes in `inputs` (`vectors`, `tokens`): they are passed to the reruns as they are;
  - an executor peek made by an order still pending after its first tradable close (the booking cut ends
    there).

  Running each rerun in a fresh process would close the first gap; it is deferred.
- **Cost.** A rerun cannot reuse the real run's prepared stream (its data differ by construction), so it
  books from the start to its cut: the test costs about `3 x sum(j) / D` full runs. On 20 years x 500
  entities x weekly decisions, the default test (cuts 171, 440, 781 of 992) takes about 200 s, after
  a run of about 45 s.

## The registered quantity and its checks

A backtest can always be made to look good after the fact: choose the metric that came out best, run variants
until one passes, compare with nothing. The honesty layer fixes, before the run, what is tested, and reports
with the result how much searching preceded it, what luck alone produces, and what the data could have
detected.

- **One registered quantity.** `hypothesis.quantity` names it: `excess_return` (the strategy's attribution
  return minus the cash return), `alpha` (Dimson, against the benchmark with one lag), `active_return` (minus
  the benchmark's return) or `signal_link` (does the score rank the next period's returns: the rank IC per
  decision on several entities, the Amihud–Hurvich slope on one). `direction` (`greater`, `less`,
  `two_sided`) and `threshold` (0) complete it. A run without a hypothesis registers the excess return,
  `greater`, 0, and reports every quantity it can compute, each with its own Šidák p (`no_hypothesis`).
- **One statistic series.** The quantity is the mean of a series built from the run itself
  ([the registered statistic](#the-registered-statistic)): its analytic t is the EWC HAR t (Dimson for alpha,
  Amihud–Hurvich on one entity), and it is the series the search ledger stores and correlates.
- **The benchmark is booked like the strategy** ([the benchmark](#the-benchmark)): an engine run of the
  benchmark alone, first release, the same fills and cash, so a revision never favours one side.
- **Multiplicity.** Every top-level run is recorded in the search ledger ([the search ledger](#the-search-ledger)),
  so the evaluation knows how many variants were tried. The best of N variants is corrected for N by Šidák on
  the EWC p, with the effective number of trials N_eff, which counts correlated variants as fewer; for
  `excess_return` and `alpha` with `greater` against 0 the deflated Sharpe ratio is shown beside it as an
  indication only.
- **Luck.** A null leg reruns the strategy on scores whose link to the returns is broken but whose structure
  is kept ([nulls](#nulls)): relabelling across names on a cross-section, a time shift on a small universe or
  one entity, and random text for a model that reads text.
- **Power.** The minimum detectable effect ([evaluation](#evaluation)) says how large an effect would have had
  to be to show at the corrected level with 80 % power, so a weak result is read as "this data cannot tell",
  not as "no effect".
- **No verdict yet.** The decision rule is "corrected analytic p < 0.05 and null p < 0.05". Every run of this
  version is exploratory: the result carries each component of the rule and `verdict: null`.

The formulas and their papers are in [INFERENCE.md](INFERENCE.md).

## The benchmark

`alpha`, `active_return` and the correlation to the benchmark read the benchmark's returns from an engine run
of the benchmark itself (`benchmark_run(sheet, catalog, real=None)`), so the benchmark is booked as the
strategy is: first release (a late print is booked when it becomes known, never back-filled; a correction is
attributed to the session it corrects, as the strategy's), the sheet's cash and the same fills. The benchmark is `hypothesis.benchmark`, else `evaluation.benchmark`
(`[benchmark_missing]` without either). `benchmark_sheet(sheet, catalog=None)` derives the run's sheet:

- its instrument class alone, restricted to the benchmark entity (`entities: [<benchmark>]`), at `cost_bp: 0`;
  the strategy's other classes and names are not read, and the benchmark need not be in the strategy's universe;
- a static universe of that entity, `selected_at` midnight of `period.start` on the schedule's calendar, and
  `min_size` 1. With `catalog`, a benchmark whose first price known at `period.as_of` is later is selected at
  that price instead, and the engine discloses `survivorship_static`; `benchmark_run` runs this sheet, which is
  its `result_inputs["sheet"]`;
- the `constant` model and the `score` rule, long only at gross 1, so each decision sizes a weight of 1 at the
  decision's level. The order fills at the next close, so between decisions the weight drifts from 1 by the
  move from the decision to the fill, and a negative cash balance pays the financing spread: the series is close
  to buy-and-hold, not equal (within 10 bp a session and 20 bp over a run at 1 % daily volatility in the tests);
- no hypothesis and no look-ahead test; period, sources, schedule, cash, execution, seed and the delisting
  policy are the sheet's own.

Refusals:

- `[benchmark_absent]`: the benchmark entity has no price row (close, level or return) known at `period.as_of`,
  or its class lists `entities` without it. A complete run checks this (and `[benchmark_missing]`) before its
  start entry, so a typo costs no ledger trial; the refusals below need the benchmark's run.
- `[benchmark_delisted]`: the run booked a delisting. The stale check runs at each close on the marks booked by
  then, so the length of gap that delists depends on when prints become known: at least `stale_sessions`
  sessions strictly between the newest booked print and a close. With prints known at their close and the
  default 5, six missing prints in a row while held; with prints known after their close (before the next
  one), five.
- `[benchmark_never_held]`: no order filled in the period (for example, every benchmark row is dated after
  `period.end`).
- `[benchmark_return_gap]`: a `return` class benchmark with a stale session (below). The next return carries only
  its own session, so a return never received is a move lost and the total return would be wrong. A late
  return booked for that session counts as received.

`benchmark_session_flags(res)` gives the sessions behind the counters (`BenchmarkSessions`):

- `stale`: the sessions of the period after the benchmark's first booked print never booked as a print of
  their own (a gap, or a print first released after the next one), or for a `return` class by a late return.
  Counted in `counters["benchmark_stale_sessions"]` and disclosed (`benchmark_stale_sessions`) when there are
  any: there the benchmark earns 0;
- `catch_up`: for a `price` or `index` class, the booked session right after stale sessions, whose growth
  carries their move;
- `first_fill`: the session of the first fill;
- `uninvested`: the period's sessions up to and including the first fill, counted in
  `counters["benchmark_uninvested_sessions"]`. When they run past the first session an order of decision 0 can
  fill at (a benchmark first priced later, or an order cancelled stale), the run discloses
  `benchmark_held_late`.

With `real` (the strategy run it serves), a run of another sheet or a partial run (cut before
`period.as_of`) is `[bad_option]` and a run on other data `[data_mismatch]`, both checked before the benchmark
runs. The benchmark run is an internal rerun: it writes nothing and runs no look-ahead test. On the performance
world (20 years, weekly, a 500-name price series holding the benchmark) it takes about 7 s.

## The registered statistic

A complete top-level run (no `stop_after`, no `stop_at`) carries, after its look-ahead test, the series whose
mean is its registered quantity (`BacktestResult.statistic`, a `StatisticSeries`) and, when the sheet declares a
benchmark, the benchmark run (`BacktestResult.benchmark`). `RunOptions(statistic=False)` skips both; the
benchmark run and every other internal rerun pass it. The series and its analytic inference
(`registered_inference`) are described in [INFERENCE.md](INFERENCE.md#the-registered-statistic-of-a-backtest);
what follows is how they read the run.

- **Dates** are aware UTC instants: a session's close for session series (excess return, alpha, active
  return), a decision's instant for decision series (rank IC, the one-entity series). A date labels the
  observation; it is not when the value became known (an IC dated t_d needs the returns up to the next fill).
- **Booked entity returns** (`booked_entity_returns(real, calendar=None)`): for each session of the run and
  each entity of its event stream, the product of the growths the run booked for the entity and placed on that
  session, minus 1, NaN where nothing is booked. They are the run's first-release growths, placed as the
  attribution curve places their P&L: a mark's growth on its session, a mark correction on the corrected mark's
  session, a late action or a late return on its own session as the factor `1 + delta / (L(b) / L(a))` of its
  segment (the ledger's level adjustment). A revision of an older session or a late first print is never
  booked, so never used. The factors are booked whether or not the run held the entity [OURS]; the delisting
  return is not a growth and is applied by the next-period returns.
- **Next-period returns** (`next_period_returns(real, calendar=None)`): decision d's orders fill at the close of
  its first tradable session `f_d`, after that session's growth, so its holding earns the sessions in
  `(f_d, f_{d+1}]`; the last decision runs to the run's last session. Compounded booked entity returns, NaN when
  nothing is booked in the window. [OURS] rules:
  - a name's window starts at its first print on or after `f_d`, as a fill does: a mark's growth from a session
    before `f_d` (a name stale at the fill, whose catch-up print carries a move from before it) is left out
    (`return_spans_fill`);
  - a name the delisting policy delists for good (its `stale_sessions` rule, whether held or not, with prints
    never resuming) takes the return of a long's exit (−30 % by default, a [table of exits](#exits-by-reason)'s else) once, as the strategy books it:
    in the window whose interval holds the delisting close, compounded with what was booked there
    (`ic_delisted_names`, disclosed as `ic_delisting_return`). An earlier window in which its prints stop keeps
    its booked growths (a full window, not partial); a later decision that still scores it has no return
    (`ic_after_delisting`);
  - a name whose prints stop in the window with no delisting in the run has no return there
    (`ic_partial_window`).
  - a halt that resumes is not a delisting: the window keeps what was booked before the halt, and the catch-up
    growth, which spans the next fill, is left out of the next window.
- **Benchmark pairing.** Alpha, active return and `benchmark_risk` read the strategy and the benchmark run on
  their common sessions. The benchmark's uninvested sessions (up to and including its first fill) are dropped
  (`benchmark_uninvested`). Its stale sessions (no booked print: it earned 0) are not observations of their
  own (`benchmark_missing`): they are merged into the catch-up session after them, whose growth carries their
  move, and the strategy's return is compounded over the same sessions, so both sides cover the same stretch
  [OURS; dropping the stale sessions alone would pair a multi-session benchmark move with a one-session
  strategy return]. Stale sessions at the end, with no catch-up, are dropped. `meta["benchmark_merged_sessions"]`
  counts the merged sessions. A merged observation covers several sessions: the series has fewer observations
  than sessions, and they are not of equal length, which the EWC t treats as ordinary observations.

## Nulls

`run_null(sheet, catalog, real, *, kind, draws=None, workers=1, progress=None, checkpoint=None, out_dir=None,
shared_cache=None, lock_held=False)` (`shared_cache` a serial random-text test hook) builds the null distribution of the registered statistic (`quant_lab.backtest.nulls`). This version runs the
relabelling null (`kind="relabel"`, `draws` draws, from the real run's cached predictions), the time shift
(`kind="time_shift"`, every offset enumerated, `draws` left unset, from the cached predictions) and the random-text
leg (`kind="random_text"`, predictions recomputed on random text). `nulls.NULL_PLAIN_TEXT` holds the plain words of
each kind (what a draw is, what is compared, what a small p means; the time shift's says it enumerates every allowed
offset, at most `max_offsets`, so `draws` only switches it on): the one text `validate`, `explain` and the result's
plain box reuse.

**The relabelling null** [OURS] tests the cross-sectional assignment of the scores: each date keeps its scores
as a set, and a map drawn once per draw and applied afresh at each decision (stateless) reassigns them. Draw `b`
uses the generator `default_rng([seed, RELABEL_STREAM, b])` over the sorted ids of every entity with a finite
real score at some decision. At each decision the scored set S_d holds the names with a finite real score; a
receiver's null score is its donor's real score at d (expected returns and uncertainties follow the same map;
`meta` is kept). `RELABEL_MAP` picks the map:

- **`first_return`** (the default): the generator's permutation π_b contracted to S_d. A scored receiver r's
  donor is its first return π_b^k(r), the smallest k ≥ 1 with π_b^k(r) in S_d: the next scored name along its
  cycle. The map is uniform on the permutations of S_d (one name on average is its own donor, as under any
  uniform permutation) and is π_b itself where every name is scored;
- **`circular`**: π_b read as a circular order, a scored receiver's donor the next scored name after it. A single
  cycle through S_d, so no name is its own donor; like any derangement, its mean leans against the observed
  value (the expected null IC is about −1/(|S_d| − 1) of the observed one).

Each decision's map is a bijection of S_d onto itself, so its null scores are a permutation of its real scores
with the real NaN mask (a property test). Under `first_return` a receiver keeps its donor while both stay scored
and no name between them on the cycle returns; a receiver whose image leaves takes the next scored name of the
cycle and keeps it while both stay scored. Measured persistence on a coverage-0.8 calibration world (30 names, 5
years, 20 draws): a receiver scored at two consecutive decisions keeps its donor 68 % of the time (`circular`
67 %), 84 % when its earlier donor is still scored (`circular` 83 %); the real run keeps every name's own score
path (100 %).

An earlier revision (`permutation`) took π_b(r) where it was scored and matched the remaining receivers, in id
order, to the remaining donors by a second priority. It passed the IC calibration (below) but reassigned the
patched receivers at almost every decision on a world whose NaNs move every date, which lowers persistence and
raises the null's turnover on the net path (0.63 one-way a decision against 0.41 for the real run). Checkpoint
heads bind the map's name, so a checkpoint of that revision is refused.

**Why not the specification's map** [OURS, pending a ruling; the first implementation followed it]. The specification's map is stateful: a donor map
kept across decisions, where each receiver without a donor takes the free donor of highest priority. That map
drifts toward the identity. A name that enters or returns is both the receiver without a donor and a free
donor; when it is the only one, it becomes its own donor, and self-donor pairs outlive the others and
accumulate (97 % of the names their own donor by the last decision at coverage 0.99; 13.6 % on average on the
calibration worlds, against 4.2 % for a uniform map). The null then shares part of the real assignment: the
mean null t followed the observed t (slope +0.119 across worlds), the size fell to 3.5 % on the 1,000 IC worlds (the table below; an
independent estimate implied about 3.1 %) and the power at coverage 0.99 to 0.46 (0.92 for a correct null).
Both stateless maps have no state to drift, so the rules the stateful map needed (deleting the entry of a receiver that leaves the scored set, so that the map stays a
bijection after a return; a skipped decision leaving the map unchanged) have no object and are gone.

A decision the real run skipped replays `Prediction({})` [OURS]. A decision with
zero or one scored name is the identity there (`relabel_identity_decisions` counts them); a null where every
decision has fewer than `RELABEL_MIN_SCORED` (2) scored names, or a run on one entity, is refused
(`[null_identity]`). A book that also times the market gets `timing_not_tested`: the relabelling holds each date's
scores as a set, so it tests the assignment, not the timing. In an evaluation the trigger is the realised variation of
the net exposure: the standard deviation of the targets' net weights (`exposure_of(...)["sd_decision"]`, each
weighted by the sessions it is held) above `nulls.NET_EXPOSURE_VARIES_SD` (0.1), whatever the rule, so a 500-name
threshold rule whose legs never empty is not flagged; a direct `run_null` without `exposure_sd` falls back on the
rule name (`threshold`, `score`, `slots`).

**A non-zero threshold.** The two legs test different things: the null leg tests that a signal exists (its draws
carry no effect at all, so its null is an effect of 0), and the analytic leg tests the threshold. Nothing is
refused; every leg's report discloses `null_tests_zero_not_threshold` with the threshold. Testing the threshold
under the null would need draws that carry the threshold's effect.

**Refusals and the run lock.** A relabelling that is the identity (one entity, or every decision with fewer than
`RELABEL_MIN_SCORED` scored names) returns a refused report (`status="refused"`, disclosure `null_identity`), as a
random-text leg whose draws equal the real run does. With `out_dir`, `run_null` holds the run directory's lock
(`jobs.run_lock`) while it writes there; a caller already holding it (a run writing its directory) passes
`lock_held=True`, since the lock is not re-entrant; that flag is taken on trust, not checked. A `checkpoint`
given without `out_dir` takes no lock (two legs on one checkpoint file are the caller's to prevent). Pool
workers forked while the lock is held do not keep it (the child closes its copy of the descriptor), and a worker
whose parent dies exits within about `WORKER_ORPHAN_POLL` (0.5 s), so a resume after a killed run is not
`[run_in_progress]`. After a leg's own failed or killed status (its phase,
`failed` or `running`), a rerun ends with `completed`/`done` rather than writing that stale status back.

**The time shift** tests the timing of the scores against the returns: each name's score path is
shifted circularly by an offset o (in decisions) while the returns stay where they are. The null score of entity
e at decision d is its real score at decision (d − o) mod T_d, kept for the names of d's universe; a name absent
or unscored at the source decision gets NaN, so the NaN mask moves with the scores (`shift_mask_differs` counts
the offsets whose mask is not the real one, and `shift_nan_cells` the cells with a finite real score that get a
NaN shifted one, over all offsets, with their share in the report's `details`). Expected returns and
uncertainties move with the scores.

- **The parameters** (`evaluation.nulls.time_shift`): `min_independent` (20, spec), `margin_sessions` (20, spec)
  and `max_offsets` (500 [OURS]), with `max_offsets ≥ min_independent` (a sheet check). A value off its default is
  disclosed on the leg (`time_shift_parameters_changed`, the values and their defaults). `TIME_SHIFT_MIN_INDEPENDENT`
  and `TIME_SHIFT_MARGIN_SESSIONS` are the defaults. Another value of any of the three is a new try
  ([the search ledger](#the-search-ledger)).
- **The gap** (`shift_gap`): g_sessions = the model's lookback + horizon + `margin_sessions` (20 by default,
  spec); `sessions_per_decision` is the median count of sessions from one decision session to the next [OURS];
  g = max(1, ⌈g_sessions / sessions_per_decision⌉) + `TIME_SHIFT_EXTRA_PERIODS` decisions. The extra decision
  period is [OURS] and conservative: the registered statistic pairs a decision's score with the return of the
  period after it, from the fill after the decision to the next fill, so the gap also covers that window, fill
  lag included. Monthly decisions with lookback and horizon 0 show why: ⌈20 / 21⌉ = 1, and with g = 1 the nearest
  wrapped offset (T_d − 1) gives decision k the score of decision k + 1, made inside k's return window (before
  the fill that ends it) at every decision; with g = 2 never (a unit test). Momentum with lookback 126 on weekly
  decisions gives ⌈146 / 5⌉ + 1 = 31.
- **The offsets**: every o in [g, T_d − g] (`shift_offsets`), each a draw labelled `offset:<o>`; when the range
  holds more than `max_offsets`, `max_offsets` of them, evenly spaced with both ends kept
  (round(linspace(g, T_d − g, max_offsets)): the spacing is then above 1, so they are distinct), disclosed
  (`time_shift_offsets_thinned`, its count all the offsets, its message the number used). With n_independent =
  ⌊T_d / g⌋ below `min_independent`, or fewer offsets than that, the leg is `not_enough_data` and runs nothing;
  fewer than `min_independent` offsets with a finite t also give `not_enough_data` (`shift_too_few_finite`), with
  no p (the decision's `independent_shifts_below_min` and `finite_shifts_below_min`; the leg's `details` carry
  its `min_independent`). Below 20 finite offsets (a `min_independent` lowered under 20) the decision reads the leg as
  `null_draws_below_20`: the p cannot go below 0.05.
- **The plan before a run** (`time_shift_plan(sheet)`, a `ShiftPlan`): the same gap from the decision schedule
  (the calendar's median sessions between scheduled decisions; `nominal=True` reads
  `NOMINAL_SESSIONS_PER_DECISION`, 1, 5 and 21 for daily, weekly and monthly, and a nominal T_d, the period's
  calendar days over the days of one decision, 365.25 / 252, 7 or 365.25 / 12: no calendar, no schedule check), T_d the scheduled
  decisions **assuming the first is scored**, `n_independent` = ⌊T_d / g⌋, `spare` = n_independent −
  `min_independent`, `reachable` when spare ≥ 0, `tight` when reachable with spare · g · s below the model's
  look-back (s the sessions per decision), the history needed `min_independent` · g · s / 252 years and the
  history available T_d · s / 252, the offsets and those used (at most `max_offsets`). `tight` is an
  approximation that errs on warning: it ignores the remainder T_d mod g and uses the median sessions per
  decision. The run counts only its
  scored span, so a tight plan can fail: without data before the period, a model's warm-up leaves early
  decisions unscored. A moving average 20/200 on one entity, monthly over 20 years: g = ⌈220 / 21⌉ + 1 = 12, 240
  decisions, exactly 20 shifts (no spare, tight); without pre-period data about 10 decisions are lost and the run
  gets 19 shifts, `not_enough_data`. A 12-1 momentum monthly: g = ⌈272 / 21⌉ + 1 = 14, 17 shifts in 20 years,
  23.3 years needed: unreachable.
- **The scored span** [OURS]: T_d counts the decisions from the first with a finite score to the last; the
  decisions outside it (a model's warm-up, or skips at the end) keep their real predictions and are not shifted
  (`shift_span` counts them). Shifting a warm-up of NaN scores into the middle would break every one-entity
  score path into two pieces (no Amihud-Hurvich t) and move a block of cash into the middle of a strategy.
- A decision the real run skipped replays `Prediction({})`; a skipped source decision gives NaN scores.
- **The p** is the enumeration's (1 + #{s_o at least as extreme}) / (1 + |O|) in the registered tail, with no
  Monte Carlo SE (`mc_se` None); offsets without a t are left out (`null_draws_nan`). The test assumes the joint
  process of scores and returns is stationary (`stationarity_assumed`, always disclosed).
- **Statistic**: `signal_link` needs no rerun, on one entity or many. On one entity each offset recomputes the
  Amihud–Hurvich t (`registered_inference`'s leg) on the shifted score path and the real run's next-period
  returns; on several entities, the rank IC t of the shifted scores (a name whose null score is NaN leaves that
  decision's IC, and the returns' ranks are recomputed on the names left). A strategy-return quantity reruns
  every offset (replay + prepared, as the relabelling's draws), gross and net.

The `auto` choice between the two nulls (relabelling on a median universe of 10 names or more, the
time shift below) belongs to the evaluation; `run_null` runs the kind it is given.

**The runner.** The statistic is the registered HAR t (`NULL_STATISTIC = "t"` [OURS]), not the raw estimate:
null runs have other volatilities and turnovers, and the t is closer to pivotal; each draw stores the estimate
beside it. The observed value is `registered_inference` on the real run's statistic series.

- A strategy-return quantity (`excess_return`, `alpha`, `active_return`) reruns construction and accounting per
  draw: the null predictions replay through the real run's `PreparedRun` (`RunOptions(replay=..., prepared=
  real.prepared)`), as an internal run (`ledger=False`, `statistic=False`, `lookahead=False`, no `out_dir`,
  no input services, so a fresh measure cache that never holds the real run's values). The alpha and active
  return draws pair with the real run's benchmark run. Nothing is written and the real result is not changed.
- `signal_link` needs no rerun: the rank IC depends only on the scores and the real run's next-period returns
  (the names entering each decision's IC are selected as `statistic_series` selects them, by name only, so the
  null keeps them). A draw is a relabelling plus one Spearman per decision; the draws are computed in batches of
  `IC_BATCH` (50) on name indices, each draw's value independent of its batch (a test).
- **Every leg compares on gross returns** (`NULL_COMPARED_ON = "gross"`) for a strategy-return quantity: the
  relabelling, the time shift and the random text compute their p (`p`, with `n_used`, `n_nan`, `mc_se`) on the
  HAR t of the real run's gross returns (`observed`) against each draw's gross t (`statistic_gross`); the same on
  net returns is reported beside it (`observed_net`, `p_net`, each draw's `statistic`). The report says which
  (`compared_on`: `gross`, or `signal` for `signal_link`, whose `observed_net` and `p_net` are `None`). A draw
  whose gross t is NaN counts in `n_nan` of the compared p (`null_draws_nan`). Why each leg: the relabelling is
  calibrated on gross (3.5 % `greater`, 6.0 % `less` over 400 worlds, against 9.50 % on net); the time shift moves
  to gross for one rule across the legs, not for a calibration gain (its five-name cost-bearing calibration
  measured net 5.0 % and gross 6.0 %, bound 8 %); the random text's draws trade differently from the real run by
  the same mechanism, so it follows, and its cost-bearing size on gross is unmeasured (its calibration is on the
  rank IC). Costs are judged by the analytic leg on net returns.
- **Gross under the null** (`gross_returns`) is the net attribution return plus that session's trading costs
  over the previous attribution equity [OURS]: the net path's gross return, not a zero-cost rerun, which would
  double the reruns; sizing differs by the costs' path dependence (`null_gross_from_net`). The real and the mean
  null turnovers (one-way, per decision) are reported beside the p. Reassignments change the turnover under the null, and costs lower a net t: a null that
  turns over more than the real run sits below the observed t on net returns, which makes its net p
  anti-conservative for `greater` and conservative for `less`; a null that turns over less flips both.
  `two_sided` tests the uncentred |t|, so its side follows the null's centre (its mean net t): the shift is
  anti-conservative when it moves the null toward 0 (more turnover and a centre above 0, as a long-only sheet
  whose null draws still earn the market, or less turnover and a centre below 0), and an unknown centre counts
  as anti-conservative. A turnover gap within `NET_TURNOVER_RTOL` (1 %) is not disclosed. The report discloses the side that applies to the registered
  direction, with both turnovers: `null_net_anticonservative` (the net p beside it, `p_net`, is not to be
  trusted) or `null_net_conservative` (`p_net` loses power, not size). Either is information on `p_net`: the
  leg's p compares on gross returns, and `combined_null_p` reads it. Measured on the calibration worlds (null 0.552 against real 0.408): 9.50 % for
  `greater` at a nominal 5 %, 2.25 % for `less` and two-sided (zero-drift worlds, null centred below 0).
- A null run whose skipped decisions differ from the real run's (equity depleted on another path) is counted
  per draw (`skipped_differ`) and disclosed (`null_skips_differ`), never refused.
- **Bankrupt draws.** Each rerun is floored on its own path ([bankruptcy](#bankruptcy)) and its statistic cut at
  its own bankruptcy session; the draw records `bankrupt`: `truncated` (it keeps that cut statistic), `no_t` (it
  went bankrupt too early to have a t, fewer than `INFERENCE_MIN_N` observations: the p scores it as the worst
  value in the tested direction, `WORST_VALUE`, `-inf` for `greater`, `+inf` for `less`, 0 for the two-sided |t|,
  on its compared and its net statistic, so it never counts as at least as extreme as the observed value and is
  never dropped; sound because a bankrupt real run is never attainable, so the rule never rests on it) or `continued` (`on_bankrupt: continue`: the booked path, a draw without a t left out as any
  other). The checkpoint line and the report's `draws_detail` (in `result.json` too) keep what the draw computed
  (no t: NaN, written as null); only the p applies the score (`null_score`). A reader recomputing a leg's p from
  `result.json` takes `WORST_VALUE[tail]` for a draw with `bankrupt: no_t`, the compared statistic
  (`statistic_gross` for a strategy-return quantity, `statistic` for `signal_link`) for any other, and leaves out a
  null. All three are counted in `null_draws_bankrupt`.
- `p` is the empirical p (Phipson and Smyth) of the observed compared t (gross for a strategy-return quantity)
  against the draws' compared t, in the registered direction's
  tail (`greater`: positive, `less`: negative, `two_sided`: absolute values), with its Monte Carlo SE; draws
  without a t are left out (`null_draws_nan`), except a draw bankrupt before it has a t (above). An observed statistic without a t runs no draw
  (`not_enough_data`).
- **Workers.** `workers > 1` runs the draws in a `ProcessPoolExecutor`: fork on Linux only, spawn elsewhere
  (`NULL_START_METHOD` [OURS]: macOS defaults to spawn, and fork there is unsafe with threads). The payload
  (sheet, catalog, `PreparedRun`, predictions, benchmark run) goes to each worker once, through its
  initializer (under spawn, one pickle of the `PreparedRun` per worker), and BLAS is limited to one thread per
  worker. Fork from a parent that runs threads (a test runner, BLAS pools) is what Python warns about: a child
  inherits locks held by other threads and could deadlock on them; the workers take no lock the parent's threads
  hold during a draw, and spawn (`NULL_START_METHOD`) is the remedy where that cannot be assumed. Draws are seeded
  by their index and returned in order: the report does not depend on `workers` (a
  test). The library default is 1.
- **Status.** With `out_dir`, the time shift writes the status phase `time_shift` (`running`, done/total) as
  offsets finish and writes back the earlier status at the end, as the random-text leg does; an offset that
  raises writes `failed`. Its checkpoint head carries the model code version, and a torn last line is healed.
- **Checkpoint.** `checkpoint` (a file) keeps a head (`quant-lab/backtest-null-checkpoint/v1`, distinct from the study
  runner's `quant-lab/null-checkpoint/v1`: sheet hash, data
  fingerprint, model code version, the real predictions' hash (`search.replay_hash`), kind, statistic, the
  observed value, for the relabelling its map, the null's own revision `NULL_REVISION` [OURS: bumped on any
  change to what a draw computes] and numpy's version, whose generator draws the permutations) and one
  `quant-lab/null-draw/v1` line per finished draw; a rerun on the same head reuses its draws. For every kind, an
  unreadable or other head, bytes that are not UTF-8, a draw line without every field, a label that is not its
  draw's (`relabel:<b>`, `offset:<o>`, `random-text:<b>`), an unreadable line before the last, and one draw
  written twice with other values are `[bad_checkpoint]`, and the file is left as it is. Only once the whole
  file is checked is a write cut by a kill healed: a torn last line (no newline), or an unreadable last line, is
  cut off and its draw reruns.
- **Tiny universes.** With n names scored at a decision (the median over the decisions with a scored name, so
  skipped and warm-up decisions do not shrink it) there are n! maps of that
  set ((n − 1)! circular orders). `null_p_floor(n, draws)` = 1/K + 1/(1 + draws) [OURS] approximates the smallest
  p reachable: 1/(1 + draws) is the Monte Carlo floor, and 1/K is the chance that a draw repeats the most extreme
  map, so on small sets the draws tie in clusters. `null_p_floor_above_level` is disclosed when it is not below
  `NULL_LEVEL` (0.05): three names or fewer (four under `circular`; four names at 199 draws give 0.0467), or
  fewer than 20 draws. It is an approximation, not a bound: the scored set changes across decisions, which adds
  distinct null values.

**The random-text leg** (the specification's random-text null) tests whether the text carries the signal: the predictions are recomputed
with the text replaced by noise, as the study runner's random-text null does (`random_text_lookups`). It applies when the
model reads text (`ModelInfo.inputs` include `documents` or `vectors`, `needs_random_text`) and
`evaluation.nulls.random_text` is not `off`; otherwise `run_null(kind="random_text")` returns `status="not_run"`
with `random_text_not_applicable` (or `random_text_off`). Its draw count is `random_text_draws`, else `draws`
(the caller passes it).

- **Draw b's inputs** (`random_text_inputs(sheet, catalog, b)`): `random_text_lookups(sheet.seed, b, dim=...,
  vocabulary=...)`, the random unit vectors of the model's vector source's dimension (`None` without one) and
  random tokens drawn from the unigram pool of the model's text sources (`text_source`, `vector_source`, at the
  top of the model's parameters or in `measure_params`) at `period.as_of` (`stats.unigram_pool`,
  factored out of the study runner unchanged). Text lengths are kept; the content is noise. The sources
  are found from those parameter names only (the model's validated parameters; `ModelInfo` names no source): a
  model that reads text and names neither is refused (`[random_text_no_source]`), a `vector_source` that is not
  a vector source is `[bad_model_params]`, and text sources that hold no token give `[random_text_empty_pool]`
  at the first random token a measure asks for.
- **A void leg is refused.** After each draw the run's scores are compared with the real run's; a draw equal at
  every decision (a model that reads the view directly, not through the input services) stops the leg with
  `status="refused"`, p NaN and the disclosure `null_identity`. The refused report holds no draw and names
  none (`draws_detail` empty, `n_used` 0, no turnover): with workers, which identical draw finishes first is
  chance, so the report, and `result.json`, do not depend on `workers` [OURS]. A leg that passes the check
  discloses `random_text_draws_differ`.
- **One variant per draw, a fresh cache.** The inputs carry the variant `random-text:<b>` and no cache, so each
  draw's run makes a fresh `MeasureCache` and every key it stores names its variant: a draw never reads a real
  value, and a real run never reads a draw's (a test shares one cache between a real run and two draws, poisons
  the real values and checks the keys differ and no poisoned value reaches a draw).
- **Booking reused.** A draw is `run_backtest(options=RunOptions(inputs=..., prepared=real.prepared,
  lookahead=False, ledger=False, statistic=False))`: an internal run that books through the real run's
  `PreparedRun` (equal to a fresh booking, a test). The statistic is the registered t, as for the relabelling;
  a strategy-return quantity also gets the gross t and the turnover. The relabelling's identity refusals do not
  apply (one entity is tested).
- **Background job.** One draw costs about one text run, so `out_dir` (the run directory) keeps a checkpoint
  at `nulls/random_text.jsonl` (the `quant-lab/backtest-null-checkpoint/v1` head, then one `quant-lab/null-draw/v1`
  line per draw: draw, label, statistic, estimate, gross t, turnover, skips, `same_as_real`, seconds) and
  writes the status phase `random_text` (`running`, done/total) as draws finish. The head carries the model's
  code version (`model_code_version`), so a checkpoint written by other model code is `[bad_checkpoint]`, as is an
  unreadable head; a torn last line (a write cut by a kill) is cut off before the next line is appended. A
  resume reruns only the missing draws. When the leg ends (done or refused), the status found before it is
  written back (`completed`/`done` when there was none) [OURS: the simpler of the two, the caller owns the run's
  phases]; a draw that raises writes `failed` with the error (paths scrubbed), then the error is raised.
- **Two legs** [OURS]: a text sheet has two null legs (relabelling or shift, and random text); the null leg
  of the decision rule is the larger of the two p values, so both must pass (`combined_null_p`; a leg
  `not_run` is left out, a leg refused or without data gives NaN; each leg's p is its compared one, on gross
  returns for a strategy-return quantity, and a net-bias disclosure bears on `p_net` only).

Cost (`tests/perf/test_text_speed.py`, 100 entities, 10 years of monthly documents, 470 weekly decisions,
measured 2026-12-22 on a loaded 4-core machine): a draw takes 93-95 s against 99 s for the real text run (the
measures dominate; the reused booking saves little), so 200 draws are about 80 minutes at 4 workers and the leg
runs as a background job.

Calibration (`tests/calibration/test_random_text_size.py`, opt-in, no reduced copy since a draw is a full text
run): 150 uninformative text worlds (10 names, monthly documents drawn from one Zipf vocabulary with a permanent
per-name length, factor returns with heterogeneous betas, weekly decisions over 2 years, the rank IC), 99 draws
each (the attainable size is 4 %). Measured 2026-12-22 (seed 20261223): 4.7 % rejected at 5 %, every world
tested, mean p 0.50, under the bound 7.5 % (4 % plus 2 Monte Carlo SE); the test also requires a rate of at least
1 %, at least 90 % of the worlds tested and a mean p in [0.4, 0.6]. The world draws its text the way the null
does (i.i.d. words from one vocabulary), so the real run is exchangeable with the draws: the calibration
validates the leg's machinery, not its robustness to a per-name persistent vocabulary, which the relabelling leg
covers through the max rule (both legs must pass).

**Performance design.** The specification's budget is 200 draws under 10 minutes on cached predictions. A
draw never refits the model: the relabelling and the time shift transform the real run's predictions and
replay them, and a strategy-return quantity rebooks them through the real run's `PreparedRun` (the cost is
booking the marks, not predicting). `signal_link` needs no rerun at all: its statistic depends only on the
scores and the real run's booked returns, so a draw is a relabelling (or a shift) and one Spearman (or one
Amihud–Hurvich fit) per decision. Draws are independent and seeded by their index, so they run in a process
pool whose result does not depend on the worker count. The time shift, which reruns every offset for a
strategy-return quantity, only runs by default on universes under 10 names, where a rerun is cheap; the
random-text leg recomputes predictions, costs about one text run a draw, and runs as a background job with a
per-draw checkpoint. The measured costs follow.

**Budget** (spec: 200 draws under 10 minutes on cached predictions). On the perf world (20 years, 500 entities,
weekly, quantile 5; `tests/perf/test_null_speed.py`), measured on a 4-core Linux machine: an excess-return draw
takes 3.9 s serially; 200 draws took 227 s at 4 fork workers (1.14 s a draw), within the budget. The budget is
stated at 4 workers: a 2-core machine may miss it. 200 signal-link draws took 8.9 s at 1 worker (no rerun; 52 s
before the draws were batched).

The time shift reruns every offset for a strategy-return quantity. On a 5-entity copy of the perf world (20 years
daily, weekly momentum, excess return; `test_time_shift_small_universe_budget`, bound 600 s at 4 workers [OURS],
the spec's budget applied to the enumerated count), momentum with lookback 126 (measured with g = 30 before the
extra decision period, 933 offsets on 992 decisions; with it, g = 31 and 931 offsets). Measured: a serial cost of
about 1 CPU-s an offset (0.98–1.18 s); 860 s at 2 fork workers (0.92 s an offset) on a 4-core Linux machine
shared with other jobs (load about 6). Extrapolated, about 250–300 s at 4 idle workers. **The 4-worker budget is
unverified**: the test skips its assertion below 4 workers (`budget stated at 4 workers`), and the relabelling
budget test does the same. A one-entity `signal_link` offset is one
Amihud–Hurvich fit (about 0.5 ms): 260 offsets take about 0.13 s.

**Calibration** (`tests/calibration/test_backtest_null_size.py`, 199 draws, size over all worlds with "not
enough data" counted as no rejection). The worlds (`tests/null_world.py`) carry no effect but the structure a
wrong null mistakes for one: a common factor, heterogeneous betas and persistent means, scores with a permanent
per-entity component (AR 0.95 noise around it), a members universe with 10 % churn a year and 80 % coverage.
With 199 draws, p < 0.05 means at most 8 draws at least as extreme, so an exact null rejects 9/200 = 4.5 %: the
size band is 4.5 % ± 2 Monte Carlo SE for the number of worlds ([3.19 %, 5.81 %] at 1,000), a correction of a
band centred at 5 %, not a widening. A null that shares part of the real assignment follows the observed
t, so the tests also regress the mean null t on the observed t across worlds: |slope| ≤ max(3 SE, 0.01) (3 SE
for a false alarm near 0.3 %, the floor so that a slope too small to matter does not fail a precise estimate; the
full test also requires SE ≤ 0.01 / 3, so that the floor, not 3 SE, sets the bound, and at least 95 % of the
worlds tested; the smoke checks |slope| ≤ 0.05, about 7 of its measured SEs, which still fails the stateful map's
+0.119 and the circular order's −0.07 on 20 names). Measured (2026-12-22, seed 20261222, 2 processes):

| test | `first_return` (default) | `permutation` (earlier revision) | `circular` | the specification's stateful map | bound |
|---|---|---|---|---|---|
| IC size, 1,000 worlds (30 names, 5 years weekly) | 4.00 % | 4.30 % | 4.60 % | 3.5 % | [3.19 %, 5.81 %] |
| slope of the mean null t on the observed t | −0.0019 (SE 0.0023) | −0.0045 (SE 0.0024) | −0.0466 (SE 0.0023) | +0.119 | ≤ max(3 SE, 0.01) |
| power, coverage 0.99, planted IC about 0.05, 200 worlds | 95.0 % | 94.0 % | 95.5 % | 46 % (an independent estimate) | ≥ 80 % |
| power, coverage 0.8, planted IC about 0.05, 60 worlds | 91.7 % | 95.0 % | 93.3 % | 88.3 % | > 70 % |
| smoke size, 120 worlds (20 names, 3 years); slope | 2.5 %; −0.0000 (SE 0.0074) | 2.5 % | 3.3 % | 1.7 % | [1 %, 11 %] |

The circular order fails the slope: a derangement's mean leans against the observed value (−1/(|S_d| − 1), about
−0.04 with 24 scored names), so it is not the default. The per-date shuffle did not separate from the first map
on these worlds (4.8 %, measured once with the stateful map): the studentised statistic and the small persistent
part (a mean of sd 0.002 a period against a cross-sectional dispersion near 0.03) leave too little to show; the
world is not changed to force it. The negative control is a strict expected failure (an assertion that could
not fail is gone; a pass would mean the worlds now separate the two nulls, and fails the run). So this world cannot detect a loss of
persistence: a null that kept no persistence at all would pass the IC size here too, and the IC size says nothing
on persistence; the persistence tests and the measured shares above are the evidence for it (a fast test pins
them on a coverage-0.8 mask: about 2/3 and 5/6 on an infinite cycle, 0.8 × 5/6 and 0.8 / 0.96, a little more with
short cycles).

**Excess return, 400 worlds** (10 bp, quantile 5 long-short; band [2.42 %, 6.58 %], the recentred 4.5 % ± 2 MC
SE, rather than [2.8 %, 7.2 %] centred at 5 %). The acceptance is now on the compared p, on gross returns
(`test_relabel_size_on_excess_return`: the `greater` tail inside the band, the `less` tail at most its top, a rate
above it a stop, never a widening), with the net rates recorded beside it; the rates below were measured on the
same worlds and draws before the legs compared on gross, and the test is rerun with the full calibration. `first_return`: the registered (`greater`) tail rejects **9.50 %** (MC SE 1.5 %), outside the band; `less` 2.25 %,
two-sided 2.25 %, every world tested; on gross returns 3.50 % (`greater`), 6.00 % (`less`), 4.75 % (two-sided). The
null turns over 0.552 one-way a decision against 0.408 for the real run (mean null net t −1.81 against −1.44
observed): less than the earlier revision, still anti-conservative on net. The earlier `permutation` revision:
the registered (`greater`) tail rejects **14.75 %** (MC SE 1.8 %), far outside the band; the `less` tail 0.5 %,
two-sided 0.5 %, every world tested. On gross returns the same draws reject 3.25 % (`greater`), 6.75 % (`less`)
and 6.25 % (two-sided). The null's reassignments add turnover (0.631 one-way per decision against 0.408 for the
real run; the mean null net t is −2.08 against −1.44 observed), so on net returns the null is anti-conservative,
as the specification expects; hence the legs compare on gross returns, net beside it. Under the null the gross
rates are asymmetric (`permutation`: 6.75 % in the `less` tail, 3.25 % in `greater`; `first_return`: 6.00 % and
3.50 %), which suggests that the gross statistic of the null's own path is not centred where the real run's is.
That is weak evidence: at 400 worlds the Monte Carlo SE of a rate near 5 % is about 1.1 %, so the gaps (3.5 and
2.5 points) are about 2.2 and 1.6 SE of a difference, treating the two tails as independent (`first_return`'s two rates are both
inside the band, `permutation`'s 6.75 % just above it); the `less` tail is watched for that reason.

**Time-shift calibration** (`tests/calibration/test_time_shift_size.py`, 4,000 worlds a case, seed 20261222,
measured 2026-12-22). The one-entity worlds are Stambaugh's (`tests/predictive_world.py`): T returns after T + 1
scores, monthly decisions with lookback and horizon 0; the test sets g = 1 (`shift_gap` now gives 2 with the
extra decision period) and every offset in [1, T] is a draw. The statistic is the Amihud–Hurvich t; both tails come from the same draws. "U" is the rate over all worlds (a world
without an observed t, ρ̂ᶜ ≥ 1, counted as no rejection), "C" over the tested worlds.

| Case (T = 260 unless said) | tested | shift `greater` U / C | shift `less` U / C | conjunction `greater` U / C | conjunction `less` U | bounds |
|---|---|---|---|---|---|---|
| no effect, corr 0, AR(0.99) score | 74.6 % | 4.0 / 5.4 % | 3.6 / 4.9 % | 2.4 / 3.2 % | 2.1 % | shift per tail U ≤ 6.5 %, C ≤ 8 % |
| no effect, corr 0, random-walk score | 54.0 % | 2.6 / 4.8 % | 2.5 / 4.6 % | 1.4 / 2.6 % | 1.4 % | as above |
| Stambaugh (ρ 0.99, corr −0.9) | 73.7 % | 6.1 / 8.3 % | 0.03 / 0.03 % | 4.7 / 6.3 % | 0.0 % | conjunction `greater` U ≤ 6.5 %, C ≤ 8.5 %; `less` U ≤ 6.5 %; shift `greater` C ≤ 13 % |
| Stambaugh, T = 520 | 90.7 % | 6.5 / 7.2 % | 0.2 / 0.3 % | 4.8 / 5.3 % | 0.1 % | as above |

On the Stambaugh fixture the Amihud–Hurvich test alone rejects 6.0 / 8.1 % (`greater`, U / C) at T = 260 and
5.9 / 6.5 % at 520: the shift alone is oversized in the bias direction as much as the analytic test, and the
conjunction of the two brings the rate back under 5 % over all worlds. Power, one entity, AR(0.9) score,
corr −0.9, β planted at 2.8 × √((1 − ρ²)/T): the conjunction rejects 85.1 % at T = 260 and 88.9 % at 520 (shift
alone 88.1 % and 91.0 %; bound > 50 %). The `slow` copy runs the same code on 400 worlds (power 200) with the
bounds moved out by 3 Monte Carlo SE. The five-name cost-bearing calibration (threshold rule, 10 bp, excess
return, every offset rerun; bound: net size over all worlds ≤ 8 %), 200 worlds, all tested, g = 5 (the
extra decision period included): net 5.5 %, gross 6.0 %, `less` tail 6.5 % (measured 2026-12-22; with g = 4,
before the extra period, the same worlds gave 5.0 %, 6.0 % and 5.5 %). The one-entity cases set g = 1 themselves
(`GAP` in the test).

## Evaluation

`evaluate(sheet, catalog, real, *, workers=1, out_dir=None, progress=None)` evaluates a complete run;
`BacktestResult.evaluation` computes it on first access (with `RunOptions.workers`), or during the run when it has
a run directory, and the result reads it. A run cut by `stop_after` or `stop_at` has none (`evaluation_not_run`).
The order is fixed:

1. **Registered inference** (`registered_inference` on the run's statistic series). Without a hypothesis every
   quantity the run can compute is reported, each `greater` against 0: the excess return; alpha and active
   return when `evaluation.benchmark` is declared; the rank IC on several entities.
2. **Search**, on the ledger prefix that ends at the run's own completion entry (`ledger_prefix`; its last hash
   must be the run's `prefix_hash`, else `[ledger_prefix_mismatch]`), so an evaluation computed after later runs
   gives the same counts, trials and correction. The correction is `sidak` for every hypothesis:
   `1 − (1 − p)^N_eff` on the registered one-sided p (the two-sided p for `two_sided`). For `excess_return` and
   `alpha` with `greater` and threshold 0 (`evaluate.dsr_indicated`) the deflated Sharpe ratio of the statistic
   series with N_eff and the trial variance of `effective_trials` (the floor 1/T, SR₀ ≥ 0, `psr` at N_eff = 1;
   fewer than `INFERENCE_MIN_N` observations give `too_few_observations`) is computed beside it, an indication
   only: it assumes independent returns (an AR(1) 0.3 series passes the PSR in about 11 % of draws) and is
   conservative after a search, and it never enters `attainable` or `not_enough_data`
   ([INFERENCE.md](INFERENCE.md#search-and-multiplicity) has the measured rates). A long-biased book whose plain
   leg stands (net exposure beyond `evaluation.net_leg.exposure_threshold` with `against: cash`, or a matched
   book held at cash) is corrected over the family's full variant count instead (`net_leg_sidak_full_n`). Without a hypothesis the correction
   is `none` and each quantity carries its own Sidak p (`search.by_quantity`), all with the one N_eff of the
   run's trials, which compare the stored excess-return series [OURS: the ledger stores one statistic series
   per run]. A run not recorded in a ledger counts as the only trial (`search_not_recorded`). `ledger_check` is
   restricted to the prefix [OURS]: its hash chain and the series file of each completion in it (entries
   written later, a partial line or orphan series files do not change it; `check_ledger` checks the whole
   ledger).
3. **Baselines**: those `evaluation.baselines` declares, in order, then the benchmark when the sheet names one.
   `equal_weight` is the sheet with the `constant` model of value sign(ν) and `{score: {}, long_only: ν > 0, gross:
   |ν|, net: ν}`, ν the net exposure of `evaluation.equal_weight.exposure`: `target_mean` (the default [OURS]:
   the run's mean target net exposure, `evaluate.target_exposure`: the targets' net weights, each weighted by the
   sessions it is held, a decision without a target (holdings kept: too small a universe) carrying the previous
   one, 0 before the first; a constant 2x book reads 2 exactly), `realised_mean` (the run's
   realised net exposure, measured by `evaluation.equal_weight.realised` over the live sessions (booking equity
   above 0) up to the bankruptcy session in either `on_bankrupt` mode: `equity_weighted` (the default [OURS]: the
   sum of net exposure over the sum of booking equity) or `mean_of_ratios` (the mean of the per-session ratios, the
   result's `metrics.net_exposure`; a session after the equity collapses can read 35 for a 2.4x book and pull the
   mean to 2.9)), both clamped to ±`EW_EXPOSURE_MAX` when used (disclosed `exposure_clamped`), `declared` (the constructor's net,
   `declared_exposure`: `portfolio.net`, else the gross for a rule without a short leg, else 0; a leg the rule
   cannot hold leaves its share in cash, so a short-only book declares `-gross / 2`) or a number within ±`EW_EXPOSURE_MAX` (10). A negative ν is a short-only equal-weight book.
   Below `evaluation.equal_weight.cash_below` (0.05 [OURS]: a dollar-neutral book realises a few percent of drift
   between decisions) in absolute value, the baseline is held at cash with no sheet built (`evaluate.cash_metrics`:
   the run's cash return on its sessions, no exposure, no trade; `sheet_hash` null, no registered quantity, `note`
   "held at cash: net exposure <ν> below cash_below <c>"; the interest it earns is booked as an all-cash run
   books it). The threshold is a cliff: a ν just above `cash_below` builds a book, one just below holds cash.
   A built baseline is measured on the strategy's sessions (metrics and registered quantity cut at the strategy's
   bankruptcy session under `on_bankrupt: stop`); one that goes bankrupt itself says so in its `note` and
   `bankrupt` (its date), disclosed `baseline_bankrupt`. At the target mean or the realised ν it is ex-post
   exposure-matched, not an investable benchmark (its `note` says so). `Evaluation.exposure`
   (`evaluate.exposure_of`) holds `target_mean`, `realised` (a diagnostic beside it), `realised_method`,
   `realised_raw`, `declared`, `sd_decision` (the standard deviation of the targets' net weights, holding-time
   weighted as the mean, over the decisions before the bankruptcy close), `source` (`target_mean`, `realised`,
   `declared` or `number`), `equal_weight` (the ν used), `unclamped` and `clamped`; the baseline's `exposure`
   repeats ν. A gap above `evaluation.equal_weight.target_gap` (0.05 [OURS]) between the target mean and the
   realised exposure is disclosed (`exposure_target_realised_gap`): orders left unfilled or decisions skipped make
   the target mean overstate the exposure held;
   `encoder_free` replaces the model's `measure` and `measure_params`. Both keep the booking blocks, so they rerun
   through the real run's `PreparedRun` as internal runs, and the sheet's registered quantity is measured on them.
   `benchmark` is the benchmark run, measured by its own excess return (its alpha and active return on itself are
   zero); the evaluation makes the benchmark run once and passes it to every baseline. `required_baselines(sheet, real=None)` names what a run should report: `equal_weight` for a `rank`,
   `quantile` or `top_k` rule or any rule on a median universe of at least 10 names (before a run, a static
   universe's size; a members universe counts), `encoder_free` when the model's measure is encoder-based,
   `benchmark` when the hypothesis names one; one missing from the sheet is warned (`baseline_missing`).
4. **Nulls**: without `nulls.draws`, none (`nulls_not_run`). Otherwise the main leg (`kind: auto` relabels when
   the run's median universe has at least `RELABEL_MEDIAN_MIN` names, else shifts in time; a forced relabelling
   that is the identity is reported `refused`, not raised), then, for a model that reads text, the random-text
   leg (`not_run` with `random_text_off` when the sheet turns it off: the rule then rests on the main leg). The
   relabelling and the random text take the sheet's draws (`random_text_draws`, else `draws`); the time shift
   enumerates its offsets. In a run directory a leg's checkpoint `nulls/<kind>.jsonl` whose head names another
   sheet, data, model code or null is moved to `nulls/<kind>.stale.jsonl` (an earlier one replaced) and the leg
   starts afresh, disclosed `null_checkpoint_discarded` [OURS]. A head equal but for the observed value (known
   only once the leg starts), or a file the leg refuses otherwise (`[bad_checkpoint]`: unreadable, a malformed
   line), is moved aside the same way and the leg reruns once [OURS: a reused run directory must not fail the
   run]. `run_null(checkpoint=...)` given a file keeps the hard `[bad_checkpoint]`.
5. **The net leg of long-biased books** (`evaluate.net_leg`, `Evaluation.net_leg`, a `NetLeg`). A book whose net
   exposure ν sits more than `evaluation.net_leg.exposure_threshold` (0.2) from its quantity's reference exposure
   (`REFERENCE_EXPOSURE`: 0 for `excess_return`, 1 for `active_return`) earns the market on that gap, so its plain
   analytic leg measures a beta. ν is the mean target net exposure (`evaluation.net_leg.match: target_mean`, the
   default [OURS]; `realised` reads `evaluation.equal_weight.realised` and leaves the market's drift between
   decisions in the judged series: not for timing books), never `evaluation.equal_weight.exposure`: the display
   setting does not move the test (with both at their defaults the displayed baseline's run is the matched book,
   reused). A book whose target exposure varies (a timing book) leaves (ν_s − ν̄)·m_s in the judged series, m the
   market: the net leg then tests its timing. Beyond the threshold the decision's analytic leg is the judged series ([INFERENCE.md](INFERENCE.md),
   `judged_series`): against `equal_weight` (the default) the equal-weight book of the universe at ν, for the
   active return the benchmark scaled to ν, against `alpha` the registered alpha; `against: cash` keeps the plain
   leg, disclosed `net_leg_against_cash`, as does a matched book that would be held at cash
   (`net_leg_matched_at_cash`). The judged p is corrected by Šidák over the family's distinct variants
   (`search.trials.n`, `net_leg_sidak_full_n`): N_eff is measured on the raw series, which share the market. The
   decision then reads `analytic_leg: "net_leg"`, `correction: "sidak"` and `analytic_p_corrected` from the net
   leg, `dsr` null (the DSR indication is the plain leg's), and the registered quantity's minimum detectable effect is on the
   judged inference at the Šidák level over those variants, a return per session over the matched book (none, with
   reason `net_leg_identical_to_baseline`, for a book identical to it); `registered`, the search block (its
   `corrected_p` is the plain leg's, `corrected_p_leg: "registered"`) and the ledger series are unchanged. A
   reference (the matched book, the benchmark) that goes bankrupt, in either `on_bankrupt` mode, ends the judged
   series strictly before its bankruptcy session; one that goes first degrades the decision
   (`net_leg_reference_bankrupt` in `degraded_reasons`, not attainable). A judged series with
   too few observations is `too_few_observations`. The threshold is the required margin over the matched book.
   `net_leg_exposure_matched` names the exposure, the gap and the reference. Within the threshold (a
   market-neutral book), `against: cash` (`plain` for the active return), `judged` none, `analytic_leg:
   "registered"`; `alpha` and `signal_link` are `not_applicable`. The matched book is an internal run through the
   real run's `PreparedRun` (the displayed baseline's when held at the same exposure). The result carries the
   `exposure` and `net_leg` blocks, and the plain box's confidence line reads "judged against an equal-weight book at
   <ν>x exposure: t <t>, Šidák p <p> over <n> trials" (or the scaled benchmark, or the alpha) when the net leg
   judges ([the result](#the-result-and-the-run-directory)).
6. **Comparisons side by side** (`evaluate.comparisons`, `Evaluation.comparisons`, in the order of
   `evaluate.COMPARISONS`): `cash` (the net excess return), `equal_weight` (the return over the net leg's matched
   equal-weight book at its exposure; the `cash` figures with a `note` when that book is held at cash),
   `benchmark` (the active return) and `alpha` (Dimson), each with `estimate`, `t`, `p_one_sided`, `n`, `method`,
   `direction`, `threshold`, `reason`, `note` and `exposure`. They are uncorrected indications against 0 in the
   hypothesis' direction (`greater` without one or for `two_sided` [OURS]); the registered quantity's threshold and
   corrected p stay in `decision`. Without a benchmark the last two carry `reason: "no_benchmark"`. With one, a
   Dimson beta (`risk.beta_dimson`) below `evaluate.BENCHMARK_LOW_BETA` (0.2) in absolute value is disclosed
   `benchmark_explains_little`: alpha and the active return then say little more than the excess return. A beta at
   or above it while the plain leg judges an excess return against cash is disclosed `excess_return_carries_beta`:
   the market's return is part of what is judged, and a book whose scores line up with beta passes both tests on
   it (the relabelling keeps each name's exposure); the alpha comparison removes it.
7. **Costs** (`evaluate.run_costs`, `Evaluation.costs`, from the booked costs: no rerun; the formulas in
   `quant_lab.backtest.costs`). On the rows the statistics read (up to the bankruptcy row under `stop`), per
   session `g` the gross excess return (`nulls.gross_returns` minus the cash return), `k` the booked trading costs
   and `v` the traded value (the sum of `|trade.value|`), both over the previous attribution equity
   (`costs.session_cost_terms`; a row without equity to scale by is dropped, a row with a NaN in any of the three
   leaves all three). `break_even_bp = 1e4 mean(g) / mean(v)` is the flat one-way cost, in bp of the traded value,
   that takes the mean gross excess to 0 (`None` without trading; it comes from the traded value, so it is there
   with no cost declared); `break_even_multiple = mean(g) / mean(k)` the multiple of the declared costs that does it
   (`None` without declared or booked costs); `net_at` holds, for each multiple of `costs.COST_MULTIPLES` (2 and 5),
   the series `g − m k` with its `mean`, `annual` (× 252), EWC `t` and one-sided `p_one_sided` (`greater`: does the
   book still beat cash), `None` when no class declares a non-zero `cost_bp` (`declared_bp` lists those that do). A
   non-positive gross mean sets `loses_before_costs` and the break-even is reported as computed (at or below 0);
   `text` (`costs.costs_text`) says "the strategy does not beat cash before costs: no cost level breaks even", else "break-even
   cost <x> bp of the traded value; at twice the declared costs the mean excess is <y> a year, at five times <z>".
   The scaling is first order (the sizing does not follow the scaled costs) and borrow and financing, cash legs,
   are not scaled: disclosed `costs_scaled_first_order`.

**The null run-time estimate** (opt-in: `evaluate(..., null_estimate=True)`, `RunOptions.null_estimate`, `backtest
run --null-estimate`; off by default and in every fixture). For a sheet without `nulls.draws`,
`evaluate.null_run_estimate` times one draw of the main null (`nulls.time_one_draw`: draw 0, or the first offset of
the time shift, through the leg's own path, serial, nothing written) and, for a model that reads text, one
random-text draw, and holds `Evaluation.null_estimate`: `kind`, `status` (`timed`, or the leg's `refused`, `not_run`
or `not_enough_data` with its `reason`, and no seconds), `seconds_per_draw`, `draws` (`validate.PROPOSED_NULL_DRAWS`,
200, or the offsets the time shift would use, `nulls.shift_offsets_used`), `workers` (the evaluation's, at most the
draws) and `seconds = seconds_per_draw × draws / workers`; `random_text` the same for that leg (its draws
`random_text_draws`, else 200) or `None`. A rerun-free leg (`signal_link`) times its cheap draw the same way. The
estimate costs one draw, about one replay of the run (a random-text draw about a text run). It is wall-clock: it stays
in memory and in the command line's summary, never in `Evaluation.to_dict()`, `result.json`, a golden or anything
hashed.

An evaluation that raises, during `run_backtest(out_dir=...)`, fails the run after the search ledger recorded
it: the ledger holds a complete run (its completion entry and series, so later corrections count it) and the
run directory holds a `failed` status and no result [OURS: the run was made and looked at; the ledger records
looks, not results].

**Minimum detectable effect** (`mde`, per quantity): at power `MDE_POWER` (0.80) and the corrected level. The t
form is `δ·SE` with δ solved on the noncentral t for an exact power of 0.80 (`stats.mde_t`), α* =
`sidak_level(0.05, N_eff)` (the family's variants under the net leg or a long-biased book's plain leg), halved for
`two_sided`, in the quantity's units beyond its threshold. Each entry carries `value`, `units`, `level`, `power`,
`se` (in the quantity's units), `nu`, `method` (`t`), `sided` and `reason` (why there is no value), and
`annualised` (a return per session times 252, `annualised_units` "return a year"); a rank correlation or a slope
is not a return: `annualised` is null with `annualised_reason` "not a return" [OURS]. A DSR-indicated hypothesis
adds `dsr_form`, the DSR's Sharpe form, an indication [OURS]: `SR₀ + (z_{0.95} + z_{0.80})·SE(SR₀)`
(`stats.mde_sharpe`) as `sharpe`, converted to a mean by the series' standard deviation (`value`, with
`annualised`), `sharpe_annualised` (times √252), `level` 0.05, `power`, `se_sharpe` (the Sharpe's standard error
at SR₀), `method` `dsr` and `reason`. A result written before the Šidák route has the Sharpe form at the top
level (`method: dsr`) and `correction: dsr`; it still loads.

**Decision** (`decision`): `rule` ("corrected analytic p < 0.05 and null p < 0.05"), `correction`,
`analytic_p_corrected`, `dsr` (the DSR-indicated hypotheses' indication; null otherwise), `null_p` (`combined_null_p`: the larger p of the legs run), `null_legs` (kind,
status, p, usable draws), `attainable`, `not_enough_data`, `degraded_reasons`, `bankrupt`, `ruin`,
`disclosures`, `analytic_leg` (`net_leg` when the net leg judges the analytic leg: `correction` `sidak`, `dsr` null,
`analytic_p_corrected` the net leg's; else `registered`), `verdict: null` and `reason`
("exploratory: no confirmatory gate yet"). `not_enough_data` names `rho_c_ge_1` (the Amihud–Hurvich ρ̂ᶜ at or above 1),
`independent_shifts_below_min` (the time shift's ⌊T_d/g⌋ or its offsets below its `min_independent`, carried in
the leg's `details`), `finite_shifts_below_min` (enough offsets, fewer than `min_independent` with a finite t,
`shift_too_few_finite`), `too_few_observations` (fewer
than `INFERENCE_MIN_N` observations, whatever the registered reason, or a null whose observed t is missing),
`zero_variance` (a null whose observed t is missing because the registered series does not vary, the
registered reason `zero_variance`), `null_draws_below_20` (a leg that ran with fewer than 20 usable draws:
1/(1 + 19) = 0.05 is not below 0.05; a time shift whose `min_independent` is lowered under 20 lands here), `null_p_floor_above_level` (a relabelling whose smallest attainable p,
`nulls.null_p_floor`, is not below the level: it cannot reject), `seed_twin_draws_missing` and `null_draws_too_few_to_pass`
(the null legs would pass on a relabelling that stands on fewer than 200 draws: [the search ledger](#the-search-ledger)). `attainable` is false when a null leg did not
run, was refused or lacks data, `not_enough_data` is not empty, there is no hypothesis, the null p is NaN, or
the corrected analytic leg is missing (no finite Šidák-corrected p; the DSR never makes it missing) [OURS: a rule
without its null leg or its corrected leg is not attainable either]. `disclosures` holds `nulls_not_run`,
`random_text_off`, `null_refused`, `analytic_leg_unavailable` (the corrected analytic leg is missing; the evaluation's disclosure of that code
names why: the registered inference's reason), `no_hypothesis`; `random_text_off`,
`analytic_leg_unavailable`, `no_hypothesis` and `baseline_missing` also join the result's disclosures. The
module's constants are reached with `importlib.import_module("quant_lab.backtest.evaluate")` (the package's
`evaluate` is the function). `degraded_reasons` is the `not_enough_data` list followed by `bankrupt` when the
run's attribution equity reached zero ([bankruptcy](#bankruptcy), in either `on_bankrupt` mode), then
`net_leg_reference_bankrupt` when the net leg's reference went bankrupt first, then `net_leg_exposure_clamped`
when the matched equal-weight book would sit beyond ±10 (the net leg cannot judge: `analytic_leg` `net_leg`, no
corrected p), then `not_recorded` for a run recorded in no search ledger (`RunOptions(ledger=False)`, `--ledger
off`: nothing counts the variants tried, so its correction over one trial is unchecked [OURS]): each is its own reason, never a `not_enough_data` one, and `attainable` is false when
`degraded_reasons` is not empty. The command line prints `[degraded_data]` for the `not_enough_data` reasons,
`[bankrupt]`, `[reference_bankrupt]` (the reference's date), `[exposure_clamped]` (the book's exposure) and
`[not_recorded]` on their own lines, in that order. `bankrupt` is `{session, mode,
raw_final_attribution}` or `None`; `ruin` is `{session, drawdown, level}` or `None` (`evaluation.ruin_level`: a
flag, not a degraded reason). `Evaluation.degraded` is true when `degraded_reasons` is not empty.

## The dry run

`dry_run_sheet(sheet, catalog, out_dir, *, sheet_path)` rehearses a sheet before any confirmatory run. It makes
the real run into `out_dir/run/` (its own look-ahead test off: the dry run's replaces it), runs five legs and
writes `out_dir/dryrun.json` (`quant-lab/backtest-dryrun/v1`, no path). `out_dir/status.json` follows the phases
`dryrun_run` (the real run's decisions), `dryrun_lookahead` (the reruns), `dryrun_nulls` (the draws of the null
step running), `dryrun_journal` and `done`; a dry run that raises writes `failed` and leaves no `dryrun.json`.

- **The real run is recorded.** It is a look at the real result, so it enters the search ledger like any
  top-level run, its start entry marked `kind_of_run: "dryrun"` (`RunOptions.kind_of_run`): with the same sheet
  hash it adds a run, not a variant. Its result discloses `lookahead_in_dryrun` (its look-ahead test is the dry
  run's). The whole dry run holds one BLAS thread (`engine.one_blas_thread`, `threadpool_limits(limits=1, user_api="blas")`; OpenMP is left alone), as the
  reruns compared with it exactly do, so a prediction cannot differ in the last bit. A `sheet_path` holding another sheet is refused before the run
  (`[bad_option]`). `dryrun.json`'s `ledger` gives the real run's `recorded`, `run_id` and `kind_of_run`. Every
  other run of the dry run is internal (no ledger entry, no statistic, no look-ahead test, nothing written).
- **`lookahead`.** `lookahead_test` with `lookahead_cuts` (20, or the sheet's `evaluation.lookahead_cuts` when
  larger) stratified cuts plus the extra ones (`extra_cuts`): every refit decision (a fit after decision 0) and
  every decision whose universe hash differs from the previous one's. Beyond `DRYRUN_EXTRA_CUTS_MAX` (10), every
  refit is kept first (stratified among them when they alone exceed 10) and the remaining places are stratified
  among the universe changes, with `stratified_cuts` on `default_rng([seed, DRYRUN_STREAM, 0])`; the leg records how many there were (`extra_available`), which were
  tested (`extra`, `extra_tested`), the refits and the universe changes. It fails on `failed`, `vacuous` or
  `not_run`. The cuts run in the null runner's process pool (`workers`); the report does not depend on it.
- **`journal`.** `check_journal(out_dir/run, sheet_path=sheet_path, with_data=True)`: one cause per failing
  check, or the refusal's code (`sheet_mismatch`, `data_mismatch`, ...).
- **`null_fast_path`.** For `fast_path_draws` (3) draws of the main null (relabelling draws 0, 1, 2, or offsets
  spread evenly over `[g, T_d - g]`; any offset from 1 when there are too few), the replay through the real
  run's `PreparedRun` must equal the replay without it: equal equity frames, journal lines equal but for
  `replayed` and the hashes. Every null draw and baseline books through that shortcut. A `signal_link` null
  reruns nothing (the rank IC of null scores on the real returns); its own shortcut is guarded by the null's
  fast-equals-slow test, not by this leg.
- **`random_text_effect`** (a model that reads text; `not_applicable` otherwise), phase 1's `null_location`
  criterion. `random_text_draws` (20) random-text draws and the main null (`null_draws`, the sheet's `draws`,
  else 200; the time shift's offsets) are compared on one statistic, `compared`: the rank IC t (`ic_t`) on a run
  whose median universe per decision holds at least `IC_MIN_NAMES` (3) names and that ranks them (`rank`, `quantile`, `top_k`) or registers `signal_link`, since no cost
  enters it and relabelling adds turnover random text does not; else the gross t (`gross_t`) for a
  strategy-return quantity; else the registered t (`t`, the one-entity slope). Suspect when
  `|mean_RT - mean_null| > z_location * sqrt(sd_RT^2 / R_RT + sd_null^2 / R_null)` (`location_check`,
  `z_location` 3.29, two-sided 0.001; finite draws, sample sd; with both spreads zero, when the means differ):
  the pipeline earns an effect without the text, through another channel (prices, a read of the documents
  outside the input services). The leg runs whatever the sheet's `random_text` setting, and reuses the real
  run's evaluation legs when they computed the compared statistic (the main null with as many draws, the random
  text with at least as many). It fails on `location`, `untestable` (fewer finite draws on a side than `min_finite_draws`, 20 by default; a gate
  reads `legs.random_text_effect.rt.n` and `null.n`),
  `null_identity` (a random-text draw equal to the real predictions: the text is not read through the input
  services) and `no_comparison` (a leg refused or without enough data).
- **`null_inputs`**, information only (`status: info`, `criterion: false`). The pipeline, its main null
  included, runs on the main null's first draw taken as the real predictions, and its null p is recorded. It
  never enters the verdict: that observed statistic is itself a null draw, exchangeable with the null it is
  compared to, so it passes about 5 % of the time whatever the pipeline (phase 1's `passes_rule`). An error in
  this leg is recorded (`null_status: error`) and never stops the dry run.
- **Verdict.** `suspect` when any of the first four legs fails, else `clean` (`dry_run_verdict`: `pass` or `fail`,
  `not_applicable` on `random_text_effect` only, causes on a failure only; anything else is `[bad_dryrun]`); `failing`
  holds one line per cause, `"<leg>: <code> (<detail>)"`, in leg order. `dryrun.json` holds `sheet_hash`,
  `data_fingerprint`, `criteria` (`lookahead_cuts`, `fast_path_draws`, `random_text_draws`, `null_draws`,
  `z_location`, `min_finite_draws`; the values used), `legs`, `verdict`, `failing`, `seed`, `created_at`, `timings`
  and `ledger`. A dry run that raises leaves no `dryrun.json`. `DEFAULT_CRITERIA` holds the
  defaults; fewer cuts or draws, or a larger `z_location`, weaken a dry run.
- **Cost.** About a minute a cut on 20 years x 500 entities x weekly decisions, so the 30 cuts at most take
  about half an hour serially; plus the null draws (the fast path's 6 reruns, the main null when it reruns, the
  null-inputs leg's null) and one text run per random-text draw.

## The result and the run directory

The evaluation blocks of `result.json` (absent, `None`, for a run cut before its evaluation): `hypothesis`,
`registered`, `risk`, `search` (`counts`, `trials` with `merged_identical` and `min_common`, `correction`,
`corrected_p`, `corrected_p_leg`, `dsr`, `ledger_check`, `by_quantity`), `baselines`, `nulls` (each leg:
`kind`, `status`, `compared_on`, `observed`, `p` on the compared statistic, `observed_net`, `p_net`, ...), `mde`
(with `annualised`), `decision` (`analytic_leg`, `degraded_reasons`, `bankrupt`, `ruin`, ...), `exposure`
(`target_mean`, `realised`, ...), `net_leg`, `comparisons` (`cash`, `equal_weight`, `benchmark`, `alpha`) and
`costs` (`break_even_bp`, `break_even_multiple`, `net_at` with each entry's `direction`, `loses_before_costs`,
...). `nulls.*.p` is the p of the compared statistic (gross returns for a strategy-return quantity) under the
same schema id: `compared_on` says which. The null run-time estimate is never written. Every result also carries
`conclusion` ([The conclusion](#the-conclusion)), computed from the result body as written (a cut run's reads
`cannot_answer`, `evaluation_not_run`); results written before it have none.

The plain box (`plain`): `question`, `gain_text` and `conclusion_text` (the answers of the conclusion, first),
`answer`, `lookahead`, `n_variants` (the ledger's and the family's counts,
"(the sheet id: no family declared)" when the family is the default, the identical series merged), `mde_text`
(with its annualised figure), `confidence` (the leg that judged: the corrected analytic p or the net leg's
"judged against an equal-weight book at <x>x exposure: t <t>, Šidák p <p> over <n> trials", or "judged against the
benchmark scaled to <x>x exposure", or "judged by its alpha on <benchmark>"; "the net leg cannot judge: the book's
exposure <x>x is beyond ±10" for a matched book beyond its bound; the null p; "bankrupt on <date>"),
`costs_text` (`costs.costs_text`), `null_text` (the plain words of each null leg that ran, `nulls.NULL_PLAIN_TEXT`,
its p and "compared on gross returns (before costs); net p <p>", and the threshold sentence when the threshold is
not 0) and `what_it_does_not_show`.

Every run of this version is **exploratory**: `BacktestResult.result` is a `StrategyResult`
(`quant-lab/backtest-result/v1`) that reports each quantity with its inference and no verdict; its plain box
answers "indication, not a test". It is built on first access (a look-ahead rerun never pays for it), from the
run's fields and the positions booked at each close, and it builds the journal whose last hash it binds.

- **Metrics** (`performance_metrics`) are computed on the attribution curve, whose return at session `s` is
  `attribution_pnl[s] / E_attr(s - 1)` with `E_attr` before the first session the initial equity, and NaN when
  `E_attr(s - 1)` is exactly zero [OURS: the division is undefined; a return off a negative equity keeps the
  formula, an open question]. The excess
  return is the attribution return minus the cash return; without a cash rate it is the raw return, and the
  result discloses `excess_is_raw`. CAGR `(E_T/E_0)^(P/T) - 1` with `P` = 252 (`metrics.PERIODS_PER_YEAR`, on every calendar: a `24/7`
  calendar has 365 sessions a year, so its annual figures read 252 of them as a year); volatility `sd sqrt(P)`; Sharpe
  naive `mean(x)/sd(x) sqrt(P)` and Lo `mean(x)/sqrt(ewc_lrv(x - mean, ewc_nu(T))) sqrt(P)`; Sortino against 0;
  max drawdown from a running peak that starts at `E_0`; Calmar; hit rate; one-way turnover per decision and
  annualised (half the journal's `sum |target - held|`); mean gross and net exposure over the booking equity;
  costs, financing and borrow paid and interest earned over the initial equity (the cash legs of the run's
  intervals, from decision 0). A quantity that is undefined is `None`: a ratio of a flat curve (a standard
  deviation at or below `ZERO_SD_TOL`), a dispersion of one session, CAGR and Calmar once the attribution equity
  has reached zero or below (disclosed `equity_not_positive`). Under `on_bankrupt: stop` the metrics read the
  sessions up to and including the bankruptcy session `b` (`inference.metrics_cut`): `sessions` is `b + 1`,
  `max_drawdown` -1, `cagr` and `calmar` `None`, the volatility and the Sharpe ratios on the returns up to `b`
  (its -1 included), the turnover on the decisions strictly before `b`'s close (a decision at that close trades
  after the fall) and the cash legs on their intervals (decision `i` to `i + 1`), up to the one holding `b`'s
  close (at the schedule's grain: a weekly schedule's last interval may book a few sessions after `b`). The
  result's inference and card split read the same sessions; the curve gaps read the attribution as booked
  ([bankruptcy](#bankruptcy)). The baselines' metrics are cut the same way.
- **Inference** is the EWC t of the mean excess return per session (`hac_mean`: mean, t, p, estimator, nu, n)
  and both Sharpe ratios, an indication only.
- **Card split.** The same inference on the sessions on or before a cutoff and on those after it. The cutoff is
  the model card's `training_cutoff`; for a model without one whose params name a
  `measure_params.vector_source` (`measure_score` on an encoder), the encoder's effective cutoff (its training
  cutoff, else its release date). A side without a session has `n = 0`, no numbers and a note, and the result
  discloses `card_split_one_sided`; without a cutoff `card_split` is `None` and the result discloses
  `no_card_cutoff`. Built-in rule models state no cutoff.
- **Curves.** The final booking and attribution equity and their gap (final and largest absolute), and the
  **first-release gap** [OURS diagnostic]: the attribution equity minus the equity of the same positions earning
  the latest total returns (`MarketReader(root view).returns`) and the cash return. The positions are keyed by
  mark session: an entity's value at the mark of session s, after the fills priced at s (a correction of that
  mark or a delisting at s updates it), held until its next booking; the cash is the cash each close accrued on.
  So closes known after their close instant (a lag in the price `known_at`) do not shift the positions.
  A delisted holding's exit value, corrected while it is delisted, stands at its mark. It is near zero when
  nothing was revised; late first prints (never booked), costs, borrow, delistings, late entries and the
  financing spread show in it (a correction is attributed to the session it corrects, so it shows only through
  a re-priced fill's cost difference) (the spread is the part of the `financing` leg above the cash rate: the whole
  leg only without a rate). `equity.parquet` carries the curve (`first_release`).
- **Diagnostics.** The run's counters, the measure cache's hits and misses, the age of the newest price the model
  read at each decision (min, median, max hours), the exits from the tradable universe, `corrections_booked`
  (corrections of an entity's current mark that the tracker applied, held or not; a correction of an older
  session is `older_corrections` and books nothing) and `delistings` (positions closed at the delisting return:
  an entity with a non-zero position when its prices went stale; a stale entity not held is not counted).
- **Warnings.** `all_decisions_skipped` when every decision was skipped; `most_orders_cancelled` when more than
  `CANCELLED_WARN_SHARE` of the orders placed were cancelled unfilled.
- **Evaluation blocks** (see [Evaluation](#evaluation)): `hypothesis` (the sheet's, or `None`), `registered`,
  `risk` (beta, Dimson beta, correlation to the benchmark and `n`, when the sheet names a benchmark), `search`
  (`counts`, `trials`, `correction`, `corrected_p`, `dsr`, `first_entry_at`, `ledger_check.ok`, `by_quantity`; no
  ledger path), `baselines`, `nulls` (`main`, `random_text`: the null reports without their timings and worker
  count, so the file does not depend on `workers` or on a resumed checkpoint), `mde` and
  `decision`. The evaluation's disclosures and warnings join the result's. A cut run has `None` blocks.
- **Plain box.** The question, the answer "indication, not a test", the look-ahead box, `n_variants` ("N variants
  tried since <first entry>; M in family F (N_eff x)"), `mde_text` ("with this data an effect below X (units) on
  <quantity> could not have been detected"), `confidence` ("Šidák-corrected analytic p X (N_eff Y)", then for a
  DSR-indicated hypothesis "DSR Z: an indication only (it assumes independent returns and is conservative after
  a search)", and the null p, as numbers with their names, 4 significant digits, each a field of the result), and what the run does not
  show (a verdict; costs when none were declared; look-ahead when the test did not run; the variants tried when
  the run is not in a ledger; a null test without draws, or whose main leg was refused or lacked data; the text
  when the random-text leg is off; a required baseline missing; baselines when none are declared; benchmark
  risk without a benchmark).

`RunOptions(out_dir=DIR)` writes `RUN_FILES` into `DIR`: `journal.jsonl` first, then `equity.parquet`,
`sheet.yaml` (the sheet as hashed, with label and description; source configs are left out so no host path is
written, and `load_sheet` reads it back to the same sheet hash) and `result.json` last; `status.json`
(`quant-lab/backtest-status/v1`) follows the phases `decisions` (one step per decision), `lookahead` (one step per rerun: three per tested
decision, `lookahead.RERUNS_PER_CUT`), then the evaluation's `baselines` (one step per baseline), `nulls` (one
step per relabelling draw; the time shift writes `time_shift`, one step per offset, then gives `nulls` back) and
`random_text` (one step per random-text draw, for a model that reads text), `writing` (one step per file) and
`done`, with the state `running`, then `completed`, or `failed` with the exception
(absolute paths replaced by `<path>`) before the run raises. The status holds progress only (state, phase, done,
total, error, updated at), never P&L. It is written atomically: a temporary file in the directory, then
`os.replace`, so a crash while writing leaves the previous status and no temporary file. No file names a host or
an absolute path.

**Cost.** On 20 years x 500 entities x weekly momentum (992 decisions), the run takes about 50 s; with `out_dir`
it takes 77-102 s over two measurements: the journal build 16-20 s, its check without data 10 s, the
first-release curve 0.5 s, the rest of the result 2.5 s and the journal write 6.6-8.5 s (197 MB). The journal
format is unchanged.

### The report

`quant-lab backtest report RUN_DIR` (`quant_lab.report.render_backtest_report`, `write_backtest_report`) writes a
readable report of one completed run, in Markdown and as one self-contained HTML page (inline CSS and SVG, no
script, no external asset, every string from the run HTML-escaped; in the Markdown, stored text is kept to one line
and a `<` that could open a tag is escaped), from the run directory alone. It prints the
fields the run wrote and adds no statistic; it gives no verdict and compares no value with the rule's level.

- **What it reads.** `status.json` through `jobs.require_completed` (`[run_not_completed]`, `[bad_status]`; a
  directory without a status is read), `result.json` (`[bad_result]` unless `quant-lab/backtest-result/v1`),
  `equity.parquet` (bound by `curves.equity_sha256`: a mismatch, a missing file or a non-numeric column drops
  the curves, not the report; a result without the hash draws them and says so, `equity_binding`),
  `journal.jsonl` (streamed for the trades' sessions and costs; bound by `journal.last_hash` and
  `journal.lines`, each line's `prev_hash` the previous line's `hash`, and, for a run that did not go bankrupt,
  its summed trade costs equal to `metrics.costs` times the initial equity within `COSTS_RTOL` [OURS]: any
  mismatch, a cut line, a cost that is not a finite number or a missing file drops the gross curve only. The chain
  is followed, not recomputed: `backtest journal check` recomputes it) and `sheet.yaml` (the initial equity's second
  source). Every result field is read defensively: a field missing, `None` or of another type prints `n/a` or "not
  reported by this run", and its section's code joins `missing`.
- **Curves.** On the equity rows: **net**, the attribution curve; **gross**, the net path with each session's
  trading costs added back, `g_s = attribution_return_s + cost_s / E_attr(s-1)` with `E_attr(-1)` the initial
  equity (`nulls.gross_returns`, the series the null legs and the costs block compare on), compounded: not a
  zero-cost rerun. A trade whose session has no equity row joins the last row (counted under the chart). Under
  `on_bankrupt: stop` the gross return is 0 after the bankruptcy row, so with costs on that session the gross line
  stays just above zero; under `continue` it ends at the bankruptcy row (returns off a negative equity do not
  compound). **Cash**, the initial equity grown by `cash_return`. The initial equity is the first row's
  `attribution / (1 + attribution_return)` (exact; only when `1 + attribution_return` is above `ROW0_MIN_GROWTH`
  [OURS]), else `sheet.yaml`'s `cash.initial_equity`, else no curves
  (`INITIAL_EQUITY_SOURCES` [OURS]); a non-finite return carries a curve flat (`CARRY_NONFINITE` [OURS], counted).
  The benchmark and the matched equal-weight book have no curve in the run directory: they appear in the side by
  side tables only.
- **Sections**, in order: the header (a status line under the title, from stored fields: "Status: cannot answer:
  …" for a look-ahead test that failed, a journal that fails its check, a bankruptcy or the degraded reasons, else
  "Status: exploratory, no verdict; …" with the look-ahead test and the journal check as stored; then sheet, run
  id, the `result.json` sha256, period); **the answer** (the
  conclusion's gain line and conclusion sentence, then `why` and the `next` actions; for a result written before
  results carried a `conclusion`, the block computed from the stored fields by `conclusion_of`, as `backtest show`
  computes it but with the default useful gain (the report reads no `sheet.yaml`) and `computed_later`, and said so; a `conclusion` stored but not a block, or a result
  the conclusion cannot read, joins `missing` as `conclusion`; a corrected p restated by Šidák from an earlier
  route is said, `numbers.corrected_p_restated_from`); the run's own plain box (`gain_text` and
  `conclusion_text` first, then its other lines under "Older technical lines, kept for the audit");
  the decision in plain words (the rule verbatim; the corrected analytic p with its route: Šidák over N_eff (1 for a
  run in no ledger), over the family's variants for the net leg or a long-biased book's plain leg, with the whole
  ledger's count when the result has `search.ledger_wide`, the DSR beside it as an indication; 1 − DSR or PSR for
  a result written before the Šidák route; the null p,
  the largest of the legs; each null leg's p with what it is compared on and its net p; `attainable`; the
  degraded reasons and the decision's disclosures in words, an unknown code printed as itself; the verdict or its
  absence; a reminder that the p values are as stored at the run, with the command that reads them against the
  ledger now, `quant-lab backtest show RUN_DIR`, and `--ledger PATH` when the run discloses `ledger_not_default`);
  the curves with their finals and a table at
  each year's last session; the side by side tables (`comparisons`, then the metrics of the strategy and of each
  baseline); costs (`costs` and the cash legs); exposure and the net leg (one sentence from the stored fields:
  judges, cannot judge, does not judge); bankruptcy and ruin; disclosures and warnings verbatim; run facts (with the run's search-ledger identity,
  `ledger`, when the result has it).
- **Numbers** have 4 significant digits (`SIG_DIGITS` [OURS]); fractions of capital and annual returns are
  percentages with 2 decimals (`PCT_DECIMALS` [OURS]).
- **Files.** `backtest-report-<run id's first 12 characters>.md` and `.html` (`backtest_report_name`, letters,
  digits, `-` and `_` only;
  `RUN_ID_CHARS` [OURS]), into the run directory or `--out DIR`, each written atomically. They are not `RUN_FILES`:
  a rerun into the directory neither binds nor removes them, and the earlier report stays under its own run id.

## The conclusion

Every result answers questions in sentences the engine writes, so every client (the command line, the report,
an MCP tool, a language model reading the result) shows the same words. The block is `conclusion` in `result.json`
(`backtest.conclusion.conclude`, a function of stored fields only); `plain.gain_text` and `plain.conclusion_text`
carry its sentences.

**Does it make money? Does it beat …?** (`conclusion.gain.questions`) Two facts about the past, of equal weight and no
test: a book can lose money and beat its benchmark, or the reverse, and neither answer hides the other. Each entry is
`{id, question, answer, text}`, in the order to say them:

- `money`: the compounded return a year after costs. `answer` is its side of zero: `yes`, `no`, or `even` at the
  precision shown.
- `beats`: that return less the reference's, both as shown, so that a reader can check the figure: "Yes: by 0.9 % a year
  (SPY lost 3.0 % a year)", the reference always by its name ("holding it at that average position" for the same
  instrument, followed by what simply holding it with all of the money made, `gain.holding_compounded`: the `equal_weight`
  baseline shown beside, null when the result has none at an exposure of 1 or it went bankrupt). The question names the reference in plain words: cash, the benchmark by its name, "the same
  instrument held all the time at the same average position" (`matched_book`; "the same instruments held in equal parts
  …" for several; "sold short" for a book that is short on average). For an `active_return` or `alpha` hypothesis it is the benchmark the person named, held in full
  (`gain.benchmark_compounded`), also when the test judges the net leg; the answer then names the other comparison and its figure. Without a compounded figure on both sides it says
  which average day does better. `answer` is about beating, whatever the hypothesis says; for `less` a sentence adds
  whether the hypothesis holds. Against a benchmark, when the average position (`exposure.target_mean`) is more than 10
  points from 100 % (`conclusion.EXPOSURE_APART`), it says so: "On average it held 200 % of the money: part of the difference
  is how much it held, not what it chose".
- `link`: alone for a `signal_link` hypothesis, which is no return.

The benchmark question comes first for an `active_return` or `alpha` hypothesis, the money first otherwise. Against cash that
earned nothing the two are one, and `money` stands alone. A bankrupt book, a cut run and a run without a hypothesis have
`money` alone. `answer` is null when there is nothing to say yes or no to. `gain.text` is all of it in one paragraph.
A result written by 0.1.0 keeps its one gain line. The short answer and the report answer the two questions from the
figures it stored, and say that they did (`rebuilt`, with the old line); the conclusion shown with
them then says "this lead over …" where the older one said "this gain"; when a figure is missing they show the old line. A
sentence adds "its trading costs, x % a year, put it behind" only when adding them back to the compounded return shown puts
it ahead of the reference shown (`costs.mean_cost`: trading costs, without borrowing or financing).

The other fields of `conclusion.gain` keep their meaning: `net_annual` (the arithmetic mean net return,
a year), `compounded` (`metrics.cagr`), `gross_annual` (on the basis of `net_annual`: the net return with the
booked costs added back, `net_annual + costs.mean_cost × 252`; None without both), `gross_excess_annual` (the gross
return over cash, `costs.mean_gross × 252`), `reference` (`cash`, `benchmark`, `alpha`, `matched_book`,
`scaled_benchmark`, or `not_a_return` for a rank correlation) and `vs_reference_annual` (the judged estimate, a
year). Sentences speak in two units only: performance as a compounded return a year (`compounded`, `metrics.cagr`, and
`vs_reference_compounded`, `(1 + compounded) / (1 + reference_compounded) − 1`, when the reference's compounded
return is known), and every tested figure as an annual Sharpe ratio (`numbers.observed_sharpe`, `bar_sharpe`,
`bar_distance_sharpe`, `noise_sharpe`, `detectable_sharpe`, `sharpe_to_settle`: a mean a year over `se × √n × √252`,
the noise the tests use). The sentences call it the **tested Sharpe ratio**: it is the judged series' (against its
reference, the matched book when the net leg judges) with the long-run (EWC) standard error, so it differs from
the plain Sharpe ratio of `metrics` (`sharpe_naive`) when returns follow each other or the reference is not cash;
`why` says so. A net leg that could not judge (`net_leg_exposure_clamped`) names the registered reference, cash
for an excess return. Arithmetic means stay in `numbers` and `gain` for the audit and never reach a sentence.
`gains` follows the compounded comparison when there is one, on the difference of the two figures shown, as "does it
beat" does, so the two never differ by a rounding; else the mean. When the compounded comparison and the mean disagree (large swings),
the gain line says so. `gains` compares with the reference the test judges, and is `yes` when it moves the way the hypothesis says (`less`: below its reference), `no`, `even` (a tie at
the precision shown) or `not_a_return`; a bankrupt book reads `no` whatever the hypothesis' direction. A
two-sided hypothesis with a non-zero threshold gets no years-needed figure: the effect to catch has no single
frame there [OURS].

**Can we conclude?** (`conclusion.status`, with `case`) One of `significant`, `cannot_conclude`, `no_useful_gain`,
`cannot_answer` (`CONCLUSION_STATUSES`), labelled `exploratory` for every run of this version (`decision.verdict`
stays null: it is the confirmatory verdict). Precedence, first match wins:

0. a look-ahead test that failed (`lookahead_test.status` `failed`: `lookahead_failed`) or a journal that fails its
   own check (`journal.check.ok` false: `journal_check_failed`): `cannot_answer`, ahead of every other answer
   (`conclusion.INTEGRITY_REASONS`; rule 4 of the daily review of 2026-12-24); the gain line opens with why its
   figures are not a gain, each verdict word replaced by "As booked:", and `gain.gains` and each `answer` are null (`gain.read_ahead`,
   `gain.journal_broken`); a block stored before this rule that ignores such a gate is recomputed by
   `conclusion_of` (`computed_later`);
1. no evaluation (a cut run: `evaluation_not_run`), no hypothesis (`no_hypothesis`), a degraded run (its
   `degraded_reasons`, except those of the shuffle test, `NULL_REASONS`, which block only step 6), no corrected p
   (`analytic_leg_unavailable`), a judged series that does not vary (`nothing_to_judge`): `cannot_answer`, each
   reason with a sentence, the sheet field to change and its fix (`conclusion.reasons`,
   `backtest.conclusion.REASONS`);
2. the best plausible case below the useful gain (`evaluation.useful_gain`, a return a year, default 1 %):
   `no_useful_gain`; case `significant_small` when the rule would pass (a real but small gain, "unlikely to be
   luck"). The best plausible case is the bound of the effect at the corrected level in the registered direction
   (`numbers.best_annual`); a rank correlation never gets this answer;
3. the corrected p at or above 5 %: `cannot_conclude`, case `noise` (the shuffle test cannot rescue it, so none is
   asked for);
4. the shuffle test not run, refused or degraded: `cannot_answer` (`nulls_not_run`, `null_refused`, or its
   `NULL_REASONS`; case `null_draws_too_few_to_pass` when it would pass on too few draws and nothing else is wrong);
5. its p at or above 5 %: `cannot_conclude`, case `shuffle` (the gain clears the noise bar, shuffled books gain as
   much);
6. a decision the evaluation found not attainable: `cannot_answer` (`not_attainable`); else `significant`.

A claim of a gain (`significant`, and the `cannot_answer` sentence that says the main test passes) says what it
owes the market, from the stored `risk.beta_dimson` and `comparisons.alpha`: "When the benchmark
moves by 1 %, it tends to move by x %: with that part taken out, what is left of the lead could be luck (p y)", or is still
unlikely to be luck (the alpha's p, uncorrected; for a two-sided hypothesis the two-sided p on the side of the judged
estimate, so an alpha of the other sign does not carry the gain); "How much of it is the market's was not measured: the
test names no benchmark" without a benchmark
(`numbers.beta`, `alpha_p`, `market_unmeasured`); nothing for an `alpha` hypothesis or a link. `significant` also
offers "look at the benchmark comparison" in `next`, unless no benchmark is declared. A result stored on another route than Šidák (the DSR's,
before ruling 16 of 2026-12-23) and read later is restated by Šidák on its stored one-sided p and count, so its
status, bar and bound read one route (`numbers.corrected_p_restated_from`: `{correction, stored_p}`).

"Can we conclude?" names what it judges (`gain.judged`): "this gain over cash" (or "loss against cash") when the money
says the same, else "this lead over …" or "this shortfall against …" with the reference of the test, and "result" when it
rounds to zero. It never calls a gain what the lines above call a loss (`gain.thing` keeps the older single word); bars, bounds and thresholds are printed with their sign, in the frame of the gain
line (against the reference); `less` and `two_sided` hypotheses state the plausible range, not a mirrored best case. With a non-zero threshold, the detectable gain and the gain to settle are distances beyond it.

**Two thresholds, two names.** After a run, a sentence compares the observed gain with the **bar it had to clear**
(`numbers.bar_annual`: the critical value at the corrected level times the standard error of the mean, beyond the
threshold). For planning, the **true gain the test would usually catch** is the minimum detectable effect at 80 %
power (`numbers.detectable_annual`, the same figure as `mde`; `detectable_sharpe` as an annual Sharpe ratio;
`detectable_over_noise` its multiple of the noise). The noise is the standard error of the mean, a year
(`numbers.noise_annual`). The count is the one the analytic leg used: N_eff on the Šidák route, the family's
variants for the net leg and a long-biased book's plain leg (`numbers.count`, `count_kind`, `tries`).

**What would settle it.** `numbers.years_needed`: the years at this noise for `max(observed, useful gain)` to be
caught most of the time, `years × (detectable / gain)²` (distances beyond the threshold), only when it exceeds the
years a sentence shows and the observed gain did not clear the bar; the sentence names the true Sharpe ratio to
catch (`numbers.sharpe_to_settle`, signed as the hypothesis reads; "the useful gain" when it is the useful gain,
`settle_from_useful`); beyond `YEARS_NEEDED_CAP` (100) it says these data cannot settle it
(`years_needed_over_cap`). When the main test passed and only the shuffle test is missing, or passes on too few draws, the `cannot_answer`
sentence ("Cannot answer yet") says the main test passes and gives `numbers.null_draws_proposed` draws to set. A bankrupt book's gain
line reads "Does it make money? No: the book went bankrupt on …" whatever its mean before the fall. Every action that changes the
sheet, the period included, has `new_try: true`; more shuffle draws alone do not. A run whose useful gain changed after earlier runs of its family
says so at the end of `conclusion.text` (`numbers.useful_gain_changed`).

**Calibration.** On search families with a known truth, a lucky best of 20 variants is `significant` at about
the nominal 5 % and a true gain at the useful gain is told `no_useful_gain` in about 2 % of families: see
[INFERENCE.md](INFERENCE.md#search-and-multiplicity) (The conclusion, measured).

`conclusion.why` is the plain explanation of the status; `conclusion.next` lists the actions a client may offer
(`{action, field, new_try, why, plain}`). `plain` is the step in one sentence to read out, without a field name; `field` is
where the sheet changes. `new_try` is what the search ledger counts: true when another value of `field` makes another
variant (`sheet.counts_as_try`), so more shuffle draws are not a new try and another kind of shuffle test is. A step that
runs nothing says nothing of tries. `numbers.shuffle` (`{kind, years_needed, names}`) is what the steps about the shuffle test
read: a period too short for it is offered a longer one, and the scores are given to other instruments only when there are
enough of them for a small p.
After `cannot_conclude`, accepting comes first and no step proposes another version. A longer period is offered with the
years it takes (`numbers.years_needed`), and not when that is over the cap or when the period already takes every price
(`numbers.longest_period`: `brief.complete` set both of its ends; null for a sheet that does not say).
`conclusion.computed_later` marks a block built for a result that had none.

**What a new result stores for it.** `numbers.useful_gain` is the effective useful gain: `evaluation.useful_gain`
raised to the hypothesis threshold × 252 when it lies on the hypothesis' side of zero (`greater` above, `less`
below, either for `two_sided`; not for a non-inferiority margin on the other side) (`sheet.effective_useful_gain`
[OURS]; `numbers.useful_gain_source` reads `threshold` then), so no
useful gain is never claimed inside the threshold; `explain` states the same value and says when the threshold
raised it. `numbers.volatility_annual` is the standard deviation (ddof 1) of the judged series a session × √252: the
registered series (the Dimson residuals for `alpha`), or the net leg's judged series when it judged (none for
`signal_link`); `gain.net_annual` the arithmetic mean of the attribution return over the sessions the metrics read,
× 252; `gain.reference_compounded` the reference's compounded return a year over the same sessions, compounded as
`metrics.cagr` is: the cash return for the excess return, the benchmark run for the active return, and when the net
leg judged the matched book or the benchmark held at the net leg's exposure over cash; none for `alpha` (registered
or the net leg's: its reference is the benchmark at the book's own beta, which does not compound as a run, so the
gain line says "above" or "below" and `gains` follows the tested alpha), and none when the reference misses a
session the strategy has; a tie at the precision shown reads `gains: even` (`Evaluation.gain_inputs`, held beside the evaluation, not in its `to_dict()`). A run whose family's earlier
start entries recorded another useful gain discloses `useful_gain_changed` (the earlier values; its count, how
many; a start written before the field ran at the default 0.01 and counts as such), also among `read_result`'s
notices. Sentences round to
`SENTENCE_PCT_DECIMALS` (1) for a return a year and `SENTENCE_SHARPE_DECIMALS` (2) for a Sharpe ratio; `numbers`
keeps full precision.

## Reading a result later

A result's evaluation stays frozen on its ledger prefix. `read_result(run_dir, *, ledger=None)` (`quant-lab
backtest show`) reads it against the ledger as it stands (`ReadResult`): `result`, `since`
(`search.since_run`, `SinceRun`), `notices`, `conclusion`, `conclusion_now` and `plain`. It reads `status.json` and
`result.json` (a directory not `completed` is `[run_not_completed]`): the run's ledger run id and prefix hash
(`result.ledger`), its registered p, the net leg's p and the leg that judged from the result; its sheet hash,
variant hash and family from its start entry in the ledger. `sheet.yaml` is read only for the useful gain of a
result written before results concluded (below), never for the counts. `since`:

- `status`: `current` (the run's completion is the ledger's last entry), `runs_after` (entries recorded after it:
  runs started since, `ledger_runs_after`, or runs started before it and completed since, `completed_after`),
  `run_not_in_ledger` (the ledger holds no entry of the run and its first entry is not the one the result recorded:
  another or an empty ledger), `ledger_changed` (a broken chain, an unreadable line, a completion that is not the
  recorded one, or the ledger the run was recorded in lost its entries), `not_recorded` (the run was recorded in no
  ledger) or `not_checked` (`--ledger off`);
- `runs_after`, `variants_after` (new variant keys) in the run's family, `ledger_runs_after`,
  `ledger_variants_after` in the whole ledger;
- `counts` (`n_eff`, or `variants` when the net leg judged or a long-biased book's plain leg stood:
  `net_leg_sidak_full_n`), `n_eff_then` and `n_eff_now` (on the prefix, and on every entry now with the run's
  variant represented by its own completion: `effective_trials(..., through="ledger")`), `corrected_p_then`,
  `corrected_p_now` (Šidák on the same p, today's route) and `ledger_wide_n_eff_now`,
  `ledger_wide_corrected_p_now` (every family); `corrected_p_recorded` and `correction_recorded`, what the result
  said;
- `renamed`: the run's variant hash recorded under another family (`{family, variants}`, exact; `family` `None`
  for a `family: "*"` run, read "the whole ledger"); `unhashed_starts` the start entries without a variant hash,
  which the check cannot see.

**The conclusion at the run and today.** `conclusion` is the result's block (`conclusion.conclusion_of`): the
stored one, or, for a result written before it, the block computed from its stored fields (`computed_later: true`)
with the useful gain of its own `sheet.yaml` (`sheet.effective_useful_gain`, `useful_gain_source: sheet`) when that
file loads and hashes to the result's sheet hash (today's or an earlier revision's), else the default 0.01 raised to
the stored threshold a year (`useful_gain_source: default`); the judged series' volatility, the arithmetic mean net
return and the reference's compounded return were not stored then and stay `None` (no volatility needed, the gain
line without the comparison with the reference's compounded return). `conclusion_now` restates that block on
today's count (`computed_later: true`): `conclude` with the count now (`since.n_eff_now`, the whole ledger's when
the variant is also in another family) and its Šidák p, and the tries now (the count itself on a variants leg, else
the tries at the run plus the new variants since); its useful gain, volatility and returns are the block's. It is
`None` when no ledger gives a count now (`--ledger off`, a run recorded in no ledger, a changed ledger) or the count
or p now is not a finite number. Today's count can move the status ("cannot conclude" after 31 tries where 1 try was
significant), never the stored block.

`plain` starts with the conclusion at the run and today, in words: "At the run: significant after 1 try; today:
cannot conclude after 31 tries.", "Cannot conclude after 4 tries, at the run and today." when neither the status nor
the tries moved, "At the run: cannot answer; today: not known (no ledger read)." without a count now. Then "Šidák p
on today's count X (on the count then Y; at the run: recorded Z by <route>)" ("Šidák p of the registered
quantity ... (at the run: no corrected p recorded (no hypothesis))" without a hypothesis; "Šidák p X, unchanged
since the run (...)" when nothing moved; "Šidák p on the whole ledger's count ..." when the variant is also in
another family; "Šidák p not available (<status>)" without one), then "older technical line, kept for the
audit:" and the result's confidence line. Notices: `runs_recorded_after`, `variant_in_other_family`, `starts_without_variant_hash`,
`ledger_unreadable`, `ledger_entries_removed` (series files of the ledger that no entry accounts for: entries
recorded after the run were removed, a cut tail the prefix hash cannot see; the status is then `ledger_changed`;
only files whose run has no start entry count, so a completion whose append failed, which `check_ledger` still
reports as an orphan, does not),
`then_differs_from_recorded` (the count or the p recomputed on the prefix with today's route is
not what the result recorded, as for a result of the DSR route) and `run_matched_by_content`: a result written
before results carried `ledger` is matched to the earliest completed run whose start entry records its sheet hash
and data fingerprint, whose completion records its registered estimate and count, and whose prefix reproduces the
counts the result records (ledger runs, family runs, first entry) [OURS]; without a match it reads
`ledger_changed` when a start of that sheet and data is there or the ledger's first entry is the result's, else
`run_not_in_ledger`. `backtest show` prints `run_id`, `sheet`, `plain`, `conclusion`, `conclusion_now`,
`decision`, `since` and `notices` as JSON;
exit 0, 1 on an error, a missing directory or result (named), or a directory not `completed`. Its `notices` also
carry the run's own search disclosures, prefixed "at the run:" (`ledger_not_default`, `family_small_ledger_large`,
`variant_in_other_family`, `seed_twin_in_other_family`, `test_variants`, `seed_variants`, `useful_gain_changed`;
`SEARCH_NOTICE_CODES`), and
`renamed` also reads an identical stored series in another family (`by: series`; `by: variant` for the variant
fields but the sheet id, `rename_hash`). When nothing moved, `plain` says "unchanged since the run"; the whole
ledger's p is added whenever it differs from the family's.

## The search ledger

Every top-level run is counted, so a correction knows how many variants were tried (`quant_lab.backtest.search`,
schema `quant-lab/ledger/v1`).

**Where.** `RunOptions.ledger` names the ledger directory; unset, `resolve_ledger` takes `QUANT_LAB_LEDGER`, then
`~/.quant-lab/ledger/`. It is created on the first write (`search.ledger_route`: `option`, `environment` or
`home`, in `BacktestResult.ledger["route"]`). A run recorded in another directory than the home ledger discloses
`ledger_not_default` with its route (`RunOptions.ledger` / `--ledger`, or `QUANT_LAB_LEDGER`), its first entry's
date and its size (runs and variants): the home counts do not include it (it replaces `private_ledger`). `RunOptions(ledger=False)` records nothing
and the run discloses `not_recorded`; the look-ahead reruns pass it, and so must every internal rerun (nulls,
baselines, the benchmark run), since they read no new real result. The tests point `QUANT_LAB_LEDGER` at a
fresh directory per test (`tests/conftest.py`; module- and session-scoped fixtures use one per session), so no
test writes to the home directory and no test's runs change another's counts.

**What.** The directory holds `entries.jsonl`, `series/<run_id>.parquet`, `nulls/<run_id>.json` and `ledger.lock`.

**Seed twins share one shuffle test** (rule 9 of the daily review of 2026-12-24). A recorded run writes the draws
of its seeded null legs (relabelling, random text; `evaluate.POOLED_NULL_KINDS`) to `nulls/<run_id>.json`
(`search.write_null_draws`, schema `quant-lab/ledger-null-draws/v1`: per leg the seed, the draw count, the tail,
what it compares on, the observed values and each draw's compared and net statistic, with whether it went bankrupt
without a t). Its seed twins are found on its whole prefix, whatever their family or sheet id
(`search.seed_twin_runs`): earlier completed, uncut runs whose start records its settings without the seed and
whose series file is its own. The run takes its leg's p over its own draws and theirs, one series per seed (the same
seed draws the same draws, below): one Phipson–Smyth p, its own observed value against every draw (`details.pooled`:
`seed_twins`, `draws`, `own_draws`, `missing`, `needed`, `p_own`, `p_net_own`; disclosure `null_pooled_over_seed_twins`;
the leg's `draws` and `n_used` count every pooled draw), so another seed is a larger shuffle test, never a second
chance at it. A twin whose draws are not stored or not usable (recorded before them, a file removed or damaged),
or whose series file is missing while its start records the run's `seedless_hash`, makes the pooled p
unavailable: the degraded reason `seed_twin_draws_missing`, a shuffle-test reason that blocks only `significant`.
The evaluation reads the twins' files when it runs: a lazily evaluated run read before its earlier twins were
evaluated gets the reason too (evaluate the earlier seeds first). The time shift enumerates offsets no seed moves:
it is not pooled. Twins of one seed (equal `inference_hash`: same settings, same seed) are one group, pooled
once from its longest usable series of draws, and missing when one of its runs is known to have asked for more; a
dry run is a twin like a run;
a twin drawn at another `evaluation.nulls.draws` is pooled with its own count. The draw files are not chained: a missing one withholds the pooled p, but an edited one can
change it (the ledger's tamper evidence covers its entries and series files, not these) [OURS: open].

**A seed's shuffle test stands on its longest series of draws** (decision of 2026-12-28). A seed's draws are numbered:
the same sheet run again with another `evaluation.nulls.draws` reads more or fewer of the same draws, and is no new
try. Its p would otherwise stand on a number chosen after a first look: with 8 % of the draws beating the run, the
test passes 4 times in 100 at 200 draws and 33 times at the best number between 20 and 200. So each seeded leg takes
its p (gross and net) over the longest series the ledger holds for its seed and settings (`search.same_seed_runs`:
earlier completed, uncut runs, any family or sheet id), its own or an earlier run's, always against its own observed
value; that series counts once in the pool over seeds. More draws extend the test, fewer cannot go back.

**A pass counts from 200 draws** (decision of 2026-12-29, `evaluate.NULL_PASS_DRAWS_MIN`). Raising the draws one by one and
stopping at the first pass is a second look too: with 8 % of the draws beating the run, it passes 33 times in 100
between 20 and 200 draws, and 4 times at 200. So a relabelling can pass only when its p stands on at least 200 draws, the
seed's longest series and the other seeds' pooled with it included (draws without a usable statistic count: the number
chosen is what was drawn). Below, a p under 5 % is the degraded reason `null_draws_too_few_to_pass`, a shuffle-test reason
that blocks only `significant`: "cannot answer yet", with "run the shuffle test with 200 draws", which is no new try. A p at
or above 5 % reads as before, "cannot conclude"; more draws may still change it. The number is a constant, not a sheet
field. What is left [OURS: open]: draws raised beyond 200 and stopped at the first pass, 6 times in 100 instead of 4 in the
same case. The time shift enumerates its offsets instead: another `max_offsets` is a new try (below). The random-text leg
keeps its own number of draws, with no such minimum. A result already written keeps its answer.

- When an earlier run bears on the test, the result says it: `details.same_seed` (`runs`, the earlier runs, without those
  that ran no shuffle test; `asked`, this run's draws; `draws`, those used; `from_run`, whose, null for its own; `missing`
  and `needed`, the draws a run needs to repair it; `changed`; `older`; `p_asked` and `p_net_asked`, over this run's draws alone) and the
  disclosure `null_longest_series_of_seed`. `draws_detail` and the ledger's file keep the draws this run made.
- An earlier run's stored draws are used only when the draws both runs have are the same (within
  `evaluate.DRAWS_MATCH_RTOL`). When they differ (other data, another version, an edited file) the two are never mixed, the
  disclosure says so, and this run's own draws stand if they are at least as many as the earlier run asked for. So
  refreshed data with the same number of draws passes with nothing to do, and a change of the data, however small, does not make
  fewer draws a first look.
- An earlier run that asked for more draws than the leg can stand on, and whose draws are missing, damaged, cut, emptied or
  different, gives `seed_twin_draws_missing`, never a p over the fewer draws left. The way out is always the
  same: run this test again with at least the number of draws the reason names.
- Every recorded run writes its draw file at its start, with the draws it asks for (`asked`, 0 without a shuffle test), then its
  draws: a run without a shuffle test, or one stopped during it, is told from a file removed since. The entries of the
  ledger do not change. When a file is gone or damaged and neither it nor the entry's sheet hash (the same sheet, or the same
  without a shuffle test) gives the number, the run counts as `evaluate.UNKNOWN_DRAWS_NEEDED` draws, 200.
- quant-lab 0.1.0 and 0.1.1 wrote no file for a run without a shuffle test. An earlier run without a file whose entry does not
  show a later release (`search.LAST_VERSION_WITHOUT_COUNT`) blocks nothing: the disclosure says that it left no count.
- What the rule cannot see, when a draw file is removed or edited by hand [OURS: open, as above]:
  - a removed file is not noticed for a run of 0.1.0 or 0.1.1, nor, whatever the version, for a plugin's model or a checkout: an
    entry names quant-lab's release only for a model quant-lab ships, installed as a package. The result only says that the run
    left no count;
  - a removed file of a run with more than 200 draws is read as 200: a rerun at 200 can pass, and its disclosure says that the
    test may stand on fewer draws than an earlier run;
  - a draw file of 0.1.0 or 0.1.1 carries no asked number: cutting its draws is enough, and nothing finds it. In a later file
    the asked number has to be changed with them; nothing finds that either.
- `--ledger off` keeps no draws and reads none (and such a run cannot answer: `not_recorded`).

**`time_shift.max_offsets` counts as a try** (decision of 2026-12-29). quant-lab 0.1.0 and 0.1.1 left it out of the variant
hash, and of the inference, seedless and rename hashes made from the same fields. Their entries are read as written and count the
same. A sheet that sets `max_offsets` and that one of them recorded keeps those hashes in that ledger
(`search.keyed_sheet`: the same sheet hash, with or without a shuffle test), so running it again after an upgrade is no new
try; another value is one. What the rule cannot see: those entries do not tell a sheet that set it from one that did not, so
going back to the default in such a ledger is not counted.

- A `start` entry is written before the run's first booking window: run id, sheet id, sheet hash and
  variant hash, the declared `family` (`None` when undeclared), the
  hypothesis (quantity, benchmark, direction, threshold), the currency, the data fingerprint, the model code
  version, `kind_of_run` (`run`, or `dryrun` for the dry run's real run), and how the run was driven:
  `replay_sha256` (the hash of the replayed predictions, each by its journal hash, or null), `stop_after` or
  `stop_at` (a cut run), `prepared` and the sheet's `useful_gain` (absent from entries written before it;
  `search.useful_gain_changed(prefix, start)` lists the other values the family's earlier starts recorded, a start
  without the field counting as the default 0.01).
- At the end, a `complete` entry: the series file (exactly `series/<run_id>.parquet`) and its sha256, and the
  statistic's count `n`, `frequency`, `quantity`, non-annualised Sharpe, skewness, non-excess kurtosis and mean
  (`estimate`). The series file holds `date`, `attribution_return` (at the session closes, as session statistics are dated) and `statistic`, NaN where the
  other has none; `date` is an ISO date, or an aware instant in UTC ISO form, so two decisions on one day are
  two keys (a naive instant other than midnight is `[ledger_bad_series]`). The file and its directory are
  synced before the entry is written. The statistic is the run's registered statistic series
  (`res.statistic`, see [the registered statistic](#the-registered-statistic)); a run without one (cut by
  `stop_after` or `stop_at`, or run with `statistic=False`) stores its per-session excess return at the session
  closes, under quantity `excess_return`. Internal reruns (look-ahead, benchmark) pass `ledger=False` and
  `statistic=False`: they record nothing and carry no statistic.
- A run that raises writes a `fail` entry with the error's code (or its type name). A run killed between its
  start and its end keeps its start alone; it still counts as a run and as an independent variant.
- No entry names an absolute path or a host.

**Integrity.**
- Every read and write takes an exclusive lock on `ledger.lock` (`fcntl.flock`; `msvcrt.locking` on Windows),
  waiting at most 30 s while another process holds it (`[ledger_locked]`). Any other lock failure is
  `[ledger_lock_unsupported]` at once. A ledger directory that cannot be created or written is
  `[ledger_unwritable]` (point `QUANT_LAB_LEDGER` or `RunOptions(ledger=)` elsewhere, or pass `ledger=False`).
  The ledger needs a filesystem whose locks work across every process that writes to it: a local disk. On NFS
  mounted with `nolock`, locks are local to each client, so two hosts writing to one ledger are not serialised
  and can break the chain; give each host its own ledger, or use a mount with working locks.
- Entries are hash-chained as the journal is: `hash` is the sha256 of the entry's canonical JSON without
  `hash` (fields added later, `variant_hash` and `inference_hash`, are written only when set), `prev_hash` the previous entry's
  (`ledger_genesis()` first). Deleting the ledger cannot be
  prevented; editing an entry breaks the chain. A full rewrite (entries removed and every hash recomputed) is
  caught only against a hash kept elsewhere: `check_ledger(path, expect_hash=<a result's prefix_hash>)`.
- A crash inside a write leaves a partial last line: readers ignore it, `check_ledger` reports it, and the next
  write moves it aside to `entries.partial-<instant>` before appending (the entry never completed, so its run
  counts as killed). A last line that is a whole entry continuing the chain but lacks its newline is not a
  crash; the next write refuses it (`[ledger_partial_line_valid]`) rather than delete it. An unreadable line
  before the last is `[ledger_corrupt]`.
- `check_ledger(path, expect_hash=None)` returns `ok`, `chain` (readable lines, hashes, links, completions and
  failures after an open start, one start per run), `series_hashes` (every completed run's file present with
  its sha256), `orphan_series` (series files that no entry accounts for: neither completed nor of a run still
  open, the trace of removed entries), `expect_found`, `n_entries`, `first_at` and `detail`. It reads the lines
  under the lock and hashes the series files after releasing it.

**Counts.** A run is a start entry. A **variant** is a distinct `variant_key`: variant hash
([the strategy sheet](#the-strategy-sheet)), data fingerprint, model code and replay hash. The model code is the
source of the model's module, plus, for a model a plugin brings, its package version and, for a model quant-lab
ships, the releases that changed what such a model computes (`search.SIGNAL_CHANGED_IN`, none yet): any other upgrade
of quant-lab does not make another variant. A version that is not three numbers (`0.2.0rc1`, `0.2.0.dev3`) stands for
itself: run under a release candidate or a development version, then under the release, a sheet counts twice. "Ships" is told by the name of the distribution installed where the ledger
is read; under another name (a fork) every version counts, as a plugin's. A rerun of
the same sheet on the same data and code adds a run, not a variant; so does an edit of a field the variant hash
leaves out (20 and then 200 null draws, a baseline added); the same sheet on other data, with changed model
code, or replaying other predictions is another trial (a recorded replay also discloses
`replayed_run_recorded`), and so is an edit of any other field (`nulls.kind`, `predictive_se`,
`on_bankrupt`, ...). The start entry also keeps the sheet hash: the run directory, the journal, the null
checkpoints and `effective_trials`' check that the run ran the sheet given (`[ledger_sheet_mismatch]`) still
bind the full sheet. `search_counts` gives the runs and variants of the whole ledger and of the sheet's family,
the family's runs killed or failed (runs still in flight when the entries were read count there too), and the
first entry's date.

**The family.** `effective_family(sheet)` is the sheet's `family` (stripped of surrounding spaces, never
empty, case-sensitive), else, under `FAMILY_DEFAULT = "id"` (the default), its sheet id; under `"ledger"` an
undeclared family is the whole ledger. `family: "*"` (`FAMILY_WHOLE_LEDGER`, quoted in YAML) counts the whole
ledger whatever the default; `family: null` is the same as no `family` and follows the default. A start entry belongs to its
declared `family`, else to its sheet id's family under `"id"`. The effective family is computed at read time
(the start entry keeps the declared `family`, `None` when undeclared), so changing `FAMILY_DEFAULT` re-reads old
ledgers consistently. Both counts are printed, the family's and the whole ledger's; a run whose family came from
the default discloses `family_defaulted` ("the family is the sheet id <id>: the ledger holds <n> variants in
all"). Two moves escape the family count, and `validate` cannot see either: renaming the sheet id for each
variant, and a sheet that ran under family F and then drops the line (it is then counted alone, in its sheet
id's family). A new `family` name, or another ledger (a `QUANT_LAB_LEDGER` that points elsewhere), restarts the
count at one trial: the corrected p and `attainable` use the family's count. Both are disclosed, nothing is
blocked [OURS]: another ledger as `ledger_not_default` (its age and size); the run's variant fields but its sheet
id recorded under another family of its prefix as `variant_in_other_family` (an exact rename of the id, the family
or both, naming that family and its variant count), another seed of the run's sheet there as
`seed_twin_in_other_family` (start entries record `rename_hash`, the variant fields without the sheet id, and
`seedless_hash`, without the seed either: `search.NEUTRAL_FIELDS`); and a family small in a large ledger
(ledger variants at least `evaluation.search.ledger_family_ratio`, 5, times the family's, and more) as
`family_small_ledger_large`, with the whole ledger's N_eff and corrected p in `search.ledger_wide`
(`{n_eff, corrected_p, counts}`; variant counts under the net leg or a long-biased book's plain leg). A run's counts are also frozen at its own completion: variants recorded after it do not correct
it (rerun it to read the current count). Keep one `family` name across every variant of an idea, and one ledger.

**Older ledgers.** A start entry written before entries carried a variant hash has none and keys by its sheet
hash; `LedgerEntry.dump()` leaves an absent `variant_hash`, `inference_hash` or `useful_gain` out of the canonical JSON, so every older line
re-hashes to its stored `hash` and an older ledger keeps a valid chain when new entries are appended
(`tests/fixtures/ledger_a282090/`, written by the earlier code, is checked). A sheet rerun after the change
is a new variant of an older ledger (its start carries a variant hash, and the sheet hash covered other fields):
start a fresh ledger, or declare a family, for work begun after it. The reverse does not hold: an earlier
install refuses a ledger with entries that carry a variant hash (`extra="forbid"`), so do not share a ledger
between versions.

**The run's prefix.** `ledger_prefix(entries, run_id)` is the ledger up to and including the run's completion
entry; every count and trial set of a run is computed on it, so its numbers do not move when later runs are
recorded. A run started earlier and still running at that point counts there as killed. The completion entry's
hash is `BacktestResult.ledger["prefix_hash"]`.

**Effective trials.** `effective_trials(entries, sheet, current_run_id=, path=)` first verifies the prefix's hash
chain (`[ledger_chain_broken]`). Within the family it takes, for each variant, its latest completed uncut run in
the prefix (a cut run stands for its variant only when the variant has no uncut one); a variant without a
completion counts as independent (`no_series`). A variant is comparable when the quantity of its stored series
(no hypothesis: `excess_return`), its benchmark, currency and frequency, read from its chained completion entry,
equal the run's; otherwise it counts as independent, by reason (`not_comparable`).
- **Identical IC series under one test are one trial.** Two comparable variants merge into one trial when, and
  only when, all of these hold: the registered quantity is `signal_link` (`search.MERGE_QUANTITIES`); both
  series files are read and check against their sha256; both series are the same (`statistic_key(dates,
  values)`: the sha256 of the finite pairs sorted by date then value, framed by their count, the ISO dates then
  the values as float64 bytes, `-0.0` read as `0.0`) with at least `search.MERGE_MIN_DISTINCT` (2) distinct
  finite values; and both start entries carry the same `inference_hash`. The merged trial counts once in N,
  `n_comparable`, ρ̄ (one column per trial) and the trial-Sharpe variance (one Sharpe per trial: a duplicate
  would shrink the variance and lower the DSR hurdle); `merged_identical` counts the variants merged into an
  earlier one. Two portfolio rules on one signal store the same IC series and are one test of that signal.
  - `inference_hash(sheet)` hashes the variant fields of the `hypothesis` and `evaluation` blocks and the `seed`
    (`search.INFERENCE_HASH_BLOCKS`): the same series tested `greater` and `less`, against another threshold,
    with another `predictive_se`, null kind, net leg, `evaluation.search` or seed (the seed draws every null) is
    another test, so another trial.
  - Never merged: a strategy-return series (`excess_return`, `alpha`, `active_return`: its construction also
    drives the null legs and the net leg, so two constructions with the same returns are two tests); a variant
    whose file is missing or changed; a constant series (fewer than 2 distinct finite values); and any start
    entry written before the inference hash (it cannot show its test), with another old entry or a new one.
    A rerun of one variant is already one variant (`variant_key`).
  - Equality is exact: a rerun on another platform whose values differ in the last bit counts twice. A tolerance
    for near-equal series is not implemented (open: it would need a bound that a variant cannot exploit).
  - A merge is disclosed `identical_series_merged` (its count) and the plain box's N_eff line says
    "<k> identical series merged". Search counts (`search_counts`) still count every variant.
- `trial_sharpe_var` is the ddof = 1 variance of every comparable trial's non-annualised statistic Sharpe,
  read from its chained entry (None below 2): deleting series files does not shrink it.
- ρ̄ is the mean, over pairs, of the correlation of two trials' sample means: the pairwise-complete Pearson
  correlation on their common dates times the overlap share n_common / √(n_i·n_j) [OURS: two windows of one
  series on shifted periods correlate at 1 on their common dates, but their means only at the share of dates they
  share; without it a period picked after the data counts as one trial], averaged over every pair of the trials in
  at least one qualifying pair (a pair with too few common dates, or none, enters at 0, as an unmeasured trial
  counts as independent [OURS]), of the comparable statistic series whose file checks
  against its sha256 (else `series_missing` or `series_hash`), over pairs with at least the sheet's common-dates
  minimum for the run's frequency (`evaluation.search.common_dates_session`, 252 sessions;
  `common_dates_decision`, 60 decisions; `search.COMMON_DATES_MIN` holds the defaults, and a frequency with no
  minimum of its own takes the larger one; `TrialSet.min_common` and the result's `search.trials` record the
  minimum used), 0 when no pair qualifies, clipped to [0, 1] after the mean (`rho_clipped`). Neither minimum
  can be set below `sheet.COMMON_DATES_FLOOR` (30: the standard error of a correlation near 0 is about
  1/√n, 0.18 at 30 dates; at a few dates every correlation is about ±1). A recorded run with a non-default
  `evaluation.search` discloses `search_parameters_changed`, naming the minimum its own pairs need; the search
  parameters enter the inference hash, so a variant that changes only them is a trial of its own. ρ̄ is one set
  of masked matrix products on the dates × trials grid (`rho_bar_matrix`). For 5,000 variants on 1,260 dates
  the products take about 9 s on 4 cores, and `effective_trials` about 17 s with 2 threads (chain check,
  reading and checking the 5,000 series files included; keying a `signal_link` series adds about 0.5 ms each).
- N_eff = ρ̄ + (1 − ρ̄)·N_M + (N − N_M) + `test_variants`, N the trials of the family and N_M (`n_measured`)
  those in at least one qualifying pair: a trial no pair measured counts as independent and does not inherit ρ̄.
  Identical series (`statistic_key`) are one column of ρ̄. `test_variants` counts the extra settings an identical
  series was put to (any variant field but the seed and the sheet id, by the start entry's `seedless_hash`: a
  direction, a threshold, an evaluation setting; entries written before it, by direction and threshold, so the
  same sheet recorded by an earlier version counts once more): each is a trial [OURS: a setting picked after the
  data is a search], disclosed `test_variants`. Variants storing an identical series with the same settings under
  another seed or another sheet id are no trial, disclosed `seed_variants`; a seed draws the relabelling and the
  random text again, so the null draws of seed twins are pooled (below). N_eff never exceeds N.
  The linear formula over-corrects clustered families: two clusters of 25 near-identical variants give ρ̄ 0.49 and
  N_eff 26 where 2 trials are true, so the false-alarm rate falls to about 0.4 % (inherited from eq. (9)).
  `family_small_ledger_large` reads every comparable series file of the ledger again (the family's are read for
  the run's own count): its cost grows with the ledger, about 17 s for 5,000 variants (above).
  `n_eff_unreliable` when the comparable trials exceed the run's observation count.

The correlation uses the statistic series, not the returns: two alpha variants that share a beta have
correlated returns but uncorrelated residuals, and count as two. **Per-decision series pair from 60 common
decisions**, about 5 years of monthly or 14 months of weekly decisions: with the 252 of a per-session series, an
IC per weekly or monthly decision would pair only after about 5 or 21 years, and near-identical variants would
count as independent. Below the minimum a pair does not qualify and its trials count as independent
(conservative: N_eff is then N). 60 is a count of decisions, not of years: 60 daily decisions are 3 months, and
an IC on a return horizon longer than the decision interval overlaps its neighbours, so its effective sample is
below 60 and ρ̄ is noisier; raise `common_dates_decision` for such series.

## `explain` and the schemas

`explain_sheet(sheet)` restates a sheet in plain words, for a client (the MCP) to show the user for approval
before a run. It reads only the frozen `StrategySheet` the engine runs (no catalog, file or network), so it
says what the engine will do, and the same sheet always reads the same (parameter keys sorted). Given a catalog
(`explain_sheet(sheet, catalog=...)`, `backtest explain --with-data`) it also reads the cash rate known at
`period.as_of` and states the period's mean annual rate in the cash block (the sentence of `validate`'s
`checked.cash_rate`); without one, a sheet with a cash rate says it is not read. Nothing else changes. It
returns an `Explanation`:

- `sections`: one `Section(block, sentences)` per block, in a fixed order: header, period, universe (with the
  sources and the instrument classes), schedule, signal, portfolio, execution, cash and costs, hypothesis,
  evaluation;
- `text`: the sections joined, ending with "Every run is exploratory until pre-registration exists: no yes or
  no.";
- `hypothesis_sentence`: from `HYPOTHESIS_TEMPLATES` by quantity (`signal_link` on a static universe of one
  entity has its own); `less` and `two_sided` change the comparison words;
- `defaults_applied`: the dotted path of every field the sheet leaves at its default (those sentences say
  "(default)" or "No ... declared"), and `costs` when no class declares a cost ("No cost declared: results are
  gross of costs.").

Every canonical field is stated except `EXPLAIN_SILENT`: `schema` and each source's connector `kind` (its
`name` is stated). A test changes each other leaf of the canonical sheet to another valid value and checks
that the text changes. A field that only some settings read is still stated, with the setting that reads it
(`vol_lookback` with `inverse_vol`, `roll` with weekly schedules, `predictive_se` with a one-entity
`signal_link`). `signal.inputs` and `evaluation.metrics` are stated as recorded: the model reads the view and
what its parameters name, and the result reports every metric. Numbers are written with `{:g}`, or exactly
when `{:g}` would round; basis points as "5 bp"; dates and instants in ISO (UTC with `Z`); strings inside
model parameters are quoted.

Besides the fields, `explain` states the rules the evaluation applies to the sheet, before any run:
- the family: the sheet id when none is declared (`search.FAMILY_DEFAULT`), `"*"` the whole ledger;
- the bankruptcy policy (`on_bankrupt`, the worst value of a null draw bankrupt before it has a t, the
  `bankrupt` degradation in both modes) and the ruin flag;
- the null: the plain words of the main null (`nulls.NULL_PLAIN_TEXT`, chosen as `validate` does: the declared
  kind, else the time shift on a static universe below `RELABEL_MEDIAN_MIN` names, else the relabelling), the
  random-text words for a built-in model that reads text, and that the legs compare the HAR t on gross returns
  with the net p beside it (`signal_link` compares the signal);
- when the time shift is that main null, its formula with the sheet's numbers from
  `nulls.time_shift_plan(sheet, nominal=True)` (no calendar read): the gap in decisions and sessions, the years
  `min_independent` shifts need against the years the period gives, the reach (cannot run, tight, or the spare
  shifts) and the offsets used when they are thinned. A plugin model's look-back is not read (its entry point
  would touch installed metadata): the sentence then defers to `validate` [OURS]. Not stated under
  `nulls.kind: relabel`;
- the hypothesis' threshold, when not 0: "the null leg tests that a signal exists (no effect at all under the
  null); the analytic leg tests the threshold <x>"; for a one-entity `signal_link`, "Both legs are required: the
  Amihud-Hurvich slope and the time shift.";
- the net leg on the declared net exposure (the run measures the gap on `net_leg.match`'s exposure): within the
  threshold the plain leg; beyond it the matched reference, the threshold becoming the required margin over it;
  and, for an `alpha` or `active_return` hypothesis on a book within the threshold of 0, that the benchmark likely
  explains little;
- the comparisons shown beside the registered test, the cost sensitivity (break-even cost, net excess at
  `costs.COST_MULTIPLES` times the declared costs), the common dates per frequency and the identical-series merge
  of `signal_link` variants.

`strategy_schemas()` gives the JSON schemas of `quant-lab/strategy/v1` (every property with a description,
many with examples, and the price example and a text sheet as top-level `examples`, both of which parse),
`quant-lab/backtest-result/v1` and `quant-lab/journal/v1`, each with its name as `$id`. Descriptions and
examples never enter `model_dump`, so they change no sheet hash.

## Command line

The backtest commands print JSON on stdout (`--json` is accepted and changes nothing; `explain --text` prints
the plain text instead) and name no absolute path. `quant-lab guide` prints the
[guide for language-model clients](../src/quant_lab/guides/for_llm_clients.md) (package data) and exits `0`;
`quant-lab guide --topic idea` prints the one [from an idea to a test](../src/quant_lab/guides/from_idea_to_test.md).
`quant-lab schema strategy` prints `strategy_schemas()`
(the bare `quant-lab schema` prints these with the study, pre-registration and result schemas).

- `quant-lab data freeze --out DIR (--file FILE | --instruments SPY,QQQ [--mode auto|store|live]) [--start DAY]
  [--end DAY]` writes a [frozen folder](#prices-frozen-before-a-run) and prints its blocks, coverage and notes; exit
  `0` with every instrument found, `3` with one missing, `1` on a refusal. The key is read from the environment only.
- `quant-lab backtest validate SHEET [--confirmatory] [--ledger PATH|off]` prints `validate_sheet(SHEET)` (the
  data checks on the catalog its sources build, relative paths from the sheet's folder; `--confirmatory` adds
  what a confirmatory run requires; `--ledger` the search ledger whose variants `can_conclude` counts, by default
  `QUANT_LAB_LEDGER`, else `~/.quant-lab/ledger/`, a missing directory read as empty; `off` reads none, one try)
  as `Validation.to_dict()`: `ok`, `confirmatory`, `checked_catalog`, `errors`, `warnings`, `questions` and
  `can_conclude` (see [Validate](#validate)), absolute paths in messages replaced by `<path>`. Warnings and
  questions exit `0`, so a client asks the questions before running; any error exits `1` with
  `[sheet_invalid]` (its error codes) on stderr after the JSON. A sheet that does not parse, or a missing file,
  is a list of errors too, not a crash.
- `quant-lab backtest explain SHEET [--text] [--with-data]` (`--with-data`: the sheet's sources are read to state
  the period's mean cash rate) loads the sheet (`[bad_sheet]` with its problems when it does
  not parse) and prints `sheet` (`id`, `sheet_hash`) with `Explanation.to_dict()` (`text`, `sections`,
  `defaults_applied`, `hypothesis_sentence`); `--text` prints `text` alone, as golden-tested. A client shows it
  for approval before `run`.
- `quant-lab backtest dryrun SHEET [--out DIR] [--workers N] [--ledger PATH|off] [--degraded-ok]` runs `dry_run_sheet` with the
  default criteria into `DIR`, by default `runs/dryrun/<sheet id>/` next to the sheet ([OURS]), `--workers` as
  for `run` (`min(4, os.cpu_count())` by default), `--ledger` as for `run` (the real run's search ledger). It
  prints `dir`, `files`, `sheet` (`id`, `sheet_hash`), `data_fingerprint`, `verdict`, `failing`, `legs` (each
  leg's status), `criteria`, `workers`, `not_enough_data` (the real run's decision list), `degraded_reasons`
  (likewise), `ledger` (`recorded`,
  `run_id`, `kind_of_run` and `dir` as `run` shows it) and `timings`. A `DIR` holding a run's files beside its
  status (`journal.jsonl`, `result.json`, ...: a run directory, not a dry run's) is `[bad_out_dir]`, nothing
  removed. A `suspect` verdict exits `1` with `[dryrun_suspect]`
  (its failing lines) after `dryrun.json` is written; a clean dry run whose real run's decision lists degraded
  reasons exits `3` with `[degraded_data]`, `[bankrupt]`, `[reference_bankrupt]`, `[exposure_clamped]` and
  `[not_recorded]` as `run` does: the run cannot
  answer, which is not a success; `--degraded-ok` exits `0` there with the same lines as warnings; else `0`.
- `quant-lab backtest run SHEET [--out DIR] [--no-lookahead] [--ledger PATH|off] [--workers N] [--null-estimate]
  [--degraded-ok]` runs the sheet on the catalog it builds
  (relative paths from the sheet's folder) into `DIR`, by default `runs/backtest/<sheet id>/` next to the
  sheet, then checks the written journal (`check_journal(DIR)`). It prints `run_dir` (relative to the current
  directory when inside it, else as given when relative; else relative to the sheet's folder when inside it, or the
  folder's name: no absolute path is printed), `files`, `state`, `run_id`, `label`, `sheet` (`id`,
  `sheet_hash`), `data_fingerprint`, `decisions`, `workers`, `not_enough_data` (the decision's list, empty
  when the data can answer), `degraded_reasons` (the decision's list: `not_enough_data`, then `bankrupt`),
  `lookahead` (the status), `lookahead_box`, `journal`
  (`ok`, `lines`, `last_hash`, `failed`), `answer`, `conclusion` (`label`, `status`, `gain`: the gain line,
  `text`: the conclusion sentence, the same as `plain.gain_text` and `plain.conclusion_text`), `curves`
  (`booking_final`, `attribution_final`),
  `ledger` (`dir`: `environment` (`QUANT_LAB_LEDGER`), `home` (`~/.quant-lab/ledger/`), `off` or the given
  directory relative to the sheet's folder when inside it, else its name; `recorded`; `run_id`, the run's id in the ledger, and `route` (`option`,
  `environment`, `home`); `prefix_hash`, the hash of the run's completion entry). A run has two ids: `run_id`, the
  result's own (random), and `ledger.run_id`, its start entry's in the search ledger (`result.ledger.run_id`,
  what `backtest show` reads); `search` (`recorded`, `ledger_variants`, `family` (`"*"` for the whole
  ledger), `family_variants`, `n_eff`; each `None` with `recorded: false`), `costs` (`break_even_bp`,
  `loses_before_costs`), `warnings` and `disclosures` (codes). `degraded_reasons` lists the decision's reasons:
  the `not_enough_data` ones, then `bankrupt`, `net_leg_reference_bankrupt`, `net_leg_exposure_clamped` and
  `not_recorded`. `--no-lookahead` skips the
  look-ahead test (the result discloses `lookahead_not_run`); without it the sheet's
  `evaluation.lookahead_check` decides. `--ledger PATH` records the run in that search ledger
  (`RunOptions.ledger`; a ledger other than the home one is disclosed `ledger_not_default`), `--ledger off`
  records nothing: the result discloses `not_recorded`, the decision is degraded (`not_recorded`) and the run
  exits `3` with `[not_recorded]` (`--degraded-ok` for `0`; `./off` names a folder called `off`); without it
  the run goes to `QUANT_LAB_LEDGER`, else `~/.quant-lab/ledger/`. `--null-estimate` adds `null_estimate` to the
  summary (the evaluation's run-time estimate of the null legs for a sheet without `nulls.draws`; never written
  to the run directory). `--workers N` (at least 1, `[usage]`
  otherwise) is `RunOptions.workers`, the processes of the look-ahead reruns and of the null draws; the command's
  default is `min(4, os.cpu_count())` (`cli.default_workers`), the library's stays 1. The result does not depend on
  it.
  A run holds the directory's lock (`.run.lock`, an `flock` released when its process ends, removed after
  the run): a second run into it is `[run_in_progress]`. It writes its `running` status, then removes the
  earlier run's other files (`RUN_FILES`), so a failed run leaves its `failed` status only. It clears a
  directory only when the directory holds no run file or a readable quant-lab `status.json`; run files without
  one (files the run did not write) are `[bad_out_dir]` and nothing is removed. An error before the run starts
  (a bad sheet, missing data) with the run directory known (`--out`, or the default once the sheet loads)
  writes a `failed` status (phase `decisions`, `0` of `0`, the coded error) and removes them too, under the
  same lock and rule; a bad sheet without `--out` writes nothing. `--out` on a file, or an input sheet that is
  one of the run directory's `RUN_FILES` (`run sheet.yaml --out .`, `run RUN/sheet.yaml --out RUN`), is
  `[bad_out_dir]` before anything is written.
- `quant-lab backtest recap SHEET` prints the recap of a sheet beside its frozen data. With `--data DIR`, `SHEET` is a draft
  (`id` and `signal` at least): it is completed, and the sheet to run is written in `DIR` and named on stderr (Markdown) or
  in `sheet_file` (`--format json`). `--ledger PATH|off` as for `run`. It runs and records nothing.
- `quant-lab backtest answer RUN_DIR` prints `short_answer` as JSON, or as a few lines to read out (`--format md`).
- `quant-lab backtest status DIR` exits 1 when the observed state is `failed` (an interrupted run included), 0
  otherwise, the status printed either way. It prints `status.json` (`state` `running`, `completed` or `failed`; `phase`,
  `done`, `total`, `error`, `updated_at`) through `jobs.observed_status`: a `running` status whose run lock no
  live process holds (the run was killed) reads `state: failed`, `error` "interrupted: ..." and `written_state:
  running` (with `fcntl`; elsewhere, or when the lock file cannot be read or locked, as written). The status is re-read
  after the probe: one no longer `running` (the run just completed) is returned as it is, one that moved (a live
  run wrote) is probed again, up to `jobs.OBSERVE_TRIES` times; a lock file unlinked under the probe (an orphaned
  inode) reads as written. An MCP launches `run` in the background and polls it.
- `quant-lab backtest show DIR [--ledger PATH|off]` prints a completed run's result read later
  ([Reading a result later](#reading-a-result-later)): `run_id`, `sheet`, `plain`, `conclusion`, `conclusion_now`,
  `decision`, `since` and `notices`;
  exit 1 on an error or a directory not `completed`.
- `quant-lab backtest journal check DIR [--with-data --sheet SHEET]` prints `ok`, `with_data`, `n_lines`,
  `last_hash`, `checks` (each `{ok, detail}`) and `failed` (the names of the failed checks). `--sheet` goes
  with `--with-data` (`[usage]` otherwise). A directory whose `status.json` is not `completed` (a run still
  running, or one that failed) is `[run_not_completed]`, from `check_journal` too; a directory without a
  status (files written by `write_run_files` alone) is checked; a `status.json` without a known `state` and
  `phase`, or a dangling link, is `[bad_status]`. The check also binds the other files: `sheet_bound` and
  `equity_bound` fail on a directory that mixes two runs' files.
- `quant-lab backtest report RUN_DIR [--out DIR] [--format md|html|both]` writes [the report](#the-report) of a
  completed run directory (both formats by default) into `RUN_DIR`, or `DIR`, and prints `run_dir` (the
  directory's name), `files` (the names written), `run_id`, `result_sha256` and `missing` (what the run directory
  could not fill, code to reason: `equity`, `gross_curve`, `initial_equity`, or a section's code). A run not
  completed is `[run_not_completed]`, an unreadable status `[bad_status]`, a file that is not a backtest result
  `[bad_result]`, an unexpected exception `[report_failed] <type>: <message>`, paths scrubbed.

**Exit codes.** `0`: done. `1`: an error, with `quant-lab: [code] message` on stderr followed by a JSON object
`{code, message, problems}` (`problems`: a sheet error's `{path, code, message, fix}`, else empty); absolute
paths are replaced by `<path>` on every stderr line of a backtest command, the coded line included. An unexpected exception in `run` is `[run_failed] <type>: <message>`, its paths
scrubbed (`[validate_failed]`, `[explain_failed]` and `[dryrun_failed]` for the other three). `validate` exits `1` with
`[sheet_invalid]` after printing its JSON when the sheet has an error. Or, after
writing the run directory and printing its summary, a failed look-ahead test (`[lookahead_failed]`) or a
written journal that does not check (`[journal_check_failed]`); or a journal check that fails
(`[journal_check_failed]`; a journal with an unreadable line, cut or edited, fails the check `readable`). A
`vacuous` look-ahead test exits `0` with `quant-lab: warning [lookahead_vacuous] ...` on stderr.

`3` (`EXIT_DEGRADED`, as in phase 1): a complete run whose decision lists degraded reasons (`degraded_reasons`,
see [the decision rule's components](#evaluation): too few observations, ρ̂ᶜ at or above 1, fewer than 20
independent shifts or usable draws, and `bankrupt`), exploratory runs included. The run directory is written and
the summary printed first, then `quant-lab: [degraded_data] the data cannot answer: [...]` goes to stderr for the
data reasons, `quant-lab: [bankrupt] the capital fell to zero on <date> ...` for a bankruptcy, `quant-lab:
[reference_bankrupt] the matched reference went bankrupt on <date> ...` for a net leg whose reference went bankrupt
first (`net_leg_reference_bankrupt`) and `quant-lab: [exposure_clamped] the exposure <x>x is beyond the matched
book's bound ...` (`net_leg_exposure_clamped`), one line each that applies, in the order of `degraded_reasons`. With `--degraded-ok` (`run` and `dryrun`) the code is `0`
and the same lines are printed as warnings (`quant-lab: warning [<code>] ...`): for a client that reads the reasons
itself. A failed look-ahead test, journal check or suspect dry run still exits `1`.
"The data cannot answer" is not a success: an exit `0` would let a client, or an LLM driving the command, read
a run that could never have shown the effect as one that looked and found an answer; the reasons are in the
result's `decision` and the summary's `not_enough_data` [OURS]. A failed look-ahead test or journal check
still exits `1`; with a vacuous look-ahead test as well, the code is `3` and both lines are printed.

## For MCP clients

Start with the two guides that ship in the package. [From an idea to a test](../src/quant_lab/guides/from_idea_to_test.md)
(`quant-lab guide --topic idea`): what to ask, how to turn words into a signal, the recap and the yes before a run. The
[guide for language-model clients](../src/quant_lab/guides/for_llm_clients.md) (`quant-lab guide`): what to show after a
run (the two sentences first), what to offer (`conclusion.next` only), and three rules with their reason. What follows is
the field reference behind them.

A client that drives the commands for a user (a brainstorm, then a run) reads these.

1. `backtest validate SHEET` and ask the open `questions`, in their order, each writing its `field` (an option's
   `value` is a patch of dotted paths): `hypothesis` (`hypothesis`), `costs` (`instruments.<class>.cost_bp`, and
   `cash.short_borrow_bp` for a book with a short leg), `cash` (`cash.rate`), `selected_at`
   (`universe.static.selected_at`), `delisting_return` (`universe.delisting.delisting_return`), `benchmark`
   (`<hypothesis or evaluation>.benchmark.entity`), `fill_time` (`schedule.time`,
   `execution.availability.cutoff_local`), `model_card` (`signal.model`), `family` (`family`), `nulls`
   (`evaluation.nulls.draws`) and `timing` (`evaluation.nulls.kind`, asked when there is a choice that changes what runs).
   Hold the user's `nulls` answer until step 3: the estimate needs a sheet without draws. Read `can_conclude.text`
   to the user before the run (and ask about a longer period on `hard_to_conclude`). Show the `warnings`,
   among them `time_shift_unreachable`, `time_shift_tight`, `net_leg_will_judge`, `benchmark_explains_little`,
   `no_costs` and `nulls_off`.
2. `backtest explain SHEET --text` for the user's approval.
3. A first exploratory run without null draws with `--null-estimate`: the summary's `null_estimate` gives the
   seconds a null of 200 draws (or the time shift's offsets) would take with the workers. Then write the held
   `nulls` answer (`evaluation.nulls.draws`).
4. `backtest run SHEET`: show the summary's `conclusion` first, word for word (`gain`, then `text`: the result's
   `plain.gain_text` and `plain.conclusion_text`), `conclusion.why` on request and `conclusion.next` as the only
   actions offered; then, on request, `plain.*`, `decision` (`analytic_leg`, `degraded_reasons`, `bankrupt`), `net_leg`,
   `comparisons`, `costs`, `exposure`, `nulls.*.compared_on` and `p_net`, and the summary's `search`. A
   `timing_not_tested` disclosure (a relabelled book whose exposure varies) has no `validate` question on a book
   of 10 names or more: offer `evaluation.nulls.kind: time_shift` (it tests timing and selection together), then
   validate again and read `time_shift_unreachable` before running it.
5. Data and schedule refusals come before the run's ledger entry (no trial is recorded) and `validate` reports
   them with a catalog; each message names its fix, which the client offers:
   - `[orders_cannot_fill]` (`schedule.time`): most orders would go to a session that closes after the next
     decision (an explicit 16:00 off XNYS, a daily lag): `cutoff_local: close`, `lag_sessions: 0`, the defaults
     (decide at the close), or decide less often. `[margin_without_close]`: `close_margin` needs `time: close`;
   - `[prices_stop]` (`period.end`): a class's prices stop (the data ends, pauses or was renamed): extend or cut the
     data, raise `stale_sessions` (a publication lag, another calendar's holiday, sparse prints for a while), or
     set the class's or the universe's `prices_stop_share` to `off` / null to book delistings;
   - `[sparse_prints]` (`universe.delisting.stale_sessions`): monthly or quarterly names: raise `stale_sessions` to
     the quoted spacing and `reuse_after_sessions` to at least 2 above it; `[reuse_not_after_stale]`: the same
     bound on the sheet;
   - `[dated_after_known]`, `[not_a_session]`, `[action_session_collision]`, `[dividend_crosses_split]`
     (`instruments`): fix the rows as the message says (stamp `known_at`, drop or redate non-session values,
     merge or correct actions); `[source_changed]`: a file changed after the catalog read it, rebuild the catalog;
   - `[bad_model_params]`, `[model_not_installed]`: fix the params, install the model; `[labels_unavailable]`: the
     model needs labels, which no run gives: use another.
6. Show the run's new disclosures with their counts: on fills `orders_carried`, `cancelled_after_session_closed`,
   `orders_replaced_before_session`, `filled_after_first_session`, `fills_repriced`, `repricing_large`,
   `late_dividend_through_bad_print`; on the data `actions_moved_to_session`, `non_session_rows_dropped`,
   `value_rows_known_before_close`, `names_stopped_together`, `sparse_names`, `constant_prints_at_end`; on
   delistings `delisting_reversed`, `prices_resumed_as_new` (the amount not booked back for a held name),
   `late_after_reuse`, `implausible_growth`; on cash and weights `cash_rate_missing` (with the date the series
   stopped), `vol_short_history`. `validate` also warns `fills_wait_for_publication` and
   `decisions_without_own_close` (closes known after the decision taken at them).
7. `backtest show RUN_DIR [--ledger PATH|off]` to read a result later, never `result.json` alone: show
   `conclusion_now` (the conclusion on today's count of tries) beside `conclusion` (the run's) when they differ; its
   `plain` starts with both in words, then the Šidák p on today's count, on the count then and as recorded ("Šidák p on today's count 0.486
   (on the count then 0.053; at the run: recorded 0.053 by Šidák)"), `since` gives the runs and new
   variants recorded after it in its family and in the whole ledger, `notices` holds `runs_recorded_after` and
   `variant_in_other_family` (show both to the user). See [Reading a result later](#reading-a-result-later).
   Show the search disclosures of a run too: `ledger_not_default` (another ledger than the home one, with its age
   and size), `family_small_ledger_large` (with `search.ledger_wide`), `variant_in_other_family`,
   `seed_twin_in_other_family`, `test_variants`, `seed_variants`, `net_leg_sidak_full_n`,
   `net_leg_threshold_raised` and `sidak_passes_dsr_does_not`; and `traded_without_cost`, `decimal_rate_above_one`
   and `cash_rate_high`. A `--ledger off` run exits 3 (`[not_recorded]`): recorded runs are the ones to show.
8. `backtest report RUN_DIR` for a page to show or hand over: the answer first, then the same fields in plain
   words, with the gross, net and cash curves; its `missing` names what the directory could not fill.

Exit codes: `0` done; `1` an error or a refusal (a failed look-ahead test or journal check, a suspect dry run,
an invalid sheet); `3` the run is complete but cannot answer (`degraded_reasons`, with `[degraded_data]`,
`[bankrupt]`, `[reference_bankrupt]`, `[exposure_clamped]` or `[not_recorded]` on stderr: a `--ledger off` run
exits `3`). `--degraded-ok` on `run` and `dryrun` turns `3` into `0` and
prints the same lines as warnings; it never hides a `1`.

## Examples

Each example's `generate.py` writes its made-up data under `data/` (git-ignored, seed 7, the same bytes each
time); its runs pass the look-ahead test and the journal check with data (`tests/golden`).

- `examples/price_momentum`: 30 entities on XNYS from 2010 to 2019 (data from 2009-06-01), raw closes with
  dividends and splits, an
  entrant, a name that stops printing, a late print, a correction and a cash rate; a weekly momentum sheet.
- `examples/first_idea`: the README's first example, from a person's own CSV to an answer: a draft (`idea.yaml`), not a
  sheet, and made-up prices of a fund and of the index it must beat.
- `examples/rules`: six sheets of the [`rule` model](#signals-written-as-formulas), from July 2023 to March 2024:
  `trend` (two moving averages), `reversal` (Bollinger bands), `dips` (in an up-trend, with an exit rule), `highs`
  (one-year highs), `rsi` (turning points), each on one fund in one slot, daily, and `strongest` (the three best of
  ten, weekly). The one fund swings regularly and the ten share one drift: a gain there says nothing of a rule. `tests/unit/test_backtest_rule_runs.py` works every position out again from the
  raw prices. A run takes about 8 s with the look-ahead test.
- `examples/text_novelty`: the phase 1 panel example's ten entities, monthly filings and `tr` indexes
  (`examples/panel_synthetic/generate.py`, run as is: its `DRIFT` is the planted effect, a filing's novelty
  moves the next month's return), from 2023 to 2024, with a monthly cash rate, three filings known nine days
  after their release (`LATE_DOCS`, `LATE_DAYS`), two amended five days after it by a new document
  (`REVISED`, `REVISION_DAYS`, `REVISION_SHARE`), and the vectors of a hashing encoder (each token a fixed
  random vector, a chunk the sum of its tokens') whose card states a training cutoff of 2023-12-31
  (`ENCODER_CUTOFF`). `strategy.yaml` scores each member by `measure_score` with `novelty.terms` of its
  latest filing (encoder-free: `no_card_cutoff`), weekly on Tuesday, quantile 3 long top and short bottom,
  `cost_bp: 5`; `strategy_embedding.yaml` is the same sheet on `novelty.embedding` over the example's
  vectors, so its card split has sessions on both sides of the cutoff and the filings known on or before it
  are disclosed in `ex_post_metadata` (`vec:encoder:example/hashing-encoder@2023-12-31`). Both run in about
  6 s each with the look-ahead test. On seed 7 the planted effect is modest: the mean excess return is
  3.5e-4 a session (EWC t 1.76, p 0.09, 502 sessions) for `strategy.yaml` and 4.2e-4 (t 2.20) for the twin,
  whose split gives t 2.35 before the cutoff and 0.97 after it; the per-decision rank IC of the term scores
  averages 0.088 over 90 decisions (14 with fewer than 3 scored names dropped). `strategy.yaml` registers
  `signal_link`, `greater`, with the `equal_weight` baseline, 200 relabelling draws and 20 random-text draws
  (`random_text_draws`, below the confirmatory 200 to keep CI short); on seed 7 its relabelling null p is
  0.0348 (6 of its 200 draws at or above the observed) and its random-text p 0.143, and its dry run is clean. The price example registers `excess_return`,
  `greater`, in the family `price-momentum`, writing out the defaults that close `validate`'s questions
  (`cash.short_borrow_bp` 25, `universe.delisting.delisting_return`, `schedule.time` and `cutoff_local` `close`:
  the same hashes and bookings), with the `equal_weight` baseline and 200 relabelling draws, at
  5 bp a trade; `strategy_costly.yaml` is the same sheet at 55 bp (the first multiple of 5 bp at or above 1.25
  times the run's break-even), the family's second variant. Its planted drift (`DRIFT`, 0.0006 a session per unit
  of the AR(1) score) was chosen on a grid fixed before any row was run (seed 7, 200 draws, one fresh ledger per
  row, the main sheet then its costly sheet, without the dry run or the look-ahead test), by the rule: net Sharpe
  0.75-1.25, break-even 30-45 bp, gross null p and Šidák p below 0.01, the costly sheet's own gross null p below
  0.01 and its corrected net p above 0.05; among passing rows one with no null draw at or above the observed, then
  the net Sharpe closest to 1 [OURS: the example's pass rule]. Sharpe ratios are annual (√252, excess over cash; gross:
  costs added back, `nulls.gross_returns`); "above" counts the draws at or above the observed gross t.

  | DRIFT | Sharpe gross | Sharpe net (Lo) | break-even bp | null p (above) | Šidák p | DSR | costly bp | costly null p | costly net p | passes |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 0.00050 | 0.72 | 0.58 (0.61) | 25.7 | 0.00995 (1) | 0.030 | 0.966 | 35 | 0.00995 | 0.80 | no: Sharpe, break-even, Šidák |
  | 0.00055 | 0.95 | 0.82 (0.86) | 35.1 | 0.00995 (1) | 0.0041 | 0.995 | 45 | 0.00995 | 0.81 | yes (one draw above) |
  | **0.00060** | **1.16** | **1.02 (1.05)** | **41.8** | **0.00498 (0)** | **0.00073** | **0.9994** | **55** | **0.00498** | **0.88** | **yes: chosen** |
  | 0.00065 | 1.39 | 1.25 (1.31) | 49.4 | 0.00498 (0) | 4.7e-5 | 1.000 | 65 | 0.00498 | 0.93 | no: break-even, Sharpe (Lo) |
  | 0.00070 | 1.59 | 1.45 (1.48) | 57.6 | 0.00498 (0) | 6.2e-6 | 1.000 | 75 | 0.00498 | 0.94 | no: Sharpe, break-even |
  | 0.00075 | 1.77 | 1.63 (1.65) | 64.5 | 0.00498 (0) | 8.4e-7 | 1.000 | 85 | 0.00498 | 0.96 | no: Sharpe, break-even |
  | 0.00080 | 2.05 | 1.92 (1.92) | 75.5 | 0.00498 (0) | 2.6e-8 | 1.000 | 95 | 0.00498 | 0.95 | no: Sharpe, break-even |

  Turnover is about 9.5 a year on every row. The golden test (`tests/golden/test_price_example.py`, one ledger:
  dry run, run, costly) keeps the chosen row's band as a regression.

## Parameters register

| Parameter | Value | Where | Source |
|---|---|---|---|
| price `known_at` | the session close; the lag lives in `AvailabilityRule` (`cutoff_local` `close`, `lag_sessions` 0): a close is usable from the next session | `AvailabilityBlock` | spec |
| fill | `next_close` (the fill rule in [fills](#fills)) | `ExecutionSpec.fill`, `execution` | [OURS] |
| holiday roll | a weekly day that is not a session rolls to the next session | `ScheduleSpec.roll` | [OURS] |
| costs | none by default, disclosed `no_costs`; `cost_bp` of the traded value per class | `PriceClass.cost_bp` (every class) | [OURS] |
| run warnings from disclosures | `decimal_rate_above_one`, `cash_rate_high`, `traded_without_cost` and `frozen_not_checked` are also the result's warnings | `result.RUN_WARNED` | [OURS] |
| cash | a declared `rate` for excess returns (else `no_cash_rate`); borrow 25 bp, financing spread 50 bp, actual/365 on calendar days | `CashSpec` | [OURS] |
| initial equity | 1.0 | `CashSpec.initial_equity` | [OURS] |
| yield carry | not in this version: `kind: yield` is refused (`not_yet_supported`) | `sheet` | spec (later) |
| table of exits, distance of a row | its reason is used within 5 sessions of the last price, at most `stale_sessions`; its measured return on the exact session only | `ExitsSpec.match_sessions` | [OURS] |
| takeover without a usable measured return | 0 for a long and a short: paid at the last price | `ExitsSpec.takeover_return` | [OURS] |
| stop of the prices that is not an exit | refuses the run (`[false_exit]`), or `disclose` | `ExitsSpec.unexplained_stops` | [OURS]: an outage of the data must not read as a loss |
| possibly held at a stop | a member at one of the 3 decisions before the last price, or at one before the exit's close | `exits.MEMBER_DECISIONS` | [OURS]: a leaver stays held until a later decision sells it |
| large takeover return | a measured one beyond ±50 % is disclosed (`exit_return_large`) | `exits.EXIT_RETURN_LARGE` | [OURS] |
| stale sessions before delisting | 5 | `DelistingSpec.stale_sessions` | [OURS] |
| decision time and price cutoff | `close`: each session's close (early closes included); a local `HH:MM` when written | `ScheduleSpec.time`, `AvailabilityBlock.cutoff_local` | [OURS]: a decision sees its own session's close on every calendar |
| close margin | 0 minutes after the close (at most 720) | `ScheduleSpec.close_margin` | [OURS]: a close published late is carried, not waited for |
| close margin bound | at most 720 minutes (half a day: a decision stays on its session's evening); a longer delay is left to carried orders, and `validate` says a margin cannot cover it | `sheet.MARGIN_MAX_MINUTES` | [OURS] |
| decisions without their own close | warned (`decisions_without_own_close`, at `schedule.close_margin`) when at least 1 decision at the close has its session's prices known after it (median `known_at` over the sheet's classes) | `validate.OWN_CLOSE_UNSEEN_MIN` | [OURS] |
| orders replaced before their session | refused (`[orders_cannot_fill]`) from a share of 0.5 of the decisions but the last; disclosed below | `execution.ORDERS_REPLACED_REFUSE_SHARE` | [OURS] |
| orders replaced before their session, minimum | refused only from 5 replaced decisions (with the share) | `execution.ORDERS_REPLACED_REFUSE_MIN` | [OURS] |
| orders of one name filling on one mark | one trade of the net units, one cost on the net value, split over the records by `|units|` | `execution.DefaultExecutor` | [OURS]: their fills cancel out in the market |
| order implied by a target | a target weight more than 1e-9 of equity from the held weight (carried values included) needs an order of the decision in the journal | `journal.ORDER_WEIGHT_TOL` | [OURS] |
| carried value at a non-positive equity | not added to the held weights | `engine`, `journal` | [OURS] |
| regular close, a tie | the earlier close | `schedule.regular_close` | [OURS] |
| fills waiting for publication | warned from a share of 0.1 of the fill sessions' closes known after the next decision | `validate.FILLS_WAIT_WARN_SHARE` | [OURS]: one close in ten |
| prices stop | a share of at least 0.9 of the names live at the start of a window of `stale_sessions + 1` closes going stale in it refuses the run (`[prices_stop]`), replayed before the run on the prints known by each close; no minimum class size; per class `prices_stop_share` (`off`, a share, or none: the universe's); none: off | `DelistingSpec.prices_stop_share`, `universe.StopWindow`, `universe.pre_run_checks` | [OURS] |
| names stopped together | at least 3 names of a class going stale with one last price on one close is disclosed (`names_stopped_together`) | `DelistingSpec.names_stopped_together` | [OURS] |
| price-stop window | `stale_sessions + 1` closes: a name printing on its last session goes stale that many closes later | `universe.StopWindow` | derived from the stale rule |
| sparse prints | names whose own median print spacing leaves at least `stale_sessions` sessions between prints: refused before the run at the class's price-stop share, else at 0.9 (`[sparse_prints]`), else disclosed (`sparse_names`) | `DelistingSpec.sparse_share`, `universe.pre_run_checks` | [OURS] |
| reused id | a name printing again after at least 60 sessions without a price is a new instrument (at least `stale_sessions + 2`); per class `resume_beyond_bound` (`new_instrument`, or `reverse` for permanent ids) | `DelistingSpec.reuse_after_sessions`, `resume_beyond_bound` | [OURS]: about 12 weeks on a weekday calendar |
| implausible growth | a single booked growth beyond x5 or /5 with no split in its segment is disclosed (`implausible_growth`) | `DelistingSpec.implausible_growth` (5) | [OURS] |
| whole-ledger disclosure ratio | 5 times the family's variants; out of the variant hash | `SearchSpec.ledger_family_ratio` | [OURS] |
| useful gain | 0.01, a return a year above the reference; out of the variant hash, in the sheet hash | `EvaluationSpec.useful_gain`, `sheet.USEFUL_GAIN_DEFAULT` | [OURS] |
| effective useful gain | `max(evaluation.useful_gain, threshold × 252)` when the threshold lies on the hypothesis' side of zero, for a return quantity, in the conclusion and `explain` | `sheet.effective_useful_gain` | [OURS] |
| useful gain below the threshold | refused only when moved from its default (a sheet at 0.01 loads whatever its threshold, as a run directory's `sheet.yaml`, which writes every default, must) | `sheet._evaluation_checks` | [OURS] |
| cash rate age | a rate dated more than 220 calendar days before a close is not used there | `RateSpec.max_age_days`, `sheet.RATE_MAX_AGE_DAYS` | [OURS]: two quarters plus about five weeks |
| slots | weight = score times `gross` over the names of the universe at the decision; the rest in cash; a score beyond 1 in size refused (`[slots_score]`); `weighting`, `net`, `max_weight` and the volatility fields refused, since nothing reads them | `PortfolioSpec.slots` | [OURS] |
| brief | what the person asked for, in no hash; `reason` at most 1,000 characters (`sheet.REASON_MAX`); `decided` names fields of the sheet, another path refused (`unknown_path`) | `BriefSpec` | [OURS] |
| volatility minimum | an `inverse_vol` weight needs 20 returns, or half of `vol_lookback` when that is less (at least 2) | `PortfolioSpec.vol_min_returns`, `sheet.VOL_MIN_RETURNS` | [OURS]: a standard error of the volatility of about 16 % at 20 returns |
| earlier sheet hashes | revision 1 (7beb545), revision 2 (8063f1a, before `useful_gain`) and revision 3 (0b08185, before `max_age_days` and `vol_min_returns`) are recognised by a run directory's check | `sheet.EARLIER_SHEET_REVISIONS`, `sheet.earlier_sheet_hash` | [OURS] |
| delisting return | long -30 %, short 0 %; reversed when prices resume | `DelistingReturn` | Shumway 1997 + [OURS] |
| price inputs | raw close plus corporate actions; re-based levels refused | `instruments.InstrumentBook.check_inputs` | market-data contracts + [OURS] |
| re-base detection | at least 20 past sessions rewritten by a common factor at one `known_at`, tolerance 1e-6 | `rebase_min_sessions`, `rebase_tolerance` | [OURS] |
| rows not on a session | a close, level or return refused (`[not_a_session]`), or dropped and disclosed per class; a dividend or split moved to the next session (its economic ex-date) in both modes, disclosed `actions_moved_to_session`; two action rows of one entity and series landing on one session refused (`[action_session_collision]`: one row with the summed dividend or the product of the split factors) | `non_session_rows`, `instruments.action_sessions` | [OURS] |
| value row dated after it was known | refused (`[dated_after_known]`) when dated after the first session following the local date (calendar time zone) of its `known_at`; actions exempt; rows known before their session's close are counted (`value_rows_known_before_close`) | `instruments.DATED_AFTER_KNOWN_SLACK_SESSIONS` = 1 | [OURS] |
| a dividend moved across a split | refused (`[dividend_crosses_split]`) when a post-split dividend on a non-session moves to a session with a split of its entity dated after it, up to that session; collisions and crossings read the latest non-neutral value of each date up to the period's end | `instruments.InstrumentBook.check_inputs` | [OURS] |
| unfilled orders | carried when their session closed before the next decision (`unfilled: carry_closed`, the default; `cancel` cancels them as unfilled), else cancelled and replaced at the next decision | `ExecutionSpec.unfilled`, `execution` | [OURS] |
| a class closing earlier | from 0.9 of a series' rows known before their session's close on the sheet's calendar, `value_rows_known_before_close` reads as a class closing earlier (one plain line) | `instruments.EARLY_CLASS_SHARE` | [OURS] |
| look-ahead test | k = 3 stratified decision cuts, truncation and injection, cold cache, the tested prediction recomputed | `EvaluationSpec.lookahead_cuts`, `lookahead_test` | [OURS] |
| performance target | < 60 s for 20 y x 500 entities x weekly decisions, without the look-ahead test | `tests/perf` | [OURS] |
| performance target, one instrument | < 60 s for 20 y x 1 instrument x daily decisions, look-ahead test, evaluation and files included, stated at 4 workers | `tests/perf/test_engine_speed.py` | [OURS] |
| look-ahead workers | library default 1; the reruns of all cuts in one process pool (`nulls.NULL_START_METHOD`); a rerun no process can run, or that fails in a process that was not forked, is run in the calling one, whose answer counts; the fork copies a process with native threads, as the null workers' does ("Workers", above), and has no time limit | `RunOptions.workers`, `lookahead_test(workers=)` | [OURS] |
| default run directory | `runs/backtest/<sheet id>/` next to the sheet | `cli` | spec |
| failed look-ahead test | the run directory is written, then exit 1 with `[lookahead_failed]` (a refusal) | `cli` | [OURS] |
| vacuous look-ahead test | exit 0 with a `[lookahead_vacuous]` warning on stderr; the result discloses `lookahead_vacuous` | `cli.VACUOUS_LOOKAHEAD_EXIT` | [OURS] |
| unreadable journal line | a failed check named `readable` (exit 1, `[journal_check_failed]`), not an error | `cli.UNREADABLE_CHECK` | [OURS] |
| an error before the run starts | with the run directory known, its earlier run files are removed and a `failed` status is written; a bad sheet without `--out` writes nothing | `cli` | [OURS] |
| an earlier run's files in the run directory | removed when a run starts there (`jobs.clear_run_files`) | `run_backtest` | [OURS] |
| run lock | `.run.lock` in the run directory, `flock` (released by the system when the process ends), removed after the run; without `fcntl`, a file created exclusively (a lock left by a killed process is removed by hand); a second run is `[run_in_progress]` | `jobs.run_lock`, `jobs.LOCK_FILE` | [OURS] |
| clearing a run directory | only with no run file in it, or a readable quant-lab `status.json`; else `[bad_out_dir]`, nothing removed; an input sheet among the run files is `[bad_out_dir]` | `jobs.check_clearable`, `cli` | [OURS] |
| a run directory whose status is not `completed` | `[run_not_completed]` in `check_journal` and `journal check`; no status file is accepted | `jobs.require_completed` | [OURS] |
| unexpected exception in `backtest run` | `[run_failed] <type>: <message>`, paths scrubbed, exit 1 | `cli` | [OURS] |
| report: initial equity | the first equity row, else `sheet.yaml`, else no curves | `report.backtest.INITIAL_EQUITY_SOURCES` | [OURS] |
| report: first-row initial equity | used when the first row's growth is above `1e-6` | `report.backtest.ROW0_MIN_GROWTH` | [OURS] |
| report: journal costs cross-check | the journal's trade costs equal `metrics.costs` times the initial equity within a relative `1e-9` (not for a bankrupt run) | `report.backtest.COSTS_RTOL` | [OURS] |
| report: non-finite return | carries the curve flat, counted under the chart | `report.backtest.CARRY_NONFINITE` | [OURS] |
| report: number formats | 4 significant digits; percentages with 2 decimals | `report.backtest.SIG_DIGITS`, `PCT_DECIMALS` | [OURS] |
| report: file names | `backtest-report-<run id[:12]>.<md\|html>` in the run directory | `report.backtest.RUN_ID_CHARS` | [OURS] |
| unexpected exception in `backtest report` | `[report_failed] <type>: <message>`, paths scrubbed, exit 1 | `cli` | [OURS] |
| paths in CLI output | a run directory relative to the sheet's folder when inside it, else its name | `cli` | [OURS] |
| journal entity listing | ≤ 500 | `journal.ENTITY_LISTING_MAX` | spec |
| prediction names listed | top and bottom 5 (the v1 field names `top5`, `bottom5` carry it) | `journal.TOP_N` | spec |
| weights reconcile (journal check and `Target`) | 1e-12 | `portfolio.WEIGHTS_TOL` (also `journal.WEIGHTS_TOL`) | [OURS] |
| positions, cash and equity recompute | 1e-10 times a scale: `max(1, |V|)` for positions, `max(1, |start|, sum |legs|, sum |moves|)` for cash, the gross book for equity | `journal.VALUE_TOL` | 1e-10 from the spec; the scales [OURS] |
| reference growth tolerance | a journal growth re-derives within `1e-10 * max(1, |R|)` (the reference sums in its own order) | `reference.GROWTH_TOL` | [OURS] (1e-10 as the value recompute) |
| reference fills | session, fill instant, `observed_at` and price equal, exactly | `journal.check_journal` | [OURS] |
| check with data on other data | refused (`[data_mismatch]`): the catalog the sheet builds must carry the run's data fingerprint | `journal.check_journal` | [OURS] |
| data fingerprint | the sorted inputs of every source (name, sha256 of the bytes read, rows, latest known-at, and the roles of the tables other than `observations`); a file changed on disk after its source read it refuses the run (`[source_changed]`) | `snapshot.collect_inputs`, `sources.files` | [OURS] |
| unfilled orders re-derived | an `unfilled` or `end_of_run` cancellation fails when the reference fills the order at or before it | `journal.check_journal` | [OURS] |
| reference staleness | at least `stale_sessions` sessions strictly between the mark known at a close and that close's session | `reference.ReferencePath.stale_closes` | `stale_sessions` from the sheet; the open interval [OURS], as the engine's register row |
| reference session margin | sessions listed 60 days (plus twice the lag) past the period's end, up to the calendar's last session, for a late decision's first tradable session (still missing: `[calendar_out_of_range]`) | `reference.SESSION_MARGIN_DAYS` | [OURS] |
| delisting legs re-derived | within `1e-10` times the sum of the absolute exit, correction and reversal terms | `journal.check_journal` | [OURS] |
| null last hash | binds an empty journal only (the genesis) | `journal.check_journal` | [OURS] |
| reference re-base detection | the median of one instant's ratios; at least `rebase_min_sessions` ratios within `rebase_tolerance` of it, the median off 1 by more | `reference.ReferencePath` | thresholds from the spec; the median rule [OURS] |
| Amihud–Hurvich slope (one-entity `signal_link`) | t referred to N(0, 1); at least 20 pairs; ρ̂ᶜ outside (−1, 1) is "not enough data"; `se`: `ols` (default) or `ewc` | `stats.predictive.amihud_hurvich`, `AH_MIN_N` | AH 2004 eqs. (7), (10); the reference distribution, the minimum and ρ̂ᶜ ≤ −1 [OURS] |
| check details shown | 5 failing lines, then a count | `journal.MAX_DETAILS` | [OURS] |
| ledger identity | `|cash + sum V - tally| <= 1e-10 * max(1, |tally|, |cash| + sum |V|)` (the gross book, so a large long-short book near zero equity passes), at every close and decision | `accounting.IDENTITY_TOL` | [OURS] |
| large re-pricing | a fill re-priced by more than 1 % of the equity then discloses `repricing_large` (decisions in between sized on the uncorrected equity, interest or financing on the phantom cash not undone) | `accounting.REPRICING_LARGE_SHARE` | [OURS] |
| rescale dust | a rescale's unattributed remainder above `1e-9` of its flows' scale is refused (`[ledger_rescale]`, a ledger bug); below, it joins the mark | `accounting.RESCALE_DUST_REL` | [OURS] |
| close through dust | a trade leaving `|V + tau| <= 1e-12 * max(|V|, |tau|)` closes the position exactly (scalar and batch paths) | `accounting.CLOSE_DUST_REL` | [OURS] |
| rebalancing dust | orders below 1e-15 units are not placed | `engine.DUST_UNITS` | [OURS] |
| max-weight cap noise | a name is over `max_weight` above `cap + 1e-15` | `portfolio.CAP_EPS` | [OURS] |
| stale check | stale when at least `stale_sessions` sessions lie strictly between the mark and the session (an open interval: one session of grace for publication) | `universe.DelistingPolicy.stale_mask` | `stale_sessions` 5 from the spec; the open interval [OURS] |
| sessions without a print | growth 1.0: the last close is carried, a zero return | `market.MarketReader` | [OURS] |
| market reader base margin | 21 sessions read before the window's base | `market.BASE_MARGIN_SESSIONS` | [OURS] |
| market reader calendar span | `k * 1.6 + 10` calendar days to find the last `k` sessions | `market.CALENDAR_DAYS_PER_SESSION`, `market.CALENDAR_MARGIN_DAYS` | [OURS] |
| `momentum` defaults | `lookback` 252, `skip` 21 sessions | `models.builtin.MomentumParams` | [OURS] |
| `moving_average` defaults | `fast` 50, `slow` 200 sessions | `models.builtin.MAParams` | [OURS] |
| formula limits | 2,000 characters, 200 pieces (names written out), windows of 1 to 1,260 sessions (2 at least for `stdev` and `volatility`, which one value does not define) | `rules.MAX_CHARS`, `rules.MAX_NODES`, `rules.MAX_WINDOW` | spec; the minimum of 2 [OURS] |
| formula brackets | at most 50 inside one another (Python's own limit changes with its version) | `rules.MAX_BRACKETS` | [OURS] |
| formula refusals | the refused word cut to 40 characters in the message | `rules.WORD_SHOWN` | [OURS] |
| formula names | at most 50 in `define` | `rules.MAX_DEFINITIONS` | [OURS] |
| `rule` defaults | `hold` none, `hold_max` 126 sessions (1 to 1,260), read only with `hold: until_opposite` | `models.rule.RuleParams` | [OURS] |
| `rsi` memory | Wilder's smoothing over exactly the last `5 * n` changes, seeded by the mean of the first `n`, so the value does not depend on how much history was read; with the look-back bound, `n` stops at 503 | `rules.RSI_WARMUP` | [OURS] |
| formula ties | two values closer than `1e-9` of their size are equal (levels: at least the highest level of the look-back), and two numbers closer than `1e-12`; a standard deviation or a computed divisor that small is 0, a typed divisor is meant | `rules.TIE_TOL`, `rules.TIE_FLOOR` | [OURS] |
| formula look-back | at most 2,520 sessions, windows inside windows added up | `rules.MAX_LOOKBACK` | [OURS] |
| one formula, one text | spaces, idle brackets, names and number formats make no other variant; `a < b` and `b > a`, or `2 * x` and `x * 2`, count as two tries | `rules.canonical` | [OURS] |
| unknown parts of a formula | a NaN on one side of `and` or `or` makes the whole condition NaN, whatever the other side | `rules.evaluate` | [OURS] |
| seed streams | `default_rng([seed, stream, ...])` with decision 0, look-ahead 1, injection 2, relabelling 3 (then the draw), dry run 4 (then the leg) | `engine.DECISION_STREAM`, `LOOKAHEAD_STREAM`, `INJECTION_STREAM`, `RELABEL_STREAM`, `DRYRUN_STREAM` | [OURS] |
| null draws | none by default (`nulls: not_run`); at least 20 when set (`[null_draws_too_few]`: p < 0.05 needs 1/(1 + B) < 0.05) | `NullsSpec.draws`, `sheet.NULL_DRAWS_MIN` | the minimum from the empirical p; off by default [OURS] |
| null kind | `auto` (relabelling, or the time shift on small universes), or forced `relabel` / `time_shift` | `NullsSpec.kind` | [OURS] |
| random-text leg | `auto` for models that read text, `off`; `random_text_draws` defaults to `draws` | `NullsSpec.random_text`, `NullsSpec.random_text_draws` | [OURS] |
| random-text draws that cannot run | refused (`[random_text_draws_unused]`) with `random_text: off` or no `draws`; on a model that reads no text, a `validate` warning | `sheet._evaluation_checks` | [OURS] |
| encoder-free baseline | declared in the sheet: `{encoder_free: {measure, measure_params}}` | `EvaluationSpec.baselines` | [OURS] |
| one-entity slope SE part | the augmented regression's OLS SE (the paper's iid assumption), or `ewc` | `EvaluationSpec.predictive_se` | Amihud and Hurvich 2004; the option from the spec |
| benchmark run | the benchmark's class alone, restricted to it at zero cost; static universe selected at midnight of `period.start`; `constant` model, `score` rule, long only, gross 1; the sheet's period, cash, schedule, execution and delisting policy | `inference.benchmark_sheet`, `inference.BENCHMARK_MODEL` | [OURS] |
| benchmark without history before the period | selected at its first price known at `period.as_of` (`survivorship_static` disclosed), not refused | `inference.benchmark_sheet(sheet, catalog)` | [OURS] |
| benchmark delisting | refused (`[benchmark_delisted]`): the sheet's `stale_sessions` and open interval apply, on the marks booked at each close | `inference.benchmark_run` | [OURS] |
| benchmark never held | refused (`[benchmark_never_held]`) | `inference.benchmark_run` | [OURS] |
| return-class benchmark gap | a session without a return (none arrives late) refused (`[benchmark_return_gap]`) | `inference.benchmark_run` | [OURS] |
| benchmark stale and catch-up sessions | stale: sessions of the period after its first booked print never booked as a print (or a late return); catch-up: the booked session after them (price and index) | `inference.benchmark_session_flags` | [OURS] |
| benchmark held late | disclosed when the sessions up to the first fill run past the first session decision 0's order can fill at | `inference.benchmark_run` | [OURS] |
| rank IC names | at least 3 names with a finite score and a finite next-period return per decision, else the decision is dropped (`ic_too_few_names`); ties take average ranks, all tied is `ic_constant` | `inference.IC_MIN_NAMES` | [OURS] |
| registered statistic minimum | fewer than 20 observations (pairs for Amihud-Hurvich) give `not_enough_data` | `inference.INFERENCE_MIN_N` | [OURS], as `AH_MIN_N` |
| run without a hypothesis | registers the excess return, `greater`, threshold 0 | `inference.NO_HYPOTHESIS` | [OURS] |
| benchmark stale sessions in the statistic | merged into the catch-up session, the strategy's return compounded over the same sessions; trailing ones dropped | `inference._benchmark_pairs` | [OURS] |
| booked entity returns | first-release growths placed as the attribution curve places them, whether held or not; no delisting return | `inference.booked_entity_returns` | first release from the spec; held or not [OURS] |
| null statistic | the registered HAR t; the raw estimate stored per draw | `nulls.NULL_STATISTIC` | [OURS] |
| relabelling donor map | stateless; `first_return` (default): a global permutation contracted to each date's scored set (a receiver's next scored name along its cycle); `circular`: the next scored name in a circular order; a skipped real decision replays `Prediction({})` | `nulls.RELABEL_MAP`, `nulls.relabel_step`, `nulls.relabel_predictions` | [OURS], replacing the spec's stateful map, which drifts toward the identity (pending a ruling) |
| null p floor | `1/K + 1/(1 + draws)`, n the median scored names a decision (over the decisions with a scored name), K = n! (`first_return`) or (n − 1)! (`circular`), disclosed (`null_p_floor_above_level`) when not below 0.05 | `nulls.null_p_floor`, `nulls.NULL_LEVEL` | [OURS] |
| null revision | 2 (bankrupt draws floored and cut on their own path), bound by every checkpoint head with numpy's version; bumped on any change to what a draw computes | `nulls.NULL_REVISION` | [OURS] |
| null draw bankrupt before a t | the worst value in the tested direction (`-inf` for `greater`, `+inf` for `less`, 0 for the two-sided abs t) on the compared and the net statistic when the p is computed, never dropped (the report's `draws_detail` keeps what was computed, NaN, with `bankrupt: no_t`, so a reader recomputing the p applies the same rule); counted with the cut draws in `null_draws_bankrupt`; under `on_bankrupt: continue` a draw without a t is dropped as before | `nulls.WORST_VALUE`, `nulls.null_score` | [OURS] |
| statistics after a bankruptcy | under `on_bankrupt: stop`: session series up to the bankruptcy session, decision series the decisions at or before its close (`dropped["after_bankruptcy"]`); benchmark pairs cut at the earlier bankruptcy of the strategy and the benchmark; the time shift's scored span and the one-entity series likewise | `inference.bankruptcy_cut`, `inference.live_decisions`, `inference.statistic_series` | the specification; the pairs' earlier cut [OURS] |
| metrics after a bankruptcy | sessions up to and including the bankruptcy session (the result's inference and card split too); turnover on the decisions strictly before its close and the cash legs on their intervals up to the one holding it; curve gaps and `equity_not_positive` on the attribution as booked | `inference.metrics_cut`, `BacktestResult.raw_attribution` | the specification; turnover, cash legs and gaps [OURS] |
| benchmark bankrupt first | the pairs end strictly before the benchmark's bankruptcy session, in either mode; disclosed `benchmark_bankrupt`, not a degraded reason | `inference._benchmark_pairs`, `inference.statistic_series` | [OURS] |
| bankrupt degraded reason | `bankrupt`, after the `not_enough_data` reasons in `degraded_reasons`; not attainable; exit 3 with `[bankrupt]` | `evaluate.BANKRUPT_REASON`, `cli.BANKRUPT_CODE` | the specification |
| net-bias disclosure | a relative gap above 1 % between the null's mean turnover and the real run's; `two_sided` sides by the null's mean net t; information on `p_net` only (the leg compares on gross) | `nulls.NET_TURNOVER_RTOL`, `nulls._net_disclosure` | [OURS] |
| relabelling minimum | every decision with fewer than 2 scored names, or one entity, is `[null_identity]` | `nulls.RELABEL_MIN_SCORED` | [OURS] |
| time-shift gap | lookback + horizon + 20 sessions, over the median sessions between decisions, rounded up, at least 1 decision, plus 1 decision period (the statistic's own return window, fill lag included) | `nulls.TIME_SHIFT_MARGIN_SESSIONS`, `nulls.TIME_SHIFT_EXTRA_PERIODS`, `nulls.shift_gap` | the 20 sessions and the rounding from the spec; the median and the extra period [OURS] |
| time-shift offsets | every offset in [g, T_d − g], at most `max_offsets` evenly spaced with both ends kept (`time_shift_offsets_thinned`); fewer than `min_independent` independent shifts (⌊T_d / g⌋), offsets, or offsets with a finite t give `not_enough_data`; a parameter off its default is disclosed (`time_shift_parameters_changed`) | `nulls.shift_offsets`, `evaluation.nulls.time_shift`, `nulls.TIME_SHIFT_MIN_INDEPENDENT` (the default) | spec; the thinning [OURS] |
| time-shift plan | before a run, from the decision schedule, assuming the first decision is scored; tight when the spare shifts cover less than the model's look-back | `nulls.time_shift_plan`, `nulls.ShiftPlan` | spec; tight [OURS] |
| nominal sessions per decision | 1 daily, 5 weekly, 21 monthly (no calendar read) | `nulls.NOMINAL_SESSIONS_PER_DECISION` | [OURS] |
| time-shift span | T_d counts the decisions from the first finite score to the last; decisions outside keep their real predictions | `nulls.shift_predictions` | [OURS] |
| time-shift p | the enumeration's (1 + #{at least as extreme}) / (1 + offsets), no Monte Carlo SE | `nulls.run_null` | spec |
| gross under the null | net attribution return plus the session's costs over the previous attribution equity (not a zero-cost rerun); 0 after a bankruptcy under `on_bankrupt: stop` | `nulls.gross_returns` | [OURS] |
| signal-link null batches | 50 draws computed together; a draw's value does not depend on its batch | `nulls.IC_BATCH` | [OURS] (speed) |
| random-text leg | applies when `ModelInfo.inputs` include `documents` or `vectors`; draw b reads `random_text_lookups(seed, b)` with the vector source's dimension and the unigram pool of the model's text sources at `period.as_of`, under the variant `random-text:<b>`, a fresh cache, the real run's booking | `nulls.needs_random_text`, `nulls.RANDOM_TEXT_INPUTS`, `nulls.random_text_inputs`, `stats.unigram_pool` | the specification (the pool's sources from the model parameters [OURS]) |
| null comparison | every leg (relabelling, time shift, random text) compares the gross HAR t for a strategy-return quantity, the net p beside it (`p_net`); `signal_link` compares the signal (`compared_on`) | `nulls.NULL_COMPARED_ON` | [OURS] (the null's turnover biases the net p); the time shift for one rule across legs (net 5.0 %, gross 6.0 %: no calibration gain); the random text for one rule (its cost-bearing size on gross unmeasured) |
| combined null p | the larger of the relabelling (or shift) p and the random-text p, each its compared (gross) p; a leg not run is left out; a net-bias disclosure does not block a leg | `nulls.combined_null_p` | [OURS] (the specification names one null p) |
| null checkpoint | `nulls/<kind>.jsonl` in the run directory: a head (sheet hash, data fingerprint, kind, statistic, model code version, the real predictions' hash, the observed value, and for the relabelling its map), then one `quant-lab/null-draw/v1` line per draw; status phase `random_text` or `time_shift`, the earlier status restored at the end | `nulls.NULL_CHECKPOINT_SCHEMA`, `nulls.NULL_DRAW_SCHEMA`, `jobs.PHASES` | [OURS] |
| null workers | library default 1; a process pool, fork on Linux only, spawn elsewhere, one BLAS thread per worker | `run_null(workers=)`, `nulls.NULL_START_METHOD` | [OURS] |
| null budget | 200 relabelling draws under 10 minutes on the perf world, stated at 4 workers | `tests/perf/test_null_speed.py` | spec (the worker count [OURS]) |
| session closes | memoised per calendar name | `pit.calendar.TradingCalendar.close_utc` | [OURS] (speed; same values) |
| next-period window | `(f_d, f_{d+1}]`, `f_d` decision d's first tradable session; the last decision to the run's last session (dropped from the rank IC, `ic_last_window`); a growth from before `f_d` left out (`return_spans_fill`) | `inference.next_period_returns` | [OURS] |
| delisted names in the next-period window | the policy's long delisting return once per name, in the window holding the delisting close, compounded with what was booked there; an earlier window where prints stop keeps its growths; later windows no return (`ic_after_delisting`); prints stopping with no delisting in the run: no return (`ic_partial_window`) | `inference.next_period_returns` | [OURS] |
| alpha series check | `registered_inference` refuses (`[bad_option]`) an alpha series whose benchmark, length or mean (beyond `1e-10 * max(1, |alpha|)`) differs from the recomputed Dimson regression | `inference.ALPHA_MATCH_TOL` | [OURS] |
| one-entity score holes | leading and trailing unscored decisions trimmed (`score_missing`); a hole inside is `series_hole`; the last decision's return is unused (no next score) | `inference.statistic_series` | [OURS] |
| statistic on top-level runs only | `RunOptions.statistic` on by default; partial runs and internal reruns carry none | `engine.RunOptions` | [OURS] |
| signal link and a benchmark | refused (`[benchmark_unused]`) | `HypothesisSpec` | [OURS] |
| family default | the sheet id (`"id"`), or the whole ledger (`"ledger"`); disclosed `family_defaulted` | `search.FAMILY_DEFAULT`, `search.effective_family`, `sheet.FAMILY_WHOLE_LEDGER` (`"*"`) | [OURS] |
| evaluation edits | enter the sheet hash (a new record); only those outside `VARIANT_HASH_EXCLUDED` enter the variant hash (a new trial) | `canonical_sheet`, `sheet.variant_hash` | [OURS] |
| variant hash | the non-default leaves of the canonical sheet, compared at every depth with their own field's default, without `VARIANT_HASH_EXCLUDED` (`question`, `family`, null and random-text draws, baselines, `equal_weight.exposure`, look-ahead cuts, `ruin_level`, metrics, `search.ledger_family_ratio`, `useful_gain`), params as the model validates them (`models.base.params_dump`), revision 2 | `sheet.variant_hash`, `sheet.variant_fields`, `sheet.VARIANT_HASH_EXCLUDED`, `sheet.VARIANT_REVISION` | [OURS] |
| bankruptcy | `stop` (floor at the bankruptcy session, statistics and metrics cut there), or `continue` | `evaluation.on_bankrupt` | [OURS] |
| ruin flag | off (0); a fall of `ruin_level` below the running peak of equity, in [0, 1) | `evaluation.ruin_level` | [OURS] |
| equal-weight exposure | `target_mean` (default), `realised_mean`, `declared`, or a number within ±10; a target-realised gap above 0.05 disclosed (`evaluation.equal_weight.target_gap`) | `evaluation.equal_weight.exposure`, `sheet.EW_EXPOSURE_MAX` | [OURS] |
| equal-weight at cash | an absolute exposure below 0.05 | `evaluation.equal_weight.cash_below` | [OURS] |
| net-leg correction | Šidák over the family's distinct variants (`trials.n`), not N_eff | `evaluate.net_leg` | the spec's correction rule |
| plain leg of a long-biased book | Šidák over the family's variants whenever the gap to the reference exceeds 0.2, whatever `evaluation.net_leg.exposure_threshold` (at most 1; a raised one is disclosed `net_leg_threshold_raised`) | `evaluate.FULL_N_GAP`, `evaluate.plain_leg_full_n` | [OURS] |
| route disagreement | `sidak_passes_dsr_does_not` when the Šidák p is below 0.05 and the DSR indication's 1 − DSR is not | `evaluate._route_disagreement`, `evaluate.DECISION_LEVEL` | [OURS] |
| correlation of two trials | the pairwise correlation times the overlap share n_common / √(n_i·n_j); extra directions or thresholds on one series added to N_eff (`test_variants`) | `search.rho_bar_matrix`, `search._trial_set` | [OURS] |
| net-leg exposure | the mean target net exposure (`target_mean`), or the realised one | `evaluation.net_leg.match` | [OURS] |
| net-leg reference and threshold | `equal_weight` (`alpha` needs a benchmark: `[benchmark_missing]`; `cash`), a net exposure more than 0.2 from the reference | `evaluation.net_leg.against`, `evaluation.net_leg.exposure_threshold` | [OURS] |
| reference exposure | 0 for `excess_return`, 1 for `active_return`; none for `alpha` and `signal_link` | `evaluate.REFERENCE_EXPOSURE` | spec |
| comparisons | cash, matched equal-weight, benchmark, alpha; against 0, uncorrected, the hypothesis' direction (`greater` for `two_sided` or none) | `evaluate.COMPARISONS` | spec; the direction rule [OURS] |
| low beta | `|beta_dimson| < 0.2` discloses `benchmark_explains_little`; at or above it, with the plain leg judging an excess return, `excess_return_carries_beta` | `evaluate.BENCHMARK_LOW_BETA` | [OURS] |
| proposed null draws | 200, the confirmatory minimum | `validate.PROPOSED_NULL_DRAWS` | spec |
| null run-time estimate | opt-in; one timed draw scaled to the proposed draws (or the time shift's offsets) over the workers; never in `result.json` | `evaluate(null_estimate=)`, `RunOptions.null_estimate`, `backtest run --null-estimate` | spec; opt-in [OURS] |
| annualised minimum detectable effect | a return per session × 252, the Sharpe form × √252; none for a rank correlation or a slope | `evaluate._mde` | spec; none for non-returns [OURS] |
| Amihud–Hurvich oversize disclosure | one-sided, `rho_c` at least 0.95 (or unknown) | `inference.AH_PERSISTENT_RHO` | [OURS] |
| cost multiples | the net excess at 2x and 5x the declared costs, from the booked costs (first order: the sizing does not follow; borrow and financing not scaled); each tests beating cash (`direction` `greater`, whatever the hypothesis' direction), and a non-positive gross mean reads "does not beat cash before costs" | `costs.COST_MULTIPLES` | spec |
| break-even cost | `1e4 mean(g) / mean(v)` bp of the traded value; `mean(g) / mean(k)` of the declared costs; a non-positive gross mean reported as computed | `costs.cost_sensitivity` | spec |
| decimal cash rate above one | under `cash.rate.units: decimal`, a rate whose absolute value is above 1.0 on the series known at `period.as_of` warns `decimal_rate_above_one` ("did you mean units: percent?") | `validate.DECIMAL_RATE_WARN_ABOVE` | spec |
| high cash rate | a rate above 0.15 a year (15 %), read in the declared units, anywhere on the series known at `period.as_of` warns `cash_rate_high` | `validate.CASH_RATE_WARN_ABOVE` | [OURS] |
| traded class | a class no universe name can reach (its `entities` disjoint from a static list or, with the data, none of its printed entities a universe name) does not keep the costs question open; without the data an unrestricted class counts as traded | `validate.traded_classes` | spec; the reach rule and "none reachable counts all" [OURS] |
| cost tiers of the costs answer | 5 + 25 bp borrow (liquid large caps), 10 + 50 (mid caps), 25 + 150 (small caps or hard to borrow), 0 + 0 (frictionless: `no_costs` warned for the trading cost; free borrowing is not warned) | `validate.COST_TIERS` | [OURS] |
| varying exposure | the holding-time weighted sd of the targets' net weights above 0.1 discloses `timing_not_tested`; the rule name without it | `nulls.NET_EXPOSURE_VARIES_SD` | [OURS] |
| net leg identical to its baseline | a judged series whose sd is at most 1e-9 times the strategy's returns' (rounding: a rule holding every name): t 0, p 1, no MDE, disclosed `net_leg_identical_to_baseline`, not degraded | `evaluate.judged_inference`, `evaluate.NET_LEG_IDENTICAL_TOL` | [OURS] |
| exposure rounding | net exposures rounded to 12 decimals, so a mean target of 1.1 matches a baseline declared at 1.1 | `evaluate.EXPOSURE_DECIMALS` | [OURS] |
| net leg exposure bound | the matched equal-weight book is held within ±10; a book beyond it cannot be judged: decision degraded (`net_leg_exposure_clamped`, `[exposure_clamped]` on the command line, the equal-weight comparison's `reason`), `NetLeg.exposure` the bound and `exposure_raw` the book's; the scaled benchmark and the alpha build no book and read the raw exposure | `evaluate.net_leg_exposure`, `evaluate.EXPOSURE_CLAMPED_REASON`, `sheet.EW_EXPOSURE_MAX` | [OURS] |
| matched book's exposure | the mean target net exposure, each target weighted by the sessions it is held | `evaluate.target_exposure` | [OURS] (the realised ratio drifts with the market and leaves a beta in the judged series) |
| reference bankrupt in the net leg | the judged series ends strictly before the reference's bankruptcy session, in either mode; a reference bankrupt first degrades the decision (`net_leg_reference_bankrupt`, `[reference_bankrupt]` on the command line) and the equal-weight comparison carries it as its `reason` | `evaluate.judged_series`, `evaluate.REFERENCE_BANKRUPT_REASON` | [OURS] |
| time-shift parameters | 20 independent shifts, a 20-session gap margin, at most 500 offsets, `max_offsets >= min_independent`; another value of any is a new try | `evaluation.nulls.time_shift`, `search.keyed_sheet` | spec; `max_offsets` [OURS] |
| common dates of the search correlations | 252 per-session dates, 60 per-decision dates | `evaluation.search` | spec; 60 [OURS] |
| look-ahead failure detail | cut to 200 characters, before the state hint | `lookahead.DETAIL_MAX`, `lookahead.STATE_HINT` | [OURS] |
| look-ahead cuts | drawn among informative decisions (not skipped, a finite score), among all when none is | `lookahead_test` | [OURS] |
| look-ahead vacuous status | no failure and no informative tested decision | `LookaheadReport` | [OURS] |
| look-ahead booking cut | the close of the decision's first tradable session (where its orders can first fill, any lag), or 1 µs before the next decision or the root; truncated only; reruns keep the run's `measure_cache` option | `lookahead.BOOKING_CUT_SESSIONS` | [OURS] |
| look-ahead injected rows | 20 per observation table (`n_inject`), and 20 junk vectors per vector source | `lookahead_test(n_inject=20)` | the core's `with_future_rows` default |
| injected rows anchored on t | up to 50 visible entities (a sample when more), their last 3 valid dates re-versioned and 1 backfill in the 10 days before, known within 7 days | `registry.FUTURE_ANCHOR_ENTITIES`, `FUTURE_ANCHOR_DATES`, `FUTURE_BACKFILL_DAYS`, `FUTURE_ANCHOR_SECONDS` | [OURS] |
| junk vectors | N(0, 1000) per coordinate | `lookahead.JUNK_VECTOR_SCALE` | [OURS] |
| dry-run extra look-ahead cuts | the refits after decision 0 and the universe changes, at most 10: every refit first, the rest stratified among the changes on `default_rng([seed, DRYRUN_STREAM, 0])` | `dryrun.DRYRUN_EXTRA_CUTS_MAX`, `dryrun.extra_cuts` | the instants from the spec; the cap, the refits first and the exclusion of the first fit [OURS] |
| dry-run look-ahead cuts | 20 stratified cuts, or the sheet's `lookahead_cuts` when larger | `dryrun.DRYRUN_LOOKAHEAD_CUTS` | spec |
| dry-run finite-draw floor | the location criterion is untestable (a failure) with fewer than 20 finite draws on a side | `dry_run_sheet(min_finite_draws=)`, `sheet.NULL_DRAWS_MIN` | [OURS] |
| dry-run rank IC comparison | median universe per decision of at least 3 names (`IC_MIN_NAMES`), else the gross t | `dryrun._compared` | [OURS] |
| dry-run criteria and file | `DEFAULT_CRITERIA`: 20 cuts, 3 fast-path draws, 20 random-text draws, 200 null draws, z 3.29, 20 finite draws; recorded in `dryrun.json` (`DRYRUN_SCHEMA`, `quant-lab/backtest-dryrun/v1`) as used | `dryrun.DEFAULT_CRITERIA`, `dryrun.DRYRUN_SCHEMA` | the cuts and z from the spec and phase 1; the draw counts [OURS] |
| run, rerun and evaluation threads | one BLAS thread (`threadpool_limits(limits=1, user_api="blas")`, OpenMP left alone, safe across threads) for a whole run, its evaluation, the look-ahead test, a null leg and a dry run; one per pool worker | `engine.one_blas_thread` | [OURS] |
| dry-run real run | recorded in the search ledger (`kind_of_run: "dryrun"`); its own look-ahead test off (the dry run's replaces it) | `dryrun.dry_run_sheet` | the record from the spec; the test off [OURS] |
| dry-run fast path | 3 draws of the main null, prepared replay equal to a replay without it (equity frame, journal lines but `replayed` and the hashes); offsets spread evenly, from 1 when too few, the real predictions when there is none | `dryrun.DRYRUN_FAST_PATH_DRAWS` | [OURS] |
| dry-run random-text location | 20 random-text draws against the main null (the sheet's draws, else 200); compared on the rank IC t for ranking sheets of several names or `signal_link`, the gross t for other strategy returns, the registered t for one-entity `signal_link`; z 3.29 | `dryrun.DRYRUN_RANDOM_TEXT_DRAWS`, `dryrun.DRYRUN_NULL_DRAWS`, `dryrun.Z_LOCATION`, `dryrun.location_check` | phase 1's `null_location`; the statistic choice and the draw counts [OURS] |
| dry-run random-text leg on a sheet that turns it off | run all the same | `dryrun.dry_run_sheet` | [OURS] |
| dry-run comparison that cannot run | a failure (`untestable`, `no_comparison`, `null_identity`) | `dryrun.dry_run_sheet` | [OURS] |
| dry-run null-inputs leg | information only, never in the verdict | `dryrun.dry_run_sheet` | phase 1's `passes_rule` |
| look-ahead failed and vacuous boxes | "look-ahead test failed on m of k tested decisions (D decisions)", "look-ahead test vacuous: none of the k tested of D decisions had a finite score" | `LookaheadReport.box_text` | passed text from the spec; the others [OURS] |
| replay | every decision the run reaches has an entry: a prediction, or `None` to predict; a missing one is `[bad_replay]` | `engine.run_backtest` | [OURS] |
| look-ahead cold cache | the rerun's input services (or a factory's) with `cache=None`, so its engine makes a fresh `MeasureCache` | `lookahead._fresh_inputs` | cold cache from the spec; the route [OURS] |
| `measure_score` max age | 400 days, inclusive (`known_at >= t_d - max_age_days`) | `models.builtin.MEASURE_SCORE_MAX_AGE_DAYS` | 400 from the spec; inclusive [OURS] |
| `measure_score` day bound | `max_age_days` and `window_days` at most 36,500 | `models.builtin.MEASURE_SCORE_MAX_DAYS` | [OURS] |
| validate questions | the eleven questions, their wording, options and consequences; open while the field is not declared (`timing` also needs a choice that changes what `auto` runs) | `validate.QUESTIONS` | the list from the spec; wording, options and the open rule [OURS] |
| run lock retry | `run_lock` retries the exclusive lock for 0.05 s (every 0.005 s), opening the path afresh at each try, before `[run_in_progress]`, so a status probe's instant shared lock never refuses a starting run; a file system without `flock` is `[lock_unsupported]` | `jobs.LOCK_RETRY_SECONDS`, `jobs.LOCK_RETRY_STEP` | [OURS] |
| status probe tries | a status that moves between the two reads around the probe is probed again, 3 times at most | `jobs.OBSERVE_TRIES` | [OURS] |
| never-priced names shown | the first 5, sorted | `engine.NEVER_PRICED_SHOWN` | [OURS] |
| validate answers | an option and the default are patches of dotted sheet paths; `<...>` strings are placeholders | `validate.Option`, `validate.Question` | [OURS] |
| universe that never changes | warned over a period longer than 5 years; a static entity leaves when its last print is stale against the latest one (the sheet's `stale_sessions`), a members entity when a row is 0 or below | `validate.UNIVERSE_TURNOVER_MIN_YEARS` | 5 years from the spec; the leave rules [OURS] |
| benchmark question options | the first 5 entities of the class with a price known at `period.as_of`, sorted | `validate.BENCHMARK_CANDIDATES_MAX` | [OURS] |
| `selected_at` answer | midnight of `period.start` in the calendar's time zone, in UTC | `validate` | [OURS] |
| evaluation baselines | the declared ones in order, then the benchmark; `required_baselines`: `equal_weight` for `rank`, `quantile`, `top_k` or a median universe of at least 10 names (a members universe before a run counts), `encoder_free` for an encoder-based measure, `benchmark` when the hypothesis names one; a missing one is warned `baseline_missing` | `evaluate.required_baselines`, `evaluate.CROSS_SECTIONAL_RULES` | baselines from the spec; the rule [OURS] |
| benchmark baseline's quantity | its own excess return, in the hypothesis' direction and threshold (0 for `signal_link`) | `evaluate.run_baseline` | [OURS] |
| baseline metrics | `performance_metrics` with the journal's turnover and the cash legs, without building the journal | `evaluate.run_baseline` | as the result |
| search correction | `sidak` with N_eff on the registered p for every hypothesis (the family's full n for a long-biased book's plain leg [OURS]); the DSR beside it for `excess_return` and `alpha`, `greater`, threshold 0, an indication; `none` without a hypothesis (each quantity its own Sidak p) | `evaluate.DSR_QUANTITIES`, `evaluate.DSR_LEVEL` | spec; the Šidák route's size measured in `tests/calibration/test_sidak_route.py` |
| unrecorded run | counts as the only trial (N_eff = 1), `search_not_recorded`; degraded (`not_recorded`), never attainable, exit 3 | `evaluate.evaluate`, `evaluate.NOT_RECORDED_REASON` | [OURS] |
| seed twins | the null draws of seed twins (same series and settings, another seed; any family, a dry run included) are pooled into one Phipson–Smyth p, the longest series of each seed; the relabelling and the random text only; a twin without usable draws is `seed_twin_draws_missing`, which blocks only `significant` | `evaluate.POOLED_NULL_KINDS`, `evaluate.SEED_TWIN_DRAWS_MISSING_REASON`, `search.seed_twin_runs` | rule 9 of the daily review of 2026-12-24 (Marc); the missing-draws rule [OURS] |
| draws of one seed | the p of a seeded shuffle test stands on the longest series of draws made for its seed and settings; draws match within a relative 1e-9 (absolute 1e-12); fewer draws than an earlier run whose draws cannot be used is `seed_twin_draws_missing`; an unknown number counts as 200 | `search.same_seed_runs`, `search.null_draws_asked`, `search.LAST_VERSION_WITHOUT_COUNT`, `evaluate.DRAWS_MATCH_RTOL`, `evaluate.DRAWS_MATCH_ATOL`, `evaluate.UNKNOWN_DRAWS_NEEDED` | decision of 2026-12-28 (Marc); the tolerance, the matching and the 200 [OURS] |
| draws a pass needs | a relabelling passes only on at least 200 draws, its seed's longest series and its twins' included, with or without a usable statistic; fewer is `null_draws_too_few_to_pass`, which blocks only `significant` | `evaluate.NULL_PASS_DRAWS_MIN`, `evaluate.NULL_DRAWS_TOO_FEW_REASON` | decision of 2026-12-29 (Marc); counting the draws made [OURS] |
| quantities without a hypothesis | the excess return; alpha and active return with `evaluation.benchmark`; the rank IC on several entities; each `greater` against 0 | `evaluate.evaluate` | the list from the spec; the direction [OURS] |
| years needed cap | beyond 100 years the conclusion says these data cannot settle it | `conclusion.YEARS_NEEDED_CAP` | [OURS] |
| years needed | `years × (detectable / gain beyond the threshold)²` with the gain `max(observed, useful gain)` (two-sided: the larger of the distance from the threshold and the useful gain beyond it), proposed only above the years used and when the bar was not cleared | `conclusion.figures` | [OURS] |
| conclusion sentence rounding | 1 decimal for a return a year, 2 for a Sharpe ratio, whole years; `numbers` at full precision | `conclusion.SENTENCE_PCT_DECIMALS`, `conclusion.SENTENCE_SHARPE_DECIMALS` | [OURS] |
| null draws proposed | a conclusion whose shuffle test did not run, or would pass on too few draws, proposes 200 draws | `conclusion.PROPOSED_NULL_DRAWS` | [OURS] (the confirmatory minimum) |
| shuffle-test reasons in the conclusion | `independent_shifts_below_min`, `finite_shifts_below_min`, `null_draws_below_20`, `null_p_floor_above_level`, `seed_twin_draws_missing`, `null_draws_too_few_to_pass` block only "significant"; the main test still answers cannot conclude (noise) and no useful gain | `conclusion.NULL_REASONS` | [OURS] |
| average position said beside a benchmark | more than 0.1 (10 points of the money) from 1 | `conclusion.EXPOSURE_APART` | [OURS] |
| conclusion precedence | cannot answer, then no useful gain (before significant: a real but small gain reads "no useful gain"), then the corrected p, then the shuffle test | `conclusion.status_of` | [OURS] |
| hard to conclude | `validate` warns `hard_to_conclude` when the Sharpe ratio needed is above 1.0 | `validate.CAN_CONCLUDE_WARN_SHARPE` | [OURS] (few strategies show more) |
| tries before a run | the family's recorded variants, plus one unless this variant hash is recorded; one without a ledger | `validate.validate_sheet` (`ledger`) | [OURS] (raw variants: pessimistic against N_eff) |
| Sharpe needed before a run | `(q(1 − a*) + q(0.80)) / √years` (`sharpe_needed`) and `q(1 − a*) / √years` (`bar_needed`), `q` Student's t on the run's EWC degrees of freedom, `a*` Šidák over the tries | `conclusion.sharpe_needed`, `conclusion.bar_needed` | [OURS] (independent-returns approximation) |
| minimum detectable effect | 5 % at the corrected (Sidak) level, 80 % exact power on the noncentral t, t form; the Sharpe form beside it (`dsr_form`) for DSR-indicated hypotheses | `evaluate.DECISION_LEVEL`, `evaluate.MDE_POWER` | spec; the Sharpe form [OURS] |
| main null kind | `auto`: relabelling when the run's median universe has at least 10 names, else the time shift | `explain.RELABEL_MEDIAN_MIN`, `evaluate.evaluate` | [OURS] (the spec: universes under 10 entities) |
| forced relabelling that is the identity | reported `refused` (`null_identity`), the decision unattainable | `evaluate.evaluate` | [OURS] |
| attainable | false when a null leg did not run, was refused or lacks data, `degraded_reasons` is not empty (a bankruptcy included), there is no hypothesis, the corrected analytic leg is missing (`analytic_leg_unavailable`) or the null p is NaN | `evaluate.evaluate` | [OURS] |
| null draws in the decision | a leg with fewer than 20 usable draws is `null_draws_below_20` | `evaluate.NULL_DRAWS_MIN_P` | from the empirical p |
| result timings | the null reports in `result.json` leave out `seconds` and `workers` (the `Evaluation` keeps them) | `result` | [OURS] |
| stale null checkpoint in a run directory | moved to `nulls/<kind>.stale.jsonl`, the leg rerun, `null_checkpoint_discarded` (also a head that differs only in the observed value, or a file the leg refuses with `[bad_checkpoint]`: rerun once); an explicit `checkpoint=` stays `[bad_checkpoint]` | `evaluate.STALE_SUFFIX` | [OURS] |
| N_eff of exploratory quantities | one N_eff, from the trials of the stored (excess-return) series, for every quantity of a run without a hypothesis | `evaluate.evaluate` | [OURS] |
| ledger check in the result | the run's prefix only: chain and the prefix's series files | `evaluate._prefix_check` | [OURS] |
| equal-weight book | `constant` model of value sign(ν), `score` rule, long only for ν > 0, gross abs(ν), net ν (short only below 0); at cash below `cash_below`, no sheet built | `evaluate.baseline_sheet`, `evaluate.run_baseline`, `evaluate.cash_metrics` | the realised exposure from the spec; the short-only book and the cash book [OURS] |
| realised net exposure | `equity_weighted`: the sum of net exposure over the sum of booking equity over the live sessions (booking above 0), cut at the bankruptcy session in either mode; `mean_of_ratios` kept; a diagnostic beside the target mean (the baseline's exposure only under `realised_mean`, clamped to ±10 then, as the target mean is, `exposure_clamped`); with the declared net and the holding-time weighted sd of the targets' net weights (a decision without a target carries the previous one) | `evaluation.equal_weight.realised`, `evaluate.exposure_of`, `evaluate.declared_exposure` | spec (the realised exposure); the equity weighting, the clamp and the weighting of the sd [OURS] |
| baselines on the strategy's sessions | a built or benchmark baseline is measured up to the strategy's bankruptcy session under `stop`; a baseline bankrupt itself is noted and disclosed (`baseline_bankrupt`) | `evaluate.run_baseline` | [OURS] |
| required baselines | `validate` warns the baselines `evaluate.required_baselines` asks for (row above) and the sheet does not declare, the benchmark aside | `validate._required_baselines` | baselines from the spec; the rule [OURS] |
| confirmatory null draws | at least 200, null and random-text draws | `study.validate.MIN_CONFIRMATORY_NULL_DRAWS` | phase 1 |
| `measure_score` entity match | the member's value, any scheme unless `entity_scheme` is set | `models.builtin.MeasureScoreParams` | [OURS] |
| `measure_score` ties | later `known_at`, then later `released_at`, then larger `doc_id` | `models.builtin.MeasureScore` | [OURS] (as the core's `previous_event`) |
| `measure_score` window | `mean_window` over `(t_d - window_days, t_d]`, NaN values dropped; `window_days` required, refused with `latest` | `models.builtin.MeasureScoreParams` | [OURS] |
| `measure_score` evaluation clock | `evaluate_at: document` (default) or `decision` | `models.builtin.MeasureScoreParams` | [OURS] (both equal by the core's measure contract) |
| `measure_score` look-back | `ceil(max(max_age_days, window_days) * 252 / 365)` sessions | `models.builtin.SESSIONS_PER_YEAR`, `DAYS_PER_YEAR`, `measure_score_lookback` | [OURS] |
| measure cache key | (measure, params sha256, rule hash or empty, card hash or empty, data fingerprint, source, doc id, `eval_at`, variant, basis, `strict_encoder`); the visible set is (fingerprint, `eval_at`) | `cache.MeasureKey` | spec key by visible set; the equivalence [OURS] |
| substituted inputs | need a variant other than `"real"` when a cache is used | `engine._run_inputs`, `MeasureScore` | the spec's key by draw; the refusal [OURS] |
| measure cache lifetime | a fresh cache per run, on by default; a given cache must carry the run's fingerprint | `engine._run_inputs`, `RunOptions.measure_cache` | per run from the spec |
| text-path benchmark bound | 120 s for 100 entities, monthly documents over 10 years, weekly decisions, `novelty.terms` | `tests/perf/test_text_speed.py` `BOUND_S` | [OURS] |
| periods per year | 252, on every calendar: a `24/7` calendar's annualised figures (CAGR, volatility, Sharpe, annual MDE and costs) are therefore off by a factor tied to 365/252 | `metrics.PERIODS_PER_YEAR` | [OURS] |
| flat-curve threshold | a standard deviation (or the square root of the EWC long-run variance) at or below 1e-12 gives no ratio | `metrics.ZERO_SD_TOL` | [OURS] |
| volatility and Sharpe dispersion | `ddof=1`; Sortino's downside deviation `sqrt(mean(min(x, 0)^2))` against 0 | `metrics.performance_metrics` | [OURS] |
| turnover | one-way: half the journal's `sum |target - held|`, mean per decision and total per year of sessions | `metrics.performance_metrics` | [OURS] |
| exposure | mean over sessions of gross and net exposure over the booking equity, sessions with booking equity at or below zero left out | `metrics.performance_metrics` | [OURS] |
| costs, financing, borrow, interest | the cash legs of the run's intervals (from decision 0) over the initial equity; paid legs positive | `metrics.performance_metrics` | [OURS] |
| most orders cancelled | warned when `unfilled_orders / orders_placed > 0.5` | `result.CANCELLED_WARN_SHARE` | [OURS] |
| card split sides | before: sessions on or before the cutoff; after: sessions after it (as the core's encoder split) | `result.build_strategy_result` | [OURS] |
| card split cutoff for a model without one | the encoder of `measure_params.vector_source`, its training cutoff else its release date | `result._card_cutoff` | spec (the encoder's effective cutoff); the lookup [OURS] |
| first-release gap | the booked positions at each mark session earning the latest total returns and the cash return (positions, so no division by a non-positive equity) | `result.first_release_curve` | [OURS diagnostic] |
| plain box wording | "indication, not a test" and the list of what the run does not show | `result.EXPLORATORY_ANSWER`, `result.DOES_NOT_SHOW` | the answer from the spec; the list [OURS] |
| status error | absolute paths replaced by `<path>` (a token that starts like a POSIX, home, Windows drive or UNC path), cut to 500 characters | `jobs.scrub_paths`, `jobs._ABS_PATH`, `jobs.ERROR_MAX` | [OURS] |
| status file mode | 0644 (the temporary file is created 0600) | `jobs.STATUS_MODE` | [OURS] |
| `sheet.yaml` | the sheet as hashed (no source config, `None` fields left out) with label and description | `jobs.sheet_document` | [OURS] |
| search ledger | `~/.quant-lab/ledger/`, after `RunOptions.ledger` and `QUANT_LAB_LEDGER`; the family is the sheet's `family`, else its sheet id (`search.FAMILY_DEFAULT`), `"*"` the whole ledger | `search.resolve_ledger`, `search.effective_family` | spec; the family default [OURS] |
| ledger lock | exclusive, `fcntl.flock` (POSIX) or `msvcrt.locking` (Windows), 30 s timeout (`[ledger_locked]`), polled every 10 ms | `search.LOCK_TIMEOUT_S`, `search.LOCK_POLL_S` | [OURS] |
| ledger chain | entries hash-chained as the journal; a partial last line ignored, then removed by the next write | `search` | [OURS] |
| ρ̄ pairs | at least 252 common sessions (`evaluation.search.common_dates_session`) or 60 common decisions (`common_dates_decision`) by the run's frequency, the larger for another frequency (60 decisions: below 60 effective observations for an IC on overlapping return horizons); clipped to [0, 1]; 0 without a pair; the minimum used in `TrialSet.min_common`; a non-default value disclosed `search_parameters_changed` on a recorded run | `search.COMMON_DATES_MIN`, `search._common_dates_min`, `evaluate._search_changed` | 252 spec; 60 and the fallback [OURS] |
| identical statistic series | comparable `signal_link` variants with read, hash-checked, identical series (`statistic_key`, finite pairs, `-0.0` as `0.0`, exact equality) and the same inference hash are one trial in N, ρ̄ and the trial-Sharpe variance (`merged_identical`); a strategy-return series, a missing or changed file and an entry without an inference hash never merge | `search.statistic_key`, `search.effective_trials`, `search.MERGE_QUANTITIES` | [OURS] |
| `identical_series_merged` | disclosed with the count of merged variants when `merged_identical > 0`; the plain box's N_eff line names it | `evaluate.evaluate`, `result` | [OURS] |
| `search_parameters_changed` | disclosed on a recorded run whose `evaluation.search` is not the default, naming the minimum its own pairs need | `evaluate.evaluate` | spec |
| constant series | a series with fewer than 2 distinct finite values never merges | `search.MERGE_MIN_DISTINCT` | [OURS] |
| the test of a series | the variant fields of `hypothesis`, `evaluation` and `seed` | `search.inference_hash`, `search.INFERENCE_HASH_BLOCKS` | [OURS] |
| common-dates floor | `evaluation.search` minimums at least 30 (correlation SE about 0.18) | `sheet.COMMON_DATES_FLOOR` | [OURS] |
| quantity without a hypothesis | `excess_return`, for comparability | `search.NO_HYPOTHESIS_QUANTITY` | [OURS] |
| stored statistic of a run without `res.statistic` | its per-session excess return, under quantity `excess_return` | `search.ledger_statistic` | [OURS] |
| a variant | a distinct sheet hash, data fingerprint, model code (its source; for a plugin its package version too, for a shipped model `search.SIGNAL_CHANGED_IN`) and replay hash (evaluation edits included); a recorded replay discloses `replayed_run_recorded` | `search.variant_key` | spec + [OURS] (the spec counts sheet hashes) |
| a variant's series | its latest completed uncut run; a cut run only when it has no uncut one | `search.effective_trials` | [OURS] |
| N_eff | `effective_n` on the variants in a qualifying pair; the others independent | `search.effective_trials` | Bailey and López de Prado 2014 + [OURS] |
| trial-Sharpe variance | from the chained completion entries of every comparable variant | `search.effective_trials` | [OURS] |
| lock failure other than held | `[ledger_lock_unsupported]` at once (a local disk is needed; NFS `nolock` locks per client) | `search._try_lock` | [OURS] |
| ledger directory not writable | `[ledger_unwritable]` at once, naming `QUANT_LAB_LEDGER` and `ledger=False` | `search._ledger_io` | [OURS] |
| interrupted write | moved aside to `entries.partial-<instant>`; a whole entry without its newline refused (`[ledger_partial_line_valid]`) | `search.SearchLedger` | [OURS] |
| ledger off the home one | a recorded run outside `~/.quant-lab/ledger/` discloses `ledger_not_default` (route, first entry, runs, variants) | `search.ledger_route`, `search.is_home_ledger`, `evaluate._ledger_disclosures` | [OURS] |
| renamed and seed-twin variants | `variant_in_other_family` (the variant fields without the sheet id in another family of the prefix; read later, an identical stored series too), `seed_twin_in_other_family` (without the seed either) | `search.variant_in_other_family`, `search.seed_twin_in_other_family`, `search.rename_hash`, `search.seedless_hash`, `search.NEUTRAL_FIELDS` | [OURS] |
| `n_eff_unreliable` | comparable variants more than the run's observations | `search.effective_trials` | Bailey and López de Prado 2014 |
| `explain` silent fields | `schema`, `sources.*.kind` | `explain.EXPLAIN_SILENT` | [OURS] |
| `explain` numbers | `{:g}`, or the exact shortest form when `{:g}` would round | `explain.EXPLAIN_FORMAT`, `explain.fmt_number` | spec (`{:g}`); the exact fallback [OURS] |
| `explain` block order | header, period, universe (sources and classes), schedule, signal, portfolio, execution, cash and costs, hypothesis, evaluation | `explain.BLOCKS` | [OURS] |
| `explain` relabelling threshold stated | `nulls.kind: auto` relabels when the median universe has at least 10 names | `explain.RELABEL_MEDIAN_MIN` | spec (10 entities); the median [OURS] |
| one entity in `explain` | a static universe of exactly one entity | `explain` | [OURS] |
| defaults of a draft | daily, at the close; 5 bp a trade; cash earns nothing; equal slots; long only unless a short is asked; excess return above cash, useful gain 1 %; the equal-weight book beside, at full exposure; no shuffle test; return a year and volatility shown | `brief.DEFAULTS` | [OURS] |
| start of a completed draft | the first day an instrument has the signal's longest window behind it, when the draft asks for none or an earlier one | `brief.complete` | [OURS] |
| time to run | 10 ms a decision and 3 s to start, one instrument, 4 cores, rounded up to the minute; several instruments and the shuffle test are said to take longer | `brief.RUN_SECONDS_PER_DECISION`, `RUN_SECONDS_TO_START` | [OURS]: measured |
| a rule often not computable | said before the recap's table from 20 % of the decisions | `brief.BLIND_SHARE_FIRST` | [OURS] |
| risk of a large multiple | said when `portfolio.gross` is above 3: the move that loses everything | `brief.GROSS_RISK_FROM` | [OURS] |
| names a recap lists | 5 in the sentence, 10 found in the data table (those missing are all listed) | `brief.NAMES_SHOWN`, `COVERAGE_SHOWN` | [OURS] |
| a store covers a period | its first and last prices are within 5 sessions of the period's | `connect.market.STORE_EDGE_SESSIONS` | [OURS] |
| a store holds the days between | at most 2 % of the period's sessions missing between its first and last prices | `connect.market.STORE_MISSING_SHARE` | [OURS] |
| a file's split compared with its closes | factors outside 0.67 to 1.5, prices on adjacent sessions; refused when the move is within 10 % of none or of `f`, and not nearer `1 / f` (log scale) | `connect.files.SPLIT_CHECK_BAND`, `SPLIT_FIT_TOLERANCE` | [OURS] |
| a hard move on a split day | above 25 % either way once the split is counted: a note | `connect.files.SPLIT_NOTE_MOVE` | [OURS] |
| the store's and the live series are one instrument | the median ratio of their raw closes is within 1 % of 1 | `connect.market.SAME_SERIES_TOLERANCE` | [OURS] |
| a free key's limits | 50 requests an hour, 1,000 a day, 500 symbols a month | `connect.market.FREE_REQUESTS_PER_HOUR`, `FREE_REQUESTS_PER_DAY`, `FREE_SYMBOLS_PER_MONTH` | as market-data publishes them; copied [OURS] |
| a file's prices without `known_at` | known at their session's close | `connect.files.CLOSE_RULE` | spec |
