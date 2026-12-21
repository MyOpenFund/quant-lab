# Backtest engine

The decision-date engine of `quant_lab.backtest`. This page grows with the engine; the sheet reference,
clocks, marks and fills, the ledger, the look-ahead test and the input services are added with the CLI.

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
    (`unfilled`, at that decision) or pending when the run ends (`end_of_run`);
  - `cash {start, legs, end}`, the legs being interest, financing, borrow, costs, late entries
    (`segment_deltas`), delisting and reversals;
  - `positions {entity: {start, steps, end}}` for every position held at the start or the end of the interval
    or with a step (a name only marked, never held, is in `growths` alone), with steps applied in order:
    `["g", R]` multiplies by a mark's growth, `["t", tau]` adds a trade value, `["c", x]` adds a
    correction's P&L, `["d", V]` closes the position at a delisting (its value goes to cash);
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
| `fills_after_decisions` | each trade belongs to its line's decision and fills, and is observed, strictly after it and no later than the next decision; its session is not before the decision date (no upper bound: a print may be known before its session's UTC date); a decision without a target has no trade; no name is both filled and cancelled; an `unfilled` cancellation is at the next decision, a `stale` one inside the interval, an `end_of_run` one on the last line |
| `weights_reconcile` | target weights plus cash sum to 1 within 1e-12; only a skipped decision has no target; target names are in the listed universe; exposure and turnover recompute from the target and the positions' starts over `equity_at_decision` |
| `positions_recompute` | a listed position is held or stepped; each `end` is `start` with the steps applied; a `d` step is the running value it closes; the `g` steps are, in order, among the entity's growths; each `start` is the previous line's `end`, and a position the previous line ended non-zero is listed; with the genesis given, line 0 holds nothing at its start (its cash start is the equity) |
| `cash_recomputes` | `end = start + legs - trade values + delisted values`; the start is the previous end; the legs are the ledger's; trade values match the trade steps, costs the costs leg, and no cost is negative |
| `equity_recomputes` | positions plus cash equal `equity_end` and, at the start, `equity_at_decision`; the next line's `equity_at_decision` equals `equity_end` |
| `last_hash_bound` | the last hash (the genesis for an empty journal) equals `last_hash`, when given |

Value checks pass within `1e-10` times a scale: `max(1, |V|)` for a position, `max(1, |start|, sum |legs|,
sum |trade and delisting moves|)` for cash, and the gross book (`sum |V| + |cash|`) for equity, so a large
book with little cash left checks as well as a small one. The check certifies bookkeeping, not the absence of
look-ahead. Without the data it cannot re-derive the cash legs (interest, financing, borrow, late entries,
delisting and reversals), a correction's P&L, a growth's value or a trade's `units x price`: it checks that
they add up, not that they are right. Nor can it verify an unlisted universe (over 500 names: only its count binds), the `replayed` flag or `mark_age_hours`.

## Booking notes

- A late action or a late return (an entry first known after its session) is booked to cash at its
  `known_at`, grown to the current mark, and attributed whole to its own session in the attribution curve; it
  is not split between the session and the growth that followed.
- The ledger identity (`cash + sum V` equals the P&L tally) is checked at every session close and at every
  decision; a breach is `[ledger_identity]`, a ledger bug.
- A sheet without a cash rate discloses `no_cash_rate` (cash earns nothing, negative cash pays the spread
  only); a declared rate with no value known on a day discloses `cash_rate_missing` with the day count.
- `RunOptions.out_dir`, `lookahead` and `measure_cache` are accepted and not used yet. A run with the
  look-ahead test on (the sheet's `evaluation.lookahead_check`, or `lookahead=True`) discloses
  `lookahead_not_run` ("look-ahead test not run in this version"); `out_dir` discloses `out_dir_ignored`
  and `measure_cache=False` discloses `measure_cache_ignored`.

## Parameters register

| Parameter | Value | Where | Source |
|---|---|---|---|
| journal entity listing | ≤ 500 | `journal.ENTITY_LISTING_MAX` | spec |
| prediction names listed | top and bottom 5 (the v1 field names `top5`, `bottom5` carry it) | `journal.TOP_N` | spec |
| weights reconcile (journal check and `Target`) | 1e-12 | `portfolio.WEIGHTS_TOL` (also `journal.WEIGHTS_TOL`) | [OURS] |
| positions, cash and equity recompute | 1e-10 times a scale: `max(1, |V|)` for positions, `max(1, |start|, sum |legs|, sum |moves|)` for cash, the gross book for equity | `journal.VALUE_TOL` | 1e-10 from the spec; the scales [OURS] |
| check details shown | 5 failing lines, then a count | `journal.MAX_DETAILS` | [OURS] |
| ledger identity | `|cash + sum V - tally| <= 1e-10 * max(1, |tally|, |cash| + sum |V|)` (the gross book, so a large long-short book near zero equity passes), at every close and decision | `accounting.IDENTITY_TOL` | [OURS] |
| close through dust | a trade leaving `|V + tau| <= 1e-12 * max(|V|, |tau|)` closes the position exactly (scalar and batch paths) | `accounting.CLOSE_DUST_REL` | [OURS] |
| rebalancing dust | orders below 1e-15 units are not placed | `engine.DUST_UNITS` | [OURS] |
| max-weight cap noise | a name is over `max_weight` above `cap + 1e-15` | `portfolio.CAP_EPS` | [OURS] |
| stale check | stale when at least `stale_sessions` sessions lie strictly between the mark and the session (an open interval: one session of grace for publication) | `universe.DelistingPolicy.stale_mask` | `stale_sessions` 5 from the spec; the open interval [OURS] |
| sessions without a print | growth 1.0: the last close is carried, a zero return | `market.MarketReader` | [OURS] |
| market reader base margin | 21 sessions read before the window's base | `market.BASE_MARGIN_SESSIONS` | [OURS] |
| market reader calendar span | `k * 1.6 + 10` calendar days to find the last `k` sessions | `market.CALENDAR_DAYS_PER_SESSION`, `market.CALENDAR_MARGIN_DAYS` | [OURS] |
| `momentum` defaults | `lookback` 252, `skip` 21 sessions | `models.builtin.MomentumParams` | [OURS] |
| `moving_average` defaults | `fast` 50, `slow` 200 sessions | `models.builtin.MAParams` | [OURS] |
| seed streams | `default_rng([seed, stream, ...])` with decision 0, look-ahead 1, injection 2 | `engine.DECISION_STREAM`, `LOOKAHEAD_STREAM`, `INJECTION_STREAM` | [OURS] |
