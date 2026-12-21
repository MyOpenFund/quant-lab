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
    returns), in hours; `null` when the decision read no price;
- **the universe:** `{count, hash, entities}`, names listed only up to 500;
- **the model:** `refit`, `model {name, version}`, `state_fingerprint` (what the latest `fit` returned);
- **the prediction:** `{hash, count, nan_count, top5, bottom5}`; the hash covers every score sorted by
  entity, NaN written as null; the top and bottom lists rank the finite scores, ties by entity;
- **the portfolio:** `target {weights, cash}` (`null` for a decision skipped with holdings kept),
  `equity_at_decision`, `exposure {gross, net}` of the target (of the holdings when there is no target),
  `turnover` (sum of `|target weight - held weight|`), `skipped`;
- **its interval**, from `t_d` to the next decision (to the root's instant after the last one):
  - `trades` (decision instant, fill instant, `observed_at`, units, value, price, cost);
  - `cancelled`: orders cancelled on a stale entity (`stale`), still pending at the next decision
    (`unfilled`, at that decision) or pending when the run ends (`end_of_run`);
  - `cash {start, legs, end}`, the legs being interest, financing, borrow, costs, late entries
    (`segment_deltas`), delisting and reversals;
  - `positions {entity: {start, steps, end}}` for every position touched or held, with steps applied in
    order: `["g", R]` multiplies by a mark's growth, `["t", tau]` adds a trade value, `["c", x]` adds a
    correction's P&L, `["d", V]` closes the position at a delisting (its value goes to cash);
  - `growths {entity: [[session, R], ...]}`, every mark booked, held or not;
  - `equity_end`;
- **the chain:** `prev_hash` and `hash`.

`hash` is the sha256 of the line's canonical JSON without `hash`: sorted keys, no whitespace, UTF-8, NaN
(any non-finite float) as null, datetimes as aware UTC ISO strings, dates as ISO dates. The first line's
`prev_hash` is `journal_genesis(sheet_hash, data_fingerprint)` = sha256 of
`quant-lab/journal/v1|<sheet_hash>|<data_fingerprint>`, so a journal is bound to its variant and its data;
the last hash is bound into the result.

`BacktestResult.journal` builds the lines on first access, so a run that never reads its journal (a replay,
a look-ahead rerun, a null draw) does not pay for it. On 20 years x 500 entities x weekly decisions the
journal holds about 200 MB of JSON: building it takes about 15 s, writing it about 10 s, checking it about
8 s.

### The check without data

`check_journal_lines(lines, *, last_hash=None, genesis=None)` re-derives the bookkeeping from the lines
alone and returns a `JournalCheck` with one `CheckItem` per check; a detail names the failing lines
(`line 2: ...`, the first five, then a count):

| Check | What it requires |
|---|---|
| `chain` | every hash matches its line; every `prev_hash` is the previous hash (the genesis, when given, for line 0) |
| `monotone_decisions` | decision ids follow each other, instants strictly increase, the view is at the decision instant |
| `fills_after_decisions` | each trade belongs to its line's decision and fills, and is observed, strictly after it and no later than the next decision |
| `weights_reconcile` | target weights plus cash sum to 1 within 1e-12; only a skipped decision has no target |
| `positions_recompute` | each `end` is `start` with the steps applied, and each `start` is the previous line's `end` |
| `cash_recomputes` | `end = start + legs - trade values + delisted values`; the start is the previous end; trade values match the trade steps and costs the costs leg |
| `equity_recomputes` | positions plus cash equal `equity_end` and, at the start, `equity_at_decision`; the next line's `equity_at_decision` equals `equity_end` |
| `last_hash_bound` | the last hash (the genesis for an empty journal) equals `last_hash`, when given |

Value checks pass within `1e-10 * max(1, |V|)`. The check certifies bookkeeping, not the absence of
look-ahead.

## Parameters register

| Parameter | Value | Where | Source |
|---|---|---|---|
| journal entity listing | ≤ 500 | `journal.ENTITY_LISTING_MAX` | spec |
| prediction names listed | top and bottom 5 | `journal.TOP_N` | spec |
| weights reconcile | 1e-12 | `journal.WEIGHTS_TOL` | spec |
| positions, cash and equity recompute | `1e-10 * max(1, |V|)` | `journal.VALUE_TOL` | 1e-10 from the spec; the `max(1, |V|)` scale [OURS], as in the ledger identity |
| check details shown | 5 failing lines, then a count | `journal.MAX_DETAILS` | [OURS] |
| rebalancing dust | orders below 1e-15 units are not placed | `engine.DUST_UNITS` | [OURS] |
