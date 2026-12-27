# Point in time

A backtest that reads one row from the future is worthless, and the error is silent: the numbers look
fine. quant-lab therefore makes "what was known when" a property of every record and gives every reader a
single door, the `PointInTimeView`, that serves what was known at an instant and nothing else. This page
describes the clocks, the view, how look-ahead is tested, and the two kinds of look-ahead no data clock
can see (the encoder's and the researcher's).

## Clocks

- **Documents** have two clocks: `released_at` (when the text says it was issued) and `known_at` (a
  `KnownAt`: the instant the text was available to a reader, its kind, for example `published`, and its
  basis, how the instant was established). `known_at` is never before `released_at`
  (`[released_after_known]`).
- **Series** are bitemporal (`SeriesFrame`): each value has a `valid_date` (the day it describes), an
  `observed_at` instant and a `known_at` instant. A revised value is a new row with the same key and a
  later `known_at`; every version is kept.
- **Events** are dated by `event_time`; an event derived from a document becomes known only when the
  document does (`event_known_at`: the later of the two).
- **Vectors** carry no clock: they are a lookup keyed by chunk id, and point-in-time filtering happens
  through the chunks the view serves.

Every datetime is timezone-aware and converted to UTC; a naive one is refused (`[naive_datetime]`), a
missing one in a series table too (`[missing_time]`). File
sources refuse malformed rows instead of dropping them silently (`problems()` lists each with its code;
a read that would include one fails with that code), and count the rows dropped on purpose (an
exclusion list, imprecise dates without opt-in).

## The view

`PointInTimeView(catalog, as_of)`:

- documents are kept when `known_at <= as_of` (or `released_at`, with `basis="released_at"`, which exists
  only to read the text describing an event at the event's own time, never to build a signal); chunks
  follow their document;
- series keep every version with `known_at <= as_of` (`.asof` gives the latest of each value);
- events are kept when `event_known_at <= as_of`;
- vectors are served only for chunk ids the same view has already served through `chunks()`
  (`[unserved_chunk]` otherwise), so a vector cannot leak a document the view does not show.

Sources are not trusted: the view filters what a source returns and re-checks every row before it
returns it; a row past `as_of` at that point raises `LookAheadError`. Two reads use later information on
purpose and are disclosed in `ex_post_metadata` (and in every report): a system-knowledge table (for
example a static reference list, declared as such with the reason it may be read without the clock), and
an encoder whose effective cutoff is on or after the date of `as_of` (refused instead with
`strict_encoder=True`). Every call is recorded in `access_log`.

A table of exits (source `files.exits`: why each share left the market) is outcome data without a clock. The view
serves no such source: any read of it is refused. The backtest reads it only to book an exit
(see [exits by reason](BACKTEST.md#exits-by-reason)).

`view.at(t)` gives a view of the same catalog at an earlier instant `t` (a later one is refused with
`[after_as_of]`); its disclosures are added to the parent view's. `view.at(t, track=True)` also keeps a
`tree_access_log`: its own records and those of every view derived from it, so a decision's reads through
child views (a measure computed at a document's own instant, for example) are all accounted for.
A measure cache that serves a stored value re-logs, through an internal path of the view, the reads and
disclosures that computed it, so the logs are the same as on a computation. `view.encoder_card(source)` returns a
vector source's encoder card; like `table_role`, it is metadata and is not logged.

**Fast series paths.** A view family (a root view and every view derived from it with `at`) shares
one sorted index per table, built at the first read, so repeated reads at many instants cost no per-row
Python loop:

- `series(source, id)` keeps its contract (every version known at `as_of`, in source order);
- `series_since(source, id, after)` returns the rows that became known in `(after, as_of]`, sorted by
  (`known_at`, `valid_date`, `entity`): what a backtest books between two decisions. A system-knowledge table
  has no stream (`[system_knowledge_stream]`);
- `rows_since(source, id, after)` returns the same rows in the same order as plain tuples (entity, valid date,
  value, `known_at`, `observed_at`), with the same refusals and the same access record (`series_since`), clocks
  cut to the microsecond: what the engine reads at each decision, without building a table;
- `panel(source, id, entities=, start=, end=)` returns the latest known version of each (entity, valid date)
  as a date × entity table (NaN where there is no row), updated incrementally when successive instants
  increase;
- `panel_first_known(source, id, entities=, start=, end=)` returns, on the same cells, the instant each was
  first known (int64 ns; `np.iinfo("int64").max` where there is no row): the order a reader that met the rows
  one by one saw them in (the backtest's market reader decides a reused id's restart on it). It is a logged read;
  on a system-knowledge table it is disclosed and its instants are clamped to `as_of`.

The first three are covered by the truncation-invariance tests; a new root view, for example on a truncated
catalog, starts with an empty index.

## Availability

`AvailabilityRule` maps a `known_at` instant to the first trading session whose close may use it. The
local date is taken in the calendar's own time zone (daylight-saving changes come from the calendar); on a
session day the cutoff instant is the earlier of `cutoff_local` on that day and that day's close (early
closes included); `cutoff_local` is `close` (the rule's default: the close itself) or a naive local time.
At or after the cutoff instant, or on a non-session day, the next session is used; `lag_sessions` adds
more. Instants are compared, not times of day, which gives the same answers wherever a close falls on its
session's local date and lets a `24/7` calendar (its close at 00:00 of the next day) trade a row known
before its close the same session. So on XNYS a text known at 16:00:01 New York on a Friday is first
tradable on Monday, one known at 15:59 the same Friday. Studies keep the 16:00 cutoff they declare
(`availability.cutoff_local`, default "16:00"), and `PanelDesign` defaults to a 16:00 cutoff, the same
answers as the close on XNYS.

Designs use it as follows:

- **Event design.** With `close_to_close` alignment, the reaction is measured on the first session whose
  close is strictly after the event (after-hours events move to the next session); with
  `event_time_aware`, on the first session whose observation instant is after it. Events whose shifted
  placebo windows would leave the series are dropped as `edge` and counted.
- **Panel design.** A document's row date is its first tradable session; the row's decision instant is
  that session's effective cutoff. Universe membership and series controls are read as known strictly
  before the decision instant, so a membership change published later is never used (the universe has no
  survivorship). The sample can still have some: a row whose own entity's series ends inside a window (a
  delisting, a merger) is dropped by default (`own_series_ended: drop`), which keeps only entities that
  survived the window. Such drops are warned (`series_ended`) and disclosed in the report's limitations
  and plain box; `own_series_ended: to_cash` keeps those rows instead, at their last observed price and
  then in cash. A window `(a, b)` covers the sessions `a..b` after the row date; a tested window with
  `a <= 0 <= b` straddles the decision (its return mixes moves before and after it) and is a validator
  problem (`window_straddles_decision`: refused in a confirmatory run, a warning otherwise).

**A row's text is read at the row's instant.** Each row's measures are computed in a view at the row's
own instant, not at the study's `as_of`: the decision instant for a panel row (`known_at` basis), the
aligned instant (`event_time + post_after`) for an event row (the view's basis). An event whose document
was published after that instant (an event file records no `known_at`, so the event is known at its
`event_time` while its document may come days later) cannot be measured: its row is dropped under
`item_not_known` with its id, a `[item_not_known]` warning is recorded, and the report's limitations and
plain box say how many rows were left out. Late documents are a property of the data, so the run
discloses them rather than refusing; the dry run, which checks every kept event, calls such a study
suspect. A row instant after `as_of` reads at `as_of`.

Rows are never filled with zero: every drop is counted by reason in the result and in the report.

## Testing for look-ahead

`Catalog.truncated(t)` removes everything known after `t`; `Catalog.with_future_rows(t, rng)` adds
adversarial rows known after `t` (new documents, revised and back-filled values with extreme numbers,
events known later than their time). `assert_truncation_invariant(fn, catalog, t)` runs a computation on
the plain view, the truncated catalog and the catalog with future rows, all at `t`, and requires the same
result. A computation that reads around the view, or fits something on the whole sample, changes between
them.

Every measure follows one rule: an item's value depends only on what was known at the item's
availability time, so a view at any later instant gives the same value. The dry run checks this rule for
every measure of a study, on the real catalog, at row instants spread through the sample (see
[INFERENCE.md](INFERENCE.md)): truncation invariance at each instant, equality between the value at the
instant and the value in the study's `as_of` view, and a measure that cannot read its own item at its row's
instant counts as look-ahead. It also checks, for every kept event, that the item document is known at the
row's instant. A measure deliberately fitted on the full
sample (`novelty.tfidf` with `fit_scope="full_sample"`) exists to show that this check catches it.

## Encoder look-ahead

An encoder trained on text that describes the events of a study can "know" the outcome. Each vector
source carries an `EncoderCard`; its effective cutoff is the stated training cutoff, else the release
date (an upper bound). Every test on an encoder-based measure is split:

- rows whose local date is on or before the cutoff (the encoder may have read about them) and rows after
  it are estimated separately;
- after the cutoff, inference needs at least 20 events (event designs) or 12 periods (panels); below that
  the estimate is reported for information and not tested, and the plain answer cannot be "yes" on it;
- every encoder-based test needs an encoder-free sibling on the same target (word counts or a
  point-in-time TF-IDF), so the result can be compared without the encoder;
- the report discloses the encoder, the basis of its cutoff, the share of rows before it and the split.

## Researcher look-ahead

A measure that takes hand-written anchors (for example the words or passages that define a theme for a
sub-graph) can encode what the researcher already knew. Such a measure must declare when its anchors were
written (`anchors_authored_at`, timezone-aware); a confirmatory run refuses anchors written after the
registration commit. The dates are recorded in the result and printed in the report's disclosure.

## Snapshots

`create_snapshot(catalog, dir)` writes a manifest of every input the catalog reads: its name (source name
and file name, never a path), sha256, row count and latest known-at. Its id is the hash of those inputs,
so the same data gives the same id: the same bytes under the same names (a file saved with CRLF line ends has
another id than its LF copy). An input also carries the roles of its source's tables other than `observations`
(`roles`, from the source's `table_roles()`, written only when there are some): a catalog that reads a table as
system knowledge has another id than one that reads it on the clock, and a catalog without such a table keeps
the id it had before roles were recorded.

File sources read each file once, hash those bytes and parse them (peak memory at load holds the bytes and the
parsed data together: about twice a multi-GB file), so the fingerprint names the data served. `fingerprint()`
refuses with `[source_changed]` a file the disk no longer holds as read (rebuild the catalog) and with
`[source_not_found]` a file deleted since; a run takes that fingerprint (`collect_inputs(basis="loaded")`).
`verify_snapshot` hashes the disk as it stands (`basis="disk"`, the sources' `disk_fingerprint()`, forwarded by
every catalog view) and refuses a catalog whose inputs differ (`[snapshot_mismatch]`, naming the changed, missing
and added inputs), and one that read other bytes than the disk now holds (`basis="read"`: rebuild it). The gate requires the registration
commit to predate the snapshot, and a confirmatory run checks that it read the snapshot the gate checked.
