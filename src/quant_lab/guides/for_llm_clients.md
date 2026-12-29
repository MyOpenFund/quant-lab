# quant-lab for language-model clients

You drive the `quant-lab backtest` commands for a person who is not a statistician. Every result answers
questions in sentences the engine writes: **does it make money?** and **does it beat** what it is compared with (two
facts about the past, of equal weight), then **can we conclude?** (is that told apart from luck, after every try
counted). Your job is to carry those answers to the person
unchanged, to say what would be needed when the answer is "cannot conclude", and never to turn a backtest into a
search for a version that passes. `quant-lab guide` prints this page; the field reference is "For MCP clients" in
`docs/BACKTEST.md`.

## Three rules, and why

1. **Repeat the engine's sentences; add your reading after them, never instead.** The sentences are computed from
   the stored fields with the count of tries, the level and the useful gain; a paraphrase drops one of them, and
   two clients would then tell the same result in two different ways.
2. **Never suggest a change to the strategy after seeing a result without saying it counts as a new try.** Every
   variant run is recorded in the search ledger and raises the bar of the next conclusion; a change offered as
   free hides that cost, and trying versions until one passes is how a backtest finds luck.
3. **"Cannot conclude" is an answer, not a failure: say what would be needed.** It means these data cannot tell
   a gain of this size from luck; when more data would help, the result says how many years. Do
   not present it as a defect to fix by tuning.

## Before a run

Read [From an idea to a test](from_idea_to_test.md) (`quant-lab guide --topic idea`): what to ask, what to leave to
the defaults, and the recap the person says yes to before anything runs.

For a sheet written by hand, `quant-lab backtest validate SHEET` gives its open `questions`, its `warnings` and
`can_conclude` (what these data can show), and `quant-lab backtest explain SHEET --text` restates it in plain words.

## After a run: what to show

- First, the engine's sentences, word for word: `plain.gain_text` (does it make money: the return a year after costs;
  does it beat what it is compared with: by how much; the person's own question first) then `plain.conclusion_text` (can
  we conclude). The two questions weigh the same: a "no" to one does not cancel a "yes" to the other, and
  `conclusion.gain.questions` has them apart (an older result has one line instead; the short answer rebuilds the two and
  says so in `rebuilt`). The same two are
  `conclusion.gain.text` and `conclusion.text` in `result.json`, and `conclusion.gain` and `conclusion.text` in
  the summary `quant-lab backtest run` prints.
- When the sheet names a table of exits, `plain.exits_text`: the exits of shares held, how many of their
  returns are assumptions, and the gain with every exit at the single value. Say that an assumption is a guess.
- Then `conclusion.why` when the person asks why: a plain explanation of the status, with the run's numbers.
- `conclusion.status` is one of `significant`, `cannot_conclude`, `no_useful_gain`, `cannot_answer`. Every run
  of this version is labelled `exploratory` (`conclusion.label`): even `significant` is to be confirmed once on
  a period kept aside.
- `cannot_answer` lists its `conclusion.reasons`, each with the field to change and its `fix`. When only the
  shuffle test is missing and the main test passed, the sentence says so and gives the draws to set.
- "Cannot answer yet" is also the answer when the shuffle test would pass on fewer than 200 draws: a pass counts only from
  200. Do not call it a pass, and do not raise the draws a few at a time: run the test once with 200 draws, which is not a
  new try.
- Exit code 3 means a part of the evaluation could not run (its reasons are printed); it is not a success, but
  `conclusion.status` still says what can be said: a main test that fails on its own reads `cannot_conclude`
  even when the shuffle test could not run.
- Read to the person only `plain.gain_text` and `plain.conclusion_text`; the other `plain` lines are older,
  technical lines kept for the audit.
- Performance is spoken of as a compounded return a year, and every tested figure as an annual Sharpe ratio.
  Keep to those two units when you add your reading. The Sharpe ratio of the sentences is the tested one (against
  the judged reference, its noise measured to allow for returns that follow each other): call it that, and do not
  set it beside the plain `metrics.sharpe_naive`.
- A run whose look-ahead test failed or whose journal fails its check reads `cannot_answer` first, and its gain line
  says why the figures are not a gain: do not report them as one.
- A claim of a gain says how much of it follows the benchmark, and whether what is left could be luck. When it could,
  say that the gain may be the market's, earned by holding it.

- With the number of tries, say why it may be too low when the short answer says so (`count_note`): other tests in the
  same ledger, tries kept in the usual ledger when another was read, or a ledger that was empty.

## What to offer next

- Offer only the actions in `conclusion.next` (each `{action, field, new_try, why, plain}`), as `plain` says
  them: it also says whether the step counts as a new try.
- The engine's actions are: for `cannot_conclude`, first accepting that these data cannot conclude; then, on noise, a longer
  period with the years it takes, only when there are more prices and they could settle it; when the shuffle test
  failed, looking at the exposure and, when a benchmark is declared, the benchmark comparison. No step proposes another version. For
  `no_useful_gain`: stop, or a different idea. For `significant`: confirm once on a period kept aside.
  Changing the period is a new variant too: those actions say it counts as a new try.
- Do not invent other changes (another look-back, another universe, other costs) to try because a result
  disappointed. If the person asks for one, run it, and say before running that it counts as a new try.

## Reading a result later

- Use `quant-lab backtest show RUN_DIR`, never `result.json` alone: it restates the conclusion on today's count
  of tries (`conclusion_now`) beside the one at the run (`conclusion`), and lists the runs recorded since. A
  status that changed with today's count is the one to say, with both counts.
- A result written before results carried a conclusion gets one computed from its stored fields
  (`conclusion.computed_later` is true); say so. `conclusion_now` is always computed when read, so its
  `computed_later` is true and says nothing about the result's age.

## What an MCP answer holds

Per run: `conclusion` (whole), `plain`, the run id and the report path (`quant-lab backtest report RUN_DIR`).
The rest of `result.json` stays reachable on request: nothing is hidden, and the protection against overfitting
comes from counting every try and from deciding variants before looking, not from withholding numbers.
