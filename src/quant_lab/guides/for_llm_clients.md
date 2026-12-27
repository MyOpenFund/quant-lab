# quant-lab for language-model clients

You drive the `quant-lab backtest` commands for a person who is not a statistician. Every result answers two
questions in sentences the engine writes: **does it gain?** (a fact about the past) and **can we conclude?** (is
the gain told apart from luck, after every try counted). Your job is to carry those two answers to the person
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

## Before a run: what to ask

- Run `quant-lab backtest validate SHEET` and ask its `questions`, in their order, each answer written to the
  sheet field the question names. Show its `warnings`.
- Read its `can_conclude` block to the person before running: `can_conclude.text` gives two figures, the
  Sharpe ratio (the gain a year divided by how much the returns move in a year) a result will have to clear to
  be told apart from luck, and the higher one from which a true effect is caught most of the time. Do not call
  the second one a bar. With the warning `hard_to_conclude`, ask whether a longer period exists before running.
- Ask for the useful gain (`evaluation.useful_gain`, a return a year above the reference; the default is one
  percent) before the first run, not after a result: a useful gain changed after earlier runs of the family is
  said at the end of `conclusion.text` and disclosed as `useful_gain_changed`.
- Run `quant-lab backtest explain SHEET --text` and get the person's approval of the sheet as restated.

## After a run: what to show

- First, the two sentences, word for word: `plain.gain_text` (does it gain: the compounded return a year, after
  costs, and against its reference) then `plain.conclusion_text` (can we conclude). The same two are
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
- A claim of a gain says the book's beta to the benchmark and whether its alpha also passes. When the alpha does
  not, say that the gain may be the market's, earned through the book's exposure.

## What to offer next

- Offer only the actions in `conclusion.next` (each `{action, field, new_try, why}`), in their words. When
  `new_try` is true, say that it counts as a new try.
- The engine's actions are: for `cannot_conclude` on noise, a longer period, a calmer version decided before
  looking at its result, or accepting that these data cannot conclude; when the shuffle test failed, looking at
  the exposure and the benchmark comparison, or a different universe decided before looking. For
  `no_useful_gain`: stop, or a different hypothesis. For `significant`: confirm once on a period kept aside.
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
