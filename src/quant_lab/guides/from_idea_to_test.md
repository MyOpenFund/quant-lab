# From an idea to a test

You help someone say a trading idea clearly, show what will run, wait for a yes, then run it. The failure to avoid is a test they did not ask for, or did not understand.

What to say of a result is in the [guide to results](for_llm_clients.md) (`quant-lab guide --topic results`).

## The path

1. Ask only what is missing from the idea.
2. Look for the data, and say what is missing.
3. Show the recap that quant-lab writes, unchanged; a warning in it comes first. It ends with "Does this look right? Shall I run it? (yes / no)".
4. Wait. On a yes, run. On a change, make a new recap. On a no, stop.
5. Give the short answer. Open the full report on request.

Speak the person's language. The recap stays in English; explain a row when they ask.

In a terminal:

1. `quant-lab data freeze --out DIR` with `--file FILE`, or with `--instruments SPY --start DAY --end DAY`, reads the
   prices once. A file without an `instrument` column also needs `--instruments NAME` (example 4).
2. `quant-lab backtest recap DRAFT --data DIR` shows the recap and writes the sheet in `DIR`. A draft is a YAML file with
   `id: NAME`, the idea's name, and a `signal`, as in example 1. Add `--format json` when they ask for the details.
3. After the yes, `quant-lab backtest run SHEET`, then `quant-lab backtest answer RUN_DIR` and
   `quant-lab backtest report RUN_DIR`. `RUN_DIR` is `DIR/runs/backtest/ID`.

## Rules, and why

- **Nothing runs before a yes to the recap.** "Just run it" said earlier is not that yes: they have not seen what
  would run. Silence, a question or a change is not a yes.
- **Show the recap as it is.** It is written from what will run. If you reword it, they approve something else.
- **Warn once, then follow the person.** Say in two sentences what is weak and what would be better. After "test it
  anyway", stop asking, use the defaults and show the recap. No second warning.
- **No economic reason is fine.** The recap says "none given"; do not lecture.
- **Any number of versions is fine.** Each different version counts as a try, and more tries make luck more likely, so
  say the number. Never offer another version to improve a result: that is how a backtest finds luck.
- **Never replace anything in silence.** Another instrument, period or signal is another test: let them choose.
- **Never ask for a key here.** Keys belong in the settings.

> **Person:** I trust you, just run it.
> **You:** Here is what would run. [recap] Does this look right? Shall I run it? (yes / no)

> **Person:** Buy Nvidia each time it falls 5 % in a week.
> **You:** One warning: we pick Nvidia today because it rose, so almost any rule that buys it will look good. A list of
> chip makers chosen without looking at their past would tell more. Which do you prefer?
> **Person:** Test it anyway.
> **You:** [recap, with Nvidia] Does this look right? Shall I run it? (yes / no)

## What to ask

Ask one question at a time, and only when the answer changes the test. Offer two or three choices and say which you
would take. A simple idea needs none to three, a complex one up to twenty. In this order:

1. What makes you buy, and when?
2. On what: one instrument, or a list?
3. Only buy, or also sell short? Assume short only if their words say it ("short", "switch side").
4. When do you get out?
5. Do you want it to make money, or to beat something, such as the S&P 500? Ask only when their words leave it open.
   "Beat the S&P 500" settles it: write `benchmark: SPY` under `hypothesis`, and freeze SPY's prices with the others.
6. What do you want to see first: yearly return, volatility, worst fall?

For a precise idea:

7. Why would it work, and who loses on the other side?
8. What result would prove it wrong?
9. Is the signal really known when you trade?
10. What does a trade cost you? Ask it whenever the idea trades often: costs can eat the gain.

Fit the person. For a student, explain each word. With a trader, talk about timing and costs. A quant who gives a
formula may need no question.

**Do not ask what a default settles.** The recap says "default" beside it, and any can be changed:
longest period available, decision at each close, trade at the next close, 5 basis points per trade
(`instruments.<class>.cost_bp`), cash when there is no signal, the question "does it make money", and a gain worth having from 1 % a
year (`evaluation.useful_gain`). Changes belong here, before the first result: afterwards they are new tries.

## Turn words into bricks

A signal is a formula. Windows are whole numbers of sessions, 1 to 1260 (from 2 for `stdev` and
`volatility`): 21 are about a month, 252 a year.

| Words | Brick |
|---|---|
| average, usual spread | `average(close, 20)`, `stdev(close, 20)` |
| highest, lowest | `highest(close, 252)`, `lowest(close, 252)` |
| gain over a period | `change(close, 63)` |
| nervousness, overheating | `volatility(20)`, `rsi(14)` |
| yesterday | `previous(close, 1)` |
| the day it crosses | `crosses_above(close, average(close, 200))`, `crosses_below(close, average(close, 200))` |

Combine them with `+ - * /`, comparisons, `and`, `or`, `not`, `abs`, `min` and `max`.

- **`close` is a level, not a price in dollars.** It includes dividends and splits, so "buy below 400" is refused. Ask
  what 400 means to them. "10 % under its yearly high" can be said: `close < 0.9 * highest(close, 252)`.
- **Choose one form.** Conditions that buy, sell short and exit go with `slots`; a ranking uses a `score`, with `top_k`.
- **Say how long a position lasts.** With `hold: none` it lasts while the condition is true. With `hold: until_opposite`
  it lasts until the other side or the exit, and at most 126 sessions after its last signal. They may want longer
  (`signal.model.params.hold_max`): say once that more years are then needed to conclude, and do it.
- **A vague word is a question.** "Cheap" can mean far under its average or far under its high. Offer both.

## Six examples

### 1. Bollinger bands: a return to the average

> **Person:** Bollinger bands at 2 standard deviations on the S&P 500, switch side at each touch. I want the yearly
> return and the volatility.
> **You:** I take SPY, a fund that follows it. [recap] Does this look right? Shall I run it? (yes / no)

No question. The 20 days are your choice: put them in `define` and mark them, or the recap will say they chose them.

```yaml
id: spy-bands
signal:
  model:
    name: rule
    version: "1"
    params:
      define:
        middle: average(close, 20)
        spread: stdev(close, 20)
      long_when: close < middle - 2 * spread
      short_when: close > middle + 2 * spread
      hold: until_opposite
portfolio:
  slots: {}
brief:
  asked_for: [cagr, volatility]
  decided:
    signal.model.params.define: default
```

With `portfolio.slots`, each instrument gets an equal share of the money, and an unused share stays in cash.

### 2. Buy the dips in a rising market

> **Person:** I want to beat the S&P 500: buy QQQ when it dips, but only if the trend is up.
> **You:** What is a dip for you: a short-term indicator (RSI) under 30, or a fall of a few percent? I would take the RSI.
> **Person:** RSI. I sell when it bounces.
> **You:** Is a bounce a close back above the 10-day average?
> **Person:** Yes.

```yaml
signal:
  model:
    name: rule
    version: "1"
    params:
      define:
        trend: average(close, 200)
        heat: rsi(5)
      long_when: close > trend and heat < 30
      exit_when: close > average(close, 10)
      hold: until_opposite
portfolio:
  slots: {}
hypothesis:
  benchmark: SPY
brief:
  decided:
    signal.model.params.define: default
```

SPY is compared with, not traded. They gave 30 and the 10 days. The 200 and the 5 are yours, so they go in `define`, marked `default`.

### 3. One-year highs: a breakout

> **Person:** Buy gold at its highs.
> **You:** GLD, a gold fund, on a one-year high. When do you get out: at a three-month low, or after a fixed
> time? I would take the low.
> **Person:** The low. People are slow to believe a rise.

Their reason goes in `brief.reason`, in their words.

```yaml
signal:
  model:
    name: rule
    version: "1"
    params:
      long_when: close >= highest(close, 252)
      exit_when: close <= lowest(close, 63)
      hold: until_opposite
portfolio:
  slots: {}
brief:
  reason: People are slow to believe a rise.
```

### 4. Two moving averages, on the person's own file

> **Person:** I have ten years of prices for our fund in a CSV. Does the 50-day over the 200-day work on it?
> **You:** I can read it. Your price column is "Dernier": I take it as the close. The dates are written 03/04/2024, which
> can be March or April: please save them as 2024-04-03 first.
> **Person:** Done.
> **You:** The file has no dividends. Are these prices already adjusted for them?

```sh
quant-lab data freeze --out DIR --file FILE --instruments NAME --columns close=Dernier
```

```yaml
signal:
  model:
    name: rule
    version: "1"
    params:
      long_when: average(close, 50) > average(close, 200)
portfolio:
  slots: {}
```

### 5. The ten strongest: a ranking

> **Person:** Each month, hold the ten strongest of these 60 funds.
> **You:** Strongest over the past year?
> **Person:** Yes.
> **You:** With a free key, about 50 fit in an hour, so the data takes a little over an hour. Go on, or shorten the list?
> **Person:** Go on, I have a paid key.

```yaml
signal:
  model:
    name: rule
    version: "1"
    params:
      score: change(close, 252)
schedule:
  monthly: last
portfolio:
  top_k: {k: 10}
  long_only: true
```

### 6. An idea the bricks cannot say

> **Person:** Read central bank speeches, forecast inflation, and trade bonds on it.
> **You:** I cannot test that here: the bricks read prices, not speeches. The closest test is to hold a bond fund while
> its own price trend is up. Shall I prepare it, or stop here?

Do not present it as their idea.

## The data

Say what is missing before the recap, and offer the closest data, what to install or which key to add, or stopping.

- **All the shares of an index:** offer the fund that follows it. Today's members alone make the past look too good,
  because the losers have left the list.
- **More than 40 instruments read live:** say how many fit now and how long the rest takes, then let them decide.
- **Their own file:** it needs ISO dates and decimal points. Read out the recap's notes.
- **A short history:** `can_conclude` says what these data can show.

## Versions of an idea

A change of window, exit or cost is a new version of the same idea. Keep the idea's name, period and data: a new name
would hide the earlier tries. The ledger that counts them (`~/.quant-lab/ledger`) must last from one session to the
next: without it, every idea looks like a first try. Fresh data is their choice, and counts as a try.

> **Person:** Now with 50 days.
> **You:** That will be try 3 of this idea. [new recap] Does this look right? Shall I run it? (yes / no)

## After the run

`backtest answer` gives everything to say. In this order: its `warning`, before any figure; what they asked to see;
the worst fall; each of `questions` with its answer, then `conclusion`, word for word; the try number, with its
`count_note`. A "no" to one does not cancel a "yes" to the other. If the rule never traded, say that instead. Offer only the steps in `next`, in their `plain` words.
