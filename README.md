# quant-lab

**Test a trading idea on past prices, and find out whether the result could be luck.** You write the idea in a few lines.
quant-lab shows on one page what it would run, runs it without looking ahead, and answers in plain sentences: does it make
money, does it beat the index, can we conclude. Every version you try is counted, because trying many is how luck gets in.

It also tests whether a dated text (a speech, an annual report) told the market something new. It holds no data and gives no
investment advice.

## Install

```bash
pip install "myopenfund-quant-lab[market]"   # with prices read from a provider or a store, through market-data
pip install myopenfund-quant-lab             # without: you bring your own price files
pip install "myopenfund-quant-lab[embed]"    # with sentence-transformers, to turn text into vectors
```

Python `3.11` to `3.13`.

## Quick start

The package holds examples on made-up data. Copy them out first (from a source checkout:
`cp -r examples quant-lab-examples`):

```bash
python -c "import quant_lab, shutil; shutil.copytree(quant_lab.__path__[0] + '/examples', 'quant-lab-examples')"
```

**From an idea to an answer** (about a minute). The idea: *buy the fund when it dips, but only if its trend is up; I want to
beat the index.* In `idea.yaml`:

```yaml
id: buy-the-dips
signal:
  model:
    name: rule
    params:
      long_when: close > average(close, 200) and rsi(5) < 30
      exit_when: close > average(close, 10)
      hold: until_opposite
hypothesis:
  benchmark: INDEX
```

```bash
cd quant-lab-examples/first_idea
python generate.py                                                # data/prices.csv, made up
quant-lab data freeze --file data/prices.csv --out frozen         # your prices, checked and kept as they are
quant-lab backtest recap idea.yaml --data frozen                  # what would run, on one page; nothing runs yet
quant-lab backtest run frozen/buy-the-dips-*.yaml                 # after your yes
quant-lab backtest answer frozen/runs/backtest/buy-the-dips --format md
quant-lab backtest report frozen/runs/backtest/buy-the-dips       # the full report (Markdown and HTML)
```

The recap says who decided each thing, you or a default, and ends with a question. Part of it:

```text
On FUND. Buy when the price is above its 200-day average, and the 5-day RSI of the price is below 30. On a day when the buy condition is not true, leave the position when the price is above its 10-day average. Keep the position until then, 126 sessions at most after the last signal.

| Signal | long_when: `close > average(close, 200) and rsi(5) < 30`; exit_when: `close > average(close, 10)` | you (126 sessions: default) |
| Instruments | FUND (INDEX: only to compare, not bought; to buy it too, list it among the instruments) | default |
| Period | 2015-10-16 to 2024-12-31 (9.2 years) | default |
| Trades | every session, decided at the close (16:00 New York on a regular day), done at the next session's close | default |
| Costs and cash | 0.05 % of each trade; cash earns nothing | default |
| The question | does it beat INDEX? | you |

Does this look right? Shall I run it? (yes / no)
```

The answer, on these made-up prices (what could come next follows it):

```text
Return a year -5.6 %, volatility 7.0 %, worst fall -42.4 %.

**Does it beat INDEX?**

No: behind by 7.1 % a year (INDEX gained 1.5 % a year). On average it held 20 % of the money: part of the difference is how much it held, not what it chose.

**Does it make money?**

No: -5.6 % a year after costs.

**Can we conclude?**

Cannot conclude: this shortfall against INDEX could be luck. Its tested Sharpe ratio is -0.42; to be told apart from luck it had to exceed 0.55 here, over 9 years with 1 try counted. To catch a true Sharpe ratio of 0.05, the useful gain, most of the time would take more than 100 years of data: these data cannot settle it.
```

Two "no", and luck not ruled out: that is a result too, and it took a minute. With real prices, replace the second
and third commands by one, such as
`quant-lab data freeze --instruments QQQ,SPY --start 2005-01-03 --end 2024-12-31 --out frozen` (extra `[market]`, and a
provider's key in the environment).

**A strategy backtest** (about two minutes): weekly momentum on 30 synthetic stocks over 2010-2019.

```bash
cd quant-lab-examples/price_momentum
python generate.py                                         # data/ (seed 7)
quant-lab backtest validate strategy.yaml                  # what is wrong, and what the data can conclude on
quant-lab backtest run strategy.yaml                       # the run, its look-ahead test and its shuffle test
quant-lab backtest show runs/backtest/price-momentum       # the answers, in a few lines
quant-lab backtest report runs/backtest/price-momentum     # a report to read (Markdown and HTML)
```

**A study of dated text** (under a minute): do the more novel notes of a made-up writer move a price more? The
hypothesis is registered in git, and pushed, before the data is pinned. A folder beside the study stands for the
remote here; use one that others can see for a real study.

```bash
cd quant-lab-examples/event_synthetic
python generate.py                         # data/ (seed 7)
quant-lab sources check study.yaml         # the sources and their point-in-time reads
quant-lab dryrun prereg.yaml               # the rehearsal on random text: dryrun/dryrun.json
git init -q --bare ../remote.git && git init -q . && git remote add origin ../remote.git
git add study.yaml prereg.yaml dryrun/dryrun.json && git commit -q -m "Register" && git push -q -u origin HEAD
quant-lab snapshot create prereg.yaml      # the data, pinned after the registration
quant-lab run prereg.yaml --confirmatory   # the gate, then the run: runs/confirmatory/result.json
quant-lab report runs/confirmatory/result.json --narrative narrative.md
```

All three start from the folder that holds `quant-lab-examples`. `panel_synthetic` is the same kind of study for a
cross-section of entities (forward abnormal returns, monthly rank regressions), and `text_novelty` a weekly text
strategy on its filings. Exit codes: 0 ok, 1 error or refusal, 3 degraded data
(see [docs/PUBLIC_API.md](https://github.com/MyOpenFund/quant-lab/blob/main/docs/PUBLIC_API.md)).

## Write an idea

- **Formulas.** A signal is written with a few bricks on daily prices: `average`, `stdev`, `highest`, `lowest`, `change`,
  `volatility`, `rsi`, `previous`, `crosses_above`, `crosses_below`, with arithmetic, comparisons, `and`, `or` and `not`. Either
  conditions (`long_when`, `short_when`, `exit_when`) or a `score` that ranks a list. A formula is read, never run as code, and
  the recap says it back in words. `examples/rules` has six families of ideas:
  [the bricks](https://github.com/MyOpenFund/quant-lab/blob/main/docs/BACKTEST.md#signals-written-as-formulas).
- **Your own file.** A CSV or Parquet file with `date`, `instrument` and `close`, and if you have them `dividend`, `split`,
  `currency` and `known_at`. Other column names are given with `--columns close=Last`. Dates that could be read two ways are
  refused, with the line: [prices frozen before a run](https://github.com/MyOpenFund/quant-lab/blob/main/docs/BACKTEST.md#prices-frozen-before-a-run).
- **With a language model.** `quant-lab guide --topic idea` prints what a model needs to help someone say an idea clearly, and
  `quant-lab guide` how to tell them the result. The words of the recap and of the answers are the engine's.

<!-- plain:start -->
## What it is, in plain words

Companies, governments and central banks publish a lot of text: statements, speeches, annual reports.
quant-lab is a set of tools to answer one question about such text:

> **Does this text tell the market something it did not already know?**

It turns text into maps of meaning, where each passage is a point and similar passages are linked, and
uses the shape of these maps to measure how new a piece of text is. It then checks whether that novelty
lines up with what markets did afterwards.

It also replays an investment strategy on past data, written down in one file, whether it reads text or only
prices. Each replay answers in plain sentences: **does it make money**, **does it beat** what it is compared with, and
**can we conclude**, or could luck alone explain it?

It is easy to find patterns in financial data by chance. So every test of a text follows five rules:

1. **Write the hypothesis down before looking.** The question, the data and the decision rule are
   committed to a dated record (git) before any result exists, so they cannot be adjusted to fit the data.
2. **No peeking into the future.** Every piece of text and every price is used only from the moment it
   was actually public.
3. **A rehearsal on gibberish first.** Before the real run, the whole test runs on random text. If random
   text "works", the test is broken.
4. **Comparison with luck.** Each result is compared with hundreds of runs on random text. A test around
   dated events is also run again on shifted dates; a test across many companies at once has no such
   shift, and is compared instead with the same test after reshuffling the companies within each period.
5. **Simple first.** A sophisticated measure only counts if it does better than a simple one, such as
   "how different is this text from the last one?".

Every report starts with a short box in plain words: the question, the answer (yes, no, or not enough
data), how confident it is, and what the result does not show. That box is written by the tool from the
result itself, never typed by hand. A well-established "no" is a result too.

The library holds no data and no strategies: it is the method, tested on made-up data. Nothing here is
investment advice.
<!-- plain:end -->

```text
  dated text ──► graph of meaning ──► measure ──► test against luck ──► verdict
  (as known       (passages linked     (how new     (random text,         (yes / no /
   at the time)    by similarity)       is it?)      shifted dates)        not enough data)
```

## What it holds

- **strategy backtests** from one sheet: raw closes with dividends, splits, corrections and delistings booked in one
  cash ledger, costs, a look-ahead test, a journal that can be checked again from the data, shuffle tests, a ledger
  that counts every variant tried, and a report. Every backtest is exploratory: an indication, not a test;
- **from a draft to an answer**: prices frozen before a run, a recap to approve, a short answer;
- **point-in-time data**: documents and series with two clocks (when a value was released, when it was
  known), a view that only shows what was known at a given instant, and tests that inject future rows to
  prove it;
- **measures of novelty** of a text, from plain word counts to graph and sub-graph measures, each with its algebra and
  its stability written down;
- **inference**: random-text nulls, permutations that respect control variables, shifted-date placebos, a
  declared decision rule and calibration tests;
- **studies** of dated text: a rehearsal on random text, a pre-registration gate based on git, and generated
  reports.

What it does not do: several currencies in one sheet, prices within the day, the pre-registration of a strategy backtest,
live trading. [What is stable from one release to the next, and what is not](https://github.com/MyOpenFund/quant-lab/blob/main/docs/STABILITY.md).

Known limits, also stated in every report where they apply: the gate proves the order of events (the
hypothesis was registered before the data was pinned), not that nobody looked at the data first; git
commit dates are set by the author's machine. Only prospective tests, on events that happen after the
registration, cannot be faked.

## From source

```bash
git clone https://github.com/MyOpenFund/quant-lab && cd quant-lab
pip install -c constraints.txt -e ".[dev]"   # with the test tools, at the versions the tests run with
pip install -e ".[embed]"                    # optional, as above
pytest -q -m "slow or not slow"              # the whole suite
```

Graphs are built by [eigenmind](https://pypi.org/project/eigenmind/) `0.2.0`, an exact version, because the identity of every
graph rule covers it.

## What a backtest does

`quant-lab backtest run` books prices through marks and corrections in one cash ledger, fills each decision at the
next close, reruns it on data cut at sampled decisions (the look-ahead test) and writes
`runs/backtest/price-momentum/`: a hash-chained journal, the result, the equity curves and the status.
`quant-lab backtest journal check runs/backtest/price-momentum --with-data --sheet strategy.yaml` works out every
growth and fill again from the data. On its planted drift the example finds the effect before and after costs (the
figures are in [docs/BACKTEST.md](https://github.com/MyOpenFund/quant-lab/blob/main/docs/BACKTEST.md#examples)); `strategy_costly.yaml`, the same sheet at a cost above
its break-even, keeps it before costs and loses it after them. Every run is recorded in a search ledger, in
`~/.quant-lab/ledger/` unless `QUANT_LAB_LEDGER` names another folder.

By default a decision is taken at each exchange's own close. An order whose session has closed before the
next decision, its price not yet published, is carried and filled when the price arrives; a fill at a print
corrected later is re-priced at the corrected price. Before a run, the data is fingerprinted (a file changed
on disk is refused) and checked: prices that stop for a whole class, prints too sparse for the delisting rule,
rows dated after they were known and actions on days without a session are refused or moved with a stated
fix, and a ticker that reappears after a long gap is booked as a new company
([docs/BACKTEST.md](https://github.com/MyOpenFund/quant-lab/blob/main/docs/BACKTEST.md#the-ledger)).

Every backtest result answers questions in sentences the engine writes into the result
(`plain.gain_text` and `plain.conclusion_text`), which `quant-lab backtest run` prints in its summary and
`quant-lab backtest show` and the report put first. **Does it make money?** and **does it beat what it is compared with?**
are two facts about the past, of equal weight: the return a year after costs, and the lead over cash, a benchmark, or the
same instruments held all the time. **Can we conclude?** says
whether that can be told apart from luck once every variant tried is counted, in one of four answers:
*significant* (still to confirm on a period kept aside), *cannot conclude* (the data are too short or too noisy
for a result of this size; when more data would help, the sentence says how many years), *no useful gain* (even the best
plausible case stays below the gain set as worth having, one percent a year by default, `evaluation.useful_gain`)
or *cannot answer* (a part of the test could not run; each reason comes with its fix). "Cannot conclude" is an
answer, not a failure. Tested figures are given as an annual Sharpe ratio: the gain a year divided by how much
the returns move in a year. Before a run, `quant-lab backtest validate strategy.yaml` says what the data can
conclude on (`can_conclude`: the Sharpe ratio these years and this many tries can tell apart from luck). A
language model that drives the commands for someone reads `quant-lab guide --topic idea` before a run and
`quant-lab guide` after it
([docs/BACKTEST.md](https://github.com/MyOpenFund/quant-lab/blob/main/docs/BACKTEST.md#the-conclusion)).

A backtest is easy to flatter after the fact, so each sheet registers one quantity (excess return, alpha, active
return, or the link between the score and the next returns) with its direction, and every run reports the
checks with it. Every run is counted in a search ledger, so the result is corrected for the number of variants
tried: Šidák on the registered test's p over the effective number of trials, with the deflated Sharpe ratio
shown beside it as an indication. The benchmark is booked the
way the strategy is. A null leg reruns the strategy with the scores' link to the returns broken (reassigned
across names, shifted in time, or computed on random text). The result also says how large an effect would
have had to be for this data to detect it. A run reports each part of the decision rule; it states no verdict
until pre-registration exists (see [docs/BACKTEST.md](https://github.com/MyOpenFund/quant-lab/blob/main/docs/BACKTEST.md#the-registered-quantity-and-its-checks)
and [docs/INFERENCE.md](https://github.com/MyOpenFund/quant-lab/blob/main/docs/INFERENCE.md)).

## Documentation

- [docs/PUBLIC_API.md](https://github.com/MyOpenFund/quant-lab/blob/main/docs/PUBLIC_API.md): the Python API, the study, pre-registration and result files,
  and the command line.
- [docs/POINT_IN_TIME.md](https://github.com/MyOpenFund/quant-lab/blob/main/docs/POINT_IN_TIME.md): how every read is limited to what was known, and how
  look-ahead is tested.
- [docs/METHODS.md](https://github.com/MyOpenFund/quant-lab/blob/main/docs/METHODS.md): each measure's algebra and stability, graph rules, stability and
  reference selectors.
- [docs/BACKTEST.md](https://github.com/MyOpenFund/quant-lab/blob/main/docs/BACKTEST.md): the backtest engine, its sheet, journal, look-ahead test and
  parameters.
- [docs/INFERENCE.md](https://github.com/MyOpenFund/quant-lab/blob/main/docs/INFERENCE.md): the decision rule, the random-text null, permutations, placebos,
  the dry run and the pre-registration gate, with their limits.
- [docs/STABILITY.md](https://github.com/MyOpenFund/quant-lab/blob/main/docs/STABILITY.md): what is stable from one release to the next, and what is not.
- [docs/RELEASING.md](https://github.com/MyOpenFund/quant-lab/blob/main/docs/RELEASING.md): how a version is released (for the maintainer).
- [CHANGELOG.md](https://github.com/MyOpenFund/quant-lab/blob/main/CHANGELOG.md).

## Licence

MIT. See [LICENSE](https://github.com/MyOpenFund/quant-lab/blob/main/LICENSE).
