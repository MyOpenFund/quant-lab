# quant-lab

<!-- plain:start -->
## What it is, in plain words

Companies, governments and central banks publish a lot of text: statements, speeches, annual reports.
quant-lab is a set of tools to answer one question about such text:

> **Does this text tell the market something it did not already know?**

It turns text into maps of meaning, where each passage is a point and similar passages are linked, and
uses the shape of these maps to measure how new a piece of text is. It then checks whether that novelty
lines up with what markets did afterwards.

It is easy to find patterns in financial data by chance. So every test run with quant-lab follows five
rules:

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

## Status

Version `0.1.0`, the generic core, not yet on PyPI. What works today, tested on synthetic data
with the network disabled (about 1,100 tests on Python `3.11` to `3.13`):

- point-in-time data: documents and series with two clocks (when a value was released, when it was
  known), a view that only shows what was known at a given instant, and tests that inject future rows to
  prove it;
- measures of novelty, from plain word counts to graph and sub-graph measures, each with its algebra and
  its stability written down;
- inference: random-text nulls, permutations that respect control variables, shifted-date placebos, a
  declared decision rule and calibration tests;
- studies, a rehearsal on random text, a pre-registration gate based on git, and generated reports.

Not yet there:

- backtests and strategy tools (in progress, see below), pluggable models, and adapters to real data stores;
- hooks for agents that read text and act on it without seeing the future.

Strategies built with quant-lab, and anything that uses real data, live in a separate repository.

Known limits, also stated in every report where they apply: the gate proves the order of events (the
hypothesis was registered before the data was pinned), not that nobody looked at the data first; git
commit dates are set by the author's machine. Only prospective tests, on events that happen after the
registration, cannot be faked.

## Install

Until the first release, install from source:

```bash
git clone https://github.com/MyOpenFund/quant-lab && cd quant-lab
pip install -c constraints.txt -e ".[dev]"   # the library, the quant-lab command and the test tools
pip install -e ".[embed]"                    # optional: sentence-transformers, to embed text
pytest -q -m "slow or not slow"              # the whole suite, about 12 minutes
```

Once released: `pip install myopenfund-quant-lab` (and `myopenfund-quant-lab[embed]`).

Python `3.11` to `3.13`. Graphs are built by [eigenmind](https://pypi.org/project/eigenmind/) under a fixed,
hashed rule.

## Try it on synthetic data

Each example generates its own made-up data with a planted effect, then runs the whole honest path.
Copy one into a git repository of your own that has a remote (the gate checks that the registration was
pushed; `--allow-unpushed` labels a run `confirmatory-local` instead):

```bash
cp examples/event_synthetic/* my-study/ && cd my-study
python generate.py                         # data/ (seed 7)
quant-lab sources check study.yaml         # the sources and their point-in-time reads
quant-lab dryrun prereg.yaml               # the rehearsal on random text: dryrun/dryrun.json
git add study.yaml prereg.yaml dryrun/dryrun.json && git commit -m "Register" && git push
quant-lab snapshot create prereg.yaml      # the data, pinned after the registration
quant-lab run prereg.yaml --confirmatory   # the gate, then the run: runs/confirmatory/result.json
quant-lab report runs/confirmatory/result.json --narrative narrative.md
```

`examples/panel_synthetic` does the same for a cross-section of entities (forward abnormal returns,
monthly rank regressions). Exit codes: 0 ok, 1 error or refusal, 3 degraded data (see
[docs/PUBLIC_API.md](docs/PUBLIC_API.md)).

Backtests (in progress) start from one strategy sheet. `examples/price_momentum` holds a weekly
momentum sheet on 30 synthetic stocks over 2010-2019: `python generate.py`, then `quant-lab backtest run strategy.yaml`
books prices through marks and corrections in one cash ledger, fills each decision at the next close,
reruns it on data cut at sampled decisions (the look-ahead test) and writes `runs/backtest/price-momentum/`
(a hash-chained journal, the result, the equity curves, the status); `quant-lab backtest journal check
runs/backtest/price-momentum --with-data --sheet strategy.yaml` re-derives every growth and fill from the data.
`quant-lab backtest show runs/backtest/price-momentum` reads the result later, with the corrected p on the
variants recorded since, and `quant-lab backtest report runs/backtest/price-momentum` writes a readable report
(Markdown and HTML). On its planted drift the example finds the effect before and after costs (the figures
are in [docs/BACKTEST.md](docs/BACKTEST.md#examples)); `strategy_costly.yaml`, the same sheet at a cost above
its break-even, keeps it before costs and loses it after them.
`examples/text_novelty` holds a weekly text sheet on the panel example's filings (`strategy.yaml`, scored
by term novelty, and `strategy_embedding.yaml`, its twin on a synthetic encoder whose training cutoff falls
inside the period), with late and amended filings and a cash rate.
By default a decision is taken at each exchange's own close. An order whose session has closed before the
next decision, its price not yet published, is carried and filled when the price arrives; a fill at a print
corrected later is re-priced at the corrected price. Before a run, the data is fingerprinted (a file changed
on disk is refused) and checked: prices that stop for a whole class, prints too sparse for the delisting rule,
rows dated after they were known and actions on days without a session are refused or moved with a stated
fix, and a ticker that reappears after a long gap is booked as a new company
([docs/BACKTEST.md](docs/BACKTEST.md#the-ledger)).
Every run is exploratory: an indication, not a test (see [docs/BACKTEST.md](docs/BACKTEST.md)).

Every backtest result answers two questions, in two sentences the engine writes into the result
(`plain.gain_text` and `plain.conclusion_text`), which `quant-lab backtest run` prints in its summary and
`quant-lab backtest show` and the report put first. **Does it gain?** is a fact about the past: the compounded return a year after costs,
and against what the strategy is compared with (cash, the benchmark or a matched book). **Can we conclude?** says
whether that gain can be told apart from luck once every variant tried is counted, in one of four answers:
*significant* (still to confirm on a period kept aside), *cannot conclude* (the data are too short or too noisy
for a gain of this size; when more data would help, the sentence says how many years), *no useful gain* (even the best
plausible case stays below the gain set as worth having, one percent a year by default, `evaluation.useful_gain`)
or *cannot answer* (a part of the test could not run; each reason comes with its fix). "Cannot conclude" is an
answer, not a failure. Tested figures are given as an annual Sharpe ratio: the gain a year divided by how much
the returns move in a year. Before a run, `quant-lab backtest validate strategy.yaml` says what the data can
conclude on (`can_conclude`: the Sharpe ratio these years and this many tries can tell apart from luck). A
language model that drives the commands for someone reads `quant-lab guide` first
([docs/BACKTEST.md](docs/BACKTEST.md#the-conclusion)).

A backtest is easy to flatter after the fact, so each sheet registers one quantity (excess return, alpha, active
return, or the link between the score and the next returns) with its direction, and every run reports the
checks with it. Every run is counted in a search ledger, so the result is corrected for the number of variants
tried: Šidák on the registered test's p over the effective number of trials, with the deflated Sharpe ratio
shown beside it as an indication. The benchmark is booked the
way the strategy is. A null leg reruns the strategy with the scores' link to the returns broken (reassigned
across names, shifted in time, or computed on random text). The result also says how large an effect would
have had to be for this data to detect it. A run reports each part of the decision rule; it states no verdict
until pre-registration exists (see [docs/BACKTEST.md](docs/BACKTEST.md#the-registered-quantity-and-its-checks)
and [docs/INFERENCE.md](docs/INFERENCE.md)).

## Documentation

- [docs/PUBLIC_API.md](docs/PUBLIC_API.md): the Python API, the study, pre-registration and result files,
  and the command line.
- [docs/POINT_IN_TIME.md](docs/POINT_IN_TIME.md): how every read is limited to what was known, and how
  look-ahead is tested.
- [docs/METHODS.md](docs/METHODS.md): each measure's algebra and stability, graph rules, stability and
  reference selectors.
- [docs/BACKTEST.md](docs/BACKTEST.md): the backtest engine, its sheet, journal, look-ahead test and
  parameters.
- [docs/INFERENCE.md](docs/INFERENCE.md): the decision rule, the random-text null, permutations, placebos,
  the dry run and the pre-registration gate, with their limits.
- [CHANGELOG.md](CHANGELOG.md).

## Licence

MIT. See [LICENSE](LICENSE).
