# What is stable, and what is not

quant-lab is young (`0.x`). This page says what your code, your files and your scripts may rely on from one release
to the next. In a version `0.Y.Z`:

- a **patch** (`Z` changes) fixes something and keeps everything under "Stable" below;
- a **minor** (`Y` changes) may add to it, change it or remove from it. The [CHANGELOG](../CHANGELOG.md) says each
  change and, when you have something to do, how to move.

To stay on one series, ask for it: `myopenfund-quant-lab>=0.Y,<0.(Y+1)`.

## Stable within a series

| What | Where it is listed |
|---|---|
| The names of `quant_lab`, `quant_lab.stats`, `quant_lab.graph` and `quant_lab.backtest` listed in the API page, and their arguments | [PUBLIC_API.md](PUBLIC_API.md) |
| The commands of `quant-lab`, their options, and the exit codes `0`, `1` and `3` | [PUBLIC_API.md](PUBLIC_API.md#command-line) |
| The files you write: the study (`quant-lab/study/v1`), the pre-registration (`quant-lab/prereg/v1`) and the strategy sheet (`quant-lab/strategy/v1`), with their fields and defaults | [PUBLIC_API.md](PUBLIC_API.md#files), `quant-lab schema` |
| The fields of the files a run writes (results, journal, status, search ledger, snapshot) | the same |
| The bracketed codes of errors and warnings (`[naive_datetime]`), not the sentence after them | the docs of each feature |
| The entry point groups `quant_lab.sources` and `quant_lab.models` | [PUBLIC_API.md](PUBLIC_API.md) |

A test fails when an exported name is missing from the API page, so the page is complete for those four modules.

## Not stable

- Anything not in that table: names starting with an underscore, names of a sub-module that the API page does not
  list, the arguments of internal helpers.
- **Wording**: the sentences of results, reports, errors and `quant-lab guide`, and the layout of the Markdown and
  HTML reports. Read the fields and the codes, not the sentences.
- **The last digits.** The same version with the same dependency versions gives the same result; another version
  of numpy, scipy, pandas or the exchange calendars may move a figure or a trading session. A result records the
  versions it ran with, and `constraints.txt` in the repository holds the set the tests run with.
- **The examples** (`quant_lab/examples/`): made-up data to copy and read, not an interface.
- **Speed and memory**, and the number of processes a command starts by default.

## Runs you keep

A run directory and a search ledger hold hashes of the sheet, the data and the code that made them. Reading them
with a later version is meant to work, and the tests read run directories, a journal and ledgers kept from earlier
development versions. Re-checking or continuing a run is stricter: a sheet hash may gain a revision, and a backtest's
shuffle draws are computed again when the model's code or the version of the package that holds it changed. Running an
unchanged sheet again after an upgrade of quant-lab is not another try in its search ledger, unless a release in
between changed what the models quant-lab ships compute, or the source of the model used: the changelog says so then.
A release candidate or a development version (`0.2.0rc1`, `0.2.0.dev3`) is a version of its own: the same sheet run under it
and then under the release counts twice. A source checkout records no version: there, only a change of the model's own source counts. To reproduce a run, use
the version its `result.json` names (`environment.packages`).
