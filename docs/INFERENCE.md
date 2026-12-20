# Inference

How quant-lab decides whether a text measure is related to a market outcome, and what each safeguard
does and does not prove. The defaults below are the parameters register (end of this page); every one is
a declared, recorded study parameter, never a hidden constant.

## Estimators

| Design | Method | Statistic (`estimate_statistic`) | Analytic p |
|---|---|---|---|
| event | `partial_spearman` | `partial_spearman_rho` | two-sided t with n − 2 − k degrees of freedom |
| event | `ols_hac` | `ols_coefficient` (slope of the measure) | two-sided Newey–West t, t(n − k) by default (`p_dist: normal` for the normal) |
| event | `pesaran_timmermann` | `pt_statistic` | one-sided normal |
| panel | `fama_macbeth` | `mean_period_slope` (rank regressions per period) | two-sided Newey–West t over periods, 6 lags, t(T − 1) |
| panel | `quantile_sorts` | `spread` (top minus bottom quantile) | two-sided Newey–West t over periods; overlapping windows flagged |

A two-sided analytic p is used with the decision rule's sign check (below), so a supported test has
the declared sign. Panel periods with fewer than the declared minimum of entities (10 by default), or with a constant
measure, are skipped and counted (`skipped_periods`); too large a skipped share makes the plain answer
"not enough data".

### The Newey–West size problem

With 6 lags, the Newey–West t of a mean over few periods rejects far more often than its nominal level.
Simulated true size of a nominal 5 % two-sided test (independent series, 6 lags, 100,000 draws):

| periods | normal p | t(n − 1) p |
|---|---|---|
| 12 | 23.9 % | 19.6 % |
| 24 | 14.4 % | |
| 36 | 11.2 % | |
| 60 | 8.9 % | |
| 120 | 6.9 % | |

It is worse under positive autocorrelation. The analytic p therefore defaults to t(T − 1), and every
result below 60 periods carries `analytic_p_oversized: true`, which the plain box and the report's
limitations state. An event study's `ols_hac` test is treated the same way: its p defaults to t(n − k)
and it is flagged below 60 events (its lags follow the rule of thumb, so the table is a guide, not its
exact size). The analytic p is one leg of the decision rule, never a verdict on its own: the other
leg is a null built by simulation.

## The random-text null

The question "does this text tell the market something?" has a natural null: the same pipeline on text
that says nothing. `random_text_null` reruns the **whole** measure pipeline (graph building, selection,
spectra, everything) with:

- every vector replaced by an independent random unit vector (isotropic), stable within a draw for a
  given chunk and new in every draw;
- every chunk's tokens replaced by draws with replacement from one fixed unigram pool: the tokens of the
  documents the study can read at its `as_of`, keyed by (draw, chunk id, position), text lengths kept. A
  within-document shuffle would be a no-op: word counts and TF-IDF ignore order, so the null would equal
  the observed value. The pool is fixed, so word frequencies do not drift over the sample.

The real statistic is compared with the null's distribution: one-sided p = (1 + count of null values at
least as extreme) / (1 + draws), with its Monte Carlo standard error. Draws are counter-based (a value is
a hash of the seed, the draw, the chunk id and the position), so a draw does not depend on the
number of workers or the order of lookups, and an interrupted run resumes from its checkpoint, which is
bound to the analysis hash and the data snapshot. A confirmatory run needs at least 200 draws, counted as
usable draws: a draw whose recomputed measure is missing (NaN) does not count. A confirmatory run whose
decided tests have fewer than 200 usable draws stops (`[null_too_small]`) before writing a result; other
runs record the warning, and the plain box's confidence and its sentence on the null use the usable count.

Each chunk gets independent random tokens, as it gets an independent random vector: chunk ids include
the document id, so a paragraph repeated verbatim in two documents gets different tokens and verbatim
duplicates are broken under the null. The null p therefore tests whether the real text, its duplication
(boilerplate, a repeated paragraph) included, carries signal; real corpora are full of copied text, and a
null that kept duplicates would leave the copying's own association with the outcome in the null. The
vocabulary hash recorded in null checkpoints covers this keying, so a checkpoint written under another
keying is refused.

**Calibration evidence** (the slow tests in `tests/calibration`, fixed seeds): on pure noise, with 1,000
replications and 200 draws each, the null rejects at a rate inside [3.5 %, 6.5 %] at a 5 % level, both
for a distribution-free statistic and for one that depends on the law of the vectors (which a wrong
random-vector generator would miss).

## Permutations: Freedman–Lane

To test one coefficient in the presence of controls, permuting the tested variable ignores its
correlation with the controls and is oversized. Freedman–Lane permutes the residuals of the reduced model
(the model without the tested variable) and refits: across events in event designs, within periods in
panels, on ranks for rank-based methods (500 permutations by default). The calibration tests show the
naive permutation above 10 % and Freedman–Lane inside [3.5 %, 6.5 %] at a 5 % level with a collinear
nuisance. Its statistic is named (`p_fl_statistic`): for quantile sorts it is the rank coefficient, not
the spread. The naive permutation exists only as an explicit comparison.

## The date-shift placebo

In event designs, every event's target is recomputed s sessions away for s in ±6 … ±60, the estimator is
rerun with the controls held, and the real statistic is compared with the shifted ones (two-sided p).
A shifted day within one session of another event of the same type is excluded at that shift: it would
measure a real event. Shifts of one series are not independent draws, so the placebo is a check, not an
exact test. The event design's trim is derived from the largest shift, so shifted targets never leave the
series.

## The decision rule

Declared in the pre-registration. A test of a declared family is **supported** when

1. its estimate has the declared sign;
2. its analytic p is below 0.05;
3. its random-text null p is below 0.05;
4. Benjamini–Hochberg at q = 0.10, applied within the family to the larger of the two p-values, rejects.

A missing p in either leg fails the test and still counts in the family size. A test in no family is
reported, never decided; a test in several families is supported only if every one of them supports it
(the report lists each family's verdict). Power is computed with the Fisher z approximation at the declared effect; below
0.5 a warning is recorded and the plain answer is "not enough data" for that primary test.

The plain answer is "yes" only when every primary test is supported on adequate data, "no" when every
primary test was decided on adequate data and at least one is not supported, and "not enough data"
otherwise. Its confidence is "high" for a "yes" only with power of at least 0.8 for every primary test,
at least 200 usable null draws, and no robustness leg contradicting it. A "yes" is capped at "moderate",
with a sentence saying why, when for a primary test the date-shift placebo p is at least 0.05 (shifted
dates do about as well), the side after the encoder's cutoff has enough data and is either not clear
(p at least 0.05) or of the wrong sign, or a declared encoder-free sibling is not supported. The decision
rule itself does not change.

## The dry run

Before the real run, `dry_run` runs the whole study on **one random-text draw** in place of the text, with
the real market data. On random text there is nothing to find, so the legs that should stay quiet are
checked; the dry run is `suspect` when any of them fails:

- **null location**: the random-text null's draws are centred away from zero (|mean| above 3.29
  standard errors). Every implemented statistic has zero as its no-effect value, so a centred-away null
  means the pipeline produces an effect without the text (it reads the target, or the market around the
  event);
- **placebo**: the date-shift p on random text is below 0.05 divided by the size of the test's family
  (event designs);
- **look-ahead**: every measure is checked for truncation invariance at the row instants of three events
  spread through the sample, and its value at each instant must equal its value in the study's `as_of`
  view; a measure that cannot read its own item at its row's instant is a look-ahead, not an untestable
  measure; and for every kept event the item document must be known at the row's instant (see
  [POINT_IN_TIME.md](POINT_IN_TIME.md)). A measure that cannot be tested at any instant leaves the dry
  run without look-ahead evidence for it: the dry run is suspect (`lookahead_untested`);
- **sample drift**: the executed sample differs from the registered one (calendar years from the sample's
  start to its end not all present, or an analysed row count more than 10 % away from the registered
  expected count).

Whether a test passes the decision rule on random text is recorded for information only: the observed
statistic on random text is itself one null draw, so it passes about 5 % of the time whatever the
pipeline.

## The pre-registration gate

`check_gate` (and `quant-lab run PREREG --confirmatory`) refuses a confirmatory run unless, read from git:

1. the pre-registration and its study are committed (`[not_committed]`) and unchanged from `HEAD`, byte
   for byte (`[uncommitted_changes]`);
2. the registration commit is pushed to a remote-tracking branch (`[not_pushed]`; `--allow-unpushed`
   labels the run `confirmatory-local` instead);
3. the registration commit is strictly before the data snapshot (`[prereg_after_snapshot]`), and the
   snapshot matches the data (`[snapshot_mismatch]`);
4. a dry run exists, is committed and pushed (`[dryrun_missing]`, `[dryrun_uncommitted]`), was committed
   no later than the registration commit (`[dryrun_after_registration]`; the same commit is the intended
   case), is `clean`
   (`[dryrun_suspect]`), was made on this analysis and this pre-registration (`[dryrun_hash_mismatch]`),
   with criteria no weaker than the defaults, the registered expected n and the study's seed
   (`[dryrun_weakened]`). The snapshot the dry run read is recorded next to the run's; when they differ
   (the data changed after the dry run) the gate and the result warn (`[dryrun_other_snapshot]`);
5. the null has at least 200 draws (`[null_too_small]`);
6. a prospective arm, when declared, holds only events known after the registration commit
   (`[prospective_violation]`);
7. hand-written anchors were written before the registration commit (`[anchor_date_missing]`,
   `[anchor_after_prereg]`).

Labels: `exploratory`, `confirmatory`, `confirmatory-local` (not pushed), `prospective`, `dryrun`.

**Limits.** The gate proves ordering, not ignorance; only prospective arms are unforgeable. A researcher
may have seen the data before writing the hypothesis, and the committer date is set by the client: a
deliberate forger who rewrites history and force-pushes passes the gate. What the gate does check, by
committer dates in git: the dry run's commit is no later than the registration commit, which is strictly
before the data snapshot was taken; the study, pre-registration and dry-run files are unchanged since
those commits; the dry run was made on this analysis; the run read the snapshot the gate checked. The
report states both commit times and the snapshot time. Every confirmatory report prints the limits
sentence above.

**Intended workflow.** Write the study and the pre-registration, run the dry run on the
pre-registration, commit `study.yaml`, `prereg.yaml` and `dryrun.json` together and push, then take the
data snapshot, then run `quant-lab run prereg.yaml --confirmatory`. A confirmatory result exists only
through this path: `run_study` refuses a confirmatory label without the gate's record
(`[ungated_confirmatory]`).

## Parameters register

| Parameter | Default |
|---|---|
| random-text null draws | at least 200 usable draws for confirmatory runs |
| decision rule | analytic p < 0.05 and null p < 0.05; Benjamini–Hochberg q 0.10 on the larger |
| Freedman–Lane | 500 permutations |
| Fama–MacBeth | rank regressions, Newey–West 6 lags, at least 10 entities per period |
| analytic p flagged as oversized | below 60 periods |
| date-shift placebo | ±6 … ±60 sessions, excluding days within 1 session of a same-type event |
| encoder split: minimum after the cutoff | 20 events or 12 periods |
| power floor | 0.5 (warning, and "not enough data" for a primary test); 0.8 for "high" confidence |
| dry run | null location 3.29 standard errors; placebo alpha 0.05 over the family; 3 look-ahead instants; expected n within 10 % |
| mutual k-NN | k = 10 |
| graph quantile, filtration quantiles, spectrum length | 0.97; 0.90, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995; 20 |
| adaptive graph rule | quantiles 0.88 … 0.96, at least 3 components of at least 2 nodes, none above 85 %, floor 0.65, fallback 0.88 |
| audit-only stability floor | measured bootstrap stability below 0.5 |
| vertex filter of the audit picks | `vertex_min_degree_quantile` 0.25 |
| sub-graphs | seeds top 10 %, members top 25 %, damping 0.85, 10 steps |
| movement score | 10 subsamples of 80 %, reporting threshold z 1.645 |
| dense graph limit | 6,000 nodes |
| availability | 16:00 local cutoff, then the next session |

## Reports and narratives

Every number a report computes itself (the plain-language box, the tables, the limitations, the
disclosures, the reproducibility statement) comes from the result file. A researcher's narrative may add
prose, but its numbers must be placeholders filled from the result: `{{ dotted.path }}`,
`{{ dotted.path | num }}` or `{{ dotted.path | pct }}`, where the path follows keys and list indices of the
result. The narrative lint refuses hand-typed decimals, any other construct inside braces, placeholders
glued to digits, signs, points or exponents, and hiding places (HTML comments, zero-width characters,
numeric character entities). It guards against honest mistakes, such as a number copied into the prose
that later drifts from the result; it does not stop a determined forger, who can always edit the
rendered report.
