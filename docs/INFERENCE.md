# Inference

How quant-lab decides whether a text measure is related to a market outcome, and what each safeguard
does and does not prove. The defaults below are the parameters register (end of this page); every one is
a declared, recorded study parameter, never a hidden constant.

## Estimators

| Design | Method | Statistic (`estimate_statistic`) | Analytic p |
|---|---|---|---|
| event | `partial_spearman` | `partial_spearman_rho` | two-sided t with n − 2 − k degrees of freedom |
| event | `ols_hac` | `ols_coefficient` (slope of the measure) | two-sided HAC t; EWC with t(ν) by default (`lrv`) |
| event | `pesaran_timmermann` | `pt_statistic` | one-sided normal |
| panel | `fama_macbeth` | `mean_period_slope` (rank regressions per period) | two-sided HAC t over periods; EWC with t(ν) by default (`lrv`) |
| panel | `quantile_sorts` | `spread` (top minus bottom quantile) | two-sided HAC t over periods, EWC by default; overlapping windows flagged |

A two-sided analytic p is used with the decision rule's sign check (below), so a supported test has
the declared sign. Panel periods with fewer than the declared minimum of entities (10 by default), or with a constant
measure, are skipped and counted (`skipped_periods`); too large a skipped share makes the plain answer
"not enough data".

### The long-run variance: EWC by default

Every HAC test (`ols_hac`, `fama_macbeth`, `quantile_sorts`, and `hac_mean` in the library) estimates the
long-run variance with the **equal-weighted cosine (EWC)** estimator, the recommendation of Lazarus, Lewis,
Stock and Watson (2018), "HAR Inference: Recommendations for Practice", *Journal of Business & Economic
Statistics* 36(4), checked against the accepted manuscript:

- Ω̂ = (1/ν) Σ_{j=1..ν} Λ̂_j Λ̂_j′ with Λ̂_j = √(2/T) Σ_{t=1..T} ẑ_t cos(π j (t − ½) / T) (their eq. (10), the
  Type II discrete cosine transform; Müller 2004); ẑ_t = y_t − ȳ for a mean, x_t û_t (unrestricted residuals)
  for a regression;
- ν = ⌊0.4·T^(2/3)⌋ cosine terms (eq. (4); footnote 3 rounds ν down), at least 1: ν = 2 at T = 12, 6 at 60,
  13 at 200 (the caption of their Figure 7 says 14 at T = 200; the rule and footnote give 13), 40 at 1,000;
- the t-ratio is referred to Student's t(ν), which is its fixed-b distribution; for m restrictions eq. (14)
  gives F* = (ν − m + 1)/ν · W/m ~ F(m, ν − m + 1) (no multi-restriction test in quant-lab uses it yet);
- a short series whose variance the cosines cannot see (a time-symmetric series of a few rows) returns
  `degenerate_lrv` and no p, rather than an astronomically large t.

`lrv` selects the estimator per test: `ewc` (default), `nw` (Newey–West with S = ⌈1.3·T^(1/2)⌉ (eq. (3)),
Bartlett weights 1 − j/S, fixed-b p-values; at least 8 observations), or `nw_legacy` (the legacy method
below, with `nw_lags` and `p_dist`; kept to reproduce earlier results). Results record `lrv` and `nu`.

**Size of a nominal 5 % two-sided test** (`tests/calibration/test_har_size.py`, seed 20261221, 20,000 draws
per cell for means, 40,000 for slopes):

| T | EWC mean, iid | EWC mean, AR(1) 0.3 | EWC mean, GARCH(1,1) | EWC OLS slope, AR(1) 0.3 x and u | NW fixed-b mean, iid | NW fixed-b mean, AR(1) 0.3 |
|---|---|---|---|---|---|---|
| 12 | 5.1 % | 5.8 % | 4.9 % | 8.1 % | 5.6 % | |
| 24 | 5.1 % | 5.6 % | 5.0 % | 7.3 % | 5.3 % | 7.6 % |
| 36 | 5.2 % | 5.3 % | 4.9 % | 6.9 % | | |
| 60 | 5.3 % | 5.3 % | 4.8 % | 6.6 % | 5.2 % | 6.3 % |
| 120 | 5.1 % | 5.1 % | 4.8 % | 5.9 % | 5.1 % | 5.6 % |

The t of a mean — Fama–MacBeth slopes, sort spreads, and later the backtest's returns — keeps its size
from 12 periods on. An OLS slope with the unrestricted estimator is oversized in short samples, mostly
from the estimated residuals (about 7.6 % at T = 12 even with independent x and u), and more with
controls: with two AR(1) 0.3 controls, 8.0 % at T = 24, 6.7 % at 60, 6.0 % at 120 (an independent check measured
10.3 % at T = 12 with two controls and 13.1 % with four). Every `ols_hac` test below 60 rows is therefore
flagged `analytic_p_oversized`, whatever its `lrv`. The calibration replicates the paper's own Table 1
anchor (6.2 % at T = 200 with ρ_x = ρ_u = √0.3) exactly. The
paper recommends the unrestricted estimator; the null-imposed (restricted) estimator would size better
(about 5 %) and is not implemented. Newey–West with the paper's rule is more distorted than EWC under
persistence, as in the paper.

**Fixed-b p-values for `nw`** [OURS]. The paper gives no closed form for the Newey–West fixed-b critical
values. `quant_lab/stats/data/fixed_b_bartlett.json` tabulates them by simulation (`tools/fixed_b_bartlett.py`:
the t of a mean on 200,000 i.i.d. N(0, 1) series of length 2,000, Bartlett weights 1 − j/S, S = round(b·n),
b = 0.005 … 0.5, seed 20261221). p is interpolated from the table (quantile rows in b, then log α in |t|);
beyond its smallest level, 0.001, p is clipped and `p_bound` is True (carried by Fama–MacBeth, sorts and
test results; reports print "≤ 0.001"). An independent check
(exact tail probabilities of the limiting quadratic form) gives 4.99–5.07 % at the table's 5 % quantiles.

### The Newey–West size problem (the legacy method, `lrv: nw_legacy`)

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

## Amihud–Hurvich: a predictive slope with a persistent score

On one entity, the question "does the score predict the next period's return?" is a predictive regression
y_t = α + β·x_{t−1} + u_t, and a persistent score biases its OLS slope. Stambaugh (1999), "Predictive
regressions", *Journal of Financial Economics* 54(3), 375–421, writes the score as an AR(1),
x_t = θ + ρ·x_{t−1} + v_t, with u_t = φ·v_t + e_t and φ = σ_uv/σ²_v (Amihud and Hurvich 2004, eqs. (1)–(2),
and y_t = α + β·x_{t−1} + φ·v_t + e_t, their eq. (5)). Then E[β̂ − β] = φ·E[ρ̂ − ρ] exactly (their eq. (3)), and E[ρ̂ − ρ] ≈ −(1 + 3ρ)/n (Kendall 1954). Scores of returns are often
persistent with innovations negatively correlated with returns, so the OLS t rejects far too often in one
direction: 22 % of worlds in the `greater` tail at 5 % on the fixture below.

`amihud_hurvich(y, x)` implements Amihud and Hurvich (2004), "Predictive regressions: a reduced-bias
estimation method", *Journal of Financial and Quantitative Analysis* 39(4), 813–841, eqs. (7) and (10), with n
the number of pairs (x_{t−1}, x_t), `y` the n returns and `x` the n + 1 scores:

1. ρ̂ is the OLS slope of x_t on (1, x_{t−1}); Var(ρ̂) its OLS variance;
2. ρ̂ᶜ = ρ̂ + (1 + 3ρ̂)/n + 3(1 + 3ρ̂)/n² (eq. (7));
3. v̂ᶜ_t = x_t − θ̂ᶜ − ρ̂ᶜ·x_{t−1}, with the paper's θ̂ᶜ = (1 − ρ̂ᶜ)·(x_1 + … + x_n)/n (its (E3.2)); a
   constant in v̂ᶜ is absorbed by the intercept of step 4, so θ̂ᶜ changes neither β̂ᶜ nor φ̂ nor their SEs;
4. OLS of y_t on (1, x_{t−1}, v̂ᶜ_t) gives β̂ᶜ, φ̂ and SE(β̂ᶜ). It is solved on demeaned columns scaled to
   unit SD (rank test included; df n − 3), so the result does not depend on the score's level or units;
5. SE² = φ̂²·Var(ρ̂ᶜ) + SE(β̂ᶜ)², Var(ρ̂ᶜ) = (1 + 3/n + 9/n²)²·Var(ρ̂) (eq. (10)); t = β̂ᶜ/SE.

The paper calls this standard error heuristic and gives no reference distribution (its applications compare
the t to 1.96). quant-lab refers t to the standard normal **[OURS]**, two-sided and per tail.

- **Assumptions**, disclosed with every result (`assumptions`): one stationary AR(1) predictor,
  non-overlapping one-period returns, i.i.d. errors.
- **`se`**: `ols` (default) is the augmented regression's OLS standard error, the paper's i.i.d. assumption;
  `ewc` replaces only SE(β̂ᶜ) by the EWC HAC standard error (`ols_hac(lrv="ewc")`). The φ̂²·Var(ρ̂ᶜ) term is
  the same under both.
- **Not enough data.** |ρ̂ᶜ| ≥ 1 gives `not_enough_data`: β̂ᶜ, ρ̂ᶜ and φ̂ are returned (bias can be measured
  on every world) but SE, t and p are not. ρ̂ᶜ ≤ −1 is refused like ρ̂ᶜ ≥ 1 **[OURS]**, since the paper
  assumes |ρ| < 1. The test comes first, so a trend or an explosive score is "not enough data", not
  `zero_variance`. Fewer than `AH_MIN_N` = 20 pairs gives `too_few_observations`
  [OURS]. A NaN in either series is refused (`[missing_values]`): a hole in a time series is never dropped
  silently [OURS].
- **The statistic series** `ah_statistic_series(y, x)` is z_t = x̃_{t−1}·y_t / mean(x̃²), x̃ the lagged score
  residualised on (1, v̂ᶜ_t), so mean(z) = β̂ᶜ exactly (Frisch–Waugh).

**Size on Stambaugh's fixture** (ρ = 0.99, corr(u, v) = −0.9, β = 0; σ_u = σ_v = 1; 4,000 worlds per T,
seed 20261222, `tests/calibration/test_predictive_size.py` with `QUANT_LAB_CALIBRATION=1`). *Unconditional*
counts a "not enough data" world as no rejection (the chance a user is told "significant" under H0);
*conditional* is over the tested worlds.

| | T = 260 | T = 520 |
|---|---|---|
| share "not enough data" | 23.9 % | 9.4 % |
| AH `greater` at 5 %, unconditional / conditional | 6.1 % / 8.1 % | 5.8 % / 6.4 % |
| AH `less` at 5 %, unconditional / conditional | 0.1 % / 0.1 % | 2.6 % / 2.8 % |
| AH two-sided at 5 %, unconditional / conditional | 3.2 % / 4.2 % | 3.7 % / 4.0 % |
| OLS t `greater` at 5 % | 22.3 % | |
| mean β̂ᶜ / mean OLS bias, over all worlds | 0.17 | 0.14 |

The one-sided test in the bias direction is oversized by about 3 points among the tested worlds at T = 260,
and a quarter of the worlds cannot be tested; at T = 520 it is within about 1.5 points. Without the
Stambaugh correlation (corr = 0, T = 260) the two-sided rate on tested worlds is 4.9 % for an AR(0.99) score
and 5.0 % for a random walk (with 26 % and 48 % of worlds "not enough data").

## The registered statistic of a backtest

A backtest's `hypothesis` registers one quantity; `statistic_series(sheet, real, *, benchmark)`
gives the series whose mean is that quantity, and `registered_inference(sheet, real, series, *, benchmark=None)`
its analytic leg. A run without a hypothesis registers the excess return, `greater`, threshold 0
(`NO_HYPOTHESIS`, [OURS]). How the run's returns are read (first-release booked returns, the next-period
window, the benchmark pairing) is in [BACKTEST.md](BACKTEST.md#the-registered-statistic).

| Quantity | Series | Inference (`method`) |
|---|---|---|
| `excess_return` | x_s = attribution return − cash return, per session (raw returns without a cash rate, `meta["no_cash_rate"]`) | EWC t of the mean (`ewc_mean`) |
| `alpha` | u_s = y_s − β̂₀·x_s − β̂₁·x_{s−1}, intercept kept, so mean(u) = α̂ | `ols_hac(y, [1, x, x_lag], lrv="ewc")`, t of α̂ (`dimson_ewc`) |
| `active_return` | strategy minus benchmark attribution return | EWC t of the mean (`ewc_mean`) |
| `signal_link`, several entities | IC_d = Spearman(scores_d, next-period returns_d), average ranks for ties, over the names with both finite | EWC t of the mean IC (`ewc_mean`) |
| `signal_link`, one entity | z_t = x̃_{t−1}·y_t / mean(x̃²) (`ah_statistic_series`), mean(z) = β̂ᶜ | Amihud–Hurvich (`amihud_hurvich`) |

- **Dimson alpha.** Dimson (1979), "Risk measurement when shares are subject to infrequent trading", *Journal
  of Financial Economics* 7(2), 197–226, sums the slopes on leads and lags of the market return. quant-lab uses
  the spec's restricted form, the current and one lagged benchmark return: y_t = α + β₀·x_t + β₁·x_{t−1} + ε_t,
  y and x the strategy's and the benchmark's excess returns, beta = β₀ + β₁. The first observation has no lag
  and is dropped (`alpha_first_lag`). `extra`: `beta0`, `beta1`, `beta_sum`, `raw_active_mean` (the mean of the
  strategy's minus the benchmark's return).
- **Threshold and direction.** t = (estimate − threshold)/SE. `p_one_sided` is 1 − F(t) for `greater`, F(t) for
  `less`, the two-sided p for `two_sided`; F is Student's t(ν), ν = ⌊0.4·T^(2/3)⌋ (EWC), or N(0, 1) for
  Amihud–Hurvich (ν is `None`).
- **Not enough data.** Fewer than `INFERENCE_MIN_N` = 20 observations (pairs for Amihud–Hurvich) give
  `reason: not_enough_data`: the estimate is kept, SE, t and p are NaN [OURS]. The deflated Sharpe ratio's
  caller uses the same gate. Other reasons: `zero_variance`, `degenerate_lrv` (EWC), `singular_design` (Dimson),
  `series_hole` (one entity).
- **One entity.** `signal_link` on a universe that only ever holds one entity routes to `amihud_hurvich` with
  `se` = `evaluation.predictive_se`. x is the score at decisions t₀..t₀+n, y_t the next-period return of decision
  t − 1, so the last decision's return (no next score) is unused. Leading and trailing unscored decisions are
  trimmed (`score_missing`); an unscored decision inside the stretch is `series_hole`: a time series is never
  compacted [OURS]. `extra`: `rho_c`, `phi`, `beta_ols`, `rho_hat`, `se_method`, `assumptions`, `ah_reason`
  (Amihud–Hurvich's own reason; its `too_few_observations` reads `not_enough_data`). A one-sided test on a very
  persistent score (`rho_c` at least `AH_PERSISTENT_RHO`, 0.95, or not measured) discloses
  `ah_one_sided_oversized_near_unit_root` (on Stambaugh's fixture, rho 0.99, the bias-direction tail rejects about
  8 % of tested worlds at 5 % with 260 decisions, 6.4 % with 520, and a quarter of worlds are not tested); the
  decision also needs the time shift's null below the level, and the two together reject about 5 % of such worlds
  at 260. No minimum length is set for a one-entity test, and both legs stay mandatory.
- **Holes.** The rank IC drops decisions with fewer than `IC_MIN_NAMES` = 3 usable names (`ic_too_few_names`),
  with every score or return tied (`ic_constant`), and skipped decisions (`decision_skipped`); names with a NaN
  score or return leave that decision's IC (`meta["score_missing_names"]`, `meta["return_missing_names"]`). The
  last decision's window ends with the run, not at a next fill, and is dropped (`ic_last_window`). A name stale at
  the fill, delisted, or whose prints stop in the window is read as in
  [BACKTEST.md](BACKTEST.md#the-registered-statistic) (`return_spans_fill`, `meta["ic_delisted_names"]`,
  `ic_after_delisting`, `ic_partial_window`). Nothing is filled with zero.
- **Compaction before EWC.** The EWC t runs on the series as kept: the dropped dates are removed, not filled, so
  neighbouring observations of the kept series may be further apart in time than one period. The long-run
  variance treats them as consecutive [OURS]; a series with many holes is better read with its `dropped` counts.
  A one-entity series is never compacted (a hole inside is `series_hole`).
- **Risk.** `benchmark_risk(real, benchmark)`: the Pearson correlation of the strategy's and the benchmark's
  attribution returns, the plain OLS beta of the excess returns and the Dimson beta β₀ + β₁, on the paired
  observations, with their count.
- **The judged series of a long-biased book** (`evaluate.judged_series`, `evaluate.judged_inference`). A book
  whose net exposure ν sits away from its quantity's reference exposure (`evaluate.REFERENCE_EXPOSURE`: 0 for the
  excess return, 1 for the active return) earns the market on that gap, and its plain t measures the gap's beta,
  not an edge. The judged series takes the gap out: against `equal_weight`, the strategy's attribution return
  minus that of the equal-weight book of the same universe held at ν (`evaluate.equal_weight_run`, the cash
  return cancelling), on the sessions both hold, the strategy's up to its own bankruptcy session (a matched
  book or benchmark that goes bankrupt first or on that session, in either mode, ends the series strictly before
  its bankruptcy session,
  disclosed `net_leg_baseline_bankrupt`, and degrades the decision when it goes first,
  `net_leg_reference_bankrupt`); for the active return, `r − c − ν (b − c)` on the
  benchmark pairs (`scaled_benchmark`); against `alpha`, the registered alpha inference itself (`dimson_ewc`). Its
  t is the EWC t of the mean on `values − threshold`: the threshold is the required margin over the matched book,
  a return per session. A series without variance (a book that is its own matched baseline: one name at a constant
  2x, or a rule that holds every name, which differs from the matched book by rounding; its sd at most
  `NET_LEG_IDENTICAL_TOL`, 1e-9, times the strategy's returns') answers no edge, t 0 and p 1, no minimum
  detectable effect, disclosed `net_leg_identical_to_baseline` and not degraded [OURS]; fewer than 20
  values is `not_enough_data`. The matched book is held at the strategy's mean target net exposure
  (`evaluate.target_exposure`: the targets' net weights, each weighted by the sessions it is held) [OURS]: the
  realised ratio of net exposure to equity drifts with the market between decisions (a 2x long book reads about
  1.998), and a book matched at that ratio keeps (2 − 1.998) of the market, whose t is the market's (measured:
  1.73 against the plain 1.74 on a 2x index book), so the comparison would still pass on beta.

## The relabelling null of a backtest

The null leg of a cross-sectional backtest (`run_null`, see [BACKTEST.md](BACKTEST.md#nulls)) reassigns each
date's real scores across names with a map drawn once per draw and applied afresh at each date: by default a
global permutation contracted to each date's scored set (a receiver takes the next scored name along its
cycle). The null keeps the scored set and the NaN mask of every date and is uniform on its permutations; a
receiver keeps its donor, so the donor's score path, while both stay scored and no name between them on the cycle
returns, and the link between a name and its own scores is broken except at fixed points, as under any uniform
permutation. Measured on a coverage-0.8 world: a receiver scored at two consecutive dates keeps its donor 68 % of the time, 84 %
when its earlier donor is still scored. The real run keeps every name's own score path, so
the null's persistence is lower than the real run's wherever the scored set moves. It compares the registered HAR t (not the raw estimate) of the real run with the same t on each draw:
p = (1 + #{null t at least as extreme}) / (1 + draws), with its Monte Carlo SE; p < 0.05 needs at least 20
draws, a pass counts only from 200 (`evaluate.NULL_PASS_DRAWS_MIN`, [BACKTEST.md](BACKTEST.md#the-search-ledger)), and a
confirmatory run needs 200. A strategy-return quantity reruns construction and accounting per draw on
the cached predictions; the rank IC (`signal_link`) needs no rerun. Every leg compares on gross returns for a
strategy-return quantity, with the net p beside it (`p_net`): the null's reassignments add turnover, which lowers
its net t: on net returns it is anti-conservative for `greater` (9.50 %
at a nominal 5 % on the calibration worlds) and conservative for `less` (2.25 %); two-sided follows the
null's centre (2.25 % on the zero-drift worlds, anti-conservative when the extra costs pull the null toward 0); the report
discloses the side that applies to the net p (`null_net_anticonservative` or `null_net_conservative`), as
information beside the compared gross p. On gross returns the relabelling's size is 3.50 % (`greater`, the
compared p, inside the band [2.43 %, 6.57 %]), 6.00 % (`less`) and 4.75 % two-sided on the same 400 worlds, measured
with the gross comparison, the bankruptcy cut and the worst-value rule in place (`NULL_REVISION` 2).

A per-date shuffle (an independent permutation of the scores at every date) is not this null: it breaks the
persistence of the scores, so on worlds where a name's score has a permanent component and its mean return
is persistent, a chance correlation of the two survives the whole sample in the real run but not in the
shuffled ones, and the shuffle's null is too narrow. The calibration uses it as a negative control; on its
worlds the shuffle did not over-reject (4.8 %), so that control is a strict expected failure, not a pass.

## The time-shift null of a backtest

On a small universe (a median below 10 names) or on one entity, there is no cross-section to relabel; the
null leg shifts each name's score path in time instead (`run_null(kind="time_shift")`, see
[BACKTEST.md](BACKTEST.md#nulls)). The score of decision d becomes the real score of decision
(d − o) mod T_d, the returns stay where they are, and every offset o in [g, T_d − g] is enumerated, with
g = lookback + horizon + 20 sessions, in decisions and rounded up, plus one decision period [OURS] (the
statistic's own return window, fill lag included). The p is the enumeration's
(1 + #{offsets at least as extreme}) / (1 + offsets), with no Monte Carlo SE. Fewer than 20 independent shifts
(⌊T_d / g⌋), fewer than 20 offsets, or fewer than 20 offsets with a t give "not enough data". Shifts of one path
are not independent draws: the test assumes the joint process of scores and returns is stationary
(`stationarity_assumed`, always disclosed). On one entity the statistic is the Amihud–Hurvich t, and the
leg is meant to be read with it: on Stambaugh's fixture each alone is oversized in the bias direction, their
conjunction is not (below).

## Calibration of the backtest legs

Each leg is calibrated on worlds without an effect, with the structure a wrong test mistakes for one. Size is
the probability that the rule says "significant" under H0 **over all worlds** (unconditional, "U"), with a
world that cannot be tested ("not enough data") counted as no rejection; the rate over the tested worlds
(conditional, "C") is given beside it, per tail. The full-size runs are opt-in (`QUANT_LAB_CALIBRATION=1`);
a reduced copy of each runs in the slow suite. Bounds are set before the run and never widened to pass.

**Amihud–Hurvich** (one-entity `signal_link`, `tests/calibration/test_predictive_size.py`): the table in
[the Amihud–Hurvich section](#amihudhurvich-a-predictive-slope-with-a-persistent-score). In short, on Stambaugh's
fixture the `greater` tail (the bias direction) rejects 6.1 % U / 8.1 % C at T = 260 and 5.8 % / 6.4 % at
T = 520, with 23.9 % and 9.4 % of worlds "not enough data"; the `less` tail 0.1 % / 0.1 % and 2.6 % / 2.8 %.

**Time shift** (`tests/calibration/test_time_shift_size.py`, 4,000 worlds a case, seed 20261222, measured
2026-12-22). One-entity worlds are Stambaugh's: T returns after T + 1 scores, monthly decisions, every offset
in [1, T] a draw (the test sets g = 1), the Amihud–Hurvich t as the statistic, both tails from the same draws.

| Case (T = 260 unless said) | tested | shift `greater` U / C | shift `less` U / C | conjunction `greater` U / C | conjunction `less` U | bounds |
|---|---|---|---|---|---|---|
| no effect, corr 0, AR(0.99) score | 74.6 % | 4.0 / 5.4 % | 3.6 / 4.9 % | 2.4 / 3.2 % | 2.1 % | shift per tail U ≤ 6.5 %, C ≤ 8 % |
| no effect, corr 0, random-walk score | 54.0 % | 2.6 / 4.8 % | 2.5 / 4.6 % | 1.4 / 2.6 % | 1.4 % | as above |
| Stambaugh (ρ 0.99, corr −0.9) | 73.7 % | 6.1 / 8.3 % | 0.03 / 0.03 % | 4.7 / 6.3 % | 0.0 % | conjunction `greater` U ≤ 6.5 %, C ≤ 8.5 %; `less` U ≤ 6.5 %; shift `greater` C ≤ 13 % |
| Stambaugh, T = 520 | 90.7 % | 6.5 / 7.2 % | 0.2 / 0.3 % | 4.8 / 5.3 % | 0.1 % | as above |

The conjunction is "Amihud–Hurvich p < 0.05 and shift p < 0.05". On the Stambaugh fixture the Amihud–Hurvich
test alone rejects 6.0 / 8.1 % (`greater`, U / C) at T = 260 and 5.9 / 6.5 % at 520: the shift alone is oversized
in the bias direction as much as the analytic test, and their conjunction brings the rate under 5 % over all
worlds. Power (AR(0.9) score, corr −0.9, β = 2.8·√((1 − ρ²)/T)): the conjunction rejects 85.1 % at T = 260 and
88.9 % at 520 (bound > 50 %). The five-name cost-bearing world (threshold rule, 10 bp, excess return, every
offset rerun; bound: size U ≤ 8 % on the compared gross p), 200 worlds, all tested, rerun with g = 5 and the gross
comparison: gross 6.0 %, `less` tail 6.0 %, net 5.5 %.

**Random text** (`tests/calibration/test_random_text_size.py`, opt-in, no reduced copy since a draw is a full
text run): 150 uninformative text worlds (10 names, monthly documents from one Zipf vocabulary with a permanent
per-name length, factor returns with heterogeneous betas, weekly decisions over 2 years, the rank IC), 99 draws
each, so the attainable size is 4 %. Measured 2026-12-22 (seed 20261223): 4.7 % rejected at 5 %, every world
tested (U = C), mean p 0.50; bound 7.5 % (4 % plus 2 Monte Carlo SE), with a rate of at least 1 %, at least 90 %
of worlds tested and a mean p in [0.4, 0.6]. The worlds draw their text the way the null does, so they validate
the leg's machinery, not its robustness to a per-name persistent vocabulary, which the relabelling leg covers
through the max rule (both legs must pass).

**Relabelling.**

> [!note] Placeholder: the relabelling null's donor map is being reworked; its calibration rates (the IC path,
> the per-date shuffle as a negative control, the net excess-return worlds, unconditional and conditional per
> tail) will be added here once they are measured on the final map.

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

### The decision rule of a backtest

A backtest's rule has two legs: the corrected analytic p below 0.05 **and** the uncorrected null p
below 0.05. The corrected leg is the Šidák p of the registered (EWC) one-sided p with N_eff (below), for every
hypothesis; for `excess_return` and `alpha` with `greater` and threshold 0 the deflated Sharpe ratio is shown
beside it as an indication only, and never enters the rule (`attainable`, `not_enough_data`). The null leg is the main null's p (relabelling or
time shift); a model that reads text adds the random-text leg, and the rule takes the larger of the two p values,
so both must pass (`combined_null_p` [OURS]: the specification names one null p). A leg with fewer than 20
usable draws cannot give p < 0.05 (1/(1 + 19) = 0.05). Every null leg compares the HAR t on gross returns for a
strategy-return quantity, the net p beside it (costs are the analytic leg's, on net returns). For a long-biased
book (its net exposure more than `evaluation.net_leg.exposure_threshold` from the quantity's reference: 0 for the
excess return, 1 for the active return) the analytic leg is the **net leg**: the EWC t of the book's return over
the exposure-matched reference (the equal-weight book at its exposure, the scaled benchmark, or the registered
alpha), corrected by Šidák with the family's full variant count n, not N_eff (`net_leg_sidak_full_n` [OURS]: ρ̄ is
measured on the raw registered series, which share the market beta, so N_eff would undercount the selection edges'
independence the other way). A long-biased book whose plain leg stands (`evaluation.net_leg.against: cash`, or a
matched book held at cash, or a sheet whose `exposure_threshold`, at most 1, is raised above the default 0.2) is
corrected the same way whenever its gap exceeds 0.2: the Šidák p of the registered p over the family's full
variant count, disclosed `net_leg_sidak_full_n` (and `net_leg_threshold_raised`) [OURS]. A bankruptcy, a reference bankrupt first or a matched book beyond its bound degrades
the decision (`degraded_reasons`). Every run of this version is exploratory: the result's
`decision` block carries each component with `verdict: null` ("exploratory: no confirmatory gate yet"); no yes or no.

## Search and multiplicity

A backtest is rarely the first variant tried. The library corrects the best of N trials in two ways
(`quant_lab.stats`; the backtest's evaluation applies them).

- **Effective number of trials** (`effective_n`). Bailey and López de Prado (2014), "The deflated Sharpe
  ratio", *J. of Portfolio Management* 40(5), Appendix A.3, eq. (9): N_eff = ρ̄ + (1 − ρ̄)·M, with M the
  number of trials and ρ̄ their average pairwise correlation, clipped to [0, 1]. N_eff is a real number:
  M near-identical trials (ρ̄ ≈ 1) count as about one, M independent ones as M. The paper warns that the
  estimate is unreliable with more trials than observations: given the series length T, M > T emits an
  `[n_eff_unreliable]` warning, which the caller discloses.
- **Šidák** (`sidak`, `sidak_level`). Šidák (1967), "Rectangular confidence regions for the means of
  multivariate normal distributions", *JASA* 62(318), 626–633: the corrected p of the best of N_eff
  trials is p* = 1 − (1 − p)^N_eff, and the per-trial level is α* = 1 − (1 − α)^(1/N_eff).
- **Probabilistic Sharpe ratio** (`sharpe_moments`, `psr`, `sharpe_se`). Bailey and López de Prado
  (2012), "The Sharpe ratio efficient frontier", *J. of Risk* 15(2), eq. (11), built on the asymptotic distribution of ŜR in eq. (8):
  PSR(SR*) = Φ((ŜR − SR*)·√(T − 1) / √(1 − γ̂₃·ŜR + ((γ̂₄ − 1)/4)·ŜR²)). ŜR is non-annualised
  (mean / sd, ddof = 1), γ̂₃ the sample skewness and γ̂₄ the sample **non-excess** kurtosis (moment
  estimators). A non-positive radicand gives NaN with `degenerate_moments`; it is never clipped. So do
  moments no distribution has, γ̂₄ < 1 + γ̂₃² (Pearson 1916; typically an excess kurtosis passed as γ̂₄),
  within a relative tolerance `KURT_BOUND_TOL` = 1e-9 [OURS], since the paper's example sits exactly on the
  bound. The PSR is asymptotic: these functions set no minimum T beyond 2, and the caller gates short
  series.
- **Deflated Sharpe ratio** (`expected_max_sharpe`, `deflated_sharpe`). Bailey and López de Prado (2014),
  eq. (2): DSR = PSR(SR₀), with the expected maximum Sharpe of N_eff trials, eq. (1),
  SR₀ = √V·((1 − γ)·Φ⁻¹(1 − 1/N_eff) + γ·Φ⁻¹(1 − 1/(N_eff·e))), γ = 0.5772156649 (Euler–Mascheroni) and
  V the variance of the trials' non-annualised Sharpes. The quantiles are taken from the upper tail
  (Φ⁻¹(1 − p) as `norm.isf(p)`), which keeps their digits at large N_eff. Two guards:
  - **trial-variance floor**: V is max(V, 1/T), and 1/T with fewer than two comparable trials
    (`floor_applied`); 1/T is the variance of a Sharpe estimate under the null;
  - **SR₀ ≥ 0**: the bracket turns negative below N_eff ≈ 1.28 (N_eff = 1.05 gives SR₀ ≈ −0.48·√V),
    which would make DSR larger than PSR(0) and let two near-identical variants pass. SR₀ is clipped at 0
    (`sr0_clipped`). With N_eff = 1 the result is PSR(0), labelled `psr`.

  The paper's numerical example (pp. 9–10: N = 100, V = 1/2 annualised, T = 1,250, ŜR = 2.5 annualised,
  γ₃ = −3, γ₄ = 10, 250 periods a year) gives SR₀ = 0.1132 and DSR = 0.9004; a unit test replicates it to
  four digits.
- **What the deflated Sharpe ratio assumes, and its measured rates.** The PSR, and so the DSR, treats the returns as
  serially independent (eq. (8)'s asymptotic variance has no autocorrelation term), and `1 − DSR` is read
  against 0.05 like a p value although it is not one. Measured on simulated daily series with a zero mean
  (thousands of draws each; the brackets are 95 % intervals):
  - **one trial, serial correlation**: `1 − PSR < 0.05` in 6.7 % of series with first-order autocorrelation 0.1,
    11.3 % [11.0, 11.6] with 0.3, and 23 % for a 5-session moving sum; the EWC t of the mean on the same series
    rejects in 5.0–5.1 %. A book of thinly traded names or smoothed marks is in this case: the decision uses the EWC t;
  - **after a search**: the best of N independent null trials passes in 0.0–1.7 % of cases, not 5 %, and the
    cost is power: one real strategy with an annual Sharpe of 1.0 over 5 years among 5 trials passes the DSR in
    5.5 % [4.8, 6.2] of cases, against 45 % for Šidák at N = 5 (whose false-alarm rate measures 5.1 %); at
    N = 20, 2.9 % against 29 %. The trial variance V also grows with a real effect, which raises the hurdle;
  - **N_eff below 1.28**: SR₀ is clipped at 0, so five variants correlated at 0.95 (N_eff 1.2) pass in 8.0 %
    [7.9, 8.1].

  The paper's formula is computed as written, but these rates are why the backtest corrects the EWC p by Šidák
  for every hypothesis and shows the DSR beside it as an indication only (it assumes independent returns and is
  conservative after a search).
- **The Šidák route, measured** (`tests/calibration/test_sidak_route.py`, seed 20261223, 2,000 families per row;
  the skewed row 10,000 series). Each series' registered one-sided p (`registered_inference`, the EWC t) and the
  family's trials as the ledger builds them (`search._trial_set`) go through the route (`evaluate._route`): the
  best series' Šidák p over N_eff. A family is a false alarm when that p is below 0.05; the test's bound on the
  rate's 95 % Wilson upper bound is 8 %.

  | Family | Route | Wilson upper | Uncorrected | Šidák over the full N |
  |---|---|---|---|---|
  | 5 series, AR(1) 0.3, innovations correlated at 0.5, T 1,250 | 6.1 % | 7.2 % | 14.7 % | 4.3 % |
  | 20 such series | 5.7 % | 6.8 % | 33.3 % | 3.9 % |
  | a few close variants: 5 such series, innovations correlated at 0.9 | 7.3 % | 8.5 % | 10.4 % | 2.2 % |
  | a period picked after the data: 8 windows of 750 sessions of one driftless series, shifted by 250 | 3.7 % | 4.6 % | 23.5 % | 3.4 % |
  | staggered near-twins: 10 models, each with a near-twin, on 260-session windows staggered by 10 | 2.4 % | 3.2 % | 40.8 % | 2.1 % |
  | one short skewed series: 60 monthly values, left-skewed (the PSR: 5.1 %) | 6.7 % | 7.2 % | — | — |

  A few close variants of one sheet are the route's worst measured case: the linear N_eff (about 1.4 here) is
  below the 5 tries and the EWC t adds its own oversize, so the rate is 7.3 % and its Wilson upper bound passes the
  8 % bound; that row has its own regression bound, 10 % (`CLOSE_BOUND`), and the oversize is open [OURS: measured,
  daily review of 2026-12-24, m5 of #15]. The t is oversized on short skewed samples, so a Šidák pass the DSR does not share is disclosed
  (`sidak_passes_dsr_does_not`). The linear N_eff over-corrects clustered families: two clusters of 25
  near-identical variants give ρ̄ 0.49 and N_eff 26 where 2 trials are true, a false-alarm rate near 0.4 %.
- **The conclusion, measured** (`tests/calibration/test_conclusion_size.py`, seed 20261224, 2,000 families a
  row). The same pieces as the route, then `conclusion.status_of` on the judged series, the shuffle test taken as
  passed (the worst case for a false `significant`); useful gain 1 % a year. Rates with their binomial standard
  error and 95 % Wilson interval; the bound on a size's Wilson upper bound is 8 %, the expected power must fall in
  the Wilson interval widened by 3 points.

  | Family | Measured | Rate | Standard error | Wilson interval |
  |---|---|---|---|---|
  | luck: 20 driftless series, AR(1) 0.3, innovations correlated at 0.5, T 1,250, the best judged | `significant` | 5.65 % | 0.52 % | [4.7 %, 6.7 %] |
  | a useful edge: 5 such series of T 2,520, the first with a true mean of exactly 1 % a year, the first judged | `no_useful_gain` | 1.9 % | 0.31 % | [1.4 %, 2.6 %] |
  | power: one iid series, annual Sharpe ratio 0.4 over 10 years (exact power of the EWC t: 34.8 %) | corrected p passes | 34.8 % | 1.07 % | [32.7 %, 36.9 %] |

  A lucky best of 20 is `significant` at about the nominal rate, and otherwise `cannot_conclude`, never
  `no_useful_gain`; a true edge at the useful gain is denied it in 1.9 % of families, below 5 % because the bound
  sits at the corrected level over N_eff (it is `significant` in 2.3 %); every power pass is `significant`.
- **In a backtest** (`effective_trials`, see [BACKTEST.md](BACKTEST.md#the-search-ledger)), M is the family's
  trials in the run's ledger prefix: its variants, comparable `signal_link` variants that store an identical IC
  series put to the same test (the same `inference_hash`) counting once. ρ̄ is the mean correlation of the comparable trials'
  statistic series over pairs with at least 252 common sessions or 60 common decisions (the sheet's
  `evaluation.search`, at least 30), averaged over every pair of the trials in a qualifying pair (a pair with too few
  common dates enters at 0). A trial that no qualifying pair measures counts as independent and does not
  inherit ρ̄: N_eff = ρ̄ + (1 − ρ̄)·N_M + (N − N_M), N_M the trials in at least one pair [OURS; equal to eq. (9)
  when every trial is measured]. Identical series are one column of ρ̄; each other setting an identical series was
  put to (a direction, a threshold, an evaluation field: any variant field but the seed) adds one trial
  (`test_variants` [OURS]), and another seed alone adds none (disclosed `seed_variants`), so N_eff never exceeds
  N. A seed draws the relabelling null again, so the null draws of seed twins are pooled into one p (the null leg's
  p over every twin's draws, [BACKTEST.md](BACKTEST.md#the-search-ledger)): without it, on pure noise near the
  level, re-rolling the seed passes the shuffle test by its Monte-Carlo error alone (2 seeds of 8 at 200 draws in
  the daily review of 2026-12-24). A pair's correlation is that of the two sample means: the correlation on the common dates times the overlap
  share n_common / √(n_i·n_j) [OURS: windows of one series on shifted periods correlate at 1 on their common
  dates; without it eight 750-session windows shifted by 250 count as one trial]. `n_eff_unreliable` compares the comparable trials with the run's observation
  count. V is the ddof = 1 variance of the comparable trials' non-annualised statistic Sharpes, one per trial (a
  duplicate would shrink V and lower the hurdle). The corrected p is the Šidák p of the one-sided p (the
  two-sided p for `two_sided`); the DSR, when indicated, uses the same N_eff and V. Per-decision series (an IC per weekly or monthly
  decision) would reach 252 common dates only after about 5 or 21 years, so their minimum is 60 decisions
  [OURS]; below it a pair does not qualify and N_eff counts its trials as independent: conservative. An IC on
  overlapping return horizons is autocorrelated, so 60 decisions are fewer than 60 effective observations.

## Minimum detectable effect

- **t form** (`mde_t`): MDE = δ·SE with δ solved on the noncentral t so that the exact power is the stated one,
  P(t′(ν, δ) > t₁₋α*,ν) = power one-sided; two-sided uses t₁₋α*/2,ν and adds the far tail
  P(t′(ν, δ) < −t₁₋α*/2,ν). α* is the Šidák level; with no ν the normal (one-sided, the closed form
  (z₁₋α* + z_power)·SE). Defaults: 5 % and 80 % power. `power_noncentral_t` gives that exact power. The textbook
  form (t₁₋α*,ν + t_power,ν)·SE only approximates it, and on few degrees of freedom at a corrected level it falls
  short: at α* = 0.005 and ν = 2 its power is 0.70, not 0.80 (the tests check 0.80 at ν = 2 to 1,000).
- **Sharpe form** (`mde_sharpe`) [OURS], the DSR's indication: SR_MDE = SR₀ + (z₀.₉₅ + z₀.₈₀)·σ̂(SR) with σ̂(SR)
  the PSR standard error evaluated at SR₀. Multiplying by the series' standard deviation gives a mean.
- **In a backtest** every registered quantity carries its `mde` at power 0.80 (`method: t`): the t form at the
  Šidák level `sidak_level(0.05, N_eff)` (the family's full variant count n under the net leg or for a
  long-biased book's plain leg) with the registered statistic's SE and ν. A DSR-indicated hypothesis adds
  `mde[q].dsr_form` (`sharpe`, `value`, `sharpe_annualised`, `level` 0.05, `power`, `se_sharpe`, `reason`), an
  indication. The plain box states the t form: an effect below it could not have been detected with this data.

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
| relabelling null | the registered HAR t as the statistic [OURS]; a stateless map per draw, a global permutation contracted to each date's scored set (`RELABEL_MAP` `first_return`) [OURS]; at least 20 draws for p < 0.05, 200 for a pass to count and for confirmatory runs |
| random-text null draws | at least 200 usable draws for confirmatory runs |
| time-shift null | gap lookback + horizon + 20 sessions in decisions, rounded up, plus 1 decision period [OURS]; every offset in [g, T_d − g]; fewer than 20 independent shifts, offsets or offsets with a t is "not enough data" |
| backtest decision rule | corrected analytic p < 0.05 (Šidák on the EWC p with N_eff; the family's full n under the net leg or a long-biased book's plain leg [OURS]; the DSR an indication) and null p < 0.05; with two null legs the larger p [OURS]; verdict `null` while exploratory |
| calibration of the backtest legs | size over all worlds, "not enough data" counted as no rejection; conditional rates per tail beside it; relabelling with 199 draws, random text with 99 (attainable size 4 %), the time shift on every offset |
| decision rule | analytic p < 0.05 and null p < 0.05; Benjamini–Hochberg q 0.10 on the larger |
| Freedman–Lane | 500 permutations |
| Fama–MacBeth | rank regressions, at least 10 entities per period |
| long-run variance (`lrv`) | EWC, ν = ⌊0.4·T^(2/3)⌋, Student's t(ν); `nw`: S = ⌈1.3·T^(1/2)⌉, fixed-b, at least 8 observations; `nw_legacy`: 6 lags |
| analytic p flagged as oversized | `nw_legacy` below 60 periods; `ols_hac` below 60 rows under every `lrv` |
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
| effective number of trials | N_eff = ρ̄ + (1 − ρ̄)·M, ρ̄ clipped to [0, 1]; `[n_eff_unreliable]` when M > T (B&LdP 2014, App. A.3) |
| Šidák | p* = 1 − (1 − p)^N_eff; level α* = 1 − (1 − α)^(1/N_eff) |
| deflated Sharpe | non-annualised inputs; γ̂₄ < 1 + γ̂₃² is `degenerate_moments` within `KURT_BOUND_TOL` 1e-9 [OURS]; trial-variance floor 1/T (`deflated_sharpe`, `T_floor`); SR₀ clipped at 0 [OURS]; N_eff = 1 is PSR(0) |
| minimum detectable effect | 5 % at the Šidák level, 80 % exact power on the noncentral t (`mde_t`); Sharpe units at SR₀ beside it for DSR-indicated hypotheses (`mde_sharpe`, level 0.95, `dsr_form`) [OURS] |
| registered statistic | at least `INFERENCE_MIN_N` = 20 observations [OURS]; rank IC over at least `IC_MIN_NAMES` = 3 names [OURS]; Dimson alpha with one lag (the spec's restricted form); no hypothesis: excess return, `greater`, 0 [OURS] |
| Amihud–Hurvich | standard-normal reference for t [OURS]; at least `AH_MIN_N` = 20 pairs [OURS]; ρ̂ᶜ outside (−1, 1) is "not enough data" (ρ̂ᶜ ≤ −1 [OURS]); `se`: `ols` (default) or `ewc`; a NaN refused [OURS] |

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
