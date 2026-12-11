# Claims and Limitations

This file records what the project claims, what it does not claim, and every
modeling decision with the evidence behind it. It is written alongside the work
so that decisions cannot be quietly changed after results are seen. Decisions
that were frozen before a result was observed are marked **FROZEN**.

## 1. What this project is

A methods demonstration of an experiment-calibrated Bayesian marketing mix model
(MMM) and constrained budget optimizer, built on a public **simulated** benchmark
dataset (`dt_simulated_weekly` from Meta's Robyn, MIT license).

- It is not real company data and makes no claim about any real business.
- The "lift test" used for calibration is **simulated** (see section 6).
- Any revenue-lift figure produced by the optimizer is a **projection from a
  model**, not a measured result.

## 2. Targets are hypotheses, not results

The original spec listed targets: 26-week MAPE < 8%, +6% to +12% incremental
revenue at flat budget, 90% HDI coverage of 85-95%, R-hat < 1.01 with zero
divergences. These are targets. Reported numbers are whatever the code produces,
including when they miss the targets.

## 3. Data

- 208 weekly rows, 2015-11-23 to 2019-11-11, weekly spacing, no nulls (validated
  in `src/mmm/data.py`).
- Provenance (source URL, commit, retrieval date): `data/DATA_README.md`.
- Train: weeks 1-182. Holdout: weeks 183-208 (2019-05-20 to 2019-11-11).
- `facebook_I` and `search_clicks_P` are diagnostic only and excluded from models.

## 4. EDA findings and the modeling decisions they drove

### 4.1 The spec's collinearity premise was tested and not supported

The spec framed the problem as spend multicollinearity. Channel-to-channel VIF is
low: max raw VIF 1.82, max adstocked VIF (theta = 0.5) 2.74. The identification
problem is instead **confounding between spend and seasonality**, which VIF between
channels cannot measure.

### 4.2 Spend-seasonality confounding is confirmed, and is uneven across channels

Q4 versus rest-of-year average weekly spend ratio: TV 3.80, Facebook 2.45,
search 1.68, OOH 1.51, print 1.41.

Correlation of spend with the STL seasonal component of revenue (train only):
search 0.41, newsletter 0.39, TV 0.38, Facebook 0.35, print 0.16, OOH 0.08.

A model without strong seasonal controls would over-credit search, newsletter, TV
and Facebook. Print and OOH are largely unconfounded.

### 4.3 No trend term

- ADF rejects a unit root (p = 6.4e-7). KPSS does not reject stationarity or
  trend-stationarity (statsmodels reports p = 0.1, meaning p >= 0.1).
- STL trend variance share: 0.01%.
- Train-only OLS slope: 398 per week, SE 2,326 (HAC), p = 0.86.

Decision: no linear trend in the main model. A trend run may be added later as a
robustness check.

### 4.4 Seasonality dominates revenue

STL seasonal variance share 87%; peak-to-trough amplitude about 140% of mean
revenue. Fourier terms alone explain about 78% of train variance (adj R2 0.780
at S = 2).

### 4.5 Fourier harmonics: S = 2

Train-only BIC is 5167.29 at S = 1 and 5167.43 at S = 2, an effective tie
(difference 0.13). S = 2 was chosen because it was the spec's assumption and has
a slightly higher adjusted R2 (0.780 vs 0.770). S = 1 is equally defensible.

### 4.6 Competitor sales is residualized

`competitor_sales_B` is 93.4% explained by the S = 2 Fourier terms (train R2 =
0.934) and had VIF 16.2 against `cos_1`. The residual (after the Fourier
regression) still correlates 0.44 with the revenue residual (train, in-sample,
before media and events are controlled for), so it carries signal.

Decision: use `competitor_resid`, with the Fourier regression fit on train rows
only and applied unchanged to the holdout. After residualizing, the max VIF
across all model features is 1.82. This 0.44 is evidence the control is worth
including, not an effect size.

Planned sensitivity check: use the raw competitor series instead.

### 4.7 Events

There are two event dummies. Each equals 1 in exactly one week (2018-05-21 and
2019-04-22), both in train. Each coefficient is therefore identified from a single
observation and is not interpreted individually. Both events are absent from the
holdout.

### 4.8 Spend variation and pulsing

Share of zero-spend weeks: OOH 59%, print 58%, TV 56%, Facebook 51%, search 15%,
newsletter 0%. Pulsed channels help identification through on/off contrast but
rest on relatively few burst weeks, so wide intervals are expected.

### 4.9 Paid media is a small share of revenue

Paid spend is 3.84% of revenue on average: OOH 2.37%, TV 0.82%, search 0.33%,
print 0.21%, Facebook 0.12%. Consequences:

- Wide credible intervals are the expected outcome, not a failure.
- Facebook, the spec's lift-test channel, is the smallest spender, so its
  posterior will lean heavily on the prior.
- Sensitivity analysis on the lift-test prior is therefore required, not optional.

### 4.10 `l_max = 8` is an assumption

Cross-correlation of STL-residualized channels with STL-residualized revenue is
mostly inside the noise band (about +/-0.14 for n = 208) and includes implausible
negative values. It neither supports nor refutes `l_max = 8`. STL residualizing
also removes any media effect that is itself seasonal, biasing the CCF toward
zero. A sensitivity run on `l_max` is planned.

### 4.11 Process note

The initial STL decomposition in the EDA used all 208 weeks and is descriptive
only. Every modeling decision (trend, harmonics, competitor treatment) was made
using train rows only.

## 5. Ridge baseline

**FROZEN in commit `7f48343` before the holdout was scored.**

- Design: 5 paid channels + newsletter (adstock, then Hill), `competitor_resid`,
  Fourier S = 2, two event dummies, no trend. Revenue scaled by train mean.
- Non-negativity on media coefficients only (`scipy.optimize.lsq_linear` on a
  ridge-augmented system); controls unconstrained; intercept unpenalized.
- Tuning: `TimeSeriesSplit` (4 folds x 26 weeks) on train only; coordinate descent
  over (decay, slope, half-saturation) per channel; alpha grid {0.01, 0.1, 1.0}.
- Chosen alpha 1.0; CV RMSE 0.1504 (scaled revenue). No media coefficient was
  clipped to zero.
- Scaling constants (train max, train mean) use all train rows, including CV
  validation folds. This is a mild approximation affecting CV only.
- A test (`test_tuning_ignores_holdout_revenue`) confirms that corrupting holdout
  revenue changes nothing that is fitted.

### Results

- Train MAPE 7.67%.
- Holdout (scored once): MAPE 5.08%, NRMSE 0.0488 (normalized by mean actual).

### Limitations of the Ridge baseline

- **Grid edges.** Alpha = 1.0 is the top of its grid. Decay = 0.2 (TV, print,
  search) and half-saturation = 0.3 (TV, OOH, print) are at the bottom of theirs.
  The search was constrained by the grid. The grid was **not** widened after the
  holdout was seen, because that would no longer be a clean evaluation.
- **ROAS is unstable.** Train average ROAS across alpha 0.01 to 100:

| alpha | TV | OOH | print | Facebook | search |
|---|---|---|---|---|---|
| 0.01 | 9.14 | 1.37 | 10.02 | 9.42 | 1.16 |
| 0.1 | 9.03 | 1.32 | 9.81 | 10.48 | 1.52 |
| 1.0 | 8.01 | 1.06 | 8.65 | 14.45 | 3.26 |
| 10 | 4.20 | 0.54 | 5.81 | 12.53 | 4.25 |
| 100 | 1.22 | 0.18 | 2.10 | 6.01 | 2.60 |

  Several-fold swings, non-monotonic behavior (Facebook, search) and changing
  channel rankings mean Ridge point-estimate ROAS is **not treated as a finding**.
  This is the motivation for reporting posterior intervals.

## 6. Simulated lift test

**FROZEN before any Bayesian result was produced** (`results/lift_test_spec.json`).

- Rule: simulated lift-test ROAS = Ridge train ROAS x factor, with factors
  {0.5, 1.0, 1.5} and experiment SD = 20% of the mean.
- Channels: OOH (headline) and Facebook (weak-identification stress test).
- Facebook's frozen Ridge ROAS is 14.4, far above realistic paid-social returns.
- Facebook runs: (a) the frozen rule (Ridge ROAS x {0.5, 1.0, 1.5}), the primary
  run; (b) one additional run anchored to a stated external benchmark of
  ROAS = 2.2 (SD 20%), taken from the original project spec. It is an
  illustrative figure, not a measurement, and a sensitivity scenario, not a
  replacement for the frozen rule. Both are reported.
- **Circularity:** the Ridge estimate sets the simulated "truth", so this is a
  method demonstration, not independent validation.

## 7. Holdout window

- 2019-05-20 to 2019-11-11 (26 weeks, ISO weeks 21-46).
- Includes weeks 45-46 (start of the Q4 ramp); excludes peak weeks 47, 48, 52.
- Holdout mean revenue is 1.68M, about 5.7% below train's same calendar weeks.
- Holdout MAPE tests baseline seasonality and off-peak forecasting, not
  attribution during Q4.

## 8. Attribution validation (synthetic data with known truth)

Revenue was generated from the real spend series and real controls with known
adstock, saturation and beta values (`src/mmm/synthetic.py`, seed 42). The model
must recover the true ROAS. Results below are from a single synthetic dataset.

**Synthetic truth frozen in commit `TODO` before any model was fit**
(`results/synthetic_truth.json`). Lift-test specs frozen in commit `TODO` before
any calibrated fit (`results/synthetic_lift_specs.csv`).

### 8.1 Data check

Spend-vs-seasonal-component correlations in the synthetic data (TV 0.34,
Facebook 0.33, search 0.46, newsletter 0.40, print 0.18, OOH 0.09) match the
real data's range (0.08 to 0.41; search is slightly above). The confounding
structure is therefore comparable. Synthetic train mean revenue (1.99M) is about
8% above the real one (1.84M); dollar levels are not comparable.

True train-window ROAS: TV 2.70, OOH 0.64, print 3.28, Facebook 4.82, search 3.05.

The prior predictive check put 10.3% of prior draws at negative revenue. The
priors are weak and the likelihood overrides this, but it is a known looseness.

### 8.2 Uncalibrated model: convergence

| fit | target_accept | seed | tune | max R-hat | min ESS bulk | divergences |
|---|---|---|---|---|---|---|
| 1 | 0.95 | 42 | 1,000 | 1.0046 | 1,203 | 34 |
| 2 | 0.99 | 42 | 1,500 | 1.0035 | 1,618 | 1 |
| 3 | 0.995 | 7 | 3,000 | 1.0029 | 1,535 | 0 |

- R-hat and ESS targets are met in all three. Zero divergences was reached only
  in fit 3.
- Divergence counts are not stable across reruns of identical settings (an
  earlier session gave 34, 3 and 1). They are quoted as ranges, not fixed values.
- In the first run, divergences clustered in the newsletter parameters
  (`beta[newsletter]` about 1.8 SD above its mean in divergent draws). Newsletter
  has no ROAS claim and is not in the optimizer.
- Seed 7 was tried after seeing divergences at seed 42; it is a robustness
  check, not a seed selected to hit the gate.
- Sampling is reproducible to within Monte Carlo error, not bit-for-bit.

### 8.3 Uncalibrated model: recovery of true ROAS

| channel | true | post. mean | 90% HDI | width | covered |
|---|---|---|---|---|---|
| TV | 2.70 | 4.29 | 1.48 to 6.84 | 5.35 | yes |
| OOH | 0.64 | 0.79 | 0.20 to 1.40 | 1.19 | yes |
| print | 3.28 | 3.51 | 0.00 to 8.05 | 8.05 | yes |
| Facebook | 4.82 | 8.17 | 0.01 to 17.18 | 17.17 | yes |
| search | 3.05 | 4.54 | 0.00 to 9.30 | 9.29 | yes |

- Coverage is 5 of 5, but this is weak evidence: five trials from one dataset,
  and print, Facebook and search intervals reach zero, so covering the truth is
  nearly automatic. Width matters as much as coverage.
- Only OOH is well identified from data alone.
- Posterior means are biased upward for TV (+1.6), Facebook (+3.4) and search
  (+1.5), the channels most confounded with seasonality. One dataset cannot
  separate this bias from noise, though it appeared under every seed and sampler
  setting tried.
- Posterior means varied by up to about 0.15 across reruns of the same seed.
- The NumPy response function was checked against the PyMC model: train RMSE of
  the posterior-mean fit was 0.066 (scaled) against a true sigma of 0.08.
- Ridge on the same data (point estimates, no intervals): TV 4.01, OOH 0.61,
  print 8.78, Facebook 4.72, search 0.00. It is closer on OOH and Facebook and
  far off on print and search. The claim is that Bayes reports uncertainty, not
  that it is uniformly more accurate.

### 8.4 Calibration with simulated lift tests (OOH and Facebook)

Experiment = true 4-week window ROAS x factor, SD 20% of that value, entered as
a likelihood term on the model's window ROAS. Window = the 4 train weeks with the
highest channel spend (OOH weeks 71-75, Facebook weeks 126-130). True window ROAS
is 0.53 (OOH) and 4.48 (Facebook), slightly below the train averages.

| channel | factor | experiment | uncal. mean | cal. mean | uncal. width | cal. width | uncal. bias | cal. bias |
|---|---|---|---|---|---|---|---|---|
| OOH | 0.5 | 0.26 | 0.79 | 0.41 | 1.19 | 0.53 | +0.15 | -0.23 |
| OOH | 1.0 | 0.53 | 0.79 | 0.80 | 1.19 | 0.93 | +0.15 | +0.17 |
| OOH | 1.5 | 0.79 | 0.79 | 1.08 | 1.19 | 1.31 | +0.15 | +0.45 |
| Facebook | 0.5 | 2.24 | 8.17 | 2.89 | 17.17 | 4.22 | +3.35 | -1.93 |
| Facebook | 1.0 | 4.48 | 8.17 | 5.86 | 17.17 | 8.24 | +3.35 | +1.04 |
| Facebook | 1.5 | 6.71 | 8.17 | 8.76 | 17.17 | 11.87 | +3.35 | +3.94 |

Findings:
- **Facebook, unbiased experiment:** bias fell from +3.35 to +1.04 and the 90% HDI
  width from 17.2 to 8.2. The posterior stays above both the truth and the
  experiment, so the data still pull it upward.
- **Misleading experiments:** the posterior follows the experiment in both
  directions. Calibration is only as good as the experiment.
- **OOH:** the mean did not change at factor 1.0 (+0.15 to +0.17, within Monte
  Carlo noise); width fell from 1.19 to 0.93. At factor 1.5 the width grew to
  1.31 because the experiment conflicts with the data. No improvement in the OOH
  mean is claimed.
- **Other channels:** calibrating one channel left the others essentially
  unchanged (means moved by at most 0.15, widths by under 0.5). No spillover
  benefit is claimed.
- Coverage stayed 5 of 5 for the calibrated channel in all six runs, but the
  intervals are wide, so this is weak evidence.

Calibration run convergence (target_accept 0.99, tune 1,500, seed 42): max R-hat
1.005, min ESS 1,227, divergences 1, 3, 8, 2, 0, 2, 2 across the seven fits
(uncalibrated, then six calibrated). The zero-divergence gate was not met for
these runs.

### 8.5 Limitations of this validation

- One synthetic dataset and one noise seed. Replication across seeds is pending.
- The simulated experiment is noise-free and unbiased at factor 1.0, the best
  case. A real lift test has its own sampling error.
- The model's window ROAS includes carryover from earlier weeks; a real test
  measures incremental revenue against a no-spend counterfactual.
- Why the window constraint reduces Facebook's bias (breaking the
  beta/saturation trade-off) is a hypothesis, not tested.
- The synthetic generator uses the same functional form as the model, so this
  tests the sampler and identification, not robustness to misspecification.

### 8.6 Replication across 10 synthetic datasets

Data seeds 101-110, same truth, frozen in commit `TODO` before fitting.
Uncalibrated, and calibrated with an unbiased, noise-free lift test (factor 1.0)
on OOH and on Facebook. `target_accept` 0.995, tune 3,000, seed 42.

| | OOH uncal. | OOH cal. | Facebook uncal. | Facebook cal. |
|---|---|---|---|---|
| mean bias | -0.03 | -0.02 | +2.48 | +0.44 |
| mean absolute bias | 0.19 | 0.15 | 3.82 | 0.58 |
| mean 90% HDI width | 0.94 | 0.78 | 13.70 | 8.13 |
| 90% HDI coverage | 9/10 | 9/10 | 9/10 | 10/10 |
| datasets with lower absolute bias | | 8/10 | | 10/10 |
| datasets with narrower HDI | | 9/10 | | 8/10 |

- Facebook: calibration reduced absolute bias in all 10 datasets and narrowed
  the interval by about 20% on average.
- OOH: little bias to remove; intervals narrowed modestly and consistently.
- Uncalibrated mean bias across datasets: search +3.10, print +3.10, Facebook
  +2.48 (SD 6.45), TV -0.61. Search and print are systematically biased upward;
  Facebook's bias is large but highly variable; TV shows no consistent bias.
  The upward TV bias in 8.3 was specific to seed 42.
- Uncalibrated TV coverage was 7/10.
- Convergence: 13 of 30 fits had divergences (116 total); max R-hat 1.020, min
  ESS 256. Dataset 104 (uncalibrated) had 64 divergences and R-hat 1.02. The
  R-hat and zero-divergence gates were not met across the replication.
  Results with flagged fits excluded: Excluding fits with R-hat > 1.01, more than 10 divergences, or ESS < 400
(rule set after seeing the results; flagged: 102 Facebook-calibrated, 104
uncalibrated, 104 Facebook-calibrated), pairwise by dataset: OOH (n=9) mean
absolute bias 0.19 -> 0.15, mean width 0.90 -> 0.76; Facebook (n=8) mean
absolute bias 4.21 -> 0.63, mean width 14.0 -> 8.14. Conclusions are unchanged.
- This is the best case: an unbiased, noise-free experiment on data generated
  from the model's own functional form.

## 9. Real-data Bayesian results

### 9.1 Convergence and checks
All 9 real-data fits (uncalibrated plus 8 calibrated): max R-hat 1.007, min ESS
bulk 1,602, 0 divergences (target_accept 0.995, tune 3,000, seed 42). Prior
predictive: 10.3% of draws imply negative revenue. In-sample train MAPE 6.55%
(uncalibrated) and 6.60% (champion); in-sample 90% interval coverage 95.6% for
both. In-sample figures are not forecast quality.

### 9.2 Uncalibrated ROAS (train average; mean, 90% HDI width)
TV 7.15 (6.18), OOH 1.37 (2.80), print 9.13 (14.91), Facebook 12.67 (24.05),
search 6.19 (12.93). Ridge for reference: 8.01, 1.06, 8.65, 14.45, 3.26. There is
no ground truth on real data.

### 9.3 Facebook sensitivity
Experiment 2.20 / 7.22 / 14.45 / 21.67 gives posterior mean 2.83 / 8.97 /
16.39 / 21.53 and HDI width 4.23 / 11.97 / 19.35 / 24.99. The data do not
identify Facebook ROAS: the lift-test input determines it. Interval width
tracks the experiment SD (20% of its value), so narrower intervals at low
experiment values reflect the SD rule, not data information.

### 9.4 OOH and a flaw in the frozen rule
Experiment 0.53 / 1.06 / 1.58 gives posterior train-average ROAS 0.99 / 2.22 /
3.14 (about 2x the experiment; uncalibrated 1.37). The rule enters Ridge's
train-average ROAS as an observation of the highest-spend 4-week window's ROAS.
Under saturation the window's ROAS is lower than the average, so the model
inflates the average. This is a property of the rule, not an OOH finding.
Diagnostic on the uncalibrated fit: OOH window ROAS 0.63 (90% HDI 0.07 to 1.10)
vs train-average 1.37, ratio 0.64; the experiment (1.06) lies at the top edge
of the data-only window interval. Facebook window ROAS 10.6 (0.06 to 18.8) vs
average 12.67, ratio 0.96; the experiment (14.45) lies inside it. The window
effect therefore explains part, not all, of OOH's calibrated average being
about 2x the experiment; the rest is the curve reshaping to fit the
experiment (not yet verified). Facebook is not materially distorted by the
rule. Ridge's train ROAS lies inside every uncalibrated 90% HDI, but the
intervals are very wide.

### 9.5 Other channels
Unchanged within noise whichever channel is calibrated; intervals very wide.

### 9.6 Holdout plan (declared before scoring)
Primary: Ridge, uncalibrated Bayes, and the champion (joint OOH 1.0x +
Facebook 1.0x). Secondary: Facebook 2.2 benchmark run. All scored models are
reported, each once.
Reference benchmarks, added at scoring time with no tuning: seasonal-naive
(revenue 52 weeks earlier) and a controls-only regression (Fourier, competitor
residual, events; no media; fit on train). Metrics: MAPE, NRMSE (normalized by
mean actual), mean percent error, 90% posterior predictive interval coverage
and width. Each model is scored once; numbers are not revised after viewing.

### 9.7 Holdout results (2019-05-20 to 2019-11-11, 26 weeks; each model scored once)

| model | MAPE % | NRMSE | mean % error | 90% PI coverage | PI width (% of mean) |
|---|---|---|---|---|---|
| uncalibrated Bayes | 4.15 | 0.041 | +0.06 | 100% | 47 |
| champion (joint OOH 1.0x + Facebook 1.0x) | 4.86 | 0.044 | -1.76 | 100% | 47 |
| Facebook 2.2 benchmark run | 4.91 | 0.049 | -0.57 | 100% | 47 |
| Ridge (frozen, commit 7f48343) | 5.08 | 0.049 | n/a | n/a | n/a |
| controls only (no media) | 6.33 | 0.058 | +4.76 | n/a | n/a |
| seasonal naive (t-52) | 22.29 | 0.262 | +17.39 | n/a | n/a |

- Media terms improve the forecast by about 1.4 to 2.2 MAPE points over a
  controls-only model.
- Calibration did not improve forecast accuracy: the pre-registered champion
  (4.86%) scored slightly worse than the uncalibrated model (4.15%). On 26
  weeks this difference is not treated as established. Calibration is judged on
  attribution, not forecasting.
- The Bayesian models are comparable to or slightly better than Ridge (0.2 to
  0.9 points); on 26 points this is not treated as a decisive gap.
- Interval coverage was 100% at a width of 47% of mean revenue. The 85 to 95%
  target was missed on the high side: the intervals are conservative and too
  wide to be useful for planning. In-sample coverage was 95.6%, so the constant
  noise term appears inflated by seasonal misfit. Not changed after viewing the
  holdout.
- The largest champion error is the first holdout week (+25.6%); the rest of
  the window is within about 10%.
- The holdout excludes the holiday peak, so these metrics do not test
  attribution during Q4 confounding (Section 7).
- Spec target MAPE < 8%: met by all Bayesian models and Ridge on this window.
  Coverage target 85 to 95%: not met.
- Leakage check: Corrupting holdout revenue leaves the Bayesian fit unchanged
  (`test_fit_ignores_holdout_revenue`, passes). Holdout scores used the saved
  Part 5 posterior draws (no refit).

## 10. General limitations

- Simulated data and a simulated experiment.
- Single dataset, national level, no geo panel.
- MMM here is observational; it does not by itself establish causality.
- Optimizer uses a steady-state simplification (constant weekly spend over 13
  weeks); recommendations stay within observed spend ranges (0.7x to 1.3x) and
  should be validated with a real experiment before use.
- Newsletter is modeled but held fixed in the optimizer (owned lever, volume not
  dollars) and has no ROAS.
- The holdout is scored once per final model.
- All reported numbers come from `results/` files and are reproducible with
  `random_seed = 42`.