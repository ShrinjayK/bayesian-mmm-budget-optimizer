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

## 8. Attribution validation (TODO)

Synthetic-data recovery test results go here.

## 9. Bayesian results (TODO)

Convergence, holdout metrics, ROAS posteriors, sensitivity runs go here.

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