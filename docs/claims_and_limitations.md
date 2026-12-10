# Claims and limitations (written before modeling)

## What this project is
A methods demonstration on a public *simulated* benchmark dataset (Robyn's
dt_simulated_weekly). It is not real company data.

## What the "lift test" is
A *simulated* experiment, not a real one. Its value is set by this rule:
<fill in after Ridge baseline, e.g. "X% of the Ridge Facebook ROAS">.

## Targets are hypotheses, not results
MAPE < 8%, +6-12% lift, etc. are targets. Reported numbers are whatever the code produces.

## Known limitations
- Simulated data and simulated experiment
- Single dataset, national level, no geo panel
- Observational model: MMM alone does not establish causality
- Optimizer uses a steady-state simplification
- Holdout scored once per final model