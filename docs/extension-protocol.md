# Frozen extension protocol (before new evaluation)

The original `code/results/final.jsonl` remains unchanged. The extension reuses
all 15 Q-FM checkpoints (three clearances, five training seeds); it does not
retrain or select checkpoints. Training dataset seed remains zero.

## Splits and randomness

- Matched-budget analysis: original 16 held-out midpoint starts (exploratory).
- Validation: the other 15 midpoint starts, absent from training and the original evaluation.
- Confirmatory: 16 quarter-grid starts, absent from all preceding splits.
- 32 episodes per start; every condition has the same episode-indexed Gaussian
  latent at each environment time. Measurement streams are independently
  indexed by episode, environment time and integration step. Different-budget
  multinomial draws are reproducible, but are not claimed to be nested shot samples.
- Five seeds describe training variation on a fixed demonstration dataset;
  confidence intervals do not describe variation across datasets or tasks.

## Matched budgets and action error

Euler steps N=2,4,8; total shots B=128,512,2048, S=B/N, plus exact expectations
at each N. The smallest *tested* B with mean paired success within five
percentage points of the exact same-N reference is reported; failure to reach
it is explicit. This descriptive threshold is not a confidence guarantee.

At 64 fixed expert-trajectory observations, hold the latent fixed and repeat
finite measurements 16 times. Save raw chunks, clipped physical displacement
MSE to exact same-N sampling, and exact N=64 integration-reference MSE. Check
N=32 versus N=64 convergence. N=64 is a numerical reference, not the expert or
an assertion of optimal integration. These errors need not sum: nonlinear
clipping and dynamics introduce interactions. Exact policy failure is a model/
control residual, not a pure measurement effect.

## Allocation (N=2)

Uniform controls use S=64,256,1024 and exact. Adaptive uses 16 joint pilot shots
per step, the unbiased empirical joint Z covariance propagated through the
first action's two readout coordinates, and the observed distance to the box
or arena wall. The target physical standard error is tolerance times
clip(distance/0.15, 0.25, 2). Production size is ceil(variance*(0.2/N)^2/target^2),
clipped to [16,1024]. Pilots inform allocation only; an independent production
sample estimates the velocity. All pilot and production shots are charged.
This local heuristic is not a trajectory safety bound. It omits propagation of
uncertainty through subsequent nonlinear integration steps.

The distance-only control replaces empirical covariance with the bounded-Z
readout variance upper bound sum_j ||W_j||_1^2. It uses no pilots. All rules use
the same readout and geometry; allocation never receives exact probabilities.
The simulator's multinomial backend necessarily has circuit probabilities,
but these are not supplied to the allocation function.

Validation considers tolerance 0.003,0.006,0.012 for each nonuniform rule. Select
one global tolerance per rule across all clearances and seeds: lowest mean
shots/action among settings with mean success >= exact N=2 minus 0.05; if none
qualifies, highest success, breaking ties by lower cost. Freeze a file with the
validation hash before any confirmatory evaluation. No tuning on confirmatory
results. Report mean, p95 and maximum action and episode costs, initial-choice,
no-crossing and crossing statistics, and paired success differences for all
controls. Paired t intervals across five seeds are descriptive; no multiple-
comparison correction is applied. An unfavorable adaptive outcome is a result.

## Reproduction

The [reproduction guide](../code/results/extension/README.md#regenerate-traces-and-audit-the-results)
covers checkpoint restoration, evaluation, selection and auditing. Use the
locked dependencies and a fresh output directory. The simulator checks that
the source, software versions and checkpoints stay consistent across stages.
