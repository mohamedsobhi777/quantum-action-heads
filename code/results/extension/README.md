# Measurement and control extension

This directory is separate from the original `../final.jsonl` baseline.
All results reuse the same 15 Q-FM checkpoints and fixed demonstration dataset.

| Evidence | Records | Episodes |
|---|---:|---:|
| Matched budgets / exact references | 180 | 92,160 |
| Validation | 150 | 72,000 |
| Frozen confirmatory evaluation | 90 | 46,080 |
| Fixed-input action-error experiment | 135 | 64 inputs × 16 repeats per record |

The original held-out midpoint starts are exploratory. Validation uses the
remaining midpoint starts. Confirmatory uses new quarter-grid starts. We fixed the tolerances before the confirmatory evaluation.
The public manifest omits private repository metadata. The manifest checksum in
`frozen-selection.json` reflects that omission. The validation data, selected
settings, model weights and measured results are unchanged.

The main results are:

- At 2,048 total shots in the narrow passage, N=2 achieves 45.78% success
  versus 33.32% for N=8. All five paired seed differences favor N=2; see
  `paired-integration.json`. This is not a universal ordering at lower budgets.
- The smallest tested budget within five percentage points of exact same-N
  mean success is 2,048 in eight of nine cases. Narrow-clearance N=2 does not
  reach the threshold. See `thresholds.json`; this is not a confidence bound.
- Conditional shot-induced displacement MSE and integration-reference error
  both decrease with N, even while high-budget closed-loop success worsens.
  These measure different things and do not form an additive decomposition.
- Frozen adaptive allocation saves only 1.3–2.8% mean shots/action compared
  with uniform S=1024. Success differences are small and all paired descriptive
  intervals include zero. Adaptive p95/max action costs are 2,080 rather than
  2,048 because pilots count. Distance-only saturates and duplicates uniform.
  There is no demonstrated substantial adaptive efficiency improvement.

`manifest.json` identifies source, runner, versions, checkpoints and protocol.
`integrity-audit.json` records checks of every saved rollout and shot count.
JSONL files include per-start initial/crossing/outcome counts and aggregate
metrics. `mechanism/*.npz` preserves observations, latents, all finite repeats
and exact reference chunks. The `shot_displacement_bias2` field is the squared
deviation of the finite-repeat mean, not an unbiased population-bias estimate.
For nonuniform allocations, the serialized `shots` field is unused; actual cost
comes from `action_shots`, `episode_shots`, pilot and production totals.

## Regenerate traces and audit the results

Run the [setup commands](../../../docs/reproduction.md#setup) first. Full trajectories and
per-episode costs are generated locally. From the repository root of a fresh clone,
restore the saved checkpoints:

```sh
tar -xzf code/results/extension/qfm-checkpoints.tar.gz
```

Always use a new output directory. The published records use the original run
identifiers and omit the full traces. Resuming in that directory can mix runs or
skip the generation of traces. The following commands keep new data separate.

```sh
set -e
for stage in matched validation mechanism select confirmatory summarize; do
  OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 code/.venv/bin/python \
    code/scripts/extension.py "$stage" --out code/results/extension-reproduction
done
code/.venv/bin/python code/scripts/audit_extension.py --data code/results/extension-reproduction
```

The audit checks outcomes, contacts, measurement totals, and the validation
selection. It writes `integrity-audit.json` and `paired-integration.json` in the
new output directory. See the [experimental protocol](../../../docs/extension-protocol.md)
for the data splits and comparison criteria.
