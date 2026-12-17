# Results notes

Numbers below come from `results/pilot/eval.jsonl` (one seed, c=0.25, older row format) and `results/final.jsonl` (five seeds, c ∈ {0.4, 0.25, 0.15}). "Simulator seconds" are CPU simulation time on an M2 laptop, amortized over batched calls. They are not hardware latency, and single-action times are much higher.

## Timings

| Head | Training, one run | Evaluation |
|---|---|---|
| C-FM | 2 s | under 1 s per setting |
| C-AR | 4 s | under 1 s |
| Q-FM | 36 s | about 1 s per setting |
| Q-BM | 20 to 42 min (4 threads) | seconds |

Parallel Q-BM runs are slower than sequential ones here: four at once took 122 min each.

## Gate and references

The quantized expert succeeds in 100% of episodes at every clearance, so the 3-bit discretization does not limit control. Route divergence for the expert itself is 0.008 at 32 labeled rollouts per start. The floor rises as fewer rollouts are labeled, so each row reports its own `route_js_floor`.

## Matched-budget capacity

The 294-parameter C-FM is near its capacity on this task, and width is what limits it. C-FM at c=0.25, N=8:

| Hidden width | Steps | Seeds | Success |
|---|---|---|---|
| 10 (matched) | 3,000 | 5 | 0.66 |
| 10 (matched) | 12,000 | 2 | 0.62, 0.65 |
| 64 | 3,000 | 2 | 0.97, 0.92 |

Results at the matched budget therefore reflect capacity as well as sampling. C-FM's peak at N=2 is an underfit effect, not a general result: at width 64 and 12,000 steps it reverses (N=8 0.992, N=2 0.953).

## Seed variance

The pilot's seed 0 was optimistic. Q-FM at N=4 exact reached 0.82 at c=0.25, against 0.62 ± 0.15 over five seeds. Do not quote pilot numbers as results.

## Route divergence

Route divergence uses only rollouts that reach x=0, and only starts with at least 8 such rollouts. `n_starts_excluded`, `labeled_per_start` and `route_js_n_seeds` show how much data lies behind each number, and `route_js_floor` is what a perfect sampler would score at the same counts.

Every head scores about 0.10 to 0.15. That is well above both the floor (about 0.01) and the 0.025 scored by a coin flip that ignores the observation. These crossing-conditioned statistics do not by themselves establish whether the initial choice distribution was learned. The November 10 diagnostic gives initial-action JS of 0.018 for C-FM and 0.011 for exact Q-FM at c=0.25, N=8 (five seeds, 64 rollouts/start), compared with the observation-blind reference of 0.025. Direction-sign changes are a proxy, not proof of route switching. The sample-count floor addresses sampling variability, not selection caused by pre-crossing failures.

## Q-BM diagnosis

Over five seeds Q-BM reaches 0.26 ± 0.09 success at c=0.4, 0.11 ± 0.08 at c=0.25 and 0.05 ± 0.03 at c=0.15, against 0.77, 0.59 and 0.47 for C-AR. It uses one circuit execution per action. In the pilot run it placed mass on both routes at the start, but learned the position dependence of action size poorly: in the corridor its mean x action was 0.48 where the expert's is 0.98.

Tuning runs used seed 100 at c=0.25 and rollouts from training starts, so held-out starts were not used to choose settings.

| Objective | σ_act | σ_obs | Success on train starts |
|---|---|---|---|
| MMD | 0.25, 0.5, 1.0 | 0.1 | 0.053 |
| MMD | 0.1, 0.25, 0.5 | 0.1 | 0.055 |
| MMD | 0.05, 0.1, 0.25 | 0.1 | 0.008 |
| MMD | 0.1, 0.25, 0.5 | 0.25 | 0.029 |
| Exact likelihood | n/a | n/a | 0.000 |

No kernel setting helped, and exact likelihood did no better, which points to the 3-layer, 12-qubit circuit (capacity or trainability) rather than the MMD objective. This is suggestive, not proven: it rests on one seed, and training length and learning rate were not varied. The likelihood run is a diagnostic only: the proposal's Q-BM objective stays MMD, with the original kernels.

Scripts for the diagnostics are in `scripts/`. They were written as one-off checks and are not covered by tests.

## Stated limits of the setup

- Data uses one fixed seed, so error bars cover initialization and minibatches only.
- Actions are clipped per coordinate, so a diagonal step can reach 0.283 rather than the expert's 0.2. This applies to every head.
- Outcome bars use settings fixed in advance (N=8, S=1024 and exact). `summary.csv` holds every setting.
