# How Many Shots per Action?

**Quantum Generative Action Heads for Multimodal Imitation Learning**

A point agent learns to reach a goal by passing above or below an obstacle. At each control step, it predicts two actions, executes the first and replans. This repository contains the simulator, evaluation code and results for comparing classical and quantum flow matching, a classical autoregressive policy and a quantum Born machine.

In the narrow passage at 2,048 shots per action, quantum flow matching reached the goal in 45.8% of episodes with two integration steps and 33.3% with eight. The eight-step sampler had lower mean action error on fixed expert observations across clearances. On new starts, adaptive allocation reduced mean shots per action by 1.3–2.8% with no clear improvement in success. All measurements were simulated.

## Explore the results

| Question | Evidence |
| --- | --- |
| How did the four heads compare? | [Baseline summary](code/results/report/summary.csv) and [diagnostic notes](code/results/NOTES.md) |
| How did the shot budget interact with integration steps? | [Paired comparisons](code/results/extension/paired-integration.json) and [thresholds](code/results/extension/thresholds.json) |
| How was the adaptive rule selected? | [Protocol](docs/extension-protocol.md) and [frozen selection](code/results/extension/frozen-selection.json) |
| What happened on new starts? | [Confirmatory results](code/results/extension/confirmatory.jsonl) and [cost and success comparisons](code/results/extension/paired-comparisons.json) |
| Which artifacts are available? | [Extension guide](code/results/extension/README.md) and [rollout audit](code/results/extension/integrity-audit.json) |

The original sweep and the matched-budget experiment use separate rollouts. Use the paired comparisons for differences between integration settings. The five seeds vary training on a fixed demonstration dataset per clearance.

## Run locally

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Start in the repository root.

```sh
cd code
uv sync --frozen
uv run --frozen pytest -q -m "not slow"
uv run --frozen qah check-quantized
uv run --frozen qah report results/final.jsonl --out results/rebuilt
cd ..
code/.venv/bin/python code/scripts/plot_extension.py
```

The baseline tables and plots go to `code/results/rebuilt/`. The extension plots and their CSV data go to `figures/`. These commands use saved results and require no training. Omit the pytest marker filter to include long-running tests.

## Reproduce the experiments

Follow the [extension guide](code/results/extension/README.md) to restore all 15 Q-FM checkpoints, regenerate traces and audit the results. Use a separate output directory to keep the published records intact.

To train the four heads from scratch, run the following from the repository root. The full sweep is CPU intensive, particularly the Born machine.

```sh
cd code
uv run --frozen qah sweep --runs-dir runs/retrained --out results/eval.jsonl
uv run --frozen qah report results/eval.jsonl --out results/rebuilt
```
