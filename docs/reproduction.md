# Reproduce the experiments

## Setup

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

## Reuse the checkpoints or retrain

Follow the [extension guide](../code/results/extension/README.md) to restore all 15 Q-FM checkpoints, regenerate traces and audit the results. Use a separate output directory to keep the published records intact.

To train the four heads from scratch, run the following from the repository root. The full sweep is CPU intensive, particularly the Born machine.

```sh
cd code
uv run --frozen qah sweep --runs-dir runs/retrained --out results/eval.jsonl
uv run --frozen qah report results/eval.jsonl --out results/rebuilt
```
