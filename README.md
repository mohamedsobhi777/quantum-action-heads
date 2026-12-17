# How Many Shots per Action?

A simulated agent learns two routes around an obstacle. In this replay, a quantum flow-matching policy uses **2,048 circuit measurements (shots) per action**. The policy splits that budget across two integration steps on the left and eight on the right.

![Replay of two and eight integration steps from the same 16 starts. Teal paths lead to the goal and red crosses mark collisions.](docs/media/rollouts.gif)

*Recorded simulation at the narrowest clearance. Both panels show the first rollout from each of 16 starting positions for training seed 0.*

## Results

Across five training seeds, the agent reached the goal in **45.8%** of narrow-passage episodes with two steps and **33.3%** with eight. At 128 shots per action, eight steps had a slight lead.

![Success versus shots per action for two, four and eight integration steps at three passage widths. Error bars show the sample standard deviation across five seeds.](docs/media/matched-budgets.png)

Adaptive sampling saved **1.3–2.8%** of shots on average, with no clear improvement in success.

## Run locally

With Python 3.12 and [uv](https://docs.astral.sh/uv/), check the quantized expert and regenerate the plots from the saved results.

```sh
cd code
uv run --frozen qah check-quantized
uv run --frozen python scripts/plot_extension.py
```

[Reproduce the experiments](docs/reproduction.md) · [Compare all four models](code/results/report/summary.csv) · [Explore the results](code/results/extension/README.md)
