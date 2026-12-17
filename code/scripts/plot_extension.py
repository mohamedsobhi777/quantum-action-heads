"""Generate figures and CSV tables from the reported simulation results."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "code/results/extension"
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
                     "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.spines.top": False, "axes.spines.right": False})
COLORS = {2: "#007A87", 4: "#68708A", 8: "#B65132"}
CLEARANCES = (.4, .25, .15)


def rows(stage):
    return [json.loads(s) for s in (DATA / f"{stage}.jsonl").read_text().splitlines()]


def axes():
    fig, axs = plt.subplots(1, 3, figsize=(7, 2.65), sharey=True)
    fig.subplots_adjust(left=.09, right=.985, bottom=.23, top=.84, wspace=.24)
    for i, ax in enumerate(axs):
        ax.text(-.12, 1.08, chr(97+i), transform=ax.transAxes, fontweight="bold", fontsize=9)
        ax.grid(axis="y", color="#e7e7e7", linewidth=.5)
        ax.set_axisbelow(True)
    return fig, axs


def save(fig, name, source):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.svg")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    with (OUT / f"{name}-data.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(source[0]))
        writer.writeheader()
        writer.writerows(source)
    plt.close(fig)


def matched():
    data = rows("matched")
    assert len(data) == 180
    fig, axs = axes()
    source = []
    for c, ax in zip(CLEARANCES, axs):
        for n in (2, 4, 8):
            means, spreads = [], []
            for b in (128, 512, 2048):
                group = [r for r in data if r["clearance"] == c and r["allocation"]["n_steps"] == n and r["allocation"]["shots"] == b // n]
                assert len(group) == 5
                values = [r["success_rate"] for r in group]
                means.append(np.mean(values))
                spreads.append(np.std(values, ddof=1))
                source += [{"clearance": c, "N": n, "budget": b, "seed": r["seed"], "success": r["success_rate"]} for r in group]
            ax.errorbar((128, 512, 2048), means, yerr=spreads, color=COLORS[n],
                        marker={2: "o", 4: "s", 8: "^"}[n], markersize=3, capsize=2, linewidth=1, label=f"N = {n}")
        ax.set(title=f"Clearance {c}", xlabel="Shots per action", ylim=(-.03, 1.03), xscale="log")
        ax.set_xticks([128, 512, 2048], ["128", "512", "2048"])
        ax.minorticks_off()
    axs[0].set_ylabel("Success rate")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, 1.01), ncols=3, frameon=False)
    save(fig, "matched-budgets", source)


def mechanism():
    data = rows("mechanism")
    assert len(data) == 135
    fig, axs = axes()
    source = []
    for n, ax in zip((2, 4, 8), axs):
        for metric, label, color, marker in (("shot_displacement_mse", "Finite-shot error", "#007A87", "o"),
                                            ("integration_displacement_mse", "Exact N vs N=64", "#B65132", "s")):
            means, spreads = [], []
            for b in (128, 512, 2048):
                group = [r for r in data if r["n_steps"] == n and r["budget"] == b]
                assert len(group) == 15
                vals = np.array([r[metric] for r in group])
                means.append(vals.mean()); spreads.append(vals.std(ddof=1))
                source += [{"N": n, "budget": b, "metric": metric, "clearance": r["clearance"], "seed": r["seed"], "mse": r[metric]} for r in group]
            # Linear y-axis: mean ± SD can legitimately extend below zero.
            ax.errorbar((128, 512, 2048), means, yerr=spreads, label=label,
                        color=color, marker=marker, markersize=3, capsize=2, linewidth=1)
        ax.set(title=f"Integration steps N = {n}", xlabel="Shots per action", xscale="log")
        ax.set_xticks([128, 512, 2048], ["128", "512", "2048"])
        ax.minorticks_off()
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=False)
    axs[0].set_ylabel("Displacement MSE")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, 1.01), ncols=2, frameon=False)
    save(fig, "action-error", source)


def adaptive():
    data = rows("confirmatory")
    assert len(data) == 90
    fig, axs = axes()
    source = []
    for c, ax in zip(CLEARANCES, axs):
        uniform = []
        for shots in (64, 256, 1024):
            group = [r for r in data if r["clearance"] == c and r["allocation"]["mode"] == "uniform" and r["allocation"]["shots"] == shots]
            assert len(group) == 5
            uniform.append((shots * 2, np.mean([r["success_rate"] for r in group]), np.std([r["success_rate"] for r in group], ddof=1)))
        x, y, e = np.array(uniform).T
        ax.errorbar(x, y, yerr=e, color="#68708A", marker="o", markersize=3, capsize=2, linewidth=1, label="Uniform")
        exact = [r["success_rate"] for r in data if r["clearance"] == c and r["allocation"]["mode"] == "uniform" and r["allocation"]["shots"] is None]
        ax.axhline(np.mean(exact), linestyle=":", linewidth=1, color="#999999", label="Exact mean")
        for mode, label, color, marker in (("adaptive", "Adaptive", "#007A87", "D"), ("distance", "Distance only", "#B65132", "s")):
            group = [r for r in data if r["clearance"] == c and r["allocation"]["mode"] == mode]
            xx = [r["action_shots"]["mean"] for r in group]; yy = [r["success_rate"] for r in group]
            ax.errorbar(np.mean(xx), np.mean(yy), xerr=np.std(xx, ddof=1), yerr=np.std(yy, ddof=1),
                        color=color, marker=marker, markersize=4, capsize=2, linewidth=1, label=label)
        for r in data:
            if r["clearance"] == c:
                source.append({"clearance": c, "seed": r["seed"], "mode": r["allocation"]["mode"],
                               "uniform_shots": r["allocation"]["shots"], "tolerance": r["allocation"]["tolerance"],
                               "success": r["success_rate"], "action_mean": None if r["action_shots"] is None else r["action_shots"]["mean"],
                               "action_p95": None if r["action_shots"] is None else r["action_shots"]["p95"],
                               "episode_mean": None if r["episode_shots"] is None else r["episode_shots"]["mean"],
                               "episode_p95": None if r["episode_shots"] is None else r["episode_shots"]["p95"]})
        ax.set(title=f"Clearance {c}", xlabel="Mean shots per action", xscale="log", ylim=(-.03, 1.03), xlim=(100, 3000))
        ax.set_xticks([128, 512, 2048], ["128", "512", "2048"])
        ax.minorticks_off()
    axs[0].set_ylabel("Success rate")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, 1.01), ncols=4, frameon=False)
    save(fig, "adaptive-confirmatory", source)


if __name__ == "__main__":
    import sys
    for stage in sys.argv[1:] or ["matched", "mechanism", "adaptive"]:
        {"matched": matched, "mechanism": mechanism, "adaptive": adaptive}[stage]()
