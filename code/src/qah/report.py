import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METRICS = ("success_rate", "collision_rate", "timeout_rate", "route_js", "route_js_floor",
           "route_js_blind", "labeled_per_start", "n_starts_unlabeled", "n_starts_excluded",
           "up_rate", "seconds_per_action", "first_action_js", "first_action_zero_rate",
           "no_crossing_rate", "upper_crossing_rate", "lower_crossing_rate")
PROTOCOL_KEYS = ("train_steps", "episodes_per_start", "data_seed", "split", "sampler", "protocol_id", "schema_version", "source_hash")
GROUP_KEYS = ("head", "clearance", "n_steps", "shots") + PROTOCOL_KEYS
RESOURCE_KEYS = ("head_params", "encoder_params", "n_qubits", "circuit_depth", "two_qubit_gates",
                 "circuit_executions_per_action", "classical_forward_passes_per_action")
REFERENCES = ("expert", "expert-quantized")
INK, MUTED, QUANTUM, CLASSICAL = "#1b1f2a", "#6b7280", "#7c3aed", "#0f766e"
OUTCOMES = (("success_rate", "Success", "#0f766e"), ("collision_rate", "Collision", "#c2410c"),
            ("timeout_rate", "Timeout", "#9ca3af"))
EXACT_X = 6e4
OUTCOME_STEPS = 8
OUTCOME_SHOTS = 1024
STEP_SHADES = {1: "#c4b5fd", 2: "#a78bfa", 4: "#7c3aed", 8: "#4c1d95"}


def load_rows(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def aggregate(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault(tuple(row.get(k) for k in GROUP_KEYS), []).append(row)
    out = []
    for key, members in groups.items():
        seeds = [m["seed"] for m in members]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"duplicate seed in experimental group {key}; separate evaluation replicates")
        if any(any(m[k] != members[0][k] for k in RESOURCE_KEYS) for m in members):
            raise ValueError("inconsistent model resources in experimental group")
        entry = {**dict(zip(GROUP_KEYS, key)), "n_seeds": len(set(seeds))}
        entry.update({k: members[0][k] for k in RESOURCE_KEYS})
        for metric in METRICS:
            values = [m[metric] for m in members if metric in m and not math.isnan(m[metric])]
            entry[f"{metric}_mean"] = float(np.mean(values)) if values else float("nan")
            entry[f"{metric}_std"] = _spread(values, len(members))
            if metric == "route_js":
                entry["route_js_n_seeds"] = len(values)
        out.append(entry)
    return out


def _spread(values: list[float], n_members: int) -> float:
    if len(values) > 1:
        return float(np.std(values, ddof=1))
    return 0.0 if n_members == 1 else float("nan")


def fixed_settings(aggregated: list[dict]) -> list[dict]:
    """Settings chosen in advance, so bars never select on held-out results."""
    def keep(r: dict) -> bool:
        if r["head"] == "cfm":
            return r["n_steps"] == OUTCOME_STEPS
        if r["head"] == "qfm":
            return r["n_steps"] == OUTCOME_STEPS and r["shots"] in (OUTCOME_SHOTS, None)
        return True

    return [r for r in aggregated if keep(r)]


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _shots_label(row: dict) -> str | int:
    if row["head"] == "qbm":
        return 1
    if row["head"] != "qfm":
        return "n/a"
    return "exact" if row["shots"] is None else row["shots"]


def resource_rows(aggregated: list[dict]) -> list[dict]:
    return [{
        "head": r["head"], "clearance": r["clearance"],
        "euler steps": r["n_steps"] if r["head"] in ("cfm", "qfm") else "n/a",
        "shots": _shots_label(r), "qubits": r["n_qubits"],
        "depth": r["circuit_depth"], "two-qubit gates": r["two_qubit_gates"],
        "circuit executions per action": r["circuit_executions_per_action"],
        "classical passes per action": r["classical_forward_passes_per_action"],
        "simulator seconds per action": r["seconds_per_action_mean"],
    } for r in aggregated if r["head"] not in REFERENCES]


def _select(aggregated: list[dict], head: str, clearance: float) -> list[dict]:
    return [r for r in aggregated if r["head"] == head and r["clearance"] == clearance]


def draw_vs_executions(aggregated: list[dict], metric: str, ylabel: str) -> plt.Figure:
    clearances = sorted({r["clearance"] for r in aggregated}, reverse=True)
    fig, axes = plt.subplots(1, len(clearances), figsize=(4.2 * len(clearances), 4.0),
                             sharey=True, squeeze=False)
    for ax, clearance in zip(axes[0], clearances):
        rows = _select(aggregated, "qfm", clearance)
        for n in sorted({r["n_steps"] for r in rows}):
            at_n = [r for r in rows if r["n_steps"] == n]
            finite = sorted((r for r in at_n if r["shots"] is not None), key=lambda r: r["shots"])
            ax.errorbar([n * r["shots"] for r in finite],
                        [r[f"{metric}_mean"] for r in finite],
                        yerr=[r[f"{metric}_std"] for r in finite],
                        color=STEP_SHADES.get(n, QUANTUM), marker="o", ms=3.5, lw=1.5, capsize=2,
                        label=f"Q-FM N={n}")
            for r in at_n:
                if r["shots"] is None:
                    ax.errorbar([EXACT_X], [r[f"{metric}_mean"]], yerr=[r[f"{metric}_std"]],
                                color=STEP_SHADES.get(n, QUANTUM), capsize=2, zorder=3)
                    ax.scatter([EXACT_X], [r[f"{metric}_mean"]], marker="*", s=50, zorder=3,
                               color=STEP_SHADES.get(n, QUANTUM))
        for r in _select(aggregated, "cfm", clearance):
            mean, std = r[f"{metric}_mean"], np.nan_to_num(r[f"{metric}_std"])
            ax.axhline(mean, color=CLASSICAL, lw=1, ls="--", alpha=0.35 + 0.08 * r["n_steps"])
            ax.axhspan(mean - std, mean + std, color=CLASSICAL, alpha=0.05, lw=0)
        if metric == "route_js" and rows:
            finite = [r for r in rows if r["shots"] is not None]
            ax.scatter([r["n_steps"] * r["shots"] for r in finite],
                       [r["route_js_floor_mean"] for r in finite], marker="x", s=12, lw=0.7,
                       color=MUTED, zorder=2, label="Perfect sampler, same counts")
            ax.axhline(rows[0]["route_js_blind_mean"], color=MUTED, lw=0.9, ls=":",
                       label="Coin flip, ignores observation")
        ax.axvline(EXACT_X / 2, color="#d1d5db", lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks([1e1, 1e2, 1e3, 1e4, EXACT_X], ["$10^1$", "$10^2$", "$10^3$", "$10^4$", "exact"])
        ax.minorticks_off()
        ax.set_title(f"Clearance {clearance}", color=INK, fontsize=10)
        ax.set_xlabel("Circuit executions per action (N·S)", color=MUTED, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e7eb", lw=0.6)
    axes[0][0].set_ylabel(ylabel, color=MUTED, fontsize=9)
    axes[0][0].plot([], [], color=CLASSICAL, ls="--", lw=1, label="C-FM (one line per N)")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center",
               ncols=len(clearances) + 3, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    return fig


def _plot_vs_executions(aggregated: list[dict], metric: str, ylabel: str, path: Path) -> None:
    fig = draw_vs_executions(aggregated, metric, ylabel)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _bar_key(row: dict) -> str:
    if row["head"] != "qfm":
        return row["head"]
    return "qfm-exact" if row["shots"] is None else "qfm-shots"



def _plot_outcomes(aggregated: list[dict], path: Path) -> None:
    chosen = fixed_settings(aggregated)
    clearances = sorted({r["clearance"] for r in chosen}, reverse=True)
    order = ("cfm", "qfm-shots", "qfm-exact", "car", "qbm", "expert-quantized", "expert")
    labels = {"cfm": f"C-FM\nN={OUTCOME_STEPS}",
              "qfm-shots": f"Q-FM N={OUTCOME_STEPS}\nS={OUTCOME_SHOTS}",
              "qfm-exact": f"Q-FM N={OUTCOME_STEPS}\nexact", "car": "C-AR", "qbm": "Q-BM\n1 shot",
              "expert-quantized": "Quant.\nexpert", "expert": "Expert"}
    fig, axes = plt.subplots(1, len(clearances), figsize=(5.2 * len(clearances), 3.6),
                             sharey=True, squeeze=False)
    for ax, clearance in zip(axes[0], clearances):
        rows = {_bar_key(r): r for r in chosen if r["clearance"] == clearance}
        heads = [h for h in order if h in rows]
        bottom = np.zeros(len(heads))
        for metric, label, color in OUTCOMES:
            values = np.array([rows[h][f"{metric}_mean"] for h in heads])
            ax.bar(range(len(heads)), values, bottom=bottom, color=color, width=0.68, label=label)
            bottom += values
        ax.errorbar(range(len(heads)), [rows[h]["success_rate_mean"] for h in heads],
                    yerr=[rows[h]["success_rate_std"] for h in heads], fmt="none", ecolor=INK,
                    elinewidth=0.9, capsize=2.5)
        ax.set_xticks(range(len(heads)), [labels[h] for h in heads], fontsize=7)
        ax.set_title(f"Clearance {clearance}", color=INK, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Fraction of episodes", color=MUTED, fontsize=9)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncols=3,
               frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write_report(eval_path: str | Path, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    aggregated = aggregate(load_rows(eval_path))
    for head in {r["head"] for r in aggregated}:
        protocols = {tuple(r.get(k) for k in PROTOCOL_KEYS) for r in aggregated if r["head"] == head}
        if len(protocols) > 1:
            raise ValueError("report plots require one protocol per head; filter the input first")
    _write_csv(out / "summary.csv", aggregated)
    _write_csv(out / "resources.csv", resource_rows(aggregated))
    _plot_vs_executions(aggregated, "success_rate", "Success rate",
                        out / "success_vs_executions.png")
    _plot_vs_executions(aggregated, "route_js", "Route divergence (JS, bits)",
                        out / "route_js_vs_executions.png")
    _plot_outcomes(aggregated, out / "outcomes.png")
