"""Reproducible extension experiment; run from repository root with code/.venv/bin/python.

Stages: matched, validation, mechanism, select, confirmatory, summarize.
Select writes an immutable choice file; confirmatory refuses to run without it.
"""
import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from qah.adaptive import Allocation, PairedQFMPolicy, split_starts
from qah.config import EnvConfig
from qah.expert import heldout_starts
from qah.heads import build_head
from qah.provenance import file_hash, provenance
from qah.rollout import expert_policy, rollout, save_trace, summarize
from qah.train import load_state

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "code/results/extension"
RUNS = ROOT / "code/runs/final"
CLEARANCES = (.4, .25, .15)
SEEDS = tuple(range(5))
BUDGETS = (128, 512, 2048)
TOLERANCES = (.003, .006, .012)
EPISODES = 32
SALT = {"legacy": 71031, "validation": 71032, "confirmatory": 71033}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=True) + "\n")


def load_rows(stage):
    path = OUT / f"{stage}.jsonl"
    return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def model(c, seed):
    path = RUNS / f"qfm_c{c}_s{seed}.pt"
    state = load_state(path)
    head = build_head("qfm")
    head.load_state_dict(state["state_dict"])
    head.eval()
    return head, state["meta"], file_hash(path)


def manifest():
    identity = {**provenance(), "runner_sha256": file_hash(Path(__file__)),
                "episodes_per_start": EPISODES, "seeds": SEEDS, "clearances": CLEARANCES,
                "budgets": BUDGETS, "adaptive_tolerances": TOLERANCES,
                "split_starts": {s: split_starts(s).tolist() for s in SALT}, "rng_salts": SALT,
                "pilot_use": "allocation only; independent production mean; all shots charged",
                "selection": "For each adaptive/distance rule globally across clearances and seeds: minimum mean shots/action with success >= exact N2 minus .05; otherwise maximum success, tie lower cost. Freeze before confirmatory.",
                "checkpoints": {f"c{c}_s{s}": file_hash(RUNS / f"qfm_c{c}_s{s}.pt")
                                for c in CLEARANCES for s in SEEDS}}
    path = OUT / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text())
        # Git revision may change for results-only commits; scientific source may not.
        if any(old[k] != json.loads(json.dumps(identity[k])) for k in identity if k != "git_revision"):
            raise ValueError("manifest changed; use a new output directory, never silently mix protocols")
        return old
    dump(path, identity)
    return identity


def settings(stage):
    if stage == "matched":
        return [Allocation(n_steps=n, shots=b // n) for n in (2, 4, 8) for b in BUDGETS] + [
            Allocation(n_steps=n, shots=None) for n in (2, 4, 8)]
    baseline = [Allocation(shots=s) for s in (64, 256, 1024, None)]
    if stage == "validation":
        return baseline + [Allocation(mode=m, tolerance=t) for m in ("adaptive", "distance") for t in TOLERANCES]
    selected = json.loads((OUT / "frozen-selection.json").read_text())
    if selected["validation_sha256"] != file_hash(OUT / "validation.jsonl"):
        raise ValueError("validation changed after selection was frozen")
    return baseline + [Allocation(**a) for a in selected["allocations"]]


def evaluate(stage):
    man = manifest()
    split = {"matched": "legacy", "validation": "validation", "confirmatory": "confirmatory"}[stage]
    configs = settings(stage)
    done = {r["evaluation_id"] for r in load_rows(stage)}
    for c in CLEARANCES:
        cfg = EnvConfig(c)
        starts = split_starts(split)
        for seed in SEEDS:
            head, meta, checkpoint_hash = model(c, seed)
            for allocation in configs:
                key = digest([stage, c, seed, asdict(allocation), digest(man)])
                if key in done:
                    continue
                policy = PairedQFMPolicy(head, cfg, allocation, seed, len(starts) * EPISODES, SALT[split])
                result = rollout(policy, cfg, starts, EPISODES, record_trace=True)
                # Full traces for all conditions: allow independent failure audits.
                trace_path = OUT / "traces" / f"{key[:20]}.npz"
                save_trace(trace_path, result)
                row = {"evaluation_id": key, "head": "qfm", "clearance": c, "seed": seed,
                       "split": split, "allocation": asdict(allocation), "checkpoint_sha256": checkpoint_hash,
                       "train_steps": meta["steps"], "episodes_per_start": EPISODES,
                       "trace_path": str(trace_path.relative_to(ROOT)),
                       **summarize(result, starts), **policy.cost_summary()}
                # Preserve paired per-episode outcomes AND costs in a small source-data file.
                np.savez_compressed(OUT / "traces" / f"{key[:20]}-cost.npz",
                                    episode_shots=policy.shots_by_episode,
                                    action_shots=policy.action_costs, calls_per_episode=policy.times)
                with (OUT / f"{stage}.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(stage, c, seed, allocation.mode, allocation.n_steps, allocation.shots,
                      allocation.tolerance, round(row["success_rate"], 4), row["action_shots"], flush=True)


def select():
    manifest()
    rows = load_rows("validation")
    expected = len(CLEARANCES) * len(SEEDS) * len(settings("validation"))
    if len(rows) != expected or len({r["evaluation_id"] for r in rows}) != expected:
        raise ValueError(f"need {expected} unique validation rows, found {len(rows)}")
    exact = np.mean([r["success_rate"] for r in rows if r["allocation"]["mode"] == "uniform" and r["allocation"]["shots"] is None])
    choices, evidence = [], []
    for mode in ("adaptive", "distance"):
        candidates = []
        for t in TOLERANCES:
            group = [r for r in rows if r["allocation"]["mode"] == mode and r["allocation"]["tolerance"] == t]
            candidates.append({"mode": mode, "tolerance": t,
                               "success": float(np.mean([r["success_rate"] for r in group])),
                               "shots": float(np.mean([r["action_shots"]["mean"] for r in group]))})
        qualifying = [r for r in candidates if r["success"] >= exact - .05]
        chosen = min(qualifying, key=lambda r: r["shots"]) if qualifying else max(candidates, key=lambda r: (r["success"], -r["shots"]))
        choices.append(asdict(Allocation(mode=mode, tolerance=chosen["tolerance"])))
        evidence.extend(candidates)
    result = {"validation_sha256": file_hash(OUT / "validation.jsonl"), "exact_success": float(exact),
              "allocations": choices, "candidates": evidence, "manifest_sha256": file_hash(OUT / "manifest.json")}
    path = OUT / "frozen-selection.json"
    if path.exists() and json.loads(path.read_text()) != result:
        raise ValueError("cannot overwrite frozen selection")
    dump(path, result)
    print(json.dumps(result, indent=2))


def mechanism():
    man = manifest()
    out = OUT / "mechanism.jsonl"
    existing = {r["id"] for r in load_rows("mechanism")}
    for c in CLEARANCES:
        cfg = EnvConfig(c)
        starts = heldout_starts()
        expert = expert_policy(cfg, starts, 4, np.random.default_rng(911))
        trace = rollout(expert, cfg, starts, 4, record_trace=True).trace
        pool = trace["positions"][:-1][trace["active"]]
        rng = np.random.default_rng(912)
        obs = pool[rng.choice(len(pool), 64, replace=False)]
        latent = rng.standard_normal((64, 4))
        for seed in SEEDS:
            head, _, _ = model(c, seed)
            def sample(n, s, repeated=False):
                ob = np.tile(obs, (16, 1)) if repeated else obs
                la = np.tile(latent, (16, 1)) if repeated else latent
                pol = PairedQFMPolicy(head, cfg, Allocation(n_steps=n, shots=s), seed, len(ob), 8811)
                return pol.sample_fixed(ob, la, np.arange(len(ob)), np.zeros(len(ob), int))[0]
            reference = sample(64, None)
            reference32 = sample(32, None)
            for n in (2, 4, 8):
                exact = sample(n, None)
                for budget in BUDGETS:
                    key = digest([digest(man), c, seed, n, budget])
                    if key in existing:
                        continue
                    finite = sample(n, budget // n, True).reshape(16, 64, 2, 2)
                    # Physical executed displacement after action clipping; same obs/latent.
                    f = np.clip(finite[:, :, 0], -1, 1) * cfg.step
                    e = np.clip(exact[:, 0], -1, 1) * cfg.step
                    ref = np.clip(reference[:, 0], -1, 1) * cfg.step
                    ref32 = np.clip(reference32[:, 0], -1, 1) * cfg.step
                    row = {"id": key, "clearance": c, "seed": seed, "n_steps": n, "budget": budget,
                           "n_observations": 64, "measurement_repeats": 16,
                           "shot_displacement_mse": float(np.mean((f - e[None]) ** 2)),
                           "shot_displacement_bias2": float(np.mean((f.mean(axis=0) - e) ** 2)),
                           "shot_displacement_variance": float(np.var(f, axis=0, ddof=1).mean()),
                           "integration_displacement_mse": float(np.mean((e - ref) ** 2)),
                           "reference_32_64_mse": float(np.mean((ref32 - ref) ** 2)),
                           "raw_chunk_mse": float(np.mean((finite - exact[None]) ** 2))}
                    arrays = OUT / "mechanism" / f"{key[:20]}.npz"
                    arrays.parent.mkdir(exist_ok=True)
                    np.savez_compressed(arrays, obs=obs, latent=latent, exact=exact, finite=finite,
                                        reference64=reference, reference32=reference32)
                    with out.open("a") as f:
                        f.write(json.dumps(row) + "\n")
                    print("mechanism", c, seed, n, budget, row["shot_displacement_mse"], flush=True)


def summary():
    rows = load_rows("matched")
    thresholds = []
    for c in CLEARANCES:
        for n in (2, 4, 8):
            group = [r for r in rows if r["clearance"] == c and r["allocation"]["n_steps"] == n]
            exact = {r["seed"]: r["success_rate"] for r in group if r["allocation"]["shots"] is None}
            options = []
            for b in BUDGETS:
                finite = {r["seed"]: r["success_rate"] for r in group if r["allocation"]["shots"] == b // n}
                delta = [finite[s] - exact[s] for s in SEEDS]
                options.append({"budget": b, "paired_delta_mean": float(np.mean(delta)),
                                "paired_delta_sd": float(np.std(delta, ddof=1)), "paired_deltas": delta})
            eligible = [r["budget"] for r in options if r["paired_delta_mean"] >= -.05]
            thresholds.append({"clearance": c, "n_steps": n, "exact_success": float(np.mean(list(exact.values()))),
                               "threshold": min(eligible) if eligible else None, "comparisons": options})
    dump(OUT / "thresholds.json", thresholds)
    comparisons = []
    confirm = load_rows("confirmatory")
    for c in CLEARANCES:
        for mode in ("adaptive", "distance"):
            adapt = {r["seed"]: r for r in confirm if r["clearance"] == c and r["allocation"]["mode"] == mode}
            for shots in (64, 256, 1024, None):
                baseline = {r["seed"]: r for r in confirm if r["clearance"] == c and r["allocation"]["mode"] == "uniform" and r["allocation"]["shots"] == shots}
                differences = [adapt[s]["success_rate"] - baseline[s]["success_rate"] for s in SEEDS]
                mean, sd = float(np.mean(differences)), float(np.std(differences, ddof=1))
                comparisons.append({"clearance": c, "mode": mode, "baseline_shots": shots,
                                    "success_difference": mean, "seed_differences": differences,
                                    "paired_t_interval_95": [mean - 2.776 * sd / np.sqrt(5), mean + 2.776 * sd / np.sqrt(5)],
                                    "note": "five training seeds, fixed dataset; descriptive intervals, no multiplicity correction",
                                    "action_cost_ratio": None if shots is None else float(np.mean([adapt[s]["action_shots"]["mean"] / (2 * shots) for s in SEEDS]))})
    dump(OUT / "paired-comparisons.json", comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("matched", "validation", "mechanism", "select", "confirmatory", "summarize"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.out.resolve()
    torch.set_num_threads(1)
    if args.stage in ("matched", "validation", "confirmatory"):
        evaluate(args.stage)
    elif args.stage == "select":
        select()
    elif args.stage == "mechanism":
        mechanism()
    else:
        summary()
