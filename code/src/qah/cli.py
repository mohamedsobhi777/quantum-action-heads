import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from qah.config import CLEARANCES, EnvConfig
from qah.discretize import quantize
from qah.expert import heldout_starts, make_dataset
from qah.heads import HEADS, TRAIN_DEFAULTS, build_head, check_pair_budget
from qah.heads.base import ActionHead, CostReport, SampleConfig
from qah.nets import count_params
from qah.report import write_report
from qah.provenance import file_hash, provenance
from qah.rollout import Policy, expert_policy, head_policy, rollout, summarize, save_trace
from qah.train import TrainConfig, load_state, save_checkpoint, train

EULER_STEPS = (1, 2, 4, 8)
SHOTS = (16, 64, 256, 1024, None)
EPISODES_PER_START = 32
EVAL_SALT = 12345


def ckpt_path(runs_dir: Path, head: str, clearance: float, seed: int) -> Path:
    return Path(runs_dir) / f"{head}_c{clearance}_s{seed}.pt"


def run_train(head_name: str, clearance: float, seed: int, runs_dir: Path,
              steps: int | None = None) -> Path:
    default_steps, batch_size = TRAIN_DEFAULTS[head_name]
    tcfg = TrainConfig(steps=steps or default_steps, batch_size=batch_size, seed=seed)
    torch.manual_seed(seed)
    head = build_head(head_name)
    began = time.perf_counter()
    losses = train(head, make_dataset(EnvConfig(clearance)), tcfg)
    meta = {"clearance": clearance, "seed": seed, "steps": tcfg.steps,
            "wall_seconds": time.perf_counter() - began,
            "head_params": head.head_param_count(),
            "encoder_params": count_params(head.encoder),
            "train_config": asdict(tcfg), "env_config": asdict(EnvConfig(clearance)),
            "data_seed": 0, **provenance()}
    path = ckpt_path(runs_dir, head_name, clearance, seed)
    save_checkpoint(path, head_name, head, meta)
    path.with_suffix(".json").write_text(json.dumps({**meta, "losses": losses}))
    return path


def sample_configs(head_name: str, steps=EULER_STEPS, shots=SHOTS) -> list[SampleConfig]:
    if not steps or any(n < 1 for n in steps):
        raise ValueError("integration steps must be positive")
    if not shots or any(s is not None and s < 1 for s in shots):
        raise ValueError("shots must be positive or exact")
    if head_name == "qfm":
        return [SampleConfig(n, s) for n in dict.fromkeys(steps) for s in dict.fromkeys(shots)]
    if head_name == "cfm":
        return [SampleConfig(n) for n in dict.fromkeys(steps)]
    return [SampleConfig()]


def _append(out: Path, row: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")


def _row_key(row: dict) -> tuple:
    return tuple(row[k] for k in ("head", "clearance", "seed", "n_steps", "shots", "train_steps",
                                  "episodes_per_start")) + tuple(row.get(k) for k in
                                  ("schema_version", "source_hash", "checkpoint_sha256", "split", "sampler"))


def _existing_keys(out: Path) -> set[tuple]:
    if not Path(out).exists():
        return set()
    return {_row_key(json.loads(line)) for line in open(out)}


def _evaluate(policy: Policy, clearance: float, episodes: int, trace_path: Path | None = None) -> dict:
    cfg = EnvConfig(clearance)
    starts = heldout_starts(cfg.start_x)
    result = rollout(policy, cfg, starts, episodes, record_trace=trace_path is not None)
    if trace_path is not None:
        save_trace(trace_path, result)
    return summarize(result, starts)


def _eval_rng(seed: int, scfg: SampleConfig) -> np.random.Generator:
    return np.random.default_rng([seed, scfg.n_steps, scfg.shots or 0, EVAL_SALT])


def eval_head(path: Path, out: Path, episodes: int, steps=EULER_STEPS, shots=SHOTS, traces_dir: Path | None = None) -> None:
    state = load_state(path)
    name, meta = state["head_name"], state["meta"]
    head: ActionHead = build_head(name)
    head.load_state_dict(state["state_dict"])
    head.eval()
    done = _existing_keys(out)
    identity = {**provenance(), "checkpoint_sha256": file_hash(path),
                "split": "legacy-heldout", "sampler": "uniform", "data_seed": meta.get("data_seed", 0)}
    if episodes < 1:
        raise ValueError("episodes per start must be positive")
    for scfg in sample_configs(name, steps, shots):
        row = {"head": name, "clearance": meta["clearance"], "seed": meta["seed"],
               "n_steps": scfg.n_steps, "shots": scfg.shots, "train_steps": meta["steps"],
               "episodes_per_start": episodes, "head_params": meta["head_params"],
               "encoder_params": meta["encoder_params"], **identity}
        trace_path = None
        if traces_dir is not None:
            import hashlib
            key = hashlib.sha256(json.dumps(_row_key(row)).encode()).hexdigest()[:20]
            trace_path = traces_dir / f"{name}_{key}.npz"
        if _row_key(row) in done:
            if trace_path is not None and not trace_path.exists():
                raise ValueError("existing evaluation lacks its trace; use a new output file to record it")
            continue
        policy = head_policy(head, scfg, _eval_rng(meta["seed"], scfg))
        row.update(_evaluate(policy, meta["clearance"], episodes, trace_path))
        if trace_path is not None:
            row["trace_path"] = str(trace_path)
        row.update(asdict(head.cost(scfg)))
        _append(out, row)


def eval_expert(kind: str, clearance: float, out: Path, episodes: int) -> None:
    row = {"head": kind, "clearance": clearance, "seed": 0, "n_steps": 1, "shots": None,
           "train_steps": 0, "episodes_per_start": episodes, "head_params": 0, "encoder_params": 0,
           "split": "legacy-heldout", "sampler": "expert", **provenance()}
    if _row_key(row) in _existing_keys(out):
        return
    cfg = EnvConfig(clearance)
    starts = heldout_starts(cfg.start_x)
    quantize_fn = quantize if kind == "expert-quantized" else None
    policy = expert_policy(cfg, starts, episodes, np.random.default_rng(0), quantize_fn)
    row.update(summarize(rollout(policy, cfg, starts, episodes), starts))
    row.update(asdict(CostReport(0, 0, 0, None, None)))
    _append(out, row)


def _require_training_length(path: Path, steps: int) -> None:
    found = load_state(path)["meta"]["steps"]
    if found != steps:
        raise ValueError(f"{path} was trained for {found} steps, this sweep expects {steps}")


def sweep(heads, clearances, seeds, runs_dir, out, episodes, steps=None) -> None:
    check_pair_budget()
    for clearance in clearances:
        for kind in ("expert", "expert-quantized"):
            eval_expert(kind, clearance, out, episodes)
        for head in heads:
            for seed in seeds:
                path = ckpt_path(runs_dir, head, clearance, seed)
                if path.exists():
                    _require_training_length(path, steps or TRAIN_DEFAULTS[head][0])
                else:
                    path = run_train(head, clearance, seed, runs_dir, steps)
                eval_head(path, out, episodes)


def check_quantized() -> None:
    for clearance in CLEARANCES:
        cfg = EnvConfig(clearance)
        starts = heldout_starts(cfg.start_x)
        policy = expert_policy(cfg, starts, EPISODES_PER_START, np.random.default_rng(0), quantize)
        summary = summarize(rollout(policy, cfg, starts, EPISODES_PER_START), starts)
        print(f"c={clearance}: success={summary['success_rate']:.3f}")


def _parse_shots(values: list[str]) -> tuple:
    return tuple(None if v == "exact" else int(v) for v in values)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qah")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check-quantized")

    p = sub.add_parser("train")
    p.add_argument("--head", choices=HEADS, required=True)
    p.add_argument("--clearance", type=float, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))

    p = sub.add_parser("eval")
    p.add_argument("--traces-dir", type=Path)
    p.add_argument("--ckpt", type=Path)
    p.add_argument("--policy", choices=("expert", "expert-quantized"))
    p.add_argument("--clearance", type=float)
    p.add_argument("--steps", type=int, nargs="+", default=list(EULER_STEPS))
    p.add_argument("--shots", nargs="+", default=["16", "64", "256", "1024", "exact"])
    p.add_argument("--episodes-per-start", type=int, default=EPISODES_PER_START)
    p.add_argument("--out", type=Path, default=Path("results/eval.jsonl"))

    p = sub.add_parser("sweep")
    p.add_argument("--heads", nargs="+", choices=HEADS, default=list(HEADS))
    p.add_argument("--clearances", type=float, nargs="+", default=list(CLEARANCES))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--steps", type=int)
    p.add_argument("--episodes-per-start", type=int, default=EPISODES_PER_START)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("results/eval.jsonl"))

    p = sub.add_parser("report")
    p.add_argument("eval_path", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/report"))
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.command == "check-quantized":
        check_quantized()
    elif args.command == "train":
        print(run_train(args.head, args.clearance, args.seed, args.runs_dir, args.steps))
    elif args.command == "eval":
        if args.policy:
            eval_expert(args.policy, args.clearance, args.out, args.episodes_per_start)
        else:
            eval_head(args.ckpt, args.out, args.episodes_per_start, tuple(args.steps),
                      _parse_shots(args.shots), args.traces_dir)
    elif args.command == "sweep":
        sweep(args.heads, args.clearances, args.seeds, args.runs_dir, args.out,
              args.episodes_per_start, args.steps)
    elif args.command == "report":
        write_report(args.eval_path, args.out)
