import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from qah.config import EnvConfig
from qah.env import COLLISION, SUCCESS, TIMEOUT, ReachEnv, collision_contacts
from qah.expert import ExpertPolicy, p_up
from qah.heads.base import ActionHead, SampleConfig

Policy = Callable[[np.ndarray, np.ndarray], np.ndarray]
MIN_LABELED_PER_START = 8
FLOOR_DRAWS = 2000


@dataclass(frozen=True)
class RolloutResult:
    status: np.ndarray
    route: np.ndarray
    start_idx: np.ndarray
    n_policy_calls: int
    policy_seconds: float
    first_choice: np.ndarray | None = None
    trace: dict[str, np.ndarray] | None = None


def rollout(policy: Policy, cfg: EnvConfig, starts: np.ndarray,
            episodes_per_start: int, record_trace: bool = False) -> RolloutResult:
    start_idx = np.repeat(np.arange(len(starts)), episodes_per_start)
    env = ReachEnv(cfg, starts[start_idx])
    n_calls, seconds = 0, 0.0
    first_choice = np.zeros(len(start_idx), dtype=int)
    positions, statuses, routes, chunks, live_masks = [], [], [], [], []
    contact_kind = np.zeros(len(start_idx), dtype=int)
    contact_point = np.full((len(start_idx), 2), np.nan)
    if record_trace:
        positions.append(env.pos.copy())
        statuses.append(env.status.copy())
        routes.append(env.route.copy())
    while env.active.any():
        idx = np.flatnonzero(env.active)
        began = time.perf_counter()
        chunk = policy(env.pos[idx].copy(), idx)
        seconds += time.perf_counter() - began
        n_calls += len(idx)
        action = np.zeros_like(env.pos)
        action[idx] = chunk[:, 0]
        first = env.t[idx] == 0
        first_choice[idx[first]] = np.sign(chunk[first, 0, 1]).astype(int)
        if record_trace:
            attempted = env.pos[idx] + np.clip(chunk[:, 0], -1, 1) * cfg.step
            kind, point = collision_contacts(env.pos[idx], attempted, cfg)
            contact_kind[idx] = kind
            contact_point[idx] = point
            full_chunk = np.full((len(start_idx), 2, 2), np.nan)
            full_chunk[idx] = chunk
            chunks.append(full_chunk)
            live_masks.append(env.active.copy())
        env.step(action)
        if record_trace:
            positions.append(env.pos.copy())
            statuses.append(env.status.copy())
            routes.append(env.route.copy())
    trace = None if not record_trace else {
        "positions": np.asarray(positions), "status": np.asarray(statuses),
        "route": np.asarray(routes), "proposed_chunks": np.asarray(chunks),
        "active": np.asarray(live_masks),
        "collision_kind": contact_kind, "collision_contact": contact_point,
    }
    return RolloutResult(env.status, env.route, start_idx, n_calls, seconds, first_choice, trace)


def save_trace(path: str | Path, result: RolloutResult) -> None:
    """Save full rollouts. Terminal positions are attempted endpoints, not contact points."""
    if result.trace is None:
        raise ValueError("rollout was not recorded")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **result.trace, start_idx=result.start_idx,
                        first_choice=result.first_choice, final_status=result.status,
                        crossing_route=result.route)



def bernoulli_js(p: float, q: float) -> float:
    def h(x: float) -> float:
        return 0.0 if x <= 0.0 or x >= 1.0 else -x * np.log2(x) - (1 - x) * np.log2(1 - x)

    return max(0.0, float(h((p + q) / 2) - (h(p) + h(q)) / 2))


def expected_route_js(n: int, target: float, rng: np.random.Generator) -> float:
    """Mean divergence a perfect route sampler would score from n labeled rollouts."""
    per_count = np.array([bernoulli_js(k / n, target) for k in range(n + 1)])
    return float(per_count[rng.binomial(n, target, FLOOR_DRAWS)].mean())


def summarize(result: RolloutResult, starts: np.ndarray) -> dict:
    targets = p_up(starts[:, 1])
    rng = np.random.default_rng(0)
    divergences, floors, counts = [], [], []
    for s, target in enumerate(targets):
        labeled = result.route[(result.start_idx == s) & (result.route != 0)]
        counts.append(len(labeled))
        if len(labeled) >= MIN_LABELED_PER_START:
            divergences.append(bernoulli_js(float((labeled == 1).mean()), float(target)))
            floors.append(expected_route_js(len(labeled), float(target), rng))
    all_labeled = result.route[result.route != 0]
    metrics = {
        "success_rate": float((result.status == SUCCESS).mean()),
        "collision_rate": float((result.status == COLLISION).mean()),
        "timeout_rate": float((result.status == TIMEOUT).mean()),
        "route_js": float(np.mean(divergences)) if divergences else float("nan"),
        "route_js_floor": float(np.mean(floors)) if floors else float("nan"),
        "route_js_blind": float(np.mean([bernoulli_js(0.5, float(t)) for t in targets])),
        "labeled_per_start": float(np.mean(counts)),
        "n_starts_unlabeled": counts.count(0),
        "n_starts_excluded": len(targets) - len(divergences),
        "up_rate": float((all_labeled == 1).mean()) if len(all_labeled) else float("nan"),
        "seconds_per_action": result.policy_seconds / max(result.n_policy_calls, 1),
    }
    metrics["per_start"] = [
        {"start": starts[s].tolist(), "episodes": int((result.start_idx == s).sum()),
         "success": int(((result.start_idx == s) & (result.status == SUCCESS)).sum()),
         "collision": int(((result.start_idx == s) & (result.status == COLLISION)).sum()),
         "timeout": int(((result.start_idx == s) & (result.status == TIMEOUT)).sum()),
         "crossing_counts": [int(((result.start_idx == s) & (result.route == r)).sum())
                             for r in (-1, 0, 1)],
         "initial_counts": None if result.first_choice is None else
             [int(((result.start_idx == s) & (result.first_choice == r)).sum())
              for r in (-1, 0, 1)]}
        for s in range(len(starts))]

    if result.first_choice is not None:
        choice = result.first_choice
        js = [bernoulli_js(float((choice[result.start_idx == s] == 1).mean()), float(t))
              for s, t in enumerate(targets)]
        metrics.update(first_action_js=float(np.mean(js)),
                       first_action_zero_rate=float((choice == 0).mean()),
                       no_crossing_rate=float((result.route == 0).mean()),
                       upper_crossing_rate=float((result.route == 1).mean()),
                       lower_crossing_rate=float((result.route == -1).mean()))
        for initial in (-1, 0, 1):
            for crossed in (-1, 0, 1):
                metrics[f"initial_{initial}_crossing_{crossed}_rate"] = float(
                    ((choice == initial) & (result.route == crossed)).mean())
    return metrics



def expert_policy(cfg: EnvConfig, starts: np.ndarray, episodes_per_start: int,
                  rng: np.random.Generator,
                  quantize_fn: Callable[[np.ndarray], np.ndarray] | None = None) -> Policy:
    start_idx = np.repeat(np.arange(len(starts)), episodes_per_start)
    routes = np.where(rng.random(len(start_idx)) < p_up(starts[start_idx, 1]), 1, -1)
    expert = ExpertPolicy(cfg, routes)

    def policy(obs: np.ndarray, idx: np.ndarray) -> np.ndarray:
        action = expert.act(obs, idx)
        chunk = np.stack([action, action], axis=1)
        return quantize_fn(chunk) if quantize_fn is not None else chunk

    return policy


def head_policy(head: ActionHead, scfg: SampleConfig, rng: np.random.Generator) -> Policy:
    def policy(obs: np.ndarray, idx: np.ndarray) -> np.ndarray:
        return head.sample(torch.from_numpy(obs).float(), scfg, rng)

    return policy
