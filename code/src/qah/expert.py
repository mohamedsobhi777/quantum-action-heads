from dataclasses import dataclass

import numpy as np

from qah.config import EnvConfig
from qah.env import ReachEnv

ENTRY_X = -0.3
EXIT_X = 0.3


def p_up(y0: np.ndarray) -> np.ndarray:
    return np.clip(0.5 + 0.6 * np.asarray(y0), 0.2, 0.8)


def _starts(y0: np.ndarray, start_x: float) -> np.ndarray:
    return np.stack([np.full_like(y0, start_x), y0], axis=1)


def train_starts(start_x: float = -0.8) -> np.ndarray:
    return _starts(np.linspace(-0.5, 0.5, 32), start_x)


def heldout_starts(start_x: float = -0.8) -> np.ndarray:
    grid = np.linspace(-0.5, 0.5, 32)
    return _starts(((grid[:-1] + grid[1:]) / 2)[::2], start_x)


class ExpertPolicy:
    def __init__(self, cfg: EnvConfig, routes: np.ndarray, noise_std: float = 0.0,
                 rng: np.random.Generator | None = None):
        self.cfg = cfg
        self.noise_std = noise_std
        self.rng = rng if rng is not None else np.random.default_rng(0)
        y = np.asarray(routes, dtype=float) * cfg.corridor_y
        n = len(y)
        self.waypoints = np.stack([
            np.stack([np.full(n, ENTRY_X), y], axis=1),
            np.stack([np.full(n, EXIT_X), y], axis=1),
            np.tile(np.asarray(cfg.goal), (n, 1)),
        ], axis=1)
        self.stage = np.zeros(n, dtype=int)

    def act(self, pos: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Move one step towards the waypoint, landing on it when it is in reach."""
        target = self.waypoints[idx, self.stage[idx]]
        offset = target - pos
        dist = np.linalg.norm(offset, axis=1)
        scale = np.minimum(1.0, self.cfg.step / np.maximum(dist, 1e-9))
        action = offset * scale[:, None] / self.cfg.step
        reached = dist <= self.cfg.step
        self.stage[idx] = np.minimum(self.stage[idx] + reached, 2)
        if self.noise_std > 0:
            action = action + self.rng.normal(0.0, self.noise_std / self.cfg.step, action.shape)
        return np.clip(action, -1.0, 1.0)


@dataclass(frozen=True)
class Dataset:
    obs: np.ndarray
    chunk: np.ndarray
    start_idx: np.ndarray
    route: np.ndarray


def make_dataset(cfg: EnvConfig, demos_per_start: int = 16, noise_std: float = 0.01,
                 seed: int = 0) -> Dataset:
    rng = np.random.default_rng(seed)
    starts = train_starts(cfg.start_x)
    start_idx = np.repeat(np.arange(len(starts)), demos_per_start)
    routes = np.where(rng.random(len(start_idx)) < p_up(starts[start_idx, 1]), 1, -1)
    env = ReachEnv(cfg, starts[start_idx])
    expert = ExpertPolicy(cfg, routes, noise_std, rng)

    traj_obs, traj_act, traj_idx = [], [], []
    while env.active.any():
        idx = np.flatnonzero(env.active)
        action = expert.act(env.pos[idx], idx)
        full = np.zeros_like(env.pos)
        full[idx] = action
        traj_obs.append(env.pos[idx].copy())
        traj_act.append(action)
        traj_idx.append(idx)
        env.step(full)

    final = expert.act(env.pos, np.arange(len(routes)))
    next_act = np.array(final)
    chunks = []
    for obs, act, idx in reversed(list(zip(traj_obs, traj_act, traj_idx))):
        chunks.append(np.stack([act, next_act[idx]], axis=1))
        next_act[idx] = act
    chunks.reverse()
    idx_all = np.concatenate(traj_idx)
    return Dataset(
        obs=np.concatenate(traj_obs).astype(np.float32),
        chunk=np.concatenate(chunks).astype(np.float32),
        start_idx=start_idx[idx_all],
        route=routes[idx_all],
    )
