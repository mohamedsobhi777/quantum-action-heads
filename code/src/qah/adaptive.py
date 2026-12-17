"""Finite-measurement Q-FM with independently indexed latent/noise streams.

Allocation sees only pilot outcomes, readout weights, and observed geometry.
Exact probabilities are confined to the simulated measurement backend. Pilots
are charged but excluded from the production estimate (avoid stopping bias).
"""
from dataclasses import dataclass

import numpy as np
import torch

from qah.config import EnvConfig
from qah.quantum import z_signs


@dataclass(frozen=True)
class Allocation:
    mode: str = "uniform"
    n_steps: int = 2
    shots: int | None = 256
    tolerance: float = .006
    pilot: int = 16
    minimum: int = 16
    maximum: int = 1024  # production cap, pilot is additional

    def __post_init__(self):
        if self.mode not in ("uniform", "adaptive", "distance"):
            raise ValueError("unknown allocation mode")
        if self.n_steps < 1 or (self.shots is not None and self.shots < 1):
            raise ValueError("invalid integration/measurement budget")
        if self.pilot < 2 or self.minimum < 1 or self.maximum < self.minimum or self.tolerance <= 0:
            raise ValueError("invalid adaptive settings")


def split_starts(split: str, start_x: float = -.8) -> np.ndarray:
    grid = np.linspace(-.5, .5, 32)
    if split == "legacy":
        y = ((grid[:-1] + grid[1:]) / 2)[::2]
    elif split == "validation":
        y = ((grid[:-1] + grid[1:]) / 2)[1::2]
    elif split == "confirmatory":
        # Quarter points never used in training or the midpoint evaluations.
        y = (grid[:-1] + .25 * np.diff(grid))[::2]
    else:
        raise ValueError("unknown split")
    return np.column_stack([np.full(len(y), start_x), y])


def geometry_tolerance(obs: np.ndarray, cfg: EnvConfig, tolerance: float) -> np.ndarray:
    outside = np.maximum(np.abs(obs) - [cfg.obstacle_half_width, cfg.obstacle_half_height], 0)
    distance = np.minimum(np.linalg.norm(outside, axis=1), 1 - np.abs(obs).max(axis=1))
    # A bounded local heuristic, not a certificate on the eventual trajectory.
    return tolerance * np.clip(distance / .15, .25, 2.)


def pilot_variance(counts: np.ndarray, readout: np.ndarray) -> np.ndarray:
    """Unbiased covariance of joint Z shots propagated through executed readout.

    Return trace(W Cov(Z) W^T) for first-action x,y; includes correlations.
    This function has no access to exact circuit probabilities.
    """
    signs = z_signs(int(np.log2(counts.shape[1]))).numpy()
    n = counts.sum(axis=1)
    if np.any(n < 2):
        raise ValueError("at least two pilot shots required")
    values = signs @ readout[:2].T
    mean = counts @ values / n[:, None]
    second = counts @ (values * values) / n[:, None]
    return np.maximum((second - mean * mean).sum(axis=1) * n / (n - 1), 0)


def production_counts(variance: np.ndarray, obs: np.ndarray, cfg: EnvConfig,
                      allocation: Allocation) -> np.ndarray:
    tolerance = geometry_tolerance(obs, cfg, allocation.tolerance)
    desired = variance * (cfg.step / allocation.n_steps) ** 2 / tolerance ** 2
    return np.clip(np.ceil(desired), allocation.minimum, allocation.maximum).astype(int)


class PairedQFMPolicy:
    def __init__(self, head, cfg: EnvConfig, allocation: Allocation, seed: int,
                 n_episodes: int, salt: int = 71031):
        self.head, self.cfg, self.allocation = head, cfg, allocation
        self.seed, self.salt = seed, salt
        self.times = np.zeros(n_episodes, dtype=int)
        self.shots_by_episode = np.zeros(n_episodes, dtype=int)
        self.action_costs = []
        self.production_steps = []
        self.pilot_steps = []
        self.signs = z_signs(head.n_qubits).numpy()

    def _rng(self, episode: int, step: int, stream: int, integration: int = 0):
        return np.random.default_rng([self.seed, self.salt, int(episode), int(step), stream, integration])

    @torch.no_grad()
    def sample_fixed(self, obs: np.ndarray, latent: np.ndarray, idx: np.ndarray,
                     times: np.ndarray, replicate: int = 0) -> tuple[np.ndarray, np.ndarray]:
        alloc = self.allocation
        a = torch.as_tensor(latent, dtype=torch.float32).clone()
        emb = self.head.encoder(torch.as_tensor(obs, dtype=torch.float32))
        costs = np.zeros(len(obs), dtype=int)
        weights = self.head.readout.weight.detach().numpy()
        for k in range(alloc.n_steps):
            t = torch.full((len(a), 1), k / alloc.n_steps)
            p = self.head._probs(a, t, emb).numpy().astype(float)
            p /= p.sum(axis=1, keepdims=True)
            if alloc.mode == "uniform" and alloc.shots is None:
                estimates = p @ self.signs
            else:
                if alloc.mode == "adaptive":
                    pilot = np.array([self._rng(i, ti, 100 + replicate * 2, k).multinomial(alloc.pilot, pi)
                                      for i, ti, pi in zip(idx, times, p)])
                    variance = pilot_variance(pilot, weights)
                    counts = production_counts(variance, obs, self.cfg, alloc)
                    costs += alloc.pilot
                    self.pilot_steps.extend([alloc.pilot] * len(obs))
                elif alloc.mode == "distance":
                    # Conservative observable-free variance proxy from bounded Z.
                    # Var(w.Z) <= ||w||_1^2; same geometry/count rule as adaptive.
                    bound = (np.abs(weights[:2]).sum(axis=1) ** 2).sum()
                    counts = production_counts(np.full(len(obs), bound), obs, self.cfg, alloc)
                else:
                    counts = np.full(len(obs), alloc.shots, dtype=int)
                draws = np.array([self._rng(i, ti, 101 + replicate * 2, k).multinomial(int(n), pi)
                                  for i, ti, pi, n in zip(idx, times, p, counts)])
                estimates = (draws @ self.signs) / counts[:, None]
                costs += counts
                self.production_steps.extend(counts.tolist())
            a += self.head.readout(torch.as_tensor(estimates, dtype=a.dtype)) / alloc.n_steps
        return a.numpy().reshape(-1, 2, 2), costs

    def __call__(self, obs: np.ndarray, idx: np.ndarray) -> np.ndarray:
        times = self.times[idx]
        latent = np.array([self._rng(i, t, 0).standard_normal(4) for i, t in zip(idx, times)])
        action, costs = self.sample_fixed(obs, latent, idx, times)
        self.times[idx] += 1
        self.shots_by_episode[idx] += costs
        self.action_costs.extend(costs.tolist())
        return action

    def cost_summary(self) -> dict:
        def stats(values):
            return {"mean": float(np.mean(values)), "p95": float(np.quantile(values, .95)),
                    "max": int(np.max(values))}
        exact = self.allocation.mode == "uniform" and self.allocation.shots is None
        return {"measurement_cost_kind": "analytic-reference" if exact else "finite-shots",
                "action_shots": None if exact else stats(self.action_costs),
                "episode_shots": None if exact else stats(self.shots_by_episode),
                "total_pilot_shots": sum(self.pilot_steps),
                "total_production_shots": sum(self.production_steps),
                "n_policy_calls": len(self.action_costs)}
