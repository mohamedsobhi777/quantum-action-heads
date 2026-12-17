"""Does capacity or executing the whole chunk remove route switching? C-FM, c=0.25, N=8."""
import numpy as np
import torch

from qah.config import EnvConfig
from qah.env import SUCCESS, ReachEnv
from qah.expert import heldout_starts, make_dataset
from qah.heads.base import SampleConfig
from qah.heads.cfm import CFMHead
from qah.train import TrainConfig, train

cfg = EnvConfig(0.25)
data = make_dataset(cfg)
starts = heldout_starts()
K = 64


def run(head, execute, rng):
    start_idx = np.repeat(np.arange(len(starts)), K)
    env = ReachEnv(cfg, starts[start_idx])
    flips = np.zeros(len(start_idx), dtype=int)
    last = np.zeros(len(start_idx), dtype=int)
    while env.active.any():
        idx = np.flatnonzero(env.active)
        chunk = np.zeros((len(start_idx), 2, 2))
        chunk[idx] = head.sample(torch.from_numpy(env.pos[idx]).float(), SampleConfig(8), rng)
        for k in range(execute):
            live = np.flatnonzero(env.active)
            near = live[env.pos[live, 0] < -0.3]
            sign = np.sign(chunk[near, k, 1]).astype(int)
            flips[near] += (last[near] != 0) & (sign != last[near])
            last[near] = sign
            env.step(chunk[:, k])
    return float((env.status == SUCCESS).mean()), float((flips > 0).mean())


for width in (10, 64):
    for execute in (1, 2):
        out = []
        for seed in range(3):
            torch.manual_seed(seed)
            head = CFMHead(width)
            train(head, data, TrainConfig(steps=3000, seed=seed))
            out.append(run(head, execute, np.random.default_rng(seed)))
        s, f = np.mean(out, axis=0)
        print(f"width={width} execute={execute} success={s:.3f} switch_rate={f:.3f}")
