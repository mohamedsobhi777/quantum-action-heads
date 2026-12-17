"""Where and why rollouts fail, per head, from the final checkpoints (c=0.25)."""
import json
import sys

import numpy as np
import torch

from qah.config import EnvConfig
from qah.env import COLLISION, SUCCESS, ReachEnv
from qah.expert import heldout_starts, make_dataset, p_up
from qah.heads import build_head
from qah.heads.base import SampleConfig
from qah.rollout import bernoulli_js
from qah.train import load_state

CLEARANCE = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25
SETTINGS = {"cfm": SampleConfig(8), "qfm": SampleConfig(8), "qfm64": SampleConfig(8, 64),
            "car": SampleConfig(), "qbm": SampleConfig()}
K = 64


def load(name, seed):
    state = load_state(f"runs/final/{name}_c{CLEARANCE}_s{seed}.pt")
    head = build_head(name)
    head.load_state_dict(state["state_dict"])
    return head.eval()


def analyse(head, scfg, rng):
    cfg = EnvConfig(CLEARANCE)
    starts = heldout_starts()
    start_idx = np.repeat(np.arange(len(starts)), K)
    env = ReachEnv(cfg, starts[start_idx])
    first_up = None
    flips = np.zeros(len(start_idx), dtype=int)
    last_sign = np.zeros(len(start_idx), dtype=int)
    while env.active.any():
        idx = np.flatnonzero(env.active)
        chunk = head.sample(torch.from_numpy(env.pos[idx]).float(), scfg, rng)
        act = np.zeros_like(env.pos)
        act[idx] = chunk[:, 0]
        if first_up is None:
            first_up = act[:, 1] > 0
        approaching = idx[env.pos[idx, 0] < -0.3]
        sign = np.sign(act[approaching, 1]).astype(int)
        flips[approaching] += (last_sign[approaching] != 0) & (sign != last_sign[approaching])
        last_sign[approaching] = sign
        env.step(act)
    col = env.status == COLLISION
    x, y = env.pos[col, 0], env.pos[col, 1]
    wall = np.abs(y) > 1
    front = ~wall & (x <= 0.0) & (np.abs(y) < cfg.obstacle_half_height)
    js = np.mean([bernoulli_js(float(first_up[start_idx == s].mean()), float(p_up(starts[s, 1])))
                  for s in range(len(starts))])
    slope = np.polyfit(starts[:, 1], [first_up[start_idx == s].mean() for s in range(len(starts))], 1)[0]
    return {"success": float((env.status == SUCCESS).mean()), "collide": float(col.mean()),
            "outer_wall": float(wall.sum() / len(col)),
            "obstacle_front": float(front.sum() / len(col)),
            "obstacle_other": float((col.sum() - wall.sum() - front.sum()) / len(col)),
            "first_action_js": float(js), "first_up_slope": float(slope),
            "flip_rate": float((flips > 0).mean())}


data = make_dataset(EnvConfig(CLEARANCE))
first = np.isclose(data.obs[:, 0], -0.8)
print("dataset up fraction", round(float((data.route[first] == 1).mean()), 3),
      "target slope 0.6, target mean", round(float(p_up(data.obs[first, 1]).mean()), 3))
for label, scfg in SETTINGS.items():
    name = label[:3]
    rows = [analyse(load(name, s), scfg, np.random.default_rng(s)) for s in range(5)]
    print(label, json.dumps({k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]}))
