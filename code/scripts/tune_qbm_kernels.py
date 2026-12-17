import json, sys, time, numpy as np, torch
from qah.config import EnvConfig
from qah.expert import make_dataset, train_starts
from qah.heads.base import SampleConfig
from qah.heads.qbm import QBMHead
from qah.rollout import head_policy, rollout, summarize
from qah.train import TrainConfig, train
act = tuple(float(x) for x in sys.argv[1].split(',')); obs_sigma = float(sys.argv[2]); seed = 100
cfg = EnvConfig(0.25); starts = train_starts()
torch.manual_seed(seed); head = QBMHead(obs_sigma=obs_sigma, act_sigmas=act)
t = time.time(); losses = train(head, make_dataset(cfg), TrainConfig(steps=2000, batch_size=128, seed=seed)); t = time.time()-t
r = summarize(rollout(head_policy(head, SampleConfig(), np.random.default_rng(0)), cfg, starts, 16), starts)
print(json.dumps({"act": act, "obs": obs_sigma, "minutes": round(t/60,1), "loss_end": float(np.mean(losses[-100:])), **{k: round(r[k],3) for k in ("success_rate","collision_rate","timeout_rate","route_js","up_rate")}}), flush=True)
