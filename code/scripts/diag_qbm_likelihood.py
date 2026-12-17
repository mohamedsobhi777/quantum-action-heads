import json, time, numpy as np, torch
from qah.config import EnvConfig
from qah.discretize import encode
from qah.expert import make_dataset, train_starts
from qah.heads.base import SampleConfig
from qah.heads.qbm import QBMHead
from qah.rollout import head_policy, rollout, summarize
from qah.train import TrainConfig, train

WEIGHTS = torch.from_numpy(2 ** np.arange(11, -1, -1))

class NLLHead(QBMHead):
    def loss(self, obs, chunk):
        idx = (torch.from_numpy(encode(chunk.numpy()).astype(np.int64)) * WEIGHTS).sum(1)
        return -(self._probs(obs).gather(1, idx[:, None]).clamp_min(1e-12)).log().mean()

seed = 100; cfg = EnvConfig(0.25); starts = train_starts()
torch.manual_seed(seed); head = NLLHead()
t = time.time(); losses = train(head, make_dataset(cfg), TrainConfig(steps=2000, batch_size=128, seed=seed)); t = time.time()-t
r = summarize(rollout(head_policy(head, SampleConfig(), np.random.default_rng(0)), cfg, starts, 16), starts)
print(json.dumps({"objective": "nll", "minutes": round(t/60,1), "loss_start": float(np.mean(losses[:20])), "loss_end": float(np.mean(losses[-100:])), **{k: round(r[k],3) for k in ("success_rate","collision_rate","timeout_rate","route_js","up_rate")}}), flush=True)
