import numpy as np, torch, time
from qah.config import EnvConfig
from qah.expert import heldout_starts, make_dataset
from qah.heads.base import SampleConfig
from qah.heads.cfm import CFMHead
from qah.rollout import head_policy, rollout, summarize
from qah.train import TrainConfig, train
starts = heldout_starts()
for c in (0.4, 0.15):
    cfg = EnvConfig(c); data = make_dataset(cfg)
    print("c",c,"dataset",len(data.obs))
    for h, steps in [(10,3000),(10,12000),(32,3000),(64,12000)]:
        for seed in (0,1):
            torch.manual_seed(seed); head = CFMHead(h)
            t=time.time(); l = train(head, data, TrainConfig(steps=steps, seed=seed)); t=time.time()-t
            s = summarize(rollout(head_policy(head, SampleConfig(8), np.random.default_rng(0)), cfg, starts, 16), starts)
            print(f"h={h} steps={steps} seed={seed} loss={np.mean(l[-200:]):.3f} succ={s['success_rate']:.3f} coll={s['collision_rate']:.3f} to={s['timeout_rate']:.3f} js={s['route_js']:.3f} up={s['up_rate']:.2f} t={t:.0f}s")
