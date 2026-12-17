import time, numpy as np, torch, cProfile, pstats
from qah.config import EnvConfig
from qah.expert import make_dataset, ExpertPolicy
from qah.discretize import quantize, action_table
from qah.heads import build_head
from qah.train import load_state
cfg = EnvConfig(0.25); data = make_dataset(cfg)
st = load_state('runs/pilot/qbm_c0.25_s0.pt'); head = build_head('qbm'); head.load_state_dict(st['state_dict'])
T = head.table
pts = {'start': (-0.8,0.0), 'approach_up': (-0.5,0.5), 'corridor_up': (0.0,0.875), 'exit_up': (0.5,0.5), 'near_goal':(0.75,0.1)}
with torch.no_grad():
    for name,p in pts.items():
        P = head._probs(torch.tensor([p],dtype=torch.float32))[0]
        mean = (P[:,None]*T).sum(0); std = ((P[:,None]*(T-mean)**2).sum(0)).sqrt()
        ent = -(P*(P+1e-12).log2()).sum().item()
        # nearest expert chunks in the data
        d = np.linalg.norm(data.obs-np.array(p,dtype=np.float32),axis=1); near = data.chunk[np.argsort(d)[:20]].reshape(-1,4)
        print(f"{name:12} model mean {mean.numpy().round(2)} std {std.numpy().round(2)} H={ent:.1f}bits top={P.max():.3f} | expert mean {near.mean(0).round(2)} std {near.std(0).round(2)}")
obs = torch.from_numpy(data.obs[:128]); chunk = torch.from_numpy(data.chunk[:128])
pr = cProfile.Profile(); pr.enable()
for _ in range(3):
    l = head.loss(obs, chunk); l.backward()
pr.disable()
s = pstats.Stats(pr); s.sort_stats('tottime').print_stats(6)
