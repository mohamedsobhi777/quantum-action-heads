import numpy as np
import torch

from qah.flow import euler_sample, fm_loss
from qah.heads.base import ActionHead, CostReport, SampleConfig
from qah.nets import EMB_DIM, mlp


class CFMHead(ActionHead):
    def __init__(self, hidden: int):
        super().__init__()
        self.velocity_net = mlp(4 + 1 + EMB_DIM, hidden, 2, 4)

    def _velocity(self, emb: torch.Tensor):
        return lambda a, t: self.velocity_net(torch.cat([a, t, emb], dim=-1))

    def loss(self, obs: torch.Tensor, chunk: torch.Tensor) -> torch.Tensor:
        a1 = chunk.reshape(len(chunk), 4)
        return fm_loss(self._velocity(self.encoder(obs)), a1, self.loss_gen)

    @torch.no_grad()
    def sample(self, obs: torch.Tensor, scfg: SampleConfig,
               rng: np.random.Generator) -> np.ndarray:
        a0 = torch.from_numpy(rng.standard_normal((len(obs), 4))).to(obs.dtype)
        a = euler_sample(self._velocity(self.encoder(obs)), a0, scfg.n_steps)
        return a.reshape(len(obs), 2, 2).numpy()

    def cost(self, scfg: SampleConfig) -> CostReport:
        return CostReport(0, scfg.n_steps, 0, None, None)
