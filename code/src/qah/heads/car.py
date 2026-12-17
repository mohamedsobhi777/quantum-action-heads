import numpy as np
import torch
import torch.nn.functional as F

from qah.discretize import N_BITS, decode, encode
from qah.heads.base import ActionHead, CostReport, SampleConfig
from qah.nets import EMB_DIM, mlp


class CARHead(ActionHead):
    def __init__(self, hidden: int, depth: int = 2):
        super().__init__()
        self.logit_net = mlp(EMB_DIM + 2 * N_BITS, hidden, depth, 1)

    def _bit_logit(self, emb: torch.Tensor, bits: torch.Tensor, k: int) -> torch.Tensor:
        prev = bits.clone()
        prev[:, k:] = 0
        position = F.one_hot(torch.full((len(emb),), k), N_BITS).to(emb.dtype)
        return self.logit_net(torch.cat([emb, prev, position], dim=-1)).squeeze(-1)

    def loss(self, obs: torch.Tensor, chunk: torch.Tensor) -> torch.Tensor:
        bits = torch.from_numpy(encode(chunk.numpy())).to(obs.dtype)
        emb = self.encoder(obs)
        losses = [
            F.binary_cross_entropy_with_logits(self._bit_logit(emb, bits, k), bits[:, k])
            for k in range(N_BITS)
        ]
        return torch.stack(losses).mean()

    @torch.no_grad()
    def sample(self, obs: torch.Tensor, scfg: SampleConfig,
               rng: np.random.Generator) -> np.ndarray:
        emb = self.encoder(obs)
        bits = torch.zeros(len(obs), N_BITS, dtype=obs.dtype)
        for k in range(N_BITS):
            p = torch.sigmoid(self._bit_logit(emb, bits, k)).numpy()
            bits[:, k] = torch.from_numpy(rng.random(len(obs)) < p).to(obs.dtype)
        return decode(bits.numpy().astype(np.uint8))

    def cost(self, scfg: SampleConfig) -> CostReport:
        return CostReport(0, N_BITS, 0, None, None)
