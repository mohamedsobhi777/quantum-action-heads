from dataclasses import dataclass
from pathlib import Path

import torch

from qah.expert import Dataset
from qah.heads.base import ActionHead


@dataclass(frozen=True)
class TrainConfig:
    steps: int
    batch_size: int = 256
    lr: float = 5e-3
    seed: int = 0


def train(head: ActionHead, dataset: Dataset, tcfg: TrainConfig) -> list[float]:
    torch.manual_seed(tcfg.seed)
    head.loss_gen.manual_seed(tcfg.seed)
    batch_gen = torch.Generator().manual_seed(tcfg.seed + 1)
    obs = torch.from_numpy(dataset.obs)
    chunk = torch.from_numpy(dataset.chunk)
    optimizer = torch.optim.Adam(head.parameters(), lr=tcfg.lr)
    losses = []
    for _ in range(tcfg.steps):
        idx = torch.randint(len(obs), (tcfg.batch_size,), generator=batch_gen)
        loss = head.loss(obs[idx], chunk[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def save_checkpoint(path: str | Path, head_name: str, head: ActionHead, meta: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"head_name": head_name, "state_dict": head.state_dict(), "meta": meta}, path)


def load_state(path: str | Path) -> dict:
    return torch.load(path, weights_only=True)
