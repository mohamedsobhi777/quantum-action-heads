import torch
from torch import nn

EMB_DIM = 8


class ObsEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, EMB_DIM), nn.Tanh())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def mlp(in_dim: int, hidden: int, depth: int, out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.SiLU()]
    for _ in range(depth - 1):
        layers += [nn.Linear(hidden, hidden), nn.SiLU()]
    layers.append(nn.Linear(hidden, out_dim))
    return nn.Sequential(*layers)


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def _mlp_params(in_dim: int, hidden: int, depth: int, out_dim: int) -> int:
    return (in_dim + 1) * hidden + (depth - 1) * (hidden + 1) * hidden + (hidden + 1) * out_dim


def match_hidden_width(target: int, in_dim: int, depth: int, out_dim: int) -> int:
    return min(range(1, 1024), key=lambda h: abs(_mlp_params(in_dim, h, depth, out_dim) - target))
