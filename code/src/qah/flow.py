from collections.abc import Callable

import torch

VelocityFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def fm_loss(velocity_fn: VelocityFn, a1: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    a0 = torch.randn(a1.shape, generator=gen, dtype=a1.dtype)
    t = torch.rand((len(a1), 1), generator=gen, dtype=a1.dtype)
    a_t = (1 - t) * a0 + t * a1
    return (velocity_fn(a_t, t) - (a1 - a0)).pow(2).mean()


def euler_sample(velocity_fn: VelocityFn, a0: torch.Tensor, n_steps: int) -> torch.Tensor:
    a = a0
    dt = 1.0 / n_steps
    for k in range(n_steps):
        t = torch.full((len(a), 1), k * dt, dtype=a.dtype)
        a = a + dt * velocity_fn(a, t)
    return a
