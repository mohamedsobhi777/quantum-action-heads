from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from qah.nets import ObsEncoder, count_params


@dataclass(frozen=True)
class SampleConfig:
    n_steps: int = 1
    shots: int | None = None


@dataclass(frozen=True)
class CostReport:
    circuit_executions_per_action: int | None
    classical_forward_passes_per_action: int
    n_qubits: int
    circuit_depth: int | None
    two_qubit_gates: int | None


class ActionHead(nn.Module, ABC):
    def __init__(self):
        super().__init__()
        self.encoder = ObsEncoder()
        self.loss_gen = torch.Generator().manual_seed(0)

    @abstractmethod
    def loss(self, obs: torch.Tensor, chunk: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def sample(self, obs: torch.Tensor, scfg: SampleConfig,
               rng: np.random.Generator) -> np.ndarray: ...

    @abstractmethod
    def cost(self, scfg: SampleConfig) -> CostReport: ...

    def head_param_count(self) -> int:
        return count_params(self) - count_params(self.encoder)
