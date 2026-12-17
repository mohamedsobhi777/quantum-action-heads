import math

import numpy as np
import pennylane as qml
import torch
from torch import nn

from qah.discretize import action_table, decode, index_to_bits, quantize
from qah.heads.base import ActionHead, CostReport, SampleConfig
from qah.mmd import gaussian_kernel, joint_mmd2
from qah.nets import EMB_DIM
from qah.quantum import circuit_resources, reuploading_circuit, sample_indices


class QBMHead(ActionHead):
    def __init__(self, n_layers: int = 3, n_qubits: int = 12, obs_sigma: float = 0.1,
                 act_sigmas: tuple[float, ...] = (0.25, 0.5, 1.0)):
        super().__init__()
        self.n_layers = n_layers
        self.n_qubits = n_qubits
        self.obs_sigma = obs_sigma
        self.act_sigmas = act_sigmas
        self.enc_w = nn.Parameter(0.3 * torch.randn(n_layers, n_qubits, EMB_DIM))
        self.enc_b = nn.Parameter(torch.zeros(n_layers, n_qubits))
        self.rot = nn.Parameter(math.pi * (2 * torch.rand(n_layers, n_qubits, 3) - 1))
        table = torch.from_numpy(action_table()).to(torch.float64)
        self.register_buffer("table", table, persistent=False)
        self.register_buffer("k_tt", gaussian_kernel(table, table, act_sigmas), persistent=False)
        device = qml.device("default.qubit", wires=n_qubits)
        self._circuit = qml.QNode(reuploading_circuit, device, interface="torch", diff_method="backprop")

    def _probs(self, obs: torch.Tensor) -> torch.Tensor:
        emb = self.encoder(obs)
        logits = torch.einsum("lqd,bd->lbq", self.enc_w, emb) + self.enc_b[:, None, :]
        angles = (math.pi * torch.tanh(logits)).to(torch.float64)
        return self._circuit(angles, self.rot.to(torch.float64))

    def loss(self, obs: torch.Tensor, chunk: torch.Tensor) -> torch.Tensor:
        actions = torch.from_numpy(quantize(chunk.numpy())).reshape(len(obs), 4)
        return joint_mmd2(obs.to(torch.float64), self._probs(obs), actions.to(torch.float64),
                          self.table, self.k_tt, self.obs_sigma, self.act_sigmas)

    @torch.no_grad()
    def sample(self, obs: torch.Tensor, scfg: SampleConfig,
               rng: np.random.Generator) -> np.ndarray:
        return decode(index_to_bits(sample_indices(self._probs(obs), rng)))

    def cost(self, scfg: SampleConfig) -> CostReport:
        with torch.no_grad():
            angles = torch.zeros(self.n_layers, 1, self.n_qubits, dtype=torch.float64)
            depth, two_qubit = circuit_resources(
                self._circuit, angles, self.rot.to(torch.float64))
        return CostReport(1, 0, self.n_qubits, depth, two_qubit)
