import math

import numpy as np
import pennylane as qml
import torch
from torch import nn

from qah.flow import euler_sample, fm_loss
from qah.heads.base import ActionHead, CostReport, SampleConfig
from qah.nets import EMB_DIM
from qah.quantum import circuit_resources, expvals_from_probs, reuploading_circuit

_INPUT_DIM = 4 + 1 + EMB_DIM


class QFMHead(ActionHead):
    def __init__(self, n_layers: int = 4, n_qubits: int = 4):
        super().__init__()
        self.n_layers = n_layers
        self.n_qubits = n_qubits
        self.enc_w = nn.Parameter(0.3 * torch.randn(n_layers, n_qubits, _INPUT_DIM))
        self.enc_b = nn.Parameter(torch.zeros(n_layers, n_qubits))
        self.rot = nn.Parameter(math.pi * (2 * torch.rand(n_layers, n_qubits, 3) - 1))
        self.readout = nn.Linear(n_qubits, 4)
        device = qml.device("default.qubit", wires=n_qubits)
        self._circuit = qml.QNode(reuploading_circuit, device, interface="torch", diff_method="backprop")

    def _angles(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.einsum("lqd,bd->lbq", self.enc_w, x) + self.enc_b[:, None, :]
        return math.pi * torch.tanh(logits)

    def _probs(self, a: torch.Tensor, t: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        angles = self._angles(torch.cat([a, t, emb], dim=-1)).to(torch.float64)
        return self._circuit(angles, self.rot.to(torch.float64)).to(a.dtype)

    def _velocity(self, emb: torch.Tensor, shots: int | None, rng: np.random.Generator | None):
        def velocity(a: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return self.readout(expvals_from_probs(self._probs(a, t, emb), shots, rng))

        return velocity

    def loss(self, obs: torch.Tensor, chunk: torch.Tensor) -> torch.Tensor:
        a1 = chunk.reshape(len(chunk), 4)
        return fm_loss(self._velocity(self.encoder(obs), None, None), a1, self.loss_gen)

    @torch.no_grad()
    def sample(self, obs: torch.Tensor, scfg: SampleConfig,
               rng: np.random.Generator) -> np.ndarray:
        a0 = torch.from_numpy(rng.standard_normal((len(obs), 4))).to(obs.dtype)
        velocity = self._velocity(self.encoder(obs), scfg.shots, rng)
        return euler_sample(velocity, a0, scfg.n_steps).reshape(len(obs), 2, 2).numpy()

    def cost(self, scfg: SampleConfig) -> CostReport:
        with torch.no_grad():
            angles = torch.zeros(self.n_layers, 1, self.n_qubits, dtype=torch.float64)
            depth, two_qubit = circuit_resources(
                self._circuit, angles, self.rot.to(torch.float64))
        executions = None if scfg.shots is None else scfg.n_steps * scfg.shots
        return CostReport(executions, scfg.n_steps, self.n_qubits, depth, two_qubit)
