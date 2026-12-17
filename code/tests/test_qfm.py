import numpy as np
import torch

from qah.config import EnvConfig
from qah.expert import make_dataset
from qah.heads.base import SampleConfig
from qah.heads.qfm import QFMHead


def head():
    torch.manual_seed(0)
    return QFMHead()


def test_qfm_param_count():
    assert head().head_param_count() == 292


def test_qfm_cost():
    h = head()
    cost = h.cost(SampleConfig(n_steps=4, shots=256))
    assert cost.circuit_executions_per_action == 1024
    assert cost.two_qubit_gates == 16
    assert cost.n_qubits == 4
    assert cost.classical_forward_passes_per_action == 4
    assert cost.circuit_depth > 0
    assert h.cost(SampleConfig(n_steps=4)).circuit_executions_per_action is None


def test_qfm_sample_shape():
    out = head().sample(torch.zeros(5, 2), SampleConfig(2, 16), np.random.default_rng(0))
    assert out.shape == (5, 2, 2)


def test_qfm_velocity_is_conditioned_on_inputs():
    h = head()
    a = h.sample(torch.zeros(3, 2), SampleConfig(1), np.random.default_rng(0))
    b = h.sample(torch.ones(3, 2), SampleConfig(1), np.random.default_rng(0))
    assert not np.allclose(a, b)


def test_qfm_shots_converge_to_exact():
    h = head()
    obs = torch.zeros(64, 2)
    noisy = h.sample(obs, SampleConfig(1, 1024), np.random.default_rng(0))
    exact = h.sample(obs, SampleConfig(1, None), np.random.default_rng(0))
    assert np.abs(noisy - exact).mean() < 0.1


def test_fewer_shots_add_more_noise():
    h = head()
    obs = torch.zeros(256, 2)
    exact = h.sample(obs, SampleConfig(1, None), np.random.default_rng(0))
    few = h.sample(obs, SampleConfig(1, 16), np.random.default_rng(0))
    many = h.sample(obs, SampleConfig(1, 1024), np.random.default_rng(0))
    assert np.abs(few - exact).mean() > 2 * np.abs(many - exact).mean()


def test_qfm_loss_decreases():
    data = make_dataset(EnvConfig(0.4))
    obs = torch.from_numpy(data.obs[:128])
    chunk = torch.from_numpy(data.chunk[:128])
    h = head()
    opt = torch.optim.Adam(h.parameters(), lr=5e-3)
    losses = []
    for _ in range(200):
        loss = h.loss(obs, chunk)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.mean(losses[-20:]) < 0.7 * np.mean(losses[:5])
