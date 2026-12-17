import numpy as np
import torch

from qah.config import EnvConfig
from qah.expert import make_dataset
from qah.flow import fm_loss
from qah.heads.base import SampleConfig
from qah.heads.cfm import CFMHead


def test_cfm_sample_shape_and_determinism():
    head = CFMHead(10)
    obs = torch.zeros(6, 2)
    a = head.sample(obs, SampleConfig(n_steps=2), np.random.default_rng(1))
    b = head.sample(obs, SampleConfig(n_steps=2), np.random.default_rng(1))
    assert a.shape == (6, 2, 2)
    assert np.array_equal(a, b)


def test_cfm_cost():
    cost = CFMHead(10).cost(SampleConfig(n_steps=4))
    assert cost.classical_forward_passes_per_action == 4
    assert cost.circuit_executions_per_action == 0
    assert cost.n_qubits == 0


def test_head_param_count_excludes_encoder():
    assert CFMHead(10).head_param_count() == 294


def test_fm_loss_targets_straight_path():
    a1 = torch.ones(2000, 4)
    gen = torch.Generator().manual_seed(0)
    # For a1 fixed, the optimal field given (a_t, t) is (a1 - a_t) / (1 - t).
    loss = fm_loss(lambda a, t: (a1 - a) / (1 - t), a1, gen)
    assert loss.item() < 1e-6


def test_cfm_loss_decreases():
    torch.manual_seed(0)
    data = make_dataset(EnvConfig(0.4))
    obs = torch.from_numpy(data.obs[:512])
    chunk = torch.from_numpy(data.chunk[:512])
    head = CFMHead(10)
    opt = torch.optim.Adam(head.parameters(), lr=5e-3)
    losses = []
    for _ in range(200):
        loss = head.loss(obs, chunk)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.mean(losses[-20:]) < 0.5 * np.mean(losses[:5])
