import numpy as np
import pytest
import torch

from qah.config import EnvConfig
from qah.expert import make_dataset
from qah.heads.base import SampleConfig
from qah.heads.qbm import QBMHead


@pytest.fixture(scope="module")
def built():
    torch.manual_seed(0)
    return QBMHead()


def test_qbm_param_count(built):
    assert built.head_param_count() == 432


def test_qbm_cost(built):
    cost = built.cost(SampleConfig())
    assert cost.circuit_executions_per_action == 1
    assert cost.classical_forward_passes_per_action == 0
    assert cost.two_qubit_gates == 36
    assert cost.n_qubits == 12


def test_qbm_zero_params_samples_all_zero_bits():
    torch.manual_seed(0)
    head = QBMHead()
    with torch.no_grad():
        for name in ("enc_w", "enc_b", "rot"):
            getattr(head, name).zero_()
    out = head.sample(torch.zeros(4, 2), SampleConfig(), np.random.default_rng(0))
    assert np.array_equal(out, np.full((4, 2, 2), -0.875, dtype=np.float32))


def test_qbm_sample_one_shot_per_observation(built):
    out = built.sample(torch.randn(16, 2), SampleConfig(), np.random.default_rng(0))
    assert out.shape == (16, 2, 2)
    assert len(np.unique(out.reshape(16, -1), axis=0)) > 1


@pytest.mark.slow
def test_qbm_loss_decreases():
    data = make_dataset(EnvConfig(0.4))
    torch.manual_seed(0)
    head = QBMHead()
    opt = torch.optim.Adam(head.parameters(), lr=5e-3)
    gen = torch.Generator().manual_seed(0)
    obs, chunk = torch.from_numpy(data.obs), torch.from_numpy(data.chunk)
    losses = []
    for _ in range(300):
        idx = torch.randint(len(obs), (64,), generator=gen)
        loss = head.loss(obs[idx], chunk[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.mean(losses[-20:]) < 0.7 * np.mean(losses[:5])
