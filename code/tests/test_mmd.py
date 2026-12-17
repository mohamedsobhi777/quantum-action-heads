import torch

from qah.discretize import action_table
from qah.mmd import gaussian_kernel, joint_mmd2

SIGMAS = (0.25, 0.5, 1.0)


def setup(n=3):
    table = torch.from_numpy(action_table()).double()
    return table, gaussian_kernel(table, table, SIGMAS)


def mmd(obs, probs, data_act, table, k_tt):
    return joint_mmd2(obs, probs, data_act, table, k_tt, 0.1, SIGMAS)


def test_gaussian_kernel_values():
    k = gaussian_kernel(torch.zeros(1, 2), torch.tensor([[1.0, 0.0]]), (1.0,))
    assert torch.isclose(k[0, 0], torch.exp(torch.tensor(-0.5)))


def test_mmd_zero_at_data():
    table, k_tt = setup()
    idx = torch.tensor([0, 100, 4095, 2000])
    obs = torch.tensor([[0.0, 0.0], [0.5, 0.5], [-0.5, 0.5], [0.1, 0.0]]).double()
    probs = torch.nn.functional.one_hot(idx, 4096).double()
    assert abs(mmd(obs, probs, table[idx], table, k_tt).item()) < 1e-5


def test_mmd_positive_and_differentiable():
    table, k_tt = setup()
    obs = torch.tensor([[0.0, 0.0], [0.5, 0.5]]).double()
    probs = torch.full((2, 4096), 1 / 4096, dtype=torch.float64, requires_grad=True)
    value = mmd(obs, probs, table[[0, 4095]], table, k_tt)
    assert value.item() > 0
    value.backward()
    assert probs.grad.abs().max() > 0


def test_mmd_observation_sensitive():
    table, k_tt = setup()
    obs = torch.tensor([[-0.9, 0.0], [0.9, 0.0]]).double()
    a, b = 10, 4000
    data_act = table[[a, b]]
    matched = torch.nn.functional.one_hot(torch.tensor([a, b]), 4096).double()
    unconditional = torch.nn.functional.one_hot(torch.tensor([a, a]), 4096).double()
    assert mmd(obs, unconditional, data_act, table, k_tt) > mmd(obs, matched, data_act, table, k_tt)
