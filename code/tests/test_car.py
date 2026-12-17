import numpy as np
import torch

from qah.discretize import quantize
from qah.heads.base import SampleConfig
from qah.heads.car import CARHead

CENTERS = {-0.875, -0.625, -0.375, -0.125, 0.125, 0.375, 0.625, 0.875}


def test_car_param_count():
    assert CARHead(10).head_param_count() == 451


def test_car_samples_bin_centers():
    out = CARHead(10).sample(torch.zeros(32, 2), SampleConfig(), np.random.default_rng(0))
    assert out.shape == (32, 2, 2)
    assert set(np.unique(out).tolist()) <= CENTERS


def test_car_cost():
    cost = CARHead(10).cost(SampleConfig())
    assert cost.classical_forward_passes_per_action == 12
    assert cost.circuit_executions_per_action == 0


def test_car_later_bits_do_not_see_future_bits():
    head = CARHead(10)
    obs = torch.zeros(1, 2)
    emb = head.encoder(obs)
    bits = torch.ones(1, 12)
    logits_a = head._bit_logit(emb, bits, 3)
    bits[0, 3:] = 0
    logits_b = head._bit_logit(emb, bits, 3)
    assert torch.equal(logits_a, logits_b)


def test_car_learns_bimodal():
    torch.manual_seed(0)
    mode_a = quantize(np.array([[[0.9, 0.9], [0.9, 0.9]]], dtype=np.float32))
    mode_b = quantize(np.array([[[-0.9, -0.9], [-0.9, -0.9]]], dtype=np.float32))
    chunk = torch.from_numpy(np.concatenate([mode_a, mode_b]).repeat(64, axis=0))
    obs = torch.zeros(len(chunk), 2)
    head = CARHead(10)
    opt = torch.optim.Adam(head.parameters(), lr=5e-3)
    for _ in range(500):
        loss = head.loss(obs, chunk)
        opt.zero_grad()
        loss.backward()
        opt.step()
    out = head.sample(torch.zeros(1000, 2), SampleConfig(), np.random.default_rng(0))
    is_a = (out == mode_a).all(axis=(1, 2))
    is_b = (out == mode_b).all(axis=(1, 2))
    assert 0.35 <= is_a.mean() <= 0.65
    assert (is_a | is_b).mean() >= 0.9
