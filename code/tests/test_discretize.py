import numpy as np
import pytest

from qah.config import CLEARANCES, EnvConfig
from qah.discretize import N_BITS, action_table, decode, encode, index_to_bits, quantize
from qah.expert import heldout_starts
from qah.rollout import expert_policy, rollout, summarize

CENTERS = np.array([-0.875, -0.625, -0.375, -0.125, 0.125, 0.375, 0.625, 0.875], dtype=np.float32)


def test_roundtrip_error_half_bin():
    x = np.random.default_rng(0).uniform(-1, 1, (1000, 2, 2)).astype(np.float32)
    assert np.abs(quantize(x) - x).max() <= 0.125 + 1e-6


def test_bin_centers_fixed_points():
    x = np.stack(np.meshgrid(CENTERS, CENTERS), axis=-1).reshape(-1, 1, 2)
    chunk = np.concatenate([x, x[::-1]], axis=1)
    assert np.array_equal(quantize(chunk), chunk)


def test_edges():
    chunk = np.array([[[-1.0, 1.0], [1.0, -1.0]]])
    assert encode(chunk).tolist() == [[0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0]]


def test_coordinate_order_is_a0x_a0y_a1x_a1y():
    bits = np.zeros((1, N_BITS), dtype=np.uint8)
    bits[0, 0:3] = 1
    bits[0, 9:12] = [1, 0, 0]
    assert decode(bits).tolist() == [[[0.875, -0.875], [-0.875, 0.125]]]


def test_index_to_bits_msb_first():
    bits = index_to_bits(np.array([0b100000000001]))
    expected = [1] + [0] * 10 + [1]
    assert bits.tolist() == [expected]


def test_action_table():
    table = action_table()
    assert table.shape == (4096, 4)
    assert table[0].tolist() == [-0.875] * 4
    assert table[4095].tolist() == [0.875] * 4


@pytest.mark.parametrize("clearance", CLEARANCES)
def test_quantized_expert_gate(clearance):
    cfg = EnvConfig(clearance)
    starts = heldout_starts()
    policy = expert_policy(cfg, starts, 32, np.random.default_rng(0), quantize_fn=quantize)
    summary = summarize(rollout(policy, cfg, starts, 32), starts)
    print(clearance, summary)
    assert summary["success_rate"] >= 0.95
