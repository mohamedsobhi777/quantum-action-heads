import numpy as np
import pennylane as qml
import torch

from qah.discretize import index_to_bits
from qah.quantum import circuit_resources, expvals_from_probs, sample_indices, z_signs


def test_z_signs():
    assert z_signs(2).tolist() == [[1, 1], [1, -1], [-1, 1], [-1, -1]]


def test_probs_index_matches_wire_order():
    dev = qml.device("default.qubit", wires=12)

    @qml.qnode(dev)
    def circuit():
        qml.PauliX(0)
        qml.PauliX(11)
        return qml.probs(wires=range(12))

    probs = torch.as_tensor(circuit(), dtype=torch.float64)[None]
    bits = index_to_bits(sample_indices(probs, np.random.default_rng(0)))
    assert bits.tolist() == [[1] + [0] * 10 + [1]]


def test_expvals_exact():
    probs = torch.tensor([[0.5, 0.0, 0.0, 0.5], [0.0, 1.0, 0.0, 0.0]])
    out = expvals_from_probs(probs, None, np.random.default_rng(0))
    assert torch.allclose(out, torch.tensor([[0.0, 0.0], [1.0, -1.0]]))


def test_expvals_shots_unbiased():
    probs = torch.tensor([0.1, 0.2, 0.3, 0.4]).repeat(2000, 1)
    exact = expvals_from_probs(probs[:1], None, np.random.default_rng(0))[0]
    draws = expvals_from_probs(probs, 64, np.random.default_rng(0))
    assert torch.all((draws.mean(0) - exact).abs() < 0.02)
    expected_var = (1 - exact**2) / 64
    assert torch.all((draws.var(0) / expected_var - 1).abs() < 0.2)


def test_shot_draws_independent():
    probs = torch.tensor([[0.25, 0.25, 0.25, 0.25]])
    rng = np.random.default_rng(0)
    draws = torch.cat([expvals_from_probs(probs, 16, rng) for _ in range(20)])
    assert len(torch.unique(draws, dim=0)) > 1


def test_rows_get_independent_shots():
    probs = torch.tensor([0.25, 0.25, 0.25, 0.25]).repeat(50, 1)
    draws = expvals_from_probs(probs, 16, np.random.default_rng(0))
    assert len(torch.unique(draws, dim=0)) > 1


def test_shots_tolerate_float_rounding():
    probs = torch.full((1, 2**12), 1 / 2**12, dtype=torch.float32)
    assert sample_indices(probs, np.random.default_rng(0)).shape == (1,)
    assert expvals_from_probs(probs, 8, np.random.default_rng(0)).shape == (1, 12)


def test_circuit_resources():
    dev = qml.device("default.qubit", wires=3)

    @qml.qnode(dev)
    def circuit():
        qml.Hadamard(0)
        qml.CNOT([0, 1])
        qml.CNOT([1, 2])
        return qml.probs(wires=range(3))

    assert circuit_resources(circuit) == (3, 2)
