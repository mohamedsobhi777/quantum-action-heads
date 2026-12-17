import numpy as np
import pennylane as qml
import torch


def z_signs(n_qubits: int) -> torch.Tensor:
    """Eigenvalues of Z on each wire for every basis index; wire 0 is the MSB."""
    indices = torch.arange(2**n_qubits)
    shifts = torch.arange(n_qubits - 1, -1, -1)
    return (1 - 2 * ((indices[:, None] >> shifts) & 1)).to(torch.float64)


def _normalized(probs: torch.Tensor) -> np.ndarray:
    p = probs.detach().numpy().astype(np.float64)
    return p / p.sum(axis=1, keepdims=True)


def expvals_from_probs(probs: torch.Tensor, shots: int | None,
                       rng: np.random.Generator) -> torch.Tensor:
    signs = z_signs(int(np.log2(probs.shape[1]))).to(probs.dtype)
    if shots is None:
        return probs @ signs
    counts = rng.multinomial(shots, _normalized(probs))
    return torch.from_numpy(counts).to(probs.dtype) @ signs / shots


def sample_indices(probs: torch.Tensor, rng: np.random.Generator) -> np.ndarray:
    cumulative = np.cumsum(_normalized(probs), axis=1)
    u = rng.random(len(cumulative))[:, None]
    return np.minimum((cumulative < u).sum(axis=1), probs.shape[1] - 1)


def reuploading_circuit(angles: torch.Tensor, rot: torch.Tensor):
    """Layers of bounded data encoding, trainable rotations and a CNOT ring."""
    n_layers, n_qubits = rot.shape[:2]
    for layer in range(n_layers):
        for wire in range(n_qubits):
            qml.RY(angles[layer, :, wire], wires=wire)
            qml.Rot(*rot[layer, wire], wires=wire)
        for wire in range(n_qubits):
            qml.CNOT([wire, (wire + 1) % n_qubits])
    return qml.probs(wires=range(n_qubits))


def circuit_resources(qnode, *args) -> tuple[int, int]:
    resources = qml.specs(qnode)(*args).resources
    return resources.depth, resources.gate_sizes.get(2, 0)
