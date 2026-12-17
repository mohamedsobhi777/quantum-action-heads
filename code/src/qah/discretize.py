import numpy as np

BITS_PER_COORD = 3
N_COORDS = 4
N_BITS = BITS_PER_COORD * N_COORDS
_N_BINS = 2**BITS_PER_COORD
_WEIGHTS = 2 ** np.arange(BITS_PER_COORD - 1, -1, -1)


def encode(chunk: np.ndarray) -> np.ndarray:
    coords = np.asarray(chunk).reshape(-1, N_COORDS)
    bins = np.clip(np.floor((coords + 1.0) / 2.0 * _N_BINS).astype(int), 0, _N_BINS - 1)
    bits = (bins[..., None] // _WEIGHTS) % 2
    return bits.reshape(-1, N_BITS).astype(np.uint8)


def decode(bits: np.ndarray) -> np.ndarray:
    groups = np.asarray(bits).reshape(-1, N_COORDS, BITS_PER_COORD)
    bins = (groups * _WEIGHTS).sum(axis=-1)
    coords = (bins + 0.5) / _N_BINS * 2.0 - 1.0
    return coords.reshape(-1, 2, 2).astype(np.float32)


def quantize(chunk: np.ndarray) -> np.ndarray:
    return decode(encode(chunk))


def index_to_bits(idx: np.ndarray, n_bits: int = N_BITS) -> np.ndarray:
    weights = 2 ** np.arange(n_bits - 1, -1, -1)
    return ((np.asarray(idx)[:, None] // weights) % 2).astype(np.uint8)


def action_table() -> np.ndarray:
    return decode(index_to_bits(np.arange(2**N_BITS))).reshape(-1, N_COORDS)
