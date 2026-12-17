from qah.heads.base import ActionHead
from qah.heads.car import CARHead
from qah.heads.cfm import CFMHead
from qah.heads.qbm import QBMHead
from qah.heads.qfm import QFMHead
from qah.nets import match_hidden_width

HEADS = ("cfm", "qfm", "car", "qbm")
PAIRS = {"cfm": "qfm", "car": "qbm"}
TRAIN_DEFAULTS = {"cfm": (3000, 256), "qfm": (3000, 256), "car": (2000, 256), "qbm": (2000, 128)}

_QUANTUM = {"qfm": QFMHead, "qbm": QBMHead}
_QUANTUM_KWARGS: dict[str, dict] = {"qfm": {}, "qbm": {}}
_CLASSICAL = {"cfm": (CFMHead, (13, 2, 4)), "car": (CARHead, (32, 2, 1))}
_CLASSICAL_WIDTH_OVERRIDE: dict[str, int] = {}


def _build_quantum(name: str) -> ActionHead:
    return _QUANTUM[name](**_QUANTUM_KWARGS[name])


def build_head(name: str) -> ActionHead:
    if name in _QUANTUM:
        return _build_quantum(name)
    cls, shape = _CLASSICAL[name]
    in_dim, depth, out_dim = shape
    target = _build_quantum(PAIRS[name]).head_param_count()
    return cls(_CLASSICAL_WIDTH_OVERRIDE.get(name, match_hidden_width(target, in_dim, depth, out_dim)))


def check_pair_budget(tol: float = 0.10) -> dict[str, tuple[int, int]]:
    budgets = {}
    for classical, quantum in PAIRS.items():
        c = build_head(classical).head_param_count()
        q = _build_quantum(quantum).head_param_count()
        if abs(c - q) / q > tol:
            raise ValueError(f"{classical}/{quantum} parameter budgets differ: {c} vs {q}")
        budgets[classical] = (c, q)
    return budgets
