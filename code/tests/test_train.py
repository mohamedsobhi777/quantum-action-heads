import numpy as np
import pytest
import torch

from qah.config import EnvConfig
from qah.expert import heldout_starts, make_dataset
from qah.heads.base import SampleConfig
from qah.heads.cfm import CFMHead
from qah.rollout import head_policy, rollout, summarize
from qah.train import TrainConfig, load_state, save_checkpoint, train


def seeded_run(data, steps, seed):
    torch.manual_seed(seed)
    return train(CFMHead(10), data, TrainConfig(steps=steps, seed=seed))


def test_train_deterministic():
    data = make_dataset(EnvConfig(0.4))
    assert seeded_run(data, 50, 0) == seeded_run(data, 50, 0)


def test_different_seeds_differ():
    data = make_dataset(EnvConfig(0.4))
    assert seeded_run(data, 5, 0) != seeded_run(data, 5, 1)


def test_checkpoint_roundtrip(tmp_path):
    head = CFMHead(10)
    path = tmp_path / "head.pt"
    save_checkpoint(path, "cfm", head, {"seed": 3})
    state = load_state(path)
    assert state["head_name"] == "cfm" and state["meta"] == {"seed": 3}
    restored = CFMHead(10)
    restored.load_state_dict(state["state_dict"])
    obs = torch.zeros(4, 2)
    a = head.sample(obs, SampleConfig(2), np.random.default_rng(0))
    b = restored.sample(obs, SampleConfig(2), np.random.default_rng(0))
    assert np.array_equal(a, b)


def test_head_policy_shape():
    policy = head_policy(CFMHead(10), SampleConfig(2), np.random.default_rng(0))
    assert policy(np.zeros((3, 2)), np.arange(3)).shape == (3, 2, 2)


@pytest.mark.slow
def test_cfm_end_to_end():
    # Width 32, not the matched 10: this validates the pipeline, not the budget.
    cfg = EnvConfig(0.4)
    torch.manual_seed(0)
    head = CFMHead(32)
    train(head, make_dataset(cfg), TrainConfig(steps=3000, seed=0))
    starts = heldout_starts()
    policy = head_policy(head, SampleConfig(n_steps=8), np.random.default_rng(0))
    summary = summarize(rollout(policy, cfg, starts, 16), starts)
    print(summary)
    assert summary["success_rate"] >= 0.8
    assert 0.3 <= summary["up_rate"] <= 0.7
