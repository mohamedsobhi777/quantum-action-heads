import numpy as np
import pytest

from qah.config import CLEARANCES, EnvConfig
from qah.env import SUCCESS, ReachEnv
from qah.expert import ExpertPolicy, heldout_starts, make_dataset, p_up, train_starts


def run_expert(cfg, starts, routes):
    env = ReachEnv(cfg, starts)
    expert = ExpertPolicy(cfg, routes)
    while env.active.any():
        idx = np.flatnonzero(env.active)
        action = np.zeros_like(env.pos)
        action[idx] = expert.act(env.pos[idx], idx)
        env.step(action)
    return env


def test_p_up_values():
    assert np.allclose(p_up(np.array([-0.5, 0.0, 0.5])), [0.2, 0.5, 0.8])


def test_start_grids():
    train, held = train_starts(), heldout_starts()
    assert train.shape == (32, 2) and held.shape == (16, 2)
    assert np.all(train[:, 0] == -0.8) and np.all(held[:, 0] == -0.8)
    assert np.abs(train[:, 1, None] - held[:, 1]).min() > 1e-9


@pytest.mark.parametrize("clearance", CLEARANCES)
@pytest.mark.parametrize("route", [1, -1])
def test_expert_solves_all_clearances(clearance, route):
    starts = train_starts()
    routes = np.full(len(starts), route)
    env = run_expert(EnvConfig(clearance), starts, routes)
    assert np.all(env.status == SUCCESS)
    assert np.all(env.route == routes)


def test_routes_diverge_within_horizon():
    cfg = EnvConfig(0.25)
    start = np.array([[-0.8, 0.0]])
    up = ExpertPolicy(cfg, np.array([1])).act(start, np.array([0]))
    down = ExpertPolicy(cfg, np.array([-1])).act(start, np.array([0]))
    assert up[0, 1] > 0 > down[0, 1]
    assert min(abs(up[0, 1]), abs(down[0, 1])) >= 0.5


def test_dataset_route_frequency():
    data = make_dataset(EnvConfig(0.25), demos_per_start=200)
    starts = train_starts()
    freq = np.zeros(len(starts))
    for s in range(len(starts)):
        first_step = (data.start_idx == s) & np.isclose(data.obs[:, 0], -0.8)
        routes = data.route[first_step]
        freq[s] = (routes == 1).mean()
    assert np.abs(freq - p_up(starts[:, 1])).mean() < 0.05


def test_dataset_deterministic_and_bounded():
    a = make_dataset(EnvConfig(0.25), seed=3)
    b = make_dataset(EnvConfig(0.25), seed=3)
    assert np.array_equal(a.obs, b.obs) and np.array_equal(a.chunk, b.chunk)
    assert a.chunk.dtype == np.float32 and a.chunk.shape[1:] == (2, 2)
    assert np.abs(a.chunk).max() <= 1.0


def test_dataset_chunk_second_action_continues_route():
    data = make_dataset(EnvConfig(0.25), demos_per_start=4)
    early = data.obs[:, 0] < -0.55
    assert np.all(np.sign(data.chunk[early, 1, 1]) == data.route[early])
