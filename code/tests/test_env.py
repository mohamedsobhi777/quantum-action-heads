import numpy as np

from qah.config import EnvConfig
from qah.env import COLLISION, RUNNING, SUCCESS, TIMEOUT, ReachEnv, segment_collides


def seg(p, q, clearance=0.4):
    return segment_collides(np.array([p], float), np.array([q], float), EnvConfig(clearance))[0]


def test_segment_through_obstacle():
    assert seg((-0.5, 0.0), (0.5, 0.0))


def test_segment_in_corridor_clear():
    assert not seg((-0.3, 0.8), (-0.1, 0.8))


def test_segment_clips_corner():
    assert seg((-0.3, 0.5), (-0.1, 0.65))


def test_leaving_arena_collides():
    assert seg((0.0, 0.95), (0.0, 1.05))


def test_reaching_goal_succeeds_and_freezes():
    env = ReachEnv(EnvConfig(0.4), np.array([[0.75, 0.0]]))
    env.step(np.array([[1.0, 0.0]]))
    assert env.status[0] == SUCCESS
    pos = env.pos.copy()
    env.step(np.array([[1.0, 0.0]]))
    assert np.array_equal(env.pos, pos)


def test_timeout():
    env = ReachEnv(EnvConfig(0.4), np.array([[-0.8, 0.0]]))
    for _ in range(24):
        env.step(np.zeros((1, 2)))
        assert env.status[0] == RUNNING
    env.step(np.zeros((1, 2)))
    assert env.status[0] == TIMEOUT


def test_route_label_up():
    env = ReachEnv(EnvConfig(0.4), np.array([[-0.1, 0.8]]))
    env.step(np.array([[1.0, 0.0]]))
    assert env.route[0] == 1


def test_route_label_zero_after_collision():
    env = ReachEnv(EnvConfig(0.4), np.array([[-0.3, 0.0]]))
    env.step(np.array([[1.0, 0.0]]))
    assert env.status[0] == COLLISION
    assert env.route[0] == 0


def test_mixed_batch_moves_only_active():
    env = ReachEnv(EnvConfig(0.4), np.array([[0.75, 0.0], [-0.8, 0.0]]))
    env.step(np.array([[1.0, 0.0], [1.0, 0.0]]))
    env.step(np.array([[1.0, 0.0], [1.0, 0.0]]))
    assert np.isclose(env.pos[0, 0], 0.95)
    assert np.isclose(env.pos[1, 0], -0.4)
    assert env.active.tolist() == [False, True]


def test_action_clipped():
    env = ReachEnv(EnvConfig(0.4), np.array([[-0.8, 0.0]]))
    env.step(np.array([[5.0, 0.0]]))
    assert np.isclose(env.pos[0, 0], -0.6)
