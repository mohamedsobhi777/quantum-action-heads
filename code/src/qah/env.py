import numpy as np

from qah.config import EnvConfig

RUNNING, SUCCESS, COLLISION, TIMEOUT = 0, 1, 2, 3


def _segment_hits_box(p: np.ndarray, q: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Liang-Barsky intersection of segments p->q with the origin-centred box."""
    d = q - p
    t0 = np.zeros(len(p))
    t1 = np.ones(len(p))
    hit = np.ones(len(p), dtype=bool)
    for axis in range(2):
        moving = d[:, axis] != 0
        hit &= moving | (np.abs(p[:, axis]) <= half[axis])
        safe = np.where(moving, d[:, axis], 1.0)
        a = (-half[axis] - p[:, axis]) / safe
        b = (half[axis] - p[:, axis]) / safe
        t0 = np.where(moving, np.maximum(t0, np.minimum(a, b)), t0)
        t1 = np.where(moving, np.minimum(t1, np.maximum(a, b)), t1)
    return hit & (t0 <= t1)


def segment_collides(p: np.ndarray, q: np.ndarray, cfg: EnvConfig) -> np.ndarray:
    half = np.array([cfg.obstacle_half_width, cfg.obstacle_half_height])
    return _segment_hits_box(p, q, half) | (np.abs(q) > 1.0).any(axis=1)


def collision_contacts(p: np.ndarray, q: np.ndarray, cfg: EnvConfig) -> tuple[np.ndarray, np.ndarray]:
    """First contact on p->q: kind 0=none, 1=obstacle, 2=arena boundary.

    Match segment_collides: touching the obstacle collides; touching the arena
    boundary only collides when the attempted endpoint leaves it.
    """
    d = q - p
    enter, leave = np.zeros(len(p)), np.ones(len(p))
    valid = np.ones(len(p), dtype=bool)
    half = (cfg.obstacle_half_width, cfg.obstacle_half_height)
    wall = np.full(len(p), np.inf)
    for axis in range(2):
        moving = d[:, axis] != 0
        safe = np.where(moving, d[:, axis], 1.)
        a, b = (-half[axis] - p[:, axis]) / safe, (half[axis] - p[:, axis]) / safe
        enter = np.where(moving, np.maximum(enter, np.minimum(a, b)), enter)
        leave = np.where(moving, np.minimum(leave, np.maximum(a, b)), leave)
        valid &= moving | (np.abs(p[:, axis]) <= half[axis])
        crossing = (np.sign(q[:, axis]) - p[:, axis]) / safe
        wall = np.minimum(wall, np.where(np.abs(q[:, axis]) > 1, crossing, np.inf))
    obstacle = np.where(valid & (enter <= leave), enter, np.inf)
    t = np.minimum(obstacle, wall)
    kind = np.where(np.isfinite(t), np.where(obstacle <= wall, 1, 2), 0)
    point = p + np.where(np.isfinite(t), t, np.nan)[:, None] * d
    return kind, point


def _segment_reaches_goal(p: np.ndarray, q: np.ndarray, cfg: EnvConfig) -> np.ndarray:
    goal = np.asarray(cfg.goal)
    d = q - p
    length2 = np.maximum((d * d).sum(axis=1), 1e-12)
    t = np.clip(((goal - p) * d).sum(axis=1) / length2, 0.0, 1.0)
    closest = p + t[:, None] * d
    return np.linalg.norm(closest - goal, axis=1) <= cfg.goal_radius


class ReachEnv:
    def __init__(self, cfg: EnvConfig, starts: np.ndarray):
        self.cfg = cfg
        self.pos = np.array(starts, dtype=float)
        n = len(self.pos)
        self.status = np.full(n, RUNNING)
        self.route = np.zeros(n, dtype=int)
        self.t = np.zeros(n, dtype=int)

    @property
    def active(self) -> np.ndarray:
        return self.status == RUNNING

    def step(self, action_norm: np.ndarray) -> None:
        active = self.active
        p = self.pos[active]
        q = p + np.clip(action_norm[active], -1.0, 1.0) * self.cfg.step
        collided = segment_collides(p, q, self.cfg)
        reached = _segment_reaches_goal(p, q, self.cfg)

        crossed = (p[:, 0] < 0) != (q[:, 0] < 0)
        safe_dx = np.where(crossed, q[:, 0] - p[:, 0], 1.0)
        y_at_zero = p[:, 1] - p[:, 0] * (q[:, 1] - p[:, 1]) / safe_dx
        route = self.route[active]
        route = np.where(crossed & ~collided & (route == 0), np.sign(y_at_zero).astype(int), route)

        t = self.t[active] + 1
        status = np.select(
            [collided, reached, t >= self.cfg.max_steps],
            [COLLISION, SUCCESS, TIMEOUT],
            default=RUNNING,
        )
        self.pos[active] = q
        self.route[active] = route
        self.t[active] = t
        self.status[active] = status
