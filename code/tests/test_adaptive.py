import numpy as np
import torch

from qah.adaptive import Allocation, PairedQFMPolicy, pilot_variance, production_counts, split_starts
from qah.config import EnvConfig
from qah.env import collision_contacts, segment_collides
from qah.expert import train_starts
from qah.heads.qfm import QFMHead
from qah.rollout import rollout, summarize


def test_joint_covariance_not_independent_wire_approximation():
    # Perfectly correlated Z0,Z1. Their sum has variance 4, not 2.
    counts = np.array([[50, 0, 0, 50]])
    w = np.array([[1., 1.], [0., 0.]])
    assert np.allclose(pilot_variance(counts, w), 4 * 100 / 99)
    w[0, 1] = -1
    assert np.allclose(pilot_variance(counts, w), 0)


def test_splits_are_disjoint():
    sets = [set(train_starts()[:, 1])]
    sets += [set(split_starts(s)[:, 1]) for s in ("legacy", "validation", "confirmatory")]
    assert all(not a.intersection(b) for i, a in enumerate(sets) for b in sets[i + 1:])


def test_latent_and_measurement_draws_stable_under_batch_changes():
    torch.manual_seed(0)
    head = QFMHead()
    cfg = EnvConfig(.25)
    obs = split_starts("validation")[:3]
    for mode in ("uniform", "adaptive", "distance"):
        alloc = Allocation(mode, shots=32, maximum=64)
        full = PairedQFMPolicy(head, cfg, alloc, 4, 3)
        separate = PairedQFMPolicy(head, cfg, alloc, 4, 3)
        a = full(obs, np.arange(3))
        b = np.concatenate([separate(obs[[i]], np.array([i])) for i in range(3)])
        assert np.allclose(a, b, atol=1e-6)
        assert np.array_equal(full.shots_by_episode, separate.shots_by_episode)
        assert sum(full.action_costs) == sum(full.pilot_steps) + sum(full.production_steps)
        if mode == "adaptive":
            assert min(full.action_costs) >= 2 * (16 + 16)
            assert max(full.action_costs) <= 2 * (16 + 64)


def test_geometry_and_variance_increase_counts():
    alloc = Allocation(tolerance=.01)
    cfg = EnvConfig(.25)
    obs = np.array([[-.8, 0], [-.21, 0]])
    counts = production_counts(np.ones(2), obs, cfg, alloc)
    assert counts[1] > counts[0]
    assert np.all(production_counts(np.ones(2) * 2, obs, cfg, alloc) >= counts)


def test_contacts_match_collision_predicate_and_first_intersection():
    cfg = EnvConfig(.4)
    p = np.array([[-.3, 0.], [0, .95], [-.3, .8], [-.3, 0]])
    q = np.array([[.3, 0], [0, 1.1], [-.1, .8], [1.2, 0]])
    kinds, points = collision_contacts(p, q, cfg)
    assert np.array_equal(kinds > 0, segment_collides(p, q, cfg))
    assert kinds.tolist() == [1, 2, 0, 1]
    assert np.allclose(points[[0, 1, 3]], [[-.2, 0], [0, 1], [-.2, 0]])
    assert np.isnan(points[2]).all()


def test_per_start_counts_reconcile():
    starts = split_starts("validation")[:2]
    result = rollout(lambda obs, idx: np.zeros((len(obs), 2, 2)), EnvConfig(.25), starts, 3)
    rows = summarize(result, starts)["per_start"]
    assert sum(r["timeout"] for r in rows) == 6
    assert all(sum(r["crossing_counts"]) == r["episodes"] == 3 for r in rows)
