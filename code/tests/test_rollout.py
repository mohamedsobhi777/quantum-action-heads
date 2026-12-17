import numpy as np

from qah.config import EnvConfig
from qah.env import COLLISION
from qah.expert import heldout_starts
from qah.rollout import (
    MIN_LABELED_PER_START,
    RolloutResult,
    bernoulli_js,
    expected_route_js,
    expert_policy,
    rollout,
    summarize,
)


def test_bernoulli_js():
    assert bernoulli_js(0.5, 0.5) == 0.0
    assert np.isclose(bernoulli_js(0.0, 1.0), 1.0)
    assert np.isclose(bernoulli_js(0.2, 0.7), bernoulli_js(0.7, 0.2))


def test_policy_called_only_on_active():
    seen = []

    def right(obs, idx):
        seen.append(idx.copy())
        chunk = np.zeros((len(obs), 2, 2))
        chunk[:, :, 0] = 1.0
        return chunk

    starts = np.array([[0.75, 0.0], [0.4, 0.0], [0.2001, 0.0]])
    result = rollout(right, EnvConfig(0.4), starts, episodes_per_start=1)
    assert [len(s) for s in seen] == [3, 2, 1]
    assert result.n_policy_calls == 6


def test_expert_rollout_matches_p_up():
    cfg = EnvConfig(0.25)
    starts = heldout_starts()
    policy = expert_policy(cfg, starts, 200, np.random.default_rng(0))
    summary = summarize(rollout(policy, cfg, starts, 200), starts)
    assert summary["success_rate"] == 1.0
    assert summary["route_js"] < 0.02
    assert summary["collision_rate"] == 0.0 and summary["timeout_rate"] == 0.0


def test_unlabeled_starts_excluded():
    def left(obs, idx):
        chunk = np.zeros((len(obs), 2, 2))
        chunk[:, :, 0] = -1.0
        return chunk

    starts = heldout_starts()
    result = rollout(left, EnvConfig(0.25), starts, 2)
    summary = summarize(result, starts)
    assert np.all(result.status == COLLISION)
    assert summary["collision_rate"] == 1.0
    assert summary["n_starts_unlabeled"] == 16
    assert np.isnan(summary["route_js"])


def test_partially_unlabeled_starts_are_averaged_over_labeled_only():
    def policy(obs, idx):
        chunk = np.zeros((len(obs), 2, 2))
        chunk[:, :, 0] = 1.0
        return chunk

    starts = np.array([[-0.1, 0.8], [-0.8, 0.0]])
    cfg = EnvConfig(0.25)
    result = rollout(policy, cfg, starts, MIN_LABELED_PER_START)
    summary = summarize(result, starts)
    assert summary["n_starts_unlabeled"] == 1
    assert np.isclose(summary["route_js"], bernoulli_js(1.0, 0.8))


def crafted(route_per_start):
    """One RolloutResult with the given route labels, list per start."""
    k = len(route_per_start[0])
    route = np.concatenate(route_per_start)
    return RolloutResult(np.full(len(route), COLLISION), route,
                         np.repeat(np.arange(len(route_per_start)), k), len(route), 0.0)


def test_expected_route_js_matches_exact_values_and_falls_with_count():
    rng = np.random.default_rng(0)
    assert np.isclose(expected_route_js(1, 0.5, rng), bernoulli_js(0.0, 0.5))
    assert expected_route_js(32, 0.5, rng) < 0.01


def test_starts_below_minimum_labels_are_excluded_from_divergence():
    starts = np.array([[-0.8, 0.0], [-0.8, 0.5]])
    well_covered = np.ones(10, dtype=int)
    sparse = np.array([1, 1, 1] + [0] * 7)
    summary = summarize(crafted([well_covered, sparse]), starts)
    assert summary["n_starts_excluded"] == 1
    assert summary["n_starts_unlabeled"] == 0
    assert np.isclose(summary["route_js"], bernoulli_js(1.0, 0.5))
    assert summary["labeled_per_start"] == 6.5


def test_route_js_floor_reports_perfect_sampler_at_observed_counts():
    starts = np.array([[-0.8, 0.0]])
    summary = summarize(crafted([np.array([1] * 8 + [0] * 2)]), starts)
    expected = expected_route_js(8, 0.5, np.random.default_rng(1))
    assert np.isclose(summary["route_js_floor"], expected, atol=0.005)


def test_route_js_blind_is_coin_flip_divergence():
    starts = heldout_starts()
    summary = summarize(crafted([np.ones(8, dtype=int)] * 16), starts)
    assert 0.02 < summary["route_js_blind"] < 0.03


def test_trace_preserves_first_choice_and_failed_episodes(tmp_path):
    from qah.rollout import save_trace
    cfg = EnvConfig(0.25)
    starts = np.array([[-0.8, 0.0]])
    def policy(obs, idx):
        # Deliberately drive through the obstacle: no episode acquires a route.
        return np.tile([[1.0, 0.0], [1.0, 0.0]], (len(obs), 1, 1))
    result = rollout(policy, cfg, starts, 2, record_trace=True)
    save_trace(tmp_path / "trace.npz", result)
    saved = np.load(tmp_path / "trace.npz", allow_pickle=False)
    assert saved["positions"].shape[0] == saved["proposed_chunks"].shape[0] + 1
    assert np.all(saved["crossing_route"] == 0)
    assert np.all(saved["first_choice"] == 0)
    metrics = summarize(result, starts)
    assert metrics["no_crossing_rate"] == 1.0
    assert metrics["initial_0_crossing_0_rate"] == 1.0
    assert metrics["first_action_zero_rate"] == 1.0
