"""Cross-optimizer invariants for exact budgets and best tracking."""

import pytest

from experiments.benchmark.config import FULL_METHODS, S1_SEARCH_SPACE, create_optimizer


@pytest.mark.parametrize("budget", [5, 15])
@pytest.mark.parametrize("method", FULL_METHODS)
def test_global_best_tracks_best_reward_for_partial_generations(method, budget):
    """Every method's best must equal max(rewards) even when the budget cuts
    a generation/cycle short (e.g. B=5 or B=15 with N=10)."""
    opt = create_optimizer(method, S1_SEARCH_SPACE, budget)
    rewards = []
    calls = 0
    while not opt.is_finished() and calls < budget:
        agent_id, _, state = opt.generate_topology()
        reward = float((calls * 3) % 10)
        opt.update(agent_id, reward, state)
        rewards.append(reward)
        calls += 1
    assert calls == budget
    assert opt.global_best_reward == max(rewards)
    assert opt.global_best_topology is not None
