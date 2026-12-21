import json

import numpy as np
import pytest

from deepswarm.baselines import RandomSearch, RegularizedEvolution
from deepswarm.encoding import EncodingSchema
from experiments.benchmark.config import (
    HAND_DESIGNED_TOPOLOGY,
    S1_SEARCH_SPACE,
    create_optimizer,
    optimizer_settings,
)


def test_random_search_exact_budget_and_reproducible():
    np.random.seed(1); opt = RandomSearch({'search_space': S1_SEARCH_SPACE, 'max_iterations': 10})
    topologies = []
    while not opt.is_finished():
        _, topo, _ = opt.generate_topology(); topologies.append(topo); opt.update(0, 1.0)
    assert len(topologies) == 10
    np.random.seed(1); opt2 = RandomSearch({'search_space': S1_SEARCH_SPACE, 'max_iterations': 10})
    assert opt2._discretize_position(np.array([0.5] * 12)) == opt._discretize_position(np.array([0.5] * 12))


def test_regularized_evolution_exact_budget_and_one_coordinate_mutation():
    rng_state = np.random.RandomState(0)
    np.random.seed(0)
    opt = RegularizedEvolution({'search_space': S1_SEARCH_SPACE, 'population_size': 5,
                                'tournament_size': 3, 'max_iterations': 20})
    seen = []
    while not opt.is_finished():
        agent_id, topo, genome = opt.generate_topology()
        seen.append((topo, genome))
        opt.update(agent_id, float(len(seen) % 7), genome)
    assert len(seen) == 20
    parents = [g for _, g in seen[:5]]
    children = [g for _, g in seen[5:]]
    for child in children:
        # each child is a one-coordinate mutant of some earlier genome
        assert any(sum(a != b for a, b in zip(child, p)) == 1 for p in parents + children)


def test_factory_returns_baselines():
    assert type(create_optimizer("random", S1_SEARCH_SPACE, 10)).__name__ == "RandomSearch"
    assert type(create_optimizer("evolution", S1_SEARCH_SPACE, 10)).__name__ == "RegularizedEvolution"


def test_random_search_reproducible_sequence_and_eval_indices():
    np.random.seed(42)
    opt1 = RandomSearch({'search_space': S1_SEARCH_SPACE, 'max_iterations': 6})
    run1 = []
    for i in range(6):
        agent_id, topology, state = opt1.generate_topology()
        assert agent_id == i
        assert state is None
        run1.append(topology)
        opt1.update(agent_id, float(i))
    assert opt1.is_finished()

    np.random.seed(42)
    opt2 = RandomSearch({'search_space': S1_SEARCH_SPACE, 'max_iterations': 6})
    run2 = []
    for _ in range(6):
        agent_id, topology, state = opt2.generate_topology()
        assert state is None
        run2.append(topology)
        opt2.update(agent_id, 1.0)
    assert run1 == run2


def test_random_search_zero_and_negative_rewards_update_best():
    np.random.seed(3)
    opt = RandomSearch({'search_space': S1_SEARCH_SPACE, 'max_iterations': 5})
    candidates = []
    for reward in (-2.0, 0.0, -1.0):
        agent_id, topology, _ = opt.generate_topology()
        candidates.append((agent_id, topology))
        opt.update(agent_id, reward)
        if reward == -2.0:
            assert opt.global_best_reward == -2.0
            assert opt.global_best_topology == topology
        elif reward == 0.0:
            assert opt.global_best_reward == 0.0
            assert opt.global_best_topology == topology
        else:
            assert opt.global_best_reward == 0.0
            assert opt.global_best_topology == candidates[1][1]


def test_random_search_state_roundtrip():
    np.random.seed(11)
    settings = {'search_space': S1_SEARCH_SPACE, 'max_iterations': 5}
    opt = RandomSearch(settings)
    for i in range(2):
        agent_id, _, _ = opt.generate_topology()
        opt.update(agent_id, float(i))
    state = opt.get_state()
    assert state['iteration'] == 2
    json.dumps(state)
    rng_state = np.random.get_state()

    expected = []
    for _ in range(3):
        agent_id, topology, _ = opt.generate_topology()
        opt.update(agent_id, 1.0)
        expected.append((agent_id, topology))
    assert opt.is_finished()

    resumed = RandomSearch(settings)
    resumed.set_state(json.loads(json.dumps(state)))
    np.random.set_state(rng_state)
    restored = []
    for _ in range(3):
        agent_id, topology, _ = resumed.generate_topology()
        resumed.update(agent_id, 1.0)
        restored.append((agent_id, topology))

    assert restored == expected
    assert resumed.is_finished()
    assert resumed.global_best_reward == opt.global_best_reward == 1.0
    assert resumed.global_best_topology == opt.global_best_topology


def test_regularized_evolution_initial_population_and_mutation_changes_value():
    np.random.seed(4)
    schema = EncodingSchema(S1_SEARCH_SPACE)
    opt = RegularizedEvolution({
        'search_space': S1_SEARCH_SPACE,
        'population_size': 5,
        'tournament_size': 3,
        'max_iterations': 12,
    })
    generated = []
    agent_ids = []
    while not opt.is_finished():
        agent_id, topology, genome = opt.generate_topology()
        agent_ids.append(agent_id)
        generated.append((topology, genome))
        opt.update(agent_id, float(len(generated) % 4), genome)

    assert len(generated) == 12
    assert len(set(agent_ids)) == 12
    for topology, genome in generated[:5]:
        assert isinstance(genome, tuple)
        assert len(genome) == schema.dimension_count
        assert all(isinstance(choice, int) for choice in genome)
        assert all(
            0 <= choice < len(dimension.values)
            for choice, dimension in zip(genome, schema.dimensions)
        )
        assert topology == schema.decode_choices(genome)

    earlier = [genome for _, genome in generated[:5]]
    for topology, genome in generated[5:]:
        assert topology == schema.decode_choices(genome)
        differences = [
            sum(a != b for a, b in zip(genome, previous)) for previous in earlier
        ]
        assert min(differences) == 1
        earlier.append(genome)


def test_regularized_evolution_tournament_without_replacement(monkeypatch):
    np.random.seed(5)
    opt = RegularizedEvolution({
        'search_space': S1_SEARCH_SPACE,
        'population_size': 4,
        'tournament_size': 10,
        'max_iterations': 10,
    })
    for i in range(4):
        agent_id, _, genome = opt.generate_topology()
        opt.update(agent_id, float(i), genome)

    calls = []
    original_choice = np.random.choice

    def spy_choice(*args, **kwargs):
        calls.append((args, kwargs))
        return original_choice(*args, **kwargs)

    monkeypatch.setattr(np.random, 'choice', spy_choice)
    opt.generate_topology()
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert kwargs.get('replace') is False
    assert kwargs.get('size') == 4


def test_regularized_evolution_update_without_explicit_state():
    np.random.seed(6)
    opt = RegularizedEvolution({
        'search_space': S1_SEARCH_SPACE,
        'population_size': 3,
        'tournament_size': 2,
        'max_iterations': 7,
    })
    for i in range(7):
        agent_id, _, _ = opt.generate_topology()
        opt.update(agent_id, float(i))
    assert opt.is_finished()
    assert opt.global_best_reward == 6.0


def test_regularized_evolution_state_roundtrip():
    np.random.seed(13)
    settings = {
        'search_space': S1_SEARCH_SPACE,
        'population_size': 4,
        'tournament_size': 2,
        'max_iterations': 8,
    }
    opt = RegularizedEvolution(settings)
    for i in range(6):
        agent_id, _, genome = opt.generate_topology()
        opt.update(agent_id, float((i * 3) % 5), genome)
    state = opt.get_state()
    assert state['iteration'] == 6
    assert len(state['population']) == 4
    json.dumps(state)
    rng_state = np.random.get_state()

    expected = []
    for _ in range(2):
        agent_id, topology, genome = opt.generate_topology()
        opt.update(agent_id, 2.0, genome)
        expected.append((topology, genome))
    assert opt.is_finished()

    resumed = RegularizedEvolution(settings)
    resumed.set_state(json.loads(json.dumps(state)))
    np.random.set_state(rng_state)
    restored = []
    for _ in range(2):
        agent_id, topology, genome = resumed.generate_topology()
        resumed.update(agent_id, 2.0, genome)
        restored.append((topology, genome))

    assert restored == expected
    assert resumed.is_finished()
    assert resumed.global_best_reward == opt.global_best_reward
    assert resumed.global_best_topology == opt.global_best_topology


def test_optimizer_settings_for_baselines():
    assert optimizer_settings(
        "random", S1_SEARCH_SPACE, 20, population=7, ignored=True
    ) == {"search_space": S1_SEARCH_SPACE, "max_iterations": 20}
    assert optimizer_settings(
        "evolution", S1_SEARCH_SPACE, 20, population=7, ignored=True
    ) == {
        "search_space": S1_SEARCH_SPACE,
        "max_iterations": 20,
        "population_size": 7,
        "tournament_size": 5,
    }
    with pytest.raises(ValueError):
        optimizer_settings("unknown", S1_SEARCH_SPACE, 20)


def test_factory_baseline_settings_and_unknown_method():
    random_opt = create_optimizer("random", S1_SEARCH_SPACE, 23)
    assert isinstance(random_opt, RandomSearch)
    assert random_opt.max_iterations == 23

    evolution_opt = create_optimizer("evolution", S1_SEARCH_SPACE, 17, population=4)
    assert isinstance(evolution_opt, RegularizedEvolution)
    assert (
        evolution_opt.max_iterations,
        evolution_opt.population_size,
        evolution_opt.tournament_size,
    ) == (17, 4, 5)

    with pytest.raises(ValueError):
        create_optimizer("unknown", S1_SEARCH_SPACE, 10)


def test_hand_designed_topology_and_exports():
    import deepswarm

    assert HAND_DESIGNED_TOPOLOGY == [
        {"type": "conv2d", "filters": 32, "kernel_size": 3, "activation": "relu"},
        {"type": "pool2d", "pool_type": "max", "pool_size": 2},
        {"type": "conv2d", "filters": 64, "kernel_size": 3, "activation": "relu"},
        {"type": "pool2d", "pool_type": "max", "pool_size": 2},
        {"type": "flatten"},
        {"type": "dense", "units": 128, "activation": "relu"},
        {"type": "dense", "units": 128, "activation": "relu"},
    ]
    assert deepswarm.RandomSearch is RandomSearch
    assert deepswarm.RegularizedEvolution is RegularizedEvolution
