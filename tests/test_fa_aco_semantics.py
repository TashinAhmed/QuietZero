import numpy as np
import pytest

from deepswarm.aco import AntColony
from deepswarm.abc import ArtificialBeeColony
from deepswarm.ba import BatAlgorithm
from deepswarm.cs import CuckooSearch
from deepswarm.deepswarm import DeepSwarm
from deepswarm.encoding import EncodingSchema
from deepswarm.fa import FireflyAlgorithm
from deepswarm.gwo import GreyWolfOptimizer
from deepswarm.mfo import MothFlameOptimizer
from deepswarm.pso import ParticleSwarm
from deepswarm.woa import WhaleOptimization

S1 = {
    'conv2d': {'filters': [16, 32, 64], 'kernel_size': [3, 5], 'activation': ['relu', 'tanh']},
    'pool2d': {'pool_size': [2], 'type': ['max', 'avg']},
    'dense': {'units': [64, 128, 256], 'activation': ['relu', 'tanh']},
}


def _drive(optimizer, reward=0.0, limit=1000):
    calls = 0
    while not optimizer.is_finished() and calls < limit:
        agent_id, topology, state = optimizer.generate_topology()
        optimizer.update(agent_id, reward, state)
        calls += 1
    return calls


def test_fa_generation_budget():
    fa = FireflyAlgorithm({'population_size': 10, 'max_iterations': 10, 'search_space': S1})
    assert _drive(fa) == 100
    assert fa.is_finished()


def test_fa_snapshot_ignores_mid_generation_reward_change(monkeypatch):
    fa = FireflyAlgorithm({
        'population_size': 3, 'max_iterations': 1, 'alpha': 0.2,
        'beta0': 1.0, 'gamma': 1.0, 'search_space': S1,
    })
    fa.fireflies = [
        {'position': np.full(fa.dimensions, 0.1), 'reward': 1.0},
        {'position': np.full(fa.dimensions, 0.4), 'reward': 5.0},
        {'position': np.full(fa.dimensions, 0.9), 'reward': 0.0},
    ]
    monkeypatch.setattr(
        'deepswarm.fa.np.random.rand',
        lambda size: np.full(size, 0.5),
    )

    agent_id, _, pos0 = fa.generate_topology()
    r_squared = fa.dimensions * (0.4 - 0.1) ** 2
    beta = fa.beta0 * np.exp(-fa.gamma * r_squared)
    expected0 = 0.1 + beta * (0.4 - 0.1)
    assert np.allclose(pos0, expected0)
    fa.update(agent_id, 0.0, pos0)

    # Firefly 0 becomes much brighter mid-generation; firefly 1's proposal
    # must still use the generation snapshot.
    fa.fireflies[0]['reward'] = 100.0
    fa.fireflies[0]['position'] = np.full(fa.dimensions, 0.9)

    _, _, pos1 = fa.generate_topology()
    assert np.allclose(pos1, 0.4)


def test_fa_snapshot_manual_proposal(monkeypatch):
    fa = FireflyAlgorithm({
        'population_size': 3, 'max_iterations': 1, 'alpha': 0.2,
        'beta0': 1.0, 'gamma': 1.0, 'search_space': S1,
    })
    fa.fireflies = [
        {'position': np.full(fa.dimensions, 0.1), 'reward': 10.0},
        {'position': np.full(fa.dimensions, 0.4), 'reward': 1.0},
        {'position': np.full(fa.dimensions, 0.9), 'reward': 0.0},
    ]
    monkeypatch.setattr(
        'deepswarm.fa.np.random.rand',
        lambda size: np.full(size, 0.5),
    )

    agent_id, _, pos0 = fa.generate_topology()
    assert np.allclose(pos0, 0.1)
    fa.update(agent_id, 0.0, pos0)

    # Change firefly 0 after the snapshot; firefly 1 still moves toward its
    # snapshot position and uses the snapshot reward.
    fa.fireflies[0]['position'] = np.full(fa.dimensions, 0.9)
    fa.fireflies[0]['reward'] = -100.0

    _, _, pos1 = fa.generate_topology()
    r_squared = fa.dimensions * (0.4 - 0.1) ** 2
    beta = fa.beta0 * np.exp(-fa.gamma * r_squared)
    expected = 0.4 + beta * (0.1 - 0.4)
    assert np.allclose(pos1, expected)


def test_aco_generation_budget():
    aco = AntColony({'ant_count': 10, 'max_iterations': 10, 'search_space': S1})
    assert _drive(aco) == 100
    assert aco.is_finished()


def test_aco_pheromones_batched_per_generation():
    aco = AntColony({
        'ant_count': 10, 'max_iterations': 10, 'rho': 0.1, 'q': 1.0,
        'search_space': S1,
    })
    initial = [p.copy() for p in aco.pheromones]
    assert len(aco.pheromones) == EncodingSchema(S1).dimension_count
    assert all(isinstance(p, np.ndarray) for p in aco.pheromones)

    for ant_index in range(10):
        agent_id, _, state = aco.generate_topology()
        assert agent_id == ant_index
        aco.update(agent_id, 0.0, state)
        if ant_index < 9:
            for before, after in zip(initial, aco.pheromones):
                assert np.array_equal(after, before)

    for before, after in zip(initial, aco.pheromones):
        assert np.allclose(after, before * (1 - aco.rho))
    assert aco.iteration == 1
    assert aco._ant_index == 0
    assert aco._pending == {}


def test_aco_deposits_on_own_chosen_values(monkeypatch):
    aco = AntColony({
        'ant_count': 2, 'max_iterations': 1, 'rho': 0.1, 'q': 1.0,
        'search_space': S1,
    })
    dims = aco._encoding.dimension_count
    choices = iter([tuple(0 for _ in range(dims)), tuple(1 for _ in range(dims))])
    monkeypatch.setattr(aco, '_build_choices', lambda: next(choices))
    aid0, topo0, _ = aco.generate_topology()
    aid1, topo1, _ = aco.generate_topology()
    assert aid0 == 0 and aid1 == 1
    assert aco._pending[0] == (tuple(0 for _ in range(dims)), topo0)
    assert aco._pending[1] == (tuple(1 for _ in range(dims)), topo1)

    aco.update(aid0, 50.0)
    assert all(np.allclose(p, 1.0) for p in aco.pheromones)
    aco.update(aid1, 100.0)

    for dimension, pheromones in zip(aco._encoding.dimensions, aco.pheromones):
        expected = np.full(len(dimension.values), 1.0 - aco.rho)
        expected[0] += aco.q * 50.0 / 100.0
        expected[1] += aco.q * 100.0 / 100.0
        assert np.allclose(pheromones, expected)
    assert aco.global_best_reward == 100.0
    assert aco._pending == {}
    assert aco.iteration == 1


def test_aco_zero_reward_no_deposit():
    aco = AntColony({
        'ant_count': 1, 'max_iterations': 1, 'rho': 0.1, 'q': 1.0,
        'search_space': S1,
    })
    agent_id, _, state = aco.generate_topology()
    aco.update(agent_id, 0.0, state)
    for pheromones in aco.pheromones:
        assert np.allclose(pheromones, 0.9)
    # Zero reward updates the immediate best (over the -1.0 sentinel) but
    # deposits no pheromone.
    assert aco.global_best_reward == 0.0


def test_aco_one_roulette_draw_per_dimension(monkeypatch):
    aco = AntColony({'ant_count': 1, 'max_iterations': 1, 'search_space': S1})
    calls = []

    def fake_choices(population, weights=None, k=1):
        calls.append(list(population))
        return [0]

    monkeypatch.setattr('deepswarm.aco.random.choices', fake_choices)
    aco.generate_topology()
    assert len(calls) == aco._encoding.dimension_count


def test_aco_state_round_trip():
    settings = {'ant_count': 10, 'max_iterations': 10, 'search_space': S1}
    aco = AntColony(settings)
    aid0, _, _ = aco.generate_topology()
    _, _, _ = aco.generate_topology()
    aco.update(aid0, 50.0)
    state = aco.get_state()

    assert state['iteration'] == 0
    assert state['ant_index'] == 2
    assert set(state['pending']) == {0, 1}
    assert all(isinstance(p, list) for p in state['pheromones'])

    restored = AntColony(settings)
    restored.set_state(state)
    assert restored.iteration == aco.iteration == 0
    assert restored._ant_index == aco._ant_index == 2
    assert restored._pending == aco._pending
    assert restored._pending_rewards == aco._pending_rewards
    for expected, actual in zip(aco.pheromones, restored.pheromones):
        np.testing.assert_allclose(actual, expected)


class ParallelCountingBackend:
    def __init__(self):
        self.calls = 0
        self._current_topology = None
        self.topologies = []

    def create_model(self, topology, input_shape, output_shape):
        self._current_topology = topology
        return topology

    def train_model(self, model, dataset, **kwargs):
        self.calls += 1
        self.topologies.append(self._current_topology)

    def evaluate_model(self, model, dataset, **kwargs):
        return float(self.calls)


class ParallelDummyDataset:
    training_examples = np.zeros((2, 1, 4, 4), dtype='float32')
    training_labels = np.array([0, 1])
    testing_examples = training_examples
    testing_labels = training_labels


def test_parallel_path_aco_interleaves_generate_and_update():
    backend = ParallelCountingBackend()
    aco = AntColony({'ant_count': 10, 'max_iterations': 2, 'search_space': S1})
    generated_ids = []
    dropped_ids = []
    original_generate = aco.generate_topology
    original_update = aco.update

    def recording_generate():
        result = original_generate()
        generated_ids.append(result[0])
        return result

    def recording_update(agent_id, reward, state=None):
        if agent_id not in aco._pending:
            dropped_ids.append(agent_id)
        return original_update(agent_id, reward, state)

    aco.generate_topology = recording_generate
    aco.update = recording_update

    ds = DeepSwarm(backend=backend, optimizer=aco, settings={})
    ds.find_architecture(ParallelDummyDataset(), max_evaluations=20, parallel_workers=4)

    assert backend.calls == 20
    assert ds.evaluation_count == 20
    assert generated_ids == list(range(10)) * 2
    assert dropped_ids == []
    assert aco.iteration == 2
    assert aco._pending == {}
    assert len(backend.topologies) == 20


def test_parallel_path_fa_interleaves_generate_and_update():
    backend = ParallelCountingBackend()
    fa = FireflyAlgorithm({'population_size': 10, 'max_iterations': 2, 'search_space': S1})
    generated_ids = []
    updated_ids = []
    original_generate = fa.generate_topology
    original_update = fa.update

    def recording_generate():
        result = original_generate()
        generated_ids.append(result[0][0])
        return result

    def recording_update(indices, reward, state=None):
        firefly_index = indices[0] if isinstance(indices, tuple) else indices
        updated_ids.append(firefly_index)
        return original_update(indices, reward, state)

    fa.generate_topology = recording_generate
    fa.update = recording_update

    ds = DeepSwarm(backend=backend, optimizer=fa, settings={})
    ds.find_architecture(ParallelDummyDataset(), max_evaluations=20, parallel_workers=4)

    assert backend.calls == 20
    assert ds.evaluation_count == 20
    assert generated_ids == list(range(10)) * 2
    assert updated_ids == list(range(10)) * 2
    assert fa.iteration == 2
    assert fa.firefly_i == 0
    assert len(backend.topologies) == 20


@pytest.mark.parametrize(
    'factory,expected_calls',
    [
        (lambda: ArtificialBeeColony(
            {'colony_size': 10, 'max_iterations': 5, 'search_space': S1}), 100),
        (lambda: ParticleSwarm(
            {'swarm_size': 10, 'max_iterations': 10, 'search_space': S1}), 100),
        (lambda: GreyWolfOptimizer(
            {'pack_size': 10, 'max_iterations': 10, 'search_space': S1}), 100),
        (lambda: WhaleOptimization(
            {'population_size': 10, 'max_iterations': 10, 'search_space': S1}), 100),
        (lambda: CuckooSearch(
            {'population_size': 10, 'max_iterations': 10, 'search_space': S1}), 100),
        (lambda: BatAlgorithm(
            {'population_size': 10, 'max_iterations': 10, 'search_space': S1}), 100),
        (lambda: MothFlameOptimizer(
            {'population_size': 10, 'max_iterations': 10, 'search_space': S1}), 100),
    ],
)
def test_other_optimizer_generation_budgets(factory, expected_calls):
    optimizer = factory()
    assert _drive(optimizer) == expected_calls
    assert optimizer.is_finished()
