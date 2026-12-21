import numpy as np
from deepswarm.deepswarm import DeepSwarm
from deepswarm.base import BaseOptimizer


class CountingBackend:
    def __init__(self):
        self.calls = 0

    def create_model(self, topology, input_shape, output_shape):
        return topology

    def train_model(self, model, dataset, **kwargs):
        self.calls += 1

    def evaluate_model(self, model, dataset, **kwargs):
        return float(self.calls)


class FailingBackend(CountingBackend):
    def train_model(self, model, dataset, **kwargs):
        self.calls += 1
        raise RuntimeError("training failed")


class RecordingOptimizer(BaseOptimizer):
    def __init__(self):
        super().__init__({})
        self.i = 0
        self.updates = []

    def generate_topology(self):
        self.i += 1
        return self.i, [{'type': 'dense', 'units': 1}], None

    def update(self, agent_id, reward, state=None):
        self.updates.append((agent_id, reward))
        if reward > self._global_best_reward:
            self._global_best_reward = reward
            self._global_best_topology = [{'type': 'dense', 'units': 1}]

    def is_finished(self):
        return False


class InfiniteOptimizer(RecordingOptimizer):
    def is_finished(self):
        # Guard so an ignored budget cap fails instead of hanging forever.
        return self.i >= 1000


class DummyDataset:
    training_examples = np.zeros((2, 1, 4, 4), dtype='float32')
    training_labels = np.array([0, 1])
    testing_examples = training_examples
    testing_labels = training_labels


def test_budget_cap_exact():
    backend = CountingBackend()
    ds = DeepSwarm(backend=backend, optimizer=InfiniteOptimizer(), settings={})
    ds.find_architecture(DummyDataset(), max_evaluations=7)
    assert backend.calls == 7 and ds.evaluation_count == 7


def test_parallel_path_also_capped():
    backend = CountingBackend()
    ds = DeepSwarm(backend=backend, optimizer=InfiniteOptimizer(), settings={})
    ds.find_architecture(DummyDataset(), max_evaluations=7, parallel_workers=4)
    assert backend.calls == 7 and ds.evaluation_count == 7


def test_budget_from_settings():
    backend = CountingBackend()
    ds = DeepSwarm(
        backend=backend,
        optimizer=InfiniteOptimizer(),
        settings={'max_evaluations': 5},
    )
    ds.find_architecture(DummyDataset())
    assert backend.calls == 5 and ds.evaluation_count == 5


def test_exception_path_counts_one_attempt_and_records_zero():
    backend = FailingBackend()
    optimizer = InfiniteOptimizer()
    ds = DeepSwarm(backend=backend, optimizer=optimizer, settings={})
    ds.find_architecture(DummyDataset(), max_evaluations=3)
    assert backend.calls == 3
    assert ds.evaluation_count == 3
    assert optimizer.updates == [(1, 0), (2, 0), (3, 0)]
