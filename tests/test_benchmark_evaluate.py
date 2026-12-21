import random

import numpy as np
import pytest
import torch

from experiments.benchmark.config import FINAL_EPOCHS, HAND_DESIGNED_TOPOLOGY
from experiments.benchmark.data import StagedDataset


def _staged(channels, size, n_train=8, n_val=4, n_test=4, n_classes=2, seed=0):
    rng = np.random.RandomState(seed)
    return StagedDataset(
        training_examples=rng.rand(n_train, channels, size, size).astype("float32"),
        training_labels=np.array(
            [i % n_classes for i in range(n_train)], dtype=np.int64
        ),
        validation_examples=rng.rand(n_val, channels, size, size).astype("float32"),
        validation_labels=np.array(
            [i % n_classes for i in range(n_val)], dtype=np.int64
        ),
        testing_examples=rng.rand(n_test, channels, size, size).astype("float32"),
        testing_labels=np.array(
            [i % n_classes for i in range(n_test)], dtype=np.int64
        ),
        input_shape=(channels, size, size),
    )


def _datasets(channels=1, size=8, n_classes=2):
    return {
        "search": _staged(channels, size, n_classes=n_classes, seed=1),
        "final": _staged(channels, size, n_classes=n_classes, seed=2),
    }


class FakeBackend:
    def __init__(self, accuracies=(70.0, 75.0, 80.0)):
        self.accuracies = list(accuracies)
        self.created = []
        self.train_calls = []
        self.eval_calls = []
        self.rng_snapshots = []

    def create_model(self, topology, input_shape, output_shape):
        model = {
            "id": len(self.created) + 1,
            "topology": topology,
            "input_shape": input_shape,
            "output_shape": output_shape,
        }
        self.created.append(model)
        self.rng_snapshots.append(
            {
                "random": random.random(),
                "numpy": float(np.random.rand()),
                "torch_seed": int(torch.initial_seed()),
            }
        )
        return model

    def train_model(
        self,
        model,
        dataset,
        batch_size,
        epochs,
        verbose=1,
        learning_rate=1e-3,
        augment=False,
        seed=None,
    ):
        self.train_calls.append(
            {
                "model": model,
                "dataset": dataset,
                "training_examples": dataset.training_examples,
                "training_labels": dataset.training_labels,
                "batch_size": batch_size,
                "epochs": epochs,
                "verbose": verbose,
                "learning_rate": learning_rate,
                "augment": augment,
                "seed": seed,
            }
        )

    def evaluate_model(self, model, dataset, batch_size, split="testing"):
        self.eval_calls.append(
            {
                "model": model,
                "dataset": dataset,
                "testing_examples": dataset.testing_examples,
                "testing_labels": dataset.testing_labels,
                "batch_size": batch_size,
                "split": split,
            }
        )
        index = len(self.eval_calls) - 1
        return float(self.accuracies[index % len(self.accuracies)])


SIMPLE_TOPOLOGY = [
    {"type": "conv2d", "filters": 4, "kernel_size": 3, "activation": "relu"},
    {"type": "pool2d", "pool_type": "max", "pool_size": 2},
    {"type": "flatten"},
    {"type": "dense", "units": 4, "activation": "relu"},
]


def test_retrain_and_test_trains_evaluates_and_returns_summary():
    from experiments.benchmark.evaluate import retrain_and_test

    datasets = _datasets(channels=1, size=8, n_classes=3)
    final = datasets["final"]
    backend = FakeBackend(accuracies=[61.0, 72.0, 83.0])

    result = retrain_and_test(
        SIMPLE_TOPOLOGY, datasets, "mnist", [0, 1, 2], backend=backend, epochs=2
    )

    assert len(backend.created) == 3
    assert len(backend.train_calls) == 3
    assert len(backend.eval_calls) == 3

    for model in backend.created:
        assert model["topology"] == SIMPLE_TOPOLOGY
        assert model["input_shape"] == final.input_shape
        assert model["output_shape"] == 3
    # fresh model per seed
    assert len({m["id"] for m in backend.created}) == 3

    for k, seed in enumerate([0, 1, 2]):
        train = backend.train_calls[k]
        assert train["model"] is backend.created[k]
        assert train["dataset"] is final
        assert train["training_examples"] is final.training_examples
        assert train["training_labels"] is final.training_labels
        assert train["batch_size"] == 128
        assert train["epochs"] == 2
        assert train["learning_rate"] == 1e-3
        assert train["augment"] is False
        assert train["seed"] == seed

        evaluate = backend.eval_calls[k]
        assert evaluate["model"] is backend.created[k]
        assert evaluate["dataset"] is final
        assert evaluate["testing_examples"] is final.testing_examples
        assert evaluate["testing_labels"] is final.testing_labels
        assert evaluate["batch_size"] == 128
        assert evaluate["split"] == "testing"

    assert set(result) == {
        "test_accuracies",
        "mean_test_accuracy",
        "std_test_accuracy",
        "seeds",
    }
    assert result["test_accuracies"] == [61.0, 72.0, 83.0]
    assert result["mean_test_accuracy"] == pytest.approx(72.0)
    assert result["std_test_accuracy"] == pytest.approx(np.std([61.0, 72.0, 83.0]))
    assert result["seeds"] == [0, 1, 2]


def test_retrain_seeds_rngs_before_each_model_creation():
    from experiments.benchmark.evaluate import retrain_and_test

    datasets = _datasets()
    seeds = (11, 22, 33)
    backend = FakeBackend(accuracies=[50.0, 60.0, 70.0])

    result = retrain_and_test(
        SIMPLE_TOPOLOGY, datasets, "mnist", seeds, backend=backend, epochs=1
    )

    expected = []
    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        expected.append(
            {
                "random": random.random(),
                "numpy": float(np.random.rand()),
                "torch_seed": seed,
            }
        )
    assert backend.rng_snapshots == expected
    assert result["seeds"] == [11, 22, 33]


def test_default_epochs_use_final_epochs_config():
    from experiments.benchmark.evaluate import retrain_and_test

    for dataset_name, channels, size in [("mnist", 1, 8), ("cifar10", 3, 32)]:
        backend = FakeBackend(accuracies=[50.0, 60.0, 70.0])
        retrain_and_test(
            SIMPLE_TOPOLOGY,
            _datasets(channels=channels, size=size),
            dataset_name,
            [0, 1, 2],
            backend=backend,
        )
        assert [c["epochs"] for c in backend.train_calls] == [
            FINAL_EPOCHS[dataset_name]
        ] * 3


@pytest.mark.parametrize(
    "dataset_name,channels,size,expected_augment",
    [
        ("mnist", 1, 8, False),
        ("fashion_mnist", 1, 8, False),
        ("cifar10", 3, 32, True),
        ("cifar100", 3, 32, True),
        ("svhn", 3, 32, True),
    ],
)
def test_augment_flag_matches_dataset(
    dataset_name, channels, size, expected_augment
):
    from experiments.benchmark.evaluate import retrain_and_test

    backend = FakeBackend(accuracies=[50.0, 60.0, 70.0])
    retrain_and_test(
        SIMPLE_TOPOLOGY,
        _datasets(channels=channels, size=size),
        dataset_name,
        [0, 1, 2],
        backend=backend,
        epochs=1,
    )
    assert all(c["augment"] is expected_augment for c in backend.train_calls)


def test_default_backend_is_constructed_lazily(monkeypatch):
    from experiments.benchmark.evaluate import retrain_and_test

    constructed = []

    class DefaultFakeBackend(FakeBackend):
        def __init__(self, gpus=0):
            super().__init__(accuracies=[55.0, 65.0, 75.0])
            constructed.append(gpus)

    monkeypatch.setattr("deepswarm.model.PyTorchBackend", DefaultFakeBackend)

    result = retrain_and_test(
        SIMPLE_TOPOLOGY,
        _datasets(),
        "mnist",
        [0, 1, 2],
        backend=None,
        epochs=1,
    )
    assert len(constructed) == 1
    assert constructed[0] in (0, 1)
    assert result["test_accuracies"] == [55.0, 65.0, 75.0]


def test_evaluate_hand_designed_uses_hand_designed_topology():
    from experiments.benchmark.evaluate import evaluate_hand_designed

    datasets = _datasets(channels=1, size=8)
    final = datasets["final"]
    backend = FakeBackend(accuracies=[80.0, 85.0, 90.0])

    result = evaluate_hand_designed(
        datasets, "mnist", [0, 1, 2], backend=backend, epochs=1
    )

    assert len(backend.created) == 3
    assert len(backend.train_calls) == 3
    assert len(backend.eval_calls) == 3
    for k, seed in enumerate([0, 1, 2]):
        topology = backend.created[k]["topology"]
        assert topology == HAND_DESIGNED_TOPOLOGY
        assert [n["type"] for n in topology].count("conv2d") == 2
        assert [n["type"] for n in topology].count("dense") == 2
        pool_nodes = [n for n in topology if n.get("type") == "pool2d"]
        assert len(pool_nodes) == 2
        assert all(node["pool_type"] == "max" for node in pool_nodes)
        for node in topology:
            if node["type"] in ("conv2d", "dense"):
                assert "activation" in node
        assert backend.train_calls[k]["dataset"] is final
        assert backend.train_calls[k]["seed"] == seed
        assert backend.train_calls[k]["augment"] is False
        assert backend.eval_calls[k]["split"] == "testing"
        assert backend.eval_calls[k]["dataset"] is final

    assert set(result) == {
        "test_accuracies",
        "mean_test_accuracy",
        "std_test_accuracy",
        "seeds",
    }
    assert result["test_accuracies"] == [80.0, 85.0, 90.0]
    assert result["mean_test_accuracy"] == pytest.approx(85.0)
    assert result["std_test_accuracy"] == pytest.approx(np.std([80.0, 85.0, 90.0]))
    assert result["seeds"] == [0, 1, 2]
