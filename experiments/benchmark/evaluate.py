"""Final-test retraining and hand-designed baseline evaluation."""

from __future__ import annotations

import random
from typing import Any, Optional, Sequence

import numpy as np

from .config import FINAL_EPOCHS, HAND_DESIGNED_TOPOLOGY
from .data import StagedDataset

AUGMENT_DATASETS = ("cifar10", "cifar100", "svhn")
_BATCH_SIZE = 128
_LEARNING_RATE = 1e-3


def _seed_everything(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)


def _default_backend() -> Any:
    import torch

    from deepswarm.model import PyTorchBackend

    return PyTorchBackend(gpus=1 if torch.cuda.is_available() else 0)


def retrain_and_test(
    topology: list[dict],
    datasets: dict[str, StagedDataset],
    dataset_name: str,
    seeds: Sequence[int],
    backend: Any = None,
    epochs: Optional[int] = None,
) -> dict:
    """Retrain ``topology`` on final training data and score once on test data."""
    final = datasets["final"]
    if backend is None:
        backend = _default_backend()

    seed_list = [int(seed) for seed in seeds]
    n_epochs = int(FINAL_EPOCHS[dataset_name] if epochs is None else epochs)
    input_shape = final.input_shape
    output_shape = int(len(np.unique(final.training_labels)))
    augment = dataset_name in AUGMENT_DATASETS

    test_accuracies = []
    for seed in seed_list:
        _seed_everything(seed)
        model = backend.create_model(topology, input_shape, output_shape)
        backend.train_model(
            model,
            final,
            batch_size=_BATCH_SIZE,
            epochs=n_epochs,
            learning_rate=_LEARNING_RATE,
            augment=augment,
            seed=seed,
        )
        accuracy = backend.evaluate_model(
            model, final, batch_size=_BATCH_SIZE, split="testing"
        )
        test_accuracies.append(float(accuracy))

    if test_accuracies:
        mean_accuracy = float(np.mean(test_accuracies))
        std_accuracy = float(np.std(test_accuracies))
    else:
        mean_accuracy = 0.0
        std_accuracy = 0.0

    return {
        "test_accuracies": test_accuracies,
        "mean_test_accuracy": mean_accuracy,
        "std_test_accuracy": std_accuracy,
        "seeds": seed_list,
    }


def evaluate_hand_designed(
    datasets: dict[str, StagedDataset],
    dataset_name: str,
    seeds: Sequence[int],
    backend: Any = None,
    epochs: Optional[int] = None,
) -> dict:
    """Retrain the fixed hand-designed CNN and return test accuracy statistics."""
    return retrain_and_test(
        HAND_DESIGNED_TOPOLOGY,
        datasets,
        dataset_name,
        seeds,
        backend=backend,
        epochs=epochs,
    )
