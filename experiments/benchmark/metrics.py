"""Search-dynamics metrics computed from evaluation rewards and topologies."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from deepswarm.encoding import EncodingSchema

__all__ = [
    "auc_best_so_far",
    "best_so_far",
    "dimension_entropy",
    "mean_pairwise_hamming",
    "topology_choices",
    "unique_fraction",
]


def best_so_far(rewards: Sequence[float]) -> np.ndarray:
    """Return the running maximum of ``rewards`` as a float array."""
    values = np.asarray(list(rewards), dtype=float)
    if values.size == 0:
        return np.empty(0, dtype=float)
    return np.maximum.accumulate(values)


def auc_best_so_far(rewards: Sequence[float]) -> float:
    """Return the length-normalized area under the best-so-far curve."""
    rewards_list = list(rewards)
    if not rewards_list:
        return 0.0
    curve = best_so_far(rewards_list)
    return float(np.sum(curve) / max(1, len(rewards_list)))


def topology_choices(
    topology: Sequence[dict], schema: EncodingSchema
) -> tuple[int, ...]:
    """Encode a topology into its per-occurrence choice tuple."""
    return tuple(int(choice) for choice in schema.encode_choices(topology))


def _encode_all(
    topologies: Sequence[Sequence[dict]], schema: EncodingSchema
) -> list[tuple[int, ...]]:
    return [topology_choices(topology, schema) for topology in topologies]


def unique_fraction(
    topologies: Sequence[Sequence[dict]], schema: EncodingSchema
) -> float:
    """Fraction of evaluated topologies whose choice tuple is distinct."""
    items = list(topologies)
    if not items:
        return 0.0
    choices = _encode_all(items, schema)
    return float(len(set(choices)) / len(choices))


def mean_pairwise_hamming(
    topologies: Sequence[Sequence[dict]], schema: EncodingSchema
) -> float:
    """Mean Hamming distance over all unordered pairs of evaluated topologies."""
    items = list(topologies)
    if len(items) < 2:
        return 0.0
    choices = _encode_all(items, schema)
    total_distance = 0
    n_pairs = 0
    for i in range(len(choices)):
        first = choices[i]
        for j in range(i + 1, len(choices)):
            second = choices[j]
            total_distance += sum(a != b for a, b in zip(first, second))
            n_pairs += 1
    return float(total_distance / n_pairs)


def dimension_entropy(
    topologies: Sequence[Sequence[dict]], schema: EncodingSchema
) -> float:
    """Mean normalized per-dimension Shannon entropy of evaluated choices."""
    items = list(topologies)
    if len(items) < 2 or schema.dimension_count == 0:
        return 0.0
    choices = _encode_all(items, schema)
    n_samples = len(choices)

    normalized_entropies = []
    for dim_index, dimension in enumerate(schema.dimensions):
        n_values = len(dimension.values)
        if n_values <= 1:
            normalized_entropies.append(0.0)
            continue
        counts = np.bincount(
            [choice[dim_index] for choice in choices], minlength=n_values
        ).astype(float)
        probabilities = counts[counts > 0] / n_samples
        entropy = float(-np.sum(probabilities * np.log2(probabilities)))
        max_entropy = math.log2(n_values)
        if max_entropy <= 0.0:
            normalized_entropies.append(0.0)
        else:
            normalized_entropies.append(
                float(min(1.0, max(0.0, entropy / max_entropy)))
            )

    if not normalized_entropies:
        return 0.0
    return float(np.mean(normalized_entropies))
