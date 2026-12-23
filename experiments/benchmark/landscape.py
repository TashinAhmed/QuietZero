"""Fitness-landscape probes over the discrete encoding space."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy import stats

from deepswarm.encoding import EncodingSchema

_NEUTRALITY_TOL = 1e-12


def uniform_choice_tuple(schema: EncodingSchema, rng) -> tuple[int, ...]:
    """Draw a uniformly random choice-index tuple using ``rng``."""
    return tuple(
        int(rng.randint(0, len(dimension.values)))
        for dimension in schema.dimensions
    )


def neighbor_choices(
    choices: Sequence[int], schema: EncodingSchema
) -> list[tuple[int, ...]]:
    """Return every one-coordinate mutation of ``choices``."""
    base = tuple(int(choice) for choice in choices)
    neighbors = []
    for dim_index, dimension in enumerate(schema.dimensions):
        current = base[dim_index]
        for alternative in range(len(dimension.values)):
            if alternative == current:
                continue
            neighbor = list(base)
            neighbor[dim_index] = alternative
            neighbors.append(tuple(neighbor))
    return neighbors


def _safe_pearson(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) < 2 or len(y) < 2:
        return 0.0
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        return 0.0
    if np.std(x_arr) == 0.0 or np.std(y_arr) == 0.0:
        return 0.0
    value = float(stats.pearsonr(x_arr, y_arr)[0])
    return value if np.isfinite(value) else 0.0


def _safe_spearman(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) < 2 or len(y) < 2:
        return 0.0
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        return 0.0
    if np.std(x_arr) == 0.0 or np.std(y_arr) == 0.0:
        return 0.0
    value = float(stats.spearmanr(x_arr, y_arr)[0])
    return value if np.isfinite(value) else 0.0


def run_landscape_probes(
    evaluate_fn: Callable[[tuple[int, ...]], float],
    schema: EncodingSchema,
    n_random: int = 300,
    n_base: int = 100,
    seed: int = 0,
) -> dict:
    """Sample a random probe set and local neighbor pairs over ``schema``."""
    rng = np.random.RandomState(seed)

    random_choices = [
        uniform_choice_tuple(schema, rng) for _ in range(int(n_random))
    ]
    random_fitness = [float(evaluate_fn(choices)) for choices in random_choices]

    base_fitness = []
    neighbor_fitness = []
    diffs = []
    local_optima = 0
    n_bases = 0
    for _ in range(int(n_base)):
        base = uniform_choice_tuple(schema, rng)
        base_value = float(evaluate_fn(base))
        n_bases += 1
        best_neighbor = -np.inf
        for neighbor in neighbor_choices(base, schema):
            neighbor_value = float(evaluate_fn(neighbor))
            base_fitness.append(base_value)
            neighbor_fitness.append(neighbor_value)
            diffs.append(abs(neighbor_value - base_value))
            best_neighbor = max(best_neighbor, neighbor_value)
        # A base is a local optimum when no neighbour is strictly better
        # (equal-fitness neighbours count as the same plateau).
        if base_value >= best_neighbor:
            local_optima += 1

    if random_fitness:
        mean_random_fitness = float(np.mean(random_fitness))
        std_random_fitness = float(np.std(random_fitness))
        best_random_fitness = float(np.max(random_fitness))
    else:
        mean_random_fitness = 0.0
        std_random_fitness = 0.0
        best_random_fitness = 0.0

    if diffs:
        diffs_array = np.asarray(diffs, dtype=float)
        roughness = float(np.mean(diffs_array))
        neutrality_fraction = float(np.mean(diffs_array <= _NEUTRALITY_TOL))
    else:
        roughness = 0.0
        neutrality_fraction = 0.0

    neighbor_correlation_pearson = _safe_pearson(base_fitness, neighbor_fitness)
    neighbor_correlation_spearman = _safe_spearman(base_fitness, neighbor_fitness)

    if n_bases:
        local_optima_fraction = float(local_optima / n_bases)
    else:
        local_optima_fraction = 0.0

    if random_fitness:
        best_index = int(np.argmax(np.asarray(random_fitness, dtype=float)))
        best_genome = random_choices[best_index]
        distances = [
            float(sum(a != b for a, b in zip(choices, best_genome)))
            for choices in random_choices
        ]
        fitness_distance_correlation = _safe_spearman(
            distances, random_fitness
        )
    else:
        fitness_distance_correlation = 0.0

    return {
        "n_random": int(n_random),
        "n_base": int(n_base),
        "random_fitness": [float(value) for value in random_fitness],
        "mean_random_fitness": mean_random_fitness,
        "std_random_fitness": std_random_fitness,
        "best_random_fitness": best_random_fitness,
        "neighbor_correlation_pearson": neighbor_correlation_pearson,
        "neighbor_correlation_spearman": neighbor_correlation_spearman,
        "roughness": roughness,
        "neutrality_fraction": neutrality_fraction,
        "local_optima_fraction": local_optima_fraction,
        "fitness_distance_correlation": fitness_distance_correlation,
        "neighbor_pairs": int(len(diffs)),
    }
