import numpy as np
import pytest

from deepswarm.encoding import EncodingSchema
from experiments.benchmark.config import S1_SEARCH_SPACE


def _schema():
    return EncodingSchema(S1_SEARCH_SPACE)


def test_neighbor_choices_s1_returns_single_coordinate_mutations():
    from experiments.benchmark.landscape import neighbor_choices

    schema = _schema()
    for base in [(0,) * 12, (1, 0, 1, 0, 2, 1, 1, 1, 2, 1, 0, 1)]:
        neighbors = neighbor_choices(base, schema)
        assert len(neighbors) == 16
        for neighbor in neighbors:
            assert neighbor != base
            assert sum(a != b for a, b in zip(base, neighbor)) == 1
        # each coordinate's alternatives are distinct across neighbors
        assert len(set(neighbors)) == 16
    # alternatives for dimension 0 (3 values) are 1 and 2 in value order
    neighbors = neighbor_choices((0,) * 12, schema)
    assert neighbors[0] == (1,) + (0,) * 11
    assert neighbors[1] == (2,) + (0,) * 11


def test_uniform_choice_tuple_in_range_and_deterministic():
    from experiments.benchmark.landscape import uniform_choice_tuple

    schema = _schema()
    choices = uniform_choice_tuple(schema, np.random.RandomState(0))
    assert isinstance(choices, tuple)
    assert len(choices) == 12
    assert all(isinstance(c, int) for c in choices)
    for i, dim in enumerate(schema.dimensions):
        assert 0 <= choices[i] < len(dim.values)
    assert choices == uniform_choice_tuple(schema, np.random.RandomState(0))


def test_smooth_evaluator_high_neighbor_correlation_and_positive_roughness():
    from experiments.benchmark.landscape import run_landscape_probes

    result = run_landscape_probes(
        lambda choices: -float(sum(choices)),
        _schema(),
        n_random=40,
        n_base=100,
        seed=0,
    )
    # The specified all-pairs (f(base), f(neighbor)) definition gives ~0.85 on
    # S1 for an additive evaluator (the per-base mean would be ~0.999).
    assert result["neighbor_correlation_pearson"] > 0.8
    assert result["roughness"] > 0


def test_neighbor_correlations_match_explicit_pairs():
    import scipy.stats as stats

    from experiments.benchmark.landscape import (
        neighbor_choices,
        run_landscape_probes,
        uniform_choice_tuple,
    )

    schema = _schema()
    evaluator = lambda choices: float(choices[0] + 2 * choices[1] - choices[2])
    seed = 5
    n_random, n_base = 7, 4
    result = run_landscape_probes(
        evaluator, schema, n_random=n_random, n_base=n_base, seed=seed
    )

    rng = np.random.RandomState(seed)
    random_fitness = [
        evaluator(uniform_choice_tuple(schema, rng)) for _ in range(n_random)
    ]
    bases, neighbors_fitness = [], []
    for _ in range(n_base):
        base = uniform_choice_tuple(schema, rng)
        base_value = evaluator(base)
        for neighbor in neighbor_choices(base, schema):
            bases.append(base_value)
            neighbors_fitness.append(evaluator(neighbor))

    assert result["random_fitness"] == random_fitness
    assert result["neighbor_pairs"] == len(neighbors_fitness) == n_base * 16
    assert result["neighbor_correlation_pearson"] == float(
        stats.pearsonr(bases, neighbors_fitness)[0]
    )
    assert result["neighbor_correlation_spearman"] == float(
        stats.spearmanr(bases, neighbors_fitness)[0]
    )
    diffs = [abs(n - b) for b, n in zip(bases, neighbors_fitness)]
    assert result["roughness"] == float(np.mean(diffs))
    assert result["neutrality_fraction"] == float(np.mean(np.array(diffs) <= 1e-12))


def test_constant_evaluator_fully_neutral():
    from experiments.benchmark.landscape import run_landscape_probes

    result = run_landscape_probes(
        lambda choices: 1.0, _schema(), n_random=10, n_base=5, seed=0
    )
    assert result["neutrality_fraction"] == 1.0
    # Every base ties with all neighbours: the >= plateau semantics make each
    # base a local optimum (a strict > implementation would report 0.0).
    assert result["local_optima_fraction"] == 1.0
    assert result["roughness"] == 0.0
    assert result["neighbor_correlation_pearson"] == 0.0
    assert result["neighbor_correlation_spearman"] == 0.0
    assert result["fitness_distance_correlation"] == 0.0


def test_result_keys_and_types():
    from experiments.benchmark.landscape import run_landscape_probes

    result = run_landscape_probes(
        lambda choices: -float(sum(choices)),
        _schema(),
        n_random=12,
        n_base=6,
        seed=3,
    )
    expected_keys = {
        "n_random",
        "n_base",
        "random_fitness",
        "mean_random_fitness",
        "std_random_fitness",
        "best_random_fitness",
        "neighbor_correlation_pearson",
        "neighbor_correlation_spearman",
        "roughness",
        "neutrality_fraction",
        "local_optima_fraction",
        "fitness_distance_correlation",
        "neighbor_pairs",
    }
    assert set(result) == expected_keys
    assert type(result["n_random"]) is int and result["n_random"] == 12
    assert type(result["n_base"]) is int and result["n_base"] == 6
    assert isinstance(result["random_fitness"], list)
    assert len(result["random_fitness"]) == 12
    assert all(type(v) is float for v in result["random_fitness"])
    for key in (
        "mean_random_fitness",
        "std_random_fitness",
        "best_random_fitness",
        "neighbor_correlation_pearson",
        "neighbor_correlation_spearman",
        "roughness",
        "neutrality_fraction",
        "fitness_distance_correlation",
    ):
        assert type(result[key]) is float, key
    assert type(result["neighbor_pairs"]) is int
    assert result["neighbor_pairs"] == 6 * 16

    fitness = result["random_fitness"]
    assert result["mean_random_fitness"] == float(np.mean(fitness))
    assert result["std_random_fitness"] == float(np.std(fitness))
    assert result["best_random_fitness"] == max(fitness)
    assert 0.0 <= result["neutrality_fraction"] <= 1.0


def test_deterministic_for_same_seed_and_differs_for_different_seed():
    from experiments.benchmark.landscape import run_landscape_probes

    evaluator = lambda choices: -float(sum(choices))
    first = run_landscape_probes(evaluator, _schema(), n_random=20, n_base=5, seed=0)
    second = run_landscape_probes(evaluator, _schema(), n_random=20, n_base=5, seed=0)
    other = run_landscape_probes(evaluator, _schema(), n_random=20, n_base=5, seed=1)
    assert first == second
    assert first["random_fitness"] != other["random_fitness"]


def test_empty_probe_guards():
    from experiments.benchmark.landscape import run_landscape_probes

    result = run_landscape_probes(
        lambda choices: 1.0, _schema(), n_random=0, n_base=0, seed=0
    )
    assert result["random_fitness"] == []
    assert result["mean_random_fitness"] == 0.0
    assert result["std_random_fitness"] == 0.0
    assert result["best_random_fitness"] == 0.0
    assert result["neighbor_pairs"] == 0
    assert result["roughness"] == 0.0
    assert result["neutrality_fraction"] == 0.0
    assert result["local_optima_fraction"] == 0.0
    assert result["neighbor_correlation_pearson"] == 0.0
    assert result["neighbor_correlation_spearman"] == 0.0
    assert result["fitness_distance_correlation"] == 0.0


def test_local_optima_fraction_counts_unbeaten_bases():
    """A base with no strictly better neighbour is a local optimum."""
    from experiments.benchmark.landscape import (
        neighbor_choices,
        run_landscape_probes,
        uniform_choice_tuple,
    )

    calls: dict[tuple[int, ...], float] = {}

    def evaluate(choices):
        key = tuple(choices)
        if key not in calls:
            calls[key] = float(len(calls) % 17)  # deterministic pseudo-fitness
        return calls[key]

    result = run_landscape_probes(evaluate, _schema(), n_random=5, n_base=8, seed=1)
    assert result["neighbor_pairs"] == 8 * 16
    # Replay the exact probe sequence and recompute the fraction by hand.
    rng = np.random.RandomState(1)
    schema = _schema()
    for _ in range(5):
        uniform_choice_tuple(schema, rng)  # random probes (values cached anyway)
    optima = 0
    for _ in range(8):
        base = uniform_choice_tuple(schema, rng)
        base_value = evaluate(base)
        best_neighbor = max(evaluate(n) for n in neighbor_choices(base, schema))
        if base_value >= best_neighbor:
            optima += 1
    assert result["local_optima_fraction"] == pytest.approx(optima / 8)
    assert 0.0 <= result["local_optima_fraction"] <= 1.0
