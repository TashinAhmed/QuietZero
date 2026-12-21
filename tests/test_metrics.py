import math

import numpy as np
import pytest

from deepswarm.encoding import EncodingSchema
from experiments.benchmark.config import S1_SEARCH_SPACE
from experiments.benchmark.metrics import (
    auc_best_so_far,
    best_so_far,
    dimension_entropy,
    mean_pairwise_hamming,
    topology_choices,
    unique_fraction,
)


def test_best_so_far_is_running_maximum_and_monotonic():
    rewards = [0.5, 0.7, 0.6, 0.9, 0.8]
    result = best_so_far(rewards)
    assert isinstance(result, np.ndarray)
    assert result.tolist() == pytest.approx([0.5, 0.7, 0.7, 0.9, 0.9])
    assert np.all(np.diff(result) >= 0)

    empty = best_so_far([])
    assert empty.size == 0
    assert empty.dtype.kind == "f"


def test_auc_best_so_far_normalizes_by_length():
    rewards = [0.5, 0.7, 0.6, 0.9]
    expected = (0.5 + 0.7 + 0.7 + 0.9) / 4
    value = auc_best_so_far(rewards)
    assert isinstance(value, float)
    assert value == pytest.approx(expected)
    assert auc_best_so_far([]) == 0.0


def test_topology_choices_round_trip():
    schema = EncodingSchema(S1_SEARCH_SPACE)
    choices = (0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1)
    topology = schema.decode_choices(choices)
    assert topology_choices(topology, schema) == choices
    assert schema.encode_choices(topology) == choices


def test_unique_fraction_counts_distinct_choices():
    schema = EncodingSchema(S1_SEARCH_SPACE)
    a = schema.decode_choices((0,) * 12)
    b = schema.decode_choices((1,) * 12)

    assert unique_fraction([a, a, b], schema) == pytest.approx(2 / 3)
    assert unique_fraction([a, a], schema) == pytest.approx(0.5)
    assert unique_fraction([a], schema) == pytest.approx(1.0)
    assert unique_fraction([], schema) == 0.0


def test_mean_pairwise_hamming_known_set_and_guards():
    schema = EncodingSchema(S1_SEARCH_SPACE)
    a = schema.decode_choices((0,) * 12)
    b = schema.decode_choices((1,) * 12)
    c = schema.decode_choices((0,) * 11 + (1,))

    # Pairwise distances: a-b = 12, a-c = 1, b-c = 11 -> mean 8.
    assert mean_pairwise_hamming([a, b, c], schema) == pytest.approx(8.0)
    # Duplicates contribute zero-distance pairs: (0 + 12 + 12) / 3 = 8.
    assert mean_pairwise_hamming([a, a, b], schema) == pytest.approx(8.0)
    assert mean_pairwise_hamming([a], schema) == 0.0
    assert mean_pairwise_hamming([], schema) == 0.0


def test_dimension_entropy_known_set_and_guards():
    schema = EncodingSchema(S1_SEARCH_SPACE)
    base = schema.decode_choices((0,) * 12)
    variant = schema.decode_choices((1,) + (0,) * 11)

    assert dimension_entropy([], schema) == 0.0
    assert dimension_entropy([base], schema) == 0.0
    # Repeated identical choices have zero entropy in every dimension.
    assert dimension_entropy([base, base], schema) == 0.0

    # Only dimension 0 varies (two of its three possible values observed):
    # normalized entropy = log2(2) / log2(3), averaged over all 12 dimensions.
    expected = (1.0 / math.log2(3)) / schema.dimension_count
    assert dimension_entropy([base, variant], schema) == pytest.approx(expected)

    # Four samples split evenly in dimension 1 (binary kernel size): the other
    # dimensions are constant, so the normalized entropy is 1 / 12.
    c0 = [0] * 12
    c1 = [0] * 12
    c1[1] = 1
    t0 = schema.decode_choices(c0)
    t1 = schema.decode_choices(c1)
    assert dimension_entropy([t0, t1, t0, t1], schema) == pytest.approx(
        1.0 / schema.dimension_count
    )
