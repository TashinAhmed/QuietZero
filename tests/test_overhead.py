import pytest

from experiments.benchmark.config import ALGORITHMS, S1_SEARCH_SPACE


@pytest.mark.parametrize("method", ALGORITHMS)
def test_measure_optimizer_overhead_hits_budget(method):
    from experiments.benchmark.overhead import measure_optimizer_overhead

    result = measure_optimizer_overhead(
        method, S1_SEARCH_SPACE, budget=20, population=10, repeats=3, seed=0
    )
    assert set(result) == {
        "method",
        "budget",
        "calls",
        "mean_seconds",
        "per_eval_seconds",
        "repeats",
    }
    assert result["method"] == method
    assert result["budget"] == 20
    assert result["calls"] == 20
    assert result["mean_seconds"] >= 0
    assert result["per_eval_seconds"] >= 0
    assert result["repeats"] == 3
    assert isinstance(result["calls"], int)
    assert isinstance(result["budget"], int)
    assert isinstance(result["repeats"], int)
    assert isinstance(result["mean_seconds"], float)
    assert isinstance(result["per_eval_seconds"], float)


def test_overhead_per_eval_consistent_with_mean():
    from experiments.benchmark.overhead import measure_optimizer_overhead

    result = measure_optimizer_overhead(
        "pso", S1_SEARCH_SPACE, budget=20, population=10, repeats=2, seed=4
    )
    assert result["per_eval_seconds"] == pytest.approx(
        result["mean_seconds"] / result["calls"]
    )
    assert result["repeats"] == 2
