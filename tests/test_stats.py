import numpy as np
import pytest

from experiments.benchmark.stats import (
    bootstrap_ci,
    cliffs_delta,
    friedman_test,
    spearman_permutation,
    wilcoxon_posthoc,
)


def test_cliffs_delta_positive_symmetry_and_empty():
    delta = cliffs_delta([3, 4, 5], [1, 2, 3])
    # x > y for 8 of 9 pairs, x < y for 0 -> 8/9.
    assert delta == pytest.approx(8 / 9)
    assert delta > 0
    assert cliffs_delta([1, 2, 3], [3, 4, 5]) == pytest.approx(-delta)
    assert cliffs_delta([1, 2], [1, 2]) == 0.0
    assert cliffs_delta([], [1, 2]) == 0.0
    assert cliffs_delta([1, 2], []) == 0.0


def test_bootstrap_ci_contains_mean_and_is_deterministic():
    values = [0.2, 0.4, 0.5, 0.6, 0.8, 0.9, 0.3, 0.7]
    lo, hi = bootstrap_ci(values, n_boot=500, alpha=0.05, seed=42)
    assert isinstance(lo, float) and isinstance(hi, float)
    assert lo <= float(np.mean(values)) <= hi
    assert lo < hi

    again = bootstrap_ci(values, n_boot=500, alpha=0.05, seed=42)
    assert again == (lo, hi)

    other_seed = bootstrap_ci(values, n_boot=500, alpha=0.05, seed=43)
    assert other_seed != (lo, hi)


def test_friedman_test_shifted_methods_returns_low_p():
    rng = np.random.RandomState(0)
    base = rng.rand(8)
    samples = {
        "a": base,
        "b": base + 1.0 + 0.01 * rng.rand(8),
        "c": base + 2.0 + 0.01 * rng.rand(8),
    }
    result = friedman_test(samples)
    assert set(result) == {"statistic", "pvalue", "n", "k"}
    assert result["n"] == 8
    assert result["k"] == 3
    assert isinstance(result["statistic"], float)
    assert isinstance(result["pvalue"], float)
    assert isinstance(result["n"], int)
    assert isinstance(result["k"], int)
    assert result["pvalue"] < 0.05


def test_friedman_test_validation_errors():
    with pytest.raises(ValueError):
        friedman_test({"a": [1, 2], "b": [1, 2, 3], "c": [1, 2, 3]})
    with pytest.raises(ValueError):
        friedman_test({"a": [1, 2], "b": [1, 2]})


def test_wilcoxon_posthoc_holm_correction_and_flags():
    rng = np.random.RandomState(1)
    base = rng.rand(10)
    scores = {
        "a": (base + 0.50 + 0.05 * rng.rand(10)).tolist(),
        "b": (base + 0.15 + 0.05 * rng.rand(10)).tolist(),
        "c": base.tolist(),
        "d": (base - 0.20 + 0.05 * rng.rand(10)).tolist(),
    }
    results = wilcoxon_posthoc(scores, alpha=0.05)
    assert len(results) == 6  # k * (k - 1) / 2

    expected_keys = {
        "method_a",
        "method_b",
        "n",
        "statistic",
        "pvalue_raw",
        "pvalue_holm",
        "significant",
        "cliffs_delta",
        "win_rate_a",
    }
    for row in results:
        assert set(row) == expected_keys
        assert row["n"] == 10
        assert isinstance(row["n"], int)
        assert isinstance(row["statistic"], float)
        assert isinstance(row["pvalue_raw"], float)
        assert isinstance(row["pvalue_holm"], float)
        assert isinstance(row["cliffs_delta"], float)
        assert isinstance(row["win_rate_a"], float)
        assert isinstance(row["significant"], bool)
        assert 0.0 <= row["pvalue_raw"] <= 1.0
        assert 0.0 <= row["pvalue_holm"] <= 1.0
        assert row["pvalue_holm"] >= row["pvalue_raw"] - 1e-12
        assert row["significant"] == (row["pvalue_holm"] < 0.05)

    pairs = [(row["method_a"], row["method_b"]) for row in results]
    assert pairs == [
        ("a", "b"),
        ("a", "c"),
        ("a", "d"),
        ("b", "c"),
        ("b", "d"),
        ("c", "d"),
    ]

    ordered = sorted(results, key=lambda row: row["pvalue_raw"])
    holms = [row["pvalue_holm"] for row in ordered]
    assert holms == pytest.approx(sorted(holms))


def test_wilcoxon_posthoc_control_and_effect_size():
    scores = {
        "pso": [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
        "aco": [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.78, 0.80],
        "abc": [0.10, 0.20, 0.15, 0.30, 0.25, 0.40, 0.35, 0.50, 0.45, 0.60],
        "random": [0.05, 0.10, 0.12, 0.18, 0.20, 0.22, 0.25, 0.30, 0.35, 0.40],
    }
    results = wilcoxon_posthoc(scores, control="pso", alpha=0.05)
    assert len(results) == len(scores) - 1 == 3
    assert [row["method_a"] for row in results] == ["pso", "pso", "pso"]
    assert [row["method_b"] for row in results] == ["aco", "abc", "random"]
    pso_vs_random = results[-1]
    assert pso_vs_random["win_rate_a"] == pytest.approx(1.0)
    assert pso_vs_random["cliffs_delta"] == pytest.approx(1.0)


def test_wilcoxon_posthoc_all_zero_differences():
    scores = {"a": [0.1, 0.2, 0.3, 0.4], "b": [0.1, 0.2, 0.3, 0.4]}
    results = wilcoxon_posthoc(scores)
    assert len(results) == 1
    row = results[0]
    assert row["method_a"] == "a"
    assert row["method_b"] == "b"
    assert row["statistic"] == 0.0
    assert row["pvalue_raw"] == 1.0
    assert row["pvalue_holm"] == 1.0
    assert row["significant"] is False
    assert row["cliffs_delta"] == 0.0
    assert row["win_rate_a"] == 0.0


def test_wilcoxon_posthoc_validation_and_m_zero():
    assert wilcoxon_posthoc({"only": [1.0, 2.0]}) == []
    assert wilcoxon_posthoc({"only": [1.0, 2.0]}, control="only") == []
    with pytest.raises(ValueError):
        wilcoxon_posthoc({})
    with pytest.raises(ValueError):
        wilcoxon_posthoc({"a": [1.0, 2.0], "b": [1.0]})
    with pytest.raises(ValueError):
        wilcoxon_posthoc({"a": [], "b": []})
    with pytest.raises(ValueError):
        wilcoxon_posthoc({"a": [1.0, 2.0], "b": [2.0, 1.0]}, control="missing")


def test_wilcoxon_posthoc_alternative_greater():
    scores = {"a": [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
              "b": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]}
    one_sided = wilcoxon_posthoc(scores, alternative="greater")
    two_sided = wilcoxon_posthoc(scores)
    assert len(one_sided) == 1
    # a > b on every pair, so the one-sided p-value is small and no larger
    # than the two-sided p-value.
    assert one_sided[0]["pvalue_raw"] < 0.05
    assert one_sided[0]["pvalue_raw"] <= two_sided[0]["pvalue_raw"]
    assert two_sided[0]["significant"] is True


def test_spearman_permutation_detects_monotone_signal():
    x = list(range(10))
    y = [3.0 * v + 1.0 for v in x]
    result = spearman_permutation(x, y, n_perm=199, seed=0)
    assert result["statistic"] == pytest.approx(1.0)
    assert 0.0 < result["pvalue"] <= 1.0 / (199 + 1) * 2 + 1e-9
    assert result["n_perm"] == 199


def test_spearman_permutation_null_is_not_significant():
    rng = np.random.RandomState(0)
    x = list(range(50))
    y = list(rng.rand(50))
    result = spearman_permutation(x, y, n_perm=999, seed=1)
    assert abs(result["statistic"]) <= 0.5
    assert result["pvalue"] > 0.01


def test_spearman_permutation_guards():
    with pytest.raises(ValueError):
        spearman_permutation([1.0, 2.0], [1.0])
    # Zero-variance input -> undefined correlation, reported as (0.0, 1.0).
    result = spearman_permutation([1.0, 1.0, 1.0], [1.0, 2.0, 3.0], seed=0)
    assert result["statistic"] == 0.0 and result["pvalue"] == 1.0
    # Non-finite input -> guarded the same way (no NaN-poisoned statistics,
    # no warnings).
    result = spearman_permutation([1.0, float("inf"), 3.0], [1.0, 2.0, 3.0], seed=0)
    assert result["statistic"] == 0.0 and result["pvalue"] == 1.0
