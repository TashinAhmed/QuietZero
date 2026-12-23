"""Statistical tests and effect sizes for benchmark comparisons."""

from __future__ import annotations

from itertools import combinations
from typing import Callable, Optional, Sequence

import numpy as np
from scipy import stats as scipy_stats

__all__ = [
    "bootstrap_ci",
    "cliffs_delta",
    "friedman_test",
    "spearman_permutation",
    "wilcoxon_posthoc",
]


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    """Cliff's delta effect size in [-1, 1]; 0.0 if an input is empty."""
    x_arr = np.asarray(list(x), dtype=float)
    y_arr = np.asarray(list(y), dtype=float)
    if x_arr.size == 0 or y_arr.size == 0:
        return 0.0
    greater = int(np.sum(x_arr[:, None] > y_arr[None, :]))
    less = int(np.sum(x_arr[:, None] < y_arr[None, :]))
    return float((greater - less) / (x_arr.size * y_arr.size))


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable = np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Deterministic percentile bootstrap confidence interval."""
    data = np.asarray(list(values), dtype=float)
    if data.size == 0:
        return (0.0, 0.0)
    rng = np.random.RandomState(int(seed))
    n = data.size
    indices = rng.randint(0, n, size=(int(n_boot), n))
    boot = np.asarray(
        [float(statistic(data[index])) for index in indices], dtype=float
    )
    lower_q = float(alpha) / 2.0
    upper_q = 1.0 - lower_q
    lower, upper = np.quantile(boot, [lower_q, upper_q])
    return float(lower), float(upper)


def friedman_test(samples: dict[str, Sequence[float]]) -> dict:
    """Friedman omnibus test across methods with paired blocks."""
    if len(samples) < 3:
        raise ValueError("Friedman test requires at least 3 methods")
    methods = list(samples.keys())
    arrays = [np.asarray(list(samples[method]), dtype=float) for method in methods]
    lengths = {array.size for array in arrays}
    if len(lengths) != 1:
        raise ValueError("All methods must have equal numbers of paired samples")
    n = int(arrays[0].size)
    if n == 0:
        raise ValueError("Friedman test requires at least one block")
    k = len(arrays)

    stacked = np.vstack(arrays)
    if np.all(stacked == stacked[0:1, :]):
        return {"statistic": 0.0, "pvalue": 1.0, "n": n, "k": int(k)}

    try:
        result = scipy_stats.friedmanchisquare(*arrays)
    except ValueError:
        return {"statistic": 0.0, "pvalue": 1.0, "n": n, "k": int(k)}

    statistic = float(result.statistic)
    pvalue = float(result.pvalue)
    if not np.isfinite(statistic):
        statistic = 0.0
    if not np.isfinite(pvalue):
        pvalue = 1.0
    return {"statistic": statistic, "pvalue": pvalue, "n": n, "k": int(k)}


def _holm_adjust(pvalues: Sequence[float]) -> list[float]:
    m = len(pvalues)
    order = sorted(range(m), key=lambda idx: pvalues[idx])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, pvalues[idx] * (m - rank))
        running_max = max(running_max, value)
        adjusted[idx] = running_max
    return adjusted


def wilcoxon_posthoc(
    scores: dict[str, Sequence[float]],
    control: Optional[str] = None,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> list[dict]:
    """Paired Wilcoxon comparisons with Holm-corrected p-values.

    ``alternative`` is forwarded to ``scipy.stats.wilcoxon`` so callers can
    run one-sided tests (e.g. each swarm method vs. random search) in
    addition to the default two-sided pairwise comparisons.
    """
    if not scores:
        raise ValueError("scores must contain at least one method")
    method_names = list(scores.keys())
    arrays: dict[str, np.ndarray] = {}
    for name in method_names:
        array = np.asarray(list(scores[name]), dtype=float)
        if array.size == 0:
            raise ValueError(f"Method {name!r} has no paired scores")
        arrays[name] = array
    lengths = {array.size for array in arrays.values()}
    if len(lengths) != 1:
        raise ValueError("All methods must have equal numbers of paired scores")

    if control is None:
        pairs = list(combinations(method_names, 2))
    else:
        if control not in arrays:
            raise ValueError(f"Unknown control method: {control!r}")
        pairs = [(control, other) for other in method_names if other != control]
    if not pairs:
        return []

    rows: list[dict] = []
    for method_a, method_b in pairs:
        a = arrays[method_a]
        b = arrays[method_b]
        differences = a - b
        if np.all(differences == 0.0):
            statistic = 0.0
            pvalue = 1.0
        else:
            result = scipy_stats.wilcoxon(a, b, alternative=alternative)
            statistic = float(result.statistic)
            pvalue = float(result.pvalue)
            if not np.isfinite(statistic):
                statistic = 0.0
            if not np.isfinite(pvalue):
                pvalue = 1.0
        rows.append(
            {
                "method_a": method_a,
                "method_b": method_b,
                "n": int(a.size),
                "statistic": statistic,
                "pvalue_raw": pvalue,
                "pvalue_holm": pvalue,
                "significant": False,
                "cliffs_delta": cliffs_delta(a, b),
                "win_rate_a": float(np.mean(a > b)),
            }
        )

    adjusted = _holm_adjust([row["pvalue_raw"] for row in rows])
    for row, pvalue_holm in zip(rows, adjusted):
        row["pvalue_holm"] = float(pvalue_holm)
        row["significant"] = bool(pvalue_holm < float(alpha))
    return rows


def spearman_permutation(
    x: Sequence[float],
    y: Sequence[float],
    n_perm: int = 1000,
    seed: int = 0,
) -> dict:
    """Two-sided Spearman correlation with a permutation p-value.

    Pairs are permuted on ``y`` (``n_perm`` shuffles from a seeded
    ``np.random.RandomState``); the p-value is ``(count + 1) / (n_perm + 1)``
    where ``count`` is the number of permutations whose |rho| is at least the
    observed |rho|. Zero-variance or non-finite inputs yield
    ``{"statistic": 0.0, "pvalue": 1.0}`` instead of NaN.
    """
    x_arr = np.asarray(list(x), dtype=float)
    y_arr = np.asarray(list(y), dtype=float)
    if x_arr.size < 2 or y_arr.size < 2:
        raise ValueError("spearman_permutation needs at least 2 paired samples")
    if x_arr.size != y_arr.size:
        raise ValueError("x and y must have equal length")

    # Guard non-finite/zero-variance inputs BEFORE calling scipy to avoid
    # ConstantInputWarning and NaN-poisoned statistics.
    if not (
        np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))
    ) or np.std(x_arr) == 0.0 or np.std(y_arr) == 0.0:
        return {"statistic": 0.0, "pvalue": 1.0, "n_perm": int(n_perm), "n": int(x_arr.size)}
    rho = float(scipy_stats.spearmanr(x_arr, y_arr)[0])
    if not np.isfinite(rho):
        return {"statistic": 0.0, "pvalue": 1.0, "n_perm": int(n_perm), "n": int(x_arr.size)}

    rng = np.random.RandomState(int(seed))
    count = 0
    for _ in range(int(n_perm)):
        permuted = y_arr[rng.permutation(y_arr.size)]
        rho_perm = float(scipy_stats.spearmanr(x_arr, permuted)[0])
        if not np.isfinite(rho_perm):
            continue
        if abs(rho_perm) >= abs(rho) - 1e-12:
            count += 1
    pvalue = (count + 1) / (int(n_perm) + 1)
    return {
        "statistic": rho,
        "pvalue": float(pvalue),
        "n_perm": int(n_perm),
        "n": int(x_arr.size),
    }
