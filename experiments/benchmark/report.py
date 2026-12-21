"""Aggregation and CSV reporting for benchmark summary files."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

__all__ = ["load_results", "per_dataset_table", "write_tables"]


def _summary_field(summary: dict, key: str) -> Any:
    value = summary.get(key)
    if value is not None:
        return value
    spec = summary.get("spec")
    if isinstance(spec, dict):
        return spec.get(key)
    return None


def _is_complete(summary: dict) -> bool:
    # Runner summaries carry complete=True. Hand-built summaries without the
    # flag are kept, while explicitly incomplete records are skipped.
    if "complete" in summary and summary.get("complete") is not True:
        return False
    return True


def load_results(results_dir) -> list[dict]:
    """Recursively load completed ``*.summary.json`` files in path order."""
    root = Path(results_dir)
    if not root.exists():
        return []
    summaries: list[dict] = []
    paths = sorted(root.rglob("*.summary.json"), key=lambda path: path.as_posix())
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and payload.get("complete") is True:
            summaries.append(payload)
    return summaries


def _validation_values(summary: dict) -> list[float]:
    value = summary.get("validation_best")
    if value is None:
        value = summary.get("best_reward")
    if value is None:
        return []
    return [float(value)]


def _test_values(summary: dict) -> list[float]:
    """Return at most one scalar test value per summary.

    Each completed search run contributes exactly one value (preferring the
    retraining mean) so table ``n`` counts independent search runs instead of
    pooling multi-seed retraining repetitions.
    """
    mean_value = summary.get("mean_test_accuracy")
    if mean_value is not None and not isinstance(mean_value, (str, bytes, dict)):
        try:
            return [float(mean_value)]
        except (TypeError, ValueError):
            pass
    raw = summary.get("test_accuracies")
    if raw is None or isinstance(raw, (str, bytes, dict)):
        return []
    if isinstance(raw, np.ndarray):
        raw = raw.tolist()
    if isinstance(raw, (list, tuple)):
        values = [float(value) for value in raw]
        return [float(np.mean(values))] if values else []
    try:
        return [float(raw)]
    except (TypeError, ValueError):
        return []


def _group_values(
    summaries: Sequence[dict],
    preset: Optional[str],
    value_getter,
) -> dict[str, dict[str, list[float]]]:
    groups: dict[str, dict[str, list[float]]] = {}
    for summary in summaries:
        if not isinstance(summary, dict) or not _is_complete(summary):
            continue
        if preset is not None and _summary_field(summary, "preset") != preset:
            continue
        dataset = _summary_field(summary, "dataset")
        method = _summary_field(summary, "method")
        if dataset is None or method is None:
            continue
        values = value_getter(summary)
        if not values:
            continue
        groups.setdefault(str(dataset), {}).setdefault(str(method), []).extend(values)
    return groups


def _aggregate(
    groups: dict[str, dict[str, list[float]]],
) -> dict[str, dict[str, dict]]:
    table: dict[str, dict[str, dict]] = {}
    for dataset in sorted(groups):
        methods = groups[dataset]
        table[dataset] = {}
        for method in sorted(methods):
            values = np.asarray(methods[method], dtype=float)
            table[dataset][method] = {
                "n": int(values.size),
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
            }
    return table


def per_dataset_table(
    summaries: Sequence[dict], preset: Optional[str] = None
) -> dict[str, dict[str, dict]]:
    """Aggregate validation best values per dataset and method."""
    groups = _group_values(list(summaries), preset, _validation_values)
    return _aggregate(groups)


def _write_table(path: Path, table: dict[str, dict[str, dict]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["dataset", "method", "n", "mean", "std"])
        for dataset in sorted(table):
            for method in sorted(table[dataset]):
                entry = table[dataset][method]
                writer.writerow(
                    [
                        dataset,
                        method,
                        int(entry["n"]),
                        repr(float(entry["mean"])),
                        repr(float(entry["std"])),
                    ]
                )


def write_tables(
    summaries: Sequence[dict], out_dir, preset: Optional[str] = None
) -> dict[str, Path]:
    """Write per-dataset validation and (when available) test CSV tables.

    ``preset`` optionally restricts aggregation to one preset so pilot/smoke
    results in a shared output directory cannot contaminate core tables.
    """
    summary_list = list(summaries)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    validation_path = out_path / "per_dataset_validation.csv"
    _write_table(
        validation_path,
        per_dataset_table(summary_list, preset=preset),
    )
    paths: dict[str, Path] = {"validation": validation_path}

    test_groups = _group_values(summary_list, preset, _test_values)
    test_table = _aggregate(test_groups)
    if test_table:
        test_path = out_path / "per_dataset_test.csv"
        _write_table(test_path, test_table)
        paths["test"] = test_path

    return paths
