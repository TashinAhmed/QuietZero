import csv
import json

import pytest

from experiments.benchmark.report import (
    load_results,
    per_dataset_table,
    write_tables,
)


def _validation_summaries():
    return [
        {
            "dataset": "mnist",
            "method": "pso",
            "preset": "core",
            "seed": 0,
            "validation_best": 0.8,
            "best_reward": 0.8,
            "complete": True,
        },
        {
            "dataset": "mnist",
            "method": "pso",
            "preset": "core",
            "seed": 1,
            "validation_best": 0.9,
            "best_reward": 0.9,
            "complete": True,
        },
        {
            "dataset": "mnist",
            "method": "random",
            "preset": "core",
            "seed": 0,
            "validation_best": 0.6,
            "best_reward": 0.6,
            "complete": True,
        },
        {
            "dataset": "cifar10",
            "method": "pso",
            "preset": "core",
            "seed": 0,
            "validation_best": 0.4,
            "best_reward": 0.4,
            "complete": True,
        },
        {
            "dataset": "cifar10",
            "method": "pso",
            "preset": "core",
            "seed": 1,
            "validation_best": 0.6,
            "best_reward": 0.6,
            "complete": True,
        },
    ]


def test_per_dataset_table_exact_keys_and_aggregation():
    summaries = _validation_summaries()
    table = per_dataset_table(summaries)

    assert set(table.keys()) == {"mnist", "cifar10"}
    assert "mean" not in table
    assert "overall" not in table
    assert list(table.keys()) == sorted(table.keys())

    assert set(table["mnist"].keys()) == {"pso", "random"}
    assert list(table["mnist"].keys()) == sorted(table["mnist"].keys())
    assert set(table["cifar10"].keys()) == {"pso"}

    mnist_pso = table["mnist"]["pso"]
    assert mnist_pso["n"] == 2
    assert isinstance(mnist_pso["n"], int)
    assert mnist_pso["mean"] == pytest.approx(0.85)
    assert mnist_pso["std"] == pytest.approx(0.05)

    mnist_random = table["mnist"]["random"]
    assert mnist_random["n"] == 1
    assert mnist_random["mean"] == pytest.approx(0.6)
    assert mnist_random["std"] == pytest.approx(0.0)

    cifar_pso = table["cifar10"]["pso"]
    assert cifar_pso["n"] == 2
    assert cifar_pso["mean"] == pytest.approx(0.5)
    assert cifar_pso["std"] == pytest.approx(0.1)


def test_per_dataset_table_preset_filter_fallback_and_spec():
    summaries = _validation_summaries() + [
        {
            "dataset": "mnist",
            "method": "pso",
            "preset": "pilot",
            "seed": 0,
            "best_reward": 0.25,
            "complete": True,
        },
        {
            "spec": {
                "dataset": "svhn",
                "method": "aco",
                "preset": "core",
            },
            "validation_best": 0.7,
            "complete": True,
        },
    ]

    pilot = per_dataset_table(summaries, preset="pilot")
    assert set(pilot.keys()) == {"mnist"}
    assert set(pilot["mnist"].keys()) == {"pso"}
    assert pilot["mnist"]["pso"]["n"] == 1
    assert pilot["mnist"]["pso"]["mean"] == pytest.approx(0.25)

    core = per_dataset_table(summaries, preset="core")
    assert set(core.keys()) == {"mnist", "cifar10", "svhn"}
    assert core["svhn"]["aco"]["mean"] == pytest.approx(0.7)


def test_per_dataset_table_skips_incomplete_and_ungroupable():
    summaries = [
        {
            "dataset": "mnist",
            "method": "pso",
            "preset": "core",
            "validation_best": 0.8,
            "complete": True,
        },
        {
            "dataset": "mnist",
            "method": "pso",
            "preset": "core",
            "validation_best": 0.1,
            "complete": False,
        },
        {
            "dataset": "cifar10",
            "method": "pso",
            "preset": "core",
            "validation_best": 0.2,
            "complete": True,
        },
        {
            "dataset": "cifar10",
            "method": "pso",
            "preset": "core",
            "validation_best": 0.9,
            "complete": False,
        },
        {"validation_best": 0.5, "complete": True},
    ]
    table = per_dataset_table(summaries)
    assert set(table.keys()) == {"mnist", "cifar10"}
    assert table["mnist"]["pso"]["n"] == 1
    assert table["mnist"]["pso"]["mean"] == pytest.approx(0.8)
    assert table["cifar10"]["pso"]["n"] == 1
    assert table["cifar10"]["pso"]["mean"] == pytest.approx(0.2)


def test_load_results_recursive_sorted_and_skips_incomplete(tmp_path):
    mnist_dir = tmp_path / "raw" / "core" / "mnist" / "S1" / "pso"
    cifar_dir = tmp_path / "raw" / "core" / "cifar10" / "S1" / "pso"
    mnist_dir.mkdir(parents=True)
    cifar_dir.mkdir(parents=True)

    def write(path, payload):
        path.write_text(json.dumps(payload), encoding="utf-8")

    write(
        mnist_dir / "seed0.summary.json",
        {"dataset": "mnist", "method": "pso", "complete": True},
    )
    write(
        mnist_dir / "seed1.summary.json",
        {"dataset": "mnist", "method": "pso", "complete": False},
    )
    write(
        cifar_dir / "seed0.summary.json",
        {"dataset": "cifar10", "method": "pso", "complete": True},
    )
    write(
        mnist_dir / "seed0.jsonl",
        {"dataset": "mnist", "method": "pso", "complete": True},
    )

    loaded = load_results(tmp_path)
    assert len(loaded) == 2
    # Sorted by path: cifar10 before mnist.
    assert [row["dataset"] for row in loaded] == ["cifar10", "mnist"]
    assert all(row["complete"] is True for row in loaded)


def test_write_tables_validation_csv_only(tmp_path):
    summaries = _validation_summaries()
    out_dir = tmp_path / "tables"
    paths = write_tables(summaries, out_dir)

    assert set(paths.keys()) == {"validation"}
    validation_path = paths["validation"]
    assert validation_path == out_dir / "per_dataset_validation.csv"
    assert validation_path.exists()
    assert not (out_dir / "per_dataset_test.csv").exists()

    with open(validation_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ["dataset", "method", "n", "mean", "std"]
        rows = list(reader)

    assert len(rows) == 3
    assert [(row["dataset"], row["method"]) for row in rows] == [
        ("cifar10", "pso"),
        ("mnist", "pso"),
        ("mnist", "random"),
    ]
    assert all(row["dataset"].lower() not in {"mean", "overall"} for row in rows)
    assert "mean" in rows[0] and rows[0]["mean"] != ""
    by_key = {(row["dataset"], row["method"]): row for row in rows}
    assert int(by_key[("mnist", "pso")]["n"]) == 2
    assert float(by_key[("mnist", "pso")]["mean"]) == pytest.approx(0.85)
    assert float(by_key[("mnist", "pso")]["std"]) == pytest.approx(0.05)
    assert float(by_key[("cifar10", "pso")]["mean"]) == pytest.approx(0.5)

    # Deterministic CSV output.
    other_dir = tmp_path / "tables_again"
    other_paths = write_tables(summaries, other_dir)
    assert other_paths["validation"].read_bytes() == validation_path.read_bytes()


def test_write_tables_test_csv_when_test_fields_present(tmp_path):
    summaries = _validation_summaries()
    summaries.append(
        {
            "dataset": "mnist",
            "method": "pso",
            "preset": "core",
            "seed": 0,
            "validation_best": 0.8,
            "test_accuracies": [0.70, 0.80],
            "mean_test_accuracy": 0.75,
            "complete": True,
        }
    )
    summaries.append(
        {
            "dataset": "mnist",
            "method": "pso",
            "preset": "core",
            "seed": 1,
            "validation_best": 0.9,
            "mean_test_accuracy": 0.90,
            "complete": True,
        }
    )
    summaries.append(
        {
            "dataset": "cifar10",
            "method": "pso",
            "preset": "core",
            "seed": 0,
            "validation_best": 0.4,
            "test_accuracies": [0.50, 0.60],
            "complete": True,
        }
    )

    out_dir = tmp_path / "tables"
    paths = write_tables(summaries, out_dir)
    assert set(paths.keys()) == {"validation", "test"}
    test_path = paths["test"]
    assert test_path == out_dir / "per_dataset_test.csv"
    assert test_path.exists()

    with open(test_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ["dataset", "method", "n", "mean", "std"]
        rows = list(reader)

    assert len(rows) == 2
    assert all(row["dataset"].lower() not in {"mean", "overall"} for row in rows)
    by_key = {(row["dataset"], row["method"]): row for row in rows}

    # One scalar per completed run: the retraining mean is preferred over
    # pooling the per-seed test_accuracies list, so n counts search runs.
    mnist_row = by_key[("mnist", "pso")]
    assert int(mnist_row["n"]) == 2
    assert float(mnist_row["mean"]) == pytest.approx((0.75 + 0.90) / 2)
    assert float(mnist_row["std"]) == pytest.approx(0.075)

    cifar_row = by_key[("cifar10", "pso")]
    assert int(cifar_row["n"]) == 1
    assert float(cifar_row["mean"]) == pytest.approx(0.55)
    assert float(cifar_row["std"]) == pytest.approx(0.0)


def test_write_tables_no_test_csv_without_grouping(tmp_path):
    summaries = [{"mean_test_accuracy": 0.8, "complete": True}]
    paths = write_tables(summaries, tmp_path / "tables")
    assert set(paths.keys()) == {"validation"}
    assert not (tmp_path / "tables" / "per_dataset_test.csv").exists()


def test_write_tables_preset_isolation(tmp_path):
    summaries = [
        {
            "dataset": "mnist",
            "method": "pso",
            "preset": "core",
            "seed": 0,
            "validation_best": 0.8,
            "test_accuracies": [0.7],
            "complete": True,
        },
        {
            # A smoke/pilot run sharing the output directory.
            "dataset": "mnist",
            "method": "pso",
            "preset": "pilot",
            "seed": 0,
            "validation_best": 0.99,
            "test_accuracies": [0.99],
            "complete": True,
        },
    ]
    paths = write_tables(summaries, tmp_path / "out", preset="core")

    with open(paths["validation"], newline="", encoding="utf-8") as handle:
        validation_rows = list(csv.DictReader(handle))
    assert len(validation_rows) == 1
    assert validation_rows[0]["dataset"] == "mnist"
    assert int(validation_rows[0]["n"]) == 1
    assert float(validation_rows[0]["mean"]) == pytest.approx(0.8)

    with open(paths["test"], newline="", encoding="utf-8") as handle:
        test_rows = list(csv.DictReader(handle))
    assert len(test_rows) == 1
    assert float(test_rows[0]["mean"]) == pytest.approx(0.7)
