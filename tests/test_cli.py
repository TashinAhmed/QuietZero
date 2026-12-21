import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from experiments.benchmark import runner
from experiments.benchmark.data import StagedDataset
from experiments.benchmark.runner import run_suite, smoke_datasets


REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeBackend:
    """Minimal backend that returns deterministic rewards without training."""

    def create_model(self, topology, input_shape, output_shape):
        return topology

    def train_model(
        self,
        model,
        dataset,
        batch_size,
        epochs,
        learning_rate=1e-3,
        augment=False,
        seed=None,
        **kwargs,
    ):
        return None

    def evaluate_model(self, model, dataset, batch_size, split="testing"):
        return 0.5


def _make_dataset(seed=0):
    rng = np.random.RandomState(seed)
    return StagedDataset(
        training_examples=rng.rand(8, 1, 8, 8).astype(np.float32),
        training_labels=np.array([0, 1] * 4, dtype=np.int64),
        validation_examples=rng.rand(4, 1, 8, 8).astype(np.float32),
        validation_labels=np.array([0, 1, 0, 1], dtype=np.int64),
        testing_examples=rng.rand(4, 1, 8, 8).astype(np.float32),
        testing_labels=np.array([0, 1, 0, 1], dtype=np.int64),
        input_shape=(1, 8, 8),
    )


def test_cli_help_lists_flags_and_exits_cleanly():
    result = subprocess.run(
        [sys.executable, "-m", "experiments.benchmark.runner", "--help"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, result.stderr
    for flag in (
        "--preset",
        "--output-dir",
        "--datasets",
        "--methods",
        "--seeds",
        "--smoke",
        "--resume",
        "--no-resume",
    ):
        assert flag in result.stdout
    for preset in ("pilot", "core", "full"):
        assert preset in result.stdout
    assert "experiments/results_v2" in result.stdout
    assert "RuntimeWarning" not in result.stderr
    assert "found in sys.modules" not in result.stderr


def test_package_exports_lazy_main():
    import experiments.benchmark as benchmark

    assert callable(benchmark.main)
    result = subprocess.run(
        [sys.executable, "-m", "experiments.benchmark.runner", "--help"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert "RuntimeWarning" not in result.stderr


def test_cli_smoke_run(tmp_path):
    from experiments.benchmark import main

    return_code = main(["--smoke", "--output-dir", str(tmp_path)])
    assert return_code == 0

    summary_path = (
        tmp_path
        / "raw"
        / "pilot"
        / "mnist"
        / "S1"
        / "random"
        / "seed0.summary.json"
    )
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["n_evaluations"] == 5
    assert summary["complete"] is True
    assert summary["budget"] == 5
    assert summary["dataset"] == "mnist"
    assert summary["method"] == "random"
    assert summary["seed"] == 0
    assert summary["search_epochs"] == 1
    assert summary["preset"] == "pilot"


def test_cli_resolves_subsets_and_resume(tmp_path, monkeypatch):
    captured = {}

    def fake_run_suite(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return []

    monkeypatch.setattr(runner, "run_suite", fake_run_suite)
    return_code = runner.main(
        [
            "--preset",
            "core",
            "--output-dir",
            str(tmp_path),
            "--datasets",
            " mnist , cifar10 ",
            "--methods",
            "pso, random",
            "--seeds",
            "0, 2",
            "--no-resume",
        ]
    )
    assert return_code == 0
    assert not captured["args"]
    kwargs = captured["kwargs"]
    assert kwargs["preset_name"] == "core"
    assert Path(kwargs["output_dir"]) == tmp_path
    assert list(kwargs["methods"]) == ["pso", "random"]
    assert kwargs["seeds"] == [0, 2]
    assert list(kwargs["dataset_names"]) == ["mnist", "cifar10"]
    assert kwargs["resume"] is False
    assert kwargs["smoke"] is False


def test_cli_defaults(tmp_path, monkeypatch):
    captured = {}

    def fake_run_suite(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return []

    monkeypatch.setattr(runner, "run_suite", fake_run_suite)
    assert runner.main(["--output-dir", str(tmp_path)]) == 0
    kwargs = captured["kwargs"]
    assert kwargs["preset_name"] == "core"
    assert kwargs["methods"] is None
    assert kwargs["seeds"] is None
    assert kwargs["dataset_names"] is None
    assert kwargs["resume"] is True
    assert kwargs["smoke"] is False


def test_cli_rejects_invalid_seed_values():
    with pytest.raises(SystemExit) as excinfo:
        runner.main(["--seeds", "0, not-an-int"])
    assert excinfo.value.code == 2


def test_run_suite_filters_dataset_names(tmp_path):
    factory_calls = []

    def factory(name):
        factory_calls.append(name)
        return _FakeBackend()

    preloaded = {
        "mnist": {"search": _make_dataset(0), "final": _make_dataset(1)},
        "fashion_mnist": {
            "search": _make_dataset(2),
            "final": _make_dataset(3),
        },
    }
    summaries = run_suite(
        "core",
        tmp_path,
        datasets=preloaded,
        methods=["random"],
        seeds=[0],
        dataset_names=["fashion_mnist"],
        backend_factory=factory,
    )
    assert [summary["dataset"] for summary in summaries] == ["fashion_mnist"]
    assert factory_calls == ["fashion_mnist"]
    assert summaries[0]["n_evaluations"] == 100
    assert summaries[0]["complete"] is True


def test_run_suite_rejects_dataset_not_in_preset(tmp_path):
    preloaded = {"mnist": {"search": _make_dataset(), "final": _make_dataset()}}
    with pytest.raises(ValueError):
        run_suite(
            "pilot",
            tmp_path,
            datasets=preloaded,
            methods=["random"],
            seeds=[0],
            dataset_names=["cifar10"],
            backend_factory=lambda name: _FakeBackend(),
        )
    assert not (tmp_path / "raw").exists()


def test_run_suite_smoke_ignores_dataset_subset(tmp_path):
    summaries = run_suite(
        "core",
        tmp_path,
        dataset_names=["cifar10"],
        backend_factory=lambda name: _FakeBackend(),
        smoke=True,
        resume=False,
    )
    assert len(summaries) == 1
    assert summaries[0]["dataset"] == "mnist"
    assert summaries[0]["n_evaluations"] == 5
    assert summaries[0]["complete"] is True


def test_smoke_datasets_are_available_without_download():
    data = smoke_datasets()
    assert set(data) == {"mnist"}
    assert set(data["mnist"]) == {"search", "final"}
    assert data["mnist"]["search"].input_shape == (1, 8, 8)


def test_cli_rejects_empty_subset_flags():
    parser = runner._build_parser()
    for flag in ("--datasets", "--methods", "--seeds"):
        with pytest.raises(SystemExit):
            parser.parse_args([flag, ""])


def test_run_suite_rejects_unknown_methods(tmp_path):
    with pytest.raises(ValueError, match="Unknown method"):
        run_suite("pilot", tmp_path, methods=("pso", "not-a-method"))


def test_run_suite_rejects_empty_methods(tmp_path):
    with pytest.raises(ValueError, match="methods subset is empty"):
        run_suite("pilot", tmp_path, methods=())
