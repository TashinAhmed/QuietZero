import json
import random as py_random
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.benchmark.config import PRESETS
from experiments.benchmark.data import StagedDataset
from experiments.benchmark.runner import (
    RecordingBackend,
    RunSpec,
    derive_seed,
    run_single,
    run_suite,
    smoke_datasets,
)


class FakeBackend:
    """Tiny backend that records calls and returns deterministic rewards."""

    def __init__(self):
        self.create_calls = []
        self.train_calls = []
        self.eval_calls = []

    def create_model(self, topology, input_shape, output_shape):
        self.create_calls.append(
            {
                "topology": topology,
                "input_shape": tuple(input_shape),
                "output_shape": output_shape,
            }
        )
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
        self.train_calls.append(
            {
                "model": model,
                "dataset": dataset,
                "batch_size": batch_size,
                "epochs": epochs,
                "learning_rate": learning_rate,
                "augment": augment,
                "seed": seed,
                "kwargs": kwargs,
            }
        )

    def evaluate_model(self, model, dataset, batch_size, split="testing"):
        if split != "validation":
            raise AssertionError(f"expected validation split, got {split!r}")
        self.eval_calls.append(
            {
                "model": model,
                "dataset": dataset,
                "batch_size": batch_size,
                "split": split,
            }
        )
        return float(len(self.eval_calls) % 10)


class ExplodingBackend:
    def create_model(self, *args, **kwargs):
        raise AssertionError("backend should not be called when resuming")

    def train_model(self, *args, **kwargs):
        raise AssertionError("backend should not be called when resuming")

    def evaluate_model(self, *args, **kwargs):
        raise AssertionError("backend should not be called when resuming")


class ValidationOnlyDataset:
    """Dataset whose test split explodes if touched during search."""

    def __init__(self, base):
        self.training_examples = base.training_examples
        self.training_labels = base.training_labels
        self.validation_examples = base.validation_examples
        self.validation_labels = base.validation_labels
        self.input_shape = base.input_shape

    @property
    def testing_examples(self):
        raise AssertionError("test split accessed during search")

    @property
    def testing_labels(self):
        raise AssertionError("test split accessed during search")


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


def _read_jsonl(path):
    lines = Path(path).read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(line) for line in lines]


def test_run_single_exact_budget_and_files(tmp_path):
    spec = RunSpec(
        dataset="mnist",
        method="random",
        seed=3,
        budget=10,
        population=10,
        preset="pilot",
    )
    base = FakeBackend()
    summary = run_single(spec, {"search": _make_dataset()}, tmp_path, backend=base)

    run_dir = tmp_path / "raw" / "pilot" / "mnist" / "S1" / "random"
    jsonl_path = run_dir / "seed3.jsonl"
    summary_path = run_dir / "seed3.summary.json"
    assert jsonl_path.exists()
    assert summary_path.exists()

    records = _read_jsonl(jsonl_path)
    assert len(records) == 10
    assert [record["evaluation"] for record in records] == list(range(1, 11))
    for record in records:
        assert set(record) >= {
            "evaluation",
            "topology",
            "reward",
            "train_seconds",
            "eval_seconds",
            "seed",
        }
        assert isinstance(record["topology"], list)
        assert len(record["topology"]) == 7
        assert isinstance(record["reward"], float)
        assert record["train_seconds"] >= 0.0
        assert record["eval_seconds"] >= 0.0

    on_disk = json.loads(summary_path.read_text(encoding="utf-8"))
    assert on_disk == summary
    assert summary["dataset"] == "mnist"
    assert summary["space"] == "S1"
    assert summary["method"] == "random"
    assert summary["seed"] == 3
    assert summary["budget"] == 10
    assert summary["population"] == 10
    assert summary["preset"] == "pilot"
    assert summary["search_epochs"] == PRESETS["pilot"].search_epochs
    expected_rewards = [record["reward"] for record in records]
    assert summary["best_reward"] == pytest.approx(max(expected_rewards))
    assert summary["validation_best"] == pytest.approx(summary["best_reward"])
    assert summary["n_evaluations"] == 10
    assert summary["complete"] is True
    assert summary["wall_seconds"] >= 0.0
    assert Path(summary["records_path"]) == jsonl_path
    assert summary["optimizer_class"] == "RandomSearch"
    assert isinstance(summary["settings_fingerprint"], str)
    assert summary["settings_fingerprint"]
    assert summary["rewards"] == expected_rewards

    assert len(base.train_calls) == 10
    assert all(call["batch_size"] == 128 for call in base.train_calls)
    assert all(
        call["epochs"] == PRESETS["pilot"].search_epochs
        for call in base.train_calls
    )
    assert all(call["learning_rate"] == 1e-3 for call in base.train_calls)
    assert all(call["augment"] is False for call in base.train_calls)
    assert [call["seed"] for call in base.train_calls] == [
        derive_seed(3, index) for index in range(1, 11)
    ]


def test_seed_schedule_reproducible(tmp_path):
    assert derive_seed(42, 3) == derive_seed(42, 3)
    assert isinstance(derive_seed(42, 3), int)
    expected = int(
        np.random.SeedSequence([42, 3]).generate_state(1, dtype=np.uint32)[0]
    )
    assert derive_seed(42, 3) == expected

    spec = RunSpec(dataset="mnist", method="random", seed=7, budget=10, preset="pilot")
    first = run_single(
        spec, {"search": _make_dataset()}, tmp_path / "a", backend=FakeBackend()
    )
    second = run_single(
        spec, {"search": _make_dataset()}, tmp_path / "b", backend=FakeBackend()
    )

    rel = Path("raw") / "pilot" / "mnist" / "S1" / "random" / "seed7.jsonl"
    records_first = _read_jsonl(tmp_path / "a" / rel)
    records_second = _read_jsonl(tmp_path / "b" / rel)
    assert [r["seed"] for r in records_first] == [r["seed"] for r in records_second]
    assert [r["seed"] for r in records_first] == [
        derive_seed(7, index) for index in range(1, 11)
    ]
    assert [r["reward"] for r in records_first] == [
        r["reward"] for r in records_second
    ]
    assert [r["topology"] for r in records_first] == [
        r["topology"] for r in records_second
    ]
    assert first["best_reward"] == second["best_reward"]
    assert first["rewards"] == second["rewards"]
    assert first["settings_fingerprint"] == second["settings_fingerprint"]


def test_resume_skips_completed(tmp_path):
    spec = RunSpec(dataset="mnist", method="random", seed=0, budget=10, preset="pilot")
    first = run_single(
        spec, {"search": _make_dataset()}, tmp_path, backend=FakeBackend()
    )
    again = run_single(
        spec,
        {"search": _make_dataset()},
        tmp_path,
        backend=ExplodingBackend(),
        resume=True,
    )
    assert again == first
    assert again["complete"] is True


def test_runner_uses_validation_only(tmp_path):
    base_dataset = _make_dataset()
    dataset = ValidationOnlyDataset(base_dataset)
    with pytest.raises(AssertionError):
        _ = dataset.testing_examples

    spec = RunSpec(
        dataset="mnist",
        method="random",
        seed=0,
        budget=4,
        preset="pilot",
        search_epochs=1,
    )
    base = FakeBackend()
    summary = run_single(
        spec, {"search": dataset, "final": dataset}, tmp_path, backend=base
    )
    assert summary["complete"] is True
    assert summary["n_evaluations"] == 4
    assert len(base.eval_calls) == 4
    assert all(call["split"] == "validation" for call in base.eval_calls)
    assert len(base.train_calls) == 4
    assert all(call["epochs"] == 1 for call in base.train_calls)
    assert summary["search_epochs"] == 1


def test_recording_backend_supplies_training_kwargs(tmp_path):
    base = FakeBackend()
    logged = []
    recording = RecordingBackend(
        base,
        base_seed=123,
        eval_logger=logged.append,
        split="validation",
        learning_rate=2e-3,
        augment=True,
    )
    topology = [
        {"type": "flatten"},
        {"type": "dense", "units": np.int64(4), "activation": "relu"},
    ]
    model = recording.create_model(topology, (1, 8, 8), 2)
    assert model is topology

    dataset = _make_dataset()
    recording.train_model(model, dataset, batch_size=32, epochs=2)
    reward = recording.evaluate_model(model, dataset, batch_size=32, split="testing")

    assert recording.calls == 1
    assert len(recording.records) == 1
    record = recording.records[0]
    assert logged == [record]
    assert record["evaluation"] == 1
    assert record["topology"] == topology
    assert type(record["topology"][1]["units"]) is int
    assert record["reward"] == reward == recording.rewards[0]
    assert record["seed"] == derive_seed(123, 1)
    assert isinstance(record["seed"], int)
    assert record["train_seconds"] >= 0.0
    assert record["eval_seconds"] >= 0.0
    json.dumps(record)

    call = base.train_calls[0]
    assert call["batch_size"] == 32
    assert call["epochs"] == 2
    assert call["learning_rate"] == 2e-3
    assert call["augment"] is True
    assert call["seed"] == derive_seed(123, 1)
    assert isinstance(call["seed"], int)
    assert base.eval_calls[0]["split"] == "validation"
    assert base.eval_calls[0]["batch_size"] == 32


@pytest.mark.parametrize(
    "dataset_name,expected_augment",
    [("mnist", False), ("cifar10", True)],
)
def test_run_single_augment_flag_and_search_epochs_override(
    tmp_path, dataset_name, expected_augment
):
    spec = RunSpec(
        dataset=dataset_name,
        method="random",
        seed=0,
        budget=2,
        preset="pilot",
        search_epochs=1,
    )
    base = FakeBackend()
    summary = run_single(
        spec, {"search": _make_dataset()}, tmp_path, backend=base
    )
    assert summary["dataset"] == dataset_name
    assert summary["search_epochs"] == 1
    assert summary["n_evaluations"] == 2
    assert len(base.train_calls) == 2
    assert all(call["augment"] is expected_augment for call in base.train_calls)
    assert all(call["epochs"] == 1 for call in base.train_calls)
    summary_path = (
        tmp_path
        / "raw"
        / "pilot"
        / dataset_name
        / "S1"
        / "random"
        / "seed0.summary.json"
    )
    assert summary_path.exists()


def test_smoke_datasets_shapes():
    data = smoke_datasets()
    assert set(data) == {"mnist"}
    staged = data["mnist"]
    assert set(staged) == {"search", "final"}

    for split_name in ("search", "final"):
        dataset = staged[split_name]
        assert isinstance(dataset, StagedDataset)
        assert dataset.input_shape == (1, 8, 8)
        assert dataset.training_examples.shape == (16, 1, 8, 8)
        assert dataset.training_labels.shape == (16,)
        assert dataset.training_labels.dtype == np.int64
        assert np.array_equal(dataset.training_labels, np.arange(16) % 2)
        assert dataset.validation_examples.shape == (8, 1, 8, 8)
        assert dataset.validation_labels.shape == (8,)
        assert np.array_equal(dataset.validation_labels, np.arange(8) % 2)
        assert dataset.testing_examples.shape == (8, 1, 8, 8)
        assert dataset.testing_labels.shape == (8,)
        assert np.array_equal(dataset.testing_labels, np.arange(8) % 2)
        for examples in (
            dataset.training_examples,
            dataset.validation_examples,
            dataset.testing_examples,
        ):
            assert examples.dtype == np.float32
            assert examples.min() >= 0.0
            assert examples.max() <= 1.0
            assert np.isfinite(examples).all()

    again = smoke_datasets()
    for split_name in ("search", "final"):
        for field in (
            "training_examples",
            "training_labels",
            "validation_examples",
            "validation_labels",
            "testing_examples",
            "testing_labels",
        ):
            assert np.array_equal(
                getattr(staged[split_name], field),
                getattr(again["mnist"][split_name], field),
            )


def test_run_suite_smoke_overrides_and_path(tmp_path):
    factory_calls = []

    def factory(name):
        factory_calls.append(name)
        return FakeBackend()

    summaries = run_suite(
        "core",
        tmp_path,
        methods=["pso"],
        seeds=[5, 6],
        backend_factory=factory,
        smoke=True,
        resume=False,
    )
    assert len(summaries) == 1
    summary = summaries[0]
    assert summary["preset"] == "pilot"
    assert summary["dataset"] == "mnist"
    assert summary["space"] == "S1"
    assert summary["method"] == "random"
    assert summary["seed"] == 0
    assert summary["budget"] == 5
    assert summary["population"] == 10
    assert summary["search_epochs"] == 1
    assert summary["n_evaluations"] == 5
    assert summary["complete"] is True
    assert summary["optimizer_class"] == "RandomSearch"
    assert factory_calls == ["mnist"]

    run_dir = tmp_path / "raw" / "pilot" / "mnist" / "S1" / "random"
    summary_path = run_dir / "seed0.summary.json"
    jsonl_path = run_dir / "seed0.jsonl"
    assert summary_path.exists()
    assert json.loads(summary_path.read_text(encoding="utf-8")) == summary
    assert len(_read_jsonl(jsonl_path)) == 5


def test_run_suite_preloaded_datasets_and_overrides(tmp_path):
    def bad_loader(name):
        raise AssertionError(f"loader should not be called for {name}")

    preloaded = {"mnist": {"search": _make_dataset(), "final": _make_dataset()}}
    summaries = run_suite(
        "pilot",
        tmp_path,
        datasets=preloaded,
        methods=["random"],
        seeds=[1],
        dataset_loader=bad_loader,
        backend_factory=lambda name: FakeBackend(),
    )
    assert len(summaries) == 1
    summary = summaries[0]
    assert summary["preset"] == "pilot"
    assert summary["method"] == "random"
    assert summary["seed"] == 1
    assert summary["dataset"] == "mnist"
    assert summary["budget"] == 20
    assert summary["population"] == 10
    assert summary["search_epochs"] == 10
    assert summary["n_evaluations"] == 20
    assert summary["complete"] is True
    assert (
        tmp_path
        / "raw"
        / "pilot"
        / "mnist"
        / "S1"
        / "random"
        / "seed1.summary.json"
    ).exists()


_SIMPLE_TOPOLOGY = [
    {"type": "conv2d", "filters": 4, "kernel_size": 3, "activation": "relu"},
    {"type": "flatten"},
    {"type": "dense", "units": 4, "activation": "relu"},
]


class TorchInitBackend:
    """Backend that builds real torch models so weight init consumes RNG."""

    def __init__(self):
        self.train_calls = 0

    def create_model(self, topology, input_shape, output_shape):
        from deepswarm.model import DynamicNet

        return DynamicNet(topology, input_shape, output_shape)

    def train_model(self, model, dataset, batch_size, epochs, **kwargs):
        self.train_calls += 1

    def evaluate_model(self, model, dataset, batch_size, split="validation"):
        return 50.0


def _first_weight_at_eval(base_seed, eval_index):
    dataset = _make_dataset()
    backend = RecordingBackend(TorchInitBackend(), base_seed=base_seed)
    for _ in range(eval_index - 1):
        model = backend.create_model(_SIMPLE_TOPOLOGY, (1, 8, 8), 2)
        backend.train_model(model, dataset, batch_size=4, epochs=1)
    model = backend.create_model(_SIMPLE_TOPOLOGY, (1, 8, 8), 2)
    return next(model.parameters()).detach().clone()


def test_model_init_seed_follows_evaluation_index():
    """create_model weights are seeded with the upcoming evaluation's seed."""
    first_eval_a = _first_weight_at_eval(11, 1)
    first_eval_b = _first_weight_at_eval(11, 1)
    second_eval = _first_weight_at_eval(11, 2)
    assert torch.allclose(first_eval_a, first_eval_b)
    assert not torch.allclose(first_eval_a, second_eval)


def test_recording_backend_restores_rng_streams():
    """Per-evaluation seeding must not overwrite the optimizer's RNG streams."""
    dataset = _make_dataset()
    backend = RecordingBackend(FakeBackend(), base_seed=0)
    model = backend.create_model(_SIMPLE_TOPOLOGY, (1, 8, 8), 2)
    py_state = py_random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    backend.train_model(model, dataset, batch_size=4, epochs=1)
    assert py_random.getstate() == py_state
    np_after = np.random.get_state()
    assert np_after[0] == np_state[0]
    assert np_after[2] == np_state[2]
    assert np.array_equal(np_after[1], np_state[1])
    assert torch.equal(torch.get_rng_state(), torch_state)


def test_resume_requires_matching_spec(tmp_path):
    """A completed summary only satisfies a run with the identical spec."""
    datasets = {"search": _make_dataset(), "final": _make_dataset(1)}
    small_spec = RunSpec(
        dataset="mnist", method="random", seed=0, budget=3,
        preset="pilot", search_epochs=1,
    )
    run_single(small_spec, datasets, tmp_path, backend=FakeBackend(), resume=False)
    summary_path = (
        tmp_path / "raw" / "pilot" / "mnist" / "S1" / "random" / "seed0.summary.json"
    )
    small_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert small_summary["budget"] == 3

    # A larger-budget run at the same path must NOT resume from the small one.
    backend = FakeBackend()
    real_spec = RunSpec(
        dataset="mnist", method="random", seed=0, budget=5,
        preset="pilot", search_epochs=10,
    )
    summary = run_single(real_spec, datasets, tmp_path, backend=backend, resume=True)
    assert summary["budget"] == 5
    assert summary["search_epochs"] == 10
    assert summary["n_evaluations"] == 5
    assert len(backend.train_calls) == 5


def test_no_resume_invalidates_stale_summary(tmp_path):
    """resume=False removes the old summary before truncating records."""
    datasets = {"search": _make_dataset(), "final": _make_dataset(1)}
    spec = RunSpec(
        dataset="mnist", method="random", seed=0, budget=3,
        preset="pilot", search_epochs=1,
    )
    run_single(spec, datasets, tmp_path, backend=FakeBackend(), resume=True)
    run_dir = tmp_path / "raw" / "pilot" / "mnist" / "S1" / "random"
    summary_path = run_dir / "seed0.summary.json"
    records_path = run_dir / "seed0.jsonl"
    assert summary_path.exists()

    class InterruptAfterOneBackend(FakeBackend):
        def train_model(self, model, dataset, batch_size, epochs, **kwargs):
            if len(self.train_calls) >= 1:
                # BaseException so DeepSwarm's `except Exception` cannot
                # swallow it; this simulates an interrupted rerun.
                raise SystemExit("interrupted")
            return super().train_model(model, dataset, batch_size, epochs, **kwargs)

    with pytest.raises(SystemExit, match="interrupted"):
        run_single(
            spec, datasets, tmp_path, backend=InterruptAfterOneBackend(), resume=False
        )

    # Stale summary is gone and the records file was truncated/restarted.
    assert not summary_path.exists()
    lines = records_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1


def test_run_single_rejects_unknown_preset(tmp_path):
    datasets = {"search": _make_dataset(), "final": _make_dataset(1)}
    spec = RunSpec(
        dataset="mnist", method="random", seed=0, budget=3,
        preset="nope", search_epochs=1,
    )
    with pytest.raises(ValueError, match="Unknown preset"):
        run_single(spec, datasets, tmp_path, backend=FakeBackend(), resume=True)


def test_summary_records_run_metadata(tmp_path):
    """Summaries carry git commit, package versions and device metadata."""
    import platform

    datasets = {"search": _make_dataset(), "final": _make_dataset(1)}
    spec = RunSpec(
        dataset="mnist", method="random", seed=0, budget=3,
        preset="pilot", search_epochs=1,
    )
    summary = run_single(spec, datasets, tmp_path, backend=FakeBackend(), resume=False)
    commit = summary["git_commit"]
    assert commit is None or (isinstance(commit, str) and len(commit) == 40)
    versions = summary["package_versions"]
    assert versions["python"] == platform.python_version()
    assert versions["torch"] is not None and versions["numpy"] is not None
    assert summary["device"] in ("cpu", "cuda")
