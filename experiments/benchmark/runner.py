"""Recording benchmark runner with exact budgets, seeds, logging and resume."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np

from deepswarm.deepswarm import DeepSwarm
from deepswarm.encoding import EncodingSchema

from .config import (
    FULL_METHODS,
    PRESETS,
    S1_SEARCH_SPACE,
    create_optimizer,
    optimizer_settings,
)
from .data import StagedDataset, make_staged_datasets

__all__ = [
    "RecordingBackend",
    "RunSpec",
    "derive_seed",
    "main",
    "run_single",
    "run_suite",
    "smoke_datasets",
]

SEARCH_SPACES = {"S1": S1_SEARCH_SPACE}
AUGMENT_DATASETS = ("cifar10", "cifar100", "svhn")


@dataclass
class RunSpec:
    """Description of a single benchmark search run."""

    dataset: str
    method: str
    seed: int
    budget: int
    space: str = "S1"
    population: int = 10
    preset: str = "core"
    search_epochs: Optional[int] = None


def derive_seed(base_seed: int, call_index: int) -> int:
    """Derive a deterministic per-evaluation uint32 seed."""
    state = np.random.SeedSequence(
        [int(base_seed), int(call_index)]
    ).generate_state(1, dtype=np.uint32)
    return int(state[0])


def _seed_torch(seed: int) -> None:
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(int(seed))


def _seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    _seed_torch(int(seed))


def _git_commit() -> Optional[str]:
    """Current HEAD commit of the repository, or None when unavailable."""
    try:
        import subprocess

        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        commit = result.stdout.strip()
        return commit or None
    except Exception:
        return None


def _package_versions() -> dict:
    """Python and key package versions for run provenance."""
    import platform
    from importlib.metadata import PackageNotFoundError, version

    versions = {"python": platform.python_version()}
    for package in ("torch", "torchvision", "numpy", "scipy", "matplotlib"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def _device() -> str:
    """Torch device used for training, or 'unknown' without torch."""
    try:
        import torch
    except ImportError:
        return "unknown"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _capture_rng_state() -> dict:
    """Snapshot the Python/NumPy/Torch RNG states."""
    state: dict = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }
    try:
        import torch
    except ImportError:
        return state
    state["torch"] = torch.get_rng_state()
    return state


def _restore_rng_state(state: dict) -> None:
    """Restore Python/NumPy/Torch RNG states captured by _capture_rng_state."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch_state = state.get("torch")
    if torch_state is not None:
        import torch

        torch.set_rng_state(torch_state)


def _to_jsonable(value: Any) -> Any:
    """Recursively convert NumPy scalars/arrays into plain JSON-safe values."""
    if value is None or isinstance(value, (bool, str, int, float)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return _to_jsonable(value.tolist())
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_to_jsonable(item) for item in sorted(value, key=repr)]
    return value


def _settings_fingerprint(settings: dict) -> str:
    canonical = json.dumps(
        _to_jsonable(settings), sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as tmp_file:
        json.dump(_to_jsonable(payload), tmp_file, indent=2, sort_keys=True)
        tmp_file.flush()
    os.replace(tmp_path, path)


class RecordingBackend:
    """Wrap a backend to seed each training attempt and log evaluation records."""

    def __init__(
        self,
        base_backend: Any,
        base_seed: int,
        eval_logger: Optional[Callable[[dict], None]] = None,
        split: str = "validation",
        learning_rate: float = 1e-3,
        augment: bool = False,
    ):
        self.base_backend = base_backend
        self.base_seed = int(base_seed)
        self.eval_logger = eval_logger
        self.split = split
        self.learning_rate = float(learning_rate)
        self.augment = bool(augment)
        self.call_index = 0
        self.records: list[dict] = []
        self._rewards: list[float] = []
        self._pending_topology: Any = None
        self._pending_seed: Optional[int] = None
        self._pending_train_seconds: float = 0.0
        self._pending_eval_seconds: float = 0.0

    @property
    def calls(self) -> int:
        return self.call_index

    @property
    def rewards(self) -> list[float]:
        return self._rewards

    def create_model(self, topology, input_shape, output_shape):
        self._pending_topology = _to_jsonable(topology)
        self._pending_seed = None
        self._pending_train_seconds = 0.0
        self._pending_eval_seconds = 0.0
        # DeepSwarm evaluates create_model immediately before train_model for
        # each counted evaluation, so weight initialization must use the same
        # derived per-evaluation seed as the upcoming training call
        # (call_index + 1 is the index train_model will assign). Seeding is
        # scoped: the caller's RNG streams are restored afterwards so the
        # optimizer's stochastic trajectory stays on its own stream.
        model_seed = derive_seed(self.base_seed, self.call_index + 1)
        rng_state = _capture_rng_state()
        try:
            _seed_everything(model_seed)
            return self.base_backend.create_model(topology, input_shape, output_shape)
        finally:
            _restore_rng_state(rng_state)

    def train_model(self, model, dataset, batch_size, epochs, **kwargs):
        self.call_index += 1
        seed = derive_seed(self.base_seed, self.call_index)
        rng_state = _capture_rng_state()
        try:
            _seed_everything(seed)
            start = time.perf_counter()
            self.base_backend.train_model(
                model,
                dataset,
                batch_size=batch_size,
                epochs=epochs,
                learning_rate=self.learning_rate,
                augment=self.augment,
                seed=seed,
            )
            self._pending_train_seconds = time.perf_counter() - start
        finally:
            _restore_rng_state(rng_state)
        self._pending_seed = seed

    def evaluate_model(self, model, dataset, batch_size, split=None):
        start = time.perf_counter()
        reward = float(
            self.base_backend.evaluate_model(
                model, dataset, batch_size, split=self.split
            )
        )
        self._pending_eval_seconds = time.perf_counter() - start
        record = {
            "evaluation": self.call_index,
            "topology": self._pending_topology,
            "reward": reward,
            "train_seconds": self._pending_train_seconds,
            "eval_seconds": self._pending_eval_seconds,
            "seed": self._pending_seed,
        }
        self.records.append(record)
        self._rewards.append(reward)
        if self.eval_logger is not None:
            self.eval_logger(record)
        return reward


def _default_base_backend() -> Any:
    import torch
    from deepswarm.model import PyTorchBackend

    return PyTorchBackend(gpus=1 if torch.cuda.is_available() else 0)


def run_single(
    spec: RunSpec,
    datasets: dict,
    output_dir: Path | str,
    backend: Any = None,
    resume: bool = True,
) -> dict:
    """Run one search spec, streaming JSONL records and an atomic summary."""
    output_root = Path(output_dir)
    run_dir = (
        output_root / "raw" / spec.preset / spec.dataset / spec.space / spec.method
    )
    records_path = run_dir / f"seed{int(spec.seed)}.jsonl"
    summary_path = run_dir / f"seed{int(spec.seed)}.summary.json"

    if spec.space not in SEARCH_SPACES:
        raise ValueError(f"Unknown search space: {spec.space!r}")
    search_space = SEARCH_SPACES[spec.space]
    schema = EncodingSchema(search_space)

    preset = PRESETS.get(spec.preset)
    if preset is None:
        raise ValueError(f"Unknown preset: {spec.preset!r}")
    if spec.search_epochs is not None:
        search_epochs = int(spec.search_epochs)
    else:
        search_epochs = int(preset.search_epochs)
    settings_fingerprint = _settings_fingerprint(
        optimizer_settings(
            spec.method, schema.search_space, spec.budget, spec.population
        )
    )

    if resume and summary_path.exists():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = None
        if isinstance(existing, dict) and existing.get("complete") is True:
            expected = {
                "dataset": spec.dataset,
                "space": spec.space,
                "method": spec.method,
                "seed": int(spec.seed),
                "budget": int(spec.budget),
                "population": int(spec.population),
                "preset": spec.preset,
                "search_epochs": search_epochs,
                "settings_fingerprint": settings_fingerprint,
            }
            if all(existing.get(key) == value for key, value in expected.items()):
                return existing

    run_dir.mkdir(parents=True, exist_ok=True)

    _seed_everything(spec.seed)
    optimizer = create_optimizer(
        spec.method, schema.search_space, spec.budget, spec.population
    )
    base_backend = backend if backend is not None else _default_base_backend()
    augment = spec.dataset in AUGMENT_DATASETS
    search_dataset = datasets["search"]

    # A rerun invalidates any previous summary first so an interrupted rerun
    # cannot leave a stale complete summary paired with truncated records.
    summary_path.unlink(missing_ok=True)
    with open(records_path, "w", encoding="utf-8") as log_file:

        def jsonl_writer(record: dict) -> None:
            log_file.write(
                json.dumps(_to_jsonable(record), sort_keys=True) + "\n"
            )
            log_file.flush()

        recording_backend = RecordingBackend(
            base_backend,
            base_seed=spec.seed,
            eval_logger=jsonl_writer,
            split="validation",
            learning_rate=1e-3,
            augment=augment,
        )
        swarm = DeepSwarm(
            backend=recording_backend,
            optimizer=optimizer,
            settings={"training": {"batch_size": 128, "epochs": search_epochs}},
        )
        start = time.perf_counter()
        best_topology, best_reward = swarm.find_architecture(
            dataset=search_dataset, max_evaluations=spec.budget
        )
        wall_seconds = time.perf_counter() - start
        n_evaluations = int(swarm.evaluation_count)
        calls = int(recording_backend.calls)

    if calls != spec.budget:
        raise RuntimeError(
            f"Expected {spec.budget} training calls, got {calls}"
        )
    if n_evaluations != spec.budget:
        raise RuntimeError(
            f"Expected {spec.budget} evaluations, got {n_evaluations}"
        )
    if len(recording_backend.records) != spec.budget:
        raise RuntimeError(
            f"Expected {spec.budget} recorded evaluations, "
            f"got {len(recording_backend.records)}"
        )

    summary = {
        "dataset": spec.dataset,
        "space": spec.space,
        "method": spec.method,
        "seed": int(spec.seed),
        "budget": int(spec.budget),
        "population": int(spec.population),
        "preset": spec.preset,
        "search_epochs": search_epochs,
        "best_reward": float(best_reward),
        "validation_best": float(best_reward),
        "n_evaluations": n_evaluations,
        "complete": True,
        "wall_seconds": float(wall_seconds),
        "records_path": str(records_path),
        "optimizer_class": type(optimizer).__name__,
        "settings_fingerprint": settings_fingerprint,
        "git_commit": _git_commit(),
        "package_versions": _package_versions(),
        "device": _device(),
        "rewards": [float(value) for value in recording_backend.rewards],
        "best_topology": _to_jsonable(best_topology),
    }
    _write_json_atomic(summary_path, summary)
    return summary


def _default_dataset_loader(name: str) -> dict:
    return make_staged_datasets(name, root="./data", seed=0)


def _default_backend_factory(dataset_name: str) -> Any:
    return _default_base_backend()


def _synthetic_staged(seed: int) -> StagedDataset:
    rng = np.random.RandomState(int(seed))

    def make_split(count: int) -> tuple[np.ndarray, np.ndarray]:
        examples = rng.rand(count, 1, 8, 8).astype(np.float32)
        labels = (np.arange(count, dtype=np.int64) % 2).astype(np.int64)
        return examples, labels

    train_x, train_y = make_split(16)
    val_x, val_y = make_split(8)
    test_x, test_y = make_split(8)
    return StagedDataset(
        training_examples=train_x,
        training_labels=train_y,
        validation_examples=val_x,
        validation_labels=val_y,
        testing_examples=test_x,
        testing_labels=test_y,
        input_shape=(1, 8, 8),
    )


def smoke_datasets() -> dict:
    """Deterministic tiny synthetic datasets for smoke runs (no downloads)."""
    return {
        "mnist": {
            "search": _synthetic_staged(0),
            "final": _synthetic_staged(1),
        }
    }


def run_suite(
    preset_name: str,
    output_dir: Path | str,
    datasets: Optional[dict] = None,
    methods: Optional[Iterable[str]] = None,
    seeds: Optional[Iterable[int]] = None,
    dataset_loader: Optional[Callable[[str], dict]] = None,
    backend_factory: Optional[Callable[[str], Any]] = None,
    resume: bool = True,
    smoke: bool = False,
    dataset_names: Optional[Iterable[str]] = None,
) -> list[dict]:
    """Run all method/dataset/seed combinations for a preset."""
    if smoke:
        effective_preset_name = "pilot"
        preset = PRESETS[effective_preset_name]
        run_methods = ("random",)
        run_dataset_names = ("mnist",)
        run_seeds = (0,)
        budget = 5
        preloaded = smoke_datasets()
        search_epochs_override: Optional[int] = 1
    else:
        if preset_name not in PRESETS:
            raise ValueError(f"Unknown preset: {preset_name!r}")
        effective_preset_name = preset_name
        preset = PRESETS[preset_name]
        run_methods = (
            tuple(methods) if methods is not None else tuple(preset.methods)
        )
        run_dataset_names = tuple(preset.datasets)
        if dataset_names is not None:
            requested_datasets = tuple(dataset_names)
            invalid_datasets = [
                name
                for name in requested_datasets
                if name not in preset.datasets
            ]
            if invalid_datasets:
                raise ValueError(
                    f"Unknown dataset(s) for preset {preset_name!r}: "
                    f"{invalid_datasets}; valid datasets are "
                    f"{tuple(preset.datasets)}"
                )
            requested_set = set(requested_datasets)
            run_dataset_names = tuple(
                name for name in preset.datasets if name in requested_set
            )
        run_seeds = (
            tuple(int(seed) for seed in seeds)
            if seeds is not None
            else tuple(preset.seeds)
        )
        budget = int(preset.budget)
        preloaded = datasets
        search_epochs_override = None

    invalid_methods = [
        method for method in run_methods if method not in set(FULL_METHODS)
    ]
    if invalid_methods:
        raise ValueError(f"Unknown method(s): {invalid_methods!r}")
    if not run_methods:
        raise ValueError("methods subset is empty")

    loader = dataset_loader if dataset_loader is not None else _default_dataset_loader
    factory = (
        backend_factory if backend_factory is not None else _default_backend_factory
    )
    loaded_datasets: dict[str, dict] = {}

    def resolve_dataset(name: str) -> dict:
        if preloaded is not None:
            if name not in preloaded:
                raise KeyError(
                    f"Preloaded datasets missing required dataset {name!r}"
                )
            return preloaded[name]
        if name not in loaded_datasets:
            loaded_datasets[name] = loader(name)
        return loaded_datasets[name]

    summaries: list[dict] = []
    for method in run_methods:
        for dataset_name in run_dataset_names:
            dataset_map = resolve_dataset(dataset_name)
            for seed in run_seeds:
                spec = RunSpec(
                    dataset=dataset_name,
                    space="S1",
                    method=method,
                    seed=int(seed),
                    budget=budget,
                    population=int(preset.population),
                    preset=effective_preset_name,
                    search_epochs=search_epochs_override,
                )
                base_backend = factory(dataset_name)
                summary = run_single(
                    spec,
                    dataset_map,
                    output_dir,
                    backend=base_backend,
                    resume=resume,
                )
                summaries.append(summary)
    return summaries


def _parse_csv(value: str) -> list[str]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise argparse.ArgumentTypeError(
            f"expected a non-empty comma-separated list, got {value!r}"
        )
    return items


def _parse_int_csv(value: str) -> list[int]:
    try:
        return [int(item) for item in _parse_csv(value)]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected comma-separated integers, got {value!r}"
        ) from exc


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.benchmark.runner",
        description="Run the QuietZero architecture-search benchmark.",
    )
    parser.add_argument(
        "--preset",
        choices=("pilot", "core", "full"),
        default="core",
        help="Benchmark preset to run (default: %(default)s).",
    )
    parser.add_argument(
        "--output-dir",
        default="experiments/results_v2",
        metavar="PATH",
        help="Directory for raw logs and summaries (default: %(default)s).",
    )
    parser.add_argument(
        "--datasets",
        type=_parse_csv,
        default=None,
        metavar="NAMES",
        help="Comma-separated dataset subset (ignored with --smoke).",
    )
    parser.add_argument(
        "--methods",
        type=_parse_csv,
        default=None,
        metavar="NAMES",
        help="Comma-separated method subset (ignored with --smoke).",
    )
    parser.add_argument(
        "--seeds",
        type=_parse_int_csv,
        default=None,
        metavar="INTS",
        help="Comma-separated integer seed subset (ignored with --smoke).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Run a tiny synthetic smoke run (random, mnist, seed 0, budget 5, "
            "1 epoch, no download); output_dir is still used."
        ),
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip completed runs with an existing summary (default: enabled).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the benchmark runner."""
    args = _build_parser().parse_args(argv)
    run_suite(
        preset_name=args.preset,
        output_dir=args.output_dir,
        methods=args.methods,
        seeds=args.seeds,
        dataset_names=args.datasets,
        resume=args.resume,
        smoke=args.smoke,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
