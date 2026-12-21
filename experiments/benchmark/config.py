"""Canonical benchmark configuration for QuietZero."""

import math
from dataclasses import dataclass
from typing import Any, Dict, Tuple

S1_SEARCH_SPACE = {
    "conv2d": {
        "filters": [16, 32, 64],
        "kernel_size": [3, 5],
        "activation": ["relu", "tanh"],
    },
    "pool2d": {
        "pool_size": [2],
        "type": ["max", "avg"],
    },
    "dense": {
        "units": [64, 128, 256],
        "activation": ["relu", "tanh"],
    },
}

ALGORITHMS = ("aco", "pso", "abc", "gwo", "woa", "cs", "fa", "ba", "mfo")
SEARCH_METHODS = ALGORITHMS + ("random",)
FULL_METHODS = SEARCH_METHODS + ("evolution",)

METHOD_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "pso": {"w": 0.7, "c1": 1.5, "c2": 1.5, "v_max": 0.2},
    "abc": {"limit": 5},
    "gwo": {},
    "woa": {"b": 1.0},
    "cs": {"pa": 0.25, "beta": 1.5},
    "fa": {"alpha": 0.2, "beta0": 1.0, "gamma": 1.0},
    "ba": {
        "f_min": 0.0,
        "f_max": 2.0,
        "alpha": 0.9,
        "gamma": 0.9,
        "a0": 1.0,
        "r0": 0.5,
    },
    "mfo": {"b": 1.0},
    "aco": {"alpha": 1.0, "beta": 1.0, "rho": 0.1, "q": 1.0},
}

_POPULATION_KEY = {
    "pso": "swarm_size",
    "abc": "colony_size",
    "gwo": "pack_size",
    "aco": "ant_count",
}

DATASETS = ("mnist", "fashion_mnist", "cifar10", "cifar100", "svhn")


@dataclass(frozen=True)
class Preset:
    name: str
    methods: Tuple[str, ...]
    datasets: Tuple[str, ...]
    seeds: Tuple[int, ...]
    budget: int
    population: int
    search_epochs: int


PRESETS = {
    "pilot": Preset(
        name="pilot",
        methods=("pso", "random"),
        datasets=("mnist",),
        seeds=(0, 1, 2),
        budget=20,
        population=10,
        search_epochs=10,
    ),
    "core": Preset(
        name="core",
        methods=SEARCH_METHODS,
        datasets=DATASETS,
        seeds=tuple(range(10)),
        budget=100,
        population=10,
        search_epochs=10,
    ),
    "full": Preset(
        name="full",
        methods=FULL_METHODS,
        datasets=DATASETS,
        seeds=tuple(range(10)),
        budget=100,
        population=10,
        search_epochs=10,
    ),
}

SEARCH_SPLIT = {"train_per_dataset": 10000, "val_per_dataset": 2000}
FINAL_EPOCHS = {
    "mnist": 30,
    "fashion_mnist": 30,
    "cifar10": 50,
    "cifar100": 50,
    "svhn": 50,
}

HAND_DESIGNED_TOPOLOGY = [
    {"type": "conv2d", "filters": 32, "kernel_size": 3, "activation": "relu"},
    {"type": "pool2d", "pool_type": "max", "pool_size": 2},
    {"type": "conv2d", "filters": 64, "kernel_size": 3, "activation": "relu"},
    {"type": "pool2d", "pool_type": "max", "pool_size": 2},
    {"type": "flatten"},
    {"type": "dense", "units": 128, "activation": "relu"},
    {"type": "dense", "units": 128, "activation": "relu"},
]


def optimizer_settings(
    method: str,
    search_space: dict,
    budget: int,
    population: int = 10,
    **_: Any,
) -> dict:
    """Build canonical optimizer settings for a method and evaluation budget."""
    if method == "random":
        return {"search_space": search_space, "max_iterations": budget}
    if method == "evolution":
        return {
            "search_space": search_space,
            "max_iterations": budget,
            "population_size": population,
            "tournament_size": 5,
        }
    if method not in METHOD_DEFAULTS:
        raise ValueError(f"Unknown optimizer method: {method!r}")

    evals_per_generation = 2 * population if method == "abc" else population
    max_iterations = math.ceil(budget / evals_per_generation)

    settings = dict(METHOD_DEFAULTS[method])
    settings["search_space"] = search_space
    settings["max_iterations"] = max_iterations
    settings[_POPULATION_KEY.get(method, "population_size")] = population
    return settings


def create_optimizer(
    method: str,
    search_space: dict,
    budget: int,
    population: int = 10,
):
    """Instantiate the optimizer for a canonical benchmark method."""
    settings = optimizer_settings(method, search_space, budget, population)
    if method == "random":
        from deepswarm.baselines import RandomSearch

        return RandomSearch(settings)
    if method == "evolution":
        from deepswarm.baselines import RegularizedEvolution

        return RegularizedEvolution(settings)
    if method == "aco":
        from deepswarm.aco import AntColony

        return AntColony(settings)
    if method == "pso":
        from deepswarm.pso import ParticleSwarm

        return ParticleSwarm(settings)
    if method == "abc":
        from deepswarm.abc import ArtificialBeeColony

        return ArtificialBeeColony(settings)
    if method == "gwo":
        from deepswarm.gwo import GreyWolfOptimizer

        return GreyWolfOptimizer(settings)
    if method == "woa":
        from deepswarm.woa import WhaleOptimization

        return WhaleOptimization(settings)
    if method == "cs":
        from deepswarm.cs import CuckooSearch

        return CuckooSearch(settings)
    if method == "fa":
        from deepswarm.fa import FireflyAlgorithm

        return FireflyAlgorithm(settings)
    if method == "ba":
        from deepswarm.ba import BatAlgorithm

        return BatAlgorithm(settings)
    if method == "mfo":
        from deepswarm.mfo import MothFlameOptimizer

        return MothFlameOptimizer(settings)
    raise ValueError(f"Unknown optimizer method: {method!r}")
