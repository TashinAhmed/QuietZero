"""Microbenchmark of optimizer generate/update overhead."""

from __future__ import annotations

import random
import time

import numpy as np

from .config import create_optimizer


def measure_optimizer_overhead(
    method: str,
    search_space: dict,
    budget: int = 100,
    population: int = 10,
    repeats: int = 3,
    seed: int = 0,
) -> dict:
    """Time optimizer generate/update calls for ``budget`` evaluations."""
    budget = int(budget)
    population = int(population)
    repeats = int(repeats)

    times = []
    call_counts = []
    for repeat in range(repeats):
        repeat_seed = int(seed) + repeat
        random.seed(repeat_seed)
        np.random.seed(repeat_seed)
        optimizer = create_optimizer(method, search_space, budget, population)

        calls = 0
        start = time.perf_counter()
        while not optimizer.is_finished() and calls < budget:
            agent_id, _topology, state = optimizer.generate_topology()
            optimizer.update(agent_id, 1.0, state)
            calls += 1
        elapsed = time.perf_counter() - start

        times.append(elapsed)
        call_counts.append(calls)

    calls = int(call_counts[0]) if call_counts else 0
    mean_seconds = float(np.mean(times)) if times else 0.0
    per_eval_seconds = float(mean_seconds / calls) if calls else 0.0

    return {
        "method": method,
        "budget": budget,
        "calls": calls,
        "mean_seconds": mean_seconds,
        "per_eval_seconds": per_eval_seconds,
        "repeats": repeats,
    }
