"""Post-run analysis: behaviour metrics, convergence figures, placeholder report.

The manuscript-update pass consumes this module: run the benchmark harness
first, then use these helpers to generate the per-run behaviour metrics and
convergence figures, and to enumerate the ``\\PH{...}`` placeholders in
``paper_revised.tex`` against the completed runs. Placeholders are replaced
only from these generated outputs (never by hand).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Sequence

from deepswarm.encoding import EncodingSchema

from .metrics import (
    best_so_far,
    dimension_entropy,
    mean_pairwise_hamming,
    unique_fraction,
)

__all__ = [
    "behavior_metrics_from_records",
    "per_run_behavior",
    "export_curves",
    "placeholder_report",
]


def _read_records(path: Path) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def behavior_metrics_from_records(
    records: Sequence[dict], schema: EncodingSchema
) -> dict:
    """Search-dynamics metrics for one run's evaluation records.

    ``records`` are the JSONL dicts written by the recording backend (each
    with at least ``topology`` and ``reward``). ``best_so_far_updates`` counts
    the evaluations at which the running best strictly increases (the first
    evaluation always sets it).
    """
    rewards = [float(record["reward"]) for record in records]
    topologies = [record["topology"] for record in records]
    updates = 0
    best = -float("inf")
    for reward in rewards:
        if reward > best:
            updates += 1
            best = reward
    return {
        "n_evaluations": len(rewards),
        "best_reward": float(max(rewards)) if rewards else 0.0,
        "best_so_far_updates": int(updates),
        "unique_fraction": unique_fraction(topologies, schema),
        "mean_pairwise_hamming": mean_pairwise_hamming(topologies, schema),
        "dimension_entropy": dimension_entropy(topologies, schema),
    }


def per_run_behavior(
    jsonl_paths: Iterable[Path | str], schema: EncodingSchema
) -> dict[str, dict]:
    """Behavior metrics keyed by JSONL path for every given run."""
    out: dict[str, dict] = {}
    for path in jsonl_paths:
        path = Path(path)
        out[str(path)] = behavior_metrics_from_records(_read_records(path), schema)
    return out


def export_curves(
    jsonl_paths: Iterable[Path | str],
    out_path: Path | str,
    title: str = "Best-so-far validation accuracy",
) -> Path:
    """Plot one best-so-far curve per run and save the figure.

    Uses a non-interactive backend so the function is safe inside tests and
    headless runs.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6, 4))
    for path in jsonl_paths:
        path = Path(path)
        curve = best_so_far(
            [float(record["reward"]) for record in _read_records(path)]
        )
        label = f"{path.parent.parent.name}/{path.parent.name}/{path.stem}"
        axis.plot(range(1, len(curve) + 1), curve, linewidth=1.0, label=label)
    axis.set_xlabel("Evaluation")
    axis.set_ylabel("Best-so-far reward (validation accuracy)")
    axis.set_title(title)
    axis.legend(fontsize=6)
    figure.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out)
    plt.close(figure)
    return out


def placeholder_report(
    paper_path: Path | str, results_dir: Path | str
) -> dict:
    """Enumerate manuscript placeholders and completed runs.

    Returns the non-empty ``\\PH{...}`` contents and the list of completed
    ``*.summary.json`` files under ``results_dir``. One level of brace
    nesting is supported (placeholders may contain ``\\ref{...}``); empty
    placeholders are excluded. The manuscript-update pass replaces a
    placeholder only when the artifact that fills it exists in the generated
    outputs.
    """
    text = Path(paper_path).read_text(encoding="utf-8")
    stripped = "\n".join(
        re.sub(r"(?<!\\)%.*$", "", line) for line in text.splitlines()
    )
    placeholders = [
        content
        for content in re.findall(r"\\PH\{((?:[^{}]|\{[^{}]*\})*)\}", stripped)
        if content.strip()
    ]
    results_root = Path(results_dir)
    complete_runs: list[str] = []
    if results_root.exists():
        for path in sorted(results_root.rglob("*.summary.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict) and payload.get("complete") is True:
                complete_runs.append(str(path))
    return {
        "n_placeholders": len(placeholders),
        "unique_placeholders": sorted(set(placeholders)),
        "n_complete_runs": len(complete_runs),
        "complete_runs": complete_runs,
        "results_dir": str(results_root),
    }
