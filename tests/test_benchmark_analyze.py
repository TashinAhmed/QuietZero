"""Tests for the post-run analysis helpers."""

import json

import numpy as np
import pytest

from deepswarm.encoding import EncodingSchema
from experiments.benchmark.analyze import (
    behavior_metrics_from_records,
    export_curves,
    per_run_behavior,
    placeholder_report,
)
from experiments.benchmark.config import S1_SEARCH_SPACE


@pytest.fixture
def schema():
    return EncodingSchema(S1_SEARCH_SPACE)


def _records(schema):
    """Three evaluations with known topologies and rewards."""
    choices = [(0,) * 12, (1,) * 12, (0, 1) * 6]
    records = []
    for i, choice in enumerate(choices):
        records.append(
            {
                "evaluation": i,
                "topology": schema.decode_choices(choice),
                "reward": [1.0, 0.5, 2.0][i],
                "seed": 0,
            }
        )
    return records


def test_behavior_metrics_known_values(schema):
    metrics = behavior_metrics_from_records(_records(schema), schema)
    assert metrics["n_evaluations"] == 3
    # Rewards 1.0, 0.5, 2.0 -> best increases at evaluations 1 and 3.
    assert metrics["best_so_far_updates"] == 2
    assert metrics["best_reward"] == 2.0
    # Three distinct topologies out of three evaluations.
    assert metrics["unique_fraction"] == 1.0
    # T0=all-0, T1=all-1, T2=alternating: distances 12, 6, 6 -> mean 8.0.
    assert metrics["mean_pairwise_hamming"] == pytest.approx(8.0)
    assert 0.0 <= metrics["dimension_entropy"] <= 1.0


def test_behavior_metrics_empty_records(schema):
    metrics = behavior_metrics_from_records([], schema)
    assert metrics["n_evaluations"] == 0
    assert metrics["best_reward"] == 0.0
    assert metrics["best_so_far_updates"] == 0
    assert metrics["unique_fraction"] == 0.0
    assert metrics["mean_pairwise_hamming"] == 0.0
    assert metrics["dimension_entropy"] == 0.0


def test_per_run_behavior_reads_jsonl(tmp_path, schema):
    records = _records(schema)
    run_file = tmp_path / "raw" / "pilot" / "mnist" / "S1" / "random" / "seed0.jsonl"
    run_file.parent.mkdir(parents=True)
    with open(run_file, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    behavior = per_run_behavior([run_file], schema)
    assert set(behavior) == {str(run_file)}
    assert behavior[str(run_file)]["best_so_far_updates"] == 2


def test_export_curves_writes_file(tmp_path, schema):
    run_a = tmp_path / "runs_a.jsonl"
    run_b = tmp_path / "runs_b.jsonl"
    with open(run_a, "w", encoding="utf-8") as handle:
        for record in _records(schema):
            handle.write(json.dumps(record) + "\n")
    with open(run_b, "w", encoding="utf-8") as handle:
        for record in _records(schema):
            handle.write(json.dumps(record) + "\n")
    out = export_curves([run_a, run_b], tmp_path / "figs" / "curves.pdf")
    assert out.exists()
    assert out.stat().st_size > 0


def test_placeholder_report_counts_and_complete_runs(tmp_path):
    paper = tmp_path / "paper.tex"
    paper.write_text(
        "% \\PH{comment placeholder ignored}\n"
        "Abstract: \\PH{headline finding} and \\PH{headline finding}.\n"
        "Table cell: \\PH{mean$\\pm$std validation accuracy}\n"
        "Nested: \\PH{landscape table; see Section~\\ref{sec:res-landscape}}\n"
        "Empty: \\PH{}\n",
        encoding="utf-8",
    )
    results = tmp_path / "results"
    run_dir = results / "raw" / "pilot" / "mnist" / "S1" / "random"
    run_dir.mkdir(parents=True)
    (run_dir / "seed0.summary.json").write_text(
        json.dumps({"complete": True, "budget": 20}), encoding="utf-8"
    )
    (run_dir / "seed1.summary.json").write_text(
        json.dumps({"complete": False}), encoding="utf-8"
    )
    report = placeholder_report(paper, results)
    # The comment placeholder is stripped; duplicates collapse in unique list;
    # one brace-nesting level is supported; empty placeholders are excluded.
    assert report["n_placeholders"] == 4
    assert len(report["unique_placeholders"]) == 3
    assert "headline finding" in report["unique_placeholders"]
    assert any("Section~\\ref{sec:res-landscape}" in p for p in report["unique_placeholders"])
    assert report["n_complete_runs"] == 1
    assert report["complete_runs"] == [str(run_dir / "seed0.summary.json")]
