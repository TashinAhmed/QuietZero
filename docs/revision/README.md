# Revision documents

Index of the QuietZero revision deliverables. Paths are relative to the repository root.

| Deliverable | Path | Status |
|---|---|---|
| Review triage (all reviewer points with evidence) | `docs/revision/review-triage.md` | Complete |
| Venue shortlist (verified fees and policies) | `docs/revision/venue-shortlist.md` | Complete |
| New experiments protocol (E1–E7, presets, metrics) | `docs/revision/new-experiments.md` | Complete |
| Revised manuscript | `paper_revised.tex` | Complete scaffold — results-pending; `\PH{...}` placeholders are filled only after the runs |
| Revised bibliography | `references_revised.tex` | Complete |
| Framework/benchmark plan | `docs/superpowers/plans/2026-12-21-framework-benchmark-harness.md` | Companion plan |
| Benchmark harness | `experiments/benchmark/README.md` | Implemented with the framework plan |
| This index | `docs/revision/README.md` | Complete |

The original submission files (`paper.tex`, `paper.pdf`, `paper.md`, `paper/`) and the old pilot artifacts under `experiments/results/` are preserved untouched.

## After the runs

1. Run pilot calibration.
2. Run the core/full benchmark.
3. Compute behaviour/landscape/cost metrics.
4. Retrain and evaluate the final models.
5. Replace every `\PH{...}` from generated tables/figures only.
6. Fill the Abstract/Method placeholders.
7. Re-run `pytest tests/test_revision_artifacts.py` and confirm no banned old claims.
8. Update the venue cover letter.
9. Preserve the old pilot artifacts untouched.
