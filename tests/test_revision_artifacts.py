from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_review_triage_covers_all_reviewers_and_evidence():
    text = (ROOT / "docs/revision/review-triage.md").read_text(encoding="utf-8")
    for section in ("## Summary", "## Reviewer 1", "## Reviewer 2", "## Reviewer 3",
                    "## Additional audit findings", "## Verified audit evidence"):
        assert section in text
    for rid in ("R1.1", "R2.1", "R3.1"):
        assert rid in text
    for token in ("200", "40", "144", "36", "20,736", "1,296", "6.84", "13.72",
                  "validation", "test", "OpenNAS", "BenchENAS", "psoCNN", "Deligkaris",
                  "EvoXBench", "PlatEMO", "NASLib", "NAS-Bench-Suite", "NNI"):
        assert token in text, token
