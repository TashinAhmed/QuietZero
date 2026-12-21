import re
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


def test_venue_shortlist_schema_and_verified_rows():
    text = (ROOT / "docs/revision/venue-shortlist.md").read_text(encoding="utf-8")
    assert "| Venue | Publisher | Scope fit | Subscription route author fee | Policy URL | Accessed |" in text
    row_re = re.compile(r"^\| [^|]+ \| [^|]+ \| [^|]+ \| (None \(subscription route\)|Mandatory APC) \| https?://[^|]+ \| \d{4}-\d{2}-\d{2} \|$", re.M)
    rows = row_re.findall(text)
    assert rows.count("None (subscription route)") >= 5
    for venue in ("Applied Soft Computing", "Information Sciences", "Knowledge-Based Systems"):
        assert venue in text
    assert "Ruled out" in text and "IEEE Access" in text
    assert "Verification log" in text
