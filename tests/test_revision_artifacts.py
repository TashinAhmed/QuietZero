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


def test_protocol_matches_harness_config():
    text = (ROOT / "docs/revision/new-experiments.md").read_text(encoding="utf-8")
    from deepswarm.encoding import EncodingSchema
    from experiments.benchmark.config import (S1_SEARCH_SPACE, DATASETS, PRESETS,
        FINAL_EPOCHS, METHOD_DEFAULTS, SEARCH_METHODS, FULL_METHODS)
    schema = EncodingSchema(S1_SEARCH_SPACE)
    assert (schema.dimension_count, schema.space_size) == (12, 20736)
    assert "20,736" in text and "12" in text
    for dataset in DATASETS:
        assert dataset in text
    for preset_name, preset in PRESETS.items():
        assert preset_name in text
        assert str(preset.budget) in text
    assert PRESETS["core"].budget == 100 and PRESETS["core"].population == 10
    assert PRESETS["core"].methods == SEARCH_METHODS and len(SEARCH_METHODS) == 10
    assert PRESETS["full"].methods == FULL_METHODS and len(FULL_METHODS) == 11
    for dataset, epochs in FINAL_EPOCHS.items():
        assert f"| {dataset} | {epochs} |" in text
    for method, defaults in METHOD_DEFAULTS.items():
        assert method in text
        for key, value in defaults.items():
            if isinstance(value, (int, float)):
                assert str(value) in text, (method, key, value)
    for exp in ("E1", "E2", "E3", "E4", "E5", "E6", "E7"):
        assert f"### {exp}" in text or f"| {exp} |" in text
    assert "--preset core" in text and "--smoke" in text
    assert "10,000" in text and "2,000" in text


def test_protocol_is_honest_about_s2_extension():
    text = (ROOT / "docs/revision/new-experiments.md").read_text(encoding="utf-8")
    assert "S2" in text and "E5" in text
    assert "does not implement" in text.lower() or "not implemented" in text.lower()
