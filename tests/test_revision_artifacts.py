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


LATEX_FILES = ("paper_revised.tex", "references_revised.tex")


def _stripped(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in text.splitlines())


def test_manuscript_skeleton_and_no_old_pilot_claims():
    paper = _stripped("paper_revised.tex")
    refs = _stripped("references_revised.tex")
    for text in (paper, refs):
        for banned in ("92.5", "80.2", "39.6", "3,456", "two orders of magnitude", "27-run",
                       "20 trainings per search", "controlled 27", "JSON checkpoints",
                       "parallel evaluation",
                       "A Modular Python Framework for Neural Architecture Search with Nine Swarm-Intelligence Algorithms"):
            assert banned.lower() not in text.lower(), banned
    for label in ("sec:intro", "sec:related", "sec:framework", "sec:optimizers",
                  "sec:protocol", "sec:results", "sec:discussion", "sec:conclusion"):
        assert f"\\label{{{label}}}" in paper
        assert f"\\ref{{{label}}}" in paper
    assert "\\newcommand{\\PH}[1]" in paper
    assert "\\PH{" in paper and "\\PH{}" not in paper
    assert "QuietZero: A Controlled Empirical Study of Swarm-Intelligence Optimizers for Neural Architecture Search" in paper
    assert "Data and Code Availability" in paper and "AI-Use Disclosure" in paper


REQUIRED_CITE_KEYS = (
    "ahmed2026quietzero", "dorigo2004aco", "kennedy1995pso", "karaboga2005abc",
    "mirjalili2014gwo", "mirjalili2016woa", "mirjalili2015mfo", "yang2009cs",
    "yang2008fa", "yang2010ba", "pattio2019deepswarm", "zoph2018nas",
    "real2019amoebanet", "liu2019darts", "xie2022benchenas", "lankford2020opennas",
    "fernandes2019psocnn", "deligkaris2024random", "evoxbench", "tian2017platemo",
    "naslib2020", "nasbenchsuite2022", "nni",
)

def _cite_keys(paper):
    keys = []
    for match in re.finditer(r"\\cite\w*(?:\[[^\]]*\])*\{([^}]+)\}", paper):
        keys.extend(k.strip() for k in match.group(1).split(","))
    return set(keys)

def _bibitems(refs):
    return dict(re.findall(r"\\bibitem\{([^}]+)\}(.*?)(?=\\bibitem\{|\\end\{thebibliography\})", refs, re.S))

def test_references_required_verified_and_cited():
    paper = _stripped("paper_revised.tex")
    refs = _stripped("references_revised.tex")
    items = _bibitems(refs)
    cited = _cite_keys(paper)
    for key in REQUIRED_CITE_KEYS:
        assert key in items, f"missing bibitem {key}"
        assert key in cited, f"required reference {key} is not cited"
        assert re.search(r"https?://|doi\.org", items[key]), f"no DOI/URL for {key}"
    assert cited <= set(items), f"undefined citations: {sorted(cited - set(items))}"
    assert len(items) == len(re.findall(r"\\bibitem\{", refs))
    assert "tab:positioning" in paper
    for system in ("OpenNAS", "BenchENAS", "psoCNN", "EvoXBench", "PlatEMO",
                   "NASLib", "NAS-Bench-Suite", "NNI"):
        assert system in paper


def test_framework_and_optimizer_sections_are_accurate():
    paper = _stripped("paper_revised.tex")
    for token in ("pickle", "sequential", "20,736", "validation", "EncodingSchema"):
        assert token.lower() in paper.lower(), token
    for label in ("tab:optimizer-config", "fig:pipeline"):
        assert f"\\label{{{label}}}" in paper and f"\\ref{{{label}}}" in paper
    for method in ("aco", "pso", "abc", "gwo", "woa", "cs", "fa", "ba", "mfo"):
        assert method.upper() in paper.upper()
    assert "\\PH{The QuietZero Framework" not in paper
    assert "\\PH{The Nine Optimizers" not in paper
    # accurate infrastructure disclosure
    assert re.search(r"sequential evaluation", paper, re.I)
    assert re.search(r"pickle", paper, re.I)
    assert not re.search(r"checkpoints? (?:are|is) (?:saved as )?json", paper, re.I)


def test_manuscript_protocol_matches_config():
    paper = _stripped("paper_revised.tex")
    from experiments.benchmark.config import PRESETS, FINAL_EPOCHS, SEARCH_METHODS, FULL_METHODS
    for token in ("20,736", "10,000", "2,000", "B = 100", "100 candidate trainings",
                  "validation", "official test", "Friedman", "Wilcoxon", "Holm",
                  "Cliff", "random search", "hand-designed", "core", "full"):
        assert token.lower() in paper.lower(), token
    assert len(SEARCH_METHODS) == 10 and len(FULL_METHODS) == 11
    for dataset in FINAL_EPOCHS:
        assert dataset in paper
    for label in ("tab:s1-space", "tab:experiments"):
        assert f"\\label{{{label}}}" in paper and f"\\ref{{{label}}}" in paper
    assert "\\label{sec:threats}" in paper and "\\ref{sec:threats}" in paper
    assert "not implemented" in paper.lower() or "does not implement" in paper.lower()


def test_results_are_placeholders_not_invented_findings():
    paper = _stripped("paper_revised.tex")
    for label in ("sec:res-quality", "sec:res-behavior", "sec:res-landscape",
                  "sec:res-cost", "sec:res-test", "sec:res-extensions",
                  "tab:validation-main", "tab:stats-validation", "tab:behavior",
                  "tab:landscape", "tab:cost", "tab:test-main", "tab:experiments",
                  "fig:curves", "fig:cost", "sec:threats"):
        assert f"\\label{{{label}}}" in paper, label
    for label in ("sec:res-quality", "sec:res-behavior", "sec:res-landscape",
                  "sec:res-cost", "sec:res-test", "sec:res-extensions"):
        assert f"\\ref{{{label}}}" in paper, label
    assert paper.count("\\PH{") >= 20
    assert "\\PH{}" not in paper
    assert "\\includegraphics" not in paper
    assert "paper/figures/" not in paper
    for heading in ("Data and Code Availability", "AI-Use Disclosure"):
        assert heading in paper
    assert "E5" in paper and "deferred" in paper.lower()


def _check_environments(text):
    stack = []
    for match in re.finditer(r"\\(begin|end)\{([^}]+)\}", text):
        kind, env = match.groups()
        if kind == "begin":
            stack.append(env)
        else:
            assert stack and stack[-1] == env, (env, stack[-5:])
            stack.pop()
    assert not stack, stack

def test_latex_cross_references_and_environments():
    paper = _stripped("paper_revised.tex")
    refs = _stripped("references_revised.tex")
    _check_environments(paper)
    _check_environments(refs)
    labels = re.findall(r"\\label\{([^}]+)\}", paper)
    assert len(labels) == len(set(labels)), "duplicate labels"
    refs_used = set(re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", paper))
    assert refs_used <= set(labels), f"undefined refs: {sorted(refs_used - set(labels))}"
    items = _bibitems(refs)
    cited = _cite_keys(paper)
    assert cited <= set(items), f"undefined cites: {sorted(cited - set(items))}"
    assert set(items) <= cited, f"uncited bibitems: {sorted(set(items) - cited)}"
    assert not re.search(r"\bTODO\b|\bTBD\b|Task \d+", paper)
    assert paper.count("\\PH{}") == 0 and paper.count("\\PH{") >= 20

def test_revision_docs_exist_and_readme_links_all():
    readme = (ROOT / "docs/revision/README.md").read_text(encoding="utf-8")
    for name in ("review-triage.md", "venue-shortlist.md", "new-experiments.md",
                 "paper_revised.tex", "references_revised.tex",
                 "docs/superpowers/plans/2026-12-21-framework-benchmark-harness.md"):
        assert name in readme
    for name in ("review-triage.md", "venue-shortlist.md", "new-experiments.md", "README.md"):
        assert (ROOT / "docs/revision" / name).exists()
    for name in ("paper_revised.tex", "references_revised.tex"):
        assert (ROOT / name).exists()

def test_e2_probe_count_matches_harness():
    """E2 trains every sampled architecture (base included):
    300 random + 100 x (1 + 16) = 2,000 trainings per dataset."""
    protocol = re.sub(r"\s+", " ", (ROOT / "docs/revision/new-experiments.md").read_text(encoding="utf-8"))
    paper = re.sub(r"\s+", " ", _stripped("paper_revised.tex"))
    for text, name in ((protocol, "new-experiments.md"), (paper, "paper_revised.tex")):
        assert "1,900" not in text, f"stale E2 probe count in {name}"
        assert "9,500" not in text, f"stale E2 total in {name}"
        assert "2,000 trainings per dataset" in text, name
