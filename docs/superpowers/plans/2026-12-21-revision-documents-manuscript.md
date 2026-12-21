# Revision Documents and Manuscript Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce the reviewer-facing revision package: a complete review triage, verified venue shortlist, runnable experiment protocol aligned with the benchmark harness, and a rewritten manuscript whose claims match the audited code and whose result cells are explicit, non-fabricated placeholders until the new runs finish.

**Architecture:** Four Markdown documents under `docs/revision/` plus `paper_revised.tex` and `references_revised.tex` in the repository root. The manuscript is restructured around the empirical question from the approved design; the original submission files are left untouched. A single pytest module (`tests/test_revision_artifacts.py`) enforces banned old claims, required sections/citations, LaTeX label/ref/environment consistency, and agreement between the protocol document and `experiments/benchmark/config.py`.

**Tech Stack:** Markdown, LaTeX (article class, natbib, manual `thebibliography`), Python 3.11, pypdf (for re-reading the reviewer PDF), pytest.

**Spec:** `docs/superpowers/specs/2026-12-21-quietzero-revision-design.md`

**Prerequisite:** Execute `docs/superpowers/plans/2026-12-21-framework-benchmark-harness.md` first (at least through Task 10), because Task 3 below and the tests import `experiments/benchmark/config.py` and `deepswarm/encoding.py`, and the manuscript must describe the corrected code rather than the old code.

## Global Constraints

- Original submission files (`paper.tex`, `paper.pdf`, `paper.md`, `paper/`, `experiments/results/results_2026*.json`) are read-only in this plan; never edit or delete them.
- Single author: Tashin Ahmed; repository `https://github.com/TashinAhmed/QuietZero`; MIT license.
- **No fabricated results:** every number, ranking, or interpretation that depends on the new experiments is either a structural constant from the protocol (for example, 20,736 topologies, B = 100) or a visible `\PH{...}` placeholder. No `\PH` may be empty. The Abstract must contain at least one `\PH{...}` for the headline finding.
- Definitions fixed by the approved design: S1 has 12 effective choice dimensions and 20,736 distinct topologies; primary budget B = 100 candidate trainings, population N = 10; datasets `mnist`, `fashion_mnist`, `cifar10`, `cifar100`, `svhn`; search split 10,000 train / 2,000 validation; candidate training 10 epochs, Adam lr 1e-3, batch size 128; final epochs 30 for MNIST/Fashion-MNIST and 50 for CIFAR-10/CIFAR-100/SVHN; seeds 0..9; core preset = 9 swarms + random search; full preset adds regularized evolution and the extensions; tests are never used for selection.
- Optimizer defaults are exactly those in the framework plan's Global Constraints and in `experiments/benchmark/config.py`.
- Citations: every reference entry must be verified against a publisher/DOI page, Crossref, or the official project documentation at execution time; store a DOI or URL in each entry. Do not cite from memory without verification.
- Venue policies change: every venue row records the official policy URL and the access date; only call a route fee-free when the official page says so.
- No LaTeX toolchain is installed locally; compilation is not required in this plan. Consistency is checked by `pytest tests/test_revision_artifacts.py` and by reading the source.
- Target venue is chosen by the author; recommendations in `venue-shortlist.md` are advisory.

## Review Focus

1. **Every reviewer point is triaged, not just the convenient ones.** Each criticism or request from all three reports gets a row with verdict, evidence, and action. Test checks reviewer sections and required evidence tokens exist.
2. **Old compromised results leak into the new manuscript.** Test bans specific old claims/numbers from `paper_revised.tex` and `references_revised.tex`.
3. **Unsupported framework claims return in the rewrite.** Test requires accurate disclosure terms (pickle checkpoints, sequential evaluation, validation-only search) and bans claims that checkpointing is JSON or that parallel evaluation/diversity logging is implemented.
4. **Citations are missing or unverified.** Test requires the nine named comparison works/ecosystems as bibitems and cite keys, requires every bibitem to contain a DOI or URL, and fails on any cited key without a bibitem or any `\ref` without a `\label`.
5. **Protocol document drifts from the harness.** Test imports `experiments/benchmark/config.py` and `EncodingSchema`, then checks S1 size, datasets, presets, B, and named experiment IDs in `new-experiments.md`.
6. **LaTeX source has structural errors** (unbalanced environments, duplicate labels, missing placeholders). Test parses the source after stripping comments and checks environments, labels/refs/citations, and that Results contains placeholders rather than invented numbers.

---

### Task 1: Complete review triage document

**Files:**
- Create: `docs/revision/review-triage.md`
- Test: `tests/test_revision_artifacts.py`

**Interfaces:**
- Consumes: reviewer PDF `SWEVO-D-26-03417-reviews/SWEVO-D-26-03417-reviews.pdf`; verified audit facts in spec §1; extraction command:
  `C:\Users\tashin\AppData\Local\Programs\Python\Python311\python.exe -c "from pypdf import PdfReader; r=PdfReader('SWEVO-D-26-03417-reviews/SWEVO-D-26-03417-reviews.pdf'); [print(f'--- page {i+1} ---\n' + p.extract_text()) for i,p in enumerate(r.pages)]"`
- Produces: a Markdown document with:
  1. Header: manuscript ID `SWEVO-D-26-03417`, title, decision, date, source review PDF path.
  2. `## Summary` table: reviewer, number of distinct points, counts by verdict (`Valid`, `Partly valid`, `Not valid`, `Additional audit finding`).
  3. `## Reviewer 1`, `## Reviewer 2`, `## Reviewer 3` sections. Each distinct criticism/request gets an ID (`R1.1`, `R1.2`, ...; `R2.1`, ...; `R3.1`, ...) and a row: ID | Reviewer point (faithful paraphrase; include a short direct quote when wording matters) | Verdict | Evidence (file:line and/or corrected number) | Revision action (specific plan task, `new-experiments.md` experiment ID, and manuscript section) | Status.
  4. `## Additional audit findings not raised by reviewers` with the same evidence columns for: normalization transforms defined but not applied; backend defaults to CPU; `_parallel_evaluation_step` is sequential; checkpoints are pickle `.pkl` not JSON; TensorBoard logs only reward scalars; no seeding of Python/NumPy/PyTorch; current `run_experiments.py` defaults differ from archived result JSON.
  5. `## Verified audit evidence` section that records, with file/line references from the pre-fix code: ACO 2, ABC 40, FA 200, other six 20 training calls under the paper's `max_iterations=2`; corrected per-call means (~6.84 s ACO, ~13.72 s FA); S1 continuous decoders yielding 144 topology specs / 36 effective networks vs ACO 20,736 specs / 1,296 effective networks; pooling `type` overwrite and skipped pooling in `model.py`; test split used as search reward; single seed and 2-epoch candidate training; missing baselines/comparisons.
- Required reviewer-mapped content (place under the reviewer whose report raised it; if wording differs, map faithfully rather than duplicating): unequal evaluation budgets / false "identical budget" claim; per-evaluation cost arithmetic and FA/ACO cost claim; collapsed/non-common search space, pool overwrite, inactive activations, topology count inconsistency; test set used as validation, single run, weak training/evaluation protocol, missing random-search/human baselines, MNIST 92.5% vs simple CNN ~99%; missing related work and comparisons to BenchENAS, OpenNAS, psoCNN, Deligkaris random search baseline, EvoXBench, PlatEMO, NASLib, NAS-Bench-Suite, NNI; unsupported exploration/diversity claim and no empirical analysis of algorithm differences; fixed-depth/conventional space, small budget, cross-dataset averaging, lack of significance testing and fair-budget rationale; practical value/positioning of the framework. Put any point not actually present in the reports under `Additional audit findings`, not under a reviewer.
- Verdict policy: `Valid` when the review claim is confirmed by code/data; `Partly valid` only when a specific sub-claim is wrong (state which and show the corrected number); `Not valid` only with contrary evidence. No reviewer point may receive a verdict without evidence.

- [ ] **Step 1: Write failing coverage test** in `tests/test_revision_artifacts.py`:

```python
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
```

- [ ] **Step 2: Run test to verify failure** — `pytest tests/test_revision_artifacts.py::test_review_triage_covers_all_reviewers_and_evidence -v`; expect `FileNotFoundError`.
- [ ] **Step 3: Write `docs/revision/review-triage.md`** by re-extracting the PDF and checking every bullet/paragraph against the table. Use the spec §1 numbers and re-open the cited source lines for exact line references; if line numbers shifted in the working tree, cite the file and function/attribute plus the pre-fix commit (`git show HEAD:deepswarm/<file>`) so evidence stays stable. Map each action to a specific deliverable: framework plan Task number(s), `new-experiments.md` experiment E1–E7, and manuscript section label (`sec:framework`, `sec:optimizers`, `sec:protocol`, `sec:results`, `sec:discussion`). Include a closing `## Remaining limitations` list for anything the revision does not claim to solve (for example, no novel operator, no large-scale surrogate benchmark, S2 extension not in core).
- [ ] **Step 4: Run test to verify pass** — `pytest tests/test_revision_artifacts.py::test_review_triage_covers_all_reviewers_and_evidence -v`; expect PASS. Manually verify every row has non-empty evidence and action.
- [ ] **Step 5: Commit** — `git add docs/revision/review-triage.md tests/test_revision_artifacts.py && git commit -m "docs: add reviewer triage with verified audit evidence"`

---

### Task 2: Verified venue shortlist

**Files:**
- Create: `docs/revision/venue-shortlist.md`
- Test: `tests/test_revision_artifacts.py` (add one test)

**Interfaces:**
- Consumes: author constraint (subscription/hybrid route with no mandatory author payment); spec §1 venue note.
- Produces: `docs/revision/venue-shortlist.md` containing:
  1. Header: author constraint, date, rule that only official publisher/journal pages count.
  2. `## Candidates` table with exactly these columns: `Venue | Publisher | Scope fit | Subscription route author fee | Policy URL | Accessed`. Rows to verify/record: Applied Soft Computing (Elsevier), Information Sciences (Elsevier), Knowledge-Based Systems (Elsevier), Engineering Applications of Artificial Intelligence (Elsevier), Evolutionary Computation (MIT Press), Natural Computing (Springer), Applied Intelligence (Springer), Swarm and Evolutionary Computation (Elsevier; note that it is the original submission venue and resubmission requires editorial invitation under its policy). IEEE Transactions on Evolutionary Computation may be added if verified.
  3. `## Ruled out` table listing at least `IEEE Access` and one other gold-open-access venue with the reason (`mandatory APC`), verified from their official pages.
  4. `## Recommendation` with a ranked shortlist and one-line rationale per venue; explicitly leaves the final choice to the author.
  5. `## Verification log` listing each URL fetched, date, and the exact sentence/phrase from the page supporting the fee statement.
- Each candidate row's `Subscription route author fee` must be one of `None (subscription route)` or `Mandatory APC`; only use `None (subscription route)` when the official page explicitly says the subscription option has no publication fee and that open access is optional. Open-access APC amounts may be noted in Scope fit as optional.

- [ ] **Step 1: Write failing test** in `tests/test_revision_artifacts.py`:

```python
import re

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
```

- [ ] **Step 2: Run test to verify failure** — `pytest tests/test_revision_artifacts.py::test_venue_shortlist_schema_and_verified_rows -v`; expect `FileNotFoundError`.
- [ ] **Step 3: Research and write `docs/revision/venue-shortlist.md`** using `webfetch` on each official open-access/author-fee page (not third-party blogs). Prefer exact official pages such as `https://www.elsevier.com/journals/<journal>/<issn>/open-access-options` and MIT Press/Springer journal pages. Record the access date as `YYYY-MM-DD` and preserve the supporting quote in the verification log. If a page cannot be fetched, mark that row `Mandatory APC` if unknown? No—do not guess: leave the venue out of the candidates table and note the access failure in the verification log.
- [ ] **Step 4: Run test to verify pass** — `pytest tests/test_revision_artifacts.py::test_venue_shortlist_schema_and_verified_rows -v`; expect PASS. Re-read the verification log to confirm every candidate row has a matching URL/date/quote.
- [ ] **Step 5: Commit** — `git add docs/revision/venue-shortlist.md tests/test_revision_artifacts.py && git commit -m "docs: add verified subscription-venue shortlist"`

---

### Task 3: Runnable experiment protocol document

**Files:**
- Create: `docs/revision/new-experiments.md`
- Test: `tests/test_revision_artifacts.py` (add protocol/config cross-check test)

**Interfaces:**
- Consumes: spec §5; framework plan Task 4 `experiments/benchmark/config.py` exports (`S1_SEARCH_SPACE`, `DATASETS`, `PRESETS`, `FINAL_EPOCHS`, `SEARCH_METHODS`, `FULL_METHODS`, `METHOD_DEFAULTS`, `HAND_DESIGNED_TOPOLOGY`, `create_optimizer`); `deepswarm.encoding.EncodingSchema`; runner functions `run_single`, `run_suite`, `derive_seed`, `smoke_datasets`; `experiments/benchmark/data.py` (`make_staged_datasets`, `StagedDataset`); `experiments/benchmark/evaluate.py` (`retrain_and_test`, `evaluate_hand_designed`); `experiments/benchmark/landscape.py` (`run_landscape_probes`, `neighbor_choices`); `experiments/benchmark/overhead.py` (`measure_optimizer_overhead`); `experiments/benchmark/metrics.py`, `stats.py`, `report.py`.
- Produces: a complete, runnable-lab protocol with these numbered sections and exact content:
  1. `## 1. Research questions` — RQ1 efficacy over chance (vs random search), RQ2 comparative ranking and reliable pairwise differences, RQ3 mechanism (search dynamics + landscape properties explain dataset-dependent rankings), RQ4 cost at equal evaluations (training vs optimizer-only overhead and anytime quality), RQ5 generality (extra datasets, S2 variable-depth space, budget/population scaling).
  2. `## 2. Harness and commands` — state prerequisite and exact CLI commands that exist after framework plan Task 10: pilot `python -m experiments.benchmark.runner --preset pilot --output-dir experiments/results_v2`; core `... --preset core --output-dir experiments/results_v2`; full `... --preset full ...`; smoke `... --smoke --output-dir <dir>`; optional subset flags `--datasets`, `--methods`, `--seeds`; `--no-resume`. For phases without a CLI subcommand, give exact importable calls in Python code blocks: landscape via `run_landscape_probes` with an evaluator closure that decodes `schema.decode_choices(choices)`, creates a model, trains on `datasets["search"]` with `RecordingBackend` semantics and returns validation accuracy; overhead via `measure_optimizer_overhead(method, S1_SEARCH_SPACE, budget=100, population=10, repeats=3, seed=0)`; final evaluation via `retrain_and_test`/`evaluate_hand_designed`; aggregation via `load_results`, `per_dataset_table`, `write_tables`. Do not invent CLI flags.
  3. `## 3. Search spaces` — S1 full table: skeleton `conv2d, pool2d, conv2d, pool2d, flatten, dense, dense`; per occurrence: conv filters {16,32,64} × kernel {3,5} × activation {relu,tanh}, pool type {max,avg} with fixed size 2, dense units {64,128,256} × activation {relu,tanh}; 12 independent choice dimensions; 20,736 distinct topologies; no dropout or other searched options. S2 variable-depth description as a **secondary extension**: up to 4 conv-pool stages with enable coordinates (at least 2 active), each active stage filters {32,64,128} × kernel {3,5} × activation {relu,tanh} × pool {max,avg}, followed by two dense layers units {128,256,512} × activation {relu,tanh}; state explicitly that the current harness implements only S1 and E5 requires extending `EncodingSchema`/`DynamicNet` and adding tests before it can run; E5 is not part of the `core` or `full` presets until that exists.
  4. `## 4. Datasets, splits and preprocessing` — datasets and input shapes; fixed stratified split with seed 0: select 2,000 validation examples (stratified by class labels) from the official training set, then select 10,000 training examples (stratified) from the remaining training set for `search`; `final` uses the full official training set plus the 2,000 validation examples for training; official test untouched until final evaluation; split indices cached as `.npz` under `experiments/benchmark/.cache/`; normalization per-channel mean/std computed on training data only (search uses search training, final uses final training, test normalized with final training stats); augmentation only for 32×32 RGB datasets (CIFAR-10/100, SVHN): random crop with padding 4 and horizontal flip during training; MNIST/Fashion-MNIST no augmentation.
  5. `## 5. Training and evaluation protocol` — candidate training: Adam lr 1e-3, cross-entropy, batch 128, 10 epochs, validation accuracy reward; deterministic per-evaluation seed `derive_seed(run_seed, evaluation_index)` assigned before each training call; final retraining: epochs per `FINAL_EPOCHS` (30/30/50/50/50) on final training split, same Adam/batch/augmentation, evaluate once on official test per training seed; `core` final-test phase retrains every selected winner once with seed derived from its search seed plus a pre-specified 60-run reliability subset (sorted list of all complete core runs, deterministic permutation with `np.random.RandomState(0)`, first 60) with three seeds each; `full` retrains every winner with three seeds; selection rule before test: for each (method, dataset, seed) select the topology with highest validation reward at B (ties: earliest evaluation index); test evaluations batched after topologies and recipes are frozen; report per-dataset results, never raw cross-dataset means.
  6. `## 6. Optimizer configuration` — table matching `METHOD_DEFAULTS` exactly: ACO ants 10, alpha 1, beta 1, rho 0.1, q 1 (note beta multiplies a uniform heuristic and is inert); PSO swarm 10, inertia 0.7, cognition 1.5, social 1.5, v_max 0.2; ABC colony 10, limit 5; GWO pack 10; WOA population 10, b 1; CS population 10, pa 0.25, beta 1.5; FA population 10, alpha 0.2, beta0 1.0, gamma 1.0; BA population 10, f_min 0, f_max 2, alpha 0.9, gamma 0.9, a0 1.0, r0 0.5; MFO population 10, b 1; regularized evolution population 10, tournament 5, one-coordinate mutation; random search uniform. State no tuning on benchmark datasets; generation horizon = `ceil(B / evals_per_generation)` with N per generation for ACO/PSO/GWO/WOA/CS/FA/BA/MFO and 2N per cycle for ABC, remainder clipped by the exact budget controller; at B=100,N=10 give horizon: 10 generations for single-N methods, 5 cycles for ABC, 100 draws for random search, 100 evaluations for evolution. State all algorithms receive exactly B training calls, verified by `RecordingBackend.calls == B`.
  7. `## 7. Baselines` — uniform random search over the same S1 choice space with same training/split/seed schedule; hand-designed CNN `HAND_DESIGNED_TOPOLOGY` (32-3-relu conv, max pool 2, 64-3-relu conv, max pool 2, flatten, dense 128 relu, dense 128 relu) trained with the final protocol; regularized evolution in `full` preset (and included in E1 only for full; core E1 has 10 methods).
  8. `## 8. Experiment matrix` — table E1–E7 with purpose, factors, size, reviewer mapping as in spec §5.7, with these concrete sizes: E1 core = 10 methods × 5 datasets × 10 seeds × 100 = 50,000 candidate trainings (full = 55,000 with evolution); E2 landscape = per dataset 300 uniform-random architectures + 100 base architectures × 16 neighbours (`run_landscape_probes`, n_random=300, n_base=100); E3 budget/population scaling on CIFAR-10 and Fashion-MNIST, 10 methods, 5 seeds, B ∈ {50,100,200}, selected population settings N ∈ {5,10,20} (full extension); E4 final retraining per core/full rule; E5 S2 on CIFAR-10 and Fashion-MNIST (deferred until S2 support exists); E6 overhead microbenchmark B=100, N=10, 3 repeats, all 9 swarms + both baselines where compatible; E7 platform positioning table (no experiments).
  9. `## 9. Metrics and statistical analysis` — exact definitions: best-so-far validation accuracy, final best validation accuracy at B, normalized improvement over random search at B, AUC of best-so-far, evaluations to reach 95% of hand-designed validation accuracy, final retrained test accuracy; unique fraction, mean pairwise Hamming distance, normalized per-dimension entropy and best-so-far update count computed from E1 JSONL topologies using `metrics.py`; landscape metrics from E2: random fitness quantiles, 1-step neighbour correlation (Pearson and Spearman), roughness = mean |Δfitness| over all 16 single-coordinate neighbours, neutrality fraction (|Δ| ≤ 1e-12), local-optima fraction; cost wall-clock train/eval seconds and optimizer-only overhead; statistics: per-dataset mean/median/std and bootstrap 95% CI, Friedman omnibus across methods per dataset (or aligned-rank across datasets for rank-based summary), pairwise two-sided Wilcoxon signed-rank with Holm correction and Cliff's delta, one-sided Wilcoxon vs random search with win rate, Spearman correlations with permutation p-values for exploratory mechanism analyses; n=10 seeds, no cherry-picking, pre-specify primary outcome = best validation accuracy at B; note final test accuracy is secondary and reported per dataset.
  10. `## 10. Presets, calibration and fallback` — pilot calibration (1 dataset, 2 methods, 3 seeds, B=20, 10 epochs, plus one final retrain timing probe); core and full definitions; timing estimates from spec §5.11 with the caveat that phase-0 replaces them; pre-specified fallback order from spec §5.11: E4 reliability subset 60→30; E2 probes 300+100→200+50; final test on validation-selected subset of top-3 swarm methods + random + hand-designed per dataset (selected from validation before any test evaluation); only then E1 seeds 10→7 for all methods equally. Never reduce B below 50; never use test scores to choose subsets.
  11. `## 11. Recording format and reproducibility` — output layout `{output_dir}/raw/{preset}/{dataset}/{space}/{method}/seed{seed}.jsonl` and `.summary.json`; JSONL record fields (`evaluation`, `topology`, `reward`, `train_seconds`, `eval_seconds`, `seed`); summary fields per plan; resume skips only summaries with `complete: true`; run metadata includes git commit, config fingerprint, package versions, device; `tests` and smoke command; raw data/checkpoints never committed if large; scripts deterministic given seeds.
  12. `## 12. Acceptance criteria` — copy the six acceptance criteria from spec §5.12 and add: protocol document constants match `config.py`; every reported benchmark number traceable to a raw JSONL file; final manuscript placeholders replaced only from generated tables.
- Every constant in the document must match the code: S1 dimension count and size, dataset tuple, presets, budgets, final epochs, optimizer defaults, topology of hand-designed CNN, CLI flags.

- [ ] **Step 1: Write failing cross-check test** in `tests/test_revision_artifacts.py`:

```python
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
```

Also add a separate test that the document explicitly says S2/E5 are not implemented in the current harness:

```python
def test_protocol_is_honest_about_s2_extension():
    text = (ROOT / "docs/revision/new-experiments.md").read_text(encoding="utf-8")
    assert "S2" in text and "E5" in text
    assert "does not implement" in text.lower() or "not implemented" in text.lower()
```

The final-epochs table must use a Markdown row of the form `| mnist | 30 |` for this test to pass.

- [ ] **Step 2: Run tests to verify failure** — `pytest tests/test_revision_artifacts.py -k protocol -v`; expect `FileNotFoundError`.
- [ ] **Step 3: Write `docs/revision/new-experiments.md`** following the Interfaces outline. Before writing, read `experiments/benchmark/config.py`, `runner.py`, `data.py`, `evaluate.py`, `landscape.py`, `overhead.py`, `metrics.py`, `stats.py`, `report.py` and copy exact names and signatures from the implementation; where this plan and the code disagree, the code is authoritative for command/signature names and this plan is authoritative for protocol values—raise a mismatch in the document's `Deviations` note if one is found. Include a final-epochs Markdown table with header `| dataset | final epochs |` and rows `| mnist | 30 |`, etc. Keep the optimizer defaults table rows machine-readable and include each numeric default value.
- [ ] **Step 4: Run tests to verify pass** — `pytest tests/test_revision_artifacts.py -k protocol -v`; expect PASS.
- [ ] **Step 5: Commit** — `git add docs/revision/new-experiments.md tests/test_revision_artifacts.py && git commit -m "docs: add runnable equal-budget experiment protocol"`

---

### Task 4: Revised manuscript scaffold, abstract, introduction

**Files:**
- Create: `paper_revised.tex`
- Test: `tests/test_revision_artifacts.py` (add LaTeX structure/banned-claims tests)

**Interfaces:**
- Consumes: approved design §6 and Global Constraints.
- Produces: a complete LaTeX skeleton in `paper_revised.tex`:
  - Preamble adapted from `paper.tex` (10pt twocolumn article, geometry, fonts, booktabs, tabularx, natbib numbers, hyperref, fancyhdr) with header `Manuscript draft -- QuietZero` and `\newcommand{\PH}[1]{\textcolor{red}{\textbf{[PENDING: #1]}}}`. Include `\graphicspath{{paper/figures/}}` only if needed by actual existing figures; do not include old result figures from `paper/figures/` (they encode rejected results). Use `\input{references_revised.tex}` after the conclusion/availability sections.
  - Title `QuietZero: A Controlled Empirical Study of Swarm-Intelligence Optimizers for Neural Architecture Search`; author Tashin Ahmed; source URL; `\today` or `December 2026`; MIT license note.
  - Abstract: problem, audited framework, equal-budget protocol, what is measured, and honest contribution; **no numeric findings**; include `\PH{one-sentence headline finding from the final per-dataset tables}` and do not mention the rejected submission or old accuracy numbers.
  - `\section{Introduction}\label{sec:intro}`: NAS context, swarm-intelligence appeal, why controlled comparisons are needed, and four numbered contributions: (1) audited open-source framework with shared encoding, faithful model builder, exact budget accounting; (2) pre-specified equal-budget multi-dataset protocol with validation/test isolation, baselines, seeds, nonparametric statistics; (3) empirical characterization of exploration/exploitation and fitness-landscape correlates (pending results); (4) practical guidance and honest limitations; no algorithmic-novelty claim.
  - Full section skeleton with labels in order: `\section{Background and Related Work}\label{sec:related}`, `\section{The QuietZero Framework}\label{sec:framework}`, `\section{The Nine Optimizers}\label{sec:optimizers}`, `\section{Experimental Protocol}\label{sec:protocol}`, `\section{Results}\label{sec:results}`, `\section{Discussion}\label{sec:discussion}`, `\section{Conclusion}\label{sec:conclusion}`, `\section*{Data and Code Availability}`, `\section*{AI-Use Disclosure}`. Each section contains a one-line `\PH{...}`-marked drafting note until its task fills it (for example `\PH{Related work to be completed in Task 5}`); later tasks replace these notes with real prose. The manuscript must never refer to internal task numbers in final prose—tasks replace each note.
- Banned from `paper_revised.tex` and `references_revised.tex` (case-insensitive check after stripping LaTeX comments): `92.5`, `80.2`, `39.6`, `3,456`, `two orders of magnitude`, `27-run`, `20 trainings per search`, `controlled 27`, `JSON checkpoints`, `parallel evaluation` (unless immediately negated—avoid the phrase entirely and say `sequential evaluation`), and old title phrase `A Modular Python Framework for Neural Architecture Search with Nine Swarm-Intelligence Algorithms`.

- [ ] **Step 1: Write failing LaTeX structure test** in `tests/test_revision_artifacts.py`:

```python
import re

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
```

- [ ] **Step 2: Run test to verify failure** — `pytest tests/test_revision_artifacts.py::test_manuscript_skeleton_and_no_old_pilot_claims -v`; expect `FileNotFoundError`.
- [ ] **Step 3: Write `paper_revised.tex` scaffold and `references_revised.tex` placeholder** (Task 5 fills references; to keep the test runnable create `references_revised.tex` containing only `\begin{thebibliography}{99}\end{thebibliography}` and a `% filled in Task 5` comment? No empty-comment dependence: create the real header now and append entries in Task 5). Ensure every `\label` has at least one `\ref` in prose so the test passes; write the Introduction with cross-references to the later sections. Include the accurate availability statement placeholder and AI-use disclosure placeholder. Do not copy old evaluation/results text from `paper.tex`.
- [ ] **Step 4: Run test to verify pass** — `pytest tests/test_revision_artifacts.py::test_manuscript_skeleton_and_no_old_pilot_claims -v`; expect PASS.
- [ ] **Step 5: Commit** — `git add paper_revised.tex references_revised.tex tests/test_revision_artifacts.py && git commit -m "docs: scaffold reframed manuscript and abstract"`

---

### Task 5: Verified references, related work and positioning table

**Files:**
- Modify: `paper_revised.tex` (replace `sec:related` drafting note with full section; add Table `tab:positioning`)
- Modify: `references_revised.tex` (complete bibliography)
- Test: `tests/test_revision_artifacts.py` (add citation/reference tests)

**Interfaces:**
- Consumes: verified venue/reference research; `paper.tex` bibliography for canonical entries (Dorigo & Stützle 2004; Kennedy & Eberhart 1995; Karaboga 2005; Mirjalili et al. 2014; Mirjalili & Lewis 2016; Mirjalili 2015; Yang & Deb 2009; Yang 2010; Yang firefly; Zoph & Le 2018; Real et al. 2019; Liu et al. 2019).
- Produces:
  - `references_revised.tex`: `\begin{thebibliography}{99}\footnotesize\raggedright` with `\bibitem{key}` entries. Required keys and works, all metadata verified during execution (use `\url{...}` for URLs and `\href{https://doi.org/...}{doi:...}` for DOIs; every entry must contain `doi.org` or `http`):
    - `ahmed2026quietzero` (QuietZero repository; author T. Ahmed; 2026; URL).
    - `dorigo2004aco`, `kennedy1995pso`, `karaboga2005abc`, `mirjalili2014gwo`, `mirjalili2016woa`, `mirjalili2015mfo`, `yang2009cs`, `yang2008fa`, `yang2010ba`, `pattio2019deepswarm`.
    - `zoph2018nas`, `real2019amoebanet`, `liu2019darts`.
    - Reviewer-required comparison works: `xie2022benchenas` (Xie et al., IEEE TEVC 2022, doi:10.1109/TEVC.2022.3147526), `lankford2020opennas` (Lankford & Grimes, AICS 2020, `https://ceur-ws.org/Vol-2771/AICS2020_paper_30.pdf`), `fernandes2019psocnn` (Fernandes Junior & Yen, Swarm and Evolutionary Computation 2019, doi:10.1016/j.swevo.2019.05.010), `deligkaris2024random` (Deligkaris, IEEE Access 2024, doi:10.1109/ACCESS.2024.3420870; verify exact title/authors/pages), `evoxbench` (official EvoXBench paper/project page; verify authors, venue/year, DOI/URL), `tian2017platemo` (Tian et al., IEEE Computational Intelligence Magazine 2017, doi:10.1109/MCI.2017.2742868), `naslib2020` (Ruchte et al., NASLib; verify official citation/URL), `nasbenchsuite2022` (NAS-Bench-Suite, verify title/venue/authors/DOI), `nni` (Microsoft NNI official documentation/repository, URL and access date).
  - Related Work section (~1.5–2 columns) with subsections: NAS paradigms and compute cost; swarm-intelligence NAS (psoCNN, BenchENAS, OpenNAS, DeepSwarm, Deligkaris random-search baseline), noting what each optimizes and its evaluation protocol; benchmarking platforms and tools (EvoXBench, PlatEMO, NASLib, NAS-Bench-Suite, NNI), explaining what each is for (tab:positioning reference); positioning paragraph: this paper is an empirical study built on QuietZero and does not claim algorithmic novelty, does not replace surrogate benchmarks, and uses black-box training-based evaluation on a common discrete space.
  - Table `\label{tab:positioning}` (table* or small font in one column) comparing QuietZero with OpenNAS, BenchENAS, psoCNN, Deligkaris baseline, NASLib, NAS-Bench-Suite, NNI, EvoXBench, PlatEMO on: primary focus; number of swarm optimizers exposed through one interface; shared discrete encoding across all optimizers; exact training-call budget accounting; multi-dataset training-based benchmark; surrogate/NAS-benchmark support; open-source availability. Use `Yes`/`No`/`Partial`/`N/A` cells with a citation in the row label or note; add a footnote that entries reflect cited papers/docs/versions at the access date. Do not include claims you cannot verify; drop a column if verification fails for all rows. Do not state or imply that any reviewed system is "worse"; frame differences neutrally.
- Citation verification method: for each DOI, fetch `https://doi.org/<doi>` or `https://api.crossref.org/works/<doi>` (webfetch) and record title/authors/year/venue in the bibitem. For software/tool entries, use the official docs/repo and include `Accessed: YYYY-MM-DD`. Do not invent page numbers; if unknown, omit pages, never fabricate.

- [ ] **Step 1: Write failing citation tests** in `tests/test_revision_artifacts.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify failure** — `pytest tests/test_revision_artifacts.py::test_references_required_verified_and_cited -v`; expect assertion failure on missing bibitem.
- [ ] **Step 3: Verify metadata and write `references_revised.tex`, then write the Related Work section and positioning table in `paper_revised.tex`.** Use `\citep{...}`/`\citet{...}` consistently with natbib. When you discover the correct metadata differs from the key hint above (for example year/author), keep the key name and put the verified metadata in the entry; note the correction in the commit message. Check `tab:positioning` is referenced in prose (`\ref{tab:positioning}`) and has the required label. Remove the `sec:related` drafting note.
- [ ] **Step 4: Run tests to verify pass** — `pytest tests/test_revision_artifacts.py::test_references_required_verified_and_cited tests/test_revision_artifacts.py::test_manuscript_skeleton_and_no_old_pilot_claims -v`; expect PASS.
- [ ] **Step 5: Commit** — `git add paper_revised.tex references_revised.tex tests/test_revision_artifacts.py && git commit -m "docs: add verified references and positioning against NAS systems"`

---

### Task 6: Corrected framework and optimizer sections

**Files:**
- Modify: `paper_revised.tex` (replace `sec:framework` and `sec:optimizers` notes)
- Test: `tests/test_revision_artifacts.py` (add framework-truthfulness test)

**Interfaces:**
- Consumes: corrected code from framework plan Tasks 1–6 (`deepswarm/encoding.py`, `model.py`, `deepswarm.py`, `pso.py`, `ba.py`, `woa.py`, `mfo.py`, `aco.py`, `fa.py`, `abc.py`, `baselines.py`, `experiments/benchmark/config.py`).
- Produces:
  - `sec:framework` with: system overview; `BaseOptimizer` contract (`generate_topology`, `update`, `is_finished`, `get_state`/`set_state`); shared `EncodingSchema` over the 7-node S1 skeleton with per-occurrence dimensions (12 dims, 20,736 topologies, pooling uses `type: pool2d` + separate `pool_type`); model builder honors conv/dense activations and `pool_type` (max/avg) and supports optional dropout nodes; `DeepSwarm.find_architecture(max_evaluations=B)` counts every training call, clips batches to the remaining budget, and records sequential evaluation; checkpoints are Python pickle `.pkl` files (not JSON) holding optimizer state, settings, and evaluation count; TensorBoard (when optional dependency installed) logs only current/best reward scalars, not diversity/complexity metrics; `experiments/benchmark` implements staged data, recording backend, baselines, metrics, landscape probes, overhead microbenchmark. Include a simple TikZ pipeline figure (`fig:pipeline`) with caption accurately labeling sequential evaluation and validation reward.
  - `sec:optimizers`: concise per-algorithm descriptions faithful to the code after fixes; table `tab:optimizer-config` with columns `Method | Reference | Key fixed settings | Evaluations per generation/cycle | Horizon at B=100,N=10`; rows for all nine with defaults from `METHOD_DEFAULTS`; include baseline rows optionally for random search (1 per call, 100 calls) and regularized evolution (1 per call, 100 calls) in a footnote or separate table. Explicit fidelity paragraph/table: ACO's `beta` multiplies a uniform heuristic (`eta = 1`) and therefore has no effect at fixed settings; ACO uses independent per-occurrence pheromone tables, one roulette draw per dimension, and one batched evaporation/deposition per generation; FA uses synchronous generation proposals from cached positions/rewards (N evaluations per generation, no N² training calls); PSO velocity is clipped to `±v_max`; ABC keeps 2N evaluations per cycle and resets abandoned sources to random positions that are evaluated in the next cycle; CS abandons the worst `floor(pa*N)` nests at the end of a generation and resets them to random positions; GWO/WOA linear schedule uses the budget-derived generation horizon; WOA chooses between shrinking-encircling and spiral operator per whale and updates the leader from the best evaluated position; MFO limits flame indexing by `_flame_count`; BA accepts legacy setting aliases. Describe exactly what the code does; if a planned fix was not implemented, describe the actual code and note the deviation in the revision docs instead of claiming the fix.
  - No false infrastructure claims: check text does not say parallel evaluation is implemented, does not say checkpoints are JSON, does not say TensorBoard logs diversity/complexity. State those limitations accurately.
- Every factual statement in these sections must be true of the final code; read the final source before writing.

- [ ] **Step 1: Write failing truthfulness/consistency test** in `tests/test_revision_artifacts.py`:

```python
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
```

- [ ] **Step 2: Run test to verify failure** — `pytest tests/test_revision_artifacts.py::test_framework_and_optimizer_sections_are_accurate -v`; expect assertion failure on missing tokens.
- [ ] **Step 3: Write the two sections** in `paper_revised.tex`, replacing drafting notes, adding `fig:pipeline` (TikZ, no external image) and `tab:optimizer-config`. Read `experiments/benchmark/config.py` and the optimizer source to confirm defaults before filling cells. Remove `\PH{...}` notes from these sections only; leave placeholders in Results/Discussion/Abstract.
- [ ] **Step 4: Run tests to verify pass** — `pytest tests/test_revision_artifacts.py::test_framework_and_optimizer_sections_are_accurate tests/test_revision_artifacts.py::test_manuscript_skeleton_and_no_old_pilot_claims -v`; expect PASS.
- [ ] **Step 5: Commit** — `git add paper_revised.tex tests/test_revision_artifacts.py && git commit -m "docs: describe audited framework and optimizer implementations"`

---

### Task 7: Experimental protocol and threats-to-validity sections

**Files:**
- Modify: `paper_revised.tex` (replace `sec:protocol` drafting note; add `sec:threats` subsection inside Discussion or Protocol; ensure `sec:discussion` references it)
- Test: `tests/test_revision_artifacts.py` (add protocol-manuscript consistency test)

**Interfaces:**
- Consumes: `docs/revision/new-experiments.md` (Task 3), `experiments/benchmark/config.py`.
- Produces:
  - `sec:protocol` with subsections: research questions (RQ1–RQ5); search space table `tab:s1-space` (12 dims / 20,736 topologies) and S2 extension paragraph (explicitly not reported here because the current harness implements only S1; E5 deferred); datasets/splits/normalization/augmentation; search training and final retraining protocols including `core`/`full` presets and 60-run reliability subset; optimizer configurations (`tab:optimizer-config` reference) and exact budget accounting; baselines (uniform random, regularized evolution in full, hand-designed CNN topology in `tab:hand-designed` or inline); experiment matrix table `tab:experiments` E1–E7 with E5 marked deferred; metrics and statistical analysis; compute estimate and pre-specified fallback order; reproducibility (seeds, derive_seed, raw JSONL, resume).
  - `sec:threats` (subsection of Discussion): proxy search split (10k train / 2k val) vs full-data training; fixed 10-epoch candidate budget could favor different architectures than longer training; single-GPU compute and n=10 seeds; test set used once for final models only; S1 fixed depth and activation/channel choices; simplifications in canonical algorithms (cross-reference optimizer fidelity); no surrogate benchmark; exploratory status of mechanism correlations; publication/selection bias mitigated by pre-specification and reporting all seeds.
- Protocol values must match `new-experiments.md` and `config.py`; no results numbers. Keep all result-dependent claims as `\PH{...}`.

- [ ] **Step 1: Write failing test** in `tests/test_revision_artifacts.py`:

```python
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
```

- [ ] **Step 2: Run test to verify failure** — `pytest tests/test_revision_artifacts.py::test_manuscript_protocol_matches_config -v`; expect assertion failure on missing tokens.
- [ ] **Step 3: Write the protocol and threats sections** in `paper_revised.tex`. Use exact numeric formatting (`B = 100`, `10,000`, `2,000`); keep the manuscript prose tight (protocol section ~1.5–2 pages two-column). Replace `sec:protocol` drafting note; add threats subsection and reference it from Introduction/Discussion. Do not write results.
- [ ] **Step 4: Run tests to verify pass** — `pytest tests/test_revision_artifacts.py -k "protocol or skeleton" -v`; expect PASS.
- [ ] **Step 5: Commit** — `git add paper_revised.tex tests/test_revision_artifacts.py && git commit -m "docs: add equal-budget protocol and threats to validity"`

---

### Task 8: Results, discussion, conclusion placeholders

**Files:**
- Modify: `paper_revised.tex` (replace `sec:results`, `sec:discussion`, `sec:conclusion` notes; fill Data and Code Availability and AI-Use Disclosure placeholders with author-reviewable text)
- Test: `tests/test_revision_artifacts.py` (add results-placeholder test)

**Interfaces:**
- Consumes: `docs/revision/new-experiments.md` metrics/experiments; `paper.tex` only for formatting patterns (never results); `experiments/benchmark/report.py` planned CSV outputs.
- Produces:
  - `sec:results` subsections with drafting scaffolds, each with explicit `\PH{...}` table/figure placeholders (no invented numbers, no `\includegraphics` of files that do not exist—use `\fbox{\parbox{...}{\PH{figure: description; source script/table}}}` inside figure environments):
    - `sec:res-quality`: validation accuracy at B per dataset/method table `tab:validation-main` (placeholder cells, rows methods, columns datasets, planned mean ± std over 10 seeds; table caption states core preset, B=100, validation split); best-so-far convergence figure placeholder `fig:curves`; primary comparisons vs random search and Friedman/Wilcoxon table `tab:stats-validation`.
    - `sec:res-behavior`: exploration/exploitation metrics table `tab:behavior` (unique fraction, Hamming distance, entropy, new-best events) and correlation figure `fig:behavior-corr`; every cell `\PH{...}`.
    - `sec:res-landscape`: landscape metrics table `tab:landscape` and landscape-vs-performance analysis figure `fig:landscape-corr` placeholders; E2 probe counts.
    - `sec:res-cost`: wall-clock per evaluation, total search time, optimizer-only overhead table `tab:cost` and figure `fig:cost` placeholders; E6.
    - `sec:res-test`: final held-out test accuracy per dataset/method table `tab:test-main` and hand-designed/random comparison, with core retraining protocol note and reliability subset placeholder.
    - `sec:res-extensions`: explicit placeholder for E3 budget/population scaling, regularized evolution (full preset), and E5 S2 variable-depth extension marked `\PH{E5 deferred: S2 requires extending EncodingSchema and DynamicNet; report only if implemented and run}`.
  - `sec:discussion`: subsections `sec:mechanism` (placeholders tied to measured metrics; no causal language), `sec:limitations` (real limitations plus reference to `sec:threats`), `sec:practical` (when to use which optimizer at B=100, pending results), with `\PH{...}` for every interpretation that depends on results.
  - `sec:conclusion`: summary of framework/protocol contributions and `\PH{two-to-three-sentence result-dependent conclusion from final per-dataset tables}`; no unearned claims.
  - Data and Code Availability: repo URL, MIT license, new benchmark harness path (`experiments/benchmark/`), note that all new results, configs, seeds, raw logs, and analysis scripts are reproducible from the repo, and `\PH{archival DOI/URL to be added after release}` if desired. Do not mention the old results. AI-Use Disclosure: include a neutral, editable statement that AI-assisted tools were used during code auditing/editing/manuscript preparation and that the author verified all content; mark any target-venue-specific wording with `\PH{confirm disclosure wording against target journal policy}`.
- Banned old claims test continues to apply across the whole manuscript.

- [ ] **Step 1: Write failing results-placeholder test** in `tests/test_revision_artifacts.py`:

```python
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
```

- [ ] **Step 2: Run test to verify failure** — `pytest tests/test_revision_artifacts.py::test_results_are_placeholders_not_invented_findings -v`; expect assertion failure on missing labels.
- [ ] **Step 3: Write Results/Discussion/Conclusion scaffolds and availability/disclosure text** in `paper_revised.tex`, replacing drafting notes. Put `\label{...}` on every listed table/figure. Ensure every placeholder is non-empty text describing exactly which table/figure/run will fill it (for example `\PH{Table: mean±std validation accuracy at B=100 over seeds 0--9; generated by report.py}`). For query strip test, no `paper/figures/` path may appear anywhere. Add traces for all labels referenced; every new label referenced at least once in prose or table.
- [ ] **Step 4: Run test to verify pass** — `pytest tests/test_revision_artifacts.py::test_results_are_placeholders_not_invented_findings tests/test_revision_artifacts.py::test_manuscript_skeleton_and_no_old_pilot_claims -v`; expect PASS.
- [ ] **Step 5: Commit** — `git add paper_revised.tex tests/test_revision_artifacts.py && git commit -m "docs: add results and discussion scaffolds with explicit placeholders"`

---

### Task 9: Whole-document LaTeX consistency, revision index and final verification

**Files:**
- Modify: `tests/test_revision_artifacts.py` (add global structure/cross-reference test)
- Create: `docs/revision/README.md`
- Test: `tests/test_revision_artifacts.py`

**Interfaces:**
- Consumes: all files from Tasks 1–8; framework plan deliverables.
- Produces:
  - Whole-document structural test in `tests/test_revision_artifacts.py`:
    - strip comments in both LaTeX files, check balanced `\begin{env}`/`\end{env}` environments with a stack (allow `\begin{...}`/`\end{...}` in either file separately; `thebibliography` only in refs);
    - every `\label{...}` unique across `paper_revised.tex`; every `\ref{...}` and `\eqref{...}` target exists in labels or standard counters (require explicit label for all refs);
    - every `\cite` key exists in bibitems and every bibitem is cited;
    - no `TODO`, `TBD`, or task-number references (`Task [0-9]`) remain in `paper_revised.tex`;
    - all `\PH{` braces balanced (simple scanner) and count >= 20.
  - `docs/revision/README.md`: short index of deliverables with paths and status (`review-triage.md`, `venue-shortlist.md`, `new-experiments.md`, `paper_revised.tex`, `references_revised.tex`, framework plan path, benchmark harness `experiments/benchmark/README.md`), plus `## After the runs` checklist: (1) run pilot calibration; (2) run core/full benchmark; (3) compute behavior/landscape/cost metrics; (4) retrain and evaluate final models; (5) replace every `\PH{...}` from generated tables/figures only; (6) fill Abstract/Method placeholders; (7) re-run `pytest tests/test_revision_artifacts.py` and confirm no banned old claims; (8) update venue cover letter; (9) preserve old pilot artifacts untouched.
  - Final verification: run full revision test file and (if framework plan executed) full `pytest -q`; report results.

- [ ] **Step 1: Write failing global consistency tests** in `tests/test_revision_artifacts.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify failure** — `pytest tests/test_revision_artifacts.py -v`; expect failure on missing README or any structural defect; fix the actual document/source, not the test.
- [ ] **Step 3: Write `docs/revision/README.md`**, then fix any structural issues found in `paper_revised.tex` / `references_revised.tex` (for example add missing `\ref`, unique labels, remove accidental TODO markers, replace task-number notes with real `\PH{...}` text).
- [ ] **Step 4: Run full verification** — `pytest tests/test_revision_artifacts.py -v`; then `pytest -q` (all repo tests); expect PASS. Record the test counts and any skipped tests in the final response.
- [ ] **Step 5: Commit** — `git add docs/revision/README.md tests/test_revision_artifacts.py paper_revised.tex references_revised.tex && git commit -m "docs: add revision index and whole-manuscript consistency tests"`

---

## Plan self-review notes

- Spec §6 deliverables map to: triage Task 1; venue shortlist Task 2; detailed experiment spec Task 3; revised manuscript Tasks 4–8; framework fixes/harness/tests are in the companion framework plan. Spec §6 "software availability" is Task 8; "AI-use disclosure" Task 8. Spec §5.12 acceptance criteria are encoded in `new-experiments.md` Task 3 §12 and tested for constants.
- Spec §7 open items settled in this plan: manuscript keeps original submission files untouched and writes `paper_revised.tex`; transparency about the old pilot lives only in `docs/revision/` and never in the new manuscript; the AI-use disclosure is included with a venue-policy placeholder; final venue remains the author's decision.
- S2/E5 is explicitly documented as unimplemented in the core harness rather than silently claimed; Task 3 test enforces that honesty.
- The manuscript is a results-pending scaffold by design: Tasks 4–8 must not invent numeric findings, and `\PH{...}` counts are enforced. After benchmark runs, a separate results-population pass replaces placeholders from generated tables; that pass is intentionally out of scope here.
- Task 6 synthesizes code behavior from the framework plan; the implementer must read the final code after the framework plan is executed and describe what exists, not what was planned.
