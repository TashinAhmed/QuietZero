# Review triage - SWEVO-D-26-03417

| Field | Value |
|---|---|
| Manuscript ID | SWEVO-D-26-03417 |
| Title | QuietZero: A Modular Python Framework for Neural Architecture Search with Nine Swarm-Intelligence Algorithms |
| Venue / decision | Swarm and Evolutionary Computation - rejected |
| Reviews dated | Reviewer 1: 22/11/2026; Reviewer 2: 07/12/2026; Reviewer 3: 13/12/2026 |
| Triage compiled | 2026-12-21 |
| Source review PDF | `SWEVO-D-26-03417-reviews/SWEVO-D-26-03417-reviews.pdf` (4 pages, extracted with pypdf; untracked provenance file in the original repository) |
| Evidence baseline | Pre-fix commit `0e8fdbe` on `main`. All `file:line` citations are `git show 0e8fdbe:<file>` unless stated otherwise. The current worktree (framework fixes through commit `c740ce3`, plus follow-up housekeeping) contains the fixes, so line numbers there may differ. |

This document triages every distinct point in the three reviewer reports. It also records
audit findings that the reviewers did not raise, and the verified evidence behind each verdict.
Paraphrases are faithful to the reports; short direct quotes are included where the wording
matters. The reviewer PDF has no point-level markup, so points are identified by
reviewer and by the report's own numbering (or paragraph order for Reviewer 2).

**Verdict vocabulary**

- **Valid** - the review claim is confirmed by the code or data.
- **Partly valid** - a specific sub-claim is wrong (stated in the row, with the corrected number);
  the rest of the point stands.
- **Not valid** - contrary evidence exists.

**Status vocabulary**

- **Fixed; run planned** - the underlying framework/harness defect is fixed in the current tree
  (commits `9494aca..c740ce3`); the corresponding experiment or manuscript deliverable is still
  to be produced.
- **Planned** - addressed by the revision plan (`new-experiments.md` and/or the revised
  manuscript); nothing has been run yet.

Experiment IDs (`E1`-`E7`) refer to the suite in `docs/revision/new-experiments.md` (spec §5.7).
Framework tasks refer to `docs/superpowers/plans/2026-12-21-framework-benchmark-harness.md`.
Manuscript section labels are the planned labels in `paper_revised.tex`: `sec:framework`,
`sec:optimizers`, `sec:protocol`, `sec:results`, `sec:discussion`, `sec:related`.

## Summary

| Reviewer | Distinct points | Valid | Partly valid | Not valid | Additional audit finding |
|---|---|---|---|---|---|
| Reviewer 1 | 5 | 5 | 0 | 0 | 0 |
| Reviewer 2 | 3 | 3 | 0 | 0 | 0 |
| Reviewer 3 | 8 | 7 | 1 | 0 | 0 |
| Additional audit (no reviewer) | 7 | - | - | - | 7 |
| **Total** | **23** | **15** | **1** | **0** | **7** |

Reviewer 1 raised five numbered points; Reviewer 2 raised three paragraphs (no numbering);
Reviewer 3 raised eight numbered points. Reviewer 1's opening paragraph (unequal budgets,
different architectures) is fully restated by R1.2 and R1.4, and Reviewer 3's opening paragraph
(novelty, scope, methodological issues) is restated by R3.1-R3.8, so neither is counted twice.

## Reviewer 1

Reviewer 1's five numbered comments, plus the opening paragraph that summarises points 2 and 4.

| ID | Reviewer point | Verdict | Evidence | Revision action | Status |
|---|---|---|---|---|---|
| R1.1 | The contribution is not distinguished from earlier NAS comparison platforms: BenchENAS evaluated multiple evolutionary NAS methods under common settings, and OpenNAS integrated psoCNN and DeepSwarm and compared PSO with ACO across datasets. The main contribution is therefore software integration, and the manuscript does not establish what new insight the broader comparison provides. | Valid | OpenNAS (Lankford and Grimes, 2020) is a direct precedent for comparing PSO and ACO for CNN NAS; BenchENAS (Xie et al., 2022) is an EvoNAS benchmarking platform. At `0e8fdbe`, `experiments/run_experiments.py` compares only the nine in-house swarm optimizers, and eight of the nine share one collapsed continuous decoder (`deepswarm/abc.py:124-127`, `deepswarm/fa.py:107-110`, `deepswarm/pso.py:126-129`, `deepswarm/gwo.py:106-109`, `deepswarm/woa.py:99-102`, `deepswarm/cs.py:102-105`, `deepswarm/ba.py:120-123`, `deepswarm/mfo.py:102-105`) while only ACO builds a node per layer occurrence (`deepswarm/aco.py:94-102`). | Reframe the contribution as an empirical study of swarm dynamics on NAS landscapes plus an audited open-source artifact, not a new algorithm. Cover BenchENAS, OpenNAS and psoCNN in `sec:related` and the framework positioning in `sec:framework`; platform capability table E7 (framework Task 10 documentation). | Planned |
| R1.2 | The search loop assigns substantially different evaluation budgets despite Section 5.1 and Table 2 claiming 20 trained candidates per algorithm. Counting training calls gives 2 for ACO, 40 for ABC, 200 for FA and 20 for each of the other six. ACO advances its iteration counter after each candidate whereas FA evaluates every ordered pair before advancing, so Table 2's "highest accuracy encountered" gives FA 100 times as many opportunities and the rankings cannot establish which algorithm is better at a fixed budget. | Valid | `experiments/run_experiments.py:199` `create_optimizer` sets `max_iter = max(1, max_evaluations // pop_size)` (line 202; `pop_size = 10` at line 201) (= 2 for the archived runs) and passes it to every optimizer. ACO increments its iteration per generated ant (`deepswarm/aco.py:80`, `is_finished` at `deepswarm/aco.py:188`), FA only after all N x N ordered pairs (`deepswarm/fa.py:182-192`), ABC after 2N evaluations (`deepswarm/abc.py:221-230`); the other six increment once per N-evaluation generation (`deepswarm/pso.py:187`, `deepswarm/gwo.py:184`, `deepswarm/woa.py:176`, `deepswarm/cs.py:198`, `deepswarm/ba.py:200`, `deepswarm/mfo.py:227`). With `max_iterations=2`, N=10: ACO 2, ABC 40, FA 200, six others 20 (362 training calls in total, not 9 x 20 = 180). The archived JSON records `max_evaluations: 20` (`experiments/results/results_20260305_160119.json` and the two later files). | Exact evaluation-budget controller with per-optimizer loop semantics (framework Task 3). All methods get B = 100 candidate trainings in E1, with actual call counts logged and any deviation treated as a harness failure. Report declared vs actual counts in `sec:protocol` and `sec:optimizers`. | Fixed; run planned |
| R1.3 | Time per evaluation substantially overstates the FA-vs-ACO cost difference: the script divides total elapsed time by 20 for every algorithm. Dividing runtimes by the actual counts gives about 13.72 s per FA call and 6.83 s for ACO - a ratio of about 2, not the approximately 200 in Section 5.3. The timings also include training and evaluation, so they cannot establish how much of the difference is FA's pairwise update (Figure 4 interpretation). | Valid | `experiments/run_experiments.py:316` computes `time_per_evaluation = (end_time - start_time) / max_evaluations`, always dividing by 20. Re-deriving from the archived runtimes and the actual counts gives ACO means 11.36/2, 6.68/2, 22.97/2 s = 6.84 s per call (the reviewer's 6.83 is a rounding difference) and FA means 1731.32/200, 1283.59/200, 5217.74/200 s = 13.72 s per call; ratio 13.72/6.84 = 2.0. Each call runs both `train_model` and `evaluate_model` (`deepswarm/deepswarm.py:247-281`), so training time dominates. | Separate optimizer-only overhead from candidate training (framework Task 8; E6). Report per-call cost, anytime curves and a decomposition of search time in E1; rewrite the cost interpretation in `sec:results` and `sec:discussion` without the ~200x claim. | Fixed; run planned |
| R1.4 | The implemented search spaces differ in ways that affect which networks each optimizer can evaluate. Section 3.2 and Table 1 describe a common 3,456-architecture space, but in the continuous decoder parameters are stored by layer type, so the second convolution overwrites the first and both convolutions get the same configuration, whereas ACO can assign different configurations to the two layers. The model builder applies ReLU after every convolution regardless of the selected activation and skips pooling entries recorded as "max" or "avg" because it checks for "pool2d". Some Table 1 choices never affect the trained network, confounding search strategy with available architectures. | Valid | `deepswarm/abc.py:124-127` (same pattern in FA/PSO/GWO/WOA/CS/BA/MFO, lines above) does `topology_dict[layer_type][param] = ...`, so repeated occurrences of a layer type overwrite each other; ACO builds a node per occurrence (`deepswarm/aco.py:94-102`). `deepswarm/model.py:20` switches on `layer_info['type']`; `deepswarm/model.py:26-28` only adds pooling when the type still contains `pool2d`, so entries overwritten to `max`/`avg` are skipped; `deepswarm/model.py:24` always appends `nn.ReLU()` after conv; `deepswarm/model.py:46-48` appends a dense activation only when it is `relu` (tanh is dropped); there is no dropout branch. Enumeration at `0e8fdbe`: continuous decoders reach 144 topology specs / 36 effective networks, ACO reaches 20,736 specs / 1,296 effective networks; the declared 3,456 matches no implemented configuration (it is the count obtained only by combining per-occurrence conv/pool slots with a shared dense block, which no optimizer does). | Shared per-occurrence `EncodingSchema` (framework Task 1) and a model builder that honours conv/dense activations, pooling type and dropout (framework Task 2), with exact space counts asserted in tests. Re-run E1 on the common S1 space; describe the contract in `sec:framework`. | Fixed; run planned |
| R1.5 | The evaluation does not establish how much the search strategy contributes: there is no random-sampling baseline under the same budget (as in Deligkaris's PSO study), only one run per algorithm and dataset, and candidates train for two epochs. The official test split is used to select architectures, leaving no independent test. The claim that stronger exploration explains FA's performance is unsupported: exploration is not measured, and both dataset and search space change across tasks. | Valid | `experiments/run_experiments.py` instantiates only the nine swarm optimizers (no random search, hand-designed CNN or regularized evolution); the archived JSON has one record per algorithm x dataset with `epochs: 2`; the reward is computed on `dataset.testing_examples` (`deepswarm/model.py:84-85` `evaluate_model`, called from `deepswarm/deepswarm.py:247-281` `_evaluate_topology`), and the loaders expose only train/test (`experiments/run_experiments.py:48`, `:81`, `:114`). TensorBoard logs only reward scalars (`deepswarm/deepswarm.py:158-159`), so exploration is never measured. | Validation-split reward with a held-out test evaluated once (framework Task 5; E1, E4); random search, regularized evolution and hand-designed CNN baselines (framework Task 6); 10-epoch candidate training and 10 seeds (E1); measured diversity/entropy/landscape metrics (framework Task 9; E2). Rewrite `sec:protocol`, `sec:results` and `sec:discussion`, removing the exploration claim unless measured. | Fixed; run planned |

## Reviewer 2

Reviewer 2 gave no numbered list; two paragraphs carry three distinct points (the first paragraph is split into R2.1 and R2.2 because it makes two separable criticisms).

| ID | Reviewer point | Verdict | Evidence | Revision action | Status |
|---|---|---|---|---|---|
| R2.1 | The manuscript reads like a technical report documenting a software package rather than a research article; the main contribution is integrating nine existing swarm algorithms into a common Python framework without substantial methodological novelty. | Valid | The framework is nine existing metaheuristics behind one interface, and the design explicitly disclaims algorithmic novelty (spec §2, non-goals). No new operator is introduced anywhere in `deepswarm/*.py` at `0e8fdbe`. | Reframe as an empirical study of swarm optimizers for NAS at equal budgets, with QuietZero as the audited artifact; state the contribution honestly (no algorithmic novelty). `sec:framework`, `sec:discussion`; positioning table E7 (framework Task 10 documentation). | Planned |
| R2.2 | The authors do not discuss or compare with existing NAS frameworks and benchmarking platforms such as EvoXBench, PlatEMO, NASLib, NAS-Bench-Suite and NNI; since these support comparative studies under standardized search spaces and protocols, QuietZero's contribution is limited. | Valid | Neither the pre-fix manuscript nor `experiments/run_experiments.py` references or compares against any of these platforms. EvoXBench, PlatEMO, NASLib, NAS-Bench-Suite and NNI are real, established platforms with standardised NAS benchmarking support. | Add a related-work discussion and a capability/positioning table (E7) covering EvoXBench, PlatEMO, NASLib, NAS-Bench-Suite and NNI, plus BenchENAS, OpenNAS and psoCNN. Claim complementarity (lightweight swarm-focused harness), not replacement. `sec:related`, `sec:framework`; positioning table E7 (framework Task 10 documentation). | Planned |
| R2.3 | The experimental study reports performance without meaningful insight into why algorithms exhibit different search behaviours; differences are attributed to exploration capabilities and fitness-landscape characteristics but no experimental analyses substantiate this. Section 6 defers "which swarm behaviors matter on which landscapes?" to future work, although it should be answered now; otherwise the manuscript offers little scientific insight beyond executability. | Valid | No diversity, entropy, topology or landscape measurement is logged or reported; TensorBoard only records `Reward/current` and `Reward/best` (`deepswarm/deepswarm.py:158-159`), and `0e8fdbe` contains no analysis script. | Run E2 (search dynamics and landscape probes) on top of E1 logs, using the metrics and statistics of framework Task 9 (per-dimension entropy, Hamming diversity, unique topologies, fitness-distance correlation, roughness, neutrality). Report in `sec:results` and interpret mechanistically in `sec:discussion`, explicitly labelled confirmatory vs exploratory. | Fixed; run planned |

## Reviewer 3

Reviewer 3's opening paragraph repeats the novelty and scope criticism, which is covered by R3.1-R3.8; the eight numbered comments follow.

| ID | Reviewer point | Verdict | Evidence | Revision action | Status |
|---|---|---|---|---|---|
| R3.1 | No novel swarm-intelligence operators or NAS-tailored search strategies are introduced; the core contribution is encapsulating nine established algorithms in a unified interface, so the work lacks substantial algorithmic originality. | Valid | No new operator exists in `deepswarm/*.py` at `0e8fdbe`; the nine optimizers are textbook implementations. The design is explicit that claiming new swarm operators is a non-goal (spec §2). | Do not claim novelty. Position the paper around the empirical study, the audited artifact and the benchmark harness; `sec:framework`, `sec:discussion`; platform positioning E7 (framework Task 10 documentation). | Planned |
| R3.2 | Experiments only use MNIST, Fashion-MNIST and CIFAR-10; these small-scale datasets are insufficient to demonstrate generalisability and practical applicability, and evaluations on more challenging tasks are lacking. | Valid | `get_search_space` at `0e8fdbe` supports only `mnist`, `fashion_mnist` and `cifar10` (`experiments/run_experiments.py`), and all archived results cover exactly those three datasets. | Extend E1 to five datasets on the common S1 space (add CIFAR-100 and SVHN) using the staged dataset/split API of framework Task 5, and add the S2 generality experiment E5 on CIFAR-10 and Fashion-MNIST. Describe datasets and splits in `sec:protocol`, report per dataset in `sec:results`. | Fixed; run planned |
| R3.3 | The search only tunes convolutional kernel counts, kernel sizes, activations, pooling types and dense widths while the backbone remains fixed; the space is conventional and limited, making it hard to accommodate more complex real-world tasks. | Valid | The skeleton is hard-coded as conv-pool-conv-pool-flatten-dense-dense in every decoder (for example `deepswarm/abc.py:70`, `deepswarm/aco.py:94`, `deepswarm/fa.py:66`); only layer parameters are searched. | Add the variable-depth S2 space (framework Task 2 variable-depth support; E5) and report it as a generality extension in `sec:protocol`. Do not claim S2 solves general real-world applicability. | Planned |
| R3.4 | According to Section 5.1, each algorithm performs only two search iterations with 10 candidate networks per iteration, and each candidate trains for only two epochs; this limited budget undermines reliability and is hard to generalise to practical NAS. | Partly valid | The 2-epoch training and the overall "small budget" conclusion are confirmed (`epochs: 2` in all archived JSON). The sub-claim that every algorithm generated 10 candidates per iteration is not what executed: `max_iterations=2` produced ACO 2, ABC 40, FA 200 and 20 for each of the other six (see R1.2), because the loops count iterations differently. | Equal B = 100 candidate trainings for every method (framework Task 3; E1), 10-epoch candidate training and multiple seeds. Document budget semantics in `sec:protocol`. | Fixed; run planned |
| R3.5 | Table 2 averages performance across three datasets that differ considerably in difficulty and distribution; the scientific significance of this aggregate and whether it is a meaningful overall assessment are unclear. | Valid | The pre-fix Table 2 reports raw means across MNIST/Fashion-MNIST/CIFAR-10, which mix different scales and difficulties; the archived results are per dataset with no common range. | Remove raw cross-dataset means. Use per-dataset results, per-dataset ranks or improvement over random search with dataset as a blocking factor, plus Friedman/Wilcoxon/Holm analysis (framework Task 9; E1). `sec:results`, `sec:protocol`. | Planned |
| R3.6 | The algorithms differ substantially in search mechanisms, encoding schemes and computational complexity, while experiments use highly restricted search and training budgets; the authors should clarify the rationale and significance, and whether performance differences can be fairly attributed to the algorithms. | Valid | At `0e8fdbe` the optimizers had different budget semantics (2/40/200/20) and eight shared a collapsed decoder while ACO did not (see R1.2 and R1.4), so attribution to algorithm identity was impossible. | Equal evaluation budget (framework Task 3), shared encoding (Task 1) and frozen canonical configurations (Task 4); add budget/population-scaling E3 and optimizer-overhead E6 to separate algorithm effects from budget and implementation cost. Justify the design in `sec:protocol` and describe the optimizers faithfully in `sec:optimizers`. | Fixed; run planned |
| R3.7 | The manuscript lacks multiple independent runs and the corresponding statistical significance analyses, which are essential to distinguish genuine algorithm differences from stochastic variation. | Valid | One run per algorithm x dataset in the archived JSON; no confidence intervals or tests anywhere; no seeding of Python, NumPy or PyTorch at `0e8fdbe`. | 10 seeds per cell (E1) with fixed seed schedules (framework Task 5/7), and Friedman plus paired Wilcoxon with Holm correction, effect sizes and confidence intervals (framework Task 9). Report in `sec:protocol` and `sec:results`. | Fixed; run planned |
| R3.8 | A simple manually designed CNN reaches about 99% MNIST validation accuracy when adequately trained, while the best searched architecture reaches only 92.5%; the search benefit is limited and the practical value of the framework is questionable. | Valid | The archived MNIST best is 92.46 (CS), which rounds to the reviewer's 92.5; reward is measured on the official test split used for selection (`deepswarm/model.py:84-85`), which makes the number no more trustworthy than the reviewer assumes. A standard small CNN reaches ~99% on MNIST, so the gap is real. | Add a hand-designed CNN baseline and final-test retraining of selected topologies (framework Tasks 6 and 8; E4), with the official test set evaluated once after selection. Report the MNIST comparison honestly in `sec:results` and discuss practical value in `sec:discussion`. | Fixed; run planned |

## Additional audit findings not raised by reviewers

These findings come from the code audit, not from the reviewer reports. They are recorded so the
revision does not silently keep known defects. Verdict `Confirmed` means the finding is verified
against the pre-fix code.

| ID | Finding | Verdict | Evidence | Revision action | Status |
|---|---|---|---|---|---|
| A1 | Normalization transforms are defined but never applied. | Confirmed | `experiments/run_experiments.py:48-78`, `:81-111`, `:114-144`: `transforms.Normalize(...)` is composed (lines 52, 85, 118) but the custom `Dataset` wrapper reads `train.data` / `test.data` raw and divides by 255 (lines 66-74, 99-107, 132-140), bypassing the transform. | Compute channel mean/std from the training split only and apply them to all splits in the benchmark data pipeline (framework Task 5; E1). Document preprocessing in `sec:protocol`. | Fixed; run planned |
| A2 | The backend defaults to CPU. | Confirmed | `deepswarm/model.py:59-60`: `def __init__(self, gpus=0)` and `torch.device("cuda" if gpus > 0 and torch.cuda.is_available() else "cpu")`; `experiments/run_experiments.py:284` constructs `PyTorchBackend()` with no GPU argument. | Backend split API with explicit device selection (framework Task 5); record device and hardware in every result (Task 7) and report it in `sec:protocol` / `sec:framework`. | Fixed; run planned |
| A3 | `_parallel_evaluation_step` is sequential despite the parallel framing. | Confirmed | `deepswarm/deepswarm.py:180-242`: after collecting a batch it loops over topologies one by one; the code itself notes "we use sequential evaluation" at line 215. | Either implement real parallel evaluation or describe it as sequential; the benchmark runner records per-evaluation timing (framework Tasks 3 and 7; E6). State the truth in `sec:framework`. | Fixed; run planned |
| A4 | Checkpoints are pickle `.pkl` files, not JSON. | Confirmed | `deepswarm/deepswarm.py:303-305` builds `checkpoint_<timestamp>.pkl`; line 317 uses `pickle.dump`; line 330 uses `pickle.load`. | Keep the pickle checkpoint format (state round-trips are tested for every optimizer; framework Task 3/7) and describe persistence accurately as pickle in `sec:framework` rather than claiming JSON. | Fixed; run planned |
| A5 | TensorBoard logs only reward scalars. | Confirmed | `deepswarm/deepswarm.py:158-159` and `:226-227` log only `Reward/current` and `Reward/best`. | Log diversity, entropy, unique-topology and cost metrics per evaluation in the new runner (framework Task 9; E2). Describe observability accurately in `sec:framework`. | Fixed; run planned |
| A6 | Nothing seeds Python, NumPy or PyTorch. | Confirmed | `git grep` for `manual_seed`, `np.random.seed`, `random.seed` and `seed=` over `deepswarm/` and `experiments/run_experiments.py` at `0e8fdbe` returns no matches. | Seed every RNG and use a deterministic per-evaluation seed schedule shared by all methods (framework Tasks 5 and 7; E1). Document it in `sec:protocol`. | Fixed; run planned |
| A7 | Current `run_experiments.py` defaults differ from the archived result JSON. | Confirmed | `experiments/run_experiments.py:517-518` defaults to `--max-evaluations 50` and `--epochs 5`, while every archived JSON record has `max_evaluations: 20` and `epochs: 2` (for example `experiments/results/results_20260305_160119.json`). Re-running with defaults does not reproduce the archived numbers. | The old runner is retained for provenance only and is superseded by the config-driven benchmark harness (`experiments/benchmark/`, framework Task 7; E1), whose recorded configs make every run reproducible. Never re-use the old numbers as evidence. | Fixed; run planned |

## Verified audit evidence

All line numbers below refer to `git show 0e8fdbe:<file>`. The current worktree contains the
fixed versions. These are the facts the reviewer verdicts rely on.

### 1. Unequal evaluation budgets: ACO 2, ABC 40, FA 200, six others 20

`experiments/run_experiments.py:199-202` (`create_optimizer`) sets `pop_size = 10` and
`max_iter = max(1, max_evaluations // pop_size)`. The archived runs use `max_evaluations = 20`
(`experiments/results/results_20260305_160119.json`), hence `max_iterations = 2` for every
optimizer.

How each loop consumes evaluations at `0e8fdbe`:

- **ACO, 2 calls:** `deepswarm/aco.py:80` increments `self.iteration` inside `generate_topology`,
  i.e. once per ant, and `deepswarm/aco.py:188` stops at `max_iterations`. With two iterations,
  only two ants are ever evaluated, even though `number_of_ants` is 10.
- **ABC, 40 calls:** `deepswarm/abc.py:221-230` alternates employed and onlooker phases; one
  iteration is 2N evaluations and increments `self.iteration` only after the onlooker phase.
  2 x 20 = 40.
- **FA, 200 calls:** `deepswarm/fa.py:182-192` advances over all ordered firefly pairs
  (`firefly_i`, `firefly_j` over N = 10, i.e. 100 evaluations) before incrementing
  `self.iteration`. 2 x 100 = 200.
- **Other six, 20 calls each:** PSO, GWO, WOA, CS, BA and MFO evaluate one population (N = 10) per
  iteration and increment once (`deepswarm/pso.py:187`, `deepswarm/gwo.py:184`,
  `deepswarm/woa.py:176`, `deepswarm/cs.py:198`, `deepswarm/ba.py:200`,
  `deepswarm/mfo.py:227`). 2 x 10 = 20 each.

Sum: 2 + 40 + 200 + 6 x 20 = 362 candidate trainings, while the paper claims 9 x 20 = 180.

### 2. Cost per evaluation: ~6.84 s ACO and ~13.72 s FA, ratio ~2 not ~200

`experiments/run_experiments.py:316` reports
`time_per_evaluation = (end_time - start_time) / max_evaluations`, always dividing by 20.
Recomputing from the archived `total_time` values and the actual call counts:

- ACO: 11.36/2 = 5.68 s, 6.68/2 = 3.34 s, 22.97/2 = 11.49 s; mean ~6.84 s per call.
- FA: 1731.32/200 = 8.66 s, 1283.59/200 = 6.42 s, 5217.74/200 = 26.09 s; mean ~13.72 s per call.
- Ratio: 13.72 / 6.84 = 2.0.

The reviewer's 6.83 s for ACO is the same value rounded down. Every call includes both training and
test evaluation (`deepswarm/deepswarm.py:247-281`), so the difference cannot be attributed to FA's
pairwise attraction update alone.

### 3. Collapsed search space and topology-count inconsistency

The paper declares `d = 14` and 3,456 distinct topologies in both Table 1 and Section 3.2
(`paper.tex` lines 231-254). Enumerating the pre-fix decoders over the paper's MNIST/F-MNIST
choices:

- **Continuous decoders (eight optimizers):** parameters are keyed by layer type
  (`deepswarm/abc.py:124-127` and the seven equivalent blocks), so the two conv occurrences share
  one configuration, the two pooling occurrences share one, and the two dense occurrences share
  one. Distinct specs: 12 (conv) x 2 (pool) x 6 (dense) = **144**.
- **Effective networks from those 144 specs:** conv activation is ignored because ReLU is always
  applied (`deepswarm/model.py:24`; factor 2), and pooling type is skipped (`deepswarm/model.py:26-28`;
  factor 2). 144 / 4 = **36** effective networks.
- **ACO:** constructs one node per occurrence (`deepswarm/aco.py:94-102`), so specs =
  12^2 x 2^2 x 6^2 = **20,736**. Effective networks: conv activation ignored (2^2 = 4) and pooling
  type skipped (2^2 = 4), so 20,736 / 16 = **1,296**.
- **3,456 matches neither:** it is what one obtains only by assuming a shared dense block together
  with per-occurrence conv and pool slots - a combination no optimizer implements. The declared
  `d = 14` also counts the dense parameters twice, contradicting the paper's statement that both
  dense layers share one choice block (`paper.tex` line 220).

The new S1 space in the revision has exactly 20,736 distinct topologies
((3x2x2)^2 x 2^2 x (3x2)^2) and this count is asserted in the framework tests.

### 4. Pooling `type` key overwrite and skipped pooling in `model.py`

The decoder sets `topology_dict[layer_type] = {'type': layer_type}` and then writes every
parameter into the same dict (`deepswarm/abc.py:124-127`). For pooling, the search-space key
`type: ['max', 'avg']` overwrites `type: 'pool2d'`, so the emitted entry looks like
`{'type': 'avg', 'pool_size': 2}` - visible in the archived `best_topology` records, for example
`experiments/results/results_20260305_201551.json`. `deepswarm/model.py:20` reads
`layer_info['type'].lower()` and `deepswarm/model.py:26` checks `'pool2d' in layer_type`, so the
pooling layer is never added. The same overwrite makes the second conv/pool/dense occurrence
replace the first instead of adding to it.

### 5. Inactive choices: activations and dropout

- Conv activation: always `nn.ReLU()` (`deepswarm/model.py:24`), whatever Table 1 says.
- Dense activation: appended only when it is `relu` (`deepswarm/model.py:46-48`); `tanh` becomes
  no activation.
- Pooling type: skipped as above (`deepswarm/model.py:26-29` always uses `MaxPool2d`).
- Dropout: listed in the search space (`get_search_space`) but `_build_model` has no dropout
  branch, so it never affects the network.

### 6. Test split used as the search reward

`deepswarm/model.py:84-85` (`evaluate_model`) builds the evaluation loader from
`dataset.testing_examples` / `testing_labels`; `deepswarm/deepswarm.py:247-281`
(`_evaluate_topology`) returns that accuracy as the reward used for selection. The loaders in
`experiments/run_experiments.py:48`, `:81` and `:114` define only `training_*` and `testing_*`
members - there is no validation split. The reported best accuracy is therefore a selected test
accuracy, not an independent estimate.

### 7. Single seed and 2-epoch candidate training

No seeding call exists at `0e8fdbe` (see A6), and the archived JSON has one record per algorithm x
dataset with `epochs: 2` and `max_evaluations: 20`. The paper's tables are single-run numbers.

### 8. Missing baselines and comparisons

`experiments/run_experiments.py` runs only the nine swarm optimizers. There is no uniform random
search, no regularized evolution, no hand-designed CNN, and no comparison against EvoXBench,
PlatEMO, NASLib, NAS-Bench-Suite, NNI, BenchENAS, OpenNAS or psoCNN. This is the basis for the
R1.1, R1.5, R2.2 and R3.8 verdicts.

## Remaining limitations

What this revision deliberately does not claim or solve:

- **No novel operator.** The revision introduces no new swarm-intelligence operator or NAS-specific
  search strategy; it studies existing algorithms under a corrected harness.
- **No surrogate benchmark.** It does not build a tabular/surrogate NAS benchmark; the positioning
  table (E7) compares platforms but does not replace NASLib, NAS-Bench-Suite, EvoXBench or NNI.
- **S2 is an extension.** The variable-depth S2 space is not part of the core harness; it is delivered
  as the E5 extension and may be reported at fewer seeds.
- **Single-GPU compute.** All runs target one RTX 3060 12 GB; the pre-specified fallback order may
  reduce the E4 reliability subset, E2 probes or E1 seeds, but never B below 50 and never back to
  2-epoch training.
- **Old numbers are not evidence.** The archived pilot results are provenance only; they were
  produced with unequal budgets, collapsed spaces and test-set selection and are not re-analysed as
  if they were valid.
- **Human baseline scope.** The hand-designed CNN is one competent baseline, not a full human
  study; the MNIST ~99% comparison is addressed with that single baseline plus final retraining.
- **Scope of tasks.** Only image classification on five standard datasets is covered; no NLP,
  detection or segmentation task is claimed.
- **Statistical power.** Conclusions depend on n = 10 seeds and effect sizes; negative or
  inconclusive results are possible and will be reported rather than forced into a ranking.
- **Platform comparison depth.** E7 is a capability/positioning table, not an empirical head-to-head
  run against the other platforms.
