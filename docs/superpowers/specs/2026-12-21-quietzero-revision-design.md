# QuietZero revision design

Date: 2026-12-21
Status: draft for author approval

## 1. Context and intent

The SWEVO submission (`paper.tex` / `paper.pdf`, manuscript SWEVO-D-26-03417) was rejected.
The reviews identify verified defects in the benchmark and in the framing; a line-by-line audit is
recorded in `docs/revision/review-triage.md` (to be produced from this design). In short:

- The evaluation loop gave unequal budgets: ACO 2, ABC 40, FA 200, and six other optimizers 20
  candidate trainings despite the paper claiming 20 for all (`experiments/run_experiments.py`
  `create_optimizer` plus `deepswarm/aco.py`, `abc.py`, `fa.py`).
- Reported cost per evaluation divided total runtime by 20 for every optimizer; the corrected
  per-call means are about 6.84 s for ACO and 13.72 s for FA (a ~2x ratio, not ~200x).
- The continuous decoders collapse layers by type (`topology_dict[layer_type]`), pooling entries
  overwrite `type: pool2d` with `max`/`avg` and are skipped by `model.py`, conv activations are
  ignored, and dense tanh is not applied. For the MNIST space the continuous optimizers therefore
  reach 144 topology specs / 36 effective networks, while ACO reaches 20,736 specs / 1,296
  effective networks. The "common 3,456-topology space" claim is false.
- The test split was used as the search reward (no validation split), there is one run per cell,
  no random-search baseline, no statistical testing, no measurement behind the exploration claims,
  and no discussion of OpenNAS/BenchENAS/psoCNN/Deligkaris or EvoXBench/PlatEMO/NASLib/
  NAS-Bench-Suite/NNI.
- Additional audit findings not raised by reviewers: normalization transforms are defined but never
  applied, the backend defaults to CPU, "parallel" evaluation is a sequential stub, checkpoints are
  pickle rather than JSON, TensorBoard logs only rewards, and nothing seeds RNGs.

The author has selected **path 1: a research-article revision** aimed at a subscription-based or
hybrid journal where the subscription route charges no author fee (for example Applied Soft
Computing, Information Sciences, Knowledge-Based Systems, Engineering Applications of Artificial
Intelligence, or Evolutionary Computation; final venue is confirmed by the author before
submission). The goal is not to patch the rejected text but to turn the work into a defensible
empirical study of swarm optimizers for NAS, with QuietZero as the audited open-source artifact.

## 2. Goals, non-goals and anti-goals

### Goals

1. Make the framework and evaluation harness correct and faithfully described.
2. Design (and leave runnable) a fair, reproducible benchmark that answers the review-driven
   questions below.
3. Revise the manuscript around an empirical contribution and remove every unsupported claim.
4. Produce a review-triage document mapping each reviewer comment to evidence and revision action.

### Non-goals

- Claiming new swarm-intelligence operators or algorithmic novelty.
- Claiming state-of-the-art NAS accuracy or beating specialised large-scale NAS methods.
- Re-running the exact old pilot as if it were valid evidence.
- Replacing full benchmarking platforms (NASLib, NAS-Bench-Suite, etc.).
- Executing the full multi-day GPU benchmark in this pass (the harness and scripts are delivered;
  the author runs them on the target GPU).

### Anti-goals

- Any comparison with unequal evaluation budgets or different search spaces.
- Reporting results obtained on a test split used for selection.
- Reporting a single seed or raw cross-dataset accuracy averages as an overall ranking.
- Retaining "first", "controlled identical budget", or "stronger exploration" claims unless the
  new protocol and measurements support them.
- Submitting to a gold-open-access venue with a mandatory APC.

## 3. Constraints

- One author; one NVIDIA RTX 3060 12 GB available locally; Python/PyTorch stack; existing repository
  layout (`deepswarm/`, `experiments/`, `tests/`, `settings/`).
- Subscription/hybrid venue with a free subscription route; no mandatory author payment.
- The original SWEVO submission files must be preserved for provenance (`paper.tex`, `paper.pdf`,
  `paper.md`, review PDF). New documents go under `docs/revision/`; revised manuscript goes to
  `paper_revised.tex` unless the author prefers overwriting `paper.tex` later.
- No LaTeX toolchain is currently installed in the workspace; PDF compilation may require
  installing one, otherwise `.tex` source is delivered and compilation is the author's step.

## 4. Approaches considered

| approach | what it is | trade-off | decision |
|---|---|---|---|
| A. Research-article reframe + new benchmark | Rebuild the study around "which swarm dynamics matter on which NAS landscapes at equal evaluation budgets?" with fixed harness, baselines, seeds, stats, landscape analyses, extra datasets/space | Needs code fixes and GPU-days; strongest scientific standing; fits subscription journals | **Chosen** |
| B. Software/framework paper | Reposition for a software venue, focus on interface/architecture/reproducibility | Cheaper but not a SWEVO-class research contribution and several software-facing claims were also wrong | Rejected |
| C. Text-only correction | Correct tables/claims using existing data | Old data are confounded by budget/space bugs and cannot support conclusions | Rejected |

Experiment-level calls (proposed and open to correction):

- Use one common search space S1 across all five datasets so that dataset difficulty is not
  confounded with search-space changes; use a second variable-depth space S2 for generality.
- Train search candidates on a fixed stratified search split (10k train / 2k validation for all
  datasets) for a fixed 10 epochs, and retrain selected architectures on the full official
  train+validation data for the final test evaluation. This keeps a single-GPU 10-seed study
  feasible while making candidate training meaningful.
- All methods get exactly B = 100 candidate trainings (N = 10 population) as the primary budget;
  report actual call counts; add budget-scaling and operator-overhead experiments.
- Compare against uniform random search, a hand-designed CNN, and regularized evolution.

## 5. New-experiment design

### 5.1 Research questions

- **RQ1 (Efficacy over chance):** At equal candidate-evaluation budget, do the nine swarm
  optimizers find architectures that outperform uniform random search in validation accuracy at
  budget B, and by how much (effect size and uncertainty)?
- **RQ2 (Comparative ranking):** How do the nine optimizers rank per dataset at fixed budget, and
  which pairwise differences are statistically reliable?
- **RQ3 (Mechanism and landscape):** How do measured search dynamics (diversity, entropy, unique
  architectures, exploration/exploitation balance) and landscape properties (fitness distribution,
  ruggedness, multimodality/neutrality) explain which algorithms do well on which datasets?
- **RQ4 (Cost):** At equal evaluations, what are wall-clock cost, optimizer-only overhead, and
  anytime quality curves? How much of the old "cost" difference was optimizer work versus training?
- **RQ5 (Generality):** Do conclusions survive a harder datasets set (CIFAR-100, SVHN), a
  variable-depth space (S2), and budget/population scaling?

### 5.2 Required framework fixes (P0, before any results are collected)

1. **Shared encoding/decoding module** used by all optimizers. Flatten the search space into
   ordered per-layer-occurrence dimensions; decode to a list of layer dicts with unique entries, not
   a dict keyed by layer type. Any two optimizers given the same decoded choice vector must build
   the identical topology. Validate the declared dimension count and distinct-topology count by
   enumeration or sampling in a unit test.
2. **Model builder (`deepswarm/model.py`):** honor conv and dense activations
   (`relu`, `tanh`, `leaky_relu` as configured), honor pooling (`max`/`avg`, fixed 2x2 or configured
   size), avoid the `type` key collision for pooling (`type: pool2d`, `pool_type: max|avg`), apply
   flatten before the first dense layer, remove or properly implement the unused dropout option,
   and support variable depth for S2.
3. **Exact evaluation-budget controller:** `DeepSwarm.find_architecture(max_evaluations=B)` counts
   every actual training call, stops at B, and returns the true count. Fix each optimizer's
   per-evaluation semantics:
   - ACO: one ant = one evaluation; `ant_count` used; pheromone evaporation/deposition batched per
     generation (not per ant); pending topology tracked by ant id.
   - FA: canonical expensive-oracle semantics: N fireflies produce N candidate evaluations per
     generation; pairwise attraction computations use cached current fitness and do not trigger
     extra fitness evaluations. No self-pairs or duplicate training calls.
   - ABC: one cycle = N employed + N onlooker evaluations = 2N; total evaluations capped at B.
   - Others: N evaluations per generation; stop at B without overrun.
   - Add a test that every optimizer issues exactly B `generate_topology`/evaluation calls for
     several B values.
4. **Data and evaluation protocol:** deterministic train/validation/test splits; normalization
   statistics computed on training data only; validation reward for selection; test split evaluated
   only once for final selected architectures; set seeds for Python, NumPy and PyTorch; use a
   deterministic per-evaluation seed schedule so all methods face comparable training noise.
5. **Accurate infrastructure claims:** if checkpoint/resume is claimed, test it for every optimizer;
   if parallel execution is claimed, implement it or describe it as sequential; fix JSON vs pickle
   description; only claim TensorBoard metrics that are actually logged (or add the diversity
   logging).
6. **Reproducible runner:** new `experiments/benchmark/` runner writing raw per-evaluation JSON/CSV
   records (dataset, space, method, seed, evaluation index, topology, reward, wall-clock, optimizer
   overhead, split metadata), plus config files and an analysis script.
7. **Optimizer fidelity and configuration policy:**
   - One authoritative, pre-specified config module (`experiments/benchmark/config.py` / YAML) with
     one name per parameter matching the code; the existing `settings/*.yaml` key mismatches (e.g.,
     BA reads `f_min/f_max/a0/r0` while `ba.yaml` writes `fmin/fmax/initial_loudness/initial_pulse_rate`;
     MFO/WOA unused keys) are reconciled or the old presets are marked non-canonical.
   - **No tuning on benchmark datasets.** All algorithm-specific hyperparameters are frozen to
     canonical values from the original papers where applicable, otherwise QuietZero's documented
     defaults:
     ACO: 10 ants, alpha=1, beta=1, rho=0.1, q=1 (heuristic eta=1; beta is consequently inert and
     must not be presented as an active equation term);
     PSO: w=0.7, c1=c2=1.5, velocity clipped to +-v_max (pre-specify v_max=0.2 of the [0,1] range);
     ABC: colony 10, limit=5;
     GWO: pack 10, a linearly 2->0 across the generations that consume B;
     WOA: population 10, b=1, a linearly 2->0 across the generations that consume B;
     CS: population 10, pa=0.25, beta=1.5;
     FA: population 10, alpha=0.2, beta0=1.0, gamma=1.0;
     BA: population 10, f_min=0, f_max=2, alpha=0.9, gamma=0.9, A0=1.0, r0=0.5 (reconcile with code;
     canonical/initial-loudness YAML value 1.0);
     MFO: population 10, b=1, flame count N->1 linearly across the generations that consume B.
     Regularized evolution (secondary baseline): population 10, tournament size 5, one-coordinate
     uniform mutation, age-based replacement.
   - Each optimizer's schedule horizon is defined by the budget: number of generations/cycles that
     consumes exactly B for that algorithm (N per generation for PSO/GWO/WOA/CS/FA/BA/MFO and ACO,
     2N per cycle for ABC). Do not divide B by an iteration count computed for another algorithm.
   - Run a **canonical fidelity pass**: compare each optimizer to a named reference definition (ACO
     Dorigo & Stutzle 2004; PSO Kennedy & Eberhart 1995; ABC Karaboga 2005; GWO Mirjalili et al.
     2014; WOA Mirjalili & Lewis 2016; CS Yang & Deb 2009; FA Yang 2008; BA Yang 2010; MFO
     Mirjalili 2015). Fix clear semantic defects (e.g., PSO velocity not clamped despite the paper
     claiming |v|<=v_max; FA random step timing; ABC/CS abandoned-solution handling; ACO evaporation
     per ant rather than per generation) and document any remaining simplification or inert
     parameter in an appendix table with its reference. Do not invent new operators or add
     algorithm-specific enhancements.
   - Any tuning done later must be a separate, pre-registered experiment on validation data only
     and its cost reported separately from the fixed-configuration benchmark.

### 5.3 Search spaces

- **S1 (primary, common to all datasets):** fixed skeleton conv -> pool -> conv -> pool -> flatten
  -> dense -> dense -> output, with independent choices per layer occurrence:
  - each conv layer: filters {16, 32, 64}, kernel {3, 5}, activation {relu, tanh};
  - each pooling layer: type {max, avg}, fixed 2x2;
  - each dense layer: units {64, 128, 256}, activation {relu, tanh};
  - no dropout (or fixed dropout applied identically to every candidate, not searched).
  Dimension count d = 12, distinct topologies = (3*2*2)^2 * 2^2 * (3*2)^2 = 20,736. The exact
  count is asserted in tests. Common space used for MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100 and
  SVHN.
- **S2 (variable-depth generality space, secondary):** up to 4 conv-pool stages with an enable
  coordinate per stage (at least 2 active enforced at decode), each active stage choosing filters
  {32, 64, 128}, kernel {3, 5}, activation {relu, tanh}, pooling {max, avg}; followed by two dense
  layers with units {128, 256, 512} and activation {relu, tanh}. Used on CIFAR-10 and
  Fashion-MNIST for all swarm optimizers plus random search. If implementation time is tight, S2
  may be reported as the generality extension and run at n=5 seeds.

### 5.4 Datasets, splits, preprocessing

- Datasets: MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100, SVHN (all standard public benchmarks).
- Fixed stratified splits: official test set held out completely; from the official training set
  draw a fixed validation set of 2,000 samples per dataset (stratified by class, fixed seed); use
  the remaining training data for candidate training. The same saved split indices are reused by
  every method and seed.
- Search-candidate training pools: fixed stratified 10,000-sample train pool and the 2,000-sample
  validation split. Final retraining uses the full official training set plus the 2,000 validation
  samples; the official test set is evaluated once per final model.
- Input normalization: channel mean/std computed from the training split only; applied to all
  splits. For CIFAR-10/CIFAR-100/SVHN, apply a fixed light augmentation (random crop with padding 4
  + horizontal flip) during training, identical for all candidates; MNIST/Fashion-MNIST use none.
- Images are converted to float tensors; no other dataset-specific trickery.

### 5.5 Training and evaluation protocols

- **Search candidate training:** Adam (lr = 1e-3, default betas), cross-entropy, batch size 128,
  10 epochs, fixed per-(dataset, seed, evaluation_index) RNG seed so every method sees the same
  training-noise schedule; reward = validation accuracy on the 2,000-sample validation split.
- **Final retraining:** the best validation topology of each search run is retrained from scratch
  on the full official train + validation data with the same optimizer/schedule for a longer
  budget calibrated on the hand-designed baseline (proposed: 30 epochs for MNIST/Fashion-MNIST,
  50 epochs for CIFAR-10/CIFAR-100/SVHN), then evaluated once on the official test set. The
  default (`core`) preset retrains every selected topology once with a fixed seed schedule
  (derived from its search seed) and additionally retrains a pre-specified random subset of 60
  winners with three fixed training seeds to estimate final-training variance and report its
  spread. The optional `full` preset retrains every winner with three seeds. The hand-designed
  baseline and random-search-selected topologies follow exactly the same final protocol. All test
  evaluations are run in one batch after the selected topologies and retraining recipes are frozen,
  and the test set is never used for selection or fallback decisions.
- **Budget:** primary B = 100 candidate trainings for every method. Population N = 10 for
  population-based methods; ACO ants = 10. Generation/cycle counts differ by algorithm (as they
  must) but evaluation count is always 100; report both.

### 5.6 Baselines

1. **Uniform random search** over the same decoded discrete space, same split, same budget, same
   seeds; sample without replacement until space exhaustion if relevant, otherwise with replacement
   and log duplicate rate.
2. **Hand-designed small CNN** (standard two conv + pooling + dense classifier, no search), trained
   with the final protocol; represents a competent human baseline for the MNIST-accuracy critique.
3. **Regularized evolution** (age-based tournament selection + mutation over the same discrete
   topology encoding), same evaluation budget and training protocol; a non-swarm NAS comparator.

### 5.7 Experiment suite

| ID | purpose | factors | size | reviewer mapping |
|---|---|---|---|---|
| E1 | Main benchmark | 9 swarm + random (+ RE) x 5 datasets x 10 seeds x B=100, S1 | 10–11 x 5 x 10 x 100 candidate trainings | R1.2, R1.4, R1.5, R3.4–R3.8 |
| E2 | Search dynamics & landscape analysis | Reuse E1 logs; per dataset probe 300 uniform-random architectures + 100 base architectures with all one-coordinate mutations (16 neighbors each on S1) | ~2,000 trainings/dataset | R1.5, R2, R3.6 |
| E3 | Budget/population scaling | CIFAR-10 and Fashion-MNIST, all 9 + random, n=5 seeds, B in {50,100,200}, N in {5,10,20} (selected cells) | subset of E1 extended | R2, R3.4, R3.6 |
| E4 | Final test & human baseline | Final retraining and hand-designed CNN for all E1 winners | 3 training seeds per selected topology | R1.5, R3.8 |
| E5 | Variable-depth generality | S2 on CIFAR-10 and Fashion-MNIST, 9 swarm + random, n=5–10 seeds, B=100 | secondary | R3.2, R3.3 |
| E6 | Operator-overhead microbenchmark | Each optimizer for B=100 with a dummy zero-cost evaluator and with a fixed reference architecture; separate optimizer time from training time | cheap | R1.3, R3.6 |
| E7 | Platform positioning | Capability table vs EvoXBench, PlatEMO, NASLib, NAS-Bench-Suite, NNI, BenchENAS, OpenNAS, psoCNN | table only | R1.1, R2 |

Every run records the actual number of training calls; any deviation from B is a harness failure.

### 5.8 Metrics

- **Quality:** validation best-so-far curve (per evaluation), final best validation accuracy at B,
  normalized improvement over random search at B, area under the best-so-far curve, evaluations to
  reach threshold (e.g., 95% of hand-designed baseline), final test accuracy of retrained model.
- **Search behavior:** fractions of unique topologies evaluated, per-dimension discrete entropy and
  mean pairwise Hamming distance of the current population/archive, number of new-best events,
  exploration vs exploitation ratio, convergence-curve slope. These are computed from logged
  topologies during E1 and answer R2's demand for measured exploration.
- **Landscape (E2):** distribution mean/std/quantiles/best of random architectures; fitness-distance
  correlation; 1-step neighbor correlation and roughness (mean absolute fitness change per
  one-coordinate mutation); neutrality fraction (fraction of equal-fitness neighbors); local-optima
  estimate; correlations of these with algorithm performance/rank.
- **Cost (E6 + E1):** wall-clock seconds per candidate training, total search time at fixed B,
  optimizer-only time per generation/candidate (dummy evaluator), ratio optimizer/training, peak
  memory if available.
- **Reliability:** seed-to-seed variance, confidence intervals, missing/error rates.

### 5.9 Statistical analysis

- Primary outcome: best validation accuracy at B (paired by dataset and seed across methods);
  secondary: final test accuracy, AUC of best-so-far, cost.
- Report per-dataset means, medians, standard deviations and bootstrap 95% confidence intervals;
  never average raw accuracies across datasets. Across-dataset comparisons use per-dataset ranks or
  improvements relative to random search, with dataset as a blocking factor.
- Omnibus test: Friedman test across methods; post-hoc pairwise two-sided Wilcoxon signed-rank tests
  with Holm correction, Cliff's delta effect sizes, and critical-difference diagrams where
  appropriate. Compare each swarm method against random search with one-sided tests and report win
  rates. For final test accuracy, report results per dataset and use mixed-effects or aligned-rank
  models only if assumptions hold; otherwise nonparametric tests.
- Report statistical power/sample-size reasoning: n=10 seeds chosen for the main benchmark; a
  phase-0 pilot estimates seed variance and checks that the paired test can detect the observed
  candidate-vs-random effect; report all seeds, not a selected subset.
- Correlational analyses (behavior/landscape vs performance) are explicitly exploratory; report
  Spearman rho with permutation p-values and confidence intervals, and avoid causal language.
- Pre-specify primary outcome and tests before looking at final results; all deviations documented.

### 5.10 Implementation and test plan

- `deepswarm/encoding.py` (or equivalent): shared schema/encoder/decoder; unit tests for
  bijection, exact dimension/space counts, layer independence, pooling/activation faithfulness.
- `deepswarm/model.py`: fix builder; tests for forward shape and layer types on dummy inputs for
  all choices and S2 variable depth.
- Optimizers: refactor decoders to shared module; fix ACO/FA/ABC loops and budget accounting;
  tests that each optimizer finishes after exactly B evaluations for B in {10, 20, 100} and that
  state checkpoint/restore still works.
- `experiments/benchmark/`: config-driven runner (YAML/JSON), split generation cached, raw result
  logging, resumability, fixed seeds, report generation; smoke mode on tiny subset to verify
  end-to-end. Old `experiments/run_experiments.py` remains for provenance but is marked superseded.
- Analysis scripts: tables, convergence plots, diversity/landscape metrics, statistical tests,
  generated LaTeX tables/figures. Tests/lint run before any result is used.

### 5.11 Compute estimate and tiering

Given only one RTX 3060, start with a phase-0 calibration run (1 dataset, 2 methods, 3 seeds, B=20)
to measure actual seconds per candidate and seed variance. Rough planning numbers assume ~2–4 s per
10-epoch candidate on the 10k/2k search split:

- Main E1 at 10 seeds: 55,000–60,000 candidate trainings -> ~30–70 GPU-hours (~1.5–3 days).
- E2 landscape probes: ~5,000–10,000 trainings -> ~3–8 GPU-hours.
- E4 final retraining (`core` = 1 seed per winner + 60-winner x 3-seed reliability subset):
  ~500 + 120 extra retrains at longer schedules -> roughly ~8–25 GPU-hours; calibrate before
  committing (the builder check correctly flags that 3-seed retraining of every winner can be
  several times this).
- E3/E5/E4-full extensions: ~20–50 GPU-hours.

Default preset: **`core`** = E1 (9 swarm + random, 5 datasets, S1, n=10 seeds, B=100, N=10), E2,
E4-core (1 retrain seed per winner + 60-winner three-seed reliability subset), E6, E7. The `full`
preset adds regularized evolution, three-seed E4 for every winner, E3 and E5. The phase-0
calibration run (1 dataset, 2 methods, 3 seeds, B=20, plus one final retrain timing probe) must run
first and replace the timing assumptions above.

Pre-specified fallback order if calibration shows the core exceeds the available GPU budget (all
decisions made before looking at test results): (1) shrink the E4 reliability subset from 60 to 30
winners; (2) reduce E2 probes from 300+100 to 200+50 architectures; (3) if E4 still dominates,
report final test accuracy for a validation-selected subset consisting of the top-3 swarm methods
per dataset, random search and the hand-designed baseline, while all methods keep validation
results and E6 cost results; (4) only if necessary reduce E1 seeds from 10 to 7 for all methods
equally. Do not reduce B below 50, do not return to 2-epoch candidate training, and never choose
the test-subset after seeing test scores.

### 5.12 Acceptance criteria for the revision

The revision satisfies the reviews only if all of the following hold:

- Every reported evaluation count equals the declared budget; unit tests demonstrate it.
- Every optimizer can reach every declared topology under S1; model applies every selected choice.
- Main results include multiple seeds, validation-only selection, held-out test evaluation, a
  random-search baseline, and nonparametric significance/effect sizes.
- Claims about exploration and landscapes are tied to measured quantities, not asserted.
- Related work and a positioning table engage OpenNAS, BenchENAS, psoCNN, Deligkaris, EvoXBench,
  PlatEMO, NASLib, NAS-Bench-Suite and NNI; the contribution claims no algorithmic novelty.
- The manuscript reports per-dataset results without raw cross-dataset means; MNIST/F-MNIST
  accuracy is credible after final retraining and compared with a hand-designed baseline.
- All results, seeds, configs and analysis scripts are reproducible from the repository.

## 6. Manuscript revision plan

- Working title: "QuietZero: A Controlled Empirical Study of Swarm-Intelligence Optimizers for
  Neural Architecture Search" (final wording can follow results).
- Structure: Abstract; Introduction (empirical question + honest contributions); Related Work
  (NAS paradigms; swarm-based NAS and prior systems; benchmarking platforms and positioning table);
  The QuietZero Framework (correct contract, budget accounting, shared encoding, evaluation
  backend, accurate checkpoint/observability description); The Nine Optimizers (faithful to code);
  Experimental Protocol (from Section 5: datasets/splits, spaces, budgets, seeds, baselines,
  metrics, statistics); Results (new tables/figures; clearly marked placeholders until runs are
  complete); Discussion (mechanistic interpretation, limitations, threats to validity); Conclusion;
  Software/Data availability; AI-use disclosure.
- Remove the old pilot's main tables/claims from the revised main text. The old JSON results and
  original manuscript are archived for provenance only; `docs/revision/review-triage.md` records the
  audit. If desired, a short transparency note can state that the harness was audited and corrected
  and all reported numbers were produced after the fixes.
- Venue deliverable: `docs/revision/venue-shortlist.md` with subscription/hybrid candidates and
  verified no-APC subscription route; author makes the final submission choice.
- Deliverables:
  1. `docs/revision/review-triage.md` — point-by-point verdict/evidence/action.
  2. `docs/revision/new-experiments.md` — the detailed protocol above, refined into runnable spec.
  3. `paper_revised.tex` (+ PDF if a TeX toolchain is available) — reframed manuscript with
     placeholder macros for results; original `paper.tex/pdf/md` untouched.
  4. Fixed framework + budget-enforcing benchmark harness + tests (in scope; full benchmark runs
     out of scope).
  5. `docs/revision/venue-shortlist.md` and `experiments/benchmark/README.md` (configs/commands).

## 7. Decisions left to the builder / open items

- Exact venue choice and submission deadline (author).
- Whether code fixes + runnable harness are wanted in this pass (recommended: yes; design assumes
  yes unless the author trims it).
- Whether to compile the revised PDF locally (requires installing a TeX distribution) or deliver
  `.tex` only.
- Final variable-depth S2 schema details if E5 is run.
- Whether to add a short transparency note about the original pilot in the revised manuscript or
  keep it only in the revision docs.

## 8. Risks

- **Compute overrun:** mitigate with phase-0 calibration, 10k/2k search split, tiered extensions,
  resumable per-evaluation logging.
- **Hiding bugs in rewritten code:** shared encoding + exhaustive/sampled invariant tests +
  budget-count tests + smoke runs before full jobs.
- **Weak or negative results:** the paper can still contribute a rigorous benchmark and platform
  audit; report honestly with CIs rather than force rankings.
- **Reviewer 2's novelty objection:** depends on measured dynamics/landscape analysis and
  positioning; cannot be guaranteed until results exist, so frame analyses as confirmatory/exploratory
  with clear questions.
- **Proxy split representativeness:** include optional full-data replication on one dataset (e.g.
  CIFAR-10 top-3 + random) if time allows, and disclose the proxy in the protocol.
