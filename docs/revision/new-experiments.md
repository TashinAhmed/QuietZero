# New experiments: runnable equal-budget protocol

This document is the pre-specified, runnable protocol for the revision's
benchmark experiments (E1-E7). It is written against the implemented harness in
`experiments/benchmark/` (Python 3.11) and against the fixed search space in
`deepswarm/encoding.py`. Constants are copied from
`experiments/benchmark/config.py`; command and function names are copied from
`experiments/benchmark/runner.py`, `data.py`, `evaluate.py`, `landscape.py`,
`overhead.py`, `metrics.py`, `stats.py` and `report.py`.

The protocol is fixed before looking at results. Where the design document
leaves a detail open, this document makes an explicit pre-specification and
labels it as such.

## 1. Research questions

- **RQ1 - Efficacy over chance.** Do the swarm-intelligence optimizers find
  better architectures than uniform random search at the same number of
  training evaluations, on each dataset separately?
- **RQ2 - Comparative ranking and reliable pairwise differences.** How do the
  nine optimizers rank against each other, and which pairwise differences are
  large and reliable across seeds (effect sizes, corrected significance)?
- **RQ3 - Mechanism.** Can measured search dynamics (unique fraction, Hamming
  distance, per-dimension entropy, best-so-far update count) and measured
  fitness-landscape properties (neighbour correlation, roughness, neutrality)
  explain the dataset-dependent rankings?
- **RQ4 - Cost at equal evaluations.** At a fixed budget of training calls,
  how much wall-clock cost is training versus optimizer-only overhead, and how
  does anytime quality (AUC of best-so-far) differ between optimizers?
- **RQ5 - Generality.** Do the conclusions hold on additional datasets, on the
  S2 variable-depth space (secondary extension), and across budget/population
  settings?

## 2. Harness and commands

**Prerequisite.** The harness in `experiments/benchmark/` is implemented and
importable, dependencies are installed (`python -m pip install -r
requirements.txt`), and every command below is run from the repository root.
The canonical configuration is `experiments/benchmark/config.py`; the data
staging is `experiments/benchmark/data.py`; the CLI is
`experiments/benchmark/runner.py`.

### CLI commands

```bash
# Smoke check: synthetic 8x8 data, no downloads, CPU-friendly.
# Use a separate output dir so smoke summaries can never satisfy a real run.
python -m experiments.benchmark.runner --smoke --output-dir experiments/results_smoke

# Phase-0 pilot calibration: pso + random, mnist, seeds 0-2, B=20, 10 epochs.
python -m experiments.benchmark.runner --preset pilot --output-dir experiments/results_v2

# Core main benchmark preset.
python -m experiments.benchmark.runner --preset core --output-dir experiments/results_v2

# Full preset (adds regularized evolution to the core methods).
python -m experiments.benchmark.runner --preset full --output-dir experiments/results_v2
```

Optional subset flags (all exist in `runner._build_parser`):

```bash
python -m experiments.benchmark.runner \
  --preset core \
  --output-dir experiments/results_v2 \
  --datasets mnist,fashion_mnist \
  --methods pso,random \
  --seeds 0,1 \
  --no-resume
```

| flag | meaning |
| --- | --- |
| `--preset {pilot,core,full}` | Selects methods, datasets, seeds, budget, population and search epochs from `PRESETS` (default `core`). |
| `--output-dir PATH` | Root for raw logs and summaries (default `experiments/results_v2`). |
| `--datasets NAMES` | Comma-separated dataset subset; names must belong to the preset. Ignored by `--smoke`. |
| `--methods NAMES` | Comma-separated method subset. Ignored by `--smoke`. |
| `--seeds INTS` | Comma-separated integer seed subset. Ignored by `--smoke`. |
| `--smoke` | Forces preset `pilot`, method `random`, dataset `mnist`, seed `0`, budget `5`, one search epoch; keeps `--output-dir`. |
| `--resume` / `--no-resume` | Resume is the default: completed runs whose summary is `complete: true` and matches the requested spec are skipped. |

The same suite is callable from Python:

- `run_suite(preset_name, output_dir, datasets=None, methods=None, seeds=None, dataset_loader=None, backend_factory=None, resume=True, smoke=False, dataset_names=None)`;
- `run_single(spec, datasets, output_dir, backend=None, resume=True)` with
  `RunSpec(dataset, method, seed, budget, space="S1", population=10, preset="core", search_epochs=None)`.
- Post-run analysis (`experiments/benchmark/analyze.py`):
  `per_run_behavior(jsonl_paths, schema)` (behaviour metrics per run),
  `export_curves(jsonl_paths, out_path)` (best-so-far convergence figure),
  and `placeholder_report(paper_path, results_dir)` (enumerates the
  manuscript's `\PH{...}` placeholders against completed runs).

### Phases without a CLI subcommand

The harness does not automate E2, E3, E4, E5 or E6 through the CLI; run them
with the importable calls below (E5 has no implementation at all yet, see
section 3).

**E2 - landscape probes** (per dataset; `RecordingBackend` assigns the derived
per-evaluation seed before each training call and restores the optimizer RNG
streams):

```python
import numpy as np
import torch

from deepswarm.encoding import EncodingSchema
from deepswarm.model import PyTorchBackend
from experiments.benchmark.config import S1_SEARCH_SPACE
from experiments.benchmark.data import make_staged_datasets
from experiments.benchmark.landscape import run_landscape_probes
from experiments.benchmark.runner import RecordingBackend

schema = EncodingSchema(S1_SEARCH_SPACE)
dataset_name = "mnist"  # repeat for each of the five datasets
datasets = make_staged_datasets(dataset_name, root="./data", seed=0)
search_dataset = datasets["search"]
output_shape = int(np.unique(search_dataset.training_labels).size)
recording = RecordingBackend(
    PyTorchBackend(gpus=1 if torch.cuda.is_available() else 0),
    base_seed=0,
    split="validation",
    learning_rate=1e-3,
    augment=dataset_name in ("cifar10", "cifar100", "svhn"),
)

def evaluate(choices: tuple[int, ...]) -> float:
    topology = schema.decode_choices(choices)
    model = recording.create_model(topology, search_dataset.input_shape, output_shape)
    recording.train_model(model, search_dataset, batch_size=128, epochs=10)
    return recording.evaluate_model(model, search_dataset, batch_size=128)

landscape = run_landscape_probes(evaluate, schema, n_random=300, n_base=100, seed=0)
```

**E6 - optimizer overhead** (dummy zero-cost evaluator, no training):

```python
from experiments.benchmark.config import S1_SEARCH_SPACE
from experiments.benchmark.overhead import measure_optimizer_overhead

method = "pso"  # repeat for every method
result = measure_optimizer_overhead(
    method, S1_SEARCH_SPACE, budget=100, population=10, repeats=3, seed=0
)
```

**E4 - final retraining and hand-designed baseline** (`datasets` is the
per-dataset mapping `{"search": StagedDataset, "final": StagedDataset}` returned
by `make_staged_datasets`; `retrain_and_test` trains on `datasets["final"]` and
evaluates once on the official test split):

```python
import json
from pathlib import Path

from experiments.benchmark.data import make_staged_datasets
from experiments.benchmark.evaluate import evaluate_hand_designed, retrain_and_test

dataset_name = "mnist"
datasets = make_staged_datasets(dataset_name, root="./data", seed=0)
summary = json.loads(
    Path("experiments/results_v2/raw/core/mnist/S1/pso/seed0.summary.json")
    .read_text(encoding="utf-8")
)
result = retrain_and_test(summary["best_topology"], datasets, dataset_name, seeds=[0])
baseline = evaluate_hand_designed(datasets, dataset_name, seeds=[0, 1, 2])
```

**Aggregation and tables** (pass `preset` so pilot/smoke summaries in a shared
output directory cannot contaminate the core tables):

```python
from experiments.benchmark.report import load_results, per_dataset_table, write_tables

summaries = load_results("experiments/results_v2")
table = per_dataset_table(summaries, preset="core")
paths = write_tables(summaries, "experiments/results_v2/report", preset="core")
```

`write_tables` writes `per_dataset_validation.csv` and, when test accuracies are
present, `per_dataset_test.csv`.

## 3. Search spaces

### S1 (primary space, all datasets)

Skeleton (from `deepswarm.encoding.SKELETON`, configured by `S1_SEARCH_SPACE`):

```text
conv2d, pool2d, conv2d, pool2d, flatten, dense, dense
```

| # | layer | searched parameters | choices |
| --- | --- | --- | --- |
| 1 | conv2d | filters {16, 32, 64} x kernel_size {3, 5} x activation {relu, tanh} | 12 |
| 2 | pool2d | type {max, avg}; pool_size fixed {2} | 2 |
| 3 | conv2d | filters {16, 32, 64} x kernel_size {3, 5} x activation {relu, tanh} | 12 |
| 4 | pool2d | type {max, avg}; pool_size fixed {2} | 2 |
| 5 | flatten | none (fixed) | 1 |
| 6 | dense | units {64, 128, 256} x activation {relu, tanh} | 6 |
| 7 | dense | units {64, 128, 256} x activation {relu, tanh} | 6 |

- **12 independent choice dimensions** (3 per conv x 2 convs, 1 per pool x 2
  pools, 2 per dense x 2 dense layers).
- **20,736 distinct topologies**:
  `(3*2*2)^2 * 2^2 * (3*2)^2 = 144 * 4 * 36 = 20,736` (`EncodingSchema.space_size`).
- The pooling choice is stored as `pool_type` (the schema maps the search-space
  key `type` to the topology key `pool_type`); `pool_size` is fixed at 2 and is
  not a choice dimension.
- No dropout (or any other option) is searched. The model builder can construct
  dropout nodes, but S1 never contains them.

### S2 (variable-depth generality space, secondary extension)

S2 is the secondary generality space: up to 4 conv-pool stages, each with an
enable coordinate (at least 2 stages active when decoding), each active stage
choosing filters {32, 64, 128} x kernel {3, 5} x activation {relu, tanh} x pool
{max, avg}, followed by two dense layers with units {128, 256, 512} x
activation {relu, tanh}. It is not part of the `core` or `full` presets.

**The current harness does not implement S2.** `EncodingSchema` and
`DynamicNet` would need to be extended (enable coordinates, active-stage
decoding, the at-least-2-active constraint) and covered by tests before E5 can
run. Until then E5 is deferred and no S2 number may be reported.

## 4. Datasets, splits and preprocessing

| dataset | input shape (C x H x W) | classes | loader |
| --- | --- | --- | --- |
| mnist | 1 x 28 x 28 | 10 | torchvision `MNIST` |
| fashion_mnist | 1 x 28 x 28 | 10 | torchvision `FashionMNIST` |
| cifar10 | 3 x 32 x 32 | 10 | torchvision `CIFAR10` |
| cifar100 | 3 x 32 x 32 | 100 | torchvision `CIFAR100` |
| svhn | 3 x 32 x 32 | 10 | torchvision `SVHN` |

Raw data is downloaded once by torchvision into `./data` (gitignored).
`make_staged_datasets(name, root="./data", seed=0)` returns a per-dataset
mapping `{"search": StagedDataset, "final": StagedDataset}` of dataclass
`StagedDataset(training_examples, training_labels, validation_examples,
validation_labels, testing_examples, testing_labels, input_shape)`.

**Fixed stratified split (seed 0).** From the official training set, select
**2,000 validation examples** stratified by class label
(`stratified_split_indices(y, n_val=2000, seed=0)`); from the remaining training
pool, select **10,000 training examples** stratified by class
(`stratified_subset_indices`, `SEARCH_SPLIT = {"train_per_dataset": 10000,
"val_per_dataset": 2000}`). The same saved indices are reused by every method,
seed and dataset run. Split indices are cached as `.npz` under
`experiments/benchmark/.cache/` (`split_cache_path(name, root, seed)` ->
`{name}_seed0_splits.npz`, gitignored).

**Stages.**

- `search`: 10,000 train / 2,000 validation examples for candidate training and
  validation-only selection.
- `final`: the full official training set (which already contains the 2,000
  validation examples, since they are drawn from it) used for final
  retraining; the official test set is evaluated once per final model and is
  never used for selection or fallback decisions.

**Normalization.** Per-channel mean/std (`normalize_per_channel`, over N, H, W)
is computed on training data only: the 10,000-example search-training subset
for the `search` stage, and the full official training set for the `final`
stage. All splits of a stage are normalized with that stage's training
statistics; every reported test accuracy comes from the `final` stage, i.e.
normalized with final-training statistics.

**Augmentation.** Only for the 32 x 32 RGB datasets `cifar10`, `cifar100` and
`svhn` (`AUGMENT_DATASETS` in `runner.py` and `evaluate.py`): random crop with
padding 4 plus horizontal flip during training, identical for all candidates.
MNIST and Fashion-MNIST use no augmentation.

## 5. Training and evaluation protocol

### Candidate training (search)

- Adam with learning rate **1e-3** (default betas), cross-entropy loss, batch
  size **128**, **10 epochs** (`PRESETS[*].search_epochs = 10`).
- Reward = **validation accuracy** on the 2,000-example validation split
  (`RecordingBackend(split="validation")`); the search never evaluates the test
  split.
- Deterministic per-evaluation seed: `derive_seed(run_seed, evaluation_index)`
  = `np.random.SeedSequence([run_seed, evaluation_index]).generate_state(1, dtype=np.uint32)[0]`.
  `RecordingBackend` assigns this seed before each training call (weight
  initialization uses the seed of the upcoming call), and restores the
  Python/NumPy/Torch RNG state afterwards so the optimizer's own stochastic
  trajectory is not perturbed. Every method therefore sees the same
  training-noise schedule for a given `(dataset, seed, evaluation_index)`.
- Exact budget accounting: `DeepSwarm.find_architecture(max_evaluations=B)`
  counts every training call, clips a generation's batch to the remaining
  budget, and `run_single` asserts `RecordingBackend.calls == B`,
  `evaluation_count == B` and one recorded evaluation per call.

### Final retraining and test evaluation

- `retrain_and_test(topology, datasets, dataset_name, seeds, backend=None, epochs=None)`
  retrains from scratch on `datasets["final"]` with the same Adam (1e-3), batch
  size 128 and augmentation, using `FINAL_EPOCHS[dataset_name]` when
  `epochs=None`, and evaluates **once on the official test split per training
  seed**.
- The hand-designed CNN is retrained and tested by
  `evaluate_hand_designed(datasets, dataset_name, seeds, backend=None, epochs=None)`,
  which calls `retrain_and_test` with `HAND_DESIGNED_TOPOLOGY`.
- Retraining seeds are derived from the search seed with the existing
  `derive_seed(search_seed, k)`: the single `core` winner retrain uses `k=0`;
  a three-seed retrain uses `k=0,1,2` (pre-specification: the design fixes the
  reliability-subset rule but not the seed schedule, so it is fixed here). The
  hand-designed baseline is evaluated with seeds `[0, 1, 2]` per dataset
  (pre-specification: it is cheap compared with the search and gives its
  spread).

| dataset | final epochs |
| --- | --- |
| mnist | 30 |
| fashion_mnist | 30 |
| cifar10 | 50 |
| cifar100 | 50 |
| svhn | 50 |

### Selection before test

For each `(method, dataset, seed)`, select the topology with the highest
validation reward at B; ties go to the earliest evaluation index. All test
evaluations are batched after the selected topologies and retraining recipes
are frozen, and the test set is never used for selection or fallback
decisions. Results are always reported per dataset; raw accuracies are never
averaged across datasets.

### E4 retraining rule

- `core`: retrain every selected winner once (`k=0`), plus a pre-specified
  60-run reliability subset at three seeds each. The subset is deterministic:
  take all complete core runs sorted by `(dataset, method, seed)`, permute with
  `np.random.RandomState(0)`, and keep the first 60. The `k=0` retrain of a
  selected winner counts as the first of its three reliability seeds, so the
  subset adds two more retrains per selected run (60 x 3 = 180 reliability
  retrains in total, i.e. 120 beyond the already-planned single retrains -
  matching the design's `~500 + 120` planning arithmetic).
- `full`: retrain every winner with all three seeds (`k=0,1,2`).

```python
import numpy as np
from experiments.benchmark.report import load_results

summaries = load_results("experiments/results_v2")
core_runs = sorted(
    (s for s in summaries if s.get("preset") == "core"),
    key=lambda s: (s["dataset"], s["method"], s["seed"]),
)
order = np.random.RandomState(0).permutation(len(core_runs))
reliability_subset = [core_runs[int(i)] for i in order[:60]]
```

## 6. Optimizer configuration

All algorithm-specific hyperparameters are frozen (no tuning on benchmark
datasets). The table is generated from `METHOD_DEFAULTS`; population keys come
from `optimizer_settings` (`_POPULATION_KEY`, default `population_size`).

| method | population key = 10 | frozen settings (`METHOD_DEFAULTS`) | evals per generation/cycle | horizon at B=100, N=10 |
| --- | --- | --- | --- | --- |
| aco | ant_count = 10 | alpha = 1.0, beta = 1.0, rho = 0.1, q = 1.0 | N | 10 generations |
| pso | swarm_size = 10 | w = 0.7, c1 = 1.5, c2 = 1.5, v_max = 0.2 | N | 10 generations |
| abc | colony_size = 10 | limit = 5 | 2N | 5 cycles |
| gwo | pack_size = 10 | none beyond population | N | 10 generations |
| woa | population_size = 10 | b = 1.0 | N | 10 generations |
| cs | population_size = 10 | pa = 0.25, beta = 1.5 | N | 10 generations |
| fa | population_size = 10 | alpha = 0.2, beta0 = 1.0, gamma = 1.0 | N | 10 generations |
| ba | population_size = 10 | f_min = 0.0, f_max = 2.0, alpha = 0.9, gamma = 0.9, a0 = 1.0, r0 = 0.5 | N | 10 generations |
| mfo | population_size = 10 | b = 1.0 | N | 10 generations |
| random | (none) | uniform over the S1 choice space | 1 | 100 draws |
| evolution | population_size = 10 | tournament_size = 5, one-coordinate mutation | 1 | 100 evaluations |

Population keys: `swarm_size` = 10 (PSO), `colony_size` = 10 (ABC),
`pack_size` = 10 (GWO), `ant_count` = 10 (ACO), `population_size` = 10
(WOA, CS, FA, BA, MFO, evolution).

**ACO heuristic note.** ACO's `beta` multiplies a uniform heuristic (`eta = 1`),
so `beta` is inert at these settings and must not be presented as an active
equation term.

**Generation horizon.** `optimizer_settings` computes
`max_iterations = ceil(B / evals_per_generation)`, with
`evals_per_generation = 2 * population` for ABC and `population` for
ACO/PSO/GWO/WOA/CS/FA/BA/MFO. The exact budget controller in
`DeepSwarm.find_architecture` clips any remainder, and **every method receives
exactly B training calls**, verified by `RecordingBackend.calls == B`. At
B = 100 and N = 10 this is 10 generations for the single-N methods, 5 cycles
for ABC, 100 draws for random search and 100 evaluations for regularized
evolution.

## 7. Baselines

1. **Uniform random search** (`RandomSearch`): samples a uniform position in
   the 12-dimensional S1 space with `np.random.rand(dimension_count)` and
   decodes it; identical space, split, seed schedule, budget and training
   protocol. It is the reference for RQ1 and for the normalized improvement.
2. **Hand-designed CNN** (`HAND_DESIGNED_TOPOLOGY`): conv 32 filters, kernel 3,
   relu; max pool 2; conv 64 filters, kernel 3, relu; max pool 2; flatten;
   dense 128 relu; dense 128 relu. Trained with the final protocol
   (`evaluate_hand_designed`) and used as the human baseline and as the 95%
   threshold reference (section 9).
3. **Regularized evolution** (`RegularizedEvolution`): population 10,
   tournament size 5, one-coordinate uniform mutation with age-based
   replacement; included in the `full` preset (E1 `full` has 11 methods; E1
   `core` has 10).

## 8. Experiment matrix

| ID | purpose | factors | size | reviewer mapping |
| --- | --- | --- | --- | --- |
| E1 | Main benchmark | 9 swarm + random (+ evolution in `full`) x 5 datasets x 10 seeds x B=100, S1 | 10-11 x 5 x 10 x 100 candidate trainings | R1.2, R1.4, R1.5, R3.4-R3.8 |
| E2 | Search dynamics and landscape analysis | Reuse E1 logs; per dataset 300 uniform-random architectures + 100 base architectures x 16 one-coordinate neighbours | 2,000 trainings/dataset (incl. base evaluations) | R1.5, R2, R3.6 |
| E3 | Budget/population scaling | CIFAR-10 and Fashion-MNIST, 10 methods, 5 seeds, B in {50,100,200}, N in {5,10,20} | subset of E1 extended | R2, R3.4, R3.6 |
| E4 | Final test and human baseline | Final retraining of all E1 winners and the hand-designed CNN | 1 + reliability seeds per selected run | R1.5, R3.8 |
| E5 | Variable-depth generality | S2 on CIFAR-10 and Fashion-MNIST, 9 swarm + random, n=5 seeds, B=100 | deferred (needs S2 support) | R3.2, R3.3 |
| E6 | Operator-overhead microbenchmark | Each optimizer for B=100 with a dummy zero-cost evaluator | cheap | R1.3, R3.6 |
| E7 | Platform positioning | Capability table vs EvoXBench, PlatEMO, NASLib, NAS-Bench-Suite, NNI, BenchENAS, OpenNAS, psoCNN | table only | R1.1, R2 |

### E1 - Main benchmark

`core`: 10 methods x 5 datasets x 10 seeds x 100 evaluations =
**50,000 candidate trainings**. `full`: 11 methods (adds evolution) x 5 x 10 x
100 = **55,000 candidate trainings**. Run with
`python -m experiments.benchmark.runner --preset core --output-dir experiments/results_v2`
(or `--preset full`). Raw logs are the source for all search-dynamics metrics.

### E2 - Search dynamics and landscape analysis

Landscape probes are run per dataset with
`run_landscape_probes(evaluate, schema, n_random=300, n_base=100, seed=0)`
(section 2 code): 300 uniform-random architectures plus 100 base architectures
with all 16 one-coordinate neighbours each. The probe evaluator trains every
sampled architecture, so the per-dataset total is 300 + 100 x (1 + 16) = 2,000
trainings per dataset (10,000 over five datasets). Search-dynamics metrics are
computed from the E1 JSONL topologies with `metrics.py`.

### E3 - Budget/population scaling

Full-preset extension on CIFAR-10 and Fashion-MNIST: 10 methods, 5 seeds,
B in {50, 100, 200}, N in {5, 10, 20}. Pre-specified cells: B in {50, 100, 200}
at N = 10, and N in {5, 10, 20} at B = 100, with the (B=100, N=10) cell shared
= 5 cells per (method, dataset, seed). The CLI has no subcommand for this; run
each cell with
`run_single(RunSpec(dataset=..., method=..., seed=..., budget=..., population=..., preset="core"), datasets, output_dir)`
using `make_staged_datasets(dataset, root="./data", seed=0)`.
**Use a distinct output directory per (B, N) cell** — for example
`experiments/results_e3/B{budget}_N{population}` — because `run_single` writes
to `raw/{preset}/{dataset}/{space}/{method}/seed{seed}.jsonl` under the output
directory and a re-run with a different budget/population replaces a
non-matching summary. Never point an E3 cell at the E1 output directory
(`experiments/results_v2`), or the E1 results and the E4 reliability-subset
selection would be overwritten or mixed.

### E4 - Final test and human baseline

Final retraining and test evaluation of every E1 winner plus the hand-designed
CNN, following section 5: `core` = one retrain seed per winner + the 60-run
reliability subset with three seeds each; `full` = three seeds per winner.
Executed with `retrain_and_test` and `evaluate_hand_designed`.

### E5 - Variable-depth generality

S2 on CIFAR-10 and Fashion-MNIST with the 9 swarm optimizers + random search,
n = 5 seeds, B = 100, once S2 exists. **The current harness does not implement
S2**, so E5 is deferred: it requires extending `EncodingSchema`/`DynamicNet`
plus tests first, and it is not part of the `core` or `full` presets.

### E6 - Operator-overhead microbenchmark

For each of the 9 swarm optimizers and both baselines (random, evolution),
where compatible with the dummy evaluator:
`measure_optimizer_overhead(method, S1_SEARCH_SPACE, budget=100, population=10, repeats=3, seed=0)`.
Reports optimizer-only wall-clock (`mean_seconds`, `per_eval_seconds`) and the
number of generate/update calls, separate from training time.

### E7 - Platform positioning

Capability table against EvoXBench, PlatEMO, NASLib, NAS-Bench-Suite, NNI,
BenchENAS, OpenNAS and psoCNN. **No experiments are run for E7**; it is a
table-only deliverable.

## 9. Metrics and statistical analysis

### Quality (E1/E4)

- **Best-so-far validation accuracy**: `metrics.best_so_far(rewards)`, the
  running maximum of the per-evaluation validation rewards.
- **Final best validation accuracy at B**: the last value of the best-so-far
  curve, recorded as `validation_best` (= `best_reward`) in the summary.
- **Normalized improvement over random search at B**: for a method `m` and the
  paired random-search run on the same dataset and seed, first convert the
  harness's percent-scale rewards to fractions, `a = reward / 100` (the
  backend returns accuracy in percent, 0-100), then
  `I = (a_m - a_random) / (1 - a_random)` (`I = 0` if `a_random >= 1`); report
  the per-dataset mean and bootstrap CI. This formula is pre-specified here
  because the design names the metric without a formula.
- **AUC of best-so-far**: `metrics.auc_best_so_far(rewards)` = sum of the
  best-so-far curve divided by B (length-normalized).
- **Evaluations to reach 95% of hand-designed validation accuracy**: train
  `HAND_DESIGNED_TOPOLOGY` once per dataset on the search split with the
  candidate protocol (seed 0) and evaluate on the 2,000 validation examples,
  giving `a_hand_val`; the threshold is `0.95 * a_hand_val`. For each run,
  report the first evaluation index whose best-so-far accuracy reaches it,
  right-censored at B ("not reached") together with the reach fraction.
  (`evaluate_hand_designed` returns only the final test accuracy, so this
  validation reference is a separate run.)
- **Final retrained test accuracy**: `mean_test_accuracy` over retraining seeds
  from `retrain_and_test`, reported per dataset and never averaged across
  datasets.

### Search behavior (E1 JSONL, `metrics.py`)

- **Unique fraction**: `metrics.unique_fraction(topologies, schema)`.
- **Mean pairwise Hamming distance**: `metrics.mean_pairwise_hamming(topologies, schema)`.
- **Normalized per-dimension entropy**: `metrics.dimension_entropy(topologies, schema)`
  (mean over dimensions of `H / log2(|values|)`).
- **Best-so-far update count**: number of strictly improving steps,
  `int(np.sum(np.diff(metrics.best_so_far(rewards)) > 0))`.

### Landscape (E2)

From `run_landscape_probes` and its return value:

- **Random fitness statistics**: mean, std, best (`mean_random_fitness`,
  `std_random_fitness`, `best_random_fitness`) and quantiles computed from
  `random_fitness`.
- **1-step neighbour correlation**: Pearson and Spearman over all
  `(base, neighbour)` pairs (`neighbor_correlation_pearson`,
  `neighbor_correlation_spearman`).
- **Roughness**: mean `|Δf|` over the 16 single-coordinate neighbours
  (`roughness`).
- **Neutrality fraction**: fraction of neighbours with `|Δ| <= 1e-12`
  (`neutrality_fraction`; tolerance `_NEUTRALITY_TOL = 1e-12`).
- **Local-optima fraction**: fraction of base architectures with no strictly
  better neighbour (equal-fitness neighbours count as the same plateau)
  (`local_optima_fraction`, returned by `run_landscape_probes`).
- **Fitness-distance correlation** (returned as an extra diagnostic).

### Cost (E1 JSONL + E6)

Wall-clock `train_seconds` and `eval_seconds` per evaluation (JSONL), total
search wall time (`wall_seconds` in the summary), and optimizer-only overhead
from E6 (`mean_seconds`, `per_eval_seconds`).

### Statistics (`stats.py`)

- Per-dataset mean, median, std and percentile bootstrap 95% CI
  (`bootstrap_ci(values, statistic=np.mean, n_boot=2000, alpha=0.05, seed=0)`).
- Friedman omnibus across methods per dataset (`friedman_test(samples)` where
  `samples` maps method -> paired per-seed scores); a rank-based aligned-rank
  summary across datasets is used for the cross-dataset summary.
- Pairwise two-sided Wilcoxon signed-rank with Holm correction and Cliff's
  delta (`wilcoxon_posthoc(scores)`; rows contain `pvalue_raw`, `pvalue_holm`,
  `significant`, `cliffs_delta`, `win_rate_a`).
- One-sided Wilcoxon against random search with win rate. Each comparison
  pairs the control first (`method_a = "random"`), so the alternative that
  the swarm method is better is `alternative="less"`:
  `wilcoxon_posthoc(scores, control="random", alternative="less")`. The
  method's win rate is the fraction of paired seeds where the method beats
  random, computed directly as `float(np.mean(b > a))` on the pair (ties count
  as non-wins; equivalently `1 - win_rate_a` only when no paired seed ties).
  The one-sided comparisons are Holm-corrected within the family emitted by
  one `wilcoxon_posthoc(..., control="random")` call (9 comparisons at the
  core preset), which is separate from the 45-comparison two-sided family.
- Spearman correlations with permutation p-values for mechanism analyses,
  explicitly labelled exploratory (`spearman_permutation(x, y, n_perm, seed)`
  in `stats.py`; two-sided p-value from seeded y-permutations with the
  `(count + 1) / (n_perm + 1)` correction).

n = 10 seeds, all seeds reported (no cherry-picking). The **primary outcome is
pre-specified as best validation accuracy at B**; final test accuracy is
secondary and reported per dataset.

## 10. Presets, calibration and fallback

| preset | methods | datasets | seeds | budget B | population N | search epochs |
| --- | --- | --- | --- | --- | --- | --- |
| pilot | pso, random | mnist | 0, 1, 2 | 20 | 10 | 10 |
| core | 9 swarms + random (10 methods) | mnist, fashion_mnist, cifar10, cifar100, svhn | 0-9 | 100 | 10 | 10 |
| full | core + evolution (11 methods) | same as core | 0-9 | 100 | 10 | 10 |

**Pilot calibration (phase 0).** Run `--preset pilot` (1 dataset, 2 methods,
3 seeds, B=20, 10 epochs) plus one final-retrain timing probe before any large
run. It measures seconds per candidate and seed variance, and replaces the
planning estimates below.

**Measured phase-0 calibration** (executed 2026-12-23, single RTX 3060 12 GB,
CUDA 13, torch 2.14.1+cu130): the 120 pilot candidate trainings (10 epochs each
on the 10,000/2,000 MNIST search split) completed in 4.9 minutes wall time
(~2.4 s per candidate training); the final-retrain timing probe (30 epochs on
the full 60,000-image training set, one official-test evaluation of the best
pilot winner) took 43.2 s and scored 99.1 percent test accuracy; E6 optimizer
overhead measured 0.7-5.3 ms per evaluation across all eleven methods (100
calls each, 3 repeats; `experiments/results_v2/overhead/e6_overhead.json`).
Pilot outcomes (n=3 seeds per method): PSO 98.80 +/- 0.00 validation-best,
random search 98.85 +/- 0.15 (raw JSONL records under
`experiments/results_v2/raw/pilot/`; behaviour metrics and convergence figure
under `experiments/results_v2/report/`).

**Planning projections** (measured x scale factor, replacing the spec 5.11
estimates): E1 55,000 candidate trainings (`full`) -> ~37 GPU-hours; E2
10,000 trainings -> ~6.7 GPU-hours; E4 `core` 230 retrains (50 winners + the
60-run reliability subset at three seeds) -> under 3 GPU-hours; E6 negligible.

**Pre-specified fallback order** if calibration shows the `core` preset exceeds
the available budget (all decisions are made before looking at test results,
and all methods keep validation results and E6 cost results):

1. Shrink the E4 reliability subset from 60 to 30 winners.
2. Reduce E2 probes from 300 + 100 to 200 + 50 architectures.
3. Report final test accuracy for a validation-selected subset: per dataset the
   top-3 swarm methods, random search and the hand-designed baseline, selected
   on validation before any test evaluation.
4. Only if necessary, reduce E1 seeds from 10 to 7 for all methods equally.

Never reduce B below 50, never return to 2-epoch candidate training, and never
choose a subset after seeing test scores.

## 11. Recording format and reproducibility

**Output layout** (`run_single`):

```text
{output_dir}/raw/{preset}/{dataset}/{space}/{method}/seed{seed}.jsonl
{output_dir}/raw/{preset}/{dataset}/{space}/{method}/seed{seed}.summary.json
```

**JSONL records** - one line per candidate evaluation, with fields
`evaluation`, `topology`, `reward`, `train_seconds`, `eval_seconds`, `seed`.
`seed` is the derived per-evaluation training seed.

**Summary fields** (`.summary.json`, written atomically): `dataset`, `space`,
`method`, `seed`, `budget`, `population`, `preset`, `search_epochs`,
`best_reward`, `validation_best`, `n_evaluations`, `complete`,
`wall_seconds`, `records_path`, `optimizer_class`, `settings_fingerprint`,
`git_commit`, `package_versions` (python/torch/torchvision/numpy/scipy/
matplotlib), `device`, `rewards`, `best_topology`.

**Resume.** With resume enabled (default), a run is skipped only when its
summary has `"complete": true` and matches the requested spec on dataset,
space, method, seed, budget, population, preset, search epochs and
`settings_fingerprint`. `--no-resume` re-runs everything; an interrupted rerun
deletes the stale summary before writing new records.

**Metadata.** `settings_fingerprint`, `git_commit`, `package_versions` and
`device` are recorded in every summary, so each result file carries its own
provenance; no separate `RUN_METADATA.md` is required.

**Determinism and hygiene.** All scripts are deterministic given the seeds and
device. Verify the harness before a campaign with
`python -m experiments.benchmark.runner --smoke --output-dir experiments/results_smoke`
and `python -m pytest tests -q`. Raw data, split caches (`./data`,
`experiments/benchmark/.cache/`) and large result artifacts/checkpoints are
gitignored and never committed; only aggregated tables and the protocol
documents are versioned.

## 12. Acceptance criteria

The revision satisfies the reviews only if all of the following hold:

- Every reported evaluation count equals the declared budget; unit tests
  demonstrate it.
- Every optimizer can reach every declared topology under S1; the model
  applies every selected choice.
- Main results include multiple seeds, validation-only selection, held-out
  test evaluation, a random-search baseline, and nonparametric
  significance/effect sizes.
- Claims about exploration and landscapes are tied to measured quantities,
  not asserted.
- Related work and a positioning table engage OpenNAS, BenchENAS, psoCNN,
  Deligkaris, EvoXBench, PlatEMO, NASLib, NAS-Bench-Suite and NNI; the
  contribution claims no algorithmic novelty.
- The manuscript reports per-dataset results without raw cross-dataset means;
  MNIST/F-MNIST accuracy is credible after final retraining and compared with
  a hand-designed baseline.
- All results, seeds, configs and analysis scripts are reproducible from the
  repository.
- Every protocol constant in this document matches
  `experiments/benchmark/config.py` (enforced by
  `test_protocol_matches_harness_config`).
- Every reported benchmark number is traceable to a raw JSONL file produced by
  the harness.
- Final manuscript placeholders are replaced only from generated tables, not
  from hand-entered numbers.

## Deviations

Points where the design/plan and the current implementation differ; the
implementation is authoritative for what is described above.

1. **Final split wording.** The design says final retraining uses "the full
   official training set plus the 2,000 validation samples". The code
   (`data._build_staged_datasets`) trains the `final` stage on the full
   official training set; because the 2,000 validation examples are drawn from
   that same set, this is exactly their union - no samples outside the
   official training set are added.
2. **E6 fixed-reference-architecture variant.** The design's E6 lists a dummy
   zero-cost evaluator and a fixed reference architecture as overhead
   reference points; the harness (`overhead.measure_optimizer_overhead`) and
   the matrix above cover the optimizer-only dummy-evaluator variant. The
   fixed-architecture variant is a candidate extension for the results phase
   and is not pre-specified here.
3. **Aligned-rank cross-dataset summary.** The design mentions an aligned-rank
   summary across datasets as an alternative to per-dataset Friedman; the
   harness exposes no aligned-rank helper, so it would be computed by the
   analysis script (or reported per dataset only). Not implemented in the
   current harness.

Resolved during implementation (no longer deviations): the local-optima
fraction is returned by `run_landscape_probes` (`local_optima_fraction`);
Spearman permutation p-values are provided by `stats.spearman_permutation`; and
run summaries now record `git_commit`, `package_versions` and `device`.
