# QuietZero Reproducible Benchmark Harness

This package implements the revision benchmark protocol: fixed search budgets,
derived training seeds, validation-only selection, staged datasets, explicit
baselines, resumable raw logs and report tables. Every search run records the
actual number of training calls and fails if it differs from the declared
budget.

## Quick start (CLI)

Run commands from the repository root. The default preset is `core` and the
default output directory is `experiments/results_v2`.

```bash
# Smoke check: synthetic 8x8 data, no downloads, CPU-friendly.
# Use a separate output dir so smoke summaries can never satisfy a
# real pilot/core run at the same path.
python -m experiments.benchmark.runner --smoke --output-dir experiments/results_smoke

# Phase-0 pilot: pso + random on mnist, 3 seeds, B=20
python -m experiments.benchmark.runner --preset pilot --output-dir experiments/results_v2

# Core main benchmark preset
python -m experiments.benchmark.runner --preset core --output-dir experiments/results_v2

# Full preset (adds regularized evolution)
python -m experiments.benchmark.runner --preset full --output-dir experiments/results_v2
```

Optional flags:

```bash
python -m experiments.benchmark.runner \
  --preset core \
  --output-dir experiments/results_v2 \
  --datasets mnist,fashion_mnist \
  --methods pso,random \
  --seeds 0,1 \
  --no-resume
```

- `--preset {pilot,core,full}` (default `core`): selects methods, datasets, seeds,
  budget, population and search epochs from `experiments/benchmark/config.py`.
- `--output-dir PATH` (default `experiments/results_v2`): root for raw logs and
  summaries.
- `--datasets`, `--methods`, `--seeds`: comma-separated subsets with whitespace
  stripped; seeds are parsed as integers. Dataset names must belong to the
  selected preset (`pilot` only contains `mnist`); unknown names raise
  `ValueError`. These subset flags are ignored by `--smoke`.
- `--smoke`: uses the synthetic `smoke_datasets()` (no download) and overrides
  the run to preset `pilot`, method `random`, dataset `mnist`, seed `0`,
  budget `5`, and `search_epochs=1`; the given `output_dir` is still used.
- `--resume` / `--no-resume` (default resume enabled): with resume, completed
  runs whose summary has `"complete": true` are skipped; `--no-resume` re-runs
  them.

### Presets

| Preset | Methods | Datasets | Seeds | Budget | Population | Search epochs |
| --- | --- | --- | --- | --- | --- | --- |
| `pilot` | `pso`, `random` | `mnist` | `0, 1, 2` | 20 | 10 | 10 |
| `core` | 9 swarm (`aco`, `pso`, `abc`, `gwo`, `woa`, `cs`, `fa`, `ba`, `mfo`) + `random` | `mnist`, `fashion_mnist`, `cifar10`, `cifar100`, `svhn` | `0`–`9` | 100 | 10 | 10 |
| `full` | `core` methods + `evolution` (regularized evolution) | same as `core` | `0`–`9` | 100 | 10 | 10 |

The canonical optimizer defaults live in `experiments/benchmark/config.py`
(`METHOD_DEFAULTS`) and are frozen for the benchmark; no tuning on benchmark
datasets is performed.

### Search spaces

Only the **S1** space is implemented and runnable: two conv layers (filters
`[16, 32, 64]`, kernels `[3, 5]`, activations `['relu', 'tanh']`), two max/avg
pool layers with fixed `pool_size=2`, and two dense layers (units
`[64, 128, 256]`, activations `['relu', 'tanh']`). It has 12 effective choice
dimensions and 20,736 distinct topologies.

**S2 variable-depth search space / experiment E5 is a documented deferred
extension and is not implemented in the core harness.** The `E3`, `E5` and
`E4-full` extension suites are likewise not automated by the CLI; the harness
provides the core runnable pieces (E1 search runs, E2 landscape probes, E4
retraining/hand-designed baseline and E6 overhead measurement).

### Output layout

```text
<output-dir>/raw/<preset>/<dataset>/<space>/<method>/seed<N>.jsonl
<output-dir>/raw/<preset>/<dataset>/<space>/<method>/seed<N>.summary.json
```

Each `.jsonl` line is one candidate evaluation with `evaluation`, `topology`,
`reward`, `train_seconds`, `eval_seconds` and the derived `seed`. Summaries are
written atomically and include `n_evaluations`, `complete`, `best_reward`,
`validation_best`, `rewards`, `best_topology`, `settings_fingerprint`, preset
and search-epoch metadata. Search never touches the official test split; the
reward is validation accuracy.

## Data staging

`experiments/benchmark/data.py` provides `make_staged_datasets(name, root="./data", seed=0)`
for `mnist`, `fashion_mnist`, `cifar10`, `cifar100` and `svhn`. It returns a
per-dataset staged mapping `{"search": StagedDataset, "final": StagedDataset}`:

- `search` uses a deterministic stratified 10,000-train / 2,000-validation
  split for search and validation-only selection.
- `final` trains on the full official training set.
- Per-channel normalization statistics are computed from the training split
  only (search-train for `search`, full train for `final`).
- Cached split indices are stored under `experiments/benchmark/.cache/`
  (gitignored); torchvision raw data is stored under `./data` (gitignored).

## Python API

### E2: fitness-landscape probes

Decode each choice tuple with `schema.decode_choices(choices)`, train a model on
`datasets["search"]` through `RecordingBackend` semantics, and return
validation accuracy.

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
datasets = make_staged_datasets("mnist", root="./data", seed=0)
search_dataset = datasets["search"]
output_shape = int(np.unique(search_dataset.training_labels).size)
recording = RecordingBackend(
    PyTorchBackend(gpus=1 if torch.cuda.is_available() else 0),
    base_seed=0,
    split="validation",
    learning_rate=1e-3,
)

def evaluate(choices: tuple[int, ...]) -> float:
    topology = schema.decode_choices(choices)
    model = recording.create_model(
        topology, search_dataset.input_shape, output_shape
    )
    recording.train_model(model, search_dataset, batch_size=128, epochs=10)
    return recording.evaluate_model(model, search_dataset, batch_size=128)

landscape = run_landscape_probes(
    evaluate, schema, n_random=300, n_base=100, seed=0
)
```

`run_landscape_probes(evaluate_fn, schema, n_random=300, n_base=100, seed=0)`
returns random-probe fitness statistics, neighbor correlations, roughness,
neutrality fraction and fitness-distance correlation. Set `RecordingBackend(...,
augment=dataset_name in ("cifar10", "cifar100", "svhn"))` when probing
augmented datasets.

### E6: optimizer overhead microbenchmark

```python
from experiments.benchmark.config import S1_SEARCH_SPACE
from experiments.benchmark.overhead import measure_optimizer_overhead

method = "pso"
result = measure_optimizer_overhead(
    method, S1_SEARCH_SPACE, budget=100, population=10, repeats=3, seed=0
)
```

This times optimizer `generate_topology` / `update` calls against a zero-cost
dummy evaluator, separating optimizer overhead from training time. The result
contains `method`, `budget`, `calls`, `mean_seconds`, `per_eval_seconds` and
`repeats`.

### E4: final retraining and hand-designed baseline

`datasets` here is the per-dataset staged mapping
`{"search": StagedDataset, "final": StagedDataset}` returned by
`make_staged_datasets`, **not** a mapping from dataset names to mappings.
`retrain_and_test` uses `datasets["final"]`, trains on its final training split
and evaluates once on the held-out test split.

```python
import json
from pathlib import Path

from experiments.benchmark.data import make_staged_datasets
from experiments.benchmark.evaluate import evaluate_hand_designed, retrain_and_test

datasets = make_staged_datasets("mnist", root="./data", seed=0)
summary = json.loads(
    Path("experiments/results_v2/raw/core/mnist/S1/pso/seed0.summary.json")
    .read_text(encoding="utf-8")
)

result = retrain_and_test(
    summary["best_topology"], datasets, "mnist", seeds=[0]
)
baseline = evaluate_hand_designed(datasets, "mnist", seeds=[0])
```

Signatures:

- `retrain_and_test(topology, datasets, dataset_name, seeds, backend=None, epochs=None)`
- `evaluate_hand_designed(datasets, dataset_name, seeds, backend=None, epochs=None)`

When `epochs=None`, `FINAL_EPOCHS[dataset_name]` is used (`30` for
`mnist`/`fashion_mnist`, `50` for CIFAR/SVHN). Both return `test_accuracies`,
`mean_test_accuracy`, `std_test_accuracy` and `seeds`; the hand-designed
baseline uses the fixed `HAND_DESIGNED_TOPOLOGY` two-conv CNN.

### Report generation

```python
from experiments.benchmark.report import load_results, per_dataset_table, write_tables

summaries = load_results("experiments/results_v2")
table = per_dataset_table(summaries, preset="core")
# Pass preset="core" so pilot/smoke summaries in the same output directory
# never contaminate the core tables.
paths = write_tables(summaries, "experiments/results_v2/report", preset="core")
```

`load_results(results_dir)` recursively loads completed `*.summary.json` files.
`per_dataset_table(summaries, preset=None)` aggregates validation-best values per
dataset and method. `write_tables(summaries, out_dir, preset=None)` writes
`per_dataset_validation.csv` and, when test accuracies are present,
`per_dataset_test.csv`, returning a mapping of written paths. Test tables
aggregate one scalar per completed run (the retraining mean), so `n` counts
independent search runs rather than pooled retraining seeds.

### Post-run analysis (manuscript update pass)

```python
from pathlib import Path

from deepswarm.encoding import EncodingSchema
from experiments.benchmark.analyze import (
    export_curves, per_run_behavior, placeholder_report,
)
from experiments.benchmark.config import S1_SEARCH_SPACE

schema = EncodingSchema(S1_SEARCH_SPACE)
jsonl_paths = sorted((Path("experiments/results_v2") / "raw").rglob("seed*.jsonl"))

behavior = per_run_behavior(jsonl_paths, schema)          # per-run dynamics metrics
curves_pdf = export_curves(jsonl_paths, "experiments/results_v2/report/curves.pdf")
census = placeholder_report("paper_revised.tex", "experiments/results_v2")
# census["n_placeholders"], census["unique_placeholders"], census["complete_runs"]:
# replace a \PH{...} only when the artifact that fills it exists.
```

`behavior_metrics_from_records(records, schema)` computes one run's unique
fraction, mean pairwise Hamming distance, normalized per-dimension entropy and
best-so-far update count; `export_curves` renders one best-so-far validation
curve per run (Agg backend, headless-safe); `placeholder_report` strips LaTeX
comments and lists every `\PH{...}` in the manuscript alongside the completed
run summaries.

## Environment and dependencies

- Python 3.11.
- Dependencies (see root `requirements.txt`): PyTorch (`torch`), `torchvision`,
  NumPy (`numpy`), SciPy (`scipy`), PyYAML (`pyyaml`); tests use `pytest`.
  Install with `python -m pip install -r requirements.txt`.
- Install the CPU builds of `torch`/`torchvision` for the smoke check and unit
  tests. `--smoke` runs the real `PyTorchBackend` on the synthetic 8x8
  single-channel data (16 train / 8 validation / 8 test examples) for 1 epoch
  with budget 5 and downloads nothing.
- The `core` and `full` presets are intended for CUDA GPUs:
  `PyTorchBackend(gpus=1 if torch.cuda.is_available() else 0)` automatically uses
  one GPU when available. Datasets are downloaded once by `torchvision` into
  `./data`; split caches go to `experiments/benchmark/.cache/`; results go to
  `experiments/results_v2/` (both gitignored).

## Expected runtime (per revision spec §5.11)

Planning numbers assume ~2–4 s per 10-epoch candidate on the 10k/2k search split
on a single RTX 3060. The phase-0 calibration run (1 dataset, 2 methods, 3
seeds, B=20, plus one final retrain timing probe) must run first and replace
these assumptions.

- **E1 main benchmark (`core` / `full`)**: 55,000–60,000 candidate trainings ->
  ~30–70 GPU-hours (~1.5–3 days).
- **E2 landscape probes**: ~5,000–10,000 trainings -> ~3–8 GPU-hours.
- **E4 final retraining** (`core` = 1 seed per winner plus a 60-winner x 3-seed
  reliability subset): ~8–25 GPU-hours; retraining every winner with 3 seeds
  (`full` extension) can be several times this, so calibrate first.
- **E3 / E5 / E4-full extensions**: ~20–50 GPU-hours. Note that E5 (S2
  variable-depth) is a deferred extension and is not implemented here.
- **E6 overhead**: cheap; uses a dummy evaluator with no model training.
