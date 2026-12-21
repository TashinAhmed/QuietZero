# QuietZero Framework Fixes and Benchmark Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make QuietZero's encoders, model builder, optimizers and evaluation loop faithful and budget-exact, and deliver a runnable, tested benchmark harness implementing the approved revision protocol.

**Architecture:** One shared `EncodingSchema` replaces the eight duplicated `topology_dict[layer_type]` decoders and matches ACO's construction schema; `model.py` honors every configured choice; `DeepSwarm` enforces an exact training-call budget; a new `experiments/benchmark/` package provides frozen canonical configs, reproducible splits/data staging, a recording runner, baselines, metrics/landscape/statistical analysis and overhead measurement.

**Tech Stack:** Python 3.11, PyTorch/torchvision, NumPy, SciPy, PyYAML, pytest.

**Spec:** `docs/superpowers/specs/2026-12-21-quietzero-revision-design.md`

## Global Constraints

- Python 3.11 (`C:\Users\tashin\AppData\Local\Programs\Python\Python311\python.exe`); install only the packages needed for tests (`pytest`, `numpy`, `scipy`, `pyyaml`, CPU `torch`/`torchvision` if full model tests are to run).
- Working directory is `C:\WORKS\QuietZero`; use forward slashes in plan paths but Windows paths in commands only where needed.
- Original submission files `paper.tex`, `paper.pdf`, `paper.md` are never modified by this plan.
- S1 space: two conv layers with filters `[16, 32, 64]`, kernels `[3, 5]`, activations `['relu', 'tanh']`; two pool layers with type `['max', 'avg']` and fixed `pool_size=2`; two dense layers with units `[64, 128, 256]`, activations `['relu', 'tanh']`. Effective choice dimensions = 12, distinct topologies = 20,736.
- Canonical optimizer defaults: ACO 10 ants, alpha=1, beta=1, rho=0.1, q=1; PSO w=0.7, c1=c2=1.5, v_max=0.2, initial velocity uniform in [-v_max, v_max]; ABC colony=10, limit=5; GWO pack=10; WOA pop=10, b=1; CS pop=10, pa=0.25, beta=1.5; FA pop=10, alpha=0.2, beta0=1.0, gamma=1.0; BA pop=10, f_min=0, f_max=2, alpha=0.9, gamma=0.9, a0=1.0, r0=0.5; MFO pop=10, b=1. No tuning on benchmark datasets.
- Budget semantics: every method trains exactly `B` candidates when orchestrated by `DeepSwarm(find_architecture(max_evaluations=B))`; N=10; generation horizon per optimizer is derived from B and N (`ceil(B / evals_per_generation)`), with extra generations clipped by the orchestrator.
- Existing tests in `tests/test_*.py` that encode the old buggy behavior may be updated only to assert the corrected behavior; record each in the commit message.
- Never use the official test split for selection; search uses validation only.

## Review Focus

1. **Exact per-method evaluation count** (`DeepSwarm` with `max_evaluations=B`): FA/ABC/ACO must not overrun or underrun B; a wrong count must fail a test.
2. **Per-layer independence in decoders**: changing coordinate of conv layer 2 must never change conv layer 1; pooling node must keep `type='pool2d'` and a separate `pool_type`.
3. **Choice faithfulness in the model builder**: every declared activation (`relu`, `tanh`, `leaky_relu`), both pooling types, and arbitrary chain length must affect the built `nn.Module`; unknown activation fails loudly.
4. **Validation/test isolation and normalization**: search reward comes from validation split; test split is untouched; normalization stats are computed from training split only.
5. **Reproducibility/resume**: repeated runs with same seed/evaluation index produce identical training seeds and recorded files are written safely for every completed run.

---

### Task 1: Shared encoding schema and decoder refactor

**Files:**
- Create: `deepswarm/encoding.py`
- Modify: `deepswarm/pso.py`, `deepswarm/abc.py`, `deepswarm/gwo.py`, `deepswarm/woa.py`, `deepswarm/cs.py`, `deepswarm/fa.py`, `deepswarm/ba.py`, `deepswarm/mfo.py`, `deepswarm/aco.py`
- Test: `tests/test_encoding.py`

**Interfaces:**
- Produces:
  - `SKELETON = ("conv2d", "pool2d", "conv2d", "pool2d", "flatten", "dense", "dense")`
  - `@dataclass(frozen=True) class Dimension: layer_index: int; layer_type: str; param: str; source_param: str; values: tuple`
  - `class EncodingSchema(__init__(self, search_space: dict, skeleton: Sequence[str] = SKELETON))`
    - attributes `search_space: dict`, `dimensions: tuple[Dimension, ...]`, `fixed: dict[int, dict[str, Any]]`, properties `dimension_count: int`, `space_size: int`
    - `decode(self, position: Sequence[float]) -> list[dict]`
    - `decode_choices(self, choices: Sequence[int]) -> list[dict]`
    - `encode_choices(self, topology: Sequence[dict]) -> tuple[int, ...]`
    - `legacy_topology_map(self) -> list[dict]`
  - `class EncodingMixin` with `_init_encoding(self, search_space: dict) -> None` setting `self._encoding`, `self.topology_map`, `self.dimensions`; `_discretize_position(self, position) -> list[dict]`; `_create_topology_map(self) -> tuple[list[dict], int]` (compat wrapper).
- Pool parameter alias: search-space key `type` on `pool2d` becomes output key `pool_type`; output pool node is `{'type': 'pool2d', 'pool_type': value, 'pool_size': 2}`. Fixed single-value params (`len(values) == 1`) are not choice dimensions and are emitted into every decoded node.
- Decoder returns 7 nodes in `SKELETON` order, including `{'type': 'flatten'}`; every node is a fresh dict.

- [ ] **Step 1: Write failing tests** in `tests/test_encoding.py`:

```python
import itertools
from deepswarm.encoding import EncodingSchema, SKELETON

S1 = {
    'conv2d': {'filters': [16, 32, 64], 'kernel_size': [3, 5], 'activation': ['relu', 'tanh']},
    'pool2d': {'pool_size': [2], 'type': ['max', 'avg']},
    'dense': {'units': [64, 128, 256], 'activation': ['relu', 'tanh']},
}

def test_s1_dimensions_and_space_size():
    schema = EncodingSchema(S1)
    assert schema.dimension_count == 12
    assert schema.space_size == 20736
    assert len(schema.dimensions) == 12

def test_decode_independent_layers_and_pooling_name():
    schema = EncodingSchema(S1)
    # choice order follows SKELETON occurrence order and S1 key order
    choices = [0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0]  # 12 coords; first/second conv differ
    topo = schema.decode_choices(choices)
    assert [n['type'] for n in topo] == list(SKELETON)
    assert topo[0] is not topo[2]
    assert topo[3]['pool_size'] == 2
    assert topo[3]['pool_type'] in ('max', 'avg')
    assert topo[3]['type'] == 'pool2d'
    assert tuple(schema.encode_choices(topo)) == tuple(choices)

def test_all_s1_topologies_unique():
    schema = EncodingSchema(S1)
    seen = set()
    for choices in itertools.product(*[range(len(d.values)) for d in schema.dimensions]):
        topo = schema.decode_choices(choices)
        seen.add(tuple((k, tuple(sorted(v.items()))) for n in topo for k, v in n.items()))
    assert len(seen) == 20736

def test_all_continuous_optimizers_share_schema():
    import numpy as np
    from deepswarm.pso import ParticleSwarm
    from deepswarm.abc import ArtificialBeeColony
    from deepswarm.gwo import GreyWolfOptimizer
    from deepswarm.woa import WhaleOptimization
    from deepswarm.cs import CuckooSearch
    from deepswarm.fa import FireflyAlgorithm
    from deepswarm.ba import BatAlgorithm
    from deepswarm.mfo import MothFlameOptimizer
    classes = [ParticleSwarm, ArtificialBeeColony, GreyWolfOptimizer, WhaleOptimization,
               CuckooSearch, FireflyAlgorithm, BatAlgorithm, MothFlameOptimizer]
    pos = np.linspace(0.01, 0.99, 12)
    reference = EncodingSchema(S1).decode(pos)
    for cls in classes:
        opt = cls({'search_space': S1, 'max_iterations': 1})
        assert opt.dimensions == 12
        assert opt._discretize_position(pos) == reference
```

- [ ] **Step 2: Run tests to verify failure** — `pytest tests/test_encoding.py -v`; expect `ModuleNotFoundError: No module named 'deepswarm.encoding'`.
- [ ] **Step 3: Implement `deepswarm/encoding.py`** with the interfaces above. `EncodingSchema.decode` clips coordinates to `[0,1]` (NaN -> 0) and uses `min(int(u * len(values)), len(values)-1)`. Update each of the 8 continuous optimizer files to inherit `(EncodingMixin, BaseOptimizer)`, call `self._init_encoding(self.search_space)` in `__init__`, and delete their duplicated `_create_topology_map`/`_discretize_position` bodies. Keep constructor-specific attributes unchanged. Update `AntColony` to hold an `EncodingSchema` too: `generate_topology` must produce candidate choice-index tuples and call `schema.decode_choices(...)`, so pool nodes get `type='pool2d'` with `pool_type`; the per-dimension pheromone table and ant loop are completed in Task 3. Add an ACO test in `tests/test_encoding.py` that generates 20 topologies from `AntColony({'search_space': S1, 'max_iterations': 20, 'ant_count': 20})`, checks every topology has the 7 `SKELETON` node types and every pool node has `type == 'pool2d'` and `pool_type in ('max', 'avg')`.
- [ ] **Step 4: Run tests** — `pytest tests/test_encoding.py tests/test_pso.py tests/test_abc.py tests/test_gwo.py tests/test_woa.py tests/test_cs.py tests/test_fa.py tests/test_ba.py tests/test_mfo.py tests/test_aco.py -v`; fix obsolete assertions in old optimizer tests only where they assumed shared-by-type decoding (for ACO, keep pheromone-structure assertions for Task 3, update only decode assertions); expect all pass.
- [ ] **Step 5: Commit** — `git add deepswarm/encoding.py deepswarm/*.py tests/test_encoding.py tests/test_*.py && git commit -m "fix: shared per-occurrence encoding across optimizers"`

---

### Task 2: Correct model builder

**Files:**
- Modify: `deepswarm/model.py`
- Test: `tests/test_model.py`

**Interfaces:**
- `DynamicNet(topology, input_shape, output_shape)` must support:
  - conv node `{'type':'conv2d','filters':int,'kernel_size':int,'activation':str}` with activations `'relu' -> nn.ReLU()`, `'tanh' -> nn.Tanh()`, `'leaky_relu' -> nn.LeakyReLU(0.01)`; unknown activation raises `ValueError`.
  - pool node `{'type':'pool2d','pool_type':'max'|'avg','pool_size':int}` -> `nn.MaxPool2d`/`nn.AvgPool2d`; legacy `type in ('max','avg')` accepted.
  - flatten node -> `nn.Flatten()`; dense node `{'type':'dense','units':int,'activation':str}` -> `nn.Linear` + activation (default `'relu'` if omitted); `dropout` node `{'type':'dropout','rate':float}` -> `nn.Dropout(rate)`.
  - Dense layer auto-flattens if no flatten was seen; final output `nn.Linear(in_features, output_shape)`; arbitrary chain length works.
- `PyTorchBackend.train_model(model, dataset, batch_size, epochs, verbose=1, learning_rate=1e-3, augment=False)` (existing positional calls remain valid).
- `PyTorchBackend.evaluate_model(model, dataset, batch_size, split="testing")` reads `{split}_examples` and `{split}_labels`.

- [ ] **Step 1: Write failing tests** in `tests/test_model.py`:

```python
import pytest
import torch
from deepswarm.model import DynamicNet

CONV = {'type': 'conv2d', 'filters': 8, 'kernel_size': 3, 'activation': 'relu'}
POOL = {'type': 'pool2d', 'pool_type': 'max', 'pool_size': 2}
FLAT = {'type': 'flatten'}
DENSE = {'type': 'dense', 'units': 16, 'activation': 'relu'}

def _modules(model, kind):
    return [m for m in model.layers if isinstance(m, kind)]

@pytest.mark.parametrize("act,cls", [('relu', torch.nn.ReLU), ('tanh', torch.nn.Tanh),
                                     ('leaky_relu', torch.nn.LeakyReLU)])
def test_conv_and_dense_activations(act, cls):
    topo = [dict(CONV, activation=act), POOL, FLAT, dict(DENSE, activation=act)]
    model = DynamicNet(topo, (1, 28, 28), 10)
    kinds = [type(m) for m in model.layers]
    # 2 activations total: after conv and after dense
    assert kinds.count(cls) == 2

@pytest.mark.parametrize("ptype,cls", [('max', torch.nn.MaxPool2d), ('avg', torch.nn.AvgPool2d)])
def test_pooling_honored(ptype, cls):
    topo = [CONV, dict(POOL, pool_type=ptype), FLAT, DENSE]
    model = DynamicNet(topo, (1, 28, 28), 10)
    assert len(_modules(model, cls)) == 1
    assert not _modules(model, torch.nn.Identity)

def test_s1_topology_forward_shape_and_independent_convs():
    topo = [
        {'type': 'conv2d', 'filters': 8, 'kernel_size': 3, 'activation': 'relu'},
        {'type': 'pool2d', 'pool_type': 'max', 'pool_size': 2},
        {'type': 'conv2d', 'filters': 16, 'kernel_size': 5, 'activation': 'tanh'},
        {'type': 'pool2d', 'pool_type': 'avg', 'pool_size': 2},
        {'type': 'flatten'},
        {'type': 'dense', 'units': 32, 'activation': 'relu'},
        {'type': 'dense', 'units': 64, 'activation': 'tanh'},
    ]
    model = DynamicNet(topo, (1, 28, 28), 10)
    out = model(torch.zeros(2, 1, 28, 28))
    assert out.shape == (2, 10)

def test_unknown_activation_raises():
    with pytest.raises(ValueError):
        DynamicNet([dict(CONV, activation='gelu'), FLAT, DENSE], (1, 28, 28), 10)
```

Also test `PyTorchBackend.train_model` accepts `learning_rate` and `augment` and `evaluate_model(split="validation")` in a small synthetic numpy dataset wrapper (1x8x8 random data, 2 classes, 1 epoch) and that invalid split raises `AttributeError`/`ValueError`.

- [ ] **Step 2: Run tests to verify failure** — `pytest tests/test_model.py -v`; expect pooling/activation failures.
- [ ] **Step 3: Implement** activation factory + fixed builder; keep `PyTorchBackend` device logic (`gpus=0` default CPU) and add the new keyword arguments; when `augment=True`, train loop applies pad(4)+random crop(32x32)+horizontal flip only for 32x32 3-channel inputs (use `torch.rand`/`torch.roll` or torchvision functional), otherwise no-op.
- [ ] **Step 4: Run tests** — `pytest tests/test_model.py -v`; expect pass.
- [ ] **Step 5: Commit** — `git add deepswarm/model.py tests/test_model.py && git commit -m "fix: honor pooling, activations, dropout in model builder"`

---

### Task 3: Exact evaluation budget and optimizer loop semantics

**Files:**
- Modify: `deepswarm/deepswarm.py`, `deepswarm/fa.py`, `deepswarm/aco.py`
- Test: `tests/test_budget.py`, `tests/test_fa_aco_semantics.py`

**Interfaces:**
- `DeepSwarm.find_architecture(self, dataset, resume_from=None, parallel_workers=1, max_evaluations: int | None = None) -> tuple[list[dict], float]`
  - If `max_evaluations is None`, use `self.settings.get('max_evaluations')`; if still None, no cap.
  - Loop condition: `while not optimizer.is_finished() and (max_evaluations is None or self.evaluation_count < max_evaluations)`.
  - `_parallel_evaluation_step` batch collection capped by remaining budget; docstring states evaluation is sequential despite the parameter name.
  - Exactly one training attempt per counted evaluation, including exception path (reward 0 update).
- FA: one firefly evaluated per `generate_topology` call; one generation = N calls. Per-generation snapshot of all firefly positions/rewards; for firefly i, move toward brighter peers with `beta0 * exp(-gamma*r^2) * (xj - xi)` applied sequentially over j brighter than i in snapshot, add `alpha*(rand(d)-0.5)`, clip to [0,1]; greedy accept if reward > current; at generation end increment `iteration` and reset `firefly_i`; `is_finished` when `iteration >= max_iterations`.
- ACO: `ant_count` ants per generation; `generate_topology` returns one ant per call (`self._ant_index` 0..ant_count-1); `is_finished` when `iteration >= max_iterations`. Pheromones are per-occurrence: `self.pheromones: list[np.ndarray]`, one 1-D array of ones per `EncodingSchema.dimension` indexed by choice index; `generate_topology` samples one choice index per dimension by weighted roulette, decodes with `schema.decode_choices`, and stores `self._pending[agent_id] = (choices, topology)`. `update` stores the reward and, only when the last ant of the generation has updated, performs one evaporation pass over all arrays (`*= 1 - rho`), deposits `q * reward / 100` on each chosen entry for positive rewards, updates global best, clears pending, resets `_ant_index`, and increments `iteration`. `self._current_topology` remains set for compatibility. `get_state`/`set_state` include `ant_index`, `pending`, and `pheromones` (lists).
- ABC and the other five optimizers keep `N` calls per generation (`ABC` = 2N per cycle) and `is_finished` at `iteration >= max_iterations`.

- [ ] **Step 1: Write failing tests** in `tests/test_budget.py`:

```python
import numpy as np
from deepswarm.deepswarm import DeepSwarm
from deepswarm.base import BaseOptimizer

class CountingBackend:
    def __init__(self):
        self.calls = 0
    def create_model(self, topology, input_shape, output_shape):
        return topology
    def train_model(self, model, dataset, **kwargs):
        self.calls += 1
    def evaluate_model(self, model, dataset, **kwargs):
        return float(self.calls)

class InfiniteOptimizer(BaseOptimizer):
    def __init__(self):
        super().__init__({}); self.i = 0
    def generate_topology(self):
        self.i += 1; return self.i, [{'type': 'dense', 'units': 1}], None
    def update(self, agent_id, reward, state=None):
        if reward > self._global_best_reward:
            self._global_best_reward = reward; self._global_best_topology = [{'type': 'dense', 'units': 1}]
    def is_finished(self): return False

class DummyDataset:
    training_examples = np.zeros((2, 1, 4, 4), dtype='float32')
    training_labels = np.array([0, 1])
    testing_examples = training_examples
    testing_labels = training_labels

def test_budget_cap_exact():
    backend = CountingBackend()
    ds = DeepSwarm(backend=backend, optimizer=InfiniteOptimizer(), settings={})
    ds.find_architecture(DummyDataset(), max_evaluations=7)
    assert backend.calls == 7 and ds.evaluation_count == 7

def test_parallel_path_also_capped():
    backend = CountingBackend()
    ds = DeepSwarm(backend=backend, optimizer=InfiniteOptimizer(), settings={})
    ds.find_architecture(DummyDataset(), max_evaluations=7, parallel_workers=4)
    assert backend.calls == 7
```

`tests/test_fa_aco_semantics.py` writes tests using S1 schema:
- FA with `population_size=10, max_iterations=10, search_space=S1` issues exactly 100 `generate_topology` calls before `is_finished`; generation snapshot means changing firefly i's reward mid-generation does not affect proposals for later fireflies in same generation (check two generate calls against manually computed proposal using snapshot).
- ACO with `ant_count=10, max_iterations=10` issues 100 calls; pheromones unchanged after 1..9 updates and multiplied by `(1-rho)` once after 10th update (rewards all 0); two ants with different chosen values deposit into their own chosen values (use reward > 0); no deposit for reward 0. State round-trip via `get_state`/`set_state` preserves iteration/ant_index/pending.
- ABC `colony_size=10, max_iterations=5` issues 100 calls; PSO/GWO/WOA/CS/BA/MFO with population 10, max_iterations 10 issue 100 calls.

- [ ] **Step 2: Run tests to verify failure** — `pytest tests/test_budget.py tests/test_fa_aco_semantics.py -v`; expect FA/ACO count failures and `max_evaluations` unexpected argument.
- [ ] **Step 3: Implement** the orchestrator cap and FA/ACO state machines described in the Interfaces block. Update old `tests/test_aco.py`, `tests/test_fa.py` assertions that assumed per-ant evaporation or N^2 FA calls.
- [ ] **Step 4: Run tests** — `pytest tests/test_budget.py tests/test_fa_aco_semantics.py tests/test_aco.py tests/test_fa.py tests/test_deepswarm*.py -v` (if `test_deepswarm.py` exists; otherwise existing deepswarm tests) ; expect pass. Update old `tests/test_aco.py` assertions that read the old layer-type-keyed `pheromones` shape to read the list-of-arrays shape and to expect per-generation evaporation/deposition; update old `tests/test_fa.py` assertions that expected N^2 training calls.
- [ ] **Step 5: Commit** — `git add deepswarm/deepswarm.py deepswarm/fa.py deepswarm/aco.py tests/test_budget.py tests/test_fa_aco_semantics.py tests/test_aco.py tests/test_fa.py && git commit -m "fix: exact evaluation budget and canonical FA/ACO loops"`

---

### Task 4: Canonical optimizer configuration module and PSO/BA/WOA/MFO fidelity fixes

**Files:**
- Create: `experiments/__init__.py`, `experiments/benchmark/__init__.py`, `experiments/benchmark/config.py`
- Modify: `deepswarm/pso.py` (add `v_max`, initialize velocities in `[-v_max, v_max]`, clip velocity each update)
- Modify: `deepswarm/ba.py` (ensure canonical setting names `f_min`, `f_max`, `alpha`, `gamma`, `a0`, `r0` and defaults per Global Constraints; accept legacy aliases `fmin/fmax/initial_loudness/initial_pulse_rate` mapping to canonical names)
- Modify: `deepswarm/woa.py` (update leader to the best evaluated position when a new global best is found; choose shrinking-encircling or spiral with probability 0.5 per whale instead of always applying both; draw `l` uniformly from `[-1, 1]`; compute `a = 2 - 2 * generation / max(1, max_iterations)`)
- Modify: `deepswarm/mfo.py` (use `self._flame_count` as the flame-index upper bound: `flame_idx = min(self.moth_index, self._flame_count - 1)` when flames exist)
- Test: `tests/test_benchmark_config.py`, `tests/test_woa_mfo_fidelity.py`

**Interfaces:**
- `experiments/benchmark/config.py`:
  - `S1_SEARCH_SPACE`: exact S1 dict from Global Constraints.
  - `ALGORITHMS = ("aco","pso","abc","gwo","woa","cs","fa","ba","mfo")`, `SEARCH_METHODS = ALGORITHMS + ("random",)`, `FULL_METHODS = SEARCH_METHODS + ("evolution",)`.
  - `METHOD_DEFAULTS: dict[str, dict]` with exact values from Global Constraints plus `v_max: 0.2` for PSO.
  - `def optimizer_settings(method: str, search_space: dict, budget: int, population: int = 10) -> dict`: returns class-appropriate setting dict including `search_space`, `max_iterations=ceil(budget/evals_per_generation)` (N per generation for aco/pso/gwo/woa/cs/fa/ba/mfo; 2N for abc; for pso use `swarm_size`, gwo `pack_size`, others `population_size`, aco `ant_count`, abc `colony_size`), plus method defaults.
  - `def create_optimizer(method: str, search_space: dict, budget: int, population: int = 10)`: imports and returns the matching optimizer instance (including `RandomSearch`/`RegularizedEvolution` once Task 6 adds them; until then raise for those two and test only ALGORITHMS).
  - `@dataclass(frozen=True) class Preset: name: str; methods: tuple[str, ...]; datasets: tuple[str, ...]; seeds: tuple[int, ...]; budget: int; population: int; search_epochs: int`
  - `DATASETS = ("mnist","fashion_mnist","cifar10","cifar100","svhn")`
  - `PRESETS = {"pilot": Preset(name="pilot", methods=("pso","random"), datasets=("mnist",), seeds=(0,1,2), budget=20, population=10, search_epochs=10), "core": Preset(name="core", methods=SEARCH_METHODS, datasets=DATASETS, seeds=tuple(range(10)), budget=100, population=10, search_epochs=10), "full": Preset(name="full", methods=FULL_METHODS, datasets=DATASETS, seeds=tuple(range(10)), budget=100, population=10, search_epochs=10)}`
  - `SEARCH_SPLIT = {"train_per_dataset": 10000, "val_per_dataset": 2000}`; `FINAL_EPOCHS = {"mnist":30,"fashion_mnist":30,"cifar10":50,"cifar100":50,"svhn":50}`; `HAND_DESIGNED_TOPOLOGY` list as in Task 6.
- PSO `settings['v_max']` default 0.2.

- [ ] **Step 1: Write failing tests** in `tests/test_benchmark_config.py`:

```python
from deepswarm.encoding import EncodingSchema
from experiments.benchmark.config import (S1_SEARCH_SPACE, DATASETS, PRESETS,
    optimizer_settings, create_optimizer, ALGORITHMS, FINAL_EPOCHS)
from deepswarm.pso import ParticleSwarm
from deepswarm.ba import BatAlgorithm

def test_s1_space_and_presets():
    schema = EncodingSchema(S1_SEARCH_SPACE)
    assert schema.dimension_count == 12 and schema.space_size == 20736
    assert DATASETS == ("mnist", "fashion_mnist", "cifar10", "cifar100", "svhn")
    core = PRESETS["core"]
    assert core.budget == 100 and core.seeds == tuple(range(10)) and len(core.methods) == 10
    assert FINAL_EPOCHS["mnist"] == 30 and FINAL_EPOCHS["cifar10"] == 50
    pilot = PRESETS["pilot"]
    assert (pilot.methods, pilot.datasets, pilot.seeds, pilot.budget) == (("pso", "random"), ("mnist",), (0, 1, 2), 20)

def test_optimizer_settings_defaults_and_counts():
    assert optimizer_settings("pso", S1_SEARCH_SPACE, 100)["max_iterations"] == 10
    assert optimizer_settings("abc", S1_SEARCH_SPACE, 100)["max_iterations"] == 5  # 2N per cycle
    assert optimizer_settings("aco", S1_SEARCH_SPACE, 100)["ant_count"] == 10
    assert optimizer_settings("pso", S1_SEARCH_SPACE, 100)["v_max"] == 0.2
    assert optimizer_settings("ba", S1_SEARCH_SPACE, 100)["a0"] == 1.0
    assert optimizer_settings("abc", S1_SEARCH_SPACE, 50)["max_iterations"] == 3  # ceil

def test_every_algorithm_honors_generation_budget():
    for method in ALGORITHMS:
        opt = create_optimizer(method, S1_SEARCH_SPACE, 20)
        calls = 0
        while not opt.is_finished() and calls < 50:
            agent_id, topo, state = opt.generate_topology()
            opt.update(agent_id, float(calls), state)
            calls += 1
        assert calls == 20, (method, calls)

def test_pso_velocity_clamped():
    opt = ParticleSwarm(optimizer_settings("pso", S1_SEARCH_SPACE, 20))
    opt.swarm[0]['velocity'] = np.full(opt.dimensions, opt.v_max * 100)
    opt.update(0, 1.0)
    assert np.abs(opt.swarm[0]['velocity']).max() <= opt.v_max + 1e-9

def test_ba_legacy_aliases():
    opt = BatAlgorithm({'fmin': 0.1, 'fmax': 3.0, 'initial_loudness': 2.0,
                        'initial_pulse_rate': 0.7, 'search_space': S1_SEARCH_SPACE,
                        'max_iterations': 1})
    assert (opt.f_min, opt.f_max, opt.a0, opt.r0) == (0.1, 3.0, 2.0, 0.7)
```

Add `import numpy as np` at the top of the test file. In `tests/test_woa_mfo_fidelity.py`:

```python
import numpy as np
from deepswarm.woa import WhaleOptimization
from deepswarm.mfo import MothFlameOptimizer
from experiments.benchmark.config import S1_SEARCH_SPACE, optimizer_settings

def test_woa_leader_is_best_evaluated_position():
    opt = WhaleOptimization(optimizer_settings("woa", S1_SEARCH_SPACE, 20))
    best_pos = opt.population[0]['position'].copy()
    for i, reward in enumerate([7.0, 1.0]):
        aid, _, _ = opt.generate_topology()
        opt.update(aid, reward)
    assert np.allclose(opt._leader_position, best_pos)

def test_mfo_respects_flame_count(monkeypatch):
    opt = MothFlameOptimizer(optimizer_settings("mfo", S1_SEARCH_SPACE, 40))
    opt.flames = [{'position': np.full(opt.dimensions, 0.2 if i == 0 else 0.9), 'reward': 10.0 - i}
                  for i in range(opt.population_size)]
    opt.moth_index = 5
    opt._flame_count = 1
    opt.moths[5]['position'] = np.full(opt.dimensions, 0.2)
    monkeypatch.setattr('deepswarm.mfo.random.uniform', lambda a, b: 0.0)
    _, _, new_position = opt.generate_topology()
    assert np.allclose(new_position, 0.2)
```

- [ ] **Step 2: Run tests to verify failure** — `pytest tests/test_benchmark_config.py tests/test_woa_mfo_fidelity.py -v`; expect import errors, PSO clipping failure, WOA leader failure and MFO flame-count failure.
- [ ] **Step 3: Implement** config module and PSO/BA/WOA/MFO changes as specified in Files. `create_optimizer` may need placeholders for `random`/`evolution` until Task 6; raise `ValueError` for unknown and defer those two to Task 6. In WOA, set `_leader_position` inside `update` whenever `reward > _global_best_reward` (before positions move) and remove the stale leader comparison in `_update_leader`.
- [ ] **Step 4: Run tests** — `pytest tests/test_benchmark_config.py tests/test_woa_mfo_fidelity.py tests/test_pso.py tests/test_ba.py tests/test_woa.py tests/test_mfo.py tests/test_budget.py tests/test_fa_aco_semantics.py -v`; update old PSO/BA/WOA/MFO tests for v_max/clipping/defaults/leader/flame-count; expect pass.
- [ ] **Step 5: Commit** — `git add experiments/__init__.py experiments/benchmark/__init__.py experiments/benchmark/config.py deepswarm/pso.py deepswarm/ba.py deepswarm/woa.py deepswarm/mfo.py tests/test_benchmark_config.py tests/test_woa_mfo_fidelity.py tests/test_pso.py tests/test_ba.py tests/test_woa.py tests/test_mfo.py && git commit -m "feat: canonical benchmark configs and optimizer fidelity fixes"`

---

### Task 5: Staged datasets, splits, normalization and backend split API

**Files:**
- Create: `experiments/benchmark/data.py`
- Modify: `deepswarm/model.py` (if not already done in Task 2)
- Test: `tests/test_benchmark_data.py`

**Interfaces:**
- `@dataclass class StagedDataset`: attributes `training_examples`, `training_labels`, `validation_examples`, `validation_labels`, `testing_examples`, `testing_labels`, `input_shape`; arrays float32 `(N,C,H,W)` and int64 labels.
- Functions in `experiments/benchmark/data.py`:
  - `normalize_per_channel(x: np.ndarray) -> tuple[np.ndarray, dict]` computes mean/std over N,H,W axes per channel with epsilon 1e-8, returns normalized array and stats; if 1 channel, mean/std shape (1,).
  - `stratified_split_indices(y: np.ndarray, n_val: int, seed: int) -> tuple[np.ndarray, np.ndarray]`: deterministic stratified train/val indices (sorted indices).
  - `stratified_subset_indices(y: np.ndarray, indices: np.ndarray, n_select: int, seed: int) -> np.ndarray`: stratified subset of `indices`.
  - `make_staged_datasets(name: str, root: str = "./data", seed: int = 0) -> dict[str, StagedDataset]` returning `{"search": search_ds, "final": final_ds}`; search: 10k train (stratified from non-val train), 2k val; final: full train+val training, test = official test; both normalized with stats from search/final training arrays respectively (test uses stats from training only); for CIFAR/SVHN `testing_examples` loaded but never accessed during search; shape conversion: MNIST/F-MNIST `(N,1,28,28)`, CIFAR/SVHN `(N,3,32,32)`; download allowed only when called by real runner, not unit tests.
  - `split_cache_path(name, root, seed) -> Path` and caching of split indices as `.npz` under `experiments/benchmark/.cache/` (gitignored).
- Backend `train_model` uses `dataset.training_examples/labels`; `evaluate_model(model, dataset, batch_size, split="testing")` uses selected split; search runner calls `split="validation"`.

- [ ] **Step 1: Write failing tests** in `tests/test_benchmark_data.py`:

```python
import numpy as np
from experiments.benchmark.data import (normalize_per_channel, stratified_split_indices,
    stratified_subset_indices)

def test_normalize_uses_training_stats_only():
    x = np.arange(2 * 1 * 2 * 2, dtype='float32').reshape(2, 1, 2, 2)
    norm, stats = normalize_per_channel(x)
    assert abs(norm.mean()) < 1e-5
    assert stats['mean'].shape == (1,)
    assert not np.allclose(x, norm)

def test_stratified_split_deterministic_and_balanced():
    y = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2])
    tr, va = stratified_split_indices(y, 3, seed=7)
    assert np.array_equal(va, np.sort(va))
    assert len(va) == 3 and len(tr) == 7
    assert set(tr).isdisjoint(set(va)) and set(tr) | set(va) == set(range(len(y)))
    assert np.array_equal(va, stratified_split_indices(y, 3, seed=7)[1])
    assert not np.array_equal(va, stratified_split_indices(y, 3, seed=8)[1])

def test_subset_is_drawn_from_given_indices():
    y = np.array([0, 1] * 10)
    pool = np.arange(10, 20)
    sub = stratified_subset_indices(y[pool], pool, 6, seed=1)
    assert len(sub) == 6 and set(sub).issubset(set(pool))

def test_backend_validation_split_and_seed():
    import torch
    from deepswarm.model import PyTorchBackend, DynamicNet
    from experiments.benchmark.data import StagedDataset
    ds = StagedDataset(
        training_examples=np.random.RandomState(0).rand(8, 1, 8, 8).astype('float32'),
        training_labels=np.array([0, 1] * 4), validation_examples=np.random.RandomState(1).rand(4, 1, 8, 8).astype('float32'),
        validation_labels=np.array([0, 1, 0, 1]), testing_examples=np.random.RandomState(2).rand(4, 1, 8, 8).astype('float32'),
        testing_labels=np.array([0, 1, 0, 1]), input_shape=(1, 8, 8))
    model = DynamicNet([{'type': 'conv2d', 'filters': 4, 'kernel_size': 3, 'activation': 'relu'},
                        {'type': 'flatten'}, {'type': 'dense', 'units': 4, 'activation': 'relu'}], (1, 8, 8), 2)
    backend = PyTorchBackend()
    backend.train_model(model, ds, batch_size=4, epochs=1, learning_rate=1e-3, seed=0)
    acc = backend.evaluate_model(model, ds, batch_size=4, split="validation")
    assert 0.0 <= acc <= 100.0
```

Also test that `make_staged_datasets` does not touch test split during search: monkeypatch a fake loader dict of raw arrays/loader function or test `StagedDataset` fields and a pure `prepare_staged_datasets(name, raw, seed)` helper. Add interface `prepare_staged_datasets(name: str, train_x, train_y, test_x, test_y, seed: int = 0) -> dict[str, StagedDataset]` (called by `make_staged_datasets` after loader); test shapes, normalization, disjointness, test labels unchanged; test that normalization stats for search vs final computed separately and test normalization uses training stats.

- [ ] **Step 2: Run tests to verify failure** — `pytest tests/test_benchmark_data.py -v`; expect import error.
- [ ] **Step 3: Implement** `data.py` and backend split/learning_rate/augment support; add `seed` parameter to `train_model` (if given, seed `torch.manual_seed(seed)` before DataLoader creation; runner wraps per-eval seed anyway). `make_staged_datasets` uses `torchvision.datasets` with `download=True`; converts `train.data`/`train.targets` to numpy float/uint8; CIFAR/SVHN arrays transpose NCHW; MNIST/F-MNIST reshape with channel 1.
- [ ] **Step 4: Run tests** — `pytest tests/test_benchmark_data.py tests/test_model.py -v`; expect pass (if torch not installed, install CPU torch/torchvision first with pip).
- [ ] **Step 5: Commit** — `git add experiments/benchmark/data.py deepswarm/model.py tests/test_benchmark_data.py && git commit -m "feat: staged datasets with validation isolation and normalization"`

---

### Task 6: Baselines (Random Search, Regularized Evolution, hand-designed CNN)

**Files:**
- Create: `deepswarm/baselines.py`
- Modify: `experiments/benchmark/config.py` (wire `random`, `evolution`, `HAND_DESIGNED_TOPOLOGY`)
- Modify: `deepswarm/__init__.py` (export `RandomSearch`, `RegularizedEvolution`)
- Test: `tests/test_baselines.py`

**Interfaces:**
- `class RandomSearch(EncodingMixin, BaseOptimizer)`:
  - settings `search_space`, `max_iterations` = number of evaluations; `generate_topology` draws uniform position `np.random.rand(schema.dimension_count)`, decodes, returns `(eval_index, topology, None)`; `update` updates global best; `is_finished` when `iteration >= max_iterations` where `iteration` increments each generate; state `get_state/set_state` includes `iteration`.
- `class RegularizedEvolution(EncodingMixin, BaseOptimizer)`:
  - settings `search_space`, `population_size`, `tournament_size=5`, `max_iterations` = number of evaluations B; genomes are choice-index tuples.
  - First `population_size` calls generate random genomes; later calls: sample `tournament_size` indices uniformly from current population (without replacement if possible), choose genome with best reward, copy and mutate exactly one random coordinate to a different value, return `(child_id, topology, genome_tuple)`; `update` adds evaluated child to population, removes oldest entry (FIFO `age`), updates global best, increments evaluation count; `is_finished` at B; `get_state/set_state` serializable.
- `HAND_DESIGNED_TOPOLOGY` in config: `[conv2d(32,3,'relu'), pool2d('max',2), conv2d(64,3,'relu'), pool2d('max',2), flatten, dense(128,'relu'), dense(128,'relu')]` (nodes use canonical pool keys).
- Config wiring: `optimizer_settings("random", search_space, budget, population=10, **_)` returns `{"search_space": search_space, "max_iterations": budget}`; `optimizer_settings("evolution", search_space, budget, population=10, **_)` returns `{"search_space": search_space, "max_iterations": budget, "population_size": population, "tournament_size": 5}`; `create_optimizer("random", ...)` returns `RandomSearch` and `create_optimizer("evolution", ...)` returns `RegularizedEvolution`; `create_optimizer` signature unchanged.

- [ ] **Step 1: Write failing tests** in `tests/test_baselines.py`:

```python
import numpy as np
from deepswarm.baselines import RandomSearch, RegularizedEvolution
from deepswarm.encoding import EncodingSchema
from experiments.benchmark.config import S1_SEARCH_SPACE, create_optimizer

def test_random_search_exact_budget_and_reproducible():
    np.random.seed(1); opt = RandomSearch({'search_space': S1_SEARCH_SPACE, 'max_iterations': 10})
    topologies = []
    while not opt.is_finished():
        _, topo, _ = opt.generate_topology(); topologies.append(topo); opt.update(0, 1.0)
    assert len(topologies) == 10
    np.random.seed(1); opt2 = RandomSearch({'search_space': S1_SEARCH_SPACE, 'max_iterations': 10})
    assert opt2._discretize_position(np.array([0.5] * 12)) == opt._discretize_position(np.array([0.5] * 12))

def test_regularized_evolution_exact_budget_and_one_coordinate_mutation():
    rng_state = np.random.RandomState(0)
    np.random.seed(0)
    opt = RegularizedEvolution({'search_space': S1_SEARCH_SPACE, 'population_size': 5,
                                'tournament_size': 3, 'max_iterations': 20})
    seen = []
    while not opt.is_finished():
        agent_id, topo, genome = opt.generate_topology()
        seen.append((topo, genome))
        opt.update(agent_id, float(len(seen) % 7), genome)
    assert len(seen) == 20
    parents = [g for _, g in seen[:5]]
    children = [g for _, g in seen[5:]]
    for child in children:
        # each child is a one-coordinate mutant of some earlier genome
        assert any(sum(a != b for a, b in zip(child, p)) == 1 for p in parents + children)

def test_factory_returns_baselines():
    assert type(create_optimizer("random", S1_SEARCH_SPACE, 10)).__name__ == "RandomSearch"
    assert type(create_optimizer("evolution", S1_SEARCH_SPACE, 10)).__name__ == "RegularizedEvolution"
```

- [ ] **Step 2: Run tests to verify failure** — `pytest tests/test_baselines.py -v`; expect import error.
- [ ] **Step 3: Implement** `deepswarm/baselines.py` and wire config. Ensure deterministic random draws use `np.random` (global seeded by runner).
- [ ] **Step 4: Run tests** — `pytest tests/test_baselines.py tests/test_benchmark_config.py -v`; expect pass.
- [ ] **Step 5: Commit** — `git add deepswarm/baselines.py deepswarm/__init__.py experiments/benchmark/config.py tests/test_baselines.py tests/test_benchmark_config.py && git commit -m "feat: random search and regularized evolution baselines"`

---

### Task 7: Recording benchmark runner with exact budgets, seeds, logging and resume

**Files:**
- Create: `experiments/benchmark/runner.py`
- Test: `tests/test_benchmark_runner.py`

**Interfaces:**
- `@dataclass class RunSpec`: `dataset: str`, `space: str = "S1"`, `method: str`, `seed: int`, `budget: int`, `population: int = 10`, `preset: str = "core"`.
- `class RecordingBackend`: wraps a backend object exposing `create_model/train_model/evaluate_model`; constructor `(base_backend, base_seed: int, eval_logger: Callable[[dict], None] | None = None, split: str = "validation", learning_rate: float = 1e-3, augment: bool = False)`; attributes/properties `calls`, `records`. In `create_model(topology, input_shape, output_shape)`: store `self._pending_topology = topology` and forward to base. In `train_model(model, dataset, batch_size, epochs, **kwargs)`: increment `self.call_index`, derive `seed = derive_seed(self.base_seed, self.call_index)` via `np.random.SeedSequence([base_seed, call_index]).generate_state(1, dtype=np.uint32)[0]`; seed `random.seed(seed)`, `np.random.seed(seed)`, and lazily `torch.manual_seed(seed)`; time wall clock; call `base_backend.train_model(model, dataset, batch_size=batch_size, epochs=epochs, learning_rate=self.learning_rate, augment=self.augment, seed=seed)`. In `evaluate_model(model, dataset, batch_size, split=None)`: ignore the passed split, time, call `base_backend.evaluate_model(model, dataset, batch_size, split=self.split)`, then append `{"evaluation": call_index, "topology": _pending_topology, "reward": reward, "train_seconds": ..., "eval_seconds": ..., "seed": seed}` and invoke logger. `calls` equals `call_index`; expose `rewards` list.
- `def derive_seed(base_seed: int, call_index: int) -> int`.
- `def run_single(spec: RunSpec, datasets: dict[str, StagedDataset], output_dir: Path | str, backend: Any = None, resume: bool = True) -> dict`:
  - output files under `{output_dir}/raw/{preset}/{dataset}/{space}/{method}/seed{seed}.jsonl` and `.../seed{seed}.summary.json`.
  - if resume and summary exists with `complete=True`, return it without running.
  - builds optimizer via `config.create_optimizer(spec.method, schema.search_space, spec.budget, spec.population)`; seeds `random`, `numpy`, `torch` with `spec.seed` before construction; dataset = `datasets["search"]` (never final/test during search); creates `RecordingBackend(base_backend or PyTorchBackend(gpus=...), base_seed=spec.seed, eval_logger=jsonl_writer, split="validation", learning_rate=1e-3, augment=spec.dataset in ("cifar10", "cifar100", "svhn"))`; DeepSwarm settings training `{batch_size: 128, epochs: PRESETS[spec.preset].search_epochs}`; runs `find_architecture(max_evaluations=spec.budget)`; asserts `recording_backend.calls == spec.budget`.
  - summary includes `spec` fields, `best_reward`, `validation_best`, `n_evaluations`, `complete: True`, `wall_seconds`, `records_path`, `optimizer_class`, `settings_fingerprint`; writes JSONL per evaluation and summary atomically (temp + replace); `n_evaluations == spec.budget` asserted (raise if not).
- `def run_suite(preset_name: str, output_dir: Path | str, datasets: dict | None = None, methods=None, seeds=None, dataset_loader=None, backend_factory=None, resume=True, smoke=False) -> list[dict]`:
  - loops preset methods/datasets/seeds; `dataset_loader: Callable[[str], dict]` defaults to `lambda name: make_staged_datasets(name, root="./data", seed=0)`; cached per dataset across runs; `datasets` optional preloaded mapping `{name: {"search": ..., "final": ...}}` bypasses loader; for `smoke=True` uses `smoke_datasets()` and overrides to preset `pilot` with budget 5, method `"random"`, dataset `"mnist"`, seed `0`, `search_epochs=1`; `backend_factory(dataset_name) -> base backend` defaults to `PyTorchBackend(gpus=1 if torch.cuda.is_available() else 0)`; returns summaries.
- Helper `def smoke_datasets() -> dict[str, dict]`: returns `{"mnist": {"search": staged, "final": staged}}` where both `StagedDataset` instances are deterministic synthetic single-channel 8x8 two-class data (16 train, 8 validation, 8 test examples; labels alternating 0/1; float32 inputs in [0,1]) built with fixed seeds; used by `--smoke` and CLI tests.

- [ ] **Step 1: Write failing tests** in `tests/test_benchmark_runner.py` using a fake backend and tiny synthetic `StagedDataset`:
  - `test_run_single_exact_budget_and_files`: FakeBackend.create_model returns topology; train_model accepts `batch_size, epochs, learning_rate, augment, seed` and increments; evaluate_model accepts `split` and returns reward based on `len(self.rewards)` (e.g., `float(len(self.rewards) % 10)`) or topology; construct `RecordingBackend(FakeBackend(), base_seed=0, ...)`; run B=10; assert 10 JSONL lines, summary fields, `n_evaluations == 10`, `complete` true, `best_reward` equals max.
  - `test_seed_schedule_reproducible`: call `derive_seed(42, 3)` twice equal; run same spec twice in fresh dirs; assert records' `seed` sequences equal and deterministic rewards equal.
  - `test_resume_skips_completed`: run once, then run again with `resume=True` and backend that raises if called; returns existing summary.
  - `test_runner_uses_validation_only`: FakeBackend.evaluate_model asserts `split == "validation"`; dataset's `testing_examples` property raises AssertionError if accessed; run_single must complete using validation only.
  - `test_recording_backend_supplies_training_kwargs`: FakeBackend captures kwargs; assert train_model received `learning_rate`, `augment`, and an integer `seed` equal to `derive_seed(base_seed, evaluation_index)`.
- [ ] **Step 2: Run tests to verify failure** — `pytest tests/test_benchmark_runner.py -v`; expect import error.
- [ ] **Step 3: Implement** runner per interfaces. Import torch lazily only inside the seeding helper; always seed `random` and `numpy`. Convert NumPy integer types in genomes/topologies to Python `int` before JSON serialization.
- [ ] **Step 4: Run tests** — `pytest tests/test_benchmark_runner.py -v`; expect pass.
- [ ] **Step 5: Commit** — `git add experiments/benchmark/runner.py tests/test_benchmark_runner.py && git commit -m "feat: exact-budget recording benchmark runner"`

---

### Task 8: Final-test retraining, landscape probes, overhead microbenchmark

**Files:**
- Create: `experiments/benchmark/evaluate.py`, `experiments/benchmark/landscape.py`, `experiments/benchmark/overhead.py`
- Test: `tests/test_benchmark_evaluate.py`, `tests/test_landscape.py`, `tests/test_overhead.py`

**Interfaces:**
- `experiments/benchmark/evaluate.py`:
  - `def retrain_and_test(topology: list[dict], datasets: dict[str, StagedDataset], dataset_name: str, seeds: Sequence[int], backend: Any = None, epochs: int | None = None) -> dict`: builds fresh model per training seed on `datasets["final"].training_*`, seeds Python/NumPy/PyTorch with the seed before model creation/training, trains with `FINAL_EPOCHS[dataset_name]` (or `epochs`), `learning_rate=1e-3`, `batch_size=128`, and `augment=(dataset_name in ("cifar10", "cifar100", "svhn"))`, evaluates once on `testing` split, returns `{"test_accuracies": [...], "mean_test_accuracy": float, "std_test_accuracy": float, "seeds": list(seeds)}`.
  - `def evaluate_hand_designed(datasets, dataset_name, seeds, backend=None) -> dict`: same using `HAND_DESIGNED_TOPOLOGY`.
- `experiments/benchmark/landscape.py`:
  - `def neighbor_choices(choices: tuple[int, ...], schema: EncodingSchema) -> list[tuple[int, ...]]`: for each dimension, all alternative values; test S1 len == 16 for any genome.
  - `def run_landscape_probes(evaluate_fn: Callable[[tuple[int, ...]], float], schema: EncodingSchema, n_random: int = 300, n_base: int = 100, seed: int = 0) -> dict`: draw `n_random` uniform choice tuples via `np.random.RandomState(seed)` and `uniform_choice_tuple`; for `n_base` base tuples drawn from the same RNG, evaluate base and all `neighbor_choices`; return `{"n_random": n_random, "n_base": n_base, "random_fitness": [float, ...], "mean_random_fitness": float, "std_random_fitness": float, "best_random_fitness": float, "neighbor_correlation_pearson": float, "neighbor_correlation_spearman": float, "roughness": float, "neutrality_fraction": float, "fitness_distance_correlation": float, "neighbor_pairs": int}`. `roughness` = mean `abs(f(neighbor) - f(base))`; `neutrality_fraction` = fraction of pairs with `abs(diff) <= 1e-12`; neighbor correlations computed over `(f(base), f(neighbor))` pairs (undefined variance -> 0.0); `fitness_distance_correlation` = Spearman correlation between Hamming distance from best random genome and fitness across the random sample.
  - `def uniform_choice_tuple(schema, rng) -> tuple[int, ...]`: for each dimension, `int(rng.randint(0, len(dim.values)))`.
- `experiments/benchmark/overhead.py`:
  - `def measure_optimizer_overhead(method: str, search_space: dict, budget: int = 100, population: int = 10, repeats: int = 3, seed: int = 0) -> dict`: for each repeat create optimizer via config, seed numpy/random, loop generate/update with constant reward until budget or is_finished, time only generate+update total, return `{"method": method, "budget": budget, "calls": int, "mean_seconds": float, "per_eval_seconds": float, "repeats": repeats}`.
- Tests:
  - evaluate: use a FakeBackend that records calls and accepts `train_model(..., learning_rate, augment, seed)` and `evaluate_model(..., split)`; `retrain_and_test` trains 3 times on `final.training_*`, evaluates 3 times with `split="testing"`, returns keys `test_accuracies`, `mean_test_accuracy`, `std_test_accuracy`, `seeds`; `evaluate_hand_designed` returns the same keys and uses `HAND_DESIGNED_TOPOLOGY` (assert FakeBackend.create_model received pool nodes with `pool_type == "max"` and 4 conv/dense activations honored structurally); test `augment=True` for `cifar10` and `False` for `mnist`.
  - landscape: `neighbor_choices((0,)*12, EncodingSchema(S1_SEARCH_SPACE))` returns 16 tuples, each differs from base in exactly one coordinate and is not equal to base; smooth evaluator `evaluate_fn = lambda choices: -float(sum(choices))` yields `neighbor_correlation_pearson > 0.99` and `roughness > 0`; constant evaluator `lambda choices: 1.0` yields `neutrality_fraction == 1.0`; result is deterministic for the same seed and differs for a different seed when using a non-constant evaluator; all output keys above are present with the stated types.
  - overhead: each method in ALGORITHMS returns `calls == budget` for B=20, `mean_seconds >= 0`, `per_eval_seconds >= 0`, `repeats == 3`; no torch needed; use budget=20 to stay fast.

- [ ] **Step 1: Write failing tests** for all three modules with the assertions above.
- [ ] **Step 2: Run tests to verify failure** — `pytest tests/test_benchmark_evaluate.py tests/test_landscape.py tests/test_overhead.py -v`.
- [ ] **Step 3: Implement** the three modules. Use default `PyTorchBackend(gpus=1 if torch.cuda.is_available() else 0)` only when backend None in evaluate; import lazily. Use `scipy.stats.spearmanr`/`pearsonr`; add `scipy` to `requirements.txt` here and to `pyproject.toml` dependencies (Task 9 then only uses it).
- [ ] **Step 4: Run tests** — same command; expect pass.
- [ ] **Step 5: Commit** — `git add experiments/benchmark/evaluate.py experiments/benchmark/landscape.py experiments/benchmark/overhead.py tests/test_benchmark_evaluate.py tests/test_landscape.py tests/test_overhead.py && git commit -m "feat: final retraining, landscape probes and overhead microbenchmark"`

---

### Task 9: Search-dynamics metrics, statistics and aggregation/reporting

**Files:**
- Create: `experiments/benchmark/metrics.py`, `experiments/benchmark/stats.py`, `experiments/benchmark/report.py`
- Test: `tests/test_metrics.py`, `tests/test_stats.py`, `tests/test_report.py`

**Interfaces:**
- `metrics.py`:
  - `best_so_far(rewards: Sequence[float]) -> np.ndarray`
  - `auc_best_so_far(rewards: Sequence[float]) -> float` = normalized mean of best_so_far (divide by max(1,len))
  - `topology_choices(topology: Sequence[dict], schema: EncodingSchema) -> tuple[int, ...]` wraps `schema.encode_choices`
  - `unique_fraction(topologies: Sequence[Sequence[dict]], schema) -> float` = unique choice tuples / count (0 -> 0.0)
  - `mean_pairwise_hamming(topologies, schema) -> float` over unique/evaluated list; 0 if <2
  - `dimension_entropy(topologies, schema) -> float`: mean over dimensions of normalized Shannon entropy using counts among evaluated choices (base 2 divided by log2(len(values)); 0 if fewer than 2 samples)
- `stats.py` (requires `scipy`):
  - `cliffs_delta(x, y) -> float` in [-1,1]
  - `bootstrap_ci(values, statistic=np.mean, n_boot=2000, alpha=0.05, seed=0) -> tuple[float,float]`
  - `friedman_test(samples: dict[str, Sequence[float]]) -> dict` returns `{"statistic": float, "pvalue": float, "n": int, "k": int}` via `scipy.stats.friedmanchisquare` on equal-length arrays; raise ValueError on unequal lengths/k<3.
  - `wilcoxon_posthoc(scores: dict[str, Sequence[float]], control: str | None = None, alpha: float = 0.05) -> list[dict]`: pairwise or control comparisons; each dict `{"method_a","method_b","n","statistic","pvalue_raw","pvalue_holm","significant","cliffs_delta","win_rate_a"}`; apply Holm across emitted comparisons; if all differences zero return p=1.0.
- `report.py`:
  - `load_results(results_dir) -> list[dict]`: read all `*.summary.json`; skip incomplete.
  - `per_dataset_table(summaries, preset=None) -> dict[str, dict[str, dict]]`: `{dataset: {method: {"n": ..., "mean": ..., "std": ...}}}`; no cross-dataset grand mean key.
  - `write_tables(summaries, out_dir) -> dict[str, Path]`: write `per_dataset_validation.csv` and `per_dataset_test.csv` (if test fields present); header `dataset,method,n,mean,std`; no `Mean` column across datasets.
- Tests:
  - metrics: best_so_far monotonic; auc; unique_fraction duplicates; hamming/entropy for known small set; encode/decode roundtrip.
  - stats: cliffs_delta(`[3,4,5]` vs `[1,2,3]`) > 0; bootstrap CI contains mean and is deterministic; friedman on synthetic 3 methods × 8 blocks returns low p for shifted methods; Wilcoxon Holm correction (`p_holm >= p_raw`, monotonic, significant flag consistent).
  - report: synthetic summaries with 2 datasets, assert per_dataset_table has exactly datasets keys, no `"mean"` grand dataset; CSV rows counts; incomplete skipped.

- [ ] **Step 1: Write failing tests** in the three test files with assertions above.
- [ ] **Step 2: Run tests to verify failure** — `pytest tests/test_metrics.py tests/test_stats.py tests/test_report.py -v`; expect import errors/assertion failures.
- [ ] **Step 3: Implement** modules (add `scipy` to `requirements.txt` and `pyproject.toml` dependencies if missing).
- [ ] **Step 4: Run tests** — same command; expect pass.
- [ ] **Step 5: Commit** — `git add experiments/benchmark/metrics.py experiments/benchmark/stats.py experiments/benchmark/report.py tests/test_metrics.py tests/test_stats.py tests/test_report.py requirements.txt pyproject.toml && git commit -m "feat: search metrics, statistics and result reporting"`

---

### Task 10: CLI, benchmark README, smoke verification and full test suite

**Files:**
- Create: `experiments/benchmark/README.md`, `tests/test_cli.py`
- Modify: `experiments/benchmark/runner.py` (add `main(argv=None) -> int` CLI and `if __name__ == "__main__": raise SystemExit(main())`), `experiments/benchmark/__init__.py` (export `main`), `README.md` (brief pointer to new harness), `.gitignore` (ignore `experiments/benchmark/.cache/` and `experiments/results_v2/`)
- Test: `tests/test_cli.py`

**Interfaces:**
- `python -m experiments.benchmark.runner --help` exits 0 and lists exactly these flags:
  - `--preset {pilot,core,full}` default `core`
  - `--output-dir PATH` default `experiments/results_v2`
  - `--datasets` comma-separated dataset subset; `--methods` comma-separated method subset; `--seeds` comma-separated integer subset
  - `--smoke` flag uses `smoke_datasets()` (no download), overrides to budget 5, method `random`, dataset `mnist`, seed 0, `search_epochs=1`, and `output_dir` as given
  - `--resume` / `--no-resume` (default resume enabled)
- `def main(argv: list[str] | None = None) -> int`: parse args, resolve subsets, call `run_suite(...)`, return 0 on success. No other subcommands.
- `README` documents the run/smoke CLI commands (`python -m experiments.benchmark.runner --preset pilot --output-dir ...`, `--preset core`, `--smoke`), and gives short Python API snippets for E2 landscape (`run_landscape_probes`), E6 overhead (`measure_optimizer_overhead`), E4 retrain/test (`retrain_and_test`, `evaluate_hand_designed`), and report generation (`write_tables`), plus environment/deps and expected runtime per spec.
- `.gitignore` includes `experiments/benchmark/.cache/`, `experiments/results_v2/`.
- Tests in `tests/test_cli.py`: run `subprocess.run([sys.executable, "-m", "experiments.benchmark.runner", "--help"], capture_output=True, text=True)` and assert returncode 0 and each flag name appears in stdout; call `main(["--smoke", "--output-dir", str(tmp_path)])` and assert return value 0 and that `tmp_path/raw/pilot/mnist/S1/random/seed0.summary.json` exists with `n_evaluations == 5` and `complete is True`. Smoke uses `smoke_datasets()` and real `PyTorchBackend` on the 8x8 synthetic single-channel data with 1 epoch; the S1 workspace handles 8x8 (two 2x2 pools: 8->4->2; conv kernel 5 with `padding='same'`).
- Final verification: run `pytest -q` full suite; ensure no failures. Run `python -m experiments.benchmark.runner --smoke --output-dir <temp>`; inspect summary.
- [ ] **Step 1: Write failing test** in `tests/test_cli.py` for `--help` and smoke run; write `.gitignore`/README draft.
- [ ] **Step 2: Run test to verify failure** — `pytest tests/test_cli.py -v`.
- [ ] **Step 3: Implement** CLI (`main`, `if __name__ == "__main__": raise SystemExit(main())`), smoke dataset already in Task 7, README, gitignore. Update `README.md` with a short "Reproducible benchmark (revision)" section linking `experiments/benchmark/README.md`.
- [ ] **Step 4: Run full tests** — `pytest -q`; fix any obsolete old-test assertions; record changes. Run smoke CLI command and check exit 0 and summary file.
- [ ] **Step 5: Commit** — `git add experiments/benchmark/__init__.py experiments/benchmark/runner.py experiments/benchmark/README.md tests/test_cli.py README.md .gitignore && git commit -m "feat: benchmark CLI, docs and smoke mode"`

---

## Plan self-review notes

- Spec §5.2 items 1–6 map to Tasks 1, 2, 3, 4, 5, 7; item 7 (fidelity/config) maps to Task 4 plus the fidelity description in the revision-documents plan Task 6; §5.3 S1 in Tasks 1/4; S2 variable-depth encoding is **not implemented by this plan** and is documented as a deferred extension in the revision plan (never claim it exists); §5.4 data in Task 5; §5.5 training/retrain in Tasks 5/8; §5.6 baselines in Task 6; §5.7 E1–E7 in Tasks 7–9; §5.8–5.10 metrics/stats/tests in Tasks 8–10; §5.11 presets/overhead in Tasks 4/8/10.
- S2 variable-depth is secondary; if the implementation time constrains it, keep E5 out of the runnable core and record the deferral explicitly rather than implementing a partial decoder. (Design calls it secondary; acceptance criteria don't require E5.)
