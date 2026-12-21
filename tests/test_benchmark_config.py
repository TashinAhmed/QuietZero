import numpy as np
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
