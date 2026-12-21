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
