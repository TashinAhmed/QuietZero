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
        seen.add(tuple(tuple(sorted(n.items())) for n in topo))
    assert len(seen) == 20736


def test_decode_clips_coordinates_and_handles_nan():
    schema = EncodingSchema(S1)
    pos = [float('nan'), -5.0] + [10.0] * 10
    topo = schema.decode(pos)
    expected = (0, 0) + tuple(len(d.values) - 1 for d in schema.dimensions[2:])
    assert tuple(schema.encode_choices(topo)) == expected


def test_decode_returns_fresh_nodes_and_emits_fixed_params():
    schema = EncodingSchema(S1)
    assert schema.fixed == {1: {'pool_size': 2}, 3: {'pool_size': 2}}
    first = schema.decode_choices((0,) * 12)
    second = schema.decode_choices((0,) * 12)
    assert all(a is not b for a, b in zip(first, second))
    assert all(node['pool_size'] == 2 for node in first if node['type'] == 'pool2d')
    first[0]['filters'] = 999
    assert second[0]['filters'] != 999


def test_legacy_topology_map():
    schema = EncodingSchema(S1)
    legacy = schema.legacy_topology_map()
    assert len(legacy) == 12
    assert {'layer_type': 'pool2d', 'param': 'type', 'values': ['max', 'avg']} in legacy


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


def test_aco_topologies_use_shared_schema():
    from deepswarm.aco import AntColony
    aco = AntColony({'search_space': S1, 'max_iterations': 20, 'ant_count': 20})
    for _ in range(20):
        _, topology, _ = aco.generate_topology()
        assert [node['type'] for node in topology] == list(SKELETON)
        for node in topology:
            if node['type'] == 'pool2d':
                assert node['pool_type'] in ('max', 'avg')
                assert node['pool_size'] == 2
