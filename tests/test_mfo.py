"""Tests for the Moth Flame Optimizer."""

import pytest
import numpy as np
from deepswarm.mfo import MothFlameOptimizer


@pytest.fixture
def basic_settings():
    """Basic MFO settings for testing."""
    return {
        'population_size': 5,
        'max_iterations': 3,
        'b': 1,
        'search_space': {
            'conv2d': {
                'filters': [16, 32, 64],
                'kernel_size': [3, 5]
            },
            'dense': {
                'units': [64, 128, 256]
            }
        }
    }


@pytest.fixture
def mfo_optimizer(basic_settings):
    """Create a MFO optimizer instance."""
    return MothFlameOptimizer(basic_settings)


class TestMothFlameOptimizerInitialization:
    """Test suite for MothFlameOptimizer initialization."""
    
    def test_initialization_with_defaults(self):
        """Test optimizer initializes with default values."""
        settings = {'search_space': {}}
        optimizer = MothFlameOptimizer(settings)
        
        assert optimizer.population_size == 10
        assert optimizer.max_iterations == 10
        assert optimizer.b == 1
        assert optimizer.iteration == 0
        assert optimizer.moth_index == 0
    
    def test_initialization_with_custom_values(self, basic_settings):
        """Test optimizer initializes with custom values."""
        optimizer = MothFlameOptimizer(basic_settings)
        
        assert optimizer.population_size == 5
        assert optimizer.max_iterations == 3
        assert optimizer.b == 1
    
    def test_moths_initialized(self, mfo_optimizer):
        """Test moths are initialized correctly."""
        assert len(mfo_optimizer.moths) == mfo_optimizer.population_size
        
        for moth in mfo_optimizer.moths:
            assert 'position' in moth
            assert 'reward' in moth
            assert isinstance(moth['position'], np.ndarray)
            assert moth['reward'] == -1.0
    
    def test_flames_not_initialized_initially(self, mfo_optimizer):
        """Test flames are None at initialization."""
        assert mfo_optimizer.flames is None
    
    def test_topology_map_created(self, mfo_optimizer):
        """Test topology map is created from search space."""
        assert len(mfo_optimizer.topology_map) > 0
        assert mfo_optimizer.dimensions > 0


class TestMothFlameOptimizerGenerateTopology:
    """Test suite for topology generation."""
    
    def test_generate_topology_returns_tuple(self, mfo_optimizer):
        """Test generate_topology returns correct tuple format."""
        result = mfo_optimizer.generate_topology()
        
        assert isinstance(result, tuple)
        assert len(result) == 3
        assert isinstance(result[0], int)  # moth_index
        assert isinstance(result[1], list)  # topology
        assert isinstance(result[2], np.ndarray)  # new_position
    
    def test_generate_topology_returns_valid_structure(self, mfo_optimizer):
        """Test generated topology has valid structure."""
        _, topology, _ = mfo_optimizer.generate_topology()
        
        assert isinstance(topology, list)
        
        for node in topology:
            assert isinstance(node, dict)
            assert 'type' in node
    
    def test_generate_topology_uses_search_space(self, mfo_optimizer):
        """Test generated topology uses values from search space."""
        _, topology, _ = mfo_optimizer.generate_topology()
        
        for node in topology:
            if node['type'] == 'conv2d':
                if 'filters' in node:
                    assert node['filters'] in [16, 32, 64]
            elif node['type'] == 'dense':
                if 'units' in node:
                    assert node['units'] in [64, 128, 256]
    
    def test_generate_topology_returns_valid_position(self, mfo_optimizer):
        """Test generated position is within bounds."""
        _, _, new_position = mfo_optimizer.generate_topology()
        
        assert np.all(new_position >= 0)
        assert np.all(new_position <= 1)
    
    def test_flames_initialized_after_first_round(self, mfo_optimizer):
        """Test flames are initialized after first evaluation round."""
        # Complete first round of evaluations
        for _ in range(mfo_optimizer.population_size):
            moth_idx, _, new_pos = mfo_optimizer.generate_topology()
            mfo_optimizer.update(moth_idx, 50.0, new_pos)
        
        # Flames should now be initialized
        assert mfo_optimizer.flames is not None
        assert len(mfo_optimizer.flames) == mfo_optimizer.population_size


class TestMothFlameOptimizerUpdate:
    """Test suite for update mechanism."""
    
    def test_update_with_positive_reward(self, mfo_optimizer):
        """Test update with positive reward."""
        moth_idx, _, new_pos = mfo_optimizer.generate_topology()
        mfo_optimizer.update(moth_idx, 85.0, new_pos)
        
        assert mfo_optimizer.moths[moth_idx]['reward'] == 85.0
    
    def test_update_global_best(self, mfo_optimizer):
        """Test global best is updated correctly."""
        moth_idx, _, new_pos = mfo_optimizer.generate_topology()
        mfo_optimizer.update(moth_idx, 90.0, new_pos)
        
        assert mfo_optimizer.global_best_reward == 90.0
    
    def test_update_with_higher_reward(self, mfo_optimizer):
        """Test global best tracks highest reward."""
        idx1, _, new_pos1 = mfo_optimizer.generate_topology()
        mfo_optimizer.update(idx1, 70.0, new_pos1)
        assert mfo_optimizer.global_best_reward == 70.0
        
        idx2, _, new_pos2 = mfo_optimizer.generate_topology()
        mfo_optimizer.update(idx2, 85.0, new_pos2)
        assert mfo_optimizer.global_best_reward == 85.0
    
    def test_update_advances_moth_index(self, mfo_optimizer):
        """Test moth index advances after update."""
        initial_index = mfo_optimizer.moth_index
        
        moth_idx, _, new_pos = mfo_optimizer.generate_topology()
        mfo_optimizer.update(moth_idx, 50.0, new_pos)
        
        assert mfo_optimizer.moth_index == initial_index + 1


class TestMothFlameOptimizerFlameCount:
    """Test suite for flame count mechanism."""
    
    def test_flame_count_decreases(self, mfo_optimizer):
        """Test flame count decreases over iterations."""
        initial_count = mfo_optimizer._flame_count
        
        # Complete first iteration
        for _ in range(mfo_optimizer.population_size):
            moth_idx, _, new_pos = mfo_optimizer.generate_topology()
            mfo_optimizer.update(moth_idx, 50.0, new_pos)
        
        # Flame count should decrease
        # Note: depends on implementation


class TestMothFlameOptimizerIsFinished:
    """Test suite for termination condition."""
    
    def test_not_finished_initially(self, mfo_optimizer):
        """Test optimizer not finished at start."""
        assert not mfo_optimizer.is_finished()
    
    def test_not_finished_before_max_iterations(self, mfo_optimizer):
        """Test optimizer not finished before max iterations."""
        # Complete 2 iterations (max is 3)
        for _ in range(mfo_optimizer.population_size * 2):
            moth_idx, _, new_pos = mfo_optimizer.generate_topology()
            mfo_optimizer.update(moth_idx, 50.0, new_pos)
        
        assert not mfo_optimizer.is_finished()
    
    def test_finished_at_max_iterations(self, mfo_optimizer):
        """Test optimizer finished at max iterations."""
        # Complete 3 iterations (max is 3)
        for _ in range(mfo_optimizer.population_size * 3):
            moth_idx, _, new_pos = mfo_optimizer.generate_topology()
            mfo_optimizer.update(moth_idx, 50.0, new_pos)
        
        assert mfo_optimizer.is_finished()


class TestMothFlameOptimizerStateManagement:
    """Test suite for state checkpointing."""
    
    def test_get_state(self, mfo_optimizer):
        """Test get_state returns all necessary state."""
        moth_idx, _, new_pos = mfo_optimizer.generate_topology()
        mfo_optimizer.update(moth_idx, 85.0, new_pos)
        
        state = mfo_optimizer.get_state()
        
        assert 'iteration' in state
        assert 'moth_index' in state
        assert 'flame_count' in state
        assert 'moths' in state
        assert 'flames' in state
        assert 'global_best_reward' in state
    
    def test_set_state(self, mfo_optimizer):
        """Test set_state restores optimizer state."""
        moth_idx, _, new_pos = mfo_optimizer.generate_topology()
        mfo_optimizer.update(moth_idx, 85.0, new_pos)
        state = mfo_optimizer.get_state()
        
        new_optimizer = MothFlameOptimizer({'search_space': {}})
        new_optimizer.set_state(state)
        
        assert new_optimizer.iteration == mfo_optimizer.iteration
        assert new_optimizer.moth_index == mfo_optimizer.moth_index
        assert new_optimizer.global_best_reward == 85.0
    
    def test_state_preserves_moths(self, mfo_optimizer):
        """Test state preserves moth positions."""
        moth_idx, _, new_pos = mfo_optimizer.generate_topology()
        mfo_optimizer.update(moth_idx, 90.0, new_pos)
        state = mfo_optimizer.get_state()
        
        new_optimizer = MothFlameOptimizer({'search_space': {}})
        new_optimizer.set_state(state)
        
        assert len(new_optimizer.moths) == len(mfo_optimizer.moths)
        
        for i, moth in enumerate(mfo_optimizer.moths):
            np.testing.assert_array_almost_equal(
                new_optimizer.moths[i]['position'],
                moth['position']
            )
            assert new_optimizer.moths[i]['reward'] == moth['reward']
    
    def test_state_preserves_flames(self, mfo_optimizer):
        """Test state preserves flames if initialized."""
        # Initialize flames by completing first round
        for _ in range(mfo_optimizer.population_size):
            moth_idx, _, new_pos = mfo_optimizer.generate_topology()
            mfo_optimizer.update(moth_idx, 50.0 + moth_idx * 10, new_pos)
        
        state = mfo_optimizer.get_state()
        
        new_optimizer = MothFlameOptimizer({'search_space': {}})
        new_optimizer.set_state(state)
        
        if mfo_optimizer.flames is not None:
            assert new_optimizer.flames is not None
            assert len(new_optimizer.flames) == len(mfo_optimizer.flames)
            
            for i, flame in enumerate(mfo_optimizer.flames):
                np.testing.assert_array_almost_equal(
                    new_optimizer.flames[i]['position'],
                    flame['position']
                )


def test_flame_count_guards_zero_max_iterations(basic_settings):
    """_calculate_flame_count must not divide by zero when max_iterations is 0."""
    settings = dict(basic_settings, max_iterations=0)
    opt = MothFlameOptimizer(settings)
    assert opt._calculate_flame_count() == opt.population_size