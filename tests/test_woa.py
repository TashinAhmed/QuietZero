"""Tests for the Whale Optimization Algorithm."""

import pytest
import numpy as np
from deepswarm.woa import WhaleOptimization


@pytest.fixture
def basic_settings():
    """Basic WOA settings for testing."""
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
def woa_optimizer(basic_settings):
    """Create a WOA optimizer instance."""
    return WhaleOptimization(basic_settings)


class TestWhaleOptimizationInitialization:
    """Test suite for WhaleOptimization initialization."""
    
    def test_initialization_with_defaults(self):
        """Test optimizer initializes with default values."""
        settings = {'search_space': {}}
        optimizer = WhaleOptimization(settings)
        
        assert optimizer.population_size == 10
        assert optimizer.max_iterations == 10
        assert optimizer.b == 1
        assert optimizer.iteration == 0
        assert optimizer.whale_index == 0
    
    def test_initialization_with_custom_values(self, basic_settings):
        """Test optimizer initializes with custom values."""
        optimizer = WhaleOptimization(basic_settings)
        
        assert optimizer.population_size == 5
        assert optimizer.max_iterations == 3
        assert optimizer.b == 1
    
    def test_population_initialized(self, woa_optimizer):
        """Test population is initialized correctly."""
        assert len(woa_optimizer.population) == woa_optimizer.population_size
        
        for whale in woa_optimizer.population:
            assert 'position' in whale
            assert 'reward' in whale
            assert isinstance(whale['position'], np.ndarray)
            assert whale['reward'] == -1.0
    
    def test_leader_position_initialized(self, woa_optimizer):
        """Test leader position is initialized."""
        assert len(woa_optimizer._leader_position) == woa_optimizer.dimensions
    
    def test_topology_map_created(self, woa_optimizer):
        """Test topology map is created from search space."""
        assert len(woa_optimizer.topology_map) > 0
        assert woa_optimizer.dimensions > 0


class TestWhaleOptimizationGenerateTopology:
    """Test suite for topology generation."""
    
    def test_generate_topology_returns_tuple(self, woa_optimizer):
        """Test generate_topology returns correct tuple format."""
        result = woa_optimizer.generate_topology()
        
        assert isinstance(result, tuple)
        assert len(result) == 3
        assert isinstance(result[0], int)  # whale_index
        assert isinstance(result[1], list)  # topology
        assert result[2] is None  # state
    
    def test_generate_topology_returns_valid_structure(self, woa_optimizer):
        """Test generated topology has valid structure."""
        _, topology, _ = woa_optimizer.generate_topology()
        
        assert isinstance(topology, list)
        
        for node in topology:
            assert isinstance(node, dict)
            assert 'type' in node
    
    def test_generate_topology_uses_search_space(self, woa_optimizer):
        """Test generated topology uses values from search space."""
        _, topology, _ = woa_optimizer.generate_topology()
        
        for node in topology:
            if node['type'] == 'conv2d':
                if 'filters' in node:
                    assert node['filters'] in [16, 32, 64]
            elif node['type'] == 'dense':
                if 'units' in node:
                    assert node['units'] in [64, 128, 256]


class TestWhaleOptimizationUpdate:
    """Test suite for update mechanism."""
    
    def test_update_with_positive_reward(self, woa_optimizer):
        """Test update with positive reward."""
        whale_idx, _, _ = woa_optimizer.generate_topology()
        woa_optimizer.update(whale_idx, 85.0)
        
        assert woa_optimizer.population[whale_idx]['reward'] == 85.0
    
    def test_update_global_best(self, woa_optimizer):
        """Test global best is updated correctly."""
        whale_idx, _, _ = woa_optimizer.generate_topology()
        woa_optimizer.update(whale_idx, 90.0)
        
        assert woa_optimizer.global_best_reward == 90.0
    
    def test_update_with_higher_reward(self, woa_optimizer):
        """Test update with progressively higher rewards."""
        idx1, _, _ = woa_optimizer.generate_topology()
        woa_optimizer.update(idx1, 70.0)
        assert woa_optimizer.global_best_reward == 70.0
        
        idx2, _, _ = woa_optimizer.generate_topology()
        woa_optimizer.update(idx2, 85.0)
        assert woa_optimizer.global_best_reward == 85.0
    
    def test_update_advances_whale_index(self, woa_optimizer):
        """Test whale index advances after update."""
        initial_index = woa_optimizer.whale_index
        
        whale_idx, _, _ = woa_optimizer.generate_topology()
        woa_optimizer.update(whale_idx, 50.0)
        
        assert woa_optimizer.whale_index == initial_index + 1


class TestWhaleOptimizationIsFinished:
    """Test suite for termination condition."""
    
    def test_not_finished_initially(self, woa_optimizer):
        """Test optimizer not finished at start."""
        assert not woa_optimizer.is_finished()
    
    def test_not_finished_before_max_iterations(self, woa_optimizer):
        """Test optimizer not finished before max iterations."""
        # Complete 2 iterations (max is 3)
        for _ in range(woa_optimizer.population_size * 2):
            idx, _, _ = woa_optimizer.generate_topology()
            woa_optimizer.update(idx, 50.0)
        
        assert not woa_optimizer.is_finished()
    
    def test_finished_at_max_iterations(self, woa_optimizer):
        """Test optimizer finished at max iterations."""
        # Complete 3 iterations (max is 3)
        for _ in range(woa_optimizer.population_size * 3):
            idx, _, _ = woa_optimizer.generate_topology()
            woa_optimizer.update(idx, 50.0)
        
        assert woa_optimizer.is_finished()


class TestWhaleOptimizationStateManagement:
    """Test suite for state checkpointing."""
    
    def test_get_state(self, woa_optimizer):
        """Test get_state returns all necessary state."""
        idx, _, _ = woa_optimizer.generate_topology()
        woa_optimizer.update(idx, 85.0)
        
        state = woa_optimizer.get_state()
        
        assert 'iteration' in state
        assert 'whale_index' in state
        assert 'population' in state
        assert 'leader_position' in state
        assert 'global_best_reward' in state
    
    def test_set_state(self, woa_optimizer):
        """Test set_state restores optimizer state."""
        idx, _, _ = woa_optimizer.generate_topology()
        woa_optimizer.update(idx, 85.0)
        state = woa_optimizer.get_state()
        
        new_optimizer = WhaleOptimization({'search_space': {}})
        new_optimizer.set_state(state)
        
        assert new_optimizer.iteration == woa_optimizer.iteration
        assert new_optimizer.whale_index == woa_optimizer.whale_index
        assert new_optimizer.global_best_reward == 85.0
    
    def test_state_preserves_population(self, woa_optimizer):
        """Test state preserves population positions."""
        idx, _, _ = woa_optimizer.generate_topology()
        woa_optimizer.update(idx, 90.0)
        state = woa_optimizer.get_state()
        
        new_optimizer = WhaleOptimization({'search_space': {}})
        new_optimizer.set_state(state)
        
        assert len(new_optimizer.population) == len(woa_optimizer.population)
        
        for i, whale in enumerate(woa_optimizer.population):
            np.testing.assert_array_almost_equal(
                new_optimizer.population[i]['position'],
                whale['position']
            )
            assert new_optimizer.population[i]['reward'] == whale['reward']
    
    def test_state_preserves_leader(self, woa_optimizer):
        """Test state preserves leader position."""
        idx, _, _ = woa_optimizer.generate_topology()
        woa_optimizer.update(idx, 90.0)
        state = woa_optimizer.get_state()
        
        new_optimizer = WhaleOptimization({'search_space': {}})
        new_optimizer.set_state(state)
        
        np.testing.assert_array_almost_equal(
            new_optimizer._leader_position,
            woa_optimizer._leader_position
        )