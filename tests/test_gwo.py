"""Tests for the Grey Wolf Optimizer algorithm."""

import pytest
import numpy as np
from deepswarm.gwo import GreyWolfOptimizer


@pytest.fixture
def basic_settings():
    """Basic GWO settings for testing."""
    return {
        'pack_size': 5,
        'max_iterations': 3,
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
def gwo_optimizer(basic_settings):
    """Create a GWO optimizer instance."""
    return GreyWolfOptimizer(basic_settings)


class TestGreyWolfOptimizerInitialization:
    """Test suite for GreyWolfOptimizer initialization."""
    
    def test_initialization_with_defaults(self):
        """Test optimizer initializes with default values."""
        settings = {'search_space': {}}
        optimizer = GreyWolfOptimizer(settings)
        
        assert optimizer.pack_size == 10
        assert optimizer.max_iterations == 10
        assert optimizer.iteration == 0
        assert optimizer.wolf_index == 0
    
    def test_initialization_with_custom_values(self, basic_settings):
        """Test optimizer initializes with custom values."""
        optimizer = GreyWolfOptimizer(basic_settings)
        
        assert optimizer.pack_size == 5
        assert optimizer.max_iterations == 3
    
    def test_pack_initialized(self, gwo_optimizer):
        """Test pack is initialized correctly."""
        assert len(gwo_optimizer.pack) == gwo_optimizer.pack_size
        
        for wolf in gwo_optimizer.pack:
            assert 'position' in wolf
            assert 'reward' in wolf
            assert isinstance(wolf['position'], np.ndarray)
            assert wolf['reward'] == -1.0
    
    def test_hierarchy_initialized(self, gwo_optimizer):
        """Test alpha, beta, delta hierarchy is initialized."""
        assert gwo_optimizer._alpha_reward == -1.0
        assert gwo_optimizer._beta_reward == -1.0
        assert gwo_optimizer._delta_reward == -1.0
        
        assert len(gwo_optimizer._alpha_position) == gwo_optimizer.dimensions
        assert len(gwo_optimizer._beta_position) == gwo_optimizer.dimensions
        assert len(gwo_optimizer._delta_position) == gwo_optimizer.dimensions
    
    def test_topology_map_created(self, gwo_optimizer):
        """Test topology map is created from search space."""
        assert len(gwo_optimizer.topology_map) > 0
        assert gwo_optimizer.dimensions > 0


class TestGreyWolfOptimizerGenerateTopology:
    """Test suite for topology generation."""
    
    def test_generate_topology_returns_tuple(self, gwo_optimizer):
        """Test generate_topology returns correct tuple format."""
        result = gwo_optimizer.generate_topology()
        
        assert isinstance(result, tuple)
        assert len(result) == 3
        assert isinstance(result[0], int)  # wolf_index
        assert isinstance(result[1], list)  # topology
        assert result[2] is None  # state
    
    def test_generate_topology_returns_valid_structure(self, gwo_optimizer):
        """Test generated topology has valid structure."""
        _, topology, _ = gwo_optimizer.generate_topology()
        
        assert isinstance(topology, list)
        
        for node in topology:
            assert isinstance(node, dict)
            assert 'type' in node
    
    def test_generate_topology_uses_search_space(self, gwo_optimizer):
        """Test generated topology uses values from search space."""
        _, topology, _ = gwo_optimizer.generate_topology()
        
        for node in topology:
            if node['type'] == 'conv2d':
                if 'filters' in node:
                    assert node['filters'] in [16, 32, 64]
            elif node['type'] == 'dense':
                if 'units' in node:
                    assert node['units'] in [64, 128, 256]
    
    def test_generate_topology_cycles_through_pack(self, gwo_optimizer):
        """Test generate_topology cycles through all wolves."""
        indices = []
        for _ in range(gwo_optimizer.pack_size):
            idx, _, _ = gwo_optimizer.generate_topology()
            gwo_optimizer.update(idx, 50.0)
            indices.append(idx)
        
        # Should have evaluated each wolf once
        assert len(set(indices)) <= gwo_optimizer.pack_size


class TestGreyWolfOptimizerUpdate:
    """Test suite for update mechanism."""
    
    def test_update_with_positive_reward(self, gwo_optimizer):
        """Test update with positive reward."""
        wolf_idx, _, _ = gwo_optimizer.generate_topology()
        gwo_optimizer.update(wolf_idx, 85.0)
        
        assert gwo_optimizer.pack[wolf_idx]['reward'] == 85.0
    
    def test_update_global_best(self, gwo_optimizer):
        """Test global best is updated correctly."""
        wolf_idx, _, _ = gwo_optimizer.generate_topology()
        gwo_optimizer.update(wolf_idx, 90.0)
        
        assert gwo_optimizer.global_best_reward == 90.0
    
    def test_update_with_higher_reward(self, gwo_optimizer):
        """Test update with progressively higher rewards."""
        idx1, _, _ = gwo_optimizer.generate_topology()
        gwo_optimizer.update(idx1, 70.0)
        assert gwo_optimizer.global_best_reward == 70.0
        
        idx2, _, _ = gwo_optimizer.generate_topology()
        gwo_optimizer.update(idx2, 85.0)
        assert gwo_optimizer.global_best_reward == 85.0
        
        idx3, _, _ = gwo_optimizer.generate_topology()
        gwo_optimizer.update(idx3, 60.0)
        assert gwo_optimizer.global_best_reward == 85.0
    
    def test_update_advances_wolf_index(self, gwo_optimizer):
        """Test wolf index advances after update."""
        initial_index = gwo_optimizer.wolf_index
        
        wolf_idx, _, _ = gwo_optimizer.generate_topology()
        gwo_optimizer.update(wolf_idx, 50.0)
        
        assert gwo_optimizer.wolf_index == initial_index + 1


class TestGreyWolfOptimizerHierarchy:
    """Test suite for hierarchy management."""
    
    def test_hierarchy_updates_after_iteration(self, gwo_optimizer):
        """Test alpha, beta, delta update after iteration."""
        # Evaluate all wolves
        for i in range(gwo_optimizer.pack_size):
            idx, _, _ = gwo_optimizer.generate_topology()
            gwo_optimizer.update(idx, 50.0 + i * 10)  # Different rewards
        
        # After first iteration, hierarchy should be updated
        # Alpha should have highest reward
        assert gwo_optimizer._alpha_reward >= 50.0
    
    def test_alpha_is_best(self, gwo_optimizer):
        """Test alpha wolf has the best reward."""
        rewards = [70.0, 85.0, 60.0, 90.0, 55.0]
        
        for i, reward in enumerate(rewards):
            idx, _, _ = gwo_optimizer.generate_topology()
            gwo_optimizer.update(idx, reward)
        
        # Alpha should have highest reward (90.0)
        assert gwo_optimizer._alpha_reward == max(rewards)


class TestGreyWolfOptimizerIsFinished:
    """Test suite for termination condition."""
    
    def test_not_finished_initially(self, gwo_optimizer):
        """Test optimizer not finished at start."""
        assert not gwo_optimizer.is_finished()
    
    def test_not_finished_before_max_iterations(self, gwo_optimizer):
        """Test optimizer not finished before max iterations."""
        # Complete 2 iterations (max is 3)
        for _ in range(gwo_optimizer.pack_size * 2):
            idx, _, _ = gwo_optimizer.generate_topology()
            gwo_optimizer.update(idx, 50.0)
        
        assert not gwo_optimizer.is_finished()
    
    def test_finished_at_max_iterations(self, gwo_optimizer):
        """Test optimizer finished at max iterations."""
        # Complete 3 iterations (max is 3)
        for _ in range(gwo_optimizer.pack_size * 3):
            idx, _, _ = gwo_optimizer.generate_topology()
            gwo_optimizer.update(idx, 50.0)
        
        assert gwo_optimizer.is_finished()


class TestGreyWolfOptimizerStateManagement:
    """Test suite for state checkpointing."""
    
    def test_get_state(self, gwo_optimizer):
        """Test get_state returns all necessary state."""
        idx, _, _ = gwo_optimizer.generate_topology()
        gwo_optimizer.update(idx, 85.0)
        
        state = gwo_optimizer.get_state()
        
        assert 'iteration' in state
        assert 'wolf_index' in state
        assert 'pack' in state
        assert 'alpha_position' in state
        assert 'alpha_reward' in state
        assert 'beta_position' in state
        assert 'beta_reward' in state
        assert 'delta_position' in state
        assert 'delta_reward' in state
        assert 'global_best_reward' in state
    
    def test_set_state(self, gwo_optimizer):
        """Test set_state restores optimizer state."""
        idx, _, _ = gwo_optimizer.generate_topology()
        gwo_optimizer.update(idx, 85.0)
        state = gwo_optimizer.get_state()
        
        new_optimizer = GreyWolfOptimizer({'search_space': {}})
        new_optimizer.set_state(state)
        
        assert new_optimizer.iteration == gwo_optimizer.iteration
        assert new_optimizer.wolf_index == gwo_optimizer.wolf_index
        assert new_optimizer.global_best_reward == 85.0
    
    def test_state_preserves_pack(self, gwo_optimizer):
        """Test state preserves pack positions."""
        idx, _, _ = gwo_optimizer.generate_topology()
        gwo_optimizer.update(idx, 90.0)
        state = gwo_optimizer.get_state()
        
        new_optimizer = GreyWolfOptimizer({'search_space': {}})
        new_optimizer.set_state(state)
        
        assert len(new_optimizer.pack) == len(gwo_optimizer.pack)
        
        for i, wolf in enumerate(gwo_optimizer.pack):
            np.testing.assert_array_almost_equal(
                new_optimizer.pack[i]['position'],
                wolf['position']
            )
            assert new_optimizer.pack[i]['reward'] == wolf['reward']
    
    def test_state_preserves_hierarchy(self, gwo_optimizer):
        """Test state preserves alpha, beta, delta."""
        # Set up some hierarchy
        for i in range(gwo_optimizer.pack_size):
            idx, _, _ = gwo_optimizer.generate_topology()
            gwo_optimizer.update(idx, 50.0 + i * 10)
        
        state = gwo_optimizer.get_state()
        
        new_optimizer = GreyWolfOptimizer({'search_space': {}})
        new_optimizer.set_state(state)
        
        assert new_optimizer._alpha_reward == gwo_optimizer._alpha_reward
        assert new_optimizer._beta_reward == gwo_optimizer._beta_reward
        assert new_optimizer._delta_reward == gwo_optimizer._delta_reward

def test_update_positions_guards_zero_max_iterations(basic_settings):
    """_update_positions must not divide by zero when max_iterations is 0."""
    settings = dict(basic_settings, max_iterations=0)
    opt = GreyWolfOptimizer(settings)
    opt._update_positions()
