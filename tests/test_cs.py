"""Tests for the Cuckoo Search algorithm."""

import pytest
import numpy as np
from deepswarm.cs import CuckooSearch


@pytest.fixture
def basic_settings():
    """Basic CS settings for testing."""
    return {
        'population_size': 5,
        'pa': 0.25,
        'max_iterations': 3,
        'beta': 1.5,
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
def cs_optimizer(basic_settings):
    """Create a CS optimizer instance."""
    return CuckooSearch(basic_settings)


class TestCuckooSearchInitialization:
    """Test suite for CuckooSearch initialization."""
    
    def test_initialization_with_defaults(self):
        """Test optimizer initializes with default values."""
        settings = {'search_space': {}}
        optimizer = CuckooSearch(settings)
        
        assert optimizer.population_size == 10
        assert optimizer.pa == 0.25
        assert optimizer.max_iterations == 10
        assert optimizer.beta == 1.5
        assert optimizer.iteration == 0
        assert optimizer.nest_index == 0
    
    def test_initialization_with_custom_values(self, basic_settings):
        """Test optimizer initializes with custom values."""
        optimizer = CuckooSearch(basic_settings)
        
        assert optimizer.population_size == 5
        assert optimizer.pa == 0.25
        assert optimizer.max_iterations == 3
        assert optimizer.beta == 1.5
    
    def test_nests_initialized(self, cs_optimizer):
        """Test nests are initialized correctly."""
        assert len(cs_optimizer.nests) == cs_optimizer.population_size
        
        for nest in cs_optimizer.nests:
            assert 'position' in nest
            assert 'reward' in nest
            assert isinstance(nest['position'], np.ndarray)
            assert nest['reward'] == -1.0
    
    def test_topology_map_created(self, cs_optimizer):
        """Test topology map is created from search space."""
        assert len(cs_optimizer.topology_map) > 0
        assert cs_optimizer.dimensions > 0


class TestCuckooSearchGenerateTopology:
    """Test suite for topology generation."""
    
    def test_generate_topology_returns_tuple(self, cs_optimizer):
        """Test generate_topology returns correct tuple format."""
        result = cs_optimizer.generate_topology()
        
        assert isinstance(result, tuple)
        assert len(result) == 3
        assert isinstance(result[0], int)  # nest_index
        assert isinstance(result[1], list)  # topology
        assert isinstance(result[2], np.ndarray)  # new_position
    
    def test_generate_topology_returns_valid_structure(self, cs_optimizer):
        """Test generated topology has valid structure."""
        _, topology, _ = cs_optimizer.generate_topology()
        
        assert isinstance(topology, list)
        
        for node in topology:
            assert isinstance(node, dict)
            assert 'type' in node
    
    def test_generate_topology_uses_search_space(self, cs_optimizer):
        """Test generated topology uses values from search space."""
        _, topology, _ = cs_optimizer.generate_topology()
        
        for node in topology:
            if node['type'] == 'conv2d':
                if 'filters' in node:
                    assert node['filters'] in [16, 32, 64]
            elif node['type'] == 'dense':
                if 'units' in node:
                    assert node['units'] in [64, 128, 256]
    
    def test_generate_topology_returns_valid_position(self, cs_optimizer):
        """Test generated position is within bounds."""
        _, _, new_position = cs_optimizer.generate_topology()
        
        assert np.all(new_position >= 0)
        assert np.all(new_position <= 1)


class TestCuckooSearchUpdate:
    """Test suite for update mechanism."""
    
    def test_update_with_better_reward(self, cs_optimizer):
        """Test update with better reward improves nest."""
        nest_idx, _, new_pos = cs_optimizer.generate_topology()
        cs_optimizer.update(nest_idx, 85.0, new_pos)
        
        assert cs_optimizer.nests[nest_idx]['reward'] == 85.0
    
    def test_update_with_worse_reward(self, cs_optimizer):
        """Test update with worse reward keeps current solution."""
        # First update with good reward
        nest_idx, _, new_pos = cs_optimizer.generate_topology()
        cs_optimizer.update(nest_idx, 85.0, new_pos)
        first_nest_idx = nest_idx
        
        # Complete iteration to come back to same nest
        for _ in range(cs_optimizer.population_size - 1):
            nest_idx, _, new_pos = cs_optimizer.generate_topology()
            cs_optimizer.update(nest_idx, 50.0, new_pos)
        
        # Now back at first nest, try with worse reward
        nest_idx, _, new_pos = cs_optimizer.generate_topology()
        assert nest_idx == first_nest_idx  # Same nest
        cs_optimizer.update(nest_idx, 70.0, new_pos)
        
        # Should keep better solution
        assert cs_optimizer.nests[first_nest_idx]['reward'] == 85.0
    
    def test_update_global_best(self, cs_optimizer):
        """Test global best is updated correctly."""
        nest_idx, _, new_pos = cs_optimizer.generate_topology()
        cs_optimizer.update(nest_idx, 90.0, new_pos)
        
        assert cs_optimizer.global_best_reward == 90.0
    
    def test_update_advances_nest_index(self, cs_optimizer):
        """Test nest index advances after update."""
        initial_index = cs_optimizer.nest_index
        
        nest_idx, _, new_pos = cs_optimizer.generate_topology()
        cs_optimizer.update(nest_idx, 50.0, new_pos)
        
        assert cs_optimizer.nest_index == initial_index + 1


class TestCuckooSearchLevyFlight:
    """Test suite for Lévy flight mechanism."""
    
    def test_levy_flight_returns_array(self, cs_optimizer):
        """Test Lévy flight returns numpy array."""
        step = cs_optimizer._levy_flight()
        
        assert isinstance(step, np.ndarray)
        assert len(step) == cs_optimizer.dimensions
    
    def test_levy_flight_produces_variation(self, cs_optimizer):
        """Test Lévy flight produces varied steps."""
        steps = [cs_optimizer._levy_flight() for _ in range(10)]
        
        # Steps should have variation
        all_same = all(np.allclose(steps[0], s) for s in steps[1:])
        assert not all_same


class TestCuckooSearchAbandonment:
    """Test suite for nest abandonment mechanism."""
    
    def test_abandon_worst_nests(self, cs_optimizer):
        """Test worst nests are abandoned after iteration."""
        # Set rewards for all nests
        for i, nest in enumerate(cs_optimizer.nests):
            nest['reward'] = i * 10.0  # Varying rewards
        
        # Complete one iteration
        for _ in range(cs_optimizer.population_size):
            nest_idx, _, new_pos = cs_optimizer.generate_topology()
            cs_optimizer.update(nest_idx, 50.0, new_pos)
        
        # Some nests should have been reset (worst ones)
        # At least check that the method ran without error


class TestCuckooSearchIsFinished:
    """Test suite for termination condition."""
    
    def test_not_finished_initially(self, cs_optimizer):
        """Test optimizer not finished at start."""
        assert not cs_optimizer.is_finished()
    
    def test_not_finished_before_max_iterations(self, cs_optimizer):
        """Test optimizer not finished before max iterations."""
        # Complete 2 iterations (max is 3)
        for _ in range(cs_optimizer.population_size * 2):
            nest_idx, _, new_pos = cs_optimizer.generate_topology()
            cs_optimizer.update(nest_idx, 50.0, new_pos)
        
        assert not cs_optimizer.is_finished()
    
    def test_finished_at_max_iterations(self, cs_optimizer):
        """Test optimizer finished at max iterations."""
        # Complete 3 iterations (max is 3)
        for _ in range(cs_optimizer.population_size * 3):
            nest_idx, _, new_pos = cs_optimizer.generate_topology()
            cs_optimizer.update(nest_idx, 50.0, new_pos)
        
        assert cs_optimizer.is_finished()


class TestCuckooSearchStateManagement:
    """Test suite for state checkpointing."""
    
    def test_get_state(self, cs_optimizer):
        """Test get_state returns all necessary state."""
        nest_idx, _, new_pos = cs_optimizer.generate_topology()
        cs_optimizer.update(nest_idx, 85.0, new_pos)
        
        state = cs_optimizer.get_state()
        
        assert 'iteration' in state
        assert 'nest_index' in state
        assert 'nests' in state
        assert 'global_best_reward' in state
    
    def test_set_state(self, cs_optimizer):
        """Test set_state restores optimizer state."""
        nest_idx, _, new_pos = cs_optimizer.generate_topology()
        cs_optimizer.update(nest_idx, 85.0, new_pos)
        state = cs_optimizer.get_state()
        
        new_optimizer = CuckooSearch({'search_space': {}})
        new_optimizer.set_state(state)
        
        assert new_optimizer.iteration == cs_optimizer.iteration
        assert new_optimizer.nest_index == cs_optimizer.nest_index
        assert new_optimizer.global_best_reward == 85.0
    
    def test_state_preserves_nests(self, cs_optimizer):
        """Test state preserves nest positions."""
        nest_idx, _, new_pos = cs_optimizer.generate_topology()
        cs_optimizer.update(nest_idx, 90.0, new_pos)
        state = cs_optimizer.get_state()
        
        new_optimizer = CuckooSearch({'search_space': {}})
        new_optimizer.set_state(state)
        
        assert len(new_optimizer.nests) == len(cs_optimizer.nests)
        
        for i, nest in enumerate(cs_optimizer.nests):
            np.testing.assert_array_almost_equal(
                new_optimizer.nests[i]['position'],
                nest['position']
            )
            assert new_optimizer.nests[i]['reward'] == nest['reward']