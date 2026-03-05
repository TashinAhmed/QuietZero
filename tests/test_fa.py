"""Tests for the Firefly Algorithm."""

import pytest
import numpy as np
from deepswarm.fa import FireflyAlgorithm


@pytest.fixture
def basic_settings():
    """Basic FA settings for testing."""
    return {
        'population_size': 5,
        'max_iterations': 3,
        'alpha': 0.2,
        'beta0': 1.0,
        'gamma': 1.0,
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
def fa_optimizer(basic_settings):
    """Create a FA optimizer instance."""
    return FireflyAlgorithm(basic_settings)


class TestFireflyAlgorithmInitialization:
    """Test suite for FireflyAlgorithm initialization."""
    
    def test_initialization_with_defaults(self):
        """Test optimizer initializes with default values."""
        settings = {'search_space': {}}
        optimizer = FireflyAlgorithm(settings)
        
        assert optimizer.population_size == 10
        assert optimizer.max_iterations == 10
        assert optimizer.alpha == 0.2
        assert optimizer.beta0 == 1.0
        assert optimizer.gamma == 1.0
        assert optimizer.iteration == 0
        assert optimizer.firefly_i == 0
        assert optimizer.firefly_j == 0
    
    def test_initialization_with_custom_values(self, basic_settings):
        """Test optimizer initializes with custom values."""
        optimizer = FireflyAlgorithm(basic_settings)
        
        assert optimizer.population_size == 5
        assert optimizer.max_iterations == 3
        assert optimizer.alpha == 0.2
        assert optimizer.beta0 == 1.0
        assert optimizer.gamma == 1.0
    
    def test_fireflies_initialized(self, fa_optimizer):
        """Test fireflies are initialized correctly."""
        assert len(fa_optimizer.fireflies) == fa_optimizer.population_size
        
        for firefly in fa_optimizer.fireflies:
            assert 'position' in firefly
            assert 'reward' in firefly
            assert isinstance(firefly['position'], np.ndarray)
            assert firefly['reward'] == -1.0
    
    def test_topology_map_created(self, fa_optimizer):
        """Test topology map is created from search space."""
        assert len(fa_optimizer.topology_map) > 0
        assert fa_optimizer.dimensions > 0


class TestFireflyAlgorithmGenerateTopology:
    """Test suite for topology generation."""
    
    def test_generate_topology_returns_tuple(self, fa_optimizer):
        """Test generate_topology returns correct tuple format."""
        result = fa_optimizer.generate_topology()
        
        assert isinstance(result, tuple)
        assert len(result) == 3
        assert isinstance(result[0], tuple)  # (i, j) indices
        assert len(result[0]) == 2
        assert isinstance(result[1], list)  # topology
        assert isinstance(result[2], np.ndarray)  # new_position
    
    def test_generate_topology_returns_valid_structure(self, fa_optimizer):
        """Test generated topology has valid structure."""
        _, topology, _ = fa_optimizer.generate_topology()
        
        assert isinstance(topology, list)
        
        for node in topology:
            assert isinstance(node, dict)
            assert 'type' in node
    
    def test_generate_topology_uses_search_space(self, fa_optimizer):
        """Test generated topology uses values from search space."""
        _, topology, _ = fa_optimizer.generate_topology()
        
        for node in topology:
            if node['type'] == 'conv2d':
                if 'filters' in node:
                    assert node['filters'] in [16, 32, 64]
            elif node['type'] == 'dense':
                if 'units' in node:
                    assert node['units'] in [64, 128, 256]
    
    def test_generate_topology_returns_valid_position(self, fa_optimizer):
        """Test generated position is within bounds."""
        _, _, new_position = fa_optimizer.generate_topology()
        
        assert np.all(new_position >= 0)
        assert np.all(new_position <= 1)


class TestFireflyAlgorithmUpdate:
    """Test suite for update mechanism."""
    
    def test_update_with_better_reward(self, fa_optimizer):
        """Test update with better reward improves firefly."""
        indices, _, new_pos = fa_optimizer.generate_topology()
        fa_optimizer.update(indices, 85.0, new_pos)
        
        i, _ = indices
        assert fa_optimizer.fireflies[i]['reward'] == 85.0
    
    def test_update_global_best(self, fa_optimizer):
        """Test global best is updated correctly."""
        indices, _, new_pos = fa_optimizer.generate_topology()
        fa_optimizer.update(indices, 90.0, new_pos)
        
        assert fa_optimizer.global_best_reward == 90.0
    
    def test_update_with_higher_reward(self, fa_optimizer):
        """Test global best tracks highest reward."""
        indices1, _, new_pos1 = fa_optimizer.generate_topology()
        fa_optimizer.update(indices1, 70.0, new_pos1)
        assert fa_optimizer.global_best_reward == 70.0
        
        indices2, _, new_pos2 = fa_optimizer.generate_topology()
        fa_optimizer.update(indices2, 85.0, new_pos2)
        assert fa_optimizer.global_best_reward == 85.0


class TestFireflyAlgorithmAttractiveness:
    """Test suite for attractiveness calculation."""
    
    def test_calculate_distance(self, fa_optimizer):
        """Test distance calculation."""
        x1 = np.array([0.0, 0.0, 0.0])
        x2 = np.array([1.0, 1.0, 1.0])
        
        distance = fa_optimizer._calculate_distance(x1, x2)
        
        expected = np.sqrt(3)
        assert np.isclose(distance, expected)
    
    def test_calculate_attractiveness_decreases_with_distance(self, fa_optimizer):
        """Test attractiveness decreases as distance increases."""
        r1 = 0.5
        r2 = 1.0
        r3 = 2.0
        
        beta1 = fa_optimizer._calculate_attractiveness(r1)
        beta2 = fa_optimizer._calculate_attractiveness(r2)
        beta3 = fa_optimizer._calculate_attractiveness(r3)
        
        assert beta1 > beta2 > beta3
    
    def test_attractiveness_at_zero(self, fa_optimizer):
        """Test attractiveness at zero distance equals beta0."""
        beta = fa_optimizer._calculate_attractiveness(0.0)
        
        assert np.isclose(beta, fa_optimizer.beta0)


class TestFireflyAlgorithmIsFinished:
    """Test suite for termination condition."""
    
    def test_not_finished_initially(self, fa_optimizer):
        """Test optimizer not finished at start."""
        assert not fa_optimizer.is_finished()
    
    def test_not_finished_before_max_iterations(self, fa_optimizer):
        """Test optimizer not finished before max iterations."""
        # Complete 2 iterations
        for _ in range(fa_optimizer.population_size * fa_optimizer.population_size * 2):
            indices, _, new_pos = fa_optimizer.generate_topology()
            fa_optimizer.update(indices, 50.0, new_pos)
        
        assert not fa_optimizer.is_finished()
    
    def test_finished_at_max_iterations(self, fa_optimizer):
        """Test optimizer finished at max iterations."""
        # Complete 3 iterations (max is 3)
        for _ in range(fa_optimizer.population_size * fa_optimizer.population_size * 3):
            indices, _, new_pos = fa_optimizer.generate_topology()
            fa_optimizer.update(indices, 50.0, new_pos)
        
        assert fa_optimizer.is_finished()


class TestFireflyAlgorithmStateManagement:
    """Test suite for state checkpointing."""
    
    def test_get_state(self, fa_optimizer):
        """Test get_state returns all necessary state."""
        indices, _, new_pos = fa_optimizer.generate_topology()
        fa_optimizer.update(indices, 85.0, new_pos)
        
        state = fa_optimizer.get_state()
        
        assert 'iteration' in state
        assert 'firefly_i' in state
        assert 'firefly_j' in state
        assert 'fireflies' in state
        assert 'global_best_reward' in state
    
    def test_set_state(self, fa_optimizer):
        """Test set_state restores optimizer state."""
        indices, _, new_pos = fa_optimizer.generate_topology()
        fa_optimizer.update(indices, 85.0, new_pos)
        state = fa_optimizer.get_state()
        
        new_optimizer = FireflyAlgorithm({'search_space': {}})
        new_optimizer.set_state(state)
        
        assert new_optimizer.iteration == fa_optimizer.iteration
        assert new_optimizer.firefly_i == fa_optimizer.firefly_i
        assert new_optimizer.firefly_j == fa_optimizer.firefly_j
        assert new_optimizer.global_best_reward == 85.0
    
    def test_state_preserves_fireflies(self, fa_optimizer):
        """Test state preserves firefly positions."""
        indices, _, new_pos = fa_optimizer.generate_topology()
        fa_optimizer.update(indices, 90.0, new_pos)
        state = fa_optimizer.get_state()
        
        new_optimizer = FireflyAlgorithm({'search_space': {}})
        new_optimizer.set_state(state)
        
        assert len(new_optimizer.fireflies) == len(fa_optimizer.fireflies)
        
        for i, firefly in enumerate(fa_optimizer.fireflies):
            np.testing.assert_array_almost_equal(
                new_optimizer.fireflies[i]['position'],
                firefly['position']
            )
            assert new_optimizer.fireflies[i]['reward'] == firefly['reward']