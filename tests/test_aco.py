"""Tests for the Ant Colony Optimization algorithm."""

import pytest
import copy
import numpy as np
from deepswarm.aco import AntColony


@pytest.fixture
def basic_settings():
    """Basic ACO settings for testing."""
    return {
        'alpha': 1.0,
        'beta': 1.0,
        'rho': 0.1,
        'q': 1.0,
        'max_iterations': 5,
        'ant_count': 5,
        'search_space': {
            'conv2d': {
                'filters': [16, 32, 64],
                'kernel_size': [3, 5],
                'activation': ['relu', 'tanh']
            },
            'pool2d': {
                'pool_size': [2, 3],
                'type': ['max', 'avg']
            },
            'dense': {
                'units': [64, 128, 256],
                'activation': ['relu', 'sigmoid']
            }
        }
    }


@pytest.fixture
def aco_optimizer(basic_settings):
    """Create an ACO optimizer instance."""
    return AntColony(basic_settings)


class TestAntColonyInitialization:
    """Test suite for AntColony initialization."""
    
    def test_initialization_with_defaults(self):
        """Test optimizer initializes with default values."""
        settings = {'search_space': {}}
        optimizer = AntColony(settings)
        
        assert optimizer.alpha == 1.0
        assert optimizer.beta == 1.0
        assert optimizer.rho == 0.1
        assert optimizer.q == 1.0
        assert optimizer.max_iterations == 10
        assert optimizer.iteration == 0
    
    def test_initialization_with_custom_values(self, basic_settings):
        """Test optimizer initializes with custom values."""
        optimizer = AntColony(basic_settings)
        
        assert optimizer.alpha == 1.0
        assert optimizer.beta == 1.0
        assert optimizer.rho == 0.1
        assert optimizer.q == 1.0
        assert optimizer.max_iterations == 5
        assert optimizer.ant_count == 5
    
    def test_pheromones_initialized(self, aco_optimizer):
        """Test pheromones are initialized correctly."""
        pheromones = aco_optimizer.pheromones
        
        assert isinstance(pheromones, list)
        assert len(pheromones) == aco_optimizer._encoding.dimension_count
        
        # Check every per-occurrence array is initialized to 1.0
        for dimension, values in zip(aco_optimizer._encoding.dimensions, pheromones):
            assert isinstance(values, np.ndarray)
            assert np.array_equal(values, np.ones(len(dimension.values)))


class TestAntColonyGenerateTopology:
    """Test suite for topology generation."""
    
    def test_generate_topology_returns_tuple(self, aco_optimizer):
        """Test generate_topology returns correct tuple format."""
        result = aco_optimizer.generate_topology()
        
        assert isinstance(result, tuple)
        assert len(result) == 3
        assert isinstance(result[0], int)  # ant_id
        assert isinstance(result[1], list)  # topology
        assert result[2] is None  # state
    
    def test_generate_topology_assigns_ant_ids_without_advancing_iteration(self, aco_optimizer):
        """Test iteration advances per generation, not per generate call."""
        assert aco_optimizer.iteration == 0
        
        ant_id1, _, _ = aco_optimizer.generate_topology()
        assert ant_id1 == 0
        assert aco_optimizer.iteration == 0
        
        ant_id2, _, _ = aco_optimizer.generate_topology()
        assert ant_id2 == 1
        assert aco_optimizer.iteration == 0
    
    def test_generate_topology_returns_valid_structure(self, aco_optimizer):
        """Test generated topology has valid structure."""
        _, topology, _ = aco_optimizer.generate_topology()
        
        assert isinstance(topology, list)
        assert len(topology) > 0
        
        for node in topology:
            assert isinstance(node, dict)
            assert 'type' in node
    
    def test_generate_topology_uses_search_space(self, aco_optimizer):
        """Test generated topology uses values from search space."""
        _, topology, _ = aco_optimizer.generate_topology()
        
        for node in topology:
            if node['type'] == 'conv2d':
                if 'filters' in node:
                    assert node['filters'] in [16, 32, 64]
                if 'kernel_size' in node:
                    assert node['kernel_size'] in [3, 5]
            elif node['type'] == 'dense':
                if 'units' in node:
                    assert node['units'] in [64, 128, 256]


class TestAntColonyUpdate:
    """Test suite for update mechanism."""
    
    def test_update_with_positive_reward(self, aco_optimizer):
        """Test update with positive reward."""
        ant_id, topology, _ = aco_optimizer.generate_topology()
        aco_optimizer.update(ant_id, 85.0)
        # Global best updates immediately, so truncated generations still
        # contribute to best_reward/best_topology.
        assert aco_optimizer.global_best_reward == 85.0

        for _ in range(aco_optimizer.ant_count - 1):
            other_id, _, _ = aco_optimizer.generate_topology()
            aco_optimizer.update(other_id, 0.0)
        
        # Check global best remains updated
        assert aco_optimizer.global_best_reward == 85.0
    
    def test_update_with_higher_reward(self, aco_optimizer):
        """Test update with progressively higher rewards."""
        for expected_best, reward in [(70.0, 70.0), (85.0, 85.0), (85.0, 60.0)]:
            ant_id1, _, _ = aco_optimizer.generate_topology()
            aco_optimizer.update(ant_id1, reward)
            for _ in range(aco_optimizer.ant_count - 1):
                ant_id2, _, _ = aco_optimizer.generate_topology()
                aco_optimizer.update(ant_id2, 0.0)
            assert aco_optimizer.global_best_reward == expected_best
    
    def test_update_with_zero_reward(self, aco_optimizer):
        """Test update with zero reward."""
        ant_id, topology, _ = aco_optimizer.generate_topology()
        
        aco_optimizer.update(ant_id, 0.0)
        
        # Zero reward beats the -1.0 initial sentinel (immediate update),
        # while pheromone deposition stays reserved for positive rewards.
        assert aco_optimizer.global_best_reward == 0.0
    
    def test_pheromone_evaporation(self, aco_optimizer):
        """Test pheromone evaporation happens once per generation."""
        ant_id, _, _ = aco_optimizer.generate_topology()
        initial_pheromones = [p.copy() for p in aco_optimizer.pheromones]
        
        aco_optimizer.update(ant_id, 0.0)
        for before, after in zip(initial_pheromones, aco_optimizer.pheromones):
            assert np.array_equal(after, before)

        for _ in range(aco_optimizer.ant_count - 1):
            other_id, _, _ = aco_optimizer.generate_topology()
            aco_optimizer.update(other_id, 0.0)

        for before, after in zip(initial_pheromones, aco_optimizer.pheromones):
            assert np.allclose(after, before * (1 - aco_optimizer.rho))


class TestAntColonyIsFinished:
    """Test suite for termination condition."""
    
    def test_not_finished_initially(self, aco_optimizer):
        """Test optimizer not finished at start."""
        assert not aco_optimizer.is_finished()
    
    def test_not_finished_before_max_iterations(self, aco_optimizer):
        """Test optimizer not finished before max iterations."""
        for _ in range(4):  # max_iterations is 5
            for _ in range(aco_optimizer.ant_count):
                ant_id, _, _ = aco_optimizer.generate_topology()
                aco_optimizer.update(ant_id, 0.0)
        
        assert not aco_optimizer.is_finished()
    
    def test_finished_at_max_iterations(self, aco_optimizer):
        """Test optimizer finished at max iterations."""
        for _ in range(5):  # max_iterations is 5
            for _ in range(aco_optimizer.ant_count):
                ant_id, _, _ = aco_optimizer.generate_topology()
                aco_optimizer.update(ant_id, 0.0)
        
        assert aco_optimizer.is_finished()


class TestAntColonyStateManagement:
    """Test suite for state checkpointing."""
    
    def test_get_state(self, aco_optimizer):
        """Test get_state returns all necessary state."""
        ant_id, _, _ = aco_optimizer.generate_topology()
        aco_optimizer.update(ant_id, 85.0)
        for _ in range(aco_optimizer.ant_count - 1):
            other_id, _, _ = aco_optimizer.generate_topology()
            aco_optimizer.update(other_id, 0.0)
        
        state = aco_optimizer.get_state()
        
        assert 'iteration' in state
        assert 'ant_index' in state
        assert 'pending' in state
        assert 'pheromones' in state
        assert 'global_best_reward' in state
        assert 'global_best_topology' in state
        assert 'local_best_reward' in state
        
        assert state['iteration'] == 1
        assert state['global_best_reward'] == 85.0
    
    def test_set_state(self, aco_optimizer):
        """Test set_state restores optimizer state."""
        ant_id, _, _ = aco_optimizer.generate_topology()
        aco_optimizer.update(ant_id, 85.0)
        for _ in range(aco_optimizer.ant_count - 1):
            other_id, _, _ = aco_optimizer.generate_topology()
            aco_optimizer.update(other_id, 0.0)
        state = aco_optimizer.get_state()
        
        new_optimizer = AntColony({'search_space': {}})
        new_optimizer.set_state(state)
        
        assert new_optimizer.iteration == 1
        assert new_optimizer.global_best_reward == 85.0
        assert len(new_optimizer.pheromones) == len(aco_optimizer.pheromones)
        for restored, expected in zip(new_optimizer.pheromones, aco_optimizer.pheromones):
            np.testing.assert_allclose(restored, expected)
    
    def test_state_preserves_pheromones(self, aco_optimizer):
        """Test state preserves pheromone values."""
        ant_id, _, _ = aco_optimizer.generate_topology()
        aco_optimizer.update(ant_id, 90.0)
        for _ in range(aco_optimizer.ant_count - 1):
            other_id, _, _ = aco_optimizer.generate_topology()
            aco_optimizer.update(other_id, 0.0)
        state = aco_optimizer.get_state()
        
        new_optimizer = AntColony({'search_space': {}})
        new_optimizer.set_state(state)
        
        # Compare pheromones
        for restored, expected in zip(new_optimizer.pheromones, aco_optimizer.pheromones):
            np.testing.assert_allclose(restored, expected)


class TestAntColonyProbabilisticChoice:
    """Test suite for probabilistic choice mechanism."""
    
    def test_probabilistic_choice_returns_valid_value(self, aco_optimizer):
        """Test probabilistic choice returns valid values."""
        choices = {'a': 1.0, 'b': 2.0, 'c': 3.0}
        
        for _ in range(100):
            chosen = aco_optimizer._probabilistic_choice(choices)
            assert chosen in choices
    
    def test_probabilistic_choice_distribution(self, aco_optimizer):
        """Test probabilistic choice follows distribution."""
        choices = {'a': 1.0, 'b': 1.0, 'c': 1.0}
        counts = {'a': 0, 'b': 0, 'c': 0}
        
        # Run many trials
        for _ in range(1000):
            chosen = aco_optimizer._probabilistic_choice(choices)
            counts[chosen] += 1
        
        # Should be roughly equal (allowing for variance)
        # Each should get approximately 333 out of 1000
        for count in counts.values():
            assert 200 < count < 450  # Wide range due to randomness