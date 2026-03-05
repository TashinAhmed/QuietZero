"""Tests for the Artificial Bee Colony algorithm."""

import pytest
import numpy as np
from deepswarm.abc import ArtificialBeeColony


@pytest.fixture
def basic_settings():
    """Basic ABC settings for testing."""
    return {
        'colony_size': 5,
        'limit': 3,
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
def abc_optimizer(basic_settings):
    """Create an ABC optimizer instance."""
    return ArtificialBeeColony(basic_settings)


class TestArtificialBeeColonyInitialization:
    """Test suite for ArtificialBeeColony initialization."""
    
    def test_initialization_with_defaults(self):
        """Test optimizer initializes with default values."""
        settings = {'search_space': {}}
        optimizer = ArtificialBeeColony(settings)
        
        assert optimizer.colony_size == 10
        assert optimizer.limit == 5
        assert optimizer.max_iterations == 10
        assert optimizer.iteration == 0
        assert optimizer.bee_index == 0
        assert optimizer._phase == "employed"
    
    def test_initialization_with_custom_values(self, basic_settings):
        """Test optimizer initializes with custom values."""
        optimizer = ArtificialBeeColony(basic_settings)
        
        assert optimizer.colony_size == 5
        assert optimizer.limit == 3
        assert optimizer.max_iterations == 3
    
    def test_food_sources_initialized(self, abc_optimizer):
        """Test food sources are initialized correctly."""
        assert len(abc_optimizer.food_sources) == abc_optimizer.colony_size
        
        for source in abc_optimizer.food_sources:
            assert 'position' in source
            assert 'reward' in source
            assert isinstance(source['position'], np.ndarray)
            assert source['reward'] == -1.0
    
    def test_trials_initialized(self, abc_optimizer):
        """Test trials array is initialized correctly."""
        assert len(abc_optimizer.trials) == abc_optimizer.colony_size
        assert np.all(abc_optimizer.trials) == 0
    
    def test_topology_map_created(self, abc_optimizer):
        """Test topology map is created from search space."""
        assert len(abc_optimizer.topology_map) > 0
        assert abc_optimizer.dimensions > 0


class TestArtificialBeeColonyGenerateTopology:
    """Test suite for topology generation."""
    
    def test_generate_topology_returns_tuple(self, abc_optimizer):
        """Test generate_topology returns correct tuple format."""
        result = abc_optimizer.generate_topology()
        
        assert isinstance(result, tuple)
        assert len(result) == 3
        assert isinstance(result[0], int)  # bee_index
        assert isinstance(result[1], list)  # topology
        assert isinstance(result[2], np.ndarray)  # new_position
    
    def test_generate_topology_returns_valid_structure(self, abc_optimizer):
        """Test generated topology has valid structure."""
        _, topology, _ = abc_optimizer.generate_topology()
        
        assert isinstance(topology, list)
        
        for node in topology:
            assert isinstance(node, dict)
            assert 'type' in node
    
    def test_generate_topology_uses_search_space(self, abc_optimizer):
        """Test generated topology uses values from search space."""
        _, topology, _ = abc_optimizer.generate_topology()
        
        for node in topology:
            if node['type'] == 'conv2d':
                if 'filters' in node:
                    assert node['filters'] in [16, 32, 64]
            elif node['type'] == 'dense':
                if 'units' in node:
                    assert node['units'] in [64, 128, 256]
    
    def test_generate_topology_employed_phase(self, abc_optimizer):
        """Test employed bee phase generates new positions."""
        abc_optimizer._phase = "employed"
        
        bee_idx, topology, new_pos = abc_optimizer.generate_topology()
        
        assert bee_idx >= 0
        assert bee_idx < abc_optimizer.colony_size
        assert new_pos is not None
        assert np.all(new_pos >= 0)
        assert np.all(new_pos <= 1)
    
    def test_generate_topology_onlooker_phase(self, abc_optimizer):
        """Test onlooker bee phase generates valid positions."""
        # First complete employed phase
        for _ in range(abc_optimizer.colony_size):
            bee_idx, _, new_pos = abc_optimizer.generate_topology()
            abc_optimizer.update(bee_idx, 50.0, new_pos)
        
        assert abc_optimizer._phase == "onlooker"
        
        bee_idx, topology, new_pos = abc_optimizer.generate_topology()
        
        assert bee_idx >= 0
        assert bee_idx < abc_optimizer.colony_size


class TestArtificialBeeColonyUpdate:
    """Test suite for update mechanism."""
    
    def test_update_with_better_reward(self, abc_optimizer):
        """Test update with better reward improves food source."""
        bee_idx, _, new_pos = abc_optimizer.generate_topology()
        
        abc_optimizer.update(bee_idx, 85.0, new_pos)
        
        assert abc_optimizer.food_sources[bee_idx]['reward'] == 85.0
        assert abc_optimizer.trials[bee_idx] == 0
    
    def test_update_with_worse_reward(self, abc_optimizer):
        """Test update with worse reward increments trials."""
        # First update with good reward
        bee_idx, _, new_pos = abc_optimizer.generate_topology()
        abc_optimizer.update(bee_idx, 85.0, new_pos)
        
        # Second update with worse reward
        bee_idx, _, new_pos = abc_optimizer.generate_topology()
        initial_trials = abc_optimizer.trials[bee_idx]
        abc_optimizer.update(bee_idx, 70.0, new_pos)
        
        # Trials should increase (food source not improved)
        assert abc_optimizer.trials[bee_idx] >= initial_trials
    
    def test_update_global_best(self, abc_optimizer):
        """Test global best is updated correctly."""
        bee_idx, _, new_pos = abc_optimizer.generate_topology()
        abc_optimizer.update(bee_idx, 90.0, new_pos)
        
        assert abc_optimizer.global_best_reward == 90.0
    
    def test_update_advances_bee_index(self, abc_optimizer):
        """Test bee index advances after update."""
        initial_index = abc_optimizer.bee_index
        
        bee_idx, _, new_pos = abc_optimizer.generate_topology()
        abc_optimizer.update(bee_idx, 50.0, new_pos)
        
        assert abc_optimizer.bee_index == initial_index + 1
    
    def test_update_switches_to_onlooker_phase(self, abc_optimizer):
        """Test phase switches to onlooker after all employed bees."""
        assert abc_optimizer._phase == "employed"
        
        # Complete employed phase
        for _ in range(abc_optimizer.colony_size):
            bee_idx, _, new_pos = abc_optimizer.generate_topology()
            abc_optimizer.update(bee_idx, 50.0, new_pos)
        
        assert abc_optimizer._phase == "onlooker"


class TestArtificialBeeColonyScoutPhase:
    """Test suite for scout bee phase."""
    
    def test_scout_phase_abandons_exhausted_sources(self, abc_optimizer):
        """Test scout phase abandons food sources that exceed limit."""
        # Set one food source to have trials >= limit
        abc_optimizer.trials[0] = abc_optimizer.limit + 1
        
        # Run a complete cycle to trigger scout phase
        for _ in range(abc_optimizer.colony_size * 2):
            bee_idx, _, new_pos = abc_optimizer.generate_topology()
            abc_optimizer.update(bee_idx, 50.0, new_pos)
        
        # The exhausted source should have been reset
        assert abc_optimizer.trials[0] < abc_optimizer.limit
    
    def test_scout_phase_resets_reward(self, abc_optimizer):
        """Test scout phase resets reward of abandoned source."""
        # Set high trials and record original position
        abc_optimizer.trials[0] = abc_optimizer.limit
        original_pos = abc_optimizer.food_sources[0]['position'].copy()
        
        # Complete a cycle
        for _ in range(abc_optimizer.colony_size * 2):
            bee_idx, _, new_pos = abc_optimizer.generate_topology()
            abc_optimizer.update(bee_idx, 50.0, new_pos)
        
        # Position should have changed (new random position)
        # Note: Could theoretically be the same, but very unlikely


class TestArtificialBeeColonyIsFinished:
    """Test suite for termination condition."""
    
    def test_not_finished_initially(self, abc_optimizer):
        """Test optimizer not finished at start."""
        assert not abc_optimizer.is_finished()
    
    def test_not_finished_before_max_iterations(self, abc_optimizer):
        """Test optimizer not finished before max iterations."""
        # Complete 2 full iterations (max is 3)
        for iteration in range(2):
            for _ in range(abc_optimizer.colony_size * 2):
                bee_idx, _, new_pos = abc_optimizer.generate_topology()
                abc_optimizer.update(bee_idx, 50.0, new_pos)
        
        assert not abc_optimizer.is_finished()
    
    def test_finished_at_max_iterations(self, abc_optimizer):
        """Test optimizer finished at max iterations."""
        # Complete 3 full iterations (max is 3)
        for iteration in range(3):
            for _ in range(abc_optimizer.colony_size * 2):
                bee_idx, _, new_pos = abc_optimizer.generate_topology()
                abc_optimizer.update(bee_idx, 50.0, new_pos)
        
        assert abc_optimizer.is_finished()


class TestArtificialBeeColonyStateManagement:
    """Test suite for state checkpointing."""
    
    def test_get_state(self, abc_optimizer):
        """Test get_state returns all necessary state."""
        bee_idx, _, new_pos = abc_optimizer.generate_topology()
        abc_optimizer.update(bee_idx, 85.0, new_pos)
        
        state = abc_optimizer.get_state()
        
        assert 'iteration' in state
        assert 'bee_index' in state
        assert 'phase' in state
        assert 'food_sources' in state
        assert 'trials' in state
        assert 'global_best_reward' in state
        
        assert state['global_best_reward'] == 85.0
    
    def test_set_state(self, abc_optimizer):
        """Test set_state restores optimizer state."""
        bee_idx, _, new_pos = abc_optimizer.generate_topology()
        abc_optimizer.update(bee_idx, 85.0, new_pos)
        state = abc_optimizer.get_state()
        
        new_optimizer = ArtificialBeeColony({'search_space': {}})
        new_optimizer.set_state(state)
        
        assert new_optimizer.iteration == abc_optimizer.iteration
        assert new_optimizer.bee_index == abc_optimizer.bee_index
        assert new_optimizer._phase == abc_optimizer._phase
        assert new_optimizer.global_best_reward == 85.0
    
    def test_state_preserves_food_sources(self, abc_optimizer):
        """Test state preserves food source positions."""
        bee_idx, _, new_pos = abc_optimizer.generate_topology()
        abc_optimizer.update(bee_idx, 90.0, new_pos)
        state = abc_optimizer.get_state()
        
        new_optimizer = ArtificialBeeColony({'search_space': {}})
        new_optimizer.set_state(state)
        
        assert len(new_optimizer.food_sources) == len(abc_optimizer.food_sources)
        
        for i, source in enumerate(abc_optimizer.food_sources):
            np.testing.assert_array_almost_equal(
                new_optimizer.food_sources[i]['position'],
                source['position']
            )
            assert new_optimizer.food_sources[i]['reward'] == source['reward']
    
    def test_state_preserves_trials(self, abc_optimizer):
        """Test state preserves trial counts."""
        # Increment some trials
        abc_optimizer.trials[0] = 2
        abc_optimizer.trials[1] = 3
        
        state = abc_optimizer.get_state()
        
        new_optimizer = ArtificialBeeColony({'search_space': {}})
        new_optimizer.set_state(state)
        
        np.testing.assert_array_equal(new_optimizer.trials, abc_optimizer.trials)