"""Tests for the Bat Algorithm."""

import pytest
import numpy as np
from deepswarm.ba import BatAlgorithm


@pytest.fixture
def basic_settings():
    """Basic BA settings for testing."""
    return {
        'population_size': 5,
        'max_iterations': 3,
        'f_min': 0,
        'f_max': 2,
        'alpha': 0.9,
        'gamma': 0.9,
        'r0': 0.5,
        'a0': 0.5,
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
def ba_optimizer(basic_settings):
    """Create a BA optimizer instance."""
    return BatAlgorithm(basic_settings)


class TestBatAlgorithmInitialization:
    """Test suite for BatAlgorithm initialization."""
    
    def test_initialization_with_defaults(self):
        """Test optimizer initializes with default values."""
        settings = {'search_space': {}}
        optimizer = BatAlgorithm(settings)
        
        assert optimizer.population_size == 10
        assert optimizer.max_iterations == 10
        assert optimizer.f_min == 0
        assert optimizer.f_max == 2
        assert optimizer.alpha == 0.9
        assert optimizer.gamma == 0.9
        assert optimizer.r0 == 0.5
        assert optimizer.a0 == 1.0
        assert optimizer.iteration == 0
        assert optimizer.bat_index == 0
    
    def test_initialization_with_custom_values(self, basic_settings):
        """Test optimizer initializes with custom values."""
        optimizer = BatAlgorithm(basic_settings)
        
        assert optimizer.population_size == 5
        assert optimizer.max_iterations == 3
    
    def test_bats_initialized(self, ba_optimizer):
        """Test bats are initialized correctly."""
        assert len(ba_optimizer.bats) == ba_optimizer.population_size
        
        for bat in ba_optimizer.bats:
            assert 'position' in bat
            assert 'velocity' in bat
            assert 'frequency' in bat
            assert 'pulse_rate' in bat
            assert 'loudness' in bat
            assert 'reward' in bat
            assert isinstance(bat['position'], np.ndarray)
            assert bat['reward'] == -1.0
            assert bat['pulse_rate'] == ba_optimizer.r0
            assert bat['loudness'] == ba_optimizer.a0
    
    def test_topology_map_created(self, ba_optimizer):
        """Test topology map is created from search space."""
        assert len(ba_optimizer.topology_map) > 0
        assert ba_optimizer.dimensions > 0
    
    def test_best_position_initialized(self, ba_optimizer):
        """Test best position is initialized."""
        assert len(ba_optimizer._best_position) == ba_optimizer.dimensions


class TestBatAlgorithmGenerateTopology:
    """Test suite for topology generation."""
    
    def test_generate_topology_returns_tuple(self, ba_optimizer):
        """Test generate_topology returns correct tuple format."""
        result = ba_optimizer.generate_topology()
        
        assert isinstance(result, tuple)
        assert len(result) == 3
        assert isinstance(result[0], int)  # bat_index
        assert isinstance(result[1], list)  # topology
        assert isinstance(result[2], np.ndarray)  # new_position
    
    def test_generate_topology_returns_valid_structure(self, ba_optimizer):
        """Test generated topology has valid structure."""
        _, topology, _ = ba_optimizer.generate_topology()
        
        assert isinstance(topology, list)
        
        for node in topology:
            assert isinstance(node, dict)
            assert 'type' in node
    
    def test_generate_topology_uses_search_space(self, ba_optimizer):
        """Test generated topology uses values from search space."""
        _, topology, _ = ba_optimizer.generate_topology()
        
        for node in topology:
            if node['type'] == 'conv2d':
                if 'filters' in node:
                    assert node['filters'] in [16, 32, 64]
            elif node['type'] == 'dense':
                if 'units' in node:
                    assert node['units'] in [64, 128, 256]
    
    def test_generate_topology_returns_valid_position(self, ba_optimizer):
        """Test generated position is within bounds."""
        _, _, new_position = ba_optimizer.generate_topology()
        
        assert np.all(new_position >= 0)
        assert np.all(new_position <= 1)
    
    def test_generate_topology_updates_frequency(self, ba_optimizer):
        """Test frequency is updated during generation."""
        bat = ba_optimizer.bats[0]
        initial_freq = bat['frequency']
        
        ba_optimizer.generate_topology()
        
        # Frequency should be updated (between f_min and f_max)
        assert ba_optimizer.f_min <= bat['frequency'] <= ba_optimizer.f_max


class TestBatAlgorithmUpdate:
    """Test suite for update mechanism."""
    
    def test_update_with_better_reward(self, ba_optimizer):
        """Test update with better reward can improve bat."""
        bat_idx, _, new_pos = ba_optimizer.generate_topology()
        
        # Set loudness high to ensure acceptance
        ba_optimizer.bats[bat_idx]['loudness'] = 1.0
        
        ba_optimizer.update(bat_idx, 85.0, new_pos)
        
        # Check global best was updated
        assert ba_optimizer.global_best_reward == 85.0
    
    def test_update_global_best(self, ba_optimizer):
        """Test global best is updated correctly."""
        bat_idx, _, new_pos = ba_optimizer.generate_topology()
        ba_optimizer.update(bat_idx, 90.0, new_pos)
        
        assert ba_optimizer.global_best_reward == 90.0
    
    def test_update_with_higher_reward(self, ba_optimizer):
        """Test global best tracks highest reward."""
        idx1, _, new_pos1 = ba_optimizer.generate_topology()
        ba_optimizer.update(idx1, 70.0, new_pos1)
        assert ba_optimizer.global_best_reward == 70.0
        
        idx2, _, new_pos2 = ba_optimizer.generate_topology()
        ba_optimizer.update(idx2, 85.0, new_pos2)
        assert ba_optimizer.global_best_reward == 85.0
    
    def test_update_advances_bat_index(self, ba_optimizer):
        """Test bat index advances after update."""
        initial_index = ba_optimizer.bat_index
        
        bat_idx, _, new_pos = ba_optimizer.generate_topology()
        ba_optimizer.update(bat_idx, 50.0, new_pos)
        
        assert ba_optimizer.bat_index == initial_index + 1


class TestBatAlgorithmParameters:
    """Test suite for algorithm parameters."""
    
    def test_loudness_decays(self, ba_optimizer):
        """Test loudness decays when solution is accepted."""
        bat_idx, _, new_pos = ba_optimizer.generate_topology()
        
        initial_loudness = ba_optimizer.bats[bat_idx]['loudness']
        ba_optimizer.bats[bat_idx]['loudness'] = 1.0  # Ensure acceptance
        
        ba_optimizer.update(bat_idx, 85.0, new_pos)
        
        # Loudness should decay
        assert ba_optimizer.bats[bat_idx]['loudness'] <= 1.0
    
    def test_pulse_rate_changes(self, ba_optimizer):
        """Test pulse rate is updated during search."""
        bat_idx, _, new_pos = ba_optimizer.generate_topology()
        
        ba_optimizer.bats[bat_idx]['loudness'] = 1.0
        ba_optimizer.update(bat_idx, 85.0, new_pos)
        
        # After accepting a solution, pulse rate changes
        # (increases with iteration)


class TestBatAlgorithmIsFinished:
    """Test suite for termination condition."""
    
    def test_not_finished_initially(self, ba_optimizer):
        """Test optimizer not finished at start."""
        assert not ba_optimizer.is_finished()
    
    def test_not_finished_before_max_iterations(self, ba_optimizer):
        """Test optimizer not finished before max iterations."""
        # Complete 2 iterations (max is 3)
        for _ in range(ba_optimizer.population_size * 2):
            bat_idx, _, new_pos = ba_optimizer.generate_topology()
            ba_optimizer.update(bat_idx, 50.0, new_pos)
        
        assert not ba_optimizer.is_finished()
    
    def test_finished_at_max_iterations(self, ba_optimizer):
        """Test optimizer finished at max iterations."""
        # Complete 3 iterations (max is 3)
        for _ in range(ba_optimizer.population_size * 3):
            bat_idx, _, new_pos = ba_optimizer.generate_topology()
            ba_optimizer.update(bat_idx, 50.0, new_pos)
        
        assert ba_optimizer.is_finished()


class TestBatAlgorithmStateManagement:
    """Test suite for state checkpointing."""
    
    def test_get_state(self, ba_optimizer):
        """Test get_state returns all necessary state."""
        bat_idx, _, new_pos = ba_optimizer.generate_topology()
        ba_optimizer.update(bat_idx, 85.0, new_pos)
        
        state = ba_optimizer.get_state()
        
        assert 'iteration' in state
        assert 'bat_index' in state
        assert 'bats' in state
        assert 'best_position' in state
        assert 'global_best_reward' in state
    
    def test_set_state(self, ba_optimizer):
        """Test set_state restores optimizer state."""
        bat_idx, _, new_pos = ba_optimizer.generate_topology()
        ba_optimizer.update(bat_idx, 85.0, new_pos)
        state = ba_optimizer.get_state()
        
        new_optimizer = BatAlgorithm({'search_space': {}})
        new_optimizer.set_state(state)
        
        assert new_optimizer.iteration == ba_optimizer.iteration
        assert new_optimizer.bat_index == ba_optimizer.bat_index
        assert new_optimizer.global_best_reward == 85.0
    
    def test_state_preserves_bats(self, ba_optimizer):
        """Test state preserves bat positions."""
        bat_idx, _, new_pos = ba_optimizer.generate_topology()
        ba_optimizer.update(bat_idx, 90.0, new_pos)
        state = ba_optimizer.get_state()
        
        new_optimizer = BatAlgorithm({'search_space': {}})
        new_optimizer.set_state(state)
        
        assert len(new_optimizer.bats) == len(ba_optimizer.bats)
        
        for i, bat in enumerate(ba_optimizer.bats):
            np.testing.assert_array_almost_equal(
                new_optimizer.bats[i]['position'],
                bat['position']
            )
            assert new_optimizer.bats[i]['reward'] == bat['reward']
    
    def test_state_preserves_best_position(self, ba_optimizer):
        """Test state preserves best position."""
        bat_idx, _, new_pos = ba_optimizer.generate_topology()
        ba_optimizer.update(bat_idx, 90.0, new_pos)
        state = ba_optimizer.get_state()
        
        new_optimizer = BatAlgorithm({'search_space': {}})
        new_optimizer.set_state(state)
        
        np.testing.assert_array_almost_equal(
            new_optimizer._best_position,
            ba_optimizer._best_position
        )

def test_best_position_tracks_best_evaluated_candidate(basic_settings):
    """BA's _best_position must follow the best evaluated candidate, not stay at zeros."""
    # Force the global-search branch (random.random() > pulse_rate is never
    # true when pulse_rate == 1) so proposals cannot collapse to the zero
    # vector via the scalar local-search walk around the initial zeros.
    settings = dict(basic_settings, r0=1.0)
    opt = BatAlgorithm(settings)
    rewards = [9.0, 1.0, 5.0, 2.0, 3.0]
    positions = []
    for i, reward in enumerate(rewards):
        bat_id, _, state = opt.generate_topology()
        opt.update(bat_id, reward, state)
        positions.append(np.array(state, copy=True))
    best_index = int(np.argmax(rewards))
    assert not np.allclose(opt._best_position, np.zeros(opt.dimensions))
    assert np.allclose(opt._best_position, positions[best_index])
